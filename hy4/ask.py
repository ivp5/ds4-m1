"""Answer one text prompt with the native Hy4 Metal preview."""
import argparse
import ast
import io
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import tokenize
from types import SimpleNamespace


def declarations(tree):
    """Public functions and classes declared directly in a module."""
    return {(type(node), node.name) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not node.name.startswith("_")}


def reindent(source, old, new):
    """Move code while preserving the contents of multiline literals."""
    if old == new:
        return source
    protected = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.STRING or tokenize.tok_name[token.type] in ("FSTRING_MIDDLE", "TSTRING_MIDDLE"):
            protected.update(range(token.start[0] + 1, token.end[0] + 1))
    lines = source.split('\n')
    for i, line in enumerate(lines):
        if i + 1 not in protected and line.strip() and line.startswith(old):
            lines[i] = new + line[len(old):]
    return '\n'.join(lines)


def proposed_python(reply, original=None, *, definition=False):
    """Extract a single proposed module. Never evaluate it."""
    reply = reply.strip('\r\n')
    if reply.startswith("<think>"):
        _, end, reply = reply.partition("</think>")
        if not end:
            raise ValueError("incomplete reasoning block")
    match = re.fullmatch(r" *`{3}(?:python|py)?[ \t]*\r?\n(.*?)^`{3}[ \t]*", reply.strip(), re.DOTALL | re.MULTILINE)
    if definition and (match or reply.strip()):
        # Private methods can arrive indented as if inside their class.
        # FunctionEdit.splice checks the exact declaration.
        source = (match[1] if match else reply).strip('\r\n').replace('\r\n', '\n')
        source = reindent(source, re.match(r'[ \t]*', source)[0], '') + '\n'
    elif match and match[1].strip():
        source = match[1]
    elif original is not None and reply.strip():
        # A model can return the file itself. Do not accept a Python-looking
        # fragment, a solitary "Done", or a suggestion with no matching API.
        source = reply.strip() + "\n"
        tree = ast.parse(source.encode("utf-8"))
        expected = declarations(ast.parse(original))
        if not expected or not expected.issubset(declarations(tree)):
            raise ValueError("bare reply is missing original public declarations")
        for i, node in enumerate(tree.body):
            if isinstance(node, ast.Expr) and not (i == 0 and ast.get_docstring(tree) is not None):
                raise ValueError("unexpected expression in a bare module")
    else:
        raise ValueError("expected one complete Python file")
    # Parsing alone accepts e.g. a top-level return and duplicate arguments.
    # Compile the exact bytes we will hand back. Never execute the proposal.
    compile(source.encode("utf-8"), "<proposed repair>", "exec", dont_inherit=True)
    return source


class FunctionEdit:
    """Let the model see the module but give it exactly one place to write."""
    def __init__(self, data, name):
        if tokenize.detect_encoding(io.BytesIO(data).readline)[0] not in ('utf-8', 'utf-8-sig'):
            raise ValueError('--function needs a UTF-8 module')
        self.text = data.decode('utf-8-sig')
        tree = ast.parse(self.text)
        self.name = name
        self.target = self.locate(tree)
        raw = ast.get_source_segment(self.text, self.target)
        # AST coordinates are in UTF-8 bytes. Keep decorators, BOM, inline
        # trailing comments and everything outside this definition verbatim.
        body = self.text.encode()
        first = len(data) - len(body) + sum(map(len, body.splitlines(True)[:self.target.lineno - 1]))
        start = first + self.target.col_offset
        end = start + len(raw.encode())
        if data[start:end] != raw.encode():
            raise ValueError('unsupported source line endings')
        self.indent = data[first:start].decode()
        self.src = reindent(self.indent + raw.replace('\r\n', '\n'), self.indent, '')
        self.before, self.after = data[:start], data[end:]
        self.crlf = b'\r\n' in data and b'\n' not in data.replace(b'\r\n', b'')

    def locate(self, tree):
        parts = self.name.split('.')
        for i, part in enumerate(parts):
            found = [node for node in tree.body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     and node.name == part]
            if len(found) != 1 or (i < len(parts) - 1) != isinstance(found[0], ast.ClassDef):
                raise ValueError(f'expected one function or method named {self.name}')
            tree = found[0]
        return tree

    def prompt(self, request, focus=False):
        context = ('Current definition of ' + self.name + ':\n' + self.src
                   if focus else 'Current module:\n' + self.text)
        return (request + '\nReturn only the revised definition of ' + self.target.name +
                ' in one fenced Python block, with the same signature. No decorators or other top-level statements. '
                'Put any new imports inside the function.\n\n' + context)

    def splice(self, replacement):
        nodes = ast.parse(replacement).body
        if len(nodes) != 1 or type(nodes[0]) is not type(self.target):
            raise ValueError('expected only one function definition of the same kind')
        node = nodes[0]
        def signature(f):
            return (f.name, ast.dump(f.args), f.returns and ast.dump(f.returns),
                    tuple(map(ast.dump, getattr(f, 'type_params', ()))))
        if node.decorator_list or signature(node) != signature(self.target):
            raise ValueError('the replacement changed the signature or added a decorator')
        value = ast.get_source_segment(replacement, node).replace('\r\n', '\n')
        value = reindent(value, '', self.indent)[len(self.indent):]
        if self.crlf:
            value = value.replace('\n', '\r\n')
        data = self.before + value.encode() + self.after
        compile(data, '<proposed repair>', 'exec', dont_inherit=True)
        actual = self.locate(ast.parse(data))
        actual.decorator_list = []
        if ast.dump(actual) != ast.dump(node):
            raise ValueError('reindentation changed the proposed definition')
        return data


def save_change(path, original, proposal):
    """Never report an unchanged file as a repair, or overwrite another file."""
    if proposal == original:
        return False
    with path.open('xb') as file:
        file.write(proposal)
    return True


def resolve(record):
    """Return every candidate matching all required observations, including ties."""
    if not isinstance(record, dict) or set(record) != {'expected', 'observed'}:
        raise ValueError('expected a prompt or expected and observed maps')
    expected, observed = record['expected'], record['observed']
    if not isinstance(expected, dict) or not expected or not isinstance(observed, dict) or not observed:
        raise ValueError('supply nonempty expected and observed maps')
    def valid(row):
        return isinstance(row, dict) and row.keys()==expected.keys() and all(isinstance(x,str) for x in row.values())
    if not valid(expected) or not all(valid(row) for row in observed.values()):
        raise ValueError('each candidate must cover the same test IDs with exact string results')
    return {'matches': [k for k,v in observed.items() if v==expected], 'generated': 0}


def unique(pairs):
    obj = dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError('duplicate record key')
    return obj


def load_model(parser, args):
    try:
        import hy4_chat
        import hy4_tok
        from hy4_ref import gguf_header
    except ModuleNotFoundError as exc:
        parser.exit(2, f'{exc}. Text prompts require numpy, regex, and Jinja2.\n')

    here = Path(__file__).resolve().parent
    directory = args.model_dir.resolve()
    assets = json.loads((here / 'release.json').read_text())['files']
    shard = next(name for name in assets if name.endswith('-00001-of-00002.gguf'))
    missing = [name for name, item in assets.items()
               if not (directory / name).is_file() or (directory / name).stat().st_size != item['bytes']]
    if missing:
        parser.exit(2, f'Missing or wrong-sized model file {missing[0]}. Check the model directory with hy4/get_model.py --plan.\n')
    fd, metadata, _, _ = gguf_header(directory / shard)
    os.close(fd)
    model = SimpleNamespace(meta=metadata, vocab=metadata['tokenizer.ggml.tokens'])
    return here, directory, model, hy4_chat, hy4_tok


def batch(parser, args, context):
    proc = None
    try:
        for line in sys.stdin:
            record = json.loads(line, object_pairs_hook=unique)
            if not isinstance(record,dict) or set(record)!={'prompt'}:
                print(json.dumps(resolve(record)),flush=True)
                continue
            prompt = record['prompt']
            if not isinstance(prompt,str):
                raise ValueError('prompt must be text')
            if proc is None:
                here, directory, model, hy4_chat, hy4_tok = load_model(parser, args)
            ids = hy4_tok.encode(model,hy4_chat.render(model,[dict(role='user',content=prompt)]))
            if len(ids)+args.max_tokens>context:
                raise ValueError('request exceeds context')
            if proc is None:
                env={k:v for k,v in os.environ.items() if not k.startswith(('HY4','NEON_'))}
                env['HY4_MODEL_DIR']=str(directory)
                proc=subprocess.Popen([here.parent/'hy4dsserve.sh'],env=env,text=True,
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            proc.stdin.write(f'{args.max_tokens} 0 0 ' + ' '.join(map(str,ids)) + '\n')
            proc.stdin.flush()
            output=[]
            for raw in proc.stdout:
                fields=raw.split()
                if fields[:1]==['t'] and len(fields)==2:
                    token=int(fields[1])
                    if not 0<=token<len(model.vocab):
                        raise ValueError('native token outside vocabulary')
                    output.append(token)
                elif fields[:1]==['end']:
                    if len(fields)<2 or fields[1] not in ('stop','length'):
                        raise ValueError('failed native request')
                    print(json.dumps(dict(answer=hy4_tok.decode(model,output),generated=len(output),
                                          reason=fields[1],ids=output)),flush=True)
                    break
            else:
                raise ValueError('worker exited before completing the request')
    except (ValueError,BrokenPipeError) as exc:
        parser.exit(1,f'Batch error: {exc}\n')
    finally:
        if proc is not None:
            proc.stdin.close()
            proc.stdout.close()
            proc.wait()
    return 0 if proc is None else proc.returncode


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--batch',action='store_true',help='JSON Lines on stdin, one worker until EOF')
    parser.add_argument('prompt', nargs='?', help='one user message')
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--repair', type=Path, metavar='INPUT.py', help='include this Python file in the request')
    parser.add_argument('--function', metavar='NAME', help='edit one function or Class.method')
    parser.add_argument('--focus', action='store_true', help='show the model only the selected definition')
    parser.add_argument('--output', type=Path, metavar='NEW.py', help='write the proposed file here')
    args = parser.parse_args()
    if args.batch == (args.prompt is not None) or (args.batch and args.repair):
        parser.error('give one prompt or --batch without --repair')
    if bool(args.repair) != bool(args.output):
        parser.error('--repair and --output are used together')
    if args.function is not None and not args.repair:
        parser.error('--function requires --repair and --output')
    if args.focus and not args.function:
        parser.error('--focus requires --function')
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error('choose a new output file')
    prompt = args.prompt
    edit = None
    if args.repair:
        try:
            snapshot = args.repair.read_bytes()
            if args.function is not None:
                edit = FunctionEdit(snapshot, args.function)
                original = edit.src
                prompt = edit.prompt(prompt, args.focus)
            else:
                original = snapshot.decode('utf-8-sig')
                prompt += ("\nHere is the current Python module. Return its complete replacement in one fenced "
                           "python block. Preserve its public interface.\n\n" + original)
        except (ValueError, OSError, SyntaxError, tokenize.TokenError) as exc:
            parser.error(str(exc))
    context = 4096 if os.environ.get('DS4_M1_STREAM_LAYERS', '0') not in ('', '0') else 32768
    if not 0 < args.max_tokens < context:
        parser.error(f'--max-tokens must be between 1 and {context - 1}')
    if args.batch:
        return batch(parser, args, context)
    here, directory, model, hy4_chat, hy4_tok = load_model(parser, args)
    rendered = hy4_chat.render(model, [dict(role='user', content=prompt)])
    tokens = hy4_tok.encode(model, rendered)
    if len(tokens) + args.max_tokens > context:
        parser.error(f'{len(tokens)} prompt tokens plus the requested output exceed the {context}-token context')

    env = {k:v for k,v in os.environ.items() if not k.startswith(('HY4', 'NEON_'))}
    env['HY4_MODEL_DIR'] = str(directory)
    request = f'{args.max_tokens} 0 0 ' + ' '.join(map(str, tokens)) + '\n'
    print(f'Starting a local worker for {len(tokens)} input tokens. Model setup can take longer than the answer.',
          file=sys.stderr, flush=True)
    launched = time.monotonic()
    result = subprocess.run([here.parent / 'hy4dsserve.sh'], input=request,
                            stdout=subprocess.PIPE, text=True, env=env)
    finished = time.monotonic()
    if result.returncode:
        return result.returncode if result.returncode > 0 else 128 - result.returncode
    output = []
    reason = None
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields[:1] == ['t']:
            if reason is not None or len(fields) != 2:
                parser.exit(1, 'Unexpected native token record.\n')
            token = int(fields[1])
            if not 0 <= token < len(model.vocab):
                parser.exit(1, 'Native token outside the model vocabulary.\n')
            output.append(token)
        elif fields[:1] == ['end']:
            if reason is not None or len(fields) < 2:
                parser.exit(1, 'Unexpected native stop record.\n')
            reason = fields[1]
    if reason not in ('stop', 'length'):
        parser.exit(1, f'Incomplete native reply ({reason}).\n')
    reply = hy4_tok.decode(model, output)
    print(f'{len(output)} generated tokens. Elapsed through decoding {time.monotonic() - started:.2f} s, '
          f'including {finished - launched:.2f} s in the worker process from launch to exit.', file=sys.stderr)
    if args.output and reason == 'stop':
        try:
            candidate = proposed_python(reply, original, definition=edit is not None)
            data = edit.splice(candidate) if edit else candidate.encode('utf-8')
            if not save_change(args.output, snapshot, data):
                parser.exit(4, f'The proposed file was byte-identical to the input ({len(output)} tokens). No file written.\n')
        except (ValueError, SyntaxError, OSError, tokenize.TokenError) as exc:
            print(reply)
            parser.exit(1, f'Could not write proposed repair: {exc}\n')
        print(f'Wrote {args.output} ({len(output)} generated tokens). Compiled, untested.')
    else:
        print(reply)
    if reason == 'length':
        parser.exit(3, 'Output reached --max-tokens.\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
