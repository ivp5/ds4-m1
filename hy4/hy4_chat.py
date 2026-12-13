"""Apply the chat template stored in the first GGUF shard."""
import jinja2, json
_COMPILED = {}
def _raise(msg): raise ValueError(msg)
def _tojson(v, ensure_ascii=False, **k): return json.dumps(v, ensure_ascii=ensure_ascii)
def render(M, messages, tools=None, reasoning_effort="no_think", add_generation_prompt=True):
    t = M.meta["tokenizer.chat_template"]; t = t.decode("utf-8") if isinstance(t, bytes) else t
    tpl = _COMPILED.get(t)
    if tpl is None:
        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]); env.globals["raise_exception"] = _raise; env.filters["tojson"] = _tojson
        tpl = _COMPILED[t] = env.from_string(t)
    return tpl.render(messages=messages, tools=tools, reasoning_effort=reasoning_effort, add_generation_prompt=add_generation_prompt)
