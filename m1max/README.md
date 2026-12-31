# Details

[Speed](#speed) · [Quality](#quality) · [Loops](#loops) · [How the model fits in 64 GB](#how-the-model-fits-in-64-gb) · [Clients](#clients) · [Several conversations](#several-conversations) · [--batch on](#--batch-on) · [/defused and /blackfrost](#defused-and-blackfrost) · [Memory](#memory) · [Setup](#setup) · [Files](#files)

First visit? Start with the [front page](../README.md). All changes by date: [CHANGES.md](CHANGES.md).

## Speed

Measured in whole coding sessions on an M1 Max with 64 GB, December 2026:

| What the model does | Tokens per second |
| --- | --- |
| writes, average of a session | 40–45 |
| writes its thoughts | 34–38 |
| writes commands and code changes | 40–50 |
| writes answers to you | 41–46 |
| reads 1,000 tokens | 253–257 |
| reads 12,500 tokens | 276 |

- **Long conversations:** after 90,000 tokens the model writes almost as fast as at the start of a conversation. 90,000 tokens is the longest conversation in which we measured the speed.
- **What is left out:** the model consists of 15,360 parts, called experts. The engine leaves out experts that hardly matter for the next word. The option `--skip-negligible off` uses every expert and halves the writing speed.

## Quality

### Bug fixing

Two models got 15 reports about real bugs in open-source projects. Neither model had been tried on these reports before. Every report described the problem in a few sentences, for example: *"When a Markdown file was saved as UTF-8 with a byte order mark, the command line tool shows its first heading as a paragraph with an invisible character in front. […] The tool should drop one such mark at the very beginning."* Both models worked in the ds4 coding agent with the default settings and had one attempt per report. A bug counts as fixed when the tests written by the project's authors pass. Neither model saw those tests.

| | This version on a 64 GB Mac | Full model through OpenCode Go |
| --- | --- | --- |
| Bugs fixed | **13 of 15** | **14 of 15** |

- **Time:** this version took 4 minutes on average per report. The limit was 10 minutes.
- **Amount of text:** the full model wrote about 1.3 times as much as this version per report.
- **How sure is the result?** 15 reports show large differences only. A repeated test could easily end with one or two bugs more or fewer for either model.

### Unusual instructions

We asked questions with a rule that goes against habit, in the middle of a coding session. This version followed the rule in 112 of 118 answers. The full model followed the rule in 122 of 130 answers.

### Long texts

We hid six code words in a text of 165,600 tokens. This version found all six code words and named them in the right order.

### Weak points

- **The model does not ask back.** When a request can mean two things, the model guesses. Say what result you expect.
- **Only one machine was tested:** an M1 Max with 64 GB.

## Loops

AI models sometimes repeat a passage forever. Every repetition makes the next repetition more likely, and even the full model cannot stop by itself. Two changes in the computation solve the problem:

- **Repetitions do not count as evidence.** Once a passage goes round, the model no longer sees the older copies of the passage.
- **Every round makes leaving more likely.** The more often a passage has been repeated, the more likely the model goes on with something else.

The engine never cuts an answer off and never inserts text. We tested ten recorded endless loops: the model left nine. We also asked eight times for a wanted repetition, such as a long list of numbers: the model repeated the text exactly, eight times out of eight. One limit remains: the model can still say nearly the same thing in different words.

<details>
<summary>The exact rule</summary>

After *k* rounds the model leaves a passage with probability 1 − (1 − u)<sup>k</sup>. *u* is the largest doubt the model had when it wrote the passage for the first time.
</details>

## How the model fits in 64 GB

- **Most of the model stays on the SSD.** The model has 15,360 experts of 8.9 MB each. Every token uses six experts per layer. The memory holds the 2,000 to 4,500 busiest experts.
- **Missing experts are read while the GPU works.** The engine waits for a missing expert only when the expert matters for the next word. For your own words the engine waits for nearly all experts.
- **The engine looks ahead.** The engine predicts which experts the next layers will need and reads those experts early.
- **The engine guesses words.** A small model proposes up to five tokens, and the large model checks all proposals in one step. When the model copies text, the engine checks up to 63 tokens in one step.
- **Two bits per weight.** Every expert was fitted to the full model on about two million tokens.

## Clients

Start the server first. Then run one of the following commands in the folder of your project.

Claude Code:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=deepseek ANTHROPIC_SMALL_FAST_MODEL=deepseek ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000 claude
```

Codex:

```sh
codex -m deepseek -c 'model_provider="ds4"' -c 'model_providers.ds4={name="ds4",base_url="http://127.0.0.1:8000/v1",wire_api="responses"}' -c model_context_window=200000
```

OpenCode:

```sh
OPENCODE_CONFIG_CONTENT='{"provider":{"ds4":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8000/v1","apiKey":"local"},"models":{"deepseek":{"limit":{"context":200000,"output":32768}}}}}}' opencode -m ds4/deepseek
```

- **Interfaces:** the server speaks the interfaces of OpenAI (chat, completions, responses) and Anthropic (messages), with streaming, tools and pictures.
- **Repeated text:** the server reads a text only once. A repeated request, or a new question about a text the server has already read, is answered at once.
- **`--tool-advice` (on by default)** adds one sentence to the tool list of your program: call a tool only when the tool is wanted and the inputs are known. With that sentence the model decided right in 16 of 18 cases, without that sentence in 12 of 18 cases.

## Several conversations

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 100000 --batched-session 2
```

- **Separate:** every conversation has a memory of its own. No conversation changes the answers of another conversation.
- **Speed of all conversations together,** with short texts: 39 tokens per second for two conversations, 46 for four, 53 for six.
- **Memory:** every additional conversation takes 0.35 GB at `--ctx 100000`.

## --batch on

`--batch on` is experimental and off by default. With `--batch on` the model writes one script per step instead of single commands. When a test of your project fails, the engine looks for the line that is probably wrong and tries a change. The engine keeps the change only if the failing test passes and no other test breaks. The command `undo` takes a change back.

Measured on 29 December 2026 with 14 requests and a limit of 4 minutes per request:

| Mode | Requests solved | Model said "done" but was wrong | Time for all 14 requests |
| --- | --- | --- | --- |
| `--batch off` | 11 | 0 | 1,624 s |
| `--batch on` | 12 | 1 | 842 s |

Check every change before you use the changed code.

## /defused and /blackfrost

`/defused` and `/blackfrost` are two experiments, both off at every start. Both are meant to make the model decline less often. We have not measured how much less often the model declines. Ordinary answers change too.

- **`/defused`** (also `/e5b`) removes one direction per layer from the attention output. The directions come from a comparison with [DEFUSED-FP8](https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-1214-DEFUSED-FP8).
- **`/blackfrost`** applies [Blackfrost's curvature-weighted edit](https://github.com/Blackfrost-AI/Ablagent/tree/cf8fd262c91454744daf75a49b665896fb78dac6/recipes/deepseek-v4.1-flash-1214-curvature-v2), fitted to this version of the model.

| You type | Effect |
| --- | --- |
| `/defused` | shows the strength of both experiments |
| `/blackfrost on` | full strength |
| `/defused 0.5` | half strength |
| `/blackfrost off` | normal model |
| `/defused 0.5 text` | half strength, and the model may not run commands |
| `/defused tools` | the model may run commands again |

A change takes effect with the next token. The server has the options `--defused N` and `--blackfrost N`.

**Use `text` for files you do not trust.** In an older version with a much stronger `/e5b`, the agent obeyed instructions that somebody had hidden in a project in 10 of 13 attempts. Without `/e5b` the agent obeyed such instructions in 4 of 13 attempts.

## Memory

- **Free memory is used:** the engine takes free memory while it works. When other programs need memory, the engine gives memory back. When memory is very short, the engine waits up to 15 minutes and keeps your conversation.
- **After a pause** macOS may have used the memory for something else. The first key you press brings the model back.
- **Exit codes:** 75 means that the engine already runs in another window. 76 means that the Mac was running out of memory. 77 means that there is too little memory to start.
- **A higher limit for the GPU:** macOS limits how much memory the GPU may hold. All measurements were made with the following higher limit, which lasts until the next restart of the Mac:

```sh
sudo sysctl -w iogpu.wired_limit_mb=59808 vm.global_user_wire_limit=58497454571 vm.user_wire_limit=58497454571
```

## Setup

- `make deepseek-plan` shows what is missing and changes nothing.
- `DEEPSEEK_MODEL_DIR=/path make deepseek-setup` puts the model into another folder.
- If `aria2c` is installed (`brew install aria2`), the setup downloads four files at a time.
- The following commands bring back the engine from before 28 December 2026:

```sh
git checkout 1214-before
make -C m1max clean
make deepseek-setup
```

## Files

| File | Content |
| --- | --- |
| `engine.m`, `kernels.metal` | the engine and its GPU code |
| `one_thread.c` | runs the threads of antirez's programs as tasks on one thread |
| `ds4_agent.c`, `ds4_server.c`, `ds4_cli.c`, … | antirez/ds4 at `18495dcc` with the options named on the front page |
| `ds4_batch.h`, `hands.c`, `names.py`, `sheet.py`, `look.js`, `says.sh`, `values.py`, `values.mjs` | the code of `--batch on` |
| `trash_rm.c` | an `rm` that moves files to the Trash |
| `setup.py`, `MANIFEST` | the files of the model, with sizes and SHA-256 |
| `pictures/` | the pictures of the front page |
| `licenses/` | Apache 2.0, and the licence of the `/blackfrost` factors |
