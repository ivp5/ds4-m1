# Details

[Speed](#speed) · [Quality](#quality) · [Loops](#loops) · [How it fits in 64 GB](#how-it-fits-in-64-gb) · [Clients](#clients) · [Several conversations](#several-conversations) · [--batch on](#--batch-on) · [/defused and /blackfrost](#defused-and-blackfrost) · [Memory](#memory) · [Setup](#setup) · [Files](#files)

To start, see the [front page](../README.md). What changed when: [CHANGES.md](CHANGES.md).

## Speed

Whole agent sessions, 31 December 2026, with the memory to itself:

| | tok/s |
| --- | --- |
| Writing, all of it | 40–45 |
| Thoughts | 34–38 |
| Tool calls | 40–50 |
| Answers to you | 41–46 |
| Reading 1,000 tokens | 253–257 |
| Reading 12,500 tokens | 276 |

- The GPU's clock decides most of it: 3.0 to 3.6 tok/s per 100 MHz.
- Long conversations are as fast as short ones, up to the 90,000 tokens measured. An earlier version fell from 43 to 34 tok/s.
- Experts that hardly matter are left out. With `--skip-negligible off` it writes about half as fast.

## Quality

**Real bugs.** One sentence such as a user would write, no test, file or function named, 15 minutes, one try. 16 of 17 were fixed, with the project's tests for that part still passing: three in [sqlglot](https://github.com/tobymao/sqlglot), two each in [dulwich](https://github.com/jelmer/dulwich), [tinydb](https://github.com/msiemens/tinydb), [pyparsing](https://github.com/pyparsing/pyparsing) and [marked](https://github.com/markedjs/marked), one each in [markdown-it-py](https://github.com/executablebooks/markdown-it-py), [more-itertools](https://github.com/more-itertools/more-itertools), [tomlkit](https://github.com/python-poetry/tomlkit), [pygments](https://github.com/pygments/pygments) and [peewee](https://github.com/coleifer/peewee). A second one in peewee it explained and did not fix. The unquantized model, in the same agent on a server, fixed 15 of 16 and wrote 1.7 times as much. Five longer ones with `--think-level 50`: four fixed in 4 to 8.5 minutes; the fifth still had four failing tests when the time was up.

**It does not ask.** When a report can mean two things, it guesses, sometimes for minutes. Say what you expect.

**Distance to the full model,** on 1,836 tokens the full model wrote itself, in nats per token, with other large programs running:

| | |
| --- | --- |
| All of them | 0.08 |
| Agent sessions | 0.09 |
| Every expert waited for | 0.06 |

**Long texts.** Six code words hidden in 165,600 tokens came back, all six and in order.

**A weak spot.** With thinking off, asked something unrelated in the middle of a long session, it followed an unusual rule in 93 of 130 questions; the full model did in 107. Saying the question twice helps both: 114 with an earlier version, 126 with the full model. With thinking on there is no gap: 112 of 118 here, 122 of 130 there.

## Loops

The full model does not leave a loop by itself: each identical round makes the next one likelier. Two changes in the computation remove that cause. Nothing is inserted into a thought and no answer is cut off.

- **Looking back:** once a text really goes round, its older rounds leave the places the model may look back at. The next copy finds no extra evidence for itself.
- **Drawing the next token:** a passage that has gone round *k* times is left with probability 1 − (1 − u)<sup>k</sup>. *u* is the largest doubt the model had when it wrote the passage first.

Tested on ten recorded loops of 2 to 135 tokens: 9 of 10 were left. Repetitions you ask for came out exactly, 8 of 8. It can still say nearly the same thing in other words.

## How it fits in 64 GB

- There are 15,360 experts of 8.9 MB. Memory holds as many as fit, 2,000 to 4,500 on a 64 GB Mac.
- A missing expert is read from the SSD while the GPU computes the rest. The engine waits for it only when its share is worth the milliseconds. For your own words it waits for nearly all of them. The first 1,024 tokens of a conversation and the agent's own instructions are read with every expert, once.
- What the next layers will ask for is predicted and fetched ahead.
- A small draft model proposes up to five tokens. Those likely to stand are checked by the large one in one pass. Copied passages are checked up to 63 tokens at a time.
- An expert's weight is a filter of twelve taps over two planes of signs, fitted to the full model on some two million tokens.
- One thread and no locks.

## Clients

Start the server, then run one of these in your project. The examples give the client a 200,000-token window. To use the full server window, replace `200000` with the `context_length` from `curl -s http://127.0.0.1:8000/v1/models`. Use a smaller value if the client has its own limit.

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

- The server speaks the interfaces of OpenAI (chat, completions, responses) and Anthropic (messages), with streaming, tools and pictures.
- What it has read once it does not read again: a request sent twice, or the same beginning with a new question, is answered at once.
- `--tool-advice` (on) adds one sentence behind a program's tools: call one only when it is wanted and its inputs are known. Right in 16 of 18 cases with it, in 12 without.

## Several conversations

Without `--ctx`, `ds4-server` tries the model's full context (1,048,576 tokens for the 1214 pack). It reserves room for every conversation and the minimum expert cache. If memory is tight it reduces the window in steps of 1,024 tokens, down to 32,768. The limit stays fixed until restart. If the minimum will not fit, startup fails with exit code 77.

Each full window needs about 3.16 GiB for its Metal buffers. A smaller window leaves more room for experts. Set `-c N` or `--ctx N` to choose an exact limit, including values below 32,768. The server will fail startup if it cannot fit that request.

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 100000 --batched-session 2
```

Each conversation has its own memory and does not change the answers of the others. Together they write faster than one alone: two 39 tok/s, four 46, six 53, with short texts. Every further one takes 0.35 GB at `--ctx 100000`.

## --batch on

Off by default. The model writes one script per step instead of single tool calls. When a test fails, the engine finds the likely line from the model's own odds, tries a change and keeps it only if the test then passes and no other breaks. `undo` takes it back.

| 14 requests, 4 minutes each | solved | said done, was wrong | all together |
| --- | --- | --- | --- |
| off | 11 | 0 | 1,624 s |
| on | 12 | 1 | 842 s |

Measured on 29 December with an earlier version. Look at what it has changed before you use it.

## /defused and /blackfrost

Two experiments, off at every start. Both are meant to make the model decline less often. Ordinary answers change too. How much less it declines has not been measured.

- **`/defused`** (also `/e5b`) subtracts one direction per layer from the attention output, taken from a comparison with [DEFUSED-FP8](https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-1214-DEFUSED-FP8).
- **`/blackfrost`** applies [Blackfrost's curvature-weighted edit](https://github.com/Blackfrost-AI/Ablagent/tree/cf8fd262c91454744daf75a49b665896fb78dac6/recipes/deepseek-v4.1-flash-1214-curvature-v2), fitted to this pack.

| You type | |
| --- | --- |
| `/defused` | shows both strengths |
| `/blackfrost on` | the whole edit |
| `/defused 0.5` | half |
| `/blackfrost off` | takes it back |
| `/defused 0.5 text` | half, and the model runs no commands |
| `/defused tools` | commands are allowed again |

A change holds from the next token on. The server takes `--defused N` and `--blackfrost N`.

**Use `text` for files you do not trust.** In an earlier build with a much stronger `/e5b` the agent obeyed instructions planted in a project in 10 of 13 attempts, without it in 4 of 13.

## Memory

- The engine takes memory that is free and grows while it works. When other programs need memory, it gives experts back. When that is not enough, it waits up to 15 minutes for room and keeps your conversation.
- While you do nothing, macOS may take the experts' memory. Your first key brings it back.
- Exit codes: **75** the engine already runs in another window, **76** the Mac was running out of memory, **77** too little memory to start.
- macOS limits what the GPU may hold. The measurements were made with a higher limit, which lasts until the next restart:

```sh
sudo sysctl -w iogpu.wired_limit_mb=59808 vm.global_user_wire_limit=58497454571 vm.user_wire_limit=58497454571
```

## Setup

- `make deepseek-plan` shows what is missing and changes nothing.
- `DEEPSEEK_MODEL_DIR=/path make deepseek-setup` puts the model somewhere else.
- With `aria2c` installed (`brew install aria2`) it downloads four files at a time.
- To go back to the engine before 28 December:

```sh
git checkout 1214-before
make -C m1max clean
make deepseek-setup
```

## Files

| File | |
| --- | --- |
| `engine.m`, `kernels.metal` | the engine and its GPU code |
| `one_thread.c` | runs the threads of antirez's programs as tasks on one thread |
| `ds4_agent.c`, `ds4_server.c`, `ds4_cli.c`, … | antirez/ds4 at `18495dcc` with the options above |
| `ds4_batch.h`, `hands.c`, `names.py`, `sheet.py`, `look.js`, `says.sh`, `values.py`, `values.mjs` | `--batch on` |
| `trash_rm.c` | the `rm` that moves files to the Trash |
| `setup.py`, `MANIFEST` | the files of the model, their sizes and SHA-256 |
| `licenses/` | Apache 2.0, and the licence of the `/blackfrost` factors |
