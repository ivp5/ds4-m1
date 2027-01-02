# Details

[Speed](#speed) · [Quality](#quality) · [Loops](#loops) · [How the model fits in 64 GB](#how-the-model-fits-in-64-gb) · [Clients](#clients) · [Several conversations](#several-conversations) · [--batch on](#--batch-on) · [/defused and /blackfrost](#defused-and-blackfrost) · [Memory](#memory) · [Setup](#setup) · [Files](#files)

First visit? Start with the [front page](../README.md). All changes by date: [CHANGES.md](CHANGES.md).

## Speed

Measured in whole coding sessions on an M1 Max with 64 GB, December 2026 and January 2027:

| What the model does | Tokens per second |
| --- | --- |
| writes, average of a session | 40–45 |
| writes its thoughts | 34–38 |
| writes commands and code changes | 40–50 |
| writes answers to you | 41–46 |
| reads files and command output | about 450 |
| reads other text, 12,500 tokens | about 285 |

- **Long conversations:** after 90,000 tokens the model writes almost as fast as at the start of a conversation. 90,000 tokens is the longest conversation in which we measured the speed.
- **One million tokens:** we filled the memory of a conversation with 980,000 tokens (one source file, repeated). The model still found six code words and named them in the right order, three of them from the first 2,000 tokens. The model wrote about 30% slower than with 20,000 tokens and needed 1.8 times as long to read.
- **What is left out:** the model consists of 15,360 parts, called experts. The engine leaves out experts that hardly matter for the next word. For files and command output the engine leaves out more, because most of that text is only looked up later. The option `--skip-negligible off` uses every expert and halves the writing speed.

## Quality

### Bug fixing

Two models got 32 reports about real bugs in open-source projects. The authors fixed the bugs after the release of the model, so neither model could know the answers. Every report described the problem in a few sentences, for example: *"When a Markdown file was saved as UTF-8 with a byte order mark, the command line tool shows its first heading as a paragraph with an invisible character in front. […] The tool should drop one such mark at the very beginning."* Both models worked in the ds4 coding agent, each with its default settings, and had one attempt per report. A bug counts as fixed when the tests written by the project's authors pass. Neither model saw those tests.

| | This version on a 64 GB Mac | Full model through OpenCode Go |
| --- | --- | --- |
| Bugs fixed | **27 of 32** | **29 of 32** |

- **Time per report, on average:** this version on a Mac 3.4 minutes, the full model in the cloud 3.7 minutes. The limit was 10 minutes. This version ran out of time on three reports, the full model on one.
- **Amount of text:** the full model wrote about 2.6 times as much as this version per report.
- **How sure is the result?** 32 reports show large differences only. A repeated test could easily end with two bugs more or fewer for either model. We had used 15 of the 32 reports to choose the starting level of thinking for this version (level 25): 14 of these 15 were fixed, and 13 of the 17 reports that came later.

### Rules in a long conversation

A conversation started with 20 rules about how to answer. Then came 56,000 tokens of other text, then a coding request. We did this ten times with ten different requests. A program checked every answer against every rule that applied.

| | This version on a 64 GB Mac | Full model through OpenCode Go |
| --- | --- | --- |
| Rules kept | **196 of 198** | **197 of 198** |

### Unusual instructions

We asked questions with a rule that goes against habit, in the middle of a coding session. This version followed the rule in 112 of 118 answers. The full model followed the rule in 122 of 130 answers.

### Distance to the full model

The public [QuantMark](https://github.com/kindlingai/quantmark) test has 70 texts with 71,874 tokens. The test counts how often a small version and the full model agree on the most likely next token.

| Version | Memory named by the maker | Agreement with the full model |
| --- | --- | --- |
| **This version** | **64 GB** | **85.6%** |
| [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 64 GB | 84.6% |
| [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 64 GB | 81.6% |
| [Unsloth UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 92 GB | 89.7% |
| [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 92 GB | 87.2% |
| [SAGE REXL3 1.55](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | 128 GB | 82.2% |
| [EXLR8 K2](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | 145 GB of weights | 87.4% |
| [FITQ2 2.60](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) | 189 GB on the GPU | 91.2% |
| [SAGE REXL3 2.84](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw) | two machines with 128 GB each | 91.6% |

<details>
<summary><b>All tested versions of similar or smaller size</b></summary>

| Version | Weights without the Engram table | Agreement with the full model |
| --- | --- | --- |
| [EXLR8 K2](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | 145 GB | 87.4% |
| [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 165 GB | 87.2% |
| **This version** | 145 GB | **85.6%** |
| [Project Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | 149 GB | 84.9% |
| [Xylolabs 256GB](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | 159 GB | 84.7% |
| [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 140 GB | 84.6% |
| [magnitudedev IQ2_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | 138 GB | 84.1% |
| [ISTA-DASLab GSQ-RCO IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 139 GB | 82.9% |
| [AtomicChat AD-IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | 151 GB | 82.8% |
| [SAGE REXL3 1.55](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | 117 GB | 82.2% |
| [AtomicChat GSQ-RCO IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 138 GB | 82.0% |
| [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | 122 GB | 81.6% |
| [kaitchup dondon IQ1_S](https://huggingface.co/kaitchup/DeepSeek-V4.1-Flash-1214-dondon-GGUF) | 121 GB | 80.3% |
| [ISTA-DASLab GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 121 GB | 79.8% |
| [Project Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | 117 GB | 79.7% |
| [Mia-AiLab EXL3 1.55](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | 116 GB | 79.7% |
| [AtomicChat GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 121 GB | 79.4% |
| [ISTA-DASLab GSQ-RCO IQ1_S](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 104 GB | 75.1% |

EXLR8 K2 needs 145 GB of GPU memory. Unsloth names 92 GB of memory for UD-IQ2_XXS.

</details>

- **This version** was measured by us on an M1 Max with 64 GB. The program wrote the texts as in normal use: most experts on the SSD, unimportant experts left out.
- **All other versions** were measured by QuantMark or by their makers with the whole model in memory. The numbers come from the [published results](https://github.com/kindlingai/quantmark/tree/main/public_receipts).

### Long texts

We hid six code words in a text of 168,000 tokens. This version found all six code words and named them in the right order.

### Weak points

- **The model does not ask back.** When a request can mean two things, the model guesses. Say what result you expect.
- **Only one machine was tested:** an M1 Max with 64 GB.

## Loops

AI models sometimes repeat a passage forever. Every repetition makes the next repetition more likely, and even the full model cannot stop by itself. Two changes in the computation work against endless loops:

- **Repetitions do not count as evidence.** Once a passage goes round, the model no longer sees the older copies of the passage.
- **Every round makes leaving more likely.** The more often a passage has been repeated, the more likely the model goes on with something else.

The engine never cuts an answer off and never inserts text. How well this works:

- **In normal work:** no endless loop in more than 400 recorded test sessions with 1.3 million generated tokens.
- **In a harder test:** we took ten endless loops from earlier versions, started the model inside each loop and let it write 700 more tokens. The model left seven loops. In three loops the model kept repeating itself with small changes.
- **When you want a repetition,** such as a long list of equal numbers, the model repeats the text exactly: eight times out of eight in our test.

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
- **How long the model thinks:** your program can send `reasoning_effort` with a number from 1 to 100, or with `low` (50), `high` (75) or `max` (100). A request without `reasoning_effort` gets level 25, like in the agent. Lower levels are faster.
- **Temperature:** while the model thinks, the server uses temperature 1, whatever a program asks for, like DeepSeek's own API. Without thinking the program's number counts.
- **JSON answers:** a chat request with `response_format` of type `json_object` or `json_schema` gets JSON. The server writes the requested form into the model's instructions in the words the model was trained with. In our test 8 of 8 answers were plain JSON, and 4 of 4 had exactly the fields of the schema. The server does not force the form with a grammar, so a program should still check the answer.
- **Repeated text:** the server reads a text only once. A repeated request, or a new question about a text the server has already read, is answered at once.
- **Subagents, titles, a second window:** when another request needs the place of a long conversation, the server keeps the long one on the SSD. The next answer in the long conversation starts after about 1 second, also after a restart of the server. The conversations lie in `~/.ds4/server-kv`, 4 GB at most. `--kv-disk-dir off` turns this off.
- **New conversations:** what every conversation of a program begins with (instructions, tools, the rules of your project) is read once and kept. From the third conversation on the server reads only your own words.
- **`--tool-advice` (on by default)** adds one sentence to the tool list of your program: call a tool only when the tool is wanted and the inputs are known. With that sentence the model decided right in 16 of 18 cases, without that sentence in 12 of 18 cases.

## Several conversations

Without an option the server works on one request at a time. With `--batched-session N` the server writes the answers of N conversations at the same time:

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --batched-session 2
```

- **Separate:** every conversation has a memory of its own. No conversation changes the answers of another conversation.
- **Speed of all conversations together,** with short texts: 39 tokens per second for two conversations, 46 for four, 53 for six.
- **Memory:** every additional conversation takes 0.1 GB at the start and 0.4 GB when it has grown to 100,000 tokens.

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

- **Free memory is used:** the engine takes free memory while it works, and keeps it locked during a pause, so that macOS does not compress it. As soon as macOS starts to compress the memory of any program, the engine gives memory back step by step, during work and during a pause. When memory is very short, the engine waits up to 15 minutes and keeps your conversation.
- **Exit codes:** 75 means that the engine already runs in another window. 76 means that the Mac was running out of memory. 77 means that there is too little memory to start.
- **To keep more memory free for other programs,** start with `--ssd-streaming-cache-experts 3000`. The engine then keeps 3,000 of the 15,360 experts in memory instead of up to 4,500. That is about 13 GB less, and the model writes about 3% slower.
- **Graphics memory:** on a Mac with 64 GB, macOS lets the graphics chip hold about 48 GB. The engine leaves 5 GB of that for the windows of other programs. Nobody has to raise this limit, as an earlier version of this page advised. A restart of the Mac brings the normal limit back.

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
