<p align="center">
  <img src="m1max/pictures/top.webp" width="100%" alt="A whale of glass swims out of a MacBook. DeepSeek V4.1 Flash 1214: 263 GB on disk, 64 GB of RAM. Writes 40 to 45 tokens a second, reads 250 tokens a second, fixed 13 of 15 bugs (the full model: 14), 200,000 tokens of context.">
</p>

# ds4-m1

**A very large AI model that works on your code, on a Mac with 64 GB of memory.** The model is DeepSeek V4.1 Flash 1214 with 552 billion parameters. You talk to the model in the terminal, or use it from Claude Code, Codex and OpenCode. After the download everything works offline.

| | |
| --- | --- |
| **Fixes bugs** | 13 of 15 new bug reports from open-source projects. The full-size model fixed 14 of 15. |
| **Speed** | writes 40–45 tokens per second, reads about 250 tokens per second |
| **Context** | 200,000 tokens, several hundred pages of text or code |
| **Endless loops** | The model left 9 of 10 recorded endless loops by itself. |

## Start

**You need** a Mac with an M1 Max and 64 GB of memory, macOS 27, 270 GB of free disk space, and Apple's command line tools (`xcode-select --install`). Other Macs have not been tried.

**Install:**

```sh
git clone https://github.com/ivp5/ds4-m1.git
cd ds4-m1
make deepseek-setup
```

The setup downloads 260 GB. An interrupted download continues where it stopped.

**Start the agent** in the folder of your project:

```sh
~/ds4-m1/m1max/ds4-agent --ctx 200000
```

Say what you want in plain words, for example: *"The export button does nothing when the list is empty. Please fix it."*

**Start the server** for [Claude Code, Codex, OpenCode](m1max/README.md#clients) or your own programs:

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 200000
```

**Update to a new version:** `git pull`, then `make deepseek-setup`.

## How good is this version?

To fit into 64 GB, the model had to be made smaller. We compared the small version on a Mac with the full-size model in the cloud ([OpenCode Go](https://opencode.ai/go)):

<p align="center">
  <img src="m1max/pictures/evals.webp" width="100%" alt="New bug reports fixed: this version 13 of 15, full model 14 of 15. Rules kept after 56,000 tokens: this version 196 of 198, full model 197 of 198. Unusual instructions followed: this version 112 of 118, full model 122 of 130.">
</p>

- **Bug reports:** 15 real bugs from open-source projects that neither model had been tried on before. Every report described the problem in a few sentences. Tests written by the project's authors decided whether a bug was fixed.
- **Rules in a long chat:** 20 rules at the start, then 56,000 tokens of other text, then a coding request. In ten such chats this version kept 196 of 198 rules, the full model 197 of 198.
- **Time per bug report, on average:** this version on a Mac 4 minutes, the full model in the cloud 2 minutes.
- **Amount of text:** the full model wrote about 1.3 times as much as this version per bug report.

## How does this version compare with other small versions?

**Among the versions for 64 GB of memory, this version is the closest to the full model.** The numbers come from the public [QuantMark](https://github.com/kindlingai/quantmark) test.

<p align="center">
  <img src="m1max/pictures/compare.webp" width="100%" alt="How often a version picks the next word that the full model would pick. Versions for 64 GB: this version 86%, Unsloth UD-IQ1_M 85%, Unsloth UD-IQ1_S 82%. Versions for 92 to 128 GB: Unsloth UD-Q2_K_XL 90%, Unsloth UD-IQ2_XXS 87%, SAGE REXL3 1.55 82%. Versions for 190 GB and more: SAGE REXL3 2.84 92%, FITQ2 2.60 91%.">
</p>

**Choose this version** if you have a Mac with 64 GB. This version is

- closer to the full model than 15 of the 17 other versions of similar or smaller size, SAGE REXL3 1.55 for 128 GB included
- proven at work: 13 of 15 real bugs fixed, only one fewer than the full model
- complete: one command installs the model, a coding agent and a server

**Choose another version** if you have

- **190 GB of GPU memory or more:** [FITQ2](https://huggingface.co/Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw) and [SAGE REXL3 2.84](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw) are closer to the full model.
- **a PC or another Mac:** the versions of [Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) run with llama.cpp on Windows, Linux and macOS.
- **an M5 Mac with 64 GB:** [MacSeek](https://github.com/ideateam/MacSeek) was made for the M5 Pro and reads about twice as fast there as this version on an M1 Max. This version writes faster: about 35 tokens per second while the model thinks. MacSeek names about 26.

[How everything was measured](m1max/README.md#quality)

## Good to know

- Say what result you expect. When a request can mean two things, the model guesses.
- Close other large programs. More free memory makes the model faster and better.
- Run the agent or the server, not both at once.
- Check the model's work, as with any AI.

<details>
<summary><b>Options</b></summary>

| Option | Default | What the option does |
| --- | --- | --- |
| `--ctx N` | 100,000 (server: 32,768) | sets how many tokens a conversation can hold |
| `--think-level N` | 50 | sets how long the model thinks, from 1 to 100; `/think N` changes the level while the agent runs |
| `--skip-negligible` | on | leaves out the parts of the model that hardly matter, which doubles the speed |
| `--trash` | on | moves files that the model deletes to the Trash |
| `/vision` | on | lets the model look at a picture when you name the file |
| `--keep-experts` | off | keeps the model in memory after you quit, so that the next start is faster |
| `--batched-session N` | 1 | lets the server hold [several conversations at once](m1max/README.md#several-conversations) |
| `--batch` | off | makes the model write one script per step instead of single commands ([experimental](m1max/README.md#--batch-on)) |
| `/defused`, `/blackfrost` | off | are meant to make the model decline less often ([experimental](m1max/README.md#defused-and-blackfrost)) |
| `--inside` | off | writes a log of the engine to `~/.ds4/inside.log` |

`/help` lists all commands of the agent. Ctrl+C stops the model.
</details>

## New

**31 December 2026**

- **Faster by default:** the model thinks a little less. Bugs are fixed as often as before, in about 30% less time.
- **Free memory is used at once:** when you close a large program, the model gets faster and better.
- **Closer to the full model:** the beginning of every conversation is read with all parts of the model.
- **Long conversations:** when the context is full, the pause is over a minute shorter than before.

[All changes](m1max/CHANGES.md)

## What is in this repository

| Folder | Content |
| --- | --- |
| `m1max/` | the program described on this page |
| `antirez/` | [antirez/ds4](https://github.com/antirez/ds4), commit `18495dcc`, unchanged. The agent, the server and the command line of `m1max/` come from antirez/ds4. |

Presets for two older models, DeepSeek V4.1 Flash 1017 and Tencent Hy4-flash, are on the branch [1017-hy4](https://github.com/ivp5/ds4-m1/tree/1017-hy4).
