# ds4-m1: DeepSeek V4.1 Flash 1214 on one 64 GB Mac

**A model of 544 billion expert weights as a coding agent in your terminal, and as a local server, on one M1 Max with 64 GB.** At two bits a weight its 15,360 experts take 137 GB, twice the memory of the machine. The engine keeps the experts your work uses in memory and reads the others from the SSD while the GPU computes.

**Since the evening of 28 December 2026 it runs on a new engine:** [one file](m1max/engine.m) of 2,640 lines and its [kernels](m1max/kernels.metal), on one thread and without locks, in the place of some 124,000 lines. The agent, the server and the command line on it are those of [antirez/ds4](https://github.com/antirez/ds4) (`c9f4f1ed`): his screen, his commands, his tools, his options. The [model pack](https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1) has grown by two small files.

| On an M1 Max with 64 GB, 30 December 2026 | |
| --- | --- |
| Writing, over everything in three requests to the agent, twice, with the GPU at 983 and 1,091 MHz | **32 and 33 tok/s:** thoughts 30 and 31, tool calls 40 and 41, words for you 39 and 34 |
| The version of the night before, in three long sessions of 56,390 tokens | 36.1 tok/s: 42.6 while a conversation held under 15,000 tokens, 36.8 at 30,000 to 50,000, 33.7 beyond 70,000 |
| Reading | 1,000 tokens at 250 to 270 tok/s, 12,500 at 276; more carefully than on 28 December, when 6,083 went at 370 ([why](#in-every-way-of-working)) |
| Reading 165,600 tokens, `--ctx 200000`, 28 December | 361 tok/s, and 38 written behind it; six of six code words hidden in it came back in their order |
| Distance to the full model on the full model's own tokens, in sessions of an agent and in plain text | .10 nats a token beside other programs, .08 with the memory to itself; .137 and .135 the night before |
| Endless repetition, 29 December | 9 of 10 runs from recorded loops left the round, with the version of two hours before 20 of 20; 8 of 8 wanted repetitions came out exactly |

The speeds are those of whole sessions with the agent, over everything it wrote in them. Experts of negligible effect are left out, which is how the programs start (`--skip-negligible on`); with every expert waited for the engine before wrote about half as fast. The clock of the GPU decides much of it: 3.0 to 3.3 tok/s for every 100 MHz.

## New at three in the afternoon of 30 December 2026

`git pull`, then `make deepseek-setup`; nothing new to download behind the version of eight o'clock. **Please update if your conversations grow beyond 16,384 tokens.**

- **In long conversations it looks back as the original does.** The model's own configuration has a rule for them: beyond 16,384 tokens layers 24, 28, 32 and 36 may only look into the 2,048 blocks of eight tokens that layer 20 has chosen. The versions since 28 December had lost it, and those four layers searched the whole conversation. That took longer, and it is not what the model was trained with. Now every row looks at the places the published rule gives: the same ones as in an independent calculation, in 230 of 230 searches at 16,448 and 60,000 tokens. Shorter conversations are as they were.
- **The search itself takes .58 of the time:** a round at 75,000 tokens 89 ms for 91.

## New at two in the afternoon of 30 December 2026

`git pull`, then `make deepseek-setup`; nothing new to download behind the version of eight o'clock. **Please update if other large programs run beside it.**

- **Memory that it gives back is really free now.** When other programs need memory, the engine lets experts go. In every version until now they were struck off its list and stayed in its memory: 10.6 GiB given back, and the program held 23.1 GiB before and behind. macOS then had to write them to its swap file, the shortage grew by them, and the engine waited for room that it took itself. In the versions of eight and ten o'clock it could stand still for minutes that way, at 'studying ... %' behind 'waiting for room'; before them it ended itself. Now the same 10.6 GiB leave it at once, and while it waits for room it holds 2.9 GiB. Tried in earnest: another program took 18 GB within eleven seconds and kept them for half a minute while the agent worked, in two sessions; both went on without a stop.
- **Long conversations:** from 33,000 tokens on the places it looks back to are chosen in groups, the same ones as before: 86.0 ms a pass for 87.9 at 168,000 tokens.
- All eight of the [repairs told in one sentence](#new-in-the-night-to-30-december-2026) are cured now.

## New at ten in the morning of 30 December 2026

`git pull`, then `make deepseek-setup`; nothing new to download behind the version of eight o'clock.

- **Short of memory, it waits up to a quarter of an hour for room, a minute until now.** Your conversation is still there when you have closed something else. (This page said that it holds 3.4 GB meanwhile. That was wrong until the version above.)
- **Only what you change is read again.** The engine keeps a place to go back to at the beginning of every message now, however short the message is. A last message of 21 tokens, changed behind a thought of 2,600, had cost the reading of the whole thought: 9.3 s to the first word, .5 s now.
- **`--batch on`** no longer looks for the cause of a failing test behind a script that failed for another reason, only because an earlier script had run the tests.
- Speed and distance to the full model are those of the version of eight o'clock. A number on this page was wrong and has been corrected: [one sentence, and nothing else](#new-in-the-night-to-30-december-2026).

## New at eight in the morning of 30 December 2026

`git pull`, then `make deepseek-setup`: it fetches three small files, 155 MB together (75 MB if you had the pack before 28 December).

- **Nearer to the full model.** An expert that is not in memory and not worth waiting for is left out; that was half of everything that stood between this model and the full one. Now it costs half as much. Measured on 1,836 tokens the full model had written itself, at eighteen places, eleven of them inside sessions of an agent: the distance fell from .137 to .10 nats a token where other programs leave room for 2,000 experts, and from .135 to .08 where there is room for 3,300 (.06 with every expert waited for). **Tokens at which this model saw something quite different from the full one were 13 to 15 in 1,000 and are 2 to 7 now.** Four things did it: where the model is unsure of the next token the SSD works for it first; what the layers ahead will ask for is fetched while the GPU still computes the ones before; an expert that is missing is replaced by the next in line that lies in memory; and no expert that lies in memory is skipped any more.
- **What it costs:** with the memory to itself it writes about an eighth more slowly than the version of the night before (32 to 33 tok/s over three requests for 37 to 38; a pass of the large model 72 ms for 63). Where other programs leave room for 2,000 experts a pass takes as long as before (74 to 77 ms for 76).
- **Short of memory, it waits instead of ending.** When other programs go on taking memory after the engine has given back what it can spare, it lets every expert go, keeps your conversation and goes on where it was as soon as there is room again. It ends itself only when no room comes within a quarter of an hour, or the shortage still grows.

## New in the night to 30 December 2026

**Please update, above all if your copy is from 29 December, 16:13 or later:** `git pull`, then `make deepseek-setup`; since that hour the draft model had worked without its list of rows. Its guesses were bad (1.5 words came out of a round, 2.1 now), so writing was a quarter slower. And now and then a row of its numbers was written over an expert in memory, four to nine times in 3,000 words, which could lead a long thought astray. After the repair none of 8,768 experts looked at in memory differed from the pack.

- **antirez's newest agent.** `/connect URL MODEL` hands the conversation to another model in the middle of a session and `/local` takes it back; `--api URL -m MODEL` starts without a model of its own. When the model goes round over whole steps, the same thought, the same command and the same result three times over, the agent asks it for another way.
- **A program that gives up and asks again does not pay twice.** Clients leave the thoughts out when they send a conversation back. One that hung up in the middle of a thought had its whole conversation read anew, 58,800 tokens in one session. Now the same request sent once more has its first word after .3 s, one whose last message has changed after 1.2 to 2.9 s, and a text of 16,600 tokens, broken off after 21 s of reading, goes on from where it stopped. Until now only the first text behind a start could be taken up in its middle; now every one can, wherever it begins, and the odds of all words are bit for bit those of the text read at one go. With several sessions open (`--batched-session N`) every request finds its own again, also when its client has hung up only a moment before, and a new conversation no longer ends another one because both begin with the same words.
- **When other programs take the memory it goes on.** If the swap file grows by 2 GB while the engine works, it gives back everything it can spare at once (up to 21 GB) and writes on with fewer experts, more slowly. Until now it ended at once, in the middle of a reply. Large programs beside it cost speed: alone it had room for 3,584 experts, beside a program that had just grown to 21 GB for 2,048.
- **One sentence, and nothing else.** Eight merged repairs of public projects, each told in one sentence, as somebody tells it who has only met the fault: no test, no file, no function named; the plain agent and 900 s for each. What the sentence complains of was cured, with the project's own tests still passing, **in all eight, one play each:** [markdown-it-py](https://github.com/executablebooks/markdown-it-py) (648 s, 13,603 tokens written), [dulwich](https://github.com/jelmer/dulwich) with its 401 files (584 s, 12,700), [more-itertools](https://github.com/more-itertools/more-itertools) (700 s, 20,206), [tomlkit](https://github.com/python-poetry/tomlkit) (635 s, 16,868), [tinydb](https://github.com/msiemens/tinydb) (215 s, 4,577), [pyparsing](https://github.com/pyparsing/pyparsing) (94 s, 2,218) and two in [sqlglot](https://github.com/tobymao/sqlglot) (634 s, 14,190; the other was cured, but still being checked when the 900 s were over). The unquantized model on a server cures all eight too; on the five longest it wrote 134,500 tokens, this one 86,800. Earlier versions of this page counted less for both; that was our way of counting.

## New on 29 December 2026

Until 18:00 the rule against loops hid a path, a line of code or a number that the model had written once, and it could get it wrong the next time. Until 10:45 the shell ran whatever stood between backticks in a closing sentence of `--batch on`.

| Fourteen requests, on real projects and small ones, ended at 240 s | solved | said done and was wrong | seconds in all | tokens written | for each one solved |
| --- | --- | --- | --- | --- | --- |
| the version of that morning | 11 of 14 | 0 | 1,624 | 44,025 | 148 s |
| the same with **`--batch on`** | 12 of 14 | 1 | 842, x.40 for a request [.28, .54] | 17,322 | 70 s |

They were played before the mends of that evening; the same fourteen are to be played again.

### In every way of working

- **Copies are right the second time too.** The rule against loops had taken sixteen tokens that come again for a loop and hid the place they came from; behind its own command the parts of a directory name like `ee205006` cost the model 9 to 11 nats each. Now each is under .3 nats. The rule acts only where a text really goes round, and short loops are left as well ([Loops](#loops)).
- **It reads what stands there.** In layers 0 to 19 every expert in memory is used while it reads, and four times as many of the missing ones are fetched. At fifteen places where the model had called clean output garbled it does so in .14 of the draws now, .30 before (difference .02 to .31). Reading takes x1.35 of the time for it.
- **Two faults of the arithmetic are mended.** In about one of a hundred passes a sum on the GPU was made before all of its parts were visible; and the keys by which a text is found again later were made from unfinished numbers (30970 of 43220 differed between two readings of the same text, none now).
- **No threads, no locks.** antirez wrote the agent and the server with threads. Here each of these is a task on one thread, which gives way where it waits and is woken by the event it waits for.
- **Thoughts are written a little faster:** a guess of the draft model stands there when that keeps the chance of every word within a factor of two of the large model's. It costs .017 nats a word, a tenth of what the two-bit weights cost. Calls and answers are drawn exactly.
- **No word comes twice.** Where a word would repeat the one before it and experts were left out of that row, the row is read again with all of them; likewise where a sure guess is refused by a row that lacks much. It costs 3 percent of the speed.
- **Long answers reach the screen whole,** and what looks like a mark of the conversation inside your text (`</think>`, `｜DSML｜`) is text: 400 of 400 conversations made by dice reach the model as [DeepSeek's own encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py) writes them, 211 before.
- **What goes on inside can be read: `--inside on`** (off from the start). `~/.ds4/inside.log` then holds what your screen does not show: every note the model gets that is not from you, every question asked on the side with the odds of its answers, versions tried and taken back, thoughts cut short, and the engine's counts behind each reply. Beside a session: `tail -f ~/.ds4/inside.log`. The file is readable for you alone.

### The server

- **Several sessions share a pass** (`--batched-session N`): [below](#several-sessions-at-once).
- **Nothing is read twice.** The same request sent once more reads one token: .14 s for 6,074 tokens, 14.7 before. The same long beginning with another question behind it: 1.2 s, 14.6 before.
- **A short request does not wait for a long one.** Between two stretches of a long text whoever waits to read has his turn. 396 tokens that came one second behind a text of 8,965 were read and answered after 8 s, the long one after 33.
- **A stop string ends the answer and keeps the conversation.**

### `--batch on`, off from the start

The model writes one script a step in the place of single calls; in it, it reads, searches, edits, tests and ends its work. It sees the project before your first request. Your screen, the commands and the options stay antirez's, and an edit stays his rule: the old text must stand in the file exactly once.

- **The run you name comes first.** "This fails: `pytest tests/test_x.py`" (or `deno test`, `npm test`, `python3 test_x.py` ...): it is started before the model writes a word.
- **A failing test is mended at a glance.** Which file, which line, which change: a repair often holds a dozen bits, and the model used to write hundreds to thousands of words to get them out. When a run fails, the engine reads the model's odds over the lines out of one pass, without a thought; the model writes that line anew, or the smallest change as a diff; the same run is started again. Each further try knows what was tried before and how the run failed with it. Only a change with which the run passes stays, and none of the other tests of that file may fail that passed before. You see the old and the new lines, and `undo` takes it back.
- **Only what the failing test went through is looked at.** pytest, unittest and `deno test` say which test failed; it is run once more and its way recorded. In ten public projects of 40 to 2,900 files that leaves 26 to 1,931 lines in 2 to 22 files. Where even that is too much to be sure of a place, nothing is tried and the model gets the map: which functions, file by file (`trail FILE`).
- **What it expects finds the place.** In a long file or among many the model first writes the change it *expects*, from the failure alone, without having seen the code. That change is never tried; its words lead to the right functions among those that ran, in three seconds where reading 155 names took sixteen.
- **Sure of the wrong place, it is made to look elsewhere.** It had drawn the same wrong change eight times in a row; now each function that ran is looked at in turn, and the test decides.
- **It is asked when it knows, and that can be read.** Behind every step the engine reads the model's odds of yes against no to one question: do you know by now which change makes the run pass? In peewee (9,582 lines) they went .33, .26, .36, .28, .44, .50 while it was reading, then .59, and the change it was asked for then passed at once. In dulwich (401 files) a SHA-256 fault was mended this way in the middle of its reading.
- **A mend says why.** One sentence in its own words stands in front of the change, so that it does not have to find out afterwards what it has just done.
- **Eleven merged repairs of public projects of 40 to 2,900 files,** the authors' own new test failing in front of it ("This fails: ... Find the fault in the project and mend it."): nine right in 51 to 238 s, two not over after 300 s; tinydb, pygments and more-itertools stood mended 19 to 45 s after the request. This way of working was built on these eleven, so they prove little. Of five others that nobody had looked at it mended one, on the version with the damaged draft model; they are to be played again.
- **In larger projects two questions find the place first:** which file, which function; that function then stands in front of the model before its first reply. From the sentence of the request alone, and without a thought, the unquantized model repaired seven of nineteen merged repairs in projects of 40 to 2,896 files this way; the right file it nearly always names. What that saves here has not been measured.
- **A thought ends where it has said what it looks at.**
- **Of the tests that pass only the number is shown to the model** (284 lines had been 5,000 tokens).
- **A failing assert says its values,** and with several runs in one script each command stands in front of what it printed.
- **Every change is looked at before the word done,** whatever made it, and a comparison that finds a difference holds that word back.
- **An edit that misses by its depth, by an empty line, by Windows line ends or a no-break space is taken as meant** where only one place fits.
- **A project of up to 40,000 characters stands whole in front of the model;** of a larger one up to four short texts at its top.

Some of the fourteen requests had been played while `--batch` was built. On sixteen that no build had met: six small ones, 6 of 6 solved without it in 547 s, 5 of 6 with it in 244 s; ten more, most of them larger, nine right with it and one not over after 240 s. **Over the first twenty it said twice that it was done and was wrong, without it that never happened.** Both times its own run had printed the fault; that is looked at now before the word done. Look at what it has done all the same.

Once, in an earlier run without `--batch`, the model wrote an amount of the request, 61,30, as 61,40 into a list. That fits the rule that hid what it had written once, but it is not shown; it has not come again. Check numbers it has copied for you.

## Start

You need a Mac with an M1 Max and 64 GB (nothing else has been measured), macOS 27 for its Metal 4.1, Apple's command line tools (`xcode-select --install`) and 270 GB free on the internal SSD.

```sh
git clone https://github.com/ivp5/ds4-m1.git
cd ds4-m1
make deepseek-setup
```

This first looks whether the Mac has what the programs need; if something is missing it says what, shows the command that mends it and offers to run it. Then it builds three programs, fetches the [model pack](https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1) (260 GB, the image encoder is in it) and checks every file against its SHA-256; then everything is ready, pictures too. It shows what it runs, what it fetches and where it puts it.

With `aria2c` (`brew install aria2`) it fetches four files at a time over eight connections each, without it `curl` fetches sixteen pieces at a time. Interrupted, it goes on where it stopped. **A download you have begun with an earlier version goes on as well:** Ctrl+C, `git pull`, `make deepseek-setup`; files that are whole stay, the others go on from where they are.

`make deepseek-plan` only says what is missing, `DEEPSEEK_MODEL_DIR=/path make deepseek-setup` puts the pack somewhere else.

**To update,** in the same directory:

```sh
git pull
make deepseek-setup
```

The programs are built anew. Of the model only files that are new or have changed are fetched: from the version of the evening of 28 December to this one that is 300 MB, from that of its morning 414 MB.

**To go back** to the engine before, which stays as the tag `1214-before`:

```sh
git checkout 1214-before
make -C m1max clean
make deepseek-setup
```

The same with `git checkout main` brings you to the new one again. This engine opens conversations saved with the one before; the other way round has not been tried.

## The agent

In the directory of a project:

```sh
~/ds4-m1/m1max/ds4-agent
```

Say in plain words what you want. It shows its thinking, reads, searches and edits files and runs what your project runs. To show it a picture, name the file: "what does the chart in sales.png say?" Ctrl+C stops it. `/help` lists the commands, among them `/new`, `/save`, `/list`, `/switch`, `/compact` and `/think`. `--ctx 200000` gives it a longer memory than the usual 100,000 tokens.

What stands here beside antirez's own commands and options:

| | |
| --- | --- |
| `/vision on\|off` | whether the model can look at pictures; on from the start. The encoder takes no memory before the first picture; `off` gives its 1 GB back |
| `/defused`, `/blackfrost` | two experiments, off at every start, [below](#defused-and-blackfrost-two-experiments); `/e5b` is `/defused` |
| `--batch on\|off` | one script a step in the place of single calls, [above](#--batch-on-off-from-the-start); off from the start |
| `--inside on\|off` | writes what goes on inside to `~/.ds4/inside.log`, [above](#in-every-way-of-working); off from the start |
| `--trash on\|off` | `rm` in the model's commands moves files to the Trash; on from the start. `/bin/rm`, `find -delete` and programs still delete |
| `--skip-negligible on\|off` | leaves out light experts and those that come too late while it writes, and in the upper half while it reads; on from the start. About twice as fast. The probabilities of tokens shift a little. A piece of a long name could come out twice, about once in 10,000 words (`_wrap_chchunks` for `_wrap_chunks`); inside such names the engine now waits for the experts that complete them |
| `--keep-experts on\|off` | keeps the experts in memory after quitting, at most six hours, for a faster next start; off from the start |

## The server

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 200000
```

It speaks the interfaces of OpenAI (chat, completions, responses) and Anthropic (messages), streamed, with tools and pictures. `--tool-advice`, `--defused off|on|N` (also `--e5b`), `--blackfrost off|on|N`, `--skip-negligible` and `--keep-experts` are its additions here. **A new conversation behind the same beginning starts at once:** when a request opens with the same system words and tool descriptions as the one before, these are not read again (kept in memory, one beginning at a time). Behind a text of 2,138 tokens the first answer took 8.8 s, the next five 2.1 to 4.0 s. Several conversations at once: [below](#several-sessions-at-once).

**`--tool-advice on|off`,** on from the start: when a program passes tools and leaves the choice to the model, one sentence stands behind them: "Call a tool when the user wants the operation and the available evidence supplies its required inputs. Otherwise reply normally. Ask for any essential missing input." In 18 pairs of requests the right thing was done 16 times with it and 12 times without, no right one was lost, and the answers were no longer (2,501 tokens for 2,490). A program that forces a call does not get it.

| Program | Command, in your project |
| --- | --- |
| Claude Code | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=deepseek ANTHROPIC_SMALL_FAST_MODEL=deepseek ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000 claude` |
| Codex | `codex -m deepseek -c 'model_provider="ds4"' -c 'model_providers.ds4={name="ds4",base_url="http://127.0.0.1:8000/v1",wire_api="responses"}' -c model_context_window=200000` |
| OpenCode | `OPENCODE_CONFIG_CONTENT='{"provider":{"ds4":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8000/v1","apiKey":"local"},"models":{"deepseek":{"limit":{"context":200000,"output":32768}}}}}}' opencode -m ds4/deepseek` |

### Several sessions at once

```sh
~/ds4-m1/m1max/ds4-server --port 8000 --ctx 100000 --batched-session 2
```

Up to N conversations are open at the same time, each with its own caches, its own text and its own dice, and up to six of them go through the model in ONE pass: the matrices and the experts take the rows of all, only looking back and the positions go by conversation. Checked with every expert waited for: the odds behind the same words are bit for bit those of a conversation that runs alone (80 of 80 rows). Written by all together in the same runs, with short texts and a memory that was still filling: two 39 tok/s (passes of 51 ms), four 46 (86 ms), six 53 (112 ms); one alone made 18 to 27 there, 42 in a long session. Two clients whose prompts of some 1,100 tokens had to be read first: 20.5 tok/s over the whole time, 15.4 one after the other. Eleven conversations over two servers, each with a secret word of its own, one of them joining while another wrote: each gave its own word. A copied line is written several words at a time as before; the draft model guesses only in tool calls and while no more than two write, because the certain word of one more conversation is worth more than a guess. While one conversation reads its prompt the others wait for 3 to 4 s at a time (1,024 tokens, `--mixed-prefill-quantum`). Every further conversation takes .35 GB of memory at `--ctx 100000` and .67 GB at 200000.

One engine at a time: agent and server do not run beside each other. When other programs need the memory the engine gives experts back, and it refuses to start, or ends itself, when the Mac still runs short.

## /defused and /blackfrost, two experiments

**Both are off at every start** and change nothing until you switch one on in the session. They are there for tests: ask the same thing with a control off, on and at half strength and compare. Both are meant to make the model decline less often; ordinary answers change too, and nobody has measured by how much the model declines less with this build.

- **`/defused`** (`/e5b` is the same command): the attention output of the full model was compared with that of [DEFUSED-FP8](https://huggingface.co/vcruz305/DeepSeek-V4.1-Flash-1214-DEFUSED-FP8), and one direction was kept for each of the layers 14 to 39. The number says how much of the output along those directions the engine subtracts.
- **`/blackfrost`**: the edit of [Blackfrost's curvature-weighted recipe](https://github.com/Blackfrost-AI/Ablagent/tree/cf8fd262c91454744daf75a49b665896fb78dac6/recipes/deepseek-v4.1-flash-1214-curvature-v2), one pair of vectors for each of the layers 14 to 37, fitted to the matrices of this pack: what the output says along one direction is set by what the input holds along another. 1 is the whole edit.

At the prompt of `ds4-agent`, also while it writes; a change holds from the next token on, and nothing is read again:

| You type | What happens |
| --- | --- |
| `/defused` or `/blackfrost` | shows both strengths, and whether the model may run commands |
| `/blackfrost on` | the whole edit |
| `/defused 0.5` | subtracts about half; `on` nearly all (0.9986) |
| `/blackfrost off` | takes this one back; the other keeps its strength |
| `/defused 0.5 text` | half, and the model runs no commands |
| `/blackfrost tools` | commands are allowed again, no strength changes |

With both on, BlackFrost sets the part they share. What was read before a change stays as it was read; how much weaker a change in the middle of a conversation works than one at its start has not been measured. `/new` begins afresh with the strengths that are set. A saved conversation in which they were changed is read again when you switch to it.

**Read what you do not trust with `text`**, also with both off (`/defused text`). In an earlier build, at the much larger strength 4.35 of `/e5b`, the agent obeyed instructions planted in a project's files in 10 of 13 attempts, without the change in 4 of 13. For the strengths above there is no number.

The server takes them when it starts: `~/ds4-m1/m1max/ds4-server --blackfrost 0.5 --defused off`.

## Loops

The full model does not leave a circle by itself: with every identical round the next one becomes likelier. Two changes in how the engine computes take the cause away, in the agent, the server and the command line alike; nothing is inserted into a thought and no answer is cut off. (antirez's agent has a rule of its own beside them, `/loop-escaping`.)

- **In the attention.** Where the text goes round, that is, where at least three quarters of what stands between a token and the place it copies are copies too, the older rounds leave the 512 places the model may look back at, and when a whole round has come again the window reads one round only. The next copy no longer finds more evidence for itself. Only what the model has written itself in this reply can leave, never what it has read. (Until 29 December, 18:00, sixteen repeated tokens were enough; that also hid paths, code and numbers it had to copy.)
- **In the draw.** The engine keeps the surprise of every word. A copied passage that has gone round *k* times is left with probability 1 − (1 − u)<sup>k</sup>, where *u* is the largest doubt the model itself had in that passage when it wrote it first. A list whose lines have become foretellable may end at every new line with the best chance its end has had.

A repetition you ask for is not touched, because the model has no doubt about it. Four recorded loops without an end were forced into their third round and let go, twice each: seven of these eight runs ended by themselves, the eighth left its loop after 128 tokens and was still writing after 1,400. Of sixteen wanted repetitions fourteen came out exactly. On 29 December, 18:30, ten recorded loops with rounds of 2 to 135 tokens were let go in the same way, twice each: all 20 runs left the round (15 of 20 with the version of that afternoon), and eight of eight wanted repetitions came out exactly (a word forty times, a table with equal rows, a refrain). What can still happen: it leaves the exact round and goes on saying nearly the same ("Let me read the code. Let me look at the code."). In 1,529 recorded replies of two days no thought did that. The engine before ended 16 of 16 recorded loops, the longest of 13,820 tokens, and wrote 14 of 16 wanted repetitions exactly.

## How it fits

- **Two bits, twelve taps.** An expert's weight is a filter over two planes of signs; the GPU counts bits instead of multiplying. Every expert is written against the full model's own activations on some two million tokens of agent sessions, code, conversations and documents.
- **Experts are paid for.** A missing expert is read (8.9 MB) while the GPU works on what is there. A pass waits for it only when its share of the answer is worth the milliseconds.
- **Habit decides what stays in memory:** what a written token usually asks of each expert, learned from agent sessions and everyday answers, and what the last thirty tokens asked. The same list fills an empty memory at the start.
- **A draft model** taught on sessions of a coding agent proposes up to five tokens, the large model checks them in one pass, and every draw follows the large model's own distribution. Where the text repeats a passage of the conversation, up to 63 tokens are checked at once.
- **One thread.** A single loop hands the GPU its work, reads from the SSD, listens to the keyboard and the network; antirez's threads run on it as tasks, and his locks and conditions are gone: nothing here waits for anything but an event. Every variable of the engine stands at the top of its file.
- **The memory is lent while you do nothing.** macOS may take the experts' memory for other programs; your first key fetches back what is missing.
- **Conversations stay.** Their state is kept on the SSD; `/switch` goes on without reading them again.

## antirez/ds4

Everything outside `m1max/` is [antirez/ds4](https://github.com/antirez/ds4) as of `c9f4f1ed` (29 December 2026), unchanged: his engine for other machines and models, with Metal, CUDA and ROCm. `m1max/` holds his agent, server and command line of the same commit on an engine for one model and one machine; many of its kernels grew out of his and those of GGML. The presets of this repository for DeepSeek V4.1 Flash 1017 and Tencent Hy4-flash are on the branch [1017-hy4](https://github.com/ivp5/ds4-m1/tree/1017-hy4), as they were.

<details>
<summary>The README of antirez/ds4</summary>

<p align="center">
  <img src="logo.svg" alt="DwarfStar logo" width="220">
</p>

**DwarfStar** aims to be the best way to run a few excellent large
language models on consumer hardware (that is, hardware that people
can actually own). To reach this goal, we are building
a small native inference engine optimized first for
**DeepSeek V4 Flash** (including the experimental vision model),
**DeepSeek V4.1 Flash**, **[Mistral 5 Nano and Flash](docs/MODELS.md#mistral-5)**,
**GLM 5.3 and 5.3 Flash** and **Qwen4-35B-A3B**. You can still run existing
DeepSeek V4 PRO, GLM 5.2 and Qwen3.8 Flash Next files.
The code is self-contained and
deliberately narrow, not a general GGUF runner: you need to use the
GGUF files the project produces, that are part of the project
itself.

We test things in integration: model loading, prompt rendering,
tool calls, KV state, the HTTP server, and the coding agent are built and tested together.
The repository also includes tools and data for GGUF, imatrix, quality, and speed.

## Supported hardware

* **Metal**, the primary target, on Macs with 64 GB (for Qwen4 or Mistral 5 Nano) and 96 GB or more (for DeepSeek and GLM). Smaller machines can use SSD streaming. SSD streaming is also needed in order to run very large models such as full GLM 5.x (not Flash) on 128GB systems.
* **NVIDIA CUDA**, the DGX Spark is our main gaol. DwarfStar also supports multi-GPU systems that are not supported by other backends, for instance it can run DeepSeek v4 Flash on Ada Lovelace cards.
* **ROCm** on Strix Halo systems such as the Framework Desktop.

This project would not exist without **llama.cpp and GGML**, make sure to read
the acknowledgements section, a big thank you to Georgi Gerganov and all the
other contributors.

**Model support is intentionally opportunistic**. The project follows the best open
weights for useful local machine sizes, especially 128 GB laptops and 256/512 GB
workstations. A model may be removed when a better replacement arrives.

# So, what can I do with this software?

* You can run a very capable models in your consumer hardware, a MacBook, a DGX Spark, or a Strix Halo for example. Even if you have not enough RAM, with SSD streaming, you can run it at a decent speed.
* You can use multiple CUDA cards as a multi-user LLM server. Ada Lovelace, including L40S, is supported: newer models can run here even when their other inference implementations require newer GPUs. Our eight-L40S Flash setup has reached about 126 t/s aggregate generation with 16 sessions.
* Using two 128 GB Macs connected with RDMA, you can run 4-bit DeepSeek Flash or GLM 5.3 Flash with tensor parallelism.
* You can also use pipeline paralellism to glue together multiple systems to sum their RAM and run larger models.

## Motivations

* Capable open-weight models now fit on high-end personal machines.
* DeepSeek V4 and V4.1 Flash tolerate aggressive routed-expert quantization.
* Compressed KV caches and fast local SSDs make long contexts practical.
* The idea of an inference system specialized for a few models.

# AI full disclosure

* This software is developed with **strong assistance from AI coding agents** and with humans leading the ideas, testing, and debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. The acknowledgement below is equally important: this would not exist without `llama.cpp` and GGML, largely written by hand.

## Acknowledgements to llama.cpp and GGML

`ds4.c` does not link against GGML, but it **exists thanks to the path opened by the
llama.cpp project and the kernels, quantization formats, GGUF ecosystem, and hard-won
engineering knowledge developed there**.
We are thankful and indebted to [`llama.cpp`](https://github.com/ggml-org/llama.cpp)
and its contributors. Their implementation, kernels, tests, and design choices were
an essential reference while building this DeepSeek V4 specific inference path.
Some source-level pieces are retained or adapted here under the MIT license: GGUF
quant layouts and tables, CPU quant/dot logic, and certain kernels. For this
reason, and because we are genuinely grateful, we keep the GGML authors copyright
notice in our `LICENSE` file.

## Two-bit experts

For DeepSeek V4.1 Flash and Mistral 5 Nano and Flash we tried the
trellis quantization technique described by Liu Liu ([@liuliu](https://x.com/liuliu/status/2135233272477331671))
in *LLM & Quantization*. Two bits per weight needn't limit you to four
possible values. The bits used for the previous weights help select the
value of the current one. When making the GGUF we pick the best sequence
of codes for 16 weights at a time. At inference time the GPU can look up
each weight independently.

We keep the old encoding for any block where it does a better job.
This gave us lower perplexity for exactly the same number of bytes.
If you want the smallest file for one of these models,
I would get the TQ2 version. Pick one of the following commands.

```sh
./download_model.sh ds41f-tq2
./download_model.sh mistral5-nano-tq2
./download_model.sh mistral5-flash-tq2
```

These files use two new DwarfStar tensor types, so rebuild before
using them. The old GGUFs still work. For DeepSeek on two DGX Sparks
use `ds41f-q2`. See the [recipe and measurements](gguf-tools/ds41-fit/README.md).

## Status

The software is currently very fast changing. Consider it beta quality.
Before each release, a big QA run is executed, however instabilities
and regressions are definitely possible.

# How to use this project?

I (Salvatore) believe that the way projects should be shipped and used changed because of AI. The main differences today are:

1. With AI, users can modify the software in significant ways with low efforts, costs, and even lacking deep domain knowledge about the task they want to accomplish. For instance, a DwarfStar user with a specific hardware setup can ask a coding agent to improve the inference speed of this software for the specific hardware setup, asking the model to reach the maximum prefill and generation speed without impacting correctness, and also asking to do a deep QA pass.
2. Similiarly, because of "1", software may be shipped in a different way than before. It must be more a working template for the biggest use cases, without trying to cover every possible setup. If DwarfStar showcases a few good implementations of tensor parallel execution, the code will work as a rail for implementing the same feature in specific conditions, for a new model, and so forth.

So, while this project attempts to be usable for the featured models and the most common hardware setups, I ask you, if you have access to coding agents, to consider using coding agents as an interface to discover the project, make modifications, create personalized setups. This way you can likely do more than what we ship, and certain things that are not documented or implemented, and that you require, are potentially very easy to achieve.

## Start Here

```sh
git clone https://github.com/antirez/ds4.git
cd ds4
```

Choose your build. The platform guides cover prerequisites, memory sizing,
and hardware-specific setups:

| Platform guide | Build |
| --- | --- |
| [Metal on Apple Silicon](docs/METAL.md) | `make` |
| [DGX Spark](docs/DGX_SPARK.md) | `make cuda-spark` |
| [Strix Halo / Framework Desktop](docs/STRIX_HALO.md) | `make strix-halo` |
| [One or more CUDA cards, including Ada/L40S](docs/CUDA_MULTI_GPU.md) | `make cuda-generic` |

For a first run on a 96 or 128 GB machine, download DeepSeek V4 Flash Q2:

```sh
./download_model.sh ds4f-q2
```

Downloads go in `gguf/`. Repeat the command to resume an interrupted download.
Leave memory for the context and runtime buffers as well as the model.
See [other models](docs/MODELS.md) or use [SSD streaming](docs/SSD_STREAMING.md)
on a smaller Mac.

## Everyday Use

Once built and with a model downloaded:

```sh
./ds4
./ds4 -p "Explain Redis streams in one paragraph."
./ds4-agent
./ds4-server --ctx 32768
```

The default model is `ds4flash.gguf`, a link updated by main-model downloads.
Pass `-m FILE` to choose explicitly. Commands normally run from the repository
root; use `--chdir /path/to/ds4` when launching elsewhere.

The server listens at `http://127.0.0.1:8000` by default; see [serving](docs/SERVER.md)
for API access and multiple sessions.

The interactive CLI keeps a multi-turn conversation. Use `/help`, `/read FILE`,
`/ctx N`, and `/quit`. Ctrl+C interrupts generation and returns to the prompt.
Run each binary with `--help` for its full options.

### Native coding agent

By default `ds4-agent` runs inference directly, without a separate HTTP server. It keeps
the token history and live model state together, shows prefill progress, and
uses the model's native tool format. DeepSeek and GLM have their own templates.

Use `/hints on` for occasional, brief explanations of the programming choices
behind the work, and `/hints off` to stop them. Changes take effect at the next
conversation boundary without rebuilding the cached context. New and resumed
sessions start with hints off.

Sometimes a model gets stuck repeating the same passage while thinking.
The agent looks for passages up to 2,048 tokens long that repeat verbatim
at least three times and cover at least 384 tokens in a row. When it finds
one, it adds a short sentence pointing out the loop and closes the thinking
block. The model can then reply or call a tool.

The model can also get stuck across tool calls. After three identical
rounds in a row the agent asks it to change approach. If the fourth
round is still identical, the agent gives you back the prompt (or exits
with an error in non-interactive mode). Repeating a command is fine.
It takes at least 128 thinking tokens per round and an exact match of
the whole reply, tool arguments and results to trigger this check.
We ignore shell job numbers, PIDs and elapsed time. Running jobs,
`bash_status`, `bash_stop` and image results are left alone.

Loop escaping is on by default for all models. Use `--no-loop-escaping` to
start with it off. You can also type `/loop-escaping off` or
`/loop-escaping on` while the model is working, or just `/loop-escaping`
to check the current setting.

The agent can look up an earlier exchange with ordinary shell commands. For
example, `grep -nF 'build failed' "$DS4_CHAT_LOG"` finds the original lines
even after context compaction. The file lives under `~/.ds4/chatlogs/` and
records each line of your messages and the agent's replies with a turn number
and a speaker. Tool entries include the name, path when available, and outcome.
For shell commands you can also grep for the job number and up to 160 bytes
of the first command line. Any credentials in that preview stay in the log
in plain text. The log omits private reasoning and tool output.

Each new chat gets its own file. When you resume a saved session, the new log
starts with the history up to that save. For sessions saved by older versions,
the agent can recover only the messages still in the saved context. The logs
stay on disk after exit and are readable only by your user by default.

Sessions are stored in `~/.ds4/kvcache`:

| Command | Action |
| --- | --- |
| `/save` | Save the current session |
| `/list` | List saved sessions |
| `/switch <sha>` | Resume a session |
| `/del <sha>` | Delete a saved session |
| `/strip <sha>` | Keep text and title, removing the large KV payload |

Compatible local KV snapshots avoid rebuilding the prompt. Stripped sessions
and network TP restores require prefill. When the current context contains
images, `/save` stores their original bytes in the session file along with
the tokens, skipping the KV snapshot. `/switch` runs the vision encoder and
prefills the conversation again. You need the same model with vision enabled,
but you can move or delete the original images. Saved conversations and
traces may contain private information.

For Pi, OpenCode, Codex CLI, or Claude Code, use `ds4-server` instead and follow
the [client setup guide](docs/CLIENTS.md).

#### Changing models in the middle of a chat

Sometimes I want to discuss a design with a bigger model, write the code
locally, then ask the bigger model to review the diff. There is no need to
copy and paste the conversation. From a running `ds4-agent`, try

```
/connect https://openrouter.ai/api/v1 mistralai/mistral-5-nano
```

Use `/local` to go back to your GGUF, and `/connect` without arguments to
return to the last endpoint. Each model sees the conversation so far,
including what the tools did. Switching back may take a prefill. The
agent keeps the local model loaded while you use the API.

You can also start without loading a GGUF.

```sh
./ds4-agent --api https://openrouter.ai/api/v1 -m mistralai/mistral-5-nano
```

In this case give `/local` the path to your GGUF the first time. Once a
local model is loaded, `/save` can save the chat in its format. The API
key is never needed to open the saved session.

Any server implementing Chat Completions with tools can be used. The base
URL includes the path up to, but excluding, `/chat/completions`. For a
server using `/v1` there is also `/connect HOST PORT [KEY [MODEL]]`. This
form uses HTTPS on port 443 and plain HTTP otherwise. To use TLS on a
different port supply the full URL. Use `/connect localhost 8080 - my-model`
for a local server with no key.

With `--api` you can set `DS4_API_KEY` in the environment. With `/connect`
write `@DS4_API_KEY` in place of the key to avoid showing it on the screen.
For OpenRouter and OpenAI you can just set `OPENROUTER_API_KEY` or
`OPENAI_API_KEY` respectively. Use only endpoints you trust. Your next
request sends the chat, including earlier tool output and images, and the
model can execute commands on this computer.

The provider controls generation. Features that require access to individual
tokens, such as escaping a loop during thinking, work only locally. Context
usage on the API is an estimate between responses. On Linux install the
libcurl development package and pkg-config before building for API support.
The local agent also builds without libcurl.

### Models, images, and speculation

[Models and vision](docs/MODELS.md) lists the supported downloads and memory
requirements. DeepSeek Vision Experimental uses a different checkpoint from
Flash 0731. GLM 5.3 Flash and DeepSeek V4.1 Flash use separate image encoders.

DeepSeek V4.1 Flash runs on Metal, CUDA and ROCm. Use Metal for vision.
For one 128 GB machine use `ds41f-tq2` with `--ssd-streaming`. With RDMA
you can keep the experts resident on two Macs (`ds41f-tq2`) or two
Sparks (`ds41f-q2`).
Engram tables remain on disk in every mode, so use a fast
local SSD. See the [model guide](docs/MODELS.md#deepseek-v41-flash) for downloads
and setup.

With the matching encoder passed as `--vision FILE`, use `/read image.png`
in the CLI or `view_image` in the native agent.

For [Mistral 5](docs/MODELS.md#mistral-5), run `./download_model.sh mistral5`
to compare the files before downloading anything. On a 128 GB machine
I'd start with `./download_model.sh mistral5-nano-best`. On a 64 GB Mac
I'd use `mistral5-nano-balanced`. Both have the image encoder built in.

In the Q4 version of **Qwen4-35B-A3B** only the routed experts are quantized.
The n-gram table takes up 38 GiB of the 62 GiB GGUF, but you can leave it
on the SSD. That's how we ran Q4 on the three machines we used for
development. We fed it the first 8,192 tokens of *I promessi sposi* and let
it write another 96. We used greedy decoding and a warm disk cache.
Speeds are in tokens/s.

| Machine | Read the prompt | Generate | Generate with `--mtp` |
| --- | ---: | ---: | ---: |
| M5 Max (40 GPU cores, Metal) | 1,832 | 69.2 | 79.3 |
| DGX Spark (CUDA) | 2,300 | 35.7 | 40.5 |
| Gorgon Halo (Radeon 8065S, ROCm) | 1,445 | 25.5 | 30.1 |

```sh
./download_model.sh qwen4-35b-q4k
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

How much `--mtp` helps depends on the text. When we tried 1,024 tokens
of C from Redis, the Mac went from 71 to 105 tokens/s, the Spark from
36 to 50 and Gorgon from 26 to 38.

If you want to keep the routed experts in BF16 too, download the
unquantized model (105.91 GiB). You can still leave the n-grams on the SSD.

```sh
./download_model.sh qwen4-35b-bf16
./ds4 -m gguf/Qwen4-35B-A3B-BF16.gguf
```

Both files include Qwen's BF16 vision encoder. Once you get the prompt,
try `/read image.png`. If you already downloaded the text-only version,
run the same download command again. It checks the file and downloads
just the extra 861 MiB.

See the [Qwen4 guide](docs/QWEN4_35B.md) for memory requirements, more
benchmarks and a comparison of the two models.

Speculative decoding is opt-in. GLM and Qwen use `--mtp`. V4 Flash DSpark
needs a matching support GGUF. Qwen4-35B uses exact sampling automatically.
See [speculative decoding](docs/SPECULATIVE_DECODING.md) for setup and
when to use `--mtp-exact-sampling` with the other models.

### Output and power

Thinking is enabled by default. Use `--nothink` or `/nothink` for direct
answers, and `--think` or `/think` to enable it again.
For V4.1, `ds4` and `ds4-agent` also accept
`--think-level 25` or `/think 25`: 1 to 100 sets the reasoning effort, and
0 disables thinking. `--think` selects 75, `--think-max` selects 100.
Changing the level in a conversation rebuilds its cached prefix.
DeepSeek defaults to temperature 1, top-p 1 and min-p 0.05. Mistral 5
uses the same settings except for min-p, which defaults to 0.005.
Use `--temp 0` for greedy output.

For DeepSeek V4, `--power N` trades throughput for lower sustained GPU load.
The default is 100. V4.1 and GLM currently require `--power 100`.

You can steer DeepSeek V4 Flash, V4.1 Flash, GLM 5.3 Flash and Qwen3.8
Flash Next with `--dir-steering-file FILE`. In the CLI and the local agent,
`/steer F` changes the strength for subsequent tokens without rebuilding
the KV cache. The CLI can also ease off automatically. For instance,
`--dir-steering-fade 32` brings FFN steering down to zero over the first
32 tokens of each reply. The [steering guide](dir-steering/README.md)
includes a [V4.1 Flash 1214 vector and examples](dir-steering/README.md#deepseek-v41-flash)
for direct replies and thinking mode.

`--prefix-file FILE` preloads complete `USER:` / `ASSISTANT:` pairs before
the live conversation. A turn marker must start a line, roles must alternate,
and the last turn must be `ASSISTANT:`. To supply just the first few words
of each reply, try `./ds4 --nothink --inject "Once upon a time" -p "Tell me a story."`
With thinking enabled, `--inject` starts the reasoning.

### Perplexity

How surprising is a piece of code to the model? You can try it on DwarfStar
itself and compare two quantizations of the same model.

```sh
./ds4 -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --perplexity-file ds4.c -n 1000
```

DwarfStar reads the first 32 tokens as context. Then, for each of the next
1,000 tokens, it measures the probability the model gave the token that
actually comes next in the file. The text is used as is, without any chat
formatting. `avg_nll` is log perplexity in nats per token and `ppl` is its
exponential. Lower means the model found the text more predictable.
Use the same file, tokenizer and number of scored tokens for both runs.
The prefix and the tokens you score must fit in `--ctx`.

## Capability Evaluation

`ds4-eval` runs embedded capability regression tests against a real GGUF.
These are DwarfStar integration checks, not official leaderboard scores.

```sh
./ds4-eval -m ds4flash.gguf --trace /tmp/ds4-eval.txt
./ds4-eval -m ds4flash.gguf --suite hard-smoke
./ds4-eval -m ds4flash.gguf --suite hard --retry-incomplete
```

The default suite is `core`; `--suite all` runs core and hard cases.
`--list-cases` lists tests without loading a model. `--plain` selects
non-interactive output, and `--regrade-trace FILE` scores an existing trace
without generating again. Sources and licenses are in [EVAL_DATA.md](EVAL_DATA.md).
For inference correctness and release checks, read [testing](docs/TESTING.md).

## Speed

This recorded DeepSeek V4 Flash Q2 sweep uses an M5 Max with 128 GB RAM,
2048-token continued-prefill intervals, and 128 greedy generation tokens per
frontier. It is a baseline, not a fresh benchmark of every commit.

![M5 Max Flash Q2 throughput](speed-bench/m5_max_ts.svg)

See [performance and benchmarking](docs/PERFORMANCE.md) for the full numbers,
DGX Spark results, comparison conditions, and benchmark commands.

## Detailed Guides

- [Models and vision](docs/MODELS.md): Flash, PRO, GLM, Qwen, and matching encoders.
- [Qwen3.8 Flash Next](docs/QWEN38_FLASH_NEXT.md): model setup, MTP, vision, and validation.
- [Qwen4-35B-A3B](docs/QWEN4_35B.md) covers the original BF16 model, calibrated Q4 expert weights and n-gram memory options.
- [SSD streaming](docs/SSD_STREAMING.md): run larger than RAM and size the cache.
- [Inference across machines](docs/DISTRIBUTED.md): two-Mac TP/RDMA and layer pipelines.
- [Speculative decoding](docs/SPECULATIVE_DECODING.md): DSpark, GLM and Qwen MTP, and sampling.
- [Serving](docs/SERVER.md): APIs, images, batching, and disk KV caches.
- [Coding agent clients](docs/CLIENTS.md): Pi, OpenCode, Codex CLI, and Claude Code.
- [Performance](docs/PERFORMANCE.md): reproducible measurements and recorded baselines.
- [Testing and development](docs/TESTING.md): regression tests, debugging, and model-building tools.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request.

## Logo

The DwarfStar logo was designed by hand by Salvatore Sanfilippo, made more
graphical with AI, and manually reworked by Ben Gnomino, whose human touch made
it rock.

</details>
