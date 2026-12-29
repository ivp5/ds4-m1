# ds4-m1: DeepSeek V4.1 Flash 1214 on one 64 GB Mac

**A model of 544 billion expert weights as a coding agent in your terminal, and as a local server, on one M1 Max with 64 GB.** At two bits a weight its 15,360 experts take 137 GB, twice the memory of the machine. The engine keeps the experts your work uses in memory and reads the others from the SSD while the GPU computes.

**Since the evening of 28 December 2026 it runs on a new engine:** [one file](m1max/engine.m) of 2,526 lines and its [kernels](m1max/kernels.metal), on one thread and without locks, in the place of some 124,000 lines. The agent, the server and the command line on it are those of [antirez/ds4](https://github.com/antirez/ds4) (`f2593ef8`): his screen, his commands, his tools, his options. The [model pack](https://huggingface.co/ivp5/DeepSeek-V4.1-Flash-1214-ds4m1) has grown by two small files.

| On an M1 Max with 64 GB, 28 December 2026 | this engine | the one before |
| --- | --- | --- |
| A session of the agent from start to end, seven requests | 42.0 tok/s written with the GPU at 1,155 MHz, which is 3.6 tok/s per 100 MHz; a file of 6,083 tokens read at 370 tok/s | 39.6 tok/s over eight sessions |
| Writing: thoughts | 39 tok/s | 38 |
| Writing: tool calls | 46 tok/s | 44 |
| Writing: what it says to you | 43 tok/s | 26 |
| Reading 1,000 and 2,400 tokens | 256 and 277 tok/s since 29 December, more carefully than before ([below](#since-29-december-2026)); 350 on the evening of 28 December | 365 at 1,000, 450 at 8,000 |
| Reading 165,600 tokens, `--ctx 200000`, before 29 December | 361 tok/s, and 38 written behind it; six of six code words hidden in it came back in their order | not measured |
| Distance to the full model in sessions of an agent, just started | .20 nats a token | .29 |
| Endless repetition | 7 of 8 runs from recorded loops ended by themselves, the eighth had left its loop and was still writing after 1,400 tokens | 16 of 16 ended |

The speeds come from real requests to the agent, four for this engine and eight for the one before; reading is a line fitted through their reads. They are with experts of negligible effect left out, which is how the programs start (`--skip-negligible on`); with every expert waited for the engine before wrote about half as fast. Eight repairs were given to both engines, to this one in an earlier build of the same day: each solved four, in 257 and 258 s for each one solved, and neither said it was done when it was not.

## Since 29 December 2026

| Fourteen requests, on real projects and small ones, ended at 240 s | solved | said done and was wrong | seconds in all | tokens written | for each one solved |
| --- | --- | --- | --- | --- | --- |
| this version | 11 of 14 | 0 | 1,624 | 44,025 | 148 s |
| this version with **`--batch on`** | 12 of 14 | 1 | 842, x.40 for a request [.28, .54] | 17,322 | 70 s |

Some of these requests had been played while `--batch` was built. Six small ones that no build had met: without it 6 of 6 solved in 547 s, with it 5 of 6 in 244 s, x.43 for a request [.33, .61]. **Over these twenty requests `--batch` said twice that it was done and was wrong, without it that never happened.** Both times its own run had printed the fault and nobody had read it. That is what this version changes (below): the second of the two, played eight times, was right eight times, at one and a half times its seconds; before it was right in three of five. Nine known requests: nine right, at x1.10 of the seconds of one play before. **Ten more that no build had met, most of them larger (29 December, afternoon): nine right with `--batch on`, one not over after 240 s, none said to be done and wrong.** The one had been finished in time; our own last look had held it back (below). Look at what it has done all the same. On thirteen of them an earlier build of this version took x.76 [.63, .90] of the seconds of the version of 28 December; each solved 10.

- **It writes paths, code and numbers right the second time as well (29 December, evening). If you use an earlier version: please update.** The rule against loops took sixteen tokens that come again for a loop and hid the place where they had stood before. A path, a line of code or a number that the model had written once was hidden from it from then on, and the next time it could get it wrong: behind its own command the parts of a directory name like `ee205006` cost it 9 to 11 nats each, and in some sessions it no longer found its own project directory. Mended, every part is under .3 nats. The rule now acts only where a text really goes round (see [Loops](#loops)).
- **Short loops are left as well (29 December, evening).** Two faults in the same rule: a loop that had been left and was entered again was not seen any more, and what the model had only read twice counted as a repetition that somebody had asked for. Twenty of twenty runs from recorded loops leave the round now, fifteen before.
- **No threads, no locks, no conditions (29 December, evening).** antirez wrote the agent and the server with threads. Here each of these has been a task on ONE thread for a day, which gives way only where it waits; now their locks are gone too. Of 119 locked places two could ever have made somebody wait, and in a server run with seven conversations none did. The coordinator for parallel sessions went with them, with its thread, seven flags and a timer: a conversation that wants words says so and sleeps, whoever finds the GPU free takes all who want words into one pass, and a long prompt that is being read stops between two pieces for them. Some 8,500 lines less in the two programs, 7,500 of them the server's own test program, which tested that coordinator. Two clients at once: 21 s, as with it; one that writes while another brings a text of 6,081 tokens is never silent for longer than 4 to 5 s.
- **Several sessions share a pass (`ds4-server --batched-session N`, 29 December, evening).** Two to six conversations at once, each with its own caches: see [the server](#several-sessions-at-once). Before, the second client was served only when the first had its whole answer.
- **Thoughts are no longer cut short in the middle (`--batch on`, 29 December, evening).** In this way of working a thought ends where it has said what it looks at. The rule took any sentence with a word like read or test in it for that, "README says" and "what the tests expect" too. In 178 recorded sessions it had ended 502 thoughts, 184 of them wrongly, and behind those 28 in 100 of the scripts had run before (8 in 100 behind the others). Now the verb of the look has to stand right behind the beginning of the sentence.
- **A failing assert says its values (`--batch on`).** Behind the traceback of a Python program stand the two sides of a bare `assert`, or the variables of the last frame that belongs to your project. The model used to print them with a script of its own.
- **The same word twice in a row is looked at again.** Where a word that has just been written is drawn once more and experts were left out of that row, the row is read again with all of them ("implements a a fast parser" had come out of a shared pass).
- **Fewer second looks (29 December, evening).** A row that has to do without experts used to be read again with all of them whenever it refused a guess at a number, inside a word or against a sure guess: fifteen times in a hundred passes. In four of five cases the first look had been right. Now it is read again only where a word would come out twice, or where a sure guess is refused by a row that lacks much. Over 1,100 tokens of agent work with a cold memory: 28.4 tok/s for 27.5, and no word came twice.
- **`ds4-server`: a short request no longer waits for a long one.** Between two stretches of a long text whoever waits to read a text of his own has his turn (500 tokens had waited for 100,000). And the words the draft model may guess are kept for each conversation by itself.
- **A failing test is mended at a glance, in long files too, and where a line is missing (`--batch on`, 29 December, evening).** A repair often holds a dozen bits: which file, which line, which change; until now the model wrote hundreds to thousands of words to get them out. When a script that only runs something fails, the engine reads the model's odds over all lines of the file out of one pass, without a thought. The model writes that line anew; if that does not do, it writes the smallest change as a diff, which can also put in a line that is missing or change two at once. The same run is started again, and only a change with which it passes stays. You see the old and the new lines; `undo` takes it back. If nothing passes, the file is as it was and the work goes on as before. A Python file of more than 420 lines: the failing run says which lines it went through, and only those are looked at. In the conversation the change stands as what it is, the model's own next step with the same run behind it. Played on this Mac: ten short programs with one fault each, five of Python's library and five of QuixBugs, ten of ten right in 16 to 53 s, 25 s in the middle, half of it for reading the project. Seven modules of Python's library with 615 to 1,638 lines and one line changed: five of seven mended this way at the first try, all seven right in the end, in 52 to 188 s.
- **In larger projects two such questions find the place first (`--batch on`).** Behind your request: which file, which function; the function then stands in front of the model before its first reply. From the sentence of the request alone, and without a thought, the unquantized model repaired seven of nineteen merged repairs in projects of 40 to 2,896 files this way (four with its first version), with some 300 words each, judged by the projects' own tests; the right file it nearly always names. What that saves in this agent on this Mac is being measured now.
- **Thoughts are written a little faster (`--batch` or not).** A guess of the draft model stands more often in a thought: every word there keeps its chance within a factor of two of the large model's, moved towards the draft's. It costs .017 nats a word, a tenth of what the two-bit weights cost, and takes some six percent of the time off a thought. Calls and answers are drawn exactly as before.
- **What goes on inside can be read: `--inside on`** (off from the start; nothing is written without it). `~/.ds4/inside.log` then holds, with the time, what your screen does not show: the instructions and every note the model gets that is not from you, every question asked on the side with the odds of its first answers, every version that was tried and taken back, beginnings that were thrown away, what the model reads of a script's output, thoughts that were cut short, where a closing sentence did not count and why, and behind each reply the engine's counts: guesses of the draft model sent and kept, words judged again, repetitions held down, experts left out, waited for and fetched. Beside a session: `tail -f ~/.ds4/inside.log`. The file is readable for you alone.
- **An edit no longer fails over its indentation (`--batch on`, 29 December, afternoon).** The model had written its old lines two spaces too far left, or had left out an empty line between them. Our tool answered only that they do not stand there; in two sessions 139 and 58 seconds went into finding out why. A block that fits exactly one place but for its depth or its empty lines is taken as meant now, and its new lines are moved the same way. Of 284 edits in 78 recorded sessions 12 had been refused, 6 of them for this. A refusal names the nearest place and the first line that is different. A few lines the model asks for again are printed again, and a line it takes out on purpose stays out (a guard of ours had once made it put a dead one back).
- **A project of up to 40,000 characters stands whole in front of the model (`--batch on`),** 16,000 before. On two requests nobody had met it took x.74 of the seconds, and one of the two had not been over in 240 s before. In this way of working the engine reads the quicker way again (x.74 of the time): at nine places where a misreading would show there was one in 72 draws.
- **Server: what looks like a mark of the conversation inside your text is text.** `</think>`, `<|user|>` or `｜DSML｜` in a file, a tool's result or a message had become the mark itself, so that a conversation about chat templates fell apart. Of 400 conversations made by dice the model received 211 exactly as [DeepSeek's own encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/encoding/encoding.py) writes them; now all 400. Text is cut into tokens as DeepSeek's tokenizer does it, which had differed in one token of 10,000 (a round quote behind a full stop, a dash at a line's end).
- **Please update if you use `--batch on`.** In the versions before 29 December, 10:45, whatever stood between backticks in the model's closing sentence was run by the shell as a command, and its output was put into the sentence. Of 182 closing sentences in our tests six had such marks; what ran was harmless. A closing sentence that ends its script, as all 182 did, is text now, and nothing in it is run.
- **With `--batch on` an edit no longer stumbles over what cannot be seen.** Files with Windows line ends could not be edited at all: the old lines were never found. The same with a no-break space where the model had written a plain one. Such a place is found now; kept lines keep the file's own bytes, new ones get its line ends, and the model is shown the hidden mark. When the model wrote the dividing line `=======` twice, the second one went into the file (3 of 70 sessions, several steps each to mend); it is left out now. And the last look took `require` and `process` in a Node script for missing names, which held back work that was right. Of 27 trials the version before failed 10, this one none.
- **With `--batch on` every change is looked at before the word done.** A file the model had changed by a program of its own (python, sed) did not count as a change, so its closing word was taken without a look at what the script had printed: six of 129 scripts, three of them wrong. Every file it has seen is held against what it saw now, whatever changed it. When a script runs two programs or more, the model sees each command in front of what it printed (six runs had printed `open closed open open closed open`, and the wrong one was overlooked); your screen stays as it is. A comparison that finds a difference holds the closing word back.
- **With `--batch on` the notes of a larger project are in front of the model from the start.** Its first view had shown the README and only named the other texts; a `NOTES.md` with the rule that counted was not opened, and the work was wrong. Up to four short texts at the top are shown now. `AGENTS.md` and its like are only named.
- **Long answers are whole.** In both ways of working a text of about a thousand characters or more that reached the screen in one piece lost its end and the line with the state, because the program did not wait when the terminal was full for a moment. Of ninety lines a command had printed fifteen came; all of them now.
- **It reads what stands there.** While it read, the engine had left out experts whose effect was small in the mean, and now and then the model then took clean output of a command for garbled and read it again. At fifteen places where that had happened it does so in .14 of the draws now, for .30 without the change (difference .02 to .31). In layers 0 to 19 it uses every expert that is in memory now and fetches four times as many of the missing ones. Reading takes x1.35 of the time for it: 260 tok/s for 352.
- **`--batch on`,** off from the start: the model writes one script a step in the place of single calls. In it, it reads, searches, edits, tests and ends its work. It sees the project before your first request, and reads it while you type. Your screen, the commands and the options stay antirez's; a script looks like a call of his `bash`. An edit is a SEARCH and REPLACE block: the old lines word for word, and they must stand in the file exactly once, which is his rule. In the directory of a project: `~/ds4-m1/m1max/ds4-agent --batch on`.
- **A better draft model** (300 MB to fetch).

Fourteen requests say who is quicker, not who solves more. In an earlier run this version without `--batch` wrote an amount of the request, 61,30, as 61,40 into the list and said it was done. Looking for the cause we found a fault that every version before 29 December, 06:30, had: in about one of a hundred passes a sum on the GPU was made before all of its parts were visible, and one number of a word came from the layer before. It is mended. It was not the cause of that amount: put in on purpose 4,432 times it never changed a word the model was sure of. A second fault, in reading, was mended on 29 December at 07:13: the keys by which a text is found again later were made from unfinished numbers. Of the same text read twice 30970 of 43220 keys came out otherwise, and with them every row from the 1,025th token of a text on; with the fix none of 43,220. On the fourteen requests above it made no difference one can measure: with the fault put back 11 of 14 again, and x1.02 [.87, 1.17] of the seconds with the fix. Asked for twelve amounts out of each of ten lists of 5,700 tokens this version gives 120 of 120 right, with the fault put back 36 of 36 in the first three. So what made 61,40 of 61,30 is not known; it has not come again. Check numbers it has copied for you all the same.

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
| `--batch on\|off` | one script a step in the place of single calls, [above](#since-29-december-2026); off from the start |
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

One engine at a time: agent and server do not run beside each other. When other programs need the memory the engine gives experts back, and it refuses to start, or ends itself, when the Mac runs short.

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

Everything outside `m1max/` is [antirez/ds4](https://github.com/antirez/ds4) as of `f2593ef8` (27 December 2026), unchanged: his engine for other machines and models, with Metal, CUDA and ROCm. `m1max/` holds his agent, server and command line of the same commit on an engine for one model and one machine; many of its kernels grew out of his and those of GGML. The presets of this repository for DeepSeek V4.1 Flash 1017 and Tencent Hy4-flash are on the branch [1017-hy4](https://github.com/ivp5/ds4-m1/tree/1017-hy4), as they were.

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

`ds4-agent` runs inference directly, without a separate HTTP server. It keeps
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
block. The model can then reply or call a tool. The agent checks again in
each new thinking block. It leaves replies and tool arguments alone.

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
The normal sampling defaults are temperature 1, top-p 1, and min-p 0.05;
`--temp 0` selects greedy output.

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
