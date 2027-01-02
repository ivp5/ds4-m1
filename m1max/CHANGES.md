# Changes

To update: `git pull`, then `make deepseek-setup`. Only new or changed model files are downloaded.

## 2 January 2027: long texts are read faster, and a second question about them starts after one second

- **Long pasted messages are read 30% faster:** 384 instead of 297 tokens per second, measured with 12 messages of about 7,800 tokens on an M1 Max with 64 GB. 96 questions about details of these texts were answered as well as before.
- **Very long conversations are read faster:** behind 430,000 tokens a new text takes 15 to 26% less time, behind 230,000 tokens 8 to 12% less. The engine now searches a long conversation in two steps. 56 questions about early parts of such a conversation were answered as well as before.
- **The next question about a long text starts after about 1 second.** Before this change the last 400 to 500 tokens of the text were read again each time, which took 5 seconds.
- **A chat that is started again from one of its first messages is found again,** for example after you edit an early message in a chat program. Only about 500 tokens are read again, however long the old chat was.
- **The model sees short command output whole.** When fewer than about 1,500 tokens would be hidden, `ds4-agent` no longer hides them. This saves the model a second command.
- **The engine no longer lands in macOS's compressed memory.** After two seconds without work the engine used to offer its memory to macOS. macOS then compressed this memory, which saved almost nothing, and the next answer came later. Now the engine keeps its memory locked and gives memory back step by step as soon as macOS starts to compress the memory of any program. Test with another program that takes 8 GB within two seconds: the next answer began after 0.6 seconds instead of 1.7.
- **Fewer loops with programs that ask for temperature 0:** while the model thinks, `ds4-server` now uses temperature 1, like DeepSeek's own API. At temperature 0 a model repeats itself more easily, and some coding programs send 0 without being asked.
- **Fixed: a short question could wait up to 5 seconds** while `ds4-server` saved another conversation.
- **Fixed: after the agent had summed up a long conversation, up to 104 removed tokens could come back** at the place where the summary joins the newest messages.
- **Reads closer to the full model:** the engine leaves out fewer parts of the model where they matter.
- **121 MB less to download** for new users. Nobody has to download anything again.
- **More graphics memory for other programs:** macOS limits how much memory the graphics chip may hold, to about 48 GB on a Mac with 64 GB. The engine used to fill this up to the last 0.4 GB. Now the engine leaves 5 GB to the windows of other programs. This may be why windows flickered or turned pink on a Mac. Reported in issue #9, thank you. If you still see this, please tell us.
- **Raising the graphics memory limit is no longer recommended.** An earlier version of the details page advised `sudo sysctl -w iogpu.wired_limit_mb=59808`. A restart of the Mac brings the normal limit back.

## 2 January 2027: a fault in reading is fixed, a long conversation comes back in one second

- **Fixed, please update: the version published earlier today read the end of longer texts inexactly.** In texts of more than about 640 tokens, one of the model's 40 layers used wrong numbers for up to 256 tokens at the end. The answers in our tests were still right, but the odds of the next word were off: clearly at one of five places we compared. Only the version published earlier on 2 January has this fault.
- **`ds4-server` no longer reads a long conversation again after a side request.** The server holds one conversation at a time. A subagent of Claude Code, a title request of OpenCode or a second window takes that place. Before this change the long conversation then had to be read again: about 100 seconds for 30,000 tokens on an M1 Max with 64 GB. Now the server keeps the displaced conversation on the SSD, and the next answer starts after about 1 second. This also works after a restart of the server.
- **A new conversation in Claude Code starts sooner.** Claude Code sends the rules of the project (`CLAUDE.md`) and other fixed text with every new conversation. Before this change the server read all of that again. Now the server notices which part two conversations share, and keeps it: with 160 lines of rules the third conversation began to answer after 1.5 seconds instead of 16.
- **Where the conversations are kept:** in the folder `~/.ds4/server-kv`, 4 GB at most; 30,000 tokens take 32 MB. `--kv-disk-dir off` turns this off, `--kv-disk-dir FOLDER` chooses another folder, `--kv-disk-space-mb N` sets the limit.
- **Conversations with pictures are kept too,** in the server and in the agent. Before this change a conversation with a picture was read again after every restart of the server and after every `/switch` of the agent. Reported in issue #7, thank you.
- **Up to 256 pictures in one conversation,** before 64.
- **The engine takes 0.25 GB less memory.** This needs one new model file of 7 MB.

## 2 January 2027: a crash is fixed, files are read 40% faster

- **Fixed, please update: `ds4-server` and `ds4-agent` could crash at a short message after a long break.** All versions since 31 December had this fault. The crash needed an idle server that programs had contacted some dozens of times, and then a message of fewer than 16 tokens. The conversation in memory was lost. Reported in issue #7, thank you.
- **Reads files and command output about 40% faster:** about 450 instead of 320 tokens per second, measured over 133 reads in 7 bug fixes on an M1 Max with 64 GB. The two matrix units of the processor now multiply while the GPU works on another part of the text.
- **Looks at pictures faster.** The model sees a screenshot of full size after about 5 seconds. Before this change the engine needed about 30 seconds for the same picture.
- **Files are read at full speed in conversations with pictures.** Before this change one picture anywhere in a conversation turned the fast reading off.
- **More kinds of pictures:** HEIC (photos of an iPhone), WebP, GIF and TIFF. A PNG with a transparent background no longer looks black to the model.
- **`ds4-server` follows three more requests.** A program can demand a tool call (`tool_choice`: `required`, `any` or the name of one tool). A program can begin the answer itself: the model goes on with a last message of the assistant. `/v1/messages/count_tokens` says how many tokens a conversation has.
- **`ds4-agent --system`:** an agent with your own instructions starts about 7 seconds sooner. This needs one new model file of 8 MB.

## 1 January 2027: long tool output in a reopened conversation is read faster

- **Long tool results in a conversation that the engine does not have in memory are read the fast way.** This is the case after a restart, when a saved conversation is opened again, and when a client sends a whole conversation at once. Before this change only a running conversation got the fast reading. 24,300 tokens of a file that a tool returned, on an M1 Max with 64 GB: about 70 seconds instead of 90. Earlier tool results of such a conversation are read the fast way too: 18,400 tokens of a conversation with several tool results took 56 seconds instead of 70.
- **`ds4-server` gives one tool call per answer when the client asks for that.** A client can send `parallel_tool_calls: false` (Chat Completions, Responses) or `disable_parallel_tool_use: true` (Messages). Before this change the server ignored both fields. In our test 6 of 6 such requests got exactly one call. A request without these fields still gets several calls in one answer when the model writes several.
- **No new model file.**

## 1 January 2027: JSON answers on request

- **`ds4-server` follows `response_format`.** A program that asks the chat interface for `json_object` or for a `json_schema` now gets JSON. The server writes the requested form into the model's instructions in the words the model was trained with. In our test 8 of 8 answers were plain JSON, and 4 of 4 had exactly the fields of the schema; before this change 0 of 8 answers were JSON. The server does not force the form with a grammar, so a program should still check the answer.
- **The last tokens of a context can be used.** Before this change the model could not write into the last 2 to 8 places of a context, and a saved conversation that filled its context could not be opened again. A `--ctx` above 1,048,512 is now refused with a message; before, the engine lowered the number without saying so.
- **No new model file.**

## 1 January 2027: new conversations start faster in the server

- **`ds4-server`: a new conversation no longer reads the client's instructions again.** OpenCode, Claude Code and Codex send several thousand tokens of instructions and tool descriptions at the start of every conversation. The engine now reads these instructions separately from the user's first message and keeps its memory of the instructions. OpenCode, a second conversation in one project, on an M1 Max with 64 GB: under 100 tokens read before the model starts instead of 7,737, and a small change to a CSS file took about 20 seconds instead of 51.
- **`ds4-agent` writes shorter commands.** The agent now tells the model that every command starts in the current directory. Before this change the model began 18 of 60 first commands with `cd` and the full path; now 1 of 60. In 20 recorded bug fixes these beginnings were 5% of everything the model wrote.
- **No new model file.**

## 1 January 2027: the agent starts faster

- **First start in about 3 seconds instead of 17.** Until now ds4-agent read its own instructions (about 2,000 tokens) when it started for the first time and after every update. The model's memory of these instructions now comes with the model files: one new file of 39 MB, which `make deepseek-setup` downloads.
- **Changing the thinking level no longer costs 17 seconds.** Each of the thinking levels 25, 50, 75 and 100 has its own stored start.
- **`--skip-negligible off` reads files and command output in full again.** After the update of 1 January that made reading faster, this option still left out parts of such text.
- **Tested on 20 bug reports written by a user** (the cases of pull request 6: dulwich, markdown-it-py, peewee, pyparsing and sqlglot; each fix is judged by a test the model never sees): 20 of 20 fixed, 149 seconds per bug on an M1 Max with 64 GB.

## 1 January 2027: reads files and command output 25% faster

- **Files, test results and other command output:** about 320 instead of 255 tokens per second, measured over 332 reads in 20 bug fixes. The model only looks up most of this text later. For such text the engine now leaves out more of the parts that hardly matter. In three recorded bug fixes with 4,963 generated tokens, the model's choice of words did not change measurably.
- **Reading needs less energy.** The GPU may only draw a limited number of watts, and that limits its speed. The engine now adds up in half precision while it reads, which takes 15% less energy per multiplication.
- **Fixed:** when the model wrote a longer passage a second time, it could still look at the first copy. That made endless loops more likely.
- **One new model file of 121 MB,** which `make deepseek-setup` downloads.

## 1 January 2027: long conversations need less memory

- **Long conversations take 72% less memory.** 200,000 tokens take 0.2 GB instead of 0.6 GB, 1,000,000 tokens 0.9 GB instead of 3.2 GB. The numbers in this memory never needed more than 4 bits each, but the engine stored them in 16 bits. Now the engine stores them in 4 bits. The answers do not change by a single word. The model uses the free space.
- **Writing is about 5% faster.** The GPU now does several small steps of the model at once.
- **Less text in long thoughts.** When the end of a thought is the most likely next word, the model now stops thinking. Before, a random choice could carry on. In four recorded bug fixes, 7% of the thinking came after such a point.
- **Saved conversations need a third of the space on disk.** Conversations from earlier versions open as before.
- **Closer to the full model.** Every conversation in `ds4-agent` starts with the same 1,964 tokens of instructions. The memory of these tokens now comes from the full model. The probabilities of the next word come about 5% closer to the full model's. This adds one file of 7 MB. The first start after the update takes 15 seconds longer, once.

## 1 January 2027: faster server

- **`ds4-server` and `ds4` start with thinking level 25,** like the agent. Before this change, both started with level 75. The new level applies when a program does not send `reasoning_effort`. In our tests with the full-size model, level 25 fixed as many bugs as level 75 (20 of 21 instead of 19 of 21) in about 45% less time and solved 32 of 32 hard calculation problems.
- **1,000,000 tokens, tested.** We filled the memory of a conversation with 980,000 tokens (one source file, repeated). The model found six code words and named them in the right order, three of them from the first 2,000 tokens. At this length the model writes about 30% slower and needs 1.8 times as long to read.
- **No memory lies idle.** The memory of a conversation now grows in steps of 26 MB. Before this change, the memory doubled whenever it was full, so up to half of it was empty. The engine also uses about 0.7 GB that it used to keep free for longer conversations. All of it goes to the model, which makes the model slightly faster and better.
- **Fixed:** when a very long conversation contained a large text many times, the engine could stand still for more than a minute.

## 31 December 2026: faster at fixing bugs, longer conversations

- **Faster by default.** The agent now starts with thinking level 25 instead of 50. In our test the model fixed 14 of 15 bugs instead of 13, in about 30% less time. `/think 50` or `--think-level 50` brings level 50 back. The first start after this update takes 15 seconds longer, once.
- **Up to 1,000,000 tokens per conversation,** which is the new default. The memory for a conversation grows with the conversation: 0.1 GB at the start, 0.8 GB at 200,000 tokens, 3.4 GB at 1,000,000 tokens. Before this change, the engine reserved all memory at the start.
- **`ds4-server` without `--ctx`** refused texts of more than 32,768 tokens. Now the server takes up to 1,000,000 tokens. Found by Simon Bunge (#5).
- **Fixed:** conversations of more than 500,000 tokens could go wrong. The default limit was 100,000 tokens, so only users of `--ctx` with more than 500,000 were affected.
- **`--ctx 200000`** keeps conversations shorter and slightly faster: at 200,000 tokens the agent sums up the older part of the conversation.
- **Long command output:** the agent tells the model how many lines are not shown. Before this change, the model sometimes skipped lines without noticing.
- **Fixed:** a command kept running when you closed the terminal window while the command was still at work. Now every command that the agent has started ends with the agent.
- **Writing is about 5% faster.** The engine waits less often for parts of the model that are still on the SSD.
- **The engine was rewritten.** The GPU code has half as many lines. Conversations saved with the version before still open.

## 31 December 2026

- **Faster by default.** The agent now starts with thinking level 50 instead of 75. Bugs are fixed as often as with level 75, in about 30% less time. `/think 75` or `--think-level 75` brings level 75 back. The first start after this update takes 15 seconds longer, once.
- **The model knows its folder.** The agent tells the model in which folder it works. Before this change, the model sometimes explained a bug without fixing the bug.
- **Full context.** The agent keeps the last quarter of a conversation word for word. Before this change, the agent kept the last tenth. At 200,000 tokens the pause is over a minute shorter.
- **Free memory is used at once.** When other programs give memory back, the engine loads more parts of the model. Writing gets 5–8% faster and reading 15% faster.
- **An idle server gives memory back** when other programs need memory. Found by Simon Bunge (#4).
- **Closer to the full model.** The engine reads the first 1,024 tokens of every conversation with all parts of the model. A new conversation starts up to three seconds later.
- **Writing is about 7% faster.** Three GPU steps are shorter, and the small helper model proposes a token only when the token is likely to be right.
- **`ds4-server`:** `reasoning_effort` accepts numbers from 1 to 100. Before this change, `low` (50) and `medium` (75) had no effect.
- **`--batch on`:** the questions that the engine asks itself between two steps take one second instead of four.
- **Fixed:** `/local` after a start with `--api` opens the model.
- **Fixed:** `ds4-server` with `--kv-disk-dir` answered a very short first request at a quarter of the normal speed.

## 30 December 2026

- **Speed, measured again:** whole agent sessions write 38–43 tok/s. Choosing the next token takes a tenth of the time it took, and missing experts are asked for earlier.
- **Corrections learned anew,** with those experts missing that are missing in use. New file: 114 MB.
- **`--batch on`:** thoughts are no longer cut short, a script caught in an endless loop is ended after 15 seconds, and nothing keeps running after you quit. Larger projects start some 20 seconds sooner.
- antirez/ds4 at `18495dcc`.
- **Fixed, please update:** in versions since 29 December the draft model overwrote experts in memory. Writing was a quarter slower, and long thoughts could go astray.
- **Low memory:** the engine really gives memory back now, waits up to 15 minutes and keeps your conversation. Before, it could stall or quit.
- **Closer to the full model:** 0.10 nats per token away, 0.14 before; 0.08 with the memory to itself. New files: 155 MB.
- **Your own words are read in full,** also in the middle of long work. It follows an unusual instruction in 93 of 130 test questions, 70 before. A message takes about a second longer to read.
- **Long conversations:** beyond 16,384 tokens four layers look only where layer 20 points, as the model's configuration says. Versions since 28 December searched everything.
- **Less is read twice:** a changed last message is answered after about a second, 9.3 s before. From the fourth question about the same text on, only the question is read.
- **antirez's newest agent:** `/connect`, `/local` and `--api`.
- Fixed: 22 experts that belong to the first token of a conversation were open to every token that was read. The agent reads its system prompt anew at the first start, once.
- Fixed: the engine could quit after many short requests in a row, a long read could hang with several conversations, and a cut answer could end in a broken character.

## 29 December 2026

- **Loops:** the rule no longer hides paths, code and numbers the model has to copy, and it catches short loops.
- **Several conversations at once** in the server: `--batched-session N`.
- **No threads and no locks** in the agent and the server.
- **Reads more carefully:** it calls clean output garbled half as often. Reading takes 1.35 times as long.
- **A request sent twice** is answered after 0.14 s, 14.7 s before.
- `--inside on` logs what goes on inside.
- `--batch on` repairs failing tests from the model's own odds; `undo` takes a change back.
- **Fixed, please update:** with `--batch on` the shell ran what stood between backticks in a closing sentence.
- Fixed: two faults in the GPU's arithmetic, and words that came out twice.

## 28 December 2026

- **A new engine:** one file on one thread in place of some 124,000 lines. The one before is the tag `1214-before`.
- antirez's agent, server and command line. The model looks at pictures.
- `/defused`, `/blackfrost` and `--tool-advice`.
- The setup says what is missing and downloads faster.
