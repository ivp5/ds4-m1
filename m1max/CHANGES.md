# Changes

To update: `git pull`, then `make deepseek-setup`. Only new or changed model files are downloaded.

## 30 December 2026

- **Your own words are read in full,** also in the middle of long work. It followed an unusual instruction in 93 of 130 test questions, 70 before. A message takes about a second longer to read.
- **Reading and writing follow the same rules again:** 22 experts that belong to the first token of a conversation were open to every token that was read. The agent reads its system prompt anew at the first start, once.
- Fixed: after many short requests in a row the engine could quit.
- Fixed: a broken character at the end of an answer that is cut off at its limit (server).
- **Long conversations:** beyond 16,384 tokens four layers look only where layer 20 points, as the model's configuration says. Versions since 28 December searched everything.
- **Memory is really given back** when other programs need it. Before, 10.6 GiB could stay, and the engine stalled while it waited for room it held itself.
- **Low memory:** it waits up to 15 minutes and keeps your conversation.
- **Closer to the full model:** 0.10 nats per token away, 0.14 before. With the memory to itself 0.08, and about an eighth slower than before. New files: 155 MB.
- **Less is read twice:** when you change your last message, the answer starts after 0.5 s, 9.3 s before.
- **antirez's newest agent:** `/connect`, `/local` and `--api`.
- **Fixed, please update:** in versions since 29 December the draft model overwrote experts in memory. Writing was a quarter slower, and long thoughts could go astray.
- Fixed: with several conversations a long read could hang.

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
