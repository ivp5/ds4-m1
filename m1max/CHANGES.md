# Changes

To update: `git pull`, then `make deepseek-setup`. Only new or changed model files are downloaded.

## 31 December 2026

- **The agent starts at reasoning effort 50, no longer 75.** Bugs are fixed as often, in about 30% less time. `/think 75` or `--think-level 75` brings the old level back. The first start after this update takes 15 seconds longer, once.
- **The agent tells the model which directory it is in.** Before, it sometimes explained a bug and did not fix it.
- **When the context is full,** the last quarter of the conversation is kept word for word, no longer the last tenth.
- **An idle `ds4-server` gives its memory back** when other programs need it. Before, only the agent did. Found by Simon Bunge (#4).
- **Long sessions:** when the context is full, the agent sums up the conversation at its normal writing speed. Before, it wrote that summary one token at a time: 44 seconds for 737 tokens.
- **When the context is full, the pause is much shorter,** and the model still knows what it was doing. The part of the conversation the agent keeps is taken along, no longer read again: at 200,000 tokens that saves over a minute each time. A large file that arrives at that moment is read once, not twice.
- Fixed: `/local` after a start with `--api` opens the model.
- **About 2% faster writing:** three steps of the GPU's work were made shorter. The answers stay the same, bit for bit.
- Speed measured again with free memory in use: whole agent sessions write 40–45 tok/s.
- **Uses free memory while it runs:** when other programs give memory back, the engine loads more experts, as many as fit. Before, it kept the number it had started with, and never more than 3,584. From 2,048 to 4,400 experts: 5–8% faster writing, 15% faster reading, 0.07 nats per token from the full model instead of 0.08.
- `ds4-server`: `reasoning_effort` also takes a number from 1 to 100. `low` (50) and `medium` (75) had no effect before.
- **Closer to the full model:** the first 1,024 tokens of every conversation are read with every expert, which takes up to three seconds, once. The distance falls from 0.10 to 0.08 nats per token.
- The agent reads its own instructions that way too, at the first start after this update. `ds4-server` does it with a client's instructions when `--kv-disk-dir` is set.
- **Writes about 5% faster:** a token of the draft model is only sent when it is likely to stand.
- **`--batch on`:** the engine's own questions between steps take one second, four before.
- Fixed: `ds4-server` with `--kv-disk-dir` answered a very short first request at a quarter of the speed. Only the version before this one had it.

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
