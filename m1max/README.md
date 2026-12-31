# Details

[Speed](#speed) · [Quality](#quality) · [Loops](#loops) · [How it fits in 64 GB](#how-it-fits-in-64-gb) · [Clients](#clients) · [Several conversations](#several-conversations) · [--batch on](#--batch-on) · [/defused and /blackfrost](#defused-and-blackfrost) · [Memory](#memory) · [Setup](#setup) · [Files](#files)

To start, see the [front page](../README.md). What changed when: [CHANGES.md](CHANGES.md).

## Speed

Whole agent sessions, 31 December 2026, with the memory to itself:

| | tok/s |
| --- | --- |
| Writing, all of it | 41–45 |
| Thoughts | 34–38 |
| Tool calls | 40–50 |
| Answers to you | 41–46 |
| Reading 1,000 tokens | 253–257 |
| Reading 12,500 tokens | 276 |

- The GPU's clock decides most of it: 3.0 to 3.6 tok/s per 100 MHz.
- Long conversations are slower. An earlier version wrote 42.6 tok/s below 15,000 tokens and 33.7 beyond 70,000.
- Experts that hardly matter are left out. With `--skip-negligible off` it writes about half as fast.

## Quality

**Real bugs.** One sentence such as a user would write, no test, file or function named, 15 minutes, one try. 16 of 17 were fixed with the project's own tests still passing: three in [sqlglot](https://github.com/tobymao/sqlglot), two each in [dulwich](https://github.com/jelmer/dulwich), [tinydb](https://github.com/msiemens/tinydb), [pyparsing](https://github.com/pyparsing/pyparsing) and [marked](https://github.com/markedjs/marked), one each in [markdown-it-py](https://github.com/executablebooks/markdown-it-py), [more-itertools](https://github.com/more-itertools/more-itertools), [tomlkit](https://github.com/python-poetry/tomlkit), [pygments](https://github.com/pygments/pygments) and [peewee](https://github.com/coleifer/peewee). A second one in peewee it called done, and it was not. The unquantized model on a server fixes all 17.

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

Start the server, then run one of these in your project.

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

## Expert cache eviction

When memory pressure requires the cache to shrink, `--cache-remap on|off` selects low-value whole slabs and `--cache-compact on|off` rescues individual valuable experts into surviving slabs. Both default to `on` and can be changed independently. Set both to `off` to use tail release without rescue copies. Remapping moves descriptors and leaves surviving payloads in place. Compaction copies expert payloads.

The copy limits are specified in experts per shrink decision, across all slabs released by that decision. `--cache-rescue-moderate`, `--cache-rescue-high`, and `--cache-rescue-critical` accept decimal integers from 0 to 64 or `off`. Their defaults are 64, 8, and 0 respectively. One expert is 8.5 MiB, so the default limits correspond to 544 MiB, 68 MiB, and zero payload bytes. This limit measures payload copied, not total memory traffic or process RAM. Disabling compaction makes the effective copy limit zero without changing the configured limits. `--ssd-streaming-cache-experts` sets cache capacity and is independent of these per-shrink copy limits. Full release always copies zero experts.

```sh
./m1max/ds4-agent --ctx 200000 --cache-remap on --cache-compact on \
  --cache-rescue-moderate 64 --cache-rescue-high 8 --cache-rescue-critical 0
./m1max/ds4-server --port 8000 --cache-remap on --cache-compact off
./m1max/ds4 --cache-remap off --cache-compact on \
  --cache-rescue-moderate 16 --cache-rescue-high off -p "Explain a cache miss."
./m1max/ds4-agent --cache-remap off --cache-compact off
```

Run portable policy and parser tests with `make -C m1max test-cache`, and deterministic trace replay with `make -C m1max bench-cache`. These tests do not require weights or Metal.

For a native comparison, build the opt-in injection binary with `make -C m1max cache-native`. With a local pack and a fixed prompt, run from the repository root:

```sh
mkdir -p misc
echo 'Answer briefly and precisely. Explain how an LRU cache differs from a cache that scores entries by recent and frequent use. Give one concrete tradeoff.' > misc/cache-prompt.txt
python3 m1max/bench_cache.py --model models/deepseek_1214 \
  --prompt-file misc/cache-prompt.txt --output misc/cache-results \
  --after 8 --protected-retries 4 --trials 3 --tokens 256
python3 m1max/bench_cache.py --model models/deepseek_1214 \
  --prompt-file misc/cache-prompt.txt --output misc/cache-exact \
  --after 8 --protected-retries 4 --trials 1 --tokens 64 \
  --skip-negligible off --resume-index 12
python3 m1max/test_cache_server.py --output misc/cache-server
```

The script runs one process at a time for all four modes and the no-injection, moderate, high and critical scenarios. It starts each trial with an empty application cache, including when `--keep-experts on` is requested. This clears the live test binaries' shared cache. The default injection point is the eighth non-tile checkpoint. Use `--after N` to change it. A protected read can defer a release to a later checkpoint. By default the script stops there. With `--protected-retries N` it retains the rejected attempt and restarts that trial cold up to N times. Only accepted attempts have empty `errors` in the manifest. Use `--resume-index` to require a particular zero-based index for the first token after a release. The script records commands, binary and prompt hashes, wall times, exit codes, stdout, stderr and parsed cache events in the output directory. It rejects missing or deferred releases, unexpected shrinks, inconsistent capacities and rescue counts outside the selected budget.

Inspect the recorded fallback reasons and number of slabs moved before comparing modes. Wall time includes startup. The expert layout at the checkpoint, demand sequence and OS file cache can still differ between live runs. Keep the model, prompt, seed, sampling, context, cache ceiling, speculative settings and `--skip-negligible` fixed. Compare remap against legacy, compact against legacy, and combined against remap.

### Cache validation

Run these commands from the repository root. The third needs a Metal device and uses three real 544 MiB slabs with synthetic contents. It uses a process-specific shared-memory namespace.

```sh
make -C m1max
(cd m1max && python3 test_cache_flags.py && python3 test_cache_validation.py)
make -C m1max test-cache-native
make -C m1max -B test-cache TESTFLAGS="-std=c99 -D_DEFAULT_SOURCE -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined"
make -C m1max -B bench-cache
```

The native fixture checks all four modes with persistence on and off. It exercises a pending reservation, a partial POSIX read during urgent release, an unretained Metal command writing a rescue source, the first predicted read after idle purge, regrowth, stale snapshot rejection and bulk refill suppression. It reopens named buffers across a hole, verifies synthetic payloads, checks missing and duplicate records, and interrupts a child process between invalidation and publication. It also checks cleanup after lock contention with and without a new cache owner. The live test binaries use their own persistent namespace. Normal runs discard incompatible e2 cache objects and use e3.

Set `DS4_CACHE_TRACE=1` to log policy, capacities, shrink latency, deferrals, movement and cumulative demand/SSD statistics to stderr. A first-release time of -1 means no slab was released. Subtract snapshots for the same demand window. SSD bytes count submitted reads, including background work. Wait time covers the existing decode wait counter. Test CLI session generation also reports elapsed time from prompt processing to first output and from the most recent shrink completion to the next output. Keep byte verification separate from timings.

The test builds support `DS4_CACHE_INJECT=moderate|high|critical|cycle`. They inject at the first eligible boundary at or after `DS4_CACHE_AFTER` (default 1). Set `DS4_CACHE_TILE=1` to count prefill tile boundaries instead. Cycle alternates single-slab release and regrowth when room permits. Real pressure handling remains active. Inspect the logs for the requested action, an actual release and the resulting capacity. With a pack and a long prompt, run sequentially:

```sh
pack=/path/to/deepseek_1214
prompt=/path/to/long-prompt.txt
export DS4_CACHE_TRACE=1 DS4_CLI_FORCE_SESSION=1
run_cache_trial() {
    ./m1max/ds4-cache-test --model "$pack" --prompt-file "$prompt" --ctx 32768 \
        --seed 1 --temp 0 --tokens 256 --ssd-streaming-cache-experts 3584 "$@"
}
DS4_CACHE_INJECT=cycle run_cache_trial --keep-experts off
DS4_CACHE_TILE=1 DS4_CACHE_AFTER=20 DS4_CACHE_INJECT=high run_cache_trial --keep-experts on
DS4_CACHE_VERIFY=1 run_cache_trial --keep-experts on
DS4_CACHE_INTERRUPT=1 run_cache_trial --keep-experts on  # expect 86 on first occupied invalidation
DS4_CACHE_VERIFY=1 run_cache_trial --keep-experts on
DS4_CACHE_INJECT=cycle ./m1max/ds4-server-cache-test --model "$pack" --port 8000 --keep-experts off
```

Check the number of restored experts before interpreting verification. The watcher may have purged the entire cache under pressure. The loopback server test waits for an actual `cache lend` event before resuming two sessions and checks for `cache takeback` afterward. With persistence off, the scheduler wakes after two idle seconds once outstanding reads drain. macOS decides whether to discard any volatile buffers. The Metal fixture forces a discard separately. Compare output using a fixed route and identical residency before attributing differences to eviction. Approximate routing can change with the resident set.

### Synthetic replay results

On macOS arm64, 50 identical trials per cell replayed 20,000 lookups per trial against 3,584 starting slots. IDs with higher scores were requested more often. Each eighth slot was reversed to put outliers in weak slabs. Misses did not refill the simulated cache. The table shows misses per trial. The control had none.

| Final slots and tier | Both off | Remap only | Compact only | Both on |
| --- | ---: | ---: | ---: | ---: |
| 3,520 moderate | 669 | 91 | 10 | 10 |
| 1,152 high | 16,952 | 10,165 | 16,864 | 10,084 |
| 1,152 critical | 16,952 | 10,165 | 16,952 | 10,165 |

The combined policy copied eight synthetic experts per moderate and high decision, including the entire 38-slab high reduction. Critical copied zero. Replay prints aggregate counts and median and p95 CPU times for planning and simulated commit. These results do not measure real payload copying, SSD traffic, GPU synchronization, latency to first release or token throughput.

### Live comparison on M1 Max

On a 64 GB M1 Max with the 1214 pack and base `31be445`, the commands above gave these median decode rates in tokens/s. Each cell has three 256-token trials starting with 3,584 slots. One moderate compact-only attempt deferred and was repeated cold. The OS file cache was left warm between trials.

| Pressure and final slots | Both off | Remap only | Compact only | Both on |
| --- | ---: | ---: | ---: | ---: |
| None, 3,584 | 37.79 | 38.59 | 38.54 | 38.93 |
| Moderate, 3,520 | 37.85 | 37.13 | 36.55 | 27.47 |
| High, 1,152 | 19.81 | 20.44 | 20.24 | 19.48 |
| Critical, 1,152 | 19.25 | 19.59 | 19.91 | 19.83 |

Approximate outputs differed even across repeated runs of the same mode without shrinking. In the separate exact comparison, all 16 outputs matched byte for byte. That comparison used one 64-token trial per cell. Every injected run resumed at output index 12. For moderate pressure, adding compaction to remapping increased shrink time from 0.053 to 44.722 ms and reduced submitted reads by about 80 MB. These trials do not establish a throughput benefit from compaction.

The low moderate combined rate prompted a follow-up with four pairs of 256-token trials, reversing the order of remap-only and combined each pair. Median decode was 38.16 tokens/s with remapping alone and 37.06 with both enabled. Median shrink time was 0.044 ms and 41.958 ms respectively. The larger slowdown in the grouped run did not repeat. These small samples used approximate routing and different live demand.
