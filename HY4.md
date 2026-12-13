# Hy4-flash on Apple Silicon

Ask a question or propose a Python repair locally. The example below gives the model one broken method, puts its proposal back in a copy of the file, and checks what happens when a cancellation arrives before a booking.

This is a tester preview for **a 64 GB Apple Silicon Mac**. It ran on an M1 Max. The Metal runner uses a custom two-shard conversion of [Tencent Hy4-flash](https://huggingface.co/tencent/Hy4-flash) and reads the n-gram rows it needs from disk. Plan for **110.69 GB of files** on a local SSD, plus free space for the build and download cache. Use one model process at a time. By default the worker reserves 4 GiB for the system and refuses to load at 3.25 GiB of swap. A new swap-out or a burst of compression stops the worker.

## See one fix and one regression before downloading weights

Run the following from the unpacked source with Python 3.11 or newer. The script runs four saved, inspectable Python files. It needs no model, network, packages or Mac.

```sh
python3 -B examples/replay.py
python3 -B examples/replay.py --all
```

- A cancellation arrives before an older booking. The [first proposal](examples/saved_highest.py) keeps the cancellation. Changing one word, “highest” to “lowest”, produces the [opposite decision](examples/saved_lowest.py). The full replay compares both answers on the same histories. They disagree on 127,720 of 157,781. Those are many checks of **one** problem.
- An earlier command-line run tried to find unused program settings. The [first submission](examples/saved_first.py) passed 8 of 10 checks. Given a failure, the [retry](examples/saved_retry.py) passed 7 of 10. The retry fixed the example it saw and broke an existing behavior. The short replay shows both cases with a new setting name.

For a real repair, bring one example of the bug and one example of something that must keep working. Run both on the exact file you would keep. A new answer can be worse.

## Run the model on a Mac

Use the Xcode command line tools, Python 3.11 or newer and a native arm64 shell. In the source directory run

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt huggingface_hub
make -j2 hy4
make test-hy4
```

The tests above run offline without weights. Check how much space the missing files will take before downloading. The plan reads local metadata only.

```sh
REPO=ivp5/Hy4-flash-ds4-m1
MODEL="$PWD/models/hy4_served"
python3 hy4/get_model.py "$REPO" "$MODEL" --plan
python3 hy4/get_model.py "$REPO" "$MODEL"
python3 hy4/check_install.py "$MODEL"
python3 hy4/ask.py "$MODEL" 'What is the remainder when 71 is divided by 8?'
```

The downloader uses [the hf CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). It fetches four files from this conversion and links the [pinned AngelSlim IQ2_AH second shard](https://huggingface.co/AngelSlim/Hy4-flash-GGUF/blob/c50d4dd30be42f2b91138e5731de0e2f32ad56b2/Hy4-flash-IQ2_AH-00002-of-00002.gguf) under the expected filename. If you have that shard elsewhere, add `--reuse-second /path/to/that.gguf` to the plan and download commands. Keep the link target in place. The download ends with a full SHA-256 check against [the file manifest](hy4/release.json). If all five files are already in place you can just run `python3 hy4/verify_files.py "$MODEL"` before the install check. Use only verified files. The prompt formatter reads a template from the model.

The install check sends two recorded requests to one native worker and compares the tool call and receipt token for token. Expect `Passed both turns`. It checks a specific conversation. It does not invoke a real tool or measure coding ability. Each call to `ask.py` starts a new worker. Text goes to stdout and diagnostics to stderr. On this M1 Max the two booking commands took 5.59 and 27.38 seconds overall to produce 103 and 106 tokens. Native generation took 1.95 and 1.99 seconds. Two observations cannot predict your runtime. Setup, reading the prompt and closing the worker can dominate a short request.

## Reuse one worker

For repeated prompts, send one JSON object per line. Keep stdin open for more requests. Closing it releases the worker. Each prompt must include all the context it needs.

```sh
python3 hy4/ask.py "$MODEL" --batch --max-tokens 96 <<'JSON'
{"prompt":"Sort these numbers in increasing order. Return JSON only. [31, 7, 2]"}
{"prompt":"Sort these numbers in increasing order. Return JSON only. [31, 7, 2, 5]"}
{"expected":{"test":"ok"},"observed":{"a":{"test":"fail"},"b":{"test":"ok"}}}
JSON
```

Read one JSON reply per line. Prompt replies contain `answer`, `ids`, `generated` and `reason`. Check for `length` before using an answer. The third request compares supplied test results exactly, returns every matching name and generates zero tokens. It neither runs tests nor starts the worker. Repairs with `--repair` use the single-request interface.

On a 64 GB M1 Max we compared two experimental builds with the same memory budget. One assigned cache space by layer. The other shared slots across layers. The times below include the first request separately and sum the two follow-ups in each sequence. Both builds used overlap and fused reduction. These comparisons isolate cache layout, with one sequence per workload and a different launch order on each.

| Request sequence | First, fixed / shared | Two follow-ups, fixed / shared |
| --- | ---: | ---: |
| Sorting | 14.99 / 21.49 s | 8.74 / 2.83 s |
| Incident log | 21.17 / 19.89 s | 9.36 / 1.56 s |

The first sorting run cost more overall with the shared pool. Metal compilation can dominate startup. The current loader keeps source labels stable when the checkout moves. A first compilation can still take several seconds.

## Memory settings

The launcher streams all routed layers by default. It reads selected experts on demand, overlaps independent work with storage reads, and keeps reusable slots across layers. The dense weights stay resident. The worker fuses the down projection and weighted sum on eligible batches. The cache budget allows up to 18 GiB of additional expert banks, rounded down to fit the memory available at launch. The worker can still refuse admission.

- Set `DS4_M1_EXPERT_CACHE_MIB=0` to keep only the working bank.
- Set `DS4_M1_STREAM_LAYERS=1` through `41` to stream only the first consecutive routed layers. Fewer streamed layers require more memory for resident experts.
- Set `DS4_M1_STREAM_LAYERS=0` to request the resident 32,768-token configuration. The default streaming context holds 4,096 tokens including the response.

The default swap limit can reject memory left over from an earlier workload. If the system has free RAM and swap is stable, add `DS4_M1_QUIET_SWAP=1` to the command. This requires half a second with no new compression or swapouts. The 4 GiB reserve remains in force. Any new swapout, increase in swap usage or 16 MiB of new compression stops the worker. Exit 77 means admission failed. Exit 76 means pressure rose after launch.

## A repair you can check

The original [dispatch board](examples/dispatch.py) retains stale appointments. The request gives the rule. The model must write the method. This CLI does not run tests, apply changes to your repository or do a second round of editing.

```sh
python3 hy4/ask.py "$MODEL" \
  'Events arrive in arbitrary order. For each booking only its highest revision controls both the time and whether it is active. Return active (start, booking) pairs sorted by start and then booking. Each revision is unique within a booking.' \
  --repair examples/dispatch.py --function Schedule.board --focus \
  --output dispatch.proposed.py --max-tokens 512
diff -u examples/dispatch.py dispatch.proposed.py
```

Read the diff before executing anything. The following checker **runs the supplied file**. Use an isolated environment for generated code.

```sh
python3 examples/check_dispatch.py examples/dispatch.py
python3 examples/check_dispatch.py dispatch.proposed.py
```

The first command is expected to fail. Run the two lines separately if your shell stops on errors. It passes 52,730 of 157,781 histories. In one M1 Max run the model returned a 103-token proposal that passed all 157,781. The checker tries every arrival order over five booking revisions, each absent, cancelled or active at one of two times. It tests one task. It provides no estimate of success on other programs.

For the opposite request, change “highest” to “lowest” and use a different output file. Run the checker with `--lowest`. A correct proposal for this rule fails the default checker.

## Try your own file

- Give `--function name` or `--function Class.method` to replace one definition. Without `--focus` the model also sees the surrounding file. Use focus for a self-contained definition. Omit both switches to ask for a complete replacement file.
- The input must be UTF-8 Python. The command compiles the proposed source and writes to a **new** path. Compilation checks syntax. Review the diff and test the behavior yourself.
- The prompt and output allowance together must fit 32,768 tokens, or 4,096 when streaming experts via `ask.py`. The default output allowance is 512. Exit 3 means generation reached the limit. Exit 4 means a byte-identical repair. Neither writes a proposal.
- On a lock or memory refusal, let the other worker finish or free memory. On a checksum error inspect the reported path and link target before fetching it again. For a failed install check, record the source revision, Mac chip, RAM, macOS version, exit code and first error. Keep private prompts and source code out of bug reports.

The preview supports single requests and JSON Lines batches. The preview uses speculative decoding, a full draft vocabulary head and custom Metal kernels. It can make errors, repeat text or exhaust its budget. Matching the cloud model is an open question.

## Credits and terms

This AI-assisted port builds on [ds4](https://github.com/antirez/ds4). See the [MIT license](LICENSE), [iris attribution](third_party/iris/LICENSE) and [additional terms](licenses/Apache-2.0.txt). Tencent produced the original model. [AngelSlim](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) published the source GGUF. The conversion changes 443 dense projections in the first shard and supplies the matching tensor lists and token mask. The second shard is unchanged. The [Tencent Hy License](licenses/Tencent-Hy-1.0.txt), including section 10, applies to model use and distribution. See [NOTICE](NOTICE) for the changes.
