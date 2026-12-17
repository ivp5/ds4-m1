# Performance and Benchmarking

[README](../README.md)

## Measured speed on a 64 GB M1 Max

| Model and workload | Decode (tok/s) | Prefill (tok/s) | Result |
| --- | ---: | ---: | --- |
| [DeepSeek V4.1 Flash 1017](DEEPSEEK_M1.md#speed-m1-max-64-gb) · Nov 19, 1,045 MHz | **41.1** | **312.5** | 15/15 coding tasks · 17.9 s per task |
| [Hy4-flash](#hy4-on-m1-max) · three LiveCodeBench Hard repairs | **28.3** | **191.2** | 3/3 solved · 69.83–77.94 s per task |
| [Hy4-flash](../HY4.md#review-a-checked-proposal) · short booking edit, two runs | **57.7** | **210.9** | Both passed 157,781 histories · 6.67 s and 9.63 s |

Decode counts generated tokens. Prefill counts input tokens processed. Each rate divides total tokens by total seconds in that phase, excluding startup and tool checks. The two models ran different workloads.

Compare the same checkpoint, quantization, context, and sampling settings.
Record the commit and whether weights were resident, streamed, or distributed.
Run both orders under ordinary load and keep every assigned run, including
failed or restarted ones. Report cold startup separately.

## DeepSeek V4.1 Flash 1017 on M1 Max

The November 19 M1 release solved all 15 coding-agent tasks at 595 tokens and 17.9 seconds per solution. The earlier November 8 release solved the same 15 at 822 tokens and 20.1 seconds. The separate November 19 run on 10 fresh bugs solved 10/10 at 2,369 tokens and 108.6 seconds per solution.

The [original speed table](DEEPSEEK_M1.md#speed-m1-max-64-gb) calls this a 16-task session. The first task warmed up the process. The 15 scored tasks generated 8,929 tokens in total and passed all 15 suites. At a mean GPU clock of 1,045 MHz, measured speed was **41.1 tok/s decode and 312.5 tok/s prefill**. See the [full release record](DEEPSEEK_M1.md#earlier-release) for the clock projection, WikiText, router fidelity and perplexity.

## Hy4 on M1 Max

| Workload | Decode | Prefill | Drafts accepted | Verify passes (tokens/pass) | Repeated 8-grams | Independent checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Three Hard repairs | 5,444 / 192.30 s = **28.3 tok/s** | 3,019 / 15.79 s = **191.2 tok/s** | 3,507/6,831 | 1,937 (2.81) | 100/1,536 | tests PASS 28/28, 28/28, 27/27 |
| Booking edit, two runs | 276 / 4.78 s = **57.7 tok/s** | 928 / 4.40 s = **210.9 tok/s** | 228/324 | 48 (5.75) | 20/262 | tests PASS 157,781/157,781 twice |

The short edit committed 5.75 tokens per verification pass, compared with 2.81 for the hard repairs. The summary includes all five passing runs below. The three runs marked “earlier” used the preceding version, which exhausted its reply budget on each repair.

One 64 GB M1 Max under ordinary concurrent load. Native Metal agent from `a6f62cfd158a` and a follow-up on the shared launcher at `83d883834f8d` with [the public conversion](https://huggingface.co/ivp5/Hy4-flash-ds4-m1) on SSD. The engine selected the resident layers and expert cache at startup. Each row starts a new process. OS file pages may still be warm. The last column includes model startup, file operations, the agent’s own checks and shutdown. Independent grading ran afterwards.

| Task | Independent result | Prefill rows / seconds (rows/s) | Generated IDs / seconds (tokens/s) | Drafts accepted | Verify passes (IDs/pass) | Repeated 8-grams | Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Booking, release | tests PASS 157,781/157,781 | 464 / 2.35 (197.4) | 138 / 2.44 (56.6) | 114/162 | 24 (5.75) | 10/131 | 6.67 s |
| Booking, shared launcher | tests PASS 157,781/157,781 | 464 / 2.05 (226.3) | 138 / 2.34 (59.0) | 114/162 | 24 (5.75) | 10/131 | 9.63 s |
| 3345, earlier | No proposal | 929 / 4.42 (210.2) | 3072 / 108.15 | 1970/4135 | 1101 (2.79) | 10/512 | 114.78 s |
| 3345, release | tests PASS 28/28 | 948 / 3.95 (240.0) | 1775 / 63.30 (28.0) | 1158/2191 | 617 (2.88) | 83/512 | 69.83 s |
| 3382, earlier | No proposal | 1054 / 4.75 (221.9) | 3072 / 108.94 | 1967/3899 | 1105 (2.78) | 18/512 | 116.23 s |
| 3382, release | tests PASS 28/28 | 1073 / 8.00 (134.1) | 1791 / 66.33 (27.0) | 1094/2227 | 697 (2.57) | 12/512 | 77.94 s |
| 3414, earlier | No proposal | 979 / 4.29 (228.2) | 3072 / 100.86 | 2018/3891 | 1053 (2.92) | 9/512 | 107.43 s |
| 3414, release | tests PASS 27/27 | 998 / 3.84 (259.9) | 1878 / 62.67 (30.0) | 1255/2413 | 623 (3.01) | 5/512 | 70.06 s |

Both booking runs produced the same proposed file. The separate `make hy4-demo` runs verified a random ticket and exact file edit in 6.22 s and 28.22 s, respectively. The demo times include startup. On each build, `ds4-server --hy4` passed 8/8 integration checks, including matching streamed and non-streamed output, a stop inside a chunked response, a typed tool argument with leading zeros, a fresh tool result and orderly shutdown.

### Read the numbers

- [Booking board](../HY4.md#review-a-checked-proposal) used the default 4,096-token context and a 768-token reply limit. The checker visible to the agent knows four examples. The separate grader enumerates five revision slots and every arrival order. It can distinguish highest from lowest revision on 127,720 of the 157,781 histories.
- The hard examples use [LiveCodeBench Code Generation Lite, test2](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test2.jsonl). Each starts with the supplied class and method signature plus `return None`. The agent sees the problem and feedback from the public tests. We grade the proposed file on public and hidden cases, with no retry of the process. A missing proposal counts as a miss. This is a repair exercise, separate from a standard pass@1 evaluation.
- For the coding examples we used `--propose` with an empty `--chdir`, `--check`, `--think -c 8192 -n 3072` and the same request on both versions. The earlier candidate `99a56f9b` could exhaust the whole budget in reasoning. The new one reserves up to 1,408 remaining tokens including the closing token, capped at half the available reply, and lets the model edit numbered lines. IDs 3345 and 3382 were known regressions. We drew 3414 after freezing both binaries and the grader, excluding prior contest IDs, normalized problem series, IDs and matching descriptions from this experiment log. We did not audit model pretraining. Placement varied. The earlier builds mapped 35, 37 and 37 routed layers in task order. The release mapped 37, 37 and 41 respectively. All six processes ran once, with no restarts. These timings cannot isolate a kernel speedup.
- Time one request with `/usr/bin/time -p env HY4_PASSLOG=1 DS4_HY4_TRACE=1 ./ds4-agent --hy4 …`. Keep the log private. For each `hy4 serve: kept` line, sum `fed` and `made` and their phase seconds. Divide work by phase time. Wall time also includes work outside those phases. Repeated 8-grams count windows ending in the last 512 IDs of each reply that occurred earlier in that reply.
- The greedy agent can draft from a shortlist of 17,408 token IDs and copy prompt spans. Verification scores the full vocabulary. During reasoning the runner may accept a close alternative. Treat throughput and correctness as separate observations.

## Hy4 route publication on M1 Max

With a streamed layer, the CPU needs the router's selected IDs. The shared
expert and the routed input projection only need the normalized layer input.
The default records a Metal event after the router, encodes both independent
projections in the same command buffer and submits it once. The CPU can fill
missing records as soon as the event fires. The next ordered command consumes
the projections and the filled records.

Two prompts used opposite orders of the same build with 20 streamed layers,
11 bank equivalents, full routing and identical requests. Each arm produced
160 IDs per prompt. The selected IDs and the read invoices agreed on both.

| Work | Separate buffers | Route event |
|---|---:|---:|
| 505 prompt rows, 50 decode passes | 6.20 s prefill, 10.64 s decode | 6.85 s prefill, 10.45 s decode |
| 499 prompt rows, 62 decode passes | 7.62 s prefill, 13.55 s decode | 6.02 s prefill, 11.23 s decode |

One submission disappears at each of 2,240 streamed decode boundaries.
The generation totals were 24.19 and 21.68 seconds. These are two short
paired traces. They do not estimate a sustained speedup or solve rate.
For a local comparison, use identical requests with `HY4_PASSLOG=1`,
set `DS4_M1_ROUTE_EVENT` to 0 and 1 in turn, and record actual bank count,
accepted drafts, passes, prompt rows, generated IDs and checks. Compare
both arms with the same number of resident layers.

## Context sweeps

`ds4-bench` measures prefill and generation at successive context frontiers:

```sh
./ds4-bench -m ds4flash.gguf \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128
```

Each prefill number measures the newly added interval. Generation uses a fixed
greedy, non-EOS probe. The benchmark normally restores a memory snapshot after
each probe; network TP/pipeline runs and snapshots beyond its memory limit use
prefix replay instead. Do not interpret replay time as continued-prefill speed.

Use `--step-mul F` for exponential context spacing. Output is CSV, including
prefill throughput, generation throughput, and snapshot size when available.
The prompt is the cleaned public-domain *I Promessi Sposi* text in
[speed-bench](../speed-bench/README.md).

Prefill defaults are configuration-specific: ordinary DeepSeek uses 4096-token
chunks, CUDA TP uses 2048, and long PRO prompts may use 8192. GLM chooses its
own chunks and rejects `--prefill-chunk`. The strict DeepSeek API-vector test
pins 2048; do not generalize that setting to every benchmark.

## Recorded Flash Q2 baseline

These existing sweeps use 2048-token intervals and 128 generation tokens per
frontier. They are recorded baselines, not measurements of every subsequent
commit. Full data: [M5 Max](../speed-bench/m5_max.csv) and
[DGX Spark](../speed-bench/gb10.csv).

| Machine | Context | Prefill | Generation |
| --- | ---: | ---: | ---: |
| M5 Max, 128 GB | 2048 | 790.18 t/s | 39.35 t/s |
| M5 Max, 128 GB | 16384 | 572.53 t/s | 36.14 t/s |
| M5 Max, 128 GB | 32768 | 557.04 t/s | 34.36 t/s |
| M5 Max, 128 GB | 65536 | 398.50 t/s | 27.64 t/s |
| DGX Spark, 128 GB | 2048 | 825.76 t/s | 18.05 t/s |
| DGX Spark, 128 GB | 16384 | 872.44 t/s | 15.10 t/s |
| DGX Spark, 128 GB | 32768 | 855.94 t/s | 14.43 t/s |
| DGX Spark, 128 GB | 65536 | 822.98 t/s | 13.84 t/s |

![M5 Max Flash Q2 throughput](../speed-bench/m5_max_ts.svg)

Historical PRO Q2 measurements on the M3 Ultra are retained in this chart:

![PRO Q2 on M3 Ultra](../speed-bench/pro_model_m3_ultra_ts.svg)

## What to compare next

- For SSD streaming, record the effective cache and distinguish cold startup
  from a warm cache.
- For multiple sessions, report both individual latency and aggregate
  throughput. Ordered fallback is not native batching.
- For DSpark/MTP, compare plain decode too. A faster drafter path can still be
  slower than ordinary decoding on an unpredictable prompt.
- For TP, keep quantization and prompt equal; comparing resident Q4 on two
  machines with streamed Q4 on one measures capacity benefits as well as parallelism.

Recent focused TP and DSpark comparisons, including their limitations, live in
[QA_BEFORE_RELEASES.md](../QA_BEFORE_RELEASES.md). Use its speed-regression
procedure rather than accumulating one-off timings in the main README.
