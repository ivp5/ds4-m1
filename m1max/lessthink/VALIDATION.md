# LessThink validation on 1 January 2027

## Current port on upstream `385d65d`

All 66 files in the updated 1214 pack passed length and SHA-256 verification.
Cache identity version 3 separates LessThink sessions from the earlier
ports. The [20-task benchmark](results/README.md) still applies only to the
original engine.

The two stock and two disabled runs produced byte-identical results at all
three logit checkpoints and for the eight greedy tokens. All runs waited
for every routed expert.

| RMS difference between evaluation paths | Stock or disabled | Strength 1 |
| --- | ---: | ---: |
| 40 tokens, prefill versus incremental | 0.356318 | 0.320179 |
| 288 tokens and a four-token suffix, full versus incremental | 0.306320 | 0.513755 |

On the longer input the two evaluation paths differed more with LessThink
enabled. Both paths chose the same next token in each mode. These figures
measure numerical differences within a mode and cannot predict task quality.

- Metal API and shader validation passed. The real engine restored packed
  sessions with and without a saved next-token rule. Matching restore and
  switching off, on and off again both gave zero logit RMS difference.
- The 1,964-token agent prefix used upstream's precomputed memory only when
  LessThink was off. With LessThink enabled, a tool result exercised 64
  upper-layer rows and 66 rows that stopped after the key and value writes.
- The engine rejected mixing LessThink with Blackfrost or DEFUSED in both
  activation orders. It accepted Blackfrost and DEFUSED together when
  LessThink was off.
- CLI replay, interactive agent recall across both changes, two loopback
  server requests, cache isolation and the generated image test passed.
- All 52 harness tests, four converter tests and four historical record
  checks passed. Preflight reproduced all 20 frozen bugs and verified their
  reference fixes.

### Reproduce the stock check

Start from the repository root after [building and installing the direction](README.md).
Use a fresh directory. The script verifies the archived build inputs against
Git and links the fixture separately against each set of release objects.

```sh
T=m1max/lessthink
mkdir -p misc
W=$(mktemp -d "$PWD/misc/lessthink-compare.XXXXXX")
mkdir "$W/stock"
git archive 385d65d m1max | tar -xf - -C "$W/stock"
make -C "$W/stock/m1max" -j4
python3 -B "$T/test_disabled.py" --stock "$W/stock" --stock-archive-revision 385d65d \
    --edited . --pack models/deepseek_1214 --vector "$T/direction.f32" --work "$W/parity"
```

## Previous port on upstream `d724287`

The release under test was `31440d5`. The machine was an M1 Max with
64 GiB of memory on macOS 27.3. Both builds used the same 1214 pack and
their own kernels. Cache identity version 2 separates this port from the
first implementation. The existing 20-task timing comparison belongs to
the [earlier engine](results/README.md). No tasks were scored on these builds.

### Release comparison

The [comparison data](results/parity-d724287.json) record two runs per mode
with every expert available. Stock and disabled returned **identical logits**
at all three checkpoints and identical eight-token greedy sequences on both
runs. Startup with no installed direction passed. The diagnostic build
observed zero projections when disabled.

| RMS difference between evaluation paths | Stock or disabled | Strength 1 |
| --- | ---: | ---: |
| 40 tokens, prefill versus incremental | 0.395041 | 0.352003 |
| 288 tokens and a four-token suffix, full versus incremental | 0.736524 | 0.193390 |

The longer fixture's maximum absolute differences were 4.03494 and 0.95255
respectively. The enabled spread stayed within the stock spread on these
fixtures. This only checks path consistency. It says nothing about task quality.

### Coverage

- Synthetic Metal checks passed with API and shader validation. On sampled
  model contributions, maximum relative L2 error against FP64 was 3.08 × 10⁻⁸
  or less and maximum full-strength normalized residual was below 5.52 × 10⁻⁹.
- Short evaluation covered the embedding and 82 GPU sites at strengths 0.5
  and 1. Page prefill covered 81 sites because the scheduler skips the last
  FFN. The tests counted 40 padding rows excluded and three KV-only rows
  in a 133-token prefill.
- Session tests covered two sessions, failed enable, changed vector and
  strength, mismatched payloads and restore. Matching restore and off/on/off
  produced zero logit RMS difference. One of three speculative proposals
  was accepted. After rewind, RMS difference was 0.279849, within the
  fixture's numerical tolerance. A nonresident rewind replayed seven rows.
- CLI and interactive agent recalled a word across changes. The CLI encoded
  a generated blue PNG and acknowledged it without naming its color. It
  identified the color after enabling LessThink and again after disabling it.
  No natural photograph was tested.
- A repeat of the initial server smoke check hit the 12-token limit without
  the expected word. The final check waits for every expert, asks explicitly
  for one word and allows 32 tokens. Both loopback requests and cache
  isolation passed twice under those conditions. Two further server launches
  with default expert skipping also passed the revised requests. The initial
  failure was not isolated to any single setting.
- Both native agents reached the ready marker, opened the expected pack,
  used the shell in disposable sandboxes and exited cleanly. The edited
  release reported the expected version 2 identity and direction at strength 1.
- All 50 harness tests, four converter tests and four historical record checks
  passed. Preflight verified the hardware and both storage locations,
  reproduced each of the 20 bugs and confirmed the expected behavior on its
  reference fix. The selected regressions passed in both states. In a separate
  simulation, stock startup failures in both run orders retained the full
  penalty through resume, blind review and report generation.
- In both run orders a test process exited immediately after saving a
  LessThink startup failure, timeout or identity mismatch. All 24 restart
  attempts across 12 simulated interruptions blocked retries and preserved
  the failure record and earlier scores. Separate tests confirmed that
  genuine external interruptions still allow both arms to run again.

## Historical port validation

These results apply only to the original edited release `54c1d79`.

Hardware was an Apple M1 Max with 64 GiB of unified memory and an internal
SSD on AC power. The host ran macOS 27.3 (26C62) with Apple clang 21.0.0.
Both releases were built with the native m1max Makefile in separate worktrees.
Stock was `f15e04d` and the edited release was `54c1d79`. See the
[frozen comparison](bench/comparison.json) for full revisions and hashes.

The 64 files in the shared 1214 pack passed length and SHA-256 verification
against manifest `d114838e9ab7a684cd4cfa911e13aaacd706f229b5073ff7760a3c74e68b1cf2`.
CBNCBN's pinned source direction converted to 20,480 bytes with SHA-256
`2ecd58d699e0e1aea722c255f5b88dc525bc165bb0d39b31151595e3dccbcf4c`.
Its FP64 norm after conversion was 1.0000000004557337.

### Numerical and behavioral checks

| Check | Observation |
| --- | --- |
| Converter | Two tests passed, including invalid arrays and a singleton-axis round trip. |
| Synthetic Metal | Passed with API and GPU shader validation. Includes zero, parallel, orthogonal and adjacent rows, key and padding preservation, an excluded image row and a weighted-sum comparison. |
| Sampled FP32 output versus FP64 | Maximum relative L2 error 3.115 × 10⁻⁸ or less. Maximum full-strength normalized residual 5.877 × 10⁻⁹ or less. |
| Ordinary target computation | One embedding, both Engram values, 40 attention and 40 FFN writes per valid short row. Checked the 82 GPU sites at strengths 1 and 0.5 plus the embedding. |
| Tiled prefill | 81 GPU sites sampled at full strength. The native scheduler skips the final FFN on these rows. A separate 133-token input produced three KV-only rows at layer 20. |
| Incremental and speculative | 40 padding rows excluded. Three candidates proposed, one accepted. The restored prefix had logit RMS difference 0. A nonresident rewind replayed seven rows. |
| Session safety | Two sessions invalidated together. Matching-session restore and off/on/off each produced logit RMS difference 0. Stock, changed strength and changed direction payloads were rejected when incompatible. A failed enable left live state intact. |
| Release controls | All three clients rejected invalid strengths. The local CLI replayed a remembered word across both changes. Two loopback chat requests passed in a separate server KV directory. |
| Interactive agent | A separate unscored terminal session checked status, enabled strength 1, rejected invalid input, disabled the edit and exited cleanly. The agent recalled the original code word on both subsequent turns. |
| Benchmark preflight | 37 harness tests passed. All 20 new checks failed on the broken source and passed with just the permitted reference files overlaid. Each selected existing regression passed on both states. Both native agents reached the exact ready marker, ran a shell task and exited cleanly. |

The release comparison linked each worktree's own engine objects and used its
own kernels. It waited for all experts. Two runs per mode used a fixed 288-token
prompt and four additional tokens. Stock and patched-off returned identical
logits at all three checkpoints and the same eight greedy tokens in every
comparison. Neither stock nor patched-off needed a direction file. The
diagnostic build counted zero disabled projection writes.

| Fixture | Stock or disabled RMS | Enabled RMS |
| --- | ---: | ---: |
| 40 tokens, full prefill versus one token at a time (diagnostic build) | 0.421384 | 0.436411 |
| 288 tokens plus four-token suffix, re-prefill versus incremental suffix (release objects) | 0.296196 | 0.416148 |

The enabled model had a larger prefill versus incremental spread on both
fixtures. On the longer fixture maximum absolute logit differences were 1.58433
for stock and 2.37696 for enabled. This measures differences between two
native evaluation paths within each mode. It does not establish parity
between those paths or with a separately quantized adapter. The per-site
FP64 tests check the projection itself before subsequent model rounding.

The image exclusion check used synthetic encoder output. A complete
photograph-to-answer session remains untested. The [scored benchmark](results/README.md)
used only the non-interactive protocol. The interactive agent check ran
after scoring, with the same edited release, greedy decoding and a separate
32,768-token context.
