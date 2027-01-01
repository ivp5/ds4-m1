# Historical port validation on 1 January 2027

These results apply to the original edited release `54c1d79`. They do not
validate the later port based on upstream `d724287`.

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

## Numerical and behavioral checks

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
