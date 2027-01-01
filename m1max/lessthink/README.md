# LessThink for the 1214 engine

LessThink is an optional inference-time projection for the native M1 Max engine.
The default strength is zero. It changes model behavior, so evaluate it on the
workloads that matter to you. The 1214 pack and the stock manifest stay unchanged.

In the [historical paired M1 Max run](results/README.md), both agents passed
the frozen functional checks on all 20 tasks. LessThink produced 18
scope-compliant submissions and used 28.24% less total attempt time before
cleanup. The run used `f15e04d` and `54c1d79`. The current port, based on
`385d65d`, has not been benchmarked.

## Install and enable

Run from the repository root on an Apple Silicon Mac with Metal, the command
line developer tools and uv. If upgrading an older 1214 pack, run
`make deepseek-setup` to add upstream's `taught/beginning.bin` and
`dense/upper_keys.bin`. The converter downloads just the pinned direction.
For an offline conversion, add `--input /path/to/direction_r.npy`. See
[provenance and normalization](SOURCE.md).

```sh
make -C m1max -j4
uv run m1max/lessthink/convert.py --output m1max/lessthink/direction.f32
m1max/ds4 --model models/deepseek_1214 --lessthink 1
```

The same two flags work with `ds4-agent` and `ds4-server`. Pass
`--lessthink-file /path/to/direction.f32` for another location. Its companion
metadata must be at `/path/to/direction.f32.json`. Supplying only the filename
leaves the feature disabled. The loader checks the FP32 length, finite values,
unit norm and sidecar SHA-256. A custom vector and sidecar must come from a
trusted source. The checksum detects mismatched files. A forged pair could pass that check.

In either local interactive client, use `/lessthink` for status and
`/lessthink 0.5` or `/lessthink off` between turns. The next turn replays
the transcript. A session without a replayable transcript must be restarted.
The server uses a fixed setting for its lifetime. Disable Blackfrost, DEFUSED
and any other steering before enabling LessThink.
Select vision before turning on LessThink.

## Projection and rollback

For each text row the engine projects the FP32 embedding once, then copies it to
the four streams. The raw helper remains available to DSpark. The native
attention correction runs before the projection on short inputs and pages. The
combined FFN contribution receives the same edit before residual mixing.
Engram has one shared value per token and four independent keys. One Metal
threadgroup owns each value. The edit never touches the gate or keys. The
normal short path uses the existing fused attention mix when disabled.

The operation is `y -= strength * r * dot(r, y)`. The unit direction is held
in a single shared Metal buffer. No additional model weights are installed.
The diagnostic build captures samples. Release builds do no diagnostic copies.

The cache namespace and native payload identity cover the projection version,
exact FP32 strength, vector digest and local pack file identities. Replacing
or touching those files can cause a conservative miss. Run the separate pack
verifier for content verification. The agent can replay saved text instead of
importing KV. Imports of incompatible native payloads are rejected.
With LessThink enabled, the engine keeps the memory it computes for the
agent prompt. With LessThink off, it uses upstream's precomputed prefix.

To roll back, omit the option, set it to zero, or use `/lessthink off`.
Restart the server without the flag. Stock-format caches are used again.
Both optional direction files may be removed after disabling. A pre-edit
executable must retain its own matching kernels and helpers.

## Checks

Run one engine process at a time. Use a new scratch directory for each test run.

```sh
T=m1max/lessthink
P="$PWD/models/deepseek_1214"
D="$PWD/$T/direction.f32"
W="$PWD/misc/lessthink/checks"
mkdir -p "$W"
uv run --with numpy python -B "$T/test_convert.py"
python3 -B "$T/verify_pack.py" "$P" "$W/verified.json"
make -C m1max -j4 all test-math test-engine
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 m1max/test-math m1max/kernels.metal
m1max/test-engine "$P" "$D" "$W"
python3 -B "$T/test_clients.py" "$P" "$D" "$W/clients"
uv run --python 3.14.7 python -B "$T/test_interactive.py" "$P" "$D" "$W"
python3 -B "$T/test_results.py"
```

The real-engine fixture checks before/after samples against FP64, strengths
zero, half and one, rejected data, matching and mismatched payloads, rollback,
multiple sessions and speculative verification. With the optional vision
encoder installed, append `--vision` to the client test to check image input.
The interactive test uses a disposable terminal and requires the engine lock
file created by a prior engine run. The results check is offline and needs
Python. Git history is needed to verify the original harness sources. The
stock comparison accepts a clean worktree or a verified stock source archive.

See the [validation results](VALIDATION.md) and [paired benchmark instructions](bench/README.md).
