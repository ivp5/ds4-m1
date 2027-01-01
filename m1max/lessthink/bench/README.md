# Paired 1214 coding benchmark

The recorded comparison used stock `f15e04d` and edited `54c1d79`.
Neither the `d724287` nor the `385d65d` port has been scored in this benchmark.

This is a new set of 20 historical fixes, four each from Dulwich, markdown-it-py,
Peewee, pyparsing and SQLGlot. The upstream aggregate does not specify enough
revisions and tests to recreate its 17 tasks. None of its scores enter this
comparison. The Presto substring case concerns compatibility with a deployment
requiring canonical spelling. Each concise report is written from the bug's
observable behavior. No reference diff or hidden test is supplied to the agent.
See [the measured results](../results/README.md) to inspect the original
records or regenerate the tables without running inference.

Each directory under [cases](cases) pins the broken and reference commits, prompt,
allowed production files, dependencies and regression commands. The two relative
difficulty bands per project reflect the expected scope of the fix and number of
interacting behaviors. These are judgment calls made before inference. Each
project has an A-first and a B-first pair in each band. The seed is 1214.
[comparison.json](comparison.json) records the exact order, pair seeds, hashes
of the files, scripts, native releases and verified pack manifest for this run.
The complete machine-local manifest additionally includes file identities,
absolute paths, installed dependency digests and both archives for each task.

## Provision once

Use an M1 Max with 64 GiB on AC power. Keep both the model pack and the
benchmark workspace on internal SSD storage. Stop competing inference
processes and keep normal macOS file caching. Use the repository root as the
starting directory and a new empty scratch location. The example below targets the current
engine and checks the version 3 identity. For the historical comparison use
`f15e04dd6b9b0847fc329bbe9a204186867b2a3a` and
`54c1d796b741ad5add53a4113e8288f156058eaa` as STOCK and EDITED. The latter
is on the preserved `feature/lessthink-1214` branch. The exact version 1
benchmark scripts are also in commit `c71afd8`. Use a separate freeze and
state directory per comparison. Never resume a different release's run.

```sh
STOCK=385d65d8fb727555f5eed0dea88f6eca150f43e0
EDITED=$(git rev-parse HEAD)
B="$PWD/m1max/lessthink/bench"
T="$PWD/m1max/lessthink"
W="$PWD/misc/lessthink/paired-$STOCK"
P="$PWD/models/deepseek_1214"
D="$W/direction.f32"
mkdir -p "$W/repos"
git worktree add --detach "$W/stock" "$STOCK"
git worktree add --detach "$W/edited" "$EDITED"
make -C "$W/stock/m1max" -j4
make -C "$W/edited/m1max" -j4
uv run "$T/convert.py" --output "$D"
python3 -B "$W/edited/m1max/lessthink/verify_pack.py" "$P" "$W/verified.json"
python3 -B "$T/test_disabled.py" --stock "$W/stock" --edited "$W/edited" \
    --pack "$P" --vector "$D" --work "$W/disabled-01"
```

The stock comparison links a small fixture to each release's own objects. It
repeats prefill, incremental, full re-prefill and greedy generation with all
experts available. Check both the disabled gate and the measured differences
between prefill and incremental evaluation. Run the numerical, cache and
client checks on the corresponding edited release before scoring. Reuse the same pack receipt.

Acquire the five public source histories and locked packages during preparation.
The agent cannot access these repositories. Only `git archive` exports are used.
Pinned documentation symlinks within a source archive are materialized as plain
files. Links outside the archive and submitted symlinks are rejected.

```sh
git clone --bare https://github.com/jelmer/dulwich.git "$W/repos/dulwich"
git clone --bare https://github.com/executablebooks/markdown-it-py.git "$W/repos/markdown-it-py"
git clone --bare https://github.com/coleifer/peewee.git "$W/repos/peewee"
git clone --bare https://github.com/pyparsing/pyparsing.git "$W/repos/pyparsing"
git clone --bare https://github.com/tobymao/sqlglot.git "$W/repos/sqlglot"
uv venv --python 3.14.7 "$W/venv"
PY="$W/venv/bin/python"
uv pip install --python "$PY" --require-hashes -r "$B/cases/markdown-lock/requirements.lock"
```

For an offline install add `--offline --no-index --find-links "$W/wheelhouse"`
with the six wheels in [wheels.json](cases/markdown-lock/wheels.json). Keep the
venv entry point, including its final symlink. Calling its resolved base
interpreter bypasses the locked environment.

## Run the comparison

```sh
F="$W/frozen"
S="$W/results"
"$PY" -B "$B/runner.py" prepare --cases "$B/cases" --repos "$W/repos" \
    --output "$F" --stock "$W/stock/m1max/ds4-agent" --edited "$W/edited/m1max/ds4-agent" \
    --vector "$D" --pack-record "$W/verified.json" --seed 1214
"$PY" -B "$B/receipt.py" "$F" "$W/comparison.json"
"$PY" -B "$B/runner.py" preflight --frozen "$F" --state "$S"
"$PY" -B "$B/runner.py" warmup --frozen "$F" --state "$S"
/usr/bin/caffeinate -i "$PY" -B "$B/runner.py" run --frozen "$F" --state "$S"
```

Preflight checks the CPU, memory, AC power and the volumes holding the pack
and the results directory. Warm-up records both storage checks in
`warmup/hardware.json`. The runner repeats the checks before starting or
resuming scoring.

Preflight runs the harness tests and checks both states using the original
regressions and hidden checks. Only allowed production files are taken from the
reference. Inspect the broken-state logs to confirm the intended defect caused
each failure. Warm-up requires each native agent to perform an unrelated shell
write. The harness uses the native engine lock at
`~/Library/Caches/ds4m1/engine.lock` created during the model checks.

The sandbox denies network connections. Each attempt gets a fresh home, temp
directory and source tree with a one-commit local Git history. Its absolute
paths are identical in both arms. The stock shell helper uses a fixed temporary
filename pattern under /tmp. The sandbox permits only the six-character suffix
format and explicitly denies all matching files present at launch. Keep other
agents stopped throughout. The grader has a separate profile and reconstructs
from the frozen source, including any submitted new files when allowed.

Both arms use `--non-interactive --model "$P" --ctx 200000 --think-level 75
--batch off --seed PAIR_SEED`. B alone adds `--lessthink 1.0 --lessthink-file
"$D"`. All other model settings use native defaults. The harness discards
reasoning and text streams, verifies the waiting marker, checks B's identity
and confirms the live process has the expected expert and Engram files open.
The 900-second budget starts at prompt submission and includes tool runs,
verification and reconstruction. Startup and cleanup after a timeout are
recorded separately. Per-attempt evidence stays outside the next workspace.

## Interruptions and review

A completed pair is recorded atomically. Re-run `run` to continue from a clean
pair boundary. For a genuine external interruption, first verify that the
interrupted session has exited. Preserve the evidence and repeat both arms
with their original seed using the following command.

```sh
"$PY" -B "$B/runner.py" resume --frozen "$F" --state "$S" --recover-interrupted "$CAUSE"
```

Model errors, bad fixes and timeouts are outcomes. Never use recovery to retry
them. If stock (A) exits or times out before readiness, the runner records
startup separately, charges 900 seconds with zero post-ready time and finishes
the pair in its frozen order. A LessThink (B) startup failure, startup timeout
or identity mismatch blocks that freeze. If the runner stops after saving
the failure but before writing `blocked.json`, both `run` and `resume`
restore the block from the saved result and leave the pair in place.
Investigate the failure before preparing a new comparison.

```sh
"$PY" -B "$B/runner.py" review-export --state "$S" --review-file "$S/review.json" \
    --private-map "$S/map.json" --seed 42114
```

Review the shuffled diffs with their symptom reports and scope. Keep the mapping,
attempt logs, order and automated outcomes hidden from the reviewer. Reject test
weakening, grader tampering, fixture-specific shortcuts and out-of-scope changes.
Record exactly one decision per review ID in `decisions.json` as a JSON array.
Each entry has `review_id`, `decision` (`accept` or `reject`) and a `reason` for
each rejection. Acceptance cannot convert an automated failure into a solve.

```sh
"$PY" -B "$B/runner.py" review-apply --state "$S" --review-file "$S/review.json" \
    --private-map "$S/map.json" --decisions "$S/decisions.json" --adjusted "$S/reviewed.jsonl"
"$PY" -B "$B/runner.py" report --frozen "$F" --state "$S" --output "$S/report" \
    --reviewed-records "$S/reviewed.jsonl" --bootstrap-seed 1214
```

The report checks for 40 distinct attempts in the frozen order. It gives
verified solves, swaps, common-solve timing, the 900-second failure penalty,
actual time per verified fix and paired bootstrap intervals. The CSV contains
one row per pair. Keep the original `attempts.jsonl` alongside the reviewed copy.
