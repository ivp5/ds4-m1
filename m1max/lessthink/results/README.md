# LessThink on 20 coding tasks

This historical comparison used stock `f15e04d` and the first LessThink
port `54c1d79`. The current port is based on `385d65d` and has not been
benchmarked. The timings below do not measure that later engine.

Both agents passed the frozen hidden and selected regression checks on all
20 tasks. In the original scored run LessThink had 18 compliant submissions.
Its two other submissions failed the frozen scope rules and were tested
separately afterward.

Total measured attempt time, excluding startup and subsequent cleanup, was
3,979.42 seconds for stock and 2,855.61 seconds for LessThink, a **28.24%**
reduction. That calculation includes the two submissions rejected for scope.
The time needed to make those submissions compliant was not measured.

| Measure | Stock | LessThink | LessThink minus stock |
| --- | ---: | ---: | ---: |
| Verified first attempts | 20/20 (100%) | 18/20 (90%) | −10 percentage points |
| Median on 18 shared solves | 116.05 s | 100.03 s | −16.03 s |
| Mean per task with failure penalty | 198.97 s | 203.15 s | +4.17 s |
| Total with failure penalty | 3,979.42 s | 4,062.90 s | +83.49 s |
| Actual time per verified fix | 198.97 s | 158.65 s | −40.33 s (−20.27%) |
| Verified fixes per scored hour | 18.09 | 22.69 | +4.60 |
| Total startup, excluded | 437.69 s | 452.45 s | +14.76 s |

The [generated report](report.md) calculates differences before rounding.
Both agents had 18 compliant submissions in common. Stock had two additional
compliant submissions. The grader stopped before running tests on the two
LessThink submissions because they violated the scope rules.

| Task | Stock | LessThink | Why LessThink failed |
| --- | ---: | ---: | --- |
| [markdown-it-py-04](../bench/cases/markdown-it-py-04/prompt.txt) | 95.67 s | 98.61 s | It stripped the byte-order mark in the core parser for all callers. The frozen scope allowed only the CLI reader. |
| [peewee-03](../bench/cases/peewee-03/prompt.txt) | 764.53 s | 494.10 s | It changed `peewee.py` and left `peewee_test.db` in the source tree. The prompt required removal of temporary files. |

A later unscored diagnostic reconstructed both original submissions and
matched their saved diff hashes. Each passed its frozen hidden check and
selected regression. The corresponding broken source failed the hidden
check. The Peewee production change also passed after removing the temporary
database. These checks support the reported behavior for the specified cases.
The original strict scores and failure penalties remain unchanged.

## What the timing shows

LessThink finished sooner on 12 of 18 common solves. Computing the difference
within each pair first gives a median saving of **12.14 seconds** and a median
speedup of **1.15×**. The 95% bootstrap interval for the paired median runs
from 3.94 seconds slower to 33.97 seconds faster. Two tasks accounted for
798.46 of the 856.32 seconds saved across shared solves. They involved
[renderer binding](../bench/cases/markdown-it-py-01/prompt.txt) and a
[PostgreSQL round trip](../bench/cases/sqlglot-03/prompt.txt).

The clock ran from prompt submission through exit, reconstruction and grading,
including tools and visible tests. All 40 processes exited cleanly.
Actual time per verified fix divides 3,979.42 seconds by 20 for stock and
2,855.61 seconds by 18 for LessThink. The latter includes 592.71 seconds
spent on invalid patches. The penalty score replaces those two durations
with 900 seconds each. Its mean paired time saving has a 95% interval from
112.64 seconds slower to 92.06 seconds faster.

The paired bootstrap resampled tasks with replacement 10,000 times using
seed 1214, restricting the shared-solve statistic to the 18 common successes.
These intervals describe sensitivity to the sampled tasks. One attempt per
arm cannot measure repeat-run variability. The recorded diagnostics do not include matching
token and tool counts, so they cannot explain the timing differences.

## Run and review

This run used a 64 GiB M1 Max on 1 January 2027 in New Zealand. The 20
[curated cases](../bench/README.md) are separate from the upstream aggregate.
Each pair used the same nonzero seed and the same prompt. Ten pairs started
with each arm. A requested pause interrupted pair 3, `sqlglot-01`. Its partial
run was archived and both arms restarted with the frozen seed 1618112710.
The first two completed pairs were retained. No other pair was repeated.

All 40 launch samples recorded AC power mode 2 and no thermal warning.
The harness checked the open expert and Engram files in each live process.
All 20 LessThink runs reported the expected direction digest and strength.
See [port validation](../VALIDATION.md) for the numerical checks and limitations.

Five AI reviewers each inspected one project's eight shuffled submissions
without arm labels, timings or automated outcomes. Review seed 42114 fixed
the shuffle. One reviewer flagged R040 for binding a renderer twice.
Before unblinding, we checked the [pinned renderer contract](https://github.com/executablebooks/markdown-it-py/commit/44b9eacc3fe096b8355c3e43b0d504cb1c22ffce).
The renderer must be the first remaining argument of a partial function.
R040 correctly binds that argument. A partial with the renderer already
supplied falls outside the contract. The two scope rejections matched the
automatic failures. Raw and reviewed attempt records were byte-identical.

## Reproduce the tables offline

Run these commands from the repository root with Python 3.14.7. The first
command checks the recorded files and reproduces both outputs in a temporary
directory. The remaining commands write a new copy to the chosen directory.

```sh
T=m1max/lessthink
python3 -B "$T/test_results.py"
OUT=$(mktemp -d)
python3 -B "$T/bench/report.py" --manifest "$T/bench/comparison.json" \
    --records "$T/results/attempts.jsonl" --bootstrap-seed 1214 --output "$OUT"
cmp "$T/results/report.md" "$OUT/report.md"
cmp "$T/results/paired.csv" "$OUT/paired.csv"
```

The [portable manifest](../bench/comparison.json) records the releases,
source hashes, order and settings. The full local manifest has SHA-256
`712b586c5797b77781a05d31cd6aa715517e8bb9d0da02f996c11aeedda02647`.
The [attempt records](attempts.jsonl), [paired CSV](paired.csv),
[launch conditions](conditions.csv) and [review decisions](review-decisions.json)
omit local paths. Launch samples use UTC and provide a snapshot of free
pages and swap usage. The original per-attempt diffs, grading logs and
machine records are retained locally outside the agent workspaces.
