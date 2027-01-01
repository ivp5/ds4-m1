# Paired LessThink results

LessThink solved fewer tasks, 18 versus 20.
Verified solves are stock 20/20, LessThink 18/20, difference -10 percentage points.
Both passed 18, stock only 2, LessThink only 0, both failed 0.
Lost tasks are markdown-it-py-04, peewee-03. Gained tasks are none.

| Measure | Stock | LessThink | Difference (LessThink − stock) |
| --- | ---: | ---: | ---: |
| Verified solves out of 20 | 20 | 18 | -2 |
| Median seconds on common solves (n=18) | 116.05 | 100.03 | -16.03 |
| Mean charged seconds per task | 198.97 | 203.15 | 4.17 |
| Total charged seconds | 3979.42 | 4062.90 | 83.49 |
| Actual seconds per verified fix | 198.97 | 158.65 | -40.33 |
| Verified fixes per scored hour | 18.09 | 22.69 | 4.60 |
| Total startup seconds, excluded from scored time | 437.69 | 452.45 | 14.76 |

Median paired seconds saved, stock minus LessThink, is 12.14. The 95% paired bootstrap interval is [-3.94, 33.97].
Median paired speedup, stock divided by LessThink, is 1.15.
Mean charged seconds saved per task is -4.17. The 95% paired bootstrap interval is [-112.64, 92.06].
Common-solve median time saving is 13.81%.
Charged time saving is -2.10%.
Actual time per fix saving is 20.27%.
Actual seconds across all attempts, including failures, are stock 3979.42, LessThink 2855.61. Verified solves are 20 and 18, respectively.
Bootstrap resamples task IDs 10,000 times with seed 1214. Each failed task is charged 900 seconds, a penalty score. One run per arm cannot measure repeat-run variability.
Percent time savings use 100 × (1 − LessThink / stock). Speedup is a ratio.

Stock failure categories are none.
LessThink failure categories are invalid_patch=2.

The paired CSV contains the available per-attempt diagnostics. An absent counter is unavailable.
