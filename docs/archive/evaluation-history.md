# Evaluation history

Archived from docs/evaluation.md on 2026-12-10; numbers are a snapshot, the CSVs in `output/` are
the source of truth (`output/backtests/backtest_baselines_summary.csv`). Read this when you need the
full score tables of the baselines; how they are scored stays in [evaluation.md](../evaluation.md).

## Baseline scores (snapshot of 4 December 2026)

Snapshot of 4 December 2026 (data 2018–2026, 111 events with data, 98 scored). They come from
`output/backtests/backtest_baselines_summary.csv` and change when the data or the code changes:
rerun `uv run wrc backtest` and read the file for the current values. `Winner` is `winner_hit` as
a percentage; `Podium` is `podium_overlap` (0 to 3).
The snapshot of 3 December was affected by the 2026 id break (drivers were matched by
`driver_id`, which the API renumbered for 2026); only the 2026 rows of `championship` and
`previous_edition` changed.

**Mode A, mean per event.**

| Model | Period | Events | MAE | Spearman | Winner | Podium | Position score |
|---|---|---|---|---|---|---|---|
| championship | validation | 58 | 2.617 | 0.389 | 29.3% | 1.50 | 27.0 |
| championship | holdout | 40 | 2.480 | 0.394 | 10.0% | 1.30 | 26.8 |
| previous_edition | validation | 58 | 2.790 | 0.317 | 27.6% | 1.28 | 22.4 |
| previous_edition | holdout | 40 | 2.500 | 0.366 | 17.5% | 1.45 | 25.9 |
| shakedown | validation | 58 | 2.704 | 0.332 | 31.0% | 1.36 | 24.7 |
| shakedown | holdout | 40 | 2.683 | 0.292 | 20.0% | 1.25 | 22.0 |
| entry_list | validation | 58 | 2.713 | 0.357 | 24.1% | 1.48 | 24.4 |
| entry_list | holdout | 40 | 2.494 | 0.406 | 12.5% | 1.30 | 25.9 |

**Mode B, `current_order`, mean per cut-off.** Validation 2019–2023, holdout 2024–2026.

| Group | Period | Events | Cut-offs | MAE | Spearman | Winner | Podium | Position score |
|---|---|---|---|---|---|---|---|---|
| 0-25% | validation | 58 | 247 | 2.235 | 0.508 | 30.0% | 1.71 | 39.8 |
| 0-25% | holdout | 40 | 178 | 2.239 | 0.469 | 30.3% | 1.61 | 38.6 |
| 25-50% | validation | 58 | 249 | 1.488 | 0.728 | 56.2% | 2.15 | 61.6 |
| 25-50% | holdout | 40 | 180 | 1.776 | 0.611 | 41.1% | 1.96 | 57.6 |
| 50-75% | validation | 58 | 231 | 0.921 | 0.851 | 75.8% | 2.47 | 78.1 |
| 50-75% | holdout | 40 | 162 | 1.196 | 0.766 | 63.0% | 2.40 | 77.9 |
| 75-100% | validation | 57 | 260 | 0.354 | 0.956 | 91.9% | 2.80 | 93.7 |
| 75-100% | holdout | 40 | 184 | 0.627 | 0.882 | 84.2% | 2.68 | 91.2 |
| final stage | validation | 58 | 58 | 0.022 | 0.999 | 100.0% | 3.00 | 99.6 |
| final stage | holdout | 40 | 40 | 0.077 | 0.986 | 100.0% | 3.00 | 100.0 |
| all cut-offs | validation | 58 | 1,045 | 1.176 | 0.775 | 65.6% | 2.32 | 70.2 |
| all cut-offs | holdout | 40 | 744 | 1.385 | 0.698 | 57.1% | 2.20 | 68.1 |

(One validation event has no cut-off in the 75-100% group, hence 57 events.)

**What the numbers show.**

- In mode A, the championship standing has the best position score in both periods (27.0
  validation, 26.8 holdout) and the best MAE in both. All four baselines are far from a perfect
  order: the position score is 22 to 27 on a scale where 0 is random and 100 is perfect.
- The shakedown baseline picks the winner most often in validation (31.0%) and in the holdout
  (20.0%, 8 of 40), but it has the lowest position score and Spearman of the four in the holdout
  (22.0 and 0.292). Winner hits are noisy at these sample sizes: the championship baseline falls
  from 29.3% in validation to 10.0% in the holdout (4 of 40).
- Mode B is already ahead of every mode A baseline in the first quarter of the distance: the
  current order has a position score of 39.8 (validation) and 38.6 (holdout), against 22 to 27
  for the mode A baselines. It rises with the distance driven: 78 after 50-75%, above 90 after
  75% in both periods (93.7 and 91.2), and at the last cut-off the winner is correct in every
  rally.
- The current order scores lower in the holdout than in validation in every group except the final
  stage (for example 91.2 against 93.7 after 75%). The numbers do not say why.

Any model has to beat the mode A baselines on the same events (position score above about 27) and,
in mode B, the current order at the same cut-offs. The model choice and the live switch are decided
on the validation events only; the holdout is reported, not used to decide (the experiment log of
[features.md](../features.md#experiment-protocol) already follows this, and so do the tuning and the
comparison of the mode A models in [model.md](../model.md)).
