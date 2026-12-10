# Archive: model history

Archived from docs/model.md on 2026-12-10; numbers are a snapshot, the CSVs in output/ are the source of truth.

## Tuning result (run of 6 December 2026)

Run of 6 December 2026 (`wrc tune`, 15 minutes), 58 validation events, the 132 candidates and the
four baselines. The source is `output/backtests/model_tuning.csv`. The selection rules were
committed (and the one-standard-error rule decided) before this run; the result is committed
together with the `model:` section of `config/config.yaml`, before any holdout score exists.

**The family winners (rule 1) and the final family (rule 2).** Δ is the paired mean difference of
the position score per event, with the standard error in brackets.

| Family | Family best (position score) | Winner, the simplest within one SE | Position score | Δ vs family best (SE) | Δ vs championship (SE) | MAE | Winner | Podium |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Ridge | `ridge_a0.1_kept_h2` (34.1) | **`ridge_a100_kept_h2`** | 33.0 | −1.0 (1.3) | +6.0 (2.2) | 2.503 | 24.1% | 1.55 |
| XGBoost regressor | `xgb_regressor_d2_n100_kept_h2` (32.1) | `xgb_regressor_d1_n50_kept` | 30.3 | −1.8 (2.3) | +3.3 (2.3) | 2.502 | 25.9% | 1.38 |
| XGBoost ranker | `xgb_ranker_d1_n100_kept_h2` (31.4) | `xgb_ranker_d1_n50_base_h2` | 29.5 | −1.9 (2.1) | +2.4 (1.8) | 2.471 | 27.6% | 1.52 |
| championship (baseline) | | | 27.0 | | – | 2.617 | 29.3% | 1.50 |

**Final model: `ridge_a100_kept_h2`** (Ridge, alpha 100, the 13 kept features, a recency half-life
of 2 seasons). Rule 2: the Ridge winner is the best of the three winners (the regressor is 2.7
behind it with a standard error of 1.8, the ranker 3.6 with 2.4), and Ridge is also the simplest
family, so it is the final family whatever the other two are. Its validation position score (33.0)
is above the championship baseline's (27.0), so the bar of the [live switch](../model.md#the-live-switch) is
met on validation; better in 32 events, worse in 15.

**How the rule chose.** In every family the winner is a simpler configuration than the family best
and within one standard error of it; 10 Ridge, 10 regressor and 6 ranker configurations were
candidates. For Ridge, the 13-column `kept` set is the smallest set within one standard error (no
`base` configuration is), and among those the strongest regularisation (alpha 100) wins; without the
half-life no alpha-100 `kept` configuration is within one standard error. For the regressor the
shallowest and smallest model (depth 1, 50 trees) on `kept` is within one standard error of the best
(depth 2, 100 trees), and for the ranker even the 3-column `base` set is.

**Patterns in the tuning** (mean position score over the configurations of a family):

- **Ridge is the strongest family.** Its 24 configurations have a median of 32.2 (29.6 to 34.1),
  against 28.4 for the regressor (23.9 to 32.1) and 26.7 for the ranker (23.1 to 31.4).
- **The kept set is the best feature set in every family** (Ridge 33.4, regressor 29.8, ranker 27.5),
  `all` second and `base` last. The groups that the experiment log dropped do not help a tree model
  either.
- **More capacity is worse for the trees.** By depth the regressor averages 29.0 (depth 1), 28.6
  (2) and 27.4 (3), the ranker 29.0, 26.8 and 25.2; by the number of trees 50 is best for both and
  300 worst. With about 1,100 rows and a noisy label, trees overfit quickly, as in F1-Predictor. The
  winners are on the small edge of the grid (depth 1, 50 trees); the grid was not extended, because
  a further search on the same 58 events would mostly fit noise.
- **The half-life helps Ridge and the ranker a little** (Ridge 32.0 against 31.6, ranker 27.5
  against 26.5) and not the regressor (28.3 against 28.4).
- **Regularisation matters little for Ridge** (alpha 0.1 to 100: 31.4 to 32.3 on average).
- **Winner picks.** The models order the field better (MAE 2.47 to 2.50 against 2.62) but do not
  pick the winner more often: the final Ridge picks it in 24.1% of the events, the championship
  baseline in 29.3%. One event is 1.7 percentage points, so the difference is 3 events.

## Comparison with the baselines: the full tables

Run of 6 December 2026 (`wrc backtest --suite models`, 75 seconds), on the stored
2018-2026 tables: 98 scored events, 58 validation (2019-2023) and 40 holdout (2024-2026). It was run
once, after the [pre-registration](../model.md#tuning-and-evaluation-protocol) had been committed and pushed.
The source is `output/backtests/backtest_models_summary.csv`. All models and baselines come from one
`run_backtest` call, so they are scored on exactly the same events; the baseline rows equal those of
`backtest_baselines.csv`, and the validation rows of the tuned models equal their rows in
`model_tuning.csv`.

Δ is the paired mean difference per event with the championship baseline, with the standard error
in brackets; for the position score positive is better, for the MAE negative. Better/worse counts
the events with a higher/lower position score than the championship baseline.

**Holdout 2024-2026 (40 events): the honest comparison**

| Model | Position score | Δ score (SE) | MAE | Δ MAE (SE) | Spearman | Winner | Podium | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| championship (baseline) | 26.8 | – | 2.480 | – | 0.394 | 10.0% | 1.30 | – |
| entry_list (baseline) | 25.9 | −0.9 (1.8) | 2.494 | +0.015 (0.061) | 0.406 | 12.5% | 1.30 | 10 / 12 |
| previous_edition (baseline) | 25.9 | −0.8 (3.3) | 2.500 | +0.021 (0.105) | 0.366 | 17.5% | 1.45 | 15 / 13 |
| shakedown (baseline) | 22.0 | −4.7 (3.5) | 2.683 | +0.203 (0.101) | 0.292 | 20.0% | 1.25 | 14 / 21 |
| **`ridge_a100_kept_h2` (final model)** | **33.1** | **+6.4 (2.9)** | 2.366 | −0.114 (0.091) | 0.452 | 17.5% | 1.48 | 22 / 10 |
| `xgb_regressor_d1_n50_kept` | 34.2 | +7.4 (2.6) | 2.262 | −0.218 (0.081) | 0.479 | 22.5% | 1.63 | 21 / 10 |
| `xgb_ranker_d1_n50_base_h2` | 27.2 | +0.4 (2.6) | 2.451 | −0.029 (0.076) | 0.420 | 15.0% | 1.38 | 16 / 16 |

**Validation 2019-2023 (58 events): where the choice was made**

| Model | Position score | Δ score (SE) | MAE | Winner | Podium | Better/worse |
|---|---:|---:|---:|---:|---:|---:|
| championship (baseline) | 27.0 | – | 2.617 | 29.3% | 1.50 | – |
| **`ridge_a100_kept_h2` (final model)** | **33.0** | **+6.0 (2.2)** | 2.503 | 24.1% | 1.55 | 32 / 15 |
| `xgb_regressor_d1_n50_kept` | 30.3 | +3.3 (2.3) | 2.502 | 25.9% | 1.38 | 29 / 20 |
| `xgb_ranker_d1_n50_base_h2` | 29.5 | +2.4 (1.8) | 2.471 | 27.6% | 1.52 | 33 / 16 |

**All 98 events.** The final model scores 33.1 against 26.9 for the championship baseline: +6.1
with a standard error of 1.75, better in 54 events and worse in 25; the MAE is 0.114 lower (SE
0.049). The regressor scores 31.9 (+5.0, SE 1.7) and the ranker 28.5 (+1.6, SE 1.5).

**The holdout per season** (mean position score): championship 21.6, 33.8 and 24.4 in 2024, 2025
and 2026; the final model 28.4, 40.6 and 29.9, so ahead in each of the three seasons.

**What the numbers show**

1. **The final model holds up on the holdout.** It scores 33.1 on the 40 holdout events and 33.0
   on the 58 validation events it was chosen on: the selection did not inflate its score in a way
   the holdout exposes. Against the championship baseline it gains +6.4 on the holdout (2.2
   standard errors, better in 22 events and worse in 10) and +6.0 on validation.
2. **The gain is at the size the noise floor asked for.** The
   [exploration](../exploration.md#4-mode-a-signals-and-the-noise-floor-signals_summarycsv-noise_floorcsv)
   said that a model has to improve the position score by about 5 to 7 points before the difference
   means anything on 58 events. The final model does that on validation and on the holdout, and
   over all 98 events its gain is 3.5 standard errors.
3. **The whole order improves, not the winner pick.** The MAE falls by 0.11 positions in both
   periods and the Spearman rises from 0.39 to 0.45. The winner is picked first in 17.5% of the
   holdout events against 10.0% for the championship baseline (7 against 4 of 40), but on
   validation it is the other way round (24.1% against 29.3%), and over all 98 events both pick
   the winner in 21.4%. There is no evidence that the model picks the winner better or worse.
4. **The regressor scores higher on the holdout than the final model** (34.2 against 33.1), after it
   was behind on validation (30.3 against 33.0). That is the kind of reversal that models close to
   each other show, and switching the final model now would be a choice made on the holdout, which
   would take away its independence. The final model stays `ridge_a100_kept_h2`, as pre-registered.
5. **The ranker on the championship columns adds nothing on the holdout** (+0.4, standard error
   2.6). The gain of the other two comes from the form, pace, team, shakedown and retirement
   features, not from the championship columns alone.
6. **The baselines confirm the exploration.** On the holdout the four baselines are again within
   each other's noise (25.9 to 26.8), apart from the shakedown (22.0).

## Interpretation of the models

Each tuned model fitted on all 111 stored events, with the recency weights relative to the season
of the latest stored event. This is close to, but not exactly, the fit of the next live prediction:
that one weighs relative to the season of the event it predicts (after a season finale, the next
season), which scales all weights (for Ridge a slightly different effective regularisation). The
source is `output/backtests/model_interpretation.csv`, and how to read its columns
is in [Reading `model_interpretation.csv`](../model.md#reading-model_interpretationcsv).

**The final model** (`ridge_a100_kept_h2`): standardised coefficients. The label is `result_pct`
(lower is better), so a negative coefficient means that a higher value goes with a better result.

| Feature | Coefficient | Meaning of the sign |
|---|---:|---|
| `champ_prev_points_share` | −0.034 | more points last season: better |
| `team_result_mean` | +0.023 | a team that finished lower recently: worse |
| `shakedown_rank_pct` | +0.020 | a lower shakedown rank: worse |
| `driver_out_rate_shrunk` | +0.020 | a driver who is often out: worse |
| `team_out_rate_shrunk` | +0.019 | a team that is often out: worse |
| `driver_pace_mean_10` | +0.019 | slower over the last 10 events: worse |
| `team_pace_mean` | +0.018 | a slower team: worse |
| `champ_rank_pct` | +0.018 | a lower championship rank: worse |
| `team_points_mean` | −0.017 | more team points: better |
| `shakedown_gap_pct` | +0.016 | further behind in the shakedown: worse |
| `shakedown_missing` | +0.007 | no shakedown time: worse |
| `champ_points_share` | −0.006 | more points this season: better |
| `driver_pace_mean_3` | +0.006 | slower over the last 3 events: worse |

Every sign is the expected one. With alpha 100 the model spreads its weight over the correlated
features instead of leaning on one: last season's points carry the most, then the team, the
shakedown, the retirement rates, the pace and the championship rank in nearly equal parts. The
short pace window and this season's points add little next to their longer or broader neighbours.

**The XGBoost regressor** (`xgb_regressor_d1_n50_kept`, 50 stumps): the pace dominates. Of the
total gain, 53% comes from `driver_pace_mean_10` and 16% from `driver_pace_mean_3`, then
`champ_prev_points_share` (9%), `team_result_mean` (7%), the shakedown rank (5%) and the team pace
(4%). Four features are never used (`champ_points_share`, `team_points_mean`, `shakedown_missing`,
`team_out_rate_shrunk`), which does not prove that they are useless.

**The XGBoost ranker** (`xgb_ranker_d1_n50_base_h2`): only the three championship columns, with
54% of the gain on `champ_prev_points_share`, 39% on `champ_rank_pct` and 7% on
`champ_points_share`.

**What it says.** All three models put last season's points first among the championship columns,
which fits the experiment log: the baseline ranks by this season's points and uses last season's
only to break ties, and weighing both is the most reliable gain of the log. The pace form is the
strongest single history feature for the trees and one of the larger ones for Ridge, which fits
the log as well. These are in-sample descriptions of one fit each, not causes.
