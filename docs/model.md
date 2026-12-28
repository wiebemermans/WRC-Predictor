# The mode A model

The mode A models (phase 7, part 2): the variants, the hyperparameters, how the feature set and the
final model were chosen (tuning protocol, grid, selection rules), the comparison with the baselines
and when the model may replace the baseline live. Read it when you change or retune a model, or need
the score summary. The features are in [features.md](features.md), the backtest and the metric rules
in [evaluation.md](evaluation.md), the configuration fields in [usage.md](usage.md#the-model-section).
The mode B model is in [mode_b.md](mode_b.md).

## Summary

- **Final model: `ridge_a100_kept_h2`**: Ridge (alpha 100) on the 13 `kept` features, with a
  recency half-life of 2 seasons, chosen on the 58 validation events by the
  [one-standard-error rule](#selection-rules) out of 132 configurations.
- **It beats the championship baseline on both periods.** Position score 33.0 against 27.0 on
  validation and 33.1 against 26.8 on the holdout (+6.4, standard error 2.9); over all 98 events
  +6.1 with a standard error of 1.75, the size of gain the
  [noise floor](exploration.md#4-mode-a-signals-and-the-noise-floor-signals_summarycsv-noise_floorcsv)
  asked for. The whole order improves (MAE 0.11 lower), the winner pick does not (21.4% for both).
  The scores are in [Comparison with the baselines](#comparison-with-the-baselines).
- **Simple models win.** Ridge is the strongest family; for the trees more depth and more trees are
  worse. The XGBoost regressor scores higher on the holdout (34.2) but the final model stays as
  pre-registered.
- **Live:** the bar is met, so the model replaces the baseline in `wrc predict` in part 3, after
  Rallye Monte-Carlo 2027 ([The live switch](#the-live-switch)). No model is saved: it is refitted on
  every prediction run.

## Model variants

| Model | Class | Label | Ordering | Missing values |
|---|---|---|---|---|
| Ridge | `RidgeFeaturePredictor` ([linear.py](../src/wrc_predictor/models/linear.py)) | `result_pct` (`classified`) | lower predicted label = better rank | median of the training rows, then standardisation |
| XGBoost regressor | `XGBRegressorPredictor` ([boosting.py](../src/wrc_predictor/models/boosting.py)) | `result_pct` (`reg:squarederror`) | lower predicted label = better rank | not imputed; XGBoost learns the direction for NaN per split |
| XGBoost ranker | `XGBRankerPredictor` ([boosting.py](../src/wrc_predictor/models/boosting.py)) | per event: classified cars `k - classified_rank` (`rank:pairwise`) | higher score = better rank | same as the regressor |

- **Interface.** All three are a `FeaturePredictor` ([common.py](../src/wrc_predictor/models/common.py)),
  so they follow the `Predictor` contract of the baselines: `fit(train)` only stores the columns it
  needs, `predict(event)` keeps the train rows that started strictly before the event, fits the
  model once per start date (so same-day events never see each other) and returns a unique rank
  1..n with the index of the event. `predict` reads only the feature columns; a test checks that
  the label columns of the event have no influence. With nothing to learn from (the first events of
  a backtest) the order is that of `ChampionshipBaseline`.
- **Tie-break.** Equal scores are ordered by `driver_id`, as with the baselines. The training rows
  are sorted by (`start_date`, `event_id`, `driver_id`), so the order of the rows in `train` cannot
  change a model.
- **Ridge.** `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler` and
  `Ridge(alpha)`. The imputer and the scaler are fitted on the training rows of the same fit only.
  The recency weights go in as `sample_weight`. This is the pipeline of the
  [measuring instrument](features.md#measuring-instrument) with `alpha` as a parameter.
- **XGBoost regressor.** `reg:squarederror` on the label; the recency weight is one weight per
  training row.
- **XGBoost ranker.** `rank:pairwise`: every training event is one group (`qid`), and XGBoost
  compares the pairs of cars within a group, so the model learns the order within an event and not
  the level of a label. The relevance of a car is `k - classified_rank` for the k classified cars
  (the winner gets `k - 1`, the last classified car 0). The event ids are not chronological, so
  the group numbers are assigned in the order of the sorted training rows, which keeps the groups
  contiguous. XGBoost allows one weight per group, not per row: the weight of an event is the
  recency weight of its season, which all its rows share. Only `rank:pairwise` is used:
  F1-Predictor also tried `rank:ndcg` and found it no better, so it is not repeated here.
- **Recency weights per row or per group.** `recency_weights(seasons, season, half_life)` gives a
  row the weight `0.5 ** ((season - row_season) / half_life)`, all ones without a half-life. Ridge
  and the regressor use it per row, the ranker per group. For the ranker the two are the same
  thing, because every row of an event has the same season.
- **No early stopping.** The number of trees is a tuned parameter, fixed per model.

## The labels

The tuning uses the label `classified`: `result_pct = (classified_rank - 1) / (k - 1)` for the k
classified RC1 cars of an earlier event, lower is better. Both labels (`classified` and `all_cars`)
and how they are built are in [features.md](features.md#measuring-instrument). `classified` was chosen
in the feature experiment log by the label rule, it is the label that matches the position score, and
it stays fixed in the tuning (`TUNING_LABEL`).

## Hyperparameters

Fixed settings for all XGBoost models (`DEFAULT_XGB_PARAMS` in
[boosting.py](../src/wrc_predictor/models/boosting.py)):

| Parameter | Value | Why |
|---|---|---|
| `learning_rate` | 0.05 | small step size against overfitting on about 1,100 training rows |
| `colsample_bytree` | 0.8 | each tree sees 80% of the features, which decorrelates the trees; reproducible at any thread count |
| `tree_method` | `hist` | the XGBoost default, fast |
| `random_state` | 0 | reproducible |
| `n_jobs` | 1 | one thread, so the thread count of a machine cannot matter |

`max_depth` and `n_estimators` are tuned, and have no default: a spec must give both. Other valid
XGBoost parameters may be given in a spec and override the defaults, but the tuning uses only these
two.

**No `subsample`.** Row sampling in XGBoost depends on the number of threads, so the same code can
give different predictions on another machine or in GitHub Actions. F1-Predictor measured this on
its own feature table (`subsample = 0.8` moved the predicted finish by up to 2.9 positions between
runs with 1, 3 and 20 threads, while column sampling and full rows gave the same outcome at every
thread count); the WRC project does not repeat the measurement, it simply does not use row
sampling. A spec that sets `subsample`, `sampling_method`, `objective`, `early_stopping_rounds` (there is
no validation set), `booster` (only the tree booster: gain and TreeSHAP need trees) or `device`
(CPU only) is rejected with a `ValueError` that gives the reason; an unknown parameter name (a typo) and a value that is not a
single number or word are rejected too.

**Why the XGBoost parameter names are a static list.** `config.py` validates the `model:` section
of `config/config.yaml` through `ModelSpec`, and every `wrc` command loads the configuration. If that
validation imported XGBoost, every command would pay its import time. `XGB_PARAMETER_NAMES` in
[specs.py](../src/wrc_predictor/models/specs.py) therefore lists the parameters of `XGBRegressor`
and `XGBRanker` as text, and the boosting classes are imported only when a predictor of a boosting
family is built. Tests start a fresh interpreter and check that importing the configuration and the
CLI, validating any spec and loading a configuration with all three families never import XGBoost,
and a further test compares the static list with the installed XGBoost, so an upgrade cannot drift
silently.

## The model specs and names

A model is described by a `ModelSpec` ([specs.py](../src/wrc_predictor/models/specs.py)). It is the
unit that the tuning compares, the configuration records and the backtest runs; it validates
itself, names itself and supplies a fresh predictor per fold (`.predictor()`, and `.factory()`, a
zero-argument callable for `run_backtest`).

| Field | Meaning |
|---|---|
| `family` | `ridge`, `xgb_regressor` or `xgb_ranker` (`MODEL_FAMILIES`, in this order). |
| `feature_set` | `base`, `kept` or `all`, see below. Default `all`. |
| `label` | `classified` or `all_cars`. Default `classified` (`TUNING_LABEL`). |
| `params` | Ridge: `alpha` only. XGBoost: `max_depth` and `n_estimators` (integers of at least 1), plus any other valid parameter (the allowed values are in [usage.md](usage.md#the-model-section)). Stored as an immutable mapping sorted by name. |
| `half_life` | The recency half-life in seasons, or `None` for equal weights. |

**Names.** `.name` is the family, then the parameters (`alpha` as `a`, `max_depth` as `d`,
`n_estimators` as `n`, numbers without a trailing `.0`), then the feature set, then `h2` for a
half-life of 2.0, and `all_cars` only when the label is not `classified`. Examples:
`ridge_a10_kept`, `ridge_a0.1_base_h2`, `xgb_ranker_d2_n100_all`. The name is the model name in every
result file and is unique per setting; a baseline name cannot be used.

**Feature sets** (`FEATURE_SETS`), cut from the ten groups of [features.md](features.md):

| Feature set | Groups | Columns |
|---|---|---:|
| `base` | `championship` | 3 |
| `kept` | `championship`, `pace_form`, `team_form`, `shakedown`, `retirement_rate` | 13 |
| `all` | all ten groups | 26 |

`kept` is the set of groups that the keep rule of the [experiment log](features.md#experiment-log)
kept, `base` is the base of that log and `all` is the full table. The tuning compares all three,
because the keep rule is lenient on purpose (a group that was kept by a small margin may be noise,
and a group that was dropped may still help a model that is not Ridge). The windows and the
shrinkages are those of the default `FeatureConfig`; they are not tuned.

**What the tuning takes over from the experiment log.** Three constants in `specs.py` are the
conclusions of `output/backtests/backtest_features.csv`:

- `TUNING_LABEL = "classified"`: the label of the `base` and `kept` rows of the log.
- `FEATURE_SETS["kept"]`: the groups of the `kept` row of the log.
- `TUNING_HALF_LIVES = (None, 2.0)`: no weighting, and the better of the two half-lives of the log.
  A half-life of 2 seasons scored 33.9 and of 4 seasons 33.8, both above the unweighted `kept` (33.5),
  which is the only reason a half-life is searched at all.

Three tests in `tests/test_specs.py` read the committed log (reading `output/` is allowed) and check
exactly this: the `kept` and `base` feature sets equal the groups (and the number of columns) of
their rows, `TUNING_LABEL` is the label of those rows, and `TUNING_HALF_LIVES` is no weighting plus
the better logged half-life, which must score above the unweighted `kept` row. If the log is run
again with other conclusions, these tests fail and the constants have to be updated on purpose.

## Tuning and evaluation protocol

All scores come from the same walk-forward backtest as the baselines and the feature log: each
event is predicted by a model trained on all events that started strictly earlier (an expanding
window), and seasons before `backtest.first_season` (2019) are history only. The code is in
[`evaluation/model_selection.py`](../src/wrc_predictor/evaluation/model_selection.py).

- **Validation (2019-2023, 58 events).** The hyperparameters, the feature set, the half-life and the
  final model are chosen on these events (`run_model_tuning`, `wrc tune`). The tuning builds its
  frames with `last_season = VALIDATION_LAST_SEASON`. The features of an event read only earlier
  events, so this gives exactly the same folds as running on all stored events; a test checks that
  the tuning file does not change when the holdout tables are added.
- **Holdout (2024-2026, 40 events).** Scored by `run_model_backtest` (`wrc backtest --suite models`)
  with the configured models, only after the choice is committed, and only to report. It is not used
  to choose anything.
- **Why.** Whoever picks the best of 132 configurations on the same events they report on gets an
  overly rosy score. The validation scores of the chosen models are therefore optimistic; the
  holdout is the honest number, and only as long as it is not used for a choice.

**The pre-registration.** The order of the commits on branch `feat/mode-a-models` makes the
protocol visible in Git (`git log` shows it):

1. The tuning code, the grid and the selection rules, without results: the rules are fixed in code
   before the run (commits "Add the tuning (wrc tune) and the models comparison suite" and "Select
   tuned models by the one-standard-error rule").
2. The tuning run and the choice: `output/backtests/model_tuning.csv` (written by `wrc tune`), the
   `model:` section of `config/config.yaml` and this page with the [tuning result](#tuning-result)
   in one commit. From this commit on, the test that the configuration follows from the rules is
   active (see [Selection rules](#selection-rules)).
3. Only then the models suite is run on all events, including the holdout:
   `backtest_models.csv`, `backtest_models_summary.csv` and `model_interpretation.csv`, together
   with the comparison and interpretation sections of this page.

The one-standard-error rule was decided by the project owner after a first tuning run had been made
under the earlier rule (the highest score, exact ties to the simplest), but before any result of that
run was looked at: its output was deleted unread, the rule was committed, and the tuning was run
again.

The holdout therefore cannot have influenced the grid, the rules or the configuration, because they
are older than the first holdout score.

**Output of the tuning.** `output/backtests/model_tuning.csv`, one row per model: the four mode A
baselines first, then the candidates in family order and by name. Written atomically and
deterministically (six decimals), like the other backtest files.

| Column | Meaning |
|---|---|
| `model`, `family` | The name and the family; `baseline` for the four baselines. |
| `feature_set`, `label`, `params`, `half_life` | The spec: `params` is JSON with sorted keys; empty (`half_life`: missing) for a baseline or no half-life. |
| `features`, `events` | The number of feature columns (0 for a baseline) and of scored events (58). |
| `mae`, `spearman`, `winner_hit`, `podium_overlap`, `position_score` | The [metrics](evaluation.md#metrics), mean per event. |
| `delta_score_vs_championship`, `delta_score_vs_championship_se` | The paired mean difference of the position score to the `championship` baseline and its standard error; empty for the baseline itself. |
| `delta_mae_vs_championship`, `delta_mae_vs_championship_se` | The same for the MAE (negative is better). |
| `delta_score_vs_family_best`, `delta_score_vs_family_best_se` | The paired mean difference of the position score to the best configuration of the same family (model minus best, so at most about 0) and its standard error; `0` and empty for the family best itself, empty for the baselines. Rule 1 reads these. |
| `delta_score_vs_best_winner`, `delta_score_vs_best_winner_se` | The same for a family winner against the best of the three winners; only on the three winner rows, empty elsewhere. Rule 2 reads these. |
| `better`, `worse` | The number of events with a higher or lower position score than the championship baseline. |
| `selected` | True for the winner of each family (rule 1). |
| `final` | True for the winner of the final family (rule 2). |

**Output of the comparison.** Three files in `output/backtests/`, written by
`wrc backtest --suite models` (all events, validation and holdout):

- `backtest_models.csv`: one row per model and event, with the columns of
  `backtest_baselines.csv` ([evaluation.md](evaluation.md#walk-forward-backtest)); mode A only.
- `backtest_models_summary.csv`: the `summarize` rows of `backtest_baselines_summary.csv` (mode `A`,
  group `all`, periods `validation`, `holdout` and `all`) plus, per period, the paired columns
  against `championship`: `delta_score_vs_championship`, `delta_score_vs_championship_se`,
  `delta_mae_vs_championship`, `delta_mae_vs_championship_se`, `better` and `worse` (empty for the
  championship row).
- `model_interpretation.csv`: the importances of the tuned models, see
  [Interpretation of the models](#interpretation-of-the-models).

The four baselines and the tuned models come from one `run_backtest` call, so they are scored on
exactly the same events.

## Grid

`tuning_candidates()` returns the 132 specs, in a fixed order and without duplicates. The label is
`classified` throughout, and every row is crossed with the three feature sets (`base`, `kept`,
`all`) and the two half-lives (none, 2 seasons).

| Family | Parameters | Feature sets | Half-lives | Configurations |
|---|---|---:|---:|---:|
| Ridge | `alpha` in {0.1, 1, 10, 100} | 3 | 2 | 24 |
| XGBoost regressor | `max_depth` in {1, 2, 3} x `n_estimators` in {50, 100, 300} | 3 | 2 | 54 |
| XGBoost ranker | same | 3 | 2 | 54 |
| Total | | | | 132 |

The four baselines are scored in the same run but are not candidates. The grid is small and
conservative on purpose: with about 1,100 training rows and a noisy label, deep trees overfit
quickly, and F1-Predictor, on a similar problem, found its best tree models at depth 1 and 2 (and
depth 4 with 300 trees worse than its baseline), so the depths stop at 3. The grid is fixed in code before the run (`RIDGE_ALPHAS`,
`XGB_MAX_DEPTHS`, `XGB_N_ESTIMATORS`). A change after the run would be a new tuning run on the same
validation events and would be documented here with its reason.

## Selection rules

Both rules are in code (`select_tuned_models`, `select_final_model`) and were fixed, by the project
owner, before any tuning result was seen. They use the validation events only and the position
score, compared **after rounding to six decimals** (`DECIMALS`), as the scores are written to the
files.

**Why not simply the maximum.** Picking the highest of 132 configurations on 58 noisy events partly
picks noise: the best score is the best draw, not only the best model. So the rule is the
one-standard-error rule: among the configurations that are statistically indistinguishable from the
best (their paired difference to the best is within one standard error), the simplest is chosen.

**The paired difference.** For a configuration c and the best configuration, d is the mean over the
events of (score of the best − score of c) and se the sample SD (ddof 1) divided by the square root
of n of those per-event differences, over the events where both have a position score (the same
paired SE as in the comparison tables, `evaluation/compare.py`). The configuration c is a candidate
when `d <= se`; the best itself (d = 0) always is. A missing SE (fewer than two paired events)
counts as 0, so then only a configuration that is not behind at all is a candidate. The
file stores the difference the other way round (c minus best, the sign of every other `delta_` column),
so the file's test is `-delta <= se`, on the values as written (rounded to six decimals).

**The simplicity order** within a family, simplest first, applied in this order:

1. fewer feature columns (`base` before `kept` before `all`);
2. smaller `max_depth`;
3. fewer `n_estimators`;
4. larger `alpha` (stronger regularisation);
5. no half-life before a half-life;
6. the model name, so the result never depends on the row order.

**Rule 1: the model of each family** (`select_tuned_models`). The best configuration of a family is
the one with the highest mean position score (rounded); a tie at the top goes to the simplest by the
order above. The family winner is the simplest candidate. Baselines and rows without a position score
are ignored.

**Rule 2: the final family** (`select_final_model`). The best winner is the family winner with the
highest mean position score (rounded; a tie goes to the family order). A winner is a candidate when
its paired difference to the best winner is within one standard error (same definition). The final
family is the simplest candidate in the order ridge, xgb_regressor, xgb_ranker. The MAE plays no
role any more.

**Where it is computed.** The per-event scores exist only inside `run_model_tuning`, so it computes
the paired differences (`delta_score_vs_family_best` and the winner columns, see
[Output of the tuning](#tuning-and-evaluation-protocol)) and writes them into
`model_tuning.csv`; no per-event file is written (it would exceed the repository's 500 kB file
limit). `select_tuned_models` and `select_final_model` read those columns alone, so applying the
rules to the committed file gives exactly the choice of the run. `wrc tune` prints, per family, the
family best and whether the winner is a simpler configuration within one standard error.

**The selection metric.** F1-Predictor selected on MAE. Here the metric is the position score, in
the same way for the hyperparameters, the feature set and the final model, because it is the
headline metric of the project and it counts only the classified cars, like the label. One event is
1/58 of the mean, so a difference of 100 points in one event moves the mean by about 1.7 points, and
the [noise floor](exploration.md#4-mode-a-signals-and-the-noise-floor-signals_summarycsv-noise_floorcsv)
between the baselines is about 5 to 7 points, so the choice between configurations that lie close
together is largely noise; the one-standard-error rule takes that into account by preferring the
simpler model when the difference is within the noise.

**The configuration follows from the rules.** `tests/test_model_choice.py` reads the committed
`output/backtests/model_tuning.csv`, applies both rules and checks that the `model:` section of
`config/config.yaml` is exactly what they select: the same families, feature sets, labels,
parameters and half-lives, and the same final family. It also checks that the `selected` and
`final` columns of the file mark those rows, that the file holds exactly the grid and the four
baselines, and that every row is a validation result. The test is skipped only while the file does
not exist (before the tuning run); once the file is committed, it is a normal test. The rules
themselves are tested on small hand-made tuning tables in `tests/test_model_selection.py`: the
boundary of one standard error, the simplicity order, a tie at the top, a missing standard error
and the family order of rule 2. A test on synthetic tables checks that the paired columns of the
file equal `paired_differences` of a direct backtest.

## Tuning result

Run of 6 December 2026 (`wrc tune`, 15 minutes): 58 validation events, the 132 candidates and the
four baselines. Source: `output/backtests/model_tuning.csv`; the selection rules were committed
before the run and the result together with the `model:` section of `config/config.yaml`, before any
holdout score existed. The winners of rule 1 are `ridge_a100_kept_h2` (position score 33.0),
`xgb_regressor_d1_n50_kept` (30.3) and `xgb_ranker_d1_n50_base_h2` (29.5), against 27.0 for the
championship baseline. By rule 2 the Ridge winner is the final model: the best of the three and also
the simplest family (better than the baseline in 32 events, worse in 15), so the bar of the
[live switch](#the-live-switch) is met on validation. Patterns: Ridge is the strongest family, `kept`
is the best feature set in every family, more depth and more trees are worse for the trees (the
winners are on the small edge of the grid, which was not extended), the half-life helps Ridge and the
ranker a little, and the models order the field better (MAE 2.47 to 2.50 against 2.62) without
picking the winner more often. The table and the patterns are in the
[archive](archive/model-history.md#tuning-result-run-of-6-december-2026).

## Comparison with the baselines

This section owns the score summary; other documents link here instead of repeating it. Run of
6 December 2026 (`wrc backtest --suite models`, 75 seconds) on the stored 2018-2026 tables: 98 scored
events, 58 validation (2019-2023) and 40 holdout (2024-2026). It was run once, after the
[pre-registration](#tuning-and-evaluation-protocol) had been committed and pushed. Source:
`output/backtests/backtest_models_summary.csv` (per event: `backtest_models.csv`). All models and
baselines come from one `run_backtest` call, so they are scored on exactly the same events. Δ is the
paired mean difference per event with the championship baseline, with the standard error in brackets
(positive is better for the position score); better/worse counts the holdout events with a higher or
lower position score than the championship baseline.

| Model | Validation score | Holdout score | Holdout Δ score (SE) | Holdout MAE | Holdout winner | Holdout better/worse |
|---|---:|---:|---:|---:|---:|---:|
| championship (baseline) | 27.0 | 26.8 | – | 2.480 | 10.0% | – |
| entry_list (baseline) | 24.4 | 25.9 | −0.9 (1.8) | 2.494 | 12.5% | 10 / 12 |
| previous_edition (baseline) | 22.4 | 25.9 | −0.8 (3.3) | 2.500 | 17.5% | 15 / 13 |
| shakedown (baseline) | 24.7 | 22.0 | −4.7 (3.5) | 2.683 | 20.0% | 14 / 21 |
| **`ridge_a100_kept_h2` (final model)** | **33.0** | **33.1** | **+6.4 (2.9)** | 2.366 | 17.5% | 22 / 10 |
| `xgb_regressor_d1_n50_kept` | 30.3 | 34.2 | +7.4 (2.6) | 2.262 | 22.5% | 21 / 10 |
| `xgb_ranker_d1_n50_base_h2` | 29.5 | 27.2 | +0.4 (2.6) | 2.451 | 15.0% | 16 / 16 |

- **The final model holds up on the holdout** (33.1, against 33.0 on the validation events it was
  chosen on) and is ahead of the championship baseline in each of the three holdout seasons. Over
  all 98 events the gain is +6.1 (standard error 1.75, 3.5 standard errors), better in 54 events and
  worse in 25: the size the noise floor asked for.
- **The whole order improves, not the winner pick.** The MAE is 0.11 lower in both periods and the
  Spearman rises from 0.39 to 0.45, but the winner hit is 17.5% against 10.0% on the holdout and
  24.1% against 29.3% on validation; over all events both pick the winner in 21.4%.
- **The regressor scores higher on the holdout than the final model** (34.2 against 33.1) after being
  behind on validation (30.3 against 33.0). Switching the final model now would be a choice made on
  the holdout, so it stays `ridge_a100_kept_h2`, as pre-registered. The ranker adds nothing on the
  holdout (+0.4).
- **The baselines confirm the exploration:** on the holdout they are again within each other's noise
  (25.9 to 26.8), apart from the shakedown.

The validation table, the all-events and per-season figures and the full discussion are in the
[archive](archive/model-history.md#comparison-with-the-baselines-the-full-tables). The bar of the
[live switch](#the-live-switch) is met on validation, which is what the rule decides; the holdout
agrees. These are historical backtest scores, not a promise for 2027: a new regulation era starts
there (WRC27), and from now on only the 2027 rallies are a clean test.

## Interpretation of the models

Each tuned model fitted on all stored events (the weights relative to the season of the latest stored
event, close to but not exactly the next live fit). Source:
`output/backtests/model_interpretation.csv`, columns in
[Reading `model_interpretation.csv`](#reading-model_interpretationcsv). The final Ridge model has the
expected sign on every feature: last season's points carry the most, then the team, the shakedown,
the retirement rates, the pace and the championship rank in nearly equal parts. The XGBoost regressor
is dominated by the pace (53% of the gain on `driver_pace_mean_10`), the ranker uses only the three
championship columns. All three put last season's points first among the championship columns. These
are in-sample descriptions of one fit each, not causes; the coefficient table is in the
[archive](archive/model-history.md#interpretation-of-the-models).

## The live switch

`wrc predict --next` uses the championship baseline for mode A (`predict.mode_a_model:
championship`; since the part 3 code it also accepts `model`, the final model). Whether the final
model replaces it is decided by one rule, fixed here before the holdout is scored (decision of the
project owner, 6 December 2026):

- **The bar.** The final model's mean validation position score must be above the championship
  baseline's on the same 58 events. It is decided on validation only; the holdout result and the
  paired standard error are reported but are not part of the decision. If the bar is not met, the
  championship baseline stays.
- **The timing.** Only after Rallye Monte-Carlo 2027 (21-24 January), as a separate pull request
  (part 3), never in the pull request that adds the models. The go-live at Monte-Carlo is where the
  live behaviour of the pipeline is measured (phase 5), with the baseline predictions unchanged.
- **Status (7 December 2026).** The bar is met (33.0 against 27.0 on validation), so the switch
  will happen. Parts 1 and 2 are merged (#9, #10, #11); part 3 is **open**: its code and tests are
  written on the branch `feat/mode-a-live-model` (a draft pull request, merged only after
  Monte-Carlo, decision of 7 December 2026), the switch itself is not made. Until then
  `wrc predict` keeps using the championship baseline, also at Monte-Carlo.

### Part 3: the checklist

The work of part 3, so that nothing has to be rediscovered. It is the last open box of phase 7 in
the [roadmap](../WRC-prediction-model-roadmap.md). The code can be written before Monte-Carlo, but
the pull request is merged only after it.

**When.** After Rallye Monte-Carlo 2027 is final and stored, and after the phase 5 checks (the live
API behaviour) are done; ideally before the second rally of 2027, so that every later rally is
predicted by the model. Branch `feat/mode-a-live-model`.

**Before starting, check:**

- [ ] The Monte-Carlo go-live (phase 5) worked on the baselines, and its fixes are merged.
- [ ] The 2027 drivers match their 2026 rows by `driver_key` (the API renumbers people every
  season); otherwise the championship and form features of round 2 are wrong.
- [ ] The 2027 entries have a `manufacturer`, and RC1 detection works for the WRC27 cars. The era
  is `wrc27` from 2027 (`features/inputs.py::ERAS`), so the team features start without history:
  that is intended, not a bug.
- [ ] `config/config.yaml` still holds the pre-registered model (`model.final: ridge`,
  `ridge_a100_kept_h2`) and `tests/test_model_choice.py` passes. Do **not** retune with 2027 data
  in part 3: the model is refitted on all earlier events on every run anyway, and a new tuning is
  a new decision with its own protocol.

**Code** (done 7 December 2026 on `feat/mode-a-live-model`):

- [x] `models/predict.py::predict_mode_a` accepts a `ModelSpec` next to a baseline name. For a
  model it builds the cars of the stored events (`features.inputs.load_feature_inputs(...).cars`)
  that started before the event plus the live event
  (`live_cars(event, tables, mode_a_car_set(tables))`), runs `features.build.with_features` on the
  concatenation (the spec's feature groups; the groups do not depend on each other), fits the
  predictor on the earlier rows and predicts the live event's rows without labels (`_model_inputs`).
  Same code path as the backtest, so a live prediction equals the backtest prediction of the same
  event when the first leg's start list holds exactly the cars that start (the share and rank
  features are relative to the field). Checked on the stored data: the same order for all 40
  events of 2024-2026 (checked again on 25 December 2026, after merging the mode B model).
- [x] `live.py::_mode_a_history` returns those cars (a superset of the mode A frames, so the
  baselines keep working, with byte-identical payloads).
- [x] **History guard** (from the leakage review): with the model, mode A is refused
  (`PredictionError`, a red run; decision of 7 December 2026) while an event that started before
  the live event is final but not stored: `has_data` missing in a calendar of any season.
  `has_data` false means listed without data (a cancelled event) and is no gap. A silently
  shorter history would give features that differ from the backtest. The baselines keep the
  warning about stale standings; a frozen mode A is not checked again. Any `ValueError` while
  building mode A becomes a `PredictionError` (`mode A failed: ...`), so the run ends with a clear
  message.
- [x] `config.py`: `predict.mode_a_model` also accepts `model`, which means `model.final`; it is
  an error when `model.final` is empty. The CLI resolves it to the `ModelSpec`
  (`ProjectConfig.mode_a_predictor`) before calling `predict_next`.
- [x] The prediction file: `"model": {"name": "ridge_a100_kept_h2", "kind": "model"}` instead of
  `kind: "baseline"` (`_payload` in `models/predict.py`); the README block
  prints the kind, so its text follows.
- [x] Keep the run time in mind: loading the feature inputs takes about 11 s on the stored data
  and the prediction (features and Ridge fit) under a second, against the 20-minute limit of
  `predict.yml`. No new step in the workflow.

**Tests** (done 7 December 2026):

- [x] The payload with `kind: "model"` (without history: the championship payload with the model
  block of the spec); the baseline payloads are byte-identical whether the history is the cars
  table or the mode A frames, for every mode A baseline.
- [x] Parity: on synthetic events, the ranks that `predict_mode_a` gives an event equal the ranks
  of that event in the backtest path with the same spec (all feature groups, fitted on earlier
  events), for three events, one of them where the model's order differs from the championship's;
  the model must really have fitted. Also: the event's own rows and later events in the history,
  its labels and its stage data change nothing.
- [x] An empty history (no stored event) gives the championship order, as the fallback promises.
- [x] The history guard: a final but unstored earlier event (also in a previous season) is refused,
  `has_data` false and later events are not, a baseline only warns, a frozen mode A is not checked.
  A `ValueError` while building mode A is a `PredictionError`, with the traceback in the log.
- [x] The model and the kept mode A together (added 28 December 2026): a saved mode A of the model
  stays when the start list or the shakedown disappears, and when the model fails on a later run.
- [x] `tests/test_config.py` (the allowed names and messages), `tests/test_predict.py`,
  `tests/test_live.py`, `tests/test_cli.py` and `tests/test_readme.py` updated;
  `tests/test_workflows.py` needed no change.

**Then switch and document:**

- [ ] Set `predict.mode_a_model: model` in `config/config.yaml`. In the same commit, update
  `tests/test_config.py::test_committed_config_loads_with_defaults`: it expects the committed
  `predict` section to equal the defaults.
- [ ] `docs/usage.md` (the `model` block of a prediction file, `kind: "model"`, the allowed values
  of `mode_a_model`), `docs/automation.md` (what mode A runs, the run time), the README text,
  this section (status: done, with the date and the first rally on the model), the CLAUDE.md
  status, and tick the box in the roadmap.
- [ ] Note for the scores: `wrc evaluate` averages the mode A scores per mode, not per model
  (`evaluation/history.py`), so the 2027 average mixes the Monte-Carlo baseline prediction with the
  model's. Every prediction file keeps its model name, so this can be split later; mention it in the
  README or `docs/usage.md` when the switch is made.

## Elo rating

An Elo rating per driver as two extra features of the final model was tried on the validation
events (+0.9 position score, standard error 1.0): not adopted by the rule fixed in advance, so no
configured model uses it. Rule and numbers are in [elo_experiment.md](elo_experiment.md).

## Odds

Win and podium chances per car, simulated from the scores of the final model with a retirement
chance per driver, were tried on the validation events: a mean Brier score of 0.124 against 0.134
for the championship standing (difference 0.0095, standard error 0.0033), "adopt" by the rule fixed
in advance. Rule, numbers and limitations are in [odds_experiment.md](odds_experiment.md).

A second comparison, against chances from the championship points, also gave "adopt", but on thin
evidence: 0.0052 better (standard error 0.0030) on the 45 rallies of 2020-2023, and about one
standard error when 2019 counts too ([odds_points_experiment.md](odds_points_experiment.md)).
Nothing is built into the prediction; adopting is the owner's decision.

## Final model and storage

The final model is the spec of `model.final` in `config/config.yaml`, which is the family that rule 2
selected; `config.model.final_spec()` returns it and `config.model.specs()` returns all three tuned
models by family.

**No saved model.** Nothing is trained and stored: `output/models/` stays in `.gitignore` and no
model file is written. When the model is used live (part 3), every prediction run refits it on all
stored events before the event (a fresh predictor per run, fitted lazily on the rows that started
strictly earlier, exactly as the backtest does for every event), as the baselines are refitted
today. That has three advantages:
nothing binary has to reach the scheduled workflow, a live prediction is identical to the same
event in the backtest, and there is no model file that could be out of date with the data or the
code. A fit is small (about 1,100 rows).

### Reading `model_interpretation.csv`

The columns, whatever the numbers are:

- It has one row per model and feature, with the columns `model`, `feature`, `gain_share`,
  `mean_abs_shap` and `coefficient`. Each tuned model is fitted on **all stored events**, with the
  recency weights relative to the season of the latest stored event (the start date is the day
  after that event). This is close to, but not exactly, the fit of the next live prediction, which
  weighs relative to the season of the event it predicts.
- **`gain_share`** (XGBoost): the part of the total gain of all splits that comes from splits on this
  feature; 0 for every feature if the model has no split. **`mean_abs_shap`** (XGBoost): the mean
  absolute exact TreeSHAP value (`pred_contribs` of XGBoost itself, no extra dependency) over all
  rows of the stored events, on the scale of the model output. For the regressor that is the label
  (`result_pct`, so a fraction of the field); for the ranker it is the ranking score, so only the
  ratios between features mean something, not positions.
- **`coefficient`** (Ridge): the coefficient on the imputed and standardised inputs, so the
  coefficients of different features are comparable. A negative coefficient means a higher value of
  the feature goes with a better (lower) label.
- A column that does not apply to a family is empty.
- Both measures are **in-sample** and **not causal**: they describe what one model relies on, not
  what causes a result. Correlated features share their importance (the championship columns, or
  the form and pace columns, can substitute for each other), and a feature with 0 gain is not chosen
  by this small model, which does not prove that it is useless.

## Reproducing

Order of the commands (options and output files in [usage.md](usage.md#commands)):

```powershell
uv run wrc fetch                          # only for newer data
uv run wrc tune --workers 4               # the same file for any number of workers
# paste the printed `model:` block into config/config.yaml, commit it with model_tuning.csv
uv run wrc backtest --suite models        # scores the holdout: only after that commit
```

`wrc tune` does not write the configuration; `tests/test_model_choice.py` checks that what was pasted
is what the rules select. `wrc backtest --suite models` refuses to run without a `model:` section.
The columns of the files are under [Output of the tuning](#tuning-and-evaluation-protocol).

**Determinism.** All outputs are sorted, rounded to six decimals and written atomically with `\n`
line endings. The models have no random element that depends on the machine (a fixed `random_state`,
no row sampling, one thread), so a rerun on the same machine with the same tables, code and package
versions gives byte-identical files; tests check this for the tuning and the comparison, and that
the tuning file does not change when the holdout tables are added. The baseline rows in
`backtest_models.csv` are the rows of `backtest_baselines.csv`, and the validation rows of a tuned
model are its row in `model_tuning.csv` (both are tested). A different XGBoost version can give
different trees, so the versions are pinned in `uv.lock`. The number of workers does not matter
([measured times](evaluation.md#parallel-runs)).

**Linux and the committed tuning file.** On Linux `wrc tune` does not give the committed
`model_tuning.csv` byte for byte (checked on 24 December 2026 on two Linux machines, with the same
code and package versions). All 108 XGBoost rows differ, by up to about 2.7 points of position
score; the 24 Ridge rows and the four baseline rows are equal, and the rules select the same three
winners and the same final model. The cause has not been investigated.

## Limitations

- **Selection optimism.** The winner of each family is the best of 24 or 54 configurations, and the
  final family the best of three, on the same 58 events. The validation scores of the chosen
  models are therefore optimistic, and the differences between the configurations are of the same
  order as their standard error. The one-standard-error rule prefers the simpler configuration when
  it is within the noise, but it does not shrink the score of the chosen model: that is still the
  score of one of many configurations on the events it was chosen on.
- **The holdout is spent.** The holdout (40 events) was never used for a choice, and it was scored
  once, on 6 December 2026, after the choice was pushed. From now on it is no longer untouched: any later change to the
  features, the grid or the models is informed by it. From then on only the 2027 rallies remain a
  clean test. A change after the run has to be said so here, as F1-Predictor does.
- **WRC27 is unobserved.** The 2027 regulations are a new era; the training data has no WRC27
  event, and car and team features may not transfer. The recency half-life is the only measure
  taken against that, and it is only one of the two options of the tuning.
- **Small data.** About 1,100 training rows at the end of the data and 58 validation events: a gain of
  a few position score points cannot be told from noise. One event is about 1.7 points of the mean
  position score.
- **Narrow search.** One label, one `FeatureConfig` (windows and shrinkages are not tuned), a fixed
  `learning_rate` and `colsample_bytree`, two half-lives and one ranking objective. The grid has
  edges; a winner on one is reported as such in the tuning result.
- **Interpretation is in-sample** and describes one model fitted on all stored events.
- **The limitations of the features apply.** See [features.md](features.md#limitations): team form
  groups by manufacturer, pace is built from final data, missing entry list order, shakedown and
  start lists, and the points label is the project's own table.
- **The live data is not the backtest data.** The backtest uses final data of past events; the live
  prediction uses what the API showed at that hour, see
  [evaluation.md](evaluation.md#live-predictions-and-their-scores).
