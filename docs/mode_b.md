# The mode B model

The model that predicts the final order after a completed stage (phase 8): its features, how it
learns, how it was chosen, and for which part of a rally it beats the current order. Read it when
you touch the mode B features, models or their live switch. The replay behind it is in
[evaluation.md](evaluation.md#stage-cut-off-replay), the mode A model it builds on in
[model.md](model.md).

## Summary

- **Chosen model: `b_ridge_a10_core`.** Ridge (alpha 10) on five features: the current order, the
  order the mode A model predicted before the start, and how much of the distance is left. It starts
  from the current order and learns a correction.
- **It helps early in a rally only.** In the first quarter of the distance it scores 42.1 against
  40.3 for the current order: +1.8 points, standard error 0.86, on 58 validation rallies. After that
  the gain is no more than noise, and after half of the distance nothing is left to gain.
- **Everything that was measured during the rally itself added nothing** beyond the current order:
  time gaps, pace, stage wins, missed stages.
- **Not live.** `wrc predict` still uses `current_order` for every cut-off. The rule allows the model
  in the first quarter; the switch is a separate step ([Going live](#going-live)). The holdout has
  not been scored with a mode B model.

## Features

[`features/cutoff.py`](../src/wrc_predictor/features/cutoff.py), `CutoffFeatures`. One row per car that
is running at cut-off k. `pct` is a place in the field from 0 (first) to 1 (last).

| Group | Feature | Meaning |
|---|---|---|
| `position` | `current_pct` | The current position. |
| | `remaining_share` | The planned distance of the stages after k, divided by that plus the distance driven. |
| `mode_a` | `mode_a_pct` | The place the final mode A model (`model.final`, whatever `predict.mode_a_model` says) predicted before the first stage. |
| `gaps` | `gap_leader_per_km`, `gap_ahead_per_km`, `gap_behind_per_km` | The gap in seconds per remaining km, at most 1. The leader has 0 to the leader and to the car ahead; nobody behind counts as 1. |
| `pace` | `rally_pace` | The mean of `100 x (time / fastest RC1 time - 1)` over the normal, completed stages with a `Default` time, without incidents (as `pace_pct` in [features.md](features.md#the-cars-table)); minus the mean of the running cars, and shrunk towards it by 3 stages. |
| | `recent_pace` | The same over the car's last 3 such stages. |
| | `stage_win_share` | The share of the stages so far on which the car was fastest. |
| `setbacks` | `rejoined`, `stages_missed` | From the replay. |

`current_pct`, `mode_a_pct`, the gaps and both paces also enter multiplied by `remaining_share`
(`..._x_remaining`). A value that is equal for all cars of a cut-off cannot change their order in a
linear model; the product lets the effect of a feature fade as the rally nears its end.

**No leakage.** The features at k read stages 1..k, the planned distances and the mode A order. The
mode A order of a rally comes from a model fitted on strictly earlier rallies, also for the rows the
mode B model trains on. The status of a later stage is never read, so a later cancellation is not
known. `tests/test_cutoff_features.py` changes, deletes and adds everything after k and the final
result at every cut-off, requires exactly the same features, and checks that the test catches
features that leak on purpose. The same check ran once on the real data (25 December 2026): 1,295
cut-offs of the 71 rallies up to 2023, all exactly equal.

**Not used:** the start order of the next day and the split times. On gravel the start order is worth
0.34 points of pace against 1.0 point of noise per stage ([exploration.md](exploration.md)), and it is
not known when a start list appears live. Splits have not been explored.

## The model

[`models/cutoff.py`](../src/wrc_predictor/models/cutoff.py), `RidgeCutoffPredictor` and
`XGBCutoffPredictor`.

- **Target:** `result_pct - current_pct`, for cars that are running at k and classified in the end.
  The prediction is `current_pct` plus the correction, so stronger regularisation means closer to the
  current order.
- **One model for all cut-offs.** Every rally weighs the same in the training (1 / its number of
  cut-offs), times the recency weight of its season.
- **Cars that are out stay last,** in the current order. That is a rule and not a prediction
  (decision of the project owner): about 65% of them rejoin before the last quarter, but they finish
  at 76% of the field on average.
- **Without history** the prediction is the current order.

Specs are `CutoffModelSpec` in [`models/specs.py`](../src/wrc_predictor/models/specs.py); their names
start with `b_`.

## Protocol

[`evaluation/cutoff_selection.py`](../src/wrc_predictor/evaluation/cutoff_selection.py). The rules were
committed before the first run on the real data.

- **Validation rallies only** (58, 2019-2023). The holdout is not even loaded.
- **The rally is the unit.** Scores are first averaged over the cut-offs of a rally in a part of the
  distance, then over the rallies. Gains are paired per rally, with the standard error over the
  rallies.
- **Choices use the first three quarters of the distance.** In the last quarter the current order
  always stays, so it does not steer a choice. The cut-off after the last stage never counts.
- **Experiment log** (`wrc backtest --suite mode-b-features`, `mode_b_features.csv`): Ridge with alpha
  1, each group added alone to `position`; a group is kept when its gain is above 0.
- **Tuning** (`wrc tune --mode B`, `mode_b_tuning.csv`): 52 models. Ridge (alpha 0.1, 1, 10, 100) and
  the XGBoost regressor (depth 1-3; 50, 100, 300 trees), each with the feature sets `core` (`position`
  and `mode_a`) and `all`, with and without a half-life of 2 seasons. The one-standard-error rules of
  [mode A](model.md#selection-rules) pick the model.
- **Live rule** (`mode_b_quarters.csv`; decision of the project owner, 25 December 2026): in a quarter
  of the distance the model may replace the current order when its mean gain is larger than one
  standard error. Never in the last quarter. This is stricter than the bar for mode A, because
  several quarters give several chances of a lucky result.

## Results

Position score, run of 25 December 2026.

| Added to the current order | Gain, 0-75% | Standard error | Decision |
|---|---:|---:|---|
| `mode_a` | +0.53 | 0.43 | kept |
| `gaps` | -0.07 | 0.09 | dropped |
| `pace` | -0.04 | 0.07 | dropped |
| `setbacks` | -0.01 | 0.01 | dropped |

The kept groups are exactly the `core` feature set. The tuning chose `b_ridge_a10_core` (+0.73 over
0-75%, standard error 0.33). The best score was `b_ridge_a10_all_h2` with +0.84, which is within one
standard error of the simpler choice. The XGBoost models score lower (+0.36 at
best), and 11 of the 24 with depth 2 or 3 score below the current order.

| Distance | Current order | Model | Gain | Standard error | Rallies better / worse | May go live |
|---|---:|---:|---:|---:|---:|---|
| 0-25% | 40.3 | 42.1 | +1.82 | 0.86 | 32 / 17 | yes |
| 25-50% | 60.3 | 60.5 | +0.26 | 0.27 | 13 / 6 | no |
| 50-75% | 77.2 | 77.2 | -0.02 | 0.06 | 1 / 1 | no |
| 75-100% | 94.0 | 94.0 | 0.00 | 0.00 | 0 / 0 | never |

**What it does.** Fitted on the rallies up to 2023, the model gives the mode A order a weight of 38%
after 5% of the distance, 27% after a quarter, 16% halfway and 8% after three quarters; the rest goes
to the current order. That is why it stops changing the order later on.

## Limitations

- **The gain is small and slightly optimistic.** The model is the choice out of 52 on the same 58
  rallies, and the mode A model inside it was chosen on them too. The gain is about two standard
  errors before that is taken into account.
- **In the first tenth of the distance the mode A order alone scores higher** (33.0 against 30.9 for
  this model and 28.9 for the current order, on the same rallies). One linear model for all cut-offs
  does not move away from mode A fast enough there; the difference is within the noise.
- **Few live predictions fall in the first quarter:** about 4 stages per rally, and a run only
  predicts the newest completed stage ([automation.md](automation.md#sparse-scheduled-runs)).
- **Final data.** Times and penalties are the final ones, so the backtest can know slightly more than
  a live prediction.
- **XGBoost rows can differ per machine** in the tuning file, as in
  [mode A](model.md#reproducing). The chosen model is Ridge.

## Going live

Open. The order that keeps the live measurements readable:

1. Mode A first: [part 3](model.md#part-3-the-checklist), after Rallye Monte-Carlo 2027. The mode B
   model needs the order of the mode A model.
2. Score the holdout once with the chosen model and only report it. There is no command for that
   yet.
3. Let `wrc predict` use the model for cut-offs in the first quarter and `current_order` after it.
   `predict.mode_b_model` accepts baselines only today, and the prediction needs the feature inputs of
   the live event.

## Reproducing

```powershell
uv run wrc backtest --suite mode-b-features --workers 4   # mode_b_features.csv, about 1 minute
uv run wrc tune --mode B --workers 4                      # the tuning and the quarters, about 4 minutes
```

Both write to `output/backtests/` and need the `model` section in the configuration (the mode A
model). `tests/test_mode_b_choice.py` checks that the committed files follow from the rules. The times
are from a Linux VM with 4 vCPUs.
