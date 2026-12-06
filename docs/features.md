# Features

This page describes the features of the mode A model (phase 7): what each feature means, how the
cars table and the feature table are built, how leakage is tested, and how every feature group is
measured in the walk-forward backtest. The numbers of that measurement are in the
[experiment log](#experiment-log) at the end; the model that uses the features and the tuning
follow in `model.md` (phase 7, part 2).

## What the features are for

Mode A predicts the classified final order of the RC1 cars once the entry list, the start list and
the shakedown are published, before the first stage (see
[Prediction moments](evaluation.md#prediction-moments-and-data-contract)). The features turn what is
known at that moment into one row of numbers per car:

- **Pre-event columns of the event itself:** the position on the entry list, the best shakedown
  time, the car's manufacturer, the surface, the regulation era, the rally and the car's place in
  the start list of the first leg (the road order).
- **History of earlier events:** the results, points, stage pace and retirements of the driver and
  of the manufacturer at events that started on an earlier date.

The features are mode A only. Mode B features at cut-off k (phase 8) come later and will build on
these.

## Golden rule

A feature of event E uses only (a) the pre-event columns and the context of E itself and (b) the
labels and outcomes of events whose `start_date` is **strictly earlier** than E's.

- **Same-day events never see each other.** Two rallies on one date (the tests have such a pair)
  are both "not earlier" for each other. In the code every statistic works
  on a dense index of the distinct start dates (`_date_index`), and the history is aggregated per
  (key, date) before it is shifted.
- **Shift first, then roll.** Per driver the series is sorted by date, shifted by one event and only
  then rolled or summed (an exclusive cumulative sum for the totals). A driver starts at most one
  event per date (`build_features` raises otherwise), so "the driver's earlier rows" are exactly
  "the driver's events on an earlier date".
- **Team features are aggregated per (manufacturer, era, date) before shifting.** A shift on car
  rows would let a teammate's result in the same event count, see
  [Special cases](#special-cases).
- **Outcomes are labels.** `ever_out`, `pace_pct` and `pace_stages` describe the end of the event,
  like `classified`, `classified_rank`, `final_rank` and `points`. Of the event being predicted
  they are never read; of earlier events they are history.
- **Missing means unknown.** The event that is being predicted has no labels and no outcomes. A
  table without the label columns, or with them missing, gives the same features for that event.

The rule is the project rule in [CLAUDE.md](../CLAUDE.md#domain-rules-that-are-easy-to-get-wrong)
and is tested, see [Leakage tests](#leakage-tests).

## The cars table

`features/inputs.py`. One row per car per event, sorted by (`start_date`, `event_id`, `entry_id`).
It is the mode A frame of [evaluation.md](evaluation.md#frames) (ids, pre-event columns and labels,
`MODE_A_COLUMNS`) plus two kinds of extra column.

**Context** (`CONTEXT_COLUMNS`): known before the first stage, so also available for a live event.

| Column | Dtype | Meaning |
|---|---|---|
| `manufacturer` | str | The car's make from `entries`; can be missing. |
| `surface` | str | The surface of the event from the calendar (`gravel`, `tarmac`, `snow`, `mixed`); can be missing. |
| `era` | str | The regulation era of the season: `wrc` (2018-2021), `rally1` (2022-2026), `wrc27` (from 2027); `era_of(season)`. |
| `road_order` | Int64 | The place in the start list of the first leg, renumbered 1..m among the car set; see below. |

**Road order.** The start list of the leg of the first stage in driving order, renumbered 1..m among
the cars of the car set. It is used only when that leg contains at least one normal special stage
(`stage_type` `SpecialStage`) in the stage plan. Otherwise every car's `road_order` is missing. It is
also missing for a car that is not on the list and for every car when the list is missing. Only the
stage plan (leg and stage order, stage types) is read from `stages`, never a status or a time, so
the context is the same at any stage cut-off.

Why the normal-stage rule: a first leg of only super specials (a Thursday-night leg) starts in a
different order, roughly the reverse of the seeding (Spearman -0.71 with the championship in 29 of
the first legs of 2018-2023, see [exploration.md](exploration.md#3-road-order-road_rulescsv-road_effectcsv-stage_noisecsv)).
That order says little about who sweeps the road on the first full day, and the start list of the
next leg is only published after the first leg, so it cannot be used before the first stage.

**Outcomes** (`OUTCOME_COLUMNS`): describe the end of the event. They are labels.

| Column | Dtype | Meaning |
|---|---|---|
| `ever_out` | float64 | 1.0 if the car missed a stage in the replayed state after the last stage with times (it retired, with or without a later rejoin), else 0.0. |
| `pace_pct` | float64 | The car's mean stage pace, see below; missing below `MIN_PACE_STAGES` (3) stages. |
| `pace_stages` | int64 | The number of stages in that mean. |

**Pace.** For one stage the pace is `100 * (elapsed / fastest - 1)`: how many percent slower than the
fastest RC1 car the car was. `fastest` is the fastest `Default` time among the RC1 car set, so the
number measures the car against the field and not against the clock. A stage is a qualifying stage
when it says something about the car's pace:

- the stage is `Completed` (an interrupted stage has assessed times) and a normal special stage
  (`SpecialStage`; not a Power Stage, a super special or a head-to-head, which differ in length and
  in rules);
- the time is a driven `Default` time (`replay.classify_times`, kind `driven`), not a notional,
  assessed or penalty time;
- the car had not missed an earlier stage: after a retirement and rejoin the car runs with damage or
  on another day's plan, and its penalty times are not pace.

**Incidents are relative to the car's own pace.** Among its qualifying stages, a stage is an incident
and is dropped when its pace is more than `PACE_INCIDENT_PCT` (10.0) points slower than the car's
own median stage pace at that event. `pace_pct` is the mean of the remaining stages. A puncture or an
off is not pace, but a slow, steady car keeps its real pace: a fixed cap against the fastest car
would drop the slow stages of a slow car and make it look faster than it is.

`ever_out` and `pace_pct` of the event itself never enter its features; they feed the retirement,
pace and team features of later events.

**Loading.** `load_feature_inputs(tables_dir)` builds the cars table of every stored event with data
(`event_cars`, the mode A frame with labels, context and outcomes) and returns it with the events
(`FeatureInputs`). `live_cars` builds the rows of an event that is still to be predicted: only the
pre-event frame columns and the context. After concatenating them under the finished events their
labels and outcomes are missing, and everything downstream accepts that. The tables come from
`data/store.py` (`stored_event_tables`, which loads each table once for all events and treats the
shakedown and the start lists as optional).

## Building the features

`features/build.py`. `build_features(cars, config)` takes the cars table and returns one row of
features per car: only the feature columns, `float64`, with the index and row order of `cars` and the
columns in the order of `feature_columns(config)`. `with_features(cars, config)` returns the cars
without the context and outcome columns, plus the feature columns (the labels stay, because a model
needs them to train).

```python
from wrc_predictor.features.build import FeatureConfig, build_features, feature_columns
from wrc_predictor.features.inputs import load_feature_inputs

inputs = load_feature_inputs(tables_dir)  # cars table of every stored event
config = FeatureConfig(groups=("championship", "driver_form"))
features = build_features(inputs.cars, config)
assert list(features.columns) == feature_columns(config)
```

`build_features` validates its input: the pre-event frame columns and the context columns must be
present; the table may not be empty; `season`, `event_id`, `entry_id`, `driver_key` and `start_date`
may not be missing; (`event_id`, `entry_id`) and (`event_id`, `driver_key`) must be unique; every
event has exactly one season and one start date; and a driver may not start two events on one date.
The label and outcome columns may be absent or partly missing (unknown), but the label columns
(`classified`, `classified_rank`, `final_rank`, `points`) must be all present or all absent. The
input is not modified and the row order of the input cannot change a feature, not even in the last
digit of a sum: the groups work on a copy sorted by (date, event, entry).

A missing feature value stays `NaN` in the table; counts are 0 without history. Each model decides
how to handle missing values (the Ridge instrument imputes the median of its training rows).

## Configuration

`FeatureConfig` in [`build.py`](../src/wrc_predictor/features/build.py), a frozen dataclass.

| Field | Default | Meaning |
|---|---|---|
| `groups` | all ten groups | Enabled feature groups; the column order is fixed by `FEATURE_GROUPS`. |
| `form_windows` | `(3, 10)` | Windows (number of earlier events) of the driver form and pace form columns. |
| `team_window` | `5` | Window (number of earlier team-events) of the team form columns. |
| `surface_shrinkage` | `5.0` | k in the shrinkage of the surface feature; higher pulls harder towards 0. |
| `rally_shrinkage` | `3.0` | The same for the rally (event history) feature. |
| `retirement_shrinkage` | `10.0` | k in the shrunk retirement rates; higher pulls harder towards the pooled rate. |

With the defaults the table has 26 feature columns. Lists (for example from a YAML file) become
tuples. An empty group list, an unknown or duplicate group, empty, duplicate or non-positive windows,
a non-positive `team_window` and a negative or infinite shrinkage raise a `ValueError`.

The settings live in code, not in `config/config.yaml`: they are experiment settings that belong to
the code that was measured, and a changed default would silently change an experiment that is
already in the log. Only the CLI reads the YAML (see [usage.md](usage.md)); the model's choice of
groups is decided on validation events and recorded in `model.md`.

## Features per group

Column names with `{w}` exist for each window in `form_windows`. "Earlier events" are events with a
strictly earlier `start_date`, across seasons and eras unless stated otherwise. Each group is one
function in [`groups.py`](../src/wrc_predictor/features/groups.py). A `pct` is a rank turned into
0..1: `(r - 1) / (m - 1)` for rank r among m cars, 0.0 when m is 1; lower is better. `result_pct` of
a car at an earlier event is `(classified_rank - 1) / (k - 1)` with k the number of classified RC1
cars of that event (0.0 when k is 1); it is missing for cars that were not classified.

The groups are in a fixed order. `championship` is the base: it is also the best baseline.

### `championship`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `champ_rank_pct` | pct of the rank that `ChampionshipBaseline` predicts | `points` of earlier events, `entry_list_order` | never |
| `champ_points_share` | the driver's points at earlier events of this season divided by the maximum of the event's cars | `points`, `driver_key` | never; 0.0 when nobody has points |
| `champ_prev_points_share` | the same for the previous season | same | never; 0.0 when nobody has points |

`champ_rank_pct` is computed with the baseline itself, so the feature and the baseline cannot drift
apart (the baseline keeps only train rows that start strictly before the event, and breaks ties with
the fallback chain of [evaluation.md](evaluation.md#baselines)).

### `entry_list`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `entry_list_pct` | pct of the position on the organiser's entry list among the cars that have one | `entry_list_order` | where the position is missing (all of 2018) |

### `driver_form`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `driver_result_mean_{w}` | mean `result_pct` over the driver's last w earlier events, skipping events without one | `classified_rank`, `driver_key` | if none of the w events has a result |
| `driver_points_mean_{w}` | mean `points` over the same events | `points` | at a debutant |
| `driver_prior_events` | number of earlier events of the driver | `driver_key` | never; 0 for a debutant |

The window counts events, not events with a result: a retirement inside the window is skipped, not
replaced by a later event. The driver is matched across events by `driver_key`, never by
`driver_id`.

### `pace_form`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `driver_pace_mean_{w}` | mean `pace_pct` over the driver's last w earlier events, skipping events without a pace | `pace_pct` | if none of the w events has a pace |

### `team_form`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `team_result_mean` | per (manufacturer, era, start date) the mean `result_pct`; then the mean over the manufacturer's last `team_window` earlier team-events (dates) within the same era | `result_pct`, `manufacturer`, `era` | without manufacturer or history |
| `team_points_mean` | the same for the mean `points` per car | `points` | same |
| `team_pace_mean` | the same for the mean `pace_pct` | `pace_pct` | same |

A teammate's outcome at E never changes E's team features, and the history resets at each era: the
cars change, so an era starts without history.

### `surface_form`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `surface_prior_events` | n: the driver's earlier events on E's surface that have a `result_pct` | `result_pct`, `surface` | 0 without surface or history |
| `surface_delta_shrunk` | `n / (n + surface_shrinkage)` times (the driver's mean `result_pct` on that surface minus the mean over all earlier events) | same | 0.0 without surface or history |

Negative means better than usual on this surface. The shrinkage protects against noise when a driver
has few events on a surface.

### `event_history`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `rally_prior_events` | n: the driver's earlier events at the same rally (`rally_key`) that have a `result_pct` | `result_pct`, `rally_key` | 0 without key or history |
| `rally_delta_shrunk` | the same formula as the surface, per rally, with `rally_shrinkage` | same | 0.0 without key or history |

There is at most one edition per year, so n is small; the [exploration](exploration.md#6-event-history-history_valuecsv)
found that the previous edition adds little beyond the championship.

### `road_position`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `road_position_pct` | pct of `road_order` among the event's cars that have one | `road_order` | if no car has a road order |
| `road_missing` | 1.0 if the car has no road order, else 0.0 | `road_order` | never |
| `road_position_gravel` | `road_position_pct` on gravel events, 0.0 on every other surface (also a missing surface), even when the pct is missing | `road_order`, `surface` | only on gravel events without a road position |

The gravel column lets a linear model learn that the first starters sweep the road clean on gravel
and not on tarmac. Only the surface `gravel` counts: a `mixed` rally (3 events in 2018-2026) is
treated like the other surfaces, because its first leg can be either. The exploration found that the first full day often runs in championship order, so
this group may add little beyond the championship; the log measures it.

### `shakedown`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `shakedown_rank_pct` | pct of the best shakedown time among the event's cars that have one (ties get the lowest rank) | `best_shakedown_ms` | without a time |
| `shakedown_gap_pct` | `100 * (best / fastest - 1)`, capped at `SHAKEDOWN_GAP_CAP_PCT` (5.0) | same | without a time |
| `shakedown_missing` | 1.0 if the car has no shakedown time, else 0.0 | same | never |

A slow shakedown time says little about the rally pace, so the gap is capped.

### `retirement_rate`

| Column | Meaning | Source | Missing |
|---|---|---|---|
| `driver_out_rate_shrunk` | `(outs + k * p) / (n + k)` over the driver's earlier events, k = `retirement_shrinkage` | `ever_out`, `driver_key` | before any event has an outcome |
| `team_out_rate_shrunk` | the same over the manufacturer's earlier events within the era | `ever_out`, `manufacturer`, `era` | without manufacturer, or before any outcome |

outs and n are the cars that were out and the cars that have an outcome in that history; p is the
pooled `ever_out` rate over all cars of all events that started before the event's date. With no
history of its own (n = 0) the rate is p. The retirement rate of a single driver is noisy (see
[exploration.md](exploration.md#5-retirements-retirement_csv-rejoincsv)), which is why it is shrunk
towards the pooled rate.

## Special cases

- **Missing shakedown** (2021 Rallye Monte-Carlo, 2023 Acropolis Rally Greece, and cars without a
  time): the shakedown features are missing and `shakedown_missing` is 1.0; the model decides how to
  fill them.
- **Missing start lists.** One or two legs lack a start list in 11 events, see
  [data_pipeline.md](data_pipeline.md); the first leg's list is missing in 7 of them. Then
  `road_order` is missing for every car, `road_position_pct` is missing and `road_missing` is 1.0.
- **Thursday-night first legs.** A first leg of only super specials has no usable road order, see
  [The cars table](#the-cars-table); all its cars get a missing `road_order`.
- **Entry list order in 2018.** The API gives 0 for every car, which is turned into missing, so
  `entry_list_pct` is missing for all of 2018.
- **Cold start.** A debutant has `driver_prior_events` 0 and missing form, pace and retirement
  history; counts and shrunk deltas are 0. A manufacturer without history in its era has missing team
  features.
- **Era resets.** The team features (form and retirement rate) are computed per (manufacturer, era):
  the 2022 and 2027 regulation changes start a team without history. The driver features run across
  eras, because a driver stays the same driver.
- **Renumbered driver ids.** The API renumbered every person for 2026, so a driver is matched across
  events by `driver_key` (the normalised name), never by `driver_id`. `driver_id` is only used to
  break ties within one event.
- **Same-day events.** Cars of different events on one date form one team-event, so the second event
  of a pair cannot see the first.
- **A teammate in the same event.** Because the teams are aggregated per date before the shift, the
  result of the other works car in E never changes E's team features.
- **Only one classified car.** `result_pct` is 0.0 for an event with a single classified car; an
  event without labels has no `result_pct`.

## Leakage tests

[`tests/test_features.py`](../tests/test_features.py) runs offline on a synthetic cars table
(`synthetic_cars`) with two seasons in two eras, a manufacturer and a surface that can be missing,
rally keys that repeat, two events on one date, events without shakedown or road order, cars with
renumbered `driver_id`, and a live event at the end without labels. All ten groups are enabled, so a
new group falls under the tests automatically. The harness `assert_no_leakage` runs three checks for
every event N, on the features of N and of every event that starts on or before N's date (so same-day
events are included):

1. **L1: scrambling the labels and outcomes of N.** `classified`, `classified_rank`, `final_rank`,
   `points`, `ever_out`, `pace_pct` and `pace_stages` of N are replaced by other valid values. The
   features of N and of earlier or same-day events must be bit-identical.
2. **L2: leaving out the future.** Dropping every row that starts after N's date changes nothing.
   This also catches global normalisation and centred windows.
3. **L3: unknown labels.** Setting the labels and outcomes of N to missing changes nothing.

Further checks in the same file:

- the harness itself must measure something: scrambling the labels of an event changes the features
  of later events, and exactly the label-based groups (`championship`, `driver_form`, `pace_form`,
  `team_form`, `surface_form`, `event_history`, `retirement_rate`) change; the pre-event groups
  (`entry_list`, `road_position`, `shakedown`) give identical features with or without any labels;
- the features are not all missing (identical all-missing tables would pass trivially);
- same-day events do not affect each other, and a teammate's outcome in E changes neither the
  teammate's nor the own team features of E;
- a live table without the label columns, and the same table with the labels set to missing, give
  the same features as the full table;
- the row order of the input does not matter, the input is not modified, and a duplicate index is
  fine;
- changing the pre-event columns of E (the shakedown and road order) changes only the features that
  read them, and nothing of other events;
- `champ_rank_pct` equals the rank of `ChampionshipBaseline`, and every group is checked by hand
  against a small computed example.

**The test of the test.** The harness must fail for a leaky builder. These leaks were built in
deliberately (`test_harness_catches_*`) and each one is caught: a rolling mean without the shift, a
team form shifted on car rows (the teammate leak), a global mean, a global normalisation (only L2
sees this one), a team window that includes the same date, team features shifted per event instead
of per date (the same-day leak), and a builder that reads the label of the event itself.

**The predictors.** The same idea holds for the model side. `tests/test_models.py` and
`tests/test_model_selection.py` check that a predictor gives the same ranks when the label columns
are absent, that the event itself and later events in `train` change nothing, that the order of the
train rows and of the event rows cannot change a prediction, that the model is fitted once per start
date and never on same-day events, and that the experiment log does not change when the holdout
tables are added (it scores validation events only).

**The real data.** The reviewer of phase 7 checked the real tables as well, and the check was
repeated after the review fixes: all 111 stored events give bit-identical features when the cars
table is rebuilt in the live shape (the earlier events plus the event predicted without labels and
outcomes, as it will be live) and when the later events are removed from the table. This is a
one-time check, not a test, because tests never read `data/`.

How a predictor and the backtest are protected is also in
[evaluation.md](evaluation.md#prediction-moments-and-data-contract).

## Measuring instrument

The final model follows in `model.md`. To measure feature groups, phase 7 uses one fixed instrument:
`RidgeFeaturePredictor` ([`linear.py`](../src/wrc_predictor/models/linear.py), with the shared
`FeaturePredictor` of [`common.py`](../src/wrc_predictor/models/common.py)). A linear model is quick
and hard to overfit with about 1,100 training rows, so differences between experiments come from the
features and not from tuning. The settings are fixed in code (`INSTRUMENT_ALPHA` = 1.0) before the
data was looked at.

The pipeline is `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler` and
`Ridge(alpha=1.0)`, retrained for every predicted event on the events that started strictly earlier.
The imputer and the scaler are fitted on those training rows only, so the predicted event never
influences them. The predicted label is turned into ranks; equal predictions are ordered by
`driver_id`. The training rows are sorted by (`start_date`, `event_id`, `driver_id`), so their order
in `train` can never change a prediction, and the model is fitted once per start date.

**Labels.** Two ways to turn the final order of a past event into a number that is comparable across
fields of different size (`LABELS`); lower is better:

| Label | y | Rows |
|---|---|---|
| `classified` | `result_pct`: `(classified_rank - 1) / (k - 1)` | the k classified cars of events with k at least 2; other cars are dropped |
| `all_cars` | `(final_rank - 1) / (n - 1)` | all n cars of events with n at least 2, in [the order of the target](evaluation.md#car-set-and-target) |

Both are measured; the better one goes on (see the protocol below). For the ranking models of part 2
the relevance is `k - classified_rank` and `n - final_rank` respectively.

**Recency weights.** `recency_weights(seasons, season, half_life)` gives a training row the weight
`0.5 ** ((season - row_season) / half_life)`; all ones without a half-life. This is for the recency
rows of the log.

**Fallback.** With nothing to learn from (no train columns, no rows, no row before the event, or no
usable label rows) the predictor returns the `ChampionshipBaseline` order, as the first events of a
backtest have no history. The event must have `entry_list_order`, which the fallback needs. A
feature column that is a label, an identifier or one of the outcome columns is never allowed:
`FeaturePredictor` raises a `ValueError`. Subclasses implement `_fit_model(X, y, weights, train)`
(a ranker derives its groups from `train["event_id"]`) and `_score(X)`.

**Sanity check of the instrument.** A test checks that Ridge on `champ_rank_pct` alone reproduces
the order of the championship baseline, in the backtest too.

## Experiment protocol

`wrc backtest --suite features` ([usage.md](usage.md#wrc-backtest),
`evaluation/model_selection.py`). The protocol is fixed in code before the data is looked at.

**Validation events only.** Only the 58 validation events (2019-2023) are scored. The holdout
(2024-2026) stays unseen by every choice made here, unlike the F1-Predictor log, which also ran on
the holdout. The features of an event read only earlier events, so building them on all stored
events and dropping the holdout afterwards gives the same frames as building them on the validation
events alone (a test pins that, and a test checks that the files do not change when the holdout
tables are added). The decision of the project owner, 6 December 2026.

**One group at a time.** Each group is added alone to the base group (`championship`), so its gain is
not mixed with another group's. The selection metric is the mean position score
([evaluation.md](evaluation.md#metrics)). The gain of a group is the paired mean difference of the
position score per event to the base (`evaluation/compare.py`, `paired_differences`): the events
differ much more from each other than the experiments do (the
[noise floor](exploration.md#4-mode-a-signals-and-the-noise-floor-signals_summarycsv-noise_floorcsv)),
so the difference is taken per event first and its standard error is the spread of those differences.
Every model is scored on exactly the same events, otherwise `paired_differences` raises an error.

**Three passes** over the same events, all in one command:

1. The four mode A baselines (the reference rows) and the choice of the label: Ridge on all ten groups
   with each of the two labels (`label_classified`, `label_all_cars`).
2. The base alone (`base`) and every other group added alone to it (`base+{group}`, nine
   experiments), with the chosen label.
3. The kept groups together (`kept`), also with a recency half-life of 2 and of 4 seasons
   (`kept_h2`, `kept_h4`).

**The label rule.** The label with the higher mean position score of the two Ridge runs on all
groups goes on; scores are compared after rounding to six decimals and a tie goes to `classified`.
Both labels are measured because it is not known beforehand which one gives the better order.

**The keep rule.** A group is kept when `base+{group}` raises the mean position score over `base`
at all: the paired difference, rounded to six decimals as it is written in the log, is greater than 0.
This is a lenient screen, deliberately. The tuning of part 2 still compares the base, the kept groups
and all groups, so a group that is kept by a small margin that is noise costs little, and a group
that is dropped by mistake is not lost for the comparison with all groups. A gain below about 5 to
7 position score points on 58 events cannot be told from noise (the
[noise floor](exploration.md#4-mode-a-signals-and-the-noise-floor-signals_summarycsv-noise_floorcsv)),
so the log reports the standard error next to each gain, and the number of events that are better
and worse, so that the size of the evidence is visible.

**Output.** Two files in `output/backtests/`, written atomically and deterministically (sorted, six
decimals, `\n`), so a rerun on the same data and code gives identical files:

`backtest_features.csv`: the log, one row per experiment.

| Column | Meaning |
|---|---|
| `experiment` | The name: a baseline (`championship`, `entry_list`, `previous_edition`, `shakedown`), `label_classified`, `label_all_cars`, `base`, `base+{group}`, `kept`, `kept_h2` or `kept_h4`. |
| `label` | The label of the Ridge experiment; empty for a baseline. |
| `groups` | The feature groups, joined by `+`; empty for a baseline. |
| `features` | The number of feature columns; 0 for a baseline. |
| `events` | The number of scored events (58). |
| `mae`, `spearman`, `winner_hit`, `podium_overlap`, `position_score` | The [metrics](evaluation.md#metrics), mean per event; `position_score` skips events without a score. |
| `delta_score_vs_base`, `delta_score_vs_base_se` | The paired mean difference of the position score to `base` and its standard error; empty for `base` itself, and the standard error needs at least two events. |
| `delta_mae_vs_base`, `delta_mae_vs_base_se` | The same for the MAE (negative is better). |
| `better_vs_base`, `worse_vs_base` | The number of events with a higher or lower position score than `base`. |
| `delta_score_vs_championship`, `delta_score_vs_championship_se` | The paired difference of the position score to the `championship` baseline and its standard error; empty for the baseline itself. |
| `decision` | `reference` (a baseline), `label` (the two label rows), `base`, `kept` or `dropped` (the `base+{group}` rows), `combined` (the `kept` rows). |

`backtest_features_events.csv`: every result row of every experiment and baseline, one per model and
event, with the columns of `backtest_baselines.csv` (see
[evaluation.md](evaluation.md#walk-forward-backtest)); mode A only, so the cut-off columns are
`0`, empty, `0` and `0.0`. This is the file to recompute any paired difference from.

The model names in both files are exactly the experiment names above, so the baselines in the log
are scored on the same events as the experiments and compare directly.

## Experiment log

Run of 6 December 2026 on the stored 2018-2026 tables: 71 events up to 2023 loaded, the 58
validation events of 2019-2023 scored (2018 is history only). The source is
`output/backtests/backtest_features.csv`; rerun `uv run wrc backtest --suite features` (about 20
seconds) for the current values. The log stops at 2023, so it does not change when 2027 rallies
are stored. Δ is the paired mean difference of the position score per event, with the standard
error in brackets; better/worse counts the events with a higher/lower position score than `base`.
`Winner` is `winner_hit` as a percentage, `Podium` is `podium_overlap` (0 to 3).

| Experiment | Features | MAE | Spearman | Winner | Podium | Position score | Δ vs base (SE) | Better/worse | Δ vs championship (SE) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| championship | – | 2.617 | 0.389 | 29.3% | 1.50 | 27.0 | −2.5 (0.9) | 7 / 19 | – | reference |
| entry_list | – | 2.713 | 0.357 | 24.1% | 1.48 | 24.4 | −5.2 (2.4) | 18 / 30 | −2.7 (2.3) | reference |
| previous_edition | – | 2.790 | 0.317 | 27.6% | 1.28 | 22.4 | −7.1 (3.1) | 17 / 31 | −4.6 (3.3) | reference |
| shakedown | – | 2.704 | 0.332 | 31.0% | 1.36 | 24.7 | −4.9 (3.3) | 23 / 27 | −2.4 (3.2) | reference |
| label_classified | 26 | 2.564 | 0.419 | 27.6% | 1.50 | 31.4 | +1.9 (2.6) | 26 / 23 | +4.4 (2.6) | label |
| label_all_cars | 26 | 2.577 | 0.410 | 24.1% | 1.53 | 31.2 | +1.6 (2.9) | 30 / 23 | +4.1 (3.0) | label |
| base | 3 | 2.539 | 0.413 | 32.8% | 1.53 | 29.6 | – | – | +2.5 (0.9) | base |
| base+entry_list | 4 | 2.552 | 0.408 | 24.1% | 1.47 | 28.9 | −0.7 (0.6) | 5 / 8 | +1.8 (1.0) | dropped |
| base+driver_form | 8 | 2.533 | 0.429 | 19.0% | 1.50 | 29.2 | −0.4 (1.7) | 18 / 20 | +2.1 (2.0) | dropped |
| base+pace_form | 5 | 2.503 | 0.434 | 31.0% | 1.52 | 30.1 | +0.6 (1.0) | 14 / 12 | +3.1 (1.3) | kept |
| base+team_form | 6 | 2.559 | 0.413 | 25.9% | 1.52 | 30.2 | +0.6 (2.0) | 21 / 21 | +3.1 (1.8) | kept |
| base+surface_form | 5 | 2.548 | 0.411 | 29.3% | 1.52 | 29.4 | −0.1 (0.7) | 11 / 11 | +2.4 (1.2) | dropped |
| base+event_history | 5 | 2.536 | 0.411 | 34.5% | 1.47 | 28.2 | −1.4 (1.0) | 10 / 16 | +1.1 (1.4) | dropped |
| base+road_position | 6 | 2.540 | 0.411 | 31.0% | 1.52 | 28.9 | −0.6 (0.4) | 4 / 8 | +1.9 (0.9) | dropped |
| base+shakedown | 6 | 2.508 | 0.426 | 25.9% | 1.50 | 29.9 | +0.3 (1.5) | 18 / 18 | +2.8 (1.7) | kept |
| base+retirement_rate | 5 | 2.517 | 0.421 | 25.9% | 1.48 | 30.4 | +0.9 (1.4) | 20 / 11 | +3.4 (1.4) | kept |
| kept | 13 | 2.482 | 0.437 | 31.0% | 1.50 | 33.5 | +3.9 (2.6) | 30 / 22 | +6.4 (2.5) | combined |
| kept_h2 | 13 | 2.485 | 0.446 | 27.6% | 1.52 | 33.9 | +4.3 (2.6) | 29 / 16 | +6.9 (2.6) | combined |
| kept_h4 | 13 | 2.476 | 0.443 | 27.6% | 1.53 | 33.8 | +4.2 (2.5) | 30 / 17 | +6.8 (2.5) | combined |

The kept groups: `championship`, `pace_form`, `team_form`, `shakedown` and `retirement_rate`.

**A first run before the review.** The log was first run before the leakage review of phase 7.
The review found no leakage but two features whose definition did not match their meaning (the road
order of Thursday super-special legs, and the pace of slow but steady cars). The project owner
decided both amendments on the review's evidence, before the numbers of that first run were shown
to them. The table above is the run after the amendments.

**Conclusions**

1. **The label.** Ridge on all ten groups scores 31.4 with the `classified` label and 31.2 with
   `all_cars`, a difference far inside the noise. By the rule, `classified` goes on; it is also the
   label that matches the position score.
2. **The base is already better than the baseline.** Ridge on the three championship columns
   scores 29.6, against 27.0 for the championship baseline: +2.5 with a standard error of 0.9,
   better in 19 events and worse in 7. It is the most reliable gain in the log. The baseline ranks
   by this season's points first and uses last season's points only to break ties; Ridge weighs
   both together, which matters most early in a season.
3. **No single group is distinguishable from noise.** The four kept groups add between +0.3
   (`shakedown`) and +0.9 (`retirement_rate`) to the base, each within about one standard error.
   The dropped groups lose between 0.1 and 1.4. Event history and road position, which the
   [exploration](exploration.md#where-the-signal-is-and-where-the-noise-is) expected to add little
   beyond the championship, are dropped (−1.4 and −0.6).
4. **Pace is the better form signal.** `pace_form` is kept and `driver_form` (results and points)
   is dropped: past stage pace says more about the next result than past results, which are
   distorted by retirements.
5. **The retirement rate is kept even with the `classified` label.** That label ignores cars that
   retire, so the gain cannot come from predicting retirements; a driver who is often out probably
   also loses time on the stages they finish. It is small (+0.9, standard error 1.4).
6. **Together the kept groups do better than apart.** `kept` (13 features) scores 33.5: +3.9 over
   the base and +6.4 (standard error 2.5) over the championship baseline, more than the sum of the
   single gains (+2.4). This number is optimistic: the kept groups were chosen on the same 58 events
   it is measured on. The honest test is the holdout, once, after the model choice in part 2.
7. **Recency weighting helps a little.** A half-life of 2 seasons adds +0.4 over `kept`, 4 seasons
   +0.3: inside the noise. By the protocol the better half-life (2 seasons) goes into the tuning of
   part 2 as an option next to no weighting.
8. **The winner is not picked more often.** The winner is picked first in 29% to 33% of the events
   by the base, the kept set and the championship baseline alike; one event is 1.7 percentage
   points.

**What goes into part 2 (tuning):** the label `classified`; the feature sets `base` (3 columns),
`kept` (13) and `all` (26); the half-life none or 2 seasons. These are historical backtest scores
on the validation events, not a promise for 2027.

## Limitations

- **Team form groups by `manufacturer`.** A privateer car of a make is pooled with the works team
  (about 70 of the 1,188 cars), so the team features of a privateer say as much about the works cars
  as about the privateer. Teams are not linked by name either.
- **Pace uses normal stages only, from final data.** The stage times are final data, not live
  snapshots. The single 2018 normal stage that still says `Running` is not used for pace.
- **Small data.** About 1,100 training rows and 58 scored events: a gain of a group is small against
  its standard error, and the keep rule is lenient on purpose. The log says which groups carry signal
  on these events; it does not prove that they will on the 2027 events.
- **Era changes.** Car and team features may not transfer to WRC27 (2027). The team features reset
  at an era; the driver features do not.
- **Event history is sparse.** One edition per year, with the key `rally_key` only for rallies that
  can be matched across seasons.
- **Missing inputs.** The entry list order is missing for 2018, the shakedown for two events and the
  first-leg start list for some events; the models see missing values and flags and nothing else.
- **Final points label.** `points` is the project's own points table, not the official standings, see
  [evaluation.md](evaluation.md#car-set-and-target); the points features are only as good as that
  table.
- **Validation only.** The log never sees the holdout, so it cannot overfit it; it also means the
  holdout score of the chosen model is reported once, after the choice, in `model.md`.
- **The real-data leakage check is a one-time check.** It is not part of the test suite, because
  tests never read `data/`.
