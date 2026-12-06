# Evaluation

This document defines how a prediction is judged, before any model exists: what is predicted and
when, which data may be used, how the target and the metrics are defined, how the state of a rally
after stage k is rebuilt (the stage cut-off replay), what the baselines are, how the walk-forward
backtest runs, and how the baselines score. Everything in it is implemented in
`src/wrc_predictor/evaluation/` and `src/wrc_predictor/models/baselines.py`; the numbers are from
the 2018–2026 data as of 3 December 2026.

At a glance:

- Two modes: **A** before the first stage, **B** after every stage that has RC1 times.
- The target is the classified final order of the RC1 cars that started.
- The headline metric is the **position score**: 100 is a perfect order, 0 is as good as a random
  order.
- Every event is predicted with only earlier events as history (walk-forward); 2019–2023 is
  validation, 2024–2026 is the holdout, only for reporting.
- Baselines: championship, previous edition, shakedown and entry list (mode A); the current order
  (mode B). Run them with `uv run wrc backtest`.
- The predictions that the automation really makes are scored against the result with
  `uv run wrc evaluate`, see [Live predictions and their scores](#live-predictions-and-their-scores).

## Prediction moments and data contract

| Mode | Prediction moment | May use |
|---|---|---|
| A | After the entry list and the start list are published (the shakedown when available), before the first stage. | Earlier events, and of this event: the entry list, the start list of the first leg, the shakedown. |
| B at cut-off k | After stage k. | Earlier events, and of this event: stages 1..k only, and the start lists published by then. |

k is the position of the stage in driving order (`stage_index`). Mode B predicts after every stage
that has at least one RC1 time; see [Stage cut-off replay](#stage-cut-off-replay).

**Labels.** These describe the end of the event and are never an input for a prediction of the
same event:

- `entries.final_status` and the whole `results` table;
- the membership of `stage_results` (it drops cars that retire for good and keeps cars that will
  rejoin);
- `stages.status` of stages that have not been driven yet, so for mode A the planned distance of
  the rally still includes stages that were cancelled later (the status of a stage up to k is known
  at cut-off k, and the replay uses it for interrupted stages);
- everything in the stage data after cut-off k.

Who is running, retired or rejoined at cut-off k is derived from the stage times up to k. The
rules for features that come later (`shift(1)` before rolling or expanding statistics per driver;
team features aggregated per (team, event) before shifting) are in
[CLAUDE.md](../CLAUDE.md#domain-rules-that-are-easy-to-get-wrong) and apply from phase 7; they are
worked out in [features.md](features.md#golden-rule).

**Four levels of leakage protection**, each guarded by tests:

| Level | Protection | Guarded by |
|---|---|---|
| Replay | `Replay.state_after(k)` reads only stages up to k. The tests change, add and delete every row after stage k and check that the state at k stays the same. | `tests/test_replay.py` |
| Frames and predictors | The frames are sorted by `entry_id`, never by a label. A predictor must give the same ranks when the label columns are absent, must not modify its input and ignores train rows that do not start strictly before the event. | `tests/test_frames.py`, `tests/test_baselines.py` |
| Backtest | A fresh predictor per event is fitted on earlier events only, and `predict` gets the frame without its label columns. Every predictor of a mode is scored on the same events and cut-offs. | `tests/test_backtest.py` |
| Features | A feature of event E reads E's own pre-event columns and the labels and outcomes of events with a strictly earlier `start_date`. The tests scramble or remove the labels of E, drop the later events and add same-day events, and check that deliberately leaky builders fail. See [features.md](features.md#leakage-tests). | `tests/test_features.py`, `tests/test_feature_inputs.py` |

## Car set and target

**Car set.** The RC1 entries (`entries.is_rc1`) that started the first stage with times: they have a
stage-time row there that is not `DNS`. This leaves out non-starters and cars that were DNS from the
start. "Started", not "has a time": a car that went out on that stage and rejoined later only gets
its (penalty) time there once it rejoins, while a car that went out for good has none; both
started. The 2018–2026 data has no RC1 car that started later than the first stage with times, so
the set is the same for mode A and for every cut-off. Live mode A cannot know who starts: it
predicts the RC1 cars on the start list of the first stage's leg, which are exactly the starters in
103 of the 104 events that have that start list (2023 Chile is the exception: one listed car did
not start SS1). The RC1 entry list would match in only 92 of 111 events (non-starters), and 7
events lack the first leg's start list, where all RC1 entries are used. That difference is not
measured by the backtest, see [Live predictions and their scores](#live-predictions-and-their-scores).

**Target** (`evaluation/target.py`, `final_order`). One row per car of the car set, sorted by
`entry_id`:

| Column | Meaning |
|---|---|
| `classified` | The car is in the final `results`. |
| `classified_rank` | 1..k by final position among the classified RC1 cars (the API positions are over all classes, so they are renumbered); missing for other cars. |
| `final_rank` | 1..n over all cars of the set. The classified cars first, in order of `classified_rank`; then the other cars. |
| `points` | Championship points, see below. |

**Tie-break for the non-classified cars.** In order: the latest stage on which the car was running
(`last_running_index`, later is better), then the total time after that stage (smaller is better,
a missing total last), then `driver_id`. So a car that retired late ranks above a car that retired
early, and `final_rank` is always a permutation of 1..n. A classified RC1 car that is not in the
car set raises an error.

**Points label.** For the RC1-only final order, 25-18-15-12-10-8-6-4-2-1 for `classified_rank`
1..10, plus 5-4-3-2-1 for the five fastest classified RC1 cars on the Power Stage (only normal
`Default` times; ties by time, then `driver_id`). An event with more than one Power Stage raises an
error; an event without one gives no bonus. The same table is used for every season. It serves the
championship baseline and later features and only has to rank drivers sensibly: it is **not the
official standings**, which use each season's own system (it changed in 2024 and again in 2025)
and the overall classification of all classes. If a season's real system matters, the project
owner will report it.

## Metrics

`evaluation/metrics.py`, `score_event(labels, predicted)`, per event (mode A) or per event and
cut-off (mode B). `predicted` is a permutation of 1..n with the same index as `labels`; invalid
input raises an error.

| Metric | Definition |
|---|---|
| `n_cars` | Number of cars n in the car set. |
| `n_classified` | Number of classified cars k. |
| `mae` | Mean absolute difference between predicted rank and `final_rank`, over all n cars (non-classified cars are ranked last by stage reached, see [Target](#car-set-and-target)). |
| `spearman` | Spearman rank correlation of predicted rank and `final_rank`, over all cars; empty when it is undefined. |
| `winner_hit` | 1 if the car predicted first has `final_rank` 1, else 0. |
| `podium_overlap` | The number of cars that are in the top 3 of both the prediction and `final_rank` (top n if n < 3). |
| `position_score` | See below. |

**Position score.** As in F1-Predictor: `100 × (1 − MAE / MAE_random)` with
`MAE_random = (k² − 1) / (3k)`, the expected MAE of a uniformly random order of k cars. It counts
only the classified cars: their predicted ranks are renumbered 1..k and compared with
`classified_rank`; k is the number of classified cars. It is empty when k < 2. 100 is a perfect
order, 0 is as good as random, and it can be negative.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| `MAE_random` | 0.500 | 0.889 | 1.250 | 1.600 | 1.944 | 2.286 | 2.625 |

| k | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|
| `MAE_random` | 2.963 | 3.300 | 3.636 | 3.972 | 4.308 | 4.643 |

**Worked example** (also a test, `test_worked_example` in `tests/test_metrics.py`). Five cars with
`final_rank` 1..5; cars 4 and 5 are not classified, so k = 3. The prediction is `[2, 1, 3, 5, 4]`.

- `mae`: absolute errors 1, 1, 0, 1, 1, so 4 / 5 = 0.8.
- `spearman`: sum of squared differences = 4, so 1 − 6 × 4 / (5 × 24) = 0.8.
- `winner_hit`: the car predicted first has `final_rank` 2, so 0.
- `podium_overlap`: the cars with predicted rank ≤ 3 and `final_rank` ≤ 3 are the first three, so 3.
- `position_score`: the classified cars are predicted `[2, 1, 3]`, already 1..3, so the MAE is
  2 / 3. `MAE_random(3) = 8 / 9`. Score = 100 × (1 − (2/3) / (8/9)) = 100 × (1 − 0.75) = 25.0.

**A retired predicted winner.** The position score only counts classified cars, so a car that
retires and was predicted to win costs it nothing: the classified cars are renumbered and the
retired one is left out. The other metrics rank it last, so for `mae` and `winner_hit` it does cost
something. The two views answer different questions: how well the finishers were ordered, and how
well the whole field was.

## Stage cut-off replay

`evaluation/replay.py`. The state of the RC1 field after stage k, rebuilt from the stage data of
stages 1..k only. `Replay(tables)` prepares an event (`entries`, `stages`, `stage_times`,
`stage_results`); `Replay.state_after(k)` returns the state.

**Driving order.** Stages are ordered by `(leg_order, number)`, and `stage_index` is 1..N in that
order. The stage `number` alone is not chronological (2020 Rally Sweden) and stage ids are not
ordered at all.

**Cut-offs.** The stages with at least one RC1 time. A cancelled stage has no times, adds nothing to
the state and is not a cut-off. In 2018–2026 there are 2,039 cut-offs. A stage index without times
can still be passed to `state_after` as long as an earlier stage has times.

**Kind of a stage time.** Per car and stage with times, the replay decides whether the car:

| Kind | Meaning |
|---|---|
| `driven` | A normal time with source `Default`. |
| `substituted` | A `Notional` or `Assessed` time for a car that is still running. |
| `missed` | No time at all (no row, a DNS or DNF row), or a penalty time for a stage the car did not drive. |

**The penalty-time rule.** A car that drops out and rejoins under the Rally2 rules gets a time for
every stage it missed: the fastest RC1 time plus 7 minutes (2018–2019) or plus 10 minutes. These
times are entered once the car rejoins, so in the final data they reveal the future: at the cut-off
the car was out. A time is a penalty time, and the stage counts as missed, when:

- its source is `Rally2` (always a penalty); or
- its source is not `Default` and it is at least 5 minutes (300,000 ms) slower than the fastest RC1
  time on the stage; or
- on an interrupted stage, its source is not `Default` and it is exactly 7 or exactly 10 minutes
  slower than the fastest RC1 time. Officials also give large estimated times to cars that keep
  running on an interrupted stage, so only the exact formula counts there.

On the 2018–2026 data the rule flags 1,088 of the 1,371 non-Default RC1 times as penalty times,
all of them of cars that were out at some point (final status `Rejoined`, `Retired` or
`Excluded`). None of the 213 non-Default times of cars that were never out (final status `Entry`)
is flagged. The other 70 non-Default times of cars that were out at some point stay substitutes:
almost all are close to the stage pace, and two are large estimated times on interrupted stages
that do not match the formula. The constants are `PENALTY_MIN_GAP_MS` and
`PENALTY_FORMULA_GAPS_MS`. A row is classified from the rows of its own stage only.

**State** (`state_after(k)`, one row per car of the car set, sorted by `current_position`, columns
`STATE_COLUMNS` plus `entry_id` and `driver_id`):

| Column | Meaning |
|---|---|
| `running` | The car drove, or got a substitute time on, the last stage with times up to k. |
| `rejoined` | Running, but it missed an earlier stage. |
| `stages_missed` | The number of stages up to k (with times) the car missed. |
| `last_running_index` | The last stage index up to k on which the car was running; missing if never. |
| `total_ms` | Total time at that stage, see below. |
| `penalty_ms` | Cumulative penalty from the classification after that stage. |
| `current_position` | 1..n, see below. |
| `gap_to_leader_ms`, `gap_to_ahead_ms` | For running cars only; missing for cars that are out. |

**Total time.** The sum of the car's stage times up to its last running stage (the penalty times of
stages missed before it rejoined are in that sum; penalty times after the last running stage are
the future and are not counted), rounded down to 100 ms like the API (only Power Stage times have
millisecond precision), plus the cumulative `penalty_ms` of the classification after that stage.
This reproduces the official `total_ms` of all 19,702 running-car rows that have one, at all 2,039
cut-offs (the 20 other running-car rows are one excluded car, see the limitations).

**Order.** The running cars first, by total time; equal totals by the official position after the
stage, then `driver_id`. This is the official order of the running cars at every cut-off. Then the
cars that are out: latest `last_running_index` first, then total time, then `driver_id`.

**What the replay deliberately does not use:** `entries.final_status`, `results`, and the
membership of `stage_results` (it drops cars that will retire for good and keeps cars that will
rejoin). `stage_results` is read only for the cumulative penalty and for the official order of cars
with equal totals; its penalty at stage k is carried forward over stages without a line.

**Prepared once, still leak-free.** `Replay` prepares the event once, for speed. Everything it
prepares is per stage (the kind of a stage time depends on that stage's rows only) or per car and
stage, and `state_after(k)` reads the columns up to k only. The replay tests check that changing,
adding or deleting rows after stage k leaves the state at k unchanged.

**Known limitations.**

- The data is final data, not a series of live snapshots. An estimated time on a stage up to k may
  have been entered hours after that stage, so the replay can be slightly more informed than a live
  prediction. Phase 5 measures live behaviour.
- Penalties that are applied after the final stage appear only in `results` (7 events, listed in
  [data_pipeline.md](./data_pipeline.md#data-quirks-and-how-each-is-handled)). The replay does not
  see them, so its order at the last cut-off can differ from the official result.
- An excluded car can be missing from `stage_results` altogether (2023 Safari Rally Kenya, entry
  39841, Neuville): its penalty is then taken as 0 and it has no official position for ties. Its
  totals are still the sum of its stage times.
- The penalty-time rule can flip a car once: in 2020 Monte-Carlo entry 20691 missed SS13, got a
  near-pace assessed time on the interrupted SS14 (a substitute, so it counts as running and
  rejoined after SS14) and missed the next stages again. Making the rule stricter would break
  genuine rejoins on interrupted stages, so it stays.

## Frames

`evaluation/frames.py`. One row per car of one event, the input of every baseline and model,
sorted by `entry_id` and never by a label. Training data is the concatenation of the frames of
earlier events. A **mode A frame** (`event_frame`) has the columns below up to the labels; a
**cut-off frame** (`cutoff_frame`) adds the cut-off and state columns.

| Column | Dtype | Meaning |
|---|---|---|
| `season`, `round`, `event_id` | int64 | The event. |
| `start_date` | datetime64[ms] | First day of the event; the order of events in the backtest. |
| `rally_key` | str | The same rally across seasons, see [previous edition](#baselines); can be missing. |
| `entry_id`, `driver_id` | int64 | The car and the driver. `driver_id` is not stable across seasons: the API renumbered every person for 2026. Use it only within one event. |
| `driver_key` | str | The driver across events: first and last name without accents, casefolded, whitespace collapsed (`driver_key`, "Ott TÄNAK" gives `ott tanak`), from `entries`. Empty names raise an error. Not a label. |
| `car_number` | str | Car number. |
| `entry_list_order` | Int64 | Position in the published entry list; 0 in the API (all of 2018) is turned into missing. |
| `best_shakedown_ms` | Int64 | Fastest of all shakedown runs of the car; missing without one. |
| `classified`, `classified_rank`, `final_rank`, `points` | bool, Int64, int64, int64 | **Labels**, see [Target](#car-set-and-target). Predictors never get them (`LABEL_COLUMNS`). |
| `stage_index` | int64 | Cut-off frame: the stage index k (driving order). |
| `stage_number` | int64 | Cut-off frame: the `number` of that stage. |
| `stages_completed` | int64 | Cut-off frame: the number of stages with times up to k. |
| `distance_share` | float64 | Cut-off frame: the distance of those stages divided by the planned distance of all stages of the itinerary, including stages that were cancelled later (known only afterwards, so this can be below 1 at the last cut-off). |
| `running`, `rejoined`, `stages_missed`, `last_running_index`, `total_ms`, `penalty_ms`, `current_position`, `gap_to_leader_ms`, `gap_to_ahead_ms` | | Cut-off frame: the replayed state at k, see [Stage cut-off replay](#stage-cut-off-replay). |

The mode A frame and the replay must have the same car set, otherwise building the cut-off frame
raises an error.

## Baselines

`models/baselines.py`. A baseline is any `Predictor`:

- `fit(train)` returns `self`. `train` is the concatenation of the frames of earlier events, with
  the label columns (mode A frames for mode A predictors, cut-off frames for mode B predictors). It
  may be empty or have no columns at all (the first event): then every driver has 0 points and
  there is no previous edition.
- `predict(event)` takes the frame of one event, normally without the label columns, and returns
  an int64 series named `predicted_rank`, a permutation of 1..n with exactly `event.index`
  (1 = predicted winner).
- The result is the same without the label columns, neither method modifies its input, and only
  train rows with a `start_date` strictly before the event's are used, so leakage is impossible
  even if a caller passes the event itself or a later event.

**Shared fallback chain.** Every mode A baseline ranks by its own primary key and breaks ties with
the same chain, so the order is always complete and deterministic:

1. `season_points`, descending: the points of the driver at earlier events of this season;
2. `previous_season_points`, descending: the sum over last season (round 1 has no points yet);
3. `entry_list_order`, ascending: the organiser's seeding, published before the event;
4. `driver_id`, ascending, so equal cars never depend on the row order (within one event only).

Missing values rank last for every key. The points are the [points label](#car-set-and-target) of
earlier events; drivers without train rows have 0. Drivers are matched across events (season
points, the previous edition) by `driver_key`, never by `driver_id`, which the API renumbered for
2026; an event frame with two cars of the same `driver_key` raises an error.

| Baseline (mode) | Ranks by |
|---|---|
| `championship` (A) | The fallback chain only: the championship standing before the event. |
| `previous_edition` (A) | The final order (`final_rank`) at the most recent earlier event with the same `rally_key`, then the chain. Drivers who were not there, and events without a key or without an earlier edition, are ranked by the chain. |
| `shakedown` (A) | The fastest shakedown run (best of all runs of the car; up to 7 runs per car), cars without one last, then the chain. |
| `entry_list` (A) | The organiser's seeding in `entry_list_order` (it looks like the championship order; missing in 2018), cars without a position last, then the chain. |
| `current_order` (B) | `current_position` of the cut-off frame, the replayed order after stage k; ties by `driver_id`. Expected to be very strong late in a rally. |

**`rally_key`** (`data/calendar.py`) identifies the same rally across seasons. Slugs and event names
change between editions (sponsors, slug schemes), so they cannot be used. The key is the upper-cased
country code (`country_iso3`), except where a country hosted two different rallies in 2018–2026;
`RALLY_KEY_OVERRIDES` (per event id, wins over the country) gives those their own key:

| Key | Events | Not |
|---|---|---|
| `FIN-arctic` | 2021 Arctic Rally Finland (170) | Rally Finland |
| `ITA-monza` | 2020 and 2021 ACI Rally Monza (148, 189) | Rally Italia Sardegna |
| `ESP-canarias` | 2025 and 2026 Rally Islas Canarias (538, 639) | Rally Catalunya |

A new rally in a country that already has one needs an entry there. A missing or blank country
gives no key.

## Walk-forward backtest

`evaluation/backtest.py`.

- Events are taken in date order (`start_date`, then `event_id`), over the 111 events with data.
- **Expanding window.** Before each evaluated event, a fresh predictor per model is fitted on the
  frames of all events that started earlier. Mode B is fitted once per event on the earlier
  cut-off frames and then predicts every cut-off of that event.
- Seasons before `backtest.first_season` (2019) are history only: 2018 is training history and is
  never scored.
- **Periods.** Validation is up to 2023 and the holdout is 2024 and later (`VALIDATION_LAST_SEASON`
  and `HOLDOUT_FIRST_SEASON`, constants and not settings, as the project rule requires).
  Hyperparameters and model choice use the validation events only; the holdout is for reporting.
- **Fair comparison.** Every predictor of a mode is scored on exactly the same events and
  cut-offs. The prediction is made from the frame without its label columns and then scored against
  them.
- Mode A: 98 scored events (58 validation, 40 holdout). Mode B: 1,789 cut-off predictions on the
  same 98 events.

**Command.**

```powershell
uv run wrc backtest                    # same as --suite baselines
uv run wrc backtest --suite baselines
uv run wrc backtest --suite features   # mode A feature experiment log, validation events only
uv run wrc backtest --suite models     # the tuned models on all events, holdout included
```

The baselines suite needs the committed tables in `data/tables/`, takes about 40 seconds, writes the
two files below to `output/backtests/` and prints the summary per period (without the `all`
period). The settings are `backtest.first_season` (default 2019, not earlier than 2018) and
`paths.output_dir` (default `output`) in `config/config.yaml`.

**The `features` suite** (phase 7) scores Ridge experiments on the feature groups of
[features.md](features.md), next to the baselines, in mode A only and **on the validation events
only** (58 events, 2019-2023): the holdout stays unseen, because the choice of the features is a
model choice. It writes `backtest_features.csv` (the experiment log, one row per experiment with
the paired gains) and `backtest_features_events.csv` (every result row, with the columns of
`backtest_baselines.csv`) to `output/backtests/`. The protocol and the columns are in
[features.md](features.md#experiment-protocol); the paired per-event comparison it uses is
`evaluation/compare.py`.

**The `models` suite** (phase 7, part 2) scores the four mode A baselines and the tuned model of each
family (the `model` section of `config/config.yaml`, chosen by `wrc tune` on the validation events,
see [model.md](model.md)) on **all scored events, the holdout included**: 98 events, 58 validation
and 40 holdout. It is run once, only after the tuning run and the chosen configuration are
committed (the pre-registration, [model.md](model.md#tuning-and-evaluation-protocol)), and its
holdout scores are only reported, never used to choose. It writes `backtest_models.csv` (the
columns of `backtest_baselines.csv`, mode A only), `backtest_models_summary.csv` (the summary rows
of mode A for the periods `validation`, `holdout` and `all`, plus the paired difference to the
`championship` baseline per period) and `model_interpretation.csv` (feature importances) to
`output/backtests/`. The baselines and the models come from one backtest, so they are scored on
exactly the same events; the mode A baseline rows equal those of `backtest_baselines.csv`.

**`backtest_baselines.csv`**: one row per model and event (mode A) or per model, event and cut-off
(mode B).

| Column | Meaning |
|---|---|
| `mode` | `A` or `B`. |
| `model` | The baseline name. |
| `period` | `validation` or `holdout`. |
| `season`, `round`, `event_id`, `event` | The event. |
| `stage_index`, `stage_number`, `stages_completed`, `distance_share` | The cut-off, see [Frames](#frames); in mode A `0`, empty, `0` and `0.0`. |
| `n_cars`, `n_classified`, `mae`, `spearman`, `winner_hit`, `podium_overlap`, `position_score` | The [metrics](#metrics). |

**`backtest_baselines_summary.csv`**: the mean scores per mode, model, period (`validation`,
`holdout`, `all`) and group.

| Column | Meaning |
|---|---|
| `mode`, `model`, `period` | As above. |
| `group` | Mode A: `all`. Mode B: `all`, the distance groups `0-25%`, `25-50%`, `50-75%`, `75-100%` (the share of the planned distance driven at the cut-off, upper bound included) and `final stage`. |
| `events` | The number of distinct events in the group. |
| `predictions` | The number of rows in the group. |
| `mae`, `spearman`, `winner_hit`, `podium_overlap`, `position_score` | The mean over the rows; `position_score` skips rows without a score. |

The cut-off after the last stage with times is its own group, `final stage`, because the current
order is then almost the result; it is not counted in the distance group it would otherwise be in.
Every cut-off counts once, so long rallies weigh more in mode B.

**Determinism.** The rows are sorted (`mode`, `model`, `season`, `round`, `stage_index`), values are
rounded to 6 decimals and the files are written atomically with `\n` line endings. A rerun on the
same data and code gives byte-identical files. That matters because `output/` is committed: a
change in a score then shows up as a diff.

## Baseline scores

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
[features.md](features.md#experiment-protocol) already follows this, and so do the tuning and the
comparison of the mode A models in [model.md](model.md)).

## Live predictions and their scores

The backtest scores every rally afterwards, on the stored tables. Since phase 4 the automation also
makes real predictions during a rally (`wrc predict --next`, see [automation.md](automation.md)),
saves them in `output/predictions/` and scores them with `wrc evaluate` once the event is stored.
The JSON of both is in [usage.md](usage.md#prediction-files-outputpredictionsseason-round-stagesjson).

**Live mode A: the car set.** The cars are the RC1 entries that are on the start list of the leg of
the first stage in driving order. Without stages, or without start-list rows for that leg (7 events
in 2018-2026), it is every RC1 entry. A start list without any RC1 entry is logged and treated as
missing. The prediction can still contain a car that does not start (2023 Chile: one); entries
that are not on the start list (non-starters) are left out. It is recomputed until the first
stage's planned start and then frozen, see [automation.md](automation.md#mode-a-before-the-first-stage).

**Live mode B: the cut-off.** The cut-off is the last stage in driving order whose status is
`Completed` or `Interrupted` and that has at least one RC1 time. A stage that is still running is
never the cut-off, so cars that have not driven it yet are not taken for retired; earlier stages
count whatever their status. Before the replay, the stage-time and stage-result rows of every stage
after the cut-off are dropped, so a half-driven later stage cannot change the state. The car set is
that of the replay (the RC1 cars that started the first stage with times), and the frame is the
same cut-off frame as in the backtest, so `stages_completed`, `distance_share` and the state
columns mean the same. The final-state fields (`entries.final_status`, `results`, the membership
of `stage_results`) are never read. Only the newest cut-off is predicted per run ([automation.md](automation.md#mode-b-after-a-completed-stage)).

**How `wrc evaluate` scores a saved prediction.** An event is scored as soon as it is stored in
`data/tables/` (`has_data` in the calendar, set by `wrc fetch` once the event is final). The labels
are `final_order` of the stored event ([Target](#car-set-and-target)). Only the cars that are in
both the prediction and the car set count ("only cars in both count", as in F1-Predictor). Within
them the predicted positions, `final_rank` and `classified_rank` are renumbered 1..n (1..k for the
classified cars), each in its own order, and then `score_event` computes the same
[metrics](#metrics), including the position score. Predicted cars that did not start
(`not_in_result`) and starters the prediction did not know (`not_in_prediction`) are reported in
the history but do not count. A prediction without any common car is left out with a warning.
Per event the history keeps the scores of every prediction, the mean over its mode B predictions
and the summary over all events ([usage.md](usage.md#prediction-history-outputprediction_historyjson)).

**How this differs from the backtest.**

| | Backtest | Live predictions |
|---|---|---|
| Data at prediction time | Final data of the event, cut at stage k (the replay). | What the API showed at that hour (not yet measured, see [data_pipeline.md](data_pipeline.md#live-behaviour)): estimated times may still be missing, a stage may be `Completed` late. |
| Car set | The cars that started the first stage with times, for mode A and mode B. | Mode A: the RC1 cars of the first leg's start list; mode B: the replay's cars. The sets can differ. |
| Cut-offs | Every stage with RC1 times, 1,789 cut-off predictions. | The cut-offs the automation caught: dropped or delayed runs leave gaps. |
| Events | All 98 scored events from 2019. | Only events that have a saved prediction and are stored. |
| Mode A moment | The frame at the first stage. | The last recomputation before the first stage's planned start. |
| Result | `output/backtests/*.csv` | `output/prediction_history.json` and the README score block. |

So a live score is not directly comparable to a backtest score: they have different events, car
sets and data quality. Compare models and baselines only within one of them, on identical events
and cut-offs, as in [Walk-forward backtest](#walk-forward-backtest). The first live scores come
from Rallye Monte-Carlo 2027.
