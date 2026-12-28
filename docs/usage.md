# Usage: configuration, CLI and output

Everything runs through one command line interface (`uv run wrc ...`), configured by
`config/config.yaml`. This page is the owner of the configuration fields, the commands and their
options, the output files with the JSON contracts of the prediction files and the prediction history,
the two automatic README blocks and the stability rules for the JSON. Read it when you run or script
a command, change the configuration, or consume the JSON. The method behind a command is in the doc
that the command links to.

## Quick start

From an empty machine (with Git and [uv](https://docs.astral.sh/uv/)):

```powershell
git clone https://github.com/wiebemermans/WRC-Predictor.git; cd WRC-Predictor
uv sync --locked
uv run wrc backtest
uv run wrc predict --next
```

The 2018-2026 history is committed as compact tables in `data/tables/`, so no fetching is needed to
start; `uv run wrc fetch` is only for newer data (the first time for a new season, or a refetch;
see [data_pipeline.md](data_pipeline.md#commands)). `wrc backtest` scores the baselines on the
history (about 40 seconds, [evaluation.md](evaluation.md#walk-forward-backtest)). `wrc predict
--next` predicts the next rally if its window is open and does nothing otherwise (exit code 0); it
is also what the scheduled workflow runs every hour ([automation.md](automation.md)). Outside a
rally weekend it only reads the calendar and says "Nothing to do". It needs the calendar of the
current year in `data/tables/`: in a new year run `wrc fetch` first, as the workflow does.

## Configuration: `config/config.yaml`

Use another file with `uv run wrc --config path/to/config.yaml <command>`. Every section and field
is optional, an empty file is an error, and unknown keys and invalid values are rejected with a
message that names the key. Only the CLI reads the file; library functions receive explicit
arguments.

| Field | Default | Allowed values | Meaning |
|---|---|---|---|
| `seasons.first` | `2018` | integer, 2018 or later | First season fetched by `wrc fetch`. |
| `seasons.last` | `null` | `null` or an integer at least `first` | Last season fetched; `null` is the current calendar year. |
| `api.base_url` | the WRC API host | a URL starting with `https://` | Base URL of the API. |
| `api.min_interval_seconds` | `0.5` | number, at least 0.5 | Pause between API request starts (a rule for using the API). |
| `paths.raw_dir` | `data/raw` | path | Raw JSON cache (not in Git), relative to the repository root. |
| `paths.tables_dir` | `data/tables` | path | Compact parquet tables (in Git). |
| `paths.output_dir` | `output` | path | Predictions, prediction history and backtest results (in Git). |
| `backtest.first_season` | `2019` | integer, 2018 or later | First season that is scored; earlier seasons are training history only. |
| `predict.mode_a_model` | `championship` | `championship`, `previous_edition`, `shakedown`, `entry_list`, `model` | The baseline that predicts before the first stage, or `model`: the final model of the `model` section. |
| `predict.mode_b_model` | `current_order` | `current_order` | The baseline that predicts after each completed stage. |
| `model.tuned` | empty | a mapping from a family (`ridge`, `xgb_regressor`, `xgb_ranker`) to its settings | The tuned model of each family, see [below](#the-model-section). |
| `model.final` | `null` | `null` or a key of `model.tuned` | The family of the final model. |

How `wrc fetch` uses `seasons`, `api` and `paths` is in
[data_pipeline.md](data_pipeline.md#commands), `backtest` in
[evaluation.md](evaluation.md#walk-forward-backtest). The `predict` section chooses the model that
`wrc predict --next` uses. `mode_b_model` must be a key of the mode B baselines
(`MODE_B_BASELINES` in `models/baselines.py`); `mode_a_model` a key of the mode A baselines
(`MODE_A_BASELINES`) or `model`: then mode A runs the final model, the spec of `model.final` (see
[The `model` section](#the-model-section)), and a configuration with `mode_a_model: model` and an
empty `model.final` is invalid. The error message lists the allowed names. The defaults are the
best baselines of the backtest: `championship` has the best position score of the mode A baselines
in validation and holdout, and `current_order` is the only mode B baseline
([evaluation.md](evaluation.md#baseline-scores)). The model name is in every prediction file
(`model.name`, with `model.kind` `baseline` or `model`), so history stays traceable. Mode A
switches to `model` after Rallye Monte-Carlo 2027 ([model.md](model.md#part-3-the-checklist));
until then the file says `championship`. Phase 8 does the same for mode B.

```yaml
predict:
  # mode A, before the first stage: a baseline, or `model` for model.final below (the live switch,
  # after Rallye Monte-Carlo 2027; docs/model.md, "Part 3: the checklist")
  mode_a_model: championship
  mode_b_model: current_order # baseline for the prediction after each completed stage (mode B)
```

### The `model` section

The section records the models of phase 7 (mode A), as `wrc tune` selected them on the validation
events: one entry per family under `tuned`, and the family of the final model in `final`. Both are
empty by default, so a configuration without the section stays valid; `wrc backtest --suite models`
needs it and stops with an error if it is empty. `wrc predict --next` reads it only with
`predict.mode_a_model: model`: then mode A runs `model.final` (the live switch, part 3, see
[model.md](model.md#the-live-switch)).

| Field | Default | Allowed values | Meaning |
|---|---|---|---|
| `model.tuned.<family>.feature_set` | required | `base`, `kept`, `all` | The feature groups, see [model.md](model.md#the-model-specs-and-names). |
| `model.tuned.<family>.label` | required | `classified`, `all_cars` | The training label. |
| `model.tuned.<family>.params` | required | Ridge: `alpha` (a number above 0). XGBoost: `max_depth` and `n_estimators` (integers of at least 1), required, plus any other valid XGBoost parameter except `objective`, `subsample`, `sampling_method`, `early_stopping_rounds`, `booster` and `device` | The model parameters. |
| `model.tuned.<family>.half_life` | required | `null` or a number above 0 | The recency half-life in seasons; `null` is equal weights (written out, never left out). |
| `model.final` | `null` | `null` or one of the families under `tuned` | The family of the final model. |

All four fields of an entry are required, so a hand-edited entry that forgets one fails at load time
instead of silently running another configuration. Every entry is validated by building its
`ModelSpec`, and the error names the family. The block is
not written by hand: `wrc tune` prints it, see [below](#wrc-tune). An example (invented values):

```yaml
model:
  final: ridge
  tuned:
    ridge: {feature_set: kept, label: classified, params: {alpha: 10.0}, half_life: 2.0}
    xgb_regressor: {feature_set: kept, label: classified, params: {max_depth: 2, n_estimators: 100}, half_life: null}
    xgb_ranker: {feature_set: all, label: classified, params: {max_depth: 2, n_estimators: 100}, half_life: null}
```

The configuration must follow from the recorded tuning run:
`tests/test_model_choice.py` applies the selection rules of [model.md](model.md#selection-rules) to
the committed `output/backtests/model_tuning.csv` and compares the result with this section.

## Commands

General options go before the command: `--config`/`-c` (configuration file) and `--verbose`/`-v`
(debug logging). Logging (status messages, warnings, errors) goes to stderr; the result of a command
goes to stdout. Every command ends with exit code 0 on success and 1 on an error (invalid
configuration, missing data, API failure, invalid file); invalid or missing options give exit code
2.

| Command | What it does | Reads | Writes |
|---|---|---|---|
| `wrc version` | Shows the installed version. | | |
| `wrc fetch [--start Y] [--end Y] [--force] [--event ID]` | Fetches seasons or one event from the API. See [data_pipeline.md](data_pipeline.md#commands). | the API, `data/raw/` | `data/raw/`, `data/tables/` |
| `wrc backtest [--suite baselines\|features\|models\|mode-b-features] [--workers N]` | Walk-forward backtest of the baselines (default), the mode A feature experiment log, the tuned models on all events, or the mode B feature experiment log. See [below](#wrc-backtest). | `data/tables/`, the `model` section (suites `models` and `mode-b-features`) | `output/backtests/` |
| `wrc tune [--mode A\|B] [--workers N]` | Tunes the mode A models (default) on the validation events and prints the `model:` block for the configuration, or tunes the mode B models. See [below](#wrc-tune). | `data/tables/`, the `model` section (mode B) | `output/backtests/model_tuning.csv`, or `mode_b_tuning.csv` and `mode_b_quarters.csv` |
| `wrc explore` | Explores the stored data (phase 6). See [below](#wrc-explore). | `data/tables/` | `output/exploration/` |
| `wrc predict --next` | Predicts the next rally as far as the live data allows. | `data/tables/`, the API (only in the prediction window), `output/predictions/` | `data/raw/`, `output/predictions/` |
| `wrc evaluate` | Scores the saved predictions of stored events. | `output/predictions/`, `data/tables/` | `output/prediction_history.json` |
| `wrc readme` | Updates the two automatic blocks in `README.md`. | `output/predictions/`, `output/prediction_history.json` | `README.md` |

### `wrc backtest`

```powershell
uv run wrc backtest                    # same as --suite baselines
uv run wrc backtest --suite features
uv run wrc backtest --suite models     # only after the model section is committed
uv run wrc backtest --suite mode-b-features
```

`--suite baselines` (the default) scores the baselines in mode A and mode B over all scored events
and writes `backtest_baselines.csv` and `backtest_baselines_summary.csv`, see
[evaluation.md](evaluation.md#walk-forward-backtest). `--suite features` runs the mode A feature
experiment log on the validation events only (2019-2023) and writes `backtest_features.csv` and
`backtest_features_events.csv`; protocol and columns in
[features.md](features.md#experiment-protocol). `--suite models` scores the baselines and the tuned
model of each family (`model.tuned`) on all scored events, **the holdout included**, so run it only
after `wrc tune` and the committed `model` section: the holdout is scored once and only reported
([model.md](model.md#tuning-and-evaluation-protocol)). It writes `backtest_models.csv`,
`backtest_models_summary.csv` and `model_interpretation.csv`, prints per model and period the
`position_score`, the paired gain over the championship baseline with its standard error, the `mae`
and the `winner_hit`, and stops with exit code 1 if the `model` section is empty.
`--suite mode-b-features` runs the mode B feature experiment log on the validation events and writes
`mode_b_features.csv` ([mode_b.md](mode_b.md#protocol)); it needs the `model` section too, because the
order of the mode A model is one of the features. All suites read
`backtest.first_season` and the paths from the configuration; the output is deterministic (a rerun
on the same tables gives identical bytes). Exit code 1 if `data/tables/` has no stored events or the
backtest cannot run.

`--workers N` (default 1, at least 1) spreads the predictors over N processes: each (mode, model) is
one task, so more workers than predictors do nothing. The output is the same for any N. It is an
option and not a configuration field, because the best number depends on the machine. With one
worker everything runs in the current process. What it gains is measured in
[evaluation.md](evaluation.md#parallel-runs).

### `wrc tune`

```powershell
uv run wrc tune
uv run wrc tune --workers 4          # the same file, sooner
uv run wrc tune --mode B --workers 4 # the mode B models
```

Tunes the mode A models of phase 7 on the validation events (2019-2023) only: the grid of 132
candidates and the four baselines, see [model.md](model.md#grid). How long it takes depends on the
machine and on `--workers` ([measured times](evaluation.md#parallel-runs)); the option works as for
[`wrc backtest`](#wrc-backtest). It reads `paths.tables_dir`, `paths.output_dir` and
`backtest.first_season` from the configuration. It writes `output/backtests/model_tuning.csv`
(columns in [model.md](model.md#tuning-and-evaluation-protocol)) and prints the winner of each
family (rule 1 of [model.md](model.md#selection-rules)), `Final model: <family> (<name>)` (rule 2)
and the `model:` block for `config/config.yaml`, ready to paste. `wrc tune` never edits the
configuration, and the holdout is not scored. The output is deterministic. Exit code 1 if
`data/tables/` has no stored events or the tuning cannot run.

With `--mode B` it tunes the 52 mode B models instead, also on the validation events only, and writes
`mode_b_tuning.csv` (the models) and `mode_b_quarters.csv` (the final model per quarter of the
distance). It prints the winners, the quarters, and in which of them the model beats the current
order by more than one standard error, see [mode_b.md](mode_b.md#protocol). It needs the `model`
section and prints no configuration block: `wrc predict` does not use a mode B model yet.

### `wrc explore`

```powershell
uv run wrc explore
```

Runs the data exploration of phase 6 on the stored tables and writes 14 aggregated CSVs to
`output/exploration/` (the list is in [exploration.md](exploration.md#the-csv-files)). It takes
about 20 seconds, has no options and reads `paths.tables_dir`, `paths.output_dir` and
`backtest.first_season` from the configuration (the first evaluated season of the mode A signals;
the other analyses have a fixed window). Items 2-6 use the validation seasons 2018-2023 only; the
data quality (`quality_seasons.csv`) covers all stored seasons. The output is deterministic: a
rerun on the same tables gives identical bytes, and the 2027 rallies change only
`quality_seasons.csv`. It prints one line per CSV (`name.csv: N rows`) and the output folder. Exit
code 1 if `data/tables/` has no stored events (`run wrc fetch first`) or none up to 2023. Method,
definitions and findings: [exploration.md](exploration.md).

### `wrc predict --next`

```powershell
uv run wrc predict --next
```

`--next` is required (without it: exit code 2). The decision logic is in
[automation.md](automation.md#how-wrc-predict---next-decides): the next event that is not final,
the prediction window, the live cut-off and the rules for mode A and mode B. In short, it makes at
most one prediction file per run and prints one line. Exit code 0 for "Nothing to do" and for a
written prediction (`Mode A written: <path>`, `Mode B written after SS5 (5 stages completed):
<path>`); exit code 1 if there is no calendar of the current year (`run wrc fetch first`), an entry
list without an RC1 entry, a prediction file of another event under the same name, an unreadable
prediction file, a mode A that fails (`mode A failed: ...`), with the model an earlier final event
that is not stored (`no mode A from the model while earlier events that are final are not stored`),
or an API or data error. The new file is also copied to `latest.json` when it is the
chronologically latest.

With `predict.mode_a_model: model`, mode A refits the final model on every run (no model file
is stored), exactly as the backtest does for that event; see
[automation.md](automation.md#mode-a-before-the-first-stage).

A run in the prediction window asks the API for every response (nothing from the cache) and does
not store tables. A local run therefore also writes to `data/raw/`; do `git pull` first
([automation.md](automation.md#running-manually)).

### `wrc evaluate`

```powershell
uv run wrc evaluate
```

Scores every saved prediction whose event is stored in `data/tables/` against the real result and
writes `output/prediction_history.json`, unless the content is unchanged. Predictions of events that
are not stored yet are skipped. It prints one line per scored rally (the position score before the
start, the mean during the rally and the number of mode B predictions) and a line per mode, or `No
scored predictions yet.`. Exit code 1 if a prediction file is not valid JSON or has another
`schema_version`, or a table of a scored event cannot be loaded. How a prediction is scored:
[evaluation.md](evaluation.md#live-predictions-and-their-scores).

### `wrc readme`

```powershell
uv run wrc readme
```

Updates the two blocks between `<!-- prediction:start -->` and `<!-- prediction:end -->` and
between `<!-- score:start -->` and `<!-- score:end -->` in `README.md` of the repository (the path is
fixed) from the latest prediction and the history. It prints `README.md updated` or `README.md
unchanged`. Exit code 1 if a marker is missing, occurs more than once or the blocks overlap (also
when there is nothing to write), or if a prediction or history file is unreadable. See
[README blocks](#readme-blocks-wrc-readme).

## Output files

| File | Written by | Content |
|---|---|---|
| `output/predictions/{season}-{round}-{stages}.json` | `wrc predict --next` | One prediction, see below. |
| `output/predictions/latest.json` | `wrc predict --next` | Byte copy of the chronologically latest prediction file. |
| `output/prediction_history.json` | `wrc evaluate` | The saved predictions against the results. |
| `output/backtests/backtest_baselines*.csv` | `wrc backtest` | The baseline backtest, see [evaluation.md](evaluation.md). |
| `output/backtests/backtest_features*.csv` | `wrc backtest --suite features` | The feature experiment log and its result rows, see [features.md](features.md#experiment-protocol). |
| `output/backtests/model_tuning.csv` | `wrc tune` | The 132 candidates and the four baselines on the validation events, with the winner of each family and the final model marked, see [model.md](model.md#tuning-and-evaluation-protocol). |
| `output/backtests/backtest_models.csv`, `backtest_models_summary.csv` | `wrc backtest --suite models` | The baselines and the tuned models on all events (result rows, and the mean per period with the paired columns against the championship), see [model.md](model.md#tuning-and-evaluation-protocol). |
| `output/backtests/model_interpretation.csv` | `wrc backtest --suite models` | Gain share, mean absolute SHAP value and Ridge coefficient per feature of each tuned model fitted on all stored events, see [model.md](model.md#interpretation-of-the-models). |
| `output/backtests/mode_b_features.csv` | `wrc backtest --suite mode-b-features` | The mode B feature experiment log per part of the distance, see [mode_b.md](mode_b.md#protocol). |
| `output/backtests/mode_b_tuning.csv`, `mode_b_quarters.csv` | `wrc tune --mode B` | The 52 mode B models and the current order on the validation events, and the final model per quarter of the distance with the live rule applied, see [mode_b.md](mode_b.md#protocol). |
| `output/backtests/elo_experiment.csv` | `python -m wrc_predictor.evaluation.elo_experiment` | The Elo experiment on the validation events, one row per model, see [elo_experiment.md](elo_experiment.md). |
| `output/backtests/odds_experiment.csv` | `python -m wrc_predictor.evaluation.odds_experiment` | The odds experiment on the validation events: candidates, references and calibration, see [odds_experiment.md](odds_experiment.md). |
| `output/backtests/odds_points_experiment.csv` | `python -m wrc_predictor.evaluation.odds_points_experiment` | The model chances against chances from the championship points, per season and per candidate, see [odds_points_experiment.md](odds_points_experiment.md). |
| `output/exploration/*.csv` | `wrc explore` | The 14 CSVs of the data exploration, see [exploration.md](exploration.md#the-csv-files). |
| `data/tables/events/{season}.parquet`, `data/tables/{table}/{season}/{event_id}.parquet` | `wrc fetch` | The calendar of the current season and the nine tables of an event that became final, see [data_schema.md](data_schema.md). |
| `README.md` (two blocks) | `wrc readme` | The latest prediction and the position scores, see [README blocks](#readme-blocks-wrc-readme). |

All JSON files are UTF-8 with two-space indentation and LF line endings, in a fixed key order,
written atomically. A file is only rewritten when its content changes: the key `generated_at` is
ignored in that comparison, so it is the moment the content first appeared and a rerun without
news writes nothing (and gives no commit). Missing values are `null`; every key is always present,
except the mode B columns of a mode A row (below).

### Prediction files: `output/predictions/{season}-{round}-{stages}.json`

The name is `{season}-{round:02d}-{stages:02d}.json`, for example `2027-01-00.json` (mode A of
round 1) and `2027-01-05.json` (mode B after 5 completed stages). `stages` is the number of stages
completed when the prediction was made, `00` is mode A. The event id is inside the file, not in the
name, so a renumbered calendar is detected instead of overwriting another event. Only names of this
form count as predictions (`latest.json` does not).

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | `1`, see [Stability](#stability). |
| `generated_at` | string | UTC time as `2027-01-22T19:17:00+00:00` (seconds, offset `+00:00`); the moment this content first appeared. |
| `event` | object | The event, from the calendar row (below). |
| `mode` | string | `"A"` (before the first stage) or `"B"` (after a completed stage). |
| `stages_completed` | int | Stages completed (with RC1 times) when the prediction was made; `0` in mode A. |
| `cutoff` | object or `null` | `null` in mode A; in mode B the stage the prediction follows (below). |
| `model` | object | `name`: the baseline (`championship`, `current_order`, ...) or the model (`ridge_a100_kept_h2`, the name of its spec); `kind`: `"baseline"` or `"model"` (mode A only). |
| `inputs` | object | What the prediction was built from (below). |
| `predictions` | list | One row per predicted car, sorted by `predicted_position` (below). |

`event`:

| Field | Type | Meaning |
|---|---|---|
| `season`, `round`, `event_id` | int | The event; `event_id` is the API's id. |
| `name` | string | The name of the rally. |
| `country` | string or `null` | Country. |
| `surface` | string or `null` | `gravel`, `tarmac`, `snow` or `mixed`, `null` if unknown. |
| `start_date` | string | `YYYY-MM-DD`, first day. |
| `finish_date` | string or `null` | `YYYY-MM-DD`, last day. |

`cutoff` (mode B only):

| Field | Type | Meaning |
|---|---|---|
| `stage_index` | int | Position of the stage in driving order, 1..N. |
| `stage_number` | int | The `number` of the stage in the itinerary. |
| `stage_code` | string or `null` | For example `SS5`. |
| `stage_name` | string or `null` | The name of the stage. |
| `distance_share` | float | Distance driven up to the cut-off divided by the planned distance of all stages (cancelled ones included), 4 decimals. |
| `stages_planned` | int | Number of stages in the itinerary (also stages that are cancelled later). |

`inputs`:

| Field | Type | Meaning |
|---|---|---|
| `rc1_entries` | int | RC1 entries in the entry list (can be more than the predicted cars: non-starters). |
| `start_list` | string or `null` | `publishedStatus` of the start list of the first stage's leg; `null` if there is none. |
| `shakedown_cars` | int | Predicted cars with a shakedown time. |
| `history_events` | int | Stored events that started before this event and were used as history. |

`predictions` rows:

| Field | Type | Meaning |
|---|---|---|
| `predicted_position` | int | 1..n, unique within the file. |
| `entry_id`, `driver_id` | int | The car (specific to the event) and the driver (per season since 2026, so it does not link events across that boundary). |
| `car_number` | string | Car number. |
| `driver` | string or `null` | `"<first> <last>"` as delivered, for example `"Sébastien OGIER"`. |
| `driver_code` | string or `null` | The short code of the driver. |
| `codriver` | string or `null` | The co-driver. |
| `team` | string or `null` | The entrant. |
| `manufacturer` | string or `null` | The manufacturer. |
| `entry_list_order` | int or `null` | Position in the published entry list. |
| `best_shakedown_ms` | int or `null` | Fastest shakedown run in milliseconds; `null` without one. |

In mode B every row also has these keys (a mode A row does not have them):

| Field | Type | Meaning |
|---|---|---|
| `current_position` | int | The position after the cut-off among the predicted cars: running cars by total time, then the cars that are out. |
| `running` | bool | The car drove, or got a substitute time on, the last stage with times up to the cut-off. |
| `rejoined` | bool | Running, but it missed an earlier stage. |
| `stages_missed` | int | Stages up to the cut-off that the car missed. |
| `total_ms` | int or `null` | Total time at its last running stage, milliseconds (rounded down to 100 ms). |
| `gap_to_leader_ms` | int or `null` | Gap to the leader in milliseconds; `null` for a car that is out. |

Which cars are in the file and how the state is derived is in
[evaluation.md](evaluation.md#live-predictions-and-their-scores) and
[Stage cut-off replay](evaluation.md#stage-cut-off-replay). A shortened example of mode B after SS2
(invented figures):

```json
{
  "schema_version": 1,
  "generated_at": "2027-01-22T09:17:00+00:00",
  "event": {
    "season": 2027,
    "round": 1,
    "event_id": 700,
    "name": "Rallye Monte-Carlo",
    "country": "Monaco",
    "surface": "tarmac",
    "start_date": "2027-01-21",
    "finish_date": "2027-01-24"
  },
  "mode": "B",
  "stages_completed": 2,
  "cutoff": {
    "stage_index": 2,
    "stage_number": 2,
    "stage_code": "SS2",
    "stage_name": "Example stage 2",
    "distance_share": 0.0931,
    "stages_planned": 17
  },
  "model": {"name": "current_order", "kind": "baseline"},
  "inputs": {"rc1_entries": 12, "start_list": "Published", "shakedown_cars": 11, "history_events": 111},
  "predictions": [
    {
      "predicted_position": 1,
      "entry_id": 40001,
      "driver_id": 801,
      "car_number": "17",
      "driver": "Sébastien OGIER",
      "driver_code": "OGI",
      "codriver": "Vincent LANDAIS",
      "team": "Toyota Gazoo Racing WRT",
      "manufacturer": "Toyota",
      "entry_list_order": 2,
      "best_shakedown_ms": 138400,
      "current_position": 1,
      "running": true,
      "rejoined": false,
      "stages_missed": 0,
      "total_ms": 1021300,
      "gap_to_leader_ms": 0
    }
  ]
}
```

(A real file lists every predicted car; the example is cut after the first row, and it is
formatted here more compactly than the files, in which every object is spread over several lines.)

`latest.json` is a byte copy of the chronologically latest prediction file: the last one of
`(season, round, stages)` in sorted order, not the file written most recently. A test run on an old
event therefore never replaces the prediction of the upcoming rally.

### Prediction history: `output/prediction_history.json`

Written by `wrc evaluate`: every saved prediction of a stored event next to the real result.
Floats are rounded to 6 decimals.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | `1`. |
| `generated_at` | string | UTC time of the run that last changed the content. |
| `summary` | object | `mode_a` and `mode_b`, below. |
| `events` | list | One entry per scored event, sorted by (season, round, event_id). Empty without scored events. |

`summary.mode_a` and `summary.mode_b` have the same keys: `events` (int, distinct events),
`predictions` (int) and the means of `mae`, `spearman`, `winner_hit`, `podium_overlap` and
`position_score` over the predictions of that mode. A mean skips the predictions without a value
(`spearman` and `position_score` can be missing) and is `null` when there is no value at all.
The means are per mode, not per model: once mode A switches from the championship baseline to the
model (after Rallye Monte-Carlo 2027), `summary.mode_a` mixes both. Every entry of `predictions`
keeps its model name (`model`), so the scores can be split by model afterwards.

Each entry of `events`:

| Field | Type | Meaning |
|---|---|---|
| `event` | object | The `event` block of the first prediction file of the event (the lowest `stages_completed`). |
| `results` | list | Per car of the car set, and the predicted cars that did not start (below). |
| `predictions` | list | Per saved prediction of the event, sorted by `stages_completed` (below). |
| `mode_b_mean` | object or `null` | `predictions` (int) and the means of the five metrics over the mode B predictions; `null` without a mode B prediction. |

`results` rows: `entry_id`, `driver_id` (int), `car_number` (string), `driver` (string, from the
stored entries), `status` (`"classified"`, `"not_classified"` or `"not_started"`) and
`classified_rank` (int 1..k for classified cars, else `null`). Order: the classified cars by rank,
the cars that were not classified (best final position first), then the predicted cars that did not
start, by `entry_id`.

`predictions` rows:

| Field | Type | Meaning |
|---|---|---|
| `file` | string | The file name in `output/predictions/`. |
| `mode`, `stages_completed` | string, int | As in the prediction file. |
| `stage_code` | string or `null` | The cut-off stage; `null` in mode A. |
| `distance_share` | float | The share of the distance at the cut-off; `0.0` in mode A. |
| `model` | string | The model name. |
| `generated_at` | string or `null` | As in the prediction file. |
| `cars_scored` | int | Cars that count (below). |
| `not_in_result` | list of int | Predicted cars that are not in the car set of the result (they did not start). They do not count. |
| `not_in_prediction` | list of int | Cars of the result's car set that the prediction does not have. They do not count. |
| `scores` | object | `n_cars`, `n_classified` (int), `mae`, `spearman`, `winner_hit` (0 or 1), `podium_overlap` (int) and `position_score`; the last two floats can be `null` (`spearman` when undefined, `position_score` with fewer than 2 classified cars). Definitions: [evaluation.md](evaluation.md#metrics). |

**Scoring rule** ("only cars in both count", as in F1-Predictor). The labels are the final order of
the stored event ([Target](evaluation.md#car-set-and-target)). Only the cars that are in both the
prediction and the car set count. Within them the predicted positions, `final_rank` and
`classified_rank` are renumbered 1..n (1..k for the classified cars), each in its own order, and
then the metrics are computed as in the backtest. A prediction without any car in common is left
out with a warning. A shortened example (invented figures):

```json
{
  "schema_version": 1,
  "generated_at": "2027-01-26T00:17:00+00:00",
  "summary": {
    "mode_a": {"events": 1, "predictions": 1, "mae": 2.4, "spearman": 0.45, "winner_hit": 0.0,
               "podium_overlap": 1.0, "position_score": 31.2},
    "mode_b": {"events": 1, "predictions": 17, "mae": 1.1, "spearman": 0.8, "winner_hit": 0.65,
               "podium_overlap": 2.2, "position_score": 70.4}
  },
  "events": [
    {
      "event": {"season": 2027, "round": 1, "event_id": 700, "name": "Rallye Monte-Carlo",
                "country": "Monaco", "surface": "tarmac", "start_date": "2027-01-21",
                "finish_date": "2027-01-24"},
      "results": [
        {"entry_id": 40001, "driver_id": 801, "car_number": "17", "driver": "Sébastien OGIER",
         "status": "classified", "classified_rank": 1}
      ],
      "predictions": [
        {"file": "2027-01-00.json", "mode": "A", "stages_completed": 0, "stage_code": null,
         "distance_share": 0.0, "model": "championship", "generated_at": "2027-01-20T12:17:00+00:00",
         "cars_scored": 11, "not_in_result": [40009], "not_in_prediction": [],
         "scores": {"n_cars": 11, "n_classified": 10, "mae": 2.4, "spearman": 0.45,
                    "winner_hit": 0, "podium_overlap": 1, "position_score": 31.2}}
      ],
      "mode_b_mean": {"predictions": 17, "mae": 1.1, "spearman": 0.8, "winner_hit": 0.65,
                      "podium_overlap": 2.2, "position_score": 70.4}
    }
  ]
}
```

(Cut down to one result row and one prediction; the real file is indented line by line.)

## README blocks (`wrc readme`)

`README.md` has two blocks that `wrc readme` rewrites; the text outside the markers is never
touched. Each marker must occur exactly once, in the order start then end, and the two blocks must
not overlap; otherwise the command fails with exit code 1, also when there is nothing to write.
The line endings of the file are kept (CRLF in a Windows checkout, LF in the workflow). A block
without a source (no prediction yet, no scored rally yet) stays as it is, and the file is only
written when a block changes, so a run without news changes nothing.

**Prediction block** (`<!-- prediction:start -->` to `<!-- prediction:end -->`). The chronologically
latest saved prediction: a heading with the event, the dates, the moment and the model, a table with
every predicted car, and a link to the JSON file. Mode A: columns `Pos`, `No.`, `Driver`, `Team`
(the manufacturer, else the entrant, else `-`). Mode B: also `Now` (the current position, or `out`
for a car that is not running) and `Gap` (the gap to the leader, `+12.3`, `+1:02.3` or
`+1:02:03.4`, `-` without one) and a heading with the stage and the progress, for example "predicted
after SS5 (5 of 17 stages, 31% of the distance) with the baseline `current_order`". Once the event
has been scored in `output/prediction_history.json`, a last column `Result` appears: the
classified position, `DNF` (not classified), `DNS` (did not start) or `-` (a car the history does
not list).

**Score block** (`<!-- score:start -->` to `<!-- score:end -->`). Only when some rally has a
position score:

```text
| Position score | Before the start | During the rally (mean) |
|---|---:|---:|
| Last rally: Rallye Monte-Carlo 2027 (round 1) | 31 | 70 |
| Average (1 rally) | 31 | 70 |
```

plus a link to the history. "Before the start" is the mode A position score, "During the rally"
the mean over the mode B predictions of that rally; the average line uses `summary` of the history.
Values are rounded to whole numbers, `-` when missing. The block changes once per rally, when the
event is stored and scored; the prediction block changes with every new prediction file, and gets
its `Result` column in the same run that scores the event.

## Stability

Both JSON files carry `schema_version` (now `1`). Readers should check it. Adding a field does not
need a new version: readers must ignore keys they do not know (phase 10 adds odds and Elo as new
fields). A new version is for changes that break readers: renaming or removing a field, changing
its type or meaning, or changing the file name rule. `wrc evaluate` refuses a prediction file with
another version rather than guessing. The file names, the key names and the rule that every key is
always present (with `null` for missing) are part of the contract. The prediction files of earlier
rallies are never rewritten after the event is final, so a reader can keep a copy.
