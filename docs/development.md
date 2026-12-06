# Development

## Setting up the environment

The project requires Python 3.13 or newer, as stated in `pyproject.toml`.
With [uv](https://docs.astral.sh/uv/) you install the pinned runtime and development dependencies
from the repository root:

```powershell
uv sync --locked
```

Check the available tools and configure Git if you have not done so yet:

```powershell
python --version
git --version
uv --version
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

The import name is `wrc_predictor`; the installable CLI is called `wrc`:

```powershell
uv run wrc --help
uv run wrc version
```

## Project layout

This is the only complete layout of the project, per folder and module. Every phase of the
[roadmap](../WRC-prediction-model-roadmap.md) that adds a module also adds it here. Entries marked
*(planned)* do not exist yet; they show where the code of a later phase belongs.

### Top level of the repository

- `pyproject.toml` and `uv.lock`: package metadata, dependencies, the `wrc` console script and the
  Ruff, pytest and coverage settings. The lock file is versioned, so `uv sync --locked` installs
  exactly the same versions everywhere.
- `.pre-commit-config.yaml`: the optional Git hooks (Ruff and basic file checks), see
  [Quality checks](#quality-checks).
- `config/config.yaml`: project configuration. Only the CLI reads this file.
- `data/`: local data. `data/raw/` is the raw JSON cache of the WRC API and is not in Git;
  `data/tables/` holds the compact parquet tables (`{table}/{season}/{event_id}.parquet` plus
  `events/{season}.parquet`) and is deliberately versioned, see
  [Why the tables are committed](data_pipeline.md#why-the-tables-are-committed). The automation
  also commits there (events that became final).
- `output/`: predictions, backtest results, the data exploration and the prediction history,
  deliberately kept in Git. `output/backtests/` (the baseline backtest, written by
  `wrc backtest`, see [evaluation.md](evaluation.md); since phase 7 also the feature experiment
  log `backtest_features.csv` and `backtest_features_events.csv`, written by
  `wrc backtest --suite features`, see [features.md](features.md#experiment-protocol), the tuning
  `model_tuning.csv`, written by `wrc tune`, and the models comparison `backtest_models.csv`,
  `backtest_models_summary.csv` and `model_interpretation.csv`, written by
  `wrc backtest --suite models`, see [model.md](model.md)) exists since phase 3;
  `output/exploration/` (14 aggregated CSVs, written by `wrc explore`, see
  [exploration.md](exploration.md)) since phase 6; `output/predictions/` (one JSON file per
  prediction plus `latest.json`) and `output/prediction_history.json` are written by the
  automation, see [automation.md](automation.md) and [usage.md](usage.md). `output/models/`
  (trained models) is not in Git.
- `docs/`: the documentation per topic; the overview is in the [README](../README.md).
- `tests/`: offline tests, one file per module area. Tests never call the WRC API, never read
  `data/` and never write to `output/` or `README.md`. `tests/conftest.py` holds the network guard,
  `FakeClock` and `FixtureTransport`; `tests/fixtures/` is the trimmed recording of 2022 Rally Japan
  that the tests replay. `tests/event_builder.py` builds small synthetic events (entries, stages,
  stage times, stage results, shakedown, start lists, split start times, a surface per calendar
  event, and `exploration_data` with the frames and tables the exploration takes) for the evaluation
  and exploration tests. The evaluation tests are `test_metrics.py`, `test_replay.py`,
  `test_target.py`, `test_frames.py`, `test_baselines.py` and `test_backtest.py`. The automation
  tests are `test_predict.py` (building and writing predictions), `test_history.py`
  (`wrc evaluate`), `test_readme.py` (`wrc readme`), `test_live.py` (the decision logic of
  `wrc predict --next` and the dry run over the recorded 2022 Rally Japan) and `test_workflows.py`
  (the workflows against the CLI). The exploration tests are one file per module:
  `test_exploration_stats.py`, `test_exploration_quality.py`, `test_exploration_leader.py`,
  `test_exploration_retirements.py`, `test_exploration_road_order.py`,
  `test_exploration_pre_event.py` and `test_exploration_run.py` (all CSVs, the byte-identical
  rerun and the check that no season after 2023 enters items 2-6); `wrc explore` is tested in
  `test_cli.py`. The phase 7 tests are `test_feature_inputs.py` (the cars table: context,
  outcomes, loading), `test_features.py` (every feature group by hand, the configuration and the
  leakage harness with its deliberately leaky builders, see [features.md](features.md#leakage-tests)),
  `test_models.py` (the predictor contract, the labels, recency weights and Ridge),
  `test_compare.py` (the paired comparison) and `test_model_selection.py` (the experiment log:
  label and keep rules, validation-only scoring, byte-identical rerun; and the tuning and the
  models comparison: the grid, both selection rules with every tie-break, the tuning and
  comparison files). The part 2 tests are `test_boosting.py` (the XGBoost regressor and ranker:
  determinism, the weights per row and per group, the parameter checks, the feature importance),
  `test_specs.py` (`ModelSpec`, the names, the feature sets, that configuration and specs never
  import XGBoost, the static XGBoost parameter list, and the constants that must follow the
  committed feature log) and `test_model_choice.py` (the `model:` section of `config.yaml` is what
  the selection rules pick from the committed `output/backtests/model_tuning.csv`; skipped only
  while that file does not exist). `wrc tune` and `wrc backtest --suite models` are tested in
  `test_cli.py`.
- `.github/workflows/`: the CI workflow [`ci.yml`](../.github/workflows/ci.yml), see [CI](#ci), and
  the scheduled [`predict.yml`](../.github/workflows/predict.yml), see
  [automation.md](automation.md).
- `CLAUDE.md`: project context and working rules for LLMs that work on the code.
- `WRC-prediction-model-roadmap.md`: the roadmap with the progress per phase.

### `src/wrc_predictor/`

- `cli.py`: the Typer app behind `wrc`: `wrc version`, `wrc fetch` (`--start`, `--end`, `--force`,
  `--event ID`), `wrc backtest` (`--suite baselines|features|models`), `wrc tune`, `wrc explore`,
  `wrc predict --next`, `wrc evaluate` and `wrc readme`, see [usage.md](usage.md#commands). Only the
  CLI reads the configuration and the clock; library functions receive explicit arguments.
- `config.py`: loading and validating `config/config.yaml`, including `paths.output_dir`,
  `backtest.first_season`, the `predict` section and the `model` section (`ModelConfig`: the tuned
  `ModelSpec` per family and the final family, validated by building the specs, see
  [usage.md](usage.md#the-model-section)).
- `paths.py`: path constants.
- `output.py`: atomic writing of files and the JSON helpers of `output/` (`write_json`,
  `read_json`, `write_json_if_changed`, which ignores `generated_at`).
- `live.py`: the decision logic of `wrc predict --next`: the live cut-off, mode A and mode B rules
  and the observation log, see [automation.md](automation.md#how-wrc-predict---next-decides).
- `readme.py`: the two automatic blocks in `README.md` (`wrc readme`), see
  [usage.md](usage.md#readme-blocks-wrc-readme).
- `data/`: the data pipeline, see [data_pipeline.md](data_pipeline.md):
  - `client.py`: the only module that talks to the WRC API.
  - `cache.py`: the raw JSON cache in `data/raw/`.
  - `models.py`: pydantic models of the API responses.
  - `schema.py`: the table schemas and `conform`.
  - `parse.py`: API responses to tables.
  - `calendar.py`: the calendar, the final-event rule, the prediction window and the next event
    (for the automation), the surfaces and the rally key (the same rally across seasons, for the
    previous-edition baseline).
  - `store.py`: the parquet store in `data/tables/`, with `stored_event_tables` (the calendar row
    and the requested tables of every stored event with data, for the backtest and the features).
  - `fetch.py`: orchestration of `wrc fetch`.
- `features/`: feature engineering, see [features.md](features.md). Mode A since phase 7; mode B
  features follow in phase 8:
  - `inputs.py`: the cars table: one row per car per event with the mode A frame, the context
    (manufacturer, surface, era, road order) and the outcomes (`ever_out`, pace); `load_feature_inputs`
    and `live_cars`.
  - `build.py`: `FeatureConfig`, `FEATURE_GROUPS`, `build_features` and `with_features`.
  - `groups.py`: the ten feature groups, one function each, and the leakage rule behind them.
- `models/`: the predictors; see [evaluation.md](evaluation.md#baselines):
  - `baselines.py`: the `Predictor` contract and the baselines (championship, previous edition,
    shakedown, entry list, current order).
  - `common.py`: `FeaturePredictor`, the base class of the models that learn from feature columns
    (labels, recency weights, the championship fallback), see
    [features.md](features.md#measuring-instrument).
  - `linear.py`: `RidgeFeaturePredictor`, the measuring instrument of the feature log and the
    Ridge model, see [model.md](model.md#model-variants).
  - `boosting.py`: `XGBRegressorPredictor` and `XGBRankerPredictor` (`rank:pairwise`) and
    `DEFAULT_XGB_PARAMS` (no `subsample`, one thread), see [model.md](model.md#hyperparameters).
  - `interpret.py`: `feature_importance`: gain share and mean absolute SHAP value (XGBoost) or the
    standardised coefficient (Ridge) of a fitted model.
  - `specs.py`: `ModelSpec` (family, feature set, label, parameters, half-life; name, predictor
    and factory), `FEATURE_SETS` and the tuning constants. It imports XGBoost only when a boosting
    predictor is built, so the configuration never pays for it, see
    [model.md](model.md#the-model-specs-and-names).
  - `predict.py`: one event's prediction (mode A and mode B payloads) and the files in
    `output/predictions/`, see
    [usage.md](usage.md#prediction-files-outputpredictionsseason-round-stagesjson).
  - Mode B models *(planned, phase 8)*.
- `evaluation/`: how a prediction is judged, see [evaluation.md](evaluation.md):
  - `metrics.py`: the metrics and the position score.
  - `replay.py`: the stage cut-off replay (state of the RC1 field after stage k).
  - `target.py`: the labels of an event: final order, classified, points.
  - `frames.py`: the mode A frame (also without labels, for a live event) and the cut-off frame,
    one row per car.
  - `backtest.py`: the walk-forward backtest and its CSV output.
  - `compare.py`: the paired per-event comparison of backtested models (`paired_differences`).
  - `model_selection.py`: the mode A feature experiment log (`wrc backtest --suite features`):
    the experiments, the label and keep rules, validation events only; see
    [features.md](features.md#experiment-protocol). Also the model tuning (`wrc tune`:
    `tuning_candidates`, `run_model_tuning` and the two selection rules, validation events only)
    and the models comparison (`wrc backtest --suite models`: `run_model_backtest`, all events and
    the feature importances), see [model.md](model.md#tuning-and-evaluation-protocol).
  - `history.py`: scoring the saved predictions against the stored results (`wrc evaluate`), see
    [evaluation.md](evaluation.md#live-predictions-and-their-scores).
- `exploration/`: the data exploration of phase 6 (`wrc explore`), see
  [exploration.md](exploration.md). It imports from `data/`, `evaluation/` and `models/`, never
  the reverse; every analysis takes DataFrames and returns DataFrames, and only `run.py` has I/O:
  - `stats.py`: the shared statistics: the event bootstrap (ratio of sums, mean, correlation,
    pooled least squares and correlation), grouped rates with the `small` flag and the dispersion
    check (permutation).
  - `quality.py`: item 1, the data quality per season (all seasons).
  - `leader.py`: item 2, how often the leader after stage k wins, and where the eventual winner is.
  - `road_order.py`: item 3, road position, pace, the day types of the legs, the road effect
    (alternating demeaning) and stage noise.
  - `pre_event.py`: item 4 (the mode A signals, scored per event, and the noise floor between
    baselines) and item 6 (the event history).
  - `retirements.py`: item 5, rates per car and event, dispersion, persistence, the hazard per
    100 km and what happens after a car goes out (rejoin).
  - `run.py`: `run_exploration`, the only function with I/O: it loads the frames and tables once
    and writes the 14 CSVs to `output/exploration/`.

## Quality checks

Before you commit changes, run the tests and Ruff:

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Ruff is configured in `pyproject.toml` with line length 100 and the rules E, F, I, UP and B. To
also measure branch coverage, run:

```powershell
uv run pytest --cov
```

This fails below 90% coverage, the same threshold as in CI.

Git hooks are optional but catch most problems before a commit. Install them once:

```powershell
uv run pre-commit install
```

Run them on all files at any time with `uv run pre-commit run --all-files`. The hooks run Ruff
(`ruff-check` with `--fix`, and `ruff-format`) and basic file checks: trailing whitespace, a final
newline, valid YAML and no added file larger than 500 kB. The Ruff hook uses the same version as
`uv.lock`.

## CI

The workflow [`ci.yml`](../.github/workflows/ci.yml) (name `CI`) runs on every pull request and
on every push to `main`, on Ubuntu:

1. `uv sync --locked`
2. `uv run ruff check .` and `uv run ruff format --check .`
3. `uv run pytest --cov` (fails below 90% coverage)
4. The coverage table in the run summary on GitHub, also when an earlier step fails.

Pushes and pull requests that only change Markdown files, `docs/` or `LICENSE` do not start CI
(`paths-ignore`). If any other file changes, all steps run.

`predict.yml` is the second workflow: it runs `wrc fetch`, `predict --next`, `evaluate` and
`readme` every hour and commits to `main` (see [automation.md](automation.md)). It has no tests
step of its own; `tests/test_workflows.py` checks in CI that every `wrc` command and option in
the workflows exists, that the commands run in the right order, and that only `main` is committed
to. Commits by the bot start no CI.

If CI ever becomes a required check for `main`, a docs-only pull request stays "pending" and cannot
be merged. Then adjust the workflow configuration.

CI runs on Ubuntu and development happens on Windows, so tests use `pathlib` and `tmp_path`, never
fixed paths.
