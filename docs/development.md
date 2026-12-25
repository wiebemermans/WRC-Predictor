# Development

The project layout per folder and module, and the quality checks (lint, tests, coverage, hooks,
CI). It is always in context through `CLAUDE.md`, which also lists the install and test commands
(`uv sync --locked`, `uv run pytest`, `uv run wrc --help`). Python >= 3.13; the import name is
`wrc_predictor`, the installable CLI is `wrc`.

## Project layout

This is the only complete layout of the project. A phase that adds a module also adds it here.

### Top level of the repository

- `pyproject.toml` and `uv.lock`: package metadata, dependencies, the `wrc` console script and the
  Ruff, pytest and coverage settings. The lock file is versioned, so `uv sync --locked` installs
  the same versions everywhere.
- `.pre-commit-config.yaml`: the optional Git hooks, see [Quality checks](#quality-checks).
- `config/config.yaml`: project configuration. Only the CLI reads it.
- `data/`: `data/raw/` is the raw JSON cache of the WRC API (not in Git); `data/tables/` holds the
  compact parquet tables (`{table}/{season}/{event_id}.parquet` plus `events/{season}.parquet`),
  deliberately versioned, see
  [Why the tables are committed](data_pipeline.md#why-the-tables-are-committed). The automation
  also commits there.
- `output/`: kept in Git on purpose. `backtests/` (`wrc backtest`, `wrc tune`, see
  [evaluation.md](evaluation.md), [features.md](features.md#experiment-protocol) and
  [model.md](model.md)), `exploration/` (`wrc explore`, see [exploration.md](exploration.md)),
  `predictions/` and `prediction_history.json` (the automation, see
  [automation.md](automation.md) and [usage.md](usage.md)). `output/models/` is not in Git.
- `docs/`: the documentation per topic; the index is [docs/README.md](README.md).
- `tests/`: see [Tests](#tests).
- `.github/workflows/`: [`ci.yml`](../.github/workflows/ci.yml), see [CI](#ci), and the scheduled
  [`predict.yml`](../.github/workflows/predict.yml), see [automation.md](automation.md).
- `CLAUDE.md`: working rules for LLMs. `WRC-prediction-model-roadmap.md`: the roadmap.

### Tests

Offline and deterministic: `tests/conftest.py` holds the network guard, `FakeClock` and
`FixtureTransport`; `tests/fixtures/` is the trimmed recording of 2022 Rally Japan that the tests
replay; `tests/event_builder.py` builds small synthetic events (entries, stages, times, results,
shakedown, start lists, splits, surfaces, and `exploration_data`); `tests/monte_carlo_2027.py`
makes up a Rallye Monte-Carlo 2027 in the API format, as the API would show it at any moment, and
`test_monte_carlo_2027.py` runs the whole rally weekend on it. One test file per module area,
named `test_<module>.py` (exploration: `test_exploration_<module>.py`); the CLI commands are in
`test_cli.py`, the workflows against the CLI in `test_workflows.py`. `test_model_choice.py` checks
that the `model:` section of `config.yaml` is what the selection rules pick from the committed
`output/backtests/model_tuning.csv` (skipped only while that file does not exist). Tests never read
`data/` and never write to `output/` or `README.md`.

### `src/wrc_predictor/`

- `cli.py`: the Typer app behind `wrc`, see [usage.md](usage.md#commands). Only the CLI reads the
  configuration and the clock.
- `config.py`: loading and validating `config/config.yaml` (including `ModelConfig`, the tuned
  `ModelSpec` per family, see [usage.md](usage.md#the-model-section)).
- `paths.py`: path constants.
- `output.py`: atomic file writing and the JSON helpers of `output/` (`write_json`, `read_json`,
  `write_json_if_changed`, which ignores `generated_at`).
- `live.py`: the decision logic of `wrc predict --next`, see
  [automation.md](automation.md#how-wrc-predict---next-decides).
- `readme.py`: the two automatic blocks in `README.md`, see
  [usage.md](usage.md#readme-blocks-wrc-readme).
- `data/` ([data_pipeline.md](data_pipeline.md)):
  - `client.py`: the only module that talks to the WRC API.
  - `cache.py`: the raw JSON cache in `data/raw/`.
  - `models.py`: pydantic models of the API responses.
  - `schema.py`: the table schemas and `conform`.
  - `parse.py`: API responses to tables.
  - `calendar.py`: the calendar, the final-event rule, the prediction window, the next event, the
    surfaces and the rally key (the same rally across seasons).
  - `store.py`: the parquet store in `data/tables/`, with `stored_event_tables`.
  - `fetch.py`: orchestration of `wrc fetch`.
- `features/` ([features.md](features.md), mode B: [mode_b.md](mode_b.md)):
  - `inputs.py`: the cars table (one row per car per event: frame, context, outcomes);
    `load_feature_inputs`, `live_cars`.
  - `build.py`: `FeatureConfig`, `FEATURE_GROUPS`, `build_features`, `with_features`.
  - `groups.py`: the ten feature groups, one function each, and the leakage rule behind them.
  - `cutoff.py`: the mode B features of the running cars at a cut-off (`CutoffFeatures`).
- `models/` ([evaluation.md](evaluation.md#baselines), [model.md](model.md)):
  - `baselines.py`: the `Predictor` contract and the baselines (championship, previous edition,
    shakedown, entry list, current order).
  - `common.py`: `FeaturePredictor`, the base class of the models that learn from feature columns.
  - `linear.py`: `RidgeFeaturePredictor`, the measuring instrument and the Ridge model.
  - `boosting.py`: `XGBRegressorPredictor`, `XGBRankerPredictor` and `DEFAULT_XGB_PARAMS`.
  - `interpret.py`: `feature_importance` (gain share and SHAP for XGBoost, coefficients for Ridge).
  - `cutoff.py`: the mode B models, a learned correction on the current order (Ridge and XGBoost).
  - `specs.py`: `ModelSpec`, `CutoffModelSpec` (mode B), their feature sets and the tuning constants;
    imports XGBoost only when a boosting predictor is built.
  - `predict.py`: one event's prediction (mode A and mode B payloads) and the files in
    `output/predictions/`, see [usage.md](usage.md#prediction-files-outputpredictionsseason-round-stagesjson).
- `evaluation/` ([evaluation.md](evaluation.md)):
  - `metrics.py`: the metrics and the position score.
  - `replay.py`: the stage cut-off replay (state of the RC1 field after stage k).
  - `target.py`: the labels of an event: final order, classified, points.
  - `frames.py`: the mode A frame (also without labels, for a live event) and the cut-off frame.
  - `backtest.py`: the walk-forward backtest (optionally over several worker processes) and its CSV
    output.
  - `compare.py`: the paired per-event comparison (`paired_differences`, `paired_event_differences`).
  - `model_selection.py`: the feature experiment log, the model tuning and the models comparison
    (`wrc backtest --suite features|models`, `wrc tune`), see
    [model.md](model.md#tuning-and-evaluation-protocol).
  - `cutoff_selection.py`: the same for mode B, plus the live rule per quarter of the distance
    (`wrc backtest --suite mode-b-features`, `wrc tune --mode B`), see [mode_b.md](mode_b.md).
  - `history.py`: scoring saved predictions against stored results (`wrc evaluate`).
- `exploration/` ([exploration.md](exploration.md)): `wrc explore`. Imports from `data/`,
  `evaluation/` and `models/`, never the reverse; analyses take and return DataFrames, only
  `run.py` has I/O:
  - `stats.py`: the event bootstrap, grouped rates with the `small` flag, the permutation check.
  - `quality.py`, `leader.py`, `road_order.py`, `pre_event.py`, `retirements.py`: the analyses
    (data quality, leader after stage k, road order, mode A signals and event history,
    retirements).
  - `run.py`: `run_exploration` loads the frames and tables once and writes the 14 CSVs.

## Quality checks

Before you commit, run `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`.
Ruff is configured in `pyproject.toml` (line length 100, rules E, F, I, UP, B). `uv run pytest
--cov` measures branch coverage and fails below 90%, the same threshold as in CI.

Optional Git hooks: `uv run pre-commit install` (run all with `uv run pre-commit run --all-files`).
They run Ruff (`ruff-check --fix`, `ruff-format`, the version in `uv.lock`) and basic file checks:
trailing whitespace, a final newline, valid YAML and no added file larger than 500 kB.

## CI

[`ci.yml`](../.github/workflows/ci.yml) (name `CI`) runs on every pull request and every push to
`main`, on Ubuntu:

1. `uv sync --locked`
2. `uv run ruff check .` and `uv run ruff format --check .`
3. `uv run pytest --cov` (fails below 90% coverage)
4. The coverage table in the run summary, also when an earlier step fails.

Changes that only touch Markdown, `docs/` or `LICENSE` start no CI (`paths-ignore`). If CI ever
becomes a required check for `main`, a docs-only pull request would stay "pending" and could not
be merged; then adjust the workflow.

`predict.yml` has no tests step; `tests/test_workflows.py` checks in CI that every `wrc` command
and option in the workflows exists, that they run in the right order and that only `main` is
committed to. Commits by the bot start no CI. CI runs on Ubuntu and development on Windows, so
tests use `pathlib` and `tmp_path`, never fixed paths.
