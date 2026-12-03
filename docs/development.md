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
  [Why the tables are committed](data_pipeline.md#why-the-tables-are-committed).
- `output/`: predictions, backtest results and the prediction history, deliberately kept in Git.
  `output/backtests/` (the baseline backtest, written by `wrc backtest`, see
  [evaluation.md](evaluation.md)) exists since phase 3; predictions and the prediction history
  follow with the automation *(planned, phase 4)*. `output/models/` (trained models) is not in
  Git.
- `docs/`: the documentation per topic; the overview is in the [README](../README.md).
- `tests/`: offline tests, one file per module area. Tests never call the WRC API, never read
  `data/` and never write to `output/` or `README.md`. `tests/conftest.py` holds the network
  guard, `FakeClock` and `FixtureTransport`; `tests/fixtures/` is the trimmed recording of 2022
  Rally Japan that the tests replay. `tests/event_builder.py` builds small synthetic events
  (entries, stages, stage times, stage results, shakedown) for the evaluation tests. The
  evaluation tests are `test_metrics.py`, `test_replay.py`, `test_target.py`, `test_frames.py`,
  `test_baselines.py` and `test_backtest.py`.
- `.github/workflows/`: the CI workflow [`ci.yml`](../.github/workflows/ci.yml), see [CI](#ci), and
  the scheduled `predict.yml` *(planned, phase 4)*.
- `CLAUDE.md`: project context and working rules for LLMs that work on the code.
- `WRC-prediction-model-roadmap.md`: the roadmap with the progress per phase.

### `src/wrc_predictor/`

- `cli.py`: the Typer app behind `wrc`: `wrc version`, `wrc fetch` (`--start`, `--end`,
  `--force`, `--event ID`) and `wrc backtest` (`--suite baselines`); the commands `predict`,
  `evaluate` and `readme` follow in phase 4. Only the CLI reads the configuration; library
  functions receive explicit arguments.
- `config.py`: loading and validating `config/config.yaml`, including `paths.output_dir` and
  `backtest.first_season`.
- `paths.py`: path constants.
- `output.py`: atomic writing of files.
- `data/`: the data pipeline, see [data_pipeline.md](data_pipeline.md):
  - `client.py`: the only module that talks to the WRC API.
  - `cache.py`: the raw JSON cache in `data/raw/`.
  - `models.py`: pydantic models of the API responses.
  - `schema.py`: the table schemas and `conform`.
  - `parse.py`: API responses to tables.
  - `calendar.py`: the calendar, the final-event rule, the surfaces and the rally key (the same
    rally across seasons, for the previous-edition baseline).
  - `store.py`: the parquet store in `data/tables/`.
  - `fetch.py`: orchestration of `wrc fetch`.
- `features/`: feature engineering for mode A and mode B *(planned, phases 7–8)*.
- `models/`: the predictors; see [evaluation.md](evaluation.md#baselines):
  - `baselines.py`: the `Predictor` contract and the baselines (championship, previous edition,
    shakedown, entry list, current order).
  - Models, training and predicting *(planned, phases 7–8)*.
- `evaluation/`: how a prediction is judged, see [evaluation.md](evaluation.md):
  - `metrics.py`: the metrics and the position score.
  - `replay.py`: the stage cut-off replay (state of the RC1 field after stage k).
  - `target.py`: the labels of an event: final order, classified, points.
  - `frames.py`: the mode A frame and the cut-off frame, one row per car.
  - `backtest.py`: the walk-forward backtest and its CSV output.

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

If CI ever becomes a required check for `main`, a docs-only pull request stays "pending" and cannot
be merged. Then adjust the workflow configuration.

CI runs on Ubuntu and development happens on Windows, so tests use `pathlib` and `tmp_path`, never
fixed paths.
