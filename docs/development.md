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

- `pyproject.toml` and `uv.lock`: package metadata, dependencies and the `wrc` console script.
  The lock file is versioned, so `uv sync --locked` installs exactly the same versions everywhere.
- `config/config.yaml` *(planned, phase 2)*: project configuration. Only the CLI reads this file.
- `data/`: local data. `data/raw/` is the raw JSON cache of the WRC API and is not in Git; the
  compact parquet of finished events is versioned *(planned, phase 2)*. Until then the folder only
  contains `.gitkeep`.
- `output/`: predictions, backtest results and the prediction history, deliberately kept in Git
  and updated by the automation *(planned, phases 3–4)*; `output/models/` (trained models) is not
  in Git. Until then the folder only contains `.gitkeep`.
- `docs/`: the documentation per topic; the overview is in the [README](../README.md).
- `tests/`: offline tests, one file per module area. Tests never call the WRC API, never read
  `data/` and never write to `output/` or `README.md`.
- `.github/workflows/` *(planned)*: CI (`ci.yml`, phase 1) and the scheduled `predict.yml`
  (phase 4).
- `CLAUDE.md`: project context and working rules for LLMs that work on the code.
- `WRC-prediction-model-roadmap.md`: the roadmap with the progress per phase.

### `src/wrc_predictor/`

- `cli.py`: the Typer app behind `wrc`. For now only `wrc version`; the commands `fetch`,
  `backtest`, `predict`, `evaluate` and `readme` follow in phases 2–4. Only the CLI reads the
  configuration; library functions receive explicit arguments.
- `config.py`, `paths.py`, `output.py` *(planned, phase 2 and later)*: configuration loading,
  path constants and atomic writing of the output files.
- `data/`: API client, raw JSON cache, parsing, compact parquet and the calendar *(planned,
  phase 2)*.
- `features/`: feature engineering for mode A and mode B *(planned, phases 7–8)*.
- `models/`: baselines, models, training and predicting *(planned, phase 3 and later)*.
- `evaluation/`: metrics, position score, backtests and the stage cut-off replay *(planned,
  phase 3)*.

## Quality checks

Before you commit changes, run the tests and Ruff:

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Ruff still runs with its default rules; phase 1 configures it (line length 100, rules
E/F/I/UP/B) and adds coverage, pre-commit hooks and CI.
