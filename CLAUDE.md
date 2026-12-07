# CLAUDE.md

WRC rally-outcome predictor. Predicts the classified final order of the top class (RC1) of a WRC
rally in two modes: **mode A** once the entry list, start list and shakedown are published, before
the first stage; **mode B** after every completed stage, using the stages already driven. Data
comes from the undocumented JSON API behind wrc.com. Personal hobby project, built phase by phase
and modelled on [F1-Predictor](https://github.com/wiebemermans/F1-Predictor).

**Status:** phases 0-4 and 6 done (project skeleton; quality tooling: Ruff, coverage, pre-commit,
CI; API client, raw cache and the compact tables for 2018-2026; metrics, stage cut-off replay,
baselines and the walk-forward backtest; the automation with baseline predictions; the data
exploration). Phase 7 (mode A model) is done up to the live switch: the features and the
experiment log (`wrc backtest --suite features`, validation events only), the models, the tuning
(`wrc tune`) and the comparison on the holdout (`wrc backtest --suite models`); the final model is
`ridge_a100_kept_h2` (`docs/model.md`). Part 3, the switch of `wrc predict` to that model, comes
after Rallye Monte-Carlo 2027 (the bar, the validation position score above the championship
baseline's, is met); until then `wrc predict` uses the baselines. Its checklist is in
`docs/model.md` ("Part 3: the checklist"); do it right after phase 5. Phase 5 is the Monte-Carlo
go-live in January, where live behaviour during a rally is measured. All `wrc` commands below
exist: `version`, `fetch`, `backtest`, `tune`, `explore`, `predict --next`, `evaluate` and
`readme`. The scheduled workflow `predict.yml` runs `fetch`, `predict --next`, `evaluate` and
`readme` every hour on `main`. Update this file when a phase changes them.

This file is the single source of working rules for LLMs (binding for every tool, not only
Claude Code).

## Required reading

- Phased plan with checkboxes: `WRC-prediction-model-roadmap.md`. Check which phase is active
  before starting work, and tick boxes / update the phase's docs when a task is done.
- API endpoints, rules, known data quirks and live behaviour: `docs/data_pipeline.md`; tables,
  columns and which columns are labels: `docs/data_schema.md`.
- `PLAN.md` (local only, not in git): the original design notes, if present. The roadmap is
  leading when they differ.
- Prediction moments, target, metrics, the stage cut-off replay, baselines, the backtest protocol
  and the baseline scores: `docs/evaluation.md`.
- The findings phases 7 and 8 build on (where the signal and the noise are, the noise floor
  between baselines, retirement rates, the road-order effect) and how they were measured:
  `docs/exploration.md`.
- The mode A features (the cars table, the golden rule, the feature groups, the leakage tests, the
  Ridge measuring instrument and the experiment protocol and log): `docs/features.md`.
- The mode A models, the tuning and its selection rules, the pre-registration (what is committed
  before the holdout is scored), the comparison with the baselines, the interpretation and the
  conditions of the live switch: `docs/model.md`.
- Environment, project layout and quality checks: `docs/development.md` (imported under Layout).
- The scheduled workflow, the decision logic of `wrc predict --next`, the generated files, manual
  runs and troubleshooting: `docs/automation.md`. Configuration, commands and the JSON contract
  of the prediction files and the prediction history: `docs/usage.md`.
- The other docs per topic in `docs/` are created by the phases (the roadmap says which phase
  creates which doc): `testing.md`.

## Way of working

- Read the relevant implementation, callers, tests and project documentation before changing
  code. Follow existing project patterns; leave unrelated problems alone.
- Make the smallest change that fully solves the request. Avoid speculative abstractions, new
  dependencies and scope creep.
- If requirements are unclear or a change substantially affects the architecture or visible
  behavior, ask for clarification first. State assumptions if you can safely proceed with
  reasonable defaults.
- Keep names and functions clear and focused. Add comments only for non-obvious choices; update
  outdated documentation when behavior changes.
- Language: documentation, docstrings, comments, error messages, log messages, identifiers
  (functions, variables, columns, file names) and test names are in English.

## Commands (run with `uv`, from the repo root; shell is PowerShell on Windows)

```powershell
uv sync --locked                 # install
uv run pytest                    # tests (offline, recorded API fixtures)
uv run pytest --cov              # tests + branch coverage; fails below 90% (as in CI)
uv run ruff check .              # lint
uv run ruff format --check .     # format check (CI runs all three)
uv run pre-commit install        # optional Git hooks: Ruff + file checks before every commit
uv run wrc version               # installed version
uv run wrc fetch                 # API -> data/raw/ (JSON cache) -> compact parquet in data/tables/
uv run wrc fetch --event ID      # one event, always fresh (also a running one)
uv run wrc backtest              # walk-forward backtest of the baselines -> output/backtests/
uv run wrc backtest --suite features  # mode A feature log, validation only -> output/backtests/
uv run wrc tune                  # tune the mode A models, validation only -> output/backtests/
uv run wrc backtest --suite models  # tuned models on all events, scores the holdout (run once)
uv run wrc explore               # data exploration -> output/exploration/
uv run wrc predict --next        # the decision logic of the automation -> output/predictions/
uv run wrc evaluate              # score saved predictions -> output/prediction_history.json
uv run wrc readme                # the two automatic blocks in README.md
```

Every `wrc` command reads `config/config.yaml` (`--config PATH` for another file). Library
functions take explicit arguments; only the CLI reads the config.

Python >= 3.13, Ruff line length 100, rules E/F/I/UP/B. Stack: `httpx`, `pydantic`,
`pandas`/`pyarrow`, `scikit-learn`, `xgboost`, `typer`, `pytest`, `ruff`.

## Python, tests and errors

- Respect the Python version and tooling in `pyproject.toml`; run tests and Ruff with `uv run`.
- Add or change tests for new behavior and bug fixes. Tests are deterministic and offline: never
  call the WRC API from a test; use the recorded fixtures and replace network and clock at the
  boundary.
- Tests never read `data/` and never write to `output/` or `README.md`.
- Validate input at the edge of the application. Only catch errors if the code can respond to them
  meaningfully; log or show errors explicitly and do not hide them behind silent defaults.
- Run targeted tests during the work and the full relevant suite before finishing. Report
  honestly which checks were and were not run.

## Layout

The layout per folder and module lives in `docs/development.md`. It is imported here, so it is
always in context; a phase that adds a module updates it there, not here:

@docs/development.md

## Domain rules that are easy to get wrong

- **No leakage.** A prediction at time T uses earlier events plus data of this event published
  before T. Mode B at cut-off k uses stages 1..k only. Use `shift(1)` before rolling/expanding
  per driver; aggregate per (team, event) before shifting team features.
- **Final-state fields are labels.** Entry `status` (`Entry`, `Retired`, `Rejoined`,
  `NonStarter` and a few rarer values, see `docs/data_schema.md`) and `results.json` describe the
  end of the event. When replaying to cut-off k, derive who is running, retired or rejoined from
  the stage times up to k.
- **API usage:** only through the client module: on-disk cache of the raw JSON, at least 0.5 s
  between requests, one request at a time, a generic User-Agent. No parallel or bulk fetching
  outside the client.
- **Raw data stays untouched.** Special cases (interrupted stages, notional or assessed times,
  rejoined cars, missing start lists or shakedown) are handled and documented in the feature or
  metric that uses them.
- **RC1 detection:** check both `eventClasses[].name` and `group.name`; they are swapped (group
  "RC1", class "Rally1") in 2022 Japan, 2023 Mexico and 2023 Estonia.
- **Retirements:** `results.json` lists classified finishers only. Cars that rejoin (Rally2
  rules) are classified, usually far down; "entries minus results" is not the same as "retired".
- **Stage data:** stage `status` can be `Completed`, `Interrupted` or `Cancelled` (one finished
  2018 stage still says `Running`). Stage-time `source` is `Default`, `Notional`, `Assessed` or
  `Rally2`; pace features use `Default` times only. Driving order is (`leg_order`, `number`):
  the number alone is not chronological (2020 Sweden) and stage ids are not ordered at all.
- **Penalty times are written afterwards:** a car that rejoins under Rally2 rules gets a time for
  every missed stage (fastest + 7 or + 10 min, source `Rally2` or `Assessed`), entered once it
  rejoins. At a cut-off such a stage counts as missed; the rule lives in
  `evaluation/replay.py` (see `docs/evaluation.md`). `stage_results` drops cars that retire for
  good and keeps cars that will rejoin, so its membership is final state too.
- **Start lists are per leg (day):** `startListId` sits on each itinerary leg. One or two legs
  lack a start list in 11 events (a missing one can also be a non-object body); see
  `docs/data_pipeline.md`. Per-car `startDateTime` in `splittimes.json` can rebuild the road order.
- **Shakedown:** 1–7 runs per car, take the best; missing for 2021 Monte-Carlo and 2023 Acropolis,
  so the feature allows missing values and mode A does not wait for it forever.
- **Times and text:** use itinerary UTC times, never the event timezone (future events have
  placeholders). Names come as correct UTF-8; a repair for double-encoded text runs in the
  parsed tables as a safety net, never in the raw cache.
- **Driver identity:** `driver_id` is per season since 2026 (the API renumbered all people); link
  drivers across events with `driver_key` from the frames (normalised name), never with `driver_id`.
- **Regulation eras:** 2018–2021 WRC cars, 2022–2026 Rally1 (hybrid until 2024), 2027 WRC27.
  Car and team features may not transfer across eras.
- `position_score` (`100 × (1 − MAE / ((k² − 1) / 3k))`) counts only classified RC1 cars,
  renumbered 1..k, as in F1-Predictor. Other metrics rank non-classified cars last by stage
  reached.
- **Fair comparisons:** compare models and baselines only on identical events and cut-offs, with
  chronological splits. Hyperparameters and model choice are made on validation events
  (≤ 2023); the holdout (≥ 2024) is for reporting only.

## Git

- Remote: `origin` (github.com/wiebemermans/WRC-Predictor), default branch `main`.
- Before changes, commits or pushes, check the current branch, remote and working tree status;
  preserve the user's existing changes.
- Check that the active branch fits the full scope. Work on a feature branch with one of the
  prefixes `feat/`, `docs/`, `chore/` or `fix/` and a descriptive name, for example
  `feat/api-client` or `docs/automation`, and merge into `main` via a pull request; do not
  automatically commit on an existing branch with an unsuitable name.
- Never silently rename or abandon an existing branch. If switching could move or overwrite
  changes, stop and ask for confirmation.
- Commit only files that belong to the agreed change, with a concise, descriptive message. Push
  only to the verified remote and branch; do not push to `main` unless the user explicitly asks
  for it.
- Put the co-author line of the tool that made the change under every commit, literally:
  - Copilot: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  - Claude: `Co-Authored-By: Claude <noreply@anthropic.com>`; the model name after `Claude`
    (for example `Claude Sonnet 5.5`) is optional
- Never commit secrets, credentials, caches or generated files unless the project deliberately
  versions that output (such as `output/` and the compact parquet history).
- `PLAN.md` is a local planning file and is not versioned; never add it to a commit.
- The automation bot (`github-actions[bot]`, workflow `predict.yml`) pushes `output/`,
  `data/tables/` and the two automatic blocks in `README.md` directly to `main`. That is a
  deliberate choice of the user and does not apply to agents. Run `git pull` first before working
  locally on `output/`, `data/tables/` or `README.md`: the bot commits there whenever a rally runs
  or becomes final.
