# CLAUDE.md

WRC rally-outcome predictor. Predicts the classified final order of the top class (RC1) of a WRC
rally in two modes: **mode A** once the entry list, start list and shakedown are published, before
the first stage; **mode B** after every completed stage. Data comes from the undocumented JSON API
behind wrc.com. Personal hobby project, built phase by phase, modelled on
[F1-Predictor](https://github.com/wiebemermans/F1-Predictor).

**Status:** phases 0-4 and 6 done. Phase 7 (mode A model) is done except part 3: switching
`wrc predict` from the baselines to the model `ridge_a100_kept_h2` after Rallye Monte-Carlo 2027
(checklist in `docs/model.md`, "Part 3: the checklist"; draft PR #14). Phase 8 (mode B model) is done
except its live switch: the model `b_ridge_a10_core` beats the current order in the first quarter of
the distance only (`docs/mode_b.md`). Phase 5 is the Monte-Carlo go-live
(21-24 January 2027). Phase detail is in the roadmap. Keep this status line current.

This file is the single source of working rules for LLMs (binding for every tool, not only
Claude Code).

## Where to read

Read only the doc for the area you touch; the index is `docs/README.md` (one line per doc). Read
`WRC-prediction-model-roadmap.md` only when planning or ticking off a phase; when a task is done,
tick the boxes and update the phase's docs.

## Way of working

- Read the relevant code, callers, tests and docs before changing code; follow existing patterns;
  leave unrelated problems alone. Make the smallest change that fully solves the request: no
  speculative abstractions, new dependencies or scope creep.
- If requirements are unclear or a change substantially affects the architecture or visible
  behavior, ask first; otherwise state your assumptions and proceed.
- Comments only for non-obvious choices; update outdated documentation when behavior changes.
- Everything is in English: documentation, docstrings, comments, error and log messages,
  identifiers (functions, variables, columns, file names) and test names.
- Reply in the language of the user's message (English or Dutch); files stay English.
- Balanced answers: the answer plus a brief explanation of the why.
- Feedback on code and ideas: direct but constructive. Point out flaws and better approaches.

## Commands (run with `uv`, from the repo root; shell is PowerShell on Windows)

```powershell
uv sync --locked                 # install
uv run pytest                    # tests (offline, recorded API fixtures)
uv run pytest --cov              # + branch coverage; fails below 90% (as in CI)
uv run ruff check .              # lint
uv run ruff format --check .     # format check (CI runs all three)
uv run wrc --help                # the CLI; details in docs/usage.md ("Commands")
```

`wrc` commands: `version`, `fetch` (API -> `data/raw/` -> `data/tables/`), `backtest`
(`--suite baselines|features|models|mode-b-features`), `tune` (`--mode A|B`), `explore`,
`predict --next`, `evaluate`, `readme`.
Every `wrc` command reads `config/config.yaml` (`--config PATH` for another file). Library
functions take explicit arguments; only the CLI reads the config.

Python >= 3.13, Ruff line length 100, rules E/F/I/UP/B. Stack: `httpx`, `pydantic`,
`pandas`/`pyarrow`, `scikit-learn`, `xgboost`, `joblib`, `typer`, `pytest`, `ruff`.

## Python, tests and errors

- Add or change tests for new behavior and bug fixes. Tests are deterministic and offline: never
  call the WRC API; use the recorded fixtures and replace network and clock at the boundary. Tests
  never read `data/` and never write to `output/` or `README.md`.
- Validate input at the edge. Only catch errors the code can respond to; log or show errors
  explicitly, no silent defaults.
- Run targeted tests while working and the full relevant suite before finishing; report honestly
  which checks were and were not run.

## Orchestrating subagents

A top model orchestrates; cheaper models run as subagents that do the work.

- Give each subagent a numbered plan up front.
- Before the first append, create `.progress/` if it does not exist.
- Each subagent appends one line per milestone to `.progress/<name>.log` (step number plus what
  just finished), so progress can be followed with `Get-Content .progress/<name>.log -Wait` on
  PowerShell or `tail -f` on Unix-like shells.
- Report the current step (e.g. 3/7), not a guessed percentage.

## Layout

Layout per folder and module and the quality checks are in `docs/development.md`, imported here
so it is always in context; a change that adds a module updates it there, not here:

@docs/development.md

## Domain rules that are easy to get wrong

Details: `docs/data_pipeline.md` ("Data quirks and how each is handled"), `docs/evaluation.md`
(replay, metrics) and `docs/features.md` (the golden rule).

- **No leakage.** A prediction at time T uses earlier events plus data of this event published
  before T. Mode B at cut-off k uses stages 1..k only. `shift(1)` before rolling/expanding per
  driver; aggregate per (team, event) before shifting team features.
- **Final-state fields are labels.** Entry `status` (`Entry`, `Retired`, `Rejoined`,
  `NonStarter`, a few rarer values) and `results.json` describe the end of the event. When
  replaying to cut-off k, derive running/retired/rejoined from the stage times up to k.
- **API usage:** only through the client module: on-disk cache of the raw JSON, at least 0.5 s
  between requests, one request at a time, a generic User-Agent. No parallel or bulk fetching.
- **Raw data stays untouched.** Special cases (interrupted stages, notional or assessed times,
  rejoined cars, missing start lists or shakedown) are handled and documented in the feature or
  metric that uses them.
- **RC1 detection:** check both `eventClasses[].name` and `group.name`; they are swapped (group
  "RC1", class "Rally1") in 2022 Japan, 2023 Mexico and 2023 Estonia.
- **Retirements:** `results.json` lists classified finishers only. Cars that rejoin (Rally2
  rules) are classified, usually far down; "entries minus results" is not "retired".
- **Stage data:** stage `status` is `Completed`, `Interrupted` or `Cancelled` (one finished 2018
  stage still says `Running`). Stage-time `source` is `Default`, `Notional`, `Assessed` or
  `Rally2`; pace features use `Default` times only. Driving order is (`leg_order`, `number`):
  the number alone is not chronological (2020 Sweden), stage ids are not ordered at all.
- **Penalty times are written afterwards:** a rejoining car (Rally2 rules) gets a time for every
  missed stage (fastest + 7 or + 10 min, source `Rally2` or `Assessed`), entered once it rejoins.
  At a cut-off such a stage counts as missed; the rule lives in `evaluation/replay.py`.
  `stage_results` drops cars that retire for good and keeps cars that will rejoin, so its
  membership is final state too.
- **Start lists are per leg (day):** `startListId` sits on each itinerary leg; one or two legs
  lack one in 11 events (or the body is not an object). Per-car `startDateTime` in
  `splittimes.json` can rebuild the road order.
- **Shakedown:** 1-7 runs per car, take the best; missing for 2021 Monte-Carlo and 2023 Acropolis,
  so the feature allows missing values and mode A does not wait for it forever.
- **Times and text:** use itinerary UTC times, never the event timezone (future events have
  placeholders). Names are correct UTF-8; the repair for double-encoded text runs in the parsed
  tables as a safety net, never in the raw cache.
- **Driver identity:** `driver_id` is per season since 2026 (the API renumbered all people); link
  drivers across events with `driver_key` (normalised name), never with `driver_id`.
- **Regulation eras:** 2018-2021 WRC cars, 2022-2026 Rally1 (hybrid until 2024), 2027 WRC27.
  Car and team features may not transfer across eras.
- `position_score` (`100 x (1 - MAE / ((k^2 - 1) / 3k))`) counts only classified RC1 cars,
  renumbered 1..k, as in F1-Predictor. Other metrics rank non-classified cars last by stage
  reached.
- **Fair comparisons:** compare models and baselines only on identical events and cut-offs, with
  chronological splits. Hyperparameters and model choice are made on validation events
  (<= 2023); the holdout (>= 2024) is for reporting only.

## Git

- Remote: `origin` (github.com/wiebemermans/WRC-Predictor), default branch `main`.
- Before changes, commits or pushes, check the current branch, remote and working tree status;
  preserve the user's existing changes.
- Work on a feature branch with prefix `feat/`, `docs/`, `chore/` or `fix/` and a descriptive name
  (e.g. `feat/api-client`) that fits the full scope, and merge into `main` via a pull request. Do
  not commit on an existing branch with an unsuitable name, and never silently rename or abandon a
  branch. If switching could move or overwrite changes, stop and ask.
- Commit only files that belong to the agreed change, with a concise, descriptive message. Push
  only to the verified remote and branch; do not push to `main` unless the user explicitly asks.
- Put the co-author line of the tool that made the change under every commit, literally:
  - Copilot: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  - Claude: `Co-Authored-By: Claude <noreply@anthropic.com>`; the model name after `Claude`
    (for example `Claude Sonnet 5.5`) is optional
- Never commit secrets, credentials, caches or generated files unless the project deliberately
  versions that output (such as `output/` and the compact parquet history).
- The automation bot (`github-actions[bot]`, workflow `predict.yml`) pushes `output/`,
  `data/tables/` and the two automatic blocks in `README.md` directly to `main`. That is a
  deliberate choice of the user and does not apply to agents. Run `git pull` first before working
  locally on `output/`, `data/tables/` or `README.md`: the bot commits there whenever a rally runs
  or becomes final.
