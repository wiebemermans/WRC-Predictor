# Roadmap: WRC prediction model in Python

Personal project to predict the outcome of WRC rallies. Check off the tasks (`- [x]`) as you progress.

**Three principles**

1. **Measure before you optimize:** baselines and backtest come before the clever model.
2. **No leakage:** every feature, every split and every stage cut-off respects the time order.
3. **Small and working, then extend:** after each phase the project must still run.

**Reference:** this project follows [F1-Predictor](https://github.com/wiebemermans/F1-Predictor):
same stack, walk-forward backtest against simple baselines, position score and automation with
GitHub Actions. Two things are different. A rally has no single prediction moment, so there are
two modes. And there is no maintained open data source, so the data comes from the undocumented
API behind wrc.com.

- **Mode A (pre-event):** the final RC1 order, as soon as the entry list, the start list (road
  order) and the shakedown times are published.
- **Mode B (in-rally):** after each newly completed stage, the final RC1 order again, from the
  current standings, splits and road position.

Out of scope for now: RC2 and other classes, stage-winner prediction, a website (see the backlog).

---

## Overview and planning

The first real deadline is **Rallye Monte-Carlo, 21–24 January 2027**. Phases 0–4 (with baseline
predictions, no model yet) are the minimum for that rally; the models follow during the season.

| Phase | Content | Time | Target |
|---|---|---|---|
| 0-1 | Setup, repo, quality tooling | 1 weekend | 6 December 2026 |
| 2 | API client and fetching data | 1-2 weekends | 20 December 2026 |
| 3 | Baselines, evaluation and stage cut-off replay | 1-2 weekends | 3 January 2027 |
| 4 | Automation with baseline predictions | 1-2 weekends | 17 January 2027 |
| 5 | Go live at Monte-Carlo | race weekend | 21–24 January 2027 |
| 6 | Exploring data | 1 weekend | before Sweden (18 February) |
| 7 | Mode A model | 2 weekends | spring 2027 |
| 8 | Mode B model | 2-3 weekends | spring/summer 2027 |
| 9 | Cleanup and release `v0.1.0` | 1 weekend | summer break 2027 |
| 10 | Extensions: odds and Elo | 2-3 weekends | autumn 2027 |
| 11 | Polish and release `v1.0.0` | 1 weekend | after Saudi Arabia (28 November 2027) |
| – | Tests (ongoing) and backlog | – | – |

**Why this order:** unlike F1-Predictor, automation comes before the model. Baseline
predictions at Monte-Carlo test the whole pipeline and, most importantly, how the API behaves
during a live rally. Nothing about that can be tested before 21 January.

## Target structure of the repo

```text
WRC-Predictor/
├── .github/
│   └── workflows/
│       ├── ci.yml              # tests + linting on every push and pull request
│       └── predict.yml         # hourly Thu-Mon: decide, fetch the current event, predict, score
├── config/
│   └── config.yaml         # seasons, features, chosen models, backtest
├── src/wrc_predictor/
│   ├── data/               # API client, raw JSON cache, parsing, compact parquet, calendar
│   ├── features/           # feature engineering (mode A and mode B)
│   ├── models/             # baselines, models, training, predicting
│   ├── evaluation/         # metrics, position score, backtests, stage cut-off replay
│   ├── cli.py              # `wrc fetch`, `backtest`, `predict`, `evaluate`, `readme`, ...
│   └── config.py, paths.py, output.py
├── tests/                  # offline, with a small recorded API fixture
├── data/                   # raw/ is ignored (JSON cache); compact parquet of finished events is versioned
├── output/
│   ├── predictions/        # {season}-{event}-{stages}.json + latest.json
│   ├── backtests/          # CSVs of backtests and tuning
│   └── prediction_history.json
├── docs/                   # documentation per topic
├── CLAUDE.md               # project context and working rules for LLMs (language, branches, commits, API use)
├── pyproject.toml
├── README.md               # latest prediction and position score (updated by the bot)
└── .gitignore
```

---

## Data source (reference until phase 2 moves it to `docs/`)

Undocumented JSON API behind wrc.com, no key needed. `api.wrc.com` is gone; the current host is
`https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api/`.

| Need | Endpoint |
|---|---|
| Seasons / calendar | `seasons.json`, `season-detail.json?seasonId=` |
| Event, rally id, itinerary id | `events/{eventId}.json` (`rallies[]` with `isMain`) |
| Entries (driver, car, class, status) | `events/{id}/rallies/{rallyId}/entries.json` |
| Final / current overall results | `events/{id}/rallies/{rallyId}/results.json` |
| Legs, stages and their status | `events/{id}/itineraries/{itineraryId}.json` |
| Stage times, overall after stage, splits | `events/{id}/stages/{stageId}/{stagetimes,results,splittimes}.json?rallyId=` |
| Start list (road order), one per leg | `events/{id}/startLists/{startListId}.json` (`startListId` on each itinerary leg) |
| Shakedown | `events/{id}/shakedowntimes.json?shakedownNumber=1` |

WRC season ids: 2018=1, 2019=4, 2020=6, 2021=8, 2022=11, 2023=20, 2024=28, 2025=34, 2026=47,
2027=50 (the same list also contains ERC seasons).

**Coverage** (full survey, 2 December 2026): 112 rounds listed for 2018–2026, 110 with entries,
results, itinerary, stage times and splits (2019 Australia and 2020 Ypres were cancelled). RC1
has 8–16 entries per event (8–11 recently) and 6–14 classified finishers: about 1,100
driver-event rows for mode A and about 2,000 stage cut-offs for mode B. Requests take
0.3–0.9 s; a full backfill with stage times and splits is about 7,800 requests, 1.5–2 h at
0.5 s spacing.

**Live behaviour:** most likely live (each response is fetched upstream and cached for 30 s,
`Cache-Control: max-age=30` and `x-results-fetched`; the data model has live statuses). Not
verified: how fast a stage appears, provisional times, when `publishedStatus` flips. Phase 4
logs this and phase 5 measures it.

**Rules for using the API:** a single client module, on-disk cache of the raw JSON, ≥ 0.5 s
between requests, one request at a time, generic User-Agent, personal non-commercial use. No
terms of service found.

---

## Phase 0: Setup and repo skeleton (±2 hours)

**Goal:** an empty but professional base on GitHub.

- [x] Repo on GitHub (`WRC-Predictor`), cloned locally
- [x] MIT license, `.gitignore` for this project (raw cache, models, `PLAN.md` local only)
- [x] README with purpose, data source, status and the two automatic blocks (empty for now)
- [x] `CLAUDE.md` with the project context and the working rules for LLMs
- [x] This roadmap
- [x] Initialize the project in the repo root (`--name`, not a path, so uv creates no subfolder):

  ```powershell
  uv init --package --name wrc-predictor
  uv add httpx pydantic pandas numpy pyarrow scikit-learn xgboost pyyaml typer
  uv add --dev pytest pytest-cov ruff pre-commit
  ```

- [x] Folder structure (see "Target structure") with an empty `__init__.py` in every package folder; `.gitkeep` in `data/` and `output/` (`config/` and `.github/workflows/` follow in phases 2 and 1, when they get content)
- [x] Console script `wrc = "wrc_predictor.cli:app"` with a placeholder command (`wrc version`), covered by `tests/test_cli.py`
- [x] **Documentation updated:** development environment, project layout and quality commands in [`docs/development.md`](docs/development.md); `CLAUDE.md` imports it instead of its own layout block.

**Done when:** `uv run wrc --help` works and the repo is on GitHub.

---

## Phase 1: Quality tooling (±1 hour)

**Goal:** automatic checks from the start.

- [x] Ruff in `pyproject.toml` (line length 100, rules E/F/I/UP/B); `uv run ruff check .` and `uv run ruff format .`
- [x] `.pre-commit-config.yaml` with ruff, then `uv run pre-commit install`
- [x] Coverage config (`branch = true`, `fail_under = 90`) from the first real module on
- [x] CI workflow `.github/workflows/ci.yml`: `uv sync --locked`, `ruff check`, `ruff format --check` and `pytest --cov` on every push and pull request
- [x] CI badge in the README
- [x] **Documentation updated:** test, lint, format, pre-commit and CI in `docs/development.md`.

**Done when:** you see a green check mark in GitHub Actions.

---

## Phase 2: API client and fetching data (±1-2 weekends)

**Goal:** a local, cached dataset of all WRC events 2018–2026, and the same code path for a
single live event.

- [ ] Branch `feat/fetch-data`
- [ ] `WrcClient` (`httpx`): one request at a time, ≥ 0.5 s pause, retry on 429/5xx with backoff, generic User-Agent, timeout; raw JSON cache on disk in `data/raw/` (finished events never refetched, the current event always refetched)
- [ ] Parse functions per endpoint into tables with `pydantic` validation: events, entries, results, stages (from the itinerary), stage times, overall after stage, splits, start lists, shakedown
- [ ] Handle the known quirks, each with a test:
  - RC1 detection via `eventClasses` **or** `group` (swapped in 2022 Japan and 2023 Mexico)
  - start lists per leg; missing for 2018 Sweden, 2021 Monte-Carlo and 2023 Estonia, so road order per stage from `startDateTime` in `splittimes.json`
  - shakedown: 1–4 runs per car (best run); missing for 2021 Monte-Carlo and 2023 Acropolis
  - stage `status` (`Completed`, `Interrupted`, `Cancelled`, a stale `Running`) and stage-time `source` (`Default`, `Notional`, `Assessed`, `Rally2`) kept as columns, not filtered away
  - entry `status` (`Entry`, `Retired`, `Rejoined`, `NonStarter`) kept, but flagged as a label
  - double-encoded UTF-8 names repaired in the parsed tables, never in the raw cache
  - itinerary UTC times as the only clock; future events have placeholder timezones
  - surfaces: own mapping per event (blank for some 2018/2020 events and for 2027 so far)
- [ ] Calendar from `season-detail`; check it against the official calendar (the API lists 13 rounds for 2026)
- [ ] Backfill 2018–2026 (~2 h) to compact parquet in `data/tables/` (paused after 2018 and part of 2019; resume with `uv run wrc fetch --start 2019 --end 2026`)
- [ ] **Open decision (come back to this soon, at the latest before phase 4):** where the tables in `data/tables/` live. They are not committed for now. Options: commit them to `main` (~14 MB, ~1,000 small files, grows ~125 kB per rally), a separate `data` branch, or a zip attached to a GitHub Release that the bot downloads. The phase 4 bot needs the history without a 2-hour refetch, and the Actions cache is evicted after 7 days unused (the winter break is longer).
- [x] A permanent server error on one stage's split times (2018 Portugal SS1 returns HTTP 500 every time) no longer blocks the event: it is stored without those splits and a warning is logged
- [ ] CLI: `wrc fetch --start 2018 --end 2026` (skip finished seasons, refresh the current one) and `wrc fetch --event {id}`
- [ ] `config.py` with `config/config.yaml` (seasons, API pause, paths); validation rejects unknown keys
- [ ] Small recorded fixture (one complete event, trimmed) in `tests/fixtures/`; all tests offline
- [ ] Merged into `main`
- [ ] **Documentation updated:** client, cache, rules for using the API, endpoints and quirks in `docs/data_pipeline.md`; tables, columns and which columns are labels in `docs/data_schema.md`. The "Data source" section of this roadmap then only links there.

**Done when:** `uv run wrc fetch` delivers parquet for all events since 2018 and the tests pass.

---

## Phase 3: Baselines, evaluation and stage cut-off replay (±1-2 weekends)

**Goal:** define how success is measured, for both modes, before any model exists. This is the
most important phase.

**Prediction moments and data contract**

- Mode A: after the entry list and the start list are published (shakedown when available),
  before the first stage starts.
- Mode B at cut-off k: after stage k is completed. Only stages 1..k, the start lists published
  by then and earlier events may be used.
- Entry `status`, `results.json` and everything after cut-off k are labels. Retired, rejoined and
  running at cut-off k are derived from the stage times up to k.

**Target and metrics** (`evaluation/metrics.py`), per event and cut-off:

- Target: classified final order of RC1; for metrics other than the position score,
  non-classified cars are ranked last by stage reached
- MAE, Spearman, winner correct, podium overlap
- Position score `100 × (1 − MAE / MAE_random)` with `MAE_random = (k² − 1) / (3k)`, only on
  classified cars, renumbered 1..k (definition as in F1-Predictor); empty when k < 2

**Baselines** (`models/baselines.py`), all with `fit(train_df)` and `predict(event_df)` returning
unique ranks 1..n:

- Mode A: championship standing before the event, result of the previous edition of the event, shakedown order
- Mode B: current overall order after cut-off k (expected to be very strong late in a rally)

**Walk-forward backtest** (`evaluation/backtest.py`): every event is predicted with only earlier
events as training; the first events are training history only. Validation ≤ 2023, holdout
≥ 2024. For mode B, every historical rally is replayed and cut after every stage.

- [ ] Prediction moments and leakage rules recorded
- [ ] Metrics and position score implemented and checked by hand on a small example
- [ ] Stage cut-off replay: state after stage k (positions, gaps, retired/rejoined) from stage data only, with a test that changing stage k+1 does not change the state at k
- [ ] Mode A and mode B baselines implemented; championship standing strictly from before the event
- [ ] `wrc backtest --suite baselines` → `output/backtests/backtest_baselines.csv`
- [ ] **Documentation updated:** prediction moments, metrics, tie-breaks, replay, backtest protocol and the baseline scores in `docs/evaluation.md`.

**Done when:** you have reproducible baseline scores for mode A and for every cut-off of mode B,
on the same events and with the same rules.

---

## Phase 4: Automation with baseline predictions (±1-2 weekends)

**Goal:** the project runs itself during a rally, with the baselines as "model".

`wrc predict --next` decides what to do:

1. Read the calendar and find the event that is running or next.
2. Not in the window (before shakedown or well after the finish, by itinerary UTC times)? Exit 0, "nothing to do".
3. Fetch only that event and log the stage statuses, `publishedStatus` values and `x-results-fetched` timestamps it saw.
4. First run: if entries and start list are published and no prediction exists yet, write the mode A prediction. Wait for shakedown times; if none have appeared by the start of the first stage, predict without them.
5. Updates: if more stages are completed than in the latest prediction, write a mode B prediction for that cut-off; otherwise exit 0 without changes.
6. After the finish: fetch the final results, score all predictions of the event (`wrc evaluate`) and update the README (`wrc readme`).

- [ ] `wrc predict --next`, `wrc evaluate`, `wrc readme` with the decision logic above
- [ ] Output keyed by `(season, event, stages_completed)`: `output/predictions/{season}-{event}-{stages}.json` + `latest.json`; JSON with `schema_version`, `generated_at`, mode, cut-off, model name and the predicted order
- [ ] README blocks "Latest prediction" and "Prediction scores", only rewritten when they change
- [ ] `predict.yml`: cron `17 * * * 0,1,4,5,6` (hourly Thu–Mon at an odd minute) plus `workflow_dispatch`; `concurrency` group, short timeout, `contents: write` only; commit only when a file changes
- [ ] Dry runs on replayed events: a fake clock walks through a recorded rally, and every expected prediction and "nothing to do" appears exactly once
- [ ] Remember: scheduled runs can be delayed or silently dropped (the next run catches up), they only run on the default branch, and they are disabled after 60 days without activity. The winter break is longer than that, so re-enable with `gh workflow enable predict.yml` if needed
- [ ] **Documentation updated:** triggers, schedule, decision logic, permissions, generated files, manual runs and troubleshooting in `docs/automation.md`; CLI and JSON contract in `docs/usage.md`.

**Done when:** a dry run over a replayed rally produces the expected predictions and scores, and
the workflow runs green on `main`.

---

## Phase 5: Go live at Monte-Carlo (21–24 January 2027)

**Goal:** the first real rally, with baseline predictions, and finding out what the live API
does differently.

- [ ] Before the rally: check the final 2027 sporting regulations (road order, a possible qualifying stage) and the 2027 entry list (does RC1 detection still work with WRC27 cars?)
- [ ] Follow the first runs; start manually if scheduled runs are dropped
- [ ] Measure from the logs: when start lists are published, how fast a stage appears after the last car, whether times are provisional first
- [ ] Fix what differs; if updates turn out to arrive only per day, mode B updates per leg instead of per stage
- [ ] Monte-Carlo predictions scored and in the README
- [ ] **Documentation updated:** live behaviour in `docs/data_pipeline.md`, fixes in `docs/automation.md`.

**Done when:** mode A and mode B predictions of Monte-Carlo are committed by the bot and scored.

---

## Phase 6: Exploring data (±1 weekend)

**Goal:** understand the data before building features.

- [ ] Data quality per season: missing start lists, shakedown, surfaces, interrupted stages
- [ ] How often the leader after stage k wins, by k, share of distance driven and gap
- [ ] Road-order effect per surface (gravel sweeping vs. tarmac)
- [ ] Shakedown rank vs. result; championship standing vs. result
- [ ] Retirement rates per driver, team, event and era
- [ ] Is event history useful, or too sparse (one edition per year)?
- [ ] **Documentation updated:** method and findings in `docs/exploration.md`.

**Done when:** you can explain where the signal is and where the noise is, for both modes.

---

## Phase 7: Mode A model (±2 weekends)

**Goal:** a pre-event model that tries to beat the mode A baselines.

- [ ] Features one group at a time, each measured in the backtest: driver form, team form (per era), form per surface, event history (with shrinkage), championship position, road position, shakedown rank (with missing values), retirement rate
- [ ] Leakage test: changing the result of event N does not change its features
- [ ] Experiment log (feature, backtest score, conclusion) in `output/backtests/backtest_features.csv`
- [ ] Ridge first, then XGBoost regressor and ranker; small, conservative parameters (~1,100 rows)
- [ ] Tune on validation events (≤ 2023), report on the holdout (≥ 2024); no `subsample`
- [ ] Consider weighting recent seasons more (WRC27 is a new era)
- [ ] Replace the mode A baseline in `wrc predict` by the chosen model
- [ ] **Documentation updated:** features in `docs/features.md`, models, tuning and comparison with the baselines in `docs/model.md`.

**Done when:** a fair comparison with the baselines exists. Not better yet? That is normal; back to the features.

---

## Phase 8: Mode B model (±2-3 weekends)

**Goal:** an in-rally model that tries to beat "the current order".

- [ ] Features at cut-off k: current position, gap to leader and to the cars around, distance and stages remaining (from the itinerary), stage wins, recent pace (`Default` times only), splits, road position for the next leg, retired/rejoined at k, plus the mode A features
- [ ] Leakage test: changing stage k+1 does not change the features at k
- [ ] One model with `stages_completed` (or share of distance) as a feature first; one model per cut-off only if that clearly helps
- [ ] Backtest per cut-off and per leg against the current-order baseline
- [ ] Replace the mode B baseline in `wrc predict` by the chosen model
- [ ] **Documentation updated:** features, results per cut-off and limitations in `docs/features.md` and `docs/model.md`.

**Done when:** you know for which part of a rally the model adds something over the current order, and the automation uses it only there.

---

## Phase 9: Cleanup and release `v0.1.0` (±1 weekend)

- [ ] Remove dead code and unused dependencies (e.g. `uvx vulture`, `uvx deptry`)
- [ ] One place for the current results (`docs/model.md`); other docs link to it
- [ ] Check that README, `CLAUDE.md` and the docs match the code; no dead links
- [ ] Release/tag `v0.1.0`: "the pipeline works from data to automatic prediction during a rally"

---

## Phase 10: Extensions: odds and Elo (±2-3 weekends)

- [ ] Odds per car (win, podium) via Monte Carlo simulation, with a retirement chance and a fixed seed; calibration measured in the backtest (Brier score, reliability table)
- [ ] Elo rating per driver (optionally per surface), with only the rating from before the event as a feature; K-factor chosen on validation events
- [ ] Both as new JSON fields (adding does not require a new `schema_version`)
- [ ] **Documentation updated:** method, calibration, parameters and results in `docs/model.md` and `docs/usage.md`.

---

## Phase 11: Polish and release `v1.0.0` (±1 weekend)

- [ ] README: what it does, the backtest results (summary with a link to `docs/model.md`), installation and usage, methodology, limitations
- [ ] Badges for Python version and license; description and topics on GitHub (`wrc`, `rally`, `machine-learning`, `xgboost`)
- [ ] Honestly state what the model does not know (punctures, crashes, weather, road-order luck)
- [ ] Release/tag `v1.0.0`

---

## Tests (ongoing)

- [ ] Unit tests for the client (retries, pause, cache), parsing and every quirk, metrics, baselines and features
- [ ] Leakage tests on three levels: features, stage cut-off replay and backtest/prediction
- [ ] Contract test for every predictor: unique ranks 1..n, same index, same prediction without label columns
- [ ] Integration test: the recorded fixture through the whole CLI, with a guard that fails if the repo output changes
- [ ] Coverage ≥ 90% (branch), shown in the CI summary
- [ ] **Documentation updated:** overview per test file and rules for new tests in `docs/testing.md`.

---

## Backlog (optional, no fixed order)

- [ ] RC2 as a second class (bigger field, more data per event)
- [ ] Stage-winner prediction
- [ ] Power Stage and championship points simulation
- [ ] Weather (e.g. Open-Meteo, free) as a feature, especially for Monte-Carlo and Sweden
- [ ] A static website reading only the JSON in `output/`, as in F1-Predictor phase 13
- [ ] Model comparison: LightGBM, CatBoost

---

## Pitfalls to remember

- **Data leakage:** final-state fields (entry `status`, `results.json`) look harmless but are labels. Replay cut-offs from stage data only.
- **Little data:** about 13 events per season and ~10 RC1 cars per event. Keep models small and expect modest gains.
- **Rule changes:** Rally1 in 2022, hybrid removed in 2025, WRC27 cars in 2027, and possible road-order changes. Old seasons may matter less.
- **Noise:** punctures, crashes, weather and road position decide many rallies. A model that only slightly beats the current order is already a good result.
- **An undocumented API:** it can change or disappear without notice. Keep the raw cache and the parquet history, keep the client in one module, and fail loudly on unexpected shapes.
- **Scheduled workflows** are not guaranteed: runs can be late or dropped, so every run must be able to catch up on its own.
