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
│       └── predict.yml         # hourly: fetch, decide, predict, score, update the README, commit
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
│   ├── predictions/        # {season}-{round}-{stages}.json + latest.json
│   ├── backtests/          # CSVs of backtests and tuning
│   └── prediction_history.json
├── docs/                   # documentation per topic
├── CLAUDE.md               # project context and working rules for LLMs (language, branches, commits, API use)
├── pyproject.toml
├── README.md               # latest prediction and position score (updated by the bot)
└── .gitignore
```

---

## Data source

Undocumented JSON API behind wrc.com, no key needed. Endpoints, season ids, coverage, rules for
using the API, known data quirks and live behaviour are in
[`docs/data_pipeline.md`](docs/data_pipeline.md); the tables and columns are in
[`docs/data_schema.md`](docs/data_schema.md).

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

- [x] Branch `feat/fetch-data`
- [x] `WrcClient` (`httpx`): one request at a time, ≥ 0.5 s pause, retry on 429/5xx with backoff, generic User-Agent, timeout; raw JSON cache on disk in `data/raw/` (finished events never refetched, the current event always refetched)
- [x] Parse functions per endpoint into tables with `pydantic` validation: events, entries, results, stages (from the itinerary), stage times, overall after stage, splits, start lists, shakedown
- [x] Handle the known quirks, each with a test:
  - RC1 detection via `eventClasses` **or** `group` (swapped in 2022 Japan, 2023 Mexico and 2023 Estonia)
  - start lists per leg; one or two legs lack a start list in 11 of 111 events (a missing one can also be a non-object body), so road order per stage from `startDateTime` in `splittimes.json`
  - shakedown: 1–4 runs per car (best run); missing for 2021 Monte-Carlo and 2023 Acropolis
  - stage `status` (`Completed`, `Interrupted`, `Cancelled`, a stale `Running`) and stage-time `source` (`Default`, `Notional`, `Assessed`, `Rally2`) kept as columns, not filtered away
  - entry `status` (`Entry`, `Retired`, `Rejoined`, `NonStarter` and a few rarer values) kept, but flagged as a label
  - no double-encoded text found in 2018–2026; the repair stays in the parsed tables as a safety net, never in the raw cache
  - itinerary UTC times as the only clock; future events have placeholder timezones
  - surfaces: own mapping per event (blank for some 2018/2020 events and for 2027 so far)
- [x] Calendar from `season-detail`; check it against the official calendar (the API lists 13 rounds for 2026, which is correct)
- [x] Backfill 2018–2026 (~2 h) to compact parquet in `data/tables/`
- [x] Decided (3 December 2026): the tables in `data/tables/` are committed to `main` (~14 MB, grows ~125 kB per rally). The reasons and the alternatives that were considered are in [Why the tables are committed](docs/data_pipeline.md#why-the-tables-are-committed).
- [x] A permanent server error on one stage's split times (2018 Portugal SS1 returns HTTP 500 every time) no longer blocks the event: it is stored without those splits and a warning is logged
- [x] CLI: `wrc fetch --start 2018 --end 2026` (skip finished seasons, refresh the current one) and `wrc fetch --event {id}`
- [x] `config.py` with `config/config.yaml` (seasons, API pause, paths); validation rejects unknown keys
- [x] Small recorded fixture (one complete event, trimmed) in `tests/fixtures/`; all tests offline
- [x] Merged into `main`
- [x] **Documentation updated:** client, cache, rules for using the API, endpoints and quirks in `docs/data_pipeline.md`; tables, columns and which columns are labels in `docs/data_schema.md`. The "Data source" section of this roadmap then only links there.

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

- [x] Branch `feat/baselines-backtest`
- [x] Prediction moments and leakage rules recorded
- [x] Metrics and position score implemented and checked by hand on a small example
- [x] Stage cut-off replay: state after stage k (positions, gaps, retired/rejoined) from stage data only, with a test that changing stage k+1 does not change the state at k
- [x] Mode A and mode B baselines implemented; championship standing strictly from before the event (plus an entry-list baseline, decided 3 December 2026)
- [x] `wrc backtest --suite baselines` → `output/backtests/backtest_baselines.csv` (+ `backtest_baselines_summary.csv`)
- [x] Decided (3 December 2026): championship points with one table for every season (25-18-15-12-10-8-6-4-2-1 on the RC1-only final order plus 5-4-3-2-1 on the Power Stage; to be revisited if a season's real system matters), 2019 as the first scored season (2018 is history only), and an extra mode A baseline on the published entry-list order. Details in [`docs/evaluation.md`](docs/evaluation.md).
- [x] Merged into `main`
- [x] **Documentation updated:** prediction moments, metrics, tie-breaks, replay, backtest protocol and the baseline scores in `docs/evaluation.md`.

**Done when:** you have reproducible baseline scores for mode A and for every cut-off of mode B,
on the same events and with the same rules.

---

## Phase 4: Automation with baseline predictions (±1-2 weekends)

**Goal:** the project runs itself during a rally, with the baselines as "model".

`wrc predict --next` decides what to do:

1. Read the calendar and find the event that is running or next.
2. Not in the window (from 00:00 UTC on the day before the start date until the event is final, 00:00 UTC two days after the finish date)? Exit 0, "nothing to do".
3. Fetch only that event and log the stage statuses, `publishedStatus` values and `x-results-fetched` timestamps it saw.
4. Mode A: recompute it on every run until the first stage's planned start and rewrite it only when its content changes (late start list or shakedown news); from the planned start on it is frozen. If none exists when the first stage has started, write it once as long as no stage is completed; once a stage is completed, skip a missing mode A with a warning. Shakedown times are not waited for.
5. Updates: if more stages are completed than in the latest prediction, write a mode B prediction for that cut-off; otherwise exit 0 without changes.
6. Once the event is final: `wrc fetch` stores it with the final results, `wrc evaluate` scores all predictions of the event and `wrc readme` updates the README.

- [x] Branch `feat/automation`
- [x] `wrc predict --next`, `wrc evaluate`, `wrc readme` with the decision logic above
- [x] Output keyed by `(season, round, stages_completed)`: `output/predictions/{season}-{round:02d}-{stages:02d}.json` (`00` is mode A) + `latest.json`, the event id inside the JSON; JSON with `schema_version`, `generated_at`, mode, cut-off, model name and the predicted order
- [x] README blocks "Latest prediction" and "Prediction scores", only rewritten when they change
- [x] `predict.yml`: cron `17 * * * *` (hourly, every day, at an odd minute; not Thursday to Monday only: 3 of 111 events start on a Wednesday, 2025 Saudi Arabia ran SS1 on Wednesday 17:35 UTC, and an event is final on Tuesday 00:00 UTC, when it can be stored and scored) plus `workflow_dispatch`; `concurrency` group, short timeout, `contents: write` only; commit only when a file changes
- [x] Dry runs on replayed events: a fake clock walks through a recorded rally, and every expected prediction and "nothing to do" appears exactly once
- [x] Remember: scheduled runs can be delayed or silently dropped (the next run catches up), they only run on the default branch, and they are disabled after 60 days without activity. The winter break is longer than that, so re-enable with `gh workflow enable predict.yml` if needed (documented in [`docs/automation.md`](docs/automation.md#points-of-attention))
- [x] Decided (3 December 2026): (1) the bot commits `data/tables/` (newly final events and the current season's calendar, written by `wrc fetch`) together with `output/` and the two README blocks, directly to `main`; (2) the schedule is hourly every day; (3) mode A is recomputed on every run until the first stage's planned start, rewritten only when its content changes, then frozen; if none exists when the first stage has started it is written once as long as no stage is completed, otherwise skipped with a warning; (4) the raw API responses of every run are uploaded as an artifact (`raw-api-responses-<attempt>`, 30 days) so that phase 5 can measure the live behaviour; (5) file names `output/predictions/{season}-{round:02d}-{stages:02d}.json` plus `latest.json`, the event id inside the JSON; (6) live models: mode A `championship` (the best position score of the mode A baselines in validation and holdout), mode B `current_order`, set in `predict.*` in the config. Details in [`docs/automation.md`](docs/automation.md) and [`docs/usage.md`](docs/usage.md).
- [x] Merged into `main`
- [x] **Documentation updated:** triggers, schedule, decision logic, permissions, generated files, manual runs and troubleshooting in `docs/automation.md`; CLI and JSON contract in `docs/usage.md`.

**Done when:** a dry run over a replayed rally produces the expected predictions and scores, and
the workflow runs green on `main`.

---

## Phase 5: Go live at Monte-Carlo (21–24 January 2027)

**Goal:** the first real rally, with baseline predictions, and finding out what the live API
does differently.

- [ ] Before the rally: check the final 2027 sporting regulations (road order, a possible qualifying stage) and the 2027 entry list (does RC1 detection still work with WRC27 cars?), and that the 2027 drivers still match 2026 by `driver_key` (the API renumbers people per season; the championship baseline of round 1 depends on it)
- [ ] Before the rally: decide how to get more runs during a rally. GitHub started only about three of the 24 hourly scheduled runs a day in December 2026, which leaves most stages without a mode B prediction; the options (the workflow restarts itself, an online cron service, or accept the gaps) are in [`docs/automation.md`](docs/automation.md#sparse-scheduled-runs-open-decision)
- [ ] Follow the first runs; start manually if scheduled runs are dropped
- [ ] Measure from the logs: when start lists are published, how fast a stage appears after the last car, whether times are provisional first
- [ ] Fix what differs; if updates turn out to arrive only per day, mode B updates per leg instead of per stage
- [ ] Monte-Carlo predictions scored and in the README
- [ ] **Documentation updated:** live behaviour in `docs/data_pipeline.md`, fixes in `docs/automation.md`.
- [ ] **Next, right after this phase:** phase 7 part 3, the switch of mode A in `wrc predict` from the championship baseline to the model `ridge_a100_kept_h2`. The full checklist is in [`docs/model.md`, "Part 3: the checklist"](docs/model.md#part-3-the-checklist).

**Done when:** mode A and mode B predictions of Monte-Carlo are committed by the bot and scored.

---

## Phase 6: Exploring data (±1 weekend)

**Goal:** understand the data before building features.

- [x] Data quality per season: missing start lists, shakedown, surfaces, interrupted stages
- [x] How often the leader after stage k wins, by k, share of distance driven and gap
- [x] Road-order effect per surface (gravel sweeping vs. tarmac)
- [x] Shakedown rank vs. result; championship standing vs. result
- [x] Retirement rates per driver, team, event and era
- [x] Is event history useful, or too sparse (one edition per year)?
- [x] Decided (4 December 2026): the analyses use the validation seasons only: 2018-2023 for the leader, road order, retirements and event history, 2019-2023 for the mode A signals (the championship needs a previous season) and all stored seasons for the data quality, which describes the data and uses no labels. The 2024+ holdout stays unseen, so these conclusions do not change when 2027 rallies are stored. The code is the package `src/wrc_predictor/exploration/` (`wrc explore`, 14 aggregated CSVs in `output/exploration/`); the findings are written by hand in `docs/exploration.md`, with a dated snapshot of the CSVs.
- [x] Headline findings (snapshot 4 December 2026): the leader after stage k wins about 20% in the first tenth of the distance and about 90% in the last two tenths; the four mode A baselines are within each other's noise (championship Spearman 0.39); retirements differ between rallies at binomial level, and on gravel the first three on the road lose about 0.3 percentage points of pace against the last three. See [`docs/exploration.md`](docs/exploration.md).
- [x] **Documentation updated:** method and findings in `docs/exploration.md`.

**Done when:** you can explain where the signal is and where the noise is, for both modes.

---

## Phase 7: Mode A model (±2 weekends)

**Goal:** a pre-event model that tries to beat the mode A baselines.

- [x] Features one group at a time, each measured in the backtest: driver form, team form (per era), form per surface, event history (with shrinkage), championship position, road position, shakedown rank (with missing values), retirement rate
  - Decided (6 December 2026): the experiment log scores the 58 validation events (2019-2023) only, so the holdout stays unseen; groups are added one at a time to the championship base, with Ridge (alpha 1) as the measuring instrument and the position score as the selection metric; both labels (classified-only and all cars) are measured and the better goes on; a group is kept when it raises the validation position score at all (> 0), a lenient screen because the tuning (part 2) still compares the base, the kept and all feature sets; feature settings live in code (`FeatureConfig`), not in `config.yaml`. The road-order and pace definitions were amended after a leakage review: the first leg's start list counts only when that leg has a normal special stage, and a stage is a pace incident when it is more than 10 points slower than the car's own median stage pace. Method and groups: `docs/features.md`.
- [x] Leakage test: changing the result of event N does not change its features
- [x] Experiment log (feature, backtest score, conclusion) in `output/backtests/backtest_features.csv`
- [x] Ridge first, then XGBoost regressor and ranker; small, conservative parameters (~1,100 rows)
- [x] Tune on validation events (≤ 2023), report on the holdout (≥ 2024); no `subsample`
  - Decided (6 December 2026): the selection metric is the validation position score with the one-standard-error rule (the simplest configuration within one paired standard error of the best, per family and for the final family), fixed before any tuning result was seen; the choice was committed and pushed before the holdout was scored once. Result: final model `ridge_a100_kept_h2`, position score 33.0 on validation and 33.1 on the holdout against 27.0 and 26.8 for the championship baseline (holdout +6.4, SE 2.9). See `docs/model.md`.
- [x] Consider weighting recent seasons more (WRC27 is a new era): a half-life of 2 seasons was a tuning option and is in the final model
- [ ] Replace the mode A baseline in `wrc predict` by the chosen model
  - Decided (6 December 2026): part 3, a separate pull request after Rallye Monte-Carlo 2027 (21-24 January), because the bar is met (the final model's validation position score is above the championship baseline's). Open; the checklist (preconditions, code, tests, switch, docs) is in [`docs/model.md`, "Part 3: the checklist"](docs/model.md#part-3-the-checklist).
- [x] **Documentation updated:** features in `docs/features.md`, models, tuning and comparison with the baselines in `docs/model.md`.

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
