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

The data source (endpoints, rules, quirks) is in [`docs/data_pipeline.md`](docs/data_pipeline.md)
and [`docs/data_schema.md`](docs/data_schema.md). The repository layout is in
[`docs/development.md`](docs/development.md); the docs index is [`docs/README.md`](docs/README.md).

---

## Overview and planning

The first real deadline is **Rallye Monte-Carlo, 21–24 January 2027**. Phases 0–4 (with baseline
predictions, no model yet) are the minimum for that rally; the models follow during the season.
Unlike F1-Predictor, automation comes before the model: baseline predictions at Monte-Carlo test
the whole pipeline and, most importantly, how the API behaves during a live rally.

| Phase | Content | Status | Target | Owning doc |
|---|---|---|---|---|
| 0 | Setup, repo skeleton | done | 6 December 2026 | [development.md](docs/development.md) |
| 1 | Quality tooling: Ruff, coverage, pre-commit, CI | done | 6 December 2026 | [development.md](docs/development.md) |
| 2 | API client, raw cache, compact tables 2018–2026 | done | 20 December 2026 | [data_pipeline.md](docs/data_pipeline.md), [data_schema.md](docs/data_schema.md) |
| 3 | Baselines, metrics, stage cut-off replay, walk-forward backtest | done | 3 January 2027 | [evaluation.md](docs/evaluation.md) |
| 4 | Automation with baseline predictions (`predict.yml`) | done | 17 January 2027 | [automation.md](docs/automation.md), [usage.md](docs/usage.md) |
| 5 | Go live at Monte-Carlo | open | 21–24 January 2027 | – |
| 6 | Exploring data | done | before Sweden (18 February) | [exploration.md](docs/exploration.md) |
| 7 | Mode A model | done except part 3 | spring 2027 | [features.md](docs/features.md), [model.md](docs/model.md) |
| 8 | Mode B model | done except the live switch | spring/summer 2027 | [mode_b.md](docs/mode_b.md) |
| 9 | Cleanup and release `v0.1.0` | open | summer break 2027 | – |
| 10 | Extensions: odds and Elo | open | autumn 2027 | – |
| 11 | Polish and release `v1.0.0` | open | after Saudi Arabia (28 November 2027) | – |
| – | Tests (ongoing) and backlog | open | – | – |

---

## Done phases

Their checklists and decisions are in the owning docs above.

- **Phase 0:** repo, MIT licence, README with the two automatic blocks, `CLAUDE.md`, the
  `uv` package with the `wrc` console script.
- **Phase 1:** Ruff, coverage (`fail_under = 90`), pre-commit, CI workflow and badge.
- **Phase 2:** `WrcClient` with raw JSON cache, parse functions, the known data quirks, the
  calendar, the 2018–2026 backfill to `data/tables/`, `wrc fetch`, `config.py`, the recorded
  fixture. The tables are committed to `main` on purpose.
- **Phase 3:** prediction moments and leakage rules, metrics and position score, stage cut-off
  replay, the baselines of both modes, `wrc backtest` (validation ≤ 2023, holdout ≥ 2024).
- **Phase 4:** `wrc predict --next`, `wrc evaluate`, `wrc readme` and the hourly `predict.yml`
  that commits to `main`; dry runs on replayed events.
- **Phase 6:** `wrc explore` (14 CSVs, validation seasons only) and the findings in
  `docs/exploration.md`: where the signal and the noise are, for both modes.

---

## Phase 5: Go live at Monte-Carlo (21–24 January 2027)

**Goal:** the first real rally, with baseline predictions, and finding out what the live API
does differently.

- [x] Before the rally: checked the 2027 sporting regulations and what the API shows for 2027 (15 December 2026): the class is still RC1/Rally1 (kit cars included), no qualifying stage, road order mostly as before; details in [`docs/data_pipeline.md`](docs/data_pipeline.md#the-2027-season-checked-15-december-2026)
- [ ] When the Monte-Carlo entry list is out (expected 4-8 January 2027): check that RC1 detection accepts the 2027 cars (WRC27 and kit cars) and that the 2027 drivers match earlier seasons by `driver_key` (the API renumbers people per season; the championship baseline of round 1 depends on it)
- [x] Before the rally: decided how to get more runs during a rally (GitHub started only about three of the 24 hourly scheduled runs a day in December 2026). A timer on a home server starts the runs via `workflow_dispatch`, every quarter of an hour around a rally, with GitHub's cron as the fallback; see [`docs/automation.md`](docs/automation.md#sparse-scheduled-runs)
- [ ] Follow the first runs; start manually if the home server does not
- [ ] Measure from the logs: when start lists are published, how fast a stage appears after the last car, whether times are provisional first
- [ ] Fix what differs; if updates turn out to arrive only per day, mode B updates per leg instead of per stage
- [ ] Monte-Carlo predictions scored and in the README
- [ ] **Documentation updated:** live behaviour in `docs/data_pipeline.md`, fixes in `docs/automation.md`.
- [ ] **Next, right after this phase:** phase 7 part 3 (below).

**Done when:** mode A and mode B predictions of Monte-Carlo are committed by the bot and scored.

---

## Phase 7: Mode A model (part 3 open)

Parts 1 and 2 are done: the features and the experiment log (`docs/features.md`), the models,
the tuning and the holdout comparison (`docs/model.md`). The final model is `ridge_a100_kept_h2`:
position score 33.0 on validation and 33.1 on the holdout against 27.0 and 26.8 for the
championship baseline.

- [ ] Part 3: replace the mode A baseline in `wrc predict` by the chosen model, in a separate pull
  request after Rallye Monte-Carlo 2027 (the bar, a validation position score above the
  championship baseline's, is met). The checklist (preconditions, code, tests, switch, docs) is in
  [`docs/model.md`, "Part 3: the checklist"](docs/model.md#part-3-the-checklist).

---

## Phase 8: Mode B model (±2-3 weekends)

**Goal:** an in-rally model that tries to beat "the current order".

- [x] Parallel backtests first, as in F1-Predictor: a `workers` argument for `run_backtest` that splits the predictors over a process pool (each model's backtest is independent, XGBoost already runs with `n_jobs: 1`), exposed as a CLI option or config key for `wrc tune` and `wrc backtest`; a test that 1 and several workers give identical results, so `model_tuning.csv` does not change. Mode B backtests every cut-off, so this pays off here most
- [x] Features at cut-off k: current position, gap to leader and to the cars around, share of the distance remaining (from the itinerary), stage wins, recent pace (`Default` times only), rejoined and stages missed, plus the order the mode A model predicted. Left out for now (decision of 25 December 2026): splits and the road position for the next leg
- [x] Leakage test: changing stage k+1 does not change the features at k
- [x] One model with the share of the distance as a feature: Ridge on the correction to the current order
- [x] Backtest per cut-off against the current-order baseline, reported per quarter of the distance instead of per leg
- [ ] Replace the mode B baseline in `wrc predict` by the chosen model, in the first quarter of the distance only; after part 3 of phase 7 (steps in [`docs/mode_b.md`](docs/mode_b.md#going-live))
- [x] **Documentation updated:** features, results per quarter of the distance and limitations in [`docs/mode_b.md`](docs/mode_b.md).

**Done when:** you know for which part of a rally the model adds something over the current order, and the automation uses it only there.

---

## Phase 9: Cleanup and release `v0.1.0` (±1 weekend)

- [x] Remove dead code and unused dependencies (e.g. `uvx vulture`, `uvx deptry`): checked 25 December 2026, nothing to remove
- [ ] One place for the current results (`docs/model.md`); other docs link to it
- [ ] Check that README, `CLAUDE.md` and the docs match the code; no dead links
- [ ] Release/tag `v0.1.0`: "the pipeline works from data to automatic prediction during a rally"

---

## Phase 10: Extensions: odds and Elo (±2-3 weekends)

- [ ] Odds per car (win, podium) via Monte Carlo simulation, with a retirement chance and a fixed seed; calibration measured in the backtest (Brier score, reliability table)
  - Tried as an experiment for mode A on 25 December 2026: mean Brier 0.124 against 0.134 for the
    championship standing (SE of the difference 0.0033), so "adopt" by the rule fixed in advance,
    see [docs/odds_experiment.md](docs/odds_experiment.md). Not built into the prediction; adopting
    remains the owner's decision.
  - Compared with chances from the championship points on 26 December 2026: 0.0052 better (SE
    0.0030), so "adopt" by the rule, but on thin evidence, see
    [docs/odds_points_experiment.md](docs/odds_points_experiment.md).
- [ ] Elo rating per driver (optionally per surface), with only the rating from before the event as a feature; K-factor chosen on validation events
  - Tried as an experiment on 25 December 2026: +0.9 position score (SE 1.0) on top of the final
    model, so not adopted by the rule fixed in advance, see
    [docs/elo_experiment.md](docs/elo_experiment.md). Adopting remains the owner's decision.
- [ ] Both as new JSON fields (adding does not require a new `schema_version`)
- [ ] **Documentation updated:** method, calibration, parameters and results in `docs/model.md` and `docs/usage.md`.

---

## Phase 11: Polish and release `v1.0.0` (±1 weekend)

- [x] README: what it does, the backtest results (summary with a link to `docs/model.md`), installation and usage, methodology, limitations
- [x] Badges for Python version and license
- [ ] Description and topics on GitHub (`wrc`, `rally`, `machine-learning`, `xgboost`)
- [x] Honestly state what the model does not know (punctures, crashes, weather, road-order luck)
- [ ] Release/tag `v1.0.0`

---

## Tests (ongoing)

Test conventions are in [`docs/testing.md`](docs/testing.md).

- [ ] Unit tests for the client (retries, pause, cache), parsing and every quirk, metrics, baselines and features
- [ ] Leakage tests on three levels: features, stage cut-off replay and backtest/prediction
- [ ] Contract test for every predictor: unique ranks 1..n, same index, same prediction without label columns
- [ ] Integration test: the recorded fixture through the whole CLI, with a guard that fails if the repo output changes
- [ ] Coverage ≥ 90% (branch), shown in the CI summary
- [x] **Documentation updated:** `docs/testing.md` with an overview per test file and rules for new tests.

---

## Backlog (optional, no fixed order)

- [ ] RC2 as a second class (bigger field, more data per event)
- [ ] Stage-winner prediction
- [ ] Power Stage and championship points simulation
- [ ] Weather (e.g. Open-Meteo, free) as a feature, especially for Monte-Carlo and Sweden
- [ ] A static website reading only the JSON in `output/`, as in F1-Predictor phase 13
- [ ] Model comparison: LightGBM, CatBoost
