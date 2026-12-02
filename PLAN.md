# WRC Predictor – plan

Predict the outcome of a WRC rally with GitHub Actions: one prediction as soon as everything
needed is published, then a refresh every 1–2 hours during the rally that uses the stages
already driven. Modelled on [F1-Predictor](https://github.com/wiebemermans/F1-Predictor).

## Goal

1. **Pre-event prediction** (mode A): final order of the top class (RC1) as soon as the entry
   list, the start list (road order) and the shakedown times are published.
2. **In-rally updates** (mode B): after each newly finished stage, predict the final order again
   from the current standings, splits and road position.
3. Everything is checked with a walk-forward backtest against simple baselines, and results are
   written as JSON/CSV in `output/` and a block in the README.

Out of scope for now: RC2 and other classes, stage-winner prediction, any web UI.

## Data source

Undocumented JSON API behind wrc.com. No key needed; the server caches responses for 30 s.
`api.wrc.com` is gone; the current host is:

```
https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api/
```

| Need | Endpoint |
|---|---|
| Seasons / calendar | `seasons.json`, `season-detail.json?seasonId=` |
| Event, rally id, itinerary id | `events/{eventId}.json` |
| Entries (driver, car, class RC1…) | `events/{id}/rallies/{rallyId}/entries.json` |
| Final / current overall results | `events/{id}/rallies/{rallyId}/results.json` |
| Stages and their status | `events/{id}/itineraries/{itineraryId}.json` |
| Stage times, overall after stage, splits | `events/{id}/stages/{stageId}/{stagetimes,results,splittimes}.json?rallyId=` |
| Start list (road order) | `events/{id}/startLists/{startListId}.json` |
| Shakedown | `events/{id}/shakedowntimes.json?shakedownNumber=1` |

WRC season ids: 2018=1, 2019=4, 2020=6, 2021=8, 2022=11, 2023=20, 2024=28, 2025=34, 2026=47,
2027=50. History 2018–2026 was spot-checked (21 events had entries, results and stages; stage and
split times were checked on 2). Known quirks: `surfaces` is often empty (needs our own mapping),
`results.json` only lists classified finishers (retirements = entries minus results), and the API
is slow (~20 s per event), so the full backfill takes hours and must be cached.

Not yet verified: what the API returns *during* a live rally (stage `status` values, how fast
results appear, whether the start list has `publishedStatus` flipping to published). Verify
against the first live event, and test the logic by replaying historical events.

Rules for using the API: single module, on-disk cache of raw JSON, ≥0.5 s between requests,
one request at a time, generic User-Agent, personal non-commercial use, no ToS found.

## Prediction

- **Target:** classified finishing order of RC1 (retirements ranked last by stage reached).
- **Mode A features:** driver/team form, form per surface, history at this event (shrunk),
  championship position, road position from the start list, shakedown rank, retirement rate.
- **Mode B features:** everything above plus current overall position, gap to leader, stages
  completed, stage wins, recent stage pace, splits, and whether a car has retired.
- **Baselines:** championship standing, previous edition of the event, shakedown order, and for
  mode B the current overall order (a very strong baseline late in a rally).
- **Models:** Ridge and XGBoost ranker, as in F1-Predictor. Keep them small; fields are 8–16
  cars, so expect modest gains.
- **Backtest:** walk-forward over events; hold out 2024 onwards. For mode B, replay each
  historical rally and cut it after every stage. Metric: the same position score as F1-Predictor.
- **Leakage rule:** a prediction at time T only uses events before this one plus data of this
  event that was published before T.

## Automation (GitHub Actions)

Workflow `predict.yml`, schedule hourly (UTC) Thursday through Monday, plus manual dispatch.
Scheduled runs can be late or skipped, and the schedule only runs on the default branch.

Each run executes `wrc predict --next`, which decides what to do:

1. Read the calendar and find the event that is running or next.
2. Not in the window (before shakedown or well after the finish)? Exit 0, "nothing to do".
3. Fetch only that event (entries, start list, shakedown, itinerary, finished stages).
4. **First run:** if the pre-event inputs are published (entries, start list, shakedown) and no
   prediction exists yet, write the mode A prediction.
5. **Updates:** count completed stages. If it is higher than in the latest prediction, write a
   new mode B prediction for that stage cut-off. Otherwise exit 0 without changes.
6. After the finish, fetch the final results, score all predictions of that event and update the
   README.

Details:

- Idempotent: output is keyed by `(season, event, stages_completed)`; commit only when a file
  changes, so there are many runs but few commits.
- `concurrency` group so runs never overlap; short job timeout; `GITHUB_TOKEN` with
  `contents: write` only.
- Closed-season data must survive the 7-day GitHub cache eviction, so store compact parquet
  of finished events in the repo (or a data branch) instead of relying on `actions/cache`.
- Public repos pause scheduled workflows after 60 days without activity; the post-rally commit
  should keep it alive in season (to be confirmed), and the winter break may need a manual
  re-enable.

## Repository layout (target)

```
src/wrc_predictor/{cli.py, config.py, data/, features/, models/, evaluation/, output.py}
config/config.yaml
data/            # raw JSON cache (ignored) and compact parquet
output/predictions/{season}-{event}-{stages}.json, latest.json, prediction_history.json
tests/           # with a small API fixture, no network in CI
docs/            # data pipeline, schema and leakage rules, evaluation, automation
.github/workflows/{ci.yml, predict.yml}
```

Python with `uv`, `httpx`, `pydantic`, `pandas`/`pyarrow`, `xgboost`, `pytest`, `ruff`.

## Milestones

Target: a working end-to-end pipeline before Rallye Monte-Carlo on 21 January 2027.

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffold | `uv` project, CI with lint and tests, README stub |
| M1 | API client and fetch | cached client, backfill 2018–2026 to parquet, fixture and tests |
| M2 | Schema and baselines | tables documented, RC1 target, baselines and position score |
| M3 | Mode A model | features, walk-forward backtest, comparison with baselines |
| M4 | Mode B model | stage cut-off replay, features, backtest against "current order" |
| M5 | Automation | `predict.yml` with the decision logic, dry runs on replayed events |
| M6 | Go live | first real run at Monte Carlo 2027, fix what the live API does differently |

M0–M2 plus M5 with baseline predictions is the minimum for the first rally; models can be
improved during the season.

## Open decisions

- Where to keep the backfilled history: committed parquet (default) or a `data` branch.
- One mode B model with `stages_completed` as a feature, or one model per cut-off. Start with
  one model.
- Whether to add RC2 later (bigger field, more data per event).
- How to handle road-order rule changes (a qualifying stage is being discussed for 2027).
