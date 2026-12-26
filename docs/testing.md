# Testing

The test suite guards three things: that every step of the pipeline does what the documentation
says, that nothing from after the prediction moment leaks into a prediction, and that the files in
`output/` keep their format. All tests run offline and are deterministic. Read this doc when you add
or change a test; the lint, coverage, hook and CI settings are in
[development.md](development.md#quality-checks).

## Running the tests

From the repository root:

```powershell
uv run pytest                              # all tests
uv run pytest tests/test_replay.py         # one file
uv run pytest -k leakage                   # tests with "leakage" in the name
uv run pytest --cov                        # all tests plus branch coverage, fails below 90%
uv run pytest --durations=25               # the slowest tests
```

## Coverage

`uv run pytest --cov` measures branch coverage of `wrc_predictor` (settings in `pyproject.toml`)
and fails below **90%**, locally and in CI. The threshold is a lower bound, not the goal. Code that
runs only in a worker process (the parallel backtests) is not measured; with one worker the same
code runs in the test process.

## Duration

The full suite with `--cov` takes about three and a half to four minutes on four cores. Most of it is
in the walk-forward tests (model selection and mode B selection, which run many small backtests),
the feature leakage harness (it rebuilds the feature table for every event) and the rehearsal of
Monte-Carlo 2027 (it runs `predict_next` through the real client, fetch and parsing). Run the file
you are working on while you work, and the full suite before you finish.

## Overview of the test files

| File | What it tests |
|---|---|
| `test_backtest.py` | the walk-forward backtest (history per event, same events for all predictors, workers), its summary and CSVs, `load_event_frames`, the baseline backtest |
| `test_baselines.py` | the predictor contract for the baselines and the rules of each one (championship, previous edition, shakedown, entry list, current order) |
| `test_boosting.py` | the XGBoost models (ranker and regressor), their parameters, recency weights and feature importance |
| `test_calendar.py` | the final-event rule, the surfaces, the rally key, the prediction window and the next event |
| `test_cli.py` | every `wrc` command: options, config, exit codes, messages and what is passed to the library |
| `test_client.py` | `WrcClient` and the raw cache: pacing, retries, caching, safe paths, non-JSON answers |
| `test_compare.py` | the paired per-event comparison of two models (`paired_differences`) |
| `test_config.py` | loading and validating `config.yaml`, including the `predict` and `model` sections |
| `test_cutoff_features.py` | the mode B features by hand, and their leakage tests at every cut-off |
| `test_cutoff_models.py` | the mode B models: the correction target, weights, ranking and specs |
| `test_cutoff_selection.py` | the mode B experiment log, the tuning and the live rule on synthetic stored events |
| `test_elo.py` | the Elo rating by hand and its leakage, the Elo experiment: rule, holdout never read, determinism |
| `test_odds_experiment.py` | the odds experiment: simulation, references, scores and rule by hand, leakage, holdout never read, determinism |
| `test_odds_points_experiment.py` | the odds experiment against the points: the strength by hand, settings chosen on earlier seasons only, leakage, determinism |
| `test_exploration_leader.py` | the analysis of the leader after stage k |
| `test_exploration_pre_event.py` | the mode A signals and the event history analysis |
| `test_exploration_quality.py` | the data quality analysis |
| `test_exploration_retirements.py` | the retirement and rejoin analyses |
| `test_exploration_road_order.py` | the road order analysis (planted effect, exclusions, demeaning) |
| `test_exploration_run.py` | `run_exploration`: the CSVs, rerun identity, no holdout seasons |
| `test_exploration_stats.py` | the event bootstrap, grouped rates and the permutation check |
| `test_feature_inputs.py` | the cars table: car context, outcomes, `live_cars`, `load_feature_inputs` |
| `test_features.py` | every mode A feature group by hand, `FeatureConfig`, and the feature leakage harness |
| `test_fetch.py` | the fetch orchestration on the recorded fixture: request order, caching, resuming, data checks |
| `test_frames.py` | the mode A frame (with and without labels) and the cut-off frame |
| `test_history.py` | `wrc evaluate`: scoring saved predictions, the history file and its summary |
| `test_live.py` | the decisions of `wrc predict --next`, and a dry run over the recorded 2022 Rally Japan |
| `test_metrics.py` | the metrics and the position score |
| `test_mode_b_choice.py` | the committed mode B CSVs follow from the selection rules and the live rule |
| `test_model_choice.py` | the `model:` section of `config.yaml` follows from the committed `model_tuning.csv` |
| `test_model_selection.py` | the feature experiment log, the model tuning, the selection rules and the models comparison |
| `test_models.py` | the predictor contract, labels, recency weights, the base class hooks and Ridge |
| `test_monte_carlo_2027.py` | the rehearsal of the first live rally, see [below](#the-rehearsal-of-monte-carlo-2027) |
| `test_output.py` | atomic writing, the JSON helpers and the path constants |
| `test_parse.py` | the pydantic response models and the parsers, including the data quirks |
| `test_pipeline.py` | the integration test: `wrc fetch` through the real CLI on the recorded fixture |
| `test_predict.py` | the mode A and mode B prediction payloads and the files in `output/predictions/` |
| `test_readme.py` | the two automatic blocks in `README.md` |
| `test_replay.py` | the stage cut-off replay: driving order, car set, penalty times, state and leakage |
| `test_schema.py` | the table schemas, `conform` and the parquet round trip |
| `test_specs.py` | `ModelSpec` and `CutoffModelSpec`, lazy imports, and agreement with the committed feature log |
| `test_store.py` | the parquet store in `data/tables/` |
| `test_target.py` | the labels: final order, classified cars and points |
| `test_workflows.py` | the workflows call existing commands in the right order and commit only from `main` |

A few tests read committed files: `test_model_choice.py`, `test_mode_b_choice.py` and
`test_specs.py` read CSVs in `output/backtests/` (`test_model_choice.py` skips while
`model_tuning.csv` does not exist), `test_config.py` and `test_model_choice.py` read
`config/config.yaml`, and `test_workflows.py` reads `.github/workflows/`.

## Guarding against leakage

A prediction at time T may only use earlier events and what was published about this event before
T. This is tested on three levels. Most of these tests also check that a change that should be seen
is seen, or that a deliberately leaking builder is caught, so that they cannot pass trivially.

1. **Features.** `test_features.py` scrambles or removes the labels and outcomes of an event and
   drops all later events; the features must stay identical, and `test_harness_catches_*` shows that
   leaking builders fail ([features.md](features.md#leakage-tests)). `test_feature_inputs.py` checks
   that a live event has no labels or outcomes. The mode B features have the same kind of test in
   `test_cutoff_features.py`, and `test_cutoff_selection.py` reverses later results
   ([mode_b.md](mode_b.md#features)).
2. **Stage cut-off replay.** `test_replay.py` changes, adds and deletes everything after stage k
   (times, classifications, stage statuses, final results and entry statuses) and requires the same
   state at k; `test_frames.py` requires the same for the cut-off frame.
3. **Backtest and prediction.** `test_backtest.py` checks that each fit sees only events that
   started strictly earlier and that `predict` gets no label columns. `test_baselines.py`,
   `test_models.py` and `test_cutoff_models.py` check that a predictor ignores labels, the event
   itself and later events. `test_predict.py` checks that a payload never reads labels and, in mode
   B, does not change with anything after the cut-off.

[evaluation.md](evaluation.md#prediction-moments-and-data-contract) describes the protection behind
these tests; it lists the frames and predictors as a level of their own.

## Fixtures and helpers

- `tests/conftest.py`: an autouse guard that makes every real network connection fail; `FakeClock`
  (and the `clock` fixture), which replaces the wall clock, `time.monotonic` and `time.sleep`; and
  `FixtureTransport`, which serves a folder laid out like the raw cache as if it were the API, with
  `overrides` for errors, time-outs and other bodies.
- `tests/fixtures/api/`: a trimmed recording of 2022 Rally Japan. The trimming rules, the kept
  stages and the quirks it does and does not cover are in
  [fixtures/README.md](../tests/fixtures/README.md).
- `tests/event_builder.py`: small synthetic events with the exact table schemas. `EventBuilder`
  describes one event step by step; `event_tables`, `write_synthetic_tables` and
  `exploration_data` give ready-made data; `leakage_event` and `changed_after` are used by the
  cut-off leakage tests.
- `tests/monte_carlo_2027.py`: the made-up rally of the rehearsal.
- Expensive inputs are module-scoped fixtures (for example stored synthetic tables, a finished
  backtest, the walk over a rally). Tests share them, so a test that changes one works on a copy.

## The rehearsal of Monte-Carlo 2027

`monte_carlo_2027.py` makes up Rallye Monte-Carlo 2027 in the format of the API: only the ids of
the event, rally, itinerary and season are real. `MonteCarlo2027.responses(now)` gives every
endpoint as the API would show it at that moment, with a cancelled and an interrupted stage, a
retirement, a car that rejoins and a non-starter. `test_monte_carlo_2027.py` walks over the rally
with the clock through the real client, fetch and parsing, then scores the stored event and puts it
in a README. Variants cover late or missing publications, other class names, a failing API, half
published answers, data that disappears or is incomplete, times corrected later and scheduled runs
that did not start.

The rehearsal shows that the code handles what we expect from the API, not what the live API will
do; that is for phase 5 (see the [roadmap](../WRC-prediction-model-roadmap.md) and the
[rally weekend checklist](automation.md#rally-weekend-checklist)).

## Rules for new tests

- **New behavior, new test; bug fix, first a failing test.**
- **Offline.** Never call the WRC API. Use `FixtureTransport`, a stub client or a synthetic event,
  and `FakeClock` or a fixed `now` instead of the real clock.
- **Deterministic.** Fixed seeds, no dependency on today's date.
- **Small and synthetic.** A few events with a handful of cars. Tests never read `data/`; committed
  files in `output/` may be read, never written.
- **Write only in `tmp_path`.** Pass explicit paths to library functions and give a CLI test a
  temporary config. Use `pathlib`, never fixed paths: CI runs on Ubuntu, development on Windows.
- **No real output touched.** `test_pipeline.py` snapshots `data/`, `output/` and `README.md`
  around its runs.
- **One test file per module area**, named `test_<module>.py` (exploration:
  `test_exploration_<module>.py`). Add a new file to the table above.
- **A new feature group** falls under the leakage harness automatically; a new predictor must be
  added to the contract tests of its file.
- Test names, comments and messages are in English and describe the expected behavior.
