# WRC Predictor

This program predicts the finishing order of the top class (RC1) in World Rally Championship (WRC)
rallies. A rally is a series of timed stretches of road, the stages; the lowest total time wins. The
program predicts **before the rally**, once the entries and the starting order are published, and
again **during the rally** after completed stages.

![CI](https://github.com/wiebemermans/WRC-Predictor/actions/workflows/ci.yml/badge.svg)
![Python 3.13 or newer](https://img.shields.io/badge/python-%E2%89%A53.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

In short: for now the **live predictions come from two simple rules**: the championship standing
before the start (computed by this program, not the official table) and the order of that moment
during the rally. Trained models exist and score a little higher in historical tests (during the
rally only early on), but they are not switched on yet and do not pick the winner better. The first
live rally, Rallye Monte-Carlo 2027 (21–24 January), has yet to happen. **Work in progress:** the
plan is in the [roadmap](WRC-prediction-model-roadmap.md).

## Latest prediction

<!-- prediction:start -->
No prediction yet. The first one is planned for **Rallye Monte-Carlo 2027** (21–24 January).
<!-- prediction:end -->

This block is updated automatically, before the rally and during it. Once a rally has its first
prediction, a home server starts a run every quarter of an hour; a stage can still be missed, for
example when two finish close together ([details](docs/automation.md#sparse-scheduled-runs)).

## Prediction scores

<!-- score:start -->
No scored rallies yet.
<!-- score:end -->

The position score compares the predicted order with the result: 100 is perfect, 0 is as good as a
random order, and every place off costs points. Only cars that are classified in the result count
([explanation](docs/evaluation.md#metrics)). This block is updated automatically after every rally.

## How it is tested

- **Only the past.** Each tested rally is predicted from earlier rallies (data from 2018) and from
  what was known at that moment of the rally itself (a walk-forward backtest).
- **Choosing and checking are separate.** The models and their settings were chosen on 58 rallies of
  2019–2023. The model for before the start was then run once on 40 rallies of 2024–2026 that
  played no part in the choice, and compared with simple rules on exactly the same rallies.

## Results

Historical backtest scores, not a promise for future rallies.

### Before the rally

The 40 rallies of 2024–2026 ([full comparison](docs/model.md#comparison-with-the-baselines)):

| Measure | Model (not live yet) | Championship standing (live) | Shakedown order |
|---|---:|---:|---:|
| Position score (higher is better) | 33.1 | 26.8 | 22.0 |
| Places off per car, on average (MAE, lower is better) | 2.366 | 2.480 | 2.683 |
| Winner correct | 17.5% | 10.0% | 20.0% |

- **The gain is modest.** Against the championship standing it is +6.4 points of position score,
  with a standard error (the uncertainty of that difference) of 2.9.
- **The winner is not better predicted.** The shakedown order picked more winners on these 40
  rallies, and over all 98 tested rallies (2019–2026) the model and the championship standing both
  pick the winner in 21.4% ([summary](docs/model.md#summary)).
- **Another variant scored higher** on these rallies (34.2). It was not swapped in, because that
  would be choosing with the test data.

### During the rally

Position score on the 58 rallies of 2019–2023 ([results](docs/mode_b.md#results)). "Current order"
means: predict that the cars finish in the order they are in at that moment.

| Part of the rally driven | Current order (live) | Model (not live) |
|---|---:|---:|
| First quarter | 40.3 | 42.1 |
| Second quarter | 60.3 | 60.5 |
| Third quarter | 77.2 | 77.2 |
| Last quarter | 94.0 | 94.0 |

The model only helps in the first quarter. After that the difference is no more than noise, and in
the last half there is nothing left to gain. These rallies were also used to choose the model, so
the gain is slightly optimistic; it has not been tested on 2024–2026
([limitations](docs/mode_b.md#limitations)).

## Install and use

You need Git and [uv](https://docs.astral.sh/uv/); uv installs Python 3.13 or newer if needed.

```powershell
git clone https://github.com/wiebemermans/WRC-Predictor.git; cd WRC-Predictor
uv sync --locked
uv run wrc backtest            # score the simple rules on the stored history
uv run wrc predict --next      # predict the next rally, if it is about to start or running
```

The history of 2018–2026 is included, so no download is needed to start; in a new year, run
`uv run wrc fetch` first to get the new calendar. All commands and settings are in
[docs/usage.md](docs/usage.md).

## How it works

1. Rally data is downloaded and stored as compact tables ([data pipeline](docs/data_pipeline.md)).
2. Per car, a row of numbers is built: the championship standing, recent stage pace and reliability
   of the driver, the form of the team, the shakedown and a few others
   ([features](docs/features.md)).
3. The model for before the start is a ridge regression (a simple weighted sum) that is refitted on
   all earlier rallies ([model](docs/model.md)). The model for during the rally starts from the
   current order and learns a small correction ([mode B model](docs/mode_b.md)).
4. GitHub Actions runs the live rules and updates the two blocks above
   ([automation](docs/automation.md)).

## What the model does not know

- **Punctures, crashes and breakdowns.** Past retirement rates of a driver and team are an input of
  the model for before the start, but it cannot foresee which car will have trouble.
- **Weather.** It is not an input.
- **Luck with the starting order.** Cars start one after another, and on gravel the first ones tend
  to be a little slower. Neither the live rules nor the trained models use the starting order
  ([road order](docs/exploration.md#3-road-order-road_rulescsv-road_effectcsv-stage_noisecsv)).
- **The new cars of 2027.** The rules change in 2027 and there is no data on the new cars yet
  ([limitations](docs/model.md#limitations)).
- **How the live data behaves.** The tests use final data. What the data source shows during a
  rally has not been measured yet.

## Ideas for later

Weather data, a second class of cars, stage winners, a championship simulation, a website and other
model types are on the [backlog](WRC-prediction-model-roadmap.md#backlog-optional-no-fixed-order).

## Project structure and documentation

The code is in `src/wrc_predictor/`, the tests in `tests/` and the generated results in `output/`.
The [documentation index](docs/README.md) says which document covers what;
[docs/development.md](docs/development.md) describes each folder and module. Working rules for LLMs
are in [CLAUDE.md](CLAUDE.md).

## Data and license

Data: the public but unofficial and undocumented JSON API behind [wrc.com](https://www.wrc.com). The
program uses it gently: one request at a time, at least half a second apart, with the answers cached
([rules](docs/data_pipeline.md#source-and-rules-for-using-the-api)). The code is released under the
[MIT license](LICENSE). This is a personal, non-commercial hobby project, not affiliated with the
WRC, the FIA or Red Bull. It follows the approach of
[F1-Predictor](https://github.com/wiebemermans/F1-Predictor), the same idea for Formula 1.

## Transparency

This project is largely developed with the help of a large language model (LLM). The code and
results are checked with tests, linting and reproducible analyses where possible; LLM use does not
replace those checks or human review.
