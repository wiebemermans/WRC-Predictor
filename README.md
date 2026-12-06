# WRC Predictor

A machine-learning model that predicts the results of World Rally Championship (WRC) rallies,
tested with a walk-forward backtest against simple baselines (championship standing, shakedown
order and, during a rally, the current overall order).

![CI](https://github.com/wiebemermans/WRC-Predictor/actions/workflows/ci.yml/badge.svg)

It predicts the final order of the top class (RC1) in two modes:

- **Before the rally:** as soon as the entry list, the start list (road order) and the shakedown
  times are published.
- **During the rally:** again after every completed stage, using the stages already driven.

Data: the public, undocumented JSON API behind [wrc.com](https://www.wrc.com). This is a
personal, non-commercial project and is not affiliated with the WRC, the FIA or Red Bull.

## Latest prediction

<!-- prediction:start -->
No prediction yet. The first one is planned for **Rallye Monte-Carlo 2027** (21–24 January).
<!-- prediction:end -->

This block is updated automatically before the rally and after every completed stage, by a
scheduled workflow ([how it works](docs/automation.md)).

## Prediction scores

<!-- score:start -->
No scored rallies yet.
<!-- score:end -->

The position score compares the predicted order with the result: 100 is perfect, 0 is as good as
a random order, and every place off costs points. Only classified cars count. This block is
updated automatically after every rally.

## Status

🚧 Work in progress: the data pipeline works (`uv run wrc fetch`) and the 2018–2026 history is
available as compact tables in `data/tables/`. Phase 3 is done: the baselines, the metrics, the
stage cut-off replay and a reproducible walk-forward backtest (`uv run wrc backtest`, results in
`output/backtests/`). Phase 4 is done: the automation runs. A scheduled workflow predicts the next
rally with the baselines, before the start and after every completed stage, scores the saved
predictions of finished rallies and updates the two blocks above. The first live predictions are
planned for Rallye Monte-Carlo 2027; how the live API behaves during a rally is not measured yet.
The phases and the deadline are in the [roadmap](WRC-prediction-model-roadmap.md). How to use it
(quick start, configuration, commands and the JSON files) is in [docs/usage.md](docs/usage.md);
setting up a development environment is in [docs/development.md](docs/development.md).

## Transparency

This project is largely developed with the help of a large language model (LLM). The code and
results are checked with tests, linting and reproducible analyses where possible; LLM use does not
replace those checks or human review.

## Documentation

- [Development environment, project layout and quality checks](docs/development.md)
- [Data pipeline: API, cache, rules, quirks and the committed tables](docs/data_pipeline.md)
- [Data schema: tables, columns and labels](docs/data_schema.md)
- [Evaluation: prediction moments, metrics, stage cut-off replay, baselines, backtest, baseline scores and live scores](docs/evaluation.md)
- [Exploration: where the signal and the noise are (data quality, leader, road order, mode A signals, retirements, event history)](docs/exploration.md)
- [Features: the mode A features, their leakage tests and the experiment log](docs/features.md)
- [Model: the mode A models, the tuning, the selection rules and the comparison with the baselines](docs/model.md)
- [Automation: the scheduled workflow, the decision logic, generated files and troubleshooting](docs/automation.md)
- [Usage: quick start, configuration, commands and the JSON contracts](docs/usage.md)
- [Roadmap: phases and planning](WRC-prediction-model-roadmap.md)
- [Project context and working rules for LLMs](CLAUDE.md)

The other documentation per topic (testing) is added to `docs/` as the phases are completed.

## Related

- [F1-Predictor](https://github.com/wiebemermans/F1-Predictor): the same approach for Formula 1
  races, which this project is modelled on.

## License

[MIT](LICENSE)
