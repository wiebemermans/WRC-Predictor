# Documentation index

One line per doc: read only the doc for the area you touch. `development.md` (layout and quality
checks) is always in context through `CLAUDE.md`.

| Doc | Read it when you ... | Key sections |
|---|---|---|
| [usage.md](usage.md) | use or change a command, a config field, a generated file or the JSON contract of the prediction files | [Configuration](usage.md#configuration-configconfigyaml), [Commands](usage.md#commands), [Prediction files](usage.md#prediction-files-outputpredictionsseason-round-stagesjson), [Output files](usage.md#output-files) |
| [automation.md](automation.md) | touch `predict.yml`, `live.py` or what runs during a rally | [How `wrc predict --next` decides](automation.md#how-wrc-predict---next-decides), [When a commit happens](automation.md#when-a-commit-happens), [Troubleshooting](automation.md#troubleshooting), [Rally weekend checklist](automation.md#rally-weekend-checklist) |
| [data_pipeline.md](data_pipeline.md) | touch the API client, the raw cache, `wrc fetch` or the parquet store, or meet odd data | [API rules](data_pipeline.md#source-and-rules-for-using-the-api), [Endpoints](data_pipeline.md#endpoints-and-how-the-ids-link), [Data quirks](data_pipeline.md#data-quirks-and-how-each-is-handled), [Live behaviour](data_pipeline.md#live-behaviour) |
| [data_schema.md](data_schema.md) | use a table or column in code | [Tables](data_schema.md#tables), [Labels](data_schema.md#labels), [Known values](data_schema.md#known-values-per-column) |
| [evaluation.md](evaluation.md) | touch metrics, the cut-off replay, frames, baselines, the backtest or `wrc evaluate` | [Data contract](evaluation.md#prediction-moments-and-data-contract), [Metrics](evaluation.md#metrics), [Replay](evaluation.md#stage-cut-off-replay), [Backtest](evaluation.md#walk-forward-backtest) |
| [features.md](features.md) | add or change a mode A feature or a leakage test | [Golden rule](features.md#golden-rule), [Features per group](features.md#features-per-group), [Leakage tests](features.md#leakage-tests), [Experiment protocol](features.md#experiment-protocol) |
| [model.md](model.md) | touch the models, the tuning, the model choice or the live switch (phase 7 part 3) | [Summary](model.md#summary), [Selection rules](model.md#selection-rules), [Part 3: the checklist](model.md#part-3-the-checklist), [Final model](model.md#final-model-and-storage) |
| [mode_b.md](mode_b.md) | touch the mode B features, models, tuning or their live switch (phase 8) | [Summary](mode_b.md#summary), [Features](mode_b.md#features), [Protocol](mode_b.md#protocol), [Going live](mode_b.md#going-live) |
| [elo_experiment.md](elo_experiment.md) | work on the Elo rating experiment (phase 10) | [Rule](elo_experiment.md#rule-fixed-before-the-first-run-on-real-data-2026-12-25) |
| [odds_experiment.md](odds_experiment.md) | work on the win and podium odds experiment (phase 10) | [Rule](odds_experiment.md#rule-fixed-before-the-first-run-on-real-data-2026-12-25) |
| [odds_points_experiment.md](odds_points_experiment.md) | want to build in the odds, or compare them with the championship points | [Result](odds_points_experiment.md#result), [What this means](odds_points_experiment.md#what-this-means) |
| [exploration.md](exploration.md) | plan a feature or model and need to know where the signal and the noise are | [Where the signal is](exploration.md#where-the-signal-is-and-where-the-noise-is), [What this means](exploration.md#what-this-means-for-phases-7-8-and-10) |
| [testing.md](testing.md) | add or change a test, or look for where something is tested | [Overview](testing.md#overview-of-the-test-files), [Leakage](testing.md#guarding-against-leakage), [Fixtures](testing.md#fixtures-and-helpers), [Rules](testing.md#rules-for-new-tests) |
| [development.md](development.md) | (always loaded) need the layout, the quality checks or CI | [Project layout](development.md#project-layout), [CI](development.md#ci) |

`archive/` holds history: the full result tables, experiment logs and dry-run notes that were
moved out of the docs above. The CSVs in `output/` are the source of truth for numbers; read the
archive only when asked for the history of a decision.
