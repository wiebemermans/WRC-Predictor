# Odds experiment

Can the mode A model say how likely a car is to win or to reach the podium, better than the
championship standing alone? This is the odds part of roadmap phase 10, as an experiment for mode A:
it changes neither `config/config.yaml`, the live prediction nor the JSON format, and whether to
adopt it is a decision of the project owner. Read it when you work on the odds
(`evaluation/odds_experiment.py`).

## Rule, fixed before the first run on real data (2026-12-25)

Nothing below changes after the first run. A code error is fixed in a commit of its own and named
under the result; the candidates and the rule stay as they are.

### Data

- Only the 58 validation rallies of 2019-2023, walk-forward. The season 2018 is history only.
- Seasons from 2024 on are not loaded: the season filter is applied before any table is read.
- A forecast for a rally uses the features of that rally that are known before its start and the
  results of rallies with a strictly earlier `start_date`.
- Looked at before this rule was written: only counts. Each of the 58 rallies has 8 to 14 cars,
  6 to 14 of them classified, and exactly one car in each of the places 1, 2 and 3.

### Events and outcomes

- **Win:** `classified_rank` 1. **Podium:** `classified_rank` 1, 2 or 3. The ranks are those of the
  classified RC1 cars ([target](evaluation.md#car-set-and-target)).
- The forecast is for every car of the car set. A car that is not classified has neither event.
- **Shared or missing places.** `classified_rank` numbers the classified cars 1..k, so no place is
  shared. A rally with fewer than three classified cars stays in, with fewer podium cars; one
  without any classified car stays in the Brier scores and is left out of the winner columns.

### Forecast

- **Score.** `ridge_a100_kept_h2` as it is (Ridge, alpha 100, the 13 `kept` features, label
  `classified`, half-life 2 seasons), fitted on the rallies before the rally. The strength of a car
  is minus its predicted label.
- **Simulation.** 20,000 simulations per rally. Each car is not classified with a probability `p`;
  the classified cars finish in the order of `strength / T + Gumbel(0, 1)`, highest first. A
  chance is the share of simulations in which the car is classified and first (win) or among the
  first three (podium). A car that is not classified never takes a place, so when fewer than three
  cars are classified in a simulation the podium has fewer than three cars.
- **Seed.** `default_rng([0, season, round])` per rally, with the cars sorted by `driver_key`
  before drawing. Every candidate uses the same random numbers.
- **Why simulation.** Without retirements the win chance is a formula, but with a chance per car
  an exact podium chance needs every subset of classified cars. The Monte Carlo error is at most
  0.7 percentage points (two standard errors).

### Candidates (45, no others)

15 temperatures x 3 ways to set `p`.

- `T`: 0.02, 0.02779, 0.03861, 0.05365, 0.07455, 0.1036, 0.1439, 0.2, 0.2779, 0.3861, 0.5365,
  0.7455, 1.036, 1.439, 2.0 (a geometric grid; the predicted label runs from about 0 to 1).
- `p`, from rallies before the rally only:
  - `none`: 0.
  - `shared`: the share of car rows that were not classified, the same for every car.
  - `driver`: per driver (`driver_key`), shrunk towards the shared share `q`:
    `(k + 20 q) / (n + 20)` with `k` of his `n` earlier starts not classified.
- **Choice:** the lowest mean Brier score over win and podium (compared rounded to 6 decimals). On a
  tie: the simpler `p` (`none`, then `shared`, then `driver`), then the larger `T`.

### References

- `standing`: per place in the championship standing before the rally (the order of the
  [championship baseline](evaluation.md#baselines) among the cars of the rally), the share of
  earlier cars in that place that won, and that reached the podium, shrunk towards the overall
  share `b` of the event: `(k + 5 b) / (n + 5)`. Per rally the chances are then scaled to add up
  to 1 (win) and `min(3, cars)` (podium) and capped at 1.
- `equal`: `1 / cars` and `min(3, cars) / cars` for every car.

### Scores

- Per rally and event, the Brier score is the mean over the cars of `(chance - outcome)^2`.
  `brier_mean` is the mean of the two events. Lower is better; a value is the mean over the rallies.
- Paired per rally against `standing`: `delta_brier_mean` (forecast minus `standing`) and its
  standard error (`std(ddof=1) / sqrt(rallies)`).
- Winner log loss: `-ln max(p, 1e-4)` with `p` the win chance of the winner.
- Calibration, reported only: the chances of the chosen candidate and of the references pooled in
  the bins `0, 0.02, 0.05, 0.1, 0.2, ..., 0.9, 1` (a bin includes its upper edge), with the number
  of forecasts, the mean chance and the observed share.

### Recommendation

**Adopt** only if the chosen candidate is more than one standard error better than `standing` on the
mean Brier score (`-delta_brier_mean > SE`) **and** its Brier score is not higher than that of
`standing` for the win and for the podium, each on its own. All compared rounded to 6 decimals.
Otherwise: **do not adopt**.

**What the numbers are worth.** `T` and `p` are chosen out of 45 on the same 58 rallies on which the
comparison is made, and the model was also chosen on them; `standing` has nothing tuned. The result
of the model is therefore somewhat too favourable and is not an out-of-sample confirmation.

### Running it

```powershell
uv run python -m wrc_predictor.evaluation.odds_experiment
```

It writes `output/backtests/odds_experiment.csv`.

## Result

Run of 25 December 2026 on the stored tables, 58 rallies per row, one process on a Linux VM with
4 vCPUs (about 30 seconds; two runs gave byte-identical files). No code error was found after the
first run, so nothing was changed or rerun. Source: `output/backtests/odds_experiment.csv`.

### Conclusion by the rule: adopt

The chosen candidate (`p` per driver, `T` 0.1439) scores a mean Brier of **0.1241** against
**0.1336** for `standing`: a difference of **-0.0095** with a standard error of **0.0033**, so
2.9 standard errors (better in 40 rallies, worse in 18). Its Brier score is lower for the win and
for the podium. Both conditions of the rule hold. This is the recommendation of the experiment;
adopting it remains the owner's decision and nothing has changed in the live prediction.
**Building it in waits for a new comparison with a points reference**, fixed in advance: the
reference of this rule is weak, see below.

`standing` uses only the **place** in the championship, not the points gaps, and nothing in it is
tuned.

The win condition of the rule is met by -0.0006 (standard error 0.0028): in effect the two are
equal on the win.

| Forecast | Brier win | Brier podium | Brier mean | Winner log loss | Mean chance of the winner | Δ Brier mean (SE) |
|---|---:|---:|---:|---:|---:|---:|
| `driver`, `T` 0.1439 (chosen) | 0.0785 | 0.1697 | 0.1241 | 1.888 | 0.169 | -0.0095 (0.0033) |
| `standing` | 0.0791 | 0.1882 | 0.1336 | 2.021 | 0.192 | |
| `equal` | 0.0865 | 0.2035 | 0.1450 | 2.353 | 0.096 | +0.0114 (0.0030) |

- **The gain is in the podium.** For the win the difference with the standing is small (0.0785
  against 0.0791), and on average the standing gives the actual winner a higher chance (0.192
  against 0.169). The log loss of the model is still lower, so the standing gives some winners a
  much lower chance.
  No standard error was computed for the log loss alone.
- **The way `p` is set hardly matters.** At `T` 0.1439 the mean Brier is 0.1249 (`none`), 0.1242
  (`shared`) and 0.1241 (`driver`). The choice of `driver` over `shared` is noise.

### Checks after the run

Chosen after the run, no part of the rule, and the CSV does not hold them (one-off scripts outside
the repository, computed exactly instead of simulated).

**A stronger reference.** A standing with points gaps: the strength of a car is its points per rally
(of the points label) divided by 25, in the same Plackett-Luce model with the same 45 choices of
`p` and `T`, the best one taken on the 58 rallies.

| Points used | Mean Brier of the reference | Model ahead by (standard errors) |
|---|---:|---:|
| This season (round 1: last season) | 0.1301 | 2.4 |
| This season, last season weighs as 1 rally | 0.1279 | 1.6 |
| the same, as 3 rallies | 0.1265 | 1.05 |
| the same, as 6 rallies | 0.1258 | 0.68 |
| the same, as 12 rallies | 0.1256 | 0.60 |

A stronger reference can therefore reverse the conclusion.

**A nested choice.** With the candidate for each rally chosen on the earlier rallies only (the first
rally: `none`, `T` 2), the difference with `standing` is -0.0078 (standard error 0.0037) instead of
-0.0095.

**Next step.** Before anything is built in: a new comparison with a points reference, with the
reference and the rule fixed before the run. Done on 26 December 2026, see
[odds_points_experiment.md](odds_points_experiment.md).

### All candidates (mean Brier)

| `T` | `none` | `shared` | `driver` |
|---:|---:|---:|---:|
| 0.02 | 0.1777 | 0.1527 | 0.1595 |
| 0.02779 | 0.1680 | 0.1475 | 0.1532 |
| 0.03861 | 0.1567 | 0.1413 | 0.1458 |
| 0.05365 | 0.1448 | 0.1349 | 0.1380 |
| 0.07455 | 0.1345 | 0.1291 | 0.1309 |
| 0.1036 | 0.1276 | 0.1252 | 0.1260 |
| 0.1439 | 0.1249 | 0.1242 | **0.1241** |
| 0.2 | 0.1253 | 0.1255 | 0.1247 |
| 0.2779 | 0.1276 | 0.1280 | 0.1268 |
| 0.3861 | 0.1305 | 0.1310 | 0.1294 |
| 0.5365 | 0.1335 | 0.1340 | 0.1321 |
| 0.7455 | 0.1361 | 0.1366 | 0.1345 |
| 1.036 | 0.1383 | 0.1386 | 0.1364 |
| 1.439 | 0.1400 | 0.1403 | 0.1379 |
| 2 | 0.1413 | 0.1416 | 0.1391 |

The chosen `T` is not at an edge of the grid. The standard errors, winner columns and counts per
candidate are in the CSV.

### Calibration of the chosen candidate

58 rallies give 615 forecasts per event. Observed is the share of those forecasts that came true.

| Chance | Win: forecasts | Mean chance | Observed | Podium: forecasts | Mean chance | Observed |
|---|---:|---:|---:|---:|---:|---:|
| 0–2% | 95 | 0.011 | 0.000 | 20 | 0.011 | 0.000 |
| 2–5% | 133 | 0.035 | 0.023 | 36 | 0.036 | 0.000 |
| 5–10% | 159 | 0.070 | 0.031 | 71 | 0.073 | 0.000 |
| 10–20% | 153 | 0.151 | 0.196 | 128 | 0.150 | 0.148 |
| 20–30% | 69 | 0.231 | 0.275 | 110 | 0.241 | 0.282 |
| 30–40% | 5 | 0.344 | 0.000 | 63 | 0.343 | 0.444 |
| 40–50% | 1 | 0.425 | 1.000 | 70 | 0.454 | 0.471 |
| 50–60% | 0 | | | 78 | 0.545 | 0.551 |
| 60–70% | 0 | | | 31 | 0.634 | 0.548 |
| 70–80% | 0 | | | 7 | 0.739 | 0.286 |
| 80–90% | 0 | | | 1 | 0.824 | 1.000 |

- **Long shots are too high.** Cars given under 10% for the podium never got there (127
  forecasts), and cars given 5-10% for the win won 3% of the time against 7% predicted.
- **The win chances stay low.** No car gets more than 50%, so the forecast never says that a
  rally has a clear favourite. One temperature serves both events.
- **The highest podium chances are too high** (60-80%: 38 forecasts, half of them came true), on
  small numbers.
- **Against `standing`** (mean gap between chance and observed share, weighted by the number of
  forecasts, computed from the CSV): the candidate is better for the podium (0.041 against 0.060)
  and worse for the win (0.034 against 0.026). This is no part of the rule. The bins of the
  references are in the CSV.

### Limitations

- `T` and `p` were chosen out of 45 on the 58 rallies of the comparison, and the model was chosen on
  them too, so the gain is somewhat too favourable. Nothing was checked on the holdout (2024
  onwards), which this experiment never loads; that would be the honest test.
- The car set is that of the backtest (the cars that started). Live mode A would use the start list
  of the first leg, see [evaluation.md](evaluation.md#car-set-and-target).
- Retirements are independent between cars. The chance per driver knows nothing about the rally,
  the surface or the car, and the driver differences are barely persistent
  ([exploration](exploration.md#5-retirements-retirement_csv-rejoincsv)).
- `T` belongs to the scale of the scores of this model. Another model or other features need a new
  choice.
- The reference `standing` uses only the place in the championship, not the points gaps, and nothing
  in it is tuned, while the candidate is the best of 45. A reference with points comes much closer
  ([checks after the run](#checks-after-the-run)).
