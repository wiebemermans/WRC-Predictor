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
