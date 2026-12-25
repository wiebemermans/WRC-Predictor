# Elo experiment

Does an Elo rating per driver make the mode A model better? This is the Elo part of roadmap phase
10, as an experiment: it changes neither `config/config.yaml`, the live prediction nor the JSON
format, and whether to adopt it is a decision of the project owner. Read it when you work on the
Elo rating (`features/elo.py`, `evaluation/elo_experiment.py`).

## Rule, fixed before the first run on real data (2026-12-25)

Nothing below changes after the first run. A code error is fixed in a commit of its own and named
under the result; the candidates and the rule stay as they are.

### Data

- Only the 58 validation rallies of 2019-2023, walk-forward with `run_backtest`: the same events,
  [metrics](evaluation.md#metrics) and paired comparison as the
  [model comparison](model.md#tuning-and-evaluation-protocol). The season 2018 is history only.
- Seasons from 2024 on are not loaded: the season filter is applied before any table is read.
- Features and ratings of an event use only events with a strictly earlier `start_date`.

### The rating

- One rating per driver, keyed by `driver_key` (never `driver_id`). A new driver starts at 1500.
- **Update after a rally.** Among the m classified RC1 cars, every pair is one duel, won by the
  car ahead (`classified_rank`). For car i, `surprise_i = (wins_i - expected_i) / (m - 1)` with
  `expected_i` the sum over the other classified cars j of `1 / (1 + 10^((R_j - R_i) / 400))`,
  and `R_i` moves by `K x surprise_i`. All ratings in the formula are those before the rally.
- **Retirements and non-starters.** A car that is not classified (retired, excluded) does not
  duel and keeps its rating; so does a driver who did not start. A car that rejoined and is in the
  results is classified and duels. A rally with fewer than two classified cars changes nothing.
- **Same date.** Rallies with the same `start_date` are rated from the ratings before that date;
  their updates are applied together afterwards.
- **Between seasons.** Before the first rally of a season, every known rating moves towards 1500:
  `R <- 1500 + (1 - r) x (R - 1500)`, also for drivers who did not drive. Ratings carry across
  the regulation eras.
- **Surface variant.** Next to the general rating a second rating per (driver, surface), with the
  same start, K, update and reversion, updated only by rallies on that surface. The rating of a
  car is then `0.5 x general + 0.5 x surface`. A rally without a surface uses and updates the
  general rating only.

### Candidates (18, no others)

K in {32, 64, 128} x reversion r in {0, 0.25, 0.5} x surface variant {no, yes}.

### Step A: Elo as a simple predictor

- The order is the rating, highest first; ties are broken by the fallback chain of the
  [baselines](evaluation.md#baselines) (season points, previous season points, entry list order,
  `driver_id`).
- **Choice:** the set with the highest mean position score (compared rounded to 6 decimals). On a
  tie: without the surface variant first, then the smaller K, then the smaller r.
- The chosen set is compared, paired per rally, with the championship baseline. This comparison is
  reported only; it does not decide anything.

### Step B: one comparison

- **Without:** `ridge_a100_kept_h2` exactly as configured (Ridge, alpha 100, the 13 `kept`
  features, label `classified`, half-life 2 seasons).
- **With:** the same model and settings plus two Elo columns from the set of step A, relative to
  the field of the rally: `elo_rank_pct` (the rank of the rating scaled to 0..1, 0 is the highest,
  ties get the lowest rank) and `elo_rating_gap` (`(rating - mean rating of the cars) / 400`).
- The two are compared paired per rally on the position score: mean difference and its standard
  error (`std(ddof=1) / sqrt(58)`).

### Recommendation

**Adopt** only if the model with Elo is more than one standard error better on the position score
(mean difference > SE, both rounded to 6 decimals) **and** picks at least as many winners
(`winner_hit`) as the model without. Otherwise: **do not adopt**.

**What the numbers are worth.** The Elo parameters are chosen out of 18 on the same 58 rallies on
which the comparison of step B is made, and `ridge_a100_kept_h2` was also chosen on them. The
result for Elo is therefore somewhat too favourable and is not an out-of-sample confirmation.

### Running it

```powershell
uv run python -m wrc_predictor.evaluation.elo_experiment
```

It writes `output/backtests/elo_experiment.csv`, one row per model.
