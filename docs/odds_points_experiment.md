# Odds experiment with a points reference

Are the win and podium chances of the mode A model better than chances made from the championship
**points** alone? The [first odds experiment](odds_experiment.md) said "adopt", but against a
reference that only knew the place in the standing. This one repeats the comparison with a stronger
reference. It changes neither `config/config.yaml`, the live prediction nor the JSON format, and
whether to adopt the odds is a decision of the project owner. Read it when you work on the odds
(`evaluation/odds_points_experiment.py`).

## Rule, fixed before the first run (2026-12-26)

Nothing below changes after the first run. A code error is fixed in a commit of its own and named
under the result; the candidates and the rule stay as they are.

**What was already known.** This is not a blind test. The
[checks after the first run](odds_experiment.md#checks-after-the-run) scored nearly the same points
reference on the same rallies, with every setting chosen on those rallies: the model was ahead by
0.6 to 1.6 standard errors when last season counted. What is new is that both sides now choose their
settings on earlier seasons only. That has not been computed for the points reference.

### Data

- The 58 validation rallies of 2019-2023, walk-forward; 2018 is history only. Seasons from 2024 on
  are not loaded.
- **Scored:** the 45 rallies of 2020-2023. The 13 rallies of 2019 only serve to choose settings.
- The cars, outcomes, model scores, simulation (20,000 per rally), seed and Brier score are those of
  the [first experiment](odds_experiment.md#rule-fixed-before-the-first-run-on-real-data-2026-12-25).

### The two sides

- **`model`:** the 45 candidates of the first experiment (15 temperatures x 3 ways to set the
  chance `p` of not being classified), with the strength from `ridge_a100_kept_h2`.
- **`points`:** the same simulation, temperatures and ways to set `p`, but the strength of a car is
  `(S + w L) / (n + w) / 25`. `S` is the points of the driver in this season before the rally and
  `n` the number of rallies in it; `L` is his points per rally of last season, over all rallies of
  that season. `w` is in {1, 3, 6, 12}, so 180 candidates. Points are the `points` column of the
  cars table, which the championship baseline also uses. A driver without points has strength 0.

### Choosing the settings

For every season from 2020 on, each side takes its own candidate with the lowest mean Brier score
(win and podium, rounded to 6 decimals) on the rallies from 2019 up to the season before. On a tie:
the simpler `p` (`none`, `shared`, `driver`), then the larger `T`, then the smaller `w`.

### Recommendation

Paired per rally: `delta_brier_mean` is `model` minus `points`, with its standard error
(`std(ddof=1) / sqrt(rallies)`).

**Adopt** only if `model` is more than one standard error better on the mean Brier score
(`-delta_brier_mean > SE`) **and** its Brier score is not higher than that of `points` for the win
and for the podium, each on its own. All compared rounded to 6 decimals. Otherwise: **do not
adopt**. "Do not adopt" means that the model adds nothing demonstrable to the points, not that the
odds are useless.

Reported only, no part of the rule: `standing` and `equal` of the first experiment on the same 45
rallies, the difference per season, and the winner log loss.

### Running it

```powershell
uv run python -m wrc_predictor.evaluation.odds_points_experiment
```

It writes `output/backtests/odds_points_experiment.csv`.
