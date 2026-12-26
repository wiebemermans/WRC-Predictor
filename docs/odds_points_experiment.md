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

## Result

Run of 26 December 2026 on the stored tables (about a minute with 4 processes on a Linux VM with
4 vCPUs; two runs gave byte-identical files). No code error was found after the first run. Source:
`output/backtests/odds_points_experiment.csv`.

### Conclusion by the rule: adopt, on thin evidence

| Forecast, 45 rallies | Brier win | Brier podium | Brier mean | Winner log loss | Δ Brier mean against `points` (SE) |
|---|---:|---:|---:|---:|---:|
| `model` | 0.0808 | 0.1698 | 0.1253 | 1.887 | -0.0052 (0.0030) |
| `points` | 0.0830 | 0.1781 | 0.1305 | 1.982 | |
| `standing` | 0.0832 | 0.1941 | 0.1386 | 2.128 | +0.0081 (0.0033) |
| `equal` | 0.0881 | 0.2060 | 0.1471 | 2.332 | +0.0165 (0.0040) |

The model is 1.8 standard errors better than the points (better in 30 rallies, worse in 15), and its
Brier score is lower for the win and for the podium. Both conditions hold.

| Season | Rallies | `model` | `points` | Δ (SE) | Setting of `points` |
|---|---:|---:|---:|---:|---|
| 2020 | 7 | 0.1272 | 0.1319 | -0.0046 (0.0087) | `shared`, `T` 0.2, `w` 12 |
| 2021 | 12 | 0.1143 | 0.1196 | -0.0052 (0.0018) | `shared`, `T` 0.2779, `w` 12 |
| 2022 | 13 | 0.1225 | 0.1260 | -0.0035 (0.0035) | the same |
| 2023 | 13 | 0.1372 | 0.1445 | -0.0073 (0.0087) | the same |

`model` took `driver`, `T` 0.1439 in every season, the choice of the first experiment.

- **The gain is small and mostly in the podium:** -0.0083 (SE 0.0048) there, -0.0022 (SE 0.0019)
  for the win.
- **Points alone are already a good forecast:** 0.0081 (SE 0.0033) better than the place in the
  standing. That is more than the model adds on top of them.

### Checks after the run

Chosen after the run, no part of the rule, and the CSV does not hold them.

**The season 2019 decides how strong the result looks.** It only served to choose settings here, and
it is the one season in which the points were better than the model (0.1104 against 0.1200, SE of
the difference 0.0060, best settings in hindsight). At that time the model had only the 13 rallies
of 2018 to learn from, which may be the reason, but that was not tested.

| Comparison | Rallies | Model ahead by (standard errors) |
|---|---:|---:|
| The rule | 45 | 1.8 |
| Best settings in hindsight, 2020-2023 | 45 | 1.6 |
| Settings chosen on the four other seasons | 58 | 1.0 |
| Best settings in hindsight, 2019-2023 | 58 | 0.6 |

The last row repeats the check of the first experiment and gives the same 0.6, so the two
experiments agree; they differ in the rallies they score. Leaving out any one of the four scored
seasons keeps the model 1.3 to 1.9 standard errors ahead.

### What this means

- The model chances are probably a little better than chances from the points, not certainly. With
  a rule that also scored 2019 the outcome could have been "do not adopt".
- `ridge_a100_kept_h2` was chosen on these same rallies, which favours the model. The points
  reference has nothing like that. `w` 12 is the edge of its grid, so a larger `w` might help it.
- The holdout (2024 onwards) was not loaded and stays out of this choice. The rallies of 2027 are
  the honest test.
- The odds need the scores of the trained model, which is not live before Rallye Monte-Carlo 2027
  ([the live switch](model.md#the-live-switch)). Building them in only makes sense after that.
