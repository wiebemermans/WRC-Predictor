# Archive: features history

Archived from docs/features.md on 2026-12-10; numbers are a snapshot, the CSVs in output/ are the source of truth.

## Experiment log: run of 6 December 2026

Run of 6 December 2026 on the stored 2018-2026 tables: 71 events up to 2023 loaded, the 58
validation events of 2019-2023 scored (2018 is history only). The source is
`output/backtests/backtest_features.csv`; rerun `uv run wrc backtest --suite features` (about 20
seconds) for the current values. The log stops at 2023, so it does not change when 2027 rallies
are stored. Δ is the paired mean difference of the position score per event, with the standard
error in brackets; better/worse counts the events with a higher/lower position score than `base`.
`Winner` is `winner_hit` as a percentage, `Podium` is `podium_overlap` (0 to 3).

| Experiment | Features | MAE | Spearman | Winner | Podium | Position score | Δ vs base (SE) | Better/worse | Δ vs championship (SE) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| championship | – | 2.617 | 0.389 | 29.3% | 1.50 | 27.0 | −2.5 (0.9) | 7 / 19 | – | reference |
| entry_list | – | 2.713 | 0.357 | 24.1% | 1.48 | 24.4 | −5.2 (2.4) | 18 / 30 | −2.7 (2.3) | reference |
| previous_edition | – | 2.790 | 0.317 | 27.6% | 1.28 | 22.4 | −7.1 (3.1) | 17 / 31 | −4.6 (3.3) | reference |
| shakedown | – | 2.704 | 0.332 | 31.0% | 1.36 | 24.7 | −4.9 (3.3) | 23 / 27 | −2.4 (3.2) | reference |
| label_classified | 26 | 2.564 | 0.419 | 27.6% | 1.50 | 31.4 | +1.9 (2.6) | 26 / 23 | +4.4 (2.6) | label |
| label_all_cars | 26 | 2.577 | 0.410 | 24.1% | 1.53 | 31.2 | +1.6 (2.9) | 30 / 23 | +4.1 (3.0) | label |
| base | 3 | 2.539 | 0.413 | 32.8% | 1.53 | 29.6 | – | – | +2.5 (0.9) | base |
| base+entry_list | 4 | 2.552 | 0.408 | 24.1% | 1.47 | 28.9 | −0.7 (0.6) | 5 / 8 | +1.8 (1.0) | dropped |
| base+driver_form | 8 | 2.533 | 0.429 | 19.0% | 1.50 | 29.2 | −0.4 (1.7) | 18 / 20 | +2.1 (2.0) | dropped |
| base+pace_form | 5 | 2.503 | 0.434 | 31.0% | 1.52 | 30.1 | +0.6 (1.0) | 14 / 12 | +3.1 (1.3) | kept |
| base+team_form | 6 | 2.559 | 0.413 | 25.9% | 1.52 | 30.2 | +0.6 (2.0) | 21 / 21 | +3.1 (1.8) | kept |
| base+surface_form | 5 | 2.548 | 0.411 | 29.3% | 1.52 | 29.4 | −0.1 (0.7) | 11 / 11 | +2.4 (1.2) | dropped |
| base+event_history | 5 | 2.536 | 0.411 | 34.5% | 1.47 | 28.2 | −1.4 (1.0) | 10 / 16 | +1.1 (1.4) | dropped |
| base+road_position | 6 | 2.540 | 0.411 | 31.0% | 1.52 | 28.9 | −0.6 (0.4) | 4 / 8 | +1.9 (0.9) | dropped |
| base+shakedown | 6 | 2.508 | 0.426 | 25.9% | 1.50 | 29.9 | +0.3 (1.5) | 18 / 18 | +2.8 (1.7) | kept |
| base+retirement_rate | 5 | 2.517 | 0.421 | 25.9% | 1.48 | 30.4 | +0.9 (1.4) | 20 / 11 | +3.4 (1.4) | kept |
| kept | 13 | 2.482 | 0.437 | 31.0% | 1.50 | 33.5 | +3.9 (2.6) | 30 / 22 | +6.4 (2.5) | combined |
| kept_h2 | 13 | 2.485 | 0.446 | 27.6% | 1.52 | 33.9 | +4.3 (2.6) | 29 / 16 | +6.9 (2.6) | combined |
| kept_h4 | 13 | 2.476 | 0.443 | 27.6% | 1.53 | 33.8 | +4.2 (2.5) | 30 / 17 | +6.8 (2.5) | combined |

The kept groups: `championship`, `pace_form`, `team_form`, `shakedown` and `retirement_rate`.

## A first run before the review

**A first run before the review.** The log was first run before the leakage review of phase 7.
The review found no leakage but two features whose definition did not match their meaning (the road
order of Thursday super-special legs, and the pace of slow but steady cars). The project owner
decided both amendments on the review's evidence, before the numbers of that first run were shown
to them. The table above is the run after the amendments.

## Conclusions of the experiment log

**Conclusions**

1. **The label.** Ridge on all ten groups scores 31.4 with the `classified` label and 31.2 with
   `all_cars`, a difference far inside the noise. By the rule, `classified` goes on; it is also the
   label that matches the position score.
2. **The base is already better than the baseline.** Ridge on the three championship columns
   scores 29.6, against 27.0 for the championship baseline: +2.5 with a standard error of 0.9,
   better in 19 events and worse in 7. It is the most reliable gain in the log. The baseline ranks
   by this season's points first and uses last season's points only to break ties; Ridge weighs
   both together, which matters most early in a season.
3. **No single group is distinguishable from noise.** The four kept groups add between +0.3
   (`shakedown`) and +0.9 (`retirement_rate`) to the base, each within about one standard error.
   The dropped groups lose between 0.1 and 1.4. Event history and road position, which the
   [exploration](../exploration.md#where-the-signal-is-and-where-the-noise-is) expected to add little
   beyond the championship, are dropped (−1.4 and −0.6).
4. **Pace is the better form signal.** `pace_form` is kept and `driver_form` (results and points)
   is dropped: past stage pace says more about the next result than past results, which are
   distorted by retirements.
5. **The retirement rate is kept even with the `classified` label.** That label ignores cars that
   retire, so the gain cannot come from predicting retirements; a driver who is often out probably
   also loses time on the stages they finish. It is small (+0.9, standard error 1.4).
6. **Together the kept groups do better than apart.** `kept` (13 features) scores 33.5: +3.9 over
   the base and +6.4 (standard error 2.5) over the championship baseline, more than the sum of the
   single gains (+2.4). This number is optimistic: the kept groups were chosen on the same 58 events
   it is measured on. The honest test is the holdout, once, after the model choice in part 2.
7. **Recency weighting helps a little.** A half-life of 2 seasons adds +0.4 over `kept`, 4 seasons
   +0.3: inside the noise. By the protocol the better half-life (2 seasons) goes into the tuning of
   part 2 as an option next to no weighting.
8. **The winner is not picked more often.** The winner is picked first in 29% to 33% of the events
   by the base, the kept set and the championship baseline alike; one event is 1.7 percentage
   points.

**What goes into part 2 (tuning):** the label `classified`; the feature sets `base` (3 columns),
`kept` (13) and `all` (26); the half-life none or 2 seasons. These are historical backtest scores
on the validation events, not a promise for 2027.
