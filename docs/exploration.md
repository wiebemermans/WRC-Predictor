# Exploration

What the stored 2018-2026 history says before any feature or model is built: the method and
definitions, the finding of each of six items, where the signal and the noise are, and what that
means for phases 7, 8 and 10. Read it before choosing features or interpreting a score. The full
tables and intervals per item are in [archive/exploration-history.md](archive/exploration-history.md);
the CSVs in `output/exploration/` are the source of truth.

This is the result of phase 6 of the [roadmap](../WRC-prediction-model-roadmap.md). It answers six questions:
(1) how good is the data, (2) how often does the leader after stage k win, (3) does the road
position matter, (4) what do the pre-event signals say about the result, (5) who retires and what
happens afterwards, (6) is the event history useful. The phase is done when we can say where the
signal is and where the noise is, for mode A (phase 7) and mode B (phase 8): see
[Where the signal is and where the noise is](#where-the-signal-is-and-where-the-noise-is).

**Snapshot of 4 December 2026.** Every number comes from the CSVs in `output/exploration/`, written
by `uv run wrc explore` (about 20 seconds, [Usage](usage.md#wrc-explore)) from the stored 2018-2026
tables in `data/tables/` (111 events with data, 71 of them in 2018-2023). Intervals are 95%
intervals that resample whole rallies. The code is in `src/wrc_predictor/exploration/`
([development.md](development.md#project-layout)); the traps of the data itself are in
[data_pipeline.md](data_pipeline.md#data-quirks-and-how-each-is-handled) and
[data_schema.md](data_schema.md#deliberately-not-resolved-in-the-tables), and the target, metrics
and baselines in [evaluation.md](evaluation.md).

## Scope and windows

| Item | Seasons | Unit | Size |
|---|---|---|---|
| 1 Data quality | 2018-2026 | season | 9 seasons, 111 events, 1,188 RC1 starters |
| 2 Leader wins | 2018-2023 | event x cut-off, last cut-off left out | 71 events, 1,224 cut-offs |
| 3 Road order | 2018-2023 | car x stage | 71 events, 13,443 timed car-stages, 8,643 analysed |
| 4 Mode A signals | 2019-2023 | event | 58 events |
| 5 Retirements | 2018-2023 | car x event | 71 events, 782 cars, 259 exits |
| 6 Event history | 2018-2023 | event with an earlier edition | 47 events, 370 matched cars |

The windows follow one rule. [CLAUDE.md](../CLAUDE.md) keeps the holdout (2024 and later) for
reporting, and the conclusions steer the choices of phases 7 and 8, so items 2-6 only use the
validation seasons. Item 4 starts in 2019 because the championship baseline needs a previous
season (the same first scored season as the backtest, `backtest.first_season`). Item 1 describes
the data, uses no labels and therefore covers all seasons. The user decided this on 4 December
2026. Because the window never grows, **items 2-6 do not change when 2027 rallies are stored**;
only item 1 does. A test checks that no row of a later season enters items 2-6.

## Method and definitions

**Independent unit.** Cars of one rally share road, weather and stage plan, so the rally is the
independent unit. Intervals come from an event bootstrap: 2,000 resamples of whole events with
replacement, a fixed seed, percentile limits 2.5 and 97.5. A rate is a ratio of sums over events
(for example retired cars over starters). Correlations per event are averaged, and the interval
resamples the events. A cell with fewer than 8 events or fewer than 30 observations is flagged
`small`: its values are kept, only flagged. Spearman correlations are pandas' (as in the metrics of
[evaluation.md](evaluation.md#metrics)).

**Dispersion check.** "Do group rates differ more than binomial noise?" compares the observation
weighted SD of the group rates with its expectation under independent draws,
`sqrt((G - 1) p (1 - p) / N)` (the pooled rate is estimated from the same rows). The p-value is a
permutation test: outcomes are shuffled across all rows, group sizes fixed. It treats cars as
exchangeable, so it is not clustered by event.

**Retirements.** One row per car and event (the RC1 car set of the frames), from the final replay
state ([evaluation.md](evaluation.md#stage-cut-off-replay)).

- *Not classified*: not in the final results (a rejoined car that is not classified counts).
- *Out at the end*: not running at the last cut-off.
- *Ever out*: missed at least one stage (includes cars that rejoined).
- *At risk*: a car is at risk on a stage if it was running after the previous cut-off (all cars on
  the first). An *exit* is at risk and not running after the stage. Distance at risk is the
  stage's `distance_km` per car at risk; stages without RC1 times were cancelled and add none. A
  rejoined car is at risk again and can exit again.
- *Rejoin*: the car is running again at a later cut-off; "same leg" or "later leg" is the leg of
  the first such cut-off.

**Road order.**

- *Road position*: 1..n among the RC1 cars by the earliest `splits.start_utc` of the car on the
  stage; without split start times by the start list of the stage's leg, restricted to RC1 cars
  with a stage-time row. 12,806 car-stages use the splits and 148 the start list.
- *Pace*: `pace_pct = 100 * (time / fastest RC1 Default time on the stage - 1)`. Only `Default`
  times count. Incidents (pace above 10%) are excluded and counted.
- *Exclusions*, each car-stage in its first reason: a non-`Default` time, an interrupted stage,
  a Power Stage, super special or head-to-head, a car that has missed a stage before (after out),
  no road position, an incident, and a car that keeps fewer than two legs with analysed stages
  (single day).
- *Day type* per leg: the road order of the leg's first normal special stage (if the leg has none:
  its first stage with positions) is correlated with the championship rank before the event and
  with the overall position after the previous leg. `reversed` if the second is at most -0.8,
  else `seeded` if the first is at least 0.8, else `other`. An event whose championship rank is
  only a fallback (the 2018 opener: no earlier event, no entry list order) has no championship
  correlation, so its legs are `unknown` unless reversed. `leg_kind` is `special` (the leg has a
  normal special stage) or `super_special_only`.
- *Effect*: `pace_pct` minus the driver-in-event mean and the stage mean (alternating demeaning
  until the change is below 1e-9), in percentage points; positive is slower than the driver's and
  the stage's average. Road groups: first 3 (position at most 3), last 3 (position at least n - 2
  and above 3), middle.

### The CSV files

| File | Content | Rows |
|---|---|---|
| `quality_seasons.csv` | Item 1: one row per season, 34 columns of counts and shares. | 9 |
| `leader_wins.csv` | Item 2: leader-win rate by distance, stages, gap, gap per remaining km. | 48 |
| `winner_position.csv` | Item 2: where the eventual winner stands, per distance quarter. | 5 |
| `road_rules.csv` | Item 3: day types per season, leg and leg kind. | 86 |
| `road_effect.csv` | Item 3: residual by road group and raw Spearman, per surface and day type. | 88 |
| `stage_noise.csv` | Item 3: SD of the residual by surface and length, and the sample bookkeeping. | 65 |
| `signals_summary.csv` | Item 4: per signal, mean scores and winner rates by season, round, surface. | 56 |
| `noise_floor.csv` | Item 4: SD and SE of each signal, paired differences between signals. | 10 |
| `retirement_rates.csv` | Item 5: three outcomes by season, era, surface, manufacturer, rally, driver, previous event. | 171 |
| `retirement_dispersion.csv` | Item 5: spread of the rates against binomial noise. | 12 |
| `retirement_persistence.csv` | Item 5: split-half reliability per driver. | 3 |
| `retirement_hazard.csv` | Item 5: exits per 100 km at risk. | 7 |
| `rejoin.csv` | Item 5: what happens after a car goes out, per distance quarter. | 5 |
| `history_value.csv` | Item 6: editions, coverage and the value of the previous edition. | 16 |

## 1. Data quality (`quality_seasons.csv`, 2018-2026)

*Measured:* completeness and oddities of the stored data per season. *Finding:* the data is
complete enough to model on and the exceptions are few and known: 111 events with data and 1,188
RC1 starters; 12 legs in 11 events lack start-list rows (rebuildable from the split start times); 2
events lack a shakedown; `Default` times are 92% to 96% of the RC1 rows; interrupted stages are 6%
to 11% of the planned distance in every season (so "distance driven" must come from the stages that
were timed); no `driver_key` conflicts after the 2026 id renumbering; a driver without an earlier
start is rare after 2018 (2.3% or less since 2021). Tables and per-season values:
[archive](archive/exploration-history.md#1-data-quality).

## 2. Does the leader after stage k win? (`leader_wins.csv`, `winner_position.csv`)

*Measured:* 1,224 event-cut-offs of 71 events, the last cut-off of each event left out. *Finding:*
the leader wins in 62.1% (55.7% to 68.1%), rising with distance from 19.7% in the first tenth to
62.3% at 40-50% and about 91% in the last tenth. The gap per remaining km separates much better
than the gap alone: 37.6% below 0.05 s/km to 97.4% at 0.5-1 s/km. The eventual winner is in the top
3 at 71.0% of the first-quarter cut-offs and 100% of the last, and was never out at a non-final
cut-off. *Meaning:* the current order is a strong base that improves with distance, so there is room
for a model early and little late. Caveat: `distance_share` divides by the planned distance of the
whole itinerary, including stages cancelled later; a live feature must use the itinerary as known
at the cut-off. Tables: [archive](archive/exploration-history.md#2-does-the-leader-after-stage-k-win).

## 3. Road order (`road_rules.csv`, `road_effect.csv`, `stage_noise.csv`)

*Measured:* the day types of 258 legs and the effect of the road position on pace (8,643
car-stages, 71 events), as a contrast within driver and rally. *Finding:* the first full day runs in
championship order (72.5% of the first legs with a normal special stage, 66.2% of the second legs);
legs 3 and 4 are reversed in 68% to 70% (13 of 13 and 10 of 10 in 2023). On gravel the first 3
starters are 0.21 points slower and the last 3 0.13 points faster than their own average (0.34
points, about 2 s on a 10-minute stage); on tarmac the sign is the opposite (-0.20 and +0.19), which
may partly be leaders conserving their lead and cannot be separated by this design. Snow and mixed
are too small. The stage noise SD is 1.01 points (1.12 below 10 km, 0.96 from 20 km), three times
the gravel road effect. Raw correlations of road position and pace mostly measure driver strength.
Tables and caveats: [archive](archive/exploration-history.md#3-road-order).

## 4. Mode A signals and the noise floor (`signals_summary.csv`, `noise_floor.csv`)

*Measured:* the four mode A baselines on the 58 validation events (the same events and scores as
the validation rows of [evaluation.md](evaluation.md#baseline-scores)) and the noise between them.
*Finding:* the signal is weak. Championship Spearman 0.389 (0.327 to 0.448), position score 27.0
against 22.4 to 24.7 for the others; the winner is predicted first in 24% to 31% of the events
(chance is about 1 in 10). The SD of one signal's position score over events is 22.7 to 27.4, so a
mean has a standard error of 3.0 to 3.6 and the paired SE between signals is 2.3 to 3.5: no pair
differs (largest: championship against previous edition, +4.6, interval -2.1 to 10.9). A model needs
about 5 to 7 position score points before a gain means anything on these 58 events. Round 1 and
tarmac score higher, with wide intervals. Tables: [archive](archive/exploration-history.md#4-mode-a-signals-and-the-noise-floor).

## 5. Retirements (`retirement_*.csv`, `rejoin.csv`)

*Measured:* 782 cars in 71 events (2018-2023): not classified 15.5%, out at the end 14.5%, ever out
30.1% (26.7% to 33.4%); the two eras are indistinguishable. *Finding:* between events, rallies and
seasons the rates are at the binomial level (which rally it is says nothing about the risk);
structure is in surface (ever out gravel 34.7%, tarmac 26.1%), manufacturer (Ford 38.2%, Toyota
25.2%) and driver (15.3% to 63.3% among 14 drivers with 20+ starts), but the driver split-half
correlation is only 0.42 (-0.17 to 0.82) and a driver who was out at the previous event is out again
in 31.3% against 29.4% after a clean one: differences exist but cannot be confirmed as persistent.
Hazard: 0.121 exits per 100 km (0.106 to 0.136), 2.0% per car-stage; gravel 0.140, tarmac 0.102;
2018-2021 0.118, 2022-2023 0.128. Of 259 exits 56.0% rejoin in a later leg and 43.6% never do; the
rejoin share is 64% to 68% before the last quarter of the distance and 28.4% in it, and the 126
classified rejoiners finish far down (mean rank 76% of the field). *Meaning:* use driver and
manufacturer rates only shrunk towards the mean. Tables: [archive](archive/exploration-history.md#5-retirements).

## 6. Event history (`history_value.csv`)

*Measured:* whether the previous edition of the same rally helps: 24 rallies, 47 events with an
earlier edition, 370 matched cars (75.0% of the cars of those events drove the earlier edition).
*Finding:* the previous edition correlates 0.158 (0.037 to 0.270) with the result against 0.271 for
the championship rank, and in a pooled regression it adds 0.085 (-0.037 to 0.197) beyond the
championship (championship 0.280). Event history is not worthless but thin: use it with shrinkage;
it says nothing about drivers new to a rally. Tables: [archive](archive/exploration-history.md#6-event-history).

## Where the signal is and where the noise is

How many slices were looked at: the CSVs of items 2-6 hold 412 rows with an interval or a p-value.
Many are different views of the same cars, but with that many a few cells will be "significant"
by chance (at 5% about one in twenty). A finding in this document needs an interval that excludes
the null and a mechanism.

**Mode A (before the first stage).**

- Signal: the championship standing (Spearman 0.39, 0.33 to 0.45), the entry list, the shakedown
  and the previous edition each carry some information (0.32 to 0.36), and they correlate with
  each other (championship and previous edition 0.28).
- Noise: the four baselines are within each other's noise floor (paired SE 2.3 to 3.5 position
  score points); the winner is predicted first in only 24% to 31% of the events; a position score
  comparison on 58 events cannot see differences below about 5 to 7 points.
- Retirements: differences between rallies are binomial noise. Surface (gravel against tarmac),
  manufacturer and driver show structure that is weak per rally; the split-half correlation of
  drivers is 0.42 with an interval from -0.17 to 0.82.
- Event history adds little beyond the championship (0.085, -0.037 to 0.197).

**Mode B (after each stage).**

- Signal: the current order, and its strength grows with distance: the leader wins 20% in the
  first tenth, 62% at 40-50% and about 91% in the last tenth. The gap per remaining km separates
  strongly (38% to 97%), and the eventual winner is in the top 3 in 71% of the first-quarter
  cut-offs and 100% of the last.
- Noise: the first quarter (a leader wins 26% with a gap of 0-5 s); retirement timing (the hazard is
  about 0.12 per 100 km and no rally stands out, so who goes out is hard to predict); stage-time
  noise (SD 1.0 point of pace per stage, three times the gravel road effect).
- The road position is a small, surface-dependent effect (gravel: about 0.34 points between first
  and last starters, if anything understated); on tarmac the early starters look faster, which
  this design cannot separate from leaders conserving later in the rally.

## What this means for phases 7, 8 and 10

**Phase 7 (mode A).**

- Use the championship standing as the base: it is the best baseline and what the live mode A
  uses. Measure every feature against the noise floor: a gain below about 5 to 7 position score
  points on the 58 events is not distinguishable from noise (`noise_floor.csv`).
- Add driver retirement rates and event history only with shrinkage towards the mean: the
  retirement rate of a driver is noisy (split-half 0.42, interval -0.17 to 0.82) and the previous
  edition adds 0.085 beyond the championship.
- The first full day runs in championship order (72.5% of the first legs with a normal special
  stage, 66% of the second legs), so a separate road-position feature in mode A adds nothing.
- Cold start is rare after 2018 (about 2% of the starters since 2021), so it needs no special
  rule; the WRC27 era of 2027 is unobserved and car and team features may not transfer
  ([CLAUDE.md](../CLAUDE.md)). Allow missing values for the shakedown (2 events lack it).
- Tune on the validation events only; the 58 events limit how many features can be told apart.

**Phase 8 (mode B).**

- Features: the current position, the gap to the leader and to the next car, and above all the gap
  per remaining km (38% to 97% leader win rate). Compute the distance share from the itinerary
  known at the cut-off, not from the final one (the `distance_share` of the frames uses the final
  planned distance).
- The road position of the next leg is known from the standing (reversed in 68% to 70% of legs 3
  and 4); on gravel a first-3 start costs about 0.2 points of pace, which is small next to the
  1.0 point stage noise.
- For cars that are out, use the rejoin probability: about 65% rejoin in a later leg before the
  last quarter of the distance and 28% after it, and rejoiners finish near the back (76% of the
  field).
- Use the stage noise (SD 1.0 point of pace, higher on short stages) to calibrate how much one
  stage should move a prediction.

**Phase 10 (Monte-Carlo simulation).**

- The retirement hazard: 0.121 exits per 100 km (0.106 to 0.136), by surface (gravel 0.140, tarmac
  0.102) and era (0.118 for 2018-2021, 0.128 for 2022-2023), with 2.0% per car-stage.
- The stage-time noise SD of about 1.0 percentage point of the stage winner's time, 1.12 on
  stages shorter than 10 km and 0.96 from 20 km.
- The rejoin probabilities by distance quarter above (65% to 68% before the last quarter, 28% in
  it) and the finishing place of rejoiners.

## How to rerun

```powershell
uv run wrc explore
```

The command rewrites the 14 CSVs in `output/exploration/` from `data/tables/` (about 20 seconds).
It is deterministic: a rerun on the same tables gives identical bytes, so `git status` after a
rerun shows exactly what changed in the data. With a new season only `quality_seasons.csv`
changes (items 2-6 stop at 2023). When the numbers in this file are refreshed, update the
snapshot date at the top. The CSVs are the source of truth; this text is a hand-written reading of
them at the snapshot date.
