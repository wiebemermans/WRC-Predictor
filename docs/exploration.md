# Exploration

This document is the result of phase 6 of the [roadmap](../WRC-prediction-model-roadmap.md): what
the stored 2018-2026 history says before any feature or model is built. It answers six questions:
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

| Check | Result |
|---|---|
| Events listed / with data | 9 seasons, 111 events with data (2019: 13 of 14, 2020: 7 of 8) |
| RC1 starters | 1,188; mean field 12.8 (2018) falling to 9.0 (2024), 10.5 (2026) |
| Legs without start-list rows | 12 legs in 11 events: 2018: 4 (3 events), 2019: 1, 2020: 1, 2021: 1, 2023: 3, 2024: 1, 2025: 1 |
| Shakedown missing | 2021 Monte-Carlo and 2023 Acropolis; coverage of RC1 starters elsewhere 97.0% (2018) to 100% |
| Surfaces | 65 gravel, 34 tarmac, 9 snow, 3 mixed; 10 filled by an override although the API value is blank (2018: 7, 2020: 3) |
| Stages | 2,063; 153 Interrupted, 24 Cancelled |
| Interrupted share of the planned distance | 5.8% (2025) to 11.3% (2019) |
| Cancelled share of the planned distance | 0% (2024) to 7.0% (2020) |
| Stage-time source of RC1 rows | `Default` 91.9% to 95.6%; `Assessed` 1.05% (2026) to 8.2% (2022); `Notional` only from 2024 (0.2% to 1.5%); `Rally2` 0.7% (2024), 0.6% (2025), 4.2% (2026) |
| Start list against actual start order | mean Spearman 0.90 (2020) to 0.99 (2025); 76% (2019) to 93% (2023) of the stages at least 0.99 |
| Stages without split start times | 3, all in 2018 |
| `driver_key` conflicts | none: no key with two ids and no id with two keys in any season |
| Cold start (no earlier RC1 start of the driver) | 17.4% (2018), 6.8%, 7.9%, 2.3%, 0.7% (2022), 1.7%, 1.7%, 2.0%, 0.7% (2026) |

What it means. The data is complete enough to model on, and the exceptions are few and known: the
12 legs without start-list rows can be rebuilt from the split start times (the start order and the
splits agree closely after 2021), the two missing shakedowns are handled by allowing missing
values, and `Default` times are 92% to 96% of what we see, so pace features lose little by
ignoring the rest. Interrupted stages are 6% to 11% of the planned distance in every season, so
"distance driven" must come from the stages that were actually timed. The 2026 renumbering of
driver ids is why drivers are linked by `driver_key`
([data_pipeline.md](data_pipeline.md#data-quirks-and-how-each-is-handled)); the check finds no
conflict. After 2018 a new driver is rare (under 8%, and 2.3% or less since 2021), so a cold-start
rule matters little for mode A, though the WRC27 era of 2027 is not observed at all.

## 2. Does the leader after stage k win? (`leader_wins.csv`, `winner_position.csv`)

One row per event and cut-off, the last cut-off of each event left out (there the leader always
wins): 1,224 rows over 71 events; the leader wins in 62.1% (55.7% to 68.1%). By the share of the
planned distance driven:

| Distance | 0-10% | 10-20% | 20-30% | 30-40% | 40-50% | 50-60% | 60-70% | 70-80% | 80-90% | 90-100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Leader wins | 19.7% | 34.1% | 40.7% | 52.3% | 62.3% | 70.3% | 69.7% | 83.5% | 92.9% | 90.7% |
| Interval | 12.6-27.1 | 23.4-46.4 | 30.3-51.4 | 40.0-63.9 | 50.4-72.8 | 58.9-81.1 | 57.6-81.5 | 73.1-92.4 | 86.8-97.5 | 81.5-98.0 |

By the gap to the car in second place (seconds) the rate is 27.6% (20.9% to 34.3%) for 0-2, 45.5%
(36.2% to 54.5%) for 2-5, 57.5% (47.6% to 67.9%) for 5-10, 69.6% (58.6% to 80.8%) for 10-20, 83.7%
(73.3% to 92.3%) for 20-30 and 89.6% (80.1% to 96.4%) for 30-60. Gaps of 60 s and more are all
wins but small (27 cut-offs). Per remaining kilometre, which combines gap and distance
left, the separation is sharper:

| Gap per remaining km (s/km) | 0-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 | 1 and more |
|---|---|---|---|---|---|---|
| Leader wins | 37.6% | 65.1% | 71.3% | 85.8% | 97.4% | 95.6% |
| Interval | 30.8-44.6 | 50.7-78.8 | 59.2-82.7 | 77.4-93.1 | 93.9-100 | 87.5-100 |
| Cut-offs | 540 | 146 | 150 | 183 | 114 | 91 |

Stages completed give 22.5% (12.7% to 32.4%) after stage 1, 36.6% after 3, 50.2% for 6-8, 72.4% for
9-12 and 87.0% (79.8% to 93.0%) for 13-16 stages. The same gap means different things early and
late: a gap of 0-5 s is a 25.8% (18.5% to 34.0%) leader in the first quarter of the distance, and
55.3% (35.3% to 74.1%) in the last; a gap of 5-15 s is 35.6% (20.0% to 50.6%) early and 92.9%
(85.7% to 98.4%) in the last quarter (`gap_by_distance` rows).

The eventual winner is in the top 3 at 71.0% (62.8% to 78.7%) of the cut-offs in the first quarter,
89.1% in the second, 95.2% in the third and 100% in the last (`winner_position.csv`). Its mean
position is 2.99, 1.88, 1.43 and 1.11 by quarter. At no non-final cut-off was the eventual
winner out of the rally.

What it means. For mode B the current order is a strong base that gets better with distance, and
the gap is what separates a safe lead from an open one: the gap per remaining km spans 38% to 97%.
The leader's win rate is still only about 50% at 30-40% of the distance, so there is room for a
model early and little room late. Caveat for features: `distance_share` divides by the planned
distance of the whole itinerary, including stages that were cancelled later (the final state). A
live feature must use the itinerary as known at the cut-off.

## 3. Road order (`road_rules.csv`, `road_effect.csv`, `stage_noise.csv`)

**Day types.** Road order is almost a function of the standing, so a raw correlation of road
position and pace mostly measures driver strength. Per leg (2018-2023, 258 legs):

| Leg | Legs | Spearman with championship | Spearman with previous standing | Seeded | Reversed | Other |
|---|---|---|---|---|---|---|
| 1, with a normal special stage | 40 | 0.49 | | 72.5% | 0% | 25.0% |
| 1, only super specials / head-to-heads | 29 | -0.71 | | 6.9% | 0% | 93.1% |
| 2 | 71 | 0.61 | 0.16 | 66.2% | 18.3% | 14.1% |
| 3 | 71 | -0.24 | -0.78 | 0% | 67.6% | 31.0% |
| 4 (46 with a normal special stage, 1 without) | 47 | -0.28 | -0.73 | 0% | 70.2% | 27.7% |

The remaining 1.4% to 2.5% of legs are `unknown` (the 2018 opener). The first day follows the
championship only when it has a normal special stage; a leg of only super specials (a Thursday
night) starts in a different order, often close to the reverse of the seeding (Spearman -0.71). In
rallies with such a Thursday leg, leg 2 is the first full day. The reversal became the rule over
time: in 2023 legs 3 and 4 were reversed in 13 of 13 and 10 of 10 legs (Spearman -0.997 and
-1.00 with the previous standing), in 2018 in 23% of the third legs (-0.26).

**Effect on pace** (`road_effect.csv`, 8,643 car-stages, 71 events). Mean residual in percentage
points of the stage winner's time (positive is slower than the driver's and the stage's average):

| Surface, day type | First 3 | Middle | Last 3 |
|---|---|---|---|
| Gravel, all days (40 events) | +0.21 (0.14 to 0.29) | -0.05 (-0.09 to -0.01) | -0.13 (-0.19 to -0.07) |
| Gravel, seeded days | +0.24 (0.17 to 0.32) | -0.08 (-0.13 to -0.03) | -0.16 (-0.25 to -0.07) |
| Gravel, reversed days | +0.14 (0.02 to 0.25) | +0.01 (-0.06 to 0.09) | -0.09 (-0.16 to -0.04) |
| Tarmac, all days (22 events) | -0.20 (-0.27 to -0.12) | +0.01 (-0.02 to 0.04) | +0.19 (0.12 to 0.26) |
| Tarmac, seeded days | -0.20 (-0.33 to -0.07) | +0.05 (-0.01 to 0.11) | +0.19 (0.08 to 0.30) |
| Tarmac, reversed days | -0.15 (-0.23 to -0.08) | -0.11 (-0.24 to -0.01) | +0.19 (0.10 to 0.28) |

The raw per-stage Spearman of road position and pace (positive: later cars are slower) is -0.24
(-0.30 to -0.18) on gravel and +0.02 (-0.05 to 0.09) on tarmac; on seeded days +0.20 (0.09 to
0.30) on gravel and +0.50 (0.34 to 0.63) on tarmac, on reversed days -0.59 (-0.66 to -0.51) and
-0.26 (-0.44 to -0.08). That is the driver-strength confound at work: where the strongest drivers
start first (seeded) the raw relation is positive, where they start last (reversed) negative.
Snow (6 events) and mixed (3 events) are too small to say anything; their rows are flagged
`small`.

**Stage noise** (`stage_noise.csv`). The SD of the residual is 1.01 points overall: 1.02 on gravel,
1.00 on tarmac, 1.02 on snow, 0.92 on mixed, and larger on short stages (1.12 below 10 km, 1.01 for
10-20 km, 0.96 from 20 km). Bookkeeping of the 13,443 timed RC1 car-stages: 952 not `Default`, 917
interrupted, 1,288 of a special type, 782 after the car had been out, 17 without road position,
532 incidents, 312 cars with a single day, leaving 8,643.

Caveats, which matter more here than anywhere else in this document.

- The estimate is a contrast within driver and rally, not a causal effect.
- On reversed days the leaders start last. If they conserve their lead on the last day, they are
  slow while starting last, which works against a "clean road is faster" effect: the sweeping cost
  on gravel is if anything understated.
- On seeded days the strongest drivers start first and, if they lead, often conserve later. That
  makes their pace on seeded days look relatively fast against their own average. The tarmac
  "first 3 are faster" result may partly be that artifact, and the design cannot separate it from
  a real effect of a dirty line on tarmac.
- On reversed days the leaders were relatively fast before (regression to the mean), which pushes
  "last 3" towards slower.

What it means. On gravel the first starters lose about 0.34 percentage points to the last ones
(+0.21 against -0.13, about 2 s on a 10-minute stage). The stage noise SD of about 1.0 point is
three times that, so the road position explains a small part of one stage and cannot be read from
one stage. On tarmac the sign is the opposite: the early starters are faster. That fits the dirt
that cars cutting corners drag onto a tarmac road, but it may partly be the artifact described
above; this design cannot tell the two apart. For phase 7 this means: the first full day runs in
championship order (72.5% of the first legs with a normal special stage, 66% of the second legs),
so a road-position feature in mode A adds nothing beyond the championship. For phase 8 it matters
for the next day:
tomorrow's road order is known from today's standing (reversed in 68% to 70% of legs 3 and 4),
and on gravel the first starters carry a small penalty.

## 4. Mode A signals and the noise floor (`signals_summary.csv`, `noise_floor.csv`)

The four mode A baselines, 58 events of 2019-2023 (the same events as the validation rows of
[evaluation.md](evaluation.md#baseline-scores)):

| Signal | Spearman | Position score | Winner predicted first | Winner in predicted top 3 | Mean winner rank |
|---|---|---|---|---|---|
| championship | 0.389 (0.327 to 0.448) | 27.0 (20.9 to 32.7) | 29.3% (17.2 to 41.4) | 69.0% (56.9 to 81.0) | 3.17 |
| entry list | 0.357 (0.293 to 0.424) | 24.4 (17.8 to 30.9) | 24.1% (13.8 to 36.2) | 60.3% (48.3 to 72.4) | 3.66 |
| shakedown | 0.332 (0.246 to 0.410) | 24.7 (17.9 to 31.2) | 31.0% (19.0 to 43.1) | 63.8% (51.7 to 75.9) | 3.57 |
| previous edition | 0.317 (0.238 to 0.387) | 22.4 (15.4 to 29.2) | 27.6% (17.2 to 39.7) | 50.0% (37.9 to 62.1) | 3.86 |

**Noise floor.** The SD of one signal's position score over events is 22.7 (championship), 25.6
(entry list), 25.9 (shakedown) and 27.4 (previous edition), so the standard error of a mean is
3.0 to 3.6 points. Differences are paired on the same events (signal minus other):

| Pair | Mean difference | SD | Paired SE | Interval |
|---|---|---|---|---|
| championship - entry list | +2.7 | 17.7 | 2.3 | -1.8 to 7.0 |
| championship - shakedown | +2.4 | 24.7 | 3.2 | -3.7 to 8.7 |
| championship - previous edition | +4.6 | 25.0 | 3.3 | -2.1 to 10.9 |
| entry list - shakedown | -0.3 | 23.3 | 3.1 | -6.2 to 5.9 |
| entry list - previous edition | +1.9 | 25.1 | 3.3 | -4.8 to 8.5 |
| previous edition - shakedown | -2.2 | 26.9 | 3.5 | -9.0 to 4.8 |

No pair differs: the baselines are within each other's noise, and a model has to improve the
position score by roughly twice the paired SE, about 5 to 7 points, before the difference means
anything on these 58 events.

By slice (each with 5 to 32 events, so wide): round 1 events (5) score best for every signal
(championship Spearman 0.45, position score 51.8 with an interval of 16.4 to 76.8; shakedown 0.56
and 58.2); tarmac (19 events) scores higher than gravel (32 events) for the championship
(Spearman 0.46 against 0.37, position score 33.2 against 24.5), with overlapping intervals; the
championship Spearman is 0.31 to 0.44 in every season.

What it means. The pre-event signal is weak: about 0.39 Spearman, and a winner picked first in 29%
of the events (chance would be about 1 in 10 with fields of 9 to 13 cars). The championship is the
best baseline and the one the automation uses, but not significantly so. Phase 7 starts from the
championship and has to prove an improvement against the noise floor above.

## 5. Retirements (`retirement_*.csv`, `rejoin.csv`)

782 cars in 71 events (2018-2023).

| Outcome | Rate | Interval |
|---|---|---|
| Not classified | 15.5% | 13.2% to 17.7% |
| Out at the end | 14.5% | 12.3% to 16.5% |
| Ever out (missed a stage) | 30.1% | 26.7% to 33.4% |

The two eras are indistinguishable (2018-2021 against 2022-2023: out at the end 14.3% against
14.8%, ever out 29.7% against 30.8%; intervals overlap completely; two points are no trend).

**Beyond chance?** The dispersion check (`retirement_dispersion.csv`):

| Grouping | Groups | Ever out: SD observed / expected, p | Out at the end: p |
|---|---|---|---|
| Event | 71 | 0.145 / 0.137, p = 0.24 | 0.98 |
| Rally (same rally over seasons) | 24 | 0.090 / 0.079, p = 0.16 | 0.98 |
| Season | 6 | 0.030 / 0.037, p = 0.64 | 0.14 |
| Surface | 4 | 0.058 / 0.028, p = 0.005 | 0.18 |
| Manufacturer | 4 | 0.056 / 0.028, p = 0.006 | 0.034 |
| Driver (at least 10 starts) | 19 | 0.111 / 0.072, p = 0.0005 | 0.002 |

Between events and rallies, retirement rates are at the binomial level: which rally it is says
nothing about the risk. Structure is in surface (gravel 34.7% ever out, 30.6% to 38.7%, against
tarmac 26.1%, 20.0% to 32.2%; snow 22.9% and mixed 13.9% are small), manufacturer (ever out Ford
38.2%, 31.8% to 44.7%; Citroën 32.8%; Hyundai 26.6%; Toyota 25.2%, 20.6% to 30.2%; out at the end
19.3% for Ford against 10.1% for Toyota) and driver. Of the 14 drivers with at least 20 starts the
ever-out rate runs from 15.3% (Ogier, 59 starts, 6.8% to 25.4%) to 63.3% (Loubet, 30 starts, 46.7%
to 80.0%); the drivers are not ranked here, because most neighbours lie within each other's
intervals.
Are those differences stable? The split-half correlation of the driver's ever-out rate (events in
date order split alternately, 18 drivers with at least 12 starts) is 0.42 with an interval of
-0.17 to 0.82 (out at the end 0.28, -0.30 to 0.69; not classified 0.31, -0.27 to 0.71). A driver
who was out at the previous event is out again in 31.3% (24.5% to 37.6%) against 29.4% (25.8% to
32.9%) after a clean event. That is a difference of about 2 points with overlapping intervals. So
driver differences exist (the dispersion) but cannot be confirmed as persistent with this sample.

**Hazard** (`retirement_hazard.csv`). 259 exits over 12,814 car-stages at risk and 213,794 km: 0.121
exits per 100 km (0.106 to 0.136), 2.0% per car-stage, about 0.33 exits per car and event. Gravel
0.140 (0.121 to 0.158) per 100 km, tarmac 0.102 (0.075 to 0.135), snow 0.105 and mixed 0.047
(small). By era 0.118 (0.098 to 0.141) for 2018-2021 and 0.128 (0.105 to 0.151) for 2022-2023.

**Rejoin** (`rejoin.csv`). Of the 259 exits 56.0% (50.2% to 61.3%) rejoin in a later leg, 0.4% in
the same leg and 43.6% (38.3% to 49.3%) never rejoin; 49.0% (42.9% to 55.1%) of the exits end with
the car classified. It depends on when the car goes out:

| Exit in distance quarter | 0-25% | 25-50% | 50-75% | 75-100% |
|---|---|---|---|---|
| Exits | 63 | 68 | 61 | 67 |
| Rejoins in a later leg | 65.1% | 67.6% | 63.9% | 28.4% |
| Never rejoins | 34.9% | 32.4% | 36.1% | 70.1% |
| Classified at the end | 60.3% | 54.4% | 55.7% | 26.9% |

The 126 classified rejoiners finish far down: their mean rank is 76% of the field (median 79%).

What it means. Retirement is a hazard of about 0.12 per 100 km, higher on gravel, with
no difference between rallies beyond that. Per-driver and per-manufacturer rates carry some
information but are noisy, so they should enter a model shrunk towards the mean. A car that is out
rejoins the next day more often than not (about two in three before the last quarter), and when
it does, it is classified in 126 of 146 cases (86%) and ends near the back.

## 6. Event history (`history_value.csv`)

24 rallies (rally keys) appear in 71 events: 4 once, 8 twice, 4 three times, 3 four times, 3 five
times and 2 six times. Consecutive editions are one season apart in 41 of 47 cases, two seasons
in 4 and three or more in 2. For the 47 events with an earlier edition, 75.0% (71.3% to 78.4%) of
their 496 cars drove that edition (matched by `driver_key`).

On the 370 matched cars (percentile ranks within the matched cars, the selection of drivers who
drove an earlier edition):

| Measure | Value | Interval |
|---|---|---|
| Spearman, previous edition against result | 0.158 | 0.037 to 0.270 |
| Spearman, championship rank against result | 0.271 | 0.174 to 0.371 |
| Correlation championship rank and previous edition | 0.277 | 0.169 to 0.377 |
| Pooled regression `y ~ 1 + championship + previous`: championship | 0.280 | 0.175 to 0.378 |
| Pooled regression: previous edition | 0.085 | -0.037 to 0.197 |
| Pooled regression: intercept | 0.358 | 0.280 to 0.440 |

What it means. The previous edition is available for three of four cars and correlates 0.16 with
the result, but beyond the championship rank it adds 0.085 with an interval that includes zero
(a coefficient of 0.28 for the championship). Event history is not worthless but it is thin, and
it has to be used with shrinkage. The selection matters: it says nothing about drivers new to a
rally.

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
