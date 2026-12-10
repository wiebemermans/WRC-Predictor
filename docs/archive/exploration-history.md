# Exploration history: the numbers of items 1-6

Archived from docs/exploration.md on 2026-12-10; numbers are a snapshot (4 December 2026), the CSVs
in `output/exploration/` are the source of truth. Read this when you need the full tables, the
intervals or the reasoning behind a finding of [exploration.md](../exploration.md); the findings,
the method and what they mean for phases 7, 8 and 10 stay there. The CSV behind each item is named
in the item's block in exploration.md.

## 1. Data quality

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
([data_pipeline.md](../data_pipeline.md#data-quirks-and-how-each-is-handled)); the check finds no
conflict. After 2018 a new driver is rare (under 8%, and 2.3% or less since 2021), so a cold-start
rule matters little for mode A, though the WRC27 era of 2027 is not observed at all.

## 2. Does the leader after stage k win?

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

## 3. Road order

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

## 4. Mode A signals and the noise floor

The four mode A baselines, 58 events of 2019-2023 (the same events as the validation rows of
[evaluation.md](../evaluation.md#baseline-scores)):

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

## 5. Retirements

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

## 6. Event history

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
