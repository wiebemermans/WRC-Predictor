# Test fixtures

`api/` is a trimmed recording of **2022 Rally Japan** (event 212, season id 11, main rally 238).
It was recorded on 2 December 2026 from the WRC API through the project's own client, then cut
down to a small, internally consistent copy. It has the same layout as the raw cache in
`data/raw/` (no `.meta.json` files), and `FixtureTransport` in `tests/conftest.py` serves it as if
it were the API. Tests never read `data/`. The fixture is also replayed with a simulated clock,
hourly around the moments that matter, as the dry run of the automation (`tests/test_live.py`).

## Trimming rules

Only list elements were removed; no value was changed.

- `seasons.json` is unchanged (it also holds ERC seasons, which tests the WRC filter).
  `season-detail__seasonId-11.json` keeps only the round with `eventId` 212.
- Entries: all 11 RC1 entries (36711-36721) plus the first 3 non-RC1 entries by
  `entryListOrder` (36722 Retired, 36723, 36724): 14 entries. Every per-car list (results, stage
  times, stage results, splits, start lists, shakedown) keeps only these entries.
- Stages: 5 of 19 (below). The itinerary keeps the 4 legs with a kept stage (with their
  `startListId`), only the sections with a kept stage, only the kept stages and only the controls
  whose `stageId` is a kept stage. `stages.json` keeps only the kept stages (with `splitPoints`).
- Because rows were removed, positions and diffs have gaps (a kept car can be P7 with P5 missing).
  Never assume they are consecutive.

## Kept stages

| id | no. | status | why |
| --- | --- | --- | --- |
| 4057 | 1 | Interrupted | first stage of the rally |
| 4059 | 2 | Interrupted | `DNF` stage time, `Assessed` source |
| 4067 | 13 | Cancelled | `ToRun` stage times, two null split `startDateTime` |
| 4070 | 16 | Completed | all stage times `Assessed` |
| 4074 | 19 | Completed | last stage of the rally |

## Quirks covered

Swapped RC1 class/group (RC1 only in `group.name`, the class says "Rally1"); cancelled and
interrupted stages; non-starters, a retired and a rejoined RC1 car; `DNF`, `DNS` and `ToRun` stage
time statuses; `Assessed` source; several shakedown runs per car; null split start times; one
start list per leg.

## Quirks NOT covered (synthesized in the tests instead)

A leg without a start list or with an empty-string start list body; a missing shakedown (`[]`); a
stale `Running` stage status; double-encoded UTF-8 names; `Notional` and `Rally2` sources.
