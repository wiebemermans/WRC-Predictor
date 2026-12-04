# Data schema: `data/tables/`

The pipeline stores ten tables of finished events as parquet in `data/tables/`: the calendar
(`events`) and nine tables per event. The schema of every table lives in
`src/wrc_predictor/data/schema.py` and is enforced before every write and after every load
(`conform`). How the data gets there is described in [data_pipeline.md](./data_pipeline.md).

| Table | One row per | Files |
|---|---|---|
| [`events`](#events) | round of a season | `events/{season}.parquet` |
| [`entries`](#entries) | car in the entry list | `entries/{season}/{event_id}.parquet` |
| [`results`](#results) | classified car in the final result | `results/{season}/{event_id}.parquet` |
| [`stages`](#stages) | stage of the itinerary | `stages/{season}/{event_id}.parquet` |
| [`split_points`](#split_points) | split point of a stage | `split_points/{season}/{event_id}.parquet` |
| [`stage_times`](#stage_times) | car per stage | `stage_times/{season}/{event_id}.parquet` |
| [`stage_results`](#stage_results) | classified car after each stage | `stage_results/{season}/{event_id}.parquet` |
| [`splits`](#splits) | car per stage per split point | `splits/{season}/{event_id}.parquet` |
| [`start_lists`](#start_lists) | car per itinerary leg | `start_lists/{season}/{event_id}.parquet` |
| [`shakedown`](#shakedown) | shakedown run of a car | `shakedown/{season}/{event_id}.parquet` |

Every table starts with the columns `season` and `event_id` (in `events` followed by `round`).
Load a table of all seasons, or of some, with:

```python
from wrc_predictor.data.store import load_table
from wrc_predictor.paths import TABLES_DIR

entries = load_table(TABLES_DIR, "entries")
stages = load_table(TABLES_DIR, "stages", seasons=[2022, 2023])
```

## Dtype conventions

| Dtype | Meaning |
|---|---|
| `int64`, `float64`, `bool` | Never hold missing values (a missing value is an error when the table is built). |
| `Int64`, `boolean` | Nullable integer and boolean; missing is `<NA>`. |
| `str` | The pandas string dtype; missing is `NaN`. |
| `datetime64[ms, UTC]` | An instant in UTC, millisecond precision. |
| `datetime64[ms]` | A calendar date at midnight, without time zone: the local date of the event. |

Durations are integer milliseconds (`*_ms`) and distances are kilometres (`*_km`). Each table has a
key (no duplicates, no missing key values) and a fixed sort order; both are listed per table.

## Tables

All ids (`event_id`, `entry_id`, `stage_id`, ...) are the API's own integer ids. `entry_id` is
specific to an event: the same driver has a different `entry_id` in every event. `driver_id` links
the events of 2018–2025 and, separately, those of one later season, but not across the 2025/2026
boundary (see [Data quirks](./data_pipeline.md#data-quirks-and-how-each-is-handled)); the frames
link drivers across events by name (`driver_key`). A column that has no API field is marked
"derived".

### `events`

The calendar of a season, one row per round. Key: `event_id`. Sort: `round`, `event_id`.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | the season being fetched | Season (year). |
| event_id | int64 | `seasonRounds[].eventId` | Event id. |
| round | int64 | `seasonRounds[].order` | Round number in the season. |
| name | str | `event.name` | Name of the rally. |
| slug | str | `event.slug` | URL name on wrc.com. |
| location | str | `event.location` | Place. |
| country | str | `event.country.name` | Country. |
| country_iso3 | str | `event.country.iso3` | Three-letter country code. |
| start_date | datetime64[ms] | `event.startDate` | First day (calendar date). |
| finish_date | datetime64[ms] | `event.finishDate` | Last day (calendar date). |
| surface_raw | str | `event.surfaces` | Surface text as delivered; missing if blank. |
| surface | str | derived from `surfaces` | `gravel`, `tarmac`, `snow` or `mixed`; missing if unknown. |
| has_data | boolean | derived | Missing: not fetched yet. True: stored. False: listed without data. |

### `entries`

The entry list: one row per car, including non-starters. Key: `event_id`, `entry_id`. Sort: the key.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | `eventId` | Event id. |
| entry_id | int64 | `entryId` | Entry id (per event). |
| car_number | str | `identifier` | Car number as text. |
| driver_id | int64 | `driverId` | Driver id; per season since 2026 (the API renumbered all people), so it does not link events across the 2025/2026 boundary. |
| driver_first_name | str | `driver.firstName` | First name (text repaired). |
| driver_last_name | str | `driver.lastName` | Last name (text repaired). |
| driver_code | str | `driver.code` | Three-letter driver code. |
| driver_country_iso3 | str | `driver.country.iso3` | Nationality. |
| codriver_id | Int64 | `codriverId` | Co-driver id. |
| codriver_first_name | str | `codriver.firstName` | Co-driver first name (repaired). |
| codriver_last_name | str | `codriver.lastName` | Co-driver last name (repaired). |
| manufacturer_id | Int64 | `manufacturerId` | Manufacturer id. |
| manufacturer | str | `manufacturer.name` | Manufacturer (repaired). |
| entrant_id | Int64 | `entrantId` | Entrant (team) id. |
| entrant | str | `entrant.name` | Entrant (repaired). |
| vehicle_model | str | `vehicleModel` | Car model (repaired). |
| group_name | str | `group.name` | Name of the group. |
| class_name | str | `eventClasses[].name` | The class names joined with `", "`. |
| is_rc1 | bool | derived | The entry is in the top class: "RC1" is the group name or a class name. |
| priority | str | `priority` | Priority category as delivered. |
| eligibility | str | `eligibility` | Eligibility as delivered. |
| entry_list_order | Int64 | `entryListOrder` | Position in the published entry list; 0 for every 2018 entry (treated as missing), otherwise it looks like the organiser's seeding. |
| final_status | str | `status` | Status at the end of the event; a **label**, see [Labels](#labels). |

### `results`

The final classification as published, classified cars only (finishers and rejoined cars). A car
that retired for good is not in this table. Key: `event_id`, `entry_id`. Sort: `event_id`,
`position`, `entry_id`. This whole table is a **label**.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| entry_id | int64 | `entryId` | Entry id. |
| position | Int64 | `position` | Overall position, over all classes. |
| stage_time_ms | Int64 | `stageTimeMs` | Time of the stage the line refers to (for the final result as delivered). |
| penalty_ms | Int64 | `penaltyTimeMs` | Penalty time. |
| total_ms | Int64 | `totalTimeMs` | Total rally time. |
| diff_first_ms | Int64 | `diffFirstMs` | Gap to the leader. |
| diff_prev_ms | Int64 | `diffPrevMs` | Gap to the car in front. |

### `stages`

One row per stage of the itinerary, with its leg and section. Key: `event_id`, `stage_id`. Sort:
`event_id`, `number`, `stage_id`. `status` is final-state information, see [Labels](#labels).

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | `eventId` | Event id. |
| stage_id | int64 | `stageId` | Stage id. |
| number | int64 | `number` | Stage number in the rally. |
| code | str | `code` | Stage code such as `SS1`. |
| name | str | `name` | Stage name (repaired). |
| distance_km | float64 | `distance` | Length of the stage in km. |
| stage_type | str | `stageType` | Type, for example `SpecialStage`, `PowerStage`. |
| status | str | `status` | `Completed`, `Interrupted`, `Cancelled` or `Running`; final state. |
| leg_id | int64 | `itineraryLegId` | Leg (day) id. |
| leg_order | int64 | leg `order` | Leg number, 1 for the first day. |
| leg_date | datetime64[ms] | leg `legDate` | Date of the leg. |
| start_list_id | Int64 | leg `startListId` | Start list of the leg; missing if the leg has none. |
| section_order | int64 | section `order` | Section number within the leg. |
| first_car_due_utc | datetime64[ms, UTC] | `StageStart` control `firstCarDueDateTime` | Planned start of the first car. |

### `split_points`

The split points of each stage, from `stages.json`. This is the only source of their order and
distance. Key: `event_id`, `split_point_id`. Sort: `event_id`, `stage_id`, `number`.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| stage_id | int64 | stage `stageId` | Stage id. |
| split_point_id | int64 | `splitPointId` | Split point id. |
| number | int64 | `number` | Order of the split point on the stage. |
| distance_km | float64 | `distance` | Distance from the start in km. |

### `stage_times`

The time of each car on each stage. Only stages that had started when the event was fetched are
present. Key: `event_id`, `stage_id`, `entry_id`. Sort: the key.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| stage_id | int64 | stage id of the request | Stage id. |
| entry_id | int64 | `entryId` | Entry id. |
| elapsed_ms | Int64 | `elapsedDurationMs` | Time on the stage; missing for cars without a time. |
| status | str | `status` | `Completed`, `DNS`, `DNF`, ... see [Known values](#known-values-per-column). |
| source | str | `source` | `Default`, `Notional`, `Assessed` or `Rally2`. Pace features use `Default` only. |
| position | Int64 | `position` | Position on the stage. |
| diff_first_ms | Int64 | `diffFirstMs` | Gap to the stage winner. |
| diff_prev_ms | Int64 | `diffPrevMs` | Gap to the car in front. |

### `stage_results`

The overall classification after each stage (the same shape as `results`, one set per stage). Key:
`event_id`, `stage_id`, `entry_id`. Sort: the key.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| stage_id | int64 | stage id of the request | The stage after which this is the classification. |
| entry_id | int64 | `entryId` | Entry id. |
| position | Int64 | `position` | Overall position after the stage, over all classes. |
| stage_time_ms | Int64 | `stageTimeMs` | The car's cumulative time up to and including this stage, without penalty (`total_ms = stage_time_ms + penalty_ms`). |
| penalty_ms | Int64 | `penaltyTimeMs` | Cumulative penalty time up to this stage. |
| total_ms | Int64 | `totalTimeMs` | Total time after the stage, rounded down to 100 ms (only Power Stage times have millisecond precision). |
| diff_first_ms | Int64 | `diffFirstMs` | Gap to the overall leader. |
| diff_prev_ms | Int64 | `diffPrevMs` | Gap to the car in front. |

### `splits`

The split times of each car on each stage. Key: `event_id`, `stage_id`, `entry_id`,
`split_point_id`. Sort: the key. Order the split points with `split_points.number`.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| stage_id | int64 | stage id of the request | Stage id. |
| split_point_id | int64 | `splitPointId` | Split point id. |
| entry_id | int64 | `entryId` | Entry id. |
| elapsed_ms | Int64 | `elapsedDurationMs` | Time from the start to the split point. |
| start_utc | datetime64[ms, UTC] | `startDateTime` | Start time of the car on this stage. |

### `start_lists`

The start list of each leg: the road order. Legs without a start list have no rows. Key:
`event_id`, `leg_id`, `entry_id`. Sort: `event_id`, `leg_order`, `start_order`, `entry_id`.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| leg_id | int64 | leg `itineraryLegId` | Leg (day) id. |
| leg_order | int64 | leg `order` | Leg number. |
| start_list_id | int64 | `startListId` | Start list id. |
| published_status | str | `publishedStatus` | Publication status, `Published` so far. |
| entry_id | int64 | `entryId` | Entry id. |
| start_order | Int64 | `order` | Position in the road order. |
| start_utc | datetime64[ms, UTC] | `startDateTime` | Planned start time. |

### `shakedown`

All shakedown runs of all cars. Key: `event_id`, `shakedown_time_id`. Sort: `event_id`, `entry_id`,
`shakedown_number`, `run_number`.

| Column | Type | Source (API field) | Meaning |
|---|---|---|---|
| season | int64 | derived | Season. |
| event_id | int64 | derived | Event id. |
| shakedown_time_id | int64 | `shakedownTimeId` | Id of the run. |
| entry_id | int64 | `entryId` | Entry id. |
| shakedown_number | int64 | `shakedownNumber` | Which shakedown (see below). |
| run_number | int64 | `runNumber` | Run of the car; 1 to 7 (92 RC1 cars have 5 or more runs). |
| run_ms | Int64 | `runDurationMs` | Time of the run. |

All runs of a car are returned under `shakedownNumber=1`; the pipeline also asks the higher numbers
up to the event's `shakedownCount`. The best run of a car is chosen by the feature, not here.

## Labels

These columns describe the end of the event. They are **never a feature for the same event**.

- `entries.final_status`: `Entry`, `Retired`, `Rejoined`, `NonStarter` and more describe the end of
  the event. When replaying to cut-off k, derive who runs, retired or rejoined from the stage times
  up to k.
- The whole `results` table: the final classification.
- `events.has_data`: says whether the event has been fetched, so it is bookkeeping, not rally data.
- `stages.status`: the final state of each stage. Whether a stage was cancelled or interrupted is
  only known afterwards. For mode A, the total distance of the rally must therefore not drop stages
  that were cancelled later.

## Leakage notes

- **Mode B at cut-off k uses stages 1..k only.** Running, retired and rejoined cars are derived from
  `stage_times` of those stages, not from `entries.final_status` or `results`.
- **`stage_results` is fetched after the rally.** The lines after stage k can already include
  penalties that were applied after stage k. Rebuild the standing after stage k from the
  `stage_times` of stages 1..k where this matters.
- **Start lists by leg.** The start list of leg d may be used only from the end of leg d-1, because
  it is set by the standings of the previous day.
- **The car set is the RC1 cars that started**: those with a stage-time row that is not `DNS` on
  the first stage that has times, not the entry list, which still contains non-starters. See [Car set and
  target](./evaluation.md#car-set-and-target).
- **Stage order is `(leg_order, number)`.** The stage `number` alone is not chronological (2020
  Rally Sweden) and stage ids are not ordered at all.
- **Penalty times for Rally2 restarts are entered afterwards.** A car that drops out and rejoins
  gets a time for every stage it missed (fastest time plus 7 or 10 minutes, source `Rally2` or
  `Assessed`), entered once it rejoins. In the final data they describe the future; see
  [Stage cut-off replay](./evaluation.md#stage-cut-off-replay) for how they are recognised.
- **`stage_results` drops cars that retire for good and keeps cars that will rejoin.** Its
  membership is final-state information.
- **Entry list order.** `entries.entry_list_order` is 0 for every 2018 entry (missing); otherwise
  it looks like the organiser's seeding and is published before the event.

## Known values per column

`KNOWN_VALUES` in `schema.py` lists the values seen so far for the columns below. A value that is
not in the list only gives a warning during the fetch, it never stops a run.

| Table.column | Known values |
|---|---|
| `stages.status` | `Completed`, `Interrupted`, `Cancelled`, `Running` |
| `stages.stage_type` | `SpecialStage`, `SuperSpecialStage`, `PowerStage`, `HeadToHeadSuperSpecialStage` |
| `stage_times.status` | `Completed`, `DNS`, `DNF`, `ToRun` (also in finished events), `Problem`, `Running` (stale) |
| `stage_times.source` | `Default`, `Notional`, `Assessed`, `Rally2` |
| `entries.final_status` | `Entry`, `Retired`, `Rejoined`, `NonStarter`, `ForceMajeure`, `NotAuthorised`, `Out`, `Excluded` |
| `start_lists.published_status` | `Published` |

This is every value the 2018–2026 backfill saw (December 2026). Over all entries `final_status`
is `Entry` 3,755 times, `Retired` 1,351, `Rejoined` 1,150, `NonStarter` 293, `NotAuthorised` 16,
`ForceMajeure` 11, `Out` 8 and `Excluded` 6.

## Deliberately not resolved in the tables

The tables keep what the API delivers. Special cases are handled, and documented, by the feature or
metric that uses them.

- **Assessed, Notional and Rally2 times are kept** with their `source`. Pace features use `Default`
  only.
- **DNS and DNF rows** exist in `stage_times` with a null `elapsed_ms`.
- **Interrupted and cancelled stages** stay in `stages` with their `status`, and may or may not have
  stage times.
- **Rejoined cars** (Rally2 rules) are classified, usually far down in `results`. "Entries minus
  results" is not the same as "retired".
- **Positions are over all classes.** `results.position` and `stage_results.position` count every
  car; renumber the RC1 cars yourself (1..k).
- **Positions and gaps in `results` are the API's.** They are not recomputed.
- **Shakedown keeps all runs.** The feature chooses the best run.
- **Missing start lists.** The road order of such a leg is rebuilt from `splits.start_utc`; that
  column is null in a few rows, and stages without split points have no start times.
- **Missing data stays missing.** A car without a time has `NA`, not 0.

## From API response to table

- **Pydantic models** (`data/models.py`) describe only what the pipeline uses. Unknown fields are
  ignored; every field that the API can null or omit is optional. A response with an unexpected
  shape raises an error that names the endpoint.
- **Plain-text statuses.** Status, source and type fields stay plain strings, so a value that was
  never seen before does not break a run.
- **Only the integer `*Ms` durations are used.** The ISO and .NET duration strings and all `*Local`
  datetimes are unreliable and are not read.
- **UTC times without offset become timezone-aware.** The API sends UTC instants without an offset;
  the models mark them as UTC. Dates (`startDate`, `finishDate`, `legDate`) stay calendar dates.
- **Names are repaired in the tables only.** Double-encoded UTF-8 is repaired for names, teams,
  vehicle models, locations and stage names; the raw cache stays untouched.
- **`class_name` joins the class names** of an entry with `", "`, so a car with several classes
  gets one text. `group_name` is the group name as delivered.
