# Data pipeline

How data gets from the WRC API into `data/raw/` and `data/tables/`: the rules for using the API,
the endpoints, the raw cache, the `wrc fetch` commands, the storage and why the tables are in Git,
the data quirks and how each is handled, and the live behaviour of the API. Read it before touching
the client, the parsing or the fetch, or when a number in the tables looks odd (the quirks list).
Table columns are in [data_schema.md](data_schema.md).

## Source and rules for using the API

Rally data comes from the undocumented JSON API behind wrc.com. It needs no key and has no
published terms of service; this project uses it for personal, non-commercial purposes only. The
old host `api.wrc.com` is gone. The current host, also the default of `api.base_url`, is:

```text
https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api/
```

The API is behind Cloudflare. Every response is cached upstream for 30 seconds
(`Cache-Control: public, must-revalidate, max-age=30`), there is no `ETag`, and stage results carry
an `x-results-fetched` header with the moment the results were fetched upstream. The client stores
that header in the metadata of the cached response.

The rules for using the API are enforced in one place, `src/wrc_predictor/data/client.py`
(`WrcClient`). Nothing else in the project talks to the API, and no code may fetch in parallel or
in bulk around it.

| Rule | How the client does it |
|---|---|
| One request at a time | A single synchronous `httpx.Client`. |
| At least 0.5 s between request starts | The client sleeps until `min_interval` has passed since the previous request started, also before a retry. `min_interval` below 0.5 raises a `ValueError`, and `api.min_interval_seconds` in the configuration cannot go lower either. |
| Generic User-Agent | `wrc-predictor/0.1 (personal, non-commercial)`; no personal details. |
| Timeout | 30 seconds per request. Redirects are not followed. |
| Retry | HTTP 429, any 5xx and transport errors (timeouts, connection errors) are retried, at most 5 attempts per request. |
| Backoff | `2**attempt` seconds (2, 4, 8, 16). A numeric `Retry-After` header replaces that, capped at 60 seconds. |
| No retry | HTTP 500 whose body wraps an upstream 4xx (see [Unknown event ids](#data-quirks-and-how-each-is-handled)) raises `WrcNotFoundError` at once. Any other 4xx raises `WrcApiError` at once. |
| Only JSON is cached | A 200 response that is not valid JSON raises `WrcApiError` and is not written to the cache. |

After the last attempt the client raises `WrcApiError`. The CLI turns that into a message and exit
code 1. `WrcClient` counts `requests_made` (every attempt) and `cache_hits`; `wrc fetch` logs both
at the end of a season run.

## Endpoints and how the ids link

Paths are relative to the host. `{id}` is the event id, `{rallyId}` the id of the event's main
rally.

| Endpoint | What it gives | Used for |
|---|---|---|
| `seasons.json` | All seasons, WRC and ERC. | The season id per year; only the season named "World Rally Championship" counts. |
| `season-detail.json?seasonId=` | The rounds of a season with a short event description. | The `events` table (the calendar). |
| `events/{id}.json` | The event, with `rallies[]` (`isMain`, `rallyId`, `itineraryId`) and `shakedownCount`. | The ids below, the event dates, how many shakedown calls to make. |
| `events/{id}/rallies/{rallyId}/entries.json` | The entry list with driver, co-driver, team, group and classes. | `entries`. |
| `events/{id}/rallies/{rallyId}/results.json` | The final classification. | `results`. |
| `events/{id}/itineraries/{itineraryId}.json` | Legs, sections, stages and controls. | `stages`, and which stages have started. |
| `events/{id}/stages.json` | Stages with their split points. | `split_points`: the only source of the split order (`number`) and `distance`. |
| `events/{id}/startLists/{startListId}.json` | The start list of one itinerary leg. | `start_lists`. |
| `events/{id}/shakedowntimes.json?shakedownNumber=n` | Shakedown runs. | `shakedown`. |
| `events/{id}/stages/{stageId}/stagetimes.json?rallyId=` | The time of each car on a stage. | `stage_times`. |
| `events/{id}/stages/{stageId}/results.json?rallyId=` | The overall classification after the stage. | `stage_results`. |
| `events/{id}/stages/{stageId}/splittimes.json?rallyId=` | Split times and start time of each car on a stage. | `splits`. |

The ids link as follows: a season (`seasonId`) lists rounds, each with an `eventId`. The event has
one main rally (`isMain`) with a `rallyId` and an `itineraryId`. The itinerary has legs
(`itineraryLegId`, one `startListId` per leg or `null`), the legs have sections, and the sections
have stages (`stageId`). All ids are plain integers.

`retirements.json` and `penalties.json` also exist but are deliberately not used in phase 2.

### Requests per event

`fetch_event` (in `src/wrc_predictor/data/fetch.py`) fetches one event in this order:

1. `events/{id}.json`. The event must have exactly one main rally with an itinerary; otherwise it
   raises a `DataQualityError`.
2. The entries and the itinerary. If there are no entries or the itinerary has no legs, the event is
   listed without data and the fetch stops here, after three requests.
3. The results and `stages.json`.
4. One start list per leg that has a `startListId`.
5. The shakedown, once for each `shakedownNumber` from 1 up to the event's `shakedownCount` (at
   least once). All runs of a car are in number 1; the higher numbers are requested for completeness.
6. Per stage in itinerary order: stage times, results after the stage and split times.

A stage whose first car is due after the moment of the fetch (`StageStart` control,
`firstCarDueDateTime`) is not requested. That matters for a rally that is still running. A stage
without a `StageStart` control is requested.

A 2018–2023 event needs about 60 to 80 requests, so roughly one minute at the minimum interval.

## The raw cache (`data/raw/`)

Every response the client receives is kept in `data/raw/`, byte for byte, so the raw data is
never modified and the tables can be rebuilt without the API. The folder mirrors the API path.
Query parameters are sorted by key and folded into the file name:

```text
data/raw/seasons.json
data/raw/season-detail__seasonId-11.json
data/raw/events/212.json
data/raw/events/212/rallies/238/entries.json
data/raw/events/212/stages/4057/splittimes__rallyId-238.json
data/raw/events/212/shakedowntimes__shakedownNumber-1.json
```

Next to every body is a `.meta.json` file with the provenance of that download:

| Field | Meaning |
|---|---|
| `url` | The full URL that was requested, including the query. |
| `fetched_at` | The moment of the download, timezone-aware ISO 8601. |
| `status` | Always `200`; only successful responses are cached. |
| `x_results_fetched` | The `x-results-fetched` response header, or `null` if there was none. |

The body is written first and the metadata second, both atomically, so a crash in between only
leads to a refetch. A missing, unreadable or naive-timestamped entry is treated as a cache miss, not
as an error. Only letters, digits, `_` and `-` are allowed in path and parameter parts, and the last
segment must be `<name>.json`, which keeps the cache safe on Windows and rules out path traversal.

`data/raw/` is not in Git (it is about 1.6 MB per 2018–2023 event). Keep it: it makes a rebuild of
all tables almost free, because the cache is reused for final events (see below).

### When is a cached response used?

`WrcClient.get(path, params, fresh_after=...)` uses a cached response only if it was fetched at or
after `fresh_after`. Without `fresh_after` the API is always asked.

- **Final events.** An event is final from 00:00 UTC two days after its `finishDate`. The margin
  covers time zones and late stewards' decisions. Season mode passes that moment as `fresh_after`
  for every request of an event. A copy that was fetched before the event was final (for example
  during the rally) is therefore fetched again once; after that the event is never fetched again.
- **Live and recent events.** An event that is not final is always fetched from the API.
  `wrc fetch --event` passes no `fresh_after`, so it always asks the API.
- **Calendars.** The calendar of a past season (`season-detail.json`) may be cached from 1 January
  of the next year. The calendar of the current or a future season is always fetched again.
- **`seasons.json`.** Always fetched again when it is needed.

The consequence: `wrc fetch --force` refetches (re-parses) every final event but, because the cache
of a final event is still fresh, makes almost no requests. To get genuinely new data for one event,
use `wrc fetch --event ID`.

## Commands

### `wrc fetch` (season mode)

```powershell
uv run wrc fetch                           # seasons.first .. seasons.last (default: current year)
uv run wrc fetch --start 2022 --end 2023   # explicit range
uv run wrc fetch --force                   # also events that are already stored
uv run wrc -v fetch                        # more logging (debug)
```

Without options, the range comes from `seasons.first` and `seasons.last` in `config/config.yaml`;
`last: null` means the current calendar year. For each season:

1. A past season whose stored calendar has `has_data` filled in for every final event is skipped
   without a single request. `--force` disables that. The current season is never skipped.
2. The season id is resolved from `seasons.json`. A future season that the API does not list yet is
   skipped with a warning; an earlier season that is not listed is a failure.
3. The calendar is fetched and parsed. The `has_data` values of an already stored calendar are kept.
4. For each round in round order: an event that is not final yet is skipped; an event that already
   has a `has_data` value is skipped unless `--force`; otherwise `fetch_event` runs.
5. A fetched event with data is checked and its nine tables are written. A listed event without data
   (cancelled rounds) gets `has_data = False` and no table files. Warnings of the check are logged.
6. The calendar is written last, also when some events failed.

Because the calendar is written last and `has_data` is only filled for events that went well, a run
that was interrupted (Ctrl+C, a crash, no network) resumes where it stopped: the next run skips the
events that are done and retries the others. The current season refreshes its calendar on every
run, so a new round or a changed date shows up at once.

An error in one event is logged and counted as a failure; the other events and seasons are still
processed. At the end the CLI prints the failures and exits with code 1. A failed event stays open
(`has_data` empty) and is retried by the next run.

### `wrc fetch --event ID`

```powershell
uv run wrc fetch --event 212
```

Fetches one event, always fresh from the API, and prints a short summary (entries, stages, start
lists per leg, shakedown, results, warnings).

- A final event is stored, and `has_data` is set in the calendar of its season. This is the way to
  refetch an event after a late amendment of the results.
- An event that is still running is only fetched and summarised. No table is written, and the CLI
  logs that the event is not final yet. This is also the code path of a live event, see
  [Live behaviour](#live-behaviour).
- `--event` cannot be combined with `--start`, `--end` or `--force`.

### Exit codes and logging

| Exit code | Meaning |
|---|---|
| 0 | Success. |
| 1 | One or more events or seasons failed, the configuration is invalid, the API is not reachable or failing, an event is not found, or an event breaks a data-quality rule. |
| 2 | Bad command-line options (for example `--start` after `--end`, or `--event` with `--force`). |

Logging goes to the console; `-v` (before the command: `wrc -v fetch`) adds debug lines such as
skipped events, cache misses and every request with its duration and `x-results-fetched`. Each
stored event gets one line with its number of requests, and each warning of the data check is
logged as a warning.

### Configuration (`config/config.yaml`)

The fields that matter here are `seasons.first`, `seasons.last`, `api.base_url`,
`api.min_interval_seconds` (never below 0.5) and `paths.raw_dir` / `paths.tables_dir`; all fields,
defaults and allowed values are in
[usage.md](usage.md#configuration-configconfigyaml).

## Storage of the tables

The parsed data is stored as parquet in `data/tables/`, compressed with zstd. The columns and
meaning of the ten tables are in [data_schema.md](./data_schema.md).

- Per event: `data/tables/{table}/{season}/{event_id}.parquet`, for the nine event tables
  (`entries`, `results`, `stages`, `split_points`, `stage_times`, `stage_results`, `splits`,
  `start_lists`, `shakedown`).
- The calendar: `data/tables/events/{season}.parquet`, one file per season.

All nine tables are written for every stored event, also when a table is empty (for example
`shakedown` for an event without shakedown), so a refetch never leaves stale rows of a previous
version. A listed event without data (`has_data = False`) has no event files at all.

Every table goes through `conform` (`schema.py`) before it is written and after it is loaded: exact
columns, dtypes, no missing or duplicate keys, a fixed sort order. A write is atomic (temporary
file, then rename), and the same table always gives the same bytes. `write_calendar` skips the write
if the stored file already has the same content. The tables are committed to Git (about 125 kB
per 2018–2023 event for all nine tables); the reasons are below.

Loading:

```python
from wrc_predictor.data.store import load_table
from wrc_predictor.paths import TABLES_DIR

entries = load_table(TABLES_DIR, "entries")  # all seasons
stages = load_table(TABLES_DIR, "stages", seasons=[2022])  # one season
```

`load_table` concatenates the files, conforms and sorts the result, and raises `FileNotFoundError`
if there are no files (fetch first). Tests never read `data/`; they use their own temporary folders.

### Why the tables are committed

Decided on 3 December 2026. `data/tables/` is versioned on `main`; the raw cache `data/raw/` is not.
The tables are about 14 MB for 2018–2026 and grow by about 125 kB per rally.

**Why:**

- **The automation needs history.** The bot on GitHub Actions needs earlier events on every
  prediction: the championship standing and the previous edition of the rally for the baselines,
  later the form and history features of the models. A trained model does not remove that need,
  because its inputs for the rally to predict are computed from earlier events.
- **Fetching is slow here.** The WRC API has no bulk endpoints: about 70 requests per event at
  0.5 s or more apart, so about 2 hours for 2018–2026 and about 25 minutes for two seasons. That
  is a big difference from F1-Predictor, whose API delivers a season in a few requests and can be
  fetched again on every run.
- **An archive that does not depend on the API.** The API is undocumented and has moved before
  (`api.wrc.com` is gone). Committed tables keep the history even if it changes or disappears.
- **Reproducible results.** The backtests in `output/` are computed from exactly the committed
  data: anyone who clones the repository, and CI, can rerun them without fetching, and a later
  amendment upstream cannot change a published score without showing up as a diff.
- **No extra machinery.** With the tables in the repository, a run of the bot needs no earlier
  events from the API: during a rally it only fetches the live event (`wrc predict --next`), and
  with nothing to do it makes 2 requests (`seasons.json` and the current season's calendar). When
  an event becomes final, `wrc fetch` stores it (about 70 requests) and the bot commits its
  tables, together with the updated calendar of the season (decided 3 December 2026). No cache
  keys, no warm-up run before the season, no long cold start.

**Alternatives that were considered:**

| Option | Why not |
|---|---|
| The Actions cache, as in F1-Predictor | Evicted after 7 days unused, so the first run after the winter break needs a fetch of about 25 minutes (2 hours if the bot trains on all seasons), plus cache-key handling and a manual warm-up run. No archive and no pinned data for the backtests. |
| A separate `data` branch | The same data in Git, but less visible, and the bot would have to commit to two branches. |
| A zip attached to a GitHub Release | A clean `main`, but an upload step after every season, and the bot still needs a cache for the events of the current season. |

**Why it stays manageable:** one file per event per table, written once and never rewritten (a
finished event does not change), so the history in Git grows by the size of the new files only.
The bytes are deterministic, so a rerun does not produce diffs, and every file is far below the
500 kB limit of the pre-commit hook (the largest is about 50 kB). The raw cache stays local (about
1.6 MB of JSON per event): keep a copy of it, because with it every table can be rebuilt with
`wrc fetch --force` almost without requests.

## Data quirks and how each is handled

The raw cache is never touched. Quirks are handled in the parsing or documented for the feature or
metric that has to deal with them; see also [Deliberately not resolved in the
tables](./data_schema.md#deliberately-not-resolved-in-the-tables).

- **Person ids are renumbered per season since 2026.** In 2026 the API made person records
  season-scoped: every person object carries `"seasonId": 47`, and every driver and co-driver got
  a new id (Elfyn Evans 534 in 2018–2025, 21336 in 2026; Sébastien Ogier 670 and 21334).
  Entrant and manufacturer ids did not change. 2027 (season id 50) will very likely be
  renumbered again. So `entries.driver_id` and `codriver_id` do not link events across the
  2025/2026 boundary (they do within 2018–2025 and within one season). The raw data stays as it
  is; the frames link drivers across events by `driver_key`, the normalised name (accents,
  case and whitespace removed), see [Frames](./evaluation.md#frames). Within 2018–2025 every
  RC1 name maps to exactly one `driver_id` and vice versa.
- **RC1 detection.** An entry is RC1 (`entries.is_rc1`) if "RC1" is the group name or the name of
  any of its classes (case-insensitive, whole name). Seen: 2018–2021 group "WRC" with class "RC1";
  the normal Rally1 era group "Rally1" with class "RC1"; and swapped (group "RC1", class "Rally1")
  in 2022 Japan, 2023 Mexico and 2023 Estonia. A few privateers in older WRC cars are also in RC1
  (2018 Catalunya with group "R5", 2022 Portugal and Catalunya with group "WRC"); the API classes
  them so and the tables keep it. A final event with entries and no RC1 entry is a
  `DataQualityError`; every stored event 2018–2026 has 8–16 RC1 entries.
  The live run also warns, per car, about an entry that is not RC1 but has a group or class that
  looks like the top class (Rally1, WRC27, WRC1 or a kit, `parse.looks_like_top_class`); the car
  stays out of the prediction.
- **Start lists are per leg.** `startListId` sits on each itinerary leg. A start list is missing
  when the leg has `startListId: null`, or when the start list endpoint returns something that is
  not an object (an empty string, as for 2018 Sweden leg 4). In 2018–2026 one or two legs have no
  start list in 11 of the 111 events: 2018 Sweden (2 legs), Mexico and Tour de Corse; 2019
  Portugal; 2020 Mexico; 2021 Monte-Carlo; 2023 Kenya, Estonia and Central European Rally; 2024
  Monte-Carlo; 2025 Estonia. No event lacks all start lists. The fetch logs a warning with the legs
  and the number of stages concerned. The road order
  of such a leg can be rebuilt from `splits.start_utc`: the start time of each car per stage, the
  same for every split point of that car and stage. It is null in a few rows (29 in 2022 Japan), and
  stages without split points have no start times at all.
- **Shakedown.** Missing for some events: the endpoint returns HTTP 200 with `[]`. In 2018–2026
  only 2021 Monte-Carlo and 2023 Acropolis have none. The fetch logs a warning, and the `shakedown`
  table is empty. Cars have one to seven runs (92 RC1 cars have five or more); all are kept, and
  the shakedown baseline uses the best run.
- **Stage status, stage-time status and source are kept as delivered.** Stage `status` can be
  `Completed`, `Interrupted`, `Cancelled`, or a stale `Running` (one finished 2018 stage still says
  that). Stage-time `status` and `source` are not filtered either; see [Known values per
  column](./data_schema.md#known-values-per-column).
- **Stage numbers are not chronological** in 2020 Rally Sweden, and stage ids are not ordered at
  all. The driving order is `(leg_order, number)`; see [Stage cut-off
  replay](./evaluation.md#stage-cut-off-replay).
- **`entry_list_order` is 0 for every 2018 entry.** It is treated as missing; from 2019 on it looks
  like the organiser's seeding (see [Frames](./evaluation.md#frames)).
- **Rally2 and Assessed penalty times.** A car that rejoins under the Rally2 rules gets a time for
  every stage it missed (fastest time plus 7 or 10 minutes, source `Rally2` or `Assessed`), entered
  once it rejoins, so in the final data it describes the future. The tables keep these rows; the
  replay recognises them, see [The penalty-time
  rule](./evaluation.md#stage-cut-off-replay).
- **Late penalties after the final stage appear only in `results`**, not in `stage_results`, in 7
  events: 2018 Sweden, Portugal and Sardegna; 2019 Chile, Sardegna and Deutschland; 2021 Kenya.
  See the limitations in [Stage cut-off replay](./evaluation.md#stage-cut-off-replay).
- **Entry status is a label.** `entries.final_status` describes the end of the event; it is not
  known before. It is stored as `final_status` to say so.
- **Listed but empty events.** Cancelled rounds can stay in the calendar: 2019 Australia and 2020
  Ypres are listed without entries or itinerary legs. They get `has_data = False` in the calendar
  and no tables. Missing data is HTTP 200 with `[]`, or an itinerary without legs, not an error.
- **UTC times only.** Instants come from the itinerary and the start lists in UTC. The event time
  zone is not used: it is a Windows name in 2021, a placeholder (Sydney) for future events, and
  `timeZoneOffset` ignores summer time. The `*Local` fields and the ISO and .NET duration strings
  are not read; only the integer `*Ms` durations are. `start_date`, `finish_date` and `leg_date`
  are calendar dates as the API gives them, without time.
- **Double-encoded UTF-8.** Names are repaired at ingest ("SÃ©bastien" becomes "Sébastien"), in the
  tables only. The repair tries to encode the text as cp1252 or latin-1 and decode it as UTF-8;
  ASCII text and text that cannot be decoded again stays as it is. The 2018–2026 backfill repaired
  no text at all: the API delivers correct UTF-8 today, so this is only a safety net. The fetch
  counts repairs of entries and stages and logs a warning when there are any.
- **Surfaces.** The API gives Gravel, Asphalt, Tarmac, Snow, Mixed, combinations such as
  "Tarmac, Snow", "Snow, Ice", "Tarmac & Ice" and "Gravel, Tarmac", and blanks (10 events in 2018
  and 2020). `events.surface_raw` keeps the API text; `events.surface`
  is one of `gravel`, `tarmac`, `snow`, `mixed` via `SURFACE_MAP` in `data/calendar.py`.
  `SURFACE_OVERRIDES` (per event id, wins over the map) fills in blanks and wrong values. An unknown
  non-blank value is logged and gives a missing surface; so does a blank one without override, and
  the fetch then warns that the event needs an override. The overrides cover the 10 blank events of
  2018 and 2020, Monte-Carlo 2027 (blank too) and Monte-Carlo 2024 and 2025 (the API says "Mixed";
  Monte-Carlo counts as tarmac in this project, like its other editions). Catalunya 2018 and 2019
  and Chile 2019 are `mixed`. After changing the map or the overrides, run `uv run wrc fetch
  --force` to rewrite the calendars from the cache.
- **Unknown event ids.** An unknown event id gives HTTP 500 with the body `{"error":"Request
  failed with status code 403"}`. The client recognises an upstream 4xx in the body, raises "not
  found" and does not retry. An unknown path gives a 404 HTML page, which is an error as well.
- **A permanent server error on one stage.** The split times of three stages of 2018 Portugal
  (stages 462, 474 and 475; 462 is SS1, a head-to-head super special stage) return HTTP 500 on
  every attempt; no other event in 2018–2026 has this. Split times are the one
  exception to "a failing request fails the event": when the client gives up on a stage's
  `splittimes.json`, the event is stored without that stage's splits and the fetch adds the warning
  "split times of stage N unavailable, stored without them". Splits are not needed for the results
  or the stage times, so one upstream fault must not block an event forever. Every other endpoint
  still fails the event. The failed response is not cached, so `wrc fetch --force` asks for it
  again (five attempts, about 30 seconds).

Hard rules and warnings of the data check (`check_event`): a final event with entries must have
results and at least one RC1 entry, otherwise the event fails. Everything else is a warning,
because it is a fact about the event: legs without a start list, no shakedown, repaired texts, values
that are not in `KNOWN_VALUES`, and completed stages without stage times.

## Calendar check

The calendar comes from `season-detail.json` and was checked against the official calendar (2026
has 13 rounds, Rally Saudi Arabia was cancelled; details in the
[archive](archive/data-pipeline-history.md#calendar-check-december-2026)). The code resolves the WRC
season ids from `seasons.json` (name "World Rally Championship"; the list also contains ERC
seasons). For reference:

| Year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 |
|---|---|---|---|---|---|---|---|---|---|---|
| `seasonId` | 1 | 4 | 6 | 8 | 11 | 20 | 28 | 34 | 47 | 50 |

## Live behaviour

This doc owns what is known and unknown about the API during a rally. Not measured yet: no real
rally has been followed with the automation (phase 5, Rallye Monte-Carlo 2027). What exists is the
code path and the logging to measure it.

**The live path.** `wrc predict --next` (`live.py`) fetches the next event with `fetch_event` once
its prediction window is open (from 00:00 UTC on the day before its start date until the event is
final); outside the window it makes no API request. A fetch in the window is always fresh (no
`fresh_after`), a stage whose first car is due after the moment of the fetch is not requested, and
nothing is stored in `data/tables/`: `wrc fetch` stores the event once it is final. Raw responses
are written to `data/raw/` as usual. A run asks for about 10 requests before the first stage (the
event, entries, itinerary, results, stages, one start list per leg and the shakedown) and 3 more per
stage that has started (stage times, results after the stage, split times): about a minute of pauses
late in a long rally. The decision logic is in
[automation.md](automation.md#how-wrc-predict---next-decides).

**What each run logs** (INFO, the input for phase 5):

- the event, season, round, event id and the window;
- per stage that has started (its first car is due, or it has rows): the code, the status, the
  number of RC1 times and the `x-results-fetched` header of that stage's `results.json` (`-` if
  absent);
- per leg the start list: `publishedStatus` and the number of cars, or `missing`;
- the shakedown: the number of runs and of RC1 cars with a run;
- the live entry statuses of the RC1 cars with counts. Only logged, never used: they are final-state
  fields, see [data_schema.md](data_schema.md#labels);
- every warning of the fetch (legs without a start list, no shakedown, ...).

**The raw responses artifact.** The workflow uploads `data/raw/events/` of every run as the artifact
`raw-api-responses-<attempt>` (30 days), because `data/raw/` is not in Git. Each response has a
`.meta.json` with `fetched_at` and `x-results-fetched`, so the snapshots show what the API returned at
each hour. How to download it: [automation.md](automation.md#what-the-workflow-does).

**Known.** Each response is fetched upstream and cached for 30 seconds (`x-results-fetched` shows
when), and the data model has live statuses.

**Not known**, to be measured in phase 5 from the logs and the artifacts: how soon after the last car
a stage appears; whether times are provisional and change afterwards (a stage is probably
`Completed` only when the whole field has finished it, which may be an hour or two after the RC1
cars); when `publishedStatus` of a start list changes; when the shakedown times appear; whether
updates arrive per stage or only per leg (then mode B updates per leg, see the roadmap); and whether
the 2027 entry list is still detected as RC1 with the WRC27 cars (see
[The 2027 season](#the-2027-season-checked-15-december-2026)).

### The 2027 season (checked 15 December 2026)

What is known before the first 2027 entry list. The API part was checked through `WrcClient` (7
requests); the regulations and the field come from the sources named.

**In the API.**

- Season 2027 is listed (`seasonId` 50). The calendar has 15 rounds, event ids 698-712; round 1 is
  Rallye Monte-Carlo (event 698, rally 781, itinerary 1501), 21-24 January 2027. `SeasonDetail`
  and `parse_calendar` parse it without error.
- `surfaces` is empty for all 2027 events (Monte-Carlo, event 698, has an override). Rounds 4 (Croatia) and 11 (Rally US) have location
  "TBC". The slug of round 6 has a double dash (`2027-wrc--japan`).
- Monte-Carlo 2027 has no entries yet (`entries.json` is `[]`), `eventClasses` is empty and the
  itinerary has no legs; the same holds for rounds 2 and 3. All 2027 events are `public: false`.
- The 2027 championships in the season detail are named "FIA WRC1 World Championship for Drivers"
  and "for Co-Drivers" (before: "FIA World Rally Championship for Drivers"); the WRC2 Challenger
  and WRC2 Teams championships are gone.

**In the regulations** (2027 FIA WRC Sporting Regulations, published 27 November 2026:
<https://www.fia.com/system/files/documents/2027_fia_wrc_sporting_regulations_-_27.11.2026.pdf>).

- **Class.** Still RC1, "Rally1" (Art. 12.4). It covers two car types in 2027-2028: the new WRC27
  cars (Appendix J, Art. 262) and Rally2 cars with the Rally1 kit (Art. 261A, "Group Rally1";
  earlier called "Rally2-WRC-Kit"). "WRC1" is the name of the drivers' title, not of the class. So
  `is_rc1` should still match, but how the API labels kit cars is not known until an entry list
  appears. Rally2 cars without the kit stay RC2 and appear between the RC1 cars in the overall
  classification.
- **Road order** (Art. 40.2). Friday in championship order (round 1: the final 2026 classification;
  the FIA decides for drivers not classified in 2026). New: if the Thursday stages exceed 10% of
  the stage distance, Friday runs in reverse order of the Thursday classification. Saturday and
  Sunday in reverse order of the provisional classification of the previous day. There is no
  qualifying stage. Restarting P1 crews start before the other P1 drivers.
- **Shakedown** (Art. 36). Unchanged; P1 at least two runs.
- **Itinerary** (Art. 10). 300-350 km, Thursday to Sunday; on the last day one 25-30 km stage run
  twice, the second run is the Power Stage.
- **Restart after retirement** (Art. 53). Unchanged: 10 minutes per missed stage on the fastest
  time of the priority group.
- **Points.** 25-17-15-12-10-8-6-4-2-1; Super Sunday 5-4-3-2-1; Power Stage 5-4-3-2-1; no double
  points at the finale.

**The field** (reported, nothing is final before the entry list; Autosport, 3-5 November and
3 December 2026).

- Toyota would run six cars in two teams: Evans, Solberg and Pajari (GR Celica), and Tänak,
  Katsuta and Rovanperä (partial programme) (GR Yaris). Ogier would do at most three rallies and
  miss Monte-Carlo.
- M-Sport plans a Fiesta kit car; its drivers are not announced. Hyundai builds no WRC27 car; a
  kit-car programme and its drivers are not confirmed. Project Rally One aims for two cars at
  Monte-Carlo.
- Tänak and Rovanperä return after a year away: no 2026 RC1 rallies, but 2025 history under the
  same `driver_key`.
- Entry lists of earlier years came out about 2-2.5 weeks before the rally (3-8 January), so expect
  the Monte-Carlo 2027 list around 4-8 January 2027.

**To check once the entry list is out.**

- The exact `eventClasses[].name` and `group.name` of the top-class cars, kit cars included,
  against `is_rc1` (`data/parse.py`).
- That every RC1 driver's `driver_key` matches earlier seasons where expected (the API renumbers
  people per season, see [Data quirks](#data-quirks-and-how-each-is-handled)).
- The entrant names (two Toyota teams, new constructors), which matter for the team features.

## The 2018–2026 backfill

Coverage: 113 rounds in 9 seasons, 111 events stored with all nine tables, 2 cancelled rounds
listed without data (2019 Australia, 2020 Ypres), no failures; about 7,300 requests and 1.5 hours
on 2–3 December 2026. Counts, sizes and rows per table:
[archive/data-pipeline-history.md](archive/data-pipeline-history.md#the-20182026-backfill).

## Tests

All tests are offline (`tests/`): a `FixtureTransport` serves the trimmed recording of 2022 Rally
Japan in `tests/fixtures/api/` as if it were the API, and the clock and the pauses are replaced at
the boundary. Which quirks the fixture covers and which tests synthesize is described in
[`tests/fixtures/README.md`](../tests/fixtures/README.md). Tests never call the API, never read
`data/` and never write to `output/` or `README.md`.
