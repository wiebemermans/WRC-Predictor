# Data pipeline history

Archived from docs/data_pipeline.md on 2026-12-10; numbers are a snapshot, the CSVs in `output/` are
the source of truth (here: the stored tables in `data/tables/` and the calendars in
`data/tables/events/`). Read this only for how the first full fetch went; the rules and quirks of
the pipeline stay in [data_pipeline.md](../data_pipeline.md).

## The 2018–2026 backfill

The history was fetched on 2–3 December 2026 with `uv run wrc fetch --start 2018 --end 2026`, in
two runs (the first was paused after 2019 Finland and resumed the next day without losing work).

| | |
|---|---|
| Calendar | 113 rounds in 9 seasons (2025 has 14 rounds, including Rally Saudi Arabia) |
| Stored | 111 events with all nine tables |
| Listed without data | 2: 2019 Rally Australia and 2020 Ypres Rally (cancelled) |
| Failures | none; 2018 Portugal is stored without the split times of three stages (see the quirks in data_pipeline.md) |
| Requests | about 7,300 in total (474 of them in a first probe of seven events), roughly 1.5 hours |
| `data/raw/` | about 210 MB of JSON (not in Git) |
| `data/tables/` | 1,008 parquet files, 13.4 MB; the largest file is 50 kB |
| Rows | 6,590 entries, 4,898 results, 2,063 stages, 109,471 stage times, 104,195 overall-after-stage rows, 387,233 split times, 21,029 start-list rows, 13,095 shakedown runs |

## Calendar check (December 2026)

The calendar from `season-detail.json` was checked against the official calendar. The API lists 13
rounds for 2026 and that is correct: Rally Saudi Arabia (planned 11–14 November 2026) was cancelled
in September 2026 and not replaced, so Rally Italia Sardegna (1–4 October) was the final round.
2019 Australia and 2020 Ypres are listed but empty because they were cancelled.
