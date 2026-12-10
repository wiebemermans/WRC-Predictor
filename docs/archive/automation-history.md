# Archive: automation history

Archived from docs/automation.md on 2026-12-10; numbers are a snapshot, the CSVs in output/ are the source of truth.

## Schedule: the reasons for every hour, every day

`predict.yml` runs every hour, every day, at minute 17 UTC (`cron: "17 * * * *"`). The reasons for this schedule:

- **Not only Thursday to Monday.** A rally can start earlier: 3 of the 111 events in 2018-2026
  started on a Wednesday, and Rally Saudi Arabia 2025 ran its first stage on Wednesday 17:35 UTC.
  The prediction window opens at 00:00 UTC on the day before the start date (see
  [How `wrc predict --next` decides](../automation.md#how-wrc-predict---next-decides)), so the first runs of that
  rally come on Tuesday.
- **Also Tuesday.** An event becomes final at 00:00 UTC two days after its finish date. An event
  with a Sunday finish is final on Tuesday 00:00 UTC; the first run after that (Tuesday 00:17)
  stores it with `wrc fetch` and scores it. A schedule that stops on Monday would leave that to
  Thursday.
- **Hourly, at :17.** A stage completes at any hour, and GitHub drops or delays scheduled runs now
  and then, so more attempts are better. The minute is odd because GitHub is busiest on the full
  hour.
- **Cheap when idle.** A run without work takes about a minute (installing, then 2 API requests by
  `wrc fetch`: `seasons.json` and the calendar of the current season) and a public repository has
  unlimited Actions minutes. `wrc predict --next` makes no API request outside the prediction
  window.

The roadmap originally planned `17 * * * 0,1,4,5,6` (Thursday to Monday); the points above are
why it is every day (decided 3 December 2026).

## Dry runs

Two checks showed that the whole chain works. Only the first is part of the test suite.

**The offline dry run** (`tests/test_live.py`, the tests named `test_dry_run_*`). The recorded 2022
Rally Japan (`tests/fixtures/api/`) is served through a real `WrcClient` with a fake clock, next to
two synthetic earlier events as history. `predict_next` walks over `now` from 8 November 2022 12:00
UTC to 15 November 06:00 UTC, every midnight and hourly around the window edges and around the first
step after each stage is due. The test checks that:

- nothing is requested before the window opens (9 November 00:00 UTC) or after it;
- exactly one mode A file is written, at the first step in the window, and never rewritten;
- exactly one mode B file is written per cut-off, at the first step after the stage's first car is
  due: 1, 2, 3 and 4 stages completed (SS1, SS2, SS16, SS19; SS13 is cancelled);
- every other step says "Nothing to do";
- after storing the event (`fetch_single_event`), `wrc evaluate` scores 1 event with 5 predictions,
  the prediction after SS19 picks the winner, and `wrc readme` fills both blocks in a temporary
  README and finds nothing to change the second time.

Two variants cover dropped runs (only the newest cut-off is written: `01` then `03`) and a first run
after SS1 (no mode A, mode B `01`, one warning).

**A one-off check on the real API** (3 December 2026, a manual check, not part of the tests). 2026
Rally Italia Sardegna was replayed through the real API with a simulated clock at three moments:
before SS1, after SS6 and after SS17. Mode A and mode B after SS6 and after SS17 were written as
expected, 99 API requests in total (10 before the first stage, then 3 per started stage). The mode B
runs took 60 to 80 s locally, mostly building the cut-off history. `wrc evaluate` gave a position
score of 52 before the start and 64 on average during the rally (2 mode B predictions). This checks
the code against the real API format, not the live timing of a rally, which is still unknown.
