# Automation with GitHub Actions

How the scheduled workflow `predict.yml` runs the project during a rally: the schedule, the decision
logic of `wrc predict --next`, what the workflow does and commits, manual runs and troubleshooting.
Read it when you change the workflow or the live decision logic, when a run goes wrong, or around a
rally weekend ([Rally weekend checklist](#rally-weekend-checklist)).

Every hour the workflow fetches the data, predicts the next rally as far as the live data allows,
scores the saved predictions of finished rallies, updates the two automatic blocks in the README and
commits what changed to `main`. All computation happens in GitHub Actions; the result is JSON in
`output/`, the parquet tables in `data/tables/` and two blocks in `README.md`. The predictions come
from the baselines: mode A uses the championship baseline until part 3 of phase 7 (the switch to the
model, after Rallye Monte-Carlo 2027, see [model.md](model.md#the-live-switch)), mode B the
`current_order` baseline until its model goes live ([mode_b.md](mode_b.md#going-live)). How to read
the files is in [usage.md](usage.md); the settings of the decision logic are in [usage.md](usage.md#configuration-configconfigyaml). How the
live API behaves during a rally is not measured yet (phase 5), see
[Points of attention](#points-of-attention).

## Overview

| Workflow | When | What | Commits to `main` |
|---|---|---|---|
| [`predict.yml`](../.github/workflows/predict.yml) ("Prediction") | every hour, every day, at :17 UTC; manually; on a pull request that changes this workflow | `wrc fetch`, `wrc predict --next`, `wrc evaluate`, `wrc readme` | `output/predictions/*.json` (including `latest.json`), `output/prediction_history.json`, the tables of newly final events and the current season's calendar in `data/tables/`, and the two blocks in `README.md` |
| [`ci.yml`](../.github/workflows/ci.yml) | every push to `main` and every pull request (not for Markdown-only changes) | lint and tests, see [development.md](development.md#ci) | never |

If nothing new arrives, no file changes and no commit follows. So there are many runs and, for most
of the year, no commits at all; during a rally there is about one commit per completed stage, see
[When a commit happens](#when-a-commit-happens).

## Schedule

`predict.yml` runs every hour, every day, at minute 17 UTC (`cron: "17 * * * *"`). `wrc predict
--next` decides from the calendar whether there is anything to do, so the schedule does not need to
know when a rally is; outside the prediction window a run makes no prediction request and takes about
a minute. It is every day, not only Thursday to Monday, because a rally can start on a Wednesday and
an event becomes final on Tuesday 00:00 UTC. GitHub starts far fewer runs than that; what is done
about it is in [Sparse scheduled runs](#sparse-scheduled-runs). The reasons for the cron are in the
[archive](archive/automation-history.md#schedule-the-reasons-for-every-hour-every-day).

## How `wrc predict --next` decides

`wrc predict --next` is `predict_next` in `src/wrc_predictor/live.py`. `--next` is required
(without it the command exits with code 2). A run makes at most one prediction file.

1. **Calendar.** Read the calendar of the current year (`now.year`, UTC) from `data/tables/`. A
   missing calendar is an error (`No calendar for 2027 ...; run wrc fetch first`): the `wrc fetch`
   step before it normally writes it.
2. **Next event.** The first event of the calendar, by start date and then event id, that is not
   final at `now`. If there is none: nothing to do (`no event left in the {year} calendar`).
   Events without a start or finish date are skipped with a warning.
3. **Window.** The event is predicted from 00:00 UTC on the day before its start date until it is
   final (00:00 UTC two days after its finish date, end excluded). Before the window opens: nothing
   to do, and **no API request**. The first stage starts at most 17.5 h before the start date (00:00
   UTC; 2022 Croatia has an odd API date) and the last stage at most 34.3 h after the finish date
   (2019 Finland), so the window covers all 111 events of 2018-2026. After the window the event is
   final and no longer "next".
4. **Fetch the event fresh.** `fetch_event` (see [data_pipeline.md](data_pipeline.md#live-behaviour))
   asks the API for every response, uses no cached copy and stores no table. A stage whose first
   car is due after `now` is not requested. The run logs what it saw (the observation log, see
   [Live behaviour](data_pipeline.md#live-behaviour)) and every warning of the fetch. If the
   event is already final the run does nothing (`wrc fetch` stores it).
5. **Entries.** No entry list or itinerary yet: nothing to do (`has no entry list yet`). Entries
   but no RC1 entry: an error. That means the RC1 detection needs an update (the WRC27 cars of
   2027 may be classed differently), see [Troubleshooting](#troubleshooting).
6. **Stale standings.** Earlier events of the season that are final at `now` but not stored (no
   `has_data` in the calendar) make the championship standing stale. One warning names them; the
   run goes on. In the workflow this only happens when `wrc fetch` failed or the event has not
   been stored yet.
7. **Saved predictions of this event.** The files in `output/predictions/` whose `event.event_id`
   equals this event's id (matched on the id inside the file, not on the name). An unreadable file
   is an error.
8. **Live cut-off** and then mode A or mode B (with the check for incomplete stage times), below.

### The live cut-off

The cut-off `k` is the stage index (driving order, as in
[evaluation.md](evaluation.md#stage-cut-off-replay)) of the last stage in driving order whose status is `Completed` or `Interrupted` and that has at
least one RC1 time. Stages after it are ignored: a stage that is still running, with the times of
the first cars only, is never the cut-off, so the cars that have not driven it yet are not taken
for retired. Earlier stages with RC1 times count whatever their status, so a stale `Running` status
cannot block later cut-offs. `stages_completed` is the number of stages up to `k` with an RC1
time, so a cancelled stage does not count. Before the replay the stage-time and stage-result rows
after `k` are dropped, so nothing after the cut-off can change a prediction.

### Mode A: before the first stage

No cut-off yet, so the prediction before the first stage.

- The cars are the RC1 cars on the start list of the first stage's leg (the cars that started in
  103 of the 104 events that have that start list; exception: 2023 Chile, where one listed car did
  not start SS1). The RC1 entry list matches the starters in only 92 of 111 events (non-starters),
  and 7 events lack the first leg's start list. Without that start list the car set is every RC1
  entry.
- The prediction is **recomputed on every run until the first stage's planned start**
  (`firstCarDueDateTime`) and rewritten only when its content changes (a late start list or
  shakedown). `generated_at` does not count, so an unchanged recomputation writes nothing.
  The shakedown is not waited for: without shakedown times the prediction is made without them,
  and a later run rewrites it when they appear.
- **Data that disappears does not rewrite it.** If the saved mode A was made with a start list and
  the live data has none, or with shakedown times and there are now none at all, the saved file
  stays (a warning and `is kept`). Any other change, such as a withdrawn car, an extra shakedown
  run or another start list, rewrites it.
- From the first stage's planned start (or as soon as any RC1 stage time exists) mode A is
  **frozen**: it is never rewritten.
- If no mode A exists when the first stage has started (the automation was off, or the entry list
  appeared late), it is written once as long as no stage is completed. Once a stage is completed, a
  missing mode A is skipped with a warning (`no mode A before the first completed stage;
  skipped`): a stage result is known by then, so it would no longer be a prediction before the
  rally.
- **What predicts.** `predict.mode_a_model` in `config/config.yaml`: a baseline, or `model` for the
  final model of the `model` section (from Rallye Monte-Carlo 2027 on, see
  [model.md](model.md#part-3-the-checklist)). The model is refitted on every run, on the cars of all
  stored events that started earlier, with the same feature code as the backtest, so the live
  prediction equals the backtest prediction of the event when the first leg's start list holds
  exactly the cars that start (the backtest takes the cars from the stage times, and the share and
  rank features are relative to the field). A one-off check on 7 December 2026, repeated on
  25 December, found the same order for all 40 stored events of 2024-2026; the tests check it on
  synthetic events. The file says `"kind": "model"` and the spec's name, for example
  `ridge_a100_kept_h2`. When the model fails, the run fails and a mode A saved earlier stays.
- **History guard (model only).** A shorter history would give features that differ from the
  backtest. So while any event that started before this one is final but not stored (no `has_data`
  in a calendar of any season), mode A from the model is refused: the run fails with
  `no mode A from the model while earlier events that are final are not stored: ...`, and the next
  run tries again. In the workflow that only happens when `wrc fetch` failed. A frozen mode A is
  not affected; the baselines only warn (`The standings are stale`).

### Mode B: after a completed stage

- **Incomplete stage times are waited for.** A mode B file is never rewritten, so before one is
  written every stage up to `k` that is not `Cancelled` is checked: the cars that ran on the
  previous stage with times (for the first one: the mode A cars) must have a time. Penalty times do
  not count, as in the replay. While more than 2 of them lack one, the run does nothing
  (`waiting for the times of SS2: 5 of 11 running cars`), until 3 hours after the planned start of
  that stage; then it predicts with what there is and logs a warning. The incomplete stage is then
  what the next one is measured against, and when 3 or more cars really retire on a stage, its
  cut-off comes later or, if a newer stage is completed by then, is skipped. A stage without a
  planned start is not waited for. The limits are constants in `live.py`: cars that retire never
  get a time, and on 1,292 of 1,294 completed stages of 2018-2023 at most 2 were lacking; 3 hours
  is far more than the field needs for one stage (90 % of the next stages of a day start within it).
- One prediction per `stages_completed`, written once (`overwrite=False`): the file of a cut-off
  that exists is never touched.
- **Only the newest cut-off.** If the highest saved `stages_completed` of this event is at least
  the current number, there is nothing new. Otherwise the run predicts the newest cut-off only; a
  cut-off that was missed because runs were dropped or delayed is not filled in afterwards (the
  file names then skip a number, for example `01` then `03`).
- The cars are the car set of the replay of the stages up to `k`: the RC1 cars with a stage-time
  row that is not `DNS` on the first stage with times, as in the backtest (see
  [evaluation.md](evaluation.md#car-set-and-target)). So the cars that really started, not the
  start list; a car listed in mode A that did not start is gone.
- The history for the mode B baseline (cut-off frames of all stored events, with labels) is built
  on every mode B run: about 50 s on the full data. A mode A run builds the cars table of the stored
  events (the mode A frames plus context and outcomes, `load_feature_inputs`, for the baselines
  too), which takes about 1.7 times as long as the mode A frames alone did (7-11 s locally);
  fitting the model adds under a second.

### The messages and exit codes

The CLI prints `decision.message` on stdout; the log (INFO and up) goes to stderr.

| Message | Meaning | Exit code |
|---|---|---|
| `Nothing to do: no event left in the {year} calendar` | Every event of the year is final. | 0 |
| `Nothing to do: next event is {name} ({season}, round {n}); its window opens {date} UTC` | Before the window; no API request. | 0 |
| ``Nothing to do: {name} ({season}, round {n}) is final; `wrc fetch` stores it`` | The event just became final. | 0 |
| `Nothing to do: ... has no entry list yet` | No entries or itinerary published yet. | 0 |
| `Nothing to do: mode A of ... is final: the first stage has started` | Mode A exists and is frozen. | 0 |
| `Nothing to do: mode A of ... is unchanged` | Recomputed before the first stage, same content. | 0 |
| `Nothing to do: mode A of ... is kept: no {start list, shakedown times}` | The live data lost what the saved mode A was made with. | 0 |
| `Nothing to do: waiting for the times of {code}: {n} of {m} running cars` | A stage up to the cut-off has incomplete times, less than 3 h after its planned start. | 0 |
| `Nothing to do: no new completed stage; latest prediction after {n} stage(s)` | No stage completed since the latest prediction. | 0 |
| `Mode A written: {path}` | A mode A file was written or rewritten. | 0 |
| `Mode B written after {code} ({n} stages completed): {path}` | A mode B file was written. | 0 |
| ``No calendar for {year} in {dir}; run `wrc fetch` first`` | No calendar of the current year in `data/tables/`. | 1 |
| `... has entries but no RC1 entry: the RC1 detection probably needs an update (WRC27 cars?)` | See [Troubleshooting](#troubleshooting). | 1 |
| `{file} belongs to event X, not event Y: the calendar was probably renumbered` | A prediction file of another event has this name. Nothing is overwritten. | 1 |
| `{file} is not valid JSON ...` | A saved prediction file is unreadable. | 1 |
| ``...: no mode A from the model while earlier events that are final are not stored: ... Run `wrc fetch`.`` | The history guard of the model, see [Mode A](#mode-a-before-the-first-stage). | 1 |
| `...: mode A failed: ...` | Building mode A failed on the data of the stored events or the live event (a new data quirk). See [Troubleshooting](#troubleshooting). | 1 |
| `WRC API not reachable or failing: ...`, a data-quality or API-shape error | The fetch failed. | 1 |
| `--next is required ...` | The option is missing. | 2 |

Warnings that do not stop the run: the fetch warnings of the event (`{name}: ...`, for example
legs without a start list or no shakedown), `Final but not stored: ... The standings are stale`,
`no mode A before the first completed stage; skipped`, `no {start list, shakedown times} any more;
the saved mode A is kept` and `{code} has times of {n} of {m} running cars; predicting anyway`.

## What the workflow does

1. **Checkout** of the latest state of the branch at the start of the job
   (`ref: ${{ github.ref }}`), with the full history (`fetch-depth: 0`) so that `git pull --rebase` works. Without that `ref`,
   GitHub takes the commit of the moment the run was created, and a run that waited in the queue
   would not see the commit of the run before it.
2. **uv**: `astral-sh/setup-uv` with its own cache (`cache-suffix: automation`) and `uv sync
   --locked`, with `UV_NO_DEV=1` (no pytest or ruff, also not with `uv run`).
3. **The four wrc steps**, each with `continue-on-error: true`:
   `uv run wrc fetch`, `uv run wrc predict --next`, `uv run wrc evaluate` and `uv run wrc readme`.
   A failing step must not stop the later ones (a failed fetch still leaves something to predict
   from, a failed prediction still leaves results to score) nor the commit of what did work.
4. **Commit to main**, only on `main` (`if: github.ref == 'refs/heads/main'`): `git add output/
   README.md data/tables/`; if nothing is staged the step stops. Otherwise a commit by
   `github-actions[bot]` with the message `update predictions and data: <file names>` (base names,
   de-duplicated, the first ten), `git pull --rebase origin main` and `git push origin HEAD:main`.
   On a pull request or another branch nothing is ever committed.
5. **Artifacts.** `raw-api-responses-<attempt>` (the raw API responses of this run,
   `data/raw/events/`, kept 30 days) always. Outside `main` also `output` (`output/predictions/`,
   `output/prediction_history.json` and `README.md`), so a change to the workflow can be tested on
   its own pull request.
6. **Fail if a step failed.** The last step fails the run (`::error::` line with the outcome of
   the four steps) if any of them failed. That is why the commit comes before it: the red run
   tells you something is wrong, and what did work is already on `main`.

The workflow has a `concurrency` group, `output-commit` (pull-request runs have their own group), with
`cancel-in-progress: false`: one run at a time, a queued run waits instead of being cancelled, so
no stage of a live rally is skipped because of a slow run. The timeout is 20 minutes.

The raw responses artifact is for phase 5. The cache folder `data/raw/` is not in Git, so without
the artifact the real responses of a rally weekend would be gone after the run, and with them the
chance to measure when a stage appears and when times change. Download it with:

```powershell
gh run list --workflow predict.yml --limit 20
gh run download <run-id> --name raw-api-responses-1 --dir raw-run
```

The `.meta.json` next to each body has `fetched_at` and the `x-results-fetched` header, see
[data_pipeline.md](data_pipeline.md#the-raw-cache-dataraw). (The name ends with the attempt
number: a rerun keeps the artifact of the earlier attempt.) A run outside `main` produces the
`output` artifact in the same way (`--name output`).

## When a commit happens

- **Only on a change.** A prediction or history file is only rewritten when its content changes;
  `generated_at` does not count. So `generated_at` is the moment this content first appeared, and a
  rerun without news writes nothing and commits nothing. The README is rewritten only when a block
  changes, and `wrc fetch` writes a table file only when its bytes change.
- **Mode A rewrites before the first stage.** Mode A may be rewritten, and committed again, as
  long as the first stage has not started and a start list or the shakedown changes (not when they
  disappear). After that it is frozen.
- **Mode B files are written once.** Every cut-off gets one file, in the first run after the stage
  is completed and its times are complete (or the wait is over), and is never rewritten.
- **`data/tables/` when an event becomes final.** At 00:00 UTC two days after the finish date
  `wrc fetch` stores the event (nine tables and the updated calendar of the season, about 125 kB),
  which takes about 70 requests, so roughly a minute and a half. In the same run `wrc evaluate`
  scores the event and `wrc readme` shows the score and the result column. The calendar of the
  current season is also rewritten when the API changes it (a new round, a changed date).

What to expect during one rally of about 17 stages:

| Moment | Commit |
|---|---|
| The window opens, and the entry list and start list are published | The mode A file, `latest.json` and the prediction block in the README. |
| Before the first stage, start list or shakedown news | The rewritten mode A file (and `latest.json`, README). |
| After each completed stage | The mode B file, `latest.json` and the prediction block. About 17 commits. |
| The event is final (Tuesday 00:00 UTC for a Sunday finish) | The tables, the calendar, `prediction_history.json` and the README (score block and `Result` column). |

The commit message names the files, for example `update predictions and data: 2027-01-05.json
latest.json README.md`.

## Permissions and secrets

No secrets are needed: the WRC API needs no key. The workflow asks for `contents: write` for the
automatic `GITHUB_TOKEN` and nothing else, so it can push. Only the later home server needs a
token of its own, and that one is not a repository secret: see
[Sparse scheduled runs](#sparse-scheduled-runs). The bot pushes directly to `main` and
touches only `output/`, `data/tables/` and the two automatic blocks in `README.md`. That is a
deliberate choice of the project owner (decided 3 December 2026); the rule "never push to `main`"
for agents in [CLAUDE.md](../CLAUDE.md) does not apply to the bot. A push with `GITHUB_TOKEN`
starts no other workflow, so a bot commit starts no CI. That is no loss: the bot changes no code.

`main` has no branch protection. If it gets one, the bot needs an exception, or the workflow must
commit to a separate branch.

## Generated files

The files the workflow writes (predictions, `latest.json`, the prediction history, the two README
blocks and the tables) are listed in [usage.md](usage.md#output-files); when `data/tables/` changes is
in [When a commit happens](#when-a-commit-happens). `output/backtests/` is not written by the workflow
(run `wrc backtest` yourself, see [evaluation.md](evaluation.md#walk-forward-backtest)).

## Running manually

Via the Actions tab, then the workflow, then "Run workflow" (only on the default branch), or with
the GitHub CLI:

```powershell
gh workflow run predict.yml                    # as the schedule does
gh run list --workflow predict.yml             # recent runs
gh run view <run-id> --log                     # the log of a run
gh run rerun <run-id>                          # rerun a failed run
gh workflow list --all                         # shows whether predict.yml is disabled
gh workflow enable predict.yml                 # re-enable it
```

Run manually (for example because scheduled runs were dropped) as soon as you see that a stage is
completed on wrc.com. The same commands work locally, see [usage.md](usage.md#commands):

```powershell
git pull                      # first: the bot commits to output/, data/tables/ and README.md
uv run wrc fetch              # also stores events that became final
uv run wrc predict --next
uv run wrc evaluate
uv run wrc readme
```

Do `git pull` first. The bot commits to `output/`, `data/tables/` and `README.md` whenever a rally
runs or becomes final, and a local prediction of a stage that the bot already predicted gives a
conflict otherwise. A local `wrc predict --next` also writes to your own `data/raw/`.

## Points of attention

- **Delayed or dropped runs.** GitHub guarantees no exact start time for scheduled workflows; under
  load they slip or are dropped without a trace in the list of runs. The next run catches up, but
  with only the newest cut-off: a missed stage has no mode B file. That is why the workflow runs
  every hour, and why you can start it by hand. In practice far fewer runs start than scheduled;
  see [Sparse scheduled runs](#sparse-scheduled-runs).
- **Default branch only.** Scheduled workflows run only from the workflow file on the default
  branch (`main`). `predict.yml` does nothing until it is merged.
- **Disabled after 60 days.** In a public repository GitHub disables scheduled workflows after 60
  days without repository activity (commits), and it emails in advance. The winter break between
  seasons is longer than that. Before the first rally of a season, check `gh workflow list --all`
  and re-enable with `gh workflow enable predict.yml` if needed; a commit that changes the cron of
  the workflow also re-enables it.
- **Live behaviour is not measured yet** (phase 5): how soon after the last car a stage appears,
  whether times are provisional and when the status of a stage changes to `Completed`. A stage is
  only `Completed` for the field as a whole, so mode B probably comes after the whole field has
  finished the stage. The open questions and what is known are in
  [data_pipeline.md](data_pipeline.md#live-behaviour); the raw-response artifact of every run and the
  observation lines in the log are the data.
- **A mode B run is slow.** Fetching the stage data takes about 3 requests per started stage
  (at least 0.5 s each) and building the history about 50 s, so a run late in a rally takes one to
  two minutes. Well within the 20 minutes.
- **A renumbered calendar.** The round number is in the file name and the event id inside the
  file. If the API renumbers rounds, the run stops with an error rather than overwriting the file
  of another event, see [Troubleshooting](#troubleshooting).
- **A missing mode A is a warning, not an error.** If the entry list appears only after the first
  stage has started and a stage is already completed, there is no mode A for that rally and the
  run stays green. Look for `no mode A before the first completed stage; skipped` in the log.

### Sparse scheduled runs

**Observed (7 December 2026).** The cron asks for a run every hour (`17 * * * *`), but between 4
and 7 December GitHub started only 9 scheduled runs, about three a day, around 02:30, 11:30 and
20:30 UTC, and never at minute 17. That was a quiet week without a rally; GitHub may schedule
differently at other times, but nothing guarantees it.

**Why it matters.** A run writes at most one prediction file, and a mode B file only for the newest
completed stage. With 8-9 hours between runs, most stages of a rally day get no mode B prediction.
Mode A is safe: the window opens 00:00 UTC on the day before the start date, so several runs fall
before the first stage.

**Decided (15 December 2026).**

- **Rallye Monte-Carlo 2027, and until the home server below exists:** keep the hourly cron as it
  is and accept the gaps. Start extra runs by hand during a rally (on GitHub, also from a phone
  browser: Actions, Prediction, Run workflow, or `gh workflow run predict.yml`) and measure the
  real run rate as part of phase 5. The cost is a thin first rally: few mode B cut-offs to score.
- **Later: a home server starts the runs.** A machine that is always on (owned by the user) runs a
  local cron job that starts the workflow with `workflow_dispatch`, for example every hour, or
  every 15 minutes while a rally runs. Either
  `gh workflow run predict.yml --repo wiebemermans/WRC-Predictor`, or a POST to the GitHub REST
  endpoint `/repos/wiebemermans/WRC-Predictor/actions/workflows/predict.yml/dispatches` with the
  body `{"ref":"main"}`.
  - It needs a fine-grained personal access token for this repository only, with the permission
    "Actions: write" and an expiry date, stored only on the home server.
  - Runs started this way are not dropped like scheduled ones. Overlapping runs need no extra care:
    `concurrency` keeps one run going and at most one waiting (a newer waiting run replaces an
    older one, which is harmless because every run predicts the newest state). The bot still
    commits with `GITHUB_TOKEN`, so nothing in the workflow changes. The hourly cron can stay as a
    fallback.
- **Not chosen now.** A workflow that restarts itself during a rally: it needs more workflow code
  and a restart chain to guard. A free online cron service (for example cron-job.org): it needs a
  token stored with a third party.

## Dry runs

The offline dry run over the recorded 2022 Rally Japan is in `tests/test_live.py` (the tests named
`test_dry_run_*`): it walks `predict_next` over a simulated week and checks one mode A file, one
mode B file per cut-off and "Nothing to do" at every other step, then `wrc evaluate` and `wrc
readme`. `tests/test_monte_carlo_2027.py` rehearses Rallye Monte-Carlo 2027 on a made-up rally,
with other class names, API faults, half published answers, corrected times and skipped runs. A
one-off check on the real API (3 December 2026) is in the
[archive](archive/automation-history.md#dry-runs).

## Troubleshooting

| What you see | Cause and solution |
|---|---|
| Red run at "Fetch data" | The API is temporarily unreachable or limits the number of requests (the client retries 429, 5xx and transport errors up to five times), or an event breaks a data-quality rule. Read the log of the step. The other steps still ran. Start the run again (`gh run rerun`). |
| Red run at "Predict" with `No calendar for {year}` | `data/tables/events/{year}.parquet` is missing: `wrc fetch` failed, or the API does not list the season yet (at New Year). Fix the fetch and run again. |
| Red run at "Predict" with `has entries but no RC1 entry` | The entry list is there but no entry is RC1. Probably the group or class names of the WRC27 cars of 2027 differ. Look at `data/raw/events/{id}/rallies/{rallyId}/entries.json` (the artifact) and update the RC1 detection in `data/parse.py`, with a test. Until then there are no predictions for that rally. |
| Red run at "Predict" with `no mode A from the model while earlier events that are final are not stored` | The model's history guard: the named events are final but not in `data/tables/`, usually because `wrc fetch` failed (see the "Fetch data" step). Fix the fetch, or store the event with `wrc fetch --event ID`; the next run then writes mode A. If that is only possible after the first stage has started, mode A is written once as long as no stage is completed, otherwise that rally has no mode A. |
| Red run at "Predict" with `mode A failed: ...` | Building mode A failed on the data (the cars table of the stored events, or the live event's entries, start list or shakedown); the rest of the message says what, and the traceback is in the log of the step. One such case: two live entries with the same driver name (`driver_key`), which the model and the baselines both refuse, so switching back to a baseline does not help. Fix the parsing or the feature code with a test and merge; reproduce locally with `uv run wrc predict --next` after `git pull`, or from the raw responses in the artifact. Mode B is not affected. |
| Red run at "Predict" with `belongs to event X, not event Y` | The calendar was renumbered: a file of an earlier event has the name of this round. Nothing was overwritten. Check the calendar; then rename or remove the old file by hand, on a branch, and merge. |
| Red run at "Score saved predictions" | `wrc evaluate` failed: a saved prediction has an unknown `schema_version` or is not valid JSON, or the tables of a scored event are missing. The message names the file. |
| Red run at "Update README ..." | `README.md` does not have exactly one block between `<!-- prediction:start -->` and `<!-- prediction:end -->` and one between `<!-- score:start -->` and `<!-- score:end -->`, or they overlap, for example after a manual edit. The prediction and the history are still committed. Restore the markers; the next run fills the blocks again. |
| The commit step fails at `git pull --rebase` | Someone changed the same files at the same time. Start the workflow again: it begins from the latest state and commits only what is still missing. |
| The push fails with 403 | `GITHUB_TOKEN` may not write. Check Settings, Actions, General, Workflow permissions, and any branch protection on `main`. |
| No scheduled runs any more | The workflow is disabled (60 days without activity) or is not yet on `main`. `gh workflow list --all`, then `gh workflow enable predict.yml`. |
| No mode A for a rally | The runs in the window found no RC1 entries or no entry list (the message says `has no entry list yet`), or the automation was not running before the first stage; then the message `no mode A before the first completed stage; skipped` is in the log. |
| Mode B comes late or skips stages | The stage was `Completed` for the whole field only later, its times or those of an earlier stage were incomplete (`waiting for the times of`), or runs were dropped (only the newest cut-off is predicted). Check the observation lines (`Stage SS5: status ...`) in the log of the runs around it. This is what phase 5 measures. |
| The README shows an old prediction | `wrc readme` shows the chronologically latest file: the highest (season, round, stages). A file of a later round or a higher number wins. Check `output/predictions/`. |

## Rally weekend checklist

Written for Rallye Monte-Carlo 2027 (event 698, round 1 in the file names below if the calendar
keeps that order). The predictions run from 20 January 00:00 UTC, and the event is final on 26
January 00:00 UTC. The log lines are in the "Predict" step of a run:

```powershell
gh run list --workflow predict.yml --limit 20
gh run view <run-id> --log
gh workflow run predict.yml          # start a run now
git pull                             # get what the bot committed
```

Run the local `wrc` commands after `git pull`.

### From the entry list (expected around 4-8 January)

- [ ] The workflow is on `main` and enabled: `gh workflow list --all`; if it is disabled,
  `gh workflow enable predict.yml`.
- [ ] The 2027 calendar is stored. `uv run wrc fetch` writes it; without it a run fails with
  `No calendar for 2027`.
- [ ] Look at the entry list: `uv run wrc fetch --event 698`. It stores no tables before the event
  is final. `Entries: N, of which M RC1` must have every WRC27 and kit car in `M`;
  `Listed without data` means it is not published yet. The class and group names are in
  `data/raw/events/698/rallies/781/entries.json`. Also do the other checks of
  [data_pipeline.md](data_pipeline.md#the-2027-season-checked-15-december-2026) ("To check once the entry list is out").
- [ ] If a car is missing from `M`, update the RC1 detection (`data/parse.py`, with a test) before
  the window opens. `wrc fetch` does not warn about this; only `wrc predict --next` does, from 20
  January.

### Before the start (from 20 January 00:00 UTC)

- [ ] A run logs `Observed Rallye Monte-Carlo (season 2027, round 1, event 698), window 2027-01-20
  00:00 to 2027-01-26 00:00 UTC` and `Mode A written: ...`. Start one by hand if none has run.
- [ ] No `car ... is not RC1 but looks like Rally1/WRC27 (group ..., class ...); it is left out of
  the prediction, check the RC1 detection`. No error `has entries but no RC1 entry`.
- [ ] `Start lists: leg 1: ..., N cars` and `Shakedown: N runs, M RC1 cars with a run`. The
  warnings `no start list for leg(s) ...` (with leg 1 in it) and `no shakedown times` mean the API
  did not give them on this run: mode A was made without them, or kept as it was (next item).
- [ ] Start a last run shortly before SS1, then open `output/predictions/2027-01-00.json` after
  `git pull`: check the cars, `inputs.start_list` and `inputs.shakedown_cars`. Every run before the
  first stage's planned start recomputes mode A; `mode A of ... is kept: no start list` (or
  `no shakedown times`) means the API lost them and the saved file stayed. It then also misses
  later changes, such as a withdrawn car, so start another run before SS1.

### During the rally

- [ ] Start a run after every stage: GitHub starts only a few scheduled runs a day
  ([Sparse scheduled runs](#sparse-scheduled-runs)), and a missed cut-off is not filled in.
- [ ] `Stage SS2: status Completed, N RC1 time(s), x-results-fetched ...`: `N` should match the cars
  still running. Then `Mode B written after SS2 (2 stages completed): ...`. With more than 2 cars
  without a time the run says `waiting for the times of SS2` for up to 3 hours after its planned
  start; start another run later. A mode B file is never rewritten: one made after `predicting
  anyway`, with 1 or 2 cars lacking a time or with times corrected since keeps what it had.
- [ ] `Nothing to do: no new completed stage` is normal while a stage runs or after a cancelled
  one (during SS1: `Nothing to do: mode A of ... is final`). If the stage is over, check its status line and the warning `completed stage(s) without
  stage times`: a newest stage without any RC1 time gives this message, not `waiting for`.
- [ ] A red run: `WRC API not reachable or failing` (after `attempt 1/5` to `4/5` warnings) is
  solved by starting a new run later; for other errors see [Troubleshooting](#troubleshooting).
  `split times of stage ... unavailable` does not stop a run.
- [ ] `Final but not stored: ... The standings are stale` means `wrc fetch` failed or has not run.
- [ ] Keep the raw responses for phase 5 (kept 30 days), one folder per run:
  `gh run download <run-id> --name raw-api-responses-1 --dir raw-run/<run-id>`.

### After the rally (from 26 January 00:00 UTC)

- [ ] Start a run, unless a scheduled one was first. "Fetch data" of the first run from this moment
  logs `2027 Rallye Monte-Carlo (event 698): stored, N request(s)`; later runs do not repeat it.
- [ ] After `git pull`: `output/prediction_history.json` has the rally, and `README.md` shows the
  score and the result column. Locally `uv run wrc evaluate` prints the same scores.
- [ ] Note what phase 5 measured ([data_pipeline.md](data_pipeline.md#live-behaviour)), then start
  the model switch ([model.md](model.md#part-3-the-checklist)).
