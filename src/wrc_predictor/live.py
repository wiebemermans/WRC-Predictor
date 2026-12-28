"""The decision logic of `wrc predict --next`: what, if anything, to predict right now.

The scheduled workflow calls this every hour. Each run asks the calendar for the next event that
is not final yet and does nothing until its window opens (`calendar.prediction_window`, no API
request before that). In the window it fetches the event fresh (nothing is stored; `wrc fetch`
stores the event once it is final) and decides:

- **Mode A**, no stage completed yet: the prediction before the first stage. It is recomputed on
  every run until the first stage's planned start and rewritten only when its content changes
  (late start-list or shakedown news), but not when the start list or every shakedown time has
  disappeared. From the planned start on it is frozen. Without a mode A at that moment it is
  written once, as long as no stage is completed. With a model (a `ModelSpec`) instead of a
  baseline, mode A is refused while an earlier event that is final is not stored: the model's
  features would differ from the backtest's.
- **Mode B**, at least one stage completed: one prediction per completed stage, after the newest
  one. A stage counts as completed when its status is `Completed` or `Interrupted` and it has an
  RC1 time (`live_cutoff`): a stage that is still `Running` is never the cut-off, so cars that have
  not driven it yet are not taken for retired. A missed cut-off is not filled in afterwards. A
  file is never rewritten, so while a stage up to the cut-off lacks the times of more than
  `MAX_MISSING_TIMES` running cars the run waits, at most `STAGE_TIMES_WAIT` after the planned
  start of that stage.

Every run logs what it sees (stage statuses, number of RC1 times, the `x-results-fetched` header
of the stage results, start lists, shakedown, entry statuses) at INFO level. The live entry
statuses are only logged, never used: they are final-state fields (see CLAUDE.md). The log is the
record for measuring the live behaviour of the API (phase 5).
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from wrc_predictor.data.calendar import is_final, next_event, prediction_window
from wrc_predictor.data.client import WrcClient
from wrc_predictor.data.fetch import EventData, fetch_event
from wrc_predictor.data.parse import looks_like_top_class
from wrc_predictor.data.store import load_table, read_calendar
from wrc_predictor.evaluation.backtest import load_event_frames
from wrc_predictor.evaluation.replay import MISSED, classify_times, ordered_stages
from wrc_predictor.features.inputs import load_feature_inputs
from wrc_predictor.models.predict import (
    mode_a_car_set,
    predict_mode_a,
    predict_mode_b,
    prediction_path,
    saved_predictions,
    write_prediction,
)
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.output import read_json

log = logging.getLogger(__name__)

COMPLETED_STAGE_STATUSES = ("Completed", "Interrupted")
# Cars that retire on a stage never get a time: on 1,292 of 1,294 completed stages of 2018-2023 at
# most 2 cars of the previous stage have none.
MAX_MISSING_TIMES = 2
# After the planned start of a stage: far more than the field needs to drive it (90 % of the next
# stages of a day start within this time), and then missing times are no longer waited for.
STAGE_TIMES_WAIT = timedelta(hours=3)


class PredictionError(ValueError):
    """The live data or the saved predictions cannot be handled; the run fails."""


@dataclass(frozen=True)
class Decision:
    """What a run did: `nothing`, `mode_a` or `mode_b` (a prediction file was written)."""

    action: str
    message: str
    path: Path | None = None


def _rc1_times(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The stage-time rows of RC1 entries that have a time."""
    entries = tables["entries"]
    rc1 = entries.loc[entries["is_rc1"], "entry_id"]
    times = tables["stage_times"]
    return times[times["entry_id"].isin(rc1) & times["elapsed_ms"].notna()]


def live_cutoff(tables: Mapping[str, pd.DataFrame]) -> int | None:
    """The stage index (driving order) of the newest stage that is completed, `None` if none is.

    A completed stage has the status `Completed` or `Interrupted` and at least one RC1 time. An
    earlier stage counts whatever its status, so a stale `Running` cannot block later cut-offs;
    a stage that is still running is never the cut-off.
    """
    stages = ordered_stages(tables["stages"])
    timed = set(_rc1_times(tables)["stage_id"])
    done = stages[stages["status"].isin(COMPLETED_STAGE_STATUSES) & stages["stage_id"].isin(timed)]
    return None if done.empty else int(done["stage_index"].max())


def stages_completed(tables: Mapping[str, pd.DataFrame], k: int) -> int:
    """The number of stages up to stage index `k` with an RC1 time (as in the cut-off frame)."""
    stages = ordered_stages(tables["stages"])
    up_to_k = set(stages.loc[stages["stage_index"] <= k, "stage_id"])
    return len(up_to_k & set(_rc1_times(tables)["stage_id"]))


def _incomplete_stages(tables: Mapping[str, pd.DataFrame], k: int) -> list[tuple]:
    """`(stage row, cars with a time, cars expected)` per stage up to `k` where too many lack one.

    Expected are the cars that ran on the previous stage with times (on the first one: the cars
    mode A predicts). A penalty time does not count, as in the replay.
    """
    stages = ordered_stages(tables["stages"])
    info = stages[["stage_id", "status"]].rename(columns={"status": "stage_status"})
    times = _rc1_times(tables).merge(info, on="stage_id")
    ran = times[classify_times(times) != MISSED].groupby("stage_id")["entry_id"].agg(set)
    expected = set(mode_a_car_set(tables))
    found = []
    up_to_k = stages[(stages["stage_index"] <= k) & (stages["status"] != "Cancelled")]
    for stage in up_to_k.itertuples():
        have = ran.get(stage.stage_id, set())
        missing = len(expected - have)
        if missing > MAX_MISSING_TIMES:
            found.append((stage, len(expected) - missing, len(expected)))
        if have:
            expected = have
    return found


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _log_observations(
    client: WrcClient,
    event: Mapping[str, object],
    window: tuple[datetime, datetime],
    data: EventData,
    now: datetime,
) -> None:
    """What the API shows right now, in a few INFO lines (also the input for phase 5)."""
    log.info(
        "Observed %s (season %s, round %s, event %s), window %s to %s UTC",
        event["name"],
        event["season"],
        event["round"],
        event["event_id"],
        f"{window[0]:%Y-%m-%d %H:%M}",
        f"{window[1]:%Y-%m-%d %H:%M}",
    )
    if data.empty:
        log.info("No entry list or itinerary published yet")
        return
    tables = data.tables
    stages = ordered_stages(tables["stages"])
    rc1_times = _rc1_times(tables)
    times_per_stage = rc1_times.groupby("stage_id").size()
    has_rows = set(tables["stage_times"]["stage_id"])
    for stage in stages.itertuples():
        due = stage.first_car_due_utc
        if not (pd.notna(due) and due <= now) and stage.stage_id not in has_rows:
            continue
        prefix = f"events/{data.event_id}/stages/{stage.stage_id}/results"
        fetched = next(
            (value for key, value in client.results_fetched.items() if key.startswith(prefix)), "-"
        )
        log.info(
            "Stage %s: status %s, %d RC1 time(s), x-results-fetched %s",
            stage.code,
            stage.status,
            times_per_stage.get(stage.stage_id, 0),
            fetched,
        )
    start_lists = tables["start_lists"]
    legs = []
    for leg_order in sorted(set(stages["leg_order"])):
        rows = start_lists[start_lists["leg_order"] == leg_order]
        if rows.empty:
            legs.append(f"leg {leg_order}: missing")
        else:
            cars = _plural(len(rows), "car")
            legs.append(f"leg {leg_order}: {rows['published_status'].iloc[0]}, {cars}")
    log.info("Start lists: %s", "; ".join(legs) if legs else "no stages")
    entries = tables["entries"]
    rc1 = entries[entries["is_rc1"]]
    shakedown = tables["shakedown"]
    with_run = shakedown.loc[shakedown["entry_id"].isin(rc1["entry_id"]), "entry_id"].nunique()
    log.info(
        "Shakedown: %s, %s with a run", _plural(len(shakedown), "run"), _plural(with_run, "RC1 car")
    )
    statuses = rc1["final_status"].fillna("unknown").value_counts()
    log.info(
        "Live RC1 entry statuses (only logged): %s",
        ", ".join(f"{name} {count}" for name, count in statuses.items()) or "no RC1 entries",
    )


def _is_unstored_final(row: Mapping[str, object], now: datetime) -> bool:
    """Whether a calendar event is final at `now` but not stored (`has_data` missing).

    `has_data` False means listed without data (a cancelled event): nothing is missing then.
    """
    finish = row["finish_date"]
    final = pd.notna(finish) and is_final(pd.Timestamp(finish).date(), now)
    return final and pd.isna(row["has_data"])


def _warn_about_missed_top_class(label: str, entries: pd.DataFrame) -> None:
    """A car `is_rc1` leaves out whose class looks like the top class: probably a new label."""
    for entry in entries[~entries["is_rc1"]].itertuples():
        if looks_like_top_class(entry.group_name, entry.class_name):
            log.warning(
                "%s: car %s (%s %s) is not RC1 but looks like Rally1/WRC27 (group %r, class %r); "
                "it is left out of the prediction, check the RC1 detection",
                label,
                entry.car_number,
                entry.driver_first_name,
                entry.driver_last_name,
                entry.group_name,
                entry.class_name,
            )


def _warn_about_stale_standings(calendar: pd.DataFrame, now: datetime) -> None:
    """Earlier events that are final but not stored make the championship standings stale."""
    missing = [
        f"{row['name']} (round {row['round']})"
        for row in calendar.to_dict("records")
        if _is_unstored_final(row, now)
    ]
    if missing:
        log.warning(
            "Final but not stored: %s. The standings are stale; run `wrc fetch`.",
            ", ".join(missing),
        )


def _require_complete_history(
    tables_dir: Path, event: Mapping[str, object], now: datetime, label: str
) -> None:
    """Refuse a model prediction while an earlier final event is not stored (all seasons).

    A shorter history gives features that differ from the backtest, so the run fails loudly
    instead; it succeeds once `wrc fetch` has stored the event.
    """
    start = pd.Timestamp(event["start_date"])
    # The start-date filter is defensive: `next_event` already makes every earlier event final.
    missing = [
        f"{row['season']} {row['name']} (round {row['round']})"
        for row in load_table(tables_dir, "events").to_dict("records")
        if pd.notna(row["start_date"])
        and pd.Timestamp(row["start_date"]) < start
        and _is_unstored_final(row, now)
    ]
    if missing:
        raise PredictionError(
            f"{label}: no mode A from the model while earlier events that are final are not "
            f"stored: {', '.join(missing)}. Run `wrc fetch`."
        )


def _saved_stages(output_dir: Path, event_id: int) -> list[int]:
    """The `stages_completed` of the saved predictions of this event (matched on the event id)."""
    found = []
    for _, path in saved_predictions(output_dir):
        try:
            payload = read_json(path)
        except ValueError as error:
            raise PredictionError(str(error)) from error
        if payload is not None and payload["event"]["event_id"] == event_id:
            found.append(int(payload["stages_completed"]))
    return found


def _mode_a_history(tables_dir: Path) -> pd.DataFrame:
    """The cars table of the stored events: the mode A frames plus context and outcomes.

    A superset of the mode A frames, so the baselines read the same rows as before and a model
    gets the inputs of its features.
    """
    return load_feature_inputs(tables_dir).cars


def _mode_b_history(tables_dir: Path) -> pd.DataFrame:
    frames = [frame for event in load_event_frames(tables_dir) for frame in event.cutoffs]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _write(payload: dict, output_dir: Path, *, overwrite: bool) -> bool:
    try:
        return write_prediction(payload, output_dir, overwrite=overwrite)
    except ValueError as error:
        raise PredictionError(str(error)) from error


def _first_stage_started(tables: Mapping[str, pd.DataFrame], now: datetime) -> bool:
    """Whether the first stage's planned start has passed or any RC1 stage time exists."""
    stages = ordered_stages(tables["stages"])
    if not stages.empty:
        due = stages["first_car_due_utc"].iloc[0]
        if pd.notna(due) and due <= now:
            return True
    return not _rc1_times(tables).empty


def _path_of(payload: Mapping[str, object], output_dir: Path) -> Path:
    event = payload["event"]
    return prediction_path(output_dir, event["season"], event["round"], payload["stages_completed"])


def _lost_inputs(saved: Mapping[str, object], new: Mapping[str, object]) -> list[str]:
    """What the saved mode A was made with and the live data no longer gives at all."""
    lost = []
    if saved["start_list"] is not None and new["start_list"] is None:
        lost.append("start list")
    if saved["shakedown_cars"] and not new["shakedown_cars"]:
        lost.append("shakedown times")
    return lost


def _mode_a(
    event: Mapping[str, object],
    data: EventData,
    tables_dir: Path,
    output_dir: Path,
    saved: list[int],
    now: datetime,
    model: str | ModelSpec,
    label: str,
) -> Decision:
    started = _first_stage_started(data.tables, now)
    if 0 in saved and started:
        return Decision(
            "nothing", f"Nothing to do: mode A of {label} is final: the first stage has started"
        )
    if isinstance(model, ModelSpec):
        _require_complete_history(tables_dir, event, now, label)
    try:
        payload = predict_mode_a(event, data.tables, _mode_a_history(tables_dir), model, now=now)
    except ValueError as error:
        # A data quirk in the history or the live event: exit 1 with a clear message. The traceback
        # goes to the run log, because the live API state may be gone when someone looks at it.
        log.exception("%s: mode A failed", label)
        raise PredictionError(f"{label}: mode A failed: {error}") from error
    path = _path_of(payload, output_dir)
    existing = read_json(path) if 0 in saved else None
    if existing is not None:
        lost = _lost_inputs(existing["inputs"], payload["inputs"])
        if lost:
            missing = " and no ".join(lost)
            log.warning("%s: no %s any more; the saved mode A is kept", label, missing)
            return Decision("nothing", f"Nothing to do: mode A of {label} is kept: no {missing}")
    if _write(payload, output_dir, overwrite=not started):
        return Decision("mode_a", f"Mode A written: {path}", path)
    return Decision("nothing", f"Nothing to do: mode A of {label} is unchanged")


def predict_next(
    client: WrcClient,
    tables_dir: Path,
    output_dir: Path,
    *,
    now: datetime,
    mode_a_model: str | ModelSpec,
    mode_b_model: str,
) -> Decision:
    """Do what the moment `now` calls for; see the module docstring.

    Reads the calendar of the year of `now`, fetches the next event fresh once its window is open
    and writes at most one prediction file. `mode_a_model` is a mode A baseline name or a model
    spec, `mode_b_model` a mode B baseline name. Raises `PredictionError` for data that cannot be
    handled (no calendar, no RC1 entry, an unreadable or foreign prediction file, a mode A that
    fails, or a model whose history is incomplete).
    """
    calendar = read_calendar(tables_dir, now.year)
    if calendar is None:
        raise PredictionError(f"No calendar for {now.year} in {tables_dir}; run `wrc fetch` first")
    event = next_event(calendar, now)
    if event is None:
        return Decision("nothing", f"Nothing to do: no event left in the {now.year} calendar")
    season, round_number, event_id = (
        int(event["season"]),
        int(event["round"]),
        int(event["event_id"]),
    )
    window = prediction_window(
        pd.Timestamp(event["start_date"]).date(), pd.Timestamp(event["finish_date"]).date()
    )
    if now < window[0]:
        return Decision(
            "nothing",
            f"Nothing to do: next event is {event['name']} ({season}, round {round_number}); "
            f"its window opens {window[0]:%Y-%m-%d %H:%M} UTC",
        )

    data = fetch_event(client, event_id, now=now, season=season)
    _log_observations(client, event, window, data, now)
    for warning in data.warnings:
        log.warning("%s: %s", data.name, warning)
    label = f"{data.name} ({season}, round {round_number})"
    if data.final:
        return Decision("nothing", f"Nothing to do: {label} is final; `wrc fetch` stores it")
    if data.empty or data.tables["entries"].empty:
        return Decision("nothing", f"Nothing to do: {label} has no entry list yet")
    _warn_about_missed_top_class(label, data.tables["entries"])
    if not data.tables["entries"]["is_rc1"].any():
        raise PredictionError(
            f"{label} has entries but no RC1 entry: the RC1 detection probably needs an update "
            "(WRC27 cars?)"
        )

    _warn_about_stale_standings(calendar, now)
    saved = _saved_stages(output_dir, event_id)
    k = live_cutoff(data.tables)
    if k is None:
        return _mode_a(event, data, tables_dir, output_dir, saved, now, mode_a_model, label)

    completed = stages_completed(data.tables, k)
    latest = max(saved, default=0)
    if latest >= completed:
        return Decision(
            "nothing",
            f"Nothing to do: no new completed stage; latest prediction after {latest} stage(s)",
        )
    for stage, have, expected in _incomplete_stages(data.tables, k):
        due = stage.first_car_due_utc
        if pd.notna(due) and now < due + STAGE_TIMES_WAIT:
            return Decision(
                "nothing",
                f"Nothing to do: waiting for the times of {stage.code}: "
                f"{have} of {expected} running cars",
            )
        log.warning(
            "%s: %s has times of %d of %d running cars; predicting anyway",
            label,
            stage.code,
            have,
            expected,
        )
    if not saved:
        # Logged once: after this run the event has a prediction, so later runs stay quiet.
        log.warning("%s: no mode A before the first completed stage; skipped", label)
    payload = predict_mode_b(
        event, data.tables, k, _mode_b_history(tables_dir), mode_b_model, now=now
    )
    if payload["stages_completed"] != completed:
        raise PredictionError(
            f"{label}: the prediction counts {payload['stages_completed']} completed stages, "
            f"the live data {completed}"
        )
    path = _path_of(payload, output_dir)
    if not _write(payload, output_dir, overwrite=False):
        return Decision("nothing", f"Nothing to do: {path.name} exists already")
    code = payload["cutoff"]["stage_code"]
    return Decision(
        "mode_b", f"Mode B written after {code} ({completed} stages completed): {path}", path
    )
