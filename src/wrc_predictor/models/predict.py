"""Predictions of one event and the files in `output/predictions/`.

A prediction is one JSON file per event and moment: `{season}-{round:02d}-{stages:02d}.json`,
where `stages` is the number of stages completed when the prediction was made (`00` is mode A,
before the first stage). The event id is inside the file, not in its name, so a renumbered
calendar can be detected instead of silently overwriting another event. `latest.json` is a copy
of the chronologically latest prediction file. The payload (schema version 1) is documented in
`docs/usage.md`.

`predict_mode_a` and `predict_mode_b` build the payload of one event, from the event tables as a
fetch returns them (no stored labels needed), `write_prediction` and `update_latest` write it.
Mode A runs a baseline or a model (`ModelSpec`), mode B a baseline. Leakage rules:
`entries.final_status`, `results` and the membership of `stage_results` are never read, and mode B
at stage index k drops every stage-time and stage-result row of later stages before anything is
computed, so nothing that happens after the cut-off can change the payload.
"""

import logging
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from wrc_predictor.evaluation.frames import LABEL_COLUMNS, cutoff_frame, pre_event_frame
from wrc_predictor.evaluation.replay import Replay, ordered_stages
from wrc_predictor.features.build import FeatureConfig, with_features
from wrc_predictor.features.inputs import CAR_COLUMNS, live_cars
from wrc_predictor.models.baselines import MODE_A_BASELINES, MODE_B_BASELINES, Predictor
from wrc_predictor.models.specs import FEATURE_SETS, ModelSpec
from wrc_predictor.output import (
    json_ready,
    read_json,
    write_atomic,
    write_json,
    write_json_if_changed,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PREDICTIONS_DIR_NAME = "predictions"
LATEST_NAME = "latest.json"

_NAME = re.compile(r"(\d{4})-(\d{2,})-(\d{2,})\.json")


def predictions_dir(output_dir: Path) -> Path:
    """The folder with the prediction files, `output_dir/predictions`."""
    return output_dir / PREDICTIONS_DIR_NAME


def prediction_path(
    output_dir: Path, season: int, round_number: int, stages_completed: int
) -> Path:
    """The file of the prediction of this round after `stages_completed` stages."""
    name = f"{season}-{round_number:02d}-{stages_completed:02d}.json"
    return predictions_dir(output_dir) / name


def saved_predictions(output_dir: Path) -> list[tuple[tuple[int, int, int], Path]]:
    """Every prediction file as `((season, round, stages_completed), path)`, sorted.

    Only names of the form `2027-01-00.json` count (so not `latest.json`); an absent folder gives
    an empty list.
    """
    folder = predictions_dir(output_dir)
    if not folder.is_dir():
        return []
    found = []
    for path in folder.iterdir():
        match = _NAME.fullmatch(path.name)
        if match and path.is_file():
            found.append((tuple(int(part) for part in match.groups()), path))
    return sorted(found)


def _first_leg_id(tables: Mapping[str, pd.DataFrame]) -> int | None:
    """The leg of the first stage in driving order, `None` if the itinerary has no stages."""
    stages = ordered_stages(tables["stages"])
    return None if stages.empty else int(stages["leg_id"].iloc[0])


def mode_a_car_set(tables: Mapping[str, pd.DataFrame]) -> pd.Index:
    """The cars mode A predicts: the RC1 entries that are on the first leg's start list.

    That start list is the best known set of starters before the first stage (103 of 104 events
    in 2018-2026 match the cars that really started). Without stages or without start-list rows
    for that leg it is every RC1 entry. A start list without any RC1 entry is logged and treated
    as missing. Sorted `entry_id` index; no RC1 entry at all is a `ValueError`.
    """
    entries = tables["entries"]
    rc1 = entries.loc[entries["is_rc1"], "entry_id"].astype("int64")
    if rc1.empty:
        raise ValueError("The entry list has no RC1 entry")
    cars = rc1
    leg_id = _first_leg_id(tables)
    start_lists = tables["start_lists"]
    on_list = start_lists.loc[start_lists["leg_id"] == leg_id, "entry_id"]
    if leg_id is not None and not on_list.empty:
        listed = rc1[rc1.isin(on_list)]
        if listed.empty:
            log.warning("The start list of the first leg holds no RC1 entry; using all RC1 entries")
        else:
            cars = listed
    return pd.Index(sorted(cars.unique()), name="entry_id", dtype="int64")


def _predictor(baselines: Mapping[str, Any], model: str, mode: str) -> Predictor:
    if model not in baselines:
        raise ValueError(f"Unknown mode {mode} model {model!r}; choose one of {sorted(baselines)}")
    return baselines[model]()


def _require_aware(now: datetime) -> None:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("`now` must be timezone-aware")


def _text(value: object) -> str | None:
    return None if pd.isna(value) else str(value)


def _person(first: object, last: object) -> str | None:
    parts = [str(part) for part in (first, last) if not pd.isna(part)]
    return " ".join(parts) if parts else None


def _date_text(value: object) -> str | None:
    return None if pd.isna(value) else pd.Timestamp(value).date().isoformat()


def _event_block(event: Mapping[str, object]) -> dict[str, Any]:
    return {
        "season": int(event["season"]),
        "round": int(event["round"]),
        "event_id": int(event["event_id"]),
        "name": event["name"],
        "country": event.get("country"),
        "surface": event.get("surface"),
        "start_date": _date_text(event["start_date"]),
        "finish_date": _date_text(event.get("finish_date")),
    }


def _inputs_block(
    event: Mapping[str, object],
    tables: Mapping[str, pd.DataFrame],
    frame: pd.DataFrame,
    history: pd.DataFrame,
) -> dict[str, Any]:
    entries = tables["entries"]
    leg_id = _first_leg_id(tables)
    start_lists = tables["start_lists"]
    status = start_lists.loc[start_lists["leg_id"] == leg_id, "published_status"].dropna()
    earlier = 0
    if not history.columns.empty:
        before = history["start_date"] < pd.Timestamp(event["start_date"])
        earlier = int(history.loc[before, "event_id"].nunique())
    return {
        "rc1_entries": int(entries["is_rc1"].sum()),
        "start_list": str(status.iloc[0]) if leg_id is not None and not status.empty else None,
        "shakedown_cars": int(frame["best_shakedown_ms"].notna().sum()),
        "history_events": earlier,
    }


def _rows(
    tables: Mapping[str, pd.DataFrame], frame: pd.DataFrame, ranks: pd.Series, mode_b: bool
) -> list[dict[str, Any]]:
    entries = tables["entries"].set_index("entry_id")
    rows = []
    for row in (
        frame.assign(predicted_position=ranks).sort_values("predicted_position").itertuples()
    ):
        entry = entries.loc[row.entry_id]
        values: dict[str, Any] = {
            "predicted_position": row.predicted_position,
            "entry_id": row.entry_id,
            "driver_id": row.driver_id,
            "car_number": row.car_number,
            "driver": _person(entry["driver_first_name"], entry["driver_last_name"]),
            "driver_code": _text(entry["driver_code"]),
            "codriver": _person(entry["codriver_first_name"], entry["codriver_last_name"]),
            "team": _text(entry["entrant"]),
            "manufacturer": _text(entry["manufacturer"]),
            "entry_list_order": row.entry_list_order,
            "best_shakedown_ms": row.best_shakedown_ms,
        }
        if mode_b:
            values.update(
                current_position=row.current_position,
                running=row.running,
                rejoined=row.rejoined,
                stages_missed=row.stages_missed,
                total_ms=row.total_ms,
                gap_to_leader_ms=row.gap_to_leader_ms,
            )
        rows.append(values)
    return rows


def _payload(
    event: Mapping[str, object],
    tables: Mapping[str, pd.DataFrame],
    frame: pd.DataFrame,
    history: pd.DataFrame,
    predictor: Predictor,
    model: str,
    kind: str,
    now: datetime,
    cutoff: dict[str, Any] | None,
) -> dict[str, Any]:
    ranks = predictor.fit(history.copy()).predict(frame)
    mode_b = cutoff is not None
    return json_ready(
        {
            "schema_version": SCHEMA_VERSION,
            "generated_at": now.isoformat(timespec="seconds"),
            "event": _event_block(event),
            "mode": "B" if mode_b else "A",
            "stages_completed": int(frame["stages_completed"].iloc[0]) if mode_b else 0,
            "cutoff": cutoff,
            "model": {"name": model, "kind": kind},
            "inputs": _inputs_block(event, tables, frame, history),
            "predictions": _rows(tables, frame, ranks, mode_b),
        }
    )


def predict_mode_a(
    event: Mapping[str, object],
    tables: Mapping[str, pd.DataFrame],
    history: pd.DataFrame,
    model: str | ModelSpec,
    *,
    now: datetime,
) -> dict[str, Any]:
    """Mode A: the prediction before the first stage, as a payload dict (schema version 1).

    `event` is the event's row of the `events` table, `tables` its event tables (a live fetch is
    fine) and `history` the rows, with labels, of stored events (possibly an empty frame). `model`
    is a key of `MODE_A_BASELINES` (then `history` needs the mode A frame columns) or a `ModelSpec`
    (then the cars table of `features.inputs`, `CAR_COLUMNS`, see `_model_inputs`). Only earlier
    events and what was published before the event are used; the event's own labels are never read.
    """
    _require_aware(now)
    if isinstance(model, ModelSpec):
        config = replace(FeatureConfig(), groups=FEATURE_SETS[model.feature_set])
        frame, train = _model_inputs(event, tables, history, config)
        predictor = model.predictor(config)
        return _payload(event, tables, frame, train, predictor, model.name, "model", now, None)
    predictor = _predictor(MODE_A_BASELINES, model, "A")
    frame = pre_event_frame(event, tables, mode_a_car_set(tables))
    return _payload(event, tables, frame, history, predictor, model, "baseline", now, None)


def _model_inputs(
    event: Mapping[str, object],
    tables: Mapping[str, pd.DataFrame],
    history: pd.DataFrame,
    config: FeatureConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The live frame (without labels) and the training rows, both with the feature columns.

    The same path as the backtest (`model_selection.feature_event_frames`): the cars of the stored
    events that started before the event plus the live cars (`live_cars`, no labels and no
    outcomes) go through `with_features` together. A feature never reads a later event, and the
    model trains only on rows that started earlier, so dropping later history rows changes nothing;
    it also keeps a stored copy of the event itself out. The live prediction equals the backtest's
    when the first leg's start list holds exactly the cars that start (the backtest's car set comes
    from the stage times): the share and rank features are relative to the field. Without earlier
    rows the training frame is empty and the model falls back to the championship order.
    """
    live = live_cars(event, tables, mode_a_car_set(tables))
    earlier = pd.DataFrame()
    if not history.columns.empty:
        missing = [column for column in CAR_COLUMNS if column not in history.columns]
        if missing:
            raise ValueError(f"The history lacks the cars-table columns {missing}")
        before = history["start_date"] < pd.Timestamp(event["start_date"])
        earlier = history.loc[before, list(CAR_COLUMNS)]
    if earlier.empty:
        table = with_features(live, config)
        train = pd.DataFrame()
    else:
        table = with_features(pd.concat([earlier, live], ignore_index=True), config)
        train = table.iloc[: len(earlier)].reset_index(drop=True)
        table = table.iloc[len(earlier) :]
    labels = [column for column in LABEL_COLUMNS if column in table.columns]
    return table.drop(columns=labels).reset_index(drop=True), train


def predict_mode_b(
    event: Mapping[str, object],
    tables: Mapping[str, pd.DataFrame],
    k: int,
    history: pd.DataFrame,
    model: str,
    *,
    now: datetime,
) -> dict[str, Any]:
    """Mode B: the prediction after the stage with index `k` (driving order, 1..N).

    `history` holds the cut-off frames, with labels, of stored events and `model` is a key of
    `MODE_B_BASELINES`. The stage times and results of stages after `k` are dropped first; the
    stage plan stays, because the planned distance is published beforehand. `stages_completed`
    counts the stages up to `k` with RC1 times, so a cancelled stage does not count.
    """
    _require_aware(now)
    predictor = _predictor(MODE_B_BASELINES, model, "B")
    stages = ordered_stages(tables["stages"])
    if not 1 <= k <= len(stages):
        raise ValueError(f"Stage index {k} is outside 1..{len(stages)}")
    later = set(stages.loc[stages["stage_index"] > k, "stage_id"])
    times, results = tables["stage_times"], tables["stage_results"]
    truncated = {
        **tables,
        "stage_times": times[~times["stage_id"].isin(later)],
        "stage_results": results[~results["stage_id"].isin(later)],
    }
    replay = Replay(truncated)
    frame = cutoff_frame(pre_event_frame(event, tables, replay.car_set), replay, k)
    stage = stages.loc[stages["stage_index"] == k].iloc[0]
    cutoff = {
        "stage_index": k,
        "stage_number": int(stage["number"]),
        "stage_code": _text(stage["code"]),
        "stage_name": _text(stage["name"]),
        "distance_share": round(float(frame["distance_share"].iloc[0]), 4),
        "stages_planned": len(stages),
    }
    return _payload(event, tables, frame, history, predictor, model, "baseline", now, cutoff)


def update_latest(output_dir: Path) -> bool:
    """Make `latest.json` a byte copy of the chronologically latest prediction file.

    The latest is the last of `saved_predictions`, not the file written most recently. Nothing is
    written if the copy is already identical; False is also returned without any prediction.
    """
    saved = saved_predictions(output_dir)
    if not saved:
        return False
    data = saved[-1][1].read_bytes()
    target = predictions_dir(output_dir) / LATEST_NAME
    if target.is_file() and target.read_bytes() == data:
        return False
    write_atomic(target, lambda tmp: tmp.write_bytes(data))
    return True


def write_prediction(payload: Mapping[str, Any], output_dir: Path, *, overwrite: bool) -> bool:
    """Write the payload to its file in `output/predictions/` and refresh `latest.json`.

    A new file is always written. A file of the same event is left alone with `overwrite=False`
    and rewritten only if the content changed (`generated_at` aside) with `overwrite=True`. A file
    that belongs to another event id (a renumbered calendar) is a `ValueError`. Returns True if
    the prediction file was written.
    """
    event = payload["event"]
    path = prediction_path(output_dir, event["season"], event["round"], payload["stages_completed"])
    existing = read_json(path)
    if existing is None:
        write_json(path, payload)
        written = True
    else:
        found = existing.get("event", {}).get("event_id")
        if found != event["event_id"]:
            raise ValueError(
                f"{path} belongs to event {found}, not event {event['event_id']}: "
                "the calendar was probably renumbered"
            )
        written = overwrite and write_json_if_changed(path, payload)
    update_latest(output_dir)
    return written


def format_gap(ms: int | None) -> str:
    """A gap to the leader as `+12.3`, `+1:02.3` or `+1:02:03.4` (tenths, rounded down)."""
    if ms is None:
        return "-"
    if ms < 0:
        raise ValueError(f"A gap cannot be negative, got {ms}")
    tenths = ms // 100
    seconds, tenth = divmod(tenths, 10)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"+{hours}:{minutes:02d}:{seconds:02d}.{tenth}"
    if minutes:
        return f"+{minutes}:{seconds:02d}.{tenth}"
    return f"+{seconds}.{tenth}"


def format_prediction(payload: Mapping[str, Any]) -> str:
    """A short table for the terminal: a heading, then one line per car in predicted order."""
    event, model = payload["event"], payload["model"]
    if payload["mode"] == "A":
        moment = "before the first stage"
    else:
        cutoff = payload["cutoff"]
        moment = (
            f"after {cutoff['stage_code'] or 'stage ' + str(cutoff['stage_number'])} "
            f"({payload['stages_completed']} of {cutoff['stages_planned']} stages, "
            f"{cutoff['distance_share']:.0%} of the distance)"
        )
    heading = (
        f"{event['name']} ({event['season']}, round {event['round']}), "
        f"mode {payload['mode']}, {moment}, {model['kind']} {model['name']}"
    )
    header = ["Pos", "No.", "Driver", "Team"]
    table = []
    for row in payload["predictions"]:
        line = [
            str(row["predicted_position"]),
            str(row["car_number"]),
            row["driver"] or "-",
            row["manufacturer"] or row["team"] or "-",
        ]
        if payload["mode"] == "B":
            place = str(row["current_position"]) if row["running"] else "out"
            line += [place, format_gap(row["gap_to_leader_ms"]) if row["running"] else "-"]
        table.append(line)
    if payload["mode"] == "B":
        header += ["Now", "Gap"]
    widths = [max(len(cell) for cell in column) for column in zip(header, *table, strict=True)]
    lines = [
        " ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in [header, *table]
    ]
    return "\n".join([heading, *lines])
