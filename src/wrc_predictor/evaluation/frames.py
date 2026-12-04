"""Frames: one row per car of one event, the input of every baseline and model.

A **mode A frame** describes an event before its first stage: who the cars are, what is
published before the start, and (as label columns) how the event ended. A **cut-off frame** adds
the state after stage k from the stage cut-off replay, for mode B. Training data is the
concatenation of the frames of earlier events. The columns are documented in
`docs/evaluation.md`.

The rows are sorted by `entry_id`, never by a label, so the row order cannot give the result away.
"""

import re
import unicodedata
from collections.abc import Mapping

import pandas as pd

from wrc_predictor.data.calendar import rally_key
from wrc_predictor.evaluation.replay import STATE_COLUMNS, Replay
from wrc_predictor.evaluation.target import TARGET_COLUMNS, final_order

ID_COLUMNS = (
    "season",
    "round",
    "event_id",
    "start_date",
    "rally_key",
    "entry_id",
    "driver_id",
    "driver_key",
    "car_number",
    "entry_list_order",
)
PRE_EVENT_COLUMNS = ("best_shakedown_ms",)
CUTOFF_COLUMNS = ("stage_index", "stage_number", "stages_completed", "distance_share")

# Columns that describe the end of the event. They are the target of the backtest and are never
# an input for the same event: predictors must give the same prediction without them.
LABEL_COLUMNS = TARGET_COLUMNS

PRE_EVENT_FRAME_COLUMNS = (*ID_COLUMNS, *PRE_EVENT_COLUMNS)
MODE_A_COLUMNS = (*PRE_EVENT_FRAME_COLUMNS, *LABEL_COLUMNS)
CUTOFF_FRAME_COLUMNS = (*MODE_A_COLUMNS, *CUTOFF_COLUMNS, *STATE_COLUMNS)


def driver_key(first_name: str, last_name: str) -> str:
    """The name-based identity of a driver across events: "first last" without accents or case.

    `driver_id` is not stable: the API renumbered every person for 2026 (and probably does so
    again for 2027), so cars of different events are linked by this key. Accents are dropped,
    the text is casefolded and runs of whitespace become one space. A key without any text
    raises a `ValueError`.
    """
    parts = []
    for name in (first_name, last_name):
        text = "" if pd.isna(name) else unicodedata.normalize("NFKD", str(name))
        text = "".join(char for char in text if not unicodedata.combining(char))
        parts.append(re.sub(r"\s+", " ", text.casefold()).strip())
    key = " ".join(part for part in parts if part)
    if not key:
        raise ValueError(f"Driver name {first_name!r} {last_name!r} gives an empty driver_key")
    return key


def pre_event_frame(
    event: Mapping[str, object], tables: Mapping[str, pd.DataFrame], car_set: pd.Index
) -> pd.DataFrame:
    """The mode A frame of one event without its labels, for the cars in `car_set`.

    It reads only `entries` and `shakedown`: no stage times and no results, so it can be built
    before the first stage. `event` is the event's row of the `events` table (`season`, `round`,
    `event_id`, `start_date`, `country_iso3`). A car of `car_set` that is not in the entry list
    raises a `ValueError`. An entry list order of 0 means missing.
    """
    event_id = int(event["event_id"])
    entries = tables["entries"].set_index("entry_id")
    unknown = car_set.difference(entries.index)
    if len(unknown):
        raise ValueError(f"Cars {sorted(unknown.tolist())} are not in the entry list")
    entries = entries.reindex(car_set)
    shakedown = tables["shakedown"].groupby("entry_id")["run_ms"].min()
    entry_list_order = entries["entry_list_order"].astype("Int64")

    frame = pd.DataFrame(
        {
            "season": int(event["season"]),
            "round": int(event["round"]),
            "event_id": event_id,
            "start_date": pd.Timestamp(event["start_date"]),
            "rally_key": rally_key(event_id, event["country_iso3"]),
            "entry_id": car_set.to_numpy(),
            "driver_id": entries["driver_id"].to_numpy(),
            "driver_key": [
                driver_key(first, last)
                for first, last in zip(
                    entries["driver_first_name"], entries["driver_last_name"], strict=True
                )
            ],
            "car_number": entries["car_number"].to_numpy(),
            "entry_list_order": entry_list_order.mask(entry_list_order == 0).to_numpy(),
            "best_shakedown_ms": shakedown.reindex(car_set).to_numpy(),
        }
    )
    return _typed(frame, PRE_EVENT_FRAME_COLUMNS)


def event_frame(
    event: Mapping[str, object], tables: Mapping[str, pd.DataFrame], replay: Replay | None = None
) -> pd.DataFrame:
    """The mode A frame of one event, with its labels.

    `event` is the event's row of the `events` table (`season`, `round`, `event_id`, `start_date`,
    `country_iso3`); `tables` are its event tables, and `replay` optionally the same event already
    prepared by `Replay`. One row per car of the car set (the RC1 cars that started): the
    `pre_event_frame` of those cars plus the labels.
    """
    replay = Replay(tables) if replay is None else replay
    frame = pre_event_frame(event, tables, replay.car_set)
    labels = final_order(tables, replay).set_index("entry_id").reindex(frame["entry_id"])
    for column in LABEL_COLUMNS:
        frame[column] = labels[column].to_numpy()
    return _typed(frame, MODE_A_COLUMNS)


def cutoff_frame(mode_a: pd.DataFrame, replay: Replay, k: int) -> pd.DataFrame:
    """The frame after the stage with index `k`: the mode A frame plus the replayed state.

    `replay` is the event prepared by `Replay`. `stages_completed` counts the stages with times up
    to k. `distance_share` divides their distance by the planned distance of all stages of the
    itinerary, including stages that were cancelled later (which is only known afterwards).
    """
    stages = replay.stages
    timed = [index for index in replay.cutoffs if index <= k]
    completed_km = stages.loc[stages["stage_index"].isin(timed), "distance_km"].sum()
    state = replay.state_after(k).set_index("entry_id")
    if not state.index.sort_values().equals(pd.Index(mode_a["entry_id"])):
        raise ValueError("The mode A frame and the replay have different car sets")
    state = state.reindex(mode_a["entry_id"])

    frame = mode_a.copy()
    frame["stage_index"] = k
    frame["stage_number"] = int(stages.loc[stages["stage_index"] == k, "number"].iloc[0])
    frame["stages_completed"] = len(timed)
    frame["distance_share"] = float(completed_km / stages["distance_km"].sum())
    for column in STATE_COLUMNS:
        frame[column] = state[column].array
    return frame


_DTYPES = {
    "season": "int64",
    "round": "int64",
    "event_id": "int64",
    "start_date": "datetime64[ms]",
    "rally_key": "str",
    "entry_id": "int64",
    "driver_id": "int64",
    "driver_key": "str",
    "car_number": "str",
    "entry_list_order": "Int64",
    "best_shakedown_ms": "Int64",
    "classified": "bool",
    "classified_rank": "Int64",
    "final_rank": "int64",
    "points": "int64",
    "stage_index": "int64",
    "stage_number": "int64",
    "stages_completed": "int64",
    "distance_share": "float64",
    "running": "bool",
    "rejoined": "bool",
    "stages_missed": "int64",
    "last_running_index": "Int64",
    "total_ms": "Int64",
    "penalty_ms": "Int64",
    "current_position": "int64",
    "gap_to_leader_ms": "Int64",
    "gap_to_ahead_ms": "Int64",
}


def _typed(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """The frame with exactly `columns`, in order, with their fixed dtypes."""
    typed = frame[list(columns)].astype({column: _DTYPES[column] for column in columns})
    return typed.sort_values("entry_id", kind="stable").reset_index(drop=True)
