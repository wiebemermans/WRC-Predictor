"""The cars table: the inputs of the mode A features, one row per car per event.

A row holds the mode A frame columns of `evaluation.frames` (ids, pre-event columns and labels),
plus two kinds of extra column:

- context (`CONTEXT_COLUMNS`), known before the first stage: the car's manufacturer, the event's
  surface and regulation era, and the car's place in the start list of the first leg (the road
  order, see below);
- outcomes (`OUTCOME_COLUMNS`), which describe the end of the event like the labels do: whether
  the car was ever out of the rally, and its mean stage pace. They are labels: a feature of an
  event may only read them for earlier events.

The live event has no labels and no outcomes; its rows hold only the pre-event frame columns and
the context.

**Road order.** The start list of the first leg is the road order of the rally only when that leg
has a normal special stage (`SpecialStage`) in the stage plan. A leg that holds only super
specials (the Thursday-night opening of some rallies) starts in another order, roughly the reverse
of the seeding, and says nothing about who opens the road on the gravel stages; the start list of
the next leg is published only after that leg, so it cannot be used before the first stage. Such an
event has no road order at all. Only the stage types of the plan decide this, never a stage status.

**Pace.** `pace_pct` is the mean over a car's stages of `100 * (elapsed / fastest - 1)`: how much
slower than the fastest RC1 car it was on that stage. `fastest` is the fastest `Default` time among
the RC1 car set, so the number measures the car against the field, not against the clock. A stage
only counts when it says something about the car's pace:

- the stage is `Completed` (an interrupted stage has assessed times) and a normal special stage
  (`SpecialStage`: no Power Stage, no super special, which differ in length and in rules);
- the time is a driven `Default` time (`replay.classify_times`, kind `driven`), not a notional,
  assessed or penalty time;
- the car had not missed an earlier stage: after a retirement and rejoin the car runs with damage
  or on another day's plan, and its penalty times are not pace;
- the stage is not an incident of the car: a puncture or an off is not pace. An incident is
  measured against the car's own pace, not against the field: a stage more than
  `PACE_INCIDENT_PCT` points slower than the car's median stage pace in this event (over the
  stages that pass the rules above) is dropped. A slow but steady car (a privateer 12% off the
  fastest on every stage) keeps its real pace; a factory car with one 15% stage among 1% stages
  loses that stage.

`pace_pct` is the mean of the remaining stages. With fewer than `MIN_PACE_STAGES` of them the pace
is missing; `pace_stages` says how many stages the mean holds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wrc_predictor.data.store import stored_event_tables
from wrc_predictor.evaluation import frames
from wrc_predictor.evaluation.frames import MODE_A_COLUMNS, PRE_EVENT_FRAME_COLUMNS
from wrc_predictor.evaluation.replay import DRIVEN, MISSED, Replay, classify_times, ordered_stages

CONTEXT_COLUMNS = ("manufacturer", "surface", "era", "road_order")
OUTCOME_COLUMNS = ("ever_out", "pace_pct", "pace_stages")
CAR_COLUMNS = (*MODE_A_COLUMNS, *CONTEXT_COLUMNS, *OUTCOME_COLUMNS)

# A stage this many points slower than the car's own median stage pace in the event is an
# incident (puncture, off), not pace; fewer stages than `MIN_PACE_STAGES` (after dropping the
# incidents) make the mean too noisy to report.
PACE_INCIDENT_PCT = 10.0
MIN_PACE_STAGES = 3
# Only normal special stages count for the pace: not PowerStage, SuperSpecialStage and
# HeadToHeadSuperSpecialStage.
NORMAL_STAGE_TYPE = "SpecialStage"

# The tables a car row is built from (the same as the backtest uses, plus the start lists) and
# the ones that may be missing for an event. Kept here, not imported from `evaluation.backtest`,
# so that the backtest can use the features later without an import cycle; a test pins that this
# tuple contains the backtest's.
FEATURE_TABLES = (
    "entries",
    "results",
    "stages",
    "stage_times",
    "stage_results",
    "shakedown",
    "start_lists",
)
FEATURE_OPTIONAL_TABLES = ("shakedown", "start_lists")

_EVENT_COLUMNS = ("season", "round", "event_id", "name", "start_date")
_EVENT_DTYPES = {
    "season": "int64",
    "round": "int64",
    "event_id": "int64",
    "name": "str",
    "start_date": "datetime64[ms]",
}
_DTYPES = {
    **frames._DTYPES,
    "manufacturer": "str",
    "surface": "str",
    "era": "str",
    "road_order": "Int64",
    "ever_out": "float64",
    "pace_pct": "float64",
    "pace_stages": "int64",
}

# Regulation eras by their first season; the last one is open-ended. Car and team features may
# not transfer across eras (2018-2021 WRC cars, 2022-2026 Rally1, from 2027 WRC27).
ERAS: tuple[tuple[int, str], ...] = ((2018, "wrc"), (2022, "rally1"), (2027, "wrc27"))


def era_of(season: int) -> str:
    """The regulation era of a season; a season before the first era raises a `ValueError`."""
    label = None
    for first, name in ERAS:
        if season >= first:
            label = name
    if label is None:
        raise ValueError(f"Season {season} is before the first era ({ERAS[0][0]})")
    return label


def car_context(
    event: Mapping[str, object], tables: Mapping[str, pd.DataFrame], car_set: pd.Index
) -> pd.DataFrame:
    """The context of the cars in `car_set`: `entry_id` and `CONTEXT_COLUMNS`, sorted by entry id.

    Everything is known before the first stage: the manufacturer from `entries`, the surface from
    the event row (missing if the calendar has none), the era of the season, and the road order:
    the place in the start list of the leg of the first stage in driving order, renumbered 1..m
    among the cars of `car_set`. It is missing for a car that is not on that list, and for all cars
    without stages, without a start list, or when that first leg has no normal special stage (a
    super-special opening starts in a different order, see the module docstring). Only the stage
    plan (leg ids, order and types) is read from `stages`, never a status or a time, so the context
    is the same at any stage cut-off.
    """
    entries = tables["entries"].set_index("entry_id")
    unknown = car_set.difference(entries.index)
    if len(unknown):
        raise ValueError(f"Cars {sorted(unknown.tolist())} are not in the entry list")
    ids = car_set.sort_values()
    surface = event.get("surface")
    surface = None if pd.isna(surface) else str(surface)
    context = pd.DataFrame(
        {
            "entry_id": ids.to_numpy(),
            "manufacturer": entries["manufacturer"].reindex(ids).array,
            "surface": pd.Series([surface] * len(ids), dtype="str").array,
            "era": era_of(int(event["season"])),
            "road_order": _road_order(tables, ids).array,
        }
    )
    return _typed(context, ("entry_id", *CONTEXT_COLUMNS))


def _road_order(tables: Mapping[str, pd.DataFrame], car_set: pd.Index) -> pd.Series:
    """The start order on the first leg, renumbered among `car_set`; missing where unknown.

    Unknown for everybody when there are no stages or when the first leg has no `SpecialStage`.
    """
    stages = tables["stages"]
    unknown = pd.Series(pd.NA, index=car_set, dtype="Int64")
    if stages.empty:
        return unknown
    ordered = ordered_stages(stages)
    leg_id = ordered["leg_id"].iloc[0]
    first_leg = ordered[ordered["leg_id"] == leg_id]
    if not (first_leg["stage_type"] == NORMAL_STAGE_TYPE).any():
        return unknown
    starts = tables["start_lists"]
    starts = starts[
        (starts["leg_id"] == leg_id)
        & starts["entry_id"].isin(car_set)
        & starts["start_order"].notna()
    ]
    starts = starts.sort_values(["start_order", "entry_id"], kind="stable")
    order = pd.Series(np.arange(1, len(starts) + 1), index=starts["entry_id"].to_numpy())
    return order.astype("Int64").reindex(car_set)


def event_outcomes(tables: Mapping[str, pd.DataFrame], replay: Replay) -> pd.DataFrame:
    """The outcomes of the cars in `replay.car_set`: `entry_id` and `OUTCOME_COLUMNS`.

    `ever_out` is 1.0 if the car missed a stage in the state after the last stage with times (it
    retired, with or without a later rejoin), else 0.0. `pace_pct` and `pace_stages` are defined
    in the module docstring (incidents are relative to the car's own median pace). Both describe
    the end of the event, so they are labels. Sorted by entry id.
    """
    car_set = replay.car_set
    info = replay.stages[["stage_id", "stage_index", "status", "stage_type"]]
    info = info.rename(columns={"status": "stage_status"})
    times = tables["stage_times"]
    times = times[times["entry_id"].isin(car_set)].merge(info, on="stage_id")
    kind = classify_times(times)

    # The first stage each car missed, over the stages with times as `Replay` counts them.
    rows = times.assign(kind=kind).set_index(["entry_id", "stage_index"])
    grid = pd.MultiIndex.from_product([car_set, replay.cutoffs])
    missed = (rows["kind"].reindex(grid, fill_value=MISSED) == MISSED).unstack().to_numpy()
    cutoffs = np.asarray(replay.cutoffs)
    first_missed = pd.Series(
        np.where(missed.any(axis=1), cutoffs[missed.argmax(axis=1)], np.iinfo("int64").max),
        index=car_set,
    )

    default = times[(times["source"] == "Default") & times["elapsed_ms"].notna()]
    fastest = default.groupby("stage_id")["elapsed_ms"].min()
    elapsed = times["elapsed_ms"].astype("float64")
    times = times.assign(
        pace=100.0 * (elapsed / times["stage_id"].map(fastest).astype("float64") - 1)
    )
    counted = times[
        (kind == DRIVEN)
        & (times["stage_status"] == "Completed")
        & (times["stage_type"] == NORMAL_STAGE_TYPE)
        & (times["stage_index"] < times["entry_id"].map(first_missed))
    ]
    median = counted.groupby("entry_id")["pace"].transform("median")
    counted = counted[counted["pace"] <= median + PACE_INCIDENT_PCT]
    pace = counted.groupby("entry_id")["pace"].agg(["mean", "count"]).reindex(car_set)
    pace_stages = pace["count"].fillna(0).astype("int64")

    state = replay.state_after(replay.cutoffs[-1]).set_index("entry_id")
    outcomes = pd.DataFrame(
        {
            "entry_id": car_set.to_numpy(),
            "ever_out": (state["stages_missed"] > 0).reindex(car_set).astype("float64").to_numpy(),
            "pace_pct": pace["mean"].where(pace_stages >= MIN_PACE_STAGES).to_numpy(),
            "pace_stages": pace_stages.to_numpy(),
        }
    )
    return _typed(outcomes, ("entry_id", *OUTCOME_COLUMNS))


def event_cars(
    event: Mapping[str, object], tables: Mapping[str, pd.DataFrame], replay: Replay | None = None
) -> pd.DataFrame:
    """The cars of a finished event: `CAR_COLUMNS`, sorted by entry id.

    The mode A frame with its labels (`frames.event_frame`), the context and the outcomes.
    `replay` optionally is the event already prepared by `Replay`.
    """
    replay = Replay(tables) if replay is None else replay
    cars = frames.event_frame(event, tables, replay)
    cars = _with_columns(cars, car_context(event, tables, replay.car_set), CONTEXT_COLUMNS)
    cars = _with_columns(cars, event_outcomes(tables, replay), OUTCOME_COLUMNS)
    return _typed(cars, CAR_COLUMNS)


def live_cars(
    event: Mapping[str, object], tables: Mapping[str, pd.DataFrame], car_set: pd.Index
) -> pd.DataFrame:
    """The cars of an event that is still to be predicted: pre-event columns and context only.

    No labels and no outcomes; after concatenating with `event_cars` frames they are missing.
    """
    cars = frames.pre_event_frame(event, tables, car_set)
    cars = _with_columns(cars, car_context(event, tables, car_set), CONTEXT_COLUMNS)
    return _typed(cars, (*PRE_EVENT_FRAME_COLUMNS, *CONTEXT_COLUMNS))


@dataclass(frozen=True)
class FeatureInputs:
    """The stored events and their cars: the input of the mode A features and backtest."""

    events: pd.DataFrame
    cars: pd.DataFrame


def load_feature_inputs(tables_dir: Path, last_season: int | None = None) -> FeatureInputs:
    """The cars table of every stored event with data (up to `last_season`, if given).

    `events` has one row per event (`season`, `round`, `event_id`, `name`, `start_date`), `cars`
    one row per car per event (`CAR_COLUMNS`); both are sorted by (`start_date`, `event_id`) and
    `cars` further by `entry_id`. No stored event gives two empty frames.
    """
    rows, parts = [], []
    stored = stored_event_tables(tables_dir, FEATURE_TABLES, FEATURE_OPTIONAL_TABLES, last_season)
    for row, tables in stored:
        try:
            parts.append(event_cars(row, tables, Replay(tables)))
        except ValueError as error:
            label = f"{row['season']} {row['name']} (event {row['event_id']})"
            raise ValueError(f"{label}: {error}") from error
        rows.append({column: row[column] for column in _EVENT_COLUMNS})
    events = pd.DataFrame(rows, columns=list(_EVENT_COLUMNS))
    cars = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(CAR_COLUMNS))
    events = events.astype(_EVENT_DTYPES)
    cars = _typed(cars, CAR_COLUMNS)
    events = events.sort_values(["start_date", "event_id"], kind="stable").reset_index(drop=True)
    cars = cars.sort_values(["start_date", "event_id", "entry_id"], kind="stable")
    return FeatureInputs(events=events, cars=cars.reset_index(drop=True))


def _with_columns(
    cars: pd.DataFrame, extra: pd.DataFrame, columns: tuple[str, ...]
) -> pd.DataFrame:
    """`cars` with `columns` of `extra` (which has an `entry_id` column) added, matched by car."""
    aligned = extra.set_index("entry_id").reindex(cars["entry_id"])
    cars = cars.copy()
    for column in columns:
        cars[column] = aligned[column].array
    return cars


def _typed(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """The frame with exactly `columns`, in order, with their fixed dtypes."""
    return frame[list(columns)].astype({column: _DTYPES[column] for column in columns})
