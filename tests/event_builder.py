"""Small synthetic events with the exact table schemas, for the evaluation tests.

A test describes an event in a few lines (entries, stages, stage times, penalties, the final
classification, start lists, split start times) and `EventBuilder.tables()` returns all nine
event tables, conformed. Columns a test does not set get a neutral value (0, False or missing).
The overall classification after each stage (`stage_results`) is derived the way the API reports
it: every car with a time on the stage, its cumulative time plus penalties, positions by total.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from wrc_predictor.data import store
from wrc_predictor.data.schema import EVENT_TABLES, TABLES, conform
from wrc_predictor.evaluation.frames import cutoff_frame, event_frame
from wrc_predictor.evaluation.replay import Replay, ordered_stages

_DEFAULTS = {"int64": 0, "bool": False, "float64": 0.0}


def frame(table: str, rows: list[dict[str, object]]) -> pd.DataFrame:
    """A conformed table from partial rows; unset non-nullable columns get 0, False or 0.0."""
    schema = TABLES[table]
    df = pd.DataFrame(rows, columns=list(schema.columns))
    for column, dtype in schema.columns.items():
        if dtype in _DEFAULTS:
            df[column] = df[column].fillna(_DEFAULTS[dtype]).infer_objects()
    return conform(df, table)


class EventBuilder:
    """Describe one event step by step; stage ids are `1000 + number` unless given."""

    def __init__(self, season: int = 2022, event_id: int = 1) -> None:
        self.season = season
        self.event_id = event_id
        self._entries: list[dict[str, object]] = []
        self._stages: list[dict[str, object]] = []
        self._times: list[dict[str, object]] = []
        self._penalties: dict[tuple[int, int], int] = {}
        self._classified: list[int] = []
        self._shakedown: list[dict[str, object]] = []
        self._start_lists: list[dict[str, object]] = []
        self._splits: list[dict[str, object]] = []

    def _base(self) -> dict[str, object]:
        return {"season": self.season, "event_id": self.event_id}

    def entry(
        self,
        entry_id: int,
        driver_id: int | None = None,
        *,
        rc1: bool = True,
        entry_list_order: int | None = None,
        car_number: str | None = None,
        final_status: str = "Entry",
        name: tuple[str, str] | None = None,
        manufacturer: str | None = None,
    ) -> EventBuilder:
        driver_id = entry_id + 100 if driver_id is None else driver_id
        first_name, last_name = (None, f"D{driver_id}") if name is None else name
        self._entries.append(
            {
                **self._base(),
                "entry_id": entry_id,
                "driver_id": driver_id,
                "driver_first_name": first_name,
                "driver_last_name": last_name,
                "car_number": str(entry_id) if car_number is None else car_number,
                "is_rc1": rc1,
                "group_name": "Rally1" if rc1 else "Rally2",
                "entry_list_order": entry_list_order,
                "final_status": final_status,
                "manufacturer": manufacturer,
            }
        )
        return self

    def stage(
        self,
        number: int,
        *,
        leg: int = 1,
        status: str = "Completed",
        stage_type: str = "SpecialStage",
        distance_km: float = 10.0,
        first_car_due_utc: datetime | None = None,
    ) -> EventBuilder:
        self._stages.append(
            {
                **self._base(),
                "stage_id": 1000 + number,
                "number": number,
                "code": f"SS{number}",
                "distance_km": distance_km,
                "stage_type": stage_type,
                "status": status,
                "leg_id": 100 + leg,
                "leg_order": leg,
                "leg_date": date(self.season, 5, leg),
                "section_order": 1,
                "first_car_due_utc": first_car_due_utc,
            }
        )
        return self

    def time(
        self,
        entry_id: int,
        number: int,
        elapsed_ms: int | None,
        *,
        source: str = "Default",
        status: str | None = None,
    ) -> EventBuilder:
        """A stage time; `elapsed_ms=None` is a row without a time (status `DNF` by default)."""
        if status is None:
            status = "Completed" if elapsed_ms is not None else "DNF"
        self._times.append(
            {
                **self._base(),
                "stage_id": 1000 + number,
                "entry_id": entry_id,
                "elapsed_ms": elapsed_ms,
                "status": status,
                "source": source,
            }
        )
        return self

    def times(self, entry_id: int, elapsed_ms: dict[int, int]) -> EventBuilder:
        """Default times of one car, keyed by stage number."""
        for number, elapsed in elapsed_ms.items():
            self.time(entry_id, number, elapsed)
        return self

    def penalty(self, entry_id: int, number: int, penalty_ms: int) -> EventBuilder:
        """The car's cumulative penalty in the classification after this stage and later ones."""
        self._penalties[(entry_id, number)] = penalty_ms
        return self

    def classify(self, *entry_ids: int) -> EventBuilder:
        """The final results: these cars, in this order."""
        self._classified = list(entry_ids)
        return self

    def shakedown(self, entry_id: int, *runs_ms: int) -> EventBuilder:
        for run, run_ms in enumerate(runs_ms, start=1):
            self._shakedown.append(
                {
                    **self._base(),
                    "shakedown_time_id": len(self._shakedown) + 1,
                    "entry_id": entry_id,
                    "shakedown_number": 1,
                    "run_number": run,
                    "run_ms": run_ms,
                }
            )
        return self

    def start_list(
        self, leg: int, *entry_ids: int, published_status: str = "Published"
    ) -> EventBuilder:
        """The start list of a leg: these cars in this order (`leg_id` is `100 + leg`)."""
        for start_order, entry_id in enumerate(entry_ids, start=1):
            self._start_lists.append(
                {
                    **self._base(),
                    "leg_id": 100 + leg,
                    "leg_order": leg,
                    "start_list_id": 200 + leg,
                    "published_status": published_status,
                    "entry_id": entry_id,
                    "start_order": start_order,
                }
            )
        return self

    def split(
        self,
        entry_id: int,
        number: int,
        start_utc: datetime,
        *,
        elapsed_ms: int | None = None,
        split_point: int = 1,
    ) -> EventBuilder:
        """A split row of one car on a stage: when it started (`start_utc`) and a split time."""
        self._splits.append(
            {
                **self._base(),
                "stage_id": 1000 + number,
                "split_point_id": 100 * number + split_point,
                "entry_id": entry_id,
                "elapsed_ms": elapsed_ms,
                "start_utc": start_utc,
            }
        )
        return self

    def road_order(
        self,
        number: int,
        *entry_ids: int,
        first_start: datetime | None = None,
        interval_s: int = 120,
    ) -> EventBuilder:
        """The road order on a stage: these cars start in this order, `interval_s` apart."""
        first = datetime(self.season, 5, 1, 8, tzinfo=UTC) if first_start is None else first_start
        for position, entry_id in enumerate(entry_ids):
            self.split(entry_id, number, first + timedelta(seconds=interval_s * position))
        return self

    def tables(self) -> dict[str, pd.DataFrame]:
        stages = frame("stages", self._stages)
        times = frame("stage_times", self._times)
        tables = {table: frame(table, []) for table in EVENT_TABLES}
        tables.update(
            entries=frame("entries", self._entries),
            stages=stages,
            stage_times=times,
            stage_results=self._stage_results(stages, times),
            results=frame(
                "results",
                [
                    {**self._base(), "entry_id": entry_id, "position": position}
                    for position, entry_id in enumerate(self._classified, start=1)
                ],
            ),
            shakedown=frame("shakedown", self._shakedown),
            start_lists=frame("start_lists", self._start_lists),
            splits=frame("splits", self._splits),
        )
        return tables

    def _stage_results(self, stages: pd.DataFrame, times: pd.DataFrame) -> pd.DataFrame:
        ordered = stages.sort_values(["leg_order", "number"])
        cumulative: dict[int, int] = {}
        penalty: dict[int, int] = {}
        rows = []
        for stage_id, number in zip(ordered["stage_id"], ordered["number"], strict=True):
            on_stage = times[(times["stage_id"] == stage_id) & times["elapsed_ms"].notna()]
            for entry_id, elapsed in zip(on_stage["entry_id"], on_stage["elapsed_ms"], strict=True):
                cumulative[entry_id] = cumulative.get(entry_id, 0) + int(elapsed)
            for (entry_id, at), value in self._penalties.items():
                if at == number:
                    penalty[entry_id] = value
            totals = sorted(
                (cumulative[e] // 100 * 100 + penalty.get(e, 0), e) for e in on_stage["entry_id"]
            )
            for position, (total, entry_id) in enumerate(totals, start=1):
                rows.append(
                    {
                        **self._base(),
                        "stage_id": stage_id,
                        "entry_id": entry_id,
                        "position": position,
                        "stage_time_ms": cumulative[entry_id],
                        "penalty_ms": penalty.get(entry_id, 0),
                        "total_ms": total,
                    }
                )
        return frame("stage_results", rows)


# --- Ready-made events for the backtest and CLI tests ------------------------------------------

CARS = (1, 2, 3)  # entry ids; the driver ids are 101, 102, 103


def event_tables(
    season: int,
    event_id: int,
    *,
    classify: tuple[int, ...] = CARS,
    distances: tuple[float, ...] = (8.0, 12.0, 10.0),
    cancel: int | None = None,
    shakedown: bool = True,
    manufacturers: Mapping[int, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """A small event: car 1 is fastest on every stage, then car 2, then car 3.

    Stage k (k = 1..len(distances)) is 1 leg, `cancel` is a stage that was cancelled.
    `manufacturers` optionally names the manufacturer per entry id (missing by default).
    """
    builder = EventBuilder(season=season, event_id=event_id)
    for car in CARS:
        builder.entry(car, entry_list_order=car, manufacturer=(manufacturers or {}).get(car))
    for number, distance in enumerate(distances, start=1):
        status = "Cancelled" if number == cancel else "Completed"
        builder.stage(number, status=status, distance_km=distance)
        if number != cancel:
            for car in CARS:
                builder.time(car, number, 60000 + 1000 * car + 100 * number)
    builder.classify(*classify)
    if shakedown:
        for car in CARS:
            builder.shakedown(car, 90000 + 1000 * car)
    return builder.tables()


SURFACE_BY_COUNTRY = {
    "FIN": ("Gravel", "gravel"),
    "SWE": ("Snow", "snow"),
    "ESP": ("Tarmac", "tarmac"),
}

# (season, event_id, start, round, country, final order, shakedown rows)
STORED_EVENTS = (
    (2022, 1, "2022-03-01", 1, "FIN", (3, 2, 1), True),
    (2022, 2, "2022-06-01", 2, "SWE", (1, 2, 3), True),
    (2023, 3, "2023-03-01", 1, "FIN", (1, 2, 3), True),
    (2023, 4, "2023-06-01", 2, "SWE", (3, 2, 1), False),
)


def write_synthetic_tables(tables_dir: Path, *, shakedown: bool = True) -> None:
    """Two seasons of two events, plus a 2023 event that is listed but has no data."""
    for season in (2022, 2023):
        rows = []
        for event_season, event_id, start, round_, country, final, has_shakedown in STORED_EVENTS:
            if event_season != season:
                continue
            tables = event_tables(
                season, event_id, classify=final, shakedown=shakedown and has_shakedown
            )
            store.write_event_tables(tables_dir, season, event_id, tables)
            rows.append(
                {
                    "season": season,
                    "event_id": event_id,
                    "round": round_,
                    "name": f"Rally {event_id}",
                    "country_iso3": country,
                    "start_date": start,
                    "surface_raw": SURFACE_BY_COUNTRY[country][0],
                    "surface": SURFACE_BY_COUNTRY[country][1],
                    "has_data": True,
                }
            )
        if season == 2023:
            rows.append(
                {
                    "season": 2023,
                    "event_id": 5,
                    "round": 3,
                    "name": "Rally 5",
                    "country_iso3": "ESP",
                    "start_date": "2023-09-01",
                    "surface_raw": SURFACE_BY_COUNTRY["ESP"][0],
                    "surface": SURFACE_BY_COUNTRY["ESP"][1],
                    "has_data": False,
                }
            )
        store.write_calendar(tables_dir, season, frame("events", rows))


# --- The inputs of the exploration tests ---------------------------------------------------------


@dataclass(frozen=True)
class ExplorationData:
    """The cut-off frames and the stored tables of a few events, as the analyses take them."""

    cutoffs: pd.DataFrame
    mode_a: pd.DataFrame
    events: pd.DataFrame
    entries: pd.DataFrame
    stages: pd.DataFrame
    stage_times: pd.DataFrame
    splits: pd.DataFrame
    start_lists: pd.DataFrame


def exploration_data(
    builders: Sequence[EventBuilder],
    *,
    starts: Sequence[str] | None = None,
    surfaces: Sequence[str] | None = None,
) -> ExplorationData:
    """Frames and tables of the events (in the given order); `starts` are their start dates.

    Every event is in the calendar with country FIN, `round` 1, the given surface (gravel by
    default) and, by default, the start date 2022-03-01 plus 30 days per event.
    """
    starts = starts or [
        str(date(2022, 3, 1) + timedelta(days=30 * i)) for i in range(len(builders))
    ]
    surfaces = surfaces or ["gravel"] * len(builders)
    rows, cutoffs, mode_a, parts = [], [], [], [b.tables() for b in builders]
    for builder, tables, start, surface in zip(builders, parts, starts, surfaces, strict=True):
        row = {
            "season": builder.season,
            "round": 1,
            "event_id": builder.event_id,
            "name": f"Rally {builder.event_id}",
            "country_iso3": "FIN",
            "start_date": pd.Timestamp(start),
            "surface": surface,
            "has_data": True,
        }
        rows.append(row)
        replay = Replay(tables)
        frame_a = event_frame(row, tables, replay)
        mode_a.append(frame_a)
        cutoffs.extend(cutoff_frame(frame_a, replay, k) for k in replay.cutoffs)

    def stacked(name: str) -> pd.DataFrame:
        return conform(pd.concat([t[name] for t in parts], ignore_index=True), name)

    return ExplorationData(
        cutoffs=pd.concat(cutoffs, ignore_index=True),
        mode_a=pd.concat(mode_a, ignore_index=True),
        events=frame("events", rows),
        entries=stacked("entries"),
        stages=stacked("stages"),
        stage_times=stacked("stage_times"),
        splits=stacked("splits"),
        start_lists=stacked("start_lists"),
    )


# --- An event for the leakage tests ----------------------------------------------------------

MIN = 60_000


def leakage_event() -> EventBuilder:
    """Every case at once: penalties, an interrupted and a cancelled stage, retirements, rejoins."""
    builder = EventBuilder()
    for entry_id in range(1, 8):
        builder.entry(entry_id, final_status="Retired" if entry_id == 3 else "Entry")
    builder.entry(9, rc1=False)
    builder.stage(1).stage(2, status="Interrupted").stage(3, status="Cancelled")
    builder.stage(4, leg=2).stage(5, leg=2).stage(6, leg=3, stage_type="PowerStage")
    builder.times(1, {1: 5 * MIN, 2: 5 * MIN, 4: 5 * MIN, 5: 5 * MIN, 6: 5 * MIN})
    builder.times(2, {1: 5 * MIN + 1_000, 4: 5 * MIN, 5: 5 * MIN, 6: 5 * MIN + 5})
    builder.time(2, 2, 5 * MIN + 30_000, source="Notional")
    builder.times(3, {1: 5 * MIN - 2_000, 2: 5 * MIN}).time(3, 4, None)  # retires for good
    builder.times(4, {1: 5 * MIN + 3_000, 2: 5 * MIN + 3_000, 6: 5 * MIN})
    builder.time(4, 4, 15 * MIN, source="Rally2").time(4, 5, 15 * MIN, source="Assessed")
    builder.times(5, {1: 5 * MIN + 4_000, 2: 5 * MIN, 4: 5 * MIN, 5: 5 * MIN, 6: 5 * MIN})
    builder.penalty(5, 4, 10_000)
    builder.times(6, {1: 5 * MIN + 6_000, 2: 5 * MIN, 4: 5 * MIN, 6: 5 * MIN})
    builder.time(6, 5, None, status="DNS")
    builder.times(9, {n: 4 * MIN for n in (1, 2, 4, 5, 6)})
    # Entry 7 is a non-starter.
    return builder.classify(1, 2, 5, 6, 4)


def changed_after(tables: dict[str, pd.DataFrame], k: int) -> dict[str, pd.DataFrame]:
    """The same event with everything after stage index k changed, deleted or added.

    The plan of the itinerary (stage distances and types) is published before the event and stays.
    """
    stages = ordered_stages(tables["stages"])
    later = set(stages.loc[stages["stage_index"] > k, "stage_id"])

    times = tables["stage_times"].copy()
    is_later = times["stage_id"].isin(later)
    times.loc[is_later, "elapsed_ms"] = times.loc[is_later, "elapsed_ms"] * 3 + 7
    times.loc[is_later, "source"] = times.loc[is_later, "source"].map(
        {"Default": "Rally2", "Rally2": "Default", "Assessed": "Default", "Notional": "Assessed"}
    )
    times = times[~(is_later & (times["entry_id"] == 1))]  # car 1 disappears after k
    added = frame(
        "stage_times",
        [  # the non-starter suddenly has times after k
            {
                "season": 2022,
                "event_id": 1,
                "stage_id": stage_id,
                "entry_id": 7,
                "elapsed_ms": MIN,
                "status": "Completed",
                "source": "Default",
            }
            for stage_id in sorted(later)
        ],
    )
    times = pd.concat([times, added], ignore_index=True)

    results = tables["stage_results"].copy()
    later_results = results["stage_id"].isin(later)
    results.loc[later_results, "penalty_ms"] = 99_000
    results.loc[later_results, "position"] = (
        results.loc[later_results, "position"].max() + 1 - (results.loc[later_results, "position"])
    )
    results = results[~(later_results & (results["entry_id"] == 2))]

    stages_changed = tables["stages"].copy()
    later_stages = stages_changed["stage_id"].isin(later)
    stages_changed.loc[later_stages, "status"] = "Cancelled"  # the plan (distance, type) stays

    entries = tables["entries"].copy()
    entries["final_status"] = "Retired"
    return {
        **tables,
        "stage_times": frame("stage_times", times.to_dict("records")),
        "stage_results": frame("stage_results", results.to_dict("records")),
        "stages": frame("stages", stages_changed.to_dict("records")),
        "entries": entries,
        "results": frame("results", [{"season": 2022, "event_id": 1, "entry_id": 3}]),
    }
