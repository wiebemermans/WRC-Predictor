"""Parse validated API responses into the conformed tables of ``schema.TABLES``.

Raw values are kept as delivered (stage and entry statuses, stage-time sources, ...); filtering
is the business of the features and metrics that use them. Text is repaired here and never in the
raw JSON cache.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from wrc_predictor.data.calendar import normalise_surface
from wrc_predictor.data.models import (
    Entry,
    EventDetail,
    EventStage,
    Itinerary,
    RallyResult,
    SeasonDetail,
    ShakedownTime,
    SplitTime,
    StageTime,
    StartList,
)
from wrc_predictor.data.schema import EVENT_TABLES, TABLES, conform, empty


def repair_text(text: str | None) -> str | None:
    """Repair double-encoded UTF-8 ("SÃ©bastien" becomes "Sébastien").

    Text that is ASCII or cannot be decoded again is returned unchanged, so correct text such as
    "TÄNAK" or "Łukasz" is safe.
    """
    if text is None or text.isascii():
        return text
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except UnicodeError:
            continue
    return text


class TextRepairer:
    """``repair_text`` that counts how many values it actually changed."""

    def __init__(self) -> None:
        self.changed = 0

    def __call__(self, text: str | None) -> str | None:
        repaired = repair_text(text)
        if repaired != text:
            self.changed += 1
        return repaired


def is_rc1(group_name: str | None, class_names: Sequence[str]) -> bool:
    """Whether an entry is in the top class.

    Checks both the group name and the class names: they are swapped in 2022 Japan and 2023
    Mexico (group "RC1" with class "Rally1" instead of the other way round).
    """
    names = [group_name, *class_names]
    return any(name is not None and name.strip().upper() == "RC1" for name in names)


# Labels that point at the top class without being "RC1": Rally1, WRC27, the 2027 title name "WRC1"
# and the Rally2 cars with the Rally1 kit. Whole numbers only, so WRC2, RC2 and Rally2 never match.
_LIKE_TOP_CLASS = re.compile(r"\bRC1\b|\b(?:RALLY|WRC)[\s-]*(?:1|27)\b|\bKIT\b", re.I)


def looks_like_top_class(group_name: str | None, class_name: str | None) -> bool:
    """Whether a label resembles the top class; only to warn about entries `is_rc1` leaves out."""
    return any(
        isinstance(name, str) and _LIKE_TOP_CLASS.search(name) for name in (group_name, class_name)
    )


@dataclass(frozen=True)
class RawEvent:
    """Everything fetched for one event, validated but not yet tabular."""

    season: int
    event: EventDetail
    rally_id: int
    entries: list[Entry]
    results: list[RallyResult]
    itinerary: Itinerary
    event_stages: list[EventStage]
    start_lists: dict[int, StartList]  # by itinerary leg id; legs without a start list are absent
    shakedown: list[ShakedownTime]
    # By stage id; stages that were not fetched are absent.
    stage_times: dict[int, list[StageTime]]
    stage_results: dict[int, list[RallyResult]]
    split_times: dict[int, list[SplitTime]]


def _frame(rows: list[dict[str, Any]], table: str) -> pd.DataFrame:
    if not rows:
        return empty(table)
    return conform(pd.DataFrame(rows, columns=list(TABLES[table].columns)), table)


def _ids(raw: RawEvent) -> dict[str, int]:
    return {"season": raw.season, "event_id": raw.event.event_id}


def parse_calendar(
    season: int, detail: SeasonDetail, repairer: TextRepairer | None = None
) -> pd.DataFrame:
    """The ``events`` table: one row per round, in round order."""
    repair = repairer or TextRepairer()
    rows = []
    for season_round in sorted(detail.season_rounds, key=lambda item: item.order):
        event = season_round.event
        country = event.country
        rows.append(
            {
                "season": season,
                "event_id": season_round.event_id,
                "round": season_round.order,
                "name": repair(event.name),
                "slug": event.slug,
                "location": repair(event.location),
                "country": repair(country.name) if country else None,
                "country_iso3": country.iso3 if country else None,
                "start_date": event.start_date,
                "finish_date": event.finish_date,
                "surface_raw": event.surfaces or None,
                "surface": normalise_surface(event.surfaces, season_round.event_id),
                "has_data": None,
            }
        )
    return _frame(rows, "events")


def parse_entries(raw: RawEvent, repairer: TextRepairer | None = None) -> pd.DataFrame:
    repair = repairer or TextRepairer()
    rows = []
    for entry in raw.entries:
        class_names = [item.name for item in entry.event_classes if item.name]
        group_name = entry.group.name if entry.group else None
        driver, codriver = entry.driver, entry.codriver
        rows.append(
            {
                **_ids(raw),
                "entry_id": entry.entry_id,
                "car_number": entry.identifier,
                "driver_id": entry.driver_id,
                "driver_first_name": repair(driver.first_name),
                "driver_last_name": repair(driver.last_name),
                "driver_code": driver.code,
                "driver_country_iso3": driver.country.iso3 if driver.country else None,
                "codriver_id": entry.codriver_id,
                "codriver_first_name": repair(codriver.first_name) if codriver else None,
                "codriver_last_name": repair(codriver.last_name) if codriver else None,
                "manufacturer_id": entry.manufacturer_id,
                "manufacturer": repair(entry.manufacturer.name) if entry.manufacturer else None,
                "entrant_id": entry.entrant_id,
                "entrant": repair(entry.entrant.name) if entry.entrant else None,
                "vehicle_model": repair(entry.vehicle_model),
                "group_name": group_name,
                "class_name": ", ".join(class_names) or None,
                "is_rc1": is_rc1(group_name, class_names),
                "priority": entry.priority,
                "eligibility": entry.eligibility,
                "entry_list_order": entry.entry_list_order,
                "final_status": entry.status,
            }
        )
    return _frame(rows, "entries")


def _result_row(result: RallyResult) -> dict[str, Any]:
    return {
        "entry_id": result.entry_id,
        "position": result.position,
        "stage_time_ms": result.stage_time_ms,
        "penalty_ms": result.penalty_time_ms,
        "total_ms": result.total_time_ms,
        "diff_first_ms": result.diff_first_ms,
        "diff_prev_ms": result.diff_prev_ms,
    }


def parse_results(raw: RawEvent) -> pd.DataFrame:
    """The classified final result (finishers and rejoined cars only)."""
    return _frame([{**_ids(raw), **_result_row(result)} for result in raw.results], "results")


def parse_stages(raw: RawEvent, repairer: TextRepairer | None = None) -> pd.DataFrame:
    """One row per itinerary stage, with its leg and section."""
    repair = repairer or TextRepairer()
    rows = []
    for leg in raw.itinerary.itinerary_legs:
        for section in leg.itinerary_sections:
            for stage in section.stages:
                due = [
                    control.first_car_due_date_time
                    for control in section.controls
                    if control.type == "StageStart" and control.stage_id == stage.stage_id
                ]
                rows.append(
                    {
                        **_ids(raw),
                        "stage_id": stage.stage_id,
                        "number": stage.number,
                        "code": stage.code,
                        "name": repair(stage.name),
                        "distance_km": stage.distance,
                        "stage_type": stage.stage_type,
                        "status": stage.status,
                        "leg_id": leg.itinerary_leg_id,
                        "leg_order": leg.order,
                        "leg_date": leg.leg_date,
                        "start_list_id": leg.start_list_id,
                        "section_order": section.order,
                        "first_car_due_utc": due[0] if due else None,
                    }
                )
    return _frame(rows, "stages")


def parse_split_points(raw: RawEvent) -> pd.DataFrame:
    rows = [
        {
            **_ids(raw),
            "stage_id": event_stage.stage_id,
            "split_point_id": point.split_point_id,
            "number": point.number,
            "distance_km": point.distance,
        }
        for event_stage in raw.event_stages
        for point in event_stage.split_points
    ]
    return _frame(rows, "split_points")


def parse_stage_times(raw: RawEvent) -> pd.DataFrame:
    rows = [
        {
            **_ids(raw),
            "stage_id": stage_id,
            "entry_id": item.entry_id,
            "elapsed_ms": item.elapsed_duration_ms,
            "status": item.status,
            "source": item.source,
            "position": item.position,
            "diff_first_ms": item.diff_first_ms,
            "diff_prev_ms": item.diff_prev_ms,
        }
        for stage_id, items in raw.stage_times.items()
        for item in items
    ]
    return _frame(rows, "stage_times")


def parse_stage_results(raw: RawEvent) -> pd.DataFrame:
    """The overall classification after each fetched stage."""
    rows = [
        {**_ids(raw), "stage_id": stage_id, **_result_row(result)}
        for stage_id, results in raw.stage_results.items()
        for result in results
    ]
    return _frame(rows, "stage_results")


def parse_splits(raw: RawEvent) -> pd.DataFrame:
    rows = [
        {
            **_ids(raw),
            "stage_id": stage_id,
            "split_point_id": item.split_point_id,
            "entry_id": item.entry_id,
            "elapsed_ms": item.elapsed_duration_ms,
            "start_utc": item.start_date_time,
        }
        for stage_id, items in raw.split_times.items()
        for item in items
    ]
    return _frame(rows, "splits")


def parse_start_lists(raw: RawEvent) -> pd.DataFrame:
    leg_orders = {leg.itinerary_leg_id: leg.order for leg in raw.itinerary.itinerary_legs}
    rows = []
    for leg_id, start_list in raw.start_lists.items():
        if leg_id not in leg_orders:
            raise ValueError(
                f"Start list {start_list.start_list_id} belongs to unknown leg {leg_id}"
            )
        for item in start_list.start_list_items:
            rows.append(
                {
                    **_ids(raw),
                    "leg_id": leg_id,
                    "leg_order": leg_orders[leg_id],
                    "start_list_id": start_list.start_list_id,
                    "published_status": start_list.published_status,
                    "entry_id": item.entry_id,
                    "start_order": item.order,
                    "start_utc": item.start_date_time,
                }
            )
    return _frame(rows, "start_lists")


def parse_shakedown(raw: RawEvent) -> pd.DataFrame:
    """All shakedown runs; choosing the best run of a car is up to the features."""
    rows = [
        {
            **_ids(raw),
            "shakedown_time_id": item.shakedown_time_id,
            "entry_id": item.entry_id,
            "shakedown_number": item.shakedown_number,
            "run_number": item.run_number,
            "run_ms": item.run_duration_ms,
        }
        for item in raw.shakedown
    ]
    return _frame(rows, "shakedown")


def parse_event(raw: RawEvent) -> tuple[dict[str, pd.DataFrame], int]:
    """All per-event tables (keys in ``EVENT_TABLES`` order) and the number of repaired texts."""
    repairer = TextRepairer()
    tables = {
        "entries": parse_entries(raw, repairer),
        "results": parse_results(raw),
        "stages": parse_stages(raw, repairer),
        "split_points": parse_split_points(raw),
        "stage_times": parse_stage_times(raw),
        "stage_results": parse_stage_results(raw),
        "splits": parse_splits(raw),
        "start_lists": parse_start_lists(raw),
        "shakedown": parse_shakedown(raw),
    }
    return {table: tables[table] for table in EVENT_TABLES}, repairer.changed
