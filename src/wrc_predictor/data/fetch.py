"""Orchestration of fetching: from the WRC API (through the client) to the parquet tables.

``fetch_event`` serves historical and live events alike: it fetches and parses one event and
checks it. Only finished events are written to the tables (``fetch_seasons`` for the backfill and
the season updates, ``fetch_single_event`` for one event); the calendar of a season is written
last and its ``has_data`` column records which events have been stored, so an interrupted run
resumes where it stopped.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from wrc_predictor.data.calendar import final_from, is_final, season_fresh_after
from wrc_predictor.data.client import WrcApiError, WrcClient
from wrc_predictor.data.models import (
    Entry,
    EventDetail,
    EventStage,
    Itinerary,
    RallyResult,
    Season,
    SeasonDetail,
    ShakedownTime,
    SplitTime,
    StageTime,
    StartList,
    validate,
)
from wrc_predictor.data.parse import RawEvent, parse_calendar, parse_event, repair_text
from wrc_predictor.data.schema import EVENT_TABLES, empty, unknown_values
from wrc_predictor.data.store import read_calendar, write_calendar, write_event_tables

log = logging.getLogger(__name__)

WRC_SEASON_NAME = "World Rally Championship"


class DataQualityError(ValueError):
    """The data of an event breaks a hard rule."""


@dataclass(frozen=True)
class EventData:
    """One fetched and parsed event; ``empty`` means it is listed without data."""

    season: int
    event_id: int
    name: str
    final: bool
    empty: bool
    tables: Mapping[str, pd.DataFrame]  # always all of EVENT_TABLES
    warnings: tuple[str, ...]


def resolve_season_ids(client: WrcClient) -> dict[int, int]:
    """The season id per year of the World Rally Championship (always fetched fresh)."""
    seasons = validate(list[Season], client.get("seasons.json"), what="seasons.json")
    ids: dict[int, int] = {}
    for season in seasons:
        if season.name != WRC_SEASON_NAME:
            continue
        if season.year in ids:
            raise DataQualityError(f"The WRC season {season.year} is listed more than once")
        ids[season.year] = season.season_id
    return ids


def check_event(
    tables: Mapping[str, pd.DataFrame], *, final: bool, label: str, repaired: int = 0
) -> list[str]:
    """Hard rules (raise ``DataQualityError``) and warnings (returned) for a parsed event.

    A final event with entries must have results and at least one RC1 entry. Everything else
    that is missing or unexpected is a warning, because it is a fact about the event.
    """
    entries, results, stages = tables["entries"], tables["results"], tables["stages"]
    if final and not entries.empty:
        if results.empty:
            raise DataQualityError(f"{label}: final event without results")
        if not entries["is_rc1"].any():
            raise DataQualityError(f"{label}: no RC1 entries")

    warnings = []
    start_list_legs = set(tables["start_lists"]["leg_id"])
    without_start_list = stages[~stages["leg_id"].isin(start_list_legs)]
    if not without_start_list.empty:
        legs = sorted(set(without_start_list["leg_order"]))
        warnings.append(
            f"no start list for leg(s) {', '.join(map(str, legs))} "
            f"({len(without_start_list)} stages)"
        )
    if tables["shakedown"].empty:
        warnings.append("no shakedown times")
    if repaired:
        warnings.append(f"{repaired} double-encoded text(s) repaired")
    for table in EVENT_TABLES:
        for column, values in unknown_values(tables[table], table).items():
            warnings.append(f"unknown {table}.{column} value(s): {', '.join(sorted(values))}")
    completed = set(stages.loc[stages["status"] == "Completed", "stage_id"])
    no_times = sorted(completed - set(tables["stage_times"]["stage_id"]))
    if no_times:
        warnings.append(f"completed stage(s) without stage times: {', '.join(map(str, no_times))}")
    return warnings


def _empty_event(season: int, event: EventDetail, final: bool) -> EventData:
    return EventData(
        season=season,
        event_id=event.event_id,
        name=repair_text(event.name) or "",
        final=final,
        empty=True,
        tables={table: empty(table) for table in EVENT_TABLES},
        warnings=(),
    )


def _stage_ids_to_fetch(itinerary: Itinerary, now: datetime) -> list[int]:
    """Stages in itinerary order, without those that start after ``now`` (nothing to fetch yet)."""
    stage_ids: dict[int, None] = {}
    for leg in itinerary.itinerary_legs:
        for section in leg.itinerary_sections:
            due: dict[int, datetime | None] = {}
            for control in section.controls:
                if control.type == "StageStart" and control.stage_id is not None:
                    due.setdefault(control.stage_id, control.first_car_due_date_time)
            for stage in section.stages:
                start = due.get(stage.stage_id)
                if start is None or start <= now:
                    stage_ids[stage.stage_id] = None
                else:
                    log.debug("Stage %d starts at %s, not fetched yet", stage.stage_id, start)
    return list(stage_ids)


def fetch_event(
    client: WrcClient,
    event_id: int,
    *,
    now: datetime,
    season: int | None = None,
    fresh_after: datetime | None = None,
) -> EventData:
    """Fetch, parse and check one event; every request uses ``fresh_after`` for the cache.

    Without ``season`` the year of the event's start date is used. An event that is listed
    without entries or without itinerary legs gives an empty ``EventData`` after three requests.
    """

    def get(path: str, params: Mapping[str, int | str] | None = None) -> bytes:
        return client.get(path, params, fresh_after=fresh_after)

    event = validate(EventDetail, get(f"events/{event_id}.json"), what=f"events/{event_id}.json")
    main = [rally for rally in event.rallies if rally.is_main]
    if len(main) != 1:
        raise DataQualityError(f"Event {event_id} has {len(main)} main rallies, expected 1")
    rally = main[0]
    if season is None:
        if event.start_date is None:
            raise DataQualityError(f"Event {event_id} has no start date to derive the season from")
        season = event.start_date.year
    if rally.itinerary_id is None:
        raise DataQualityError(f"Event {event_id}: the main rally has no itinerary")
    final = is_final(event.finish_date, now)
    label = f"{season} {event.name} (event {event_id})"

    base = f"events/{event_id}"
    entries_path = f"{base}/rallies/{rally.rally_id}/entries.json"
    entries = validate(list[Entry], get(entries_path), what=entries_path)
    itinerary_path = f"{base}/itineraries/{rally.itinerary_id}.json"
    itinerary = validate(Itinerary, get(itinerary_path), what=itinerary_path)
    if not entries or not itinerary.itinerary_legs:
        return _empty_event(season, event, final)

    results_path = f"{base}/rallies/{rally.rally_id}/results.json"
    results = validate(list[RallyResult], get(results_path), what=results_path)
    event_stages = validate(
        list[EventStage], get(f"{base}/stages.json"), what=f"{base}/stages.json"
    )

    start_lists: dict[int, StartList] = {}
    for leg in itinerary.itinerary_legs:
        if leg.start_list_id is None:
            continue
        path = f"{base}/startLists/{leg.start_list_id}.json"
        body = get(path)
        if isinstance(json.loads(body), dict):
            start_lists[leg.itinerary_leg_id] = validate(StartList, body, what=path)
        else:
            log.debug("%s: start list %d has no usable body", label, leg.start_list_id)

    shakedown: list[ShakedownTime] = []
    for number in range(1, max(1, event.shakedown_count or 1) + 1):
        path = f"{base}/shakedowntimes.json"
        body = get(path, {"shakedownNumber": number})
        shakedown.extend(validate(list[ShakedownTime], body, what=path))

    stage_times: dict[int, list[StageTime]] = {}
    stage_results: dict[int, list[RallyResult]] = {}
    split_times: dict[int, list[SplitTime]] = {}
    split_warnings: list[str] = []
    params = {"rallyId": rally.rally_id}
    for stage_id in _stage_ids_to_fetch(itinerary, now):
        stage_base = f"{base}/stages/{stage_id}"
        times_path = f"{stage_base}/stagetimes.json"
        stage_times[stage_id] = validate(list[StageTime], get(times_path, params), what=times_path)
        result_path = f"{stage_base}/results.json"
        stage_results[stage_id] = validate(
            list[RallyResult], get(result_path, params), what=result_path
        )
        # Split times are the one endpoint that may fail without failing the event: they are not
        # needed for the result or the stage times, and one upstream fault (2018 Rally de
        # Portugal SS1 answers HTTP 500 forever) must not block storing an event. A failed
        # response is not cached, so a --force rebuild requests it again.
        split_path = f"{stage_base}/splittimes.json"
        try:
            split_times[stage_id] = validate(
                list[SplitTime], get(split_path, params), what=split_path
            )
        except WrcApiError as error:
            # The caller logs or prints the event's warnings; this is only the detail.
            log.debug("%s: split times of stage %d unavailable: %s", label, stage_id, error)
            split_times[stage_id] = []
            split_warnings.append(
                f"split times of stage {stage_id} unavailable, stored without them ({error})"
            )

    raw = RawEvent(
        season=season,
        event=event,
        rally_id=rally.rally_id,
        entries=entries,
        results=results,
        itinerary=itinerary,
        event_stages=event_stages,
        start_lists=start_lists,
        shakedown=shakedown,
        stage_times=stage_times,
        stage_results=stage_results,
        split_times=split_times,
    )
    tables, repaired = parse_event(raw)
    warnings = check_event(tables, final=final, label=label, repaired=repaired) + split_warnings
    return EventData(
        season=season,
        event_id=event_id,
        name=repair_text(event.name) or "",
        final=final,
        empty=False,
        tables=tables,
        warnings=tuple(warnings),
    )


def _season_calendar(
    client: WrcClient, tables_dir: Path, season: int, season_id: int, now: datetime
) -> pd.DataFrame:
    """The calendar of a season from the API, keeping ``has_data`` of the stored calendar."""
    params = {"seasonId": season_id}
    body = client.get("season-detail.json", params, fresh_after=season_fresh_after(season, now))
    calendar = parse_calendar(season, validate(SeasonDetail, body, what="season-detail.json"))
    stored = read_calendar(tables_dir, season)
    known = {} if stored is None else dict(zip(stored["event_id"], stored["has_data"], strict=True))
    calendar["has_data"] = pd.array(
        [known.get(event_id, pd.NA) for event_id in calendar["event_id"]], dtype="boolean"
    )
    return calendar


def _date_of(value: object) -> date | None:
    return None if pd.isna(value) else pd.Timestamp(value).date()


def _season_is_complete(stored: pd.DataFrame, now: datetime) -> bool:
    """Whether every final event of a stored calendar has been fetched (with or without data)."""
    final = [is_final(_date_of(value), now) for value in stored["finish_date"]]
    return bool(stored.loc[final, "has_data"].notna().all())


def fetch_seasons(
    client: WrcClient,
    tables_dir: Path,
    start: int,
    end: int,
    *,
    now: datetime,
    force: bool = False,
) -> list[str]:
    """Fetch the final events of the seasons ``start``..``end`` and return the failures.

    A past season whose stored calendar has ``has_data`` for every final event is skipped
    without any request. Events that failed stay open and are retried by the next run; the
    calendar of a season is written last, also when some events failed.
    """
    failures: list[str] = []
    season_ids: dict[int, int] | None = None
    for season in range(start, end + 1):
        stored = read_calendar(tables_dir, season)
        if (
            not force
            and season < now.year
            and stored is not None
            and _season_is_complete(stored, now)
        ):
            log.info("%d: complete, skipped", season)
            continue
        if season_ids is None:
            season_ids = resolve_season_ids(client)
        if season not in season_ids:
            if season > now.year:
                log.warning("%d: not listed by the API yet, skipped", season)
            else:
                failures.append(f"{season}: season not listed by the API")
            continue
        try:
            calendar = _season_calendar(client, tables_dir, season, season_ids[season], now)
        except Exception as error:
            log.exception("%d: fetching the calendar failed", season)
            failures.append(f"{season}: calendar: {error}")
            continue
        failures.extend(_fetch_season_events(client, tables_dir, season, calendar, now, force))
    return failures


def _fetch_season_events(
    client: WrcClient,
    tables_dir: Path,
    season: int,
    calendar: pd.DataFrame,
    now: datetime,
    force: bool,
) -> list[str]:
    failures: list[str] = []
    has_data = calendar["has_data"].tolist()
    for index, row in enumerate(calendar.itertuples(index=False)):
        event_id, name = int(row.event_id), str(row.name)
        label = f"{season} {name} (event {event_id})"
        finish_date = _date_of(row.finish_date)
        if not is_final(finish_date, now):
            log.debug("%s: not final yet, skipped", label)
            continue
        if not pd.isna(has_data[index]) and not force:
            log.debug("%s: already fetched, skipped", label)
            continue
        requests_before = client.requests_made
        try:
            data = fetch_event(
                client, event_id, now=now, season=season, fresh_after=final_from(finish_date)
            )
            if not data.final:
                raise DataQualityError("final in the calendar but not according to the event")
            if not data.empty:
                write_event_tables(tables_dir, season, event_id, data.tables)
        except Exception as error:
            log.exception("%s: failed", label)
            failures.append(f"{label}: {error}")
            continue
        has_data[index] = not data.empty
        log.info(
            "%s: %s, %d request(s)",
            label,
            "no data listed" if data.empty else "stored",
            client.requests_made - requests_before,
        )
        for warning in data.warnings:
            log.warning("%s: %s", label, warning)
        if not data.empty and pd.isna(row.surface):
            log.warning(
                "%s: no surface category, add it to SURFACE_OVERRIDES in data/calendar.py", label
            )
    calendar = calendar.assign(has_data=pd.array(has_data, dtype="boolean"))
    write_calendar(tables_dir, season, calendar)
    return failures


def fetch_single_event(
    client: WrcClient, tables_dir: Path, event_id: int, *, now: datetime
) -> EventData:
    """Fetch one event fresh from the API (also to refetch it after a late amendment).

    A final event is stored and marked in the calendar of its season; an event that is still
    running is only fetched, nothing is written.
    """
    data = fetch_event(client, event_id, now=now, fresh_after=None)
    if not data.final:
        return data
    warnings = list(data.warnings)
    if not data.empty:
        write_event_tables(tables_dir, data.season, event_id, data.tables)
    season_id = resolve_season_ids(client).get(data.season)
    if season_id is None:
        warnings.append(f"season {data.season} is not listed, calendar not updated")
    else:
        calendar = _season_calendar(client, tables_dir, data.season, season_id, now)
        rows = calendar["event_id"] == event_id
        if rows.any():
            calendar.loc[rows, "has_data"] = not data.empty
            write_calendar(tables_dir, data.season, calendar)
        else:
            warnings.append(f"event is not in the {data.season} calendar, calendar not updated")
    return replace(data, warnings=tuple(warnings))


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def summarize(data: EventData) -> str:
    """A few readable lines about a fetched event."""
    status = "final" if data.final else "not final"
    lines = [f"{data.name} ({data.season}, event {data.event_id}): {status}"]
    if data.empty:
        lines.append("Listed without data (no entries or itinerary yet)")
    else:
        tables = data.tables
        entries, stages = tables["entries"], tables["stages"]
        lines.append(f"Entries: {len(entries)}, of which {int(entries['is_rc1'].sum())} RC1")
        by_status = ", ".join(
            f"{count} {name}" for name, count in stages["status"].value_counts().items()
        )
        with_times = tables["stage_times"]["stage_id"].nunique()
        lines.append(f"Stages: {len(stages)} ({by_status}), {with_times} with stage times")
        start_lists = tables["start_lists"]
        legs = []
        for leg_order in sorted(set(stages["leg_order"])):
            rows = start_lists[start_lists["leg_order"] == leg_order]
            if rows.empty:
                legs.append(f"leg {leg_order}: missing")
            else:
                cars = _plural(len(rows), "car")
                legs.append(f"leg {leg_order}: {rows['published_status'].iloc[0]}, {cars}")
        lines.append(f"Start lists: {'; '.join(legs)}")
        shakedown = tables["shakedown"]
        lines.append(
            f"Shakedown: {_plural(len(shakedown), 'run')} by "
            f"{_plural(shakedown['entry_id'].nunique(), 'car')}"
        )
        lines.append(f"Results: {len(tables['results'])} rows")
    lines.extend(f"Warning: {warning}" for warning in data.warnings)
    return "\n".join(lines)
