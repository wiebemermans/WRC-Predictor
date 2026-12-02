"""Tests of the fetch orchestration against the recorded 2022 Rally Japan fixture (offline)."""

import copy
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from conftest import FakeClock, FixtureTransport

from wrc_predictor.data import store
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcApiError, WrcClient
from wrc_predictor.data.fetch import (
    DataQualityError,
    EventData,
    check_event,
    fetch_event,
    fetch_seasons,
    fetch_single_event,
    resolve_season_ids,
    summarize,
)
from wrc_predictor.data.models import ApiShapeError, SeasonDetail, validate
from wrc_predictor.data.parse import parse_calendar
from wrc_predictor.data.schema import EVENT_TABLES, empty

API = Path(__file__).parent / "fixtures" / "api"
EVENT = "events/212.json"
ENTRIES = "events/212/rallies/238/entries.json"
ITINERARY = "events/212/itineraries/525.json"
SEASON_DETAIL = "season-detail__seasonId-11.json"
START_LIST_LEG_4 = "events/212/startLists/994.json"
SHAKEDOWN_1 = "events/212/shakedowntimes__shakedownNumber-1.json"
STAGE_TIMES_4070 = "events/212/stages/4070/stagetimes__rallyId-238.json"
SPLITS_4070 = "events/212/stages/4070/splittimes__rallyId-238.json"

FINAL = datetime(2026, 12, 2, 12, tzinfo=UTC)  # long after 2022 Rally Japan
LIVE = datetime(2022, 11, 12, 12, tzinfo=UTC)  # day three of the rally
JUST_FINAL = datetime(2022, 11, 17, 12, tzinfo=UTC)  # final, but still in season 2022

EXPECTED_ROWS = {
    "entries": 14,
    "results": 10,
    "stages": 5,
    "split_points": 12,
    "stage_times": 54,
    "stage_results": 52,
    "splits": 130,
    "start_lists": 44,
    "shakedown": 39,
}
STAGE_IDS = (4057, 4059, 4067, 4070, 4074)


def load(relative: str) -> object:
    return json.loads((API / relative).read_text(encoding="utf-8"))


def reply(body: object) -> httpx.Response:
    return httpx.Response(200, json=body)


def mutated(relative: str, change) -> httpx.Response:
    """The fixture response of ``relative`` after ``change`` has edited its JSON in place."""
    body = copy.deepcopy(load(relative))
    change(body)
    return reply(body)


def make_client(
    raw: Path, clock: FakeClock, overrides: dict | None = None
) -> tuple[WrcClient, FixtureTransport]:
    transport = FixtureTransport(API, overrides)
    client = WrcClient(
        RawCache(raw),
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        now=clock.now,
    )
    return client, transport


@pytest.fixture
def setup(tmp_path: Path, clock: FakeClock):
    """A client factory sharing one raw cache folder, and the tables folder."""

    def build(overrides: dict | None = None, clock_: FakeClock | None = None):
        return make_client(tmp_path / "raw", clock_ or clock, overrides)

    return build, tmp_path / "tables"


def stage_requests(stage_id: int) -> list[str]:
    base = f"events/212/stages/{stage_id}"
    return [f"{base}/{name}__rallyId-238.json" for name in ("stagetimes", "results", "splittimes")]


@pytest.fixture(scope="module")
def final_event(tmp_path_factory) -> EventData:
    clock = FakeClock(FINAL)
    client, _ = make_client(tmp_path_factory.mktemp("raw"), clock)
    return fetch_event(client, 212, now=FINAL)


# ------------------------------------------------------------------ resolve_season_ids


def test_resolve_season_ids_filters_wrc(setup):
    build, _ = setup
    client, transport = build()
    ids = resolve_season_ids(client)
    wrc_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027]
    assert sorted(ids) == wrc_years
    assert ids[2022] == 11
    assert transport.requests == ["seasons.json"]


def test_resolve_season_ids_rejects_duplicate_year(setup):
    build, _ = setup

    def duplicate(seasons):
        seasons.append({"seasonId": 99, "name": "World Rally Championship", "year": 2022})

    client, _ = build({"seasons.json": mutated("seasons.json", duplicate)})
    with pytest.raises(DataQualityError, match="2022"):
        resolve_season_ids(client)


def test_resolve_season_ids_always_asks_the_api(setup):
    build, _ = setup
    client, transport = build()
    resolve_season_ids(client)
    resolve_season_ids(client)
    assert transport.requests == ["seasons.json", "seasons.json"]


# ------------------------------------------------------------------ fetch_event


def test_fetch_event_requests_in_order(setup):
    build, _ = setup
    client, transport = build()
    fetch_event(client, 212, now=FINAL)
    expected = [
        EVENT,
        ENTRIES,
        ITINERARY,
        "events/212/rallies/238/results.json",
        "events/212/stages.json",
        *(f"events/212/startLists/{start_list}.json" for start_list in (984, 986, 987, 994)),
        SHAKEDOWN_1,
        *(path for stage_id in STAGE_IDS for path in stage_requests(stage_id)),
    ]
    assert transport.requests == expected
    assert client.requests_made == len(expected)


def test_fetch_event_parses_fixture(setup):
    build, _ = setup
    client, _ = build()
    data = fetch_event(client, 212, now=FINAL)
    assert (data.season, data.event_id, data.name) == (2022, 212, "Rally Japan")
    assert data.final
    assert not data.empty
    assert list(data.tables) == list(EVENT_TABLES)
    assert {table: len(df) for table, df in data.tables.items()} == EXPECTED_ROWS
    assert int(data.tables["entries"]["is_rc1"].sum()) == 11
    assert data.warnings == ()


def test_fetch_event_uses_the_given_season(setup):
    build, _ = setup
    client, _ = build()
    data = fetch_event(client, 212, now=FINAL, season=2023)
    assert data.season == 2023
    assert set(data.tables["entries"]["season"]) == {2023}


def test_fetch_event_reuses_cache_when_fresh(setup):
    build, _ = setup
    client, transport = build()
    fresh_after = datetime(2022, 11, 15, tzinfo=UTC)
    fetch_event(client, 212, now=FINAL, fresh_after=fresh_after)
    made = len(transport.requests)
    again = fetch_event(client, 212, now=FINAL, fresh_after=fresh_after)
    assert len(transport.requests) == made
    assert client.cache_hits == made
    assert {table: len(df) for table, df in again.tables.items()} == EXPECTED_ROWS


def test_fetch_event_without_fresh_after_always_asks_the_api(setup):
    build, _ = setup
    client, transport = build()
    fetch_event(client, 212, now=FINAL)
    made = len(transport.requests)
    fetch_event(client, 212, now=FINAL)
    assert len(transport.requests) == 2 * made


def test_live_to_final_transition_refetches_once(tmp_path: Path):
    clock = FakeClock(LIVE)
    client, transport = make_client(tmp_path / "raw", clock)
    tables_dir = tmp_path / "tables"

    during = fetch_event(client, 212, now=LIVE, fresh_after=None)
    assert not during.final
    live_requests = len(transport.requests)

    clock.advance((JUST_FINAL - clock.now()).total_seconds())
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=JUST_FINAL) == []
    transition = transport.requests[live_requests:]
    event_requests = [path for path in transition if path.startswith("events/")]
    assert len(event_requests) == 25  # every response of the event, the late stages included
    assert set(Counter(event_requests).values()) == {1}  # each exactly once

    made = len(transport.requests)
    fresh_after = datetime(2022, 11, 15, tzinfo=UTC)
    fetch_event(client, 212, now=JUST_FINAL, season=2022, fresh_after=fresh_after)
    assert len(transport.requests) == made


def test_live_skips_stages_not_yet_due(setup):
    build, _ = setup
    client, transport = build()
    data = fetch_event(client, 212, now=LIVE)
    assert not data.final
    requested = set(transport.requests)
    for stage_id in (4057, 4059, 4067):
        assert set(stage_requests(stage_id)) <= requested
    for stage_id in (4070, 4074):
        assert not requested & set(stage_requests(stage_id))
    assert set(data.tables["stage_times"]["stage_id"]) == {4057, 4059, 4067}
    assert len(data.tables["stages"]) == 5


@pytest.mark.parametrize("empty_part", ["entries", "legs"])
def test_listed_but_empty_event_stops_after_itinerary(setup, empty_part):
    build, _ = setup
    if empty_part == "entries":
        overrides = {ENTRIES: reply([])}
    else:
        overrides = {ITINERARY: mutated(ITINERARY, lambda body: body.update(itineraryLegs=[]))}
    client, transport = build(overrides)
    data = fetch_event(client, 212, now=FINAL)
    assert transport.requests == [EVENT, ENTRIES, ITINERARY]
    assert data.empty
    assert data.final
    assert data.warnings == ()
    assert list(data.tables) == list(EVENT_TABLES)
    assert all(df.empty for df in data.tables.values())
    assert data.tables["entries"].dtypes.equals(empty("entries").dtypes)


@pytest.mark.parametrize("main_flags", [[], [True, True]], ids=["no main", "two main"])
def test_requires_exactly_one_main_rally(setup, main_flags):
    build, _ = setup

    def change(event):
        rally = event["rallies"][0]
        event["rallies"] = [dict(rally, isMain=flag) for flag in main_flags] or [
            dict(rally, isMain=False)
        ]

    client, transport = build({EVENT: mutated(EVENT, change)})
    with pytest.raises(DataQualityError, match="main rallies"):
        fetch_event(client, 212, now=FINAL)
    assert transport.requests == [EVENT]


def test_rally_without_itinerary_is_an_error(setup):
    build, _ = setup

    def change(event):
        event["rallies"][0]["itineraryId"] = None

    client, _ = build({EVENT: mutated(EVENT, change)})
    with pytest.raises(DataQualityError, match="no itinerary"):
        fetch_event(client, 212, now=FINAL)


def test_missing_season_without_start_date_fails(setup):
    build, _ = setup
    client, _ = build({EVENT: mutated(EVENT, lambda event: event.pop("startDate"))})
    with pytest.raises(DataQualityError, match="start date"):
        fetch_event(client, 212, now=FINAL)
    # An explicit season does not need the start date.
    client, _ = build({EVENT: mutated(EVENT, lambda event: event.pop("startDate"))})
    assert fetch_event(client, 212, now=FINAL, season=2022).season == 2022


def test_unexpected_response_shape_is_an_api_shape_error(setup):
    build, _ = setup
    client, _ = build({"events/212/stages.json": reply({"not": "a list"})})
    with pytest.raises(ApiShapeError, match="stages.json"):
        fetch_event(client, 212, now=FINAL)


@pytest.mark.parametrize(
    ("shakedown_count", "numbers"), [(3, [1, 2, 3]), (None, [1]), (0, [1])], ids=str
)
def test_shakedown_numbers_follow_count(setup, shakedown_count, numbers):
    build, _ = setup
    overrides = {
        f"events/212/shakedowntimes__shakedownNumber-{number}.json": reply([]) for number in (2, 3)
    }
    overrides[EVENT] = mutated(EVENT, lambda event: event.update(shakedownCount=shakedown_count))
    client, transport = build(overrides)
    data = fetch_event(client, 212, now=FINAL)
    requested = [path for path in transport.requests if "shakedowntimes" in path]
    assert requested == [f"events/212/shakedowntimes__shakedownNumber-{n}.json" for n in numbers]
    assert len(data.tables["shakedown"]) == 39


@pytest.mark.parametrize("body", [b'""', b"[]", b"null"])
def test_start_list_with_non_object_body_counts_as_missing(setup, body):
    build, _ = setup
    client, transport = build({START_LIST_LEG_4: httpx.Response(200, content=body)})
    data = fetch_event(client, 212, now=FINAL)
    assert START_LIST_LEG_4 in transport.requests
    start_lists = data.tables["start_lists"]
    assert set(start_lists["leg_order"]) == {1, 2, 3}
    assert any("no start list for leg(s) 4 (2 stages)" in warning for warning in data.warnings)


def test_leg_without_start_list_warns(setup):
    build, _ = setup

    def change(itinerary):
        itinerary["itineraryLegs"][0]["startListId"] = None

    client, transport = build({ITINERARY: mutated(ITINERARY, change)})
    data = fetch_event(client, 212, now=FINAL)
    assert "events/212/startLists/984.json" not in transport.requests
    assert data.tables["stages"]["start_list_id"].isna().sum() == 1
    assert [warning for warning in data.warnings if "leg(s) 1 (1 stages)" in warning]


def test_missing_shakedown_warns(setup):
    build, _ = setup
    client, _ = build({SHAKEDOWN_1: reply([])})
    data = fetch_event(client, 212, now=FINAL)
    assert data.tables["shakedown"].empty
    assert data.warnings == ("no shakedown times",)


def test_completed_stage_without_stage_times_warns(setup):
    build, _ = setup
    client, _ = build({"events/212/stages/4074/stagetimes__rallyId-238.json": reply([])})
    data = fetch_event(client, 212, now=FINAL)
    assert data.warnings == ("completed stage(s) without stage times: 4074",)


def test_unknown_values_and_repaired_texts_warn(setup):
    build, _ = setup

    def unseen_status(itinerary):
        stage = itinerary["itineraryLegs"][0]["itinerarySections"][0]["stages"][0]
        stage["status"] = "Postponed"

    def double_encoded(entries):
        entries[0]["driver"]["firstName"] = "SÃ©bastien"

    client, _ = build(
        {
            ITINERARY: mutated(ITINERARY, unseen_status),
            ENTRIES: mutated(ENTRIES, double_encoded),
        }
    )
    data = fetch_event(client, 212, now=FINAL)
    assert "unknown stages.status value(s): Postponed" in data.warnings
    assert "1 double-encoded text(s) repaired" in data.warnings
    assert "Sébastien" in set(data.tables["entries"]["driver_first_name"])


def server_errors() -> list[httpx.Response]:
    return [httpx.Response(500, content=b"boom") for _ in range(5)]


def test_split_times_server_error_stores_event_without_those_splits(setup):
    build, _ = setup
    client, _ = build({SPLITS_4070: server_errors()})
    data = fetch_event(client, 212, now=FINAL)
    splits = data.tables["splits"]
    assert 4070 not in set(splits["stage_id"])
    assert set(splits["stage_id"]) == set(STAGE_IDS) - {4070}
    assert len(data.tables["stage_times"]) == EXPECTED_ROWS["stage_times"]
    assert len(data.warnings) == 1
    assert data.warnings[0].startswith("split times of stage 4070 unavailable, stored without them")


def test_server_error_on_other_stage_endpoint_still_fails(setup):
    build, _ = setup
    client, _ = build({STAGE_TIMES_4070: server_errors()})
    with pytest.raises(WrcApiError):
        fetch_event(client, 212, now=FINAL)


def test_season_stores_event_with_unavailable_split_times(setup, caplog):
    build, tables_dir = setup
    client, _ = build({SPLITS_4070: server_errors()})
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.data.fetch"):
        assert fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL) == []
    assert calendar_of(tables_dir)["has_data"].tolist() == [True]
    assert "split times of stage 4070 unavailable" in caplog.text


# ------------------------------------------------------------------ check_event


def test_check_event_hard_errors(final_event):
    tables = dict(final_event.tables)
    with pytest.raises(DataQualityError, match="without results"):
        check_event({**tables, "results": empty("results")}, final=True, label="x")
    no_rc1 = tables["entries"].assign(is_rc1=False)
    with pytest.raises(DataQualityError, match="no RC1 entries"):
        check_event({**tables, "entries": no_rc1}, final=True, label="x")


def test_check_event_is_lenient_before_the_end_and_without_entries(final_event):
    tables = dict(final_event.tables)
    broken = {
        **tables,
        "results": empty("results"),
        "entries": tables["entries"].assign(is_rc1=False),
    }
    assert check_event(broken, final=False, label="x") == []
    nothing = {table: empty(table) for table in EVENT_TABLES}
    assert check_event(nothing, final=True, label="x") == ["no shakedown times"]


def test_check_event_passes_the_fixture(final_event):
    assert check_event(final_event.tables, final=True, label="x") == []


# ------------------------------------------------------------------ fetch_seasons


def calendar_of(tables_dir: Path, season: int = 2022) -> pd.DataFrame:
    calendar = store.read_calendar(tables_dir, season)
    assert calendar is not None
    return calendar


def two_round_season(body: dict) -> None:
    """Round 1 is a made-up event 999 (not served by the fixtures), round 2 is Rally Japan."""
    japan = body["seasonRounds"][0]
    japan["order"] = 2
    made_up = copy.deepcopy(japan)
    made_up.update(eventId=999, order=1)
    made_up["event"].update(eventId=999, name="Made-up Rally")
    body["seasonRounds"].insert(0, made_up)


def test_fetch_seasons_backfills_and_writes_calendar(setup):
    build, tables_dir = setup
    client, _ = build()
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL) == []
    for table, rows in EXPECTED_ROWS.items():
        assert len(store.load_table(tables_dir, table, [2022])) == rows
    calendar = calendar_of(tables_dir)
    assert calendar["event_id"].tolist() == [212]
    assert calendar["has_data"].tolist() == [True]
    assert calendar["surface"].tolist() == ["tarmac"]


def test_skips_complete_past_season_with_zero_requests_without_raw_cache(setup, tmp_path):
    build, tables_dir = setup
    client, _ = build()
    fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)

    later = datetime(2027, 3, 1, tzinfo=UTC)
    fresh_client, transport = make_client(tmp_path / "no-raw-cache", FakeClock(later))
    assert fetch_seasons(fresh_client, tables_dir, 2022, 2022, now=later) == []
    assert transport.requests == []
    assert not (tmp_path / "no-raw-cache").exists()


def test_retries_incomplete_past_season(setup):
    build, tables_dir = setup
    detail = validate(SeasonDetail, (API / SEASON_DETAIL).read_bytes(), what="season detail")
    store.write_calendar(tables_dir, 2022, parse_calendar(2022, detail))
    assert calendar_of(tables_dir)["has_data"].isna().all()
    client, transport = build()
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL) == []
    assert EVENT in transport.requests
    assert calendar_of(tables_dir)["has_data"].tolist() == [True]


def test_current_season_refetches_calendar_but_not_written_events(setup):
    build, tables_dir = setup
    client, transport = build()
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=JUST_FINAL) == []
    made = len(transport.requests)
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=JUST_FINAL) == []
    assert transport.requests[made:] == ["seasons.json", SEASON_DETAIL]
    assert calendar_of(tables_dir)["has_data"].tolist() == [True]


def test_skips_non_final_events(setup, tmp_path):
    build, tables_dir = setup
    client, transport = build()
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=LIVE) == []
    assert transport.requests == ["seasons.json", SEASON_DETAIL]
    assert calendar_of(tables_dir)["has_data"].isna().all()
    assert not (tables_dir / "entries").exists()


def test_listed_but_empty_event_gets_has_data_false(setup, tmp_path):
    build, tables_dir = setup
    client, _ = build({ENTRIES: reply([])})
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL) == []
    assert calendar_of(tables_dir)["has_data"].tolist() == [False]
    assert not (tables_dir / "entries").exists()

    later = datetime(2027, 3, 1, tzinfo=UTC)
    again, transport = make_client(tmp_path / "other-raw", FakeClock(later))
    assert fetch_seasons(again, tables_dir, 2022, 2022, now=later) == []
    assert transport.requests == []


def test_resumes_interrupted_backfill_from_cache(setup):
    build, tables_dir = setup
    broken = {STAGE_TIMES_4070: [httpx.ConnectError("connection lost")] * 5}
    client, _ = build(broken)
    failures = fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    assert len(failures) == 1
    assert "Rally Japan (event 212)" in failures[0]
    assert calendar_of(tables_dir)["has_data"].isna().all()
    assert not (tables_dir / "entries").exists()

    resumed, transport = build()
    assert fetch_seasons(resumed, tables_dir, 2022, 2022, now=FINAL) == []
    missing = [*stage_requests(4070), *stage_requests(4074)]
    assert transport.requests == ["seasons.json", *missing]
    assert calendar_of(tables_dir)["has_data"].tolist() == [True]
    assert len(store.load_table(tables_dir, "stage_times", [2022])) == EXPECTED_ROWS["stage_times"]


def test_collects_failures_and_continues(setup):
    build, tables_dir = setup
    client, _ = build({SEASON_DETAIL: mutated(SEASON_DETAIL, two_round_season)})
    failures = fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    assert len(failures) == 1
    assert failures[0].startswith("2022 Made-up Rally (event 999): ")
    calendar = calendar_of(tables_dir)
    assert calendar["event_id"].tolist() == [999, 212]
    assert calendar["has_data"].isna().tolist() == [True, False]
    assert len(store.load_table(tables_dir, "entries", [2022])) == EXPECTED_ROWS["entries"]


def test_event_not_final_according_to_the_event_is_a_failure(setup):
    build, tables_dir = setup
    later_finish = mutated(EVENT, lambda event: event.update(finishDate="2026-12-01"))
    client, _ = build({EVENT: later_finish})
    failures = fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    assert len(failures) == 1
    assert "not according to the event" in failures[0]
    assert not (tables_dir / "entries").exists()


def test_force_rebuilds_from_cache(setup):
    build, tables_dir = setup
    client, _ = build()
    fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    forced, transport = build()
    assert fetch_seasons(forced, tables_dir, 2022, 2022, now=FINAL, force=True) == []
    assert transport.requests == ["seasons.json"]  # the cache is fresh: no event request
    assert forced.cache_hits == 26  # season detail and the 25 responses of the event
    assert len(store.load_table(tables_dir, "stage_times", [2022])) == EXPECTED_ROWS["stage_times"]


def test_unknown_past_season_fails_and_future_season_warns(setup, caplog):
    build, tables_dir = setup
    client, _ = build()
    assert fetch_seasons(client, tables_dir, 2017, 2017, now=FINAL) == [
        "2017: season not listed by the API"
    ]
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.data.fetch"):
        assert fetch_seasons(client, tables_dir, 2030, 2030, now=FINAL) == []
    assert "2030: not listed by the API yet" in caplog.text


def test_failing_calendar_is_a_season_failure(setup):
    build, tables_dir = setup
    client, _ = build({SEASON_DETAIL: httpx.Response(404, content=b"gone")})
    failures = fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    assert len(failures) == 1
    assert failures[0].startswith("2022: calendar: ")
    assert store.read_calendar(tables_dir, 2022) is None


def test_missing_surface_warns(setup, caplog):
    build, tables_dir = setup
    no_surface = mutated(
        SEASON_DETAIL, lambda body: body["seasonRounds"][0]["event"].pop("surfaces")
    )
    client, _ = build({SEASON_DETAIL: no_surface})
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.data.fetch"):
        assert fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL) == []
    assert "SURFACE_OVERRIDES" in caplog.text
    assert calendar_of(tables_dir)["surface"].isna().all()


def test_logs_requests_and_warnings_per_event(setup, caplog):
    build, tables_dir = setup
    client, _ = build({SHAKEDOWN_1: reply([])})
    with caplog.at_level(logging.INFO, logger="wrc_predictor.data.fetch"):
        fetch_seasons(client, tables_dir, 2022, 2022, now=FINAL)
    assert "2022 Rally Japan (event 212): stored, 25 request(s)" in caplog.text
    assert "no shakedown times" in caplog.text


# ------------------------------------------------------------------ fetch_single_event


def test_single_event_final_writes_tables_and_marks_calendar(setup):
    build, tables_dir = setup
    client, _ = build()
    data = fetch_single_event(client, tables_dir, 212, now=FINAL)
    assert data.final
    assert data.warnings == ()
    for table, rows in EXPECTED_ROWS.items():
        assert len(store.load_table(tables_dir, table, [2022])) == rows
    assert calendar_of(tables_dir)["has_data"].tolist() == [True]


def test_single_event_always_refetches(setup):
    build, tables_dir = setup
    client, transport = build()
    fetch_single_event(client, tables_dir, 212, now=FINAL)
    made = len(transport.requests)
    fetch_single_event(client, tables_dir, 212, now=FINAL)
    assert len(transport.requests) - made >= 25


def test_single_event_live_writes_nothing(setup):
    build, tables_dir = setup
    client, transport = build()
    data = fetch_single_event(client, tables_dir, 212, now=LIVE)
    assert not data.final
    assert not tables_dir.exists()
    assert "seasons.json" not in transport.requests


def test_single_event_empty_final_event_marks_calendar_without_tables(setup):
    build, tables_dir = setup
    client, _ = build({ENTRIES: reply([])})
    data = fetch_single_event(client, tables_dir, 212, now=FINAL)
    assert data.empty
    assert not (tables_dir / "entries").exists()
    assert calendar_of(tables_dir)["has_data"].tolist() == [False]


def test_single_event_missing_from_the_calendar_warns(setup):
    build, tables_dir = setup
    client, _ = build({SEASON_DETAIL: mutated(SEASON_DETAIL, lambda b: b.update(seasonRounds=[]))})
    data = fetch_single_event(client, tables_dir, 212, now=FINAL)
    assert any("not in the 2022 calendar" in warning for warning in data.warnings)
    assert len(store.load_table(tables_dir, "entries", [2022])) == EXPECTED_ROWS["entries"]
    assert store.read_calendar(tables_dir, 2022) is None


def test_single_event_in_an_unlisted_season_warns(setup):
    build, tables_dir = setup
    client, _ = build({"seasons.json": reply([])})
    data = fetch_single_event(client, tables_dir, 212, now=FINAL)
    assert any("season 2022 is not listed" in warning for warning in data.warnings)
    assert store.read_calendar(tables_dir, 2022) is None


def test_single_event_missing_season_without_start_date_fails(setup):
    build, tables_dir = setup
    client, _ = build({EVENT: mutated(EVENT, lambda event: event.pop("startDate"))})
    with pytest.raises(DataQualityError, match="start date"):
        fetch_single_event(client, tables_dir, 212, now=FINAL)


def test_single_event_unknown_event_raises_api_error(setup):
    build, tables_dir = setup
    client, _ = build()
    with pytest.raises(WrcApiError):
        fetch_single_event(client, tables_dir, 9999, now=FINAL)


# ------------------------------------------------------------------ summarize


def test_summarize_mentions_key_facts(final_event):
    text = summarize(final_event)
    lines = text.splitlines()
    assert lines[0] == "Rally Japan (2022, event 212): final"
    assert "Entries: 14, of which 11 RC1" in lines
    assert any(
        line.startswith("Stages: 5 (")
        and "2 Interrupted" in line
        and line.endswith("5 with stage times")
        for line in lines
    )
    assert any("leg 1: Published, " in line and "leg 4: Published, " in line for line in lines)
    assert any(line.startswith("Shakedown: 39 runs by ") for line in lines)
    assert "Results: 10 rows" in lines
    assert not any(line.startswith("Warning") for line in lines)


def test_summarize_lists_missing_start_lists_warnings_and_empty_events(setup):
    build, _ = setup
    client, _ = build({START_LIST_LEG_4: httpx.Response(200, content=b'""')})
    text = summarize(fetch_event(client, 212, now=LIVE))
    assert "Rally Japan (2022, event 212): not final" in text
    assert "leg 4: missing" in text
    assert "Warning: no start list for leg(s) 4" in text

    client, _ = build({ENTRIES: reply([])})
    assert "Listed without data" in summarize(fetch_event(client, 212, now=FINAL))


def test_season_ids_are_resolved_once_per_run(setup):
    build, tables_dir = setup
    client, transport = build()
    failures = fetch_seasons(client, tables_dir, 2016, 2017, now=FINAL)
    assert failures == ["2016: season not listed by the API", "2017: season not listed by the API"]
    assert transport.requests == ["seasons.json"]
