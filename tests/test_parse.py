"""Tests of the response models and parsers, on small synthetic JSON in the shape of the API."""

import json
from dataclasses import replace
from typing import Any

import pandas as pd
import pytest

from wrc_predictor.data.models import (
    ApiShapeError,
    Control,
    Entry,
    EventDetail,
    EventStage,
    EventSummary,
    Itinerary,
    RallyResult,
    SeasonDetail,
    ShakedownTime,
    SplitTime,
    StageTime,
    StartList,
    validate,
)
from wrc_predictor.data.parse import (
    RawEvent,
    is_rc1,
    parse_calendar,
    parse_entries,
    parse_event,
    parse_results,
    parse_shakedown,
    parse_split_points,
    parse_splits,
    parse_stage_results,
    parse_stage_times,
    parse_stages,
    parse_start_lists,
    repair_text,
)
from wrc_predictor.data.schema import EVENT_TABLES, TABLES, conform

MOJIBAKE = "SÃ©bastien"
REPAIRED = "Sébastien"


def body(value: Any) -> bytes:
    return json.dumps(value).encode()


def parse_json[T](type_: Any, value: Any) -> T:
    return validate(type_, body(value), what="test data")


def person(person_id: int, first: str, last: str, code: str) -> dict[str, Any]:
    return {
        "personId": person_id,
        "firstName": first,
        "lastName": last,
        "fullName": f"{first} {last}",
        "code": code,
        "country": {"name": "France", "iso2": "FR", "iso3": "FRA"},
    }


def entry_json(entry_id: int, status: str = "Entry", **overrides: Any) -> dict[str, Any]:
    entry = {
        "entryId": entry_id,
        "eventId": 643,
        "driverId": entry_id * 10,
        "codriverId": entry_id * 10 + 1,
        "manufacturerId": 5,
        "entrantId": 6,
        "groupId": 7,
        "identifier": str(entry_id - 68),
        "vehicleModel": "Toyota GR Yaris Rally1",
        "entryListOrder": entry_id - 100,
        "eligibility": "Driver Manufacturer",
        "priority": "P1",
        "status": status,
        "driver": person(entry_id * 10, "Driver", f"NUMBER{entry_id}", f"D{entry_id}"),
        "codriver": person(entry_id * 10 + 1, "Co", "DRIVER", "CO"),
        "manufacturer": {"manufacturerId": 5, "name": "Toyota"},
        "entrant": {"entrantId": 6, "name": "Toyota Gazoo Racing WRT"},
        "group": {"groupId": 7, "name": "Rally1"},
        "eventClasses": [{"eventClassId": 1, "eventId": 643, "name": "RC1"}],
        "tags": [],
        "driverImageUrl": "https://example.invalid/image.png",
    }
    entry.update(overrides)
    return entry


def entries_json() -> list[dict[str, Any]]:
    sparse = entry_json(102, "Retired", priority="", driver=person(1020, "Sparse", "DRIVER", "SP"))
    for key in ("codriverId", "codriver", "manufacturerId", "manufacturer", "entrantId"):
        del sparse[key]
    del sparse["entrant"], sparse["group"]
    sparse["eventClasses"] = []
    return [
        entry_json(
            101,
            driver=person(1010, MOJIBAKE, "OGIER", "OGI"),
        ),
        sparse,
        # Japan 2022 / Mexico 2023: group and class names are swapped.
        entry_json(
            103,
            "Rejoined",
            group={"groupId": 8, "name": "RC1"},
            eventClasses=[{"eventClassId": 2, "eventId": 643, "name": "Rally1"}],
        ),
        entry_json(
            104,
            "NonStarter",
            group={"groupId": 9, "name": "Rally2"},
            eventClasses=[{"eventClassId": 3, "eventId": 643, "name": "RC2"}],
        ),
    ]


def result_json(entry_id: int, position: int) -> dict[str, Any]:
    return {
        "entryId": entry_id,
        "position": position,
        "stageTimeMs": 3_600_000 + position,
        "stageTime": "01:00:00.0000000",
        "penaltyTimeMs": 10_000,
        "totalTimeMs": 3_610_000 + position,
        "diffFirstMs": 0 if position == 1 else 5_000,
        "diffPrevMs": 0 if position == 1 else 5_000,
    }


def control_json(
    control_id: int, stage_id: int | None, kind: str, due: str | None
) -> dict[str, Any]:
    return {
        "controlId": control_id,
        "eventId": 643,
        "stageId": stage_id,
        "type": kind,
        "code": f"C{control_id}",
        "firstCarDueDateTime": due,
        "firstCarDueDateTimeLocal": "1999-01-01T00:00:00",
    }


def stage_json(stage_id: int, number: int, status: str, name: str) -> dict[str, Any]:
    return {
        "stageId": stage_id,
        "eventId": 643,
        "number": number,
        "name": name,
        "distance": 12.5,
        "status": status,
        "stageType": "PowerStage" if number == 4 else "SpecialStage",
        "code": f"SS{number}",
    }


def itinerary_json(leg_b_start_list_id: int | None = None) -> dict[str, Any]:
    return {
        "itineraryId": 900,
        "eventId": 643,
        "name": "Itinerary",
        "itineraryLegs": [
            {
                "itineraryLegId": 12,
                "startListId": leg_b_start_list_id,
                "name": "Saturday 18th July",
                "legDate": "2026-07-18",
                "order": 2,
                "itinerarySections": [
                    {
                        "itinerarySectionId": 22,
                        "order": 1,
                        "stages": [
                            stage_json(1003, 3, "Cancelled", "Third"),
                            stage_json(1004, 4, "Running", "Power"),
                        ],
                        "controls": [],
                    }
                ],
            },
            {
                "itineraryLegId": 11,
                "startListId": 501,
                "name": "Friday 17th July",
                "legDate": "2026-07-17",
                "order": 1,
                "itinerarySections": [
                    {
                        "itinerarySectionId": 21,
                        "order": 2,
                        "stages": [
                            stage_json(1001, 1, "Completed", "First"),
                            stage_json(1002, 2, "Interrupted", "Mont. de LÃ©gende"),
                        ],
                        "controls": [
                            control_json(1, None, "TimeControl", "2026-07-17T08:00:00"),
                            control_json(2, 1001, "TimeControl", "2026-07-17T07:00:00"),
                            control_json(3, 1001, "StageStart", "2026-07-17T09:10:00"),
                            control_json(4, 1002, "StageStart", "2026-07-17T10:06:19.9"),
                        ],
                    }
                ],
            },
        ],
    }


def stage_time_json(entry_id: int, status: str, source: str, elapsed: int | None) -> dict[str, Any]:
    return {
        "stageTimeId": entry_id,
        "stageId": 1001,
        "entryId": entry_id,
        "elapsedDurationMs": elapsed,
        "elapsedDuration": "00:10:00",
        "status": status,
        "source": source,
        "position": None if elapsed is None else entry_id - 100,
        "diffFirstMs": None if elapsed is None else 0,
        "diffPrevMs": None,
    }


def split_json(split_point_id: int, entry_id: int) -> dict[str, Any]:
    return {
        "splitPointTimeId": split_point_id * 1000 + entry_id,
        "splitPointId": split_point_id,
        "entryId": entry_id,
        "elapsedDurationMs": 100_000 + split_point_id,
        "splitDateTime": "2026-07-17T09:12:00",
        "startDateTime": "2026-07-17T09:10:00.382",
        "stageTimeDurationMs": None,
    }


def start_list_json(start_list_id: int, entry_ids: list[int]) -> dict[str, Any]:
    return {
        "startListId": start_list_id,
        "eventId": 643,
        "name": "Friday",
        "publishedStatus": "Published",
        "startListItems": [
            {
                "startListItemId": start_list_id * 10 + order,
                "startListId": start_list_id,
                "entryId": entry_id,
                "startDateTime": f"2026-07-17T09:{10 + order}:00",
                "startDateTimeLocal": "1999-01-01T00:00:00",
                "order": order,
            }
            for order, entry_id in enumerate(entry_ids, start=1)
        ],
    }


def event_json() -> dict[str, Any]:
    return {
        "eventId": 643,
        "name": "Rally Test",
        "slug": "rally-test-2026",
        "location": "Testville",
        "country": {"countryId": 1, "name": "Testland", "iso2": "TL", "iso3": "TST"},
        "startDate": "2026-07-16",
        "finishDate": "2026-07-19",
        "surfaces": "Gravel",
        "timeZoneId": "Europe/Brussels",
        "shakedownCount": 2,
        "eventClasses": [],
        "rallies": [
            {
                "rallyId": 700,
                "eventId": 643,
                "itineraryId": 900,
                "name": "Rally",
                "isMain": True,
                "eventClasses": [],
            }
        ],
    }


def make_raw(**overrides: Any) -> RawEvent:
    raw = RawEvent(
        season=2026,
        event=parse_json(EventDetail, event_json()),
        rally_id=700,
        entries=parse_json(list[Entry], entries_json()),
        results=parse_json(list[RallyResult], [result_json(101, 1), result_json(103, 2)]),
        itinerary=parse_json(Itinerary, itinerary_json()),
        event_stages=parse_json(
            list[EventStage],
            [
                {
                    "stageId": 1001,
                    "eventId": 643,
                    "number": 1,
                    "splitPoints": [
                        {"splitPointId": 5002, "stageId": 1001, "number": 1, "distance": 3.2},
                        {"splitPointId": 5001, "stageId": 1001, "number": 2, "distance": 6.1},
                        {"splitPointId": 5003, "stageId": 1001, "number": 3, "distance": 9.0},
                    ],
                },
                {"stageId": 1002, "eventId": 643, "number": 2, "splitPoints": []},
            ],
        ),
        start_lists={11: parse_json(StartList, start_list_json(501, [103, 101, 102]))},
        shakedown=parse_json(
            list[ShakedownTime],
            [
                {
                    "shakedownTimeId": 3,
                    "eventId": 643,
                    "entryId": 101,
                    "runNumber": 2,
                    "shakedownNumber": 1,
                    "runDuration": "PT3M12.5S",
                    "runDurationMs": 192_500,
                },
                {
                    "shakedownTimeId": 1,
                    "eventId": 643,
                    "entryId": 101,
                    "runNumber": 1,
                    "shakedownNumber": 1,
                    "runDurationMs": 190_000,
                },
                {
                    "shakedownTimeId": 2,
                    "eventId": 643,
                    "entryId": 103,
                    "runNumber": 1,
                    "shakedownNumber": 1,
                    "runDurationMs": None,
                },
            ],
        ),
        stage_times={
            1001: parse_json(
                list[StageTime],
                [
                    stage_time_json(101, "Completed", "Default", 600_000),
                    stage_time_json(102, "DNS", "Default", None),
                    stage_time_json(103, "Completed", "Notional", 610_000),
                    stage_time_json(104, "Completed", "Assessed", 620_000),
                    stage_time_json(105, "Completed", "Rally2", 630_000),
                ],
            )
        },
        stage_results={
            1001: parse_json(list[RallyResult], [result_json(101, 1), result_json(103, 2)]),
            1002: parse_json(list[RallyResult], [result_json(103, 1), result_json(101, 2)]),
        },
        split_times={
            1001: parse_json(
                list[SplitTime],
                [split_json(5001, 101), split_json(5002, 101), split_json(5001, 103)],
            )
        },
    )
    return replace(raw, **overrides)


def placeholder_raw() -> RawEvent:
    """A future event: no itinerary legs, no entries yet, nothing fetched per stage."""
    event = {"eventId": 700, "name": "Future Rally", "surfaces": "", "rallies": []}
    return RawEvent(
        season=2027,
        event=parse_json(EventDetail, event),
        rally_id=701,
        entries=[],
        results=[],
        itinerary=parse_json(
            Itinerary, {"itineraryId": 1, "eventId": 700, "name": "x", "itineraryLegs": []}
        ),
        event_stages=[],
        start_lists={},
        shakedown=[],
        stage_times={},
        stage_results={},
        split_times={},
    )


def assert_conformed(frame: pd.DataFrame, table: str) -> None:
    assert list(frame.columns) == list(TABLES[table].columns)
    assert {column: str(dtype) for column, dtype in frame.dtypes.items()} == dict(
        TABLES[table].columns
    )
    pd.testing.assert_frame_equal(conform(frame, table), frame)


# --- models ---------------------------------------------------------------------------------


def test_validate_names_endpoint_on_shape_error():
    with pytest.raises(ApiShapeError, match="entries of event 643") as error:
        validate(list[Entry], body([{"entryId": "not a number"}]), what="entries of event 643")
    assert isinstance(error.value, ValueError)
    assert isinstance(error.value.__cause__, Exception)
    assert "0.entryId" in str(error.value)
    with pytest.raises(ApiShapeError, match="results of event 1"):
        validate(list[RallyResult], b"not json", what="results of event 1")


def test_models_ignore_extra_and_accept_missing_optional():
    summary = parse_json(EventSummary, {"eventId": 1, "name": "Future", "surfaces": "", "extra": 1})
    assert summary.country is None
    assert summary.start_date is None
    assert summary.slug is None
    control = parse_json(Control, {"controlId": 1, "stageId": None, "unknown": [1, 2]})
    assert control.first_car_due_date_time is None
    assert control.type is None
    result = parse_json(RallyResult, {"entryId": 5})
    assert result.position is None
    assert result.total_time_ms is None
    detail = parse_json(SeasonDetail, {"seasonId": 1, "name": "WRC", "year": 2027})
    assert detail.season_rounds == []
    # Python field names work as well as the API aliases.
    assert RallyResult(entry_id=5, penalty_time_ms=3).penalty_time_ms == 3


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-07-17T09:10:00", "2026-07-17T09:10:00"),
        ("2026-07-17T10:06:19.9", "2026-07-17T10:06:19.900"),
        ("2026-07-17T09:10:00.382", "2026-07-17T09:10:00.382"),
        ("2026-07-17T11:10:00+02:00", "2026-07-17T09:10:00"),
        ("2026-07-17T09:10:00Z", "2026-07-17T09:10:00"),
    ],
)
def test_utc_datetimes_become_aware(raw, expected):
    control = parse_json(Control, {"controlId": 1, "firstCarDueDateTime": raw})
    due = control.first_car_due_date_time
    assert due.utcoffset().total_seconds() == 0
    assert pd.Timestamp(due) == pd.Timestamp(expected, tz="UTC")


# --- text and class helpers -----------------------------------------------------------------


def test_repair_text_fixes_mojibake():
    assert repair_text(MOJIBAKE) == REPAIRED
    assert repair_text("PÃ¤ivi") == "Päivi"
    assert repair_text("Å\x81ukasz") == "Łukasz"


@pytest.mark.parametrize("text", ["TÄNAK", "ROVANPERÄ", "Łukasz", "Neuville", "", None])
def test_repair_text_keeps_correct_and_unencodable(text):
    assert repair_text(text) == text


def test_rc1_from_class():
    assert is_rc1("Rally1", ["RC1"])
    assert is_rc1(None, ["RC2", "RC1"])
    assert not is_rc1("Rally2", ["RC2"])
    assert not is_rc1(None, [])


def test_rc1_from_group_when_swapped():
    # 2022 Japan and 2023 Mexico: group "RC1", class "Rally1".
    assert is_rc1("RC1", ["Rally1"])
    assert is_rc1(" rc1 ", [])


# --- calendar -------------------------------------------------------------------------------


def test_parse_calendar_sorts_by_order_and_keeps_raw_surface():
    def season_round(event_id: int, order: int, event: dict[str, Any]) -> dict[str, Any]:
        return {
            "seasonId": 9,
            "eventId": event_id,
            "order": order,
            "event": {"eventId": event_id, "name": f"Rally {event_id}", **event},
        }

    detail = parse_json(
        SeasonDetail,
        {
            "seasonId": 9,
            "name": "WRC",
            "year": 2027,
            "seasonRounds": [
                season_round(9030, 3, {"surfaces": ""}),  # an id without a surface override
                season_round(
                    20,
                    2,
                    {
                        "slug": "acropolis",
                        "location": "Lamia",
                        "country": {"name": "Greece", "iso2": "GR", "iso3": "GRC"},
                        "startDate": "2027-06-24",
                        "finishDate": "2027-06-27",
                        "surfaces": "Tarmac, Snow",
                    },
                ),
                season_round(10, 1, {"name": "Rallye SÃ©bastien", "surfaces": "Mud"}),
            ],
        },
    )
    events = parse_calendar(2027, detail)
    assert_conformed(events, "events")
    assert events["event_id"].tolist() == [10, 20, 9030]
    assert events["round"].tolist() == [1, 2, 3]
    assert set(events["season"]) == {2027}
    assert events["name"].iloc[0] == "Rallye Sébastien"
    assert events["surface_raw"].tolist()[:2] == ["Mud", "Tarmac, Snow"]
    assert events["surface_raw"].isna().tolist() == [False, False, True]
    assert events["surface"].iloc[1] == "tarmac"
    assert events["surface"].isna().tolist() == [True, False, True]
    assert events["country_iso3"].iloc[1] == "GRC"
    assert events["start_date"].iloc[1] == pd.Timestamp("2027-06-24")
    assert events["start_date"].isna().tolist() == [True, False, True]
    assert events["has_data"].isna().all()


# --- per-event tables -----------------------------------------------------------------------


def test_entries_keep_final_status_and_missing_optional_fields():
    entries = parse_entries(make_raw())
    assert_conformed(entries, "entries")
    assert entries["final_status"].tolist() == ["Entry", "Retired", "Rejoined", "NonStarter"]
    assert entries["is_rc1"].tolist() == [True, False, True, False]
    assert entries["class_name"].tolist()[:1] == ["RC1"]
    assert entries["car_number"].tolist()[:1] == ["33"]
    assert entries["driver_first_name"].iloc[0] == REPAIRED
    assert entries["driver_last_name"].iloc[0] == "OGIER"
    assert entries["driver_country_iso3"].iloc[0] == "FRA"
    sparse = entries.set_index("entry_id").loc[102]
    assert pd.isna(sparse["codriver_id"])
    assert pd.isna(sparse["codriver_first_name"])
    assert pd.isna(sparse["manufacturer"])
    assert pd.isna(sparse["entrant_id"])
    assert pd.isna(sparse["group_name"])
    assert pd.isna(sparse["class_name"])
    assert sparse["priority"] == ""


def test_results_include_rejoined():
    raw = make_raw()
    results = parse_results(raw)
    assert_conformed(results, "results")
    assert results["entry_id"].tolist() == [101, 103]
    status = parse_entries(raw).set_index("entry_id")["final_status"]
    assert status.loc[103] == "Rejoined"
    first = results.iloc[0]
    assert (first["stage_time_ms"], first["penalty_ms"], first["total_ms"]) == (
        3_600_001,
        10_000,
        3_610_001,
    )


def test_stages_first_car_due_from_stage_start_control_in_utc():
    stages = parse_stages(make_raw()).set_index("stage_id")
    assert stages["first_car_due_utc"].loc[1001] == pd.Timestamp("2026-07-17T09:10:00", tz="UTC")
    assert stages["first_car_due_utc"].loc[1002] == pd.Timestamp(
        "2026-07-17T10:06:19.900", tz="UTC"
    )
    assert stages["first_car_due_utc"].loc[[1003, 1004]].isna().all()
    assert str(stages["first_car_due_utc"].dtype) == "datetime64[ms, UTC]"
    assert stages["section_order"].loc[1001] == 2
    assert stages["leg_order"].loc[1003] == 2
    assert stages["leg_date"].loc[1001] == pd.Timestamp("2026-07-17")
    assert stages["distance_km"].loc[1001] == 12.5
    assert stages["name"].loc[1002] == "Mont. de Légende"


def test_stages_keep_all_statuses_incl_stale_running():
    stages = parse_stages(make_raw())
    assert_conformed(stages, "stages")
    assert stages["number"].tolist() == [1, 2, 3, 4]
    assert stages["status"].tolist() == ["Completed", "Interrupted", "Cancelled", "Running"]
    assert stages["stage_type"].tolist()[-1] == "PowerStage"


def test_leg_without_start_list_has_null_id():
    stages = parse_stages(make_raw()).set_index("stage_id")
    assert stages["start_list_id"].loc[[1001, 1002]].tolist() == [501, 501]
    assert stages["start_list_id"].loc[[1003, 1004]].isna().all()
    assert str(stages["start_list_id"].dtype) == "Int64"


def test_split_points_keep_number_order():
    split_points = parse_split_points(make_raw())
    assert_conformed(split_points, "split_points")
    assert split_points["split_point_id"].tolist() == [5002, 5001, 5003]
    assert split_points["number"].tolist() == [1, 2, 3]
    assert split_points["stage_id"].unique().tolist() == [1001]
    assert split_points["distance_km"].tolist() == [3.2, 6.1, 9.0]


def test_stage_times_keep_all_sources_and_dns_nulls():
    stage_times = parse_stage_times(make_raw())
    assert_conformed(stage_times, "stage_times")
    assert stage_times["source"].tolist() == [
        "Default",
        "Default",
        "Notional",
        "Assessed",
        "Rally2",
    ]
    dns = stage_times.set_index("entry_id").loc[102]
    assert dns["status"] == "DNS"
    assert pd.isna(dns["elapsed_ms"])
    assert pd.isna(dns["position"])
    assert pd.isna(dns["diff_first_ms"])
    assert stage_times["elapsed_ms"].iloc[0] == 600_000


def test_stage_results_get_stage_id():
    stage_results = parse_stage_results(make_raw())
    assert_conformed(stage_results, "stage_results")
    assert stage_results[["stage_id", "entry_id", "position"]].values.tolist() == [
        [1001, 101, 1],
        [1001, 103, 2],
        [1002, 101, 2],
        [1002, 103, 1],
    ]


def test_splits_keep_start_utc():
    splits = parse_splits(make_raw())
    assert_conformed(splits, "splits")
    assert len(splits) == 3
    assert set(splits["start_utc"]) == {pd.Timestamp("2026-07-17T09:10:00.382", tz="UTC")}
    assert splits["elapsed_ms"].tolist() == [105_001, 105_002, 105_001]


def test_start_lists_per_leg():
    raw = make_raw(
        itinerary=parse_json(Itinerary, itinerary_json(leg_b_start_list_id=502)),
        start_lists={
            11: parse_json(StartList, start_list_json(501, [103, 101, 102])),
            12: parse_json(StartList, start_list_json(502, [101])),
        },
    )
    start_lists = parse_start_lists(raw)
    assert_conformed(start_lists, "start_lists")
    assert start_lists[
        ["leg_id", "leg_order", "start_list_id", "entry_id", "start_order"]
    ].values.tolist() == [
        [11, 1, 501, 103, 1],
        [11, 1, 501, 101, 2],
        [11, 1, 501, 102, 3],
        [12, 2, 502, 101, 1],
    ]
    assert set(start_lists["published_status"]) == {"Published"}
    assert start_lists["start_utc"].iloc[0] == pd.Timestamp("2026-07-17T09:11:00", tz="UTC")

    only_leg_one = parse_start_lists(make_raw())
    assert only_leg_one["leg_id"].unique().tolist() == [11]


def test_start_list_of_unknown_leg_is_an_error():
    raw = make_raw(start_lists={99: parse_json(StartList, start_list_json(501, [101]))})
    with pytest.raises(ValueError, match="unknown leg 99"):
        parse_start_lists(raw)


def test_shakedown_keeps_all_runs_and_empty_gives_schema():
    shakedown = parse_shakedown(make_raw())
    assert_conformed(shakedown, "shakedown")
    assert shakedown[["entry_id", "run_number", "run_ms"]].astype("object").values.tolist() == [
        [101, 1, 190_000],
        [101, 2, 192_500],
        [103, 1, pd.NA],
    ]
    none = parse_shakedown(make_raw(shakedown=[]))
    assert none.empty
    assert_conformed(none, "shakedown")


def test_parse_event_returns_all_tables_and_repair_count():
    tables, repaired = parse_event(make_raw())
    assert list(tables) == list(EVENT_TABLES)
    for table, frame in tables.items():
        assert_conformed(frame, table)
        assert set(frame["season"]) <= {2026}
        assert set(frame["event_id"]) <= {643}
    # The mojibake driver first name and the mojibake stage name.
    assert repaired == 2
    assert not tables["entries"].empty


def test_placeholder_event_without_legs_parses_to_empty_tables():
    tables, repaired = parse_event(placeholder_raw())
    assert list(tables) == list(EVENT_TABLES)
    assert repaired == 0
    for table, frame in tables.items():
        assert frame.empty
        assert_conformed(frame, table)
