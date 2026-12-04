import pandas as pd
import pytest
from event_builder import EventBuilder, frame

from wrc_predictor.data.schema import EVENT_TABLES, conform
from wrc_predictor.evaluation.frames import event_frame
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.exploration.quality import QUALITY_COLUMNS, season_quality


def basic(season=2022, event_id=1, **entry_names) -> EventBuilder:
    """Cars 1-3 (RC1) and car 9 (Rally2), two stages in leg 1, all RC1 cars with Default times."""
    builder = EventBuilder(season=season, event_id=event_id)
    for car in (1, 2, 3):
        builder.entry(car, **entry_names.get(f"car{car}", {}))
    builder.entry(9, rc1=False)
    builder.stage(1).stage(2)
    for car in (1, 2, 3):
        builder.times(car, {1: 60_000 + 1000 * car, 2: 61_000 + 1000 * car})
    return builder.classify(1, 2, 3)


def calendar_row(
    event_id, season=2022, start="2022-03-01", surface="gravel", raw="Gravel", **extra
):
    return {
        "season": season,
        "event_id": event_id,
        "round": event_id,
        "name": f"Rally {event_id}",
        "country_iso3": "FIN",
        "start_date": start,
        "surface": surface,
        "surface_raw": raw,
        "has_data": True,
        **extra,
    }


def quality(builders, calendar=None, edit=None) -> pd.DataFrame:
    """`season_quality` on the builders' tables (`edit` may change the concatenated tables)."""
    events = [b.tables() for b in builders]
    rows = calendar or [
        calendar_row(b.event_id, season=b.season, start=f"{b.season}-03-0{b.event_id % 9 + 1}")
        for b in builders
    ]
    tables = {
        name: conform(pd.concat([e[name] for e in events], ignore_index=True), name)
        for name in EVENT_TABLES
    }
    if edit is not None:
        edit(tables)
    mode_a = pd.concat(
        [
            event_frame(row, e, Replay(e))
            for row, e in zip(rows, events, strict=False)
            if row["has_data"]
        ],
        ignore_index=True,
    )
    return season_quality(
        frame("events", rows),
        tables["stages"],
        tables["stage_times"],
        tables["start_lists"],
        tables["splits"],
        tables["shakedown"],
        mode_a,
    )


def only_row(result: pd.DataFrame, season=2022) -> pd.Series:
    return result.set_index("season").loc[season]


def test_columns_and_one_row_per_calendar_season():
    result = quality([basic(2022, 1), basic(2023, 2)])
    assert list(result.columns) == list(QUALITY_COLUMNS)
    assert result["season"].tolist() == [2022, 2023]


def test_events_field_size_surfaces_and_shakedown():
    first = basic(2022, 1).shakedown(1, 90_000, 91_000).shakedown(2, 92_000)  # car 3 has none
    second = basic(2022, 2)  # no shakedown rows at all
    calendar = [
        calendar_row(1, surface="gravel", raw="Gravel"),
        calendar_row(2, surface="tarmac", raw=None, start="2022-04-01"),  # filled by an override
        calendar_row(3, surface="snow", raw="Snow", start="2022-05-01", has_data=False),
    ]
    row = only_row(quality([first, second], calendar))
    assert (row["events_listed"], row["events_with_data"]) == (3, 2)
    assert (row["rc1_starters"], row["mean_field_size"]) == (6, 3)
    assert (row["surface_gravel"], row["surface_tarmac"], row["surface_snow"]) == (1, 1, 0)
    assert (row["surface_mixed"], row["surface_missing"]) == (0, 0)
    assert row["surface_filled_raw_blank"] == 1
    assert row["events_without_shakedown"] == 1
    assert row["shakedown_coverage"] == pytest.approx(2 / 3, abs=1e-4)


def test_a_leg_with_an_id_but_no_start_list_rows_counts_as_missing():
    builder = basic().stage(3, leg=2).stage(4, leg=3)
    for car in (1, 2, 3):
        builder.times(car, {3: 62_000, 4: 63_000})
    builder.start_list(1, 1, 2, 3)

    def give_leg_two_an_id(tables):
        tables["stages"].loc[tables["stages"]["leg_order"] == 2, "start_list_id"] = 202

    row = only_row(quality([builder], edit=give_leg_two_an_id))
    assert (row["legs"], row["legs_without_start_list"]) == (3, 2)
    assert row["events_with_missing_start_list"] == 1


def test_a_complete_start_list_has_no_missing_leg():
    row = only_row(quality([basic().start_list(1, 1, 2, 3)]))
    assert (row["legs"], row["legs_without_start_list"]) == (1, 0)
    assert row["events_with_missing_start_list"] == 0


def test_interrupted_and_cancelled_stages_and_their_share_of_the_distance():
    builder = EventBuilder()
    for car in (1, 2):
        builder.entry(car)
    builder.stage(1, distance_km=10).stage(2, status="Interrupted", distance_km=20)
    builder.stage(3, status="Cancelled", distance_km=10).stage(4, distance_km=10)
    for car in (1, 2):
        builder.times(car, {1: 60_000, 2: 61_000, 4: 62_000})
    row = only_row(quality([builder.classify(1, 2)]))
    assert row["stages"] == 4
    assert (row["stages_interrupted"], row["stages_cancelled"]) == (1, 1)
    assert row["distance_share_interrupted"] == pytest.approx(0.4)
    assert row["distance_share_cancelled"] == pytest.approx(0.2)


def test_source_shares_count_rc1_rows_with_a_time_only():
    builder = EventBuilder()
    for car in (1, 2, 3):
        builder.entry(car)
    builder.entry(9, rc1=False)
    builder.stage(1).stage(2)
    builder.times(1, {1: 60_000, 2: 61_000}).times(2, {1: 61_000}).times(3, {1: 62_000})
    builder.time(2, 2, 70_000, source="Assessed").time(3, 2, 71_000, source="Notional")
    builder.time(9, 1, 50_000, source="Rally2")  # not an RC1 car
    row = only_row(quality([builder.classify(1, 2, 3)]))
    assert row["rc1_timed_rows"] == 6
    assert row["source_default"] == pytest.approx(4 / 6, abs=1e-4)
    assert row["source_assessed"] == pytest.approx(1 / 6, abs=1e-4)
    assert row["source_notional"] == pytest.approx(1 / 6, abs=1e-4)
    assert row["source_rally2"] == 0


def test_rows_without_an_elapsed_time_are_not_counted_as_sources():
    builder = basic().time(3, 3, None)
    builder.stage(3)
    row = only_row(quality([builder]))
    assert row["rc1_timed_rows"] == 6
    assert row["source_default"] == 1


def start_order_event() -> EventBuilder:
    """Leg 1 starts 1, 9 (Rally2), 2, 3; stages 1-3 start in other orders; stage 4 has no splits."""
    builder = basic().stage(3).stage(4, leg=2)
    for car in (1, 2, 3):
        builder.times(car, {3: 62_000, 4: 63_000})
    builder.start_list(1, 1, 9, 2, 3)
    builder.road_order(1, 1, 9, 2, 3)  # the same order: Spearman 1
    builder.road_order(2, 3, 2, 9, 1)  # reversed: -1
    builder.road_order(3, 1, 3, 2)  # 1, 3, 2 against 1, 2, 3: 0.5
    return builder


def test_start_order_agreement_ignores_other_classes_and_reports_stages_without_splits():
    row = only_row(quality([start_order_event()]))
    assert row["start_order_stages"] == 3
    assert row["start_order_mean_spearman"] == pytest.approx((1 - 1 + 0.5) / 3, abs=1e-4)
    assert row["start_order_share_ge_099"] == pytest.approx(1 / 3, abs=1e-4)
    assert row["stages_with_rc1_times"] == 4
    assert row["stages_without_start_times"] == 1


def test_a_car_missing_from_the_splits_is_left_out_of_the_comparison():
    builder = basic().start_list(1, 1, 2, 3).road_order(1, 1, 3)  # car 2 has no split row
    row = only_row(quality([builder]))
    assert row["start_order_stages"] == 1
    assert row["start_order_mean_spearman"] == 1  # 1, 3 against 1, 3 in the list
    assert row["start_order_share_ge_099"] == 1


def test_without_splits_or_start_lists_there_is_nothing_to_compare():
    row = only_row(quality([basic()]))
    assert row["start_order_stages"] == 0
    assert pd.isna(row["start_order_mean_spearman"])
    assert row["stages_with_rc1_times"] == 2
    assert row["stages_without_start_times"] == 2


def test_driver_key_conflicts_are_detected_per_season():
    first = basic(2022, 1, car1={"name": ("Sébastien", "Ogier")}, car2={"driver_id": 102})
    second = basic(
        2022,
        2,
        car1={"driver_id": 999, "name": ("Sebastien", "OGIER")},  # renumbered, same person
        car2={"driver_id": 102, "name": ("Other", "Person")},  # one id, another name
    )
    row = only_row(quality([first, second]))
    assert row["driver_keys_with_several_ids"] == 1
    assert row["driver_ids_with_several_keys"] == 1


def test_no_driver_key_conflict_in_clean_data():
    row = only_row(quality([basic(2022, 1), basic(2022, 2)]))
    assert row["driver_keys_with_several_ids"] == 0
    assert row["driver_ids_with_several_keys"] == 0


def test_cold_start_counts_a_renumbered_driver_as_one_driver():
    named = {"name": ("Elfyn", "Evans")}
    first = basic(2022, 1, car1=named)
    second = basic(
        2023,
        2,
        car1={"driver_id": 555, **named},  # renumbered, same name: not a cold start
        car3={"driver_id": 777, "name": ("New", "Driver")},  # first start: cold
    )
    result = quality([first, second])
    assert only_row(result, 2022)["cold_start_share"] == 1
    assert only_row(result, 2023)["cold_start_share"] == pytest.approx(1 / 3, abs=1e-4)
