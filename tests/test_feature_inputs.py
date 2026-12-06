import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, changed_after, frame, leakage_event, write_synthetic_tables

from wrc_predictor.data import store
from wrc_predictor.data.schema import EVENT_TABLES
from wrc_predictor.evaluation import backtest
from wrc_predictor.evaluation.frames import (
    LABEL_COLUMNS,
    MODE_A_COLUMNS,
    PRE_EVENT_FRAME_COLUMNS,
    event_frame,
)
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.features import inputs
from wrc_predictor.features.inputs import (
    CAR_COLUMNS,
    CONTEXT_COLUMNS,
    OUTCOME_COLUMNS,
    car_context,
    era_of,
    event_cars,
    event_outcomes,
    live_cars,
    load_feature_inputs,
)

EXPECTED_NEW_DTYPES = {
    "manufacturer": "str",
    "surface": "str",
    "era": "str",
    "road_order": "Int64",
    "ever_out": "float64",
    "pace_pct": "float64",
    "pace_stages": "int64",
}


def _event_row(season: int = 2022, event_id: int = 1, **extra) -> dict[str, object]:
    return {
        "season": season,
        "round": 1,
        "event_id": event_id,
        "name": f"Rally {event_id}",
        "country_iso3": "FIN",
        "start_date": pd.Timestamp(f"{season}-03-01"),
        **extra,
    }


def _cars(*ids: int) -> pd.Index:
    return pd.Index(ids, name="entry_id", dtype="int64")


def _context_builder() -> EventBuilder:
    builder = EventBuilder()
    for entry_id, manufacturer in ((1, "Toyota"), (2, "Hyundai"), (3, None)):
        builder.entry(entry_id, manufacturer=manufacturer)
    builder.stage(1).stage(2)
    return builder


# --- constants and eras ------------------------------------------------------------------------


def test_feature_tables_contain_the_backtest_tables_and_the_start_lists():
    assert set(backtest.EVENT_TABLES_USED) <= set(inputs.FEATURE_TABLES)
    assert "start_lists" in inputs.FEATURE_TABLES
    assert set(backtest.OPTIONAL_TABLES) <= set(inputs.FEATURE_OPTIONAL_TABLES)
    assert set(inputs.FEATURE_TABLES) <= set(EVENT_TABLES)
    assert len(set(inputs.FEATURE_TABLES)) == len(inputs.FEATURE_TABLES)


@pytest.mark.parametrize(
    ("season", "era"),
    [
        (2018, "wrc"),
        (2021, "wrc"),
        (2022, "rally1"),
        (2026, "rally1"),
        (2027, "wrc27"),
        (2035, "wrc27"),
    ],
)
def test_era_of_boundaries(season, era):
    assert era_of(season) == era


def test_era_of_before_the_first_era_raises():
    with pytest.raises(ValueError, match="Season 2017 is before the first era"):
        era_of(2017)


# --- car_context -------------------------------------------------------------------------------


def test_car_context_gives_manufacturer_surface_era_and_road_order_sorted_by_entry():
    tables = _context_builder().start_list(1, 3, 1, 2).tables()
    context = car_context(_event_row(surface="gravel"), tables, _cars(3, 1, 2))
    assert list(context.columns) == ["entry_id", *CONTEXT_COLUMNS]
    assert context["entry_id"].tolist() == [1, 2, 3]
    assert context["manufacturer"].tolist()[:2] == ["Toyota", "Hyundai"]
    assert pd.isna(context["manufacturer"].iloc[2])
    assert context["surface"].tolist() == ["gravel"] * 3
    assert context["era"].tolist() == ["rally1"] * 3
    assert context["road_order"].tolist() == [2, 3, 1]
    assert {c: str(context[c].dtype) for c in CONTEXT_COLUMNS} == {
        c: EXPECTED_NEW_DTYPES[c] for c in CONTEXT_COLUMNS
    }
    assert str(context["entry_id"].dtype) == "int64"


@pytest.mark.parametrize("surface", [{}, {"surface": None}, {"surface": float("nan")}])
def test_car_context_surface_may_be_missing(surface):
    context = car_context(_event_row(**surface), _context_builder().tables(), _cars(1, 2))
    assert context["surface"].isna().all()
    assert str(context["surface"].dtype) == "str"


def test_car_context_era_follows_the_season():
    tables = _context_builder().tables()
    assert car_context(_event_row(season=2019), tables, _cars(1))["era"].tolist() == ["wrc"]
    assert car_context(_event_row(season=2027), tables, _cars(1))["era"].tolist() == ["wrc27"]


def test_car_context_road_order_is_renumbered_within_the_car_set():
    tables = _context_builder().entry(4, rc1=False).start_list(1, 4, 3, 1, 2).tables()
    context = car_context(_event_row(), tables, _cars(1, 2, 3))
    assert context["road_order"].tolist() == [2, 3, 1]


def test_car_context_cars_not_on_the_start_list_have_no_road_order():
    tables = _context_builder().start_list(1, 3, 1).tables()
    context = car_context(_event_row(), tables, _cars(1, 2, 3))
    assert context["road_order"].tolist() == [2, pd.NA, 1]


def test_car_context_uses_the_start_list_of_the_first_leg_in_driving_order_only():
    builder = EventBuilder()
    for entry_id in (1, 2, 3):
        builder.entry(entry_id)
    # Stage number 1 is on leg 2, but leg 1 is driven first.
    builder.stage(1, leg=2).stage(2, leg=1)
    tables = builder.start_list(2, 1, 2, 3).start_list(1, 3, 2, 1).tables()
    context = car_context(_event_row(), tables, _cars(1, 2, 3))
    assert context["road_order"].tolist() == [3, 2, 1]


@pytest.mark.parametrize("stage_type", ["SuperSpecialStage", "HeadToHeadSuperSpecialStage"])
def test_car_context_first_leg_without_a_normal_special_stage_has_no_road_order(stage_type):
    builder = EventBuilder()
    for entry_id in (1, 2, 3):
        builder.entry(entry_id)
    # A Thursday super-special leg starts in another order; leg 2 is published only after leg 1.
    builder.stage(1, leg=1, stage_type=stage_type).stage(2, leg=1, stage_type=stage_type)
    builder.stage(3, leg=2).stage(4, leg=2)
    tables = builder.start_list(1, 3, 2, 1).start_list(2, 1, 2, 3).tables()
    context = car_context(_event_row(), tables, _cars(1, 2, 3))
    assert context["road_order"].isna().all()
    assert str(context["road_order"].dtype) == "Int64"


def test_car_context_first_leg_with_one_normal_stage_among_super_specials_uses_its_list():
    builder = EventBuilder()
    for entry_id in (1, 2, 3):
        builder.entry(entry_id)
    builder.stage(1, stage_type="SuperSpecialStage").stage(2)
    builder.stage(3, stage_type="HeadToHeadSuperSpecialStage")
    tables = builder.start_list(1, 3, 2, 1).tables()
    context = car_context(_event_row(), tables, _cars(1, 2, 3))
    assert context["road_order"].tolist() == [3, 2, 1]


def test_car_context_road_order_depends_on_the_planned_stage_type_not_on_any_status():
    builder = EventBuilder()
    for entry_id in (1, 2):
        builder.entry(entry_id)
    # The normal stage was cancelled, the super special completed: the plan decides.
    builder.stage(1, status="Cancelled").stage(2, stage_type="SuperSpecialStage")
    with_normal = builder.start_list(1, 2, 1).tables()
    assert car_context(_event_row(), with_normal, _cars(1, 2))["road_order"].tolist() == [2, 1]

    builder = EventBuilder()
    for entry_id in (1, 2):
        builder.entry(entry_id)
    builder.stage(1, status="Cancelled", stage_type="SuperSpecialStage")
    builder.stage(2, stage_type="PowerStage")
    only_special = builder.start_list(1, 2, 1).tables()
    assert car_context(_event_row(), only_special, _cars(1, 2))["road_order"].isna().all()


def test_car_context_without_a_start_list_or_stages_has_no_road_order():
    without_list = car_context(_event_row(), _context_builder().tables(), _cars(1, 2))
    assert without_list["road_order"].isna().all()
    builder = EventBuilder()
    builder.entry(1).entry(2)
    no_stages = car_context(_event_row(), builder.start_list(1, 1, 2).tables(), _cars(1, 2))
    assert no_stages["road_order"].isna().all()
    assert str(no_stages["road_order"].dtype) == "Int64"


def test_car_context_start_order_missing_means_no_road_order():
    tables = _context_builder().start_list(1, 1, 2, 3).tables()
    starts = tables["start_lists"].copy()
    starts.loc[starts["entry_id"] == 2, "start_order"] = pd.NA
    context = car_context(_event_row(), {**tables, "start_lists": starts}, _cars(1, 2, 3))
    assert context["road_order"].tolist() == [1, pd.NA, 2]


def test_car_context_unknown_car_raises():
    with pytest.raises(ValueError, match=r"Cars \[9\] are not in the entry list"):
        car_context(_event_row(), _context_builder().tables(), _cars(1, 9))


def test_car_context_reads_only_pre_event_data():
    builder = leakage_event().start_list(1, 3, 1, 2, 4, 5, 6)
    tables = builder.tables()
    car_set = Replay(tables).car_set
    expected = car_context(_event_row(surface="gravel"), tables, car_set)

    changed = changed_after(tables, 0)
    assert not changed["stage_times"].equals(tables["stage_times"])
    pd.testing.assert_frame_equal(
        car_context(_event_row(surface="gravel"), changed, car_set), expected
    )

    # Only the final-state tables changed.
    entries = tables["entries"].assign(final_status="NonStarter")
    results = frame("results", [{"season": 2022, "event_id": 1, "entry_id": 6, "position": 1}])
    stage_results = tables["stage_results"].assign(penalty_ms=123_000, position=1)
    final_state = {**tables, "entries": entries, "results": results, "stage_results": stage_results}
    pd.testing.assert_frame_equal(
        car_context(_event_row(surface="gravel"), final_state, car_set), expected
    )


# --- event_outcomes ----------------------------------------------------------------------------

MS = 600_000  # the fastest time on every stage of the outcomes event


def _outcomes_builder() -> EventBuilder:
    """Five normal stages, a Power Stage, a super special and an interrupted stage.

    Car 1 is the fastest everywhere, car 2 retires on stage 3, car 3 is out on stage 4 and rejoins
    for stage 5, car 5 has an incident on stage 2 (25%). Car 4 is a faster Rally2 car.
    """
    builder = EventBuilder()
    for entry_id in (1, 2, 3, 5):
        builder.entry(entry_id, manufacturer="Toyota")
    builder.entry(4, rc1=False)
    for number in range(1, 6):
        builder.stage(number)
    builder.stage(6, stage_type="PowerStage").stage(7, stage_type="SuperSpecialStage")
    builder.stage(8, status="Interrupted")
    for number in range(1, 9):
        builder.time(1, number, MS)
        builder.time(5, number, MS + 6_000 * {1: 1, 2: 25, 3: 3, 4: 4, 5: 5}.get(number, 9))
        builder.time(4, number, MS - 100_000)
    builder.time(2, 1, MS + 6_000).time(2, 2, MS + 12_000)
    builder.time(2, 3, None).time(2, 4, None).time(2, 5, None)
    builder.time(3, 1, MS + 3_000).time(3, 2, MS + 9_000).time(3, 3, MS + 15_000)
    builder.time(3, 4, 2 * MS, source="Rally2").time(3, 5, MS + 9_000)
    return builder.classify(1, 5, 3)


def _outcomes(builder: EventBuilder | None = None) -> pd.DataFrame:
    tables = (builder or _outcomes_builder()).tables()
    return event_outcomes(tables, Replay(tables)).set_index("entry_id")


def test_event_outcomes_columns_dtypes_and_order():
    tables = _outcomes_builder().tables()
    outcomes = event_outcomes(tables, Replay(tables))
    assert list(outcomes.columns) == ["entry_id", *OUTCOME_COLUMNS]
    assert outcomes["entry_id"].tolist() == [1, 2, 3, 5]  # the non-RC1 car 4 is not a car
    assert {c: str(outcomes[c].dtype) for c in OUTCOME_COLUMNS} == {
        c: EXPECTED_NEW_DTYPES[c] for c in OUTCOME_COLUMNS
    }


def test_event_outcomes_clean_car_has_zero_pace_against_the_rc1_field_only():
    # Car 4 is 100 s faster on every stage, but not RC1: the fastest is car 1's time.
    row = _outcomes().loc[1]
    assert row["ever_out"] == 0.0
    assert row["pace_pct"] == pytest.approx(0.0)
    # Stages 1-5 only: no Power Stage, super special or interrupted stage.
    assert row["pace_stages"] == 5


def test_event_outcomes_incident_stage_is_dropped_from_the_mean():
    row = _outcomes().loc[5]
    assert row["ever_out"] == 0.0
    assert row["pace_stages"] == 4  # stage 2 is 25% off the fastest, 21 points above the median 4
    assert row["pace_pct"] == pytest.approx((1 + 3 + 4 + 5) / 4)


def test_event_outcomes_stops_at_the_first_missed_stage_of_a_rejoined_car():
    row = _outcomes().loc[3]
    assert row["ever_out"] == 1.0
    # Stages 1-3 count; stage 4 is a Rally2 penalty time and stage 5 comes after the miss.
    assert row["pace_stages"] == 3
    assert row["pace_pct"] == pytest.approx((0.5 + 1.5 + 2.5) / 3)


def test_event_outcomes_fewer_than_three_stages_gives_missing_pace_but_counts_stages():
    row = _outcomes().loc[2]
    assert row["ever_out"] == 1.0
    assert row["pace_stages"] == 2
    assert pd.isna(row["pace_pct"])


def _paces_builder(**paces_by_car: tuple[float, ...]) -> EventBuilder:
    """Car 1 is the fastest everywhere; the other cars (`car2=...`) have these paces in percent."""
    count = len(next(iter(paces_by_car.values())))
    builder = EventBuilder()
    builder.entry(1)
    for number in range(1, count + 1):
        builder.stage(number).time(1, number, MS)
    cars = [1]
    for name, paces in paces_by_car.items():
        entry_id = int(name.removeprefix("car"))
        builder.entry(entry_id)
        cars.append(entry_id)
        for number, pace in enumerate(paces, start=1):
            builder.time(entry_id, number, round(MS * (1 + pace / 100)))
    return builder.classify(*cars)


def test_event_outcomes_a_slow_but_steady_car_keeps_its_pace():
    row = _outcomes(_paces_builder(car2=(12.0, 12.5, 11.5, 12.0, 12.0))).loc[2]
    assert row["pace_stages"] == 5
    assert row["pace_pct"] == pytest.approx(12.0)


def test_event_outcomes_an_incident_is_measured_against_the_cars_own_median():
    row = _outcomes(_paces_builder(car2=(1.0, 1.0, 15.0, 1.0, 1.0))).loc[2]
    assert row["pace_stages"] == 4
    assert row["pace_pct"] == pytest.approx(1.0)


def test_event_outcomes_boundary_of_the_incident_margin():
    # Median 0: 9.5 points above it counts, 10.5 points above it is an incident.
    row = _outcomes(_paces_builder(car2=(0.0, 0.0, 0.0, 9.5, 10.5))).loc[2]
    assert row["pace_stages"] == 4
    assert row["pace_pct"] == pytest.approx(9.5 / 4)


def test_event_outcomes_the_median_only_uses_the_stages_that_qualify():
    builder = EventBuilder()
    builder.entry(1).entry(2)
    paces = (1.0, 1.0, 1.0, 1.0, 1.0, 40.0, 40.0, 40.0)
    for number, pace in enumerate(paces, start=1):
        # Stages 6-8 are no normal special stages: they are no pace and do not move the median.
        stage_type = "SpecialStage" if number <= 5 else "SuperSpecialStage"
        builder.stage(number, stage_type=stage_type).time(1, number, MS)
        builder.time(2, number, round(MS * (1 + pace / 100)))
    row = _outcomes(builder.classify(1, 2)).loc[2]
    assert row["pace_stages"] == 5
    assert row["pace_pct"] == pytest.approx(1.0)


def test_event_outcomes_fewer_than_three_stages_after_dropping_incidents_gives_missing_pace():
    # Median 15.5: the two 30% stages are 14.5 points above it and go, two stages are left.
    row = _outcomes(_paces_builder(car2=(0.0, 1.0, 30.0, 31.0))).loc[2]
    assert row["pace_stages"] == 2
    assert pd.isna(row["pace_pct"])
    assert row["ever_out"] == 0.0


def test_event_outcomes_non_default_times_are_not_pace_and_do_not_count_as_out():
    builder = EventBuilder()
    builder.entry(1).entry(2)
    for number in range(1, 5):
        builder.stage(number).time(1, number, MS)
    builder.time(2, 1, MS + 6_000).time(2, 2, MS + 6_000, source="Notional")
    builder.time(2, 3, MS + 6_000).time(2, 4, MS + 6_000)
    row = _outcomes(builder.classify(1, 2)).loc[2]
    assert row["ever_out"] == 0.0  # a notional time is a car that is still running
    assert row["pace_stages"] == 3


def test_event_outcomes_is_the_same_whichever_replay_is_used():
    tables = _outcomes_builder().tables()
    first = event_outcomes(tables, Replay(tables))
    pd.testing.assert_frame_equal(event_outcomes(tables, Replay(tables)), first)


# --- event_cars and live_cars ------------------------------------------------------------------


def _car_tables() -> dict[str, pd.DataFrame]:
    builder = _outcomes_builder()
    return builder.start_list(1, 5, 3, 2, 1).tables()


def test_event_cars_has_the_car_columns_dtypes_and_order():
    tables = _car_tables()
    cars = event_cars(_event_row(surface="gravel"), tables)
    assert list(cars.columns) == list(CAR_COLUMNS)
    assert cars["entry_id"].tolist() == [1, 2, 3, 5]
    assert cars["road_order"].tolist() == [4, 3, 2, 1]
    assert cars["manufacturer"].tolist() == ["Toyota"] * 4
    assert cars["surface"].tolist() == ["gravel"] * 4
    assert cars["era"].tolist() == ["rally1"] * 4
    assert isinstance(cars.index, pd.RangeIndex)
    for column, dtype in EXPECTED_NEW_DTYPES.items():
        assert str(cars[column].dtype) == dtype
    assert str(cars["start_date"].dtype) == "datetime64[ms]"
    assert str(cars["entry_list_order"].dtype) == "Int64"


def test_event_cars_frame_part_equals_the_event_frame_and_a_given_replay_changes_nothing():
    tables = _car_tables()
    row = _event_row()
    cars = event_cars(row, tables)
    pd.testing.assert_frame_equal(cars[list(MODE_A_COLUMNS)], event_frame(row, tables))
    pd.testing.assert_frame_equal(event_cars(row, tables, Replay(tables)), cars)
    outcomes = event_outcomes(tables, Replay(tables))
    pd.testing.assert_frame_equal(
        cars[["entry_id", *OUTCOME_COLUMNS]], outcomes, check_index_type=False
    )


def test_live_cars_has_pre_event_columns_and_context_but_no_labels_or_outcomes():
    tables = _car_tables()
    row = _event_row(surface="gravel")
    car_set = Replay(tables).car_set
    live = live_cars(row, tables, _cars(5, 3, 1, 2))
    assert list(live.columns) == [*PRE_EVENT_FRAME_COLUMNS, *CONTEXT_COLUMNS]
    assert not set(live.columns) & {*LABEL_COLUMNS, *OUTCOME_COLUMNS}
    assert live["entry_id"].tolist() == [1, 2, 3, 5]
    cars = event_cars(row, tables)
    pd.testing.assert_frame_equal(live, cars[list(live.columns)])
    assert car_set.tolist() == live["entry_id"].tolist()


def test_live_cars_can_be_stacked_under_the_finished_events():
    tables = _car_tables()
    finished = event_cars(_event_row(), tables)
    live = live_cars(_event_row(season=2023, event_id=2), tables, _cars(1, 2, 3, 5))
    stacked = pd.concat([finished, live], ignore_index=True)
    assert stacked.loc[4:, list(LABEL_COLUMNS) + list(OUTCOME_COLUMNS)].isna().all().all()
    assert list(stacked.columns) == list(CAR_COLUMNS)


# --- load_feature_inputs -----------------------------------------------------------------------


def test_load_feature_inputs_events_and_cars_on_synthetic_tables(tmp_path):
    write_synthetic_tables(tmp_path)
    loaded = load_feature_inputs(tmp_path)

    events = loaded.events
    assert list(events.columns) == ["season", "round", "event_id", "name", "start_date"]
    assert events["event_id"].tolist() == [1, 2, 3, 4]  # event 5 has no data
    assert events["name"].tolist() == ["Rally 1", "Rally 2", "Rally 3", "Rally 4"]
    assert {c: str(events[c].dtype) for c in events.columns} == {
        "season": "int64",
        "round": "int64",
        "event_id": "int64",
        "name": "str",
        "start_date": "datetime64[ms]",
    }
    assert events["start_date"].is_monotonic_increasing

    cars = loaded.cars
    assert list(cars.columns) == list(CAR_COLUMNS)
    assert isinstance(cars.index, pd.RangeIndex)
    assert len(cars) == 12
    assert cars["event_id"].tolist() == [e for e in (1, 2, 3, 4) for _ in range(3)]
    assert cars.groupby("event_id")["entry_id"].apply(list).tolist() == [[1, 2, 3]] * 4
    assert cars["era"].tolist() == ["rally1"] * 6 + ["rally1"] * 6
    surface = cars.groupby("event_id")["surface"].first().to_dict()
    assert surface == {1: "gravel", 2: "snow", 3: "gravel", 4: "snow"}
    assert cars["road_order"].isna().all()  # no start lists stored
    assert cars["manufacturer"].isna().all()
    # Event 4 has no shakedown rows, the others do.
    shakedown_missing = cars.groupby("event_id")["best_shakedown_ms"].apply(
        lambda s: s.isna().all()
    )
    assert shakedown_missing.to_dict() == {1: False, 2: False, 3: False, 4: True}
    assert (cars["pace_stages"] == 3).all()
    assert cars["pace_pct"].notna().all()
    assert (cars["ever_out"] == 0.0).all()


def test_load_feature_inputs_frame_part_equals_the_backtest_frames(tmp_path):
    write_synthetic_tables(tmp_path)
    frames = [event.mode_a for event in backtest.load_event_frames(tmp_path, cutoffs=False)]
    expected = pd.concat(frames, ignore_index=True)
    cars = load_feature_inputs(tmp_path).cars
    pd.testing.assert_frame_equal(cars[list(MODE_A_COLUMNS)], expected)


def test_load_feature_inputs_sorts_by_start_date_even_when_ids_and_seasons_disagree(tmp_path):
    late = EventBuilder(season=2022, event_id=1)
    early = EventBuilder(season=2022, event_id=2)
    rows = []
    for builder, start in ((late, "2022-06-01"), (early, "2022-03-01")):
        for entry_id in (3, 1, 2):
            builder.entry(entry_id, manufacturer="Toyota" if entry_id == 1 else None)
        builder.stage(1).stage(2)
        for entry_id in (1, 2, 3):
            builder.times(entry_id, {1: MS + entry_id, 2: MS + 2 * entry_id})
        builder.start_list(1, 2, 3, 1).classify(1, 2, 3)
        store.write_event_tables(tmp_path, 2022, builder.event_id, builder.tables())
        rows.append(
            {
                "season": 2022,
                "event_id": builder.event_id,
                "round": 1 if builder is early else 2,
                "name": f"Rally {builder.event_id}",
                "country_iso3": "FIN",
                "start_date": start,
                "has_data": True,
            }
        )
    store.write_calendar(tmp_path, 2022, frame("events", rows))
    loaded = load_feature_inputs(tmp_path)
    assert loaded.events["event_id"].tolist() == [2, 1]
    assert loaded.cars["event_id"].tolist() == [2, 2, 2, 1, 1, 1]
    assert loaded.cars["entry_id"].tolist() == [1, 2, 3, 1, 2, 3]
    assert loaded.cars["road_order"].tolist() == [3, 1, 2, 3, 1, 2]
    assert loaded.cars["manufacturer"].tolist()[:1] == ["Toyota"]
    assert loaded.cars["surface"].isna().all()  # the calendar row has no surface


def test_load_feature_inputs_names_the_event_when_it_cannot_be_replayed(tmp_path):
    builder = EventBuilder(season=2022, event_id=1)
    # Only a Rally2 car has a stage time: the event has no stage with RC1 times.
    builder.entry(1).entry(2, rc1=False).stage(1).time(1, 1, None).time(2, 1, MS).classify(1)
    store.write_event_tables(tmp_path, 2022, 1, builder.tables())
    row = {
        "season": 2022,
        "event_id": 1,
        "round": 1,
        "name": "Rally 1",
        "country_iso3": "FIN",
        "start_date": "2022-03-01",
        "has_data": True,
    }
    store.write_calendar(tmp_path, 2022, frame("events", [row]))
    with pytest.raises(ValueError, match=r"2022 Rally 1 \(event 1\): The event has no stage"):
        load_feature_inputs(tmp_path)


def test_load_feature_inputs_without_a_stored_event_gives_empty_frames(tmp_path):
    row = {
        "season": 2023,
        "event_id": 5,
        "round": 3,
        "name": "Rally 5",
        "country_iso3": "ESP",
        "start_date": "2023-09-01",
        "has_data": False,
    }
    store.write_calendar(tmp_path, 2023, frame("events", [row]))
    loaded = load_feature_inputs(tmp_path)
    assert loaded.events.empty
    assert list(loaded.events.columns) == ["season", "round", "event_id", "name", "start_date"]
    assert str(loaded.events["start_date"].dtype) == "datetime64[ms]"
    assert loaded.cars.empty
    assert list(loaded.cars.columns) == list(CAR_COLUMNS)
    assert str(loaded.cars["road_order"].dtype) == "Int64"
    assert str(loaded.cars["start_date"].dtype) == "datetime64[ms]"
    assert np.dtype(loaded.cars["pace_stages"].dtype) == np.dtype("int64")
