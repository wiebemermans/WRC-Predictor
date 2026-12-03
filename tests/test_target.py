"""Tests of the target: the final RC1 order and the points per car."""

import pandas as pd
import pytest
from event_builder import EventBuilder

from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.evaluation.target import POINTS, POWER_STAGE_POINTS, TARGET_COLUMNS, final_order

MIN = 60_000


def labels_of(builder: EventBuilder) -> pd.DataFrame:
    return final_order(builder.tables()).set_index("entry_id")


def test_classified_cars_first_in_the_order_of_the_results():
    builder = EventBuilder().entry(1).entry(2).entry(3).entry(9, rc1=False)
    builder.stage(1).times(1, {1: MIN}).times(2, {1: 2 * MIN}).times(3, {1: 3 * MIN})
    builder.times(9, {1: MIN})
    # The results decide, not the times (late penalties appear only in the results).
    builder.classify(9, 3, 1, 2)
    labels = labels_of(builder)

    assert list(labels.index) == [1, 2, 3]  # sorted by entry_id, non-RC1 car left out
    assert labels["classified_rank"].tolist() == [2, 3, 1]
    assert labels["final_rank"].tolist() == [2, 3, 1]
    assert labels["classified"].all()


def test_non_classified_cars_by_last_running_stage_then_total_then_driver():
    builder = EventBuilder()
    builder.entry(1).entry(2).entry(3, driver_id=300).entry(4, driver_id=200).entry(5)
    builder.stage(1).stage(2).stage(3)
    builder.times(1, {1: MIN, 2: MIN, 3: MIN})
    builder.times(2, {1: MIN, 2: MIN, 3: 2 * MIN})  # ran to the end but not classified
    builder.times(3, {1: MIN, 2: MIN}).time(3, 3, None)  # out after stage 2
    builder.times(4, {1: MIN, 2: MIN}).time(4, 3, None)  # same stage and total: driver_id
    builder.times(5, {1: MIN}).time(5, 2, None)  # out after stage 1
    builder.classify(1)
    labels = labels_of(builder)

    assert labels["classified"].tolist() == [True, False, False, False, False]
    assert labels["classified_rank"].isna().tolist() == [False, True, True, True, True]
    assert labels["final_rank"].to_dict() == {1: 1, 2: 2, 4: 3, 3: 4, 5: 5}


def test_rejoined_car_is_classified_where_the_results_put_it():
    builder = EventBuilder().entry(1).entry(2).entry(3)
    builder.stage(1).stage(2).stage(3, leg=2)
    builder.times(1, {1: MIN, 2: MIN, 3: MIN}).times(2, {1: MIN, 2: MIN, 3: MIN})
    builder.times(3, {1: MIN, 3: MIN}).time(3, 2, 11 * MIN, source="Rally2")
    builder.classify(1, 2, 3)

    assert labels_of(builder)["final_rank"].tolist() == [1, 2, 3]


def test_classified_rc1_car_outside_the_car_set_is_an_error():
    builder = EventBuilder().entry(1).entry(2).stage(1).times(1, {1: MIN})
    builder.classify(1, 2)  # entry 2 has no row on the first stage
    with pytest.raises(ValueError, match=r"\[2\] did not start the first stage"):
        final_order(builder.tables())


def points_event(classified: int, power_stage: dict[int, tuple[int | None, str]]) -> EventBuilder:
    """Cars 1..12 drive stage 1; `power_stage` maps car to its Power Stage time and source."""
    builder = EventBuilder()
    for entry_id in range(1, 13):
        builder.entry(entry_id)
    builder.stage(1).stage(2, stage_type="PowerStage")
    for entry_id in range(1, 13):
        builder.time(entry_id, 1, MIN + entry_id * 1_000)
        elapsed, source = power_stage.get(entry_id, (None, "Default"))
        builder.time(entry_id, 2, elapsed, source=source)
    return builder.classify(*range(1, classified + 1))


def test_points_for_the_final_order_without_power_stage_times():
    labels = labels_of(points_event(classified=12, power_stage={}))

    assert labels["points"].tolist() == [*POINTS, 0, 0]


def test_power_stage_points_for_the_five_fastest_classified_default_times():
    power_stage = {
        12: (MIN, "Default"),  # fastest, classified 12th: 0 + 5
        11: (MIN + 100, "Assessed"),  # not a driven time: no bonus
        10: (MIN + 200, "Default"),  # 1 + 4
        2: (MIN + 300, "Default"),  # 18 + 3
        3: (MIN + 300, "Default"),  # same time: driver_id 103 after 102, 15 + 2
        1: (MIN + 400, "Default"),  # 25 + 1
        4: (MIN + 500, "Default"),  # sixth: no bonus
    }
    labels = labels_of(points_event(classified=12, power_stage=power_stage))

    assert labels["points"].to_dict() == {
        1: 26,
        2: 21,
        3: 17,
        4: 12,
        5: 10,
        6: 8,
        7: 6,
        8: 4,
        9: 2,
        10: 5,
        11: 0,
        12: 5,
    }


def test_non_classified_car_gets_no_power_stage_points():
    labels = labels_of(points_event(classified=3, power_stage={5: (MIN, "Default")}))

    assert labels.loc[5, "points"] == 0
    assert labels.loc[1, "points"] == 25


def test_power_stage_points_table():
    assert POWER_STAGE_POINTS == (5, 4, 3, 2, 1)
    assert POINTS[:3] == (25, 18, 15) and len(POINTS) == 10


def test_event_without_power_stage_has_only_final_points():
    builder = EventBuilder().entry(1).entry(2).stage(1).times(1, {1: MIN}).times(2, {1: MIN})
    builder.classify(2, 1)

    assert labels_of(builder)["points"].to_dict() == {1: 18, 2: 25}


def test_two_power_stages_is_an_error():
    builder = EventBuilder().entry(1).stage(1, stage_type="PowerStage")
    builder.stage(2, stage_type="PowerStage").times(1, {1: MIN, 2: MIN}).classify(1)
    with pytest.raises(ValueError, match="2 Power Stages"):
        final_order(builder.tables())


def test_columns_dtypes_and_the_replay_argument():
    tables = points_event(classified=8, power_stage={1: (MIN, "Default")}).tables()
    labels = final_order(tables)

    assert list(labels.columns) == ["entry_id", *TARGET_COLUMNS]
    assert {column: str(dtype) for column, dtype in labels.dtypes.items()} == {
        "entry_id": "int64",
        "classified": "bool",
        "classified_rank": "Int64",
        "final_rank": "int64",
        "points": "int64",
    }
    assert sorted(labels["final_rank"]) == list(range(1, 13))
    pd.testing.assert_frame_equal(final_order(tables, Replay(tables)), labels)
