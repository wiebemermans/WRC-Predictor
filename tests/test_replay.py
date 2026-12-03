"""Tests of the stage cut-off replay: driving order, cut-offs, car set, penalty times and state.

The most important test is the leakage test: for every cut-off k, changing, deleting or adding
anything after stage k (stage times, overall classifications, stage statuses, the final results
and the final entry statuses) must not change the state after stage k.
"""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from conftest import FakeClock, FixtureTransport
from event_builder import EventBuilder, changed_after, frame, leakage_event

from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcClient
from wrc_predictor.data.fetch import fetch_event
from wrc_predictor.evaluation.replay import (
    DRIVEN,
    MISSED,
    STATE_COLUMNS,
    SUBSTITUTED,
    Replay,
    classify_times,
    cutoffs,
    ordered_stages,
    starters,
    state_after,
)

MIN = 60_000  # one minute in ms


def by_entry(state: pd.DataFrame) -> pd.DataFrame:
    return state.set_index("entry_id")


# ------------------------------------------------------------------ driving order and cut-offs


def test_driving_order_is_leg_then_stage_number():
    # As in 2020 Rally Sweden: the stage numbers are not chronological, the legs are.
    builder = EventBuilder().entry(1)
    builder.stage(5, leg=1).stage(6, leg=1).stage(3, leg=2).stage(4, leg=3)
    builder.times(1, {5: MIN, 6: MIN, 3: MIN, 4: MIN})
    stages = ordered_stages(builder.tables()["stages"])

    assert stages["number"].tolist() == [5, 6, 3, 4]
    assert stages["stage_index"].tolist() == [1, 2, 3, 4]


def test_state_follows_driving_order_not_stage_number():
    builder = EventBuilder().entry(1).entry(2)
    builder.stage(2, leg=1).stage(1, leg=2)
    builder.times(1, {2: MIN, 1: 5 * MIN}).times(2, {2: 2 * MIN, 1: MIN})
    state = by_entry(state_after(builder.tables(), 1))  # after stage number 2, the first one

    assert state.loc[1, "total_ms"] == MIN
    assert state.loc[2, "total_ms"] == 2 * MIN
    assert state.loc[1, "current_position"] == 1


def test_cancelled_stage_without_times_is_not_a_cutoff():
    builder = EventBuilder().entry(1).entry(2)
    builder.stage(1).stage(2, status="Cancelled").stage(3)
    builder.times(1, {1: MIN, 3: MIN}).times(2, {1: MIN + 1000, 3: MIN})
    builder.time(1, 2, None, status="Running").time(2, 2, None, status="ToRun")
    tables = builder.tables()

    assert cutoffs(tables) == [1, 3]
    # The state after the cancelled stage equals the state after the stage before it.
    pd.testing.assert_frame_equal(state_after(tables, 2), state_after(tables, 1))
    assert state_after(tables, 2)["running"].all()


def test_stage_with_only_non_rc1_times_is_not_a_cutoff():
    builder = EventBuilder().entry(1).entry(9, rc1=False)
    builder.stage(1).stage(2).times(1, {1: MIN}).times(9, {1: MIN, 2: MIN})

    assert cutoffs(builder.tables()) == [1]


# ------------------------------------------------------------------ car set


def test_car_set_is_rc1_cars_that_started_the_first_stage_with_times():
    builder = EventBuilder()
    for entry_id in (1, 2, 3, 4):
        builder.entry(entry_id)
    builder.entry(9, rc1=False)
    builder.stage(1, status="Cancelled").stage(2).stage(3)
    builder.times(1, {2: MIN, 3: MIN}).times(9, {2: MIN, 3: MIN})
    builder.time(2, 2, MIN + 500).time(2, 3, None)  # starts, then retires
    builder.time(3, 2, None, status="DNS").time(3, 3, None, status="DNS")  # DNS from the start
    # Entry 4 is a non-starter without any stage-time row.
    builder.entry(5).time(5, 2, None, status="DNF")  # started, out for good on that stage
    tables = builder.tables()

    assert starters(tables).tolist() == [1, 2, 5]
    state = by_entry(state_after(tables, 3))
    assert sorted(state.index) == [1, 2, 5]
    assert not state.loc[5, "running"] and pd.isna(state.loc[5, "last_running_index"])
    assert pd.isna(state.loc[5, "total_ms"]) and state.loc[5, "current_position"] == 3


def test_car_that_rejoins_after_going_out_on_the_first_stage_is_out_at_first():
    # Its (penalty) time on the first stage is entered only once it rejoins, so it is in the car
    # set because it started, and out after that stage.
    builder = EventBuilder().entry(1).entry(2).stage(1).stage(2, leg=2)
    builder.times(1, {1: MIN, 2: MIN}).time(2, 1, MIN + 600_000, source="Rally2")
    builder.time(2, 2, MIN)
    tables = builder.tables()

    assert starters(tables).tolist() == [1, 2]
    assert not by_entry(state_after(tables, 1)).loc[2, "running"]
    assert by_entry(state_after(tables, 2)).loc[2, "rejoined"]


def test_event_without_rc1_times_is_an_error():
    builder = EventBuilder().entry(1).stage(1).time(1, 1, None, status="DNS")
    with pytest.raises(ValueError, match="no stage with RC1 times"):
        Replay(builder.tables())


# ------------------------------------------------------------------ classifying stage times


def times_on_one_stage(stage_status: str, rows: list[tuple[int | None, str]]) -> pd.DataFrame:
    """Stage-time rows of one stage: the first row is the fastest Default time."""
    return pd.DataFrame(
        {
            "stage_id": 1001,
            "entry_id": range(1, len(rows) + 2),
            "elapsed_ms": pd.array([MIN, *(elapsed for elapsed, _ in rows)], dtype="Int64"),
            "source": ["Default", *(source for _, source in rows)],
            "stage_status": stage_status,
        }
    )


@pytest.mark.parametrize(
    ("stage_status", "elapsed", "source", "expected"),
    [
        ("Completed", MIN + 5_000, "Default", DRIVEN),
        ("Completed", MIN + 30 * MIN, "Default", DRIVEN),  # a slow driven time is still driven
        ("Completed", None, "Default", MISSED),  # DNS or DNF
        ("Completed", MIN + 20_000, "Notional", SUBSTITUTED),
        ("Completed", MIN + 20_000, "Assessed", SUBSTITUTED),
        ("Completed", MIN + 299_999, "Assessed", SUBSTITUTED),
        ("Completed", MIN + 300_000, "Assessed", MISSED),  # 5 minutes slower: a penalty time
        ("Completed", MIN + 600_000, "Assessed", MISSED),
        ("Completed", MIN + 600_000, "Notional", MISSED),
        ("Completed", MIN + 1_000, "Rally2", MISSED),  # Rally2 is always a penalty
        ("Interrupted", MIN + 20_000, "Notional", SUBSTITUTED),
        ("Interrupted", MIN + 6 * MIN, "Assessed", SUBSTITUTED),  # estimated, car keeps running
        ("Interrupted", MIN + 420_000, "Assessed", MISSED),  # exact + 7 min formula (2018-19)
        ("Interrupted", MIN + 600_000, "Assessed", MISSED),  # exact + 10 min formula
        ("Interrupted", MIN + 600_000, "Rally2", MISSED),
        ("Interrupted", None, "Assessed", MISSED),
    ],
)
def test_classify_times(stage_status, elapsed, source, expected):
    kinds = classify_times(times_on_one_stage(stage_status, [(elapsed, source)]))

    assert kinds.tolist() == [DRIVEN, expected]


def test_classify_times_uses_the_fastest_time_of_any_source():
    # A stage where every time is assessed (2022 Rally Japan SS16): nobody is missed.
    assessed = [(MIN + 10_000, "Assessed"), (MIN + 40_000, "Assessed")]
    times = times_on_one_stage("Completed", assessed)
    times["source"] = "Assessed"

    assert classify_times(times).tolist() == [SUBSTITUTED] * 3


# ------------------------------------------------------------------ state after stage k


def rejoin_event() -> EventBuilder:
    """Car 3 crashes on stage 3, rejoins on stage 5; its penalty times are entered afterwards."""
    builder = EventBuilder().entry(1).entry(2).entry(3)
    for number in (1, 2, 3, 4, 5):
        builder.stage(number, leg=1 if number <= 3 else 2)
    builder.times(1, {n: 10 * MIN for n in (1, 2, 3, 4, 5)})
    builder.times(2, {n: 10 * MIN + 2_000 for n in (1, 2, 3, 4, 5)})
    builder.times(3, {1: 10 * MIN - 5_000, 2: 10 * MIN - 5_000, 5: 10 * MIN})
    builder.time(3, 3, 20 * MIN, source="Rally2").time(3, 4, 20 * MIN, source="Assessed")
    return builder


def test_car_with_later_penalty_times_is_out_until_it_rejoins():
    tables = rejoin_event().tables()

    after_2 = by_entry(state_after(tables, 2))
    assert after_2.loc[3, "running"] and after_2.loc[3, "current_position"] == 1

    for k in (3, 4):
        state = by_entry(state_after(tables, k))
        assert not state.loc[3, "running"]
        assert state.loc[3, "last_running_index"] == 2
        assert state.loc[3, "stages_missed"] == k - 2
        # Its total stops at stage 2: the penalty times of stages 3-4 are still the future.
        assert state.loc[3, "total_ms"] == 2 * (10 * MIN - 5_000)
        assert state.loc[3, "current_position"] == 3
        assert pd.isna(state.loc[3, "gap_to_leader_ms"])

    after_5 = by_entry(state_after(tables, 5))
    assert after_5.loc[3, "running"] and after_5.loc[3, "rejoined"]
    assert after_5.loc[3, "stages_missed"] == 2
    # Once it has rejoined, the penalty times of the stages it missed count.
    assert after_5.loc[3, "total_ms"] == 2 * (10 * MIN - 5_000) + 2 * 20 * MIN + 10 * MIN
    assert after_5.loc[3, "current_position"] == 3
    assert not after_5.loc[1, "rejoined"]


def test_cars_that_are_out_rank_by_last_running_stage_then_total():
    builder = EventBuilder()
    for entry_id in (1, 2, 3, 4):
        builder.entry(entry_id)
    builder.stage(1).stage(2).stage(3)
    builder.times(1, {1: 5 * MIN, 2: 5 * MIN, 3: 5 * MIN})
    builder.times(2, {1: MIN}).time(2, 2, None)  # out after stage 1, fastest so far
    builder.times(3, {1: 2 * MIN, 2: 2 * MIN}).time(3, 3, None)  # out after stage 2
    builder.times(4, {1: 3 * MIN, 2: 3 * MIN})  # out after stage 2, slower; no row on stage 3
    state = state_after(builder.tables(), 3)

    assert state["entry_id"].tolist() == [1, 3, 4, 2]
    assert state["current_position"].tolist() == [1, 2, 3, 4]
    assert state["running"].tolist() == [True, False, False, False]
    assert state["last_running_index"].tolist() == [3, 2, 2, 1]


def test_total_adds_penalties_and_rounds_down_like_the_api():
    builder = EventBuilder().entry(1).entry(2)
    builder.stage(1).stage(2, stage_type="PowerStage")
    builder.times(1, {1: 10 * MIN, 2: 5 * MIN + 1_299}).times(2, {1: 10 * MIN, 2: 5 * MIN})
    builder.penalty(1, 2, 10_000)
    tables = builder.tables()

    after_1 = by_entry(state_after(tables, 1))
    assert after_1.loc[1, "penalty_ms"] == 0
    after_2 = by_entry(state_after(tables, 2))
    # 15:01.299 rounds down to 15:01.200; the 10 s penalty from the classification is added.
    assert after_2.loc[1, "total_ms"] == 15 * MIN + 1_200 + 10_000
    assert after_2.loc[1, "penalty_ms"] == 10_000
    assert (
        after_2.loc[1, "total_ms"]
        == tables["stage_results"].set_index(["stage_id", "entry_id"]).loc[(1002, 1), "total_ms"]
    )
    assert after_2.loc[2, "current_position"] == 1


def test_equal_totals_use_the_official_position_then_driver_id():
    builder = EventBuilder().entry(1, driver_id=200).entry(2, driver_id=100)
    builder.stage(1).times(1, {1: MIN}).times(2, {1: MIN})
    tables = builder.tables()
    # The builder ranks equal totals by entry_id: entry 1 is officially ahead.
    assert state_after(tables, 1)["entry_id"].tolist() == [1, 2]

    without_classification = {**tables, "stage_results": frame("stage_results", [])}
    assert state_after(without_classification, 1)["entry_id"].tolist() == [2, 1]


def test_gaps_for_running_cars_only():
    builder = EventBuilder().entry(1).entry(2).entry(3).entry(4)
    builder.stage(1).stage(2)
    builder.times(1, {1: MIN, 2: MIN}).times(2, {1: MIN + 3_000, 2: MIN})
    builder.times(3, {1: MIN + 4_000, 2: MIN + 4_000}).times(4, {1: MIN}).time(4, 2, None)
    state = by_entry(state_after(builder.tables(), 2))

    assert state.loc[1, "gap_to_leader_ms"] == 0 and pd.isna(state.loc[1, "gap_to_ahead_ms"])
    assert state.loc[2, "gap_to_leader_ms"] == 3_000 and state.loc[2, "gap_to_ahead_ms"] == 3_000
    assert state.loc[3, "gap_to_leader_ms"] == 8_000 and state.loc[3, "gap_to_ahead_ms"] == 5_000
    assert pd.isna(state.loc[4, "gap_to_leader_ms"]) and pd.isna(state.loc[4, "gap_to_ahead_ms"])


def test_substitute_time_on_an_interrupted_stage_keeps_the_car_running():
    builder = EventBuilder().entry(1).entry(2)
    builder.stage(1).stage(2, status="Interrupted")
    builder.times(1, {1: MIN, 2: MIN}).times(2, {1: MIN})
    builder.time(2, 2, MIN + 8 * MIN, source="Assessed")  # large, but not the penalty formula
    state = by_entry(state_after(builder.tables(), 2))

    assert state.loc[2, "running"] and not state.loc[2, "rejoined"]
    assert state.loc[2, "total_ms"] == MIN + 9 * MIN


def test_state_columns_and_dtypes():
    state = state_after(rejoin_event().tables(), 4)

    assert list(state.columns) == ["entry_id", "driver_id", *STATE_COLUMNS]
    assert state["current_position"].tolist() == list(range(1, len(state) + 1))
    assert {column: str(dtype) for column, dtype in state.dtypes.items()} == {
        "entry_id": "int64",
        "driver_id": "int64",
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


def test_replay_object_matches_the_module_function():
    tables = rejoin_event().tables()
    replay = Replay(tables)
    for k in replay.cutoffs:
        pd.testing.assert_frame_equal(replay.state_after(k), state_after(tables, k))


@pytest.mark.parametrize("k", [0, 6])
def test_stage_index_outside_the_itinerary_is_an_error(k):
    with pytest.raises(ValueError, match="outside"):
        state_after(rejoin_event().tables(), k)


def test_stage_index_before_the_first_stage_with_times_is_an_error():
    builder = EventBuilder().entry(1).stage(1, status="Cancelled").stage(2).times(1, {2: MIN})
    with pytest.raises(ValueError, match="No stage with RC1 times up to"):
        state_after(builder.tables(), 1)


# ------------------------------------------------------------------ leakage


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_changing_anything_after_stage_k_does_not_change_the_state_at_k(k):
    tables = leakage_event().tables()
    changed = changed_after(tables, k)

    pd.testing.assert_frame_equal(state_after(changed, k), state_after(tables, k))


@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_the_leakage_change_is_visible_at_the_next_cutoff(k):
    # Sanity check of the test above: the same change does alter the state after the next stage.
    tables = leakage_event().tables()
    following = Replay(tables).cutoffs
    next_k = following[following.index(k) + 1]
    changed = changed_after(tables, k)

    assert not state_after(changed, next_k).equals(state_after(tables, next_k))


def test_leakage_event_states_are_as_designed():
    tables = leakage_event().tables()

    after_4 = by_entry(state_after(tables, 4))
    assert not after_4.loc[3, "running"]  # retired on stage 4
    assert not after_4.loc[4, "running"]  # out (penalty time), will rejoin on stage 6
    assert after_4.loc[2, "running"]  # notional time on the interrupted stage 2
    assert after_4.loc[5, "penalty_ms"] == 10_000

    after_6 = by_entry(state_after(tables, 6))
    assert after_6.loc[4, "rejoined"] and after_6.loc[6, "rejoined"]
    assert not after_6.loc[3, "running"]
    assert 7 not in after_6.index and 9 not in after_6.index


# ------------------------------------------------------------------ the recorded fixture


FIXTURE_API = Path(__file__).parent / "fixtures" / "api"
FINAL = datetime(2026, 12, 2, 12, tzinfo=UTC)


@pytest.fixture(scope="module")
def japan(tmp_path_factory) -> dict[str, pd.DataFrame]:
    """The trimmed recording of 2022 Rally Japan, parsed by the real pipeline."""
    clock = FakeClock(FINAL)
    client = WrcClient(
        RawCache(tmp_path_factory.mktemp("raw")),
        transport=FixtureTransport(FIXTURE_API),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        now=clock.now,
    )
    return dict(fetch_event(client, 212, now=FINAL).tables)


def test_fixture_cutoffs_and_car_set(japan):
    replay = Replay(japan)

    # Kept stages SS1, SS2, SS13 (cancelled), SS16 and SS19: the cancelled stage is no cut-off.
    assert replay.cutoffs == [1, 2, 4, 5]
    # 11 RC1 entries, two of them non-starters (36720 and 36721).
    assert replay.car_set.tolist() == list(range(36711, 36720))


def test_fixture_states(japan):
    replay = Replay(japan)
    sordo, greensmith, rovanpera = 36718, 36719, 36711

    after_1 = by_entry(replay.state_after(1))
    assert after_1["running"].all()
    official = japan["stage_results"].query("stage_id == 4057").set_index("entry_id")
    assert (after_1["total_ms"] == official["total_ms"].reindex(after_1.index)).all()

    after_2 = by_entry(replay.state_after(2))
    assert not after_2.loc[sordo, "running"]  # retired on SS2
    assert after_2.loc[sordo, "current_position"] == len(after_2)
    assert after_2.loc[greensmith, "running"]  # assessed time on the interrupted SS2

    after_5 = by_entry(replay.state_after(5))
    assert after_5["running"].sum() == 8  # everyone but Sordo; SS16 was assessed for all
    assert after_5.loc[rovanpera, "penalty_ms"] == 100_000
