"""The mode B features: their values by hand, and the leakage tests at every cut-off."""

import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, changed_after, leakage_event

from wrc_predictor.evaluation.frames import CUTOFF_FRAME_COLUMNS, cutoff_frame, event_frame
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.features import cutoff
from wrc_predictor.features.cutoff import (
    CUTOFF_FEATURE_GROUPS,
    CutoffFeatures,
    cutoff_feature_columns,
)

EVENT = {
    "season": 2022,
    "round": 1,
    "event_id": 1,
    "start_date": pd.Timestamp("2022-05-01"),
    "country_iso3": "FIN",
}
FEATURES = cutoff_feature_columns()


def features_at(tables: dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """The cut-off frame at k with the features, by entry id; mode A predicted the entry order."""
    replay = Replay(tables)
    frame = cutoff_frame(event_frame(EVENT, tables, replay), replay, k)
    rank = pd.Series(range(1, len(replay.car_set) + 1), index=replay.car_set)
    return CutoffFeatures(tables, replay, rank).add_to(frame).set_index("entry_id")


def three_cars(*distances: float) -> EventBuilder:
    builder = EventBuilder()
    for car in (1, 2, 3):
        builder.entry(car)
    for number, distance in enumerate(distances, start=1):
        builder.stage(number, distance_km=distance)
    return builder.classify(1, 2, 3)


# ------------------------------------------------------------------ values


def test_the_columns_come_in_the_fixed_order_of_the_groups():
    assert cutoff_feature_columns(("mode_a", "position")) == [
        *CUTOFF_FEATURE_GROUPS["position"],
        *CUTOFF_FEATURE_GROUPS["mode_a"],
    ]
    assert len(FEATURES) == len(set(FEATURES)) == 18
    with pytest.raises(ValueError, match="Unknown mode B feature groups: \\['nope'\\]"):
        cutoff_feature_columns(("position", "nope"))


def test_places_and_the_remaining_share_and_their_products():
    builder = three_cars(10, 10, 20)
    builder.times(1, {1: 62_000, 2: 60_000, 3: 60_000})
    builder.times(2, {1: 60_000, 2: 60_000, 3: 60_000})
    builder.times(3, {1: 61_000, 2: 60_000, 3: 60_000})
    after = features_at(builder.tables(), 1)

    assert after["current_pct"].to_dict() == {1: 1.0, 2: 0.0, 3: 0.5}
    assert after["mode_a_pct"].to_dict() == {1: 0.0, 2: 0.5, 3: 1.0}
    assert (after["remaining_share"] == 0.75).all()  # 30 of the 40 km
    assert after["current_pct_x_remaining"].to_dict() == {1: 0.75, 2: 0.0, 3: 0.375}
    assert after["mode_a_pct_x_remaining"].to_dict() == {1: 0.0, 2: 0.375, 3: 0.75}


def test_gaps_are_per_remaining_km_and_capped():
    builder = three_cars(10, 10, 10)
    builder.times(1, {1: 60_000, 2: 60_000, 3: 60_000})
    builder.times(2, {1: 65_000, 2: 60_000, 3: 60_000})
    builder.times(3, {1: 95_000, 2: 60_000, 3: 60_000})
    after = features_at(builder.tables(), 1)  # 20 km to go

    assert after["gap_leader_per_km"].to_dict() == {1: 0.0, 2: 0.25, 3: 1.0}  # 35 s is capped
    assert after["gap_ahead_per_km"].to_dict() == {1: 0.0, 2: 0.25, 3: 1.0}
    assert after["gap_behind_per_km"].to_dict() == {1: 0.25, 2: 1.0, 3: 1.0}  # nobody behind 3


def test_after_the_last_stage_every_gap_is_decided():
    builder = three_cars(10)
    builder.times(1, {1: 60_000}).times(2, {1: 60_100}).times(3, {1: 60_100})
    after = features_at(builder.tables(), 1)

    assert after["gap_leader_per_km"].to_dict() == {1: 0.0, 2: 1.0, 3: 1.0}
    assert after["gap_ahead_per_km"].to_dict() == {1: 0.0, 2: 1.0, 3: 0.0}  # 2 and 3 are equal
    assert (after["remaining_share"] == 0).all()


def test_pace_is_relative_to_the_running_field_and_shrunk():
    builder = three_cars(10, 10)
    builder.times(1, {1: 100_000, 2: 100_000})
    builder.times(2, {1: 101_000, 2: 101_000})
    builder.times(3, {1: 105_000, 2: 105_000})
    # 0%, 1% and 5% off the fastest: the field is at 2%.
    one, two = (features_at(builder.tables(), k)["rally_pace"] for k in (1, 2))

    np.testing.assert_allclose(one, np.array([-2, -1, 3]) * 1 / 4)
    np.testing.assert_allclose(two, np.array([-2, -1, 3]) * 2 / 5)


def test_recent_pace_uses_the_last_three_stages_of_the_car():
    builder = three_cars(*[10] * 5)
    for number in range(1, 6):
        builder.time(1, number, 100_000)
        builder.time(3, number, 100_000)
        # Car 2 loses 6% on its first stage and has no usable time on the fourth.
        if number != 4:
            builder.time(2, number, 106_000 if number == 1 else 100_000)
    builder.time(2, 4, 100_000, source="Notional")

    after_4 = features_at(builder.tables(), 4)["recent_pace"]  # car 2: stages 1, 2 and 3
    np.testing.assert_allclose(after_4, np.array([-2 / 3, 4 / 3, -2 / 3]) * 3 / 6)
    after_5 = features_at(builder.tables(), 5)["recent_pace"]  # car 2: stages 2, 3 and 5
    np.testing.assert_allclose(after_5, 0, atol=1e-12)


def test_pace_skips_incidents_and_special_stages_and_notional_times():
    builder = EventBuilder()
    for car in (1, 2):
        builder.entry(car)
    builder.stage(1).stage(2).stage(3).stage(4)
    builder.stage(5, stage_type="SuperSpecialStage").stage(6, status="Interrupted")
    for number in range(1, 7):
        builder.time(1, number, 100_000)
    # A puncture on stage 3 (30% off), a notional time on stage 4, and slow on stages 5 and 6.
    builder.times(2, {1: 102_000, 2: 102_000, 3: 130_000, 5: 109_000, 6: 109_000})
    builder.time(2, 4, 104_000, source="Notional")
    after = features_at(builder.classify(1, 2).tables(), 6)

    # Car 1 has 4 stages at 0%, car 2 has 2 stages at 2%: the field is at 1%.
    np.testing.assert_allclose(after["rally_pace"], [-1 * 4 / 7, 1 * 2 / 5])


def test_without_a_normal_stage_every_pace_is_that_of_the_field():
    builder = EventBuilder().entry(1).entry(2).stage(1, stage_type="SuperSpecialStage").stage(2)
    builder.times(1, {1: 60_000, 2: 60_000}).times(2, {1: 61_000, 2: 60_000}).classify(1, 2)
    after = features_at(builder.tables(), 1)

    assert (after[["rally_pace", "recent_pace"]] == 0).all().all()
    assert after["stage_win_share"].to_dict() == {1: 1.0, 2: 0.0}


def test_stage_wins_count_shared_wins_and_only_driven_times():
    builder = three_cars(10, 10)
    builder.times(1, {1: 60_000, 2: 60_000}).times(2, {1: 60_000, 2: 61_000})
    builder.time(3, 1, 62_000).time(3, 2, 50_000, source="Notional")
    after = features_at(builder.tables(), 2)

    assert after["stage_win_share"].to_dict() == {1: 1.0, 2: 0.5, 3: 0.0}


def test_cars_that_are_out_have_no_new_features_and_the_rest_is_unchanged():
    tables = leakage_event().tables()
    after = features_at(tables, 4)  # cars 3 and 4 are out
    new = [column for column in FEATURES if column not in CUTOFF_FRAME_COLUMNS]

    assert after.index[~after["running"]].tolist() == [3, 4]
    assert after.loc[[3, 4], new].isna().all().all()
    assert after.loc[after["running"], FEATURES].notna().all().all()
    assert set(FEATURES) <= set(after.columns)

    replay = Replay(tables)
    plain = cutoff_frame(event_frame(EVENT, tables, replay), replay, 4).set_index("entry_id")
    pd.testing.assert_frame_equal(after[plain.columns], plain)


@pytest.mark.parametrize(
    ("rank", "message"),
    [
        ({1: 1, 2: 2, 3: 2}, "permutation"),
        ({1: 1, 2: 2}, "permutation"),
        ({1: 1, 2: 2, 4: 3}, "different car sets"),
    ],
)
def test_the_mode_a_order_must_cover_the_car_set(rank, message):
    tables = three_cars(10).times(1, {1: 1000}).times(2, {1: 1000}).times(3, {1: 1000}).tables()
    with pytest.raises(ValueError, match=message):
        CutoffFeatures(tables, Replay(tables), pd.Series(rank))


# ------------------------------------------------------------------ leakage


def new_columns(tables: dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    return features_at(tables, k)[FEATURES]


def assert_no_leakage(tables: dict[str, pd.DataFrame], k: int) -> None:
    """Nothing after stage k, and nothing about the result, may change a feature at k.

    `changed_after` changes, deletes and adds times, results and statuses after k, and replaces the
    final status and the final results. The planned distances stay: they are known at k.
    """
    pd.testing.assert_frame_equal(
        new_columns(changed_after(tables, k), k), new_columns(tables, k), check_exact=True
    )


@pytest.mark.parametrize("k", [1, 2, 4, 5, 6])
def test_features_at_k_do_not_change_with_anything_after_k(k):
    assert_no_leakage(leakage_event().tables(), k)


@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_the_leakage_change_is_visible_at_the_next_cutoff(k):
    tables = leakage_event().tables()
    following = Replay(tables).cutoffs
    next_k = following[following.index(k) + 1]

    assert not new_columns(changed_after(tables, k), next_k).equals(new_columns(tables, next_k))


def test_a_later_cancellation_does_not_change_the_remaining_share():
    # The replay's own `distance_share` does the same; only the plan of the itinerary counts.
    tables = three_cars(10, 10, 20).times(1, {1: 1000}).times(2, {1: 1000}).times(3, {1: 1000})
    planned = tables.tables()
    cancelled = {**planned, "stages": planned["stages"].assign(status="Cancelled")}

    assert (new_columns(planned, 1)["remaining_share"] == 0.75).all()
    assert (new_columns(cancelled, 1)["remaining_share"] == 0.75).all()


@pytest.mark.parametrize("leak", ["pace", "wins", "distance", "result"])
def test_the_leakage_test_catches_a_leaking_feature(monkeypatch, leak):
    """The harness must be able to fail: each of these features reads past k on purpose."""
    honest = CutoffFeatures.add_to

    def leaking(self, frame):
        features = honest(self, frame)
        running = features["running"]
        by_entry = features["entry_id"]
        value = {
            "pace": lambda: by_entry.map(self._pace.mean(axis=1)),
            "wins": lambda: by_entry.map(self._won.mean(axis=1)),
            "distance": lambda: self._distance.reindex(self._cutoffs).sum() / by_entry,
            "result": lambda: features["final_rank"].astype("float64"),
        }[leak]()
        return features.assign(rally_pace=value.where(running))

    # "distance": the cancelled stage 3 gets times after the change, so which stages have times is
    # knowledge from after k.
    tables = leakage_event().tables()
    changed = changed_after(tables, 2)
    pd.testing.assert_frame_equal(new_columns(changed, 2), new_columns(tables, 2))
    monkeypatch.setattr(cutoff.CutoffFeatures, "add_to", leaking)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(new_columns(changed, 2), new_columns(tables, 2))


def test_the_leakage_event_exercises_the_features():
    # Sanity check: with constant features the leakage tests would pass for the wrong reason.
    tables = leakage_event().tables()
    after_5, after_6 = (features_at(tables, k).query("running") for k in (5, 6))
    for column in ("rally_pace", "recent_pace", "gap_leader_per_km", "stage_win_share"):
        assert after_5[column].nunique() > 1, column
    assert after_6["stages_missed"].nunique() > 1 and after_6["rejoined"].nunique() > 1
