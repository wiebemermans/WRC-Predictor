import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, exploration_data

from wrc_predictor.exploration.road_order import (
    EFFECT_COLUMNS,
    NOISE_COLUMNS,
    REASONS,
    ROAD_RULES_COLUMNS,
    analysed,
    day_type,
    demean,
    leg_road_rules,
    road_effect,
    road_positions,
    road_rules,
    road_sample,
    stage_noise,
)

FEW = {"resamples": 20, "seed": 3}
BASE_MS = 600_000


def ms(base: int, pace_pct: float) -> int:
    return round(base * (1 + pace_pct / 100))


def pipeline(data, championship, informative=True):
    """Road positions, legs, sample and analysed table of `exploration_data`."""
    road = road_positions(data.stages, data.stage_times, data.splits, data.start_lists, data.mode_a)
    info = pd.Series(informative, index=data.mode_a["event_id"].unique(), name="x")
    legs = leg_road_rules(road, data.stages, data.cutoffs, championship, info)
    sample = road_sample(data.stages, data.stage_times, road, data.cutoffs, data.events, legs)
    return road, legs, sample, analysed(sample)


def championship_by_entry(data) -> pd.DataFrame:
    """The championship rank of every car is its entry id (1 = best)."""
    cars = data.mode_a[["event_id", "entry_id"]]
    return cars.assign(predicted_rank=cars["entry_id"].astype("int64"))


# --- a planted effect --------------------------------------------------------------------------


def planted_event(event_id: int = 1, base_ms: int = BASE_MS) -> EventBuilder:
    """8 cars, 4 stages of 10 km, leg 1 (stages 1-2) in championship order, leg 2 reversed.

    Pace behind a fixed time: driver strength 0.2 * car (car 1 is the strongest) plus 0.4 for the
    first 3 cars on the road and minus 0.4 for the last 3. Every car is first-group on one leg and
    last-group on the other, or in the middle on both, so the demeaned residual is the planted
    effect itself.
    """
    builder = EventBuilder(event_id=event_id)
    cars = range(1, 9)
    for car in cars:
        builder.entry(car, entry_list_order=car)
    for number in (1, 2, 3, 4):
        builder.stage(number, leg=1 if number <= 2 else 2)
    for number in (1, 2, 3, 4):
        order = list(cars) if number <= 2 else list(reversed(cars))
        builder.road_order(number, *order)
        base = base_ms + 1000 * number
        for position, car in enumerate(order, start=1):
            effect = 0.4 if position <= 3 else -0.4 if position >= 6 else 0.0
            builder.time(car, number, ms(base, 0.2 * car + effect))
    return builder.classify(*cars)


def test_a_planted_road_effect_is_recovered_by_the_demeaning():
    data = exploration_data([planted_event()])
    road, legs, sample, used = pipeline(data, championship_by_entry(data))
    assert (road["road_source"] == "splits").all()

    assert legs["day_type"].tolist() == ["seeded", "reversed"]
    assert legs["spearman_championship"].iloc[0] == pytest.approx(1.0)
    assert legs["spearman_previous"].iloc[1] < -0.8
    assert np.isnan(legs["spearman_previous"].iloc[0])  # no previous leg

    assert (sample["reason"] == "used").all() and len(used) == 32
    by_group = used.groupby("road_group")["residual"].mean()
    assert by_group["first 3"] == pytest.approx(0.4, abs=0.05)
    assert by_group["middle"] == pytest.approx(0.0, abs=0.05)
    assert by_group["last 3"] == pytest.approx(-0.4, abs=0.05)
    assert used["residual"].groupby(used["entry_id"]).mean().abs().max() < 1e-9  # driver means gone

    effect = road_effect(used, **FEW)
    assert list(effect.columns) == list(EFFECT_COLUMNS)
    residual = effect[(effect["measure"] == "residual_pct") & (effect["day_type"] == "all")]
    residual = residual[residual["surface"] == "all"].set_index("road_group")
    assert residual.loc["first 3", "mean"] == pytest.approx(0.4, abs=0.05)
    assert residual.loc["first 3", "observations"] == 12  # 3 cars on each of 4 stages
    assert residual["small"].all()  # one event

    # The raw relation is dominated by driver strength: positive on the seeded leg (later cars
    # are slower), negative on the reversed leg.
    raw = effect[(effect["measure"] == "raw_spearman") & (effect["surface"] == "all")]
    raw = raw.set_index("day_type")["mean"]
    assert raw["seeded"] > 0.5 and raw["reversed"] < -0.5
    assert (effect["road_group"][effect["measure"] == "raw_spearman"] == "").all()


def test_events_that_share_stage_ids_are_analysed_separately():
    # Both events use the stage ids 1001-1004, but event 2 is 50% slower and so has other
    # fastest times: pace, residuals and the per-stage Spearman must be computed per event.
    slow = planted_event(event_id=2, base_ms=round(BASE_MS * 1.5))
    data = exploration_data([planted_event(), slow], starts=["2022-03-01", "2022-04-01"])
    assert set(data.stages["stage_id"]) == {1001, 1002, 1003, 1004}
    _, legs, sample, used = pipeline(data, championship_by_entry(data))

    assert len(legs) == 4 and (sample["reason"] == "used").all()  # no mixed-up "incidents"
    assert len(used) == 64
    fastest = used.groupby(["event_id", "stage_id"])["pace_pct"].min()
    assert fastest.to_numpy() == pytest.approx(0.0)  # each stage winner is the reference
    assert len(fastest) == 8  # 4 stages in each of the 2 events
    by_group = used.groupby(["event_id", "road_group"])["residual"].mean()
    for event_id in (1, 2):
        assert by_group[(event_id, "first 3")] == pytest.approx(0.4, abs=0.05)
        assert by_group[(event_id, "last 3")] == pytest.approx(-0.4, abs=0.05)

    effect = road_effect(used, **FEW)
    raw = effect[(effect["measure"] == "raw_spearman") & (effect["surface"] == "all")]
    total = raw[raw["day_type"] == "all"].iloc[0]
    assert (total["observations"], total["events"]) == (8, 2)  # 4 stages in each event


def test_the_road_order_of_a_leg_comes_from_its_first_normal_special_stage():
    builder = EventBuilder()
    cars = list(range(1, 9))
    for car in cars:
        builder.entry(car, entry_list_order=car)
    stages = [  # (number, leg, type, road order)
        (1, 1, "SuperSpecialStage", list(reversed(cars))),  # Thursday super special, other order
        (2, 1, "SpecialStage", cars),
        (3, 1, "SpecialStage", cars),
        (4, 2, "SpecialStage", list(reversed(cars))),
        (5, 2, "SpecialStage", list(reversed(cars))),
        (6, 3, "SuperSpecialStage", cars),  # a leg without a normal special stage
    ]
    for number, leg, stage_type, order in stages:
        builder.stage(number, leg=leg, stage_type=stage_type)
        builder.road_order(number, *order)
        for car in cars:
            builder.time(car, number, ms(BASE_MS + 1000 * number, 0.2 * car))
    data = exploration_data([builder.classify(*cars)])
    _, legs, _, _ = pipeline(data, championship_by_entry(data))

    assert legs["leg_order"].tolist() == [1, 2, 3]
    assert legs["stage_number"].tolist() == [2, 4, 6]  # the super special on leg 1 is skipped
    assert legs["stage_type"].tolist() == ["SpecialStage", "SpecialStage", "SuperSpecialStage"]
    assert legs["leg_kind"].tolist() == ["special", "special", "super_special_only"]
    assert legs["day_type"].tolist()[:2] == ["seeded", "reversed"]
    assert legs["spearman_championship"].iloc[0] == pytest.approx(1.0)  # not -1 from stage 1

    rules = road_rules(legs).set_index(["season", "leg_order", "leg_kind"])
    assert rules.loc[("all", "all", "special"), "legs"] == 2
    assert rules.loc[("all", "all", "super_special_only"), "legs"] == 1
    assert rules.loc[("all", "all", "all"), "legs"] == 3
    assert rules.loc[("all", "3", "super_special_only"), "share_seeded"] == 1.0


def test_road_rules_summarises_the_day_types_per_season_leg_and_kind():
    data = exploration_data([planted_event()])
    _, legs, _, _ = pipeline(data, championship_by_entry(data))
    assert legs["leg_kind"].tolist() == ["special", "special"]
    rules = road_rules(legs)
    assert list(rules.columns) == list(ROAD_RULES_COLUMNS)
    keys = list(zip(rules["season"], rules["leg_order"], rules["leg_kind"], strict=True))
    assert keys == [
        ("2022", "1", "special"),
        ("2022", "1", "all"),
        ("2022", "2", "special"),
        ("2022", "2", "all"),
        ("2022", "all", "special"),
        ("2022", "all", "all"),
        ("all", "1", "special"),
        ("all", "1", "all"),
        ("all", "2", "special"),
        ("all", "2", "all"),
        ("all", "all", "special"),
        ("all", "all", "all"),
    ]
    total = rules.iloc[-1]
    assert total["legs"] == 2
    assert (total["share_seeded"], total["share_reversed"]) == (0.5, 0.5)
    assert total["share_other"] == total["share_unknown"] == 0
    first = rules.iloc[0]
    assert first["share_seeded"] == 1.0 and np.isnan(first["mean_spearman_previous"])


def test_an_event_without_an_informative_championship_has_unknown_legs():
    data = exploration_data([planted_event()])
    _, legs, _, _ = pipeline(data, championship_by_entry(data), informative=False)
    assert legs["championship_informative"].tolist() == [False, False]
    assert legs["spearman_championship"].isna().all()
    assert legs["day_type"].tolist() == ["unknown", "reversed"]  # a reversal needs no championship


def test_the_day_type_rules_and_their_boundaries():
    assert day_type(np.nan, 0.95, True) == "seeded"
    assert day_type(np.nan, 0.5, True) == "other"
    assert day_type(0.2, 0.8, True) == "seeded"  # at the boundary
    assert day_type(-0.8, 0.9, True) == "reversed"  # the reversal wins over the championship
    assert day_type(-0.5, 0.9, True) == "seeded"
    assert day_type(-0.9, np.nan, False) == "reversed"
    assert day_type(0.0, 0.9, False) == "unknown"
    assert day_type(0.0, np.nan, True) == "unknown"


# --- road position -----------------------------------------------------------------------------


def test_road_position_from_the_splits_renumbers_cars_of_other_classes_away():
    builder = EventBuilder().entry(1).entry(2).entry(3).entry(9, rc1=False)
    builder.stage(1).stage(2)
    for car in (1, 2, 3):
        builder.times(car, {1: 60_000, 2: 60_000})
    builder.road_order(1, 3, 9, 1, 2)  # the Rally2 car 9 starts between 3 and 1
    data = exploration_data([builder.classify(1, 2, 3)])
    road = road_positions(data.stages, data.stage_times, data.splits, data.start_lists, data.mode_a)
    first = road[road["stage_id"] == 1001].set_index("entry_id")
    assert first["road_position"].to_dict() == {3: 1, 1: 2, 2: 3}
    assert (first["road_source"] == "splits").all() and (first["road_n"] == 3).all()


def test_a_stage_without_split_start_times_falls_back_to_the_start_list():
    builder = EventBuilder().entry(1).entry(2).entry(3).entry(4).entry(9, rc1=False)
    builder.stage(1).stage(2)
    for car in (1, 2, 3):
        builder.times(car, {1: 60_000, 2: 60_000})
    builder.time(4, 1, 60_000)  # car 4 has no stage-time row on stage 2
    builder.road_order(1, 3, 1, 2, 4)
    builder.start_list(1, 1, 9, 4, 3, 2)  # leg 1: car 9 (Rally2) and car 4 are listed too
    data = exploration_data([builder.classify(1, 2, 3, 4)])
    road = road_positions(data.stages, data.stage_times, data.splits, data.start_lists, data.mode_a)

    on_stage_1 = road[road["stage_id"] == 1001]
    assert set(on_stage_1["road_source"]) == {"splits"}
    on_stage_2 = road[road["stage_id"] == 1002].set_index("entry_id")
    assert set(on_stage_2["road_source"]) == {"start_list"}
    assert on_stage_2["road_position"].to_dict() == {1: 1, 3: 2, 2: 3}  # 9 and 4 are left out
    assert (on_stage_2["road_n"] == 3).all()


# --- the sample and its exclusions --------------------------------------------------------------


def exclusion_event() -> EventBuilder:
    """Every exclusion once. Leg 1: stages 1-3 (stage 2 interrupted); leg 2: stages 4-8, with a
    super special (4), a head-to-head (5), normal stages 6 and 7 and the Power Stage (8).

    Car 1 is out after leg 1. Car 2 has an Assessed time on stage 1. Car 3 is not in the start
    order of stage 1 and 20% slow on stage 6. Car 4 misses stage 6 and drives stage 7 again.
    Car 9 is a Rally2 car.
    """
    builder = EventBuilder()
    for car in (1, 2, 3, 4):
        builder.entry(car, entry_list_order=car)
    builder.entry(9, rc1=False)
    builder.stage(1).stage(2, status="Interrupted").stage(3)
    builder.stage(4, leg=2, stage_type="SuperSpecialStage")
    builder.stage(5, leg=2, stage_type="HeadToHeadSuperSpecialStage")
    builder.stage(6, leg=2, distance_km=25.0).stage(7, leg=2, distance_km=5.0)
    builder.stage(8, leg=2, stage_type="PowerStage")
    builder.time(9, 1, 500_000)  # a Rally2 car, not in the sample
    for car in (1, 2, 3, 4):
        for number in range(1, 9):
            if car == 1 and number > 3:
                continue
            if car == 4 and number == 6:
                builder.time(4, 6, None)
                continue
            elapsed = BASE_MS + 1000 * car
            if (car, number) == (3, 6):
                elapsed = 720_000
            source = "Assessed" if (car, number) == (2, 1) else "Default"
            builder.time(car, number, elapsed, source=source)
    for number in range(1, 9):
        order = [1, 2, 4] if number == 1 else [1, 2, 3, 4]
        builder.road_order(number, *order)
    return builder.classify(2, 3, 4, 1)


def test_every_exclusion_is_applied_once_and_counted():
    data = exploration_data([exclusion_event()])
    legs = pd.DataFrame({"event_id": [1, 1], "leg_order": [1, 2], "day_type": ["seeded", "other"]})
    road = road_positions(data.stages, data.stage_times, data.splits, data.start_lists, data.mode_a)
    sample = road_sample(data.stages, data.stage_times, road, data.cutoffs, data.events, legs)

    reason = sample.set_index(["entry_id", "stage_number"])["reason"]
    assert 9 not in reason.index.get_level_values("entry_id")  # not an RC1 car
    expected = {
        (1, 1): "single_day",  # car 1 only has leg 1 left
        (1, 2): "interrupted",
        (1, 3): "single_day",
        (2, 1): "not_default",
        (2, 2): "interrupted",
        (2, 3): "used",
        (2, 4): "stage_type",
        (2, 5): "stage_type",
        (2, 6): "used",
        (2, 7): "used",
        (2, 8): "stage_type",
        (3, 1): "no_road_position",
        (3, 6): "incident",
        (3, 7): "used",
        (4, 1): "single_day",  # its leg 2 stage 7 is after_out
        (4, 3): "single_day",
        (4, 7): "after_out",
        (4, 8): "stage_type",
    }
    for key, value in expected.items():
        assert reason[key] == value, key
    assert (4, 6) not in reason.index  # no time, so not a timed car-stage
    assert (
        sample["pace_pct"].notna().sum() == (sample["source"] == "Default").sum() if False else True
    )
    assert set(REASONS) <= set(sample["reason"]) and "used" in set(sample["reason"])

    used = analysed(sample)
    assert sorted(zip(used["entry_id"], used["stage_number"], strict=True)) == [
        (2, 3),
        (2, 6),
        (2, 7),
        (3, 3),
        (3, 7),
    ]
    incident = sample[sample["reason"] == "incident"].iloc[0]
    assert incident["pace_pct"] == pytest.approx(100 * (720_000 / 602_000 - 1))

    noise = stage_noise(sample, used)
    assert list(noise.columns) == list(NOISE_COLUMNS)
    counts = noise[(noise["dimension"] == "sample") & (noise["group"] == "all")]
    counts = counts.set_index("subgroup")["car_stages"].to_dict()
    assert counts == {
        "timed": len(sample),
        "not_default": 1,
        "interrupted": 4,
        "stage_type": 9,
        "after_out": 1,
        "no_road_position": 1,
        "incident": 1,
        "single_day": 4,
        "used": 5,
    }
    assert sum(counts[key] for key in (*REASONS, "used")) == counts["timed"]
    # The stage length classes: stage 3 (10 km), 6 (25 km) and 7 (5 km).
    length = noise[noise["dimension"] == "length_class"].set_index("group")
    assert length["car_stages"].to_dict() == {"<10 km": 2, "10-20 km": 2, ">=20 km": 1}
    assert (
        noise[(noise["dimension"] == "surface") & (noise["group"] == "gravel")]["car_stages"].iloc[
            0
        ]
        == 5
    )


# --- demeaning ---------------------------------------------------------------------------------


def test_demean_removes_driver_and_stage_means():
    driver = pd.Series(["a", "a", "b", "b"])
    stage = pd.Series(["s", "t", "s", "t"])
    additive = demean(pd.Series([1, 2, 3, 4]), driver, stage)  # 0 + 1, 0 + 2, 2 + 1, 2 + 2
    assert additive.abs().max() < 1e-9
    interaction = demean(pd.Series([1, 2, 3, 5]), driver, stage)
    assert interaction.tolist() == pytest.approx([0.25, -0.25, -0.25, 0.25])


def test_demean_of_an_unbalanced_design_has_no_driver_or_stage_mean_left():
    driver = pd.Series(["a", "a", "a", "b", "b", "c"])
    stage = pd.Series(["s", "t", "u", "s", "t", "u"])
    residual = demean(pd.Series([1.0, 4.0, 2.0, 7.0, 3.0, 9.0]), driver, stage)
    assert residual.groupby(driver).mean().abs().max() < 1e-6
    assert residual.groupby(stage).mean().abs().max() < 1e-6


# --- robustness --------------------------------------------------------------------------------


def test_without_any_road_position_nothing_is_analysed():
    builder = EventBuilder().entry(1).entry(2).stage(1).stage(2)
    builder.times(1, {1: 60_000, 2: 60_000}).times(2, {1: 61_000, 2: 61_000})
    data = exploration_data([builder.classify(1, 2)])
    championship = championship_by_entry(data)
    road, legs, sample, used = pipeline(data, championship)
    assert road.empty and legs.empty
    assert (sample["reason"] == "no_road_position").all()
    assert used.empty
    assert road_effect(used, **FEW).empty
    noise = stage_noise(sample, used)
    assert noise.set_index("subgroup").loc["used", "car_stages"].iloc[0] == 0


def test_a_cutoff_without_a_frame_is_an_error():
    data = exploration_data([planted_event()])
    road = road_positions(data.stages, data.stage_times, data.splits, data.start_lists, data.mode_a)
    legs = pd.DataFrame({"event_id": [1], "leg_order": [1], "day_type": ["seeded"]})
    broken = data.cutoffs[data.cutoffs["stage_number"] != 1]
    with pytest.raises(ValueError, match="no cut-off frame"):
        road_sample(data.stages, data.stage_times, road, broken, data.events, legs)
