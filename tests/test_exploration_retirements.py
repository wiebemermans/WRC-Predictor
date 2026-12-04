import logging

import numpy as np
import pandas as pd
import pytest
from event_builder import MIN, EventBuilder, exploration_data

from wrc_predictor.exploration import retirements
from wrc_predictor.exploration.retirements import (
    HAZARD_COLUMNS,
    car_outcomes,
    car_stage_steps,
    era_of,
    rejoin,
    retirement_dispersion,
    retirement_hazard,
    retirement_persistence,
    retirement_rates,
)

FEW = {"resamples": 20, "seed": 3}


def rejoin_event(*, same_leg: bool = False, season=2022, event_id=1) -> EventBuilder:
    """Cars 1-3, five stages of 10 km. Car 3 is out after stage 3 and rejoins on stage 5.

    Its penalty times for stages 3 and 4 are entered afterwards (Rally2 rules). Stages 1-3 are
    leg 1 and stages 4-5 leg 2 (all leg 1 with `same_leg`). All three cars are classified.
    """
    builder = EventBuilder(season, event_id).entry(1).entry(2).entry(3)
    for number in (1, 2, 3, 4, 5):
        builder.stage(number, leg=1 if same_leg or number <= 3 else 2)
    builder.times(1, {n: 10 * MIN for n in (1, 2, 3, 4, 5)})
    builder.times(2, {n: 10 * MIN + 2_000 for n in (1, 2, 3, 4, 5)})
    builder.times(3, {1: 10 * MIN - 5_000, 2: 10 * MIN - 5_000, 5: 10 * MIN})
    builder.time(3, 3, 20 * MIN, source="Rally2").time(3, 4, 20 * MIN, source="Assessed")
    return builder.classify(1, 2, 3)


def retire_event(season=2022, event_id=2) -> EventBuilder:
    """Three stages of 10 km; car 3 retires on stage 2 for good and is not classified."""
    builder = EventBuilder(season, event_id).entry(1).entry(2).entry(3)
    for number in (1, 2, 3):
        builder.stage(number)
    builder.times(1, {n: 10 * MIN for n in (1, 2, 3)})
    builder.times(2, {n: 10 * MIN + 2_000 for n in (1, 2, 3)})
    builder.times(3, {1: 10 * MIN - 5_000}).time(3, 2, None)
    return builder.classify(1, 2)


def cars_of(*builders: EventBuilder, **kwargs) -> pd.DataFrame:
    data = exploration_data(builders, **kwargs)
    return car_outcomes(data.cutoffs, data.events, data.entries)


def steps_of(*builders: EventBuilder, **kwargs):
    data = exploration_data(builders, **kwargs)
    return (
        car_stage_steps(data.cutoffs, data.stages),
        car_outcomes(data.cutoffs, data.events, data.entries),
    )


def by_car(cars: pd.DataFrame, entry_id: int, event_id: int | None = None) -> pd.Series:
    rows = cars[cars["entry_id"] == entry_id]
    if event_id is not None:
        rows = rows[rows["event_id"] == event_id]
    assert len(rows) == 1
    return rows.iloc[0]


# --- the three outcomes ------------------------------------------------------------------------


def test_a_car_that_retires_for_good_is_out_at_the_end_and_not_classified():
    cars = cars_of(retire_event())
    car = by_car(cars, 3)
    assert (car["not_classified"], car["out_at_end"], car["ever_out"], car["rejoined"]) == (
        1,
        1,
        1,
        0,
    )
    for entry_id in (1, 2):
        clean = by_car(cars, entry_id)
        assert (clean[list(retirements.OUTCOMES)] == 0).all()
    assert car["era"] == "2022-2023"
    assert (car["surface"], car["manufacturer"], car["rally_key"]) == ("gravel", "unknown", "FIN")


def test_a_car_that_rejoins_is_ever_out_but_not_out_at_the_end():
    car = by_car(cars_of(rejoin_event()), 3)
    assert (car["not_classified"], car["out_at_end"], car["ever_out"], car["rejoined"]) == (
        0,
        0,
        1,
        1,
    )


def test_manufacturer_and_missing_surface_come_from_the_tables():
    data = exploration_data([rejoin_event()], surfaces=[None])
    entries = data.entries.copy()
    entries.loc[entries["entry_id"] == 1, "manufacturer"] = "Toyota"
    cars = car_outcomes(data.cutoffs, data.events, entries)
    assert by_car(cars, 1)["manufacturer"] == "Toyota"
    assert by_car(cars, 2)["manufacturer"] == "unknown"
    assert (cars["surface"] == "unknown").all()


def test_eras_and_the_validation_window():
    assert era_of(2018) == era_of(2021) == "2018-2021"
    assert era_of(2022) == era_of(2023) == "2022-2023"
    with pytest.raises(ValueError, match="no era"):
        era_of(2024)
    with pytest.raises(ValueError, match="no era"):
        cars_of(retire_event(season=2024))


# --- rates -------------------------------------------------------------------------------------


def persistence_events() -> list[EventBuilder]:
    """Three events (E1-E3, in date order). Car 1 retires in E1 and E3, with another driver_id each
    time but the same name; cars 2 and 3 never go out."""
    builders = []
    for event_id in (1, 2, 3):
        builder = EventBuilder(2022, event_id)
        builder.entry(1, driver_id=100 * event_id + 1, name=("Test", "Driver"))
        builder.entry(2).entry(3)
        for number in (1, 2, 3):
            builder.stage(number)
        out = event_id != 2
        builder.times(2, {n: 10 * MIN + 2_000 for n in (1, 2, 3)})
        builder.times(3, {n: 10 * MIN + 4_000 for n in (1, 2, 3)})
        if out:
            builder.times(1, {1: 10 * MIN}).time(1, 2, None)
        else:
            builder.times(1, {n: 10 * MIN for n in (1, 2, 3)})
        builders.append(builder.classify(2, 3) if out else builder.classify(1, 2, 3))
    return builders


def rate_of(rates: pd.DataFrame, dimension: str, group: str, outcome: str) -> pd.Series:
    rows = rates[
        (rates["dimension"] == dimension)
        & (rates["group"] == group)
        & (rates["outcome"] == outcome)
    ]
    assert len(rows) == 1, (dimension, group, outcome)
    return rows.iloc[0]


def test_rates_per_dimension_on_a_hand_example():
    rates = retirement_rates(cars_of(*persistence_events()), **FEW)
    assert list(rates.columns[:3]) == ["dimension", "group", "outcome"]
    assert set(rates["dimension"]) == {
        "all",
        "season",
        "era",
        "surface",
        "manufacturer",
        "rally_key",
        "previous_event",
    }  # no driver has MIN_DRIVER_STARTS starts here
    everything = rate_of(rates, "all", "all", "ever_out")
    assert (everything["observations"], everything["events"]) == (9, 3)
    assert everything["rate"] == pytest.approx(2 / 9)  # car 1 in E1 and E3
    assert rate_of(rates, "season", "2022", "out_at_end")["rate"] == pytest.approx(2 / 9)
    assert rate_of(rates, "era", "2022-2023", "not_classified")["rate"] == pytest.approx(2 / 9)
    assert rate_of(rates, "rally_key", "FIN", "ever_out")["observations"] == 9
    assert rate_of(rates, "manufacturer", "unknown", "ever_out")["observations"] == 9
    assert everything["small"]


def test_previous_event_persistence_on_a_hand_example(monkeypatch):
    rates = retirement_rates(cars_of(*persistence_events()), **FEW)
    previous = rates[(rates["dimension"] == "previous_event") & (rates["outcome"] == "ever_out")]
    assert previous["group"].tolist() == ["clean before", "out before"]
    # Car 1 at E2 follows an event in which it was out (and is clean); every other car-event
    # follows a clean one: car 1 at E3 (out) and cars 2 and 3 at E2 and E3 (clean). The first
    # event of each driver has no group.
    clean, out = previous.iloc[0], previous.iloc[1]
    assert (clean["observations"], clean["rate"]) == (5, pytest.approx(0.2))
    assert (out["observations"], out["rate"]) == (1, 0.0)


def test_a_renumbered_driver_id_with_the_same_name_is_one_driver(monkeypatch):
    monkeypatch.setattr(retirements, "MIN_DRIVER_STARTS", 3)
    rates = retirement_rates(cars_of(*persistence_events()), **FEW)
    drivers = rates[(rates["dimension"] == "driver") & (rates["outcome"] == "ever_out")]
    assert drivers["group"].tolist() == ["d102", "d103", "test driver"]
    test_driver = drivers.set_index("group").loc["test driver"]
    assert test_driver["observations"] == 3
    assert test_driver["rate"] == pytest.approx(2 / 3)


def test_drivers_below_the_minimum_number_of_starts_are_left_out():
    rates = retirement_rates(cars_of(*persistence_events()), **FEW)
    assert (rates["dimension"] == "driver").sum() == 0  # 3 starts < MIN_DRIVER_STARTS


# --- dispersion and persistence ----------------------------------------------------------------


def test_dispersion_per_dimension_skips_dimensions_with_one_group(monkeypatch, caplog):
    monkeypatch.setattr(retirements, "MIN_DISPERSION_STARTS", 3)
    cars = cars_of(*persistence_events())
    with caplog.at_level(logging.WARNING):
        out = retirement_dispersion(cars, **FEW)
    assert list(out.columns) == [
        "dimension",
        "outcome",
        "groups",
        "observations",
        "observed_sd",
        "expected_sd",
        "statistic",
        "p_value",
    ]
    assert out["dimension"].tolist() == ["event", "event", "driver", "driver"]
    assert out["outcome"].tolist() == ["ever_out", "out_at_end"] * 2
    assert out["groups"].tolist() == [3, 3, 3, 3]
    assert out["observations"].tolist() == [9, 9, 9, 9]
    assert "manufacturer skipped" in caplog.text
    # Car 1 is the only one that goes out, in 2 of the 3 events: spread between drivers.
    driver = out[(out["dimension"] == "driver") & (out["outcome"] == "ever_out")].iloc[0]
    assert driver["observed_sd"] > driver["expected_sd"] * 0.9


def split_half_cars() -> pd.DataFrame:
    """Four drivers with four events each; `ever_out` by event: a 1111, b 0000, c 1100."""
    sequences = {"a": [1, 1, 1, 1], "b": [0, 0, 0, 0], "c": [1, 1, 0, 0]}
    rows = [
        {"driver_key": driver, "event_id": event, "start_date": pd.Timestamp(2022, 1, event)}
        for driver, sequence in sequences.items()
        for event in range(1, 5)
    ]
    cars = pd.DataFrame(rows)
    outcomes = [value for sequence in sequences.values() for value in sequence]
    for outcome in retirements.OUTCOMES:
        cars[outcome] = outcomes
    return cars.sample(frac=1, random_state=1).reset_index(drop=True)  # not in date order


def test_split_half_reliability_on_a_hand_example(monkeypatch):
    monkeypatch.setattr(retirements, "MIN_SPLIT_HALF_STARTS", 4)
    out = retirement_persistence(split_half_cars(), **FEW)
    assert out["outcome"].tolist() == list(retirements.OUTCOMES)
    assert out["drivers"].tolist() == [3, 3, 3]
    # Events 1 and 3 against 2 and 4: half rates a (1, 1), b (0, 0), c (0.5, 0.5): r = 1.
    assert out["r"].tolist() == pytest.approx([1.0] * 3)
    assert out["ci_low"].tolist() == pytest.approx([1.0] * 3)
    assert out["ci_high"].tolist() == pytest.approx([1.0] * 3)


def test_split_half_without_two_drivers_is_nan_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        out = retirement_persistence(split_half_cars(), **FEW)  # 4 starts < MIN_SPLIT_HALF_STARTS
    assert out["drivers"].tolist() == [0, 0, 0]
    assert out[["r", "ci_low", "ci_high"]].isna().all().all()
    assert "Split-half of ever_out skipped" in caplog.text


# --- exits: hazard and rejoin ------------------------------------------------------------------


def test_steps_mark_who_is_at_risk_and_who_exits():
    steps, _ = steps_of(rejoin_event())
    car3 = steps[steps["entry_id"] == 3].set_index("stage_index")
    assert car3["at_risk"].tolist() == [True, True, True, False, False]
    assert car3["exit"].tolist() == [False, False, True, False, False]
    assert car3["running"].tolist() == [True, True, False, False, True]
    assert car3["km"].tolist() == [10.0, 10.0, 10.0, 0.0, 0.0]
    # The leg of the first later running stage: stage 1 is followed by stage 2 (leg 1), the
    # stages 2-4 by stage 5 (leg 2); after stage 5 the car never runs again.
    assert car3["next_run_leg"].tolist() == pytest.approx([1, 2, 2, 2, np.nan], nan_ok=True)
    assert steps["field_size"].eq(3).all()
    assert steps[steps["entry_id"] != 3]["exit"].sum() == 0


def test_hazard_of_a_car_that_goes_out_and_rejoins():
    steps, cars = steps_of(rejoin_event())
    out = retirement_hazard(steps, cars, **FEW)
    assert list(out.columns) == list(HAZARD_COLUMNS)
    everything = out[out["dimension"] == "all"].iloc[0]
    # Cars 1 and 2: 5 stages each; car 3: stages 1-3 (out after 3, not at risk on 4 and 5).
    assert (everything["exits"], everything["car_stages_at_risk"]) == (1, 13)
    assert everything["km_at_risk"] == 130.0
    assert everything["exits_per_100km"] == pytest.approx(100 / 130)
    assert everything["exits_per_car_stage"] == pytest.approx(1 / 13)
    assert everything["small"]
    assert out["group"].tolist() == ["all", "gravel", "2022-2023"]


def test_hazard_by_surface_adds_up():
    steps, cars = steps_of(rejoin_event(), retire_event(), surfaces=["gravel", "tarmac"])
    out = retirement_hazard(steps, cars, **FEW).set_index(["dimension", "group"])
    # Event 2: cars 1 and 2 on 3 stages, car 3 on stages 1 and 2 (out on 2): 8 car-stages, 80 km.
    tarmac = out.loc[("surface", "tarmac")]
    assert (tarmac["exits"], tarmac["car_stages_at_risk"], tarmac["km_at_risk"]) == (1, 8, 80.0)
    assert tarmac["exits_per_100km"] == pytest.approx(1.25)
    everything = out.loc[("all", "all")]
    assert (everything["events"], everything["exits"]) == (2, 2)
    assert everything["exits_per_100km"] == pytest.approx(100 * 2 / 210)
    assert out.loc[("surface", "gravel"), "exits"] == 1


def test_rejoin_in_a_later_leg_after_an_exit():
    steps, _ = steps_of(rejoin_event())
    out = rejoin(steps, **FEW).set_index("group")
    assert out.index.tolist() == ["50-75%", "all"]  # the exit is after 3 of 5 equal stages
    row = out.loc["50-75%"]
    assert (row["observations"], row["events"]) == (1, 1)
    assert row["rejoins_later_leg_rate"] == 1.0
    assert row["rejoins_same_leg_rate"] == 0.0
    assert row["never_rejoins_rate"] == 0.0
    assert row["classified_end_rate"] == 1.0
    assert row["classified_rejoiners"] == 1
    assert row["rejoiner_rank_share_mean"] == row["rejoiner_rank_share_median"] == 1.0  # 3 of 3


def test_rejoin_in_the_same_leg():
    steps, _ = steps_of(rejoin_event(same_leg=True))
    row = rejoin(steps, **FEW).set_index("group").loc["all"]
    assert row["rejoins_same_leg_rate"] == 1.0
    assert row["rejoins_later_leg_rate"] == 0.0


def test_a_car_that_never_rejoins_is_not_a_rejoiner():
    steps, _ = steps_of(retire_event())
    out = rejoin(steps, **FEW).set_index("group")
    row = out.loc["50-75%"]  # out after 2 of 3 equal stages
    assert row["never_rejoins_rate"] == 1.0
    assert row["classified_end_rate"] == 0.0
    assert row["classified_rejoiners"] == 0
    assert np.isnan(row["rejoiner_rank_share_mean"])
    assert out.loc["all", "observations"] == 1


def test_rejoin_without_any_exit_is_empty():
    builder = EventBuilder().entry(1).entry(2).stage(1).stage(2)
    builder.times(1, {1: MIN, 2: MIN}).times(2, {1: MIN + 1, 2: MIN + 1})
    steps, cars = steps_of(builder.classify(1, 2))
    assert rejoin(steps, **FEW).empty
    out = retirement_hazard(steps, cars, **FEW).set_index("group")
    assert out.loc["all", "exits"] == 0
    assert out.loc["all", "exits_per_100km"] == 0


def test_step_inputs_are_validated():
    data = exploration_data([rejoin_event()])
    doubled = pd.concat([data.stages, data.stages.assign(stage_id=data.stages["stage_id"] + 50)])
    with pytest.raises(ValueError, match="not unique"):
        car_stage_steps(data.cutoffs, doubled)
    with pytest.raises(ValueError, match="no stage"):
        car_stage_steps(data.cutoffs, data.stages[data.stages["number"] != 3])
