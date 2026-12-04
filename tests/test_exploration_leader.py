import numpy as np
import pandas as pd
import pytest
from event_builder import MIN, EventBuilder, exploration_data

from wrc_predictor.exploration import leader
from wrc_predictor.exploration.leader import (
    CROSS_GAP_LABELS,
    DISTANCE_LABELS,
    GAP_LABELS,
    GAP_PER_KM_LABELS,
    LEADER_COLUMNS,
    QUARTER_LABELS,
    STAGES_LABELS,
    leader_table,
    leader_wins,
    winner_position,
)

FEW = {"resamples": 20, "seed": 3}


def event_a(season=2022, event_id=1) -> EventBuilder:
    """4 stages of 10 km. After stages 1-3 the leader is car 1, car 2, car 1; car 1 wins.

    Totals in seconds: after 1: 60, 61, 63; after 2: 121, 119, 123; after 3: 181, 182, 183.
    """
    builder = EventBuilder(season, event_id)
    for car in (1, 2, 3):
        builder.entry(car)
    for number in (1, 2, 3, 4):
        builder.stage(number)
    builder.times(1, {1: 60_000, 2: 61_000, 3: 60_000, 4: 60_000})
    builder.times(2, {1: 61_000, 2: 58_000, 3: 63_000, 4: 70_000})
    builder.times(3, {1: 63_000, 2: 60_000, 3: 60_000, 4: 60_000})
    return builder.classify(1, 3, 2)


def event_b(season=2023, event_id=2) -> EventBuilder:
    """2 stages of 10 km: car 1 leads after stage 1, car 2 leads after stage 2 and wins."""
    builder = EventBuilder(season, event_id)
    for car in (1, 2, 3):
        builder.entry(car)
    builder.stage(1).stage(2)
    builder.times(1, {1: 60_000, 2: 70_000})
    builder.times(2, {1: 61_000, 2: 60_000})
    builder.times(3, {1: 90_000, 2: 90_000})
    return builder.classify(2, 1, 3)


def event_without_second() -> EventBuilder:
    """Car 2 is out after stage 1 (no time), so nobody is running in second place."""
    builder = EventBuilder(2022, 3)
    builder.entry(1).entry(2)
    builder.stage(1).stage(2).stage(3)
    builder.times(1, {1: 60_000, 2: 60_000, 3: 60_000}).time(2, 1, None)
    return builder.classify(1)


def rejoin_winner_event() -> EventBuilder:
    """Car 3 leads, crashes on stage 3 (leg 1), rejoins on stage 5 and is classified first."""
    builder = EventBuilder().entry(1).entry(2).entry(3)
    for number in (1, 2, 3, 4, 5):
        builder.stage(number, leg=1 if number <= 3 else 2)
    builder.times(1, {n: 10 * MIN for n in (1, 2, 3, 4, 5)})
    builder.times(2, {n: 10 * MIN + 2_000 for n in (1, 2, 3, 4, 5)})
    builder.times(3, {1: 10 * MIN - 5_000, 2: 10 * MIN - 5_000, 5: 10 * MIN})
    builder.time(3, 3, 20 * MIN, source="Rally2").time(3, 4, 20 * MIN, source="Assessed")
    return builder.classify(3, 1, 2)


def table_of(*builders: EventBuilder) -> pd.DataFrame:
    data = exploration_data(builders)
    return leader_table(data.cutoffs, data.stages)


def rate_of(rates: pd.DataFrame, dimension: str, group: str, subgroup: str = "") -> pd.Series:
    rows = rates[
        (rates["dimension"] == dimension)
        & (rates["group"] == group)
        & (rates["subgroup"] == subgroup)
    ]
    assert len(rows) == 1, (dimension, group, subgroup)
    return rows.iloc[0]


def test_the_final_cutoff_is_excluded_and_the_counts_match_a_hand_count():
    table = table_of(event_a())
    assert list(table.columns) == list(LEADER_COLUMNS)
    assert table["stage_index"].tolist() == [1, 2, 3]  # stage 4 is the last cut-off
    assert table["leader_wins"].tolist() == [1, 0, 1]
    assert table["stages_completed"].tolist() == [1, 2, 3]
    assert table["distance_share"].tolist() == [0.25, 0.5, 0.75]
    assert table["gap_s"].tolist() == [1.0, 2.0, 1.0]
    assert table["remaining_km"].tolist() == [30.0, 20.0, 10.0]
    assert table["gap_per_km"].tolist() == pytest.approx([1 / 30, 0.1, 0.1])
    assert table["winner_position"].tolist() == [1, 2, 1]
    assert table["winner_top3"].tolist() == [1, 1, 1]
    assert table["winner_out"].tolist() == [0, 0, 0]


def test_the_bin_labels_are_left_closed_and_unambiguous():
    assert DISTANCE_LABELS[:2] == ["0-10%", "10-20%"] and DISTANCE_LABELS[-1] == "90-100%"
    assert QUARTER_LABELS == ["0-25%", "25-50%", "50-75%", "75-100%"]
    assert STAGES_LABELS == ["1", "2", "3", "4-5", "6-8", "9-12", "13-16", "17+"]
    assert GAP_LABELS == ["0-2", "2-5", "5-10", "10-20", "20-30", "30-60", "60-120", "120+"]
    assert GAP_PER_KM_LABELS == ["0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "1+"]
    assert CROSS_GAP_LABELS == ["0-5", "5-15", "15-45", "45+"]


def test_rates_per_bin_on_a_hand_example_with_two_events():
    rates = leader_wins(table_of(event_a(), event_b()), **FEW)
    assert list(rates.columns[:3]) == ["dimension", "group", "subgroup"]

    everything = rate_of(rates, "all", "all")
    assert (everything["observations"], everything["events"]) == (4, 2)
    assert everything["rate"] == 0.5  # event A: win, loss, win; event B: loss
    assert everything["small"]

    distance = rates[rates["dimension"] == "distance"]
    assert distance["group"].tolist() == ["20-30%", "50-60%", "70-80%"]  # label order
    assert distance["rate"].tolist() == [1.0, 0.0, 1.0]
    assert distance["observations"].tolist() == [1, 2, 1]

    # A gap of exactly 2 s belongs to the bin 2-5 (left-closed).
    gap = rates[rates["dimension"] == "gap"]
    assert gap["group"].tolist() == ["0-2", "2-5"]
    assert gap["observations"].tolist() == [3, 1]
    assert gap["rate"].tolist() == pytest.approx([2 / 3, 0.0])

    per_km = rates[rates["dimension"] == "gap_per_remaining_km"]
    assert per_km["group"].tolist() == ["0-0.05", "0.1-0.2"]  # 1/30; 0.1 three times
    assert per_km["observations"].tolist() == [1, 3]

    stages = rates[rates["dimension"] == "stages_completed"]
    assert stages["group"].tolist() == ["1", "2", "3"]
    assert stages["observations"].tolist() == [2, 1, 1]

    cross = rates[rates["dimension"] == "gap_by_distance"]
    assert list(zip(cross["group"], cross["subgroup"], strict=True)) == [
        ("25-50%", "0-5"),
        ("50-75%", "0-5"),
        ("75-100%", "0-5"),
    ]
    assert cross["observations"].tolist() == [1, 2, 1]
    assert (rates["subgroup"][rates["dimension"] != "gap_by_distance"] == "").all()


def test_a_cutoff_without_a_second_car_is_in_the_group_missing():
    table = table_of(event_without_second())
    assert table["stage_index"].tolist() == [1, 2]
    assert table["gap_s"].isna().all()
    rates = leader_wins(table, **FEW)
    for dimension in ("gap", "gap_per_remaining_km"):
        rows = rates[rates["dimension"] == dimension]
        assert rows["group"].tolist() == ["missing"]
        assert rows["observations"].tolist() == [2]
    assert rate_of(rates, "gap_by_distance", "25-50%", "missing")["observations"] == 1


def test_gap_per_km_is_missing_without_remaining_distance():
    table = table_of(event_a())
    table.loc[2, "remaining_km"] = 0.0
    table.loc[2, "gap_per_km"] = np.nan
    rates = leader_wins(table, **FEW)
    assert rate_of(rates, "gap_per_remaining_km", "missing")["observations"] == 1


def test_winner_position_follows_the_eventual_winner_including_when_it_is_out():
    table = table_of(rejoin_winner_event())
    assert table["stage_index"].tolist() == [1, 2, 3, 4]
    assert table["leader_wins"].tolist() == [1, 1, 0, 0]
    assert table["winner_position"].tolist() == [1, 1, 3, 3]
    assert table["winner_out"].tolist() == [0, 0, 1, 1]  # out after stages 3 and 4
    assert table["winner_top3"].tolist() == [1, 1, 1, 1]

    out = winner_position(table, **FEW).set_index("group")
    assert out.index.tolist() == ["0-25%", "25-50%", "50-75%", "75-100%", "all"]
    assert out.loc["all", "mean_winner_position"] == 2.0
    assert out.loc["all", "winner_out_rate"] == 0.5
    assert out.loc["all", "winner_leads_rate"] == 0.5
    assert out.loc["all", "winner_top3_rate"] == 1.0
    assert out["observations"].tolist() == [1, 1, 1, 1, 4]
    assert out["winner_out_rate"].tolist() == [0.0, 0.0, 1.0, 1.0, 0.5]
    assert out["small"].all()


def test_winner_position_lists_the_expected_columns():
    out = winner_position(table_of(event_a()), **FEW)
    assert list(out.columns) == [
        "group",
        "observations",
        "events",
        "small",
        *(f"{o}_{part}" for o in leader.WINNER_OUTCOMES for part in ("rate", "ci_low", "ci_high")),
        "mean_winner_position",
    ]


def test_an_event_without_stages_is_an_error():
    data = exploration_data([event_a()])
    with pytest.raises(ValueError, match="no stages"):
        leader_table(data.cutoffs, data.stages.iloc[0:0])
