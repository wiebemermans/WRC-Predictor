import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, exploration_data, write_synthetic_tables

from wrc_predictor.data.store import load_table
from wrc_predictor.evaluation.backtest import load_event_frames, run_backtest
from wrc_predictor.exploration.pre_event import (
    HISTORY_COLUMNS,
    NOISE_FLOOR_COLUMNS,
    SCORE_COLUMNS,
    SUMMARY_COLUMNS,
    championship_informative,
    event_signal_scores,
    history_value,
    noise_floor,
    signal_predictions,
    signals_summary,
)
from wrc_predictor.models.baselines import MODE_A_BASELINES

FEW = {"resamples": 20, "seed": 3}


# --- the signals -------------------------------------------------------------------------------


@pytest.mark.parametrize("first_season", [2022, 2023])
def test_the_scores_equal_the_backtest_on_the_same_events(tmp_path, first_season):
    write_synthetic_tables(tmp_path)
    events = load_event_frames(tmp_path, cutoffs=False)
    mode_a = pd.concat([event.mode_a for event in events], ignore_index=True)
    backtest = run_backtest(events, MODE_A_BASELINES, {}, first_season)

    predictions = signal_predictions(mode_a)
    scores = event_signal_scores(mode_a, predictions, load_table(tmp_path, "events"), first_season)
    assert list(scores.columns) == list(SCORE_COLUMNS)
    assert len(scores) == len(backtest) > 0
    merged = scores.merge(backtest, left_on=["signal", "event_id"], right_on=["model", "event_id"])
    assert len(merged) == len(scores)
    for column in ("position_score", "spearman"):
        assert merged[f"{column}_x"].to_numpy() == pytest.approx(
            merged[f"{column}_y"].to_numpy(), abs=1e-5
        )
    assert set(scores["surface"]) <= {"gravel", "snow"}


def test_the_winners_predicted_rank_on_a_hand_example():
    builder = EventBuilder()
    for car in (1, 2, 3):
        builder.entry(car, entry_list_order=car)
    builder.stage(1).times(1, {1: 60_000}).times(2, {1: 61_000}).times(3, {1: 62_000})
    data = exploration_data([builder.classify(2, 1, 3)])  # car 2 wins
    predictions = signal_predictions(data.mode_a, {"entry_list": MODE_A_BASELINES["entry_list"]})
    assert predictions["predicted_rank"].tolist() == [1, 2, 3]
    scores = event_signal_scores(data.mode_a, predictions, data.events, 2022)
    row = scores.iloc[0]
    assert (row["winner_rank"], row["winner_first"], row["winner_top3"]) == (2, 0, 1)
    assert row["spearman"] == pytest.approx(0.5)  # predicted 1, 2, 3 against final 2, 1, 3
    assert row["round"] == 1 and row["surface"] == "gravel"


def test_an_unknown_surface_and_a_missing_position_score_are_kept():
    builder = EventBuilder()
    for car in (1, 2):
        builder.entry(car, entry_list_order=car)
    builder.stage(1).times(1, {1: 60_000}).times(2, {1: 61_000})
    data = exploration_data([builder.classify(1)], surfaces=[None])  # one classified car only
    predictions = signal_predictions(data.mode_a, {"entry_list": MODE_A_BASELINES["entry_list"]})
    row = event_signal_scores(data.mode_a, predictions, data.events, 2022).iloc[0]
    assert row["surface"] == "unknown" and np.isnan(row["position_score"])
    assert row["spearman"] == pytest.approx(1.0)


def scores_frame() -> pd.DataFrame:
    """Two signals on four events; `b` has no position score on event 4."""
    rows = []
    positions = {"a": [10, 20, 30, 40], "b": [12, 18, 35, np.nan]}
    for signal, values in positions.items():
        for event_id, value in enumerate(values, start=1):
            rows.append(
                {
                    "signal": signal,
                    "season": 2022 if event_id <= 2 else 2023,
                    "round": [1, 3, 5, 8][event_id - 1],
                    "event_id": event_id,
                    "surface": "gravel" if event_id % 2 else "tarmac",
                    "spearman": 0.1 * event_id,
                    "position_score": value,
                    "winner_rank": event_id,
                    "winner_first": int(event_id == 1),
                    "winner_top3": int(event_id <= 3),
                }
            )
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


def test_the_noise_floor_of_a_paired_hand_example():
    out = noise_floor(scores_frame().query("event_id <= 3"), **FEW)
    assert list(out.columns) == list(NOISE_FLOOR_COLUMNS)
    pair = out[out["kind"] == "pair"].iloc[0]
    # a - b on events 1-3: -2, 2, -5 (the mean is -5/3; the SD uses n - 1).
    diffs = np.array([-2.0, 2.0, -5.0])
    assert (pair["signal"], pair["other"], pair["events"]) == ("a", "b", 3)
    assert pair["mean"] == pytest.approx(diffs.mean())
    assert pair["sd"] == pytest.approx(diffs.std(ddof=1))
    assert pair["se"] == pytest.approx(diffs.std(ddof=1) / np.sqrt(3))
    single = out[out["kind"] == "single"].set_index("signal")
    assert single.loc["a", "mean"] == 20
    assert single.loc["a", "sd"] == pytest.approx(10.0)
    assert single.loc["a", "se"] == pytest.approx(10 / np.sqrt(3))
    assert (single["other"] == "").all()


def test_the_noise_floor_pairs_only_the_events_both_signals_have():
    out = noise_floor(scores_frame(), **FEW).set_index(["kind", "signal"])
    assert out.loc[("single", "a"), "events"] == 4
    assert out.loc[("single", "b"), "events"] == 3
    assert out.loc[("pair", "a"), "events"] == 3


def test_the_summary_groups_by_season_round_bucket_and_surface():
    out = signals_summary(scores_frame(), **FEW)
    assert list(out.columns) == list(SUMMARY_COLUMNS)
    everything = out[(out["signal"] == "a") & (out["dimension"] == "all")].iloc[0]
    assert (everything["events"], everything["position_score_events"]) == (4, 4)
    assert everything["position_score_mean"] == 25.0
    assert everything["winner_first_rate"] == 0.25
    assert everything["winner_top3_rate"] == 0.75
    assert everything["mean_winner_rank"] == 2.5
    assert everything["small"]

    b_all = out[(out["signal"] == "b") & (out["dimension"] == "all")].iloc[0]
    assert (b_all["events"], b_all["position_score_events"]) == (4, 3)
    assert b_all["position_score_mean"] == pytest.approx(np.mean([12, 18, 35]))
    assert b_all["spearman_mean"] == pytest.approx(0.25)  # all four events have a Spearman

    rounds = out[(out["signal"] == "a") & (out["dimension"] == "round")]
    assert rounds["group"].tolist() == ["1", "2-3", "4-6", "7+"]
    assert rounds["events"].tolist() == [1, 1, 1, 1]
    seasons = out[(out["signal"] == "a") & (out["dimension"] == "season")]
    assert seasons["group"].tolist() == ["2022", "2023"]
    surfaces = out[(out["signal"] == "a") & (out["dimension"] == "surface")]
    assert dict(zip(surfaces["group"], surfaces["position_score_mean"], strict=True)) == {
        "gravel": 20.0,
        "tarmac": 30.0,
    }


def test_a_group_without_any_position_score_has_missing_means():
    scores = scores_frame().assign(position_score=np.nan)
    row = signals_summary(scores, **FEW).iloc[0]
    assert np.isnan(row["position_score_mean"]) and np.isnan(row["position_score_ci_low"])
    assert row["position_score_events"] == 0


def test_the_championship_is_only_informative_with_history_or_an_entry_list():
    rows = [
        # (event_id, season, start, entry_list_order)
        (1, 2022, "2022-03-01", None),  # first event, no entry list
        (2, 2022, "2022-06-01", None),  # an earlier event of the season
        (3, 2024, "2024-03-01", None),  # nothing in 2023 or 2024 before it
        (4, 2024, "2024-06-01", 1),  # an earlier event, and an entry list
        (5, 2026, "2026-03-01", 3),  # nothing earlier in 2025/2026, but an entry list
    ]
    mode_a = pd.DataFrame(rows, columns=["event_id", "season", "start_date", "entry_list_order"])
    mode_a["start_date"] = pd.to_datetime(mode_a["start_date"])
    mode_a["entry_list_order"] = mode_a["entry_list_order"].astype("Int64")
    out = championship_informative(mode_a)
    assert out.to_dict() == {1: False, 2: True, 3: False, 4: True, 5: True}


# --- the event history -------------------------------------------------------------------------


def history_frame(editions: list[tuple[int, int, str, str, dict[str, int]]]) -> pd.DataFrame:
    """Mode A rows: (event_id, season, start, rally_key, {driver_key: final_rank})."""
    rows = []
    for event_id, season, start, key, ranks in editions:
        for entry, (driver, rank) in enumerate(ranks.items(), start=1):
            rows.append(
                {
                    "event_id": event_id,
                    "season": season,
                    "start_date": pd.Timestamp(start),
                    "rally_key": key,
                    "entry_id": entry,
                    "driver_key": driver,
                    "final_rank": rank,
                }
            )
    return pd.DataFrame(rows)


def championship_for(mode_a: pd.DataFrame, ranks: dict[tuple[int, str], int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": mode_a["event_id"],
            "entry_id": mode_a["entry_id"],
            "predicted_rank": [
                ranks[(event, driver)]
                for event, driver in zip(mode_a["event_id"], mode_a["driver_key"], strict=True)
            ],
        }
    )


def value_of(table: pd.DataFrame, measure: str, group: str = "all") -> pd.Series:
    rows = table[(table["measure"] == measure) & (table["group"] == group)]
    assert len(rows) == 1, (measure, group)
    return rows.iloc[0]


def test_history_coverage_and_matching_use_the_driver_key_not_the_driver_id():
    # Edition 2 is the same rally a year later. Its car for "a" is another entry and driver id in
    # the real data; here the matching only knows the key.
    mode_a = history_frame(
        [
            (1, 2022, "2022-03-01", "FIN", {"a": 1, "b": 2, "c": 3, "d": 4}),
            (2, 2023, "2023-03-01", "FIN", {"b": 1, "a": 2, "c": 3, "e": 4}),
            (3, 2023, "2023-06-01", "SWE", {"a": 1, "b": 2}),
        ]
    )
    championship = championship_for(
        mode_a,
        {(2, "a"): 1, (2, "b"): 2, (2, "c"): 3, (2, "e"): 4}
        | {(1, d): i for i, d in enumerate("abcd", start=1)}
        | {(3, "a"): 1, (3, "b"): 2},
    )
    out = history_value(mode_a, championship, **FEW)
    assert list(out.columns) == list(HISTORY_COLUMNS)

    coverage = value_of(out, "coverage")
    assert coverage["value"] == 0.75  # a, b and c of 4 drove edition 1
    assert (coverage["events"], coverage["observations"]) == (1, 4)
    # Matched cars a, b, c: y (final) 2, 1, 3; x1 (championship) 1, 2, 3; x2 (previous) 1, 2, 3.
    for measure in ("spearman_previous_vs_final", "spearman_championship_vs_final"):
        assert value_of(out, measure)["value"] == pytest.approx(0.5)
    assert value_of(out, "corr_championship_previous")["value"] == pytest.approx(1.0)

    editions = out[out["measure"] == "editions_per_rally"].set_index("group")
    assert editions["value"].to_dict() == {"1": 1, "2": 1}  # SWE once, FIN twice
    assert out[out["measure"] == "years_between_editions"].set_index("group")[
        "value"
    ].to_dict() == {"1": 1}


def test_a_previous_edition_that_equals_the_result_gets_the_regression_weight():
    rng = np.random.default_rng(4)
    drivers = list("abcdef")
    editions = [
        (e, 2018 + e, f"{2018 + e}-03-01", "FIN", {d: i for i, d in enumerate(drivers, start=1)})
        for e in range(1, 7)
    ]
    mode_a = history_frame(editions)
    ranks = {}
    for event_id in range(1, 7):
        for driver, rank in zip(drivers, rng.permutation(6) + 1, strict=True):
            ranks[(event_id, driver)] = int(rank)
    out = history_value(mode_a, championship_for(mode_a, ranks), **FEW)
    # Every edition has the same order, so y equals x2 exactly (editions 2-6 are evaluated).
    assert value_of(out, "spearman_previous_vs_final")["value"] == pytest.approx(1.0)
    assert value_of(out, "ols_previous_edition")["value"] == pytest.approx(1.0)
    assert value_of(out, "ols_championship")["value"] == pytest.approx(0.0, abs=1e-9)
    assert value_of(out, "ols_intercept")["value"] == pytest.approx(0.0, abs=1e-9)
    assert value_of(out, "ols_previous_edition")["events"] == 5
    years = out[out["measure"] == "years_between_editions"]
    assert years["value"].tolist() == [5]


def test_history_without_a_second_edition_has_only_the_edition_counts():
    mode_a = history_frame([(1, 2022, "2022-03-01", "FIN", {"a": 1, "b": 2, "c": 3})])
    out = history_value(mode_a, championship_for(mode_a, {(1, "a"): 1, (1, "b"): 2, (1, "c"): 3}))
    assert out["measure"].tolist() == ["editions_per_rally"]


def test_too_few_matched_cars_are_left_out_of_the_regression_but_not_the_coverage():
    mode_a = history_frame(
        [
            (1, 2022, "2022-03-01", "FIN", {"a": 1, "b": 2, "c": 3}),
            (2, 2023, "2023-03-01", "FIN", {"a": 1, "b": 2, "x": 3}),  # 2 matched < MIN_MATCHED
        ]
    )
    ranks = {(1, "a"): 1, (1, "b"): 2, (1, "c"): 3, (2, "a"): 1, (2, "b"): 2, (2, "x"): 3}
    out = history_value(mode_a, championship_for(mode_a, ranks), **FEW)
    assert value_of(out, "coverage")["value"] == pytest.approx(2 / 3)
    assert not out["measure"].str.startswith("spearman").any()
