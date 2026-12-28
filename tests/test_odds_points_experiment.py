"""The odds experiment with a points reference, on synthetic events."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_odds_experiment import inputs, tables  # noqa: F401  (fixtures)

from wrc_predictor import paths
from wrc_predictor.evaluation import odds_points_experiment
from wrc_predictor.evaluation.odds_experiment import EQUAL, REFERENCE, candidate_name, candidates
from wrc_predictor.evaluation.odds_points_experiment import (
    COLUMNS,
    MODEL_SIDE,
    POINTS_SIDE,
    choose_per_season,
    points_candidates,
    points_forecasts,
    points_name,
    points_strength,
    run_odds_points_experiment,
    score_rallies,
)
from wrc_predictor.features.inputs import FeatureInputs


def history_of(rows: list[tuple[int, int, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["season", "event_id", "driver_key", "points"])


def test_points_strength_by_hand() -> None:
    history = history_of(
        [
            (2018, 1, "a", 25),  # two seasons ago: does not count
            (2019, 2, "a", 25),
            (2019, 2, "b", 18),
            (2019, 3, "b", 12),
            (2020, 4, "a", 10),
            (2020, 5, "c", 25),
        ]
    )
    drivers = pd.Series(["a", "b", "c", "new"])
    # Last season: a 12.5 and b 15 points per rally over two rallies; this season: two rallies.
    strength = points_strength(history, drivers, 2020, 3)
    assert strength * 25 == pytest.approx([(10 + 3 * 12.5) / 5, 3 * 15 / 5, 25 / 5, 0])
    # The first rally of a season: last season's average, whatever the weight.
    for weight in (1, 12):
        first = points_strength(history[history["season"] < 2020], drivers, 2020, weight)
        assert first * 25 == pytest.approx([12.5, 15, 0, 0])
    # Without any rally of last season it is this season alone, shrunk towards zero.
    alone = points_strength(history[history["season"] == 2020], drivers, 2020, 2)
    assert alone * 25 == pytest.approx([10 / 4, 0, 25 / 4, 0])


def test_candidates_start_with_the_simplest() -> None:
    all_of_them = points_candidates()
    assert len({points_name(*c) for c in all_of_them}) == len(all_of_them) == 180
    assert all_of_them[:5] == [("none", 2.0, w) for w in (1, 3, 6, 12)] + [("none", 1.439, 1)]


def test_a_season_is_chosen_on_earlier_seasons_only() -> None:
    seasons = pd.Series([2019, 2019, 2020, 2020, 2021])
    scores = {
        "a": pd.DataFrame({"brier_mean": [0.2, 0.2, 0.9, 0.9, 0.0]}),
        "b": pd.DataFrame({"brier_mean": [0.3, 0.3, 0.1, 0.1, 0.9]}),
        "never offered": pd.DataFrame({"brier_mean": [0.0] * 5}),
    }
    assert choose_per_season(seasons, scores, ["a", "b"]) == {2020: "a", 2021: "b"}


def test_no_leakage_from_the_rally_itself_or_later_ones(inputs: FeatureInputs) -> None:  # noqa: F811
    cars = inputs.cars
    dates = sorted(cars.loc[cars["season"] == 2021, "start_date"].unique())
    date = dates[-1]

    def scores(changed: pd.DataFrame) -> dict[str, pd.DataFrame]:
        new = FeatureInputs(events=inputs.events, cars=changed)
        return score_rallies(new, simulations=100)[1]

    index = sorted(cars.loc[cars["season"] >= 2019, "start_date"].unique()).index(date)
    name = points_name("driver", 0.2, 3)
    before = scores(cars)[name].loc[index]
    later = cars.copy()
    later.loc[later["start_date"] > date, "points"] = 25
    pd.testing.assert_series_equal(scores(later)[name].loc[index], before)
    own = cars.copy()
    own.loc[own["start_date"] == date, "points"] = 25 - own["points"]
    pd.testing.assert_series_equal(scores(own)[name].loc[index], before)
    # The counter-check: the points of an earlier rally do count.
    earlier = cars.copy()
    earlier.loc[earlier["start_date"] < date, "points"] = 25 - earlier["points"]
    assert not scores(earlier)[name].loc[index].equals(before)


def test_more_points_give_a_higher_chance(inputs: FeatureInputs) -> None:  # noqa: F811
    cars = inputs.cars
    last = cars[cars["start_date"] == cars["start_date"].max()]
    history = cars[cars["start_date"] < cars["start_date"].max()]
    best = history.groupby("driver_key")["points"].sum().reindex(last["driver_key"]).argmax()
    chances = points_forecasts(history, last, simulations=2000)
    assert len(chances) == 180
    assert chances[points_name("none", 0.02, 12)][:, 0].argmax() == best


def test_holdout_events_are_refused(inputs: FeatureInputs) -> None:  # noqa: F811
    events = inputs.events.copy()
    events.loc[events.index[-1], "season"] = 2024
    with pytest.raises(ValueError, match="no season after 2023"):
        score_rallies(FeatureInputs(events=events, cars=inputs.cars), simulations=10)


def test_experiment_file_and_wiring(
    tables: Path,  # noqa: F811
    inputs: FeatureInputs,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def fake_recommend(model: pd.Series, reference: pd.Series) -> str:
        calls.append((model, reference))
        return "verdict"

    monkeypatch.setattr(odds_points_experiment, "recommend", fake_recommend)
    # The fixture holds an unreadable 2024: the run would fail if it read the holdout.
    table = run_odds_points_experiment(tables, tmp_path / "one", simulations=100, workers=1)
    run_odds_points_experiment(tables, tmp_path / "two", simulations=100, workers=2)
    path = Path("backtests") / "odds_points_experiment.csv"
    assert (tmp_path / "one" / path).read_bytes() == (tmp_path / "two" / path).read_bytes()

    assert list(table.columns) == list(COLUMNS)
    result = table[table["section"] == "result"].set_index("side")
    assert result.index.tolist() == [MODEL_SIDE, POINTS_SIDE, REFERENCE, EQUAL]
    assert (result["events"] == 8).all()  # two rallies in each of 2020-2023, none of 2019
    assert result["decision"].tolist()[0] == "verdict" and result["decision"].notna().sum() == 1
    model, reference = calls[0]
    assert (model["side"], reference["side"]) == (MODEL_SIDE, POINTS_SIDE)

    # Everything again from the scores per rally.
    seasons, scores = score_rallies(inputs, simulations=100)
    names = {
        MODEL_SIDE: [candidate_name(*c) for c in candidates()],
        POINTS_SIDE: [points_name(*c) for c in points_candidates()],
    }
    per_season = table[table["section"] == "season"]
    picked = {}
    for side, offered in names.items():
        part = per_season[per_season["side"] == side].set_index("season")["candidate"]
        assert part.to_dict() == choose_per_season(seasons, scores, offered)
        picked[side] = np.concatenate(
            [scores[name].loc[seasons == season, "brier_mean"] for season, name in part.items()]
        )
        assert result.loc[side, "brier_mean"] == pytest.approx(picked[side].mean(), abs=1e-6)
    difference = picked[MODEL_SIDE] - picked[POINTS_SIDE]
    row = result.loc[MODEL_SIDE]
    assert row["delta_brier_mean"] == pytest.approx(difference.mean(), abs=1e-6)
    se = difference.std(ddof=1) / np.sqrt(8)
    assert row["delta_brier_mean_se"] == pytest.approx(se, abs=1e-6)
    assert (row["better"], row["worse"]) == ((difference < 0).sum(), (difference > 0).sum())
    assert pd.isna(result.loc[POINTS_SIDE, "delta_brier_mean"])
    assert (table["section"] == "candidate").sum() == 45 + 180


def test_run_as_a_module(
    tables: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(paths, "TABLES_DIR", tables)
    monkeypatch.setattr(paths, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("wrc_predictor.evaluation.odds_experiment.TEMPERATURES", (0.2,))
    monkeypatch.delitem(sys.modules, odds_points_experiment.__name__)
    runpy.run_module(odds_points_experiment.__name__, run_name="__main__")
    assert (tmp_path / "backtests" / "odds_points_experiment.csv").exists()
    printed = capsys.readouterr().out
    assert POINTS_SIDE in printed and "candidate " in printed
