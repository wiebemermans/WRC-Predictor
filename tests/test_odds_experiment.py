"""The odds experiment, on synthetic events."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_model_selection import write_tables

from wrc_predictor import paths
from wrc_predictor.evaluation import odds_experiment
from wrc_predictor.evaluation.model_selection import feature_event_frames
from wrc_predictor.evaluation.odds_experiment import (
    ADOPT,
    COLUMNS,
    DO_NOT_ADOPT,
    EQUAL,
    MODEL,
    REFERENCE,
    calibration_rows,
    candidate_name,
    candidates,
    compare_odds,
    equal_odds,
    forecasts,
    not_classified_rates,
    outcomes,
    rally_scores,
    recommend,
    run_odds_experiment,
    select_candidate,
    simulate_odds,
    standing_odds,
)
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs

KEYS = ["a", "b", "c", "d", "e"]
STRENGTH = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
NOBODY_OUT = np.zeros(5)


def odds(temperature: float = 0.2, out: np.ndarray = NOBODY_OUT, **kwargs) -> np.ndarray:
    return simulate_odds(KEYS, STRENGTH, out, temperature, (0, 2019, 1), **kwargs)


def test_chances_add_up_and_follow_the_strength() -> None:
    chances = odds()
    assert chances.sum(axis=0) == pytest.approx([1.0, 3.0])
    assert (np.diff(chances, axis=0) < 0).all()
    assert (chances[:, 0] <= chances[:, 1]).all()


def test_temperature_near_zero_and_very_large() -> None:
    cold = odds(temperature=1e-6)
    assert cold[:, 0].tolist() == [1, 0, 0, 0, 0]
    assert cold[:, 1].tolist() == [1, 1, 1, 0, 0]
    hot = odds(temperature=1e6)
    assert hot[:, 0] == pytest.approx(np.full(5, 0.2), abs=0.015)
    assert hot[:, 1] == pytest.approx(np.full(5, 0.6), abs=0.015)


def test_a_car_that_is_not_classified_takes_no_place() -> None:
    chances = odds(out=np.array([1.0, 0, 0, 0, 0]))
    assert chances[0].tolist() == [0, 0]
    assert chances.sum(axis=0) == pytest.approx([1.0, 3.0])
    # Only two cars can finish: the podium has two cars, not three.
    two = odds(out=np.array([1.0, 1.0, 1.0, 0, 0]))
    assert two[:, 1].tolist() == [0, 0, 0, 1, 1]
    assert two[:, 0].sum() == pytest.approx(1.0)
    assert odds(out=np.ones(5)).sum() == 0


def test_same_seed_same_chances_whatever_the_row_order() -> None:
    out = np.array([0.1, 0.5, 0.2, 0.3, 0.0])
    first = odds(out=out)
    np.testing.assert_array_equal(first, odds(out=out))
    order = [3, 0, 4, 2, 1]
    shuffled = simulate_odds(
        [KEYS[i] for i in order], STRENGTH[order], out[order], 0.2, (0, 2019, 1)
    )
    np.testing.assert_array_equal(shuffled, first[order])
    other = simulate_odds(KEYS, STRENGTH, out, 0.2, (0, 2019, 2))
    assert not np.array_equal(other, first)


def test_not_classified_rates_by_hand() -> None:
    history = pd.DataFrame(
        {"driver_key": ["a", "a", "b", "b"], "classified": [False, False, True, True]}
    )
    drivers = pd.Series(["a", "b", "new"])
    assert not_classified_rates(history, drivers, "none").tolist() == [0, 0, 0]
    assert not_classified_rates(history, drivers, "shared").tolist() == [0.5, 0.5, 0.5]
    assert not_classified_rates(history, drivers, "driver") == pytest.approx(
        [(2 + 10) / 22, 10 / 22, 0.5]
    )


def frame_of(ranks: list[int | None], standing: list[int] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({"classified_rank": pd.array(ranks, dtype="Int64")})
    if standing is not None:
        frame["standing"] = standing
    return frame


def test_outcomes_count_classified_places_only() -> None:
    happened = outcomes(frame_of([2, 1, None, 4, 3]))
    assert happened[:, 0].tolist() == [False, True, False, False, False]
    assert happened[:, 1].tolist() == [True, True, False, False, True]


def test_standing_reference_by_hand() -> None:
    history = frame_of([1, 2, 3, 4], standing=[1, 2, 3, 4])
    chances = standing_odds(history, pd.Series([1, 2, 3, 4, 5]))
    # Overall win share 1/4; place 1: (1 + 5/4) / 6, places 2-4: (5/4) / 6, place 5: 1/4.
    win = np.array([2.25 / 6, 1.25 / 6, 1.25 / 6, 1.25 / 6, 0.25])
    assert chances[:, 0] == pytest.approx(win / win.sum())
    podium = np.array([4.75 / 6, 4.75 / 6, 4.75 / 6, 3.75 / 6, 0.75])
    assert chances[:, 1] == pytest.approx(podium * 3 / podium.sum())
    # Two cars have two podium places; the scaled chance of place 1 would be above 1.
    two = standing_odds(history, pd.Series([1, 5]))[:, 1]
    assert two == pytest.approx([1.0, 0.75 * 2 / (4.75 / 6 + 0.75)])


def test_equal_reference() -> None:
    assert equal_odds(4).tolist() == [[0.25, 0.75]] * 4
    assert equal_odds(2).tolist() == [[0.5, 1.0]] * 2


def test_brier_and_log_loss_by_hand() -> None:
    chances = np.array([[0.7, 0.9], [0.2, 0.8], [0.1, 0.5]])
    scores = rally_scores(chances, outcomes(frame_of([2, 1, None])))
    assert scores["brier_win"] == pytest.approx((0.49 + 0.64 + 0.01) / 3)
    assert scores["brier_podium"] == pytest.approx((0.01 + 0.04 + 0.25) / 3)
    assert scores["brier_mean"] == pytest.approx((1.14 + 0.30) / 6)
    assert scores["winner_probability"] == pytest.approx(0.2)
    assert scores["log_loss_win"] == pytest.approx(-np.log(0.2))
    chances[1, 0] = 0.0
    floored = rally_scores(chances, outcomes(frame_of([2, 1, None])))
    assert floored["log_loss_win"] == pytest.approx(-np.log(1e-4))
    nobody = rally_scores(chances, outcomes(frame_of([None, None, None])))
    assert np.isnan(nobody["log_loss_win"]) and np.isnan(nobody["winner_probability"])


def test_calibration_bins_include_their_upper_edge() -> None:
    chances = np.array([[0.0, 0.0], [0.02, 0.0], [0.03, 1.0]])
    rows = calibration_rows(chances, np.array([[True, False], [False, False], [True, True]]))
    win = [row for row in rows if row["event"] == "win"]
    assert [row["forecasts"] for row in win[:3]] == [2, 1, 0]
    assert win[0]["mean_predicted"] == pytest.approx(0.01)
    assert win[0]["observed"] == 0.5
    assert rows[-1]["forecasts"] == 1 and rows[-1]["observed"] == 1


def test_candidates_start_with_the_simplest() -> None:
    all_of_them = candidates()
    assert len({candidate_name(*c) for c in all_of_them}) == len(all_of_them) == 45
    assert all_of_them[:2] == [("none", 2.0), ("none", 1.439)]
    assert all_of_them[15] == ("shared", 2.0)


def test_the_lowest_brier_wins_and_a_tie_goes_to_the_first() -> None:
    assert select_candidate(pd.Series({"a": 0.3, "b": 0.2, "c": 0.2 - 1e-9})) == "b"
    assert select_candidate(pd.Series({"a": 0.3, "b": 0.2, "c": 0.19999})) == "c"


@pytest.mark.parametrize(
    ("delta", "se", "win", "podium", "expected"),
    [
        (-0.02, 0.01, 0.05, 0.10, ADOPT),  # equal on both events is not worse
        (-0.01, 0.01, 0.04, 0.09, DO_NOT_ADOPT),  # exactly one standard error is not more
        (-0.02, 0.01, 0.0501, 0.09, DO_NOT_ADOPT),
        (-0.02, 0.01, 0.04, 0.1001, DO_NOT_ADOPT),
        (0.02, 0.01, 0.04, 0.09, DO_NOT_ADOPT),
        (-0.02, float("nan"), 0.04, 0.09, DO_NOT_ADOPT),
    ],
)
def test_recommendation(delta, se, win, podium, expected) -> None:
    model = pd.Series(
        {
            "delta_brier_mean": delta,
            "delta_brier_mean_se": se,
            "brier_win": win,
            "brier_podium": podium,
        }
    )
    reference = pd.Series({"brier_win": 0.05, "brier_podium": 0.10})
    assert recommend(model, reference) == expected


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic seasons 2018-2023, and unreadable files where 2024 would be."""
    folder = tmp_path_factory.mktemp("odds") / "tables"
    write_tables(folder, range(2018, 2024))
    for table in ("events", "entries", "results", "stages", "stage_times", "stage_results"):
        path = folder / table / ("2024.parquet" if table == "events" else "2024/99.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not parquet")
    return folder


@pytest.fixture(scope="module")
def inputs(tables: Path) -> FeatureInputs:
    return load_feature_inputs(tables, last_season=2023)


def test_holdout_files_are_never_read(tables: Path, inputs: FeatureInputs) -> None:
    assert inputs.events["season"].max() == 2023
    with pytest.raises(Exception, match="(?i)parquet"):
        load_feature_inputs(tables)


def test_holdout_events_are_refused(inputs: FeatureInputs) -> None:
    events = inputs.events.copy()
    events.loc[events.index[-1], "season"] = 2024
    with pytest.raises(ValueError, match="no season after 2023"):
        forecasts(FeatureInputs(events=events, cars=inputs.cars))


def test_no_leakage_from_the_rally_itself_or_later_ones(inputs: FeatureInputs) -> None:
    full = forecasts(inputs, simulations=200)
    target = 4  # a rally in the middle
    date = full[target][0]["start_date"].iloc[0]

    def reverse(from_date: pd.Timestamp, until: pd.Timestamp) -> FeatureInputs:
        cars = inputs.cars.copy()
        part = (cars["start_date"] >= from_date) & (cars["start_date"] < until)
        flipped = cars[part].groupby("event_id")
        for column in ("classified_rank", "final_rank", "points"):
            cars.loc[part, column] = flipped[column].transform(lambda s: s.to_numpy()[::-1])
        cars.loc[part, "classified"] = cars.loc[part, "classified_rank"].notna()
        cars.loc[part, "ever_out"] = 1 - cars.loc[part, "ever_out"].astype("float64")
        return FeatureInputs(events=inputs.events, cars=cars)

    changed = forecasts(reverse(date, pd.Timestamp.max), simulations=200)
    for name, chances in full[target][1].items():
        np.testing.assert_array_equal(changed[target][1][name], chances, err_msg=name)

    # The counter-check: a change before the rally is seen.
    seen = forecasts(reverse(pd.Timestamp.min, date), simulations=200)
    for name in (REFERENCE, candidate_name("driver", 0.2)):
        assert not np.array_equal(seen[target][1][name], full[target][1][name]), name


def test_every_rally_has_its_own_seed_and_the_strength_of_the_model(
    inputs: FeatureInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds, strengths = [], []

    def fake_simulate(keys, strength, out, temperature, seed, simulations):
        seeds.append(seed)
        strengths.append(strength)
        return equal_odds(len(keys))

    monkeypatch.setattr(odds_experiment, "simulate_odds", fake_simulate)
    rallies = forecasts(inputs)
    expected = [(0, f["season"].iloc[0], f["round"].iloc[0]) for f, _ in rallies]
    assert seeds == [seed for seed in expected for _ in candidates()]

    # A higher strength is a better car: minus the predicted label of the model.
    history = pd.concat([event.mode_a for event in feature_event_frames(inputs)])
    predictor = MODEL.predictor().fit(history.assign(standing=0))
    for index, (frame, _) in enumerate(rallies):
        model = predictor.fitted_model_for(frame["start_date"].iloc[0], frame["season"].iloc[0])
        predicted = model.predict(frame[MODEL.feature_columns()].astype("float64"))
        for strength in strengths[index * len(candidates()) : (index + 1) * len(candidates())]:
            np.testing.assert_allclose(strength, -predicted)


def test_experiment_file_and_wiring(
    tables: Path, inputs: FeatureInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_recommend(model, reference):
        calls.append((model, reference))
        return "verdict"

    monkeypatch.setattr(odds_experiment, "recommend", fake_recommend)
    table = run_odds_experiment(tables, tmp_path / "one", simulations=200)
    run_odds_experiment(tables, tmp_path / "two", simulations=200)
    path = Path("backtests") / "odds_experiment.csv"
    assert (tmp_path / "one" / path).read_bytes() == (tmp_path / "two" / path).read_bytes()

    assert list(table.columns) == list(COLUMNS)
    scored = table[table["section"] != "calibration"]
    models = scored[scored["section"] == "candidate"]
    assert len(models) == 45
    assert scored.loc[scored["section"] == "reference", "forecast"].tolist() == [REFERENCE, EQUAL]
    assert (scored["events"] == 10).all()  # two rallies in each of 2019-2023

    chosen = table[table["decision"] == "chosen: verdict"]
    assert chosen["brier_mean"].tolist() == [models["brier_mean"].min()]
    model, reference = calls[0]
    assert model["forecast"] == chosen["forecast"].iloc[0]
    assert reference["forecast"] == REFERENCE
    standing = scored.set_index("forecast").loc[REFERENCE, "brier_mean"]
    assert chosen["delta_brier_mean"].iloc[0] == pytest.approx(
        chosen["brier_mean"].iloc[0] - standing, abs=2e-6
    )

    # The paired columns of every forecast, recomputed per rally.
    rallies = forecasts(inputs, simulations=200)

    def per_rally(name: str) -> np.ndarray:
        return np.array(
            [rally_scores(chances[name], outcomes(f))["brier_mean"] for f, chances in rallies]
        )

    for row in scored[scored["forecast"] != REFERENCE].itertuples():
        difference = per_rally(row.forecast) - per_rally(REFERENCE)
        se = difference.std(ddof=1) / np.sqrt(len(difference))
        assert row.delta_brier_mean_se == pytest.approx(se, abs=1e-6), row.forecast
        assert row.better == (difference < 0).sum(), row.forecast
        assert row.worse == (difference > 0).sum(), row.forecast

    bins = table[table["section"] == "calibration"]
    assert set(bins["forecast"]) == {chosen["forecast"].iloc[0], REFERENCE, EQUAL}
    cars = bins.groupby(["forecast", "event"])["forecasts"].sum()
    assert cars.nunique() == 1


def test_run_as_a_module(
    tables: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(paths, "TABLES_DIR", tables)
    monkeypatch.setattr(paths, "OUTPUT_DIR", tmp_path)
    monkeypatch.delitem(sys.modules, odds_experiment.__name__)
    runpy.run_module(odds_experiment.__name__, run_name="__main__")
    assert (tmp_path / "backtests" / "odds_experiment.csv").exists()
    printed = capsys.readouterr().out
    assert REFERENCE in printed and "calibration" not in printed


def test_an_equal_rally_is_neither_better_nor_worse(
    inputs: FeatureInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        odds_experiment, "standing_odds", lambda history, standing: equal_odds(len(standing))
    )
    table = compare_odds(inputs, simulations=50).set_index(["section", "forecast"])
    equal = table.loc[("reference", EQUAL)]
    assert equal["better"] == 0 and equal["worse"] == 0
