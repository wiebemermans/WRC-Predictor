"""The mode B models: the correction target, the weights, the ranking and the specs."""

import numpy as np
import pandas as pd
import pytest

from wrc_predictor.models.baselines import CurrentOrderBaseline
from wrc_predictor.models.cutoff import RidgeCutoffPredictor, XGBCutoffPredictor
from wrc_predictor.models.specs import (
    CUTOFF_FEATURE_SETS,
    CutoffModelSpec,
    ModelSpec,
)

COLUMNS = ["current_pct", "signal"]
CARS = 6


def cutoffs(
    event_id: int,
    start: str,
    *,
    stages: int = 3,
    out: tuple[int, ...] = (),
    unclassified: tuple[int, ...] = (),
    seed: int = 0,
) -> pd.DataFrame:
    """The cut-off frames of one event: `signal` tells how far a car will move from its place.

    The cars finish in the order of their number. At every cut-off the current order is a random
    one and `signal` is exactly the correction that turns it into the result.
    """
    rng = np.random.default_rng(100 * event_id + seed)
    ranked = [car for car in range(1, CARS + 1) if car not in unclassified]
    frames = []
    for stage in range(1, stages + 1):
        cars = np.arange(1, CARS + 1)
        running = ~np.isin(cars, out)
        order = [*rng.permutation(cars[running]), *cars[~running]]
        position = pd.Series(range(1, CARS + 1), index=order).reindex(cars).to_numpy()
        rank = pd.Series({car: i for i, car in enumerate(ranked, start=1)}).reindex(cars)
        result_pct = (rank.to_numpy(dtype="float64") - 1) / (len(ranked) - 1)
        current_pct = (position - 1) / (CARS - 1)
        frames.append(
            pd.DataFrame(
                {
                    "event_id": event_id,
                    "season": pd.Timestamp(start).year,
                    "start_date": pd.Timestamp(start),
                    "driver_id": cars + 100,
                    "driver_key": [f"d{car}" for car in cars],
                    "stage_index": stage,
                    "running": running,
                    "current_position": position,
                    "current_pct": np.where(running, current_pct, np.nan),
                    "signal": np.where(running, result_pct - current_pct, np.nan),
                    "classified": rank.notna().to_numpy(),
                    "classified_rank": rank.astype("Int64").to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


LABELS = ["classified", "classified_rank"]


@pytest.fixture
def train() -> pd.DataFrame:
    years = range(2018, 2022)
    return pd.concat([cutoffs(i, f"{y}-03-01") for i, y in enumerate(years, 1)], ignore_index=True)


@pytest.fixture
def event() -> pd.DataFrame:
    full = cutoffs(9, "2022-03-01", stages=1, out=(2, 5))
    signal = pd.Series(np.linspace(0, 1, CARS)) - full["current_pct"]
    return full.assign(signal=signal).drop(columns=LABELS)


def models() -> list:
    return [
        RidgeCutoffPredictor(COLUMNS, alpha=1e-6),
        XGBCutoffPredictor(COLUMNS, max_depth=2, n_estimators=300),
    ]


@pytest.mark.parametrize("model", models(), ids=["ridge", "xgb"])
def test_a_learned_correction_changes_the_order_and_cars_that_are_out_stay_last(
    model, train, event
):
    predicted = model.fit(train).predict(event)

    assert predicted.name == "predicted_rank" and predicted.dtype == "int64"
    assert predicted.index.equals(event.index)
    # The running cars 1, 3, 4, 6 in the order of the result; 2 and 5 are out and stay behind them.
    assert predicted.tolist() == [1, 5, 2, 3, 6, 4]
    assert CurrentOrderBaseline().predict(event).tolist() != predicted.tolist()


def test_the_target_is_the_result_minus_the_current_place():
    data = cutoffs(1, "2018-03-01", out=(6,), unclassified=(2,))
    seen = {}

    class Recorder(RidgeCutoffPredictor):
        def _fit_model(self, X, y, weights, train):
            seen.update(X=X, y=y, weights=weights, train=train)
            super()._fit_model(X, y, weights, train)

    Recorder(COLUMNS).fit(data).predict(cutoffs(2, "2019-03-01").query("stage_index == 1"))
    rows = seen["train"]
    # Car 6 is out and car 2 is not classified: neither has a correction to learn.
    assert sorted(rows["driver_id"].unique()) == [101, 103, 104, 105]
    assert len(rows) == 4 * 3
    np.testing.assert_allclose(seen["y"], rows["signal"])
    # Five classified cars, so the place among them is in steps of 1/4, also for the car that is
    # out at the cut-off but classified in the end.
    winner = rows[rows["driver_id"] == 101]
    np.testing.assert_allclose(winner["signal"], -winner["current_pct"])


def test_every_rally_weighs_the_same_and_recent_seasons_more():
    data = pd.concat([cutoffs(1, "2018-03-01", stages=2), cutoffs(2, "2020-03-01", stages=10)])
    weights = {}

    class Recorder(RidgeCutoffPredictor):
        def _fit_model(self, X, y, weights_, train):
            weights.update(pd.Series(weights_).groupby(train["event_id"]).sum())
            super()._fit_model(X, y, weights_, train)

    event = cutoffs(3, "2021-03-01", stages=1)
    Recorder(COLUMNS).fit(data).predict(event)
    assert weights == pytest.approx({1: CARS, 2: CARS})
    Recorder(COLUMNS, half_life=2.0).fit(data).predict(event)
    assert weights == pytest.approx({1: CARS * 0.5**1.5, 2: CARS * 0.5**0.5})


def test_strong_regularisation_gives_the_current_order(train, event):
    predicted = RidgeCutoffPredictor(COLUMNS, alpha=1e12).fit(train).predict(event)
    pd.testing.assert_series_equal(predicted, CurrentOrderBaseline().predict(event))


@pytest.mark.parametrize("case", ["no columns", "no rows", "only later", "all out"])
def test_without_anything_to_learn_from_or_to_rank_it_is_the_current_order(case, train, event):
    history = {
        "no columns": pd.DataFrame(),
        "no rows": pd.DataFrame(columns=["season", "event_id"]),
        "only later": train.assign(start_date=pd.Timestamp("2022-03-01")),
        "all out": train,
    }[case]
    if case == "all out":
        event = event.assign(running=False, current_pct=np.nan, signal=np.nan)
    predicted = RidgeCutoffPredictor(COLUMNS).fit(history).predict(event)
    pd.testing.assert_series_equal(predicted, CurrentOrderBaseline().predict(event))


def test_same_day_and_later_events_never_change_the_prediction(train, event):
    model = RidgeCutoffPredictor(COLUMNS)
    expected = model.fit(train).predict(event)
    misleading = pd.concat(
        [cutoffs(7, "2022-03-01"), cutoffs(8, "2023-03-01")], ignore_index=True
    ).assign(signal=lambda frame: -5 * frame["signal"])
    actual = model.fit(pd.concat([misleading, train], ignore_index=True)).predict(event)
    pd.testing.assert_series_equal(actual, expected)
    earlier = misleading.assign(start_date=pd.Timestamp("2021-06-01"), season=2021)
    changed = model.fit(pd.concat([earlier, train], ignore_index=True)).predict(event)
    assert not changed.equals(expected)  # the same rows do count when they are earlier


def test_the_row_order_of_the_history_does_not_matter(train, event):
    for model in models():
        expected = model.fit(train).predict(event)
        shuffled = train.sample(frac=1, random_state=3)
        pd.testing.assert_series_equal(model.fit(shuffled).predict(event), expected)


def test_missing_columns_are_an_error(train, event):
    with pytest.raises(ValueError, match="train frame lacks required columns: \\['signal'\\]"):
        RidgeCutoffPredictor(COLUMNS).fit(train.drop(columns="signal"))
    with pytest.raises(ValueError, match="event frame lacks required columns: \\['current_pct'\\]"):
        RidgeCutoffPredictor(["signal"]).fit(train).predict(event.drop(columns="current_pct"))


# ------------------------------------------------------------------ specs


def test_a_spec_names_itself_and_builds_its_predictor():
    ridge = CutoffModelSpec("ridge", "core", params={"alpha": 10.0}, half_life=2.0)
    boosted = CutoffModelSpec("xgb_regressor", "all", params={"max_depth": 1, "n_estimators": 50})

    assert ridge.name == "b_ridge_a10_core_h2"
    assert boosted.name == "b_xgb_regressor_d1_n50_all"
    built = ridge.factory()()
    assert isinstance(built, RidgeCutoffPredictor)
    assert (built.alpha, built.half_life) == (10.0, 2.0)
    assert built.feature_columns == ridge.feature_columns()
    assert isinstance(boosted.predictor(), XGBCutoffPredictor)
    assert boosted.predictor().params["n_estimators"] == 50
    assert len({ridge, boosted, CutoffModelSpec("ridge", "core", params={"alpha": 10.0})}) == 3


def test_a_mode_b_spec_has_its_own_families_and_feature_sets():
    assert ModelSpec("ridge", "base", params={"alpha": 1.0}).feature_set == "base"
    with pytest.raises(ValueError, match="Unknown feature set 'base'"):
        CutoffModelSpec("ridge", "base", params={"alpha": 1.0})
    with pytest.raises(ValueError, match="Unknown model family 'xgb_ranker'"):
        CutoffModelSpec("xgb_ranker", "all", params={"max_depth": 1, "n_estimators": 5})
    with pytest.raises(ValueError, match="needs the label 'classified'"):
        CutoffModelSpec("ridge", "all", label="all_cars", params={"alpha": 1.0})
    assert "position" in CUTOFF_FEATURE_SETS["core"]
