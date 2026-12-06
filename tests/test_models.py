import numpy as np
import pandas as pd
import pytest

from wrc_predictor.evaluation.frames import LABEL_COLUMNS, MODE_A_COLUMNS
from wrc_predictor.models.baselines import ChampionshipBaseline
from wrc_predictor.models.boosting import XGBRankerPredictor, XGBRegressorPredictor
from wrc_predictor.models.common import (
    LABELS,
    FeaturePredictor,
    check_feature_columns,
    label_target,
    ranker_relevance,
    recency_weights,
)
from wrc_predictor.models.linear import RidgeFeaturePredictor

FEATURES = ["f_strength", "f_noise"]


def make_event(
    event_id,
    start,
    positions,
    *,
    season=2022,
    drivers=None,
    classified=None,
    noise=None,
    points=None,
    index=None,
):
    """A mode A frame (with labels) plus the features `f_strength` and `f_noise`.

    `positions` is the final position per car (a permutation of 1..n); `f_strength` equals it, so
    the true order is learnable. `classified` (default all True) marks the classified cars.
    """
    n = len(positions)
    drivers = list(range(1, n + 1)) if drivers is None else drivers
    classified = [True] * n if classified is None else classified
    classified_rank = pd.Series([pd.NA] * n, dtype="Int64")
    classified_positions = sorted(p for p, c in zip(positions, classified, strict=True) if c)
    for i, (position, is_classified) in enumerate(zip(positions, classified, strict=True)):
        if is_classified:
            classified_rank[i] = classified_positions.index(position) + 1
    frame = pd.DataFrame(
        {
            "season": pd.Series([season] * n, dtype="int64"),
            "round": pd.Series([1] * n, dtype="int64"),
            "event_id": pd.Series([event_id] * n, dtype="int64"),
            "start_date": pd.Series([pd.Timestamp(start)] * n, dtype="datetime64[ms]"),
            "rally_key": pd.Series(["MON"] * n, dtype="str"),
            "entry_id": pd.Series(range(100, 100 + n), dtype="int64"),
            "driver_id": pd.Series(drivers, dtype="int64"),
            "driver_key": pd.Series([f"driver {d}" for d in drivers], dtype="str"),
            "car_number": pd.Series([str(i + 1) for i in range(n)], dtype="str"),
            "entry_list_order": pd.Series(range(1, n + 1), dtype="Int64"),
            "best_shakedown_ms": pd.Series([None] * n, dtype="Int64"),
            "classified": pd.Series(classified, dtype="bool"),
            "classified_rank": classified_rank,
            "final_rank": pd.Series(positions, dtype="int64"),
            "points": pd.Series([0] * n if points is None else points, dtype="int64"),
        }
    )
    assert list(frame.columns) == list(MODE_A_COLUMNS)
    frame["f_strength"] = np.asarray(positions, dtype="float64")
    frame["f_noise"] = (
        [float((event_id * 7 + i * 3) % 5) for i in range(n)] if noise is None else noise
    )
    if index is not None:
        frame.index = index
    return frame


def history(*frames):
    return pd.concat(frames, ignore_index=True)


def order(predictions):
    """Driver ids (the `driver_id` column is also the row label) from predicted winner to last."""
    return list(predictions.sort_values().index)


def by_driver(event):
    return event.set_index("driver_id", drop=False)


class Probe(FeaturePredictor):
    """Records what the base class hands to the hooks; scores with `f_strength` itself."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fits = []

    def _fit_model(self, X, y, weights, train):
        self.fits.append((X, y, weights, train))

    def _fitted_model(self):
        return self.fits[-1]

    def _score(self, X):
        return X["f_strength"].to_numpy()


class DescendingProbe(Probe):
    higher_is_better = True


@pytest.fixture
def train():
    return history(
        make_event(1, "2022-01-20", [3, 1, 5, 2, 4], noise=[1.0, np.nan, 2.0, 0.0, 3.0]),
        make_event(2, "2022-02-20", [5, 4, 3, 2, 1], points=[0, 5, 10, 15, 25]),
        make_event(3, "2022-03-20", [2, 5, 1, 4, 3], classified=[True, False, True, True, True]),
        make_event(4, "2022-04-20", [4, 3, 2, 1, 5]),
    )


@pytest.fixture
def event():
    return make_event(
        5,
        "2022-05-20",
        [3, 5, 1, 4, 2],
        drivers=[3, 5, 1, 4, 2],
        noise=[np.nan, 1.0, 2.0, 3.0, 4.0],
        index=[30, 10, 20, 50, 40],
    )


PREDICTORS = {
    "ridge": lambda: RidgeFeaturePredictor(FEATURES),
    "ridge_all_cars": lambda: RidgeFeaturePredictor(FEATURES, label="all_cars"),
    "ridge_half_life": lambda: RidgeFeaturePredictor(FEATURES, alpha=0.1, half_life=0.5),
    "probe_descending": lambda: DescendingProbe(FEATURES),
    "xgb_regressor": lambda: XGBRegressorPredictor(FEATURES, max_depth=2, n_estimators=5),
    "xgb_ranker": lambda: XGBRankerPredictor(FEATURES, max_depth=2, n_estimators=5),
    "xgb_ranker_all_cars": lambda: XGBRankerPredictor(
        FEATURES, max_depth=2, n_estimators=5, label="all_cars", half_life=1.0
    ),
}


# --- contract ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PREDICTORS)
def test_contract(name, train, event):
    train_before, event_before = train.copy(), event.copy()
    predictor = PREDICTORS[name]()

    assert predictor.fit(train) is predictor
    prediction = predictor.predict(event)

    assert prediction.index.equals(event.index)
    assert prediction.name == "predicted_rank"
    assert prediction.dtype == "int64"
    assert sorted(prediction) == [1, 2, 3, 4, 5]
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(event, event_before)

    without_labels = event.drop(columns=list(LABEL_COLUMNS))
    pd.testing.assert_series_equal(predictor.predict(without_labels), prediction)
    pd.testing.assert_frame_equal(event, event_before)


@pytest.mark.parametrize("name", PREDICTORS)
@pytest.mark.parametrize(
    "empty", ["no_columns", "no_rows", "mode_a_columns_only", "mode_a_columns_no_rows"]
)
def test_empty_train_gives_the_championship_order(name, empty, train, event):
    frames = {
        "no_columns": pd.DataFrame(),
        "no_rows": train.iloc[0:0],
        "mode_a_columns_only": pd.DataFrame(columns=list(MODE_A_COLUMNS)),
        "mode_a_columns_no_rows": train[list(MODE_A_COLUMNS)].iloc[0:0],
    }
    prediction = PREDICTORS[name]().fit(frames[empty]).predict(event)
    pd.testing.assert_series_equal(prediction, ChampionshipBaseline().predict(event))


@pytest.mark.parametrize("name", PREDICTORS)
def test_predict_without_fit_is_the_championship_order(name, event):
    prediction = PREDICTORS[name]().predict(event)
    pd.testing.assert_series_equal(prediction, ChampionshipBaseline().predict(event))


def test_fallback_is_the_championship_order_and_not_the_model(train, event):
    predictor = RidgeFeaturePredictor(FEATURES)
    trained = predictor.fit(train).predict(event)
    fallback = predictor.fit(train.iloc[0:0]).predict(event)
    assert trained.tolist() == event["final_rank"].tolist()
    assert not trained.equals(fallback)
    pd.testing.assert_series_equal(fallback, ChampionshipBaseline().predict(event))


def test_fallback_when_no_train_row_is_before_the_event(train, event):
    later = train.assign(start_date=pd.Timestamp("2022-06-20"))
    same_day = train.assign(start_date=event["start_date"].iloc[0])
    for rows in (later, same_day):
        prediction = RidgeFeaturePredictor(FEATURES).fit(rows).predict(event)
        pd.testing.assert_series_equal(prediction, ChampionshipBaseline().fit(rows).predict(event))


@pytest.mark.parametrize(
    ("label", "rows"),
    [
        # Events with a single classified car (k < 2) have no `classified` label.
        (
            "classified",
            history(
                make_event(1, "2022-01-20", [1, 2, 3], classified=[True, False, False]),
                make_event(2, "2022-02-20", [1], drivers=[7]),
            ),
        ),
        # Events with a single car (n < 2) have no `all_cars` label.
        (
            "all_cars",
            history(
                make_event(1, "2022-01-20", [1], drivers=[6]),
                make_event(2, "2022-02-20", [1], drivers=[7]),
            ),
        ),
    ],
)
def test_fallback_when_no_row_has_a_usable_label(label, rows, event):
    prediction = RidgeFeaturePredictor(FEATURES, label=label).fit(rows).predict(event)
    pd.testing.assert_series_equal(prediction, ChampionshipBaseline().fit(rows).predict(event))


def test_the_event_itself_and_later_events_change_nothing(train, event):
    reference = RidgeFeaturePredictor(FEATURES).fit(train).predict(event)
    # Reversed positions as fake labels for the event itself, a same-day event and a later one.
    itself = make_event(5, "2022-05-20", [1, 2, 3, 4, 5], drivers=[3, 5, 1, 4, 2])
    same_day = make_event(6, "2022-05-20", [5, 4, 3, 2, 1])
    later = make_event(7, "2022-06-20", [5, 4, 3, 2, 1], points=[99, 0, 0, 0, 0])
    padded = history(train, itself, same_day, later)
    pd.testing.assert_series_equal(
        RidgeFeaturePredictor(FEATURES).fit(padded).predict(event), reference
    )


def test_shuffled_event_rows_give_the_same_ranks_per_car(train, event):
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)
    reference = predictor.predict(event)
    shuffled = event.iloc[[3, 0, 4, 2, 1]]
    ranks = predictor.predict(shuffled)
    assert ranks.index.equals(shuffled.index)
    pd.testing.assert_series_equal(ranks.loc[event.index], reference)


def test_shuffled_train_rows_give_the_same_prediction(train, event):
    expected = RidgeFeaturePredictor(FEATURES).fit(train).predict(event)
    shuffled = train.sample(frac=1.0, random_state=3)
    pd.testing.assert_series_equal(
        RidgeFeaturePredictor(FEATURES).fit(shuffled).predict(event), expected
    )


def test_same_ranks_on_a_train_frame_with_a_gapped_index(train, event):
    expected = RidgeFeaturePredictor(FEATURES).fit(train).predict(event)
    gapped = train.set_axis([10 * i for i in range(len(train))])
    pd.testing.assert_series_equal(
        RidgeFeaturePredictor(FEATURES).fit(gapped).predict(event), expected
    )


def test_train_may_hold_columns_the_predictor_does_not_need(train, event):
    expected = RidgeFeaturePredictor(FEATURES).fit(train).predict(event)
    extra = train.assign(f_other=1.0, mode_b="x")
    pd.testing.assert_series_equal(
        RidgeFeaturePredictor(FEATURES).fit(extra).predict(event), expected
    )


def test_event_without_a_feature_column_raises(train, event):
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)
    with pytest.raises(ValueError, match="f_noise"):
        predictor.predict(event.drop(columns=["f_noise"]))


def _with(frame, **columns):
    frame = frame.copy()
    for name, values in columns.items():
        frame[name] = values
    return frame


@pytest.mark.parametrize(
    ("make_invalid", "message"),
    [
        (lambda e: e.iloc[0:0], "empty"),
        (lambda e: _with(e, event_id=[5, 5, 5, 5, 6]), "exactly one event"),
        (lambda e: _with(e, driver_id=[1, 2, 2, 3, 4]), "duplicate driver_id"),
        (lambda e: _with(e, driver_key=["a", "b", "a", "c", "d"]), "duplicate driver_key"),
        (lambda e: _with(e, driver_key=[None, "b", "c", "d", "e"]), "missing"),
        (lambda e: e.drop(columns=["driver_id"]), "lacks required columns"),
        (lambda e: e.drop(columns=["start_date"]), "lacks required columns"),
        (lambda e: e.drop(columns=["entry_list_order"]), "entry_list_order"),
    ],
)
def test_invalid_event_raises(make_invalid, message, train, event):
    for fitted in (RidgeFeaturePredictor(FEATURES).fit(train), RidgeFeaturePredictor(FEATURES)):
        with pytest.raises(ValueError, match=message):
            fitted.predict(make_invalid(event))


@pytest.mark.parametrize(
    "column", ["points", "driver_key", "start_date", "event_id", "classified_rank", "f_strength"]
)
def test_train_without_a_required_column_raises(column, train):
    with pytest.raises(ValueError, match=column):
        RidgeFeaturePredictor(FEATURES).fit(train.drop(columns=[column]))


def test_train_without_the_columns_of_the_other_label_is_fine(train, event):
    only = train.drop(columns=["classified", "classified_rank"])
    RidgeFeaturePredictor(FEATURES, label="all_cars").fit(only).predict(event)
    with pytest.raises(ValueError, match="classified"):
        RidgeFeaturePredictor(FEATURES, label="classified").fit(only)


# --- labels ------------------------------------------------------------------------------------


@pytest.fixture
def label_train():
    return history(
        # k = 3 classified of 4: the non-classified car has no label.
        make_event(1, "2022-01-20", [1, 2, 3, 4], classified=[True, True, False, True]),
        # k == 1: dropped, also its single classified car.
        make_event(2, "2022-02-20", [2, 1, 3], classified=[False, True, False]),
        # k = 2.
        make_event(3, "2022-03-20", [2, 1], drivers=[8, 9]),
        # n == 1: dropped for all_cars, k == 1 for classified.
        make_event(4, "2022-04-20", [1], drivers=[7]),
    )


def test_label_classified(label_train):
    target = label_target(label_train, "classified")
    # Event 1: cars 0, 1, 3 have classified ranks 1, 2, 3 of k = 3; event 3 rows 7 and 8: 2, 1.
    assert target.to_dict() == {0: 0.0, 1: 0.5, 3: 1.0, 7: 1.0, 8: 0.0}
    assert target.dtype == "float64"
    assert ranker_relevance(label_train, "classified").to_dict() == {0: 2, 1: 1, 3: 0, 7: 0, 8: 1}


def test_label_all_cars(label_train):
    target = label_target(label_train, "all_cars")
    # n = 4, 3 and 2 cars: (final_rank - 1) / (n - 1); the single car of event 4 is dropped.
    assert target.to_dict() == {
        0: 0.0,
        1: 1 / 3,
        2: 2 / 3,
        3: 1.0,
        4: 0.5,
        5: 0.0,
        6: 1.0,
        7: 1.0,
        8: 0.0,
    }
    relevance = ranker_relevance(label_train, "all_cars")
    assert relevance.to_dict() == {0: 3, 1: 2, 2: 1, 3: 0, 4: 1, 5: 2, 6: 0, 7: 0, 8: 1}
    assert relevance.index.equals(target.index)


def test_label_rows_without_labels_are_never_usable():
    live = make_event(2, "2022-02-20", [1, 2, 3])
    live[["classified", "classified_rank", "final_rank", "points"]] = np.nan
    live["classified"] = live["classified"].astype(object)
    done = make_event(1, "2022-01-20", [1, 2])
    both = history(done, live)
    assert label_target(both, "classified").index.tolist() == [0, 1]
    assert label_target(both, "all_cars").index.tolist() == [0, 1]


def test_label_errors(label_train):
    with pytest.raises(ValueError, match="Unknown label"):
        label_target(label_train, "points")
    with pytest.raises(ValueError, match="Unknown label"):
        ranker_relevance(label_train, "points")
    with pytest.raises(ValueError, match="final_rank"):
        label_target(label_train.drop(columns=["final_rank"]), "all_cars")
    with pytest.raises(ValueError, match="event_id"):
        label_target(label_train.drop(columns=["event_id"]), "classified")


def test_recency_weights():
    seasons = pd.Series([2020, 2022, 2024])
    np.testing.assert_array_equal(recency_weights(seasons, 2024, None), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(recency_weights(seasons, 2024, 2.0), [0.25, 0.5, 1.0])
    np.testing.assert_allclose(recency_weights(seasons, 2024, 1.0), [1 / 16, 1 / 4, 1.0])
    assert recency_weights(pd.Series([], dtype="int64"), 2024, 1.0).shape == (0,)


@pytest.mark.parametrize("half_life", [0, -1.0, float("nan"), float("inf")])
def test_recency_weights_reject_a_bad_half_life(half_life):
    with pytest.raises(ValueError, match="half_life"):
        recency_weights(pd.Series([2020]), 2024, half_life)


# --- the base class hooks ----------------------------------------------------------------------


def test_the_hooks_get_sorted_usable_rows_and_weights(train, event):
    # Event 3 holds a non-classified car; the rows arrive shuffled and leave sorted.
    shuffled = train.sample(frac=1.0, random_state=1)
    probe = Probe(FEATURES, half_life=1.0).fit(shuffled)
    probe.predict(event)

    ((X, y, weights, rows),) = probe.fits
    assert len(X) == len(y) == len(weights) == len(rows) == 19  # 20 cars, 1 not classified
    assert (
        rows[["start_date", "event_id", "driver_id"]].apply(tuple, axis=1).is_monotonic_increasing
    )
    assert X.index.equals(pd.RangeIndex(19)) and rows.index.equals(pd.RangeIndex(19))
    assert list(X.columns) == FEATURES
    assert X.dtypes.eq("float64").all()
    assert np.isnan(X["f_noise"]).sum() == 1
    np.testing.assert_array_equal(X["f_strength"], rows["f_strength"])
    np.testing.assert_allclose(weights, 1.0)  # all of 2022
    assert {"classified", "classified_rank", "points", "season"} <= set(rows.columns)
    assert "final_rank" not in rows.columns  # only the columns of the chosen label are kept
    # Event 1: positions [3, 1, 5, 2, 4] sorted by driver id give y = (position - 1) / 4.
    np.testing.assert_allclose(y[:5], [0.5, 0.0, 1.0, 0.25, 0.75])


def test_the_hooks_get_recency_weights():
    old = make_event(1, "2020-05-20", [1, 2, 3], season=2020)
    recent = make_event(2, "2022-05-20", [1, 2, 3], season=2022)
    probe = Probe(FEATURES, half_life=2.0).fit(history(old, recent))
    probe.predict(make_event(3, "2022-09-20", [3, 1, 2], season=2022))
    ((_, _, weights, _),) = probe.fits
    np.testing.assert_allclose(weights, [0.5] * 3 + [1.0] * 3)


def test_the_model_is_fitted_once_per_start_date(train):
    probe = Probe(FEATURES).fit(train)
    first = make_event(5, "2022-05-20", [3, 5, 1, 4, 2])
    same_day = make_event(6, "2022-05-20", [1, 2, 3, 4, 5])
    probe.predict(first)
    probe.predict(same_day)
    assert len(probe.fits) == 1
    probe.predict(make_event(7, "2022-06-20", [1, 2, 3, 4, 5]))
    assert len(probe.fits) == 2
    # The rows before a later start date include the earlier events.
    assert len(probe.fits[1][0]) == 19
    # A new fit forgets the memo.
    probe.fit(train).predict(first)
    assert len(probe.fits) == 3


def test_no_fit_is_made_when_there_is_nothing_to_learn_from(event):
    probe = Probe(FEATURES).fit(pd.DataFrame())
    probe.predict(event)
    assert probe.fits == []


def test_higher_is_better_reverses_the_order(train, event):
    descending = DescendingProbe(FEATURES).fit(train).predict(event)
    ascending = Probe(FEATURES).fit(train).predict(event)
    assert order(descending.set_axis(event["driver_id"])) == [5, 4, 3, 2, 1]
    assert order(ascending.set_axis(event["driver_id"])) == [1, 2, 3, 4, 5]
    # Ties go by driver_id in both directions.
    tied = make_event(5, "2022-05-20", [1, 1, 1], drivers=[9, 4, 6])
    assert order(Probe(FEATURES).fit(train).predict(by_driver(tied))) == [4, 6, 9]
    assert order(DescendingProbe(FEATURES).fit(train).predict(by_driver(tied))) == [4, 6, 9]


def test_fitted_model_for_trains_on_the_rows_before_the_date_and_reuses_the_memo(train, event):
    probe = Probe(FEATURES).fit(train)
    model = probe.fitted_model_for("2022-05-20")
    assert model is probe.fits[0]
    assert len(model[0]) == 19  # the four events before the date
    # `predict` for an event starting that day and a repeated call train nothing again.
    probe.predict(event)
    assert probe.fitted_model_for(pd.Timestamp("2022-05-20")) is model
    assert len(probe.fits) == 1
    # A date inside the history uses only the earlier events.
    assert len(probe.fitted_model_for(pd.Timestamp("2022-02-20"))[0]) == 5


def test_fitted_model_for_season_only_changes_the_recency_weights():
    old = make_event(1, "2020-05-20", [1, 2, 3], season=2020)
    probe = Probe(FEATURES, half_life=2.0).fit(old)
    # The default season is the year of the date: the 2020 rows are 2 seasons old in 2022.
    probe.fitted_model_for("2022-05-20")
    probe.fitted_model_for("2022-05-20", season=2024)
    np.testing.assert_allclose(probe.fits[0][2], 0.5)
    np.testing.assert_allclose(probe.fits[1][2], 0.25)


def test_fitted_model_for_returns_the_pipeline_of_ridge(train):
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)
    assert predictor.fitted_model_for("2022-05-20") is predictor._pipeline


@pytest.mark.parametrize("rows", ["no_columns", "no_rows", "none_before", "no_label"])
def test_fitted_model_for_raises_without_usable_rows(rows, train):
    frames = {
        "no_columns": pd.DataFrame(),
        "no_rows": train.iloc[0:0],
        "none_before": train,
        "no_label": train.assign(classified=False),
    }
    date = "2022-01-20" if rows == "none_before" else "2022-05-20"
    with pytest.raises(ValueError, match="No usable training rows before"):
        RidgeFeaturePredictor(FEATURES).fit(frames[rows]).fitted_model_for(date)
    with pytest.raises(ValueError, match="No usable training rows"):
        RidgeFeaturePredictor(FEATURES).fitted_model_for(date)


def test_unimplemented_hooks_raise():
    base = FeaturePredictor(FEATURES)
    with pytest.raises(NotImplementedError):
        base._fitted_model()
    with pytest.raises(NotImplementedError):
        base._fit_model(pd.DataFrame(), np.empty(0), np.empty(0), pd.DataFrame())
    with pytest.raises(NotImplementedError):
        base._score(pd.DataFrame())


# --- ridge -------------------------------------------------------------------------------------


@pytest.mark.parametrize("label", LABELS)
def test_ridge_learns_the_obvious(label, train, event):
    prediction = RidgeFeaturePredictor(FEATURES, label=label).fit(train).predict(event)
    # `f_strength` is the true final position, so the predicted order follows it.
    assert prediction.tolist() == event["final_rank"].tolist()


def test_ridge_is_deterministic(train, event):
    first = RidgeFeaturePredictor(FEATURES, alpha=3.0).fit(train).predict(event)
    second = RidgeFeaturePredictor(FEATURES, alpha=3.0).fit(train).predict(event)
    pd.testing.assert_series_equal(first, second)


def test_ridge_imputes_with_the_median_of_the_training_rows_only(train, event):
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)
    prediction = predictor.predict(event)
    imputer = predictor._pipeline.named_steps["simpleimputer"]
    usable = train.loc[train["start_date"] < event["start_date"].iloc[0]]
    np.testing.assert_allclose(
        imputer.statistics_, [usable["f_strength"].median(), usable["f_noise"].median()]
    )
    # Driver 3 has a missing f_noise (and the train median, 2.0, would be its value), so the order
    # is the one of a car with f_noise == the median; the strong signal still decides.
    assert prediction.tolist() == event["final_rank"].tolist()


def test_ridge_imputed_value_equals_the_median_car():
    # f_strength of the train median is 3: a car without f_strength ties with the car at 3.
    rows = history(*[make_event(i, f"2022-0{i}-20", [1, 2, 3, 4, 5]) for i in range(1, 4)])
    event = make_event(9, "2022-09-20", [1, 3, 2, 4, 5], drivers=[1, 3, 9, 4, 5])
    event.loc[event["driver_id"] == 9, "f_strength"] = np.nan
    event.loc[event["driver_id"] == 3, "f_strength"] = 3.0
    event["f_noise"] = 0.0
    prediction = RidgeFeaturePredictor(["f_strength"]).fit(rows).predict(by_driver(event))
    # Cars 3 and 9 are equal, driver_id breaks the tie.
    assert order(prediction) == [1, 3, 9, 4, 5]


def test_ridge_survives_a_feature_that_is_missing_in_all_training_rows(train, event):
    train = train.assign(f_empty=np.nan)
    event = event.assign(f_empty=np.nan)
    prediction = RidgeFeaturePredictor([*FEATURES, "f_empty"]).fit(train).predict(event)
    assert prediction.tolist() == event["final_rank"].tolist()


def _seasons_that_disagree():
    old = [
        make_event(i + 1, f"{2016 + i}-05-20", [5, 4, 3, 2, 1], season=2016 + i) for i in range(4)
    ]
    # In 2016-2019 the high `f_strength` wins (strength = 6 - position); since 2022 the low one.
    for frame in old:
        frame["f_strength"] = 6.0 - frame["final_rank"]
    recent = [
        make_event(10 + i, f"{2022 + i}-05-20", [1, 2, 3, 4, 5], season=2022 + i) for i in range(2)
    ]
    return history(*old, *recent)


def test_half_life_reaches_the_weights_and_can_flip_the_order():
    rows = _seasons_that_disagree()
    event = make_event(20, "2024-05-20", [1, 2, 3, 4, 5], season=2024)
    event["f_noise"] = 0.0
    flat = RidgeFeaturePredictor(["f_strength"]).fit(rows).predict(event)
    recent = RidgeFeaturePredictor(["f_strength"], half_life=0.5).fit(rows).predict(event)
    # Without weights the four old seasons outvote the two recent ones: reversed order.
    assert flat.tolist() == [5, 4, 3, 2, 1]
    assert recent.tolist() == [1, 2, 3, 4, 5]


def test_ridge_passes_the_weights_to_the_pipeline(monkeypatch):
    seen = {}
    original = RidgeFeaturePredictor._fit_model

    def spy(self, X, y, weights, train):
        seen["weights"] = weights
        return original(self, X, y, weights, train)

    monkeypatch.setattr(RidgeFeaturePredictor, "_fit_model", spy)
    rows = history(
        make_event(1, "2020-05-20", [1, 2, 3], season=2020),
        make_event(2, "2022-05-20", [1, 2, 3], season=2022),
    )
    event = make_event(3, "2022-09-20", [3, 1, 2], season=2022)
    RidgeFeaturePredictor(FEATURES, half_life=2.0).fit(rows).predict(event)
    np.testing.assert_allclose(seen["weights"], [0.5] * 3 + [1.0] * 3)


# --- validation --------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0, -1.0, float("nan"), float("inf")])
def test_ridge_rejects_a_bad_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        RidgeFeaturePredictor(FEATURES, alpha=alpha)


@pytest.mark.parametrize("label", ["points", "", "classified "])
def test_unknown_label_raises(label):
    with pytest.raises(ValueError, match="Unknown label"):
        RidgeFeaturePredictor(FEATURES, label=label)


@pytest.mark.parametrize("half_life", [0, -2.0, float("nan"), float("inf")])
def test_bad_half_life_raises(half_life):
    with pytest.raises(ValueError, match="half_life"):
        RidgeFeaturePredictor(FEATURES, half_life=half_life)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ([], "at least one"),
        (["a", "b", "a"], "unique"),
        (["a", "classified"], "classified"),
        (["a", "classified_rank"], "classified_rank"),
        (["final_rank"], "final_rank"),
        (["points"], "points"),
        (["ever_out"], "ever_out"),
        (["a", "pace_pct"], "pace_pct"),
        (["pace_stages"], "pace_stages"),
        (["driver_id"], "driver_id"),
        (["driver_key"], "driver_key"),
        (["event_id", "season"], "event_id"),
    ],
)
def test_bad_feature_columns_raise(columns, message):
    with pytest.raises(ValueError, match=message):
        check_feature_columns(columns)
    with pytest.raises(ValueError, match=message):
        RidgeFeaturePredictor(columns)


def test_good_feature_columns_come_back_as_a_list():
    assert check_feature_columns(("f_a", "entry_list_order", "best_shakedown_ms")) == [
        "f_a",
        "entry_list_order",
        "best_shakedown_ms",
    ]


def test_defaults_are_the_documented_ones():
    predictor = RidgeFeaturePredictor(FEATURES)
    assert (predictor.alpha, predictor.label, predictor.half_life) == (1.0, "classified", None)
    assert predictor.feature_columns == FEATURES
    assert not predictor.higher_is_better
