import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.pipeline import Pipeline
from test_models import (
    FEATURES,
    _seasons_that_disagree,
    by_driver,
    history,
    make_event,
    order,
)

from wrc_predictor.models.boosting import (
    DEFAULT_XGB_PARAMS,
    XGBRankerPredictor,
    XGBRegressorPredictor,
    check_xgb_params,
)
from wrc_predictor.models.interpret import IMPORTANCE_COLUMNS, feature_importance
from wrc_predictor.models.linear import RidgeFeaturePredictor
from wrc_predictor.models.specs import FORBIDDEN_XGB_PARAMS

BOTH = [XGBRegressorPredictor, XGBRankerPredictor]


def make(cls, columns=FEATURES, **kwargs):
    # A fast learning rate: the default 0.05 needs hundreds of trees on these tiny frames.
    return cls(columns, **{"max_depth": 2, "n_estimators": 30, "learning_rate": 0.3, **kwargs})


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


# --- behaviour ---------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize("label", ["classified", "all_cars"])
def test_xgb_learns_the_obvious(cls, label, train, event):
    prediction = make(cls, label=label).fit(train).predict(event)
    # `f_strength` is the true final position, so the predicted order follows it.
    assert prediction.tolist() == event["final_rank"].tolist()


def test_the_ranker_ranks_a_higher_score_better_and_the_regressor_a_lower_one():
    assert XGBRankerPredictor.higher_is_better
    assert not XGBRegressorPredictor.higher_is_better


@pytest.mark.parametrize("cls", BOTH)
def test_xgb_allows_missing_features_without_imputation(cls, train, event):
    event = event.copy()
    event["f_strength"] = np.nan
    event.loc[event["driver_id"] == 1, "f_strength"] = 1.0
    prediction = make(cls).fit(train).predict(by_driver(event))
    assert sorted(prediction) == [1, 2, 3, 4, 5]
    # The only car with a (very good) value is predicted ahead of the cars without one.
    assert prediction.loc[1] == 1


@pytest.mark.parametrize("cls", BOTH)
def test_xgb_is_deterministic(cls, train, event):
    first = make(cls, half_life=1.0).fit(train).predict(event)
    second = make(cls, half_life=1.0).fit(train).predict(event)
    pd.testing.assert_series_equal(first, second)


@pytest.mark.parametrize("cls", BOTH)
def test_shuffled_train_rows_give_the_same_prediction(cls, train, event):
    expected = make(cls).fit(train).predict(event)
    shuffled = train.sample(frac=1.0, random_state=3)
    pd.testing.assert_series_equal(make(cls).fit(shuffled).predict(event), expected)


@pytest.mark.parametrize("cls", BOTH)
def test_recency_weights_can_flip_the_order(cls):
    rows = _seasons_that_disagree()
    event = make_event(20, "2024-05-20", [1, 2, 3, 4, 5], season=2024)
    flat = make(cls, ["f_strength"], max_depth=2, n_estimators=20).fit(rows).predict(event)
    recent = (
        make(cls, ["f_strength"], max_depth=2, n_estimators=20, half_life=0.5)
        .fit(rows)
        .predict(event)
    )
    # Without weights the four old seasons outvote the two recent ones: reversed order.
    assert flat.tolist() == [5, 4, 3, 2, 1]
    assert recent.tolist() == [1, 2, 3, 4, 5]


def test_the_regressor_gets_one_weight_per_row(monkeypatch, train, event):
    seen = {}
    original = xgb.XGBRegressor.fit

    def spy(self, X, y, **kwargs):
        seen.update(kwargs, rows=len(X))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(xgb.XGBRegressor, "fit", spy)
    make(XGBRegressorPredictor, half_life=2.0).fit(train).predict(event)
    assert len(seen["sample_weight"]) == seen["rows"] == 19


def test_the_ranker_gets_one_weight_per_event_and_sorted_query_ids(monkeypatch):
    seen = {}
    original = xgb.XGBRanker.fit

    def spy(self, X, y, **kwargs):
        seen.update(kwargs, y=np.asarray(y))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(xgb.XGBRanker, "fit", spy)
    # Event ids are not chronological; a later season weighs more with a half-life.
    rows = history(
        make_event(40, "2020-05-20", [1, 2, 3], season=2020),
        make_event(30, "2021-05-20", [3, 2, 1], season=2021),
        make_event(10, "2022-05-20", [2, 1, 3, 4], season=2022),
    )
    event = make_event(5, "2022-09-20", [1, 2, 3], season=2022)
    make(XGBRankerPredictor, half_life=1.0).fit(rows).predict(event)

    assert seen["qid"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    np.testing.assert_allclose(seen["sample_weight"], [0.25, 0.5, 1.0])
    # Relevance is size - classified rank: the winner of a four-car event gets 3.
    assert seen["y"].tolist() == [2, 1, 0, 0, 1, 2, 2, 3, 1, 0]


def test_the_ranker_weights_are_one_per_group_without_a_half_life(monkeypatch, train, event):
    seen = {}
    original = xgb.XGBRanker.fit

    def spy(self, X, y, **kwargs):
        seen.update(kwargs)
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(xgb.XGBRanker, "fit", spy)
    make(XGBRankerPredictor).fit(train).predict(event)
    assert seen["sample_weight"].tolist() == [1.0, 1.0, 1.0, 1.0]  # 4 events
    assert seen["qid"].max() == 3


# --- parameters --------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", BOTH)
def test_params_are_the_defaults_plus_the_given_ones(cls):
    predictor = cls(FEATURES, max_depth=3, n_estimators=100, learning_rate=0.1, gamma=0.5)
    assert predictor.params == {
        **DEFAULT_XGB_PARAMS,
        "learning_rate": 0.1,
        "gamma": 0.5,
        "max_depth": 3,
        "n_estimators": 100,
    }
    assert "subsample" not in predictor.params
    assert predictor.label == "classified" and predictor.half_life is None
    model = predictor._new_model()
    assert model.get_params()["objective"] == cls.objective
    assert model.get_params()["max_depth"] == 3


@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize("name", sorted(FORBIDDEN_XGB_PARAMS))
def test_forbidden_params_are_rejected_with_a_reason(cls, name):
    with pytest.raises(ValueError, match=f"Parameter {name} is not allowed: .+"):
        cls(FEATURES, max_depth=2, n_estimators=10, **{name: "x"})


def test_forbidden_params_explain_why():
    for name in ("subsample", "sampling_method"):
        with pytest.raises(ValueError, match="threads"):
            check_xgb_params({name: 0.8})
    with pytest.raises(ValueError, match="fixed per model family"):
        check_xgb_params({"objective": "reg:squarederror"})


@pytest.mark.parametrize("cls", BOTH)
def test_unknown_and_non_scalar_params_are_rejected(cls):
    with pytest.raises(ValueError, match="Unknown XGBoost parameter: learning_rat"):
        cls(FEATURES, max_depth=2, n_estimators=10, learning_rat=0.1)
    with pytest.raises(ValueError, match="colsample_bytree must be a single number or word"):
        cls(FEATURES, max_depth=2, n_estimators=10, colsample_bytree=[0.5])


@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize("value", [0, -1, 2.5, True, "3", None])
def test_max_depth_and_n_estimators_must_be_positive_integers(cls, value):
    with pytest.raises(ValueError, match="max_depth must be an integer of at least 1"):
        cls(FEATURES, max_depth=value, n_estimators=10)
    with pytest.raises(ValueError, match="n_estimators must be an integer of at least 1"):
        cls(FEATURES, max_depth=2, n_estimators=value)


@pytest.mark.parametrize("cls", BOTH)
def test_both_are_required(cls):
    with pytest.raises(TypeError):
        cls(FEATURES, n_estimators=10)
    with pytest.raises(TypeError):
        cls(FEATURES, max_depth=2)


@pytest.mark.parametrize("cls", BOTH)
def test_label_half_life_and_columns_are_validated_by_the_base_class(cls):
    with pytest.raises(ValueError, match="Unknown label"):
        make(cls, label="points")
    with pytest.raises(ValueError, match="half_life"):
        make(cls, half_life=0)
    with pytest.raises(ValueError, match="at least one"):
        make(cls, [])
    with pytest.raises(ValueError, match="points"):
        make(cls, ["points"])


# --- interpretation ----------------------------------------------------------------------------


@pytest.mark.parametrize("cls", BOTH)
def test_feature_importance_of_xgb(cls, train, event):
    predictor = make(cls).fit(train)
    table = feature_importance(predictor, train, start_date=event["start_date"].iloc[0])

    assert (
        list(table.columns)
        == IMPORTANCE_COLUMNS
        == [
            "feature",
            "gain_share",
            "mean_abs_shap",
            "coefficient",
        ]
    )
    assert table["feature"].tolist() == FEATURES
    assert table["gain_share"].sum() == pytest.approx(1.0)
    assert np.isfinite(table["mean_abs_shap"]).all()
    assert table["coefficient"].isna().all()
    strength, noise = table["gain_share"]
    assert strength > noise
    assert table["mean_abs_shap"].iloc[0] > table["mean_abs_shap"].iloc[1] >= 0


def test_feature_importance_uses_the_latest_date_in_the_data_by_default(train):
    predictor = make(XGBRegressorPredictor).fit(train)
    default = feature_importance(predictor, train)
    # The latest event of `train` starts 2022-04-20: the model of its three predecessors.
    explicit = feature_importance(predictor, train, start_date=pd.Timestamp("2022-04-20"))
    pd.testing.assert_frame_equal(default, explicit)
    after = feature_importance(predictor, train, start_date=pd.Timestamp("2022-05-01"))
    assert not default.equals(after)


def test_feature_importance_season_reaches_the_weights(train):
    predictor = make(XGBRankerPredictor, half_life=1.0).fit(train)
    date = pd.Timestamp("2022-05-20")
    assert len(feature_importance(predictor, train, start_date=date, season=2023)) == 2


def test_feature_importance_without_any_split_has_zero_gain_shares(train):
    flat = train.assign(f_strength=1.0, f_noise=1.0)
    table = feature_importance(make(XGBRegressorPredictor).fit(flat), flat)
    assert table["gain_share"].tolist() == [0.0, 0.0]
    assert np.isfinite(table["mean_abs_shap"]).all()


def test_feature_importance_of_ridge_is_the_standardised_coefficient(train):
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)
    table = feature_importance(predictor, train, start_date=pd.Timestamp("2022-05-20"))

    assert list(table.columns) == IMPORTANCE_COLUMNS
    assert table["feature"].tolist() == FEATURES
    assert table[["gain_share", "mean_abs_shap"]].isna().all().all()
    pipeline = predictor.fitted_model_for("2022-05-20")
    assert isinstance(pipeline, Pipeline)
    np.testing.assert_allclose(table["coefficient"], pipeline.named_steps["ridge"].coef_)
    # A higher position is a higher label (worse), and `f_strength` is the position.
    assert table["coefficient"].iloc[0] > abs(table["coefficient"].iloc[1])


def test_the_booster_comes_from_fitted_model_for(train):
    predictor = make(XGBRankerPredictor).fit(train)
    booster = predictor.fitted_model_for("2022-05-20")
    assert isinstance(booster, xgb.Booster)
    assert booster.feature_names == FEATURES


def test_feature_importance_errors(train):
    predictor = make(XGBRegressorPredictor).fit(train)
    date = pd.Timestamp("2022-05-20")
    with pytest.raises(ValueError, match="lacks feature columns: .*f_noise"):
        feature_importance(predictor, train.drop(columns=["f_noise"]), start_date=date)
    with pytest.raises(ValueError, match="data is empty"):
        feature_importance(predictor, train.iloc[0:0], start_date=date)
    with pytest.raises(ValueError, match="start_date"):
        feature_importance(predictor, train.drop(columns=["start_date"]))
    with pytest.raises(ValueError, match="No usable training rows"):
        feature_importance(predictor, train, start_date=pd.Timestamp("2022-01-20"))
    with pytest.raises(ValueError, match="No usable training rows"):
        feature_importance(make(XGBRegressorPredictor), train, start_date=date)


def test_order_helper_is_consistent(train, event):
    # Guards the tie rule the contract tests rely on: equal scores go by driver_id.
    tied = make_event(5, "2022-05-20", [1, 1, 1], drivers=[9, 4, 6])
    for cls in BOTH:
        assert order(
            make(cls).fit(train).predict(by_driver(tied.assign(f_strength=2.0, f_noise=1.0)))
        ) == [
            4,
            6,
            9,
        ]
