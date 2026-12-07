import subprocess
import sys

import pandas as pd
import pytest
from test_models import history, make_event

from wrc_predictor.features.build import FEATURE_GROUPS, FeatureConfig
from wrc_predictor.models.boosting import XGBRankerPredictor, XGBRegressorPredictor
from wrc_predictor.models.linear import RidgeFeaturePredictor
from wrc_predictor.models.specs import (
    FAMILY_PARAMS,
    FEATURE_SETS,
    FORBIDDEN_XGB_PARAMS,
    MODEL_FAMILIES,
    TUNING_HALF_LIVES,
    TUNING_LABEL,
    XGB_PARAMETER_NAMES,
    ModelSpec,
)
from wrc_predictor.paths import ROOT

XGB = {"max_depth": 2, "n_estimators": 100}


def spec(family="xgb_ranker", **kwargs):
    kwargs.setdefault("params", XGB if family != "ridge" else {"alpha": 1.0})
    return ModelSpec(family, **kwargs)


# --- names -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "name"),
    [
        (ModelSpec("ridge", "kept", params={"alpha": 10.0}), "ridge_a10_kept"),
        (ModelSpec("ridge", "base", params={"alpha": 0.1}), "ridge_a0.1_base"),
        (ModelSpec("ridge", params={"alpha": 100}, half_life=2.0), "ridge_a100_all_h2"),
        (ModelSpec("xgb_regressor", params=XGB), "xgb_regressor_d2_n100_all"),
        (ModelSpec("xgb_ranker", "kept", params=XGB, half_life=2.0), "xgb_ranker_d2_n100_kept_h2"),
        (
            ModelSpec("xgb_ranker", params={"n_estimators": 50, "max_depth": 3}),
            "xgb_ranker_d3_n50_all",
        ),
        (
            ModelSpec("xgb_ranker", "base", label="all_cars", params=XGB, half_life=0.5),
            "xgb_ranker_d2_n100_base_h0.5_all_cars",
        ),
        (ModelSpec("ridge", label="all_cars", params={"alpha": 1}), "ridge_a1_all_all_cars"),
        (
            ModelSpec("xgb_regressor", params={**XGB, "learning_rate": 0.1, "tree_method": "hist"}),
            "xgb_regressor_d2_n100_learning_rate0.1_tree_methodhist_all",
        ),
    ],
)
def test_names(model, name):
    assert model.name == name


def test_names_are_unique_per_setting():
    models = [
        spec("ridge"),
        spec("ridge", feature_set="kept"),
        spec("ridge", half_life=2.0),
        spec("ridge", label="all_cars"),
        spec("ridge", params={"alpha": 2.0}),
        spec("xgb_regressor"),
        spec("xgb_ranker"),
        spec("xgb_ranker", params={"max_depth": 3, "n_estimators": 100}),
    ]
    assert len({model.name for model in models}) == len(models)


def test_a_whole_float_param_is_written_without_a_trailing_zero():
    model = ModelSpec("xgb_regressor", params={**XGB, "gamma": 1.0, "reg_lambda": 2.5})
    assert model.name == "xgb_regressor_d2_n100_gamma1_reg_lambda2.5_all"


# --- the spec itself ---------------------------------------------------------------------------


def test_defaults():
    model = ModelSpec("ridge", params={"alpha": 1.0})
    assert (model.feature_set, model.label, model.half_life) == ("all", TUNING_LABEL, None)


def test_params_are_sorted_and_immutable():
    model = ModelSpec("xgb_regressor", params={"n_estimators": 10, "max_depth": 1, "gamma": 0.5})
    assert list(model.params) == ["gamma", "max_depth", "n_estimators"]
    with pytest.raises(TypeError):
        model.params["gamma"] = 1.0
    with pytest.raises(AttributeError):
        model.family = "ridge"
    # The spec keeps its own copy of the mapping it was given.
    source = {"alpha": 1.0}
    kept = ModelSpec("ridge", params=source)
    source["alpha"] = 5.0
    assert kept.params["alpha"] == 1.0


def test_equality_and_hash_follow_the_settings():
    a = ModelSpec("xgb_regressor", params={"n_estimators": 100, "max_depth": 2})
    b = ModelSpec("xgb_regressor", params={"max_depth": 2, "n_estimators": 100})
    assert a == b and hash(a) == hash(b)
    assert len({a, b, spec("xgb_regressor", half_life=2.0)}) == 2
    assert a != spec("ridge")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"family": "xgb_ndcg", "params": XGB}, "Unknown model family 'xgb_ndcg'"),
        ({"family": "ridge", "params": {"alpha": 1.0}, "feature_set": "some"}, "Unknown feature"),
        ({"family": "ridge", "params": {"alpha": 1.0}, "label": "points"}, "Unknown label"),
        ({"family": "ridge", "params": {"alpha": 1.0}, "half_life": 0}, "half_life"),
        ({"family": "ridge", "params": {"alpha": 1.0}, "half_life": float("nan")}, "half_life"),
        ({"family": "ridge"}, r"Model ridge needs the parameters \['alpha'\]"),
        ({"family": "ridge", "params": {"alpha": 1.0, "beta": 2}}, "only alpha is allowed"),
        ({"family": "ridge", "params": {"alpha": "ten"}}, "alpha must be a number"),
        ({"family": "ridge", "params": {"alpha": True}}, "alpha must be a number"),
        ({"family": "ridge", "params": {"alpha": 0}}, "alpha must be a finite number above 0"),
        ({"family": "ridge", "params": {"alpha": -1.0}}, "alpha"),
        ({"family": "xgb_ranker"}, r"needs the parameters \['max_depth', 'n_estimators'\]"),
        ({"family": "xgb_ranker", "params": {"max_depth": 2}}, r"\['n_estimators'\]"),
        ({"family": "xgb_regressor", "params": {"n_estimators": 2}}, r"\['max_depth'\]"),
        (
            {"family": "xgb_ranker", "params": {**XGB, "subsample": 0.8}},
            "Parameter subsample is not allowed",
        ),
        (
            {"family": "xgb_ranker", "params": {**XGB, "sampling_method": "uniform"}},
            "Parameter sampling_method is not allowed",
        ),
        (
            {"family": "xgb_regressor", "params": {**XGB, "early_stopping_rounds": 5}},
            "Parameter early_stopping_rounds is not allowed: .*validation set",
        ),
        (
            {"family": "xgb_regressor", "params": {**XGB, "booster": "gblinear"}},
            "Parameter booster is not allowed: .*tree booster",
        ),
        (
            {"family": "xgb_ranker", "params": {**XGB, "device": "cuda"}},
            "Parameter device is not allowed: .*CPU",
        ),
        (
            {"family": "xgb_regressor", "params": {**XGB, "objective": "rank:ndcg"}},
            "Parameter objective is not allowed",
        ),
        (
            {"family": "xgb_regressor", "params": {**XGB, "learning_rat": 0.1}},
            "Unknown XGBoost parameter: learning_rat",
        ),
        (
            {"family": "xgb_regressor", "params": {**XGB, "gamma": [1]}},
            "gamma must be a single number or word",
        ),
        (
            {"family": "xgb_regressor", "params": {"max_depth": 0, "n_estimators": 1}},
            "max_depth must be an integer of at least 1",
        ),
        (
            {"family": "xgb_regressor", "params": {"max_depth": 1, "n_estimators": 1.5}},
            "n_estimators must be an integer of at least 1",
        ),
    ],
)
def test_validation_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ModelSpec(**kwargs)


def test_alpha_is_ridge_only_and_reg_alpha_is_the_xgboost_name():
    assert ModelSpec("xgb_regressor", params={**XGB, "reg_alpha": 1.0}).name.endswith("_all")
    with pytest.raises(ValueError, match="Unknown XGBoost parameter: alpha"):
        ModelSpec("xgb_regressor", params={**XGB, "alpha": 1.0})


# --- feature sets and predictors ---------------------------------------------------------------


def test_feature_sets_are_groups_of_the_feature_table():
    assert list(FEATURE_SETS) == ["base", "kept", "all"]
    assert FEATURE_SETS["all"] == tuple(FEATURE_GROUPS)
    for groups in FEATURE_SETS.values():
        assert set(groups) <= set(FEATURE_GROUPS)
        assert list(groups) == [group for group in FEATURE_GROUPS if group in groups]
    assert MODEL_FAMILIES == tuple(FAMILY_PARAMS) == ("ridge", "xgb_regressor", "xgb_ranker")


@pytest.mark.parametrize(("feature_set", "columns"), [("base", 3), ("kept", 13), ("all", 26)])
def test_feature_columns_per_set(feature_set, columns):
    found = spec("ridge", feature_set=feature_set).feature_columns()
    assert len(found) == columns
    assert found[:3] == ["champ_rank_pct", "champ_points_share", "champ_prev_points_share"]


def test_feature_columns_follow_the_feature_config_but_not_its_groups():
    config = FeatureConfig(groups=("entry_list",), form_windows=(2, 5, 8), team_window=3)
    columns = spec("ridge", feature_set="kept").feature_columns(config)
    assert columns == [
        "champ_rank_pct",
        "champ_points_share",
        "champ_prev_points_share",
        "driver_pace_mean_2",
        "driver_pace_mean_5",
        "driver_pace_mean_8",
        "team_result_mean",
        "team_points_mean",
        "team_pace_mean",
        "shakedown_rank_pct",
        "shakedown_gap_pct",
        "shakedown_missing",
        "driver_out_rate_shrunk",
        "team_out_rate_shrunk",
    ]


@pytest.mark.parametrize(
    ("family", "cls"),
    [
        ("ridge", RidgeFeaturePredictor),
        ("xgb_regressor", XGBRegressorPredictor),
        ("xgb_ranker", XGBRankerPredictor),
    ],
)
def test_predictor_is_built_from_the_spec(family, cls):
    model = spec(family, feature_set="kept", label="all_cars", half_life=2.0)
    predictor = model.predictor()
    assert type(predictor) is cls
    assert predictor.feature_columns == model.feature_columns()
    assert (predictor.label, predictor.half_life) == ("all_cars", 2.0)
    if family == "ridge":
        assert predictor.alpha == 1.0
    else:
        assert (predictor.params["max_depth"], predictor.params["n_estimators"]) == (2, 100)


def test_factory_gives_fresh_predictors_and_follows_the_config():
    model = spec("xgb_regressor", feature_set="base")
    factory = model.factory()
    first, second = factory(), factory()
    assert first is not second and first.feature_columns == second.feature_columns
    narrow = model.factory(FeatureConfig(form_windows=(2,)))()
    assert narrow.feature_columns == model.feature_columns()


def test_a_factory_predictor_fits_and_predicts():
    columns = spec("ridge", feature_set="base").feature_columns()

    def frame(event_id, start, positions):
        rows = make_event(event_id, start, positions)
        return rows.assign(**{column: rows["f_strength"] for column in columns})

    train = history(
        frame(1, "2022-01-20", [3, 1, 5, 2, 4]), frame(2, "2022-02-20", [5, 4, 3, 2, 1])
    )
    event = frame(3, "2022-03-20", [2, 1, 3, 5, 4])
    ridge = spec("ridge", feature_set="base").factory()().fit(train).predict(event)
    assert ridge.tolist() == [2, 1, 3, 5, 4]


# --- lazy import -------------------------------------------------------------------------------


def _run(code):
    return subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()


def test_config_and_ridge_specs_never_import_xgboost():
    code = (
        "import sys\n"
        "import wrc_predictor.config\n"
        "from wrc_predictor.models.specs import ModelSpec\n"
        "ModelSpec('ridge', params={'alpha': 1.0}).predictor()\n"
        "print('xgboost' in sys.modules)"
    )
    assert _run(code) == "False"


def test_importing_the_cli_never_imports_xgboost():
    code = "import sys\nimport wrc_predictor.cli\nprint('xgboost' in sys.modules)"
    assert _run(code) == "False"


def test_importing_the_cli_never_imports_scikit_learn():
    # scikit-learn takes seconds to import and every `wrc` command, also the hourly ones of the
    # scheduled workflow, imports the CLI.
    code = "import sys\nimport wrc_predictor.cli\nprint('sklearn' in sys.modules)"
    assert _run(code) == "False"


def test_validating_a_ridge_spec_never_imports_scikit_learn():
    # scikit-learn takes seconds to import; every `wrc` command validates the model section.
    code = (
        "import sys\n"
        "from wrc_predictor.models.specs import ModelSpec\n"
        "ModelSpec('ridge', params={'alpha': 1.0})\n"
        "assert 'sklearn' not in sys.modules\n"
        "ModelSpec('ridge', params={'alpha': 1.0}).predictor()\n"
        "print('sklearn' in sys.modules)"
    )
    assert _run(code) == "True"


def test_validating_any_spec_never_imports_xgboost():
    code = (
        "import sys\n"
        "from wrc_predictor.models.specs import ModelSpec\n"
        "for family in ('xgb_regressor', 'xgb_ranker'):\n"
        "    ModelSpec(family, params={'max_depth': 1, 'n_estimators': 1})\n"
        "assert 'xgboost' not in sys.modules\n"
        "ModelSpec('xgb_ranker', params={'max_depth': 1, 'n_estimators': 1}).predictor()\n"
        "print('xgboost' in sys.modules)"
    )
    assert _run(code) == "True"


def test_loading_a_config_with_all_three_families_never_imports_xgboost(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model:\n"
        "  final: xgb_ranker\n"
        "  tuned:\n"
        "    ridge: {feature_set: kept, label: classified, params: {alpha: 10.0}, half_life: 2.0}\n"
        "    xgb_regressor: {feature_set: all, label: classified,\n"
        "      params: {max_depth: 2, n_estimators: 100}, half_life: null}\n"
        "    xgb_ranker: {feature_set: base, label: classified,\n"
        "      params: {max_depth: 1, n_estimators: 50}, half_life: null}\n",
        encoding="utf-8",
    )
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from wrc_predictor.config import load_config\n"
        "config = load_config(Path(sys.argv[1]))\n"
        "assert len(config.model.specs()) == 3 and config.model.final_spec() is not None\n"
        "print('xgboost' in sys.modules or 'sklearn' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(path)],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert result.stdout.strip() == "False"


def test_the_static_xgboost_parameter_names_are_the_installed_ones():
    import xgboost as xgb

    live = set(xgb.XGBRegressor().get_params()) | set(xgb.XGBRanker().get_params())
    assert XGB_PARAMETER_NAMES == live
    assert set(FORBIDDEN_XGB_PARAMS) <= XGB_PARAMETER_NAMES


# --- consistency with the committed feature experiment log -------------------------------------


@pytest.fixture(scope="module")
def log():
    path = ROOT / "output" / "backtests" / "backtest_features.csv"
    return pd.read_csv(path).set_index("experiment")


def test_kept_feature_set_is_the_kept_row_of_the_log(log):
    assert FEATURE_SETS["kept"] == tuple(log.loc["kept", "groups"].split("+"))
    assert FEATURE_SETS["base"] == tuple(log.loc["base", "groups"].split("+"))
    assert log.loc["kept", "features"] == len(spec("ridge", feature_set="kept").feature_columns())
    assert log.loc["base", "features"] == len(spec("ridge", feature_set="base").feature_columns())


def test_tuning_label_is_the_label_of_the_base_row(log):
    assert TUNING_LABEL == log.loc["base", "label"] == log.loc["kept", "label"]


def test_tuning_half_lives_are_none_and_the_better_of_the_logged_ones(log):
    scores = log["position_score"]
    better = 2.0 if scores["kept_h2"] >= scores["kept_h4"] else 4.0
    assert TUNING_HALF_LIVES == (None, better)
    # The half-life beat the unweighted `kept` row, which is why it is searched at all.
    assert scores[f"kept_h{better:g}"] > scores["kept"]
