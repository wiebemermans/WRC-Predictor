import re
from datetime import date
from pathlib import Path

import pytest
import yaml

from wrc_predictor.config import (
    ApiConfig,
    BacktestConfig,
    ConfigError,
    ModelConfig,
    PathsConfig,
    PredictConfig,
    ProjectConfig,
    SeasonsConfig,
    TunedModel,
    load_config,
    parse_config,
)
from wrc_predictor.data.client import DEFAULT_BASE_URL, MIN_INTERVAL_SECONDS
from wrc_predictor.models.baselines import MODE_A_BASELINES, MODE_B_BASELINES
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.paths import CONFIG_PATH


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_committed_config_loads_with_defaults():
    config = load_config(CONFIG_PATH)

    # Every section has its default except the tuned models (which tests/test_model_choice.py
    # checks against the committed tuning file).
    assert config.model_copy(update={"model": ModelConfig()}) == ProjectConfig()
    assert set(config.model.specs()) == {"ridge", "xgb_regressor", "xgb_ranker"}
    assert config.model.final_spec() is not None
    assert config.seasons == SeasonsConfig(first=2018, last=None)
    assert config.api.base_url == DEFAULT_BASE_URL
    assert config.api.min_interval_seconds == MIN_INTERVAL_SECONDS
    assert config.paths == PathsConfig(
        raw_dir=Path("data/raw"), tables_dir=Path("data/tables"), output_dir=Path("output")
    )
    assert config.backtest == BacktestConfig(first_season=2019)


def test_missing_sections_get_defaults():
    assert parse_config({}) == ProjectConfig()
    assert parse_config({"api": {}}).seasons == SeasonsConfig()


def test_last_defaults_to_current_year():
    assert SeasonsConfig().resolved_last(date(2027, 2, 1)) == 2027
    assert SeasonsConfig(last=2025).resolved_last(date(2027, 2, 1)) == 2025


def test_base_url_gets_trailing_slash():
    config = ApiConfig(base_url="https://example.com/api")

    assert config.base_url == "https://example.com/api/"
    assert ApiConfig(base_url="https://example.com/api/").base_url == "https://example.com/api/"


def test_paths_resolve_against_root_and_absolute_paths_stay(tmp_path):
    absolute = tmp_path / "elsewhere" / "tables"
    relative = PathsConfig()
    configured = PathsConfig(raw_dir=Path("cache/raw"), tables_dir=absolute)

    assert relative.raw_path(root=tmp_path) == tmp_path / "data" / "raw"
    assert relative.tables_path(root=tmp_path) == tmp_path / "data" / "tables"
    assert configured.raw_path(root=tmp_path) == tmp_path / "cache" / "raw"
    assert configured.tables_path(root=tmp_path) == absolute


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "The configuration is empty"),
        ([1, 2], "must be a mapping of sections"),
        ({"models": {}}, "Unknown key 'models' in the configuration"),
        ({"seasons": {"start": 2018}}, "Unknown key 'start' in seasons"),
        ({"api": {"url": "https://example.com/"}}, "Unknown key 'url' in api"),
        ({"paths": {"cache": "x"}}, "Unknown key 'cache' in paths"),
        ({"seasons": {"first": 2017}}, r"seasons\.first: first must be 2018 or later"),
        ({"seasons": {"first": "2018"}}, r"seasons\.first: Input should be a valid integer"),
        ({"seasons": {"first": True}}, r"seasons\.first: Input should be a valid integer"),
        ({"seasons": {"first": 2020, "last": 2019}}, r"seasons\.last: last must be empty"),
        ({"api": {"min_interval_seconds": 0.4}}, r"api\.min_interval_seconds: .*at least 0.5"),
        ({"api": {"min_interval_seconds": True}}, r"api\.min_interval_seconds: .*not a boolean"),
        ({"api": {"base_url": "http://example.com/"}}, r"api\.base_url: .*https://"),
        ({"paths": {"raw_dir": 5}}, r"paths\.raw_dir: "),
        ({"paths": {"tables_dir": ["data"]}}, r"paths\.tables_dir: "),
        ({"paths": {"output_dir": 5}}, r"paths\.output_dir: "),
        ({"backtest": {"first": 2019}}, "Unknown key 'first' in backtest"),
        (
            {"backtest": {"first_season": 2017}},
            r"backtest\.first_season: first_season must be 2018",
        ),
        (
            {"backtest": {"first_season": "2019"}},
            r"backtest\.first_season: Input should be a valid",
        ),
        ({"backtest": {"first_season": True}}, r"backtest\.first_season: Input should be a valid"),
        (
            {"backtest": {"first_season": 2019.5}},
            r"backtest\.first_season: Input should be a valid",
        ),
    ],
)
def test_invalid_config(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


def test_load_config_missing_file_names_path(tmp_path):
    path = tmp_path / "missing.yaml"

    with pytest.raises(ConfigError, match=re.escape(f"Configuration file not found: {path}")):
        load_config(path)


def test_load_config_invalid_yaml_names_path(tmp_path):
    path = _write(tmp_path / "config.yaml", "seasons: [unclosed\n")

    with pytest.raises(ConfigError, match=rf"{re.escape(str(path))} is not valid YAML"):
        load_config(path)


def test_load_config_error_is_prefixed_with_path(tmp_path):
    path = _write(tmp_path / "config.yaml", yaml.safe_dump({"seasons": {"start": 2018}}))

    with pytest.raises(
        ConfigError, match=rf"^{re.escape(str(path))}: Unknown key 'start' in seasons$"
    ):
        load_config(path)


def test_load_config_empty_file_names_path(tmp_path):
    path = _write(tmp_path / "config.yaml", "")

    with pytest.raises(ConfigError, match=rf"^{re.escape(str(path))}: The configuration is empty$"):
        load_config(path)


def test_backtest_and_output_defaults():
    config = ProjectConfig()

    assert config.backtest.first_season == 2019
    assert config.paths.output_dir == Path("output")
    assert parse_config({"backtest": {}}).backtest == BacktestConfig()
    assert parse_config({"paths": {"raw_dir": "x"}}).paths.output_dir == Path("output")


def test_first_season_accepts_the_first_supported_season():
    assert parse_config({"backtest": {"first_season": 2018}}).backtest.first_season == 2018
    assert parse_config({"backtest": {"first_season": 2024}}).backtest.first_season == 2024


def test_output_path_resolves_against_root_and_absolute_paths_stay(tmp_path):
    absolute = tmp_path / "elsewhere" / "output"

    assert PathsConfig().output_path(root=tmp_path) == tmp_path / "output"
    assert PathsConfig(output_dir=Path("results/x")).output_path(root=tmp_path) == (
        tmp_path / "results" / "x"
    )
    assert PathsConfig(output_dir=absolute).output_path(root=tmp_path) == absolute


def test_backtest_settings_are_read_from_a_file(tmp_path):
    path = _write(
        tmp_path / "config.yaml",
        yaml.safe_dump(
            {
                "paths": {"output_dir": str(tmp_path / "out")},
                "backtest": {"first_season": 2022},
            }
        ),
    )

    config = load_config(path)

    assert config.backtest.first_season == 2022
    assert config.paths.output_path() == tmp_path / "out"


def test_sections_are_frozen():
    with pytest.raises(ValueError, match="frozen"):
        BacktestConfig().first_season = 2020


# --- predict section ---------------------------------------------------------------------------


def test_predict_defaults_are_the_live_baselines():
    config = ProjectConfig()

    assert config.predict == PredictConfig(
        mode_a_model="championship", mode_b_model="current_order"
    )
    assert parse_config({"predict": {}}).predict == PredictConfig()


@pytest.mark.parametrize("name", sorted(MODE_A_BASELINES))
def test_predict_accepts_every_mode_a_baseline(name):
    assert parse_config({"predict": {"mode_a_model": name}}).predict.mode_a_model == name


@pytest.mark.parametrize("name", sorted(MODE_B_BASELINES))
def test_predict_accepts_every_mode_b_baseline(name):
    assert parse_config({"predict": {"mode_b_model": name}}).predict.mode_b_model == name


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            {"predict": {"mode_a_model": "current_order"}},
            r"predict\.mode_a_model: mode_a_model must be one of championship, entry_list, "
            r"model, previous_edition, shakedown, got 'current_order'",
        ),
        (
            {"predict": {"mode_b_model": "championship"}},
            r"predict\.mode_b_model: mode_b_model must be one of current_order, "
            r"got 'championship'",
        ),
        ({"predict": {"mode_a_model": 3}}, r"predict\.mode_a_model: "),
        ({"predict": {"model": "x"}}, "Unknown key 'model' in predict"),
    ],
)
def test_invalid_predict_section(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


def test_predict_models_are_read_from_a_file(tmp_path):
    path = _write(
        tmp_path / "config.yaml",
        yaml.safe_dump({"predict": {"mode_a_model": "shakedown"}}),
    )

    config = load_config(path)

    assert config.predict.mode_a_model == "shakedown"
    assert config.predict.mode_b_model == "current_order"


# --- model section -----------------------------------------------------------------------------


def _tuned(params, feature_set="all", label="classified", half_life=None):
    """A complete `model.tuned.<family>` entry (every field is required)."""
    return {"feature_set": feature_set, "label": label, "params": params, "half_life": half_life}


MODEL_EXAMPLE = {
    "final": "xgb_ranker",
    "tuned": {
        "ridge": {
            "feature_set": "kept",
            "label": "classified",
            "params": {"alpha": 10.0},
            "half_life": 2.0,
        },
        "xgb_regressor": _tuned({"max_depth": 2, "n_estimators": 100}, "all"),
        "xgb_ranker": _tuned({"max_depth": 3, "n_estimators": 50, "learning_rate": 0.1}, "kept"),
    },
}


def test_model_section_defaults_to_no_models():
    config = ProjectConfig()

    assert config.model == ModelConfig(tuned={}, final=None)
    assert config.model.specs() == {}
    assert config.model.final_spec() is None
    assert parse_config({"model": {}}).model == ModelConfig()


def test_valid_model_section_builds_the_specs():
    config = parse_config({"model": MODEL_EXAMPLE}).model

    assert config.final == "xgb_ranker"
    assert list(config.specs()) == ["ridge", "xgb_regressor", "xgb_ranker"]
    assert config.specs() == {
        "ridge": ModelSpec("ridge", "kept", params={"alpha": 10.0}, half_life=2.0),
        "xgb_regressor": ModelSpec(
            "xgb_regressor", "all", params={"max_depth": 2, "n_estimators": 100}
        ),
        "xgb_ranker": ModelSpec(
            "xgb_ranker",
            "kept",
            params={"max_depth": 3, "n_estimators": 50, "learning_rate": 0.1},
        ),
    }
    assert config.final_spec() == config.specs()["xgb_ranker"]
    assert config.final_spec().name == "xgb_ranker_d3_n50_learning_rate0.1_kept"


def test_tuned_model_spec():
    tuned = TunedModel(feature_set="all", label="classified", params={"alpha": 1.0}, half_life=None)

    assert tuned.spec("ridge") == ModelSpec("ridge", params={"alpha": 1.0})
    with pytest.raises(ValueError, match="needs the parameters"):
        TunedModel(feature_set="all", label="classified", params={}, half_life=None).spec("ridge")


@pytest.mark.parametrize("field", ["feature_set", "label", "params", "half_life"])
def test_a_tuned_model_must_give_every_field(field):
    entry = _tuned({"alpha": 1.0})
    del entry[field]

    with pytest.raises(ConfigError, match=rf"model\.tuned\.ridge\.{field}"):
        parse_config({"model": {"tuned": {"ridge": entry}}})
    with pytest.raises(ValueError, match=field):
        TunedModel(**entry)


def test_final_is_optional_and_may_be_any_tuned_family():
    only_tuned = {"tuned": {"ridge": _tuned({"alpha": 1.0})}}

    assert parse_config({"model": only_tuned}).model.final_spec() is None
    final = parse_config({"model": {**only_tuned, "final": "ridge"}}).model.final_spec()
    assert final == ModelSpec("ridge", params={"alpha": 1.0})


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            {"final": "ridge", "tuned": {}},
            r"model: final \('ridge'\) must be one of the tuned families",
        ),
        (
            {**MODEL_EXAMPLE, "final": "xgb_ndcg"},
            r"model: final \('xgb_ndcg'\) must be one of the tuned families",
        ),
        (
            {"tuned": {"xgb_ndcg": _tuned({"max_depth": 1, "n_estimators": 1})}},
            r"model\.tuned: Unknown model family 'xgb_ndcg', choose from \['ridge', ",
        ),
        (
            {"tuned": {"ridge": _tuned({"alpha": 1.0}, feature_set="some")}},
            r"model\.tuned: ridge: Unknown feature set 'some'",
        ),
        (
            {"tuned": {"ridge": _tuned({"alpha": 1.0}, label="points")}},
            r"model\.tuned: ridge: Unknown label 'points'",
        ),
        (
            {"tuned": {"ridge": _tuned({"alpha": 1.0}, half_life=0)}},
            r"model\.tuned: ridge: half_life must be None or a finite number above 0",
        ),
        (
            {"tuned": {"ridge": _tuned({})}},
            r"model\.tuned: ridge: Model ridge needs the parameters",
        ),
        (
            {"tuned": {"ridge": _tuned({"alpha": 1.0, "beta": 1})}},
            r"model\.tuned: ridge: Unknown parameter for ridge",
        ),
        (
            {"tuned": {"xgb_ranker": _tuned({"max_depth": 1})}},
            r"model\.tuned: xgb_ranker: Model xgb_ranker needs the parameters \['n_estimators'\]",
        ),
        (
            {"tuned": {"xgb_ranker": _tuned({"max_depth": 1, "n_estimators": 1, "subsample": 1})}},
            r"model\.tuned: xgb_ranker: Parameter subsample is not allowed",
        ),
        (
            {"tuned": {"ridge": {**_tuned({"alpha": 1.0}), "seed": 1}}},
            r"Unknown key 'seed' in model\.tuned\.ridge",
        ),
        ({"tuned": {"ridge": _tuned({"alpha": 1.0})}, "best": "ridge"}, "Unknown key 'best'"),
        ({"final": 3}, r"model\.final: "),
        ({"tuned": ["ridge"]}, r"model\.tuned: "),
    ],
)
def test_invalid_model_section(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config({"model": raw})


def test_model_section_is_read_from_a_file(tmp_path):
    path = _write(tmp_path / "config.yaml", yaml.safe_dump({"model": MODEL_EXAMPLE}))

    assert load_config(path).model.final_spec().family == "xgb_ranker"


def test_model_section_is_frozen():
    with pytest.raises(ValueError, match="frozen"):
        ModelConfig().final = "ridge"


# --- predict.mode_a_model: model ---------------------------------------------------------------


def test_predict_accepts_the_final_model_as_mode_a_model():
    ridge = {
        "feature_set": "kept",
        "label": "classified",
        "params": {"alpha": 100.0},
        "half_life": 2.0,
    }
    raw = {
        "predict": {"mode_a_model": "model"},
        "model": {"final": "ridge", "tuned": {"ridge": ridge}},
    }

    config = parse_config(raw)

    assert config.predict.mode_a_model == "model"
    assert config.mode_a_predictor() == ModelSpec(
        "ridge", "kept", params={"alpha": 100.0}, half_life=2.0
    )
    assert config.mode_a_predictor().name == "ridge_a100_kept_h2"
    assert config.mode_a_predictor() == config.model.final_spec()


@pytest.mark.parametrize("name", sorted(MODE_A_BASELINES))
def test_mode_a_predictor_is_the_baseline_name_for_a_baseline(name):
    config = parse_config({"predict": {"mode_a_model": name}, "model": MODEL_EXAMPLE})

    assert config.mode_a_predictor() == name
    assert ProjectConfig().mode_a_predictor() == "championship"


@pytest.mark.parametrize("raw", [{}, {"model": {"tuned": {"ridge": _tuned({"alpha": 1.0})}}}])
def test_the_model_keyword_needs_a_final_model(raw):
    with pytest.raises(
        ConfigError,
        match=r"predict\.mode_a_model is 'model', but model\.final is empty: "
        r"choose the final model first",
    ):
        parse_config({"predict": {"mode_a_model": "model"}, **raw})


def test_the_model_keyword_is_read_from_a_file(tmp_path):
    raw = {"predict": {"mode_a_model": "model"}, "model": MODEL_EXAMPLE}
    path = _write(tmp_path / "config.yaml", yaml.safe_dump(raw))

    assert load_config(path).mode_a_predictor().family == "xgb_ranker"
