import re
from datetime import date
from pathlib import Path

import pytest
import yaml

from wrc_predictor.config import (
    ApiConfig,
    BacktestConfig,
    ConfigError,
    PathsConfig,
    PredictConfig,
    ProjectConfig,
    SeasonsConfig,
    load_config,
    parse_config,
)
from wrc_predictor.data.client import DEFAULT_BASE_URL, MIN_INTERVAL_SECONDS
from wrc_predictor.models.baselines import MODE_A_BASELINES, MODE_B_BASELINES
from wrc_predictor.paths import CONFIG_PATH


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_committed_config_loads_with_defaults():
    config = load_config(CONFIG_PATH)

    assert config == ProjectConfig()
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
        ({"model": {}}, "Unknown key 'model' in the configuration"),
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
            r"previous_edition, shakedown, got 'current_order'",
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
