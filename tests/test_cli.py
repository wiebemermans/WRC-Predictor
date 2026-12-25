import json
import logging
import re
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from event_builder import event_tables, frame, write_synthetic_tables
from typer.testing import CliRunner

from wrc_predictor import cli
from wrc_predictor.cli import app
from wrc_predictor.config import ProjectConfig, parse_config
from wrc_predictor.data import store
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcApiError, WrcClient, WrcNotFoundError
from wrc_predictor.data.fetch import DataQualityError, EventData
from wrc_predictor.data.models import ApiShapeError
from wrc_predictor.data.schema import EVENT_TABLES, empty
from wrc_predictor.evaluation import cutoff_selection, model_selection
from wrc_predictor.evaluation.backtest import SUMMARY_COLUMNS
from wrc_predictor.evaluation.model_selection import (
    FEATURE_LOG_COLUMNS,
    SUMMARY_PAIRED_COLUMNS,
    TUNING_COLUMNS,
)
from wrc_predictor.live import Decision, PredictionError
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.paths import ROOT
from wrc_predictor.readme import ReadmeError

runner = CliRunner()

NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)
REAL_CLIENT, REAL_NOW = cli._client, cli._now  # the autouse fixture replaces them


class StubClient:
    """Stands in for `WrcClient` where the CLI only needs a context manager with counters."""

    requests_made = 7
    cache_hits = 3

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None


@pytest.fixture
def config_file(tmp_path: Path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "seasons": {"first": 2020, "last": 2022},
                "paths": {"raw_dir": str(tmp_path / "raw"), "tables_dir": str(tmp_path / "tables")},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture(autouse=True)
def stub_client_and_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_client", lambda config: StubClient())
    monkeypatch.setattr(cli, "_now", lambda: NOW)


def event_data(*, final: bool) -> EventData:
    return EventData(
        season=2026,
        event_id=5,
        name="Rally Test",
        final=final,
        empty=True,
        tables={table: empty(table) for table in EVENT_TABLES},
        warnings=(),
    )


def invoke(config_file: str, *args: str):
    return runner.invoke(app, ["--config", config_file, *args])


def plain(result) -> str:
    """The output without ANSI styling: typer forces Rich colours when GITHUB_ACTIONS is set."""
    return re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "version" in result.output


def test_help_lists_fetch():
    result = runner.invoke(app, ["--help"])
    assert "fetch" in result.output
    detail = runner.invoke(app, ["fetch", "--help"])
    for option in ("--start", "--end", "--force", "--event"):
        assert option in plain(detail)


def test_version_shows_installed_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == version("wrc-predictor")


def test_fetch_start_after_end_exits_2(config_file):
    result = invoke(config_file, "fetch", "--start", "2025", "--end", "2024")
    assert result.exit_code == 2
    assert "--start" in plain(result)


@pytest.mark.parametrize("option", [["--start", "2020"], ["--end", "2021"], ["--force"]])
def test_fetch_event_with_season_options_exits_2(config_file, option):
    result = invoke(config_file, "fetch", "--event", "212", *option)
    assert result.exit_code == 2
    assert "--event" in plain(result)


def test_config_error_exits_1(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        result = runner.invoke(app, ["--config", str(tmp_path / "missing.yaml"), "fetch"])
    assert result.exit_code == 1
    assert "Configuration file not found" in caplog.text


def test_fetch_uses_config_defaults_and_overrides(config_file, monkeypatch, caplog):
    calls = []

    def record(client, tables_dir, start, end, *, now, force):
        calls.append((tables_dir.name, start, end, now, force))
        return []

    monkeypatch.setattr(cli, "fetch_seasons", record)
    with caplog.at_level(logging.INFO):
        assert invoke(config_file, "fetch").exit_code == 0
    assert (
        invoke(config_file, "fetch", "--start", "2021", "--end", "2021", "--force").exit_code == 0
    )
    assert calls == [
        ("tables", 2020, 2022, NOW, False),
        ("tables", 2021, 2021, NOW, True),
    ]
    assert "7 request(s), 3 cache hit(s)" in caplog.text


def test_fetch_end_defaults_to_the_current_year_without_last(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("seasons:\n  first: 2024\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(cli, "fetch_seasons", lambda *args, **kwargs: calls.append(args[2:4]) or [])
    assert runner.invoke(app, ["--config", str(path), "fetch"]).exit_code == 0
    assert calls == [(2024, 2026)]


def test_fetch_failures_exit_1(config_file, monkeypatch, caplog):
    monkeypatch.setattr(
        cli,
        "fetch_seasons",
        lambda *args, **kwargs: ["2021 Rally A (event 1): boom", "2022: calendar: bang"],
    )
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "fetch")
    assert result.exit_code == 1
    assert "2021 Rally A (event 1): boom" in caplog.text
    assert "2022: calendar: bang" in caplog.text


def raise_error(error: Exception):
    def fail(*args, **kwargs):
        raise error

    return fail


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (WrcNotFoundError("HTTP 500"), "Event 9999 not found"),
        (WrcApiError("HTTP 503"), "WRC API not reachable or failing: HTTP 503"),
        (DataQualityError("Event 9999 has 0 main rallies"), "Event 9999 has 0 main rallies"),
        (ApiShapeError("Unexpected response shape for x"), "Unexpected response shape for x"),
    ],
)
def test_fetch_event_errors_exit_1(config_file, monkeypatch, caplog, error, message):
    monkeypatch.setattr(cli, "fetch_single_event", raise_error(error))
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "fetch", "--event", "9999")
    assert result.exit_code == 1
    assert message in caplog.text


def test_fetch_event_not_found_exits_1(config_file, monkeypatch, caplog):
    monkeypatch.setattr(cli, "fetch_single_event", raise_error(WrcNotFoundError("HTTP 500")))
    with caplog.at_level(logging.ERROR):
        assert invoke(config_file, "fetch", "--event", "42").exit_code == 1
    assert "Event 42 not found" in caplog.text


def test_fetch_api_error_exits_1(config_file, monkeypatch, caplog):
    monkeypatch.setattr(cli, "fetch_seasons", raise_error(WrcApiError("Failed after 5 attempts")))
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "fetch")
    assert result.exit_code == 1
    assert "WRC API not reachable or failing: Failed after 5 attempts" in caplog.text


def test_fetch_season_not_found_error_is_reported_as_is(config_file, monkeypatch, caplog):
    monkeypatch.setattr(cli, "fetch_seasons", raise_error(WrcNotFoundError("nothing here")))
    with caplog.at_level(logging.ERROR):
        assert invoke(config_file, "fetch").exit_code == 1
    assert "nothing here" in caplog.text


def test_fetch_event_live_prints_summary_and_writes_nothing(
    config_file, monkeypatch, caplog, tmp_path
):
    calls = []

    def single(client, tables_dir, event_id, *, now):
        calls.append((tables_dir, event_id, now))
        return event_data(final=False)

    monkeypatch.setattr(cli, "fetch_single_event", single)
    with caplog.at_level(logging.INFO):
        result = invoke(config_file, "fetch", "--event", "5")
    assert result.exit_code == 0
    assert "Rally Test (2026, event 5): not final" in result.stdout
    assert calls == [(tmp_path / "tables", 5, NOW)]
    assert "no tables were written" in caplog.text
    assert not (tmp_path / "tables").exists()


def test_fetch_event_final_prints_summary_without_the_live_note(config_file, monkeypatch, caplog):
    monkeypatch.setattr(cli, "fetch_single_event", lambda *args, **kwargs: event_data(final=True))
    with caplog.at_level(logging.INFO):
        result = invoke(config_file, "fetch", "--event", "5")
    assert result.exit_code == 0
    assert "Rally Test (2026, event 5): final" in result.stdout
    assert "no tables were written" not in caplog.text


@pytest.mark.parametrize(("flag", "level"), [("-v", logging.DEBUG), (None, logging.INFO)])
def test_verbose_flag_sets_debug(config_file, monkeypatch, flag, level):
    configured = []
    monkeypatch.setattr(cli.logging, "basicConfig", lambda **kwargs: configured.append(kwargs))
    saved = {name: logging.getLogger(name).level for name in ("httpx", "httpcore")}
    try:
        monkeypatch.setattr(cli, "fetch_seasons", lambda *args, **kwargs: [])
        args = [flag] if flag else []
        assert runner.invoke(app, [*args, "--config", config_file, "fetch"]).exit_code == 0
        assert [kwargs["level"] for kwargs in configured] == [level]
        assert "%(levelname)s" in configured[0]["format"]
        for name in saved:
            assert logging.getLogger(name).level == logging.WARNING
    finally:
        for name, old_level in saved.items():
            logging.getLogger(name).setLevel(old_level)


def test_client_is_built_from_the_config(tmp_path):
    config = parse_config(
        {
            "api": {"base_url": "https://example.test/api", "min_interval_seconds": 0.75},
            "paths": {"raw_dir": str(tmp_path / "raw")},
        }
    )
    assert isinstance(config, ProjectConfig)
    with REAL_CLIENT(config) as client:
        assert isinstance(client, WrcClient)
        assert client.base_url == "https://example.test/api/"
        assert client.min_interval == 0.75
        assert isinstance(client.cache, RawCache)
        assert client.cache.root == tmp_path / "raw"


def test_now_is_timezone_aware_utc():
    assert REAL_NOW().utcoffset().total_seconds() == 0


# --- wrc backtest ------------------------------------------------------------------------------


@pytest.fixture
def backtest_config(tmp_path: Path) -> str:
    path = tmp_path / "backtest_config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "tables_dir": str(tmp_path / "tables"),
                    "output_dir": str(tmp_path / "out"),
                },
                "backtest": {"first_season": 2023},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def summary_frame() -> pd.DataFrame:
    rows = [
        ("A", "entry_list", "validation", "all", 3, 3, 1.111, 0.0, 2.0, 30.0),
        ("A", "entry_list", "holdout", "all", 2, 2, 2.222, 1.0, 1.0, 20.0),
        ("A", "entry_list", "all", "all", 5, 5, 3.333, 0.5, 1.5, 25.0),
        ("B", "current_order", "validation", "final stage", 3, 3, 4.444, 1.0, 3.0, 90.0),
        ("B", "current_order", "all", "final stage", 3, 3, 5.555, 1.0, 3.0, 90.0),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "mode",
            "model",
            "period",
            "group",
            "events",
            "predictions",
            "mae",
            "winner_hit",
            "podium_overlap",
            "position_score",
        ],
    )
    for column in SUMMARY_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    return frame[list(SUMMARY_COLUMNS)]


def test_help_lists_backtest():
    assert "backtest" in runner.invoke(app, ["--help"]).output
    assert "--suite" in plain(runner.invoke(app, ["backtest", "--help"]))


def test_backtest_passes_the_config_and_prints_the_period_rows(
    backtest_config, monkeypatch, tmp_path
):
    calls = []

    def record(tables_dir, output_dir, first_season, workers):
        calls.append((tables_dir, output_dir, first_season))
        return pd.DataFrame(), summary_frame()

    monkeypatch.setattr(cli, "run_baseline_backtest", record)
    result = invoke(backtest_config, "backtest")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023)]
    shown = plain(result)
    for text in ("validation", "holdout", "entry_list", "current_order", "final stage"):
        assert text in shown
    for value in ("1.111", "2.222", "4.444"):
        assert value in shown
    # The rows of the period "all" are in the CSV only.
    for value in ("3.333", "5.555"):
        assert value not in shown
    assert "podium_overlap" in shown
    assert "spearman" not in shown


def test_backtest_defaults_come_from_the_config(config_file, monkeypatch, tmp_path):
    calls = []

    def record(tables_dir, output_dir, first_season, workers):
        calls.append((tables_dir, output_dir, first_season))
        return pd.DataFrame(), summary_frame()

    monkeypatch.setattr(cli, "run_baseline_backtest", record)
    assert invoke(config_file, "backtest").exit_code == 0
    assert calls == [(tmp_path / "tables", ROOT / "output", 2019)]


def test_backtest_missing_tables_exits_1(backtest_config, monkeypatch, caplog):
    message = "No events files in tables. Fetch the data first with `wrc fetch`."
    monkeypatch.setattr(cli, "run_baseline_backtest", raise_error(FileNotFoundError(message)))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "backtest")
    assert result.exit_code == 1
    assert message in caplog.text


def test_backtest_value_error_exits_1(backtest_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_baseline_backtest", raise_error(ValueError("No event in sight")))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "backtest")
    assert result.exit_code == 1
    assert "Backtest failed: No event in sight" in caplog.text


def test_backtest_config_error_exits_1(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        result = runner.invoke(app, ["--config", str(tmp_path / "missing.yaml"), "backtest"])
    assert result.exit_code == 1
    assert "Configuration file not found" in caplog.text


def test_backtest_accepts_the_baselines_suite(backtest_config, monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli,
        "run_baseline_backtest",
        lambda *args, **kwargs: calls.append(1) or (None, summary_frame()),
    )
    assert invoke(backtest_config, "backtest", "--suite", "baselines").exit_code == 0
    assert calls == [1]


def features_log() -> pd.DataFrame:
    """A log with the columns of the experiment log; the CLI shows only some of them."""
    columns = list(FEATURE_LOG_COLUMNS)
    rows = [
        {column: 0.0 for column in columns} | row
        for row in (
            {
                "experiment": "championship",
                "label": "",
                "features": 0,
                "events": 15,
                "position_score": 41.111,
                "mae": 9.999,
                "decision": "reference",
            },
            {
                "experiment": "base+shakedown",
                "label": "classified",
                "features": 6,
                "events": 15,
                "position_score": 43.222,
                "delta_score_vs_base": 1.333,
                "delta_score_vs_base_se": 0.444,
                "delta_score_vs_championship": 2.555,
                "decision": "kept",
            },
        )
    ]
    return pd.DataFrame(rows, columns=columns)


def test_help_lists_the_suites():
    shown = plain(runner.invoke(app, ["backtest", "--help"]))
    assert "baselines" in shown
    assert "features" in shown


def test_backtest_features_suite_passes_the_config_and_prints_the_log(
    backtest_config, monkeypatch, tmp_path
):
    calls = []

    def record(tables_dir, output_dir, first_season, workers):
        calls.append((tables_dir, output_dir, first_season))
        return features_log(), pd.DataFrame()

    monkeypatch.setattr(cli, "run_feature_backtest", record)
    monkeypatch.setattr(cli, "run_baseline_backtest", raise_error(AssertionError("not called")))
    result = invoke(backtest_config, "backtest", "--suite", "features")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023)]
    shown = plain(result)
    for text in ("experiment", "championship", "base+shakedown", "kept", "reference"):
        assert text in shown
    for value in ("41.111", "43.222", "1.333", "0.444", "2.555"):
        assert value in shown
    assert "mae" not in shown
    assert "9.999" not in shown


def test_backtest_features_suite_errors_exit_1(backtest_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_feature_backtest", raise_error(FileNotFoundError("no tables")))
    with caplog.at_level(logging.ERROR):
        assert invoke(backtest_config, "backtest", "--suite", "features").exit_code == 1
    assert "no tables" in caplog.text

    monkeypatch.setattr(cli, "run_feature_backtest", raise_error(ValueError("too few events")))
    with caplog.at_level(logging.ERROR):
        assert invoke(backtest_config, "backtest", "--suite", "features").exit_code == 1
    assert "Backtest failed: too few events" in caplog.text


def test_backtest_unknown_suite_exits_2(backtest_config, monkeypatch):
    monkeypatch.setattr(cli, "run_baseline_backtest", raise_error(AssertionError("not called")))
    result = invoke(backtest_config, "backtest", "--suite", "nonsense")
    assert result.exit_code == 2
    assert "nonsense" in plain(result)


def test_backtest_runs_on_synthetic_tables(backtest_config, tmp_path):
    write_synthetic_tables(tmp_path / "tables")
    result = invoke(backtest_config, "backtest")

    assert result.exit_code == 0
    shown = plain(result)
    assert "validation" in shown
    assert "current_order" in shown
    assert "previous_edition" in shown
    assert (tmp_path / "out" / "backtests" / "backtest_baselines.csv").exists()
    assert (tmp_path / "out" / "backtests" / "backtest_baselines_summary.csv").exists()


def test_backtest_without_tables_exits_1(backtest_config, caplog):
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "backtest")
    assert result.exit_code == 1
    assert "wrc fetch" in caplog.text


# --- wrc tune and wrc backtest --suite models ---------------------------------------------------

RIDGE_SPEC = ModelSpec("ridge", "kept", params={"alpha": 10.0}, half_life=2.0)
REGRESSOR_SPEC = ModelSpec("xgb_regressor", "base", params={"max_depth": 2, "n_estimators": 100})
RANKER_SPEC = ModelSpec("xgb_ranker", "all", params={"max_depth": 3, "n_estimators": 50})


def tuning_table() -> pd.DataFrame:
    """A tuning table with a baseline and one model per family; the ranker is the best."""
    rows = [
        {"model": "championship", "family": "baseline", "params": "", "position_score": 40.0},
    ]
    scored = ((RIDGE_SPEC, 45.0), (REGRESSOR_SPEC, 44.0), (RANKER_SPEC, 47.0))
    for spec, score in scored:
        behind = score < 47.0  # the ranker is the best winner, the others are out of one SE
        rows.append(
            {
                "model": spec.name,
                "family": spec.family,
                "feature_set": spec.feature_set,
                "label": spec.label,
                "params": json.dumps(dict(spec.params), sort_keys=True),
                "half_life": spec.half_life,
                "features": len(spec.feature_columns()),
                "mae": 10.0,
                "position_score": score,
                "delta_score_vs_championship": score - 40.0,
                "delta_score_vs_championship_se": 1.25,
                "delta_score_vs_family_best": 0.0,
                "delta_score_vs_family_best_se": np.nan,
                "delta_score_vs_best_winner": score - 47.0,
                "delta_score_vs_best_winner_se": 1.25 if behind else np.nan,
            }
        )
    return pd.DataFrame(rows).reindex(columns=list(TUNING_COLUMNS))


def with_simpler_ridge_winner(table: pd.DataFrame, delta: float, se: float) -> pd.DataFrame:
    """The table plus a better ridge on all features; the kept-feature ridge is `delta` below it
    with the standard error `se`, so it wins when it is within one SE."""
    best = table[table["model"] == RIDGE_SPEC.name].iloc[0].copy()
    best["model"] = "ridge_a10_all_h2"
    best["feature_set"] = "all"
    best["features"] = best["features"] + 5
    best["position_score"] = 45.5
    best[["delta_score_vs_best_winner", "delta_score_vs_best_winner_se"]] = np.nan
    table = pd.concat([table, best.to_frame().T], ignore_index=True).infer_objects()
    table.loc[table["model"] == RIDGE_SPEC.name, "delta_score_vs_family_best"] = delta
    table.loc[table["model"] == RIDGE_SPEC.name, "delta_score_vs_family_best_se"] = se
    return table


def test_help_lists_tune_and_the_models_suite():
    assert "tune" in runner.invoke(app, ["--help"]).output
    assert "models" in plain(runner.invoke(app, ["backtest", "--help"]))


def test_tune_passes_the_config_and_prints_the_winners_the_final_model_and_the_block(
    backtest_config, monkeypatch, tmp_path
):
    calls = []

    def record(tables_dir, output_dir, first_season, workers):
        calls.append((tables_dir, output_dir, first_season))
        return tuning_table()

    monkeypatch.setattr(cli, "run_model_tuning", record)
    result = invoke(backtest_config, "tune")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023)]
    shown = plain(result)
    for text in ("ridge", "xgb_regressor", "xgb_ranker", "45.000", "47.000", "7.000", "1.250"):
        assert text in shown
    assert f"Final model: xgb_ranker ({RANKER_SPEC.name})" in shown
    # Every winner here is its family's best.
    assert f"ridge: family best {RIDGE_SPEC.name} (45.000); the winner is the best" in shown
    assert shown.count("the winner is the best") == 3


def test_tune_says_when_the_winner_is_a_simpler_model_within_one_se(backtest_config, monkeypatch):
    table = with_simpler_ridge_winner(tuning_table(), delta=-0.5, se=1.0)
    monkeypatch.setattr(cli, "run_model_tuning", lambda *args, **kwargs: table)
    shown = plain(invoke(backtest_config, "tune"))

    assert f"ridge: family best ridge_a10_all_h2 (45.500); the winner {RIDGE_SPEC.name} is" in shown
    assert "a simpler configuration within one standard error" in shown
    assert "(difference -0.500, SE 1.000)" in shown
    assert shown.count("the winner is the best") == 2
    block = shown.split("\n\n", 1)[1]
    assert parse_config(yaml.safe_load(block)).model.specs()["ridge"] == RIDGE_SPEC


def test_tune_shows_a_missing_se_of_a_tie_as_not_available(backtest_config, monkeypatch):
    table = with_simpler_ridge_winner(tuning_table(), delta=0.0, se=np.nan)
    monkeypatch.setattr(cli, "run_model_tuning", lambda *args, **kwargs: table)
    shown = plain(invoke(backtest_config, "tune"))
    assert "(difference 0.000, SE n/a)" in shown


def test_the_printed_block_is_yaml_that_gives_back_the_selection(backtest_config, monkeypatch):
    monkeypatch.setattr(cli, "run_model_tuning", lambda *args, **kwargs: tuning_table())
    shown = plain(invoke(backtest_config, "tune"))
    block = shown.split("\n\n", 1)[1]

    assert block.startswith("# From `wrc tune` on the validation events")
    assert "half_life: null" in block and "half_life: 2.0" in block and "alpha: 10.0" in block
    model = parse_config(yaml.safe_load(block)).model
    assert model.final == "xgb_ranker"
    assert model.specs() == {
        "ridge": RIDGE_SPEC,
        "xgb_regressor": REGRESSOR_SPEC,
        "xgb_ranker": RANKER_SPEC,
    }
    assert model.final_spec() == RANKER_SPEC


def test_tune_errors_exit_1(backtest_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_model_tuning", raise_error(FileNotFoundError("no tables")))
    with caplog.at_level(logging.ERROR):
        assert invoke(backtest_config, "tune").exit_code == 1
    assert "no tables" in caplog.text

    monkeypatch.setattr(cli, "run_model_tuning", raise_error(ValueError("too few events")))
    with caplog.at_level(logging.ERROR):
        assert invoke(backtest_config, "tune").exit_code == 1
    assert "Tuning failed: too few events" in caplog.text


def test_tune_without_a_scored_model_exits_1(backtest_config, monkeypatch, caplog):
    baselines_only = tuning_table().iloc[:1]
    monkeypatch.setattr(cli, "run_model_tuning", lambda *args, **kwargs: baselines_only)
    with caplog.at_level(logging.ERROR):
        assert invoke(backtest_config, "tune").exit_code == 1
    assert "Tuning failed: Give at least one tuned model" in caplog.text


@pytest.fixture
def models_config(tmp_path: Path) -> str:
    path = tmp_path / "models_config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "tables_dir": str(tmp_path / "tables"),
                    "output_dir": str(tmp_path / "out"),
                },
                "backtest": {"first_season": 2023},
                "model": {
                    "final": "ridge",
                    "tuned": {
                        "ridge": {
                            "feature_set": "kept",
                            "label": "classified",
                            "params": {"alpha": 10.0},
                            "half_life": 2.0,
                        },
                        "xgb_ranker": {
                            "feature_set": "base",
                            "label": "classified",
                            "params": {"max_depth": 1, "n_estimators": 3},
                            "half_life": None,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def models_summary() -> pd.DataFrame:
    columns = [*SUMMARY_COLUMNS, *SUMMARY_PAIRED_COLUMNS]
    rows = [
        {"model": "championship", "period": "holdout", "events": 2, "position_score": 41.111},
        {
            "model": RIDGE_SPEC.name,
            "period": "holdout",
            "events": 2,
            "position_score": 43.222,
            "delta_score_vs_championship": 2.111,
            "delta_score_vs_championship_se": 0.666,
            "mae": 7.777,
            "winner_hit": 0.5,
            "podium_overlap": 9.999,
        },
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def test_backtest_models_suite_passes_the_configured_models_and_prints_the_periods(
    models_config, monkeypatch, tmp_path
):
    calls = []

    def record(tables_dir, output_dir, first_season, models, workers):
        calls.append((tables_dir, output_dir, first_season, models))
        return pd.DataFrame(), models_summary()

    monkeypatch.setattr(cli, "run_model_backtest", record)
    result = invoke(models_config, "backtest", "--suite", "models")

    assert result.exit_code == 0
    [(tables_dir, output_dir, first_season, models)] = calls
    assert (tables_dir, output_dir, first_season) == (tmp_path / "tables", tmp_path / "out", 2023)
    assert list(models) == ["ridge", "xgb_ranker"]
    assert models["ridge"].name == "ridge_a10_kept_h2"
    shown = plain(result)
    for text in ("model", "period", "events", "holdout", "championship", "43.222", "2.111"):
        assert text in shown
    for value in ("0.666", "7.777", "0.500"):
        assert value in shown
    assert "9.999" not in shown  # podium_overlap is not shown


def test_backtest_models_suite_needs_a_model_section(backtest_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_model_backtest", raise_error(AssertionError("not called")))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "backtest", "--suite", "models")
    assert result.exit_code == 1
    assert "config/config.yaml has no `model:` section; run `wrc tune` first" in caplog.text


def test_backtest_models_suite_errors_exit_1(models_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_model_backtest", raise_error(FileNotFoundError("no tables")))
    with caplog.at_level(logging.ERROR):
        assert invoke(models_config, "backtest", "--suite", "models").exit_code == 1
    assert "no tables" in caplog.text


def test_tune_and_the_models_suite_run_on_synthetic_tables(
    models_config, backtest_config, monkeypatch, tmp_path
):
    write_synthetic_tables(tmp_path / "tables")
    small = [
        RIDGE_SPEC,
        ModelSpec("xgb_ranker", "base", params={"max_depth": 1, "n_estimators": 3}),
    ]
    monkeypatch.setattr(model_selection, "tuning_candidates", lambda: small)

    tuned = invoke(backtest_config, "tune")
    assert tuned.exit_code == 0, tuned.output
    block = plain(tuned).split("\n\n", 1)[1]
    assert parse_config(yaml.safe_load(block)).model.final in {"ridge", "xgb_ranker"}
    assert (tmp_path / "out" / "backtests" / "model_tuning.csv").exists()

    compared = invoke(models_config, "backtest", "--suite", "models")
    assert compared.exit_code == 0, compared.output
    shown = plain(compared)
    assert "ridge_a10_kept_h2" in shown and "championship" in shown and "validation" in shown
    folder = tmp_path / "out" / "backtests"
    for name in ("backtest_models.csv", "backtest_models_summary.csv", "model_interpretation.csv"):
        assert (folder / name).exists()


# --- mode B: wrc backtest --suite mode-b-features and wrc tune --mode B ---------------------------


def mode_b_log() -> pd.DataFrame:
    row = {"experiment": "base+gaps", "part": "0-25%", "events": 5, "position_score": 43.219}
    row |= {"delta_score_vs_base": 1.234, "mae": 9.876, "decision": "kept"}
    return pd.DataFrame([row]).reindex(columns=list(cutoff_selection.FEATURE_LOG_COLUMNS))


def mode_b_tables(live: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    tuning = pd.DataFrame(
        [
            {"model": "current_order", "position_score": 40.0, "selected": False, "final": False},
            {"model": "b_ridge_a10_core", "position_score": 43.5, "selected": True, "final": True},
        ]
    )
    quarters = pd.DataFrame(
        [
            {"model": "b_ridge_a10_core", "part": "0-25%", "live": live},
            {"model": "b_ridge_a10_core", "part": "25-50%", "live": False},
        ]
    )
    return (
        tuning.reindex(columns=list(cutoff_selection.TUNING_COLUMNS)),
        quarters.reindex(columns=list(cutoff_selection.QUARTER_COLUMNS)),
    )


def test_the_mode_b_features_suite_passes_the_mode_a_model_and_prints_the_log(
    models_config, monkeypatch, tmp_path
):
    calls = []

    def record(tables_dir, output_dir, first_season, mode_a, workers):
        calls.append((tables_dir, output_dir, first_season, mode_a.name))
        return mode_b_log()

    monkeypatch.setattr(cli, "run_cutoff_feature_backtest", record)
    result = invoke(models_config, "backtest", "--suite", "mode-b-features")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023, "ridge_a10_kept_h2")]
    shown = plain(result)
    for text in ("base+gaps", "0-25%", "43.219", "1.234", "kept"):
        assert text in shown
    assert "9.876" not in shown  # the MAE is only in the file


@pytest.mark.parametrize(("live", "verdict"), [(True, "one SE: 0-25%"), (False, "one SE: nowhere")])
def test_tune_mode_b_prints_the_winners_and_the_live_quarters(
    models_config, monkeypatch, tmp_path, live, verdict
):
    calls = []

    def record(tables_dir, output_dir, first_season, mode_a, workers):
        calls.append((tables_dir, output_dir, first_season, mode_a.name))
        return mode_b_tables(live)

    monkeypatch.setattr(cli, "run_cutoff_tuning", record)
    monkeypatch.setattr(cli, "run_model_tuning", raise_error(AssertionError("not called")))
    result = invoke(models_config, "tune", "--mode", "B")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023, "ridge_a10_kept_h2")]
    shown = plain(result)
    assert "b_ridge_a10_core" in shown and "43.500" in shown
    assert "40.000" not in shown  # only the family winners, not the baseline
    assert verdict in shown


def test_mode_b_needs_the_mode_a_model(backtest_config, caplog):
    for command in (("tune", "--mode", "B"), ("backtest", "--suite", "mode-b-features")):
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            assert invoke(backtest_config, *command).exit_code == 1
        assert "has no `model:` section; run `wrc tune` first" in caplog.text


@pytest.mark.parametrize("error", [FileNotFoundError("no tables"), ValueError("no events")])
def test_tune_mode_b_errors_exit_1(models_config, monkeypatch, caplog, error):
    monkeypatch.setattr(cli, "run_cutoff_tuning", raise_error(error))
    with caplog.at_level(logging.ERROR):
        assert invoke(models_config, "tune", "--mode", "B").exit_code == 1
    assert str(error) in caplog.text


def test_tune_unknown_mode_exits_2(models_config):
    assert invoke(models_config, "tune", "--mode", "C").exit_code == 2


# --- --workers -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "function", "result"),
    [
        (("tune",), "run_model_tuning", tuning_table),
        (("backtest",), "run_baseline_backtest", lambda: (None, summary_frame())),
        (("backtest", "--suite", "features"), "run_feature_backtest", lambda: (features_log(), 0)),
        (("backtest", "--suite", "models"), "run_model_backtest", lambda: (0, models_summary())),
        (("backtest", "--suite", "mode-b-features"), "run_cutoff_feature_backtest", mode_b_log),
        (("tune", "--mode", "B"), "run_cutoff_tuning", mode_b_tables),
    ],
)
def test_the_workers_option_is_passed_on(models_config, monkeypatch, command, function, result):
    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs["workers"])
        return result()

    monkeypatch.setattr(cli, function, record)
    assert invoke(models_config, *command, "--workers", "3").exit_code == 0
    assert invoke(models_config, *command).exit_code == 0
    assert seen == [3, 1]
    assert invoke(models_config, *command, "--workers", "0").exit_code == 2
    assert seen == [3, 1]


# --- wrc explore -------------------------------------------------------------------------------

EXPLORATION_CSVS = (
    "quality_seasons",
    "leader_wins",
    "winner_position",
    "retirement_rates",
    "retirement_dispersion",
    "retirement_persistence",
    "retirement_hazard",
    "rejoin",
    "road_rules",
    "road_effect",
    "stage_noise",
    "signals_summary",
    "noise_floor",
    "history_value",
)


def test_explore_passes_the_config_and_echoes_the_files(backtest_config, monkeypatch, tmp_path):
    calls = []

    def record(tables_dir, output_dir, first_season):
        calls.append((tables_dir, output_dir, first_season))
        return {"quality_seasons": pd.DataFrame({"a": [1, 2, 3]}), "rejoin": pd.DataFrame()}

    monkeypatch.setattr(cli, "run_exploration", record)
    result = invoke(backtest_config, "explore")

    assert result.exit_code == 0
    assert calls == [(tmp_path / "tables", tmp_path / "out", 2023)]
    shown = plain(result)
    assert "quality_seasons.csv: 3 rows" in shown
    assert "rejoin.csv: 0 rows" in shown
    assert str(tmp_path / "out" / "exploration") in shown


def test_explore_missing_tables_exits_1(backtest_config, monkeypatch, caplog):
    message = "No events files in tables. Fetch the data first with `wrc fetch`."
    monkeypatch.setattr(cli, "run_exploration", raise_error(FileNotFoundError(message)))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "explore")
    assert result.exit_code == 1
    assert message in caplog.text


def test_explore_value_error_exits_1(backtest_config, monkeypatch, caplog):
    monkeypatch.setattr(cli, "run_exploration", raise_error(ValueError("No event in sight")))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "explore")
    assert result.exit_code == 1
    assert "Exploration failed: No event in sight" in caplog.text


def test_explore_config_error_exits_1(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        result = runner.invoke(app, ["--config", str(tmp_path / "missing.yaml"), "explore"])
    assert result.exit_code == 1
    assert "Configuration file not found" in caplog.text


def test_explore_runs_on_synthetic_tables(backtest_config, tmp_path):
    write_synthetic_tables(tmp_path / "tables")
    result = invoke(backtest_config, "explore")

    assert result.exit_code == 0
    shown = plain(result)
    folder = tmp_path / "out" / "exploration"
    for name in EXPLORATION_CSVS:
        assert f"{name}.csv:" in shown
        assert (folder / f"{name}.csv").exists()
    assert str(folder) in shown
    assert sorted(path.name for path in folder.iterdir()) == sorted(
        f"{name}.csv" for name in EXPLORATION_CSVS
    )


def test_explore_without_tables_exits_1(backtest_config, caplog):
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "explore")
    assert result.exit_code == 1
    assert "wrc fetch" in caplog.text


def test_explore_with_only_holdout_events_exits_1(backtest_config, tmp_path, caplog):
    tables = tmp_path / "tables"
    store.write_event_tables(tables, 2024, 9, event_tables(2024, 9))
    row = {
        "season": 2024,
        "event_id": 9,
        "round": 1,
        "name": "Rally 9",
        "country_iso3": "FIN",
        "start_date": "2024-03-01",
        "has_data": True,
    }
    store.write_calendar(tables, 2024, frame("events", [row]))
    with caplog.at_level(logging.ERROR):
        result = invoke(backtest_config, "explore")
    assert result.exit_code == 1
    assert "Exploration failed: Items 2-6 need stored events up to 2023" in caplog.text


# --- wrc predict, evaluate and readme ----------------------------------------------------------


def test_help_lists_the_automation_commands():
    result = runner.invoke(app, ["--help"])
    for command in ("predict", "evaluate", "readme"):
        assert command in result.output
    assert "--next" in plain(runner.invoke(app, ["predict", "--help"]))


def test_predict_without_next_exits_2(config_file, monkeypatch):
    monkeypatch.setattr(cli, "predict_next", raise_error(AssertionError("not called")))
    result = invoke(config_file, "predict")
    assert result.exit_code == 2
    assert "--next" in plain(result)


def test_predict_next_prints_the_decision_and_uses_the_config(config_file, monkeypatch, tmp_path):
    calls = []

    def decide(client, tables_dir, output_dir, *, now, mode_a_model, mode_b_model):
        calls.append((client, tables_dir, output_dir, now, mode_a_model, mode_b_model))
        return Decision("nothing", "Nothing to do: no event left in the 2026 calendar")

    monkeypatch.setattr(cli, "predict_next", decide)
    result = invoke(config_file, "predict", "--next")

    assert result.exit_code == 0
    assert "Nothing to do: no event left in the 2026 calendar" in result.stdout
    assert len(calls) == 1
    client, tables_dir, output_dir, now, mode_a, mode_b = calls[0]
    assert isinstance(client, StubClient)
    assert (tables_dir, output_dir, now) == (tmp_path / "tables", ROOT / "output", NOW)
    assert (mode_a, mode_b) == ("championship", "current_order")


def test_predict_next_uses_the_models_of_the_config(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {"predict": {"mode_a_model": "entry_list", "mode_b_model": "current_order"}}
        ),
        encoding="utf-8",
    )
    models = []
    monkeypatch.setattr(
        cli,
        "predict_next",
        lambda *args, mode_a_model, mode_b_model, **kwargs: (
            models.append((mode_a_model, mode_b_model)) or Decision("nothing", "ok")
        ),
    )
    assert runner.invoke(app, ["--config", str(path), "predict", "--next"]).exit_code == 0
    assert models == [("entry_list", "current_order")]


def test_predict_next_passes_the_final_model_when_the_config_asks_for_it(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    ridge = {
        "feature_set": "kept",
        "label": "classified",
        "params": {"alpha": 100.0},
        "half_life": 2.0,
    }
    path.write_text(
        yaml.safe_dump(
            {
                "predict": {"mode_a_model": "model", "mode_b_model": "current_order"},
                "model": {"final": "ridge", "tuned": {"ridge": ridge}},
            }
        ),
        encoding="utf-8",
    )
    models = []
    monkeypatch.setattr(
        cli,
        "predict_next",
        lambda *args, mode_a_model, mode_b_model, **kwargs: (
            models.append((mode_a_model, mode_b_model)) or Decision("nothing", "ok")
        ),
    )

    assert runner.invoke(app, ["--config", str(path), "predict", "--next"]).exit_code == 0

    assert models == [
        (ModelSpec("ridge", "kept", params={"alpha": 100.0}, half_life=2.0), "current_order")
    ]
    assert models[0][0].name == "ridge_a100_kept_h2"


def test_predict_next_with_the_model_keyword_but_no_final_model_exits_1(
    tmp_path, monkeypatch, caplog
):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"predict": {"mode_a_model": "model"}}), encoding="utf-8")
    monkeypatch.setattr(cli, "predict_next", raise_error(AssertionError("not called")))

    with caplog.at_level(logging.ERROR):
        result = runner.invoke(app, ["--config", str(path), "predict", "--next"])

    assert result.exit_code == 1
    assert "model.final is empty" in caplog.text


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (PredictionError("No calendar for 2026 in tables"), "No calendar for 2026 in tables"),
        (FileNotFoundError("No entries files in tables"), "No entries files in tables"),
        (WrcApiError("HTTP 503"), "WRC API not reachable or failing: HTTP 503"),
        (WrcNotFoundError("HTTP 500"), "HTTP 500"),
        (DataQualityError("Event 7 has 0 main rallies"), "Event 7 has 0 main rallies"),
        (ApiShapeError("Unexpected response shape for x"), "Unexpected response shape for x"),
    ],
)
def test_predict_next_errors_exit_1(config_file, monkeypatch, caplog, error, message):
    monkeypatch.setattr(cli, "predict_next", raise_error(error))
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "predict", "--next")
    assert result.exit_code == 1
    assert message in caplog.text


def test_predict_next_config_error_exits_1(tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        result = runner.invoke(
            app, ["--config", str(tmp_path / "missing.yaml"), "predict", "--next"]
        )
    assert result.exit_code == 1
    assert "Configuration file not found" in caplog.text


@pytest.fixture
def history_payload() -> dict:
    return {
        "schema_version": 1,
        "generated_at": "2026-07-01T12:00:00+00:00",
        "summary": {},
        "events": [],
    }


def test_evaluate_writes_the_history_and_prints_it(
    config_file, monkeypatch, tmp_path, history_payload
):
    calls = []

    def evaluate(output_dir, tables_dir, *, now):
        calls.append(("evaluate", output_dir, tables_dir, now))
        return history_payload

    def write(payload, output_dir):
        calls.append(("write", payload, output_dir))
        return True

    monkeypatch.setattr(cli, "evaluate_predictions", evaluate)
    monkeypatch.setattr(cli, "write_history", write)
    result = invoke(config_file, "evaluate")

    assert result.exit_code == 0
    assert "No scored predictions yet." in result.stdout
    assert calls == [
        ("evaluate", ROOT / "output", tmp_path / "tables", NOW),
        ("write", history_payload, ROOT / "output"),
    ]


def test_evaluate_runs_on_empty_folders(tmp_path, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "tables_dir": str(tmp_path / "tables"),
                    "output_dir": str(tmp_path / "output"),
                }
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.INFO):
        result = runner.invoke(app, ["--config", str(path), "evaluate"])
    assert result.exit_code == 0
    assert "No scored predictions yet." in result.stdout
    assert (tmp_path / "output" / "prediction_history.json").is_file()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ValueError("2026-01-00.json has schema version 2"), "Evaluation failed: 2026-01-00.json"),
        (FileNotFoundError("No entries files in tables"), "No entries files in tables"),
    ],
)
def test_evaluate_errors_exit_1(config_file, monkeypatch, caplog, error, message):
    monkeypatch.setattr(cli, "evaluate_predictions", raise_error(error))
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "evaluate")
    assert result.exit_code == 1
    assert message in caplog.text


@pytest.mark.parametrize(("written", "text"), [(True, "updated"), (False, "unchanged")])
def test_readme_reports_whether_the_file_changed(config_file, monkeypatch, tmp_path, written, text):
    fake_readme = tmp_path / "README.md"
    calls = []

    def update(readme_path, output_dir):
        calls.append((readme_path, output_dir))
        return written

    monkeypatch.setattr(cli, "README_PATH", fake_readme)
    monkeypatch.setattr(cli, "update_readme", update)
    result = invoke(config_file, "readme")

    assert result.exit_code == 0
    assert f"README.md {text}" in result.stdout
    assert calls == [(fake_readme, ROOT / "output")]


def test_readme_error_exits_1(config_file, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(cli, "README_PATH", tmp_path / "README.md")
    monkeypatch.setattr(cli, "update_readme", raise_error(ReadmeError("marker occurs twice")))
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "readme")
    assert result.exit_code == 1
    assert "marker occurs twice" in caplog.text


def test_readme_missing_file_exits_1(config_file, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(cli, "README_PATH", tmp_path / "missing" / "README.md")
    with caplog.at_level(logging.ERROR):
        result = invoke(config_file, "readme")
    assert result.exit_code == 1
    assert "README.md" in caplog.text


def test_readme_updates_a_real_file_without_touching_the_repo_readme(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"paths": {"output_dir": str(tmp_path / "output")}}), encoding="utf-8"
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        "<!-- prediction:start -->\n<!-- prediction:end -->\n"
        "<!-- score:start -->\n<!-- score:end -->\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "README_PATH", readme)
    result = runner.invoke(app, ["--config", str(path), "readme"])
    assert result.exit_code == 0
    assert "README.md unchanged" in result.stdout  # no prediction and no history: nothing to show
