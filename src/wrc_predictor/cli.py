"""Command line interface of the WRC predictor.

`wrc fetch` fetches the data, `wrc backtest` runs a backtest suite on history (`baselines` by
default, `features`, the mode A feature experiment log on the validation events, `models`, the
comparison of the tuned models on all events, or `mode-b-features`, the mode B feature experiment
log), `wrc tune` tunes the mode A or mode B models on the validation events, `wrc explore` writes
the data exploration, `wrc predict --next` predicts the next rally as far as the live data allows,
`wrc evaluate` scores the saved predictions against the stored results and `wrc readme` updates the
two automatic blocks in README.md. The last three are what the scheduled workflow runs. Every
command reads `config/config.yaml` (or the file behind `--config`) and passes the settings as
explicit arguments to the library functions.
"""

import logging
import math
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml

from wrc_predictor.config import ConfigError, ProjectConfig, load_config
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcApiError, WrcClient, WrcNotFoundError, utc_now
from wrc_predictor.data.fetch import (
    DataQualityError,
    fetch_seasons,
    fetch_single_event,
    summarize,
)
from wrc_predictor.data.models import ApiShapeError
from wrc_predictor.evaluation.backtest import run_baseline_backtest
from wrc_predictor.evaluation.cutoff_selection import (
    run_cutoff_feature_backtest,
    run_cutoff_tuning,
)
from wrc_predictor.evaluation.history import evaluate_predictions, format_history, write_history
from wrc_predictor.evaluation.model_selection import (
    family_bests,
    run_feature_backtest,
    run_model_backtest,
    run_model_tuning,
    select_final_model,
    select_tuned_models,
    tuned_spec,
)
from wrc_predictor.exploration.run import EXPLORATION_FOLDER, run_exploration
from wrc_predictor.live import PredictionError, predict_next
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.paths import CONFIG_PATH, README_PATH
from wrc_predictor.readme import update_readme

app = typer.Typer(help="WRC predictor", no_args_is_help=True)
log = logging.getLogger(__name__)


@app.callback()
def main(
    ctx: typer.Context,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="More logging")] = False,
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Configuration file (YAML)")
    ] = CONFIG_PATH,
) -> None:
    """Predict the final RC1 order of WRC rallies."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request at INFO level; the client logs what is useful itself.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    ctx.obj = config


def _fail(message: str) -> NoReturn:
    log.error("%s", message)
    raise typer.Exit(code=1)


def _project(ctx: typer.Context) -> ProjectConfig:
    try:
        return load_config(ctx.obj)
    except ConfigError as error:
        _fail(str(error))


def _client(config: ProjectConfig) -> WrcClient:
    return WrcClient(
        RawCache(config.paths.raw_path()),
        base_url=config.api.base_url,
        min_interval=config.api.min_interval_seconds,
    )


def _now() -> datetime:
    return utc_now()


@contextmanager
def _failures_as_exit(event_id: int | None = None) -> Iterator[None]:
    """Turn the expected errors of a fetch into a clear message and exit code 1."""
    try:
        yield
    except WrcNotFoundError as error:
        _fail(f"Event {event_id} not found" if event_id is not None else str(error))
    except WrcApiError as error:
        _fail(f"WRC API not reachable or failing: {error}")
    except (DataQualityError, ApiShapeError) as error:
        _fail(str(error))


@app.command()
def fetch(
    ctx: typer.Context,
    start: Annotated[int | None, typer.Option(help="First season (default seasons.first)")] = None,
    end: Annotated[
        int | None, typer.Option(help="Last season (default seasons.last, else the current year)")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Also refetch events that are already stored")
    ] = False,
    event: Annotated[
        int | None, typer.Option(help="Fetch only this event id, always fresh from the API")
    ] = None,
) -> None:
    """Fetch the WRC data: API -> data/raw/ (JSON cache) -> compact parquet in data/tables/."""
    if event is not None and (start is not None or end is not None or force):
        raise typer.BadParameter("--event cannot be combined with --start, --end or --force")
    config = _project(ctx)
    now = _now()
    tables_dir = config.paths.tables_path()
    if event is not None:
        with _failures_as_exit(event), _client(config) as client:
            data = fetch_single_event(client, tables_dir, event, now=now)
        typer.echo(summarize(data))
        if not data.final:
            log.info("The event is not final yet: no tables were written")
        return

    start = config.seasons.first if start is None else start
    end = config.seasons.resolved_last(now.date()) if end is None else end
    if start > end:
        raise typer.BadParameter("--start must be less than or equal to --end")
    with _failures_as_exit(), _client(config) as client:
        failures = fetch_seasons(client, tables_dir, start, end, now=now, force=force)
        log.info("Done: %d request(s), %d cache hit(s)", client.requests_made, client.cache_hits)
    if failures:
        _fail("Failed to fetch:\n" + "\n".join(f"  {failure}" for failure in failures))


class Suite(StrEnum):
    """What `wrc backtest` scores: the baselines, a feature experiment log (mode A: `features`) or
    the mode A models."""

    baselines = "baselines"
    features = "features"
    models = "models"
    mode_b_features = "mode-b-features"


class Mode(StrEnum):
    """Which models `wrc tune` tunes: before the start (A) or after every stage (B)."""

    A = "A"
    B = "B"


SUMMARY_COLUMNS_SHOWN = [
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
]


FEATURE_LOG_COLUMNS_SHOWN = [
    "experiment",
    "label",
    "features",
    "events",
    "position_score",
    "delta_score_vs_base",
    "delta_score_vs_base_se",
    "delta_score_vs_championship",
    "decision",
]


Workers = Annotated[
    int,
    typer.Option(min=1, help="Worker processes; the results are the same for any number"),
]


def _backtest_baselines(config: ProjectConfig, workers: int):
    """Run the baseline backtest; the summary rows of the validation and holdout periods."""
    _, summary = run_baseline_backtest(
        config.paths.tables_path(),
        config.paths.output_path(),
        first_season=config.backtest.first_season,
        workers=workers,
    )
    return summary[summary["period"] != "all"][SUMMARY_COLUMNS_SHOWN]


def _backtest_features(config: ProjectConfig, workers: int):
    """Run the feature experiment log (validation seasons only); the log columns worth a look."""
    experiments, _ = run_feature_backtest(
        config.paths.tables_path(),
        config.paths.output_path(),
        first_season=config.backtest.first_season,
        workers=workers,
    )
    return experiments[FEATURE_LOG_COLUMNS_SHOWN]


MODEL_SUMMARY_COLUMNS_SHOWN = [
    "model",
    "period",
    "events",
    "position_score",
    "delta_score_vs_championship",
    "delta_score_vs_championship_se",
    "mae",
    "winner_hit",
]


def _backtest_models(config: ProjectConfig, workers: int):
    """Score the configured models and the baselines on all events (the holdout included)."""
    if not config.model.tuned:
        _fail("config/config.yaml has no `model:` section; run `wrc tune` first")
    _, summary = run_model_backtest(
        config.paths.tables_path(),
        config.paths.output_path(),
        first_season=config.backtest.first_season,
        models=config.model.specs(),
        workers=workers,
    )
    return summary[MODEL_SUMMARY_COLUMNS_SHOWN]


CUTOFF_FEATURE_COLUMNS_SHOWN = [
    "experiment",
    "part",
    "events",
    "position_score",
    "delta_score_vs_base",
    "delta_score_vs_base_se",
    "delta_score_vs_current_order",
    "delta_score_vs_current_order_se",
    "decision",
]


def _mode_a_model(config: ProjectConfig) -> ModelSpec:
    """The configured mode A model: its order before the first stage is a mode B feature."""
    if not config.model.tuned:
        _fail("config/config.yaml has no `model:` section; run `wrc tune` first")
    return config.model.final_spec()


def _backtest_mode_b_features(config: ProjectConfig, workers: int):
    """Run the mode B feature experiment log (validation seasons only)."""
    experiments = run_cutoff_feature_backtest(
        config.paths.tables_path(),
        config.paths.output_path(),
        first_season=config.backtest.first_season,
        mode_a=_mode_a_model(config),
        workers=workers,
    )
    return experiments[CUTOFF_FEATURE_COLUMNS_SHOWN]


# The functions are looked up when the command runs, so a test can replace the backtests.
_SUITES = {
    Suite.baselines: _backtest_baselines,
    Suite.features: _backtest_features,
    Suite.models: _backtest_models,
    Suite.mode_b_features: _backtest_mode_b_features,
}


@app.command()
def backtest(
    ctx: typer.Context,
    suite: Annotated[Suite, typer.Option(help="What to backtest")] = Suite.baselines,
    workers: Workers = 1,
) -> None:
    """Walk-forward backtest -> output/backtests/ (the feature suites score validation only; the
    models suite scores the holdout, so run it only after `wrc tune` and the committed config)."""
    config = _project(ctx)
    try:
        shown = _SUITES[suite](config, workers)
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:
        _fail(f"Backtest failed: {error}")
    typer.echo(shown.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


def _model_block(tuning, tuned: dict[str, str], final: str) -> str:
    """The `model:` section of `config.yaml` for the selected models, as YAML text."""
    entries = {}
    for family, name in tuned.items():
        spec = tuned_spec(tuning, name)
        entries[family] = {
            "feature_set": spec.feature_set,
            "label": spec.label,
            "params": dict(spec.params),
            "half_life": spec.half_life,
        }
    body = yaml.safe_dump(
        {"model": {"final": final, "tuned": entries}},
        sort_keys=False,
        default_flow_style=None,
        width=1000,
    )
    return (
        "# From `wrc tune` on the validation events (output/backtests/model_tuning.csv).\n" + body
    )


def _family_best_lines(tuning, tuned: dict[str, str]) -> list[str]:
    """One line per family: its best model and whether the winner is a simpler one within one SE."""
    rows = tuning.set_index("model")
    lines = []
    for family, best in family_bests(tuning).items():
        winner = tuned[family]
        shown = f"{family}: family best {best} ({rows.loc[best, 'position_score']:.3f})"
        if winner == best:
            lines.append(f"{shown}; the winner is the best")
            continue
        delta, se = rows.loc[
            winner, ["delta_score_vs_family_best", "delta_score_vs_family_best_se"]
        ]
        spread = "n/a" if math.isnan(se) else f"{se:.3f}"
        lines.append(
            f"{shown}; the winner {winner} is a simpler configuration within one standard error"
            f" (difference {delta:.3f}, SE {spread})"
        )
    return lines


def _tune_mode_b(config: ProjectConfig, workers: int) -> None:
    """Tune the mode B models; print the family winners and where the final one may go live."""
    try:
        tuning, quarters = run_cutoff_tuning(
            config.paths.tables_path(),
            config.paths.output_path(),
            first_season=config.backtest.first_season,
            mode_a=_mode_a_model(config),
            workers=workers,
        )
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:
        _fail(f"Tuning failed: {error}")
    shown = ["model", "position_score", "delta_score_vs_current_order"]
    shown += ["delta_score_vs_current_order_se", "final"]
    winners = tuning.loc[tuning["selected"], shown]
    typer.echo(winners.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    typer.echo("")
    typer.echo(quarters.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    live = quarters.loc[quarters["live"], "part"].tolist()
    typer.echo(f"Better than the current order by more than one SE: {', '.join(live) or 'nowhere'}")


@app.command()
def tune(
    ctx: typer.Context,
    mode: Annotated[Mode, typer.Option(help="The models to tune: mode A or mode B")] = Mode.A,
    workers: Workers = 1,
) -> None:
    """Tune the models of one mode on the validation events -> output/backtests/.

    Mode A (`model_tuning.csv`) prints the winner of each family (the simplest model within one
    standard error of the family best), the final family and the `model:` block for config.yaml.
    Mode B (`mode_b_tuning.csv`, `mode_b_quarters.csv`) prints the winners and the quarters of the
    distance in which the final model beats the current order by more than one standard error.
    """
    config = _project(ctx)
    if mode is Mode.B:
        log.info("Tuning the mode B models; this takes a while")
        _tune_mode_b(config, workers)
        return
    log.info("Tuning the mode A models; this takes a while")
    try:
        tuning = run_model_tuning(
            config.paths.tables_path(),
            config.paths.output_path(),
            first_season=config.backtest.first_season,
            workers=workers,
        )
        tuned = select_tuned_models(tuning)
        final = select_final_model(tuning, tuned)
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:
        _fail(f"Tuning failed: {error}")
    winners = tuning.set_index("model").loc[
        list(tuned.values()),
        ["position_score", "delta_score_vs_championship", "delta_score_vs_championship_se"],
    ]
    winners.insert(0, "family", list(tuned))
    typer.echo(winners.reset_index().to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for line in _family_best_lines(tuning, tuned):
        typer.echo(line)
    typer.echo(f"Final model: {final} ({tuned[final]})")
    typer.echo("")
    typer.echo(_model_block(tuning, tuned, final))


@app.command()
def explore(ctx: typer.Context) -> None:
    """Explore the stored data (2018-2023 for the analyses, all seasons for the data quality) ->
    output/exploration/."""
    config = _project(ctx)
    log.info("Exploring the stored data; this takes about half a minute")
    try:
        results = run_exploration(
            config.paths.tables_path(),
            config.paths.output_path(),
            first_season=config.backtest.first_season,
        )
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:
        _fail(f"Exploration failed: {error}")
    for name, result in results.items():
        typer.echo(f"{name}.csv: {len(result)} rows")
    typer.echo(f"Written to {config.paths.output_path() / EXPLORATION_FOLDER}")


@app.command()
def predict(
    ctx: typer.Context,
    next_: Annotated[
        bool,
        typer.Option(
            "--next",
            help="Predict the next rally if its window is open and there is news (required)",
        ),
    ] = False,
) -> None:
    """Predict the next rally as far as the live data allows -> output/predictions/."""
    if not next_:
        raise typer.BadParameter("--next is required: it is the only way to predict for now")
    config = _project(ctx)
    try:
        with _failures_as_exit(), _client(config) as client:
            decision = predict_next(
                client,
                config.paths.tables_path(),
                config.paths.output_path(),
                now=_now(),
                mode_a_model=config.predict.mode_a_model,
                mode_b_model=config.predict.mode_b_model,
            )
    except (PredictionError, FileNotFoundError) as error:
        _fail(str(error))
    typer.echo(decision.message)


@app.command()
def evaluate(ctx: typer.Context) -> None:
    """Score the saved predictions of stored events -> output/prediction_history.json."""
    config = _project(ctx)
    output_dir = config.paths.output_path()
    try:
        history = evaluate_predictions(output_dir, config.paths.tables_path(), now=_now())
        write_history(history, output_dir)
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:
        _fail(f"Evaluation failed: {error}")
    typer.echo(format_history(history))


@app.command()
def readme(ctx: typer.Context) -> None:
    """Update the automatic prediction and score blocks in README.md."""
    config = _project(ctx)
    try:
        written = update_readme(README_PATH, config.paths.output_path())
    except FileNotFoundError as error:
        _fail(str(error))
    except ValueError as error:  # ReadmeError, or an unreadable prediction or history file
        _fail(f"README not updated: {error}")
    typer.echo("README.md updated" if written else "README.md unchanged")


@app.command("version")
def show_version() -> None:
    """Show the installed version."""
    typer.echo(version("wrc-predictor"))
