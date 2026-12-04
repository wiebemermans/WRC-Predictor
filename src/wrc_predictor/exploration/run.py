"""`run_exploration`: load the stored tables once, run every analysis and write the CSVs.

This is the only module of the exploration with I/O. The analyses themselves take DataFrames and
return DataFrames. The CSVs go to `{output_dir}/exploration/{name}.csv`, aggregated only.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wrc_predictor.data.store import load_table
from wrc_predictor.evaluation.backtest import (
    VALIDATION_LAST_SEASON,
    EventFrames,
    load_event_frames,
    write_csv,
)
from wrc_predictor.exploration.leader import leader_table, leader_wins, winner_position
from wrc_predictor.exploration.pre_event import (
    championship_informative,
    event_signal_scores,
    history_value,
    noise_floor,
    signal_predictions,
    signals_summary,
)
from wrc_predictor.exploration.quality import season_quality
from wrc_predictor.exploration.retirements import (
    car_outcomes,
    car_stage_steps,
    rejoin,
    retirement_dispersion,
    retirement_hazard,
    retirement_persistence,
    retirement_rates,
)
from wrc_predictor.exploration.road_order import (
    analysed,
    leg_road_rules,
    road_effect,
    road_positions,
    road_rules,
    road_sample,
    stage_noise,
)
from wrc_predictor.exploration.stats import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, round_for_csv

log = logging.getLogger(__name__)

EXPLORATION_FOLDER = "exploration"
# Stored tables the analyses read besides the frames.
TABLES_USED = ("events", "entries", "stages", "stage_times", "start_lists", "splits", "shakedown")


@dataclass(frozen=True)
class ExplorationInputs:
    """Everything the analyses read, loaded once."""

    events: list[EventFrames]  # all seasons, with their cut-off frames
    mode_a: pd.DataFrame  # the mode A frames of all events, concatenated
    cutoffs: pd.DataFrame  # the cut-off frames of the events up to `VALIDATION_LAST_SEASON`
    tables: dict[str, pd.DataFrame]  # `TABLES_USED`, all seasons


def load_inputs(tables_dir: Path) -> ExplorationInputs:
    """The frames and the stored tables; no stored event with data raises a ValueError.

    Items 2-6 only use the validation seasons: `cutoffs` holds the cut-off frames of the events up
    to `VALIDATION_LAST_SEASON`; the holdout stays out of every analysis except the data quality.
    """
    events = load_event_frames(tables_dir)
    if not events:
        raise ValueError(f"No stored event with data in {tables_dir}. Run `wrc fetch` first.")
    mode_a = pd.concat([event.mode_a for event in events], ignore_index=True)
    window = [
        frame
        for event in events
        if event.season <= VALIDATION_LAST_SEASON
        for frame in event.cutoffs
    ]
    if not window:
        raise ValueError(
            f"Items 2-6 need stored events up to {VALIDATION_LAST_SEASON}, "
            f"but {tables_dir} has none."
        )
    cutoffs = pd.concat(window, ignore_index=True)
    tables = {table: load_table(tables_dir, table) for table in TABLES_USED}
    log.info("Loaded %d events with %d RC1 starters", len(events), len(mode_a))
    return ExplorationInputs(events=events, mode_a=mode_a, cutoffs=cutoffs, tables=tables)


def _window(df: pd.DataFrame) -> pd.DataFrame:
    """The rows of the validation seasons (`season <= VALIDATION_LAST_SEASON`)."""
    return df[df["season"] <= VALIDATION_LAST_SEASON]


def run_exploration(
    tables_dir: Path,
    output_dir: Path,
    first_season: int,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, pd.DataFrame]:
    """Run the analyses on the stored tables and write one CSV per result.

    Returns the results by name. `first_season` is the first evaluated season of the analyses that
    need a previous season; `resamples` and `seed` are for the bootstrap and permutation draws.
    The analyses are added step by step; every result is written to
    `{output_dir}/exploration/{name}.csv`. Items 2-6 use the validation seasons only (item 4 from
    `first_season`); item 1 uses all seasons.
    """
    inputs = load_inputs(tables_dir)
    tables = inputs.tables
    options = {"resamples": resamples, "seed": seed}
    leader = leader_table(inputs.cutoffs, tables["stages"])
    cars = car_outcomes(inputs.cutoffs, tables["events"], tables["entries"])
    steps = car_stage_steps(inputs.cutoffs, tables["stages"])
    window = _window(inputs.mode_a)
    predictions = signal_predictions(window)
    championship = predictions[predictions["signal"] == "championship"]
    scores = event_signal_scores(window, predictions, tables["events"], first_season)
    road = road_positions(
        _window(tables["stages"]),
        _window(tables["stage_times"]),
        _window(tables["splits"]),
        _window(tables["start_lists"]),
        window,
    )
    legs = leg_road_rules(
        road,
        _window(tables["stages"]),
        inputs.cutoffs,
        championship,
        championship_informative(window),
    )
    sample = road_sample(
        _window(tables["stages"]),
        _window(tables["stage_times"]),
        road,
        inputs.cutoffs,
        tables["events"],
        legs,
    )
    used = analysed(sample)
    results = {
        "quality_seasons": season_quality(
            tables["events"],
            tables["stages"],
            tables["stage_times"],
            tables["start_lists"],
            tables["splits"],
            tables["shakedown"],
            inputs.mode_a,
        ),
        "leader_wins": leader_wins(leader, **options),
        "winner_position": winner_position(leader, **options),
        "retirement_rates": retirement_rates(cars, **options),
        "retirement_dispersion": retirement_dispersion(cars, **options),
        "retirement_persistence": retirement_persistence(cars, **options),
        "retirement_hazard": retirement_hazard(steps, cars, **options),
        "rejoin": rejoin(steps, **options),
        "road_rules": road_rules(legs),
        "road_effect": road_effect(used, **options),
        "stage_noise": stage_noise(sample, used),
        "signals_summary": signals_summary(scores, **options),
        "noise_floor": noise_floor(scores, **options),
        "history_value": history_value(window, championship, **options),
    }
    results = {name: round_for_csv(result) for name, result in results.items()}
    folder = output_dir / EXPLORATION_FOLDER
    for name, result in results.items():
        write_csv(result, folder / f"{name}.csv")
    log.info("Wrote %d CSV files to %s", len(results), folder)
    return results
