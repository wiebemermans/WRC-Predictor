"""`run_exploration`: load the stored tables once, run every analysis and write the CSVs.

This is the only module of the exploration with I/O. The analyses themselves take DataFrames and
return DataFrames. The CSVs go to `{output_dir}/exploration/{name}.csv`, aggregated only.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wrc_predictor.data.store import load_table
from wrc_predictor.evaluation.backtest import EventFrames, load_event_frames, write_csv
from wrc_predictor.exploration.quality import season_quality
from wrc_predictor.exploration.stats import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED

log = logging.getLogger(__name__)

EXPLORATION_FOLDER = "exploration"
# Stored tables the analyses read besides the frames (`entries` and the rest are in the frames).
TABLES_USED = ("events", "stages", "stage_times", "start_lists", "splits", "shakedown")


@dataclass(frozen=True)
class ExplorationInputs:
    """Everything the analyses read, loaded once."""

    events: list[EventFrames]
    mode_a: pd.DataFrame  # the mode A frames of all events, concatenated
    tables: dict[str, pd.DataFrame]  # `TABLES_USED`, all seasons


def load_inputs(tables_dir: Path) -> ExplorationInputs:
    """The mode A frames and the stored tables; no stored event with data raises a ValueError."""
    events = load_event_frames(tables_dir, cutoffs=False)
    if not events:
        raise ValueError(f"No stored event with data in {tables_dir}. Run `wrc fetch` first.")
    mode_a = pd.concat([event.mode_a for event in events], ignore_index=True)
    tables = {table: load_table(tables_dir, table) for table in TABLES_USED}
    log.info("Loaded %d events with %d RC1 starters", len(events), len(mode_a))
    return ExplorationInputs(events=events, mode_a=mode_a, tables=tables)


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
    need a previous season; `resamples` and `seed` are for the bootstrap intervals. The analyses
    are added step by step; every result is written to `{output_dir}/exploration/{name}.csv`.
    """
    inputs = load_inputs(tables_dir)
    tables = inputs.tables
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
    }
    folder = output_dir / EXPLORATION_FOLDER
    for name, result in results.items():
        write_csv(result, folder / f"{name}.csv")
    log.info("Wrote %d CSV files to %s", len(results), folder)
    return results
