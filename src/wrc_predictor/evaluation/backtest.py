"""Walk-forward backtest: every event is predicted with only earlier events as history.

Events are taken in date order. For each evaluated event a fresh predictor is fitted on the frames
of all earlier events (an expanding window over seasons) and predicts the event without its label
columns; the prediction is then scored against the labels. Mode A predicts once per event, mode B
once per stage cut-off. Every predictor of a mode is scored on exactly the same events and
cut-offs. Seasons before `first_season` are training history only. The protocol and the output
columns are documented in `docs/evaluation.md`. With more than one worker every predictor runs in
its own task; the result is the same.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

import pandas as pd

from wrc_predictor.data.store import stored_event_tables
from wrc_predictor.evaluation.frames import (
    CUTOFF_FRAME_COLUMNS,
    LABEL_COLUMNS,
    MODE_A_COLUMNS,
    cutoff_frame,
    event_frame,
)
from wrc_predictor.evaluation.metrics import METRIC_COLUMNS, score_event
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.models.baselines import MODE_A_BASELINES, MODE_B_BASELINES, Predictor
from wrc_predictor.models.specs import check_positive_int
from wrc_predictor.output import write_atomic

log = logging.getLogger(__name__)

# Model choices and tuning use the validation seasons only; the holdout is for reporting. A rule
# of the project (see CLAUDE.md), so a constant and not a setting.
VALIDATION_LAST_SEASON = 2023
HOLDOUT_FIRST_SEASON = VALIDATION_LAST_SEASON + 1

EVENT_TABLES_USED = ("entries", "results", "stages", "stage_times", "stage_results", "shakedown")
OPTIONAL_TABLES = ("shakedown",)

RESULT_COLUMNS = (
    "mode",
    "model",
    "period",
    "season",
    "round",
    "event_id",
    "event",
    "stage_index",
    "stage_number",
    "stages_completed",
    "distance_share",
    *METRIC_COLUMNS,
)
SCORE_COLUMNS = ("mae", "spearman", "winner_hit", "podium_overlap", "position_score")
SUMMARY_COLUMNS = ("mode", "model", "period", "group", "events", "predictions", *SCORE_COLUMNS)
PERIODS = ("validation", "holdout", "all")
# Mode B cut-offs grouped by the share of the planned distance driven; the cut-off after the last
# stage with times is its own group, because the current order is then almost the result.
DISTANCE_GROUPS = (("0-25%", 0.25), ("25-50%", 0.5), ("50-75%", 0.75), ("75-100%", 1.0))
FINAL_GROUP = "final stage"
DECIMALS = 6

BASELINES_RESULT_FILE = "backtest_baselines.csv"
BASELINES_SUMMARY_FILE = "backtest_baselines_summary.csv"

PredictorFactory = Callable[[], Predictor]


@dataclass(frozen=True)
class EventFrames:
    """The frames of one event: the mode A frame and one cut-off frame per cut-off."""

    season: int
    round: int
    event_id: int
    name: str
    start_date: pd.Timestamp
    mode_a: pd.DataFrame
    cutoffs: tuple[pd.DataFrame, ...]


def period_of(season: int) -> str:
    """`validation` up to `VALIDATION_LAST_SEASON`, `holdout` after it."""
    return "validation" if season <= VALIDATION_LAST_SEASON else "holdout"


def load_event_frames(tables_dir: Path, *, cutoffs: bool = True) -> list[EventFrames]:
    """The frames of every stored event with data, in date order.

    Without `cutoffs` only the mode A frames are built (`EventFrames.cutoffs` is empty), which is
    much faster. No stored event gives an empty list: the calendar of a new season can exist
    before any of its events is stored.
    """
    events = []
    for row, tables in stored_event_tables(tables_dir, EVENT_TABLES_USED, OPTIONAL_TABLES):
        event_id = int(row["event_id"])
        try:
            replay = Replay(tables)
            mode_a = event_frame(row, tables, replay)
            cut = tuple(cutoff_frame(mode_a, replay, k) for k in replay.cutoffs) if cutoffs else ()
        except ValueError as error:
            label = f"{row['season']} {row['name']} (event {event_id})"
            raise ValueError(f"{label}: {error}") from error
        events.append(
            EventFrames(
                season=int(row["season"]),
                round=int(row["round"]),
                event_id=event_id,
                name=str(row["name"]),
                start_date=pd.Timestamp(row["start_date"]),
                mode_a=mode_a,
                cutoffs=cut,
            )
        )
    return events


def run_backtest(
    events: Sequence[EventFrames],
    mode_a: Mapping[str, PredictorFactory],
    mode_b: Mapping[str, PredictorFactory],
    first_season: int,
    workers: int = 1,
) -> pd.DataFrame:
    """Score every predictor on every event from `first_season` on (mode B: every cut-off).

    Before each evaluated event, a fresh predictor per name is fitted on the frames of all
    events that started earlier. Returns one row per predictor and event (mode A) or per
    predictor, event and cut-off (mode B), with `RESULT_COLUMNS`, sorted.

    With `workers` above 1 the predictors are spread over that many processes, with exactly the
    same result; the factories must then be picklable (a closure is if what it captures is).
    """
    check_positive_int("workers", workers)
    if not mode_a and not mode_b:
        raise ValueError("No predictors to backtest")
    ordered = sorted(events, key=lambda event: (event.start_date, event.event_id))
    if not any(event.season >= first_season for event in ordered):
        raise ValueError(f"No event in or after the first evaluated season {first_season}")

    if workers == 1:
        rows = _raw_rows(ordered, mode_a, mode_b, first_season)
    else:
        rows = _parallel_rows(ordered, mode_a, mode_b, first_season, workers)

    results = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    results = results.astype({"stage_number": "Int64", "position_score": "float64"})
    results["spearman"] = results["spearman"].astype("float64")
    results = results.sort_values(
        ["mode", "model", "season", "round", "stage_index"], kind="stable"
    ).reset_index(drop=True)
    return results.round(DECIMALS)


def _raw_rows(
    ordered: Sequence[EventFrames],
    mode_a: Mapping[str, PredictorFactory],
    mode_b: Mapping[str, PredictorFactory],
    first_season: int,
) -> list[dict[str, object]]:
    """The walk-forward loop over `ordered` (in date order): the unsorted result rows."""
    history_a = pd.DataFrame(columns=list(MODE_A_COLUMNS))
    history_b = pd.DataFrame(columns=list(CUTOFF_FRAME_COLUMNS))
    rows: list[dict[str, object]] = []
    # Events that start on the same day never see each other: the history grows per start date.
    for _, same_day in groupby(ordered, key=lambda event: event.start_date):
        group = list(same_day)
        for event in group:
            if event.season < first_season:
                continue
            for name, factory in mode_a.items():
                predictor = factory().fit(history_a.copy())
                rows.append(_score(event, "A", name, predictor, event.mode_a))
            for name, factory in mode_b.items():
                predictor = factory().fit(history_b.copy())
                for frame in event.cutoffs:
                    rows.append(_score(event, "B", name, predictor, frame))
        if mode_a:
            history_a = _append(history_a, [event.mode_a for event in group])
        if mode_b:
            history_b = _append(history_b, [frame for event in group for frame in event.cutoffs])
    return rows


def _parallel_rows(
    ordered: Sequence[EventFrames],
    mode_a: Mapping[str, PredictorFactory],
    mode_b: Mapping[str, PredictorFactory],
    first_season: int,
    workers: int,
) -> list[dict[str, object]]:
    """`_raw_rows` with one task per predictor, spread over `workers` processes.

    All rows of a (mode, model) come from one task in event order, so the stable sort of the caller
    gives the same frame as one pass over all predictors.
    """
    from joblib import Parallel, delayed, parallel_config  # only needed with several workers

    # Mode A never reads the cut-off frames, so they are not sent to its tasks.
    bare = [replace(event, cutoffs=()) for event in ordered]
    tasks = [(bare, {name: factory}, {}) for name, factory in mode_a.items()]
    tasks += [(ordered, {}, {name: factory}) for name, factory in mode_b.items()]
    # One BLAS/OpenMP thread per process, so the workers do not compete for the cores.
    with parallel_config(backend="loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=min(workers, len(tasks)), batch_size=1, max_nbytes=None)(
            delayed(_raw_rows)(events, a, b, first_season) for events, a, b in tasks
        )
    return [row for part in parts for row in part]


def _append(history: pd.DataFrame, frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return history
    if history.empty:
        return pd.concat(frames, ignore_index=True)
    return pd.concat([history, *frames], ignore_index=True)


def _score(
    event: EventFrames, mode: str, model: str, predictor: Predictor, frame: pd.DataFrame
) -> dict[str, object]:
    """Predict the frame without its labels and score it against them."""
    predicted = predictor.predict(frame.drop(columns=list(LABEL_COLUMNS)))
    metrics = score_event(frame[list(LABEL_COLUMNS)], predicted)
    cutoff = mode == "B"
    return {
        "mode": mode,
        "model": model,
        "period": period_of(event.season),
        "season": event.season,
        "round": event.round,
        "event_id": event.event_id,
        "event": event.name,
        "stage_index": int(frame["stage_index"].iloc[0]) if cutoff else 0,
        "stage_number": int(frame["stage_number"].iloc[0]) if cutoff else pd.NA,
        "stages_completed": int(frame["stages_completed"].iloc[0]) if cutoff else 0,
        "distance_share": float(frame["distance_share"].iloc[0]) if cutoff else 0.0,
        **metrics,
    }


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean scores per mode, model and period; mode B also per distance group.

    Means are over all predictions in a group (in mode B every cut-off counts once, so long
    rallies weigh more); `position_score` skips predictions without a score.
    """
    if results.empty:
        return pd.DataFrame(columns=list(SUMMARY_COLUMNS))
    labelled = results.assign(group=_groups(results))
    rows = []
    for (mode, model), part in labelled.groupby(["mode", "model"], sort=True):
        groups = ["all"] if mode == "A" else ["all", *(name for name, _ in DISTANCE_GROUPS)]
        if mode == "B":
            groups.append(FINAL_GROUP)
        for period in PERIODS:
            in_period = part if period == "all" else part[part["period"] == period]
            for group in groups:
                selected = in_period if group == "all" else in_period[in_period["group"] == group]
                if selected.empty:
                    continue
                rows.append(
                    {
                        "mode": mode,
                        "model": model,
                        "period": period,
                        "group": group,
                        "events": selected["event_id"].nunique(),
                        "predictions": len(selected),
                        **{column: selected[column].mean() for column in SCORE_COLUMNS},
                    }
                )
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS)).round(DECIMALS)


def _groups(results: pd.DataFrame) -> pd.Series:
    """The distance group of every mode B row ("all" for mode A rows)."""
    groups = pd.Series("all", index=results.index, dtype="object")
    mode_b = results["mode"] == "B"
    last = results[mode_b].groupby(["model", "event_id"])["stage_index"].transform("max")
    for name, upper in reversed(DISTANCE_GROUPS):
        groups[mode_b & (results["distance_share"] <= upper)] = name
    groups[last.index[results.loc[last.index, "stage_index"] == last]] = FINAL_GROUP
    return groups


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically with fixed line endings, so a rerun gives identical bytes."""
    write_atomic(
        path, lambda tmp: df.to_csv(tmp, index=False, lineterminator="\n", encoding="utf-8")
    )


def run_baseline_backtest(
    tables_dir: Path, output_dir: Path, first_season: int, workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`wrc backtest --suite baselines`: backtest every baseline and write the two CSVs."""
    events = load_event_frames(tables_dir)
    log.info(
        "Loaded %d events with %d cut-offs",
        len(events),
        sum(len(event.cutoffs) for event in events),
    )
    results = run_backtest(events, MODE_A_BASELINES, MODE_B_BASELINES, first_season, workers)
    summary = summarize(results)
    folder = output_dir / "backtests"
    write_csv(results, folder / BASELINES_RESULT_FILE)
    write_csv(summary, folder / BASELINES_SUMMARY_FILE)
    log.info("Wrote %s and %s", folder / BASELINES_RESULT_FILE, folder / BASELINES_SUMMARY_FILE)
    return results, summary
