"""The odds experiment with a points reference:
`python -m wrc_predictor.evaluation.odds_points_experiment`.

The rule was fixed in `docs/odds_points_experiment.md` before the first run; this module only
carries it out. It reads the validation seasons only and writes one file,
`output/backtests/odds_points_experiment.csv`. It changes neither the configuration nor a
prediction.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.backtest import DECIMALS, VALIDATION_LAST_SEASON, write_csv
from wrc_predictor.evaluation.odds_experiment import (
    EQUAL,
    REFERENCE,
    RETIREMENTS,
    SCORES,
    SEED,
    SIMULATIONS,
    candidate_name,
    candidates,
    forecasts,
    not_classified_rates,
    outcomes,
    rally_scores,
    recommend,
    select_candidate,
    simulate_odds,
)
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.paths import OUTPUT_DIR, TABLES_DIR

log = logging.getLogger(__name__)

RESULT_FILE = "odds_points_experiment.csv"
FIRST_SCORED_SEASON = 2020  # the rallies of 2019 only serve to choose settings
LAST_SEASON_WEIGHTS = (1, 3, 6, 12)  # last season counts as this many rallies
MAX_POINTS = 25  # of a win; it only sets the scale of the strength
MODEL_SIDE = "model"
POINTS_SIDE = "points"
COLUMNS = (
    "section",
    "side",
    "season",
    "candidate",
    "events",
    *SCORES,
    "delta_brier_mean",
    "delta_brier_mean_se",
    "better",
    "worse",
    "decision",
)


def points_candidates() -> list[tuple[str, float, int]]:
    """(retirement, temperature, weight of last season), in the order that breaks a tie."""
    return [(*setting, weight) for setting, weight in product(candidates(), LAST_SEASON_WEIGHTS)]


def points_name(retirement: str, temperature: float, weight: int) -> str:
    return f"{candidate_name(retirement, temperature)}_w{weight}"


def points_strength(
    history: pd.DataFrame, drivers: pd.Series, season: int, weight: int
) -> np.ndarray:
    """Points per rally, with last season's average counted as `weight` rallies.

    `history` holds the cars of the rallies before the one to predict.
    """
    now = history[history["season"] == season]
    last = history[history["season"] == season - 1]
    points = drivers.map(now.groupby("driver_key")["points"].sum()).fillna(0)
    average = drivers.map(last.groupby("driver_key")["points"].sum()).fillna(0)
    average = average / max(last["event_id"].nunique(), 1)
    per_rally = (points + weight * average) / (now["event_id"].nunique() + weight)
    return (per_rally / MAX_POINTS).to_numpy(dtype="float64")


def points_forecasts(
    history: pd.DataFrame, frame: pd.DataFrame, simulations: int = SIMULATIONS
) -> dict[str, np.ndarray]:
    """The chances of every points candidate for the rally of `frame`."""
    season, round_ = int(frame["season"].iloc[0]), int(frame["round"].iloc[0])
    drivers = frame["driver_key"]
    rates = {name: not_classified_rates(history, drivers, name) for name in RETIREMENTS}
    strengths = {
        weight: points_strength(history, drivers, season, weight) for weight in LAST_SEASON_WEIGHTS
    }
    return {
        points_name(retirement, temperature, weight): simulate_odds(
            drivers.tolist(),
            strengths[weight],
            rates[retirement],
            temperature,
            (SEED, season, round_),
            simulations,
        )
        for retirement, temperature, weight in points_candidates()
    }


def _points_scores(
    history: pd.DataFrame, frame: pd.DataFrame, simulations: int
) -> dict[str, dict[str, float]]:
    happened = outcomes(frame)
    chances = points_forecasts(history, frame, simulations)
    return {name: rally_scores(values, happened) for name, values in chances.items()}


def score_rallies(
    inputs: FeatureInputs, simulations: int = SIMULATIONS, workers: int = 1
) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    """The season of every rally from 2019 on, and per forecast its scores (one row per rally)."""
    from joblib import Parallel, delayed  # only needed here

    rallies = forecasts(inputs, simulations)
    cars = inputs.cars
    with_history = [
        (cars[cars["start_date"] < frame["start_date"].iloc[0]], frame) for frame, _ in rallies
    ]
    points = Parallel(n_jobs=workers)(
        delayed(_points_scores)(history, frame, simulations) for history, frame in with_history
    )
    scores = [
        {
            **{name: rally_scores(chances, outcomes(frame)) for name, chances in by_name.items()},
            **from_points,
        }
        for (frame, by_name), from_points in zip(rallies, points, strict=True)
    ]
    seasons = pd.Series([int(frame["season"].iloc[0]) for frame, _ in rallies])
    return seasons, {name: pd.DataFrame([rally[name] for rally in scores]) for name in scores[0]}


def choose_per_season(
    seasons: pd.Series, scores: dict[str, pd.DataFrame], names: Sequence[str]
) -> dict[int, str]:
    """Per scored season the best of `names` on the rallies of the seasons before it."""
    brier = pd.DataFrame({name: scores[name]["brier_mean"] for name in names})
    return {
        season: select_candidate(brier[seasons < season].mean())
        for season in sorted(set(seasons[seasons >= FIRST_SCORED_SEASON]))
    }


def _paired(ours: pd.DataFrame, theirs: pd.DataFrame) -> dict[str, float]:
    difference = ours["brier_mean"] - theirs["brier_mean"]
    return {
        "delta_brier_mean": difference.mean(),
        "delta_brier_mean_se": difference.std(ddof=1) / np.sqrt(len(difference)),
        "better": int((difference < 0).sum()),
        "worse": int((difference > 0).sum()),
    }


def compare_with_points(
    inputs: FeatureInputs, simulations: int = SIMULATIONS, workers: int = 1
) -> pd.DataFrame:
    """The verdict, the two sides per season and the candidates. Returns `COLUMNS`.

    Every difference is against the points side, on the same rallies.
    """
    seasons, scores = score_rallies(inputs, simulations, workers)
    sides = {
        MODEL_SIDE: [candidate_name(*candidate) for candidate in candidates()],
        POINTS_SIDE: [points_name(*candidate) for candidate in points_candidates()],
    }
    scored = seasons >= FIRST_SCORED_SEASON
    chosen = {side: choose_per_season(seasons, scores, names) for side, names in sides.items()}
    picked = {
        side: pd.concat([scores[name][seasons == season] for season, name in by_season.items()])
        for side, by_season in chosen.items()
    }
    for reference in (REFERENCE, EQUAL):
        picked[reference] = scores[reference][scored]

    rows = []
    for side, values in picked.items():
        row = {"section": "result", "side": side, "events": len(values), **values.mean()}
        if side != POINTS_SIDE:
            row.update(_paired(values, picked[POINTS_SIDE]))
        rows.append(row)
    by_side = {row["side"]: pd.Series(row) for row in rows}
    rows[0]["decision"] = recommend(by_side[MODEL_SIDE], by_side[POINTS_SIDE])

    for season in chosen[MODEL_SIDE]:
        part = seasons[scored] == season
        for side, by_season in chosen.items():
            values = picked[side][part]
            row = {"section": "season", "side": side, "season": season, "events": len(values)}
            row.update({"candidate": by_season[season], **values.mean()})
            if side != POINTS_SIDE:
                row.update(_paired(values, picked[POINTS_SIDE][part]))
            rows.append(row)
    for side, names in sides.items():
        for name in names:
            values = scores[name][scored]
            row = {"section": "candidate", "side": side, "candidate": name, "events": len(values)}
            rows.append({**row, **values.mean()})
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    return table.astype(
        {column: "Int64" for column in ("season", "events", "better", "worse")}
    ).round(DECIMALS)


def run_odds_points_experiment(
    tables_dir: Path, output_dir: Path, simulations: int = SIMULATIONS, workers: int = 4
) -> pd.DataFrame:
    """`compare_with_points` on the stored validation seasons; later seasons are not loaded."""
    inputs = load_feature_inputs(tables_dir, last_season=VALIDATION_LAST_SEASON)
    table = compare_with_points(inputs, simulations, workers)
    path = output_dir / "backtests" / RESULT_FILE
    write_csv(table, path)
    log.info("Wrote %s", path)
    return table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = run_odds_points_experiment(TABLES_DIR, OUTPUT_DIR)
    shown = table[table["section"] != "candidate"]
    print(shown.dropna(axis=1, how="all").to_string(index=False))


if __name__ == "__main__":
    main()
