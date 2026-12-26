"""The odds experiment: `python -m wrc_predictor.evaluation.odds_experiment`.

The rule was fixed in `docs/odds_experiment.md` before the first run; this module only carries it
out. It reads the validation seasons only and writes one file,
`output/backtests/odds_experiment.csv`. It changes neither the configuration nor a prediction.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.backtest import DECIMALS, VALIDATION_LAST_SEASON, write_csv
from wrc_predictor.evaluation.frames import LABEL_COLUMNS
from wrc_predictor.evaluation.model_selection import feature_event_frames
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.models.baselines import ChampionshipBaseline
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.paths import OUTPUT_DIR, TABLES_DIR

log = logging.getLogger(__name__)

RESULT_FILE = "odds_experiment.csv"
FIRST_SEASON = 2019
# The mode A model as configured when the rule was fixed; a later `model.final` does not change it.
MODEL = ModelSpec("ridge", "kept", params={"alpha": 100.0}, half_life=2.0)
SIMULATIONS = 20_000
SEED = 0
TEMPERATURES = (
    *(0.02, 0.02779, 0.03861, 0.05365, 0.07455, 0.1036, 0.1439, 0.2),
    *(0.2779, 0.3861, 0.5365, 0.7455, 1.036, 1.439, 2.0),
)
RETIREMENTS = ("none", "shared", "driver")  # the simplest first: this breaks a tie
DRIVER_PRIOR = 20.0
STANDING_PRIOR = 5.0
REFERENCE = "standing"
EQUAL = "equal"
EVENTS = {"win": 1, "podium": 3}  # event -> number of places
LOG_LOSS_FLOOR = 1e-4
BINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ADOPT = "adopt"
DO_NOT_ADOPT = "do not adopt"
SCORES = ("brier_win", "brier_podium", "brier_mean", "log_loss_win", "winner_probability")
COLUMNS = (
    "section",
    "forecast",
    "retirement",
    "temperature",
    "events",
    *SCORES,
    "delta_brier_mean",
    "delta_brier_mean_se",
    "better",
    "worse",
    "decision",
    "event",
    "bin_low",
    "bin_high",
    "forecasts",
    "mean_predicted",
    "observed",
)


def candidates() -> list[tuple[str, float]]:
    """(retirement, temperature), in the order that breaks a tie."""
    return list(product(RETIREMENTS, sorted(TEMPERATURES, reverse=True)))


def candidate_name(retirement: str, temperature: float) -> str:
    return f"{retirement}_t{temperature:g}"


def simulate_odds(
    keys: Sequence[str],
    strength: np.ndarray,
    not_classified: np.ndarray,
    temperature: float,
    seed: Sequence[int],
    simulations: int = SIMULATIONS,
) -> np.ndarray:
    """One row per car in input order: the chance of a win and of a podium.

    The cars are sorted by `keys` before drawing, so the row order cannot change the result.
    """
    order = np.argsort(np.asarray(keys), kind="stable")
    n = len(order)
    rng = np.random.default_rng(list(seed))
    noise = rng.gumbel(size=(simulations, n))
    out = rng.random((simulations, n)) < np.asarray(not_classified)[order]
    key = np.where(out, -np.inf, np.asarray(strength)[order] / temperature + noise)
    places = np.argsort(np.argsort(-key, axis=1, kind="stable"), axis=1)
    chances = np.empty((n, len(EVENTS)))
    for column, count in enumerate(EVENTS.values()):
        chances[order, column] = ((places < count) & ~out).mean(axis=0)
    return chances


def not_classified_rates(history: pd.DataFrame, drivers: pd.Series, retirement: str) -> np.ndarray:
    """The chance per car of `drivers` of not being classified, from earlier rallies only."""
    if retirement == "none":
        return np.zeros(len(drivers))
    failed = ~history["classified"].astype(bool)
    shared = failed.mean()
    if retirement == "shared":
        return np.full(len(drivers), shared)
    by_driver = failed.groupby(history["driver_key"]).agg(["sum", "count"])
    own = by_driver.reindex(drivers).fillna(0)
    return ((own["sum"] + DRIVER_PRIOR * shared) / (own["count"] + DRIVER_PRIOR)).to_numpy()


def outcomes(event: pd.DataFrame) -> np.ndarray:
    """One row per car: did it win, was it on the podium (both only if classified)."""
    rank = event["classified_rank"].astype("float64")
    return np.column_stack([(rank <= count).to_numpy() for count in EVENTS.values()])


def standing_odds(history: pd.DataFrame, standing: pd.Series) -> np.ndarray:
    """The reference: the shrunk share per place in the standing, scaled to the places there are."""
    happened = outcomes(history)
    cars = len(standing)
    chances = np.empty((cars, len(EVENTS)))
    for column, count in enumerate(EVENTS.values()):
        hit = pd.Series(happened[:, column], index=history.index, dtype="float64")
        overall = hit.mean()
        by_place = hit.groupby(history["standing"]).agg(["sum", "count"])
        own = by_place.reindex(standing).fillna(0)
        rate = (own["sum"] + STANDING_PRIOR * overall) / (own["count"] + STANDING_PRIOR)
        chances[:, column] = np.minimum(rate * min(count, cars) / rate.sum(), 1.0)
    return chances


def equal_odds(cars: int) -> np.ndarray:
    return np.tile([min(count, cars) / cars for count in EVENTS.values()], (cars, 1))


def rally_scores(chances: np.ndarray, happened: np.ndarray) -> dict[str, float]:
    """The scores of one forecast for one rally; the winner columns are empty without a winner."""
    brier = ((chances - happened) ** 2).mean(axis=0)
    winner = happened[:, 0]
    probability = float(chances[winner, 0].sum()) if winner.any() else np.nan
    return {
        "brier_win": brier[0],
        "brier_podium": brier[1],
        "brier_mean": brier.mean(),
        "log_loss_win": -np.log(np.maximum(probability, LOG_LOSS_FLOOR)),
        "winner_probability": probability,
    }


def calibration_rows(chances: np.ndarray, happened: np.ndarray) -> list[dict[str, object]]:
    """Per event and bin: the number of forecasts, the mean chance and the observed share."""
    rows = []
    for column, event in enumerate(EVENTS):
        predicted = chances[:, column]
        which = np.clip(np.searchsorted(BINS, predicted, side="left") - 1, 0, len(BINS) - 2)
        for index, (low, high) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
            part = which == index
            row = {"event": event, "bin_low": low, "bin_high": high, "forecasts": int(part.sum())}
            if part.any():
                row["mean_predicted"] = predicted[part].mean()
                row["observed"] = happened[part, column].mean()
            rows.append(row)
    return rows


def select_candidate(brier_mean: pd.Series) -> str:
    """The lowest mean Brier score (rounded); `min` keeps the first of equal values, so the order
    of the index, that of `candidates`, breaks a tie."""
    return min(brier_mean.index, key=lambda name: round(brier_mean[name], DECIMALS))


def recommend(model: pd.Series, reference: pd.Series) -> str:
    """Adopt only if more than one SE better on the mean and not worse on either event."""
    gain = -round(model["delta_brier_mean"], DECIMALS)
    better = gain > round(model["delta_brier_mean_se"], DECIMALS)  # False without an SE
    not_worse = all(
        round(model[column], DECIMALS) <= round(reference[column], DECIMALS)
        for column in ("brier_win", "brier_podium")
    )
    return ADOPT if better and not_worse else DO_NOT_ADOPT


def forecasts(
    inputs: FeatureInputs, simulations: int = SIMULATIONS
) -> list[tuple[pd.DataFrame, dict[str, np.ndarray]]]:
    """Per rally from `FIRST_SEASON` on: its frame and the chances of every forecast."""
    if (inputs.events["season"] > VALIDATION_LAST_SEASON).any():
        raise ValueError(f"The odds experiment takes no season after {VALIDATION_LAST_SEASON}")
    events = feature_event_frames(inputs)
    cars = pd.concat([event.mode_a for event in events], ignore_index=True)
    # The baseline only uses rallies before the one it predicts.
    baseline = ChampionshipBaseline().fit(cars)
    for event in events:
        event.mode_a["standing"] = baseline.predict(
            event.mode_a.drop(columns=list(LABEL_COLUMNS))
        ).to_numpy()
    cars = pd.concat([event.mode_a for event in events], ignore_index=True)
    predictor = MODEL.predictor().fit(cars)
    columns = MODEL.feature_columns()
    result = []
    for event in events:
        if event.season < FIRST_SEASON:
            continue
        frame = event.mode_a
        history = cars[cars["start_date"] < event.start_date]
        model = predictor.fitted_model_for(event.start_date, event.season)
        strength = -model.predict(frame[columns].astype("float64"))
        rates = {
            retirement: not_classified_rates(history, frame["driver_key"], retirement)
            for retirement in RETIREMENTS
        }
        chances = {
            candidate_name(retirement, temperature): simulate_odds(
                frame["driver_key"].tolist(),
                strength,
                rates[retirement],
                temperature,
                (SEED, event.season, event.round),
                simulations,
            )
            for retirement, temperature in candidates()
        }
        chances[REFERENCE] = standing_odds(history, frame["standing"])
        chances[EQUAL] = equal_odds(len(frame))
        result.append((frame, chances))
    return result


def compare_odds(inputs: FeatureInputs, simulations: int = SIMULATIONS) -> pd.DataFrame:
    """The candidates, the references and the calibration on `inputs`. Returns `COLUMNS`."""
    rallies = forecasts(inputs, simulations)
    scores = {
        name: pd.DataFrame(
            [rally_scores(chances[name], outcomes(frame)) for frame, chances in rallies]
        )
        for name in rallies[0][1]
    }
    settings = {candidate_name(*candidate): candidate for candidate in candidates()}
    rows = []
    for name, per_rally in scores.items():
        difference = per_rally["brier_mean"] - scores[REFERENCE]["brier_mean"]
        row = {"section": "reference", "forecast": name, "events": len(per_rally)}
        if name in settings:
            row["section"] = "candidate"
            row["retirement"], row["temperature"] = settings[name]
        row.update(per_rally.mean())
        if name != REFERENCE:
            row["delta_brier_mean"] = difference.mean()
            row["delta_brier_mean_se"] = difference.std(ddof=1) / np.sqrt(len(difference))
            row["better"] = int((difference < 0).sum())
            row["worse"] = int((difference > 0).sum())
        rows.append(row)
    table = pd.DataFrame(rows, columns=list(COLUMNS)).astype({"decision": "object"})
    table = table.set_index("forecast", drop=False)

    chosen = select_candidate(table.loc[list(settings), "brier_mean"].astype("float64"))
    decision = recommend(table.loc[chosen], table.loc[REFERENCE])
    table.loc[chosen, "decision"] = f"chosen: {decision}"

    calibration = []
    happened = np.vstack([outcomes(frame) for frame, _ in rallies])
    for name in (chosen, REFERENCE, EQUAL):
        chances = np.vstack([part[name] for _, part in rallies])
        calibration += [
            {"section": "calibration", "forecast": name, **row}
            for row in calibration_rows(chances, happened)
        ]
    out = pd.concat(
        [table, pd.DataFrame(calibration, columns=list(COLUMNS))], ignore_index=True
    ).astype({column: "Int64" for column in ("events", "better", "worse", "forecasts")})
    return out.round(DECIMALS)


def run_odds_experiment(
    tables_dir: Path, output_dir: Path, simulations: int = SIMULATIONS
) -> pd.DataFrame:
    """`compare_odds` on the stored validation seasons; later seasons are not loaded."""
    inputs = load_feature_inputs(tables_dir, last_season=VALIDATION_LAST_SEASON)
    table = compare_odds(inputs, simulations)
    path = output_dir / "backtests" / RESULT_FILE
    write_csv(table, path)
    log.info("Wrote %s", path)
    return table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = run_odds_experiment(TABLES_DIR, OUTPUT_DIR)
    print(table[table["section"] != "calibration"].dropna(axis=1, how="all").to_string(index=False))


if __name__ == "__main__":
    main()
