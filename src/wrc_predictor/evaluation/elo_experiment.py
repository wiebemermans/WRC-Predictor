"""The Elo experiment: `python -m wrc_predictor.evaluation.elo_experiment`.

The rule was fixed in `docs/elo_experiment.md` before the first run; this module only carries it
out. It reads the validation seasons only and writes one file,
`output/backtests/elo_experiment.csv`. It changes neither the configuration nor a prediction.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

import pandas as pd

from wrc_predictor.evaluation.backtest import (
    DECIMALS,
    SCORE_COLUMNS,
    VALIDATION_LAST_SEASON,
    EventFrames,
    run_backtest,
    write_csv,
)
from wrc_predictor.evaluation.compare import paired_differences
from wrc_predictor.evaluation.model_selection import feature_event_frames
from wrc_predictor.features.elo import ELO_COLUMNS, EloParams, elo_columns, elo_ratings
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.models.baselines import ChampionshipBaseline, _ChainBaseline, _Key
from wrc_predictor.models.linear import RidgeFeaturePredictor
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.paths import OUTPUT_DIR, TABLES_DIR

log = logging.getLogger(__name__)

RESULT_FILE = "elo_experiment.csv"
FIRST_SEASON = 2019
ELO_K_FACTORS = (32.0, 64.0, 128.0)
ELO_REVERSIONS = (0.0, 0.25, 0.5)
# The mode A model as configured when the rule was fixed; a later `model.final` does not change it.
MODEL = ModelSpec("ridge", "kept", params={"alpha": 100.0}, half_life=2.0)
ELO_MODEL = f"{MODEL.name}_elo"
REFERENCE = "championship"
ADOPT = "adopt"
DO_NOT_ADOPT = "do not adopt"

COLUMNS = (
    "model",
    "step",
    "k",
    "reversion",
    "surface",
    "features",
    "events",
    *SCORE_COLUMNS,
    "winners",
    "reference",
    "delta_score",
    "delta_score_se",
    "delta_mae",
    "delta_mae_se",
    "better",
    "worse",
    "decision",
)


def elo_candidates() -> list[EloParams]:
    """The 18 parameter sets, the simplest first: this is the order that breaks a tie."""
    return [
        EloParams(k, reversion, surface)
        for surface, k, reversion in product((False, True), ELO_K_FACTORS, ELO_REVERSIONS)
    ]


def elo_name(params: EloParams) -> str:
    surface = "_surface" if params.surface else ""
    return f"elo_k{params.k:g}_r{params.reversion:g}{surface}"


class EloPredictor(_ChainBaseline):
    """The order of the rating in `column`, highest first, then the chain of the baselines."""

    def __init__(self, column: str) -> None:
        super().__init__()
        self.column = column
        self._event_columns = (*_ChainBaseline._event_columns, column)

    def _primary_keys(self, event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
        return [(event[self.column], False)]


def select_elo(results: pd.DataFrame, candidates: Sequence[EloParams]) -> EloParams:
    """The highest mean position score (rounded); a tie goes to the first candidate."""
    means = results.groupby("model")["position_score"].mean()
    return max(candidates, key=lambda params: round(float(means[elo_name(params)]), DECIMALS))


def recommend(delta: float, se: float, winners_with: int, winners_without: int) -> str:
    """Adopt only if more than one standard error better and not fewer winners."""
    better = round(delta, DECIMALS) > round(se, DECIMALS)  # False without a standard error
    return ADOPT if better and winners_with >= winners_without else DO_NOT_ADOPT


def _with_ratings(
    events: Sequence[EventFrames], cars: pd.DataFrame, candidates: Sequence[EloParams]
) -> list[EventFrames]:
    """Every mode A frame with one rating column per candidate."""
    ratings = cars[["event_id", "entry_id"]].assign(
        **{elo_name(params): elo_ratings(cars, params) for params in candidates}
    )
    return [
        replace(
            event,
            mode_a=event.mode_a.merge(
                ratings, on=["event_id", "entry_id"], how="left", validate="one_to_one"
            ),
        )
        for event in events
    ]


def _with_elo_features(events: Sequence[EventFrames], column: str) -> list[EventFrames]:
    return [
        replace(
            event,
            mode_a=event.mode_a.assign(
                **elo_columns(event.mode_a["event_id"], event.mode_a[column])
            ),
        )
        for event in events
    ]


def _rows(
    results: pd.DataFrame, models: Sequence[str], reference: str | None
) -> list[dict[str, object]]:
    """One row per model: the mean scores, and the paired columns against `reference`."""
    paired = None
    if reference is not None:
        part = results[results["model"].isin([reference, *models])]
        paired = paired_differences(part, reference).set_index("model")
    rows = []
    for model in models:
        part = results[results["model"] == model]
        row = {
            "model": model,
            "events": len(part),
            **{column: part[column].mean() for column in SCORE_COLUMNS},
            "winners": int(part["winner_hit"].sum()),
            "reference": reference or "",
        }
        if paired is not None:
            row.update(paired.loc[model].drop("events").to_dict())
        rows.append(row)
    return rows


def compare_elo(
    inputs: FeatureInputs, candidates: Sequence[EloParams] | None = None, workers: int = 1
) -> pd.DataFrame:
    """Steps A and B on `inputs`, which may hold validation seasons only. Returns `COLUMNS`."""
    if (inputs.events["season"] > VALIDATION_LAST_SEASON).any():
        raise ValueError(f"The Elo experiment takes no season after {VALIDATION_LAST_SEASON}")
    candidates = elo_candidates() if candidates is None else list(candidates)
    names = [elo_name(params) for params in candidates]
    events = _with_ratings(feature_event_frames(inputs), inputs.cars, candidates)

    factories = {REFERENCE: ChampionshipBaseline}
    factories.update({name: partial(EloPredictor, name) for name in names})
    step_a = run_backtest(events, factories, {}, FIRST_SEASON, workers)
    chosen = select_elo(step_a, candidates)

    elo_factory = partial(
        RidgeFeaturePredictor,
        [*MODEL.feature_columns(), *ELO_COLUMNS],
        alpha=MODEL.params["alpha"],
        label=MODEL.label,
        half_life=MODEL.half_life,
    )
    step_b = run_backtest(
        _with_elo_features(events, elo_name(chosen)),
        {MODEL.name: MODEL.factory(), ELO_MODEL: elo_factory},
        {},
        FIRST_SEASON,
        workers,
    )
    results = pd.concat([step_a, step_b], ignore_index=True)

    table = [{**row, "step": "reference"} for row in _rows(results, [REFERENCE], None)]
    for params, row in zip(candidates, _rows(results, names, REFERENCE), strict=True):
        table.append(
            {
                **row,
                "step": "A",
                "k": params.k,
                "reversion": params.reversion,
                "surface": params.surface,
                "decision": "chosen" if params == chosen else "",
            }
        )
    columns = len(MODEL.feature_columns())
    without = _rows(results, [MODEL.name], REFERENCE)[0]
    with_elo = _rows(results, [ELO_MODEL], MODEL.name)[0]
    decision = recommend(
        with_elo["delta_score"],
        with_elo["delta_score_se"],
        with_elo["winners"],
        without["winners"],
    )
    table.append({**without, "step": "B", "features": columns})
    table.append(
        {**with_elo, "step": "B", "features": columns + len(ELO_COLUMNS), "decision": decision}
    )
    out = pd.DataFrame(table, columns=list(COLUMNS))
    out = out.astype({"features": "Int64", "better": "Int64", "worse": "Int64"})
    return out.round(DECIMALS)


def run_elo_experiment(tables_dir: Path, output_dir: Path, workers: int = 4) -> pd.DataFrame:
    """`compare_elo` on the stored validation seasons; later seasons are not loaded."""
    inputs = load_feature_inputs(tables_dir, last_season=VALIDATION_LAST_SEASON)
    table = compare_elo(inputs, workers=workers)
    path = output_dir / "backtests" / RESULT_FILE
    write_csv(table, path)
    log.info("Wrote %s", path)
    return table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(run_elo_experiment(TABLES_DIR, OUTPUT_DIR).to_string(index=False))


if __name__ == "__main__":
    main()
