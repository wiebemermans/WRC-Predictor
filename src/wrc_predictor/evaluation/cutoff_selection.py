"""The feature experiment log, the tuning and the live rule of mode B.

`wrc backtest --suite mode-b-features` and `wrc tune --mode B`. The question is narrower than in
mode A: for which part of a rally does a model order the cars better than the current order does?
The protocol follows `model_selection.py` and is fixed in code before the data is looked at:

- **Validation events only.** Seasons after `VALIDATION_LAST_SEASON` are not even loaded.
- **The rally is the unit.** The cut-offs of one rally look alike, so every number is first the
  mean over the cut-offs of a rally (in a part of the distance), then the mean over the rallies.
  Gains are paired per rally and their standard errors are over the rallies.
- **Only the first three quarters of the distance count** (`LIVE_QUARTERS`). In the last quarter the
  current order is almost the result and never replaced, so it does not steer any choice either.
- **Experiments.** Ridge at `INSTRUMENT_ALPHA`; every group is added alone to the base group (the
  current order itself) and is kept when its gain over the base is strictly positive.
- **Tuning.** A small grid, then the one-standard-error rules of mode A: the simplest model within
  one standard error of the best, per family and then over the families.
- **Live rule** (decision of the project owner, 25 December 2026). Per quarter, the final model may
  replace the current order when its mean gain is larger than one standard error; in the last
  quarter it never does. The rule is applied by `live_quarters`; switching `wrc predict` is a
  separate step.

The mode A order inside the features comes from one configured mode A model, fitted per rally on
strictly earlier rallies, also for the training rows. That model was chosen on these validation
rallies, so its order is slightly too good here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from wrc_predictor.data.store import stored_event_tables
from wrc_predictor.evaluation.backtest import (
    DECIMALS,
    DISTANCE_GROUPS,
    SCORE_COLUMNS,
    VALIDATION_LAST_SEASON,
    EventFrames,
    _groups,
    run_backtest,
    write_csv,
)
from wrc_predictor.evaluation.compare import paired_event_differences
from wrc_predictor.evaluation.frames import LABEL_COLUMNS, MODE_A_COLUMNS, cutoff_frame
from wrc_predictor.evaluation.model_selection import (
    BASE,
    BASELINE_FAMILY,
    FAMILY_DELTA,
    FAMILY_DELTA_SE,
    HALF_LIVES,
    INSTRUMENT_ALPHA,
    KEPT,
    RIDGE_ALPHAS,
    WINNER_DELTA,
    WINNER_DELTA_SE,
    XGB_MAX_DEPTHS,
    XGB_N_ESTIMATORS,
    _with_one_se_columns,
    _with_winner_columns,
    select_final_model,
    select_tuned_models,
)
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.features.build import with_features
from wrc_predictor.features.cutoff import (
    CUTOFF_BASE_GROUP,
    CUTOFF_FEATURE_GROUPS,
    CutoffFeatures,
    cutoff_feature_columns,
)
from wrc_predictor.features.inputs import FEATURE_OPTIONAL_TABLES, FEATURE_TABLES, event_cars
from wrc_predictor.models.baselines import MODE_B_BASELINES, Predictor
from wrc_predictor.models.specs import (
    CUTOFF_FEATURE_SETS,
    TUNING_HALF_LIVES,
    CutoffModelSpec,
    ModelSpec,
)

log = logging.getLogger(__name__)

FEATURES_LOG_FILE = "mode_b_features.csv"
TUNING_FILE = "mode_b_tuning.csv"
QUARTERS_FILE = "mode_b_quarters.csv"

REFERENCE = "current_order"
QUARTERS = tuple(name for name, _ in DISTANCE_GROUPS)
LIVE_QUARTERS = QUARTERS[:-1]  # after 75% of the distance the current order always stays
ALL_PARTS = "0-75%"  # the mean over the cut-offs of all `LIVE_QUARTERS`

_VS_REFERENCE = (
    "delta_score_vs_current_order",
    "delta_score_vs_current_order_se",
    "delta_mae_vs_current_order",
    "delta_mae_vs_current_order_se",
    "better",
    "worse",
)
_PAIRED = ("delta_score", "delta_score_se", "delta_mae", "delta_mae_se", "better", "worse")

FEATURE_LOG_COLUMNS = (
    "experiment",
    "groups",
    "features",
    "part",
    "events",
    *SCORE_COLUMNS,
    "delta_score_vs_base",
    "delta_score_vs_base_se",
    *_VS_REFERENCE,
    "decision",
)
TUNING_COLUMNS = (
    "model",
    "family",
    "feature_set",
    "params",
    "half_life",
    "features",
    "events",
    *SCORE_COLUMNS,
    *_VS_REFERENCE[:4],
    FAMILY_DELTA,
    FAMILY_DELTA_SE,
    WINNER_DELTA,
    WINNER_DELTA_SE,
    *_VS_REFERENCE[4:],
    "selected",
    "final",
)
QUARTER_COLUMNS = (
    "model",
    "part",
    "events",
    "position_score",
    "current_order_score",
    *_VS_REFERENCE,
    "live",
)

PredictorFactory = Callable[[], Predictor]


def cutoff_event_frames(
    tables_dir: Path, mode_a: ModelSpec, *, last_season: int = VALIDATION_LAST_SEASON
) -> list[EventFrames]:
    """The stored events up to `last_season` with the mode B features on every cut-off frame.

    `mode_a` is the model whose order before the first stage is a feature. It is fitted per event on
    the events that started earlier, so no event sees its own labels through it; without earlier
    events it falls back to the championship order.
    """
    stored = stored_event_tables(tables_dir, FEATURE_TABLES, FEATURE_OPTIONAL_TABLES)
    stored = [(row, tables) for row, tables in stored if int(row["season"]) <= last_season]
    if not stored:
        return []
    replays = [Replay(tables) for _, tables in stored]
    cars = [
        event_cars(row, tables, replay)
        for (row, tables), replay in zip(stored, replays, strict=True)
    ]
    table = with_features(pd.concat(cars, ignore_index=True))
    predictor = mode_a.predictor().fit(table)
    by_event = dict(tuple(table.groupby("event_id", sort=False)))

    events = []
    for (row, tables), replay in zip(stored, replays, strict=True):
        event = by_event[int(row["event_id"])].reset_index(drop=True)
        rank = predictor.predict(event.drop(columns=list(LABEL_COLUMNS)))
        features = CutoffFeatures(tables, replay, rank.set_axis(event["entry_id"]))
        frame = event[list(MODE_A_COLUMNS)]
        events.append(
            EventFrames(
                season=int(row["season"]),
                round=int(row["round"]),
                event_id=int(row["event_id"]),
                name=str(row["name"]),
                start_date=pd.Timestamp(row["start_date"]),
                mode_a=frame,
                cutoffs=tuple(
                    features.add_to(cutoff_frame(frame, replay, k)) for k in replay.cutoffs
                ),
            )
        )
    return events


def event_scores(results: pd.DataFrame, parts: Sequence[str] = LIVE_QUARTERS) -> pd.DataFrame:
    """One row per model and rally: the mean scores over its cut-offs in these distance groups.

    `results` are mode B backtest rows. The cut-off after the last stage is its own group and is
    never one of the quarters. A rally without a cut-off in the groups has no row.
    """
    selected = results[_groups(results).isin(parts)]
    return selected.groupby(["model", "event_id"], as_index=False)[list(SCORE_COLUMNS)].mean()


def _paired(scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    return paired_event_differences(scores, reference).set_index("model")


# --- the experiment log (`wrc backtest --suite mode-b-features`) -------------------------------


def _ridge(groups: Sequence[str], half_life: float | None = None) -> PredictorFactory:
    from wrc_predictor.models.cutoff import RidgeCutoffPredictor  # imports scikit-learn

    columns = cutoff_feature_columns(groups)
    return partial(RidgeCutoffPredictor, columns, alpha=INSTRUMENT_ALPHA, half_life=half_life)


def kept_groups(results: pd.DataFrame) -> tuple[str, ...]:
    """The base group plus every group whose `base+{group}` beats the `base` (paired mean > 0)."""
    gain = _paired(event_scores(results), BASE)["delta_score"].round(DECIMALS)
    return tuple(
        group
        for group in CUTOFF_FEATURE_GROUPS
        if group == CUTOFF_BASE_GROUP or gain.get(f"{BASE}+{group}", 0.0) > 0
    )


def run_cutoff_experiments(
    events: Sequence[EventFrames], first_season: int, workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the experiment log: returns the log (`FEATURE_LOG_COLUMNS`) and all result rows.

    Two passes over the same cut-offs: the current order, the base and every group added alone;
    then the kept groups together, with the recency half-lives, and all groups.
    """
    everything = tuple(CUTOFF_FEATURE_GROUPS)
    groups = {BASE: (CUTOFF_BASE_GROUP,)}
    groups |= {
        f"{BASE}+{group}": (CUTOFF_BASE_GROUP, group)
        for group in everything
        if group != CUTOFF_BASE_GROUP
    }
    factories: dict[str, PredictorFactory] = dict(MODE_B_BASELINES)
    factories |= {name: _ridge(chosen) for name, chosen in groups.items()}
    first = run_backtest(events, {}, factories, first_season, workers)

    kept = kept_groups(first)
    combined = {KEPT: _ridge(kept)}
    combined |= {f"{KEPT}_h{value:g}": _ridge(kept, value) for value in HALF_LIVES}
    combined["all"] = _ridge(everything)
    second = run_backtest(events, {}, combined, first_season, workers)

    results = pd.concat([first, second], ignore_index=True)
    decisions = {REFERENCE: "reference", BASE: "base"}
    decisions |= {f"{BASE}+{group}": "kept" if group in kept else "dropped" for group in everything}
    groups |= {name: everything if name == "all" else kept for name in combined}
    rows = []
    for part, quarters in ((ALL_PARTS, LIVE_QUARTERS), *((q, (q,)) for q in LIVE_QUARTERS)):
        scores = event_scores(results, quarters)
        means = scores.groupby("model")[list(SCORE_COLUMNS)].mean()
        count = scores.groupby("model")["event_id"].nunique()
        vs_base, vs_reference = _paired(scores, BASE), _paired(scores, REFERENCE)
        for name in (*MODE_B_BASELINES, *groups):
            chosen = groups.get(name, ())
            rows.append(
                {
                    "experiment": name,
                    "groups": "+".join(chosen),
                    "features": len(cutoff_feature_columns(chosen)),
                    "part": part,
                    "events": int(count[name]),
                    **means.loc[name],
                    **_columns(vs_base, name, ("delta_score_vs_base", "delta_score_vs_base_se")),
                    **_columns(vs_reference, name, _VS_REFERENCE),
                    "decision": decisions.get(name, "combined"),
                }
            )
    return _finish(rows, FEATURE_LOG_COLUMNS), results


def _columns(paired: pd.DataFrame, model: str, names: Sequence[str]) -> dict[str, object]:
    """The paired columns of one model under their output names; missing for the reference."""
    found = model in paired.index
    return {
        name: paired.loc[model, source] if found else np.nan
        for name, source in zip(names, _PAIRED, strict=False)
    }


def _finish(rows: list[dict[str, object]], columns: Sequence[str]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=list(columns))
    return table.astype({"better": "Int64", "worse": "Int64"}).round(DECIMALS)


def run_cutoff_feature_backtest(
    tables_dir: Path, output_dir: Path, first_season: int, mode_a: ModelSpec, workers: int = 1
) -> pd.DataFrame:
    """`wrc backtest --suite mode-b-features`: run the experiment log and write it."""
    events = cutoff_event_frames(tables_dir, mode_a)
    log.info("Loaded %d events (the holdout is not loaded)", len(events))
    experiments, _ = run_cutoff_experiments(events, first_season, workers)
    path = output_dir / "backtests" / FEATURES_LOG_FILE
    write_csv(experiments, path)
    log.info("Wrote %s", path)
    return experiments


# --- the tuning and the live rule (`wrc tune --mode B`) -----------------------------------------


def cutoff_tuning_candidates() -> list[CutoffModelSpec]:
    """The specs of the tuning: per family its grid x feature set x half-life, in a fixed order."""
    grids = {
        "ridge": [{"alpha": alpha} for alpha in RIDGE_ALPHAS],
        "xgb_regressor": [
            {"max_depth": depth, "n_estimators": trees}
            for depth, trees in product(XGB_MAX_DEPTHS, XGB_N_ESTIMATORS)
        ],
    }
    return [
        CutoffModelSpec(family, feature_set=feature_set, params=params, half_life=half_life)
        for family, grid in grids.items()
        for params, feature_set, half_life in product(grid, CUTOFF_FEATURE_SETS, TUNING_HALF_LIVES)
    ]


def live_quarters(results: pd.DataFrame, model: str) -> pd.DataFrame:
    """The live rule: per quarter of the distance, may `model` replace the current order?

    `live` is true when the mean gain in position score, paired per rally, is larger than one
    standard error (both rounded as in the file). It is never true in the last quarter, which is
    only shown, nor without a standard error (fewer than two rallies).
    """
    rows = []
    for quarter in QUARTERS:
        scores = event_scores(results, (quarter,))
        if scores.empty:
            continue
        means = scores.groupby("model")["position_score"].mean()
        paired = _columns(_paired(scores, REFERENCE), model, _VS_REFERENCE)
        gain, error = paired[_VS_REFERENCE[0]], paired[_VS_REFERENCE[1]]
        rows.append(
            {
                "model": model,
                "part": quarter,
                "events": scores["event_id"].nunique(),
                "position_score": means[model],
                "current_order_score": means[REFERENCE],
                **paired,
                "live": quarter in LIVE_QUARTERS
                and bool(round(gain, DECIMALS) > round(error, DECIMALS)),
            }
        )
    return _finish(rows, QUARTER_COLUMNS)


def _tuning_table(scores: pd.DataFrame, specs: Mapping[str, CutoffModelSpec]) -> pd.DataFrame:
    """One row per model: its description, its mean scores and the gains on the current order."""
    grouped = scores.groupby("model")
    means, events = grouped[list(SCORE_COLUMNS)].mean(), grouped["event_id"].nunique()
    paired = _paired(scores, REFERENCE)
    rows = []
    for name in (*MODE_B_BASELINES, *specs):
        spec = specs.get(name)
        rows.append(
            {
                "model": name,
                "family": BASELINE_FAMILY if spec is None else spec.family,
                "feature_set": "" if spec is None else spec.feature_set,
                "params": "" if spec is None else json.dumps(dict(spec.params), sort_keys=True),
                "half_life": np.nan if spec is None or spec.half_life is None else spec.half_life,
                "features": 0 if spec is None else len(spec.feature_columns()),
                "events": int(events[name]),
                **means.loc[name],
                **_columns(paired, name, _VS_REFERENCE),
            }
        )
    return _finish(rows, [c for c in TUNING_COLUMNS if c in rows[0]])


def run_cutoff_tuning(
    tables_dir: Path,
    output_dir: Path,
    first_season: int,
    mode_a: ModelSpec,
    candidates: Sequence[CutoffModelSpec] | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`wrc tune --mode B`: tune on the validation events and apply the live rule to the winner.

    Returns the tuning table (`TUNING_COLUMNS`, scored on `LIVE_QUARTERS`) and the quarters of the
    final model (`QUARTER_COLUMNS`), and writes both to `output_dir/backtests`. The selection rules
    are those of mode A (`select_tuned_models`, `select_final_model`).
    """
    specs = {s.name: s for s in (cutoff_tuning_candidates() if candidates is None else candidates)}
    if not specs:
        raise ValueError("Give at least one model to tune")
    events = cutoff_event_frames(tables_dir, mode_a)
    log.info("Tuning %d mode B models on %d events", len(specs), len(events))
    factories: dict[str, PredictorFactory] = dict(MODE_B_BASELINES)
    factories |= {name: spec.factory() for name, spec in specs.items()}
    results = run_backtest(events, {}, factories, first_season, workers)

    scores = event_scores(results)
    table = _with_one_se_columns(_tuning_table(scores, specs), scores)
    tuned = select_tuned_models(table)
    table = _with_winner_columns(table, scores, tuned)
    final = tuned[select_final_model(table, tuned)]
    table["selected"] = table["model"].isin(tuned.values())
    table["final"] = table["model"] == final
    table = table[list(TUNING_COLUMNS)]
    quarters = live_quarters(results, final)
    folder = output_dir / "backtests"
    write_csv(table, folder / TUNING_FILE)
    write_csv(quarters, folder / QUARTERS_FILE)
    log.info("Wrote %s and %s", folder / TUNING_FILE, folder / QUARTERS_FILE)
    return table, quarters
