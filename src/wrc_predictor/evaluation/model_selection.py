"""The feature experiment log of mode A (`wrc backtest --suite features`).

The log answers one question per feature group: does adding it to the championship base improve
the walk-forward position score? The protocol is fixed in code before the data is looked at:

- **Validation events only.** Only seasons up to `VALIDATION_LAST_SEASON` are scored, so the
  holdout (2024 onwards) stays unseen by every choice made here. The features of an event read
  only earlier events, so computing them on all stored events and dropping the holdout afterwards
  gives the same frames as computing them on the validation events alone (a test pins that).
- **A fixed measuring instrument.** Every experiment is scored with `RidgeFeaturePredictor` at
  `INSTRUMENT_ALPHA`: a linear model is quick and hard to overfit, so the differences between
  experiments come from the features and not from tuning.
- **One group at a time.** Each group is added alone to the base group (`BASE_GROUP`), so its gain
  is not mixed with another group's. The selection metric is the mean position score; the gain is
  the paired mean difference per event to the base (`evaluation/compare.py`), because the events
  differ much more from each other than the experiments do.
- **Fixed rules.** The label is the one with the higher mean score of Ridge on all groups (a tie
  goes to `classified`); a group is kept when its paired gain over the base is strictly positive.
  The kept groups together form `kept`, which is also tried with a recency half-life of 2 and 4
  seasons. The scores of the log are not tuned further; they select the inputs of phase 7's model.

The baselines are scored on the same events and are in the log as the reference.

The model tuning (`wrc tune`) and the model comparison (`wrc backtest --suite models`) follow the
same protocol and live here too:

- **Tuning** scores a fixed grid of model specs (`tuning_candidates`) on the validation events
  only, together with the baselines. The selection rules are fixed in code before the run:
  `select_tuned_models` picks a spec per family and `select_final_model` the final family. The
  metric is the mean validation position score, and the rule is the one-standard-error rule:
  picking the maximum out of 132 configurations on 58 noisy events partly picks noise, so among
  the configurations that are statistically indistinguishable from the best (their paired
  difference to the best is within one standard error) the simplest is chosen.
- **Pre-registration.** The tuning run and the `model:` section it selects in `config.yaml` are
  committed first. Only then the comparison runs on all events, including the holdout, with the
  configured models (`run_model_backtest`). A test checks that the configuration is what the
  rules select from the committed `model_tuning.csv`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.backtest import (
    DECIMALS,
    PERIODS,
    SCORE_COLUMNS,
    SUMMARY_COLUMNS,
    VALIDATION_LAST_SEASON,
    EventFrames,
    run_backtest,
    summarize,
    write_csv,
)
from wrc_predictor.evaluation.compare import paired_differences, paired_event_differences
from wrc_predictor.evaluation.frames import MODE_A_COLUMNS
from wrc_predictor.features.build import (
    BASE_GROUP,
    FEATURE_GROUPS,
    FeatureConfig,
    feature_columns,
    group_columns,
    with_features,
)
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.models.baselines import MODE_A_BASELINES, Predictor
from wrc_predictor.models.common import LABELS
from wrc_predictor.models.interpret import IMPORTANCE_COLUMNS, feature_importance
from wrc_predictor.models.specs import (
    FEATURE_SETS,
    MODEL_FAMILIES,
    TUNING_HALF_LIVES,
    TUNING_LABEL,
    ModelSpec,
)

log = logging.getLogger(__name__)

FEATURES_LOG_FILE = "backtest_features.csv"
FEATURES_EVENTS_FILE = "backtest_features_events.csv"
INSTRUMENT_ALPHA = 1.0
HALF_LIVES = (2.0, 4.0)  # seasons
DEFAULT_LABEL = "classified"  # wins a tie between the labels

FEATURE_LOG_COLUMNS = (
    "experiment",
    "label",
    "groups",
    "features",
    "events",
    "mae",
    "spearman",
    "winner_hit",
    "podium_overlap",
    "position_score",
    "delta_score_vs_base",
    "delta_score_vs_base_se",
    "delta_mae_vs_base",
    "delta_mae_vs_base_se",
    "better_vs_base",
    "worse_vs_base",
    "delta_score_vs_championship",
    "delta_score_vs_championship_se",
    "decision",
)

BASE = "base"
KEPT = "kept"
_LABEL_PREFIX = "label_"
_ADD_PREFIX = "base+"
_REFERENCE = "championship"
_RESULT_SORT = ["mode", "model", "season", "round", "stage_index"]

TUNING_FILE = "model_tuning.csv"
MODELS_RESULT_FILE = "backtest_models.csv"
MODELS_SUMMARY_FILE = "backtest_models_summary.csv"
INTERPRETATION_FILE = "model_interpretation.csv"

# The grid of the tuning: Ridge alpha, and the depth and number of trees of both boosting families,
# each crossed with the feature sets and the recency half-lives of `specs.py`.
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
XGB_MAX_DEPTHS = (1, 2, 3)
XGB_N_ESTIMATORS = (50, 100, 300)

BASELINE_FAMILY = "baseline"
TUNING_COLUMNS = (
    "model",
    "family",
    "feature_set",
    "label",
    "params",
    "half_life",
    "features",
    "events",
    *SCORE_COLUMNS,
    "delta_score_vs_championship",
    "delta_score_vs_championship_se",
    "delta_mae_vs_championship",
    "delta_mae_vs_championship_se",
    "delta_score_vs_family_best",
    "delta_score_vs_family_best_se",
    "delta_score_vs_best_winner",
    "delta_score_vs_best_winner_se",
    "better",
    "worse",
    "selected",
    "final",
)
# The paired columns of the one-SE rule: the position score of a model minus that of the best of its
# family (rule 1, every candidate row) and of a family winner minus that of the best winner (rule 2,
# the winner rows only). A candidate is within one SE when `-delta <= se`.
FAMILY_DELTA = "delta_score_vs_family_best"
FAMILY_DELTA_SE = "delta_score_vs_family_best_se"
WINNER_DELTA = "delta_score_vs_best_winner"
WINNER_DELTA_SE = "delta_score_vs_best_winner_se"
_PAIRED_COLUMNS = {
    "delta_score": "delta_score_vs_championship",
    "delta_score_se": "delta_score_vs_championship_se",
    "delta_mae": "delta_mae_vs_championship",
    "delta_mae_se": "delta_mae_vs_championship_se",
    "better": "better",
    "worse": "worse",
}
SUMMARY_PAIRED_COLUMNS = tuple(_PAIRED_COLUMNS.values())

PredictorFactory = Callable[[], Predictor]


@dataclass(frozen=True)
class _Experiment:
    """One Ridge experiment: the feature groups, the label and the recency half-life."""

    name: str
    groups: tuple[str, ...]
    label: str
    half_life: float | None = None


def feature_event_frames(
    inputs: FeatureInputs, config: FeatureConfig | None = None, *, last_season: int | None = None
) -> list[EventFrames]:
    """The mode A frames of the stored events with the feature columns added, in event order.

    The features are built on all events of `inputs`; with `last_season` the events after it are
    dropped afterwards (a feature of an event never reads a later event, so this equals building
    them on the kept events only). `cutoffs` are empty: the features are mode A only.
    """
    if inputs.cars.empty:
        return []
    config = config or FeatureConfig()
    columns = [*MODE_A_COLUMNS, *feature_columns(config)]
    table = with_features(inputs.cars, config)[columns]
    by_event = dict(tuple(table.groupby("event_id", sort=False)))
    frames = []
    for row in inputs.events.itertuples(index=False):
        if last_season is not None and row.season > last_season:
            continue
        event_id = int(row.event_id)
        if event_id not in by_event:
            raise ValueError(f"Event {event_id} ({row.name}) has no cars in the cars table")
        frames.append(
            EventFrames(
                season=int(row.season),
                round=int(row.round),
                event_id=event_id,
                name=str(row.name),
                start_date=pd.Timestamp(row.start_date),
                mode_a=by_event[event_id].reset_index(drop=True),
                cutoffs=(),
            )
        )
    return frames


def _mean_scores(results: pd.DataFrame, models: Sequence[str]) -> dict[str, float]:
    """The mean position score per model, rounded as in the log; missing scores are skipped."""
    means = results[results["model"].isin(models)].groupby("model")["position_score"].mean()
    return {model: round(float(means[model]), DECIMALS) for model in models}


def choose_label(results: pd.DataFrame) -> str:
    """The label with the higher mean position score; a tie (after rounding) goes to classified.

    `results` holds the backtest rows of the experiments `label_classified` and `label_all_cars`.
    """
    scores = _mean_scores(results, [f"{_LABEL_PREFIX}{label}" for label in LABELS])
    best = max(LABELS, key=lambda label: scores[f"{_LABEL_PREFIX}{label}"])
    if scores[f"{_LABEL_PREFIX}{best}"] == scores[f"{_LABEL_PREFIX}{DEFAULT_LABEL}"]:
        return DEFAULT_LABEL
    return best


def kept_groups(results: pd.DataFrame) -> tuple[str, ...]:
    """The base group plus every group whose `base+{group}` beats the `base` (paired mean > 0).

    `results` holds the backtest rows of `base` and the `base+{group}` experiments. The gain is
    compared after rounding to `DECIMALS`, as it is shown in the log, and must be strictly
    positive. The groups come in the order of `FEATURE_GROUPS`; a group that is not in `results`
    is not kept.
    """
    paired = paired_differences(results, BASE).set_index("model")
    kept = [BASE_GROUP]
    for group in FEATURE_GROUPS:
        name = f"{_ADD_PREFIX}{group}"
        if group != BASE_GROUP and name in paired.index:
            if round(paired.loc[name, "delta_score"], DECIMALS) > 0:
                kept.append(group)
    return tuple(kept)


def _ridge(config: FeatureConfig, experiment: _Experiment) -> PredictorFactory:
    from wrc_predictor.models.linear import RidgeFeaturePredictor  # scikit-learn: imported lazily

    columns = [column for group in experiment.groups for column in group_columns(group, config)]

    def factory() -> Predictor:
        return RidgeFeaturePredictor(
            columns,
            alpha=INSTRUMENT_ALPHA,
            label=experiment.label,
            half_life=experiment.half_life,
        )

    return factory


def _backtest(
    events: Sequence[EventFrames],
    experiments: Sequence[_Experiment],
    config: FeatureConfig,
    first_season: int,
    baselines: bool = False,
    workers: int = 1,
) -> pd.DataFrame:
    """One `run_backtest` pass (mode A only) of the Ridge experiments, optionally the baselines."""
    factories: dict[str, PredictorFactory] = dict(MODE_A_BASELINES) if baselines else {}
    factories.update({e.name: _ridge(config, e) for e in experiments})
    return run_backtest(events, factories, {}, first_season, workers)


def _check_frames(events: Sequence[EventFrames], config: FeatureConfig) -> None:
    if BASE_GROUP not in config.enabled_groups:
        raise ValueError(f"The base group {BASE_GROUP!r} must be enabled in the feature config")
    needed = set(feature_columns(config))
    for event in events:
        missing = sorted(needed - set(event.mode_a.columns))
        if missing:
            raise ValueError(f"Event {event.event_id} lacks the feature columns {missing}")


def run_feature_experiments(
    events: Sequence[EventFrames],
    first_season: int,
    config: FeatureConfig | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the experiment log: returns the log (`FEATURE_LOG_COLUMNS`) and all result rows.

    Three passes over the same events (see the module docstring): the baselines and the choice of
    the label, the base and every group added alone, and the kept groups with the recency
    half-lives. `events` must carry the feature columns of `config`, as `feature_event_frames`
    builds them.
    """
    config = config or FeatureConfig()
    _check_frames(events, config)
    groups = config.enabled_groups
    all_groups = tuple(groups)

    labels = [_Experiment(f"{_LABEL_PREFIX}{label}", all_groups, label) for label in LABELS]
    first = _backtest(events, labels, config, first_season, baselines=True, workers=workers)
    label = choose_label(first)

    base = _Experiment(BASE, (BASE_GROUP,), label)
    additions = [
        _Experiment(f"{_ADD_PREFIX}{group}", (BASE_GROUP, group), label)
        for group in groups
        if group != BASE_GROUP
    ]
    second = _backtest(events, [base, *additions], config, first_season, workers=workers)

    selected = kept_groups(second)
    kept = tuple(group for group in groups if group in selected)
    combined = [_Experiment(KEPT, kept, label)]
    combined += [
        _Experiment(f"{KEPT}_h{half_life:g}", kept, label, half_life) for half_life in HALF_LIVES
    ]
    third = _backtest(events, combined, config, first_season, workers=workers)

    results = pd.concat([first, second, third], ignore_index=True)
    results = results.sort_values(_RESULT_SORT, kind="stable").reset_index(drop=True)
    experiments = [*labels, base, *additions, *combined]
    return _log(results, experiments, kept, config), results


def _log(
    results: pd.DataFrame,
    experiments: Sequence[_Experiment],
    kept: tuple[str, ...],
    config: FeatureConfig,
) -> pd.DataFrame:
    """One row per experiment: its means, the paired gains and the decision."""
    grouped = results.groupby("model")
    means = grouped[list(SCORE_COLUMNS)].mean()
    events = grouped["event_id"].nunique()
    vs_base = paired_differences(results, BASE).set_index("model")
    vs_reference = paired_differences(results, _REFERENCE).set_index("model")

    rows = []
    for name in sorted(MODE_A_BASELINES):
        rows.append(_row(name, "", (), 0, "reference", means, events, vs_base, vs_reference))
    for experiment in experiments:
        count = sum(len(group_columns(group, config)) for group in experiment.groups)
        decision = _decision(experiment, kept)
        label, groups = experiment.label, experiment.groups
        rows.append(
            _row(
                experiment.name,
                label,
                groups,
                count,
                decision,
                means,
                events,
                vs_base,
                vs_reference,
            )
        )
    log_frame = pd.DataFrame(rows, columns=list(FEATURE_LOG_COLUMNS))
    for column in ("better_vs_base", "worse_vs_base"):
        log_frame[column] = log_frame[column].astype("Int64")
    return log_frame.round(DECIMALS)


def _decision(experiment: _Experiment, kept: tuple[str, ...]) -> str:
    name = experiment.name
    if name.startswith(_LABEL_PREFIX):
        return "label"
    if name == BASE:
        return "base"
    if name.startswith(_ADD_PREFIX):
        return "kept" if experiment.groups[-1] in kept else "dropped"
    return "combined"


def _row(
    name: str,
    label: str,
    groups: tuple[str, ...],
    count: int,
    decision: str,
    means: pd.DataFrame,
    events: pd.Series,
    vs_base: pd.DataFrame,
    vs_reference: pd.DataFrame,
) -> dict[str, object]:
    base = vs_base.loc[name] if name in vs_base.index else None
    reference = vs_reference.loc[name] if name in vs_reference.index else None
    return {
        "experiment": name,
        "label": label,
        "groups": "+".join(groups),
        "features": count,
        "events": int(events[name]),
        **{column: means.loc[name, column] for column in SCORE_COLUMNS},
        "delta_score_vs_base": None if base is None else base["delta_score"],
        "delta_score_vs_base_se": None if base is None else base["delta_score_se"],
        "delta_mae_vs_base": None if base is None else base["delta_mae"],
        "delta_mae_vs_base_se": None if base is None else base["delta_mae_se"],
        "better_vs_base": None if base is None else int(base["better"]),
        "worse_vs_base": None if base is None else int(base["worse"]),
        "delta_score_vs_championship": None if reference is None else reference["delta_score"],
        "delta_score_vs_championship_se": (
            None if reference is None else reference["delta_score_se"]
        ),
        "decision": decision,
    }


def run_feature_backtest(
    tables_dir: Path,
    output_dir: Path,
    first_season: int,
    config: FeatureConfig | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`wrc backtest --suite features`: run the experiment log on the validation seasons.

    Returns the log and all result rows and writes them to `backtest_features.csv` and
    `backtest_features_events.csv` in `output_dir/backtests`.
    """
    inputs = load_feature_inputs(tables_dir)
    events = feature_event_frames(inputs, config, last_season=VALIDATION_LAST_SEASON)
    log.info(
        "Loaded %d events up to season %d (the holdout is not scored)",
        len(events),
        VALIDATION_LAST_SEASON,
    )
    experiments, results = run_feature_experiments(events, first_season, config, workers)
    folder = output_dir / "backtests"
    write_csv(experiments, folder / FEATURES_LOG_FILE)
    write_csv(results, folder / FEATURES_EVENTS_FILE)
    log.info("Wrote %s and %s", folder / FEATURES_LOG_FILE, folder / FEATURES_EVENTS_FILE)
    return experiments, results


# --- model tuning (`wrc tune`) ----------------------------------------------------------------


def tuning_candidates() -> list[ModelSpec]:
    """The 132 specs of the tuning, in a fixed order and without duplicates.

    Ridge: alpha x feature set x half-life; both boosting families: depth x trees x feature set x
    half-life. The label is `TUNING_LABEL` throughout.
    """
    grids = {
        "ridge": [{"alpha": alpha} for alpha in RIDGE_ALPHAS],
        "xgb_regressor": [
            {"max_depth": depth, "n_estimators": trees}
            for depth, trees in product(XGB_MAX_DEPTHS, XGB_N_ESTIMATORS)
        ],
    }
    grids["xgb_ranker"] = grids["xgb_regressor"]
    specs: dict[str, ModelSpec] = {}
    for family in MODEL_FAMILIES:
        for params, feature_set, half_life in product(
            grids[family], FEATURE_SETS, TUNING_HALF_LIVES
        ):
            spec = ModelSpec(
                family,
                feature_set=feature_set,
                label=TUNING_LABEL,
                params=params,
                half_life=half_life,
            )
            specs.setdefault(spec.name, spec)
    return list(specs.values())


def _check_names(specs: Sequence[ModelSpec]) -> dict[str, ModelSpec]:
    """The specs by name; two specs with one name, or a baseline's name, are an error."""
    named: dict[str, ModelSpec] = {}
    for spec in specs:
        if spec.name in named or spec.name in MODE_A_BASELINES:
            raise ValueError(f"Model name {spec.name!r} is not unique")
        named[spec.name] = spec
    return named


def _half_life(value: object) -> float | None:
    return None if pd.isna(value) else float(value)


def _simplicity(row: pd.Series) -> tuple[float | int | bool | str, ...]:
    """Simplicity of a model within its family: smaller is simpler.

    Fewer feature columns, then a smaller `max_depth`, fewer `n_estimators`, a larger `alpha`
    (stronger regularisation), no half-life before a half-life, and finally the name, so the
    result never depends on the row order.
    """
    params = json.loads(row["params"])
    return (
        int(row["features"]),
        params.get("max_depth", 0),
        params.get("n_estimators", 0),
        -params.get("alpha", 0),
        _half_life(row["half_life"]) is not None,
        row["model"],
    )


def _scored_candidates(tuning: pd.DataFrame) -> pd.DataFrame:
    """The rows of the three families that have a position score (no baselines)."""
    return tuning[tuning["family"].isin(MODEL_FAMILIES) & tuning["position_score"].notna()]


def family_bests(tuning: pd.DataFrame) -> dict[str, str]:
    """The model with the highest mean position score per family, in the order of `MODEL_FAMILIES`.

    The scores are compared after rounding to `DECIMALS`, as they are written to the file; a tie
    at the top goes to the simplest model (`_simplicity`). This is the reference of rule 1.
    """
    best: dict[str, tuple[tuple[float | int | bool | str, ...], str]] = {}
    for _, row in _scored_candidates(tuning).iterrows():
        key = (-round(float(row["position_score"]), DECIMALS), *_simplicity(row))
        family = row["family"]
        if family not in best or key < best[family][0]:
            best[family] = (key, row["model"])
    return {family: best[family][1] for family in MODEL_FAMILIES if family in best}


def _within_one_se(delta: object, se: object) -> bool:
    """Whether a model is no more than one standard error below its reference.

    `delta` is the paired mean difference to the reference (model minus reference), `se` its
    standard error; a missing SE (fewer than two paired events) counts as 0. A missing delta is
    never within. Both are rounded to `DECIMALS` first, as they are written to the file, so the
    answer from the file equals the answer during the run.
    """
    if pd.isna(delta):
        return False
    spread = 0.0 if pd.isna(se) else round(float(se), DECIMALS)
    return -round(float(delta), DECIMALS) <= spread


def select_tuned_models(tuning: pd.DataFrame) -> dict[str, str]:
    """Rule 1, the one-standard-error rule per family: the simplest model within one SE of the best.

    `tuning` has the columns of `model_tuning.csv`; baselines and rows without a score are
    ignored. A model is a candidate when its paired difference to the family best
    (`delta_score_vs_family_best`) is within one standard error (`..._se`); the best itself
    (delta 0) always is. The winner is the simplest candidate (`_simplicity`). The result maps the
    family to the model name, in the order of `MODEL_FAMILIES`.
    """
    rows = _scored_candidates(tuning)
    tuned: dict[str, str] = {}
    for family in MODEL_FAMILIES:
        part = rows[rows["family"] == family]
        if part.empty:
            continue
        candidates = [
            row
            for _, row in part.iterrows()
            if _within_one_se(row[FAMILY_DELTA], row[FAMILY_DELTA_SE])
        ]
        if not candidates:
            raise ValueError(f"The family {family!r} has no candidate within one standard error")
        tuned[family] = min(candidates, key=_simplicity)["model"]
    return tuned


def _best_winner(tuning: pd.DataFrame, tuned: Mapping[str, str]) -> str:
    """The family whose winner has the highest mean position score (rounded); a tie goes to the
    family order ridge, xgb_regressor, xgb_ranker. This is the reference of rule 2."""
    scores = tuning.set_index("model")["position_score"]
    return min(
        tuned,
        key=lambda family: (
            -round(float(scores[tuned[family]]), DECIMALS),
            MODEL_FAMILIES.index(family),
        ),
    )


def select_final_model(tuning: pd.DataFrame, tuned: Mapping[str, str]) -> str:
    """Rule 2, the one-standard-error rule over the family winners (`tuned`: family to model name).

    A winner is a candidate when its paired difference to the best winner
    (`delta_score_vs_best_winner`, on the winner rows) is within one standard error; the best
    winner itself always is. The final family is the simplest candidate in the order of
    `MODEL_FAMILIES` (ridge, xgb_regressor, xgb_ranker).
    """
    if not tuned:
        raise ValueError("Give at least one tuned model")
    rows = tuning.set_index("model")
    missing = sorted(set(tuned.values()).difference(rows.index))
    if missing:
        raise ValueError(f"The tuning lacks the models {missing}")
    for family in sorted(tuned, key=MODEL_FAMILIES.index):
        row = rows.loc[tuned[family]]
        if _within_one_se(row[WINNER_DELTA], row[WINNER_DELTA_SE]):
            return family
    raise ValueError("No family winner is within one standard error of the best winner")


def tuned_spec(tuning: pd.DataFrame, model: str) -> ModelSpec:
    """The `ModelSpec` of a model row of `model_tuning.csv`."""
    row = tuning.set_index("model").loc[model]
    return ModelSpec(
        row["family"],
        feature_set=row["feature_set"],
        label=row["label"],
        params=json.loads(row["params"]),
        half_life=_half_life(row["half_life"]),
    )


def _model_frames(
    tables_dir: Path, config: FeatureConfig | None, *, last_season: int | None = None
) -> list[EventFrames]:
    """Mode A frames with the columns of every feature group, so every feature set can be cut."""
    config = replace(config or FeatureConfig(), groups=tuple(FEATURE_GROUPS))
    return feature_event_frames(load_feature_inputs(tables_dir), config, last_season=last_season)


def _tuning_table(
    results: pd.DataFrame, specs: Mapping[str, ModelSpec], config: FeatureConfig | None
) -> pd.DataFrame:
    """One row per model: its description, its mean scores and the paired columns."""
    grouped = results.groupby("model")
    means = grouped[list(SCORE_COLUMNS)].mean()
    events = grouped["event_id"].nunique()
    paired = paired_differences(results, _REFERENCE).set_index("model")
    rows = []
    for name in [*sorted(MODE_A_BASELINES), *specs]:
        spec = specs.get(name)
        row = {
            "model": name,
            "family": BASELINE_FAMILY if spec is None else spec.family,
            "feature_set": "" if spec is None else spec.feature_set,
            "label": "" if spec is None else spec.label,
            "params": "" if spec is None else json.dumps(dict(spec.params), sort_keys=True),
            "half_life": np.nan if spec is None or spec.half_life is None else spec.half_life,
            "features": 0 if spec is None else len(spec.feature_columns(config)),
            "events": int(events[name]),
            **{column: means.loc[name, column] for column in SCORE_COLUMNS},
        }
        for source, target in _PAIRED_COLUMNS.items():
            row[target] = paired.loc[name, source] if name in paired.index else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("better", "worse"):
        table[column] = table[column].astype("Int64")
    return table


def _paired_to_best(results: pd.DataFrame, best: str, models: Sequence[str]) -> pd.DataFrame:
    """The paired position score difference of `models` to `best` (model minus best) and its SE.

    `results` has one row per model and event. The per-event differences come from
    `paired_event_differences` with `best` as the reference, so the
    standard error is the one of the comparison tables. The best itself has delta 0 and a missing
    SE. The frame is indexed by model.
    """
    part = results[results["model"].isin(models)]
    paired = paired_event_differences(part, best).set_index("model")
    paired = paired[["delta_score", "delta_score_se"]]
    paired = paired.reindex(models)
    paired.loc[best] = [0.0, np.nan]
    return paired


def _with_one_se_columns(table: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Add the paired columns of rule 1 to every candidate row (see `FAMILY_DELTA`)."""
    table = table.copy()
    table[[FAMILY_DELTA, FAMILY_DELTA_SE, WINNER_DELTA, WINNER_DELTA_SE]] = np.nan
    bests = family_bests(table)
    if bests:
        frames = [
            _paired_to_best(results, best, table.loc[table["family"] == family, "model"].tolist())
            for family, best in bests.items()
        ]
        paired = pd.concat(frames)
        table[FAMILY_DELTA] = table["model"].map(paired["delta_score"])
        table[FAMILY_DELTA_SE] = table["model"].map(paired["delta_score_se"])
    return table.round(DECIMALS)


def _with_winner_columns(
    table: pd.DataFrame, results: pd.DataFrame, tuned: Mapping[str, str]
) -> pd.DataFrame:
    """Add the paired columns of rule 2 to the rows of the family winners."""
    table = table.copy()
    if tuned:
        best = tuned[_best_winner(table, tuned)]
        paired = _paired_to_best(results, best, list(tuned.values()))
        table[WINNER_DELTA] = table["model"].map(paired["delta_score"])
        table[WINNER_DELTA_SE] = table["model"].map(paired["delta_score_se"])
    return table.round(DECIMALS)


def run_model_tuning(
    tables_dir: Path,
    output_dir: Path,
    first_season: int,
    candidates: Sequence[ModelSpec] | None = None,
    config: FeatureConfig | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """`wrc tune`: score the candidates and the baselines on the validation events only.

    One `run_backtest` over the same events for the four baselines and every candidate (by
    `spec.name`; `candidates` defaults to `tuning_candidates()`). Returns one row per model
    (`TUNING_COLUMNS`): baselines first, then by family order and name, with the winner of every
    family in `selected` and the final family's winner in `final`. Written to
    `output_dir/backtests/model_tuning.csv`.

    The one-standard-error rules need the scores per event, which only this function has, so it
    writes the paired differences to the family best and to the best winner into the table; the
    selection functions then work from the table alone. They run on the rounded table, so the
    choice from the written file is the same.
    """
    specs = _check_names(tuning_candidates() if candidates is None else candidates)
    events = _model_frames(tables_dir, config, last_season=VALIDATION_LAST_SEASON)
    log.info(
        "Tuning %d models on %d events up to season %d (the holdout is not scored)",
        len(specs),
        len(events),
        VALIDATION_LAST_SEASON,
    )
    factories: dict[str, PredictorFactory] = dict(MODE_A_BASELINES)
    factories.update({name: spec.factory(config) for name, spec in specs.items()})
    results = run_backtest(events, factories, {}, first_season, workers)

    ordered = sorted(specs.values(), key=lambda s: (MODEL_FAMILIES.index(s.family), s.name))
    table = _tuning_table(results, {spec.name: spec for spec in ordered}, config).round(DECIMALS)
    table = _with_one_se_columns(table, results)
    tuned = select_tuned_models(table)
    table = _with_winner_columns(table, results, tuned)
    final = select_final_model(table, tuned) if tuned else None
    table["selected"] = table["model"].isin(tuned.values())
    table["final"] = False if final is None else table["model"] == tuned[final]
    table = table[list(TUNING_COLUMNS)]
    path = output_dir / "backtests" / TUNING_FILE
    write_csv(table, path)
    log.info("Wrote %s", path)
    return table


# --- model comparison (`wrc backtest --suite models`) -----------------------------------------


def _summary_with_paired(results: pd.DataFrame) -> pd.DataFrame:
    """The mode A summary per model and period, with the paired columns against the championship."""
    summary = summarize(results)
    frames = []
    for period in PERIODS:
        part = results if period == "all" else results[results["period"] == period]
        if part.empty:
            continue
        paired = paired_differences(part, _REFERENCE).rename(columns=_PAIRED_COLUMNS)
        frames.append(paired.drop(columns="events").assign(period=period))
    paired_all = pd.concat(frames, ignore_index=True)
    merged = summary.merge(paired_all, on=["model", "period"], how="left")
    for column in ("better", "worse"):
        merged[column] = merged[column].astype("Int64")
    return merged[[*SUMMARY_COLUMNS, *SUMMARY_PAIRED_COLUMNS]].round(DECIMALS)


def _interpretation(
    events: Sequence[EventFrames], specs: Mapping[str, ModelSpec], config: FeatureConfig | None
) -> pd.DataFrame:
    """The importances of every model fitted on all stored events.

    Each model is fitted on all stored events, with the recency weights relative to the season of
    the latest stored event (the start date is pinned to the day after that event). This is close
    to, but not exactly, the fit of the next live prediction: that one weighs relative to the
    season of the event it predicts (after a season finale, the next season), which scales all
    weights (for Ridge a slightly different effective regularisation).
    """
    data = pd.concat([event.mode_a for event in events], ignore_index=True)
    last = max(events, key=lambda event: (event.start_date, event.event_id))
    start_date = last.start_date + pd.Timedelta(days=1)
    tables = []
    for spec in sorted(specs.values(), key=lambda s: (MODEL_FAMILIES.index(s.family), s.name)):
        predictor = spec.predictor(config).fit(data)
        importance = feature_importance(predictor, data, start_date=start_date, season=last.season)
        tables.append(importance.assign(model=spec.name))
    table = pd.concat(tables, ignore_index=True)[["model", *IMPORTANCE_COLUMNS]]
    # XGBoost gives float32; the file shows the float64 value rounded, as every other output.
    return table.astype({column: "float64" for column in IMPORTANCE_COLUMNS[1:]}).round(DECIMALS)


def run_model_backtest(
    tables_dir: Path,
    output_dir: Path,
    first_season: int,
    models: Mapping[str, ModelSpec],
    config: FeatureConfig | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`wrc backtest --suite models`: the baselines and the given models on all scored events.

    Unlike the tuning this scores the holdout too, so run it only after the configuration is
    committed. Returns the result rows (`RESULT_COLUMNS`) and the summary (mode A, validation,
    holdout and all events, plus the paired columns against the championship) and writes them to
    `backtest_models.csv` and `backtest_models_summary.csv`. `model_interpretation.csv` holds the
    feature importances of each model fitted on all stored events, with the recency weights
    relative to the season of the latest stored event (close to, not exactly, the fit of the next
    live prediction).
    """
    if not models:
        raise ValueError("Give at least one model to compare")
    specs = _check_names(list(models.values()))
    events = _model_frames(tables_dir, config)
    log.info("Scoring %d models on %d events", len(specs), len(events))
    factories: dict[str, PredictorFactory] = dict(MODE_A_BASELINES)
    factories.update({name: spec.factory(config) for name, spec in specs.items()})
    results = run_backtest(events, factories, {}, first_season, workers)
    summary = _summary_with_paired(results)
    interpretation = _interpretation(events, specs, config)
    folder = output_dir / "backtests"
    write_csv(results, folder / MODELS_RESULT_FILE)
    write_csv(summary, folder / MODELS_SUMMARY_FILE)
    write_csv(interpretation, folder / INTERPRETATION_FILE)
    log.info("Wrote %s, %s and %s", MODELS_RESULT_FILE, MODELS_SUMMARY_FILE, INTERPRETATION_FILE)
    return results, summary
