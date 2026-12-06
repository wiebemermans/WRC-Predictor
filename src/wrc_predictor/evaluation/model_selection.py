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
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from wrc_predictor.models.linear import RidgeFeaturePredictor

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
) -> pd.DataFrame:
    """One `run_backtest` pass (mode A only) of the Ridge experiments, optionally the baselines."""
    factories: dict[str, PredictorFactory] = dict(MODE_A_BASELINES) if baselines else {}
    factories.update({e.name: _ridge(config, e) for e in experiments})
    return run_backtest(events, factories, {}, first_season)


def _check_frames(events: Sequence[EventFrames], config: FeatureConfig) -> None:
    if BASE_GROUP not in config.enabled_groups:
        raise ValueError(f"The base group {BASE_GROUP!r} must be enabled in the feature config")
    needed = set(feature_columns(config))
    for event in events:
        missing = sorted(needed - set(event.mode_a.columns))
        if missing:
            raise ValueError(f"Event {event.event_id} lacks the feature columns {missing}")


def run_feature_experiments(
    events: Sequence[EventFrames], first_season: int, config: FeatureConfig | None = None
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
    first = _backtest(events, labels, config, first_season, baselines=True)
    label = choose_label(first)

    base = _Experiment(BASE, (BASE_GROUP,), label)
    additions = [
        _Experiment(f"{_ADD_PREFIX}{group}", (BASE_GROUP, group), label)
        for group in groups
        if group != BASE_GROUP
    ]
    second = _backtest(events, [base, *additions], config, first_season)

    selected = kept_groups(second)
    kept = tuple(group for group in groups if group in selected)
    combined = [_Experiment(KEPT, kept, label)]
    combined += [
        _Experiment(f"{KEPT}_h{half_life:g}", kept, label, half_life) for half_life in HALF_LIVES
    ]
    third = _backtest(events, combined, config, first_season)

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
    tables_dir: Path, output_dir: Path, first_season: int, config: FeatureConfig | None = None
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
    experiments, results = run_feature_experiments(events, first_season, config)
    folder = output_dir / "backtests"
    write_csv(experiments, folder / FEATURES_LOG_FILE)
    write_csv(results, folder / FEATURES_EVENTS_FILE)
    log.info("Wrote %s and %s", folder / FEATURES_LOG_FILE, folder / FEATURES_EVENTS_FILE)
    return experiments, results
