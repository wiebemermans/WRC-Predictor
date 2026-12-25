"""Model specifications: which family, features, label, parameters and recency weighting.

A ``ModelSpec`` is the unit the tuning compares, the configuration (`config/config.yaml`,
``model:``) records and the backtest runs. It validates itself, names itself (``.name``, unique per
setting, used as the model name in every result file) and supplies fresh predictors per fold.

The model classes are resolved lazily: ``wrc_predictor.config`` imports this module, and
scikit-learn and XGBoost (each takes a second or more to import) are never imported by validating a
spec, by loading the configuration or by importing ``wrc_predictor.cli``, whatever the
configuration holds. The model modules (``models.linear``, ``models.boosting``) are only imported
when a predictor is built or a backtest runs. The parameters are therefore validated here without
the model classes: the XGBoost parameters against a static list (``XGB_PARAMETER_NAMES``) that a
test compares with the installed XGBoost.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar

from wrc_predictor.features.build import FEATURE_GROUPS, FeatureConfig, feature_columns
from wrc_predictor.features.cutoff import CUTOFF_FEATURE_GROUPS, cutoff_feature_columns
from wrc_predictor.models.common import FeaturePredictor, check_half_life, check_label

MODEL_FAMILIES = ("ridge", "xgb_regressor", "xgb_ranker")

# The parameters a spec of the family must give. The boosting families accept every other valid
# XGBoost parameter on top (see `check_xgb_params` below); Ridge accepts nothing else.
FAMILY_PARAMS: dict[str, frozenset[str]] = {
    "ridge": frozenset({"alpha"}),
    "xgb_regressor": frozenset({"max_depth", "n_estimators"}),
    "xgb_ranker": frozenset({"max_depth", "n_estimators"}),
}

# Feature sets of the tuning: the championship baseline alone, the groups that earned their place
# in the feature experiment log (`wrc backtest --suite features`, docs/features.md) and all groups.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "base": ("championship",),
    "kept": ("championship", "pace_form", "team_form", "shakedown", "retirement_rate"),
    "all": tuple(FEATURE_GROUPS),
}

# The label and the recency half-lives (seasons) the feature experiment log settled on.
TUNING_LABEL = "classified"
TUNING_HALF_LIVES: tuple[float | None, ...] = (None, 2.0)

# The parameters of `xgboost.XGBRegressor` and `xgboost.XGBRanker` (the union of their
# `get_params()`), listed here so that validating a spec does not import XGBoost; a test compares
# the list with the installed version, so an upgrade cannot drift silently.
XGB_PARAMETER_NAMES = frozenset(
    {
        "base_score",
        "booster",
        "callbacks",
        "colsample_bylevel",
        "colsample_bynode",
        "colsample_bytree",
        "device",
        "early_stopping_rounds",
        "enable_categorical",
        "eval_metric",
        "feature_types",
        "feature_weights",
        "gamma",
        "grow_policy",
        "importance_type",
        "interaction_constraints",
        "learning_rate",
        "max_bin",
        "max_cat_threshold",
        "max_cat_to_onehot",
        "max_delta_step",
        "max_depth",
        "max_leaves",
        "min_child_weight",
        "missing",
        "monotone_constraints",
        "multi_strategy",
        "n_estimators",
        "n_jobs",
        "num_parallel_tree",
        "objective",
        "random_state",
        "reg_alpha",
        "reg_lambda",
        "sampling_method",
        "scale_pos_weight",
        "subsample",
        "tree_method",
        "validate_parameters",
        "verbosity",
    }
)

# Not configurable, with the reason for the error message.
FORBIDDEN_XGB_PARAMS = {
    "objective": "the objective is fixed per model family",
    "subsample": "row sampling depends on the number of threads and is not reproducible",
    "sampling_method": "row sampling depends on the number of threads and is not reproducible",
    "early_stopping_rounds": "early stopping needs a validation set and the models have none",
    "booster": "only the default tree booster is supported: gain and TreeSHAP need trees",
    "device": "the models run on the CPU only, which keeps them reproducible",
}

_NAME_ABBREVIATIONS = {"alpha": "a", "max_depth": "d", "n_estimators": "n"}


def _resolve(family: str) -> Callable[..., FeaturePredictor]:
    """The predictor class of a family; imports the model modules only when asked."""
    if family == "ridge":
        from wrc_predictor.models.linear import RidgeFeaturePredictor

        return RidgeFeaturePredictor
    from wrc_predictor.models import boosting

    return {
        "xgb_regressor": boosting.XGBRegressorPredictor,
        "xgb_ranker": boosting.XGBRankerPredictor,
    }[family]


def check_xgb_params(params: Mapping[str, Any]) -> None:
    """Reject forbidden and unknown parameters (e.g. typos) and non-scalar values."""
    for name, value in params.items():
        if name in FORBIDDEN_XGB_PARAMS:
            raise ValueError(f"Parameter {name} is not allowed: {FORBIDDEN_XGB_PARAMS[name]}")
        if name not in XGB_PARAMETER_NAMES:
            raise ValueError(f"Unknown XGBoost parameter: {name}")
        if not isinstance(value, bool | int | float | str):
            raise ValueError(f"Parameter {name} must be a single number or word")


def check_positive_int(name: str, value: object) -> int:
    """`value` as an int of at least 1 (a bool is not accepted)."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")
    return value


def _check_params(family: str, params: Mapping[str, Any]) -> None:
    missing = sorted(FAMILY_PARAMS[family].difference(params))
    if missing:
        raise ValueError(f"Model {family} needs the parameters {missing}")
    if family == "ridge":
        unknown = sorted(set(params).difference(FAMILY_PARAMS[family]))
        if unknown:
            raise ValueError(f"Unknown parameter for ridge: {unknown}; only alpha is allowed")
        alpha = params["alpha"]
        if isinstance(alpha, bool) or not isinstance(alpha, int | float):
            raise ValueError(f"alpha must be a number, got {alpha!r}")
        if not (math.isfinite(alpha) and alpha > 0):
            raise ValueError(f"alpha must be a finite number above 0, got {alpha!r}")
    else:
        check_xgb_params(params)
        for name in sorted(FAMILY_PARAMS[family]):
            check_positive_int(name, params[name])


def _number(value: float) -> str:
    """``10.0`` as ``10``, ``0.1`` as ``0.1``."""
    return str(int(value)) if float(value).is_integer() else str(value)


def _setting(key: str, value: Any) -> str:
    if isinstance(value, bool | str):
        return f"{key}{value}"
    return f"{_NAME_ABBREVIATIONS.get(key, key)}{_number(value)}"


@dataclass(frozen=True)
class ModelSpec:
    """A model family with feature set, label, parameters and recency half-life.

    ``params`` is stored as an immutable mapping sorted by name.
    """

    families: ClassVar[tuple[str, ...]] = MODEL_FAMILIES
    feature_sets: ClassVar[Mapping[str, tuple[str, ...]]] = FEATURE_SETS

    family: str
    feature_set: str = "all"
    label: str = TUNING_LABEL
    params: Mapping[str, Any] = field(default_factory=dict)
    half_life: float | None = None

    def __post_init__(self) -> None:
        if self.family not in self.families:
            raise ValueError(
                f"Unknown model family {self.family!r}, choose from {list(self.families)}"
            )
        if self.feature_set not in self.feature_sets:
            raise ValueError(
                f"Unknown feature set {self.feature_set!r}, choose from {list(self.feature_sets)}"
            )
        check_label(self.label)
        check_half_life(self.half_life)
        params = dict(sorted(self.params.items()))
        _check_params(self.family, params)
        object.__setattr__(self, "params", MappingProxyType(params))

    def __hash__(self) -> int:
        return hash(
            (self.family, self.feature_set, self.label, tuple(self.params.items()), self.half_life)
        )

    @property
    def name(self) -> str:
        """Readable, unique name, e.g. ``xgb_ranker_d2_n100_all_h2`` or ``ridge_a10_kept``."""
        ordered = [key for key in _NAME_ABBREVIATIONS if key in self.params]
        ordered += [key for key in self.params if key not in _NAME_ABBREVIATIONS]
        parts = [self.family, *(_setting(key, self.params[key]) for key in ordered)]
        parts.append(self.feature_set)
        if self.half_life is not None:
            parts.append(f"h{_number(self.half_life)}")
        if self.label != TUNING_LABEL:
            parts.append(self.label)
        return "_".join(parts)

    def feature_columns(self, config: FeatureConfig | None = None) -> list[str]:
        """The columns of the feature set, with the windows and shrinkages of ``config``."""
        config = replace(config or FeatureConfig(), groups=FEATURE_SETS[self.feature_set])
        return feature_columns(config)

    def predictor(self, config: FeatureConfig | None = None) -> FeaturePredictor:
        """A fresh predictor; for a boosting family this imports XGBoost."""
        return _resolve(self.family)(
            self.feature_columns(config),
            label=self.label,
            half_life=self.half_life,
            **self.params,
        )

    def factory(self, config: FeatureConfig | None = None) -> Callable[[], FeaturePredictor]:
        """A zero-argument callable that builds a fresh predictor, as ``run_backtest`` wants."""
        return partial(self.predictor, config)


# Feature sets of the mode B tuning: the core of the idea (the current order and the mode A order)
# and all groups. `core` is also exactly what the experiment log kept (docs/mode_b.md), so there is
# no separate `kept`; a test compares it with the committed log.
CUTOFF_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "core": ("position", "mode_a"),
    "all": tuple(CUTOFF_FEATURE_GROUPS),
}


@dataclass(frozen=True)
class CutoffModelSpec(ModelSpec):
    """A mode B model (`models/cutoff.py`): the same settings, its own families and feature sets.

    The names start with ``b_``, so they never clash with a mode A model. The label is always
    ``classified``: the correction is only known for classified cars.
    """

    families: ClassVar[tuple[str, ...]] = ("ridge", "xgb_regressor")
    feature_sets: ClassVar[Mapping[str, tuple[str, ...]]] = CUTOFF_FEATURE_SETS

    __hash__ = ModelSpec.__hash__

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.label != "classified":
            raise ValueError(f"A mode B model needs the label 'classified', got {self.label!r}")

    @property
    def name(self) -> str:
        return f"b_{super().name}"

    def feature_columns(self, config: FeatureConfig | None = None) -> list[str]:
        """The columns of the feature set; the mode B features have no settings."""
        return cutoff_feature_columns(self.feature_sets[self.feature_set])

    def predictor(self, config: FeatureConfig | None = None) -> FeaturePredictor:
        from wrc_predictor.models import cutoff  # scikit-learn and XGBoost: imported lazily

        family = {
            "ridge": cutoff.RidgeCutoffPredictor,
            "xgb_regressor": cutoff.XGBCutoffPredictor,
        }[self.family]
        return family(self.feature_columns(), half_life=self.half_life, **self.params)
