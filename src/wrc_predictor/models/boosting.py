"""Gradient boosting (XGBoost) mode A predictors on the label of ``models/common.py``.

Two families, both a ``FeaturePredictor`` (so the ``Predictor`` contract, the lazy fit per start
date and the championship fallback are those of ``common.py``):

- ``XGBRegressorPredictor``: ``reg:squarederror`` on the label (``result_pct`` for ``classified``);
  a lower predicted label is a better rank.
- ``XGBRankerPredictor``: ``rank:pairwise`` with one group per training event and the relevance
  ``size - rank``; a higher score is a better rank.

Missing feature values (NaN) are not imputed: XGBoost learns per split which side they go to.

Reproducibility: the defaults have no ``subsample`` (row sampling in XGBoost depends on the number
of threads, so the same code would give different predictions per machine) and use one thread.
Column sampling (``colsample_bytree``) has no such problem. Parameters that would break this, or
that are fixed per family, are rejected with the reason instead of being ignored.
"""

from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from wrc_predictor.models.common import FeaturePredictor, ranker_relevance

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 0,
    "n_jobs": 1,
}

# Not configurable, with the reason for the error message.
FORBIDDEN_XGB_PARAMS = {
    "objective": "the objective is fixed per model family",
    "subsample": "row sampling depends on the number of threads and is not reproducible",
    "sampling_method": "row sampling depends on the number of threads and is not reproducible",
}


@cache
def xgb_parameter_names() -> frozenset[str]:
    """All parameters XGBoost knows (the regressor and the ranker share the same set)."""
    return frozenset(xgb.XGBRegressor().get_params()) | frozenset(xgb.XGBRanker().get_params())


def check_xgb_params(params: dict[str, Any]) -> None:
    """Reject forbidden and unknown parameters (e.g. typos) and non-scalar values."""
    for name, value in params.items():
        if name in FORBIDDEN_XGB_PARAMS:
            raise ValueError(f"Parameter {name} is not allowed: {FORBIDDEN_XGB_PARAMS[name]}")
        if name not in xgb_parameter_names():
            raise ValueError(f"Unknown XGBoost parameter: {name}")
        if not isinstance(value, bool | int | float | str):
            raise ValueError(f"Parameter {name} must be a single number or word")


def _positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1, got {value!r}")
    return value


class _XGBPredictor(FeaturePredictor):
    """Common base: parameters, the model of the last fit and the scoring."""

    objective: str
    estimator: type[xgb.XGBModel]

    def __init__(
        self,
        feature_columns: Sequence[str],
        *,
        max_depth: int,
        n_estimators: int,
        label: str = "classified",
        half_life: float | None = None,
        **params: Any,
    ) -> None:
        super().__init__(feature_columns, label=label, half_life=half_life)
        check_xgb_params(params)
        self.params: dict[str, Any] = {
            **DEFAULT_XGB_PARAMS,
            **params,
            "max_depth": _positive_int("max_depth", max_depth),
            "n_estimators": _positive_int("n_estimators", n_estimators),
        }
        self._model: xgb.XGBModel | None = None

    def _new_model(self) -> xgb.XGBModel:
        return self.estimator(objective=self.objective, **self.params)

    def _fitted_model(self) -> xgb.Booster:
        return self._model.get_booster()

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X)


class XGBRegressorPredictor(_XGBPredictor):
    """XGBoost regression on the label; a lower prediction is a better rank.

    ``half_life`` weights recent events more (one weight per training row). Equal predictions are
    ranked by ``driver_id``.
    """

    objective = "reg:squarederror"
    estimator = xgb.XGBRegressor

    def _fit_model(
        self, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, train: pd.DataFrame
    ) -> None:
        self._model = self._new_model().fit(X, y, sample_weight=weights)


class XGBRankerPredictor(_XGBPredictor):
    """XGBoost learning to rank (``rank:pairwise``), one group per training event.

    The relevance of a car is ``size - rank`` (the winner gets the highest value), a higher score
    is a better rank. XGBoost wants one weight per group, so the weight of an event is the recency
    weight of its season (all rows of an event share it). Groups must be contiguous and the query
    ids sorted: the rows arrive sorted by (``start_date``, ``event_id``, ``driver_id``) and the
    ids are numbered in that order, because event ids themselves are not chronological.
    """

    objective = "rank:pairwise"
    estimator = xgb.XGBRanker
    higher_is_better = True

    def _fit_model(
        self, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, train: pd.DataFrame
    ) -> None:
        relevance = ranker_relevance(train, self.label).to_numpy()
        groups, _ = pd.factorize(train["event_id"])
        group_weights = pd.Series(weights).groupby(groups).first().to_numpy()
        self._model = self._new_model().fit(X, relevance, qid=groups, sample_weight=group_weights)
