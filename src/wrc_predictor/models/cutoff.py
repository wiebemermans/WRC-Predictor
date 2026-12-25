"""Mode B models: the current order plus a learned correction.

A mode B model does not predict the result from nothing. It learns how far the result of a car
differs from its place at the cut-off:

- **Target.** `result_pct - current_pct` of every car that was running at the cut-off and is
  classified, with `result_pct` the place among the classified cars from 0 (winner) to 1.
- **Prediction.** `current_pct` plus the predicted correction, lower is better. The stronger the
  regularisation, the smaller the corrections, so in doubt the model repeats the current order.
- **Cars that are out** at the cut-off are not predicted by the model: they stay behind the running
  cars, in the current order, exactly as in `CurrentOrderBaseline`.
- **Weights.** One model for all cut-offs; every rally weighs the same however many stages it has
  (1 / its number of cut-offs), times the recency weight of its season.

Everything else follows the `Predictor` contract as `FeaturePredictor` implements it: only rows of
events that started strictly earlier are used, the model is fitted once per start date, and without
anything to learn from the prediction is the current order.
"""

from typing import Self

import numpy as np
import pandas as pd

from wrc_predictor.models.baselines import (
    _IDENTITY_COLUMNS,
    CurrentOrderBaseline,
    _rank,
    _require_columns,
    _validate_event,
)
from wrc_predictor.models.boosting import XGBRegressorPredictor
from wrc_predictor.models.common import recency_weights
from wrc_predictor.models.linear import RidgeFeaturePredictor

_STATE_COLUMNS = ("running", "current_position", "current_pct")
_TRAIN_COLUMNS = (
    *_IDENTITY_COLUMNS,
    "stage_index",
    *_STATE_COLUMNS,
    "classified",
    "classified_rank",
)
_SORT_COLUMNS = ["start_date", "event_id", "stage_index", "driver_id"]


class _CorrectionModel:
    """Turns a `FeaturePredictor` family into a mode B model (see the module docstring)."""

    def fit(self, train: pd.DataFrame) -> Self:
        self._train = None
        self._fitted_for = None
        if not train.empty:
            columns = list(dict.fromkeys((*_TRAIN_COLUMNS, *self.feature_columns)))
            _require_columns(train, tuple(columns), "train")
            self._train = train[columns].reset_index(drop=True)
        return self

    def _train_before(self, start_date: pd.Timestamp, season: int) -> bool:
        if self._train is None:
            return False
        earlier = self._train.loc[self._train["start_date"] < start_date]
        rank = earlier["classified_rank"].astype("Float64").astype("float64")
        by_event = earlier["event_id"]
        size = rank.groupby(by_event).transform("max")
        rows = earlier.assign(
            _target=(rank - 1) / (size - 1) - earlier["current_pct"],
            _cutoffs=earlier.groupby("event_id")["stage_index"].transform("nunique"),
        )
        usable = earlier["running"].astype(bool) & earlier["classified"].isin([True]) & (size >= 2)
        rows = rows[usable].sort_values(_SORT_COLUMNS, kind="stable").reset_index(drop=True)
        if rows.empty:
            return False
        weights = recency_weights(rows["season"], season, self.half_life) / rows["_cutoffs"]
        self._fit_model(
            rows[self.feature_columns].astype("float64"),
            rows["_target"].to_numpy(dtype="float64"),
            weights.to_numpy(dtype="float64"),
            rows,
        )
        return True

    def predict(self, event: pd.DataFrame) -> pd.Series:
        _validate_event(event, (*_IDENTITY_COLUMNS, *_STATE_COLUMNS, *self.feature_columns))
        frame = event.reset_index(drop=True)
        running = frame["running"].astype(bool)
        trained = self._is_trained_for(frame["start_date"].iloc[0], int(frame["season"].iloc[0]))
        if not trained or not running.any():
            return CurrentOrderBaseline().predict(event)
        scores = pd.Series(np.nan, index=frame.index)  # a car that is out has no score: last
        correction = self._score(frame.loc[running, self.feature_columns].astype("float64"))
        scores[running] = frame.loc[running, "current_pct"] + correction
        keys = [(scores, True), (frame["current_position"], True), (frame["driver_id"], True)]
        return _rank(frame, keys, event.index)


class RidgeCutoffPredictor(_CorrectionModel, RidgeFeaturePredictor):
    """Ridge regression on the correction."""


class XGBCutoffPredictor(_CorrectionModel, XGBRegressorPredictor):
    """XGBoost regression on the correction."""
