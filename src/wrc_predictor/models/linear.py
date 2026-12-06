"""Linear mode A predictor: Ridge regression on the label of ``models/common.py``.

A measuring instrument for the feature groups and the first model to beat the baselines. Missing
feature values are imputed with the median of the training rows of the same fit and the features
are standardised, so the event being predicted never influences either. A lower predicted label is
a better rank.
"""

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from wrc_predictor.models.common import FeaturePredictor


class RidgeFeaturePredictor(FeaturePredictor):
    """Ridge on ``result_pct`` (``label="classified"``) or the all-cars position (``"all_cars"``).

    ``half_life`` (in seasons) weights recent events more, see ``recency_weights``. Equal
    predictions are ranked by ``driver_id``.
    """

    def __init__(
        self,
        feature_columns: Sequence[str],
        *,
        alpha: float = 1.0,
        label: str = "classified",
        half_life: float | None = None,
    ) -> None:
        super().__init__(feature_columns, label=label, half_life=half_life)
        if not (math.isfinite(alpha) and alpha > 0):
            raise ValueError(f"alpha must be a finite number above 0, got {alpha!r}")
        self.alpha = alpha
        self._pipeline: Pipeline | None = None

    def _fit_model(
        self, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, train: pd.DataFrame
    ) -> None:
        self._pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=self.alpha),
        ).fit(X, y, ridge__sample_weight=weights)

    def _fitted_model(self) -> Pipeline:
        return self._pipeline

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X)
