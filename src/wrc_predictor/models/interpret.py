"""What a fitted mode A model uses: gain shares and SHAP values (XGBoost), coefficients (Ridge).

``feature_importance`` explains the model a prediction for an event would be made with: the one
trained on the rows that started strictly before that event (``FeaturePredictor.fitted_model_for``).
"""

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wrc_predictor.models.common import FeaturePredictor

if TYPE_CHECKING:  # XGBoost is imported only when a boosting model is explained (it is slow)
    import xgboost as xgb

IMPORTANCE_COLUMNS = ["feature", "gain_share", "mean_abs_shap", "coefficient"]


def feature_importance(
    predictor: FeaturePredictor,
    data: pd.DataFrame,
    *,
    start_date: pd.Timestamp | None = None,
    season: int | None = None,
) -> pd.DataFrame:
    """One row per feature: ``gain_share``, ``mean_abs_shap`` (XGBoost) or ``coefficient`` (Ridge).

    ``predictor`` must have been fitted (``fit(train)``); the model is the one trained on the
    rows strictly before ``start_date`` (default: the latest ``start_date`` in ``data``, so
    ``data`` is typically the feature table up to and including the event being predicted; the
    ``season`` of the recency weights defaults to the year of ``start_date``). The columns that do
    not apply to the model family are missing values.

    - ``gain_share``: the feature's share of the total gain of all splits (0 for every feature
      when the model has no split).
    - ``mean_abs_shap``: mean absolute exact TreeSHAP value (``pred_contribs``) over the rows of
      ``data``, on the scale of the model output (label for the regressor, rank score for the
      ranker).
    - ``coefficient``: the Ridge coefficient on the standardised (and imputed) inputs.

    Raises ``ValueError`` when there is no usable training row before ``start_date``.
    """
    columns = predictor.feature_columns
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"data lacks feature columns: {missing}")
    if data.empty:
        raise ValueError("data is empty")
    if start_date is None:
        if "start_date" not in data.columns:
            raise ValueError("Give start_date or a start_date column in data")
        start_date = data["start_date"].max()
    from sklearn.pipeline import Pipeline  # imported lazily: scikit-learn is slow to import

    model = predictor.fitted_model_for(start_date, season)
    nan = np.full(len(columns), np.nan)
    if isinstance(model, Pipeline):
        gain_share, shap, coefficient = nan, nan, model.named_steps["ridge"].coef_
    else:
        gain_share, shap = _boosting_importance(model, data[columns].astype("float64"), columns)
        coefficient = nan
    return pd.DataFrame(
        {
            "feature": columns,
            "gain_share": gain_share,
            "mean_abs_shap": shap,
            "coefficient": coefficient,
        }
    )


def _boosting_importance(
    booster: "xgb.Booster", features: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values())
    shares = np.array([gain.get(column, 0.0) / total if total > 0 else 0.0 for column in columns])
    contributions = booster.predict(xgb.DMatrix(features), pred_contribs=True)[:, :-1]
    return shares, np.abs(contributions).mean(axis=0)
