"""Shared pieces of the predictors that learn from feature columns.

``FeaturePredictor`` is the base class of the mode A models (Ridge now, boosting later). It keeps
everything that is not specific to a model family in one place, so every family follows the
``Predictor`` contract of ``baselines.py`` in exactly the same way:

- ``fit(train)`` only stores a copy of the columns it needs; nothing is trained yet.
- ``predict(event)`` keeps the train rows that started strictly before the event, builds the label,
  fits the model lazily (once per start date, so same-day events never see each other) and ranks
  the cars by the model score, ties by ``driver_id``.
- With nothing to learn from (no columns, no rows, no row before the event, no usable label) the
  order is that of the ``ChampionshipBaseline``: the first event of a backtest has no history.

Labels (``LABELS``) turn the final order of a past event into a number that is comparable across
events with fields of different size; lower is better:

- ``classified``: ``(classified_rank - 1) / (k - 1)`` for the k classified cars of the event; the
  other cars carry no label and are dropped, as are events with k < 2.
- ``all_cars``: ``(final_rank - 1) / (n - 1)`` for all n cars of the event; events with n < 2 are
  dropped.

Training rows are sorted by (``start_date``, ``event_id``, ``driver_id``) before a model sees them,
so the order of the rows in ``train`` can never change a prediction.
"""

import math
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.frames import ID_COLUMNS, LABEL_COLUMNS
from wrc_predictor.features.inputs import OUTCOME_COLUMNS
from wrc_predictor.models.baselines import (
    _IDENTITY_COLUMNS,
    ChampionshipBaseline,
    _rank,
    _require_columns,
    _validate_event,
)

LABELS = ("classified", "all_cars")

# The label columns each label reads; `event_id` is needed by both.
_LABEL_INPUTS = {
    "classified": ("classified", "classified_rank"),
    "all_cars": ("final_rank",),
}
# Identifiers, labels and outcomes (`ever_out`, `pace_pct`, `pace_stages`: they describe the end of
# the event like the labels) are never an input. `entry_list_order` is in `ID_COLUMNS` too, but it
# is information published before the event, not an identifier.
_RESERVED = (
    frozenset(LABEL_COLUMNS)
    | frozenset(OUTCOME_COLUMNS)
    | (frozenset(ID_COLUMNS) - {"entry_list_order"})
)
_SORT_COLUMNS = ["start_date", "event_id", "driver_id"]


def check_feature_columns(feature_columns: Sequence[str]) -> list[str]:
    """The feature columns as a list; empty, duplicate, label, outcome and id names are invalid."""
    columns = list(feature_columns)
    if not columns:
        raise ValueError("Give at least one feature column")
    if len(set(columns)) != len(columns):
        raise ValueError("Feature columns must be unique")
    reserved = sorted(_RESERVED.intersection(columns))
    if reserved:
        raise ValueError(f"Label, outcome and id columns cannot be features: {reserved}")
    return columns


def check_label(label: str) -> str:
    if label not in LABELS:
        raise ValueError(f"Unknown label {label!r}, choose from {list(LABELS)}")
    return label


def check_half_life(half_life: float | None) -> float | None:
    if half_life is not None and not (math.isfinite(half_life) and half_life > 0):
        raise ValueError(f"half_life must be None or a finite number above 0, got {half_life!r}")
    return half_life


def _usable_ranks(train: pd.DataFrame, label: str) -> tuple[pd.Series, pd.Series]:
    """The rank and the field size per usable row (same index as ``train``), lower rank = better.

    A row is usable when it carries a label and its event has at least two such rows. Rows
    without labels (a live event after concatenation) are never usable.
    """
    check_label(label)
    _require_columns(train, ("event_id", *_LABEL_INPUTS[label]), "train")
    if label == "classified":
        member = train["classified"].isin([True])
        rank = train["classified_rank"].astype("float64")
        member &= rank.notna()
    else:
        rank = train["final_rank"].astype("float64")
        member = rank.notna()
    size = member.groupby(train["event_id"]).transform("sum").astype("float64")
    usable = member & (size >= 2)
    return rank[usable], size[usable]


def label_target(train: pd.DataFrame, label: str) -> pd.Series:
    """The training target ``y`` per usable row, indexed like ``train`` (lower is better)."""
    rank, size = _usable_ranks(train, label)
    return ((rank - 1) / (size - 1)).rename("y")


def ranker_relevance(train: pd.DataFrame, label: str) -> pd.Series:
    """Relevance for a learning-to-rank model per usable row: ``size - rank`` (higher is better).

    The usable rows are exactly those of ``label_target``: ``k - classified_rank`` for
    ``classified``, ``n - final_rank`` for ``all_cars``.
    """
    rank, size = _usable_ranks(train, label)
    return (size - rank).astype("int64").rename("relevance")


def recency_weights(seasons: pd.Series, season: int, half_life: float | None) -> np.ndarray:
    """``0.5 ** ((season - seasons) / half_life)``: a row loses half its weight per half-life.

    Without a half-life every row weighs 1.
    """
    check_half_life(half_life)
    if half_life is None:
        return np.ones(len(seasons))
    ages = (season - seasons).to_numpy(dtype="float64")
    return 0.5 ** (ages / half_life)


class FeaturePredictor:
    """Base class of the mode A predictors that learn from feature columns (see the module doc).

    Subclasses implement ``_fit_model(X, y, weights, train)`` and ``_score(X)``.
    ``higher_is_better`` says how ``_score`` ranks: regressors predict ``y`` (lower is better, the
    default), a ranker that scores relevance sets it to ``True``.
    """

    higher_is_better = False

    def __init__(
        self,
        feature_columns: Sequence[str],
        *,
        label: str = "classified",
        half_life: float | None = None,
    ) -> None:
        self.feature_columns = check_feature_columns(feature_columns)
        self.label = check_label(label)
        self.half_life = check_half_life(half_life)
        self._train: pd.DataFrame | None = None
        self._fallback = ChampionshipBaseline()
        self._fitted_for: tuple[pd.Timestamp, int, bool] | None = None

    def _fit_model(
        self, X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, train: pd.DataFrame
    ) -> None:
        """Train on the usable rows: ``X`` (float, may hold NaN), ``y``, ``weights`` and the
        same rows of the stored train frame (sorted, with the label columns), all aligned."""
        raise NotImplementedError

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        """One score per row of ``X``; see ``higher_is_better``."""
        raise NotImplementedError

    def _fitted_model(self) -> Any:
        """The model of the last fit (a sklearn pipeline or an XGBoost booster)."""
        raise NotImplementedError

    def fit(self, train: pd.DataFrame) -> Self:
        self._fallback = ChampionshipBaseline().fit(train)
        self._train = None
        self._fitted_for = None
        if not train.columns.empty:
            required = (*_IDENTITY_COLUMNS, "points", *_LABEL_INPUTS[self.label])
            _require_columns(train, required, "train")
            if not train.empty:
                _require_columns(train, tuple(self.feature_columns), "train")
            keep = [c for c in (*required, *self.feature_columns) if c in train.columns]
            self._train = train[keep].reset_index(drop=True)
        return self

    def _is_trained_for(self, start_date: pd.Timestamp, season: int) -> bool:
        """Train (once per start date) on the rows before ``start_date``; False without any."""
        if self._fitted_for is not None and self._fitted_for[:2] == (start_date, season):
            return self._fitted_for[2]
        trained = self._train_before(start_date, season)
        self._fitted_for = (start_date, season, trained)
        return trained

    def _train_before(self, start_date: pd.Timestamp, season: int) -> bool:
        if self._train is None or self._train.empty:
            return False
        earlier = self._train.loc[self._train["start_date"] < start_date]
        earlier = earlier.sort_values(_SORT_COLUMNS, kind="stable").reset_index(drop=True)
        target = label_target(earlier, self.label)
        if target.empty:
            return False
        rows = earlier.loc[target.index].reset_index(drop=True)
        weights = recency_weights(rows["season"], season, self.half_life)
        features = rows[self.feature_columns].astype("float64")
        self._fit_model(features, target.to_numpy(dtype="float64"), weights, rows)
        return True

    def fitted_model_for(self, start_date: pd.Timestamp, season: int | None = None) -> Any:
        """The model trained on the rows that started strictly before ``start_date``.

        This is the fit ``predict`` makes for an event starting on that date (same memo, so a
        later ``predict`` for it does not train again); ``season`` (default: the year of
        ``start_date``) only matters for the recency weights. Raises ``ValueError`` when there are
        no usable rows (the prediction would be the championship fallback, there is no model).
        """
        start_date = pd.Timestamp(start_date)
        season = start_date.year if season is None else int(season)
        if not self._is_trained_for(start_date, season):
            raise ValueError(f"No usable training rows before {start_date.date()}: no fitted model")
        return self._fitted_model()

    def predict(self, event: pd.DataFrame) -> pd.Series:
        # `entry_list_order` is the key of the championship fallback.
        _validate_event(event, (*_IDENTITY_COLUMNS, "entry_list_order", *self.feature_columns))
        frame = event.reset_index(drop=True)
        if not self._is_trained_for(frame["start_date"].iloc[0], int(frame["season"].iloc[0])):
            return self._fallback.predict(event)
        scores = pd.Series(self._score(frame[self.feature_columns].astype("float64")))
        keys = [(scores, not self.higher_is_better), (frame["driver_id"], True)]
        return _rank(frame, keys, event.index)
