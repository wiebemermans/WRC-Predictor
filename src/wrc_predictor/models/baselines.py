"""Baselines: simple predictors every model has to beat.

A baseline (any ``Predictor``) is fitted on the frames of earlier events and predicts the final
order of the cars of one event:

- ``fit(train)``: ``train`` is the concatenation of the frames of earlier events (mode A frames for
  mode A predictors, cut-off frames for mode B predictors) including the label columns. It may be
  empty: with no rows, every driver has 0 points and no previous edition. A frame without any
  columns also counts as "no history" (the very first event); a frame with columns must hold the
  columns the baseline needs. ``fit`` returns ``self``.
- ``predict(event)``: ``event`` is the frame of ONE event, normally without the label columns; the
  label columns are never read. It returns an int64 ``Series`` named ``predicted_rank`` with
  exactly ``event.index`` whose values are a permutation of 1..n (1 = predicted winner).

Drivers are linked across events by ``driver_key`` (the normalised name), never by
``driver_id``: the API renumbered every person for 2026, so ``driver_id`` does not link seasons.
``driver_id`` only identifies a car within one event.

Neither method modifies its input. Predictors are cheap to construct: the backtest builds a fresh
one per event. Only train rows with a ``start_date`` strictly before the event's are used, so
leakage is impossible even if a caller passes the event itself or a later event.

Each baseline ranks by its own primary key and breaks ties with a shared fallback chain, so the
order is always complete and deterministic:

1. ``season_points``, descending: points of the driver at earlier events of this season;
2. ``previous_season_points``, descending: the sum over last season (round 1 has no points yet);
3. ``entry_list_order``, ascending: the organiser's seeding, published before the event;
4. ``driver_id``, ascending, so equal cars never depend on row order (within one event only).

Missing values (no points history, no entry list position, ...) rank last for every key; drivers
without train rows have 0 points.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, Self

import numpy as np
import pandas as pd

PREDICTED_RANK = "predicted_rank"

_IDENTITY_COLUMNS = ("event_id", "season", "start_date", "driver_id", "driver_key")
_CHAIN_EVENT_COLUMNS = (*_IDENTITY_COLUMNS, "entry_list_order")
_CHAIN_TRAIN_COLUMNS = ("season", "start_date", "driver_key", "points")

# A sort key: the values per row (positional with the event frame) and whether to sort ascending.
_Key = tuple[pd.Series, bool]


class Predictor(Protocol):
    """Fit on earlier events, predict the final order of one event (see the module docstring)."""

    def fit(self, train: pd.DataFrame) -> Self: ...

    def predict(self, event: pd.DataFrame) -> pd.Series: ...


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} frame lacks required columns: {missing}")


def _validate_event(event: pd.DataFrame, columns: tuple[str, ...]) -> None:
    if event.empty:
        raise ValueError("event frame is empty")
    _require_columns(event, columns, "event")
    for column in ("event_id", "season", "start_date", "driver_id", "driver_key"):
        if event[column].isna().any():
            raise ValueError(f"event frame has missing values in {column!r}")
        if column not in ("driver_id", "driver_key") and event[column].nunique() != 1:
            raise ValueError(f"event frame must hold exactly one event, got several {column!r}")
    if event["driver_id"].duplicated().any():
        raise ValueError("event frame has duplicate driver_id values")
    if event["driver_key"].duplicated().any():
        raise ValueError("event frame has duplicate driver_key values")


def _rank(frame: pd.DataFrame, keys: list[_Key], index: pd.Index) -> pd.Series:
    """Number the cars 1..n by the keys (missing last, stable) and label them with ``index``."""
    columns = {f"key{i}": values.reset_index(drop=True) for i, (values, _) in enumerate(keys)}
    order = (
        pd.DataFrame(columns)
        .sort_values(
            list(columns), ascending=[ascending for _, ascending in keys], na_position="last"
        )
        .index.to_numpy()
    )
    ranks = np.empty(len(frame), dtype=np.int64)
    ranks[order] = np.arange(1, len(frame) + 1)
    return pd.Series(ranks, index=index, name=PREDICTED_RANK)


def _season_points(history: pd.DataFrame, driver_keys: pd.Series, season: int) -> pd.Series:
    totals = history.loc[history["season"] == season].groupby("driver_key")["points"].sum()
    return driver_keys.map(totals).fillna(0)


def _chain_keys(event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
    season = event["season"].iloc[0]
    driver_keys = event["driver_key"]
    return [
        (_season_points(history, driver_keys, season), False),
        (_season_points(history, driver_keys, season - 1), False),
        (event["entry_list_order"], True),
        (event["driver_id"], True),
    ]


class _ChainBaseline:
    """Base of the mode A baselines: a primary key (none by default), then the fallback chain."""

    _event_columns = _CHAIN_EVENT_COLUMNS
    _train_columns = _CHAIN_TRAIN_COLUMNS

    def __init__(self) -> None:
        self._history = pd.DataFrame(columns=list(self._train_columns))

    def fit(self, train: pd.DataFrame) -> Self:
        if not train.columns.empty:
            _require_columns(train, self._train_columns, "train")
            self._history = train[list(self._train_columns)].copy()
        return self

    def _primary_keys(self, event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
        return []

    def predict(self, event: pd.DataFrame) -> pd.Series:
        _validate_event(event, self._event_columns)
        frame = event.reset_index(drop=True)
        earlier = self._history["start_date"] < frame["start_date"].iloc[0]
        history = self._history.loc[earlier]
        keys = [*self._primary_keys(frame, history), *_chain_keys(frame, history)]
        return _rank(frame, keys, event.index)


class ChampionshipBaseline(_ChainBaseline):
    """Mode A: the fallback chain only, so the championship standing before the event."""


class PreviousEditionBaseline(_ChainBaseline):
    """Mode A: the final order at the previous edition of this rally, then the chain.

    The previous edition is the most recent earlier event with the same ``rally_key``; it may be
    years ago. Drivers who were not there, and events without a ``rally_key`` or without an earlier
    edition, have no primary key, so the chain decides.
    """

    _event_columns = (*_CHAIN_EVENT_COLUMNS, "rally_key")
    _train_columns = (*_CHAIN_TRAIN_COLUMNS, "event_id", "rally_key", "final_rank")

    def _primary_keys(self, event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
        final_ranks = pd.Series(dtype="float64")
        key = event["rally_key"].iloc[0]
        if not pd.isna(key):
            editions = history.loc[history["rally_key"] == key]
            if not editions.empty:
                latest = editions.sort_values(["start_date", "event_id"]).iloc[-1]["event_id"]
                last = editions.loc[editions["event_id"] == latest]
                final_ranks = last.set_index("driver_key")["final_rank"]
        return [(event["driver_key"].map(final_ranks), True)]


class ShakedownBaseline(_ChainBaseline):
    """Mode A: the fastest shakedown run first, cars without one last, then the chain."""

    _event_columns = (*_CHAIN_EVENT_COLUMNS, "best_shakedown_ms")

    def _primary_keys(self, event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
        return [(event["best_shakedown_ms"], True)]


class EntryListBaseline(_ChainBaseline):
    """Mode A: the organiser's entry list order, cars without a position last, then the chain."""

    def _primary_keys(self, event: pd.DataFrame, history: pd.DataFrame) -> list[_Key]:
        return [(event["entry_list_order"], True)]


class CurrentOrderBaseline:
    """Mode B: the overall order after the cut-off stage, ties by ``driver_id``."""

    _event_columns = (*_IDENTITY_COLUMNS, "current_position")

    def fit(self, train: pd.DataFrame) -> Self:
        return self

    def predict(self, event: pd.DataFrame) -> pd.Series:
        _validate_event(event, self._event_columns)
        frame = event.reset_index(drop=True)
        keys = [(frame["current_position"], True), (frame["driver_id"], True)]
        return _rank(frame, keys, event.index)


MODE_A_BASELINES: Mapping[str, Callable[[], Predictor]] = {
    "championship": ChampionshipBaseline,
    "previous_edition": PreviousEditionBaseline,
    "shakedown": ShakedownBaseline,
    "entry_list": EntryListBaseline,
}
MODE_B_BASELINES: Mapping[str, Callable[[], Predictor]] = {
    "current_order": CurrentOrderBaseline,
}
