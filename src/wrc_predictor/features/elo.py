"""An Elo rating per driver, for the Elo experiment (`docs/elo_experiment.md`).

Not part of `FEATURE_GROUPS`: the model, the tuning and the feature log do not see it. The rating
of a car is the one before its event: it uses only events with a strictly earlier `start_date`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .groups import _pct_of_rank

INITIAL_RATING = 1500.0
ELO_SCALE = 400.0
SURFACE_WEIGHT = 0.5
ELO_COLUMNS = ["elo_rank_pct", "elo_rating_gap"]


@dataclass(frozen=True)
class EloParams:
    """`k`: how far one rally moves a rating. `reversion`: the share of the distance to 1500 a
    rating loses before a new season. `surface`: mix in a second rating per surface."""

    k: float
    reversion: float
    surface: bool


def _changes(ratings: dict[str, float], event: pd.DataFrame, k: float) -> dict[str, float]:
    """The rating changes of one event: every pair of classified cars is one duel."""
    done = event[event["classified"].eq(True) & event["classified_rank"].notna()]
    if len(done) < 2:
        return {}
    drivers = done["driver_key"].tolist()
    rating = np.array([ratings.get(driver, INITIAL_RATING) for driver in drivers])
    rank = done["classified_rank"].to_numpy(dtype="float64")
    expected = 1.0 / (1.0 + 10.0 ** ((rating[None, :] - rating[:, None]) / ELO_SCALE))
    np.fill_diagonal(expected, 0.0)
    wins = (rank[None, :] > rank[:, None]).sum(axis=1)
    change = k * (wins - expected.sum(axis=1)) / (len(drivers) - 1)
    return dict(zip(drivers, change.tolist(), strict=True))


def elo_ratings(cars: pd.DataFrame, params: EloParams) -> pd.Series:
    """The rating of every car before its event, indexed like `cars` (the cars table).

    Events on one date are all rated from the ratings before that date. Rows without labels (a
    live event) get a rating and change nothing.
    """
    if cars.duplicated(["driver_key", "start_date"]).any():
        raise ValueError("A driver can start only one event per start_date")
    index = cars.index
    cars = cars.reset_index(drop=True)
    ratings = pd.Series(np.nan, index=cars.index, dtype="float64", name="elo_rating")
    # One table of ratings for all rallies (key None) and one per surface.
    systems: dict[str | None, dict[str, float]] = {None: {}}
    season = None
    for _, day in cars.sort_values(["start_date", "event_id", "driver_key"]).groupby(
        "start_date", sort=True
    ):
        if season is not None and day["season"].iloc[0] != season:
            for system in systems.values():
                for driver, rating in system.items():
                    system[driver] = INITIAL_RATING + (1 - params.reversion) * (
                        rating - INITIAL_RATING
                    )
        season = day["season"].iloc[0]
        changes: list[tuple[str | None, dict[str, float]]] = []
        for _, event in day.groupby("event_id", sort=True):
            surface = event["surface"].iloc[0]
            keys = [None]
            if params.surface and not pd.isna(surface):
                keys.append(str(surface))
            for row, driver in zip(event.index, event["driver_key"], strict=True):
                values = [systems.get(key, {}).get(driver, INITIAL_RATING) for key in keys]
                ratings[row] = (
                    values[0]
                    if len(values) == 1
                    else (1 - SURFACE_WEIGHT) * values[0] + SURFACE_WEIGHT * values[1]
                )
            changes += [(key, _changes(systems.get(key, {}), event, params.k)) for key in keys]
        for key, change in changes:
            system = systems.setdefault(key, {})
            for driver, delta in change.items():
                system[driver] = system.get(driver, INITIAL_RATING) + delta
    ratings.index = index
    return ratings


def elo_columns(events: pd.Series, ratings: pd.Series) -> pd.DataFrame:
    """The Elo feature columns, relative to the cars of the same event.

    `elo_rank_pct` is the rank of the rating scaled to 0..1 (0 is the highest), `elo_rating_gap`
    the difference with the mean rating of the event in units of the Elo scale.
    """
    mean = ratings.groupby(events).transform("mean")
    return pd.DataFrame(
        {
            "elo_rank_pct": _pct_of_rank(-ratings, events),
            "elo_rating_gap": (ratings - mean) / ELO_SCALE,
        }
    )
