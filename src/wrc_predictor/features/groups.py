"""Feature groups for the mode A model: the prediction before the first stage of an event.

Every group function receives the prepared table of `build_features` and returns only its own
feature columns, with the same index as the table. The prepared table has one row per car, sorted
by (`_date_index`, `event_id`, `entry_id`), with the labels and outcomes already as float64
(missing = unknown) and these shared columns:

- `_date_index`: the dense rank of `start_date` (0 for the earliest date);
- `result_pct`: the final classified rank scaled to 0..1 (0 is the winner), missing for
  non-classified cars and rows without labels.

The rule behind every group is the same: a feature of event E reads the pre-event columns and the
context of E itself, and the labels and outcomes of events with a strictly earlier `start_date`.
Events on the same date never see each other. In the code that means per series first a shift (or
an exclusive cumulative sum) and only then a rolling or expanding statistic, and for team features
first one row per (manufacturer, era, date) and only then the shift: a shift on car rows would let
the result of a teammate in the same event count. A driver starts at most one event per date
(checked in `build_features`), so "the driver's earlier rows" are exactly "the driver's events on
an earlier date". The meaning of each feature is described in `docs/features.md`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wrc_predictor.models.baselines import ChampionshipBaseline, _season_points

if TYPE_CHECKING:
    from .build import FeatureConfig

# A slow shakedown time says little about the rally pace: the gap to the fastest car is capped.
SHAKEDOWN_GAP_CAP_PCT = 5.0

_TEAM_KEYS = ["manufacturer", "era", "_date_index"]


def _pct_of_rank(values: pd.Series, events: pd.Series) -> pd.Series:
    """Per event, the rank of the values (ties `min`) scaled to 0..1; missing stays missing.

    The rank is among the cars that have a value; with a single such car the result is 0.0.
    """
    grouped = values.groupby(events)
    rank = grouped.rank(method="min")
    count = grouped.transform("count")
    pct = ((rank - 1) / (count - 1)).where(count > 1, 0.0)
    return pct.where(rank.notna()).astype("float64")


def _by_driver(frame: pd.DataFrame) -> pd.DataFrame:
    """The table sorted by driver and date: the order the per-driver statistics need."""
    return frame.sort_values(["driver_key", "_date_index"], kind="stable")


def _prior_rolling_mean(
    values: pd.Series, keys: pd.Series | list[pd.Series], window: int
) -> pd.Series:
    """Mean of the `window` previous rows per key; the row itself does not count.

    `values` must be sorted chronologically within each key. Missing values in the window are
    skipped; without a non-missing earlier value the result is NaN.
    """
    shifted = values.groupby(keys, sort=False).shift(1)
    rolled = shifted.groupby(keys, sort=False).rolling(window, min_periods=1).mean()
    # Drop the group levels so that only the original (unique) index is left.
    return rolled.droplevel(list(range(rolled.index.nlevels - 1))).reindex(values.index)


def _prior_total(values: pd.Series, keys: pd.Series | list[pd.Series]) -> pd.Series:
    """Sum of the values of the previous rows per key, 0 for none; the row itself is excluded.

    Same ordering requirement as `_prior_rolling_mean`. This is the shifted cumulative sum, not
    the cumulative sum minus the own value, so the own value cannot leave rounding noise behind.
    Rows with a missing key get 0 as well.
    """
    cumulative = values.groupby(keys, sort=False).cumsum()
    return cumulative.groupby(keys, sort=False).shift(1).fillna(0.0)


def _prior_sum_count(
    values: pd.Series, keys: pd.Series | list[pd.Series]
) -> tuple[pd.Series, pd.Series]:
    """Sum and number of the non-missing values of the previous rows per key, 0 for none."""
    return _prior_total(values.fillna(0.0), keys), _prior_total(
        values.notna().astype("float64"), keys
    )


def _team_events(frame: pd.DataFrame, **aggregates: tuple[str, str]) -> pd.DataFrame:
    """One row per (manufacturer, era, date), sorted: the unit the team features are shifted in.

    Cars without a manufacturer drop out. Cars of different events on the same date are one
    team-event, so same-day events cannot see each other either.
    """
    return frame.groupby(_TEAM_KEYS, sort=True).agg(**aggregates).reset_index()


def _team_keys(team_events: pd.DataFrame) -> list[pd.Series]:
    return [team_events["manufacturer"], team_events["era"]]


def _map_to_cars(frame: pd.DataFrame, team_table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The team columns of the team-event table on every car; cars without a match get NaN."""
    joined = frame[_TEAM_KEYS].merge(team_table[[*_TEAM_KEYS, *columns]], on=_TEAM_KEYS, how="left")
    joined.index = frame.index
    return joined[columns]


def _shrunk_delta(ordered: pd.DataFrame, key: str, shrinkage: float) -> tuple[pd.Series, pd.Series]:
    """Number of earlier results on the same `key` and the shrunk deviation of the driver there.

    `ordered` is sorted by driver and date. n counts the driver's earlier events with the same
    value of `key` (surface or rally) that have a `result_pct`; the deviation is
    `n / (n + shrinkage) * (mean result there - mean result over all earlier events)`, so negative
    means better than usual. Without a key value or without history: n = 0 and deviation 0.0.
    """
    drivers = ordered["driver_key"]
    result = ordered["result_pct"]
    total_sum, total_n = _prior_sum_count(result, drivers)
    key_sum, key_n = _prior_sum_count(result, [drivers, ordered[key]])
    n = key_n.where(ordered[key].notna(), 0.0)
    delta = n / (n + shrinkage) * (key_sum / key_n - total_sum / total_n)
    return n, delta.where(n > 0, 0.0)


def championship(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """The championship standing before the event, from points of earlier events only.

    `champ_rank_pct` is the pct of the rank that `ChampionshipBaseline` predicts, so the feature
    and the baseline cannot drift apart (the baseline itself keeps only train rows that start
    strictly before the event). The shares are the driver's points of this season and of the
    previous season divided by the maximum of the event's cars; 0.0 when nobody has points.
    """
    history = frame[["season", "start_date", "driver_key", "points"]]
    baseline = ChampionshipBaseline().fit(history)
    pieces = []
    for _, event in frame.groupby("event_id", sort=False):
        earlier = history.loc[history["start_date"] < event["start_date"].iloc[0]]
        season = int(event["season"].iloc[0])
        rank = baseline.predict(event).astype("float64")
        pieces.append(
            pd.DataFrame(
                {
                    "champ_rank_pct": ((rank - 1) / (len(event) - 1)) if len(event) > 1 else 0.0,
                    "champ_points_share": _points_share(earlier, event, season),
                    "champ_prev_points_share": _points_share(earlier, event, season - 1),
                },
                index=event.index,
            )
        )
    return pd.concat(pieces).reindex(frame.index).astype("float64")


def _points_share(earlier: pd.DataFrame, event: pd.DataFrame, season: int) -> pd.Series:
    points = _season_points(earlier, event["driver_key"], season).astype("float64")
    top = points.max()
    return points / top if top > 0 else points * 0.0


def entry_list(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Position of the car on the organiser's entry list, as a pct among the cars that have one."""
    pct = _pct_of_rank(frame["entry_list_order"], frame["event_id"])
    return pd.DataFrame({"entry_list_pct": pct}, index=frame.index)


def driver_form(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Recent results of the driver over the driver's own earlier events (across seasons).

    Windows count events, not events with a result: a missing `result_pct` (not classified)
    inside the window is skipped. `driver_prior_events` counts all earlier events of the driver.
    """
    ordered = _by_driver(frame)
    drivers = ordered["driver_key"]
    columns: dict[str, pd.Series] = {}
    for window in config.form_windows:
        columns[f"driver_result_mean_{window}"] = _prior_rolling_mean(
            ordered["result_pct"], drivers, window
        )
    for window in config.form_windows:
        columns[f"driver_points_mean_{window}"] = _prior_rolling_mean(
            ordered["points"], drivers, window
        )
    columns["driver_prior_events"] = ordered.groupby("driver_key", sort=False).cumcount()
    return pd.DataFrame(columns, index=ordered.index).astype("float64").reindex(frame.index)


def pace_form(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Recent stage pace of the driver over the driver's own earlier events (across seasons).

    The window counts the driver's last w events, not the last w events with a pace: an event
    without a `pace_pct` (too few clean stages, or no outcome) still takes a place in the window
    but is skipped in the mean. Missing without any pace in the window.
    """
    ordered = _by_driver(frame)
    columns = {
        f"driver_pace_mean_{window}": _prior_rolling_mean(
            ordered["pace_pct"], ordered["driver_key"], window
        )
        for window in config.form_windows
    }
    return pd.DataFrame(columns, index=ordered.index).reindex(frame.index)


def team_form(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Recent results and pace of the manufacturer, as a measure of the strength of the car.

    First one row per (manufacturer, era, date), only then shift and roll over the last
    `team_window` of those rows, so a teammate in the same event never counts. An era starts
    without history (the cars change), and cars without a manufacturer have no team features.
    """
    team = _team_events(
        frame,
        result=("result_pct", "mean"),
        points=("points", "mean"),
        pace=("pace_pct", "mean"),
    )
    keys = _team_keys(team)
    rolled = pd.DataFrame(
        {
            "team_result_mean": _prior_rolling_mean(team["result"], keys, config.team_window),
            "team_points_mean": _prior_rolling_mean(team["points"], keys, config.team_window),
            "team_pace_mean": _prior_rolling_mean(team["pace"], keys, config.team_window),
        }
    )
    return _map_to_cars(frame, pd.concat([team[_TEAM_KEYS], rolled], axis=1), list(rolled.columns))


def surface_form(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """How the driver did on this surface before, relative to the driver's own average.

    See `_shrunk_delta`; negative means better than usual on this surface.
    """
    ordered = _by_driver(frame)
    n, delta = _shrunk_delta(ordered, "surface", config.surface_shrinkage)
    return pd.DataFrame(
        {"surface_prior_events": n, "surface_delta_shrunk": delta}, index=ordered.index
    ).reindex(frame.index)


def event_history(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """How the driver did at earlier editions of this rally, relative to the driver's average."""
    ordered = _by_driver(frame)
    n, delta = _shrunk_delta(ordered, "rally_key", config.rally_shrinkage)
    return pd.DataFrame(
        {"rally_prior_events": n, "rally_delta_shrunk": delta}, index=ordered.index
    ).reindex(frame.index)


def road_position(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """The place in the start list of the first leg (the road order) as a pct among the cars.

    Road position matters on gravel, where the first cars sweep the road clean; the gravel column
    is the pct on gravel events and 0.0 on every other surface (also an unknown one), so a linear
    model can learn that interaction. It is missing only on a gravel event without a road
    position, so a missing position on tarmac does not turn into a missing feature.
    """
    pct = _pct_of_rank(frame["road_order"], frame["event_id"])
    gravel = pct.where(frame["surface"] == "gravel", 0.0)
    return pd.DataFrame(
        {
            "road_position_pct": pct,
            "road_missing": frame["road_order"].isna().astype("float64"),
            "road_position_gravel": gravel.astype("float64"),
        },
        index=frame.index,
    )


def shakedown(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """The best shakedown time of the car: its rank pct and its gap to the fastest car.

    The gap is `100 x (best / fastest - 1)`, capped at `SHAKEDOWN_GAP_CAP_PCT`. Only the event's
    own cars with a time count; events without any shakedown give missing values.
    """
    best = frame["best_shakedown_ms"]
    fastest = best.groupby(frame["event_id"]).transform("min")
    gap = (100 * (best / fastest - 1)).clip(upper=SHAKEDOWN_GAP_CAP_PCT)
    return pd.DataFrame(
        {
            "shakedown_rank_pct": _pct_of_rank(best, frame["event_id"]),
            "shakedown_gap_pct": gap.astype("float64"),
            "shakedown_missing": best.isna().astype("float64"),
        },
        index=frame.index,
    )


def _pooled_out_rate(frame: pd.DataFrame) -> pd.Series:
    """Per date index: the share of cars that were ever out over all events before that date."""
    by_date = frame.groupby("_date_index").agg(outs=("ever_out", "sum"), cars=("ever_out", "count"))
    by_date = by_date.reindex(np.arange(frame["_date_index"].max() + 1), fill_value=0)
    earlier = by_date.cumsum().shift(1)
    return (earlier["outs"] / earlier["cars"]).replace([np.inf, -np.inf], np.nan)


def retirement_rate(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Shrunk share of earlier events in which the driver's car (and the team's cars) went out.

    `(outs + k x p) / (n + k)` with k the shrinkage, p the pooled rate over all cars of all
    earlier dates, and outs and n the cars that were out and the cars that have an outcome among
    the driver's (the manufacturer's, within the era) earlier events. Without any outcome of the
    driver (n = 0) the rate is p, also with a shrinkage of 0. Missing before any outcome exists
    (p is undefined), and for the team without a manufacturer.
    """
    shrinkage = config.retirement_shrinkage
    pooled = _pooled_out_rate(frame)

    ordered = _by_driver(frame)
    outs, cars = _prior_sum_count(ordered["ever_out"], ordered["driver_key"])
    prior = ordered["_date_index"].map(pooled)
    driver_rate = ((outs + shrinkage * prior) / (cars + shrinkage)).where(
        cars + shrinkage > 0, prior
    )

    team = _team_events(frame, outs=("ever_out", "sum"), cars=("ever_out", "count"))
    keys = _team_keys(team)
    team_outs = _prior_total(team["outs"], keys)
    team_cars = _prior_total(team["cars"].astype("float64"), keys)
    team_prior = team["_date_index"].map(pooled)
    team["team_out_rate_shrunk"] = (
        (team_outs + shrinkage * team_prior) / (team_cars + shrinkage)
    ).where(team_cars + shrinkage > 0, team_prior)

    result = _map_to_cars(frame, team, ["team_out_rate_shrunk"])
    result.insert(0, "driver_out_rate_shrunk", driver_rate.reindex(frame.index))
    return result.astype("float64")
