"""Mode B features: what is known about every running car after stage k.

`CutoffFeatures` prepares one event and adds the feature columns to its cut-off frames. The
features at cut-off k read only:

- the replayed state in the frame itself (`evaluation.replay`, stages 1..k);
- the stage times, types and statuses of the stages up to k;
- the itinerary (the distance of every stage), which is published before the start. A later stage
  counts with its planned distance; its status is never read, so a later cancellation is not known;
- the order the mode A model predicted before the first stage, given by the caller.

As in the replay, everything prepared once is per stage or per car and stage, and the features at k
read the columns up to k only. The leakage tests are in `tests/test_cutoff_features.py`.

`pct` is a place in the field from 0 (first) to 1 (last). Cars that are out at k have no features:
a model never ranks them, they stay behind the running cars (see `models/cutoff.py`).

A feature that is equal for all cars of a cut-off cannot change their order in a linear model.
`remaining_share` therefore also enters as a product: `x_x_remaining` is `x * remaining_share`, so
the effect of `x` can fade out as the rally nears its end.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.features.inputs import NORMAL_STAGE_TYPE, PACE_INCIDENT_PCT

# A gap of more than this many seconds per remaining km is decided anyway (the leader wins 97% of
# the rallies at 0.5-1 s/km, docs/exploration.md), so a larger gap counts as this much.
GAP_CAP_S_PER_KM = 1.0
# The pace of a car is shrunk towards the field as if it had driven this many average stages more.
PACE_SHRINKAGE_STAGES = 3.0
RECENT_STAGES = 3

_PRODUCT = "_x_remaining"

# The group every other group is added to: the current order itself.
CUTOFF_BASE_GROUP = "position"
# Fixed order: also determines the column order. `rejoined` and `stages_missed` are columns of the
# cut-off frame already.
CUTOFF_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "position": ("current_pct", "remaining_share", f"current_pct{_PRODUCT}"),
    "mode_a": ("mode_a_pct", f"mode_a_pct{_PRODUCT}"),
    "gaps": (
        "gap_leader_per_km",
        "gap_ahead_per_km",
        "gap_behind_per_km",
        f"gap_leader_per_km{_PRODUCT}",
        f"gap_ahead_per_km{_PRODUCT}",
        f"gap_behind_per_km{_PRODUCT}",
    ),
    "pace": (
        "rally_pace",
        "recent_pace",
        "stage_win_share",
        f"rally_pace{_PRODUCT}",
        f"recent_pace{_PRODUCT}",
    ),
    "setbacks": ("rejoined", "stages_missed"),
}


def cutoff_feature_columns(groups: Sequence[str] = tuple(CUTOFF_FEATURE_GROUPS)) -> list[str]:
    """The feature columns of the groups, in the fixed order of `CUTOFF_FEATURE_GROUPS`."""
    unknown = sorted(set(groups).difference(CUTOFF_FEATURE_GROUPS))
    if unknown:
        raise ValueError(
            f"Unknown mode B feature groups: {unknown}; choose from {list(CUTOFF_FEATURE_GROUPS)}"
        )
    return [
        column
        for group, columns in CUTOFF_FEATURE_GROUPS.items()
        if group in groups
        for column in columns
    ]


def _pct(rank: pd.Series) -> pd.Series:
    """Ranks 1..n as a place from 0 to 1; a field of one car is at 0."""
    return (rank.astype("float64") - 1) / max(len(rank) - 1, 1)


class CutoffFeatures:
    """One event, prepared once, to add the mode B features to any of its cut-off frames.

    `tables` are the event's tables (`stage_times` is read), `replay` the same event prepared by
    `Replay` and `mode_a_rank` the order predicted before the first stage: 1..n per `entry_id`, for
    exactly the car set of the replay.
    """

    def __init__(
        self, tables: Mapping[str, pd.DataFrame], replay: Replay, mode_a_rank: pd.Series
    ) -> None:
        cars = replay.car_set
        if sorted(mode_a_rank) != list(range(1, len(cars) + 1)):
            raise ValueError("mode_a_rank must be a permutation of 1..n")
        if not mode_a_rank.index.sort_values().equals(cars):
            raise ValueError("mode_a_rank and the replay have different car sets")
        self._mode_a_pct = _pct(mode_a_rank.reindex(cars))
        self._cutoffs = np.asarray(replay.cutoffs)
        self._distance = replay.stages.set_index("stage_index")["distance_km"]

        info = replay.stages[["stage_id", "stage_index", "status", "stage_type"]]
        info = info.rename(columns={"status": "stage_status"})
        times = tables["stage_times"]
        # Only driven times say something about pace: no notional, assessed or penalty times.
        driven = (times["source"] == "Default") & times["elapsed_ms"].notna()
        times = times[driven & times["entry_id"].isin(cars)].merge(info, on="stage_id")
        elapsed = times["elapsed_ms"].astype("float64")
        fastest = elapsed.groupby(times["stage_id"]).transform("min")
        times = times.assign(won=elapsed == fastest, pace=100.0 * (elapsed / fastest - 1))
        normal = (times["stage_status"] == "Completed") & (times["stage_type"] == NORMAL_STAGE_TYPE)
        self._won = self._grid(times, "won", cars).fillna(0.0)
        self._pace = self._grid(times[normal], "pace", cars)

    def _grid(self, times: pd.DataFrame, column: str, cars: pd.Index) -> pd.DataFrame:
        """A car-by-stage table over the stages with times; missing where there is no value."""
        values = times.set_index(["entry_id", "stage_index"])[column].astype("float64").unstack()
        return values.reindex(index=cars, columns=self._cutoffs)

    def add_to(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The cut-off frame of this event plus the feature columns, for the cars still running."""
        k = int(frame["stage_index"].iloc[0])
        state = frame.set_index("entry_id")
        running = state["running"].astype(bool)
        remaining_km = float(self._distance[self._distance.index > k].sum())
        driven_km = float(self._distance.reindex(self._cutoffs[self._cutoffs <= k]).sum())
        remaining = remaining_km / (remaining_km + driven_km)

        columns = {
            "current_pct": _pct(state["current_position"]),
            "remaining_share": pd.Series(remaining, index=state.index),
            "mode_a_pct": self._mode_a_pct,
            **self._gaps(state[running], remaining_km),
            **self._stage_form(state.index[running], k),
        }
        features = pd.DataFrame(columns, index=state.index).where(running)
        for column in cutoff_feature_columns():
            if column.endswith(_PRODUCT):
                features[column] = features[column.removesuffix(_PRODUCT)] * remaining
        return frame.assign(**{column: features[column].to_numpy() for column in features})

    @staticmethod
    def _gaps(running: pd.DataFrame, remaining_km: float) -> dict[str, pd.Series]:
        """The time gaps of the running cars in seconds per km that is still to be driven.

        The leader has a gap of 0 to the leader and to the car ahead; behind the last running car
        there is nobody, which counts as the largest gap.
        """

        def per_km(gap_ms: pd.Series) -> pd.Series:
            seconds = gap_ms.astype("Float64").astype("float64") / 1000
            if remaining_km == 0:  # nothing left to drive: every gap is decided
                return seconds.where(~(seconds > 0), GAP_CAP_S_PER_KM)
            return (seconds / remaining_km).clip(upper=GAP_CAP_S_PER_KM)

        ordered = running.sort_values("current_position")
        ahead = per_km(ordered["gap_to_ahead_ms"])
        return {
            "gap_leader_per_km": per_km(ordered["gap_to_leader_ms"]),
            "gap_ahead_per_km": ahead.fillna(0.0),
            "gap_behind_per_km": ahead.shift(-1).fillna(GAP_CAP_S_PER_KM),
        }

    def _stage_form(self, running: pd.Index, k: int) -> dict[str, pd.Series]:
        """Pace and stage wins of the running cars over the stages up to k.

        The pace of a car is the mean of `100 * (time / fastest time - 1)` over its normal stages,
        without its incidents (as `pace_pct` in `features.inputs`), measured against the mean of the
        running cars and shrunk towards it. 0 is the pace of the field, also without any stage.
        """
        pace = self._pace.loc[running, self._cutoffs <= k]
        pace = pace.where(pace.le(pace.median(axis=1) + PACE_INCIDENT_PCT, axis=0))
        # Counted from the last stage back, so 1 is the car's most recent stage with a pace.
        recency = pace.notna().iloc[:, ::-1].cumsum(axis=1).iloc[:, ::-1]
        return {
            "rally_pace": self._relative(pace),
            "recent_pace": self._relative(pace.where(recency <= RECENT_STAGES)),
            "stage_win_share": self._won.loc[running, self._cutoffs <= k].mean(axis=1),
        }

    @staticmethod
    def _relative(pace: pd.DataFrame) -> pd.Series:
        """The mean pace per car minus the mean of the cars, shrunk; 0 without any stage."""
        # A fixed memory layout fixes the order of the additions, and with it the last digit: it
        # must not depend on how many stages the event has after the cut-off.
        values = np.array(pace, dtype="float64", order="C")
        counts = (~np.isnan(values)).sum(axis=1)
        shrunk = np.zeros(len(values))
        known = counts > 0
        if known.any():
            means = np.nansum(values[known], axis=1) / counts[known]
            weight = counts[known] / (counts[known] + PACE_SHRINKAGE_STAGES)
            shrunk[known] = (means - means.mean()) * weight
        return pd.Series(shrunk, index=pace.index)
