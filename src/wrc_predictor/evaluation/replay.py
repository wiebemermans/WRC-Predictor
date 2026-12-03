"""Stage cut-off replay: the state of the RC1 field after stage k, from stage data only.

Mode B predicts after every completed stage. To backtest it, every historical rally is cut after
each stage and the state at that moment is rebuilt from the stages driven so far. The rules, with
the numbers from the 2018-2026 data behind them, are in `docs/evaluation.md`.

Three facts shape the rules:

- **Driving order is (leg, stage number).** The stage number alone is not chronological (2020
  Rally Sweden) and stage ids are not ordered at all.
- **Penalty times are written afterwards.** A car that drops out and rejoins later under the
  Rally2 rules gets a time for every stage it missed: the fastest time plus 7 minutes (2018-2019)
  or plus 10 minutes, with source `Rally2` or `Assessed`. Those times are entered once the car
  rejoins, so in the final data they describe the future: at the cut-off the car was out. They
  count as missed stages here.
- **`entries.final_status`, `results` and the membership of `stage_results` are final state.**
  `stage_results` drops cars that retire for good and keeps cars that will rejoin, so it is used
  only for penalties and for the official order of cars with equal totals.

How leakage is ruled out: `Replay` prepares an event once, but everything it prepares is per stage
(the kind of each stage time depends only on that stage's times and status) or per car and stage,
and `Replay.state_after(k)` reads only the stages up to k. The tests change, add and delete every
row after stage k and check that the state at k stays the same.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

# A non-Default time at least this much slower than the fastest RC1 time is a penalty time for a
# stage the car did not drive. Legitimate assessed times are close to the pace of the stage.
PENALTY_MIN_GAP_MS = 300_000
# On an interrupted stage the officials also assign large estimated times to cars that are still
# running, so there only the exact Rally2 formulas (fastest + 7 or + 10 minutes) count.
PENALTY_FORMULA_GAPS_MS = (420_000, 600_000)
# The API rounds total times down to 100 ms; only Power Stage times have millisecond precision.
TOTAL_RESOLUTION_MS = 100

STATE_COLUMNS = (
    "running",
    "rejoined",
    "stages_missed",
    "last_running_index",
    "total_ms",
    "penalty_ms",
    "current_position",
    "gap_to_leader_ms",
    "gap_to_ahead_ms",
)

DRIVEN, SUBSTITUTED, MISSED = "driven", "substituted", "missed"


def ordered_stages(stages: pd.DataFrame) -> pd.DataFrame:
    """The stages in driving order, with `stage_index` 1..N."""
    ordered = stages.sort_values(["leg_order", "number"], kind="stable").reset_index(drop=True)
    ordered["stage_index"] = np.arange(1, len(ordered) + 1, dtype="int64")
    return ordered


def classify_times(times: pd.DataFrame) -> pd.Series:
    """Per stage-time row: `driven`, `substituted` (still running) or `missed` (out of the rally).

    `times` holds the RC1 stage times with a `stage_status` column. Driven is a normal `Default`
    time. Missed is no time at all or a penalty time: a `Rally2` time, or another non-Default time
    at least `PENALTY_MIN_GAP_MS` slower than the fastest RC1 time on the stage; on an interrupted
    stage only the exact formulas in `PENALTY_FORMULA_GAPS_MS`. Every other time is substituted
    (Notional or Assessed times of cars that are still running). Each row depends only on the
    rows of its own stage.
    """
    timed = times["elapsed_ms"].notna().to_numpy(dtype=bool)
    fastest = times.loc[timed].groupby("stage_id")["elapsed_ms"].min()
    gap = (times["elapsed_ms"] - times["stage_id"].map(fastest)).astype("float64")
    default = (times["source"] == "Default").to_numpy(dtype=bool)
    rally2 = (times["source"] == "Rally2").to_numpy(dtype=bool)
    interrupted = (times["stage_status"] == "Interrupted").to_numpy(dtype=bool)
    formula = gap.isin(PENALTY_FORMULA_GAPS_MS).to_numpy(dtype=bool)
    too_slow = (gap >= PENALTY_MIN_GAP_MS).to_numpy(dtype=bool)  # a missing gap is False
    penalty = rally2 | (~default & np.where(interrupted, formula, too_slow))
    kind = np.where(default, DRIVEN, SUBSTITUTED)
    kind = np.where(~timed | penalty, MISSED, kind)
    return pd.Series(kind, index=times.index, dtype="object")


class Replay:
    """One event, prepared once, to rebuild the state after any stage.

    `tables` are the event's tables (`entries`, `stages`, `stage_times`, `stage_results`): the same
    mapping that a fetch returns, so a live event can be replayed as well.
    """

    def __init__(self, tables: Mapping[str, pd.DataFrame]) -> None:
        self.stages = ordered_stages(tables["stages"])
        entries = tables["entries"]
        rc1 = entries.loc[entries["is_rc1"]].set_index("entry_id")["driver_id"]
        stage_info = self.stages[["stage_id", "stage_index", "status"]].rename(
            columns={"status": "stage_status"}
        )
        times = tables["stage_times"]
        times = times[times["entry_id"].isin(rc1.index)].merge(stage_info, on="stage_id")

        timed = times[times["elapsed_ms"].notna()]
        self.cutoffs: list[int] = sorted(int(index) for index in timed["stage_index"].unique())
        if not self.cutoffs:
            raise ValueError("The event has no stage with RC1 times")
        # The car set: RC1 entries that started the first stage with times (a row that is not
        # DNS). Not "has a time": a car that went out on that stage and rejoined later only gets
        # its (penalty) time once it rejoins, while a car that went out for good has none.
        on_first = times[(times["stage_index"] == self.cutoffs[0]) & (times["status"] != "DNS")]
        self.car_set = pd.Index(
            sorted(on_first["entry_id"].unique()), name="entry_id", dtype="int64"
        )
        self.driver_ids = rc1.reindex(self.car_set).to_numpy(dtype="int64")

        # Car-by-stage grids over the stages with times; a missing stage-time row is missed.
        times = times[times["entry_id"].isin(self.car_set)]
        rows = times.assign(kind=classify_times(times)).set_index(["entry_id", "stage_index"])
        grid = pd.MultiIndex.from_product([self.car_set, self.cutoffs])
        kind = rows["kind"].reindex(grid, fill_value=MISSED).unstack()
        self._ran = (kind != MISSED).to_numpy()
        elapsed = rows["elapsed_ms"].astype("float64").reindex(grid).unstack()
        self._elapsed = elapsed.to_numpy()

        # Car-by-stage grids over all stages, from the overall classification after each stage:
        # the cumulative penalty (carried forward to stages without a line) and the position.
        results = tables["stage_results"].merge(self.stages[["stage_id", "stage_index"]])
        results = results[results["entry_id"].isin(self.car_set)]
        all_stages = self.stages["stage_index"].to_numpy()
        by_stage = results.set_index(["entry_id", "stage_index"])
        penalties = by_stage["penalty_ms"].astype("float64").unstack()
        penalties = penalties.reindex(index=self.car_set, columns=all_stages)
        self._penalty = penalties.ffill(axis=1).fillna(0.0).to_numpy()
        positions = by_stage["position"].astype("float64").unstack()
        self._position = positions.reindex(index=self.car_set, columns=all_stages).to_numpy()

    def state_after(self, k: int) -> pd.DataFrame:
        """The state of the car set after the stage with index `k` (driving order, 1..N).

        One row per car, sorted by `current_position`, with `entry_id`, `driver_id` and:

        - `running`: the car drove (or got a substitute time on) the last stage with times up to k.
        - `rejoined`: running, but it missed an earlier stage. `stages_missed` counts those.
        - `last_running_index`: the last stage index up to k on which the car was running.
        - `total_ms` and `penalty_ms`: total time and cumulative penalties at that stage. The
          total includes the penalty times of stages the car missed before it rejoined, and is
          rounded down to 100 ms as the API does.
        - `current_position`: running cars by total time (equal totals by the official position
          after the stage, then `driver_id`), then cars that are out: latest
          `last_running_index` first, then total time, then `driver_id`.
        - `gap_to_leader_ms`, `gap_to_ahead_ms`: for running cars only.
        """
        if not 1 <= k <= len(self.stages):
            raise ValueError(f"Stage index {k} is outside 1..{len(self.stages)}")
        # Only the stages with times up to k are read from here on.
        m = int(np.searchsorted(self.cutoffs, k, side="right"))
        if m == 0:
            raise ValueError(f"No stage with RC1 times up to stage index {k}")
        indexes = np.asarray(self.cutoffs[:m])
        ran = self._ran[:, :m]
        elapsed = self._elapsed[:, :m]

        running = ran[:, -1]
        stages_missed = (~ran).sum(axis=1)
        last_index = np.where(ran, indexes, 0).max(axis=1)
        # Times up to the last running stage only: penalty times after it are still the future.
        counted = np.where(indexes[None, :] <= last_index[:, None], elapsed, np.nan)
        has_time = ~np.isnan(counted).all(axis=1)
        time_sum = np.where(has_time, np.nansum(counted, axis=1), np.nan)
        penalty = np.where(
            last_index > 0, self._penalty[np.arange(len(running)), last_index - 1], 0.0
        )
        total = np.floor(time_sum / TOTAL_RESOLUTION_MS) * TOTAL_RESOLUTION_MS + penalty
        official = self._position[:, indexes[-1] - 1]

        nan_last = np.where(np.isnan(total), np.inf, total)
        order_running = np.lexsort((self.driver_ids, np.nan_to_num(official, nan=np.inf), nan_last))
        order_out = np.lexsort((self.driver_ids, nan_last, -last_index))
        order = np.concatenate(
            [order_running[running[order_running]], order_out[~running[order_out]]]
        )

        totals = total[order]
        ran_order = running[order]
        leader = totals[0] if ran_order[0] else np.nan
        ahead = np.concatenate([[np.nan], totals[:-1]])
        state = pd.DataFrame(
            {
                "entry_id": self.car_set.to_numpy()[order],
                "driver_id": self.driver_ids[order],
                "running": ran_order,
                "rejoined": ran_order & (stages_missed[order] > 0),
                "stages_missed": stages_missed[order].astype("int64"),
                "last_running_index": pd.array(
                    np.where(last_index[order] > 0, last_index[order], np.nan), dtype="Int64"
                ),
                "total_ms": pd.array(totals, dtype="Int64"),
                "penalty_ms": pd.array(penalty[order], dtype="Int64"),
                "current_position": np.arange(1, len(order) + 1, dtype="int64"),
                "gap_to_leader_ms": pd.array(
                    np.where(ran_order, totals - leader, np.nan), dtype="Int64"
                ),
                "gap_to_ahead_ms": pd.array(
                    np.where(ran_order, totals - ahead, np.nan), dtype="Int64"
                ),
            }
        )
        return state


def cutoffs(tables: Mapping[str, pd.DataFrame]) -> list[int]:
    """The stage indexes after which a mode B prediction is made: stages with an RC1 time.

    A cancelled stage has no times and adds nothing to the state, so it is not a cut-off.
    """
    return Replay(tables).cutoffs


def starters(tables: Mapping[str, pd.DataFrame]) -> pd.Index:
    """The car set: RC1 entries that started the first stage with times (a row that is not DNS).

    This leaves out non-starters and cars that were DNS from the start (the 2018-2026 data has no
    car that started later). Whether a car started is known once that stage is driven, and only
    that stage is read, so the set is the same for every cut-off and for mode A.
    """
    return Replay(tables).car_set


def state_after(tables: Mapping[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """The state after the stage with index `k`; see `Replay.state_after`."""
    return Replay(tables).state_after(k)
