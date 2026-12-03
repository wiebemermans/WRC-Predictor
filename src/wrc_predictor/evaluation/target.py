"""The target of the backtest: the final RC1 order of an event, and the points scored there.

Everything here is a label: it describes the end of the event and is never an input for a
prediction of the same event. The rules are documented in `docs/evaluation.md`.
"""

from collections.abc import Mapping

import pandas as pd

from wrc_predictor.evaluation.replay import Replay

# Championship points for the RC1-only final order and for the Power Stage. The same table in
# every season: it serves the championship baseline (and later features), so it only has to rank
# drivers sensibly, not reproduce each season's official standings.
POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
POWER_STAGE_POINTS = (5, 4, 3, 2, 1)

TARGET_COLUMNS = ("classified", "classified_rank", "final_rank", "points")


def final_order(tables: Mapping[str, pd.DataFrame], replay: Replay | None = None) -> pd.DataFrame:
    """The labels of every car of the car set, one row per car, sorted by `entry_id`.

    `replay` is optionally the same event already prepared by `Replay`.

    - `classified`: the car is in the final results (`results`).
    - `classified_rank`: 1..k by final position among the classified RC1 cars, else missing.
    - `final_rank`: 1..n. The classified cars first, then the others: the latest stage on which
      they were running first, then by total time after that stage, then by `driver_id`.
    - `points`: `POINTS` for `classified_rank` 1..10, plus `POWER_STAGE_POINTS` for the five
      fastest classified cars on the Power Stage (normal `Default` times only).
    """
    replay = Replay(tables) if replay is None else replay
    state = replay.state_after(replay.cutoffs[-1]).set_index("entry_id")
    results = tables["results"]
    rc1 = tables["entries"].loc[tables["entries"]["is_rc1"], "entry_id"]
    classified_rc1 = results[results["entry_id"].isin(rc1)]
    unknown = sorted(set(classified_rc1["entry_id"]) - set(state.index))
    if unknown:
        raise ValueError(f"Classified RC1 entries {unknown} did not start the first stage")

    order = classified_rc1.sort_values(["position", "entry_id"])["entry_id"].tolist()
    classified = state.index.isin(order)
    others = state[~classified].sort_values(
        ["last_running_index", "total_ms", "driver_id"],
        ascending=[False, True, True],
        na_position="last",
        kind="stable",
    )
    final = [*order, *others.index]

    labels = pd.DataFrame(index=state.index.sort_values())
    labels["classified"] = labels.index.isin(order)
    labels["classified_rank"] = pd.Series(
        range(1, len(order) + 1), index=pd.Index(order), dtype="Int64"
    ).reindex(labels.index)
    labels["final_rank"] = pd.Series(range(1, len(final) + 1), index=pd.Index(final)).reindex(
        labels.index
    )
    labels["final_rank"] = labels["final_rank"].astype("int64")
    labels["points"] = _points(tables, labels)
    return labels.reset_index()


def _points(tables: Mapping[str, pd.DataFrame], labels: pd.DataFrame) -> pd.Series:
    """Points per car (indexed like `labels`): the final order plus the Power Stage."""
    by_rank = dict(enumerate(POINTS, start=1))
    points = labels["classified_rank"].map(by_rank).fillna(0).astype("int64")

    stages = tables["stages"]
    power_stages = stages.loc[stages["stage_type"] == "PowerStage", "stage_id"]
    if len(power_stages) > 1:
        raise ValueError(f"The event has {len(power_stages)} Power Stages, expected at most 1")
    if power_stages.empty:
        return points
    times = tables["stage_times"]
    eligible = labels.index[labels["classified"]]
    on_power_stage = times[
        (times["stage_id"] == power_stages.iloc[0])
        & times["entry_id"].isin(eligible)
        & (times["source"] == "Default")
        & times["elapsed_ms"].notna()
    ]
    drivers = tables["entries"].set_index("entry_id")["driver_id"]
    fastest = (
        on_power_stage.assign(driver_id=on_power_stage["entry_id"].map(drivers))
        .sort_values(["elapsed_ms", "driver_id"], kind="stable")["entry_id"]
        .head(len(POWER_STAGE_POINTS))
    )
    bonus = pd.Series(POWER_STAGE_POINTS[: len(fastest)], index=pd.Index(fastest))
    return points + bonus.reindex(labels.index).fillna(0).astype("int64")
