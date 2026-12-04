"""Item 2 of the exploration: does the leader after stage k win the rally?

The unit is one event at one cut-off, from the cut-off frames, without the last cut-off of every
event (there the leader always wins). The leader is the car with `current_position == 1` and wins
if its `final_rank` is 1. Rates and their intervals resample whole events, see `stats.py`.

Per cut-off the table has:

- `distance_share` and `stages_completed` of the cut-off. `distance_share` divides the distance
  driven by the planned distance of the whole itinerary, including stages that were cancelled
  later (a final-state denominator), so a late cut-off can have a share a bit below what a live
  observer would compute.
- `gap_s`: the gap of the car in second place to the leader, in seconds (missing if there is no
  running second car). `remaining_km`: `(1 - distance_share)` times the planned distance.
  `gap_per_km`: `gap_s / remaining_km` (missing if either is missing or no distance remains).
- The eventual winner: `winner_position` (its `current_position`), `winner_leads` (equal to
  `leader_wins`), `winner_top3`, `winner_out` (not running at the cut-off).

Bins are left-closed: "10-20%" is 10 <= share < 20, "2-5" seconds is 2 <= gap < 5. A cut-off
without a value for the binned quantity (no gap, no remaining distance) is in the group
`missing`, so its observations stay counted.
"""

import numpy as np
import pandas as pd

from wrc_predictor.exploration.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    add_all_group,
    grouped_rates,
    wide_rates,
)

MISSING = "missing"
REMAINING_KM_DECIMALS = 6  # a share of 1.0 must give exactly no remaining distance

DISTANCE_EDGES_PCT = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
QUARTER_EDGES_PCT = (0, 25, 50, 75, 100)
STAGES_EDGES = (1, 2, 3, 4, 6, 9, 13, 17)
GAP_EDGES_S = (0, 2, 5, 10, 20, 30, 60, 120)
GAP_PER_KM_EDGES = (0, 0.05, 0.1, 0.2, 0.5, 1)
CROSS_GAP_EDGES_S = (0, 5, 15, 45)

LEADER_COLUMNS = (
    "season",
    "event_id",
    "stage_index",
    "stages_completed",
    "distance_share",
    "leader_wins",
    "gap_s",
    "remaining_km",
    "gap_per_km",
    "winner_position",
    "winner_leads",
    "winner_top3",
    "winner_out",
)
LEADER_WINS_COLUMNS = ("dimension", "group", "subgroup")
WINNER_OUTCOMES = ("winner_leads", "winner_top3", "winner_out")


def leader_table(cutoffs: pd.DataFrame, stages: pd.DataFrame) -> pd.DataFrame:
    """One row per event and cut-off, without the last cut-off of each event; see the module doc.

    `cutoffs` are the concatenated cut-off frames, `stages` the stages table (for the planned
    distance of each event).
    """
    planned = stages.groupby("event_id")["distance_km"].sum()
    unknown = set(cutoffs["event_id"]) - set(planned.index)
    if unknown:
        raise ValueError(f"Events {sorted(unknown)} have no stages")
    last = cutoffs.groupby("event_id")["stage_index"].transform("max")
    body = cutoffs[cutoffs["stage_index"] < last]
    key = ["event_id", "stage_index"]
    leader = body[body["current_position"] == 1].set_index(key)
    second = body[body["current_position"] == 2].set_index(key)["gap_to_leader_ms"]
    winner = body[body["final_rank"] == 1].set_index(key).reindex(leader.index)

    remaining = (1 - leader["distance_share"]) * planned.reindex(
        leader.index.get_level_values("event_id")
    ).to_numpy()
    remaining = remaining.round(REMAINING_KM_DECIMALS)
    gap_s = second.reindex(leader.index).astype("float64") / 1000
    table = pd.DataFrame(
        {
            "season": leader["season"],
            "stages_completed": leader["stages_completed"],
            "distance_share": leader["distance_share"],
            "leader_wins": (leader["final_rank"] == 1).astype("int64"),
            "gap_s": gap_s,
            "remaining_km": remaining,
            "gap_per_km": gap_s / remaining.where(remaining > 0),
            "winner_position": winner["current_position"].astype("float64"),
            "winner_leads": (winner["current_position"] == 1).astype("int64"),
            "winner_top3": (winner["current_position"] <= 3).astype("int64"),
            "winner_out": (~winner["running"].astype(bool)).astype("int64"),
        }
    ).reset_index()
    return table[list(LEADER_COLUMNS)]


def _interval_labels(
    edges: tuple[float, ...],
    *,
    suffix: str = "",
    integer: bool = False,
    open_last: bool = True,
) -> list[str]:
    """Labels of the left-closed bins between `edges`: "2-5"; with `open_last` also "120+"."""
    labels = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        if integer:
            labels.append(str(low) if high - low == 1 else f"{low}-{high - 1}")
        else:
            labels.append(f"{low:g}-{high:g}{suffix}")
    if open_last:
        labels.append(f"{edges[-1]}+" if integer else f"{edges[-1]:g}{suffix}+")
    return labels


def _bin(values: pd.Series, edges: tuple[float, ...], labels: list[str]) -> pd.Series:
    cut = pd.cut(values, bins=[*edges, np.inf], labels=labels, right=False)
    return cut.astype("object").where(cut.notna(), MISSING)


DISTANCE_LABELS = _interval_labels(DISTANCE_EDGES_PCT, suffix="%", open_last=False)
QUARTER_LABELS = _interval_labels(QUARTER_EDGES_PCT, suffix="%", open_last=False)
STAGES_LABELS = _interval_labels(STAGES_EDGES, integer=True)
GAP_LABELS = _interval_labels(GAP_EDGES_S)
GAP_PER_KM_LABELS = _interval_labels(GAP_PER_KM_EDGES)
CROSS_GAP_LABELS = _interval_labels(CROSS_GAP_EDGES_S)


def distance_group(share: pd.Series, edges: tuple[int, ...], labels: list[str]) -> pd.Series:
    """The bin of each distance share (a fraction); `edges` are percent and the last one is 100."""
    percent = (share * 100).round(9)
    return _bin(percent, edges[:-1], labels)


def _long(
    data: pd.DataFrame,
    dimension: str,
    group: pd.Series,
    groups: list[str],
    subgroup: pd.Series | None = None,
    subgroups: list[str] | None = None,
    **kwargs: int,
) -> pd.DataFrame:
    """Leader-win rates per group (and subgroup), rows in the order of the bin labels."""
    frame = data.assign(
        group=group.to_numpy(),
        subgroup="" if subgroup is None else subgroup.to_numpy(),
    )
    rates = grouped_rates(frame, ["group", "subgroup"], "leader_wins", **kwargs)
    sub_order = [""] if subgroups is None else [*subgroups, MISSING]
    rates["group"] = pd.Categorical(rates["group"], categories=[*groups, MISSING])
    rates["subgroup"] = pd.Categorical(rates["subgroup"], categories=sub_order)
    rates = rates.sort_values(["group", "subgroup"]).reset_index(drop=True)
    rates[["group", "subgroup"]] = rates[["group", "subgroup"]].astype("object")
    rates.insert(0, "dimension", dimension)
    return rates


def leader_wins(
    table: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Leader-win rates in long format (`LEADER_WINS_COLUMNS` plus the grouped-rate columns).

    Dimensions: `all`, `distance` (10% bins), `stages_completed`, `gap` (seconds to second
    place), `gap_per_remaining_km` (seconds per remaining km) and `gap_by_distance` (distance
    quarter as `group`, gap in seconds as `subgroup`).
    """
    options = {"resamples": resamples, "seed": seed}
    share = table["distance_share"]
    gap = table["gap_s"]
    parts = [
        _long(table, "all", pd.Series("all", index=table.index), ["all"], **options),
        _long(
            table,
            "distance",
            distance_group(share, DISTANCE_EDGES_PCT, DISTANCE_LABELS),
            DISTANCE_LABELS,
            **options,
        ),
        _long(
            table,
            "stages_completed",
            _bin(table["stages_completed"], STAGES_EDGES, STAGES_LABELS),
            STAGES_LABELS,
            **options,
        ),
        _long(table, "gap", _bin(gap, GAP_EDGES_S, GAP_LABELS), GAP_LABELS, **options),
        _long(
            table,
            "gap_per_remaining_km",
            _bin(table["gap_per_km"], GAP_PER_KM_EDGES, GAP_PER_KM_LABELS),
            GAP_PER_KM_LABELS,
            **options,
        ),
        _long(
            table,
            "gap_by_distance",
            distance_group(share, QUARTER_EDGES_PCT, QUARTER_LABELS),
            QUARTER_LABELS,
            _bin(gap, CROSS_GAP_EDGES_S, CROSS_GAP_LABELS),
            CROSS_GAP_LABELS,
            **options,
        ),
    ]
    return pd.concat([part for part in parts if not part.empty], ignore_index=True)


def winner_position(
    table: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Where the eventual winner stands, per distance quarter and `all`: one row per group.

    Columns: `group`, `observations` (cut-offs), `events`, `small`, `mean_winner_position`, and
    `{outcome}_rate`, `{outcome}_ci_low`, `{outcome}_ci_high` for `winner_leads`, `winner_top3`
    and `winner_out` (running or not at the cut-off). Quarters are left-closed distance bins.
    """
    data = table.assign(
        group=distance_group(table["distance_share"], QUARTER_EDGES_PCT, QUARTER_LABELS)
    )
    data = add_all_group(data)
    rates = wide_rates(data, "group", WINNER_OUTCOMES, resamples=resamples, seed=seed)
    means = data.groupby("group")["winner_position"].mean().rename("mean_winner_position")
    out = rates.merge(means, on="group")
    order = [*QUARTER_LABELS, MISSING, "all"]
    out["group"] = pd.Categorical(out["group"], categories=order)
    out = out.sort_values("group").reset_index(drop=True)
    out["group"] = out["group"].astype("object")
    return out
