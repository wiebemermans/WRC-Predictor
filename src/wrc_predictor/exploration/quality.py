"""Item 1 of the exploration: the quality of the stored data, one row per season.

A description of the data, not of results: it uses no labels and covers all seasons. RC1 means
the car set of the mode A frames (RC1 entries that started the first stage with times). Driving
order is (`leg_order`, `number`). Shares are `nan` where their denominator is 0; counts are 0.

The columns of `season_quality`, see `QUALITY_COLUMNS`:

- Events: `events_listed` (the calendar), `events_with_data`, `rc1_starters` (RC1 cars that
  started, summed over events), `mean_field_size`.
- Start lists (per leg): `legs`, `legs_without_start_list` (legs with no row in `start_lists`; a
  leg can have a `start_list_id` and still have no rows), `events_with_missing_start_list`.
- Shakedown: `events_without_shakedown` (no shakedown row for any car) and `shakedown_coverage`
  (share of RC1 starters with a shakedown time, in the events that have a shakedown).
- Surface of the events with data: `surface_gravel`, `surface_tarmac`, `surface_snow`,
  `surface_mixed`, `surface_missing`, and `surface_filled_raw_blank` (a surface is set although
  the API value `surface_raw` is blank: an override in `data/calendar.py`).
- Stages: `stages`, `stages_interrupted`, `stages_cancelled` and their share of the planned
  distance (`distance_share_interrupted`, `distance_share_cancelled`).
- RC1 stage-time sources, shares of the RC1 stage-time rows with an elapsed time:
  `rc1_timed_rows`, `source_default`, `source_assessed`, `source_notional`, `source_rally2`.
- Start order, per stage with a start list and split start times: `start_order_stages` (stages
  compared), `start_order_mean_spearman` and `start_order_share_ge_099` (the Spearman between
  the leg's start-list order and the order of the earliest `splits.start_utc` per car, over the
  RC1 cars in both, and the share of stages with at least 0.99).
- Splits: `stages_with_rc1_times` and `stages_without_start_times` (of those, no RC1 split row
  has a `start_utc`).
- Driver identity: `driver_keys_with_several_ids` (a `driver_key` with more than one
  `driver_id` in the season), `driver_ids_with_several_keys` (the reverse) and `cold_start_share`
  (RC1 starters whose `driver_key` has no RC1 start on an earlier date in the stored data; the
  first stored season is nearly all cold start by construction).
"""

from collections.abc import Mapping

import pandas as pd

from wrc_predictor.data.calendar import SURFACES
from wrc_predictor.exploration.stats import round_for_csv

SOURCES = ("Default", "Assessed", "Notional", "Rally2")
INTERRUPTED, CANCELLED = "Interrupted", "Cancelled"
AGREEMENT_THRESHOLD = 0.99

QUALITY_COLUMNS: Mapping[str, str] = {
    "season": "season",
    "events_listed": "events in the calendar",
    "events_with_data": "events with data",
    "rc1_starters": "RC1 cars that started, summed over events",
    "mean_field_size": "RC1 starters per event with data",
    "legs": "itinerary legs",
    "legs_without_start_list": "legs with no row in start_lists",
    "events_with_missing_start_list": "events with such a leg",
    "events_without_shakedown": "events without any shakedown row",
    "shakedown_coverage": "share of RC1 starters with a shakedown time, events that have one",
    **{f"surface_{surface}": f"events with surface {surface}" for surface in SURFACES},
    "surface_missing": "events with data and no surface",
    "surface_filled_raw_blank": "events with a surface although surface_raw is blank",
    "stages": "stages",
    "stages_interrupted": "stages with status Interrupted",
    "stages_cancelled": "stages with status Cancelled",
    "distance_share_interrupted": "share of the planned distance, Interrupted",
    "distance_share_cancelled": "share of the planned distance, Cancelled",
    "rc1_timed_rows": "RC1 stage-time rows with an elapsed time",
    **{f"source_{source.lower()}": f"share with source {source}" for source in SOURCES},
    "start_order_stages": "stages with start list and split start times",
    "start_order_mean_spearman": "mean Spearman, start list vs actual start order",
    "start_order_share_ge_099": "share of those stages with Spearman >= 0.99",
    "stages_with_rc1_times": "stages with an RC1 elapsed time",
    "stages_without_start_times": "of those, no RC1 split start time",
    "driver_keys_with_several_ids": "driver_keys with more than one driver_id",
    "driver_ids_with_several_keys": "driver_ids with more than one driver_key",
    "cold_start_share": "share of RC1 starters without an earlier RC1 start",
}


def season_quality(
    events: pd.DataFrame,
    stages: pd.DataFrame,
    stage_times: pd.DataFrame,
    start_lists: pd.DataFrame,
    splits: pd.DataFrame,
    shakedown: pd.DataFrame,
    mode_a: pd.DataFrame,
) -> pd.DataFrame:
    """One row per calendar season with the columns of `QUALITY_COLUMNS`.

    The arguments are the stored tables of the same names (all events) and the concatenated mode A
    frames, which define the RC1 car set (`season`, `event_id`, `entry_id`, `driver_id`,
    `driver_key`, `start_date`, `best_shakedown_ms`).
    """
    seasons = sorted(int(season) for season in events["season"].unique())
    columns = {
        **_events_and_field(events, mode_a),
        **_start_lists(stages, start_lists),
        **_shakedown(mode_a, shakedown),
        **_surfaces(events),
        **_stages(stages),
        **_sources(stage_times, mode_a),
        **_start_order(stages, start_lists, splits, stage_times, mode_a),
        **_driver_identity(mode_a),
    }
    out = pd.DataFrame({"season": seasons})
    for name in QUALITY_COLUMNS:
        if name != "season":
            out[name] = columns[name].reindex(seasons).to_numpy()
    counts = [name for name, series in columns.items() if series.dtype.kind in "iu"]
    out[counts] = out[counts].fillna(0).astype("int64")
    return round_for_csv(out)


def _count(df: pd.DataFrame, by: str = "season") -> pd.Series:
    return df.groupby(by).size().astype("int64")


def _share(part: pd.Series, whole: pd.Series) -> pd.Series:
    """`part / whole` per season; a season without `whole` is `nan`."""
    whole = whole.where(whole > 0)
    return part.reindex(whole.index).fillna(0) / whole


def _blank(text: pd.Series) -> pd.Series:
    return text.isna() | (text.fillna("").str.strip() == "")


def _events_and_field(events: pd.DataFrame, mode_a: pd.DataFrame) -> dict[str, pd.Series]:
    with_data = events[events["has_data"].fillna(False).astype(bool)]
    starters = _count(mode_a)
    framed = mode_a.groupby("season")["event_id"].nunique()
    return {
        "events_listed": _count(events),
        "events_with_data": _count(with_data),
        "rc1_starters": starters,
        "mean_field_size": starters / framed,
    }


def _start_lists(stages: pd.DataFrame, start_lists: pd.DataFrame) -> dict[str, pd.Series]:
    legs = stages[["season", "event_id", "leg_id"]].drop_duplicates()
    listed = start_lists[["event_id", "leg_id"]].drop_duplicates().assign(_listed=True)
    legs = legs.merge(listed, on=["event_id", "leg_id"], how="left")
    missing = legs[legs["_listed"].isna()]
    return {
        "legs": _count(legs),
        "legs_without_start_list": _count(missing),
        "events_with_missing_start_list": missing.groupby("season")["event_id"].nunique(),
    }


def _shakedown(mode_a: pd.DataFrame, shakedown: pd.DataFrame) -> dict[str, pd.Series]:
    has_shakedown = mode_a["event_id"].isin(shakedown["event_id"])
    framed = mode_a[["season", "event_id"]].drop_duplicates()
    without = framed[~framed["event_id"].isin(shakedown["event_id"])]
    covered = mode_a[has_shakedown]
    return {
        "events_without_shakedown": _count(without),
        "shakedown_coverage": covered["best_shakedown_ms"]
        .notna()
        .groupby(covered["season"])
        .mean(),
    }


def _surfaces(events: pd.DataFrame) -> dict[str, pd.Series]:
    with_data = events[events["has_data"].fillna(False).astype(bool)]
    columns = {
        f"surface_{surface}": _count(with_data[with_data["surface"] == surface])
        for surface in SURFACES
    }
    columns["surface_missing"] = _count(with_data[with_data["surface"].isna()])
    filled = with_data["surface"].notna() & _blank(with_data["surface_raw"])
    columns["surface_filled_raw_blank"] = _count(with_data[filled])
    return columns


def _stages(stages: pd.DataFrame) -> dict[str, pd.Series]:
    planned = stages.groupby("season")["distance_km"].sum()
    interrupted = stages[stages["status"] == INTERRUPTED]
    cancelled = stages[stages["status"] == CANCELLED]
    return {
        "stages": _count(stages),
        "stages_interrupted": _count(interrupted),
        "stages_cancelled": _count(cancelled),
        "distance_share_interrupted": _share(
            interrupted.groupby("season")["distance_km"].sum(), planned
        ),
        "distance_share_cancelled": _share(
            cancelled.groupby("season")["distance_km"].sum(), planned
        ),
    }


def _rc1(df: pd.DataFrame, mode_a: pd.DataFrame) -> pd.DataFrame:
    """The rows of `df` (with `event_id` and `entry_id`) that belong to the RC1 car set."""
    return df.merge(mode_a[["event_id", "entry_id"]], on=["event_id", "entry_id"])


def _sources(stage_times: pd.DataFrame, mode_a: pd.DataFrame) -> dict[str, pd.Series]:
    timed = _rc1(stage_times, mode_a)
    timed = timed[timed["elapsed_ms"].notna()]
    total = _count(timed)
    columns = {"rc1_timed_rows": total}
    for source in SOURCES:
        columns[f"source_{source.lower()}"] = _share(
            _count(timed[timed["source"] == source]), total
        )
    return columns


def _start_order(
    stages: pd.DataFrame,
    start_lists: pd.DataFrame,
    splits: pd.DataFrame,
    stage_times: pd.DataFrame,
    mode_a: pd.DataFrame,
) -> dict[str, pd.Series]:
    started = _rc1(splits[splits["start_utc"].notna()], mode_a)
    actual = started.groupby(["season", "event_id", "stage_id", "entry_id"], as_index=False)[
        "start_utc"
    ].min()

    timed = _rc1(stage_times[stage_times["elapsed_ms"].notna()], mode_a)
    timed_stages = timed[["season", "event_id", "stage_id"]].drop_duplicates()
    with_starts = actual[["event_id", "stage_id"]].drop_duplicates().assign(_has_start=True)
    timed_stages = timed_stages.merge(with_starts, on=["event_id", "stage_id"], how="left")

    planned = stages[["event_id", "stage_id", "leg_id"]].merge(
        start_lists[["event_id", "leg_id", "entry_id", "start_order"]].dropna(),
        on=["event_id", "leg_id"],
    )
    both = actual.merge(planned, on=["event_id", "stage_id", "entry_id"])
    spearman = _stage_spearman(both)
    compared = spearman.dropna()
    seasons = compared.index.get_level_values("season")
    return {
        "start_order_stages": compared.groupby(seasons).size().astype("int64"),
        "start_order_mean_spearman": compared.groupby(seasons).mean(),
        "start_order_share_ge_099": (compared >= AGREEMENT_THRESHOLD).groupby(seasons).mean(),
        "stages_with_rc1_times": _count(timed_stages),
        "stages_without_start_times": _count(timed_stages[timed_stages["_has_start"].isna()]),
    }


def _stage_spearman(both: pd.DataFrame) -> pd.Series:
    """Per stage the Spearman between the start-list order and the actual start order.

    `both` has one row per car present in the start list and in the split start times. The ranks
    are taken within those cars, which renumbers away cars of other classes and cars missing from
    one side. A stage with fewer than two cars or a constant order has no Spearman (`nan`).
    """
    if both.empty:
        return pd.Series(
            dtype="float64",
            index=pd.MultiIndex.from_arrays([[], [], []], names=["season", "event_id", "stage_id"]),
        )
    keys = ["season", "event_id", "stage_id"]
    grouped = both.groupby(keys)
    ranks = pd.DataFrame(
        {
            "listed": grouped["start_order"].rank().astype("float64"),
            "actual": grouped["start_utc"].rank().astype("float64"),
        }
    ).join(both[keys])
    return ranks.groupby(keys).apply(lambda g: g["listed"].corr(g["actual"]), include_groups=False)


def _driver_identity(mode_a: pd.DataFrame) -> dict[str, pd.Series]:
    pairs = mode_a[["season", "driver_id", "driver_key"]].drop_duplicates()
    several_ids = pairs.groupby(["season", "driver_key"])["driver_id"].nunique() > 1
    several_keys = pairs.groupby(["season", "driver_id"])["driver_key"].nunique() > 1
    first = mode_a.groupby("driver_key")["start_date"].transform("min")
    cold = (mode_a["start_date"] == first).groupby(mode_a["season"]).mean()
    return {
        "driver_keys_with_several_ids": several_ids.groupby("season").sum().astype("int64"),
        "driver_ids_with_several_keys": several_keys.groupby("season").sum().astype("int64"),
        "cold_start_share": cold,
    }
