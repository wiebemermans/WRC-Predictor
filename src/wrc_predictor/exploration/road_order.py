"""Item 3 of the exploration: does the road position matter for the pace on a stage?

Road order is almost a function of the standing: the first full day starts in championship order
and later days in reverse overall order. A raw correlation of road position and pace therefore
mostly measures driver strength. The analysis compares each driver with himself and each stage
with itself instead (a two-way within design); it is a contrast, not a causal estimate. Leaders
who conserve their lead on a last day while starting last work against a "clean road is faster"
effect.

**Road position** of an RC1 car on a stage: 1..n by the earliest `splits.start_utc` of the car on
that stage; if the stage has no split start times, by the start order of the stage's leg
(`start_lists`), restricted to the RC1 cars with a stage-time row on the stage. The cars are
renumbered within the RC1 cars that have a position (cars of other classes disappear).
`road_source` says which source was used (`splits` or `start_list`).

**Pace** is `pace_pct = 100 * (elapsed / fastest RC1 Default time on the stage - 1)`: the percentage
behind the stage winner. Only `Default` times count.

**Sample.** Every timed RC1 car-stage is in one of the groups `REASONS` or `used`, the first reason
that applies, in this order: `not_default` (Notional, Assessed or Rally2 time), `interrupted`
(stage status), `stage_type` (Power Stage, super special, head-to-head), `after_out` (the car
missed a stage before: `stages_missed > 0` at that cut-off), `no_road_position`, `incident`
(`pace_pct` above `INCIDENT_PCT`), `single_day` (the car keeps fewer than `MIN_LEGS` legs with
analysed stages in the event, so driver and day cannot be told apart).

**Day types** (`road_rules`): per event and leg, the road order of the first normal special stage
of the leg (`stage_type` `SpecialStage`, in driving order; a leg without one uses its first stage
with positions, and `leg_road_rules` says which type it used) is correlated (Spearman, over the RC1
cars present) with the championship rank before the event and with the overall position after the
previous leg. A leg is `reversed` if the second correlation is at most `REVERSED_MAX`, else
`seeded` if the first is at least `SEEDED_MIN`, else `other`. An event whose championship rank is
only a fallback (no earlier event in the same or the previous season and no entry list order, see
`pre_event.championship_informative`) has no championship correlation; its legs are `unknown`
unless they are `reversed`.

**Effect** (`road_effect`): the pace of each analysed car-stage minus the driver-in-event mean and
the stage mean (alternating demeaning). Residuals are in percentage points: positive is slower
than the driver's and the stage's average. Road groups: `first 3` (position at most 3), `last 3`
(position at least n - 2, and above 3) and `middle`. Next to it the raw relation: the per-stage
Spearman between road position (1 = first on the road) and `pace_pct`; positive means cars that
start later are slower, negative that they are faster. Intervals resample events.

**Stage noise** (`stage_noise`): the standard deviation of the residuals (plain, with n - 1; the
demeaning removes some degrees of freedom, so it is slightly low), per surface, per stage length
class and both, plus the sample bookkeeping.
"""

import numpy as np
import pandas as pd

from wrc_predictor.exploration.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    add_all_group,
    grouped_rates,
)

EXCLUDED_STAGE_TYPES = ("PowerStage", "SuperSpecialStage", "HeadToHeadSuperSpecialStage")
INCIDENT_PCT = 10.0
MIN_LEGS = 2
MIN_STAGE_CARS = 3  # a stage needs this many cars for a Spearman
SEEDED_MIN = 0.8
REVERSED_MAX = -0.8
DAY_TYPES = ("seeded", "reversed", "other", "unknown")
REASONS = (
    "not_default",
    "interrupted",
    "stage_type",
    "after_out",
    "no_road_position",
    "incident",
    "single_day",
)
NORMAL_STAGE_TYPE = "SpecialStage"
USED = "used"
ROAD_GROUPS = ("first 3", "middle", "last 3")
LENGTH_EDGES_KM = (10.0, 20.0)
LENGTH_LABELS = ("<10 km", "10-20 km", ">=20 km")
DEMEAN_TOLERANCE = 1e-9
DEMEAN_MAX_ITERATIONS = 100
UNKNOWN = "unknown"

LEG_KINDS = ("special", "super_special_only")
ROAD_RULES_COLUMNS = (
    "season",
    "leg_order",
    "leg_kind",
    "legs",
    "mean_spearman_championship",
    "mean_spearman_previous",
    "share_seeded",
    "share_reversed",
    "share_other",
    "share_unknown",
)
EFFECT_COLUMNS = (
    "measure",
    "surface",
    "day_type",
    "road_group",
    "observations",
    "events",
    "mean",
    "ci_low",
    "ci_high",
    "small",
)
NOISE_COLUMNS = (
    "dimension",
    "group",
    "subgroup",
    "car_stages",
    "stages",
    "events",
    "residual_sd",
)


def road_positions(
    stages: pd.DataFrame,
    stage_times: pd.DataFrame,
    splits: pd.DataFrame,
    start_lists: pd.DataFrame,
    car_set: pd.DataFrame,
) -> pd.DataFrame:
    """The road position of every RC1 car on every stage that has one, see the module doc.

    `car_set` has the `event_id` and `entry_id` of the RC1 cars. Returns `event_id`, `stage_id`,
    `entry_id`, `road_position`, `road_source` and `road_n` (cars with a position on the stage).
    """
    cars = car_set[["event_id", "entry_id"]].drop_duplicates()
    started = splits[splits["start_utc"].notna()].merge(cars, on=["event_id", "entry_id"])
    key = ["event_id", "stage_id"]
    first = started.groupby([*key, "entry_id"], as_index=False)["start_utc"].min()
    first = first.sort_values([*key, "start_utc", "entry_id"], kind="stable")
    first["road_position"] = first.groupby(key).cumcount() + 1
    first["road_source"] = "splits"

    with_splits = first[key].drop_duplicates().assign(_split=True)
    planned = stages[[*key, "leg_id"]].merge(with_splits, on=key, how="left")
    planned = planned[planned["_split"].isna()].drop(columns="_split")
    on_stage = stage_times.merge(cars, on=["event_id", "entry_id"])[
        [*key, "entry_id"]
    ].drop_duplicates()
    lists = start_lists[["event_id", "leg_id", "entry_id", "start_order"]].dropna(
        subset=["start_order"]
    )
    fallback = planned.merge(lists, on=["event_id", "leg_id"]).merge(
        on_stage, on=[*key, "entry_id"]
    )
    fallback = fallback.sort_values([*key, "start_order", "entry_id"], kind="stable")
    fallback["road_position"] = fallback.groupby(key).cumcount() + 1
    fallback["road_source"] = "start_list"

    columns = [*key, "entry_id", "road_position", "road_source"]
    road = pd.concat([first[columns], fallback[columns]], ignore_index=True)
    road["road_n"] = road.groupby(key)["entry_id"].transform("size")
    return road.sort_values([*key, "road_position"]).reset_index(drop=True)


def leg_road_rules(
    road: pd.DataFrame,
    stages: pd.DataFrame,
    cutoffs: pd.DataFrame,
    championship: pd.DataFrame,
    informative: pd.Series,
) -> pd.DataFrame:
    """One row per event and leg: the two correlations and the day type (see the module doc).

    `championship` has `event_id`, `entry_id` and `predicted_rank` (the championship baseline),
    `informative` is a bool per `event_id` (`pre_event.championship_informative`), `cutoffs` the
    cut-off frames. Columns: `season`, `event_id`, `leg_order`, `stage_number` and `stage_type` (the
    stage whose road order is used), `leg_kind` (`special` if the leg has a normal special stage
    with positions, else `super_special_only`: only super specials, head-to-heads or a Power
    Stage), `cars`, `spearman_championship`, `spearman_previous` (missing on the first leg),
    `championship_informative` and `day_type`.
    """
    info = stages[["event_id", "stage_id", "number", "leg_order", "stage_type"]]
    positioned = road.merge(info, on=["event_id", "stage_id"])
    leg = ["event_id", "leg_order"]
    normal = positioned[positioned["stage_type"] == NORMAL_STAGE_TYPE]
    any_first = positioned.groupby(leg)["number"].min()
    chosen = normal.groupby(leg)["number"].min().reindex(any_first.index).fillna(any_first)
    wanted = positioned.set_index(leg).index.map(chosen)
    first = positioned[positioned["number"].to_numpy() == np.asarray(wanted)]
    first = first.merge(championship[["event_id", "entry_id", "predicted_rank"]], how="left")

    # The overall position after the last cut-off before each leg.
    legs = first[["event_id", "leg_order"]].drop_duplicates()
    done = cutoffs.merge(
        info.drop(columns="stage_type").rename(
            columns={"number": "stage_number", "leg_order": "stage_leg"}
        ),
        on=["event_id", "stage_number"],
    )
    before = legs.merge(
        done[["event_id", "stage_index", "stage_leg"]].drop_duplicates(), on="event_id"
    )
    before = before[before["stage_leg"] < before["leg_order"]]
    last_index = before.groupby(["event_id", "leg_order"], as_index=False)["stage_index"].max()
    standing = last_index.merge(
        cutoffs[["event_id", "stage_index", "entry_id", "current_position"]],
        on=["event_id", "stage_index"],
    )
    first = first.merge(
        standing[["event_id", "leg_order", "entry_id", "current_position"]],
        on=["event_id", "leg_order", "entry_id"],
        how="left",
    )

    normal_legs = set(normal.groupby(leg).size().index)
    rows = []
    for (event_id, leg_order), part in first.groupby(["event_id", "leg_order"], sort=True):
        rows.append(
            {
                "event_id": event_id,
                "leg_order": leg_order,
                "stage_number": part["number"].iloc[0],
                "stage_type": part["stage_type"].iloc[0],
                "leg_kind": LEG_KINDS[0] if (event_id, leg_order) in normal_legs else LEG_KINDS[1],
                "cars": len(part),
                "spearman_championship": _spearman(part, "predicted_rank"),
                "spearman_previous": _spearman(part, "current_position"),
            }
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "leg_order",
            "stage_number",
            "stage_type",
            "leg_kind",
            "cars",
            "spearman_championship",
            "spearman_previous",
        ],
    )
    seasons = cutoffs.drop_duplicates("event_id").set_index("event_id")["season"]
    table.insert(0, "season", table["event_id"].map(seasons).astype("int64"))
    table["championship_informative"] = table["event_id"].map(informative).astype(bool)
    table.loc[~table["championship_informative"], "spearman_championship"] = np.nan
    table["day_type"] = [
        day_type(previous, champ, bool(known))
        for previous, champ, known in zip(
            table["spearman_previous"],
            table["spearman_championship"],
            table["championship_informative"],
            strict=True,
        )
    ]
    return table


def _spearman(part: pd.DataFrame, column: str) -> float:
    """Spearman of the road position with `column` over the cars that have both values."""
    both = part[["road_position", column]].dropna()
    if len(both) < MIN_STAGE_CARS:
        return float("nan")
    return float(both["road_position"].corr(both[column].astype("float64"), method="spearman"))


def day_type(previous: float, championship: float, informative: bool) -> str:
    """`reversed`, `seeded`, `other` or `unknown` from the two Spearman correlations."""
    if not np.isnan(previous) and previous <= REVERSED_MAX:
        return "reversed"
    if not informative or np.isnan(championship):
        return UNKNOWN
    return "seeded" if championship >= SEEDED_MIN else "other"


def road_rules(legs: pd.DataFrame) -> pd.DataFrame:
    """The day types per season, leg and leg kind (and `all` of each): `ROAD_RULES_COLUMNS`.

    `legs` is `leg_road_rules`. `season`, `leg_order` and `leg_kind` are text, with `all` for the
    totals; `leg_kind` is `special` (the leg has a normal special stage, which sets its road order)
    or `super_special_only` (a leg of super specials, head-to-heads or a Power Stage only, whose
    start order is often not the day's seeding). Means skip missing correlations; shares are of the
    legs in the row.
    """
    keys = ["season", "leg_order", "leg_kind"]
    both = legs.astype({"season": "object", "leg_order": "object"})
    for key in keys:
        both = add_all_group(both, key)
    rows = []
    for group, part in both.groupby(keys, sort=False):
        row = {
            **{key: str(value) for key, value in zip(keys, group, strict=True)},
            "legs": len(part),
            "mean_spearman_championship": part["spearman_championship"].mean(),
            "mean_spearman_previous": part["spearman_previous"].mean(),
        }
        for kind in DAY_TYPES:
            row[f"share_{kind}"] = float((part["day_type"] == kind).mean())
        rows.append(row)
    out = pd.DataFrame(rows, columns=list(ROAD_RULES_COLUMNS))
    order = out[keys].apply(lambda column: column.map(lambda text: (text == "all", text)))
    return out.iloc[order.apply(tuple, axis=1).argsort(kind="stable")].reset_index(drop=True)


def road_sample(
    stages: pd.DataFrame,
    stage_times: pd.DataFrame,
    road: pd.DataFrame,
    cutoffs: pd.DataFrame,
    events: pd.DataFrame,
    legs: pd.DataFrame,
) -> pd.DataFrame:
    """Every timed RC1 car-stage with `reason` (a group of `REASONS` or `used`), see the module doc.

    `legs` is `leg_road_rules` (for the `day_type`). Columns: the ids, `stage_number`, `leg_order`,
    `distance_km`, `surface`, `day_type`, `road_position`, `road_n`, `pace_pct` (for `Default`
    times) and `reason`.
    """
    car_set = cutoffs[["event_id", "entry_id"]].drop_duplicates()
    timed = stage_times.merge(car_set, on=["event_id", "entry_id"])
    timed = timed[timed["elapsed_ms"].notna()]
    info = stages[
        ["event_id", "stage_id", "number", "stage_type", "status", "distance_km", "leg_order"]
    ].rename(columns={"number": "stage_number", "status": "stage_status"})
    rows = timed[["season", "event_id", "stage_id", "entry_id", "elapsed_ms", "source"]].merge(
        info, on=["event_id", "stage_id"]
    )
    rows = rows.merge(
        road[["event_id", "stage_id", "entry_id", "road_position", "road_n"]],
        on=["event_id", "stage_id", "entry_id"],
        how="left",
    )
    missed = cutoffs[["event_id", "entry_id", "stage_number", "stages_missed"]]
    rows = rows.merge(missed, on=["event_id", "entry_id", "stage_number"], how="left")
    if rows["stages_missed"].isna().any():
        raise ValueError("Some timed RC1 car-stages have no cut-off frame")

    default = rows["source"] == "Default"
    stage = ["event_id", "stage_id"]
    fastest = rows[default].groupby(stage)["elapsed_ms"].min().rename("fastest_ms")
    rows = rows.merge(fastest, on=stage, how="left")
    default = rows["source"] == "Default"
    elapsed = rows["elapsed_ms"].astype("float64")
    best = rows["fastest_ms"].astype("float64")
    rows["pace_pct"] = (100 * (elapsed / best - 1)).where(default)
    rows["surface"] = rows["event_id"].map(events.set_index("event_id")["surface"])
    rows["surface"] = rows["surface"].astype("object").where(rows["surface"].notna(), UNKNOWN)
    rows = rows.merge(
        legs[["event_id", "leg_order", "day_type"]], on=["event_id", "leg_order"], how="left"
    )
    rows["day_type"] = rows["day_type"].astype("object").fillna(UNKNOWN)

    conditions = [
        ~default,
        rows["stage_status"] == "Interrupted",
        rows["stage_type"].isin(EXCLUDED_STAGE_TYPES),
        rows["stages_missed"] > 0,
        rows["road_position"].isna(),
        rows["pace_pct"] > INCIDENT_PCT,
    ]
    rows["reason"] = np.select(conditions, list(REASONS[:-1]), default=USED)
    kept = rows[rows["reason"] == USED]
    days = kept.groupby(["event_id", "entry_id"])["leg_order"].transform("nunique")
    rows.loc[kept.index[days < MIN_LEGS], "reason"] = "single_day"
    columns = [
        "season",
        "event_id",
        "stage_id",
        "entry_id",
        "stage_number",
        "leg_order",
        "distance_km",
        "surface",
        "day_type",
        "road_position",
        "road_n",
        "pace_pct",
        "reason",
    ]
    return rows[columns].reset_index(drop=True)


def demean(values: pd.Series, *groupings: pd.Series) -> pd.Series:
    """Alternating demeaning: subtract the mean per group of each grouping in turn until stable.

    Stops when the largest change in a round is below `DEMEAN_TOLERANCE` or after
    `DEMEAN_MAX_ITERATIONS` rounds.
    """
    residual = values.astype("float64")
    for _ in range(DEMEAN_MAX_ITERATIONS):
        before = residual
        for grouping in groupings:
            residual = residual - residual.groupby(grouping).transform("mean")
        if (residual - before).abs().max() < DEMEAN_TOLERANCE:
            break
    return residual


def analysed(sample: pd.DataFrame) -> pd.DataFrame:
    """The used car-stages with `residual` (demeaned `pace_pct`) and `road_group`."""
    used = sample[sample["reason"] == USED].copy()
    used["residual"] = demean(
        used["pace_pct"],
        used["event_id"].astype(str) + "/" + used["entry_id"].astype(str),
        used["event_id"].astype(str) + "/" + used["stage_id"].astype(str),
    )
    position, size = used["road_position"], used["road_n"]
    used["road_group"] = np.select(
        [position <= 3, position >= size - 2], [ROAD_GROUPS[0], ROAD_GROUPS[2]], ROAD_GROUPS[1]
    )
    return used.reset_index(drop=True)


def _sorted_effect(table: pd.DataFrame) -> pd.DataFrame:
    def rank(column: pd.Series) -> pd.Series:
        if column.name == "measure":
            return column.map({"residual_pct": 0, "raw_spearman": 1})
        if column.name == "road_group":
            return column.map({"": 0, **{g: i + 1 for i, g in enumerate(ROAD_GROUPS)}})
        return column.map(lambda value: (value != "all", value))

    keys = ["measure", "surface", "day_type", "road_group"]
    return table.sort_values(keys, key=rank, kind="stable").reset_index(drop=True)


def road_effect(
    used: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """The residual by road group and the raw Spearman, per surface and day type: `EFFECT_COLUMNS`.

    `used` is `analysed`. Measures: `residual_pct` (mean residual per road group, observations are
    car-stages) and `raw_spearman` (mean per-stage Spearman of road position and pace, observations
    are stages with at least `MIN_STAGE_CARS` cars; `road_group` is empty). `surface` and
    `day_type` also have the total `all`. Intervals resample events.
    """
    options = {"resamples": resamples, "seed": seed}
    keys = ["surface", "day_type"]

    def with_totals(frame: pd.DataFrame) -> pd.DataFrame:
        return add_all_group(add_all_group(frame, "surface"), "day_type")

    residuals = grouped_rates(
        with_totals(used), [*keys, "road_group"], "residual", **options
    ).assign(measure="residual_pct")
    stage_rho = used.groupby(["event_id", "stage_id"]).agg(
        surface=("surface", "first"),
        day_type=("day_type", "first"),
        cars=("entry_id", "size"),
    )
    stage_rho["rho"] = _stage_correlations(used)
    stage_rho = stage_rho[stage_rho["cars"] >= MIN_STAGE_CARS].dropna(subset=["rho"])
    stage_rho = stage_rho.reset_index()
    raw = grouped_rates(with_totals(stage_rho), keys, "rho", **options).assign(
        measure="raw_spearman", road_group=""
    )
    out = pd.concat([residuals, raw], ignore_index=True).rename(columns={"rate": "mean"})
    return _sorted_effect(out[list(EFFECT_COLUMNS)])


def _stage_correlations(used: pd.DataFrame) -> pd.Series:
    """Per stage the Spearman of road position and pace over the analysed cars.

    The result is indexed by `event_id` and `stage_id` (stage ids are only unique per event).
    """
    stage = ["event_id", "stage_id"]
    if used.empty:
        return pd.Series(dtype="float64", index=pd.MultiIndex.from_arrays([[], []], names=stage))
    ranks = pd.DataFrame(
        {
            "event_id": used["event_id"],
            "stage_id": used["stage_id"],
            "position": used["road_position"],
            "pace": used["pace_pct"],
        }
    )
    ranks["position"] = ranks.groupby(stage)["position"].rank()
    ranks["pace"] = ranks.groupby(stage)["pace"].rank()
    return ranks.groupby(stage).apply(lambda g: g["position"].corr(g["pace"]), include_groups=False)


def stage_noise(sample: pd.DataFrame, used: pd.DataFrame) -> pd.DataFrame:
    """The spread of the residuals and the sample bookkeeping, long: `NOISE_COLUMNS`.

    `sample` is `road_sample`, `used` is `analysed`. `dimension` is `surface`, `length_class` or
    `surface_by_length` (`group` the surface, `subgroup` the length class) with `car_stages`,
    `stages`, `events` and `residual_sd`; and `sample` (`group` the surface or `all`, `subgroup`
    `timed`, one of `REASONS` or `used`) with only `car_stages`.
    """
    used = used.assign(
        length_class=pd.cut(
            used["distance_km"],
            [-np.inf, *LENGTH_EDGES_KM, np.inf],
            labels=LENGTH_LABELS,
            right=False,
        ).astype("object")
    )
    rows = []

    def add(dimension: str, group: str, subgroup: str, part: pd.DataFrame) -> None:
        rows.append(
            {
                "dimension": dimension,
                "group": group,
                "subgroup": subgroup,
                "car_stages": len(part),
                "stages": len(part[["event_id", "stage_id"]].drop_duplicates()),
                "events": part["event_id"].nunique(),
                "residual_sd": part["residual"].std(ddof=1),
            }
        )

    add("surface", "all", "", used)
    for surface, part in used.groupby("surface"):
        add("surface", surface, "", part)
    for label in LENGTH_LABELS:
        add("length_class", label, "", used[used["length_class"] == label])
    for surface, part in used.groupby("surface"):
        for label in LENGTH_LABELS:
            add("surface_by_length", surface, label, part[part["length_class"] == label])
    noise = pd.DataFrame(rows, columns=list(NOISE_COLUMNS))
    noise = noise[noise["car_stages"] > 0]

    counts = []
    for surface, part in add_all_group(sample, "surface").groupby("surface"):
        counts.append(_bookkeeping(surface, part))
    return pd.concat([noise, *counts], ignore_index=True)


def _bookkeeping(surface: str, part: pd.DataFrame) -> pd.DataFrame:
    reasons = part["reason"].value_counts()
    values = {"timed": len(part), **{r: int(reasons.get(r, 0)) for r in (*REASONS, USED)}}
    return pd.DataFrame(
        {
            "dimension": "sample",
            "group": surface,
            "subgroup": list(values),
            "car_stages": list(values.values()),
        },
        columns=list(NOISE_COLUMNS),
    )
