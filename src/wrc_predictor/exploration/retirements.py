"""Item 5 of the exploration: retirements, from the final replay state of every car.

One row per car and event (the car set of the frames, validation seasons only). Three outcomes,
all from the last cut-off frame of the event:

- `not_classified`: the car is not in the final results (also cars that rejoined but were not
  classified).
- `out_at_end`: the car is not running at the last cut-off.
- `ever_out`: the car missed at least one stage (`stages_missed > 0`); this includes cars that
  rejoined.

`rejoined` marks the cars that are running at the end after missing a stage. Eras are 2018-2021
(WRC cars) and 2022-2023 (Rally1, hybrid): the comparison has two points, so it makes no trend
claim. Unknown surface, manufacturer or rally key is its own group `unknown`.

Beyond the rates: a dispersion check (are rates per event, driver, surface, ... more spread than
binomial noise?), persistence (does a driver's going out at one event predict the next, and
split-half reliability per driver), the hazard of going out per 100 km at risk, and what happens
to a car after it went out (rejoin). A car is at risk on the stage of a cut-off if it was running
after the previous cut-off (every car for the first); an exit is at risk and not running after the
cut-off; a rejoined car is at risk again and can exit again. Stages between two cut-offs without
times were cancelled and are not driven, so they add no distance.
"""

import logging

import numpy as np
import pandas as pd

from wrc_predictor.exploration.leader import QUARTER_EDGES_PCT, QUARTER_LABELS, distance_group
from wrc_predictor.exploration.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    add_all_group,
    bootstrap_correlation,
    bootstrap_ratio,
    dispersion_check,
    grouped_rates,
    is_small,
    wide_rates,
)

log = logging.getLogger(__name__)

OUTCOMES = ("not_classified", "out_at_end", "ever_out")
ERAS = ((2018, 2021, "2018-2021"), (2022, 2023, "2022-2023"))
UNKNOWN = "unknown"
MIN_DRIVER_STARTS = 20  # drivers listed in `retirement_rates`
MIN_DISPERSION_STARTS = 10  # drivers in the dispersion check
MIN_SPLIT_HALF_STARTS = 12  # drivers in the split-half reliability
DISPERSION_DIMENSIONS = ("event", "season", "surface", "manufacturer", "rally_key", "driver")
DISPERSION_OUTCOMES = ("ever_out", "out_at_end")

RATE_COLUMNS = ("dimension", "group", "outcome")
PREVIOUS_GROUPS = ("out before", "clean before")
HAZARD_COLUMNS = (
    "dimension",
    "group",
    "events",
    "exits",
    "car_stages_at_risk",
    "km_at_risk",
    "exits_per_100km",
    "ci_low",
    "ci_high",
    "exits_per_car_stage",
    "small",
)
REJOIN_OUTCOMES = ("rejoins_same_leg", "rejoins_later_leg", "never_rejoins", "classified_end")


def era_of(season: int) -> str:
    """The era label of a season; a season outside `ERAS` raises a `ValueError`."""
    for first, last, label in ERAS:
        if first <= season <= last:
            return label
    raise ValueError(f"Season {season} is in no era of {[label for *_, label in ERAS]}")


def car_outcomes(
    cutoffs: pd.DataFrame, events: pd.DataFrame, entries: pd.DataFrame
) -> pd.DataFrame:
    """One row per car and event with the three outcomes (0/1), `rejoined` and the groupings.

    `cutoffs` are the concatenated cut-off frames, `events` the calendar (surface) and `entries`
    the entries table (manufacturer). A season outside `ERAS` raises a `ValueError`.
    """
    final = cutoffs[
        cutoffs["stage_index"] == cutoffs.groupby("event_id")["stage_index"].transform("max")
    ]
    cars = final[
        ["season", "event_id", "start_date", "rally_key", "entry_id", "driver_key"]
    ].reset_index(drop=True)
    cars["era"] = [era_of(int(season)) for season in cars["season"]]
    cars["not_classified"] = (~final["classified"].astype(bool)).astype("int64").to_numpy()
    cars["out_at_end"] = (~final["running"].astype(bool)).astype("int64").to_numpy()
    cars["ever_out"] = (final["stages_missed"] > 0).astype("int64").to_numpy()
    cars["rejoined"] = final["rejoined"].astype(bool).astype("int64").to_numpy()
    surface = events.set_index("event_id")["surface"]
    cars["surface"] = cars["event_id"].map(surface)
    manufacturer = entries.drop_duplicates(["event_id", "entry_id"]).set_index(
        ["event_id", "entry_id"]
    )["manufacturer"]
    cars["manufacturer"] = manufacturer.reindex(
        pd.MultiIndex.from_frame(cars[["event_id", "entry_id"]])
    ).to_numpy()
    for column in ("rally_key", "surface", "manufacturer"):
        cars[column] = cars[column].astype("object").where(cars[column].notna(), UNKNOWN)
    return cars.sort_values(["event_id", "entry_id"]).reset_index(drop=True)


def _with_previous(cars: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Per car the group `out before` / `clean before` from the driver's previous event."""
    ordered = cars.sort_values(["driver_key", "start_date", "event_id"], kind="stable")
    previous = ordered.groupby("driver_key")[outcome].shift(1)
    ordered = ordered.assign(group=np.where(previous == 1, *PREVIOUS_GROUPS))
    return ordered[previous.notna()]


def _frequent(cars: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """The cars of drivers (by `driver_key`) with at least `minimum` starts."""
    starts = cars.groupby("driver_key")["event_id"].transform("size")
    return cars[starts >= minimum]


def retirement_rates(
    cars: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Rates of the three outcomes in long format: `RATE_COLUMNS` plus the grouped-rate columns.

    Dimensions: `all`, `season`, `era`, `surface`, `manufacturer`, `rally_key`, `driver` (at
    least `MIN_DRIVER_STARTS` starts) and `previous_event` (the driver's previous event in the
    window: `out before` or `clean before` for the same outcome; a driver's first event has no
    group and is left out). The intervals resample events.
    """
    drivers = _frequent(cars, MIN_DRIVER_STARTS)
    groups = {
        "all": lambda outcome: cars.assign(group="all"),
        "season": lambda outcome: cars.assign(group=cars["season"].astype(str)),
        "era": lambda outcome: cars.assign(group=cars["era"]),
        "surface": lambda outcome: cars.assign(group=cars["surface"]),
        "manufacturer": lambda outcome: cars.assign(group=cars["manufacturer"]),
        "rally_key": lambda outcome: cars.assign(group=cars["rally_key"]),
        "driver": lambda outcome: drivers.assign(group=drivers["driver_key"]),
        "previous_event": lambda outcome: _with_previous(cars, outcome),
    }
    parts = []
    for dimension, frame_for in groups.items():
        for outcome in OUTCOMES:
            rates = grouped_rates(
                frame_for(outcome), "group", outcome, resamples=resamples, seed=seed
            )
            rates.insert(1, "outcome", outcome)
            rates.insert(0, "dimension", dimension)
            parts.append(rates)
    return pd.concat(parts, ignore_index=True)


def retirement_dispersion(
    cars: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Per dimension and outcome: do the group rates differ more than binomial noise explains?

    One `dispersion_check` per dimension of `DISPERSION_DIMENSIONS` (`driver`: at least
    `MIN_DISPERSION_STARTS` starts) and outcome of `DISPERSION_OUTCOMES`, with the columns
    `dimension`, `outcome`, `groups`, `observations`, `observed_sd`, `expected_sd`, `statistic`
    and `p_value`. A dimension with fewer than two groups is skipped with a warning.
    """
    frequent = _frequent(cars, MIN_DISPERSION_STARTS)
    rows = []
    for dimension in DISPERSION_DIMENSIONS:
        if dimension == "driver":
            data = frequent.assign(group=frequent["driver_key"])
        else:
            data = cars.assign(group=cars["event_id" if dimension == "event" else dimension])
        if data["group"].nunique() < 2:
            log.warning("Dispersion of %s skipped: fewer than two groups", dimension)
            continue
        for outcome in DISPERSION_OUTCOMES:
            check = dispersion_check(data, "group", outcome, resamples=resamples, seed=seed)
            rows.append({"dimension": dimension, "outcome": outcome, **check})
    columns = [
        "dimension",
        "outcome",
        "groups",
        "observations",
        "observed_sd",
        "expected_sd",
        "statistic",
        "p_value",
    ]
    return pd.DataFrame(rows, columns=columns)


def retirement_persistence(
    cars: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Split-half reliability per outcome: is a driver's tendency to go out stable?

    Drivers (by `driver_key`) with at least `MIN_SPLIT_HALF_STARTS` starts; their events in date
    order are split alternately (1st, 3rd, ... against 2nd, 4th, ...). `r` is the Pearson
    correlation of the two half rates across drivers, with an interval from resampling drivers.
    Columns: `outcome`, `drivers`, `r`, `ci_low`, `ci_high`; fewer than two drivers give `nan`.
    """
    drivers = _frequent(cars, MIN_SPLIT_HALF_STARTS).sort_values(
        ["driver_key", "start_date", "event_id"], kind="stable"
    )
    half = drivers.groupby("driver_key").cumcount() % 2
    rows = []
    for outcome in OUTCOMES:
        rates = drivers.groupby([drivers["driver_key"], half])[outcome].mean().unstack()
        count = len(rates)
        if count < 2:
            log.warning("Split-half of %s skipped: %d drivers", outcome, count)
            r = low = high = float("nan")
        else:
            r, low, high = bootstrap_correlation(rates[0], rates[1], resamples=resamples, seed=seed)
        rows.append({"outcome": outcome, "drivers": count, "r": r, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows, columns=["outcome", "drivers", "r", "ci_low", "ci_high"])


def car_stage_steps(cutoffs: pd.DataFrame, stages: pd.DataFrame) -> pd.DataFrame:
    """One row per car and cut-off with the exit bookkeeping, sorted by event, car and stage.

    Columns: the ids, `stage_index`, `stage_number`, `distance_share`, `running`, `at_risk` (the
    car was running after the previous cut-off; every car at the first), `exit` (at risk and not
    running now), `km` (the stage's distance if at risk, else 0), `leg_order` of the stage,
    `next_run_leg` (the leg of the car's first later running cut-off, missing if it never runs
    again), `classified`, `final_rank` and `field_size`. Stage numbers must be unique per event.
    """
    if stages.duplicated(["event_id", "number"]).any():
        raise ValueError("Stage numbers are not unique within an event")
    info = stages[["event_id", "number", "distance_km", "leg_order"]]
    steps = cutoffs.merge(
        info, left_on=["event_id", "stage_number"], right_on=["event_id", "number"], how="left"
    )
    if steps["distance_km"].isna().any():
        raise ValueError("Some cut-offs have no stage in the stages table")
    steps = steps.sort_values(["event_id", "entry_id", "stage_index"], kind="stable")
    steps["running"] = steps["running"].astype(bool)
    car = [steps["event_id"], steps["entry_id"]]
    steps["at_risk"] = steps["running"].groupby(car).shift(1, fill_value=True).astype(bool)
    steps["exit"] = steps["at_risk"] & ~steps["running"]
    steps["km"] = steps["distance_km"].where(steps["at_risk"], 0.0)
    legs = steps["leg_order"].where(steps["running"])
    later = legs.groupby(car).shift(-1)
    steps["next_run_leg"] = later.groupby(car).bfill()
    steps["field_size"] = steps.groupby("event_id")["entry_id"].transform("nunique")
    columns = [
        "season",
        "event_id",
        "entry_id",
        "stage_index",
        "stage_number",
        "distance_share",
        "running",
        "at_risk",
        "exit",
        "km",
        "leg_order",
        "next_run_leg",
        "classified",
        "final_rank",
        "field_size",
    ]
    return steps[columns].reset_index(drop=True)


def retirement_hazard(
    steps: pd.DataFrame,
    cars: pd.DataFrame,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """The chance of going out per 100 km at risk, for `all`, per `surface` and per `era`.

    `steps` come from `car_stage_steps`, `cars` from `car_outcomes` (the surface and era of each
    event). Columns: `HAZARD_COLUMNS`: `exits`, `car_stages_at_risk`, `km_at_risk`,
    `exits_per_100km` with an event-bootstrap interval (ratio of the per-event sums), and
    `exits_per_car_stage`. `small` uses the car-stages as observations.
    """
    per_event = steps.groupby("event_id").agg(
        exits=("exit", "sum"), car_stages=("at_risk", "sum"), km=("km", "sum")
    )
    attributes = cars.drop_duplicates("event_id").set_index("event_id")[["surface", "era"]]
    per_event = per_event.join(attributes).assign(all="all")
    rows = []
    for dimension in ("all", "surface", "era"):
        for group, part in per_event.groupby(dimension, sort=True):
            exits, stages_at_risk, km = (
                int(part["exits"].sum()),
                int(part["car_stages"].sum()),
                part["km"].sum(),
            )
            low, high = bootstrap_ratio(part["exits"], part["km"], resamples=resamples, seed=seed)
            rows.append(
                {
                    "dimension": dimension,
                    "group": group,
                    "events": len(part),
                    "exits": exits,
                    "car_stages_at_risk": stages_at_risk,
                    "km_at_risk": km,
                    "exits_per_100km": 100 * exits / km if km > 0 else float("nan"),
                    "ci_low": 100 * low,
                    "ci_high": 100 * high,
                    "exits_per_car_stage": exits / stages_at_risk
                    if stages_at_risk
                    else float("nan"),
                    "small": is_small(len(part), stages_at_risk),
                }
            )
    return pd.DataFrame(rows, columns=list(HAZARD_COLUMNS))


def rejoin(
    steps: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """What happens after a car goes out: one row per distance quarter of the exit, and `all`.

    The unit is an exit (a car out after a cut-off it was at risk at); `distance_share` is the
    share driven after the exit stage. Outcomes (`REJOIN_OUTCOMES`), each as `{outcome}_rate`
    with `_ci_low` and `_ci_high` over events: `rejoins_same_leg` and `rejoins_later_leg` (by the
    leg of the car's first later running cut-off), `never_rejoins`, `classified_end`. Further
    columns: `group`, `observations` (exits), `events`, `small`, `classified_rejoiners` and the
    mean and median of `final_rank / field_size` of those (a rank share near 1 is the back).
    """
    exits = steps[steps["exit"]]
    leg, next_leg = exits["leg_order"], exits["next_run_leg"]
    exits = exits.assign(
        group=distance_group(exits["distance_share"], QUARTER_EDGES_PCT, QUARTER_LABELS),
        rejoins_same_leg=(next_leg == leg).astype("int64"),
        rejoins_later_leg=(next_leg > leg).astype("int64"),
        never_rejoins=next_leg.isna().astype("int64"),
        classified_end=exits["classified"].astype("int64"),
        rank_share=exits["final_rank"] / exits["field_size"],
    )
    exits = add_all_group(exits)
    rates = wide_rates(exits, "group", REJOIN_OUTCOMES, resamples=resamples, seed=seed)
    back = exits[(exits["never_rejoins"] == 0) & (exits["classified_end"] == 1)]
    shares = back.groupby("group")["rank_share"].agg(
        classified_rejoiners="size",
        rejoiner_rank_share_mean="mean",
        rejoiner_rank_share_median="median",
    )
    out = rates.merge(shares, left_on="group", right_index=True, how="left")
    out["classified_rejoiners"] = out["classified_rejoiners"].fillna(0).astype("int64")
    order = [*QUARTER_LABELS, "all"]
    out["group"] = pd.Categorical(out["group"], categories=order)
    out = out.sort_values("group").reset_index(drop=True)
    out["group"] = out["group"].astype("object")
    return out
