"""Build the mode A feature table from the cars table.

`build_features` takes the cars table of `features.inputs` (one row per car per event, the live
event last and without labels and outcomes) and returns one row of features per car. The golden
rule is in `groups.py`: a feature of event E reads E's own pre-event columns and context, and the
labels and outcomes of events with a strictly earlier `start_date`. The input may contain future
events or none; the features of an event are the same either way (tested in
`tests/test_features.py`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.frames import LABEL_COLUMNS, PRE_EVENT_FRAME_COLUMNS

from .groups import (
    championship,
    driver_form,
    entry_list,
    event_history,
    pace_form,
    retirement_rate,
    road_position,
    shakedown,
    surface_form,
    team_form,
)
from .inputs import CONTEXT_COLUMNS, OUTCOME_COLUMNS

# Fixed order: also determines the column order of the feature table.
FEATURE_GROUPS: dict[str, Callable[[pd.DataFrame, FeatureConfig], pd.DataFrame]] = {
    "championship": championship,
    "entry_list": entry_list,
    "driver_form": driver_form,
    "pace_form": pace_form,
    "team_form": team_form,
    "surface_form": surface_form,
    "event_history": event_history,
    "road_position": road_position,
    "shakedown": shakedown,
    "retirement_rate": retirement_rate,
}

# The group every other group is added to (the championship order is also the baseline).
BASE_GROUP = "championship"

REQUIRED_COLUMNS = (*PRE_EVENT_FRAME_COLUMNS, *CONTEXT_COLUMNS)

# Columns that may be partly missing: missing means unknown (the live event). The label columns
# may also be absent altogether, but only all of them together (see `_validate_input`); the
# outcome columns may be absent one by one.
_LABELS_AND_OUTCOMES = ("classified", "classified_rank", "points", *OUTCOME_COLUMNS)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_valid_shrinkage(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature groups are enabled and with which windows and shrinkages."""

    groups: tuple[str, ...] = tuple(FEATURE_GROUPS)
    form_windows: tuple[int, ...] = (3, 10)
    team_window: int = 5
    surface_shrinkage: float = 5.0
    rally_shrinkage: float = 3.0
    retirement_shrinkage: float = 10.0

    def __post_init__(self) -> None:
        # Lists (e.g. from YAML) become tuples, so the config stays immutable.
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "form_windows", tuple(self.form_windows))

        if not self.groups:
            raise ValueError("Choose at least one feature group")
        unknown = [group for group in self.groups if group not in FEATURE_GROUPS]
        if unknown:
            raise ValueError(
                f"Unknown feature groups: {unknown}; choose from {list(FEATURE_GROUPS)}"
            )
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("Every feature group may occur only once")
        if not self.form_windows or not all(map(_is_positive_int, self.form_windows)):
            raise ValueError("form_windows must contain positive integers")
        if len(set(self.form_windows)) != len(self.form_windows):
            raise ValueError("form_windows must not contain duplicate windows")
        if not _is_positive_int(self.team_window):
            raise ValueError("team_window must be a positive integer")
        for name in ("surface_shrinkage", "rally_shrinkage", "retirement_shrinkage"):
            if not _is_valid_shrinkage(getattr(self, name)):
                raise ValueError(f"{name} must be a finite, non-negative number")

    @property
    def enabled_groups(self) -> list[str]:
        """Enabled groups in the fixed order of `FEATURE_GROUPS`."""
        return [group for group in FEATURE_GROUPS if group in self.groups]


def group_columns(group: str, config: FeatureConfig) -> list[str]:
    """Names of the feature columns that one group yields with this config."""
    windows = config.form_windows
    columns = {
        "championship": ["champ_rank_pct", "champ_points_share", "champ_prev_points_share"],
        "entry_list": ["entry_list_pct"],
        "driver_form": [
            *(f"driver_result_mean_{window}" for window in windows),
            *(f"driver_points_mean_{window}" for window in windows),
            "driver_prior_events",
        ],
        "pace_form": [f"driver_pace_mean_{window}" for window in windows],
        "team_form": ["team_result_mean", "team_points_mean", "team_pace_mean"],
        "surface_form": ["surface_prior_events", "surface_delta_shrunk"],
        "event_history": ["rally_prior_events", "rally_delta_shrunk"],
        "road_position": ["road_position_pct", "road_missing", "road_position_gravel"],
        "shakedown": ["shakedown_rank_pct", "shakedown_gap_pct", "shakedown_missing"],
        "retirement_rate": ["driver_out_rate_shrunk", "team_out_rate_shrunk"],
    }
    if group not in columns:
        raise ValueError(f"Unknown feature group: {group}")
    return columns[group]


def feature_columns(config: FeatureConfig | None = None) -> list[str]:
    """All feature columns for the config; models read only these columns."""
    config = config or FeatureConfig()
    return [column for group in config.enabled_groups for column in group_columns(group, config)]


def _validate_input(cars: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in cars.columns]
    if missing:
        raise ValueError(f"Cars table lacks required columns: {missing}")
    absent_labels = [column for column in LABEL_COLUMNS if column not in cars.columns]
    if absent_labels and len(absent_labels) < len(LABEL_COLUMNS):
        raise ValueError(
            f"Cars table has some label columns but lacks {absent_labels}: give all of them or none"
        )
    if cars.empty:
        raise ValueError("Cannot build features on empty data")
    incomplete = [
        column
        for column in ("season", "event_id", "entry_id", "driver_key", "start_date")
        if cars[column].isna().any()
    ]
    if incomplete:
        raise ValueError(f"Cars table has missing values in {incomplete}")
    if cars.duplicated(["event_id", "entry_id"]).any():
        raise ValueError("(event_id, entry_id) must be unique")
    if cars.duplicated(["event_id", "driver_key"]).any():
        raise ValueError("(event_id, driver_key) must be unique")
    per_event = cars.groupby("event_id")[["season", "start_date"]].nunique()
    if (per_event > 1).any().any():
        raise ValueError("Every event must have exactly one season and one start_date")
    if cars.duplicated(["driver_key", "start_date"]).any():
        raise ValueError("A driver can start only one event per start_date")


def _numeric(cars: pd.DataFrame, column: str) -> pd.Series:
    """The column as float64 (missing values, also `pd.NA`, become NaN); NaN if absent."""
    if column not in cars.columns:
        return pd.Series(np.nan, index=cars.index, dtype="float64")
    return cars[column].astype("Float64").astype("float64")


def _prepare(cars: pd.DataFrame) -> pd.DataFrame:
    """The table the groups work on: only the needed columns, sorted, with shared columns.

    The index is the position in `cars` (so the features can be put back in the original order)
    and the rows are sorted by (`_date_index`, `event_id`, `entry_id`): the statistics do not
    depend on the row order of the input, not even in the last digit of a sum.
    """
    frame = cars.reset_index(drop=True)
    labels = {column: _numeric(frame, column) for column in _LABELS_AND_OUTCOMES}
    prepared = frame[
        [
            "season",
            "event_id",
            "entry_id",
            "start_date",
            "rally_key",
            "driver_id",
            "driver_key",
            "manufacturer",
            "surface",
            "era",
        ]
    ].assign(
        _date_index=frame["start_date"].factorize(sort=True)[0],
        entry_list_order=_numeric(frame, "entry_list_order"),
        best_shakedown_ms=_numeric(frame, "best_shakedown_ms"),
        road_order=_numeric(frame, "road_order"),
        points=labels["points"],
        ever_out=labels["ever_out"],
        pace_pct=labels["pace_pct"],
    )
    # Ranks count only for classified cars; k is the number of classified cars of the event.
    rank = labels["classified_rank"].where(labels["classified"].eq(1.0))
    k = rank.groupby(prepared["event_id"]).transform("count")
    prepared["result_pct"] = ((rank - 1) / (k - 1)).where(k > 1, 0.0).where(rank.notna())
    return prepared.sort_values(["_date_index", "event_id", "entry_id"], kind="stable")


def build_features(cars: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """The feature table: only `feature_columns(config)`, float64, same index and order as `cars`.

    `cars` needs the pre-event frame columns and the context columns; the label columns are all
    present or all absent (a partial set raises), and the label and outcome columns may be partly
    missing, which means unknown (the live event). Missing values
    in the result stay NaN; counts are 0 without history. The input is not modified. Use
    `with_features` for the cars plus their features.
    """
    config = config or FeatureConfig()
    _validate_input(cars)
    prepared = _prepare(cars)
    parts = []
    for group in config.enabled_groups:
        part = FEATURE_GROUPS[group](prepared, config)
        expected = group_columns(group, config)
        if list(part.columns) != expected or not part.index.equals(prepared.index):
            raise ValueError(f"Group {group!r} must return the columns {expected} for every row")
        parts.append(part)
    features = pd.concat(parts, axis=1).reindex(np.arange(len(cars)))
    features = features[feature_columns(config)].astype("float64")
    features.index = cars.index
    return features


def with_features(cars: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """The cars without their context and outcome columns, plus the feature columns.

    Labels stay (the model needs them to train); index and row order stay equal to `cars`.
    """
    features = build_features(cars, config)
    clashes = sorted(set(features.columns).intersection(cars.columns))
    if clashes:
        raise ValueError(f"Cars table already contains feature columns: {clashes}")
    base = cars.drop(columns=[c for c in (*CONTEXT_COLUMNS, *OUTCOME_COLUMNS) if c in cars.columns])
    return base.assign(**{column: features[column].to_numpy() for column in features})
