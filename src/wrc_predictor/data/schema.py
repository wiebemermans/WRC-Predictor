"""One schema per table; enforced before every write and after every load.

Dtypes: ``int64``/``float64``/``bool`` never hold missing values, ``Int64``/``boolean`` do,
``str`` is the pandas string dtype (missing = NaN), ``datetime64[ms, UTC]`` is a UTC instant and
``datetime64[ms]`` is a calendar date at midnight (naive, local to the event).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableSchema:
    columns: Mapping[str, str]  # column -> dtype string, in column order
    key: tuple[str, ...]
    sort: tuple[str, ...]


def _schema(
    columns: Mapping[str, str], key: tuple[str, ...], sort: tuple[str, ...] | None = None
) -> TableSchema:
    return TableSchema(columns, key, key if sort is None else sort)


def _ints(*names: str) -> dict[str, str]:
    return dict.fromkeys(names, "int64")


_RESULT_COLUMNS = {
    "position": "Int64",
    "stage_time_ms": "Int64",
    "penalty_ms": "Int64",
    "total_ms": "Int64",
    "diff_first_ms": "Int64",
    "diff_prev_ms": "Int64",
}

TABLES: Mapping[str, TableSchema] = {
    "events": _schema(
        {
            **_ints("season", "event_id", "round"),
            "name": "str",
            "slug": "str",
            "location": "str",
            "country": "str",
            "country_iso3": "str",
            "start_date": "datetime64[ms]",
            "finish_date": "datetime64[ms]",
            "surface_raw": "str",
            "surface": "str",
            "has_data": "boolean",
        },
        key=("event_id",),
        sort=("round", "event_id"),
    ),
    "entries": _schema(
        {
            **_ints("season", "event_id", "entry_id"),
            "car_number": "str",
            "driver_id": "int64",
            "driver_first_name": "str",
            "driver_last_name": "str",
            "driver_code": "str",
            "driver_country_iso3": "str",
            "codriver_id": "Int64",
            "codriver_first_name": "str",
            "codriver_last_name": "str",
            "manufacturer_id": "Int64",
            "manufacturer": "str",
            "entrant_id": "Int64",
            "entrant": "str",
            "vehicle_model": "str",
            "group_name": "str",
            "class_name": "str",
            "is_rc1": "bool",
            "priority": "str",
            "eligibility": "str",
            "entry_list_order": "Int64",
            "final_status": "str",
        },
        key=("event_id", "entry_id"),
    ),
    "results": _schema(
        {**_ints("season", "event_id", "entry_id"), **_RESULT_COLUMNS},
        key=("event_id", "entry_id"),
        sort=("event_id", "position", "entry_id"),
    ),
    "stages": _schema(
        {
            **_ints("season", "event_id", "stage_id", "number"),
            "code": "str",
            "name": "str",
            "distance_km": "float64",
            "stage_type": "str",
            "status": "str",
            **_ints("leg_id", "leg_order"),
            "leg_date": "datetime64[ms]",
            "start_list_id": "Int64",
            "section_order": "int64",
            "first_car_due_utc": "datetime64[ms, UTC]",
        },
        key=("event_id", "stage_id"),
        sort=("event_id", "number", "stage_id"),
    ),
    "split_points": _schema(
        {
            **_ints("season", "event_id", "stage_id", "split_point_id", "number"),
            "distance_km": "float64",
        },
        key=("event_id", "split_point_id"),
        sort=("event_id", "stage_id", "number"),
    ),
    "stage_times": _schema(
        {
            **_ints("season", "event_id", "stage_id", "entry_id"),
            "elapsed_ms": "Int64",
            "status": "str",
            "source": "str",
            "position": "Int64",
            "diff_first_ms": "Int64",
            "diff_prev_ms": "Int64",
        },
        key=("event_id", "stage_id", "entry_id"),
    ),
    "stage_results": _schema(
        {**_ints("season", "event_id", "stage_id", "entry_id"), **_RESULT_COLUMNS},
        key=("event_id", "stage_id", "entry_id"),
    ),
    "splits": _schema(
        {
            **_ints("season", "event_id", "stage_id", "split_point_id", "entry_id"),
            "elapsed_ms": "Int64",
            "start_utc": "datetime64[ms, UTC]",
        },
        key=("event_id", "stage_id", "entry_id", "split_point_id"),
    ),
    "start_lists": _schema(
        {
            **_ints("season", "event_id", "leg_id", "leg_order", "start_list_id"),
            "published_status": "str",
            "entry_id": "int64",
            "start_order": "Int64",
            "start_utc": "datetime64[ms, UTC]",
        },
        key=("event_id", "leg_id", "entry_id"),
        sort=("event_id", "leg_order", "start_order", "entry_id"),
    ),
    "shakedown": _schema(
        {
            **_ints(
                "season",
                "event_id",
                "shakedown_time_id",
                "entry_id",
                "shakedown_number",
                "run_number",
            ),
            "run_ms": "Int64",
        },
        key=("event_id", "shakedown_time_id"),
        sort=("event_id", "entry_id", "shakedown_number", "run_number"),
    ),
}

EVENT_TABLES: tuple[str, ...] = tuple(table for table in TABLES if table != "events")

KNOWN_VALUES: Mapping[tuple[str, str], frozenset[str]] = {
    ("stages", "status"): frozenset({"Completed", "Interrupted", "Cancelled", "Running"}),
    ("stages", "stage_type"): frozenset(
        {"SpecialStage", "SuperSpecialStage", "PowerStage", "HeadToHeadSuperSpecialStage"}
    ),
    # "ToRun" also appears in finished events (2022 Japan, 2023 Mexico); "Problem" and "Running"
    # in 2018-2019 events.
    ("stage_times", "status"): frozenset(
        {"Completed", "DNS", "DNF", "ToRun", "Problem", "Running"}
    ),
    ("stage_times", "source"): frozenset({"Default", "Notional", "Assessed", "Rally2"}),
    ("entries", "final_status"): frozenset(
        {
            "Entry",
            "Retired",
            "Rejoined",
            "NonStarter",
            "ForceMajeure",
            "NotAuthorised",
            "Out",
            "Excluded",
        }
    ),
    ("start_lists", "published_status"): frozenset({"Published"}),
}


def _require_no_missing(series: pd.Series, dtype: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"column '{series.name}' ({dtype}) has missing values")
    return series


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).astype("datetime64[ms, UTC]")


def _to_date(series: pd.Series) -> pd.Series:
    converted = pd.to_datetime(series)
    if converted.dt.tz is not None:
        raise ValueError(f"column '{series.name}' must hold calendar dates, not UTC instants")
    return converted.astype("datetime64[ms]")


_CASTS: Mapping[str, Callable[[pd.Series], pd.Series]] = {
    "int64": lambda s: _require_no_missing(s, "int64").astype("int64"),
    "Int64": lambda s: s.astype("Int64"),
    "float64": lambda s: pd.to_numeric(s).astype("float64"),
    "str": lambda s: s.astype("str"),
    "bool": lambda s: _require_no_missing(s, "bool").astype("bool"),
    "boolean": lambda s: s.astype("boolean"),
    "datetime64[ms, UTC]": _to_utc,
    "datetime64[ms]": _to_date,
}


def conform(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Return ``df`` with exactly the columns, dtypes, key and order of ``table``.

    Raises ValueError for missing or extra columns, values that do not fit a dtype, missing key
    values and duplicate keys. Idempotent, and also valid for a frame without rows.
    """
    schema = TABLES[table]
    columns = list(schema.columns)
    if not df.columns.is_unique:
        raise ValueError(f"Table '{table}' has duplicate columns: {list(df.columns)}")
    missing = [column for column in columns if column not in df.columns]
    extra = [column for column in df.columns if column not in schema.columns]
    if missing or extra:
        raise ValueError(f"Table '{table}' has missing columns {missing} and extra columns {extra}")

    source = df.reset_index(drop=True)
    cast = {}
    for column, dtype in schema.columns.items():
        try:
            cast[column] = _CASTS[dtype](source[column])
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Table '{table}': cannot cast column '{column}' to {dtype}: {error}"
            ) from error
    out = pd.DataFrame(cast, index=source.index)

    # Every key column is int64, so a missing key value already failed in the cast above.
    key = list(schema.key)
    duplicated = out.loc[out.duplicated(key, keep=False), key]
    if not duplicated.empty:
        examples = duplicated.drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"Table '{table}' has duplicate keys {key}, for example {examples}")

    return out.sort_values(list(schema.sort), kind="stable").reset_index(drop=True)


def empty(table: str) -> pd.DataFrame:
    """A table without rows, with the exact columns and dtypes."""
    return conform(pd.DataFrame(columns=list(TABLES[table].columns)), table)


def unknown_values(df: pd.DataFrame, table: str) -> dict[str, set[str]]:
    """Per column, the non-null values that are not in ``KNOWN_VALUES``; empty if all are known."""
    unknown: dict[str, set[str]] = {}
    for (known_table, column), known in KNOWN_VALUES.items():
        if known_table != table:
            continue
        found = {str(value) for value in df[column].dropna().unique()} - known
        if found:
            unknown[column] = found
    return unknown
