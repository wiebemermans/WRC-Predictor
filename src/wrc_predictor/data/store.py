"""Compact parquet store of finished events, committed to Git.

Per-event tables: ``{tables_dir}/{table}/{season}/{event_id}.parquet``, one file per event per
table, written once; all nine ``EVENT_TABLES`` are written for every event (also when empty), so a
refetch never leaves stale rows. The calendar: ``{tables_dir}/events/{season}.parquet``. Files are
zstd-compressed, written atomically and pass through ``conform`` before writing and after loading.
Write an event's tables first and the calendar (with ``has_data``) last.
"""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from wrc_predictor.data.schema import EVENT_TABLES, TABLES, conform, empty
from wrc_predictor.output import write_atomic

_SUFFIX = ".parquet"


def _require_event_table(table: str) -> None:
    if table not in EVENT_TABLES:
        raise ValueError(f"Unknown event table '{table}'; expected one of {list(EVENT_TABLES)}")


def event_table_path(tables_dir: Path, table: str, season: int, event_id: int) -> Path:
    _require_event_table(table)
    return tables_dir / table / str(season) / f"{event_id}{_SUFFIX}"


def calendar_path(tables_dir: Path, season: int) -> Path:
    return tables_dir / "events" / f"{season}{_SUFFIX}"


def _write_parquet(path: Path, df: pd.DataFrame) -> None:
    write_atomic(path, lambda tmp: df.to_parquet(tmp, index=False, compression="zstd"))


def _require_rows_of(df: pd.DataFrame, table: str, **expected: int) -> None:
    for column, value in expected.items():
        if not (df[column] == value).all():
            raise ValueError(f"Table '{table}' has rows with a {column} other than {value}")


def write_event_tables(
    tables_dir: Path, season: int, event_id: int, tables: Mapping[str, pd.DataFrame]
) -> None:
    """Write all nine event tables of one event, replacing any previous version."""
    missing = [table for table in EVENT_TABLES if table not in tables]
    extra = [table for table in tables if table not in EVENT_TABLES]
    if missing or extra:
        raise ValueError(
            f"Event tables must be exactly {list(EVENT_TABLES)}: missing {missing}, extra {extra}"
        )
    conformed = {table: conform(tables[table], table) for table in EVENT_TABLES}
    for table, df in conformed.items():
        _require_rows_of(df, table, season=season, event_id=event_id)
    for table, df in conformed.items():
        _write_parquet(event_table_path(tables_dir, table, season, event_id), df)


def write_calendar(tables_dir: Path, season: int, events: pd.DataFrame) -> bool:
    """Write the calendar of a season; return False if the file already has this content."""
    conformed = conform(events, "events")
    _require_rows_of(conformed, "events", season=season)
    existing = read_calendar(tables_dir, season)
    if existing is not None and existing.equals(conformed):
        return False
    _write_parquet(calendar_path(tables_dir, season), conformed)
    return True


def read_calendar(tables_dir: Path, season: int) -> pd.DataFrame | None:
    """The conformed calendar of a season, or None if it has not been written."""
    path = calendar_path(tables_dir, season)
    if not path.exists():
        return None
    return conform(pd.read_parquet(path), "events")


def load_table(tables_dir: Path, table: str, seasons: Iterable[int] | None = None) -> pd.DataFrame:
    """Load a table of all (or the given) seasons, conformed and sorted."""
    if table not in TABLES:
        raise ValueError(f"Unknown table '{table}'; expected one of {list(TABLES)}")
    folder = tables_dir / table
    wanted = None if seasons is None else {str(season) for season in seasons}
    paths = sorted(folder.rglob(f"*{_SUFFIX}"))
    if wanted is not None:
        paths = [
            path
            for path in paths
            if (path.parent.name if path.parent != folder else path.stem) in wanted
        ]
    if not paths:
        raise FileNotFoundError(
            f"No {table} files in {folder}. Fetch the data first with `wrc fetch`."
        )
    frames = [pd.read_parquet(path) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return empty(table)
    return conform(pd.concat(frames, ignore_index=True), table)


def stored_event_tables(
    tables_dir: Path,
    tables: Sequence[str],
    optional: Sequence[str] = (),
    last_season: int | None = None,
) -> list[tuple[dict[str, object], dict[str, pd.DataFrame]]]:
    """The calendar row and the requested tables of every stored event with data, in date order.

    Events are the calendar rows with `has_data`, sorted by (`start_date`, `event_id`). Each table
    is loaded once for all events. A table that is missing for an event raises a `ValueError`
    (an event with data but without, say, results would be scored wrongly), except the `optional`
    ones, which become an empty table (the shakedown is missing for 2021 Monte-Carlo and 2023
    Acropolis). No stored event gives an empty list: the calendar of a new
    season can exist before any of its events is stored. With `last_season` the files of later
    seasons are not even read.
    """
    seasons = None if last_season is None else range(last_season + 1)
    calendar = load_table(tables_dir, "events", seasons)
    calendar = calendar[calendar["has_data"].fillna(False).astype(bool)]
    if calendar.empty:
        return []
    calendar = calendar.sort_values(["start_date", "event_id"], kind="stable")
    by_event = {
        table: dict(tuple(load_table(tables_dir, table, seasons).groupby("event_id")))
        for table in tables
    }
    events = []
    for row in calendar.to_dict("records"):
        event_id = int(row["event_id"])
        loaded = {table: by_event[table].get(event_id) for table in tables}
        missing = [t for t, df in loaded.items() if df is None and t not in optional]
        if missing:
            raise ValueError(f"{row['season']} {row['name']} (event {event_id}) has no {missing}")
        events.append(
            (row, {table: empty(table) if df is None else df for table, df in loaded.items()})
        )
    return events
