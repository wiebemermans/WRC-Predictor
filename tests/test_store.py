import os

import pandas as pd
import pytest

from wrc_predictor.data import store
from wrc_predictor.data.schema import EVENT_TABLES, TABLES, conform, empty

NULLABLE_DTYPES = {"Int64", "boolean", "str", "float64", "datetime64[ms, UTC]", "datetime64[ms]"}
EXTRA_KEYS = ("stage_id", "split_point_id", "leg_id", "shakedown_time_id")


def _sample_value(dtype: str, row: int):
    return {
        "int64": row + 1,
        "Int64": row + 1,
        "float64": row + 0.5,
        "str": f"text{row}",
        "bool": row % 2 == 0,
        "boolean": row % 2 == 0,
        "datetime64[ms, UTC]": pd.Timestamp("2026-07-17T09:10:00", tz="UTC")
        + pd.Timedelta(row, "h"),
        "datetime64[ms]": pd.Timestamp("2026-07-17") + pd.Timedelta(row, "D"),
    }[dtype]


def _sample(
    table: str, season: int = 2026, event_id: int = 7, rows: int = 2, *, all_null: bool = False
) -> pd.DataFrame:
    """Valid rows for ``table`` in the given event."""
    schema = TABLES[table]
    data = {}
    for column, dtype in schema.columns.items():
        if column == "season":
            data[column] = [season] * rows
        elif column == "event_id":
            # The calendar has one row per event; event tables hold rows of a single event.
            data[column] = [
                event_id + (row if schema.key == ("event_id",) else 0) for row in range(rows)
            ]
        elif column in schema.key:
            data[column] = [row + 1 for row in range(rows)]
        elif all_null and dtype in NULLABLE_DTYPES:
            data[column] = [None] * rows
        else:
            data[column] = [_sample_value(dtype, row) for row in range(rows)]
    return conform(pd.DataFrame(data), table)


def _event(season: int = 2026, event_id: int = 7, **kwargs) -> dict[str, pd.DataFrame]:
    return {table: _sample(table, season, event_id, **kwargs) for table in EVENT_TABLES}


def _dtypes(frame: pd.DataFrame) -> dict[str, str]:
    return {column: str(dtype) for column, dtype in frame.dtypes.items()}


def test_paths_follow_the_layout(tmp_path):
    assert store.event_table_path(tmp_path, "results", 2026, 7) == (
        tmp_path / "results" / "2026" / "7.parquet"
    )
    assert store.calendar_path(tmp_path, 2026) == tmp_path / "events" / "2026.parquet"
    with pytest.raises(ValueError, match="Unknown event table 'events'"):
        store.event_table_path(tmp_path, "events", 2026, 7)


@pytest.mark.parametrize("table", EVENT_TABLES)
@pytest.mark.parametrize("variant", ["filled", "all_null", "empty"])
def test_round_trip_every_event_table_keeps_dtypes_incl_all_null_and_empty(
    tmp_path, table, variant
):
    tables = _event()
    tables[table] = (
        empty(table) if variant == "empty" else _sample(table, all_null=variant == "all_null")
    )
    store.write_event_tables(tmp_path, 2026, 7, tables)
    loaded = store.load_table(tmp_path, table)
    pd.testing.assert_frame_equal(loaded, tables[table])
    assert _dtypes(loaded) == dict(TABLES[table].columns)
    for other in EVENT_TABLES:
        assert store.event_table_path(tmp_path, other, 2026, 7).exists()


def test_write_replaces_previous_version_incl_empty_table(tmp_path):
    store.write_event_tables(tmp_path, 2026, 7, _event())
    assert len(store.load_table(tmp_path, "stages")) == 2
    store.write_event_tables(tmp_path, 2026, 7, {**_event(), "stages": empty("stages")})
    loaded = store.load_table(tmp_path, "stages")
    assert loaded.empty
    assert _dtypes(loaded) == dict(TABLES["stages"].columns)


def test_write_requires_exactly_all_event_tables(tmp_path):
    tables = _event()
    with pytest.raises(ValueError, match=r"missing \['shakedown'\]"):
        store.write_event_tables(
            tmp_path, 2026, 7, {k: v for k, v in tables.items() if k != "shakedown"}
        )
    with pytest.raises(ValueError, match=r"extra \['events'\]"):
        store.write_event_tables(tmp_path, 2026, 7, {**tables, "events": _sample("events")})
    assert not any(tmp_path.rglob("*"))


def test_write_rejects_rows_of_another_season_or_event(tmp_path):
    with pytest.raises(ValueError, match="other than 2025"):
        store.write_event_tables(tmp_path, 2025, 7, _event(season=2026))
    with pytest.raises(ValueError, match="other than 8"):
        store.write_event_tables(tmp_path, 2026, 8, _event(event_id=7))
    assert not any(tmp_path.rglob("*"))


def test_write_leaves_no_tmp_files(tmp_path):
    store.write_event_tables(tmp_path, 2026, 7, _event())
    store.write_calendar(tmp_path, 2026, _sample("events"))
    assert not list(tmp_path.rglob("*.tmp"))


def test_load_table_concatenates_filters_seasons_and_sorts(tmp_path):
    store.write_event_tables(tmp_path, 2026, 9, _event(2026, 9))
    store.write_event_tables(tmp_path, 2025, 5, _event(2025, 5))
    store.write_event_tables(tmp_path, 2026, 7, {**_event(2026, 7), "results": empty("results")})
    everything = store.load_table(tmp_path, "results")
    assert everything[["season", "event_id"]].drop_duplicates().values.tolist() == [
        [2025, 5],
        [2026, 9],
    ]
    assert everything["event_id"].tolist() == [5, 5, 9, 9]
    only_2026 = store.load_table(tmp_path, "results", seasons=[2026])
    assert set(only_2026["season"]) == {2026}
    assert only_2026["event_id"].tolist() == [9, 9]
    with_empty_only = store.load_table(tmp_path, "results", seasons=[2026])
    assert not with_empty_only.empty
    assert _dtypes(everything) == dict(TABLES["results"].columns)


def test_load_table_returns_empty_when_every_file_is_empty(tmp_path):
    store.write_event_tables(tmp_path, 2026, 7, {**_event(), "results": empty("results")})
    loaded = store.load_table(tmp_path, "results")
    assert loaded.empty
    assert _dtypes(loaded) == dict(TABLES["results"].columns)


def test_load_table_without_files_raises_with_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="Fetch the data first with `wrc fetch`."):
        store.load_table(tmp_path, "results")
    store.write_event_tables(tmp_path, 2026, 7, _event())
    with pytest.raises(FileNotFoundError, match="results"):
        store.load_table(tmp_path, "results", seasons=[1999])


def test_load_table_loads_calendar_files_by_season(tmp_path):
    store.write_calendar(tmp_path, 2025, _sample("events", season=2025, event_id=1))
    store.write_calendar(tmp_path, 2026, _sample("events", season=2026, event_id=10))
    assert len(store.load_table(tmp_path, "events")) == 4
    assert set(store.load_table(tmp_path, "events", seasons=[2025])["season"]) == {2025}


def test_load_table_ignores_tmp_files(tmp_path):
    store.write_event_tables(tmp_path, 2026, 7, _event())
    path = store.event_table_path(tmp_path, "results", 2026, 7)
    (path.parent / "8.parquet.tmp").write_bytes(b"not parquet")
    assert len(store.load_table(tmp_path, "results")) == 2


def test_load_table_unknown_table_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown table 'nope'"):
        store.load_table(tmp_path, "nope")


def test_calendar_round_trip_keeps_nullable_has_data(tmp_path):
    events = _sample("events", rows=3).assign(has_data=[True, False, None])
    assert store.write_calendar(tmp_path, 2026, events) is True
    loaded = store.read_calendar(tmp_path, 2026)
    pd.testing.assert_frame_equal(loaded, conform(events, "events"))
    assert str(loaded["has_data"].dtype) == "boolean"
    assert loaded["has_data"].isna().tolist() == [False, False, True]


def test_calendar_rejects_rows_of_another_season(tmp_path):
    with pytest.raises(ValueError, match="other than 2025"):
        store.write_calendar(tmp_path, 2025, _sample("events", season=2026))
    assert store.read_calendar(tmp_path, 2025) is None


def test_write_calendar_skips_identical_content(tmp_path):
    events = _sample("events").assign(has_data=[None, None])
    assert store.write_calendar(tmp_path, 2026, events) is True
    path = store.calendar_path(tmp_path, 2026)
    before = path.read_bytes()
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    assert store.write_calendar(tmp_path, 2026, events) is False
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == 1_000_000_000
    changed = events.assign(has_data=[True, None])
    assert store.write_calendar(tmp_path, 2026, changed) is True
    assert store.read_calendar(tmp_path, 2026)["has_data"].tolist() == [True, pd.NA]


def test_read_calendar_missing_returns_none(tmp_path):
    assert store.read_calendar(tmp_path, 2026) is None


def test_written_bytes_are_deterministic(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    store.write_event_tables(first, 2026, 7, _event())
    store.write_event_tables(second, 2026, 7, _event())
    for table in EVENT_TABLES:
        one = store.event_table_path(first, table, 2026, 7).read_bytes()
        two = store.event_table_path(second, table, 2026, 7).read_bytes()
        assert one == two


def _calendar(event_ids, starts, has_data) -> pd.DataFrame:
    return _sample("events", rows=len(event_ids)).assign(
        event_id=event_ids, start_date=pd.to_datetime(starts), has_data=has_data
    )


def test_stored_event_tables_sorts_by_date_then_id_and_keeps_only_events_with_data(tmp_path):
    calendar = _calendar(
        [9, 7, 8, 11, 10, 12],
        ["2026-08-01", "2026-07-01", "2026-06-01", "2026-09-01", "2026-09-01", "2026-10-01"],
        [True, True, False, True, True, None],
    )
    store.write_calendar(tmp_path, 2026, calendar)
    for event_id in (7, 9, 10, 11):
        store.write_event_tables(tmp_path, 2026, event_id, _event(2026, event_id))
    wanted = ("entries", "stages")
    loaded = store.stored_event_tables(tmp_path, wanted)
    assert [int(row["event_id"]) for row, _ in loaded] == [7, 9, 10, 11]
    assert [row["start_date"] for row, _ in loaded][:2] == [
        pd.Timestamp("2026-07-01"),
        pd.Timestamp("2026-08-01"),
    ]
    for row, tables in loaded:
        assert list(tables) == list(wanted)
        for table in wanted:
            assert set(tables[table]["event_id"]) == {row["event_id"]}
            assert _dtypes(tables[table]) == dict(TABLES[table].columns)


def test_stored_event_tables_missing_required_table_raises_with_event_label(tmp_path):
    store.write_calendar(tmp_path, 2026, _calendar([7], ["2026-07-01"], [True]))
    store.write_event_tables(tmp_path, 2026, 7, {**_event(), "results": empty("results")})
    with pytest.raises(ValueError, match=r"2026 text0 \(event 7\) has no \['results'\]"):
        store.stored_event_tables(tmp_path, ("entries", "results"))
    # The same table is fine when it is optional, and tables that are not requested are not read.
    loaded = store.stored_event_tables(tmp_path, ("entries", "results"), optional=("results",))
    assert loaded[0][1]["results"].empty
    assert len(store.stored_event_tables(tmp_path, ("entries",))) == 1


def test_stored_event_tables_missing_optional_table_is_empty_with_its_schema(tmp_path):
    store.write_calendar(
        tmp_path, 2026, _calendar([7, 8], ["2026-07-01", "2026-08-01"], [True, True])
    )
    store.write_event_tables(
        tmp_path, 2026, 7, {**_event(2026, 7), "shakedown": empty("shakedown")}
    )
    store.write_event_tables(tmp_path, 2026, 8, _event(2026, 8))
    first, second = (
        tables
        for _, tables in store.stored_event_tables(
            tmp_path, ("entries", "shakedown"), optional=("shakedown",)
        )
    )
    pd.testing.assert_frame_equal(first["shakedown"], empty("shakedown"))
    assert _dtypes(first["shakedown"]) == dict(TABLES["shakedown"].columns)
    assert len(second["shakedown"]) == 2


def test_stored_event_tables_without_a_stored_event_is_empty_even_without_tables(tmp_path):
    store.write_calendar(
        tmp_path, 2026, _calendar([7, 8], ["2026-07-01", "2026-08-01"], [False, None])
    )
    assert store.stored_event_tables(tmp_path, ("entries",)) == []
