import io

import pandas as pd
import pytest

from wrc_predictor.data.schema import (
    EVENT_TABLES,
    KNOWN_VALUES,
    TABLES,
    conform,
    empty,
    unknown_values,
)

NULLABLE_DTYPES = {"Int64", "boolean", "str", "float64", "datetime64[ms, UTC]", "datetime64[ms]"}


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


def _sample(table: str, rows: int = 2, *, all_null: bool = False) -> pd.DataFrame:
    """Rows that fit the schema; with ``all_null`` every nullable non-key column is empty."""
    schema = TABLES[table]
    data = {}
    for column, dtype in schema.columns.items():
        if column in schema.key:
            data[column] = [row + 1 for row in range(rows)]
        elif all_null and dtype in NULLABLE_DTYPES:
            data[column] = [None] * rows
        else:
            data[column] = [_sample_value(dtype, row) for row in range(rows)]
    return pd.DataFrame(data)


def _dtypes(frame: pd.DataFrame) -> dict[str, str]:
    return {column: str(dtype) for column, dtype in frame.dtypes.items()}


def test_conform_orders_and_casts():
    raw = pd.DataFrame(
        {
            "position": [2.0, None, 1.0],
            "entry_id": [30, 10, 20],
            "season": [2026, 2026, 2026],
            "stage_time_ms": pd.Series([5, None, 7], dtype=object),
            "penalty_ms": [None, None, None],
            "total_ms": [1, 2, 3],
            "diff_first_ms": [0.0, 1.0, 2.0],
            "diff_prev_ms": [None, 1, 1],
            "event_id": [643, 643, 643],
        },
        index=[5, 6, 7],
    )
    out = conform(raw, "results")
    assert list(out.columns) == list(TABLES["results"].columns)
    assert _dtypes(out) == dict(TABLES["results"].columns)
    # Sorted by event_id, position, entry_id; a missing position comes last.
    assert out["entry_id"].tolist() == [20, 30, 10]
    assert out["position"].isna().tolist() == [False, False, True]
    assert out["penalty_ms"].isna().all()
    assert out.index.tolist() == [0, 1, 2]


def test_conform_rejects_missing_or_extra_columns():
    frame = _sample("shakedown")
    with pytest.raises(ValueError, match=r"missing columns \['run_ms'\]"):
        conform(frame.drop(columns="run_ms"), "shakedown")
    with pytest.raises(ValueError, match=r"extra columns \['surprise'\]"):
        conform(frame.assign(surprise=1), "shakedown")
    with pytest.raises(ValueError, match="duplicate columns"):
        conform(pd.concat([frame, frame[["run_ms"]]], axis=1), "shakedown")


def test_conform_rejects_null_or_duplicate_keys():
    frame = _sample("results", rows=3)
    with pytest.raises(ValueError, match="entry_id"):
        conform(frame.assign(entry_id=[1, None, 3]), "results")
    with pytest.raises(ValueError, match="duplicate keys") as error:
        conform(frame.assign(event_id=1, entry_id=[1, 1, 3]), "results")
    assert "'entry_id': 1" in str(error.value)


def test_conform_rejects_values_that_do_not_fit():
    with pytest.raises(ValueError, match="cannot cast column 'position'"):
        conform(_sample("results").assign(position=["first", "second"]), "results")
    with pytest.raises(ValueError, match="calendar dates"):
        conform(_sample("events").assign(start_date=pd.Timestamp("2026-07-17", tz="UTC")), "events")


@pytest.mark.parametrize("table", list(TABLES))
def test_conform_is_idempotent(table):
    once = conform(_sample(table), table)
    pd.testing.assert_frame_equal(conform(once, table), once)


def test_conform_converts_offsets_to_utc():
    frame = _sample("start_lists").assign(
        start_utc=[pd.Timestamp("2026-07-17T11:00:00+02:00"), None]
    )
    out = conform(frame, "start_lists")
    assert str(out["start_utc"].dtype) == "datetime64[ms, UTC]"
    assert out["start_utc"].iloc[0] == pd.Timestamp("2026-07-17T09:00:00", tz="UTC")
    assert out["start_utc"].isna().tolist() == [False, True]


def test_event_tables_exclude_events_and_keep_order():
    assert "events" not in EVENT_TABLES
    assert list(EVENT_TABLES) == [table for table in TABLES if table != "events"]
    assert len(EVENT_TABLES) == 9


@pytest.mark.parametrize("table", list(TABLES))
def test_empty_tables_have_schema_dtypes(table):
    frame = empty(table)
    assert len(frame) == 0
    assert list(frame.columns) == list(TABLES[table].columns)
    assert _dtypes(frame) == dict(TABLES[table].columns)


@pytest.mark.parametrize("table", list(TABLES))
@pytest.mark.parametrize("variant", ["filled", "all_null", "empty"])
def test_parquet_round_trip_keeps_dtypes(table, variant):
    if variant == "empty":
        frame = empty(table)
    else:
        frame = conform(_sample(table, all_null=variant == "all_null"), table)
    buffer = io.BytesIO()
    frame.to_parquet(buffer, compression="zstd")
    buffer.seek(0)
    loaded = conform(pd.read_parquet(buffer), table)
    pd.testing.assert_frame_equal(loaded, frame)
    assert _dtypes(loaded) == dict(TABLES[table].columns)


def test_unknown_values_reported():
    stages = _sample("stages").assign(status=["Completed", "Postponed"], stage_type=[None, "Super"])
    assert unknown_values(stages, "stages") == {"status": {"Postponed"}, "stage_type": {"Super"}}
    known = stages.assign(status="Cancelled", stage_type="PowerStage")
    assert unknown_values(known, "stages") == {}
    assert unknown_values(empty("results"), "results") == {}
    assert ("entries", "final_status") in KNOWN_VALUES
