import json
import logging
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wrc_predictor import paths
from wrc_predictor.output import (
    VOLATILE_KEYS,
    json_ready,
    read_json,
    write_atomic,
    write_json,
    write_json_if_changed,
)


def test_write_atomic_creates_parents_and_replaces(tmp_path: Path):
    target = tmp_path / "a" / "b" / "file.json"

    write_atomic(target, lambda tmp: tmp.write_text("one", encoding="utf-8"))
    write_atomic(target, lambda tmp: tmp.write_text("two", encoding="utf-8"))

    assert target.read_text(encoding="utf-8") == "two"
    assert sorted(path.name for path in target.parent.iterdir()) == ["file.json"]


def test_write_atomic_keeps_old_file_and_no_tmp_when_writer_fails(tmp_path: Path):
    target = tmp_path / "file.json"
    target.write_text("old", encoding="utf-8")

    def failing_writer(tmp: Path) -> None:
        tmp.write_text("half", encoding="utf-8")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write_atomic(target, failing_writer)

    assert target.read_text(encoding="utf-8") == "old"
    assert [path.name for path in tmp_path.iterdir()] == ["file.json"]


def test_paths_point_into_the_repository():
    assert (paths.ROOT / "pyproject.toml").is_file()
    assert paths.RAW_DIR == paths.ROOT / "data" / "raw"
    assert paths.TABLES_DIR == paths.ROOT / "data" / "tables"
    assert paths.CONFIG_PATH == paths.ROOT / "config" / "config.yaml"


# ---------------------------------------------------------------- json_ready


def test_json_ready_converts_containers_and_keys():
    value = {1: (1, 2), "b": [{"c": (3,)}], Path("x"): None}

    assert json_ready(value) == {"1": [1, 2], "b": [{"c": [3]}], "x": None}


@pytest.mark.parametrize("missing", [None, pd.NA, pd.NaT, float("nan"), np.nan, np.float64("nan")])
def test_json_ready_missing_values_become_none(missing):
    assert json_ready(missing) is None


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), np.float32("inf")])
def test_json_ready_infinity_becomes_none(value):
    assert json_ready(value) is None


def test_json_ready_numpy_scalars_become_python_scalars():
    result = json_ready([np.int64(5), np.float64(1.5), np.bool_(True), np.str_("a")])

    assert result == [5, 1.5, True, "a"]
    assert [type(item) for item in result] == [int, float, bool, str]


def test_json_ready_keeps_bool_int_str_and_finite_floats():
    assert json_ready([True, 0, "é", 2.5]) == [True, 0, "é", 2.5]


def test_json_ready_dates_and_paths():
    assert json_ready(date(2027, 1, 22)) == "2027-01-22"
    assert json_ready(datetime(2027, 1, 22, 19, 17, tzinfo=UTC)) == "2027-01-22T19:17:00+00:00"
    assert json_ready(pd.Timestamp("2027-01-22 19:17:00")) == "2027-01-22T19:17:00"
    assert json_ready(Path("output") / "predictions" / "x.json") == "output/predictions/x.json"


def test_json_ready_rejects_other_types_naming_the_type():
    with pytest.raises(TypeError, match="set"):
        json_ready({"a": {1, 2}})
    with pytest.raises(TypeError, match="Decimal"):
        json_ready(Decimal(1))


# ---------------------------------------------------------------- write_json / read_json


def test_write_json_format_is_indented_utf8_with_lf_and_final_newline(tmp_path: Path):
    path = tmp_path / "sub" / "file.json"

    write_json(path, {"name": "Sébastien", "values": [1, None], "nested": {"a": np.int64(2)}})

    raw = path.read_bytes()
    assert raw == (
        b'{\n  "name": "S\xc3\xa9bastien",\n  "values": [\n    1,\n    null\n  ],\n'
        b'  "nested": {\n    "a": 2\n  }\n}\n'
    )
    assert b"\r" not in raw


def test_write_json_keeps_key_order(tmp_path: Path):
    path = tmp_path / "file.json"

    write_json(path, {"z": 1, "a": 2})

    assert list(json.loads(path.read_text(encoding="utf-8"))) == ["z", "a"]


def test_write_json_failure_leaves_old_file_and_no_tmp(tmp_path: Path):
    path = tmp_path / "file.json"
    write_json(path, {"a": 1})

    with pytest.raises(TypeError):
        write_json(path, {"a": object()})

    assert read_json(path) == {"a": 1}
    assert [item.name for item in tmp_path.iterdir()] == ["file.json"]


def test_read_json_round_trip_and_missing_file(tmp_path: Path):
    path = tmp_path / "file.json"
    assert read_json(path) is None

    write_json(path, {"a": [1, 2], "b": None})

    assert read_json(path) == {"a": [1, 2], "b": None}


@pytest.mark.parametrize("text", ["{not json", "", "[1, 2]", "3"])
def test_read_json_rejects_invalid_or_non_object_files_naming_the_path(tmp_path: Path, text: str):
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="bad.json"):
        read_json(path)


# ---------------------------------------------------------------- write_json_if_changed


def test_write_json_if_changed_writes_a_new_file(tmp_path: Path):
    path = tmp_path / "file.json"

    assert write_json_if_changed(path, {"generated_at": "t1", "a": 1}) is True

    assert read_json(path) == {"generated_at": "t1", "a": 1}


def test_write_json_if_changed_leaves_identical_content_alone(tmp_path: Path):
    path = tmp_path / "file.json"
    write_json_if_changed(path, {"generated_at": "t1", "a": np.int64(1), "when": date(2027, 1, 1)})
    before = path.stat().st_mtime_ns

    changed = write_json_if_changed(path, {"generated_at": "t1", "a": 1, "when": "2027-01-01"})

    assert changed is False
    assert path.stat().st_mtime_ns == before


def test_write_json_if_changed_ignores_generated_at_by_default(tmp_path: Path):
    path = tmp_path / "file.json"
    write_json_if_changed(path, {"generated_at": "t1", "a": 1})

    assert write_json_if_changed(path, {"generated_at": "t2", "a": 1}) is False
    assert read_json(path)["generated_at"] == "t1"
    assert VOLATILE_KEYS == ("generated_at",)


def test_write_json_if_changed_rewrites_on_a_real_change_with_the_new_generated_at(
    tmp_path: Path,
):
    path = tmp_path / "file.json"
    write_json_if_changed(path, {"generated_at": "t1", "a": 1})

    assert write_json_if_changed(path, {"generated_at": "t2", "a": 2}) is True
    assert read_json(path) == {"generated_at": "t2", "a": 2}


def test_write_json_if_changed_detects_added_and_removed_keys(tmp_path: Path):
    path = tmp_path / "file.json"
    write_json_if_changed(path, {"a": 1})

    assert write_json_if_changed(path, {"a": 1, "b": 2}) is True
    assert write_json_if_changed(path, {"a": 1}) is True


def test_write_json_if_changed_with_custom_ignore(tmp_path: Path):
    path = tmp_path / "file.json"
    write_json_if_changed(path, {"generated_at": "t1", "note": "x"}, ignore=("note",))

    assert (
        write_json_if_changed(path, {"generated_at": "t1", "note": "y"}, ignore=("note",)) is False
    )
    assert (
        write_json_if_changed(path, {"generated_at": "t2", "note": "x"}, ignore=("note",)) is True
    )


@pytest.mark.parametrize("damage", ["{broken", "[1]", ""])
def test_write_json_if_changed_rewrites_an_unreadable_file_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, damage: str
):
    path = tmp_path / "file.json"
    path.write_text(damage, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert write_json_if_changed(path, {"a": 1}) is True

    assert read_json(path) == {"a": 1}
    assert "file.json" in caplog.text
