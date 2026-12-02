from pathlib import Path

import pytest

from wrc_predictor import paths
from wrc_predictor.output import write_atomic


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
