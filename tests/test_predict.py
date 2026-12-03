from pathlib import Path

import pytest

from wrc_predictor.models.predict import (
    LATEST_NAME,
    PREDICTIONS_DIR_NAME,
    SCHEMA_VERSION,
    prediction_path,
    predictions_dir,
    saved_predictions,
)


def touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("{}", encoding="utf-8")


def test_constants():
    assert SCHEMA_VERSION == 1
    assert PREDICTIONS_DIR_NAME == "predictions"
    assert LATEST_NAME == "latest.json"


def test_predictions_dir_is_a_subfolder_of_the_output_dir(tmp_path: Path):
    assert predictions_dir(tmp_path) == tmp_path / "predictions"


@pytest.mark.parametrize(
    ("season", "round_number", "stages", "name"),
    [
        (2027, 1, 0, "2027-01-00.json"),
        (2027, 1, 5, "2027-01-05.json"),
        (2026, 13, 22, "2026-13-22.json"),
        (2027, 3, 123, "2027-03-123.json"),
    ],
)
def test_prediction_path_zero_pads_round_and_stages(
    tmp_path: Path, season: int, round_number: int, stages: int, name: str
):
    assert prediction_path(tmp_path, season, round_number, stages) == (
        tmp_path / "predictions" / name
    )


def test_saved_predictions_without_a_folder_is_empty(tmp_path: Path):
    assert saved_predictions(tmp_path) == []
    assert saved_predictions(tmp_path / "missing") == []


def test_saved_predictions_returns_keys_and_paths_sorted(tmp_path: Path):
    folder = predictions_dir(tmp_path)
    touch(folder, "2027-02-00.json", "2026-13-04.json", "2027-01-10.json", "2027-01-02.json")

    assert saved_predictions(tmp_path) == [
        ((2026, 13, 4), folder / "2026-13-04.json"),
        ((2027, 1, 2), folder / "2027-01-02.json"),
        ((2027, 1, 10), folder / "2027-01-10.json"),
        ((2027, 2, 0), folder / "2027-02-00.json"),
    ]


def test_saved_predictions_sorts_numerically_not_by_name(tmp_path: Path):
    folder = predictions_dir(tmp_path)
    touch(folder, "2027-01-100.json", "2027-01-99.json")

    assert [key for key, _ in saved_predictions(tmp_path)] == [(2027, 1, 99), (2027, 1, 100)]


def test_saved_predictions_ignores_latest_and_other_names(tmp_path: Path):
    folder = predictions_dir(tmp_path)
    touch(
        folder,
        "latest.json",
        "2027-01-00.json",
        "2027-01-00.json.tmp",
        "2027-1-00.json",
        "2027-01-0.json",
        "27-01-00.json",
        "20270-01-00.json",
        "2027-01-00.JSON",
        "x2027-01-00.json",
        "2027-01-00-old.json",
        "notes.txt",
    )

    assert [path.name for _, path in saved_predictions(tmp_path)] == ["2027-01-00.json"]


def test_saved_predictions_ignores_folders_with_a_matching_name(tmp_path: Path):
    folder = predictions_dir(tmp_path)
    touch(folder, "2027-01-00.json")
    (folder / "2027-01-01.json").mkdir()

    assert [key for key, _ in saved_predictions(tmp_path)] == [(2027, 1, 0)]
