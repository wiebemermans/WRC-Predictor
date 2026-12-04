import logging

import pandas as pd
import pytest
from event_builder import write_synthetic_tables

from wrc_predictor.data import store
from wrc_predictor.data.schema import empty
from wrc_predictor.exploration.quality import QUALITY_COLUMNS
from wrc_predictor.exploration.run import TABLES_USED, load_inputs, run_exploration

FEW = {"resamples": 20, "seed": 1}


def test_run_exploration_writes_the_quality_csv_and_a_rerun_is_identical(tmp_path, caplog):
    write_synthetic_tables(tmp_path / "tables")
    output = tmp_path / "out"
    with caplog.at_level(logging.INFO):
        results = run_exploration(tmp_path / "tables", output, 2023, **FEW)

    path = output / "exploration" / "quality_seasons.csv"
    assert list(results) == ["quality_seasons"]
    assert "Wrote 1 CSV files" in caplog.text
    written = pd.read_csv(path)
    assert list(written.columns) == list(QUALITY_COLUMNS)
    assert written["season"].tolist() == [2022, 2023]
    first = path.read_bytes()
    assert b"\r" not in first

    run_exploration(tmp_path / "tables", output, 2023, **FEW)
    assert path.read_bytes() == first


def test_load_inputs_gives_the_frames_and_the_tables_once(tmp_path):
    write_synthetic_tables(tmp_path / "tables")
    inputs = load_inputs(tmp_path / "tables")
    assert len(inputs.events) == 4
    assert len(inputs.mode_a) == 12  # 3 RC1 cars in each of the 4 stored events
    assert set(inputs.tables) == set(TABLES_USED)


def test_run_exploration_without_a_stored_event_with_data_raises(tmp_path):
    store.write_calendar(tmp_path, 2022, empty("events"))
    with pytest.raises(ValueError, match="No stored event with data"):
        run_exploration(tmp_path, tmp_path / "out", 2022, **FEW)
    assert not (tmp_path / "out").exists()
