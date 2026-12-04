import logging

import pandas as pd
import pytest
from event_builder import EventBuilder, frame, write_synthetic_tables

from wrc_predictor.data import store
from wrc_predictor.data.schema import empty
from wrc_predictor.exploration.quality import QUALITY_COLUMNS
from wrc_predictor.exploration.run import TABLES_USED, load_inputs, run_exploration

FEW = {"resamples": 20, "seed": 1}


CSV_NAMES = [
    "quality_seasons",
    "leader_wins",
    "winner_position",
    "retirement_rates",
    "retirement_dispersion",
    "retirement_persistence",
    "retirement_hazard",
    "rejoin",
    "road_rules",
    "road_effect",
    "stage_noise",
    "signals_summary",
    "noise_floor",
    "history_value",
]


def test_run_exploration_writes_the_csvs_and_a_rerun_is_identical(tmp_path, caplog):
    write_synthetic_tables(tmp_path / "tables")
    output = tmp_path / "out"
    with caplog.at_level(logging.INFO):
        results = run_exploration(tmp_path / "tables", output, 2023, **FEW)

    assert list(results) == CSV_NAMES
    assert f"Wrote {len(CSV_NAMES)} CSV files" in caplog.text
    folder = output / "exploration"
    assert sorted(path.name for path in folder.iterdir()) == sorted(f"{n}.csv" for n in CSV_NAMES)
    quality = pd.read_csv(folder / "quality_seasons.csv")
    assert list(quality.columns) == list(QUALITY_COLUMNS)
    assert quality["season"].tolist() == [2022, 2023]
    assert "all" in pd.read_csv(folder / "leader_wins.csv")["dimension"].tolist()
    assert pd.read_csv(folder / "retirement_rates.csv")["observations"].max() == 12
    first = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert all(b"\r" not in content for content in first.values())

    run_exploration(tmp_path / "tables", output, 2023, **FEW)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == first


def holdout_event():
    """A 2024 event in which a car retires: it would change the retirement tables."""
    builder = EventBuilder(2024, 9).entry(1).entry(2).entry(3)
    for number in (1, 2, 3):
        builder.stage(number).road_order(number, 1, 2, 3)
    builder.times(1, {n: 60_000 for n in (1, 2, 3)}).times(2, {n: 61_000 for n in (1, 2, 3)})
    builder.times(3, {1: 59_000}).time(3, 2, None)
    return builder.classify(1, 2).tables()


def holdout_calendar():
    row = {
        "season": 2024,
        "event_id": 9,
        "round": 1,
        "name": "Rally 9",
        "country_iso3": "FIN",
        "start_date": "2024-03-01",
        "surface": "gravel",
        "surface_raw": "Gravel",
        "has_data": True,
    }
    return frame("events", [row])


def test_items_2_to_6_do_not_use_the_holdout_seasons(tmp_path):
    write_synthetic_tables(tmp_path / "plain")
    write_synthetic_tables(tmp_path / "with_2024")
    store.write_event_tables(tmp_path / "with_2024", 2024, 9, holdout_event())
    store.write_calendar(tmp_path / "with_2024", 2024, holdout_calendar())
    inputs = load_inputs(tmp_path / "with_2024")
    assert 2024 in {event.season for event in inputs.events}
    assert inputs.cutoffs["season"].max() == 2023

    run_exploration(tmp_path / "plain", tmp_path / "out_plain", 2023, **FEW)
    results = run_exploration(tmp_path / "with_2024", tmp_path / "out_2024", 2023, **FEW)
    for name in CSV_NAMES[1:]:  # the data quality covers all seasons
        plain = (tmp_path / "out_plain" / "exploration" / f"{name}.csv").read_bytes()
        assert (tmp_path / "out_2024" / "exploration" / f"{name}.csv").read_bytes() == plain
    seasons = results["retirement_rates"].query("dimension == 'season'")["group"].unique()
    assert sorted(seasons) == ["2022", "2023"]
    assert results["quality_seasons"]["season"].tolist() == [2022, 2023, 2024]
    assert set(results["signals_summary"]["group"]) <= {"all", "2023", "1", "2-3", "gravel", "snow"}


def test_load_inputs_gives_the_frames_and_the_tables_once(tmp_path):
    write_synthetic_tables(tmp_path / "tables")
    inputs = load_inputs(tmp_path / "tables")
    assert len(inputs.events) == 4
    assert len(inputs.mode_a) == 12  # 3 RC1 cars in each of the 4 stored events
    assert inputs.cutoffs["event_id"].nunique() == 4
    assert set(inputs.tables) == set(TABLES_USED)


def test_run_exploration_without_an_event_in_the_validation_seasons_raises(tmp_path):
    store.write_event_tables(tmp_path, 2024, 9, holdout_event())
    store.write_calendar(tmp_path, 2024, holdout_calendar())
    with pytest.raises(ValueError, match="Items 2-6 need stored events up to 2023"):
        load_inputs(tmp_path)


def test_run_exploration_without_a_stored_event_with_data_raises(tmp_path):
    store.write_calendar(tmp_path, 2022, empty("events"))
    with pytest.raises(ValueError, match="No stored event with data"):
        run_exploration(tmp_path, tmp_path / "out", 2022, **FEW)
    assert not (tmp_path / "out").exists()
