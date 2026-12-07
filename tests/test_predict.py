import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from event_builder import (
    EventBuilder,
    changed_after,
    event_tables,
    leakage_event,
    write_synthetic_tables,
)

from wrc_predictor.data.schema import empty
from wrc_predictor.data.store import stored_event_tables
from wrc_predictor.evaluation.backtest import load_event_frames
from wrc_predictor.evaluation.frames import LABEL_COLUMNS, cutoff_frame, event_frame
from wrc_predictor.evaluation.model_selection import feature_event_frames
from wrc_predictor.evaluation.replay import Replay
from wrc_predictor.features.build import FEATURE_GROUPS, FeatureConfig
from wrc_predictor.features.inputs import (
    CAR_COLUMNS,
    FEATURE_OPTIONAL_TABLES,
    FEATURE_TABLES,
    load_feature_inputs,
)
from wrc_predictor.models.baselines import MODE_A_BASELINES
from wrc_predictor.models.predict import (
    LATEST_NAME,
    PREDICTIONS_DIR_NAME,
    SCHEMA_VERSION,
    format_prediction,
    mode_a_car_set,
    predict_mode_a,
    predict_mode_b,
    prediction_path,
    predictions_dir,
    saved_predictions,
    update_latest,
    write_prediction,
)
from wrc_predictor.models.specs import ModelSpec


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


# --- Building a prediction ---------------------------------------------------------------------

NOW = datetime(2022, 5, 31, 19, 17, 42, 500, tzinfo=UTC)
EVENT = {
    "season": 2022,
    "round": 2,
    "event_id": 2,
    "name": "Rally Two",
    "country": "Sweden",
    "country_iso3": "SWE",
    "surface": "snow",
    "start_date": pd.Timestamp("2022-06-01"),
    "finish_date": pd.Timestamp("2022-06-04"),
}
NO_HISTORY = pd.DataFrame()
PAYLOAD_KEYS = [
    "schema_version",
    "generated_at",
    "event",
    "mode",
    "stages_completed",
    "cutoff",
    "model",
    "inputs",
    "predictions",
]
MODE_A_ROW_KEYS = [
    "predicted_position",
    "entry_id",
    "driver_id",
    "car_number",
    "driver",
    "driver_code",
    "codriver",
    "team",
    "manufacturer",
    "entry_list_order",
    "best_shakedown_ms",
]
MODE_B_ROW_KEYS = [
    *MODE_A_ROW_KEYS,
    "current_position",
    "running",
    "rejoined",
    "stages_missed",
    "total_ms",
    "gap_to_leader_ms",
]


def named(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The entries with names, as the API delivers them (last names in capitals)."""
    entries = tables["entries"].copy()
    for entry_id, first, last in [(1, "Sébastien", "OGIER"), (2, "Elfyn", "EVANS")]:
        row = entries["entry_id"] == entry_id
        entries.loc[row, "driver_first_name"] = first
        entries.loc[row, "driver_last_name"] = last
        entries.loc[row, "driver_code"] = last[:3]
        entries.loc[row, "codriver_first_name"] = "Vincent"
        entries.loc[row, "codriver_last_name"] = "LANDAIS"
        entries.loc[row, "manufacturer"] = "Toyota"
        entries.loc[row, "entrant"] = "Toyota Gazoo Racing"
    entries.loc[entries["entry_id"] == 3, "driver_last_name"] = "ROVANPERA"
    return {**tables, "entries": entries}


def mode_a_builder() -> EventBuilder:
    """Cars 1-3 and a fourth RC1 car that is on no start list, plus a Rally2 car (9).

    The first stage in driving order is stage 2 of leg 1 (leg 2 holds stage 1).
    """
    return (
        EventBuilder(season=2022, event_id=2)
        .entry(1, entry_list_order=3)
        .entry(2, entry_list_order=1)
        .entry(3, entry_list_order=2)
        .entry(4, entry_list_order=4)
        .entry(9, rc1=False)
        .stage(1, leg=2)
        .stage(2, leg=1)
        .stage(3, leg=1)
        .start_list(1, 2, 3, 1, 9)
        .start_list(2, 1, 2, 3, 4)
        .shakedown(1, 90000, 89000)
        .shakedown(3, 91000)
    )


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return named(mode_a_builder().tables())


def hist_frame(event_id: int, start: str, classify: tuple[int, ...], round_: int = 1):
    event = {**EVENT, "event_id": event_id, "round": round_, "start_date": pd.Timestamp(start)}
    return event_frame(event, named(event_tables(2022, event_id, classify=classify)))


def mode_b_history() -> pd.DataFrame:
    tables = named(event_tables(2022, 1, classify=(3, 2, 1)))
    replay = Replay(tables)
    mode_a = event_frame({**EVENT, "event_id": 1, "start_date": pd.Timestamp("2022-03-01")}, tables)
    return cutoff_frame(mode_a, replay, 2)


def check_json_types(value) -> None:
    """Only plain JSON types: nothing numpy, no pd.NA."""
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        for item in value.values():
            check_json_types(item)
    elif isinstance(value, list):
        for item in value:
            check_json_types(item)
    else:
        assert value is None or type(value) in (bool, int, float, str), type(value)


# --- mode_a_car_set


def test_car_set_is_the_rc1_entries_on_the_start_list_of_the_first_stage_leg(tables):
    cars = mode_a_car_set(tables)

    # Car 4 is not on the start list of leg 1 and car 9 is not RC1. Leg 2 would list car 4.
    assert cars.tolist() == [1, 2, 3]
    assert cars.name == "entry_id"
    assert cars.dtype == "int64"


def test_car_set_without_a_start_list_is_every_rc1_entry():
    tables = EventBuilder().entry(3).entry(1).entry(9, rc1=False).stage(1).tables()

    assert mode_a_car_set(tables).tolist() == [1, 3]


def test_car_set_ignores_start_lists_of_other_legs():
    tables = mode_a_builder().tables()
    tables["start_lists"] = tables["start_lists"][tables["start_lists"]["leg_id"] == 102]

    assert mode_a_car_set(tables).tolist() == [1, 2, 3, 4]


def test_car_set_without_stages_is_every_rc1_entry():
    tables = EventBuilder().entry(1).entry(2).start_list(1, 1).tables()

    assert mode_a_car_set(tables).tolist() == [1, 2]


def test_car_set_with_a_start_list_without_rc1_cars_uses_all_rc1_and_warns(caplog):
    tables = EventBuilder().entry(1).entry(2).entry(9, rc1=False).stage(1).start_list(1, 9).tables()

    with caplog.at_level(logging.WARNING):
        cars = mode_a_car_set(tables)

    assert cars.tolist() == [1, 2]
    assert "no RC1 entry" in caplog.text


def test_car_set_without_rc1_entries_raises():
    tables = EventBuilder().entry(9, rc1=False).stage(1).tables()

    with pytest.raises(ValueError, match="no RC1 entry"):
        mode_a_car_set(tables)


# --- predict_mode_a


def test_mode_a_payload_has_the_documented_keys_and_values(tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    assert list(payload) == PAYLOAD_KEYS
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["generated_at"] == "2022-05-31T19:17:42+00:00"
    assert payload["event"] == {
        "season": 2022,
        "round": 2,
        "event_id": 2,
        "name": "Rally Two",
        "country": "Sweden",
        "surface": "snow",
        "start_date": "2022-06-01",
        "finish_date": "2022-06-04",
    }
    assert payload["mode"] == "A"
    assert payload["stages_completed"] == 0
    assert payload["cutoff"] is None
    assert payload["model"] == {"name": "championship", "kind": "baseline"}
    assert payload["inputs"] == {
        "rc1_entries": 4,
        "start_list": "Published",
        "shakedown_cars": 2,
        "history_events": 0,
    }
    check_json_types(payload)
    assert json.loads(json.dumps(payload)) == payload


def test_mode_a_rows_follow_the_predicted_order_with_names_and_missing_values(tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    rows = payload["predictions"]
    assert [row["predicted_position"] for row in rows] == [1, 2, 3]
    assert [row["entry_id"] for row in rows] == [2, 3, 1]  # the entry list order
    assert all(list(row) == MODE_A_ROW_KEYS for row in rows)
    assert rows[2] == {
        "predicted_position": 3,
        "entry_id": 1,
        "driver_id": 101,
        "car_number": "1",
        "driver": "Sébastien OGIER",
        "driver_code": "OGI",
        "codriver": "Vincent LANDAIS",
        "team": "Toyota Gazoo Racing",
        "manufacturer": "Toyota",
        "entry_list_order": 3,
        "best_shakedown_ms": 89000,
    }
    assert rows[1]["driver"] == "ROVANPERA"  # a missing first name is left out
    assert rows[1]["codriver"] is None
    assert rows[1]["team"] is None
    assert rows[1]["best_shakedown_ms"] == 91000
    assert rows[0]["best_shakedown_ms"] is None


def test_mode_a_finish_date_may_be_missing(tables):
    event = {**EVENT, "finish_date": pd.NaT}

    payload = predict_mode_a(event, tables, NO_HISTORY, "championship", now=NOW)

    assert payload["event"]["finish_date"] is None
    check_json_types(payload)


def test_mode_a_championship_uses_the_points_of_earlier_events(tables):
    history = pd.concat([hist_frame(1, "2022-03-01", (3, 2, 1))], ignore_index=True)

    payload = predict_mode_a(EVENT, tables, history, "championship", now=NOW)

    # Car 3 won the only earlier event, then car 2; without history the order was 2, 3, 1.
    assert [row["entry_id"] for row in payload["predictions"]] == [3, 2, 1]
    assert payload["inputs"]["history_events"] == 1


def test_mode_a_ignores_history_that_starts_on_or_after_the_event(tables):
    before = pd.concat([hist_frame(1, "2022-03-01", (3, 2, 1))], ignore_index=True)
    with_later = pd.concat(
        [
            before,
            hist_frame(3, "2022-06-01", (1, 2, 3), round_=2),  # starts the same day
            hist_frame(4, "2022-09-01", (1, 2, 3), round_=3),
        ],
        ignore_index=True,
    )

    expected = predict_mode_a(EVENT, tables, before, "championship", now=NOW)
    payload = predict_mode_a(EVENT, tables, with_later, "championship", now=NOW)

    assert payload == expected
    assert payload["inputs"]["history_events"] == 1


def test_mode_a_does_not_modify_the_history(tables):
    history = hist_frame(1, "2022-03-01", (3, 2, 1))
    before = history.copy()

    predict_mode_a(EVENT, tables, history, "championship", now=NOW)

    pd.testing.assert_frame_equal(history, before)


def test_mode_a_other_models(tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "shakedown", now=NOW)

    # Cars with a shakedown time first (fastest first), the car without one last.
    assert [row["entry_id"] for row in payload["predictions"]] == [1, 3, 2]
    assert payload["model"]["name"] == "shakedown"


def test_mode_a_unknown_model_raises_and_lists_the_choices(tables):
    with pytest.raises(ValueError, match="current_order") as error:
        predict_mode_a(EVENT, tables, NO_HISTORY, "current_order", now=NOW)
    assert "championship" in str(error.value)
    with pytest.raises(ValueError, match="Unknown mode A model"):
        predict_mode_a(EVENT, tables, NO_HISTORY, "nonsense", now=NOW)


def test_naive_now_raises(tables):
    with pytest.raises(ValueError, match="timezone-aware"):
        predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=datetime(2022, 5, 31))


def test_mode_a_without_a_shakedown_or_start_list():
    tables = EventBuilder(season=2022, event_id=2).entry(1).entry(2).stage(1).tables()

    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    assert payload["inputs"]["start_list"] is None
    assert payload["inputs"]["shakedown_cars"] == 0
    assert all(row["best_shakedown_ms"] is None for row in payload["predictions"])


def test_mode_a_works_without_stage_times_or_results(tables):
    assert tables["stage_times"].empty
    assert tables["results"].empty

    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    assert len(payload["predictions"]) == 3


def test_mode_a_never_reads_labels(tables):
    expected = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)
    entries = tables["entries"].copy()
    entries["final_status"] = "Retired"
    entries.loc[entries["entry_id"] == 2, "final_status"] = "NonStarter"
    results = EventBuilder(season=2022, event_id=2).classify(1, 3).tables()["results"]
    changed = {**tables, "entries": entries, "results": results}

    assert predict_mode_a(EVENT, changed, NO_HISTORY, "championship", now=NOW) == expected


def test_mode_a_ignores_stage_data_of_an_event_that_has_started(tables):
    expected = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)
    started = mode_a_builder().times(1, {2: 60000, 3: 61000}).times(2, {2: 59000}).classify(2, 1)

    payload = predict_mode_a(EVENT, named(started.tables()), NO_HISTORY, "championship", now=NOW)

    assert payload == expected


# --- predict_mode_a with a model

SPEC = ModelSpec("ridge", "kept", params={"alpha": 100.0}, half_life=2.0)
SPEC_NAME = "ridge_a100_kept_h2"


def test_model_spec_name_is_the_documented_final_model():
    assert SPEC.name == SPEC_NAME


def test_model_without_history_is_the_championship_with_a_model_block(tables):
    expected = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    payload = predict_mode_a(EVENT, tables, NO_HISTORY, SPEC, now=NOW)

    assert payload["model"] == {"name": SPEC_NAME, "kind": "model"}
    assert payload == {**expected, "model": {"name": SPEC_NAME, "kind": "model"}}
    check_json_types(payload)
    assert json.loads(json.dumps(payload)) == payload


def test_model_with_an_empty_typed_history_is_the_championship(tables):
    expected = predict_mode_a(EVENT, tables, NO_HISTORY, SPEC, now=NOW)
    typed = pd.DataFrame(columns=list(CAR_COLUMNS))

    payload = predict_mode_a(EVENT, tables, typed, SPEC, now=NOW)

    assert payload == expected
    assert payload["inputs"]["history_events"] == 0


def test_model_history_needs_the_cars_table_columns(tables):
    mode_a_frame = hist_frame(1, "2022-03-01", (3, 2, 1))

    with pytest.raises(ValueError, match="lacks the cars-table columns"):
        predict_mode_a(EVENT, tables, mode_a_frame, SPEC, now=NOW)


def test_model_does_not_modify_the_history(tmp_path: Path):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path)
    history = load_feature_inputs(tmp_path).cars
    before = history.copy()

    predict_mode_a(event, tables, history, SPEC, now=NOW)

    pd.testing.assert_frame_equal(history, before)


def live_event(tables_dir: Path, event_id: int = 4):
    """A stored event as the event to predict: its calendar row and its tables (default: last)."""
    stored = stored_event_tables(tables_dir, FEATURE_TABLES, FEATURE_OPTIONAL_TABLES)
    return next((row, tables) for row, tables in stored if row["event_id"] == event_id)


def backtest_ranks(tables_dir: Path, event: dict) -> tuple[dict[int, float], object]:
    """The backtest's way: features on every stored event, fit on earlier events, predict."""
    config = FeatureConfig(groups=tuple(FEATURE_GROUPS))
    frames = feature_event_frames(load_feature_inputs(tables_dir), config)
    live = next(frame for frame in frames if frame.event_id == event["event_id"])
    earlier = pd.concat(
        [frame.mode_a for frame in frames if frame.start_date < live.start_date],
        ignore_index=True,
    )
    predictor = SPEC.predictor().fit(earlier)
    frame = live.mode_a.drop(columns=list(LABEL_COLUMNS))
    ranks = predictor.predict(frame)
    expected = dict(zip(frame["entry_id"], ranks.reindex(frame.index).tolist(), strict=True))
    return expected, predictor


def predicted_positions(payload: dict) -> dict[int, float]:
    return {row["entry_id"]: row["predicted_position"] for row in payload["predictions"]}


@pytest.mark.parametrize("event_id", [2, 3, 4])
def test_model_prediction_equals_the_backtest_path(tmp_path: Path, event_id: int):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path, event_id)
    cars = load_feature_inputs(tmp_path).cars
    assert cars["event_id"].nunique() == 4  # the history also holds the event itself and later ones

    payload = predict_mode_a(event, tables, cars, SPEC, now=NOW)

    expected, predictor = backtest_ranks(tmp_path, event)
    assert predicted_positions(payload) == expected
    # The model really fitted: the prediction is not the championship fallback.
    predictor.fitted_model_for(event["start_date"], event["season"])
    assert payload["model"] == {"name": SPEC_NAME, "kind": "model"}
    assert payload["inputs"]["history_events"] == event_id - 1  # the ids follow the dates
    check_json_types(payload)


def test_model_prediction_is_not_the_championship_order_once_it_has_history(tmp_path: Path):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path, 3)  # the championship leads with car 1, the model not
    cars = load_feature_inputs(tmp_path).cars

    model = predict_mode_a(event, tables, cars, SPEC, now=NOW)
    championship = predict_mode_a(event, tables, cars, "championship", now=NOW)

    assert [row["entry_id"] for row in model["predictions"]] == [2, 1, 3]
    assert [row["entry_id"] for row in championship["predictions"]] == [1, 3, 2]
    assert model["inputs"]["history_events"] == 2


def test_model_prediction_ignores_the_event_itself_and_later_events(tmp_path: Path):
    write_synthetic_tables(tmp_path)
    cars = load_feature_inputs(tmp_path).cars
    for event_id in (2, 3, 4):
        event, tables = live_event(tmp_path, event_id)
        earlier = cars[cars["start_date"] < pd.Timestamp(event["start_date"])]
        assert 0 < len(earlier) < len(cars)

        with_all = predict_mode_a(event, tables, cars, SPEC, now=NOW)
        with_earlier = predict_mode_a(event, tables, earlier, SPEC, now=NOW)

        assert with_all == with_earlier


def test_model_ignores_stage_data_of_an_event_that_has_started(tmp_path: Path):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path)
    cars = load_feature_inputs(tmp_path).cars
    before_start = {
        **tables,
        **{name: empty(name) for name in ("stage_times", "stage_results", "results")},
    }
    assert not tables["stage_times"].empty

    expected = predict_mode_a(event, before_start, cars, SPEC, now=NOW)

    assert predict_mode_a(event, tables, cars, SPEC, now=NOW) == expected


def test_model_never_reads_labels(tmp_path: Path):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path)
    cars = load_feature_inputs(tmp_path).cars
    expected = predict_mode_a(event, tables, cars, SPEC, now=NOW)
    entries = tables["entries"].copy()
    entries["final_status"] = "Retired"
    entries.loc[entries["entry_id"] == 2, "final_status"] = "NonStarter"
    results = EventBuilder(season=2023, event_id=4).classify(2).tables()["results"]
    changed = {**tables, "entries": entries, "results": results}

    assert predict_mode_a(event, changed, cars, SPEC, now=NOW) == expected


@pytest.mark.parametrize("name", sorted(MODE_A_BASELINES))
def test_baselines_read_the_cars_table_like_the_mode_a_frames(tmp_path: Path, name: str):
    write_synthetic_tables(tmp_path)
    event, tables = live_event(tmp_path)
    frames = load_event_frames(tmp_path, cutoffs=False)
    mode_a = pd.concat([item.mode_a for item in frames], ignore_index=True)

    from_frames = predict_mode_a(event, tables, mode_a, name, now=NOW)
    from_cars = predict_mode_a(event, tables, load_feature_inputs(tmp_path).cars, name, now=NOW)

    assert from_cars == from_frames
    assert from_cars["model"] == {"name": name, "kind": "baseline"}
    assert from_cars["inputs"]["history_events"] == 3


# --- predict_mode_b


@pytest.fixture
def three_stages() -> dict[str, pd.DataFrame]:
    return event_tables(2022, 2)  # car 1 fastest, then 2, then 3; stages of 8, 12 and 10 km


def test_mode_b_payload_and_cutoff_block(three_stages):
    payload = predict_mode_b(EVENT, three_stages, 2, mode_b_history(), "current_order", now=NOW)

    assert list(payload) == PAYLOAD_KEYS
    assert payload["mode"] == "B"
    assert payload["stages_completed"] == 2
    assert payload["cutoff"] == {
        "stage_index": 2,
        "stage_number": 2,
        "stage_code": "SS2",
        "stage_name": None,
        "distance_share": 0.6667,
        "stages_planned": 3,
    }
    assert payload["model"] == {"name": "current_order", "kind": "baseline"}
    assert payload["inputs"]["history_events"] == 1
    assert payload["inputs"]["shakedown_cars"] == 3
    rows = payload["predictions"]
    assert [row["entry_id"] for row in rows] == [1, 2, 3]
    assert all(list(row) == MODE_B_ROW_KEYS for row in rows)
    assert rows[0]["current_position"] == 1
    assert rows[0]["running"] is True
    assert rows[0]["rejoined"] is False
    assert rows[0]["stages_missed"] == 0
    assert rows[0]["gap_to_leader_ms"] == 0
    assert rows[1]["gap_to_leader_ms"] == 2000  # 1 s slower on each of the 2 stages
    check_json_types(payload)
    assert json.loads(json.dumps(payload)) == payload


def test_mode_b_total_and_gap_come_from_the_replay(three_stages):
    payload = predict_mode_b(EVENT, three_stages, 1, NO_HISTORY, "current_order", now=NOW)

    first, second, third = payload["predictions"]
    # Stage 1 times: 60000 + 1000 * car + 100 * stage.
    assert first["total_ms"] == 61100
    assert second["total_ms"] == 62100
    assert second["gap_to_leader_ms"] == 1000
    assert third["gap_to_leader_ms"] == 2000


def test_mode_b_cancelled_stage_does_not_count_as_completed():
    tables = event_tables(2022, 2, cancel=2)

    at_cancelled = predict_mode_b(EVENT, tables, 2, NO_HISTORY, "current_order", now=NOW)
    after = predict_mode_b(EVENT, tables, 3, NO_HISTORY, "current_order", now=NOW)

    assert at_cancelled["stages_completed"] == 1
    assert at_cancelled["cutoff"]["stage_index"] == 2
    assert at_cancelled["cutoff"]["distance_share"] == round(8 / 30, 4)  # planned incl. SS2
    assert at_cancelled["cutoff"]["stages_planned"] == 3
    assert after["stages_completed"] == 2
    assert after["cutoff"]["distance_share"] == round(18 / 30, 4)


def test_mode_b_retired_car_is_out(three_stages):
    tables = {**three_stages}
    times = tables["stage_times"]
    # Car 3 has no time on stage 3: it retired there.
    tables["stage_times"] = times[~((times["entry_id"] == 3) & (times["stage_id"] == 1003))]

    payload = predict_mode_b(EVENT, tables, 3, NO_HISTORY, "current_order", now=NOW)

    last = payload["predictions"][-1]
    assert last["entry_id"] == 3
    assert last["running"] is False
    assert last["gap_to_leader_ms"] is None
    assert last["stages_missed"] == 1


@pytest.mark.parametrize("k", [0, 4, -1])
def test_mode_b_stage_index_outside_the_itinerary_raises(three_stages, k):
    with pytest.raises(ValueError, match="outside 1..3"):
        predict_mode_b(EVENT, three_stages, k, NO_HISTORY, "current_order", now=NOW)


def test_mode_b_unknown_model_and_naive_now_raise(three_stages):
    with pytest.raises(ValueError, match="Unknown mode B model"):
        predict_mode_b(EVENT, three_stages, 1, NO_HISTORY, "championship", now=NOW)
    with pytest.raises(ValueError, match="timezone-aware"):
        predict_mode_b(
            EVENT, three_stages, 1, NO_HISTORY, "current_order", now=datetime(2022, 5, 31)
        )


@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_mode_b_payload_is_the_same_whatever_happens_after_the_cutoff(k):
    tables = leakage_event().tables()
    expected = predict_mode_b(EVENT, tables, k, NO_HISTORY, "current_order", now=NOW)

    # Everything after k is changed, deleted or added; labels (final_status, results) change too.
    payload = predict_mode_b(
        EVENT, changed_after(tables, k), k, NO_HISTORY, "current_order", now=NOW
    )

    assert payload == expected


def running_event(partial: bool) -> dict[str, pd.DataFrame]:
    """Stages 1 and 2 are done; stage 3 is still running, with times for some cars if `partial`."""
    builder = (
        EventBuilder(season=2022, event_id=2)
        .entry(1)
        .entry(2)
        .entry(3)
        .stage(1)
        .stage(2)
        .stage(3, status="Running")
        .times(1, {1: 60000, 2: 61000})
        .times(2, {1: 62000, 2: 59000})
        .times(3, {1: 63000, 2: 64000})
    )
    if partial:  # car 1 has not driven stage 3 yet
        builder.time(2, 3, 5000).time(3, 3, 6000)
    return builder.tables()


def test_mode_b_ignores_a_running_stage_after_the_cutoff_with_partial_times():
    without, partial = running_event(False), running_event(True)
    assert len(partial["stage_times"]) > len(without["stage_times"])

    expected = predict_mode_b(EVENT, without, 2, NO_HISTORY, "current_order", now=NOW)
    payload = predict_mode_b(EVENT, partial, 2, NO_HISTORY, "current_order", now=NOW)

    assert payload == expected
    assert all(row["running"] for row in payload["predictions"])
    assert payload["stages_completed"] == 2


def test_mode_b_never_reads_labels(three_stages):
    expected = predict_mode_b(EVENT, three_stages, 2, NO_HISTORY, "current_order", now=NOW)
    entries = three_stages["entries"].copy()
    entries["final_status"] = "NonStarter"
    results = EventBuilder(season=2022, event_id=2).classify(3).tables()["results"]
    changed = {**three_stages, "entries": entries, "results": results}

    assert predict_mode_b(EVENT, changed, 2, NO_HISTORY, "current_order", now=NOW) == expected


# --- write_prediction and update_latest


def small(round_number: int, stages: int, event_id: int = 2, **extra) -> dict:
    """The part of a payload that the writing functions read, plus some content."""
    return {
        "generated_at": "2022-05-31T19:17:42+00:00",
        "event": {"season": 2022, "round": round_number, "event_id": event_id},
        "stages_completed": stages,
        **extra,
    }


def test_write_prediction_writes_a_new_file_and_latest(tmp_path: Path, tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    assert write_prediction(payload, tmp_path, overwrite=False) is True

    path = prediction_path(tmp_path, 2022, 2, 0)
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert b"\r" not in path.read_bytes()
    assert "Sébastien OGIER" in path.read_text(encoding="utf-8")  # no ASCII escapes
    assert (predictions_dir(tmp_path) / LATEST_NAME).read_bytes() == path.read_bytes()


def test_write_prediction_keeps_an_existing_file_without_overwrite(tmp_path: Path):
    write_prediction(small(2, 0, note="first"), tmp_path, overwrite=False)

    assert write_prediction(small(2, 0, note="second"), tmp_path, overwrite=False) is False

    content = json.loads(prediction_path(tmp_path, 2022, 2, 0).read_text(encoding="utf-8"))
    assert content["note"] == "first"


def test_write_prediction_with_overwrite_rewrites_only_on_change(tmp_path: Path):
    write_prediction(small(2, 0, note="first"), tmp_path, overwrite=True)
    path = prediction_path(tmp_path, 2022, 2, 0)
    before = path.read_bytes()

    # Same content, other generated_at: not rewritten, so the first moment stays.
    later = {**small(2, 0, note="first"), "generated_at": "2022-05-31T20:17:42+00:00"}
    assert write_prediction(later, tmp_path, overwrite=True) is False
    assert path.read_bytes() == before

    changed = {**small(2, 0, note="second"), "generated_at": "2022-05-31T21:17:42+00:00"}
    assert write_prediction(changed, tmp_path, overwrite=True) is True
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["note"] == "second"
    assert content["generated_at"] == "2022-05-31T21:17:42+00:00"
    assert (predictions_dir(tmp_path) / LATEST_NAME).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("overwrite", [False, True])
def test_write_prediction_refuses_to_overwrite_another_event(tmp_path: Path, overwrite: bool):
    write_prediction(small(2, 0, event_id=2), tmp_path, overwrite=False)
    path = prediction_path(tmp_path, 2022, 2, 0)
    before = path.read_bytes()

    with pytest.raises(ValueError, match="belongs to event 2, not event 99"):
        write_prediction(small(2, 0, event_id=99), tmp_path, overwrite=overwrite)

    assert path.read_bytes() == before


def test_write_prediction_with_a_corrupt_existing_file_raises(tmp_path: Path):
    touch(predictions_dir(tmp_path), "2022-02-00.json")
    (predictions_dir(tmp_path) / "2022-02-00.json").write_text("not json", encoding="utf-8")

    with pytest.raises(ValueError, match="2022-02-00.json"):
        write_prediction(small(2, 0), tmp_path, overwrite=True)


def test_latest_follows_the_chronologically_latest_file(tmp_path: Path):
    write_prediction(small(3, 2, note="round 3"), tmp_path, overwrite=False)
    latest = predictions_dir(tmp_path) / LATEST_NAME
    assert json.loads(latest.read_text(encoding="utf-8"))["note"] == "round 3"

    # Written later but chronologically earlier: latest stays.
    write_prediction(small(2, 9, event_id=7, note="round 2"), tmp_path, overwrite=False)
    write_prediction(small(3, 1, note="round 3 stage 1"), tmp_path, overwrite=False)
    assert json.loads(latest.read_text(encoding="utf-8"))["note"] == "round 3"

    write_prediction(small(3, 5, note="round 3 stage 5"), tmp_path, overwrite=False)
    assert json.loads(latest.read_text(encoding="utf-8"))["note"] == "round 3 stage 5"
    assert latest.read_bytes() == prediction_path(tmp_path, 2022, 3, 5).read_bytes()


def test_latest_is_not_rewritten_when_unchanged(tmp_path: Path):
    write_prediction(small(2, 0), tmp_path, overwrite=False)
    latest = predictions_dir(tmp_path) / LATEST_NAME
    stamp = latest.stat().st_mtime_ns

    assert update_latest(tmp_path) is False
    assert latest.stat().st_mtime_ns == stamp


def test_latest_is_rewritten_when_it_differs(tmp_path: Path):
    write_prediction(small(2, 0, note="a"), tmp_path, overwrite=False)
    latest = predictions_dir(tmp_path) / LATEST_NAME
    latest.write_text("stale", encoding="utf-8")

    assert update_latest(tmp_path) is True
    assert latest.read_bytes() == prediction_path(tmp_path, 2022, 2, 0).read_bytes()


def test_latest_without_any_prediction(tmp_path: Path):
    assert update_latest(tmp_path) is False
    touch(predictions_dir(tmp_path), "notes.txt")

    assert update_latest(tmp_path) is False
    assert not (predictions_dir(tmp_path) / LATEST_NAME).exists()


# --- format_prediction


def test_format_prediction_mode_a(tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, "championship", now=NOW)

    lines = format_prediction(payload).splitlines()

    assert lines[0] == (
        "Rally Two (2022, round 2), mode A, before the first stage, baseline championship"
    )
    assert lines[1].split() == ["Pos", "No.", "Driver", "Team"]
    assert lines[2].split() == ["1", "2", "Elfyn", "EVANS", "Toyota"]
    assert lines[3].split() == ["2", "3", "ROVANPERA", "-"]
    assert lines[4].split() == ["3", "1", "Sébastien", "OGIER", "Toyota"]
    assert len(lines) == 5
    # The columns line up.
    assert lines[2].index("Elfyn") == lines[1].index("Driver")


def test_format_prediction_names_a_model(tables):
    payload = predict_mode_a(EVENT, tables, NO_HISTORY, SPEC, now=NOW)

    heading = format_prediction(payload).splitlines()[0]

    assert heading == (
        f"Rally Two (2022, round 2), mode A, before the first stage, model {SPEC_NAME}"
    )


def test_format_prediction_mode_b_has_position_now_and_gap(three_stages):
    tables = {**three_stages}
    times = tables["stage_times"]
    tables["stage_times"] = times[~((times["entry_id"] == 3) & (times["stage_id"] == 1003))]
    payload = predict_mode_b(EVENT, tables, 3, NO_HISTORY, "current_order", now=NOW)

    lines = format_prediction(payload).splitlines()

    assert lines[0] == (
        "Rally Two (2022, round 2), mode B, after SS3 (3 of 3 stages, 100% of the distance), "
        "baseline current_order"
    )
    assert lines[1].split() == ["Pos", "No.", "Driver", "Team", "Now", "Gap"]
    assert lines[2].split() == ["1", "1", "D101", "-", "1", "+0.0"]
    assert lines[3].split() == ["2", "2", "D102", "-", "2", "+3.0"]
    assert lines[4].split() == ["3", "3", "D103", "-", "out", "-"]


@pytest.mark.parametrize(
    ("gap_ms", "text"),
    [
        (0, "+0.0"),
        (12_345, "+12.3"),
        (59_999, "+59.9"),
        (62_300, "+1:02.3"),
        (3_723_400, "+1:02:03.4"),
    ],
)
def test_format_prediction_gap_formats(gap_ms: int, text: str):
    payload = {
        "event": {"name": "R", "season": 2022, "round": 1},
        "model": {"name": "current_order", "kind": "baseline"},
        "mode": "B",
        "stages_completed": 1,
        "cutoff": {
            "stage_code": None,
            "stage_number": 1,
            "stages_planned": 2,
            "distance_share": 0.5,
        },
        "predictions": [
            {
                "predicted_position": 1,
                "car_number": "1",
                "driver": "A B",
                "manufacturer": None,
                "team": "Team",
                "current_position": 1,
                "running": True,
                "gap_to_leader_ms": gap_ms,
            },
        ],
    }

    output = format_prediction(payload)

    assert output.splitlines()[0].startswith("R (2022, round 1), mode B, after stage 1 (1 of 2")
    assert output.splitlines()[2].split() == ["1", "1", "A", "B", "Team", "1", text]
