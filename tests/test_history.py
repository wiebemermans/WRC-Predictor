import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from event_builder import EventBuilder, frame

from wrc_predictor.data import store
from wrc_predictor.evaluation.history import (
    HISTORY_NAME,
    evaluate_predictions,
    format_history,
    history_path,
    score_prediction,
    write_history,
)
from wrc_predictor.evaluation.metrics import score_event
from wrc_predictor.evaluation.target import final_order
from wrc_predictor.models.predict import prediction_path
from wrc_predictor.output import read_json, write_json

NOW = datetime(2022, 7, 1, 12, 0, tzinfo=UTC)
LATER = datetime(2022, 7, 2, 12, 0, tzinfo=UTC)


def rally(event_id: int, *, season: int = 2022, classify=(1, 2, 3)) -> dict[str, pd.DataFrame]:
    """Cars 1-4 start (car 4 is out after stage 1), RC1 car 5 never starts."""
    builder = EventBuilder(season=season, event_id=event_id)
    for car in range(1, 6):
        builder.entry(car)
    builder.stage(1).stage(2)
    for car in (1, 2, 3, 4):
        builder.time(car, 1, 60_000 + 1_000 * car)
    for car in (1, 2, 3):
        builder.time(car, 2, 60_000 + 1_000 * car)
    builder.time(4, 2, None)
    tables = builder.classify(*classify).tables()
    entries = tables["entries"]
    entries["driver_first_name"] = "Driver"
    entries["driver_last_name"] = "CAR" + entries["entry_id"].astype(str)
    return tables


def store_events(tables_dir: Path, season: int, events: list[tuple[int, int, dict | None]]) -> None:
    """Store `(event_id, round, tables)` per event; `tables=None` is listed but without data."""
    rows = []
    for event_id, round_number, tables in events:
        if tables is not None:
            store.write_event_tables(tables_dir, season, event_id, tables)
        rows.append(
            {
                "season": season,
                "event_id": event_id,
                "round": round_number,
                "name": f"Rally {event_id}",
                "start_date": f"{season}-0{round_number}-01",
                "has_data": tables is not None,
            }
        )
    store.write_calendar(tables_dir, season, frame("events", rows))


def event_info(event_id: int, *, season: int = 2022, round_number: int = 1) -> dict:
    return {
        "season": season,
        "round": round_number,
        "event_id": event_id,
        "name": f"Rally {event_id}",
        "country": None,
        "surface": None,
        "start_date": f"{season}-0{round_number}-01",
        "finish_date": f"{season}-0{round_number}-03",
    }


def prediction_payload(
    event_id: int,
    order: list[int],
    *,
    season: int = 2022,
    round_number: int = 1,
    stages: int = 0,
    model: str = "championship",
) -> dict:
    """A prediction payload (schema version 1): the cars in `order`, best first."""
    mode_b = stages > 0
    rows = []
    for position, entry_id in enumerate(order, start=1):
        row = {
            "predicted_position": position,
            "entry_id": entry_id,
            "driver_id": entry_id + 100,
            "car_number": str(entry_id),
            "driver": f"Driver CAR{entry_id}",
            "driver_code": None,
            "codriver": None,
            "team": "Team",
            "manufacturer": "Maker",
            "entry_list_order": entry_id,
            "best_shakedown_ms": None,
        }
        if mode_b:
            row |= {
                "current_position": position,
                "running": True,
                "rejoined": False,
                "stages_missed": 0,
                "total_ms": 60_000 * position,
                "gap_to_leader_ms": 1_000 * (position - 1),
            }
        rows.append(row)
    cutoff = {
        "stage_index": stages,
        "stage_number": stages,
        "stage_code": f"SS{stages}",
        "stage_name": None,
        "distance_share": 0.5,
        "stages_planned": 2,
    }
    return {
        "schema_version": 1,
        "generated_at": "2022-06-01T10:00:00+00:00",
        "event": event_info(event_id, season=season, round_number=round_number),
        "mode": "B" if mode_b else "A",
        "stages_completed": stages,
        "cutoff": cutoff if mode_b else None,
        "model": {"name": model, "kind": "baseline"},
        "inputs": {
            "rc1_entries": len(order),
            "start_list": None,
            "shakedown_cars": 0,
            "history_events": 0,
        },
        "predictions": rows,
    }


def save_prediction(output_dir: Path, payload: dict) -> Path:
    event = payload["event"]
    path = prediction_path(output_dir, event["season"], event["round"], payload["stages_completed"])
    write_json(path, payload)
    return path


def labels_of(*, classified: tuple[int, ...], others: tuple[int, ...] = ()) -> pd.DataFrame:
    """Labels like `final_order`: the classified entry ids in rank order, then the others."""
    ids = [*classified, *others]
    return pd.DataFrame(
        {
            "entry_id": ids,
            "classified": [i < len(classified) for i in range(len(ids))],
            "classified_rank": pd.array(
                [*range(1, len(classified) + 1), *[None] * len(others)], dtype="Int64"
            ),
            "final_rank": range(1, len(ids) + 1),
        }
    )


def rows_of(*entry_ids: int) -> dict:
    """A minimal prediction: the cars in order, best first."""
    return {
        "predictions": [
            {"entry_id": entry_id, "predicted_position": position}
            for position, entry_id in enumerate(entry_ids, start=1)
        ]
    }


# --- score_prediction ------------------------------------------------------------------------


def test_identical_car_sets_equal_score_event_on_full_labels():
    labels = final_order(rally(1))
    scored = score_prediction(rows_of(2, 1, 4, 3), labels)

    # Cars 1-4 are predicted 2nd, 1st, 4th and 3rd.
    expected = score_event(labels, pd.Series([2, 1, 4, 3], index=labels.index))
    assert scored["cars_scored"] == 4
    assert scored["not_in_result"] == []
    assert scored["not_in_prediction"] == []
    for key, value in expected.items():
        assert scored["scores"][key] == pytest.approx(value)


def test_perfect_prediction():
    scored = score_prediction(rows_of(1, 2, 3, 4), final_order(rally(1)))

    assert scored["scores"]["mae"] == 0
    assert scored["scores"]["winner_hit"] == 1
    assert scored["scores"]["position_score"] == pytest.approx(100.0)


def test_predicted_car_that_did_not_start_is_reported_and_left_out():
    scored = score_prediction(rows_of(5, 1, 2, 3, 4), final_order(rally(1)))

    assert scored["not_in_result"] == [5]
    assert scored["not_in_prediction"] == []
    assert scored["cars_scored"] == 4
    assert scored["scores"]["mae"] == 0  # the other cars keep their order, renumbered 1..4


def test_starter_missing_from_the_prediction_is_reported_and_left_out():
    scored = score_prediction(rows_of(1, 2, 3), final_order(rally(1)))

    assert scored["not_in_prediction"] == [4]
    assert scored["cars_scored"] == 3
    assert scored["scores"]["n_cars"] == 3
    assert scored["scores"]["n_classified"] == 3
    assert scored["scores"]["position_score"] == pytest.approx(100.0)


def test_renumbering_checked_by_hand():
    # Cars 10, 20, 30 are classified 1-3, car 40 is not. Car 99 is not in the car set.
    labels = labels_of(classified=(10, 20, 30), others=(40,))
    # Predicted order 99, 30, 10, 20, 40: without 99 the ranks are 30:1, 10:2, 20:3, 40:4.
    # final_rank 10:1, 20:2, 30:3, 40:4 -> errors 2, 1, 1, 0 for 30, 10, 20, 40 -> MAE 1.0.
    # Classified cars: predicted 30:1, 10:2, 20:3 against classified_rank 3, 1, 2 -> MAE 4/3,
    # mae_random(3) = 8/9 -> position score 100 * (1 - 1.5) = -50.
    scored = score_prediction(rows_of(99, 30, 10, 20, 40), labels)

    assert scored["not_in_result"] == [99]
    assert scored["scores"]["mae"] == pytest.approx(1.0)
    assert scored["scores"]["winner_hit"] == 0
    assert scored["scores"]["position_score"] == pytest.approx(-50.0)


def test_renumbering_when_a_classified_car_is_missing():
    labels = labels_of(classified=(10, 20, 30), others=(40,))
    # Without car 20 the cars are 30:1, 10:2, 40:3 against final_rank 10:1, 30:2, 40:3
    # (renumbered): errors 1, 1, 0 -> MAE 2/3. The classified cars 30, 10 are predicted 1, 2
    # against classified_rank 2, 1 -> MAE 1, mae_random(2) = 0.5 -> score -100.
    scored = score_prediction(rows_of(30, 10, 40), labels)

    assert scored["not_in_prediction"] == [20]
    assert scored["scores"]["n_classified"] == 2
    assert scored["scores"]["mae"] == pytest.approx(2 / 3)
    assert scored["scores"]["position_score"] == pytest.approx(-100.0)


def test_fewer_than_two_classified_cars_has_no_position_score():
    labels = labels_of(classified=(10,), others=(20, 30))
    scored = score_prediction(rows_of(10, 20, 30), labels)

    assert scored["scores"]["n_classified"] == 1
    assert scored["scores"]["position_score"] is None


def test_a_single_common_car_scores_without_a_position_score():
    labels = labels_of(classified=(10, 20), others=(30,))
    scored = score_prediction(rows_of(77, 20, 88), labels)

    assert scored["cars_scored"] == 1
    assert scored["scores"]["position_score"] is None


def test_no_car_in_common_is_left_out_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        scored = score_prediction(rows_of(77, 88), labels_of(classified=(10, 20)))

    assert scored is None
    assert "No car is in both" in caplog.text


def test_a_car_listed_twice_raises():
    with pytest.raises(ValueError, match="more than once"):
        score_prediction(rows_of(10, 10), labels_of(classified=(10, 20)))


# --- evaluate_predictions --------------------------------------------------------------------


def test_history_of_a_stored_event(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    path_a = save_prediction(output_dir, prediction_payload(1, [2, 1, 3, 4, 5]))
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=2))
    save_prediction(
        output_dir, prediction_payload(1, [1, 3, 2, 4], stages=1, model="current_order")
    )

    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    assert list(history) == ["schema_version", "generated_at", "summary", "events"]
    assert history["schema_version"] == 1
    assert history["generated_at"] == "2022-07-01T12:00:00+00:00"
    (entry,) = history["events"]
    assert list(entry) == ["event", "results", "predictions", "mode_b_mean"]
    assert entry["event"] == event_info(1)

    assert entry["results"] == [
        {
            "entry_id": entry_id,
            "driver_id": entry_id + 100,
            "car_number": str(entry_id),
            "driver": f"Driver CAR{entry_id}",
            "status": status,
            "classified_rank": rank,
        }
        for entry_id, status, rank in [
            (1, "classified", 1),
            (2, "classified", 2),
            (3, "classified", 3),
            (4, "not_classified", None),
            (5, "not_started", None),
        ]
    ]

    predictions = entry["predictions"]
    assert [p["stages_completed"] for p in predictions] == [0, 1, 2]
    assert [p["mode"] for p in predictions] == ["A", "B", "B"]
    assert predictions[0]["file"] == path_a.name == "2022-01-00.json"
    assert predictions[0]["stage_code"] is None
    assert predictions[0]["distance_share"] == 0.0
    assert predictions[0]["not_in_result"] == [5]
    assert predictions[0]["not_in_prediction"] == []
    assert predictions[0]["generated_at"] == "2022-06-01T10:00:00+00:00"
    assert predictions[1]["stage_code"] == "SS1"
    assert predictions[1]["distance_share"] == 0.5
    assert predictions[1]["model"] == "current_order"
    assert list(predictions[0]["scores"]) == [
        "n_cars",
        "n_classified",
        "mae",
        "spearman",
        "winner_hit",
        "podium_overlap",
        "position_score",
    ]
    assert predictions[2]["scores"]["position_score"] == pytest.approx(100.0)
    assert predictions[0]["scores"]["winner_hit"] == 0

    mode_b = entry["mode_b_mean"]
    assert mode_b["predictions"] == 2
    scores = [p["scores"] for p in predictions[1:]]
    assert mode_b["mae"] == pytest.approx(sum(s["mae"] for s in scores) / 2)
    assert mode_b["position_score"] == pytest.approx(sum(s["position_score"] for s in scores) / 2)

    summary = history["summary"]
    assert summary["mode_a"]["events"] == 1
    assert summary["mode_a"]["predictions"] == 1
    assert summary["mode_a"]["position_score"] == predictions[0]["scores"]["position_score"]
    assert summary["mode_b"]["predictions"] == 2
    assert summary["mode_b"]["position_score"] == mode_b["position_score"]
    json.dumps(history)  # plain JSON data


def test_floats_are_rounded_to_six_decimals(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    save_prediction(output_dir, prediction_payload(1, [3, 1, 4, 2]))

    scores = evaluate_predictions(output_dir, tables_dir, now=NOW)["events"][0]["predictions"][0][
        "scores"
    ]

    for key in ("mae", "spearman", "position_score"):
        assert scores[key] == round(scores[key], 6)


def test_event_that_is_not_stored_is_skipped(tmp_path, caplog):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1)), (2, 2, None)])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    save_prediction(output_dir, prediction_payload(2, [1, 2, 3, 4], round_number=2))

    with caplog.at_level(logging.INFO):
        history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    assert [e["event"]["event_id"] for e in history["events"]] == [1]
    assert "not final yet" in caplog.text


def test_event_in_a_season_without_calendar_is_skipped(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    save_prediction(output_dir, prediction_payload(9, [1, 2, 3], season=2030))

    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    assert history["events"] == []


def test_history_without_predictions_is_complete(tmp_path):
    history = evaluate_predictions(tmp_path / "output", tmp_path / "tables", now=NOW)

    empty = {
        "events": 0,
        "predictions": 0,
        "mae": None,
        "spearman": None,
        "winner_hit": None,
        "podium_overlap": None,
        "position_score": None,
    }
    assert history["events"] == []
    assert history["summary"] == {"mode_a": empty, "mode_b": empty}


def test_events_are_sorted_by_season_round_and_event_id(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(30, 1, rally(30)), (10, 2, rally(10))])
    store_events(tables_dir, 2021, [(20, 1, rally(20, season=2021))])
    for event_id, season, round_number in ((10, 2022, 2), (20, 2021, 1), (30, 2022, 1)):
        payload = prediction_payload(
            event_id, [1, 2, 3, 4], season=season, round_number=round_number
        )
        save_prediction(output_dir, payload)

    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    assert [e["event"]["event_id"] for e in history["events"]] == [20, 30, 10]


def test_summary_means_skip_nulls(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    one_classified = rally(2, classify=(1,))
    store_events(tables_dir, 2022, [(1, 1, rally(1)), (2, 2, one_classified)])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    save_prediction(output_dir, prediction_payload(2, [4, 3, 2, 1], round_number=2))

    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    first, second = (e["predictions"][0]["scores"] for e in history["events"])
    assert first["position_score"] == pytest.approx(100.0)
    assert second["position_score"] is None
    mode_a = history["summary"]["mode_a"]
    assert mode_a["events"] == 2
    assert mode_a["predictions"] == 2
    assert mode_a["position_score"] == pytest.approx(100.0)  # the null is skipped
    assert mode_a["mae"] == pytest.approx((first["mae"] + second["mae"]) / 2)
    assert history["summary"]["mode_b"]["position_score"] is None


def test_event_without_mode_b_has_no_mode_b_mean(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))

    (entry,) = evaluate_predictions(output_dir, tables_dir, now=NOW)["events"]

    assert entry["mode_b_mean"] is None


def test_prediction_without_a_common_car_is_left_out(tmp_path, caplog):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1)), (2, 2, rally(2))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    save_prediction(output_dir, prediction_payload(1, [77, 88], stages=1))
    save_prediction(output_dir, prediction_payload(2, [77, 88], round_number=2))

    with caplog.at_level(logging.WARNING):
        history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    (entry,) = history["events"]  # event 2 has nothing to score at all
    assert [p["stages_completed"] for p in entry["predictions"]] == [0]
    assert entry["mode_b_mean"] is None
    assert "left out of the history" in caplog.text


def test_unsupported_schema_version_raises(tmp_path):
    output_dir = tmp_path / "output"
    save_prediction(output_dir, {**prediction_payload(1, [1, 2]), "schema_version": 2})

    with pytest.raises(ValueError, match="schema version"):
        evaluate_predictions(output_dir, tmp_path / "tables", now=NOW)


def test_latest_json_is_not_a_prediction(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    path = save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    (path.parent / "latest.json").write_bytes(path.read_bytes())

    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    assert len(history["events"][0]["predictions"]) == 1


# --- write_history and format_history --------------------------------------------------------


def test_history_is_written_only_on_change_and_generated_at_is_ignored(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))

    first = evaluate_predictions(output_dir, tables_dir, now=NOW)
    assert write_history(first, output_dir) is True
    path = history_path(output_dir)
    assert path.name == HISTORY_NAME == "prediction_history.json"
    written = path.read_bytes()

    again = evaluate_predictions(output_dir, tables_dir, now=LATER)
    assert write_history(again, output_dir) is False
    assert path.read_bytes() == written
    assert read_json(path)["generated_at"] == "2022-07-01T12:00:00+00:00"

    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=1))
    news = evaluate_predictions(output_dir, tables_dir, now=LATER)
    assert write_history(news, output_dir) is True
    assert read_json(path)["generated_at"] == "2022-07-02T12:00:00+00:00"


def test_empty_history_is_written(tmp_path):
    history = evaluate_predictions(tmp_path / "output", tmp_path / "tables", now=NOW)

    assert write_history(history, tmp_path / "output") is True
    assert read_json(history_path(tmp_path / "output"))["events"] == []


def test_format_history_without_events():
    history = {"events": [], "summary": {}}

    assert format_history(history) == "No scored predictions yet."


def test_format_history_lists_events_and_summary(tmp_path):
    tables_dir, output_dir = tmp_path / "tables", tmp_path / "output"
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=1))
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=2))
    history = evaluate_predictions(output_dir, tables_dir, now=NOW)

    lines = format_history(history).splitlines()

    assert lines[0] == "Saved predictions against the result (1 rally)"
    assert "2022 R01 Rally 1" in lines[2]
    assert lines[2].split()[-3:] == ["100", "100", "2"]
    assert lines[3] == "Before the start: position score 100, 1 predictions on 1 events"
    assert lines[4] == "During the rally: position score 100, 2 predictions on 1 events"
