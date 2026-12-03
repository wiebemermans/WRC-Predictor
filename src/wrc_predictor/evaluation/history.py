"""The saved predictions against the real result (`wrc evaluate`).

The backtest scores every rally afterwards. This history scores the predictions that were really
made and saved in `output/predictions/`, as soon as their event is stored in `data/tables/`
(`has_data` in the calendar), so the live behaviour is measured too. Predictions of an event that
is not stored yet are skipped; the history is always written, also without events.

**Scoring rule** ("only cars in both count", as in F1-Predictor). The labels are `final_order` of
the stored event. Only the cars that are in both the prediction and the car set (the RC1 cars that
started) are scored: a car that was predicted but did not start, or a starter the prediction did
not know, is reported (`not_in_result`, `not_in_prediction`) but does not count. Within the kept
cars the predicted positions, `final_rank` and `classified_rank` are renumbered 1..n (1..k for the
classified cars) in their own order, and then `metrics.score_event` scores them. A prediction
without any car in common is left out with a warning. The JSON format is described in
`docs/usage.md`.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from wrc_predictor.data.store import load_table, read_calendar
from wrc_predictor.evaluation.metrics import score_event
from wrc_predictor.evaluation.target import final_order
from wrc_predictor.models.predict import SCHEMA_VERSION as PREDICTION_SCHEMA_VERSION
from wrc_predictor.models.predict import saved_predictions
from wrc_predictor.output import read_json, write_json_if_changed

log = logging.getLogger(__name__)

HISTORY_SCHEMA_VERSION = 1
HISTORY_NAME = "prediction_history.json"

# The tables `final_order` and the car names need.
_EVENT_TABLES = ("entries", "results", "stages", "stage_times", "stage_results")
MEAN_METRICS = ("mae", "spearman", "winner_hit", "podium_overlap", "position_score")
_DECIMALS = 6


def history_path(output_dir: Path) -> Path:
    """The history file, `output_dir/prediction_history.json`."""
    return output_dir / HISTORY_NAME


def _round(value: Any) -> Any:
    return round(value, _DECIMALS) if isinstance(value, float) else value


def score_prediction(prediction: Mapping[str, Any], labels: pd.DataFrame) -> dict[str, Any] | None:
    """Score one saved prediction against the labels of its event (`final_order`).

    Returns `cars_scored`, `not_in_result` (predicted cars that are not in the car set),
    `not_in_prediction` (cars of the car set the prediction does not have) and `scores` (the
    metrics of `score_event`, floats rounded to 6 decimals), or `None` without a common car.
    """
    predicted = pd.DataFrame(prediction["predictions"], columns=["entry_id", "predicted_position"])
    if predicted["entry_id"].duplicated().any():
        raise ValueError("The prediction lists a car more than once")
    car_set = set(labels["entry_id"])
    predicted_ids = set(predicted["entry_id"])
    not_in_result = sorted(predicted_ids - car_set)
    not_in_prediction = sorted(car_set - predicted_ids)

    common = predicted[predicted["entry_id"].isin(car_set)]
    if common.empty:
        log.warning("No car is in both the prediction and the result")
        return None
    common = common.sort_values(["predicted_position", "entry_id"], kind="stable")
    kept = labels.set_index("entry_id").loc[common["entry_id"]]

    predicted_rank = pd.Series(range(1, len(kept) + 1), index=kept.index)
    classified = kept["classified"].astype(bool)
    classified_rank = (
        kept.loc[classified, "classified_rank"]
        .astype("int64")
        .rank(method="first")
        .astype("int64")
        .reindex(kept.index)
        .astype("Int64")
    )
    renumbered = pd.DataFrame(
        {
            "final_rank": kept["final_rank"].rank(method="first").astype("int64"),
            "classified": classified,
            "classified_rank": classified_rank,
        }
    )
    scores = {key: _round(value) for key, value in score_event(renumbered, predicted_rank).items()}
    return {
        "cars_scored": len(kept),
        "not_in_result": not_in_result,
        "not_in_prediction": not_in_prediction,
        "scores": scores,
    }


def _read_predictions(output_dir: Path) -> dict[int, list[dict[str, Any]]]:
    """The saved predictions grouped by event id, each list sorted by `stages_completed`."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    for _, path in saved_predictions(output_dir):
        payload = read_json(path)
        if payload is None:
            continue
        if payload.get("schema_version") != PREDICTION_SCHEMA_VERSION:
            raise ValueError(
                f"{path} has schema version {payload.get('schema_version')!r}, "
                f"expected {PREDICTION_SCHEMA_VERSION}"
            )
        grouped.setdefault(payload["event"]["event_id"], []).append({**payload, "_file": path.name})
    for payloads in grouped.values():
        payloads.sort(key=lambda payload: payload["stages_completed"])
    return grouped


class _Store:
    """The stored events, loaded per season on first use."""

    def __init__(self, tables_dir: Path) -> None:
        self.tables_dir = tables_dir
        self._calendars: dict[int, pd.DataFrame | None] = {}
        self._tables: dict[int, dict[str, pd.DataFrame]] = {}

    def is_stored(self, season: int, event_id: int) -> bool:
        if season not in self._calendars:
            self._calendars[season] = read_calendar(self.tables_dir, season)
        calendar = self._calendars[season]
        if calendar is None:
            return False
        row = calendar[calendar["event_id"] == event_id]
        return bool(row["has_data"].fillna(False).any())

    def tables(self, season: int, event_id: int) -> dict[str, pd.DataFrame]:
        if season not in self._tables:
            self._tables[season] = {
                table: load_table(self.tables_dir, table, seasons=[season])
                for table in _EVENT_TABLES
            }
        return {
            table: df[df["event_id"] == event_id].reset_index(drop=True)
            for table, df in self._tables[season].items()
        }


def _driver_name(first: object, last: object) -> str:
    return " ".join(part for part in (first, last) if isinstance(part, str) and part)


def _results(
    labels: pd.DataFrame, entries: pd.DataFrame, payloads: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Per car: classified by rank, the others by `final_rank`, then the predicted non-starters."""
    by_entry = entries.set_index("entry_id")
    predicted_rows = {
        row["entry_id"]: row for payload in payloads for row in payload["predictions"]
    }

    def car(entry_id: int) -> dict[str, Any]:
        if entry_id in by_entry.index:
            row = by_entry.loc[entry_id]
            name = _driver_name(row["driver_first_name"], row["driver_last_name"])
            return {
                "entry_id": entry_id,
                "driver_id": int(row["driver_id"]),
                "car_number": str(row["car_number"]),
                "driver": name,
            }
        row = predicted_rows[entry_id]  # a predicted car that is not in the stored entry list
        return {
            "entry_id": entry_id,
            "driver_id": row["driver_id"],
            "car_number": row["car_number"],
            "driver": row["driver"],
        }

    ordered = labels.sort_values(["classified", "final_rank"], ascending=[False, True])
    rows = []
    for entry_id, is_classified, rank in zip(
        ordered["entry_id"], ordered["classified"], ordered["classified_rank"], strict=True
    ):
        rows.append(
            {
                **car(int(entry_id)),
                "status": "classified" if is_classified else "not_classified",
                "classified_rank": int(rank) if is_classified else None,
            }
        )
    not_started = sorted(set(predicted_rows) - set(labels["entry_id"]))
    rows += [
        {**car(entry_id), "status": "not_started", "classified_rank": None}
        for entry_id in not_started
    ]
    return rows


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), _DECIMALS) if present else None


def _means(scores: list[Mapping[str, Any]]) -> dict[str, Any]:
    return {metric: _mean(score[metric] for score in scores) for metric in MEAN_METRICS}


def _event_entry(
    payloads: list[dict[str, Any]], tables: Mapping[str, pd.DataFrame]
) -> dict[str, Any] | None:
    """The history entry of one stored event, or `None` if no prediction could be scored."""
    labels = final_order(tables)
    predictions = []
    scored_payloads = []
    for payload in payloads:
        scored = score_prediction(payload, labels)
        if scored is None:
            log.warning("%s: left out of the history", payload["_file"])
            continue
        cutoff = payload["cutoff"]
        predictions.append(
            {
                "file": payload["_file"],
                "mode": payload["mode"],
                "stages_completed": payload["stages_completed"],
                "stage_code": None if cutoff is None else cutoff["stage_code"],
                "distance_share": 0.0 if cutoff is None else cutoff["distance_share"],
                "model": payload["model"]["name"],
                "generated_at": payload.get("generated_at"),
                **scored,
            }
        )
        scored_payloads.append(payload)
    if not predictions:
        return None

    mode_b = [entry["scores"] for entry in predictions if entry["mode"] == "B"]
    return {
        "event": payloads[0]["event"],
        "results": _results(labels, tables["entries"], scored_payloads),
        "predictions": predictions,
        "mode_b_mean": {"predictions": len(mode_b), **_means(mode_b)} if mode_b else None,
    }


def _summary(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary = {}
    for key, mode in (("mode_a", "A"), ("mode_b", "B")):
        scored = [
            (entry["event"]["event_id"], prediction["scores"])
            for entry in events
            for prediction in entry["predictions"]
            if prediction["mode"] == mode
        ]
        summary[key] = {
            "events": len({event_id for event_id, _ in scored}),
            "predictions": len(scored),
            **_means([scores for _, scores in scored]),
        }
    return summary


def evaluate_predictions(output_dir: Path, tables_dir: Path, *, now: datetime) -> dict[str, Any]:
    """The history of all saved predictions whose event is stored; see the module docstring.

    The events are sorted by (season, round, event_id), the predictions of an event by the stages
    completed. An event is only scored when its calendar row has `has_data`; the others are
    skipped. The result is always a complete history, also without events.
    """
    store = _Store(tables_dir)
    events = []
    for event_id, payloads in _read_predictions(output_dir).items():
        event = payloads[0]["event"]
        if not store.is_stored(event["season"], event_id):
            log.info(
                "%s round %s (event %s) is not final yet; not scored",
                event["season"],
                event["round"],
                event_id,
            )
            continue
        entry = _event_entry(payloads, store.tables(event["season"], event_id))
        if entry is not None:
            events.append(entry)
    events.sort(key=lambda e: (e["event"]["season"], e["event"]["round"], e["event"]["event_id"]))
    return {
        "schema_version": HISTORY_SCHEMA_VERSION,
        "generated_at": now.isoformat(timespec="seconds"),
        "summary": _summary(events),
        "events": events,
    }


def write_history(payload: Mapping[str, Any], output_dir: Path) -> bool:
    """Write the history unless its content is unchanged (`generated_at` is ignored)."""
    path = history_path(output_dir)
    written = write_json_if_changed(path, payload)
    log.info("History %s: %s", "saved" if written else "unchanged, not rewritten", path)
    return written


def format_position_score(value: float | None) -> str:
    """A position score rounded to an integer, or `-` without one."""
    return "-" if value is None else str(round(value))


def format_history(payload: Mapping[str, Any]) -> str:
    """A readable table of the history for the terminal."""
    events = payload["events"]
    if not events:
        return "No scored predictions yet."
    lines = [
        f"Saved predictions against the result ({len(events)} "
        f"{'rally' if len(events) == 1 else 'rallies'})",
        f"{'Rally':<42} {'Before start':>12} {'During (mean)':>14} {'Predictions B':>14}",
    ]
    for entry in events:
        event = entry["event"]
        label = f"{event['season']} R{event['round']:02d} {event['name']}"
        mode_a = next((p for p in entry["predictions"] if p["mode"] == "A"), None)
        before = None if mode_a is None else mode_a["scores"]["position_score"]
        mode_b = entry["mode_b_mean"]
        during = None if mode_b is None else mode_b["position_score"]
        count = 0 if mode_b is None else mode_b["predictions"]
        lines.append(
            f"{label[:42]:<42} {format_position_score(before):>12} "
            f"{format_position_score(during):>14} {count:>14}"
        )
    summary = payload["summary"]
    for key, label in (("mode_a", "Before the start"), ("mode_b", "During the rally")):
        mode = summary[key]
        lines.append(
            f"{label}: position score {format_position_score(mode['position_score'])}, "
            f"{mode['predictions']} predictions on {mode['events']} events"
        )
    return "\n".join(lines)
