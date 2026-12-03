"""The two automatic blocks in README.md (`wrc readme`).

- Between `PREDICTION_START` and `PREDICTION_END`: the chronologically latest saved prediction
  (the last of `saved_predictions`), mode A or B, every car in predicted order (an RC1 field has
  about ten cars). Once its event has been scored in
  `output/prediction_history.json` (`wrc evaluate`), the table gets a `Result` column with the
  real result of each predicted car.
- Between `SCORE_START` and `SCORE_END`: the position score of the last scored rally and the
  average over all scored rallies, before the start (mode A) and during the rally (mode B, the
  mean over its predictions), from `output/prediction_history.json`.

A block without a source (no prediction yet, no scored rally yet) stays as it is. The file is only
rewritten when a block changes, so a scheduled run without news makes no commit. Links in the
blocks are relative to the folder of the README, in POSIX style.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wrc_predictor.evaluation.history import format_position_score, history_path
from wrc_predictor.models.predict import format_gap, saved_predictions
from wrc_predictor.output import read_json, write_atomic

log = logging.getLogger(__name__)

PREDICTION_START = "<!-- prediction:start -->"
PREDICTION_END = "<!-- prediction:end -->"
SCORE_START = "<!-- score:start -->"
SCORE_END = "<!-- score:end -->"
RESULT_LABELS = {"not_classified": "DNF", "not_started": "DNS"}


class ReadmeError(ValueError):
    """README.md has no usable blocks for the prediction and the score."""


def _pattern(start: str, end: str) -> re.Pattern[str]:
    return re.compile(re.escape(start) + ".*?" + re.escape(end), re.DOTALL)


_PREDICTION_BLOCK = _pattern(PREDICTION_START, PREDICTION_END)
_SCORE_BLOCK = _pattern(SCORE_START, SCORE_END)


def _result_labels(history: Mapping[str, Any] | None, event_id: int) -> dict[int, str] | None:
    """The result label per `entry_id` of this event from the history, `None` if it is not there."""
    for entry in [] if history is None else history["events"]:
        if entry["event"]["event_id"] == event_id:
            return {
                row["entry_id"]: (
                    str(row["classified_rank"])
                    if row["status"] == "classified"
                    else RESULT_LABELS[row["status"]]
                )
                for row in entry["results"]
            }
    return None


def _heading(payload: Mapping[str, Any]) -> str:
    event = payload["event"]
    dates = (
        f"{event['start_date']} to {event['finish_date']}"
        if event["finish_date"]
        else f"from {event['start_date']}"
    )
    cutoff = payload["cutoff"]
    if payload["mode"] == "A":
        moment = "before the first stage"
    else:
        code = cutoff["stage_code"] or f"stage {cutoff['stage_number']}"
        moment = (
            f"after {code} ({payload['stages_completed']} of {cutoff['stages_planned']} stages, "
            f"{cutoff['distance_share']:.0%} of the distance)"
        )
    model = payload["model"]
    return (
        f"**{event['name']} {event['season']}** (round {event['round']}, {dates}), predicted "
        f"{moment} with the {model['kind']} `{model['name']}`:"
    )


def format_prediction_block(
    payload: Mapping[str, Any], link: str, results: Mapping[int, str] | None = None
) -> list[str]:
    """The Markdown lines of one prediction, every car, with a link to the JSON file.

    Mode B adds the columns `Now` (the current position, `out` for a car that is not running) and
    `Gap`; with `results` (`entry_id` -> label, see `_result_labels`) a `Result` column follows,
    `-` for a car the history does not list.
    """
    mode_b = payload["mode"] == "B"
    header, divider = "| Pos | No. | Driver | Team |", "|---:|---:|---|---|"
    if mode_b:
        header, divider = f"{header} Now | Gap |", f"{divider}---:|---:|"
    if results is not None:
        header, divider = f"{header} Result |", f"{divider}---:|"
    lines = [_heading(payload), "", header, divider]
    rows = sorted(payload["predictions"], key=lambda row: row["predicted_position"])
    for row in rows:
        team = row["manufacturer"] or row["team"] or "-"
        driver = row["driver"] or "-"
        line = f"| {row['predicted_position']} | {row['car_number']} | {driver} | {team} |"
        if mode_b:
            now = row["current_position"] if row["running"] else "out"
            line += f" {now} | {format_gap(row['gap_to_leader_ms'])} |"
        if results is not None:
            line += f" {results.get(row['entry_id'], '-')} |"
        lines.append(line)
    return [*lines, "", f"[Full prediction]({link})"]


def _position_scores(entry: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """The mode A position score and the mean mode B position score of one history event."""
    mode_a = next((p for p in entry["predictions"] if p["mode"] == "A"), None)
    mode_b = entry["mode_b_mean"]
    return (
        None if mode_a is None else mode_a["scores"]["position_score"],
        None if mode_b is None else mode_b["position_score"],
    )


def format_score_block(history: Mapping[str, Any], link: str) -> list[str] | None:
    """The Markdown lines of the score block, or `None` if no rally has a position score yet."""
    scored = [
        entry for entry in history["events"] if any(s is not None for s in _position_scores(entry))
    ]
    if not scored:
        return None
    last = scored[-1]
    event = last["event"]
    before, during = _position_scores(last)
    summary = history["summary"]
    count = f"{len(scored)} rally" if len(scored) == 1 else f"{len(scored)} rallies"
    return [
        "| Position score | Before the start | During the rally (mean) |",
        "|---|---:|---:|",
        f"| Last rally: {event['name']} {event['season']} (round {event['round']}) "
        f"| {format_position_score(before)} | {format_position_score(during)} |",
        f"| Average ({count}) | {format_position_score(summary['mode_a']['position_score'])} "
        f"| {format_position_score(summary['mode_b']['position_score'])} |",
        "",
        f"[All scores per rally]({link})",
    ]


def _block_span(
    text: str, start: str, end: str, pattern: re.Pattern[str], path: Path
) -> tuple[int, int]:
    match = pattern.search(text)
    if text.count(start) != 1 or text.count(end) != 1 or match is None:
        raise ReadmeError(f"{path} must contain exactly one block between {start} and {end}")
    return match.span()


def _replace_block(
    text: str, pattern: re.Pattern[str], start: str, end: str, lines: list[str], newline: str
) -> str:
    block = newline.join([start, *lines, end])
    # A function as replacement: backslashes in the text are then not treated as escapes.
    return pattern.sub(lambda _: block, text)


def _link(path: Path, readme_path: Path) -> str:
    return path.relative_to(readme_path.parent, walk_up=True).as_posix()


def update_readme(readme_path: Path, output_dir: Path) -> bool:
    """Update both blocks in the README; `True` if the file was written.

    Both marker pairs must occur exactly once (start before end) and the blocks must not overlap;
    otherwise a `ReadmeError` follows, even if there is nothing to write. The line endings of the
    file are kept (CRLF in a Windows checkout, LF in the workflow). The history is read once: the
    score block comes from it, and so does the `Result` column of the prediction block once the
    event of that prediction has been scored.
    """
    text = readme_path.read_text(encoding="utf-8", newline="")
    prediction_span = _block_span(
        text, PREDICTION_START, PREDICTION_END, _PREDICTION_BLOCK, readme_path
    )
    score_span = _block_span(text, SCORE_START, SCORE_END, _SCORE_BLOCK, readme_path)
    if prediction_span[0] < score_span[1] and score_span[0] < prediction_span[1]:
        raise ReadmeError(f"{readme_path}: the blocks {PREDICTION_START} and {SCORE_START} overlap")

    newline = "\r\n" if "\r\n" in text else "\n"
    updated = text
    history_file = history_path(output_dir)
    history = read_json(history_file)

    saved = saved_predictions(output_dir)
    payload = read_json(saved[-1][1]) if saved else None
    if payload is None:
        log.info("No prediction yet; the prediction block stays as it is")
    else:
        results = _result_labels(history, payload["event"]["event_id"])
        lines = format_prediction_block(payload, _link(saved[-1][1], readme_path), results)
        updated = _replace_block(
            updated, _PREDICTION_BLOCK, PREDICTION_START, PREDICTION_END, lines, newline
        )

    score = (
        None if history is None else format_score_block(history, _link(history_file, readme_path))
    )
    if score is None:
        log.info("No scored rally in %s yet; the score block stays as it is", history_file)
    else:
        updated = _replace_block(updated, _SCORE_BLOCK, SCORE_START, SCORE_END, score, newline)

    if updated == text:
        log.info("%s is already up to date; not rewritten", readme_path)
        return False
    write_atomic(readme_path, lambda tmp: tmp.write_text(updated, encoding="utf-8", newline=""))
    log.info("%s updated", readme_path)
    return True
