from pathlib import Path

import pytest
from test_history import (
    NOW,
    prediction_payload,
    rally,
    save_prediction,
    store_events,
)

from wrc_predictor.evaluation.history import evaluate_predictions, write_history
from wrc_predictor.models.predict import prediction_path
from wrc_predictor.readme import (
    PREDICTION_END,
    PREDICTION_START,
    SCORE_END,
    SCORE_START,
    ReadmeError,
    format_gap,
    update_readme,
)

PREDICTION_OLD = "old prediction"
SCORE_OLD = "old score"


def readme_text(newline: str = "\n") -> str:
    lines = [
        "# WRC-Predictor",
        "",
        PREDICTION_START,
        PREDICTION_OLD,
        PREDICTION_END,
        "",
        "Some text.",
        "",
        SCORE_START,
        SCORE_OLD,
        SCORE_END,
        "",
        "The end.",
        "",
    ]
    return newline.join(lines)


def write_readme(path: Path, text: str) -> Path:
    path.write_bytes(text.encode("utf-8"))
    return path


@pytest.fixture
def dirs(tmp_path):
    return tmp_path / "output", tmp_path / "tables"


@pytest.fixture
def readme(tmp_path):
    return write_readme(tmp_path / "README.md", readme_text())


def block(text: str, start: str, end: str) -> list[str]:
    """The lines between two markers."""
    lines = text.splitlines()
    return lines[lines.index(start) + 1 : lines.index(end)]


def store_and_score(output_dir: Path, tables_dir: Path) -> None:
    store_events(tables_dir, 2022, [(1, 1, rally(1))])
    history = evaluate_predictions(output_dir, tables_dir, now=NOW)
    write_history(history, output_dir)


# --- format_gap ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (None, "-"),
        (0, "+0.0"),
        (99, "+0.0"),
        (100, "+0.1"),
        (12_345, "+12.3"),
        (59_999, "+59.9"),
        (60_000, "+1:00.0"),
        (62_300, "+1:02.3"),
        (83_400, "+1:23.4"),
        (3_599_999, "+59:59.9"),
        (3_600_000, "+1:00:00.0"),
        (3_723_400, "+1:02:03.4"),
    ],
)
def test_format_gap(ms, expected):
    assert format_gap(ms) == expected


def test_format_gap_rejects_a_negative_gap():
    with pytest.raises(ValueError, match="negative"):
        format_gap(-1)


# --- markers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "no markers at all\n",
        readme_text().replace(PREDICTION_START, ""),
        readme_text().replace(SCORE_END, ""),
        readme_text() + f"{PREDICTION_START}\n{PREDICTION_END}\n",  # duplicate
        readme_text() + f"{SCORE_START}\n",  # duplicate start
        "\n".join([PREDICTION_END, PREDICTION_START, SCORE_START, SCORE_END, ""]),  # swapped
        "\n".join([PREDICTION_START, SCORE_START, PREDICTION_END, SCORE_END, ""]),  # overlapping
        "\n".join([PREDICTION_START, SCORE_START, SCORE_END, PREDICTION_END, ""]),  # nested
    ],
)
def test_bad_markers_raise_even_without_anything_to_write(tmp_path, dirs, text):
    output_dir, _ = dirs
    path = write_readme(tmp_path / "README.md", text)

    with pytest.raises(ReadmeError):
        update_readme(path, output_dir)

    assert path.read_bytes() == text.encode("utf-8")


# --- prediction block ------------------------------------------------------------------------


def test_mode_a_block(readme, dirs):
    output_dir, _ = dirs
    payload = prediction_payload(1, [2, 1, 3, 4, 5, 6])
    payload["predictions"][2]["manufacturer"] = None  # falls back to the team
    payload["predictions"][3]["manufacturer"] = None
    payload["predictions"][3]["team"] = None  # shows -
    payload["predictions"][4]["driver"] = None  # shows -
    path = save_prediction(output_dir, payload)

    assert update_readme(readme, output_dir) is True

    text = readme.read_text(encoding="utf-8")
    assert block(text, PREDICTION_START, PREDICTION_END) == [
        "**Rally 1 2022** (round 1, 2022-01-01 to 2022-01-03), predicted before the first stage "
        "with the baseline `championship`:",
        "",
        "| Pos | No. | Driver | Team |",
        "|---:|---:|---|---|",
        "| 1 | 2 | Driver CAR2 | Maker |",
        "| 2 | 1 | Driver CAR1 | Maker |",
        "| 3 | 3 | Driver CAR3 | Team |",
        "| 4 | 4 | Driver CAR4 | - |",
        "| 5 | 5 | - | Maker |",
        "| 6 | 6 | Driver CAR6 | Maker |",
        "",
        f"[Full prediction]({path.relative_to(readme.parent).as_posix()})",
    ]
    assert block(text, PREDICTION_START, PREDICTION_END)[-1] == (
        "[Full prediction](output/predictions/2022-01-00.json)"
    )
    # Everything outside the blocks is untouched; the score block has no source.
    assert text.startswith("# WRC-Predictor\n\n")
    assert block(text, SCORE_START, SCORE_END) == [SCORE_OLD]
    assert text.endswith(
        "Some text.\n\n" + f"{SCORE_START}\n{SCORE_OLD}\n{SCORE_END}\n\nThe end.\n"
    )


def test_mode_a_block_of_a_model_prediction(readme, dirs):
    output_dir, _ = dirs
    payload = prediction_payload(1, [2, 1, 3], model="ridge_a100_kept_h2")
    payload["model"]["kind"] = "model"
    save_prediction(output_dir, payload)

    update_readme(readme, output_dir)

    heading = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)[0]
    assert heading == (
        "**Rally 1 2022** (round 1, 2022-01-01 to 2022-01-03), predicted before the first stage "
        "with the model `ridge_a100_kept_h2`:"
    )


def test_mode_a_block_without_finish_date(readme, dirs):
    output_dir, _ = dirs
    payload = prediction_payload(1, [1, 2])
    payload["event"]["finish_date"] = None
    save_prediction(output_dir, payload)

    update_readme(readme, output_dir)

    heading = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)[0]
    assert "(round 1, from 2022-01-01)" in heading


def test_mode_b_block(readme, dirs):
    output_dir, _ = dirs
    payload = prediction_payload(1, [3, 2, 1], stages=5, model="current_order")
    payload["cutoff"].update(stages_planned=17, distance_share=0.31)
    leader, retired, third = payload["predictions"]
    leader.update(current_position=1, gap_to_leader_ms=0)
    retired.update(current_position=3, running=False, gap_to_leader_ms=None)
    third.update(current_position=2, gap_to_leader_ms=83_400)
    save_prediction(output_dir, payload)

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)
    assert lines[:8] == [
        "**Rally 1 2022** (round 1, 2022-01-01 to 2022-01-03), predicted after SS5 (5 of 17 "
        "stages, 31% of the distance) with the baseline `current_order`:",
        "",
        "| Pos | No. | Driver | Team | Now | Gap |",
        "|---:|---:|---|---|---:|---:|",
        "| 1 | 3 | Driver CAR3 | Maker | 1 | +0.0 |",
        "| 2 | 2 | Driver CAR2 | Maker | out | - |",
        "| 3 | 1 | Driver CAR1 | Maker | 2 | +1:23.4 |",
        "",
    ]
    assert lines[8] == "[Full prediction](output/predictions/2022-01-05.json)"


def test_result_column_after_scoring(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [5, 4, 1, 3, 2]))
    store_and_score(output_dir, tables_dir)

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)
    assert lines[2:9] == [
        "| Pos | No. | Driver | Team | Result |",
        "|---:|---:|---|---|---:|",
        "| 1 | 5 | Driver CAR5 | Maker | DNS |",
        "| 2 | 4 | Driver CAR4 | Maker | DNF |",
        "| 3 | 1 | Driver CAR1 | Maker | 1 |",
        "| 4 | 3 | Driver CAR3 | Maker | 3 |",
        "| 5 | 2 | Driver CAR2 | Maker | 2 |",
    ]


def test_result_column_of_mode_b_comes_last(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=2))
    store_and_score(output_dir, tables_dir)

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)
    assert lines[2:5] == [
        "| Pos | No. | Driver | Team | Now | Gap | Result |",
        "|---:|---:|---|---|---:|---:|---:|",
        "| 1 | 1 | Driver CAR1 | Maker | 1 | +0.0 | 1 |",
    ]


def test_car_the_history_does_not_list_shows_a_dash(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2]))
    store_and_score(output_dir, tables_dir)
    # A later prediction of the same event with a car the history has never seen.
    save_prediction(output_dir, prediction_payload(1, [6, 1], stages=1))

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)
    assert lines[4] == "| 1 | 6 | Driver CAR6 | Maker | 1 | +0.0 | - |"


def test_event_that_is_not_in_the_history_has_no_result_column(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    store_and_score(output_dir, tables_dir)
    save_prediction(output_dir, prediction_payload(2, [1, 2], round_number=2))

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), PREDICTION_START, PREDICTION_END)
    assert lines[2] == "| Pos | No. | Driver | Team |"


def test_block_uses_the_chronologically_latest_prediction(readme, dirs):
    output_dir, _ = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2], stages=3))
    save_prediction(output_dir, prediction_payload(1, [2, 1], stages=1))  # written last
    save_prediction(output_dir, prediction_payload(1, [1, 2], stages=0))

    update_readme(readme, output_dir)

    text = readme.read_text(encoding="utf-8")
    assert "after SS3" in text
    assert "2022-01-03.json" in text


def test_links_are_relative_to_the_readme_folder(tmp_path, dirs):
    output_dir, tables_dir = dirs
    folder = tmp_path / "docs"
    folder.mkdir()
    readme = write_readme(folder / "README.md", readme_text())
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    store_and_score(output_dir, tables_dir)

    update_readme(readme, output_dir)

    text = readme.read_text(encoding="utf-8")
    assert "[Full prediction](../output/predictions/2022-01-00.json)" in text
    assert "[All scores per rally](../output/prediction_history.json)" in text


# --- score block -----------------------------------------------------------------------------


def test_score_block(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 3, 2, 4]))
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4], stages=1))
    store_and_score(output_dir, tables_dir)
    history = evaluate_predictions(output_dir, tables_dir, now=NOW)
    before = history["events"][0]["predictions"][0]["scores"]["position_score"]
    assert round(before) == 25  # three classified cars, one swap: MAE 2/3 against 8/9

    update_readme(readme, output_dir)

    assert block(readme.read_text(encoding="utf-8"), SCORE_START, SCORE_END) == [
        "| Position score | Before the start | During the rally (mean) |",
        "|---|---:|---:|",
        "| Last rally: Rally 1 2022 (round 1) | 25 | 100 |",
        "| Average (1 rally) | 25 | 100 |",
        "",
        "[All scores per rally](output/prediction_history.json)",
    ]


def test_score_block_with_several_rallies_and_missing_values(readme, dirs):
    output_dir, tables_dir = dirs
    store_events(tables_dir, 2022, [(1, 1, rally(1)), (2, 2, rally(2)), (3, 3, rally(3))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))  # mode A only
    save_prediction(output_dir, prediction_payload(2, [1, 2, 3, 4], round_number=2))
    save_prediction(output_dir, prediction_payload(2, [3, 2, 1, 4], round_number=2, stages=1))
    # Event 3: only a mode B prediction, the last event in the history.
    save_prediction(output_dir, prediction_payload(3, [1, 2, 3, 4], round_number=3, stages=1))
    write_history(evaluate_predictions(output_dir, tables_dir, now=NOW), output_dir)

    update_readme(readme, output_dir)

    lines = block(readme.read_text(encoding="utf-8"), SCORE_START, SCORE_END)
    assert lines[2] == "| Last rally: Rally 3 2022 (round 3) | - | 100 |"
    assert lines[3] == "| Average (3 rallies) | 100 | 25 |"  # mode B: mean of -50 and 100


def test_score_block_needs_a_position_score(readme, dirs):
    output_dir, tables_dir = dirs
    store_events(tables_dir, 2022, [(1, 1, rally(1, classify=(1,)))])
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    write_history(evaluate_predictions(output_dir, tables_dir, now=NOW), output_dir)

    update_readme(readme, output_dir)

    text = readme.read_text(encoding="utf-8")
    assert block(text, SCORE_START, SCORE_END) == [SCORE_OLD]


# --- writing the file ------------------------------------------------------------------------


def test_unchanged_readme_is_not_written(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    store_and_score(output_dir, tables_dir)
    assert update_readme(readme, output_dir) is True
    written = readme.read_bytes()
    modified = readme.stat().st_mtime_ns

    assert update_readme(readme, output_dir) is False

    assert readme.read_bytes() == written
    assert readme.stat().st_mtime_ns == modified


def test_blocks_without_source_stay_as_they_are(readme, dirs):
    output_dir, _ = dirs
    before = readme.read_bytes()

    assert update_readme(readme, output_dir) is False

    assert readme.read_bytes() == before


def test_crlf_readme_stays_crlf(tmp_path, dirs):
    output_dir, tables_dir = dirs
    readme = write_readme(tmp_path / "README.md", readme_text("\r\n"))
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    store_and_score(output_dir, tables_dir)

    assert update_readme(readme, output_dir) is True

    data = readme.read_bytes()
    assert b"\r\n" in data
    assert data.replace(b"\r\n", b"").count(b"\n") == 0
    assert data.count(b"\r\n") > readme_text("\r\n").count("\r\n")
    assert update_readme(readme, output_dir) is False


def test_lf_readme_stays_lf(readme, dirs):
    output_dir, tables_dir = dirs
    save_prediction(output_dir, prediction_payload(1, [1, 2, 3, 4]))
    store_and_score(output_dir, tables_dir)

    update_readme(readme, output_dir)

    assert b"\r" not in readme.read_bytes()


def test_corrupt_prediction_file_raises(readme, dirs):
    output_dir, _ = dirs
    path = prediction_path(output_dir, 2022, 1, 0)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        update_readme(readme, output_dir)
