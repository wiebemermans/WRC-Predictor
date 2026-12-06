import math

import pandas as pd
import pytest

from wrc_predictor.evaluation.backtest import RESULT_COLUMNS
from wrc_predictor.evaluation.compare import PAIRED_COLUMNS, paired_differences

NAN = math.nan

# Per event: (position score, MAE). Event 4 has no position score for the reference.
REFERENCE = {1: (50.0, 1.0), 2: (60.0, 2.0), 3: (70.0, 1.0), 4: (NAN, 3.0)}
MODEL_A = {1: (60.0, 1.0), 2: (60.0, 1.0), 3: (40.0, 2.0), 4: (80.0, 0.5)}
# Event 2 has no position score for model b.
MODEL_B = {1: (40.0, 0.5), 2: (NAN, 2.0), 3: (70.0, 1.5), 4: (50.0, 3.0)}


def result(model: str, event_id: int, score: float, mae: float, mode: str = "A") -> dict:
    return {
        "mode": mode,
        "model": model,
        "period": "validation",
        "season": 2023,
        "round": 1,
        "event_id": event_id,
        "event": f"Rally {event_id}",
        "stage_index": 0,
        "stage_number": pd.NA,
        "stages_completed": 0,
        "distance_share": 0.0,
        "n_cars": 3,
        "n_classified": 3,
        "mae": mae,
        "spearman": 0.5,
        "winner_hit": 1,
        "podium_overlap": 3,
        "position_score": score,
    }


def model_rows(model: str, scores: dict[int, tuple[float, float]]) -> list[dict]:
    return [result(model, event_id, score, mae) for event_id, (score, mae) in scores.items()]


def results_of(*models: tuple[str, dict[int, tuple[float, float]]]) -> pd.DataFrame:
    rows = [row for name, scores in models for row in model_rows(name, scores)]
    frame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    return frame.astype({"position_score": "float64", "mae": "float64"})


def example() -> pd.DataFrame:
    # The order of the models is not sorted on purpose: the output must be sorted by name.
    return results_of(("r", REFERENCE), ("b", MODEL_B), ("a", MODEL_A))


# --- paired_differences ------------------------------------------------------------------------


def test_example_matches_the_hand_computed_values():
    paired = paired_differences(example(), "r")

    assert list(paired["model"]) == ["a", "b"]
    a, b = paired.iloc[0], paired.iloc[1]
    # Model a: score differences +10, 0, -30 (event 4 has no reference score) and mean -20 / 3.
    assert a["events"] == 4
    assert a["delta_score"] == pytest.approx(-20 / 3)
    # Sample SD of (10, 0, -30) is 20.8167; divided by sqrt(3) it is 12.0185.
    assert a["delta_score_se"] == pytest.approx(12.0185, abs=1e-4)
    # MAE differences over all four events: 0, -1, +1, -2.5; mean -0.625, SE 0.7465.
    assert a["delta_mae"] == pytest.approx(-0.625)
    assert a["delta_mae_se"] == pytest.approx(0.7465, abs=1e-4)
    assert (a["better"], a["worse"]) == (1, 1)
    # Model b: score differences -10 and 0 (events 2 and 4 are missing); SE 5.0.
    assert b["events"] == 4
    assert b["delta_score"] == pytest.approx(-5.0)
    assert b["delta_score_se"] == pytest.approx(5.0)
    # MAE differences -0.5, 0, +0.5, 0; mean 0 and SE 0.2041.
    assert b["delta_mae"] == pytest.approx(0.0)
    assert b["delta_mae_se"] == pytest.approx(0.2041, abs=1e-4)
    assert (b["better"], b["worse"]) == (0, 1)


def test_output_has_the_contract_columns_and_the_reference_is_not_a_row():
    paired = paired_differences(example(), "r")
    assert tuple(paired.columns) == PAIRED_COLUMNS
    assert "r" not in set(paired["model"])
    assert paired.index.tolist() == [0, 1]


def test_standard_error_is_missing_below_two_values():
    # One paired score (event 1) and two paired MAEs: the score SE is missing, the MAE SE is not.
    frame = results_of(
        ("r", {1: (50.0, 1.0), 2: (NAN, 2.0)}),
        ("x", {1: (60.0, 1.0), 2: (55.0, 2.0)}),
    )
    row = paired_differences(frame, "r").iloc[0]
    assert row["delta_score"] == 10.0
    assert math.isnan(row["delta_score_se"])
    assert row["delta_mae_se"] == pytest.approx(0.0)


def test_one_event_gives_no_standard_error_at_all():
    frame = results_of(("r", {1: (50.0, 1.0)}), ("x", {1: (45.0, 2.0)}))
    row = paired_differences(frame, "r").iloc[0]
    assert (row["events"], row["delta_score"], row["delta_mae"]) == (1, -5.0, 1.0)
    assert math.isnan(row["delta_score_se"])
    assert math.isnan(row["delta_mae_se"])
    assert (row["better"], row["worse"]) == (0, 1)


def test_no_paired_score_gives_a_missing_delta():
    frame = results_of(("r", {1: (NAN, 1.0)}), ("x", {1: (45.0, 2.0)}))
    row = paired_differences(frame, "r").iloc[0]
    assert math.isnan(row["delta_score"])
    assert math.isnan(row["delta_score_se"])
    assert (row["better"], row["worse"]) == (0, 0)


def test_ties_count_as_neither_better_nor_worse():
    frame = results_of(
        ("r", {1: (50.0, 1.0), 2: (60.0, 1.0)}), ("x", {1: (50.0, 1.0), 2: (70.0, 1.0)})
    )
    row = paired_differences(frame, "r").iloc[0]
    assert (row["better"], row["worse"]) == (1, 0)


def test_only_the_reference_gives_an_empty_table():
    paired = paired_differences(results_of(("r", REFERENCE)), "r")
    assert paired.empty
    assert tuple(paired.columns) == PAIRED_COLUMNS


def test_reference_absent_is_an_error():
    with pytest.raises(ValueError, match="Reference model 'missing' is not in the results"):
        paired_differences(example(), "missing")
    with pytest.raises(ValueError, match="Reference model 'r' is not in the results"):
        paired_differences(results_of(("a", MODEL_A)), "r")


def test_model_with_a_different_event_set_is_an_error():
    missing_event = results_of(
        ("r", REFERENCE), ("a", {1: MODEL_A[1], 2: MODEL_A[2], 3: MODEL_A[3]})
    )
    with pytest.raises(ValueError, match="'a' was not scored on the same events as 'r'"):
        paired_differences(missing_event, "r")

    extra_event = results_of(("r", {1: REFERENCE[1]}), ("a", {1: MODEL_A[1], 2: MODEL_A[2]}))
    with pytest.raises(ValueError, match="'a' was not scored on the same events as 'r'"):
        paired_differences(extra_event, "r")


def test_more_than_one_row_per_event_is_an_error():
    frame = pd.concat(
        [
            results_of(("r", REFERENCE)),
            results_of(("a", MODEL_A)),
            results_of(("a", {1: (1.0, 1.0)})),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="'a' has more than one row for the same event"):
        paired_differences(frame, "r")


def test_mode_b_rows_are_an_error():
    frame = results_of(("r", REFERENCE), ("a", MODEL_A))
    mode_b = pd.DataFrame([result("a", 1, 60.0, 1.0, mode="B")], columns=list(RESULT_COLUMNS))
    with pytest.raises(ValueError, match="mode A rows only"):
        paired_differences(pd.concat([frame, mode_b], ignore_index=True), "r")


def test_input_frame_is_not_modified():
    frame = example()
    before = frame.copy()
    paired_differences(frame, "r")
    pd.testing.assert_frame_equal(frame, before)
