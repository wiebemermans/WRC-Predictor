from itertools import permutations

import pandas as pd
import pytest

from wrc_predictor.evaluation.metrics import (
    METRIC_COLUMNS,
    mae_random,
    position_score,
    score_event,
)


def make_labels(n_classified: int, n_cars: int, index=None) -> pd.DataFrame:
    classified_rank = [*range(1, n_classified + 1)] + [None] * (n_cars - n_classified)
    return pd.DataFrame(
        {
            "final_rank": list(range(1, n_cars + 1)),
            "classified": [i < n_classified for i in range(n_cars)],
            "classified_rank": pd.array(classified_rank, dtype="Int64"),
        },
        index=index,
    )


def predict(labels: pd.DataFrame, ranks) -> pd.Series:
    return pd.Series(ranks, index=labels.index)


def test_worked_example():
    # final 1..5, predicted [2, 1, 3, 5, 4]: |errors| 1,1,0,1,1 -> mae 4/5 = 0.8.
    # Spearman = 1 - 6 * sum(d^2) / (n (n^2 - 1)) = 1 - 6 * 4 / 120 = 0.8.
    # Car predicted 1st finished 2nd -> winner_hit 0; predicted top 3 {2,1,3} = actual -> 3.
    # Classified (3 cars) predicted ranks 2,1,3 -> errors 1,1,0 -> MAE 2/3;
    # mae_random(3) = 8/9; position_score = 100 * (1 - (2/3) / (8/9)) = 25.
    labels = make_labels(3, 5)
    result = score_event(labels, predict(labels, [2, 1, 3, 5, 4]))
    assert result["n_cars"] == 5
    assert result["n_classified"] == 3
    assert result["mae"] == pytest.approx(0.8)
    assert result["spearman"] == pytest.approx(0.8)
    assert result["winner_hit"] == 0
    assert result["podium_overlap"] == 3
    assert result["position_score"] == pytest.approx(25.0)


def test_perfect_prediction():
    labels = make_labels(3, 5)
    result = score_event(labels, predict(labels, [1, 2, 3, 4, 5]))
    assert result["mae"] == 0
    assert result["spearman"] == pytest.approx(1.0)
    assert result["winner_hit"] == 1
    assert result["podium_overlap"] == 3
    assert result["position_score"] == pytest.approx(100.0)


def test_reversed_classified_cars():
    labels = make_labels(3, 3)
    result = score_event(labels, predict(labels, [3, 2, 1]))
    assert result["mae"] == pytest.approx(4 / 3)
    assert result["position_score"] == pytest.approx(-50.0)
    assert result["spearman"] == pytest.approx(-1.0)

    labels = make_labels(2, 2)
    result = score_event(labels, predict(labels, [2, 1]))
    assert result["position_score"] == pytest.approx(-100.0)


def test_non_classified_car_predicted_to_win_costs_nothing_in_position_score():
    # Car 4 (not classified) is predicted 1st; the classified cars keep their relative order.
    labels = make_labels(3, 4)
    result = score_event(labels, predict(labels, [2, 3, 4, 1]))
    assert result["position_score"] == pytest.approx(100.0)
    assert result["mae"] == pytest.approx(1.5)  # errors 1, 1, 1, 3
    assert result["winner_hit"] == 0


def test_undefined_scores_are_none():
    labels = make_labels(1, 3)
    result = score_event(labels, predict(labels, [1, 2, 3]))
    assert result["position_score"] is None
    assert result["n_classified"] == 1

    labels = make_labels(0, 2)
    assert score_event(labels, predict(labels, [2, 1]))["position_score"] is None

    labels = make_labels(1, 1)
    result = score_event(labels, predict(labels, [1]))
    assert result["spearman"] is None
    assert result["position_score"] is None
    assert result["winner_hit"] == 1
    assert result["podium_overlap"] == 1


def test_spearman_of_two_cars_is_plus_or_minus_one():
    # Two cars always give a defined Spearman (+1 or -1); check the boundary values.
    labels = make_labels(2, 2)
    assert score_event(labels, predict(labels, [1, 2]))["spearman"] == pytest.approx(1.0)
    assert score_event(labels, predict(labels, [2, 1]))["spearman"] == pytest.approx(-1.0)


def test_position_score_averages_to_zero_over_all_permutations():
    labels = make_labels(4, 4)
    scores = [
        score_event(labels, predict(labels, p))["position_score"] for p in permutations(range(1, 5))
    ]
    assert len(scores) == 24
    assert sum(scores) / 24 == pytest.approx(0.0)


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 0.5), (3, 8 / 9), (10, 99 / 30)])
def test_mae_random(k, expected):
    assert mae_random(k) == pytest.approx(expected)


def test_mae_random_rejects_zero():
    with pytest.raises(ValueError):
        mae_random(0)


def test_position_score_function():
    assert position_score(0.0, 5) == 100.0
    assert position_score(0.5, 2) == pytest.approx(0.0)
    assert position_score(0.0, 1) is None


def test_result_keys_and_types():
    labels = make_labels(3, 5)
    result = score_event(labels, predict(labels, [2, 1, 3, 5, 4]))
    assert tuple(result) == METRIC_COLUMNS
    for key in ("n_cars", "n_classified", "winner_hit", "podium_overlap"):
        assert type(result[key]) is int
    for key in ("mae", "spearman", "position_score"):
        assert type(result[key]) is float


def test_prediction_is_aligned_by_index_not_position():
    index = [30, 10, 20, 40]
    labels = make_labels(4, 4, index=index)
    # Series in another order than labels: the same predicted ranks per car.
    predicted = pd.Series({40: 4, 20: 3, 10: 2, 30: 1})
    result = score_event(labels, predicted.reindex(index))
    assert result["mae"] == 0
    assert result["position_score"] == pytest.approx(100.0)

    # Same car -> rank mapping, different index values than labels: rejected.
    with pytest.raises(ValueError, match="same index"):
        score_event(labels, pd.Series([1, 2, 3, 4], index=[0, 1, 2, 3]))


def test_shuffled_index_scores_by_car():
    labels = make_labels(3, 4, index=[30, 10, 20, 40])
    result = score_event(labels, pd.Series([2, 1, 3, 4], index=labels.index))
    assert result["mae"] == pytest.approx(0.5)
    assert result["winner_hit"] == 0


def _bad(mutate):
    labels = make_labels(3, 5)
    predicted = predict(labels, [1, 2, 3, 4, 5])
    return mutate(labels, predicted)


def _drop_column(labels, predicted):
    return labels.drop(columns="classified"), predicted


def _empty(labels, predicted):
    return labels.iloc[0:0], predicted.iloc[0:0]


def _final_rank_not_permutation(labels, predicted):
    labels["final_rank"] = [1, 2, 3, 4, 4]
    return labels, predicted


def _final_rank_na(labels, predicted):
    labels["final_rank"] = pd.array([1, 2, 3, 4, None], dtype="Int64")
    return labels, predicted


def _classified_na(labels, predicted):
    labels["classified"] = pd.array([True, True, True, False, None], dtype="boolean")
    return labels, predicted


def _classified_rank_set_on_unclassified(labels, predicted):
    labels["classified_rank"] = pd.array([1, 2, 3, 4, None], dtype="Int64")
    return labels, predicted


def _classified_rank_missing_on_classified(labels, predicted):
    labels["classified_rank"] = pd.array([1, 2, None, None, None], dtype="Int64")
    return labels, predicted


def _classified_rank_not_permutation(labels, predicted):
    labels["classified_rank"] = pd.array([1, 1, 3, None, None], dtype="Int64")
    return labels, predicted


def _classified_rank_differs_from_final_rank(labels, predicted):
    labels["classified_rank"] = pd.array([2, 1, 3, None, None], dtype="Int64")
    return labels, predicted


def _other_index(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, 5], index=range(10, 15))


def _predicted_na(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, None], index=labels.index)


def _predicted_inf(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, float("inf")], index=labels.index)


def _predicted_fraction(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, 4.5], index=labels.index)


def _predicted_duplicate(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, 4], index=labels.index)


def _predicted_out_of_range(labels, predicted):
    return labels, pd.Series([1, 2, 3, 4, 6], index=labels.index)


@pytest.mark.parametrize(
    "mutate",
    [
        _drop_column,
        _empty,
        _final_rank_not_permutation,
        _final_rank_na,
        _classified_na,
        _classified_rank_set_on_unclassified,
        _classified_rank_missing_on_classified,
        _classified_rank_not_permutation,
        _classified_rank_differs_from_final_rank,
        _other_index,
        _predicted_na,
        _predicted_inf,
        _predicted_fraction,
        _predicted_duplicate,
        _predicted_out_of_range,
    ],
)
def test_invalid_input_raises(mutate):
    labels, predicted = _bad(mutate)
    with pytest.raises(ValueError):
        score_event(labels, predicted)
