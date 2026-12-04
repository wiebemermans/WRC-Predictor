from itertools import product

import numpy as np
import pandas as pd
import pytest

from wrc_predictor.exploration import stats
from wrc_predictor.exploration.stats import (
    bootstrap_mean,
    bootstrap_ratio,
    dispersion_check,
    grouped_rates,
    is_small,
    round_for_csv,
)

FEW = {"resamples": 200, "seed": 7}


# --- bootstrap ---------------------------------------------------------------------------------


def test_bootstrap_ratio_is_deterministic_for_a_seed():
    numerators, denominators = [1, 0, 3, 2, 1, 4], [4, 5, 6, 5, 4, 8]
    first = bootstrap_ratio(numerators, denominators, **FEW)
    assert bootstrap_ratio(numerators, denominators, **FEW) == first
    assert bootstrap_ratio(numerators, denominators, resamples=200, seed=8) != first


def test_bootstrap_ratio_is_degenerate_when_all_events_are_equal():
    assert bootstrap_ratio([2, 2, 2, 2], [4, 4, 4, 4], **FEW) == (0.5, 0.5)
    assert bootstrap_ratio([1, 2, 3], [10, 20, 30], **FEW) == pytest.approx((0.1, 0.1))
    assert bootstrap_mean([0.25] * 5, **FEW) == (0.25, 0.25)


def test_bootstrap_ratio_interval_spans_the_possible_ratios_of_sums():
    # Two events: the ratio of sums of a resample is 1 (1,1), 6/11 (1,5 in either order) or 0.5.
    low, high = bootstrap_ratio([1, 5], [1, 10], resamples=2000, seed=1)
    assert low == pytest.approx(0.5)
    assert high == pytest.approx(1.0)


def test_bootstrap_ratio_is_a_ratio_of_sums_and_not_a_mean_of_ratios():
    numerators, denominators = [1, 5, 2], [1, 10, 4]
    possible = {
        sum(numerators[i] for i in pick) / sum(denominators[i] for i in pick)
        for pick in product(range(3), repeat=3)
    }
    low, high = bootstrap_ratio(numerators, denominators, resamples=1, seed=3)
    assert low == high
    assert any(low == pytest.approx(value) for value in possible)


def test_bootstrap_ratio_skips_resamples_without_denominator():
    low, high = bootstrap_ratio([0, 1], [0, 2], **FEW)
    assert (low, high) == (0.5, 0.5)
    assert all(np.isnan(value) for value in bootstrap_ratio([0, 0], [0, 0], **FEW))


def test_bootstrap_mean_is_the_interval_of_the_mean():
    low, high = bootstrap_mean([0.0, 1.0], resamples=2000, seed=1)
    assert (low, high) == (0.0, 1.0)


@pytest.mark.parametrize(
    "args, kwargs",
    [(([1, 2], [1]), {}), (([], []), {}), (([1], [1]), {"resamples": 0})],
)
def test_bootstrap_ratio_validates_its_input(args, kwargs):
    with pytest.raises(ValueError):
        bootstrap_ratio(*args, **kwargs)


def test_is_small_flags_few_events_or_few_observations():
    assert is_small(stats.MIN_EVENTS - 1, 1000)
    assert is_small(100, stats.MIN_OBSERVATIONS - 1)
    assert not is_small(stats.MIN_EVENTS, stats.MIN_OBSERVATIONS)


# --- grouped_rates -----------------------------------------------------------------------------


def rate_frame() -> pd.DataFrame:
    rows = []
    for event in range(1, 11):  # 10 events with 4 cars; surface A in the odd events
        for car in range(4):
            rows.append(
                {
                    "event_id": event,
                    "surface": "A" if event % 2 else "B",
                    "era": "old" if event <= 5 else "new",
                    "out": car == 0 or (event == 1 and car == 1),
                }
            )
    return pd.DataFrame(rows)


def test_grouped_rates_counts_rates_and_small_flag():
    out = grouped_rates(rate_frame(), "surface", "out", **FEW)
    assert list(out.columns) == ["surface", *stats.GROUPED_RATE_COLUMNS]
    a, b = out.set_index("surface").loc["A"], out.set_index("surface").loc["B"]
    assert (a["observations"], a["events"]) == (20, 5)
    assert a["rate"] == pytest.approx(6 / 20)
    assert b["rate"] == pytest.approx(5 / 20)
    assert a["ci_low"] <= a["rate"] <= a["ci_high"]
    assert a["small"] and b["small"]  # 5 events < MIN_EVENTS and 20 < MIN_OBSERVATIONS


def test_grouped_rates_small_is_false_for_a_large_cell():
    out = grouped_rates(rate_frame(), "era", "out", **FEW).set_index("era")
    assert out["small"].all()  # 5 events per era
    rows = [{"event_id": e, "g": "x", "out": e % 2} for e in range(10) for _ in range(4)]
    big = grouped_rates(pd.DataFrame(rows), "g", "out", **FEW)
    assert not big["small"].iloc[0]
    assert big["rate"].iloc[0] == pytest.approx(0.5)


def test_grouped_rates_accepts_several_keys_and_is_sorted():
    out = grouped_rates(rate_frame(), ["surface", "era"], "out", **FEW)
    assert list(zip(out["surface"], out["era"], strict=True)) == [
        ("A", "new"),
        ("A", "old"),
        ("B", "new"),
        ("B", "old"),
    ]
    assert out["observations"].sum() == 40


def test_grouped_rates_is_degenerate_for_equal_events():
    df = pd.DataFrame({"event_id": [1, 1, 2, 2, 3, 3], "g": "x", "out": [1, 0, 1, 0, 1, 0]})
    out = grouped_rates(df, "g", "out", **FEW).iloc[0]
    assert (out["rate"], out["ci_low"], out["ci_high"]) == (0.5, 0.5, 0.5)


def test_grouped_rates_of_nothing_is_empty_and_input_is_validated():
    empty = rate_frame().iloc[0:0]
    assert grouped_rates(empty, "surface", "out", **FEW).empty
    with pytest.raises(ValueError, match="Missing columns"):
        grouped_rates(rate_frame(), "nonsense", "out", **FEW)
    missing = rate_frame().astype({"out": "float64"})
    missing.loc[0, "out"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        grouped_rates(missing, "surface", "out", **FEW)


# --- dispersion_check --------------------------------------------------------------------------


def test_dispersion_statistic_of_a_hand_example():
    df = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "out": [1, 1, 0, 0, 1, 1, 1, 1]})
    result = dispersion_check(df, "g", "out", **FEW)
    assert result["observations"] == 8
    assert result["groups"] == 2
    assert result["observed_sd"] == pytest.approx(0.25)
    assert result["expected_sd"] == pytest.approx(np.sqrt((2 - 1) * 0.75 * 0.25 / 8))
    assert result["statistic"] == pytest.approx(0.5 / 0.1875)


def test_dispersion_check_homogeneous_groups_have_a_high_p_value():
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"g": np.repeat(np.arange(10), 100), "out": rng.random(1000) < 0.3})
    result = dispersion_check(df.astype({"out": "int64"}), "g", "out", **FEW)
    assert result["p_value"] > 0.05
    assert result["observed_sd"] == pytest.approx(result["expected_sd"], rel=0.6)


def test_dispersion_check_separated_groups_have_a_low_p_value():
    rng = np.random.default_rng(12)
    rows = [
        {"g": group, "out": int(rng.random() < rate)}
        for group, rate in (("low", 0.1), ("mid", 0.5), ("high", 0.9))
        for _ in range(100)
    ]
    result = dispersion_check(pd.DataFrame(rows), "g", "out", **FEW)
    assert result["p_value"] == pytest.approx(1 / (FEW["resamples"] + 1))
    assert result["observed_sd"] > 2 * result["expected_sd"]


def test_dispersion_check_is_deterministic_and_takes_several_keys():
    rng = np.random.default_rng(13)
    df = pd.DataFrame(
        {"a": np.repeat([1, 2], 50), "b": np.tile(["x", "y"], 50), "out": rng.integers(0, 2, 100)}
    )
    first = dispersion_check(df, ["a", "b"], "out", **FEW)
    assert first["groups"] == 4
    assert dispersion_check(df, ["a", "b"], "out", **FEW) == first


def test_dispersion_check_without_spread_and_bad_input():
    constant = pd.DataFrame({"g": ["a", "b"] * 5, "out": [0] * 10})
    result = dispersion_check(constant, "g", "out", **FEW)
    assert np.isnan(result["statistic"]) and np.isnan(result["p_value"])
    assert result["observed_sd"] == 0
    with pytest.raises(ValueError, match="at least two groups"):
        dispersion_check(constant.assign(g="a"), "g", "out", **FEW)
    with pytest.raises(ValueError, match="0/1"):
        dispersion_check(constant.assign(out=[2] * 10), "g", "out", **FEW)


def test_round_for_csv_rounds_floats_only():
    df = pd.DataFrame({"a": [1.123456789], "n": [3]})
    out = round_for_csv(df)
    assert out["a"].iloc[0] == 1.1235
    assert out["n"].iloc[0] == 3


# --- wide_rates, add_all_group and bootstrap_correlation -----------------------------------------


def test_add_all_group_repeats_every_row_for_the_whole_sample():
    df = pd.DataFrame({"group": ["a", "b"], "x": [1, 2]})
    out = stats.add_all_group(df)
    assert out["group"].tolist() == ["a", "b", "all", "all"]
    assert out["x"].tolist() == [1, 2, 1, 2]


def test_wide_rates_puts_the_outcomes_side_by_side():
    df = rate_frame().assign(other=lambda d: (d["event_id"] > 5).astype(int))
    out = stats.wide_rates(df, "surface", ["out", "other"], **FEW)
    assert list(out.columns) == [
        "surface",
        "observations",
        "events",
        "small",
        "out_rate",
        "out_ci_low",
        "out_ci_high",
        "other_rate",
        "other_ci_low",
        "other_ci_high",
    ]
    a = out.set_index("surface").loc["A"]
    assert a["out_rate"] == pytest.approx(6 / 20)
    assert a["other_rate"] == pytest.approx(8 / 20)  # events 7 and 9 of A's 1, 3, 5, 7, 9
    with pytest.raises(ValueError, match="at least one outcome"):
        stats.wide_rates(df, "surface", [], **FEW)


def test_bootstrap_correlation_of_a_perfect_relation_is_degenerate():
    r, low, high = stats.bootstrap_correlation([1, 2, 3, 4], [2, 4, 6, 8], **FEW)
    assert (r, low, high) == (pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0))
    r, low, high = stats.bootstrap_correlation([1, 2, 3, 4], [8, 6, 4, 2], **FEW)
    assert (r, low, high) == (pytest.approx(-1.0), pytest.approx(-1.0), pytest.approx(-1.0))


def test_bootstrap_correlation_is_deterministic_and_brackets_a_noisy_relation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=40)
    y = x + rng.normal(size=40)
    first = stats.bootstrap_correlation(x, y, **FEW)
    assert stats.bootstrap_correlation(x, y, **FEW) == first
    r, low, high = first
    assert low < r < high
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_bootstrap_correlation_with_a_constant_sample_and_bad_input():
    r, low, high = stats.bootstrap_correlation([1, 1, 1], [1, 2, 3], **FEW)
    assert np.isnan(r) and np.isnan(low) and np.isnan(high)
    with pytest.raises(ValueError, match="same length"):
        stats.bootstrap_correlation([1, 2], [1], **FEW)
    with pytest.raises(ValueError, match="two pairs"):
        stats.bootstrap_correlation([1], [1], **FEW)
    with pytest.raises(ValueError, match="resamples"):
        stats.bootstrap_correlation([1, 2], [1, 2], resamples=0)


# --- pooled regression and correlation over events ----------------------------------------------


def planted_regression():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(60, 2))
    events = np.repeat(np.arange(6), 10)
    return x, 1.0 + 2.0 * x[:, 0] - 0.5 * x[:, 1], events


def test_bootstrap_pooled_ols_recovers_a_planted_relation():
    x, y, events = planted_regression()
    point, low, high = stats.bootstrap_pooled_ols(x, y, events, **FEW)
    assert point == pytest.approx([1.0, 2.0, -0.5])
    assert low == pytest.approx([1.0, 2.0, -0.5])  # an exact relation: every resample agrees
    assert high == pytest.approx([1.0, 2.0, -0.5])


def test_bootstrap_pooled_ols_interval_widens_with_noise_and_is_deterministic():
    x, y, events = planted_regression()
    noisy = y + np.random.default_rng(9).normal(scale=1.0, size=len(y))
    first = stats.bootstrap_pooled_ols(x, noisy, events, **FEW)
    again = stats.bootstrap_pooled_ols(x, noisy, events, **FEW)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    point, low, high = first
    assert (low < point).all() and (point < high).all()
    reference = np.linalg.lstsq(np.column_stack([np.ones(60), x]), noisy, rcond=None)[0]
    assert point == pytest.approx(reference)


def test_bootstrap_pooled_ols_handles_collinear_regressors_and_bad_input():
    x = np.column_stack([np.arange(8.0), 2 * np.arange(8.0)])
    point, low, high = stats.bootstrap_pooled_ols(x, np.arange(8.0), np.repeat([0, 1], 4), **FEW)
    assert np.isfinite(point).all() and np.isfinite(low).all() and np.isfinite(high).all()
    with pytest.raises(ValueError, match="one row per y"):
        stats.bootstrap_pooled_ols(x, np.arange(3.0), [0, 0, 1], **FEW)
    with pytest.raises(ValueError, match="resamples"):
        stats.bootstrap_pooled_ols(x, np.arange(8.0), np.repeat([0, 1], 4), resamples=0)
    with pytest.raises(ValueError, match="one label per row"):
        stats.bootstrap_pooled_ols(x, np.arange(8.0), [0, 1], **FEW)


def test_bootstrap_pooled_correlation_of_a_hand_example():
    events = [0, 0, 1, 1, 2, 2]
    r, low, high = stats.bootstrap_pooled_correlation(
        [1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12], events, **FEW
    )
    assert (r, low, high) == (pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0))
    r, _, _ = stats.bootstrap_pooled_correlation([1, 2, 3, 4], [4, 1, 3, 2], [0, 0, 1, 1], **FEW)
    assert r == pytest.approx(np.corrcoef([1, 2, 3, 4], [4, 1, 3, 2])[0, 1])


def test_bootstrap_pooled_correlation_with_a_constant_sample_and_bad_input():
    r, low, high = stats.bootstrap_pooled_correlation(
        [1, 1, 1, 1], [1, 2, 3, 4], [0, 0, 1, 1], **FEW
    )
    assert np.isnan(r) and np.isnan(low) and np.isnan(high)
    with pytest.raises(ValueError, match="same length"):
        stats.bootstrap_pooled_correlation([1, 2], [1], [0, 0], **FEW)
    with pytest.raises(ValueError, match="resamples"):
        stats.bootstrap_pooled_correlation([1, 2], [1, 2], [0, 1], resamples=0)
