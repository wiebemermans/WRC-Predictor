"""Shared statistics of the exploration: event bootstrap, grouped rates and a dispersion check.

Rallies are the independent units: cars of one rally share the road, the weather and the stage
plan, so intervals resample whole events (with replacement) on per-event sufficient statistics
(a count and a total), never single rows. Everything is deterministic: every random draw comes
from `numpy.random.default_rng(seed)`, and `resamples` and `seed` are explicit arguments so a test
can use few resamples. Intervals are 95% percentile intervals. A cell with fewer than
`MIN_EVENTS` events or `MIN_OBSERVATIONS` observations is flagged `small`; its values are kept.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261204
MIN_EVENTS = 8
MIN_OBSERVATIONS = 30
DECIMALS = 4

INTERVAL_PERCENTILES = (2.5, 97.5)
GROUPED_RATE_COLUMNS = ("observations", "events", "rate", "ci_low", "ci_high", "small")
_TIE = 1e-12  # tolerance when comparing a permuted statistic with the observed one


def bootstrap_ratio(
    numerators: Sequence[float] | np.ndarray,
    denominators: Sequence[float] | np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% interval of `sum(numerators) / sum(denominators)` over events resampled with replacement.

    One entry per event in each argument (for example the retired cars and the starters of that
    event). A resample whose denominators sum to 0 gives no ratio and is left out; if every
    resample has none, the interval is `(nan, nan)`.
    """
    num = np.asarray(numerators, dtype="float64")
    den = np.asarray(denominators, dtype="float64")
    if num.ndim != 1 or num.shape != den.shape:
        raise ValueError("numerators and denominators must be 1-D and have the same length")
    if len(num) == 0:
        raise ValueError("A bootstrap needs at least one event")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(num), size=(resamples, len(num)))
    totals = den[index].sum(axis=1)
    sums = num[index].sum(axis=1)
    ratios = sums[totals > 0] / totals[totals > 0]
    if len(ratios) == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(ratios, INTERVAL_PERCENTILES)
    return float(low), float(high)


def bootstrap_mean(
    values: Sequence[float] | np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """95% interval of the mean of per-event values (for example a Spearman per event)."""
    values = np.asarray(values, dtype="float64")
    return bootstrap_ratio(values, np.ones_like(values), resamples=resamples, seed=seed)


def is_small(events: int, observations: int) -> bool:
    """True if a cell has fewer than `MIN_EVENTS` events or `MIN_OBSERVATIONS` observations."""
    return events < MIN_EVENTS or observations < MIN_OBSERVATIONS


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; the frame has {list(df.columns)}")


def _checked_outcome(df: pd.DataFrame, outcome: str) -> pd.Series:
    """The outcome column as floats; it must be complete and numeric or boolean."""
    if df[outcome].isna().any():
        raise ValueError(f"Outcome column '{outcome}' has missing values")
    return df[outcome].astype("float64")


def grouped_rates(
    df: pd.DataFrame,
    by: str | Sequence[str],
    outcome: str,
    *,
    event: str = "event_id",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """The mean of `outcome` per group of `by`, with an event-bootstrap interval.

    `df` has one row per observation (for example per car and event) and an `outcome` that is 0/1
    or a number. Per group the result has `observations`, `events`, `rate` (the mean), `ci_low`,
    `ci_high` (resampling the events of the group, ratio of sums) and `small`
    (see `is_small`). Rows are sorted by the group columns. No rows give an empty frame.
    """
    keys = [by] if isinstance(by, str) else list(by)
    _require_columns(df, [*keys, outcome, event])
    columns = [*keys, *GROUPED_RATE_COLUMNS]
    if df.empty:
        return pd.DataFrame(columns=columns)
    data = df[[*keys, event]].assign(_outcome=_checked_outcome(df, outcome))
    rows = []
    for group, part in data.groupby(keys, sort=True):
        per_event = part.groupby(event)["_outcome"].agg(["sum", "count"])
        low, high = bootstrap_ratio(
            per_event["sum"], per_event["count"], resamples=resamples, seed=seed
        )
        group = group if isinstance(group, tuple) else (group,)
        observations, events = len(part), len(per_event)
        rows.append(
            {
                **dict(zip(keys, group, strict=True)),
                "observations": observations,
                "events": events,
                "rate": part["_outcome"].mean(),
                "ci_low": low,
                "ci_high": high,
                "small": is_small(events, observations),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def add_all_group(df: pd.DataFrame, group: str = "group", label: str = "all") -> pd.DataFrame:
    """`df` with every row repeated once more with `group` set to `label` (the whole sample)."""
    return pd.concat([df, df.assign(**{group: label})], ignore_index=True)


def wide_rates(
    df: pd.DataFrame,
    by: str | Sequence[str],
    outcomes: Sequence[str],
    *,
    event: str = "event_id",
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """`grouped_rates` of several 0/1 outcomes side by side, one row per group.

    Columns: the group columns, `observations`, `events`, `small`, then `{outcome}_rate`,
    `{outcome}_ci_low` and `{outcome}_ci_high` per outcome. The counts and `small` do not depend
    on the outcome.
    """
    keys = [by] if isinstance(by, str) else list(by)
    out = None
    for outcome in outcomes:
        rates = grouped_rates(df, keys, outcome, event=event, resamples=resamples, seed=seed)
        renamed = rates.rename(
            columns={
                "rate": f"{outcome}_rate",
                "ci_low": f"{outcome}_ci_low",
                "ci_high": f"{outcome}_ci_high",
            }
        )
        out = (
            renamed
            if out is None
            else out.merge(renamed, on=[*keys, "observations", "events", "small"])
        )
    if out is None:
        raise ValueError("wide_rates needs at least one outcome")
    counts = ["observations", "events", "small"]
    return out[[*keys, *counts, *(c for c in out.columns if c not in [*keys, *counts])]]


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two samples; `nan` if either is constant."""
    xm, ym = x - x.mean(), y - y.mean()
    denominator = np.sqrt((xm**2).sum() * (ym**2).sum())
    return float((xm * ym).sum() / denominator) if denominator > 0 else float("nan")


def bootstrap_correlation(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Pearson r of paired samples and its 95% interval from resampling the pairs.

    Returns `(r, low, high)`. Resamples in which `x` or `y` is constant give no r and are left
    out; if all are, the interval is `(nan, nan)`. Needs at least two pairs.
    """
    xs, ys = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    if xs.ndim != 1 or xs.shape != ys.shape:
        raise ValueError("x and y must be 1-D and have the same length")
    if len(xs) < 2:
        raise ValueError("A correlation needs at least two pairs")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(xs), size=(resamples, len(xs)))
    xm = xs[index] - xs[index].mean(axis=1, keepdims=True)
    ym = ys[index] - ys[index].mean(axis=1, keepdims=True)
    denominator = np.sqrt((xm**2).sum(axis=1) * (ym**2).sum(axis=1))
    valid = denominator > 0
    point = _pearson(xs, ys)
    if not valid.any():
        return point, float("nan"), float("nan")
    r = (xm[valid] * ym[valid]).sum(axis=1) / denominator[valid]
    low, high = np.percentile(r, INTERVAL_PERCENTILES)
    return point, float(low), float(high)


def _event_sums(values: np.ndarray, events: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """The event codes of the rows and the number of events; rows are grouped by `events`."""
    codes, uniques = pd.factorize(pd.Series(list(events)))
    if len(codes) != len(values):
        raise ValueError("events must have one label per row")
    return codes, len(uniques)


def bootstrap_pooled_ols(
    x: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    events: Sequence,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pooled least squares `y ~ 1 + x` with 95% intervals from resampling whole events.

    `x` has one row per observation and one column per regressor (no intercept column), `events`
    one event label per row. Returns the coefficients (the intercept first), their lower and upper
    interval ends. A resample works on per-event sums of `X'X` and `X'y`, and solves with a
    pseudo-inverse, so a resample with collinear regressors still gives a (minimum-norm) answer.
    """
    xs = np.asarray(x, dtype="float64")
    ys = np.asarray(y, dtype="float64")
    if xs.ndim != 2 or len(xs) != len(ys):
        raise ValueError("x must be 2-D with one row per y")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    design = np.column_stack([np.ones(len(xs)), xs])
    codes, count = _event_sums(ys, events)
    width = design.shape[1]
    xtx = np.zeros((count, width, width))
    xty = np.zeros((count, width))
    np.add.at(xtx, codes, design[:, :, None] * design[:, None, :])
    np.add.at(xty, codes, design * ys[:, None])
    point = np.linalg.pinv(xtx.sum(axis=0)) @ xty.sum(axis=0)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, count, size=(resamples, count))
    solved = np.einsum("rij,rj->ri", np.linalg.pinv(xtx[index].sum(axis=1)), xty[index].sum(axis=1))
    low, high = np.percentile(solved, INTERVAL_PERCENTILES, axis=0)
    return point, low, high


def bootstrap_pooled_correlation(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    events: Sequence,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Pearson r over all rows pooled, with a 95% interval from resampling whole events.

    Returns `(r, low, high)`; resamples without spread in `a` or `b` are left out, and if all are
    the interval is `(nan, nan)`.
    """
    xs, ys = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if xs.ndim != 1 or xs.shape != ys.shape:
        raise ValueError("a and b must be 1-D and have the same length")
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    codes, count = _event_sums(xs, events)
    sums = np.zeros((count, 6))
    for column, values in enumerate((np.ones(len(xs)), xs, ys, xs * xs, ys * ys, xs * ys)):
        np.add.at(sums[:, column], codes, values)

    def pearson(total: np.ndarray) -> np.ndarray:
        n, sx, sy, sxx, syy, sxy = total.T
        spread = (n * sxx - sx**2) * (n * syy - sy**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(spread > 0, (n * sxy - sx * sy) / np.sqrt(spread), np.nan)

    point = float(pearson(sums.sum(axis=0)[None, :])[0])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, count, size=(resamples, count))
    r = pearson(sums[index].sum(axis=1))
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return point, float("nan"), float("nan")
    low, high = np.percentile(r, INTERVAL_PERCENTILES)
    return point, float(low), float(high)


def _dispersion_statistic(sums: np.ndarray, sizes: np.ndarray, pooled: float) -> float:
    """`sum_g n_g (p_g - p)^2 / (p (1 - p))`: about chi-square with G - 1 degrees of freedom."""
    return float((sizes * (sums / sizes - pooled) ** 2).sum() / (pooled * (1 - pooled)))


def dispersion_check(
    df: pd.DataFrame,
    by: str | Sequence[str],
    outcome: str,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Do the group rates of a 0/1 `outcome` differ more than binomial noise alone explains?

    Compares the spread of the group rates with what independent 0/1 draws at the pooled rate give.
    `observed_sd` is the observation-weighted SD of the group rates around the pooled rate;
    `expected_sd` is its expectation under the binomial null, `sqrt((G - 1) p (1 - p) / N)` (the
    pooled rate is estimated from the same rows, hence `G - 1`); `statistic` is
    `sum_g n_g (p_g - p)^2 / (p (1 - p))`. `p_value` is a permutation p-value: the outcomes are
    shuffled across the rows (group sizes fixed), `resamples` times, and it is the share of
    shuffles with a statistic at least as large (counting the observed one). It treats the rows
    as exchangeable, so it only fits a null of independent observations. Returns `observed_sd`,
    `expected_sd`, `statistic`, `p_value`, `groups` and `observations`. Needs at least two groups;
    a pooled rate of exactly 0 or 1 has no spread to test and gives `nan` for `statistic` and
    `p_value`.
    """
    keys = [by] if isinstance(by, str) else list(by)
    _require_columns(df, [*keys, outcome])
    values = _checked_outcome(df, outcome).to_numpy()
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError(f"Outcome column '{outcome}' must be 0/1")
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(df[keys]))
    groups, observations = len(uniques), len(values)
    if groups < 2:
        raise ValueError(f"A dispersion check needs at least two groups, got {groups}")
    sizes = np.bincount(codes).astype("float64")
    sums = np.bincount(codes, weights=values)
    pooled = float(values.mean())
    observed_sd = float(np.sqrt((sizes * (sums / sizes - pooled) ** 2).sum() / observations))
    result = {
        "observed_sd": observed_sd,
        "expected_sd": float(np.sqrt((groups - 1) * pooled * (1 - pooled) / observations)),
        "statistic": float("nan"),
        "p_value": float("nan"),
        "groups": groups,
        "observations": observations,
    }
    if pooled in (0.0, 1.0):
        return result
    statistic = _dispersion_statistic(sums, sizes, pooled)
    rng = np.random.default_rng(seed)
    at_least_as_large = 0
    for _ in range(resamples):
        shuffled = np.bincount(codes, weights=rng.permutation(values))
        if _dispersion_statistic(shuffled, sizes, pooled) >= statistic - _TIE:
            at_least_as_large += 1
    result["statistic"] = statistic
    result["p_value"] = (1 + at_least_as_large) / (resamples + 1)
    return result


def round_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Round every float column to `DECIMALS` places, so a rerun gives identical CSV bytes."""
    return df.round(DECIMALS)
