"""Metrics of one predicted final order against the real one."""

import numpy as np
import pandas as pd

METRIC_COLUMNS: tuple[str, ...] = (
    "n_cars",
    "n_classified",
    "mae",
    "spearman",
    "winner_hit",
    "podium_overlap",
    "position_score",
)

PODIUM_SIZE = 3
REQUIRED_LABEL_COLUMNS = ("final_rank", "classified", "classified_rank")


def mae_random(k: int) -> float:
    """Expected MAE of a uniformly random order of ``k`` cars: ``(k**2 - 1) / (3 * k)``."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return (k**2 - 1) / (3 * k)


def position_score(mae: float, k: int) -> float | None:
    """``100 * (1 - mae / mae_random(k))``; ``None`` for fewer than two cars.

    100 is a perfect order, 0 is as good as a random order and the score can be negative.
    """
    if k < 2:
        return None
    return 100 * (1 - mae / mae_random(k))


def _integer_values(values: pd.Series, name: str) -> np.ndarray:
    """The values as an int array; raises if any is missing, non-finite or not integer-valued."""
    if values.isna().any():
        raise ValueError(f"{name} has missing values")
    floats = values.to_numpy(dtype=float)
    if not np.isfinite(floats).all():
        raise ValueError(f"{name} has non-finite values")
    if (floats != np.round(floats)).any():
        raise ValueError(f"{name} has non-integer values")
    return floats.astype(int)


def _require_permutation(values: np.ndarray, name: str) -> None:
    if not np.array_equal(np.sort(values), np.arange(1, len(values) + 1)):
        raise ValueError(f"{name} must be a permutation of 1..{len(values)}")


def _validate(labels: pd.DataFrame, predicted: pd.Series) -> None:
    missing = [column for column in REQUIRED_LABEL_COLUMNS if column not in labels.columns]
    if missing:
        raise ValueError(f"labels is missing columns: {', '.join(missing)}")
    if labels.empty:
        raise ValueError("labels has no rows")

    final_rank = _integer_values(labels["final_rank"], "final_rank")
    _require_permutation(final_rank, "final_rank")

    if labels["classified"].isna().any():
        raise ValueError("classified has missing values")
    classified = labels["classified"].to_numpy(dtype=bool)
    classified_rank = labels["classified_rank"]
    if (classified_rank.notna().to_numpy() != classified).any():
        raise ValueError("classified_rank must be set exactly for the classified cars")
    ranks = _integer_values(classified_rank[classified], "classified_rank")
    _require_permutation(ranks, "classified_rank")
    if (ranks != final_rank[classified]).any():
        raise ValueError("classified_rank must equal final_rank for the classified cars")

    if not predicted.index.equals(labels.index):
        raise ValueError("predicted must have the same index as labels")
    _require_permutation(_integer_values(predicted, "predicted"), "predicted")


def score_event(labels: pd.DataFrame, predicted: pd.Series) -> dict[str, int | float | None]:
    """All metrics of one prediction of one event (or one stage cut-off).

    ``labels`` has the columns ``final_rank`` (1..n, every car), ``classified`` and
    ``classified_rank`` (1..k for classified cars, missing otherwise); ``predicted`` holds the
    predicted ranks (a permutation of 1..n) with the same index. ``mae``, ``spearman``,
    ``winner_hit`` and ``podium_overlap`` use all cars, with non-classified cars ranked last in
    ``final_rank``. ``position_score`` counts only the classified cars: their predicted ranks are
    renumbered 1..k and compared with ``classified_rank``.
    """
    _validate(labels, predicted)
    n = len(labels)
    final_rank = labels["final_rank"].astype(float)
    pred = predicted.astype(float)

    mae = float((pred - final_rank).abs().mean())
    spearman = pred.corr(final_rank, method="spearman") if n >= 2 else float("nan")

    top = min(PODIUM_SIZE, n)
    winner_hit = int(final_rank[pred == 1].iloc[0] == 1)
    podium_overlap = int(((pred <= top) & (final_rank <= top)).sum())

    classified = labels["classified"].to_numpy(dtype=bool)
    k = int(classified.sum())
    score = None
    if k >= 2:
        renumbered = pred[classified].rank(method="first")
        classified_mae = float(
            (renumbered - labels["classified_rank"][classified].astype(float)).abs().mean()
        )
        score = position_score(classified_mae, k)

    return {
        "n_cars": n,
        "n_classified": k,
        "mae": mae,
        "spearman": None if np.isnan(spearman) else float(spearman),
        "winner_hit": winner_hit,
        "podium_overlap": podium_overlap,
        "position_score": None if score is None else float(score),
    }
