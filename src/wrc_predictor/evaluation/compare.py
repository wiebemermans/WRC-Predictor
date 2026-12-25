"""Paired comparison of models that were backtested on the same events.

The position score of one event varies by 23 to 27 points from event to event, much more than the
difference between two models (see `docs/exploration.md`, "Noise floor"). Comparing the two means
side by side is therefore mostly noise from the events. Taking the difference per event first
removes that shared spread: the standard error of the mean difference is the SD of the differences
over the events, not the SD of the scores. The reference is the model every other model is
compared with; a positive `delta_score` means the model beats the reference.
"""

from __future__ import annotations

import math

import pandas as pd

PAIRED_COLUMNS = (
    "model",
    "events",
    "delta_score",
    "delta_score_se",
    "delta_mae",
    "delta_mae_se",
    "better",
    "worse",
)


def paired_differences(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    """One row per model other than `reference`: its mean per-event difference to the reference.

    `results` holds mode A backtest rows (`RESULT_COLUMNS`). Every model must be scored on exactly
    the events of the reference, once each. `delta_score` and its standard error skip events where
    either position score is missing; `events` counts all paired events. The standard errors need
    at least two values and are missing otherwise. `better` and `worse` count the events where the
    model's position score is higher or lower than the reference's.
    """
    if (results["mode"] != "A").any():
        raise ValueError("Paired comparison needs mode A rows only")
    return paired_event_differences(results, reference)


def paired_event_differences(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    """`paired_differences` for any table with one row per model and event.

    Used for mode B, where the caller first takes the mean per event over the cut-offs of a part of
    the rally: the cut-offs of one rally are not independent, so the rally is the unit.
    """
    if reference not in set(results["model"]):
        raise ValueError(f"Reference model {reference!r} is not in the results")
    ref = _one_row_per_event(results[results["model"] == reference], reference)
    rows = []
    for model, part in results[results["model"] != reference].groupby("model", sort=True):
        if set(part["event_id"]) != set(ref.index):
            raise ValueError(f"Model {model!r} was not scored on the same events as {reference!r}")
        other = _one_row_per_event(part, model)
        score = (other["position_score"] - ref["position_score"]).dropna()
        mae = other["mae"] - ref["mae"]
        rows.append(
            {
                "model": model,
                "events": len(other),
                "delta_score": score.mean(),
                "delta_score_se": _standard_error(score),
                "delta_mae": mae.mean(),
                "delta_mae_se": _standard_error(mae),
                "better": int((score > 0).sum()),
                "worse": int((score < 0).sum()),
            }
        )
    return pd.DataFrame(rows, columns=list(PAIRED_COLUMNS))


def _one_row_per_event(part: pd.DataFrame, name: str) -> pd.DataFrame:
    """The rows of one model indexed by event; two rows for one event would be ambiguous."""
    if part["event_id"].duplicated().any():
        raise ValueError(f"Model {name!r} has more than one row for the same event")
    return part.set_index("event_id")[["position_score", "mae"]].astype("float64")


def _standard_error(values: pd.Series) -> float:
    """Sample SD over the number of values, missing below two values."""
    count = values.count()
    if count < 2:
        return math.nan
    return float(values.std(ddof=1) / math.sqrt(count))
