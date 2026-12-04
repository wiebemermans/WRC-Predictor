"""Items 4 and 6 of the exploration: what is known before the first stage, and the event history.

**Item 4, the mode A signals.** The four mode A baselines (`MODE_A_BASELINES`: championship,
previous edition, shakedown, entry list) are fitted once on the mode A frames of the validation
seasons and predict every event from its frame without the label columns. That does not leak:
`predict` only uses history from events that started strictly before the event. Each prediction is
scored with `score_event`. Per signal and event: `spearman` and `position_score` (a position score
needs two classified cars; events without one are skipped for that metric and counted), and the
predicted rank of the eventual winner (`winner_rank`, with `winner_first` and `winner_top3`).
Spreads use the event as the unit: `small` is true below `MIN_EVENTS` events (and, with one
observation per event, below `MIN_OBSERVATIONS`).

**The noise floor** (`noise_floor`): the SD and standard error of the position score per signal, and
for every pair of signals the paired difference of the position scores of the same events, with
its SD, standard error and a bootstrap interval. A model has to beat a baseline by more than about
twice the paired standard error before the difference means anything.

**Item 6, the event history** (`history_value`): how often a rally has an earlier edition in the
window and how long ago, how many of its cars drove that edition (matched by `driver_key`, never
`driver_id`), and whether the previous-edition result says something beyond the championship rank.
On the matched cars, ranks within the event are turned into percentiles (rank / n among the matched
cars): `y` the final rank, `x1` the championship rank and `x2` the final rank at the latest earlier
edition. Reported: the per-event Spearman of `x2` and of `x1` against `y`, the pooled correlation of
`x1` and `x2`, and the pooled least squares `y ~ 1 + x1 + x2`. All intervals resample events. The
matched cars are a selection: only drivers who drove an earlier edition count, so the result says
nothing about drivers new to a rally. Events with fewer than `MIN_MATCHED` matched cars are left out
of the matched measures.
"""

from collections.abc import Callable, Mapping
from itertools import combinations

import numpy as np
import pandas as pd

from wrc_predictor.evaluation.frames import LABEL_COLUMNS
from wrc_predictor.evaluation.metrics import score_event
from wrc_predictor.exploration.stats import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    bootstrap_mean,
    bootstrap_pooled_correlation,
    bootstrap_pooled_ols,
    is_small,
)
from wrc_predictor.models.baselines import MODE_A_BASELINES, PREDICTED_RANK, Predictor

MIN_MATCHED = 3
ROUND_BUCKETS = (("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 10_000))
GAP_BUCKETS = ("0", "1", "2", "3+")

SCORE_COLUMNS = (
    "signal",
    "season",
    "round",
    "event_id",
    "surface",
    "spearman",
    "position_score",
    "winner_rank",
    "winner_first",
    "winner_top3",
)
SUMMARY_COLUMNS = (
    "signal",
    "dimension",
    "group",
    "events",
    "position_score_events",
    "spearman_mean",
    "spearman_ci_low",
    "spearman_ci_high",
    "position_score_mean",
    "position_score_ci_low",
    "position_score_ci_high",
    "winner_first_rate",
    "winner_first_ci_low",
    "winner_first_ci_high",
    "winner_top3_rate",
    "winner_top3_ci_low",
    "winner_top3_ci_high",
    "mean_winner_rank",
    "small",
)
NOISE_FLOOR_COLUMNS = ("kind", "signal", "other", "events", "mean", "sd", "se", "ci_low", "ci_high")
HISTORY_COLUMNS = (
    "measure",
    "group",
    "value",
    "ci_low",
    "ci_high",
    "events",
    "observations",
)


def signal_predictions(
    mode_a: pd.DataFrame,
    baselines: Mapping[str, Callable[[], Predictor]] = MODE_A_BASELINES,
) -> pd.DataFrame:
    """The predicted rank of every car of every event, per signal.

    Columns: `signal`, `event_id`, `entry_id`, `predicted_rank`.

    Every baseline is fitted once on all of `mode_a` and predicts each event from its frame without
    the label columns (a baseline only reads events that started earlier).
    """
    rows = []
    for name, factory in baselines.items():
        predictor = factory().fit(mode_a.copy())
        for event_id, frame in mode_a.groupby("event_id", sort=True):
            predicted = predictor.predict(frame.drop(columns=list(LABEL_COLUMNS)))
            rows.append(
                pd.DataFrame(
                    {
                        "signal": name,
                        "event_id": event_id,
                        "entry_id": frame["entry_id"].to_numpy(),
                        PREDICTED_RANK: predicted.to_numpy(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def championship_informative(mode_a: pd.DataFrame) -> pd.Series:
    """Per `event_id`: is the championship rank more than the `driver_id` fallback?

    It is informative if an earlier event of the same or the previous season is in `mode_a` (points
    exist) or the entry list order is published. Without either, the championship baseline ranks
    the cars by `driver_id`, which carries no information (the 2018 opener).
    """
    events = mode_a.groupby("event_id").agg(
        season=("season", "first"),
        start_date=("start_date", "first"),
        listed=("entry_list_order", lambda order: bool(order.notna().any())),
    )
    known = {}
    for event_id, event in events.iterrows():
        earlier = events[
            (events["start_date"] < event["start_date"])
            & events["season"].isin([event["season"], event["season"] - 1])
        ]
        known[event_id] = bool(event["listed"] or len(earlier))
    return pd.Series(known, name="championship_informative", dtype=bool).rename_axis("event_id")


def _round_bucket(round_: int) -> str:
    return next(label for label, low, high in ROUND_BUCKETS if low <= round_ <= high)


def event_signal_scores(
    mode_a: pd.DataFrame,
    predictions: pd.DataFrame,
    events: pd.DataFrame,
    first_season: int,
) -> pd.DataFrame:
    """One row per signal and event from `first_season` on: `SCORE_COLUMNS`.

    `predictions` is `signal_predictions`, `events` the calendar (for the surface; an unknown
    surface is `unknown`). `spearman` and `position_score` are missing where `score_event` has
    none.
    """
    surface = events.set_index("event_id")["surface"]
    rows = []
    for event_id, frame in mode_a[mode_a["season"] >= first_season].groupby("event_id", sort=True):
        labels = frame[list(LABEL_COLUMNS)]
        for signal, part in predictions[predictions["event_id"] == event_id].groupby("signal"):
            ranks = part.set_index("entry_id")[PREDICTED_RANK].reindex(frame["entry_id"])
            predicted = pd.Series(ranks.to_numpy(), index=frame.index, name=PREDICTED_RANK)
            score = score_event(labels, predicted)
            winner_rank = int(predicted[frame["final_rank"] == 1].iloc[0])
            level = surface.get(event_id)
            rows.append(
                {
                    "signal": signal,
                    "season": int(frame["season"].iloc[0]),
                    "round": int(frame["round"].iloc[0]),
                    "event_id": int(event_id),
                    "surface": "unknown" if pd.isna(level) else level,
                    "spearman": np.nan if score["spearman"] is None else score["spearman"],
                    "position_score": (
                        np.nan if score["position_score"] is None else score["position_score"]
                    ),
                    "winner_rank": winner_rank,
                    "winner_first": int(winner_rank == 1),
                    "winner_top3": int(winner_rank <= 3),
                }
            )
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


def _mean_ci(values: pd.Series, **options: int) -> tuple[float, float, float]:
    """Mean and bootstrap interval of the non-missing values; all `nan` if there are none."""
    values = values.dropna()
    if values.empty:
        return float("nan"), float("nan"), float("nan")
    low, high = bootstrap_mean(values.to_numpy(), **options)
    return float(values.mean()), low, high


def signals_summary(
    scores: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """Per signal, dimension (`all`, `season`, `round` bucket, `surface`) and group.

    Columns: `SUMMARY_COLUMNS`.

    `scores` is `event_signal_scores`. Means of `spearman` and `position_score` and the winner
    rates (`winner_first`, `winner_top3`) come with event-bootstrap intervals; `events` counts the
    events and `position_score_events` those with a position score.
    """
    options = {"resamples": resamples, "seed": seed}
    dimensions = {
        "all": scores.assign(group="all"),
        "season": scores.assign(group=scores["season"].astype(str)),
        "round": scores.assign(group=scores["round"].map(_round_bucket)),
        "surface": scores.assign(group=scores["surface"]),
    }
    rows = []
    for signal in scores["signal"].unique():
        for dimension, frame in dimensions.items():
            for group, part in frame[frame["signal"] == signal].groupby("group", sort=True):
                row = {
                    "signal": signal,
                    "dimension": dimension,
                    "group": group,
                    "events": len(part),
                    "position_score_events": int(part["position_score"].notna().sum()),
                }
                for column, name in (
                    ("spearman", "spearman"),
                    ("position_score", "position_score"),
                    ("winner_first", "winner_first"),
                    ("winner_top3", "winner_top3"),
                ):
                    mean, low, high = _mean_ci(part[column], **options)
                    suffix = "mean" if column in ("spearman", "position_score") else "rate"
                    row[f"{name}_{suffix}"] = mean
                    row[f"{name}_ci_low"] = low
                    row[f"{name}_ci_high"] = high
                row["mean_winner_rank"] = part["winner_rank"].mean()
                row["small"] = is_small(len(part), len(part))
                rows.append(row)
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def noise_floor(
    scores: pd.DataFrame, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> pd.DataFrame:
    """The noise of the position score: `NOISE_FLOOR_COLUMNS`, one row per signal and per pair.

    `kind` is `single` (`mean`, `sd`, `se` of one signal's position score; `other` is empty) or
    `pair` (`mean` is the mean of `signal` minus `other` over the events both have a score for, `sd`
    the SD of those differences and `se` their standard error). `ci_low` and `ci_high` are an
    event-bootstrap interval of the mean.
    """
    options = {"resamples": resamples, "seed": seed}
    wide = scores.pivot(index="event_id", columns="signal", values="position_score")
    signals = [signal for signal in scores["signal"].unique() if signal in wide.columns]

    def row(kind: str, signal: str, other: str, values: pd.Series) -> dict[str, object]:
        values = values.dropna()
        count = len(values)
        sd = float(values.std(ddof=1)) if count > 1 else float("nan")
        _, low, high = _mean_ci(values, **options)
        return {
            "kind": kind,
            "signal": signal,
            "other": other,
            "events": count,
            "mean": float(values.mean()) if count else float("nan"),
            "sd": sd,
            "se": sd / np.sqrt(count) if count > 1 else float("nan"),
            "ci_low": low,
            "ci_high": high,
        }

    rows = [row("single", signal, "", wide[signal]) for signal in signals]
    rows += [row("pair", a, b, wide[a] - wide[b]) for a, b in combinations(signals, 2)]
    return pd.DataFrame(rows, columns=list(NOISE_FLOOR_COLUMNS))


def _percentile(values: pd.Series) -> pd.Series:
    return values.rank(method="average") / len(values)


def _matched_cars(
    mode_a: pd.DataFrame, championship: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The evaluated events with an earlier edition and their matched cars.

    Returns `(coverage, matched)`: per evaluated event the cars and matched cars, and per matched
    car the percentiles `y`, `x1` and `x2` (see the module doc).
    """
    editions = mode_a.drop_duplicates("event_id")[["event_id", "season", "start_date", "rally_key"]]
    editions = editions.dropna(subset=["rally_key"]).sort_values(["start_date", "event_id"])
    editions = editions.assign(previous=editions.groupby("rally_key")["event_id"].shift(1))
    rank_by_car = championship.set_index(["event_id", "entry_id"])[PREDICTED_RANK]
    coverage, matched = [], []
    for event_id, previous in zip(editions["event_id"], editions["previous"], strict=True):
        if pd.isna(previous):
            continue
        cars = mode_a[mode_a["event_id"] == event_id]
        earlier = mode_a[mode_a["event_id"] == previous].set_index("driver_key")["final_rank"]
        both = cars[cars["driver_key"].isin(earlier.index)]
        coverage.append({"event_id": event_id, "cars": len(cars), "matched": len(both)})
        if len(both) < MIN_MATCHED:
            continue
        ranks = rank_by_car.reindex(pd.MultiIndex.from_frame(both[["event_id", "entry_id"]]))
        matched.append(
            pd.DataFrame(
                {
                    "event_id": event_id,
                    "y": _percentile(both["final_rank"]).to_numpy(),
                    "x1": _percentile(pd.Series(ranks.to_numpy())).to_numpy(),
                    "x2": _percentile(
                        both["driver_key"].map(earlier).reset_index(drop=True)
                    ).to_numpy(),
                }
            )
        )
    columns = ["event_id", "y", "x1", "x2"]
    matched_frame = (
        pd.concat(matched, ignore_index=True) if matched else pd.DataFrame(columns=columns)
    )
    return pd.DataFrame(coverage, columns=["event_id", "cars", "matched"]), matched_frame


def _history_row(
    measure: str, group: str, value: float, low: float, high: float, events: int, observations: int
) -> dict[str, object]:
    return {
        "measure": measure,
        "group": group,
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "events": events,
        "observations": observations,
    }


def history_value(
    mode_a: pd.DataFrame,
    championship: pd.DataFrame,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """The event history in long format: `HISTORY_COLUMNS`.

    `mode_a` are the mode A frames of the window, `championship` the championship baseline's
    predictions (`event_id`, `entry_id`, `predicted_rank`). Measures: `editions_per_rally` (`group`
    is the number of editions, `value` the number of rallies), `years_between_editions` (`group`
    0, 1, 2 or 3+ seasons, `value` the number of consecutive pairs), `coverage` (mean share of the
    cars with a result at the latest earlier edition), `spearman_previous_vs_final`,
    `spearman_championship_vs_final`, `corr_championship_previous`, and `ols_intercept`,
    `ols_championship`, `ols_previous_edition` of `y ~ 1 + x1 + x2`. See the module doc.
    """
    options = {"resamples": resamples, "seed": seed}
    nan = float("nan")
    editions = mode_a.drop_duplicates("event_id").dropna(subset=["rally_key"])
    editions = editions.sort_values(["start_date", "event_id"])
    rows = []
    per_rally = editions.groupby("rally_key").size()
    for count, rallies in per_rally.value_counts().sort_index().items():
        rows.append(
            _history_row(
                "editions_per_rally",
                str(count),
                int(rallies),
                nan,
                nan,
                int(rallies * count),
                int(rallies),
            )
        )
    seasons = editions.groupby("rally_key")["season"].diff().dropna().astype(int)
    buckets = seasons.map(lambda gap: str(gap) if gap < 3 else "3+")
    for label in GAP_BUCKETS:
        pairs = int((buckets == label).sum())
        if pairs:
            rows.append(
                _history_row("years_between_editions", label, pairs, nan, nan, pairs, pairs)
            )

    coverage, matched = _matched_cars(mode_a, championship)
    if not coverage.empty:
        share = coverage["matched"] / coverage["cars"]
        mean, low, high = _mean_ci(share, **options)
        rows.append(
            _history_row(
                "coverage", "all", mean, low, high, len(coverage), int(coverage["cars"].sum())
            )
        )
    if not matched.empty:
        events, cars = matched["event_id"].nunique(), len(matched)
        for measure, column in (
            ("spearman_previous_vs_final", "x2"),
            ("spearman_championship_vs_final", "x1"),
        ):
            per_event = matched.groupby("event_id").apply(
                lambda g, c=column: g["y"].corr(g[c], method="spearman"), include_groups=False
            )
            mean, low, high = _mean_ci(per_event, **options)
            rows.append(_history_row(measure, "all", mean, low, high, events, cars))
        r, low, high = bootstrap_pooled_correlation(
            matched["x1"], matched["x2"], matched["event_id"], **options
        )
        rows.append(_history_row("corr_championship_previous", "all", r, low, high, events, cars))
        coefficients, low_ci, high_ci = bootstrap_pooled_ols(
            matched[["x1", "x2"]], matched["y"], matched["event_id"], **options
        )
        names = ("ols_intercept", "ols_championship", "ols_previous_edition")
        for name, value, low, high in zip(names, coefficients, low_ci, high_ci, strict=True):
            rows.append(
                _history_row(name, "all", float(value), float(low), float(high), events, cars)
            )
    return pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))
