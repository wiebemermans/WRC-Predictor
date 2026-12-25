import os
import random
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path

import joblib
import pandas as pd
import pytest
from event_builder import event_tables, frame, write_synthetic_tables

from wrc_predictor.data import store
from wrc_predictor.evaluation import backtest
from wrc_predictor.evaluation.backtest import (
    BASELINES_RESULT_FILE,
    BASELINES_SUMMARY_FILE,
    RESULT_COLUMNS,
    SUMMARY_COLUMNS,
    EventFrames,
    load_event_frames,
    period_of,
    run_backtest,
    run_baseline_backtest,
    summarize,
    write_csv,
)
from wrc_predictor.evaluation.frames import LABEL_COLUMNS, cutoff_frame, event_frame
from wrc_predictor.evaluation.replay import STATE_COLUMNS, Replay
from wrc_predictor.models.baselines import MODE_A_BASELINES, PREDICTED_RANK


def event_row(season: int, event_id: int, start: str, round_: int = 1, country: str = "FIN"):
    return {
        "season": season,
        "round": round_,
        "event_id": event_id,
        "start_date": pd.Timestamp(start),
        "country_iso3": country,
    }


def make_event(
    season: int, event_id: int, start: str, round_: int = 1, country: str = "FIN", **kwargs
) -> EventFrames:
    tables = event_tables(season, event_id, **kwargs)
    replay = Replay(tables)
    mode_a = event_frame(event_row(season, event_id, start, round_, country), tables, replay)
    cutoffs = tuple(cutoff_frame(mode_a, replay, k) for k in replay.cutoffs)
    return EventFrames(
        season=season,
        round=round_,
        event_id=event_id,
        name=f"Rally {event_id}",
        start_date=pd.Timestamp(start),
        mode_a=mode_a,
        cutoffs=cutoffs,
    )


@cache
def _events() -> tuple[EventFrames, ...]:
    return (
        make_event(2018, 1, "2018-03-01", 1),
        make_event(2019, 2, "2019-03-01", 1, cancel=2, distances=(8.0, 12.0, 10.0, 10.0)),
        make_event(2019, 3, "2019-06-01", 2, distances=(8.0, 12.0), classify=(2, 1, 3)),
        make_event(2023, 4, "2023-03-01", 1, classify=(3, 2, 1)),
        make_event(2024, 5, "2024-03-01", 1),
    )


def make_events() -> list[EventFrames]:
    """Events over 2018, 2019, 2023 and 2024, in chronological order (built once)."""
    return list(_events())


def shuffled(events: list[EventFrames]) -> list[EventFrames]:
    mixed = list(events)
    random.Random(7).shuffle(mixed)
    assert mixed != events
    return mixed


@dataclass
class Log:
    fits: list[tuple[str, frozenset[int], int]] = field(default_factory=list)
    predictions: list[tuple[str, int, int | None, tuple[str, ...]]] = field(default_factory=list)


class Recorder:
    """A predictor that ranks by driver id and records what it is given."""

    def __init__(self, log: Log, name: str) -> None:
        self.log = log
        self.name = name

    def fit(self, train: pd.DataFrame):
        self.log.fits.append((self.name, frozenset(train["event_id"]), len(train)))
        return self

    def predict(self, event: pd.DataFrame) -> pd.Series:
        stage = int(event["stage_index"].iloc[0]) if "stage_index" in event.columns else None
        self.log.predictions.append(
            (self.name, int(event["event_id"].iloc[0]), stage, tuple(event.columns))
        )
        ranks = event["driver_id"].rank(method="first").astype("int64")
        return pd.Series(ranks.to_numpy(), index=event.index, name=PREDICTED_RANK)


def factories(log: Log, *names: str) -> dict[str, object]:
    return {name: (lambda name=name: Recorder(log, name)) for name in names}


def run_recorded(events, first_season=2019, a=("a1", "a2"), b=("b1", "b2")):
    log = Log()
    results = run_backtest(events, factories(log, *a), factories(log, *b), first_season)
    return results, log


# --- period_of ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("season", "period"),
    [(2018, "validation"), (2023, "validation"), (2024, "holdout"), (2026, "holdout")],
)
def test_period_of(season, period):
    assert period_of(season) == period


# --- run_backtest ------------------------------------------------------------------------------


def test_every_fit_sees_only_events_that_started_strictly_earlier():
    events = make_events()
    _, log = run_recorded(shuffled(events))

    start = {event.event_id: event.start_date for event in events}
    scored = [event for event in events if event.season >= 2019]
    for name in ("a1", "a2", "b1", "b2"):
        fits = [fit for fit in log.fits if fit[0] == name]
        assert len(fits) == len(scored)
        # The fits come in date order, whatever the order of the input.
        assert [fit[1] for fit in fits] == [
            frozenset(e for e in start if start[e] < event.start_date) for event in scored
        ]


def test_events_on_the_same_day_do_not_see_each_other():
    events = [
        make_event(2019, 7, "2019-03-01"),
        make_event(2019, 8, "2019-05-01"),
        make_event(2019, 9, "2019-05-01"),
        make_event(2019, 10, "2019-07-01"),
    ]
    _, log = run_recorded(events, a=("a1",), b=())

    assert [fit[1] for fit in log.fits] == [
        frozenset(),
        frozenset({7}),
        frozenset({7}),
        frozenset({7, 8, 9}),
    ]


def test_events_before_first_season_are_training_data_but_never_scored():
    events = make_events()
    results, log = run_recorded(events, first_season=2023)

    assert set(results["event_id"]) == {4, 5}
    assert set(results["season"]) == {2023, 2024}
    first_fit = next(fit for fit in log.fits if fit[0] == "a1")
    assert first_fit[1] == frozenset({1, 2, 3})  # 2018 and 2019 are history only
    assert {prediction[1] for prediction in log.predictions} == {4, 5}


def test_training_rows_are_the_frames_of_the_earlier_events():
    events = make_events()
    _, log = run_recorded(events, first_season=2024, a=("a1",), b=("b1",))

    last_a = [fit for fit in log.fits if fit[0] == "a1"][-1]
    last_b = [fit for fit in log.fits if fit[0] == "b1"][-1]
    earlier = [event for event in events if event.event_id != 5]
    assert last_a[2] == 3 * len(earlier)  # one mode A row per car and event
    assert last_b[2] == 3 * sum(len(event.cutoffs) for event in earlier)  # one per car and cut-off


def test_first_event_is_fitted_on_an_empty_frame_with_the_frame_columns():
    seen = []

    class First(Recorder):
        def fit(self, train):
            seen.append(train)
            return super().fit(train)

    log = Log()
    events = make_events()
    run_backtest(events, {"a": lambda: First(log, "a")}, {}, first_season=2018)
    assert seen[0].empty
    assert tuple(seen[0].columns) == tuple(events[0].mode_a.columns)
    assert not seen[1].empty


def test_all_predictors_of_a_mode_are_scored_on_the_same_events_and_cutoffs():
    events = make_events()
    results, _ = run_recorded(shuffled(events))

    scored = [event for event in events if event.season >= 2019]
    mode_a = results[results["mode"] == "A"]
    assert set(mode_a["model"]) == {"a1", "a2"}
    expected_a = sorted(event.event_id for event in scored)
    for _, part in mode_a.groupby("model"):
        assert sorted(part["event_id"]) == expected_a

    mode_b = results[results["mode"] == "B"]
    assert set(mode_b["model"]) == {"b1", "b2"}
    expected_b = sorted(
        (e.event_id, int(c["stage_index"].iloc[0])) for e in scored for c in e.cutoffs
    )
    for _, part in mode_b.groupby("model"):
        assert sorted(zip(part["event_id"], part["stage_index"], strict=True)) == expected_b


def test_predictors_get_the_event_without_label_columns():
    events = make_events()
    _, log = run_recorded(events)

    assert log.predictions
    for name, _, stage, columns in log.predictions:
        assert not set(columns) & set(LABEL_COLUMNS), name
        if name.startswith("a"):
            assert stage is None  # a mode A frame has no cut-off columns
            assert "best_shakedown_ms" in columns
        else:
            assert stage is not None
            assert set(STATE_COLUMNS) <= set(columns)


def test_each_event_and_cutoff_is_predicted_once_per_predictor():
    events = make_events()
    _, log = run_recorded(events)
    mode_b = [p for p in log.predictions if p[0] == "b1"]
    keys = [(p[1], p[2]) for p in mode_b]
    assert len(keys) == len(set(keys))
    assert len([p for p in log.predictions if p[0] == "a1"]) == 4


def test_predictors_can_not_change_the_history_of_later_fits():
    class Vandal(Recorder):
        def fit(self, train):
            super().fit(train)
            train["points"] = 999
            train["event_id"] = -1
            return self

    class Observer(Recorder):
        def fit(self, train):
            self.log.fits.append(
                (self.name, frozenset(train["event_id"]), int(train["points"].max()))
            )
            return self

    log = Log()
    events = make_events()
    run_backtest(
        events,
        {"vandal": lambda: Vandal(log, "vandal"), "observer": lambda: Observer(log, "observer")},
        {},
        first_season=2019,
    )
    observed = [fit for fit in log.fits if fit[0] == "observer"]
    assert len(observed) == 4
    assert all(points != 999 for _, _, points in observed)
    assert observed[-1][1] == frozenset({1, 2, 3, 4})


def test_result_columns_and_row_counts():
    events = make_events()
    results, _ = run_recorded(shuffled(events))

    assert tuple(results.columns) == RESULT_COLUMNS
    scored = [event for event in events if event.season >= 2019]
    assert (results["mode"] == "A").sum() == 2 * len(scored)
    assert (results["mode"] == "B").sum() == 2 * sum(len(event.cutoffs) for event in scored)
    assert len(results) == (results["mode"] == "A").sum() + (results["mode"] == "B").sum()
    assert not results.duplicated(["mode", "model", "event_id", "stage_index"]).any()


def test_mode_a_rows_have_no_cutoff_information():
    results, _ = run_recorded(make_events())
    mode_a = results[results["mode"] == "A"]
    assert (mode_a["stage_index"] == 0).all()
    assert (mode_a["stages_completed"] == 0).all()
    assert (mode_a["distance_share"] == 0.0).all()
    assert mode_a["stage_number"].isna().all()
    assert str(results["stage_number"].dtype) == "Int64"


def test_mode_b_rows_describe_the_cutoff():
    events = {event.event_id: event for event in make_events()}
    results, _ = run_recorded(list(events.values()))
    mode_b = results[(results["mode"] == "B") & (results["model"] == "b1")]

    cancelled = mode_b[mode_b["event_id"] == 2]  # stage 2 of 4 was cancelled
    assert cancelled["stage_index"].tolist() == [1, 3, 4]
    assert cancelled["stage_number"].tolist() == [1, 3, 4]
    assert cancelled["stages_completed"].tolist() == [1, 2, 3]
    assert cancelled["distance_share"].tolist() == [round(8 / 40, 6), round(18 / 40, 6), 0.7]
    assert (mode_b["n_cars"] == 3).all()
    short = mode_b[mode_b["event_id"] == 3]
    assert short["distance_share"].tolist() == [0.4, 1.0]


def test_rows_describe_the_event_and_its_period():
    results, _ = run_recorded(make_events())
    modern = (
        results[results["event_id"].isin([4, 5])].drop_duplicates("event_id").set_index("event_id")
    )
    assert modern["period"].to_dict() == {4: "validation", 5: "holdout"}
    assert modern["season"].to_dict() == {4: 2023, 5: 2024}
    assert modern["round"].to_dict() == {4: 1, 5: 1}
    assert modern["event"].to_dict() == {4: "Rally 4", 5: "Rally 5"}


def test_rows_are_sorted_by_mode_model_season_round_and_stage():
    results, _ = run_recorded(shuffled(make_events()))
    keys = list(
        zip(
            results["mode"],
            results["model"],
            results["season"],
            results["round"],
            results["stage_index"],
            strict=True,
        )
    )
    assert keys == sorted(keys)
    assert results.index.tolist() == list(range(len(results)))


def test_result_order_does_not_depend_on_the_input_order():
    events = make_events()
    one, _ = run_recorded(events)
    two, _ = run_recorded(shuffled(events))
    pd.testing.assert_frame_equal(one, two)


def test_floats_are_rounded_to_six_decimals():
    results, _ = run_recorded(make_events())
    shares = results.loc[results["event_id"] == 4, "distance_share"]
    assert 8 / 30 != round(8 / 30, 6)
    assert round(8 / 30, 6) in shares.tolist()
    assert 8 / 30 not in shares.tolist()
    for column in ("distance_share", "mae", "spearman", "position_score"):
        values = results[column].dropna()
        assert (values == values.round(6)).all()


def test_scores_are_computed_against_the_labels():
    """The recorder ranks by driver id; event 4 was won by car 3 (driver 103), then 2, then 1."""
    results, _ = run_recorded(make_events(), a=("a1",), b=())
    event_4 = results[results["event_id"] == 4].iloc[0]
    assert event_4["mae"] == round(4 / 3, 6)
    assert event_4["winner_hit"] == 0
    assert event_4["podium_overlap"] == 3
    assert event_4["spearman"] == -1.0
    assert event_4["n_cars"] == 3
    assert event_4["n_classified"] == 3
    # Event 5 was won by car 1 and driver order is the final order: a perfect prediction.
    event_5 = results[results["event_id"] == 5].iloc[0]
    assert event_5["mae"] == 0.0
    assert event_5["winner_hit"] == 1
    assert event_5["position_score"] == 100.0


def test_one_mode_only():
    events = make_events()
    log = Log()
    only_a = run_backtest(events, factories(log, "a"), {}, 2019)
    only_b = run_backtest(events, {}, factories(log, "b"), 2019)
    assert set(only_a["mode"]) == {"A"}
    assert set(only_b["mode"]) == {"B"}


def test_no_predictors_is_an_error():
    with pytest.raises(ValueError, match="No predictors to backtest"):
        run_backtest(make_events(), {}, {}, 2019)


def test_no_event_in_or_after_the_first_season_is_an_error():
    with pytest.raises(ValueError, match="No event in or after the first evaluated season 2025"):
        run_recorded(make_events(), first_season=2025)
    with pytest.raises(ValueError, match="No event in or after"):
        run_recorded([], first_season=2019)


def test_first_season_is_inclusive():
    results, _ = run_recorded(make_events(), first_season=2024)
    assert set(results["event_id"]) == {5}


def test_real_baselines_run_on_the_synthetic_events():
    results = run_backtest(
        make_events(),
        MODE_A_BASELINES,
        {"current_order": backtest.MODE_B_BASELINES["current_order"]},
        2019,
    )
    assert set(results.loc[results["mode"] == "A", "model"]) == set(MODE_A_BASELINES)
    last_b = results[(results["mode"] == "B") & (results["event_id"] == 4)].iloc[-1]
    # After the last stage the order is car 1, 2, 3 but the event was won by car 3.
    assert last_b["mae"] == round(4 / 3, 6)


# --- workers -----------------------------------------------------------------------------------


class Failing:
    """A predictor that cannot predict; at module level, so a worker process can unpickle it."""

    def fit(self, history: pd.DataFrame) -> "Failing":
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        raise ValueError("this predictor is broken")


class OutsideProcess:
    """Ranks by row order, but refuses to be fitted in the process with id `pid`."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def fit(self, history: pd.DataFrame) -> "OutsideProcess":
        if os.getpid() == self.pid:
            raise AssertionError("fitted in the calling process")
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        return pd.Series(range(1, len(frame) + 1), index=frame.index, name=PREDICTED_RANK)


def test_two_workers_give_exactly_the_result_of_one():
    args = (make_events(), MODE_A_BASELINES, backtest.MODE_B_BASELINES, 2019)
    one = run_backtest(*args)
    assert set(one["mode"]) == {"A", "B"}
    pd.testing.assert_frame_equal(run_backtest(*args, workers=2), one, check_exact=True)


def test_several_workers_fit_outside_the_current_process():
    outside = partial(OutsideProcess, os.getpid())
    results = run_backtest(make_events(), {"a": outside}, {"b": outside}, 2019, workers=2)
    assert set(results["model"]) == {"a", "b"}


def test_an_error_in_a_worker_reaches_the_caller():
    factories = {"failing": Failing, "other": Failing}
    with pytest.raises(ValueError, match="^this predictor is broken$"):
        run_backtest(make_events(), factories, {}, 2019, workers=2)


def test_one_worker_runs_in_the_current_process(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("joblib must not be used with one worker")

    monkeypatch.setattr(joblib, "Parallel", fail)
    log = Log()  # a worker process would fill a copy of the log
    run_backtest(make_events(), factories(log, "a1", "a2"), {}, 2019, workers=1)
    assert log.fits


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_workers_must_be_a_whole_number_of_at_least_one(workers):
    message = f"workers must be an integer of at least 1, got {workers!r}"
    with pytest.raises(ValueError, match=message):
        run_backtest(make_events(), MODE_A_BASELINES, {}, 2019, workers=workers)


# --- summarize ---------------------------------------------------------------------------------

NAN = float("nan")


def result_rows(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults = {
        "mode": "A",
        "model": "m",
        "period": "validation",
        "season": 2023,
        "round": 1,
        "event_id": 1,
        "event": "E",
        "stage_index": 0,
        "stage_number": pd.NA,
        "stages_completed": 0,
        "distance_share": 0.0,
        "n_cars": 3,
        "n_classified": 3,
        "mae": 1.0,
        "spearman": 0.5,
        "winner_hit": 1,
        "podium_overlap": 3,
        "position_score": 50.0,
    }
    df = pd.DataFrame([{**defaults, **row} for row in rows], columns=list(RESULT_COLUMNS))
    return df.astype({"position_score": "float64", "mae": "float64", "distance_share": "float64"})


def summary_row(summary: pd.DataFrame, mode, model, period, group) -> pd.Series:
    selected = summary[
        (summary["mode"] == mode)
        & (summary["model"] == model)
        & (summary["period"] == period)
        & (summary["group"] == group)
    ]
    assert len(selected) == 1, (mode, model, period, group)
    return selected.iloc[0]


def test_summarize_mode_a_has_only_the_all_group():
    results = result_rows(
        [
            {
                "event_id": 1,
                "mae": 1.0,
                "winner_hit": 1,
                "podium_overlap": 3,
                "position_score": 80.0,
            },
            {
                "event_id": 2,
                "mae": 2.0,
                "winner_hit": 0,
                "podium_overlap": 2,
                "position_score": NAN,
            },
            {
                "event_id": 3,
                "period": "holdout",
                "season": 2024,
                "mae": 3.0,
                "winner_hit": 1,
                "podium_overlap": 1,
                "position_score": 40.0,
            },
        ]
    )
    summary = summarize(results)

    assert tuple(summary.columns) == SUMMARY_COLUMNS
    assert set(summary["group"]) == {"all"}
    assert summary[["period"]].values.ravel().tolist() == ["validation", "holdout", "all"]
    validation = summary_row(summary, "A", "m", "validation", "all")
    assert validation["events"] == 2
    assert validation["predictions"] == 2
    assert validation["mae"] == 1.5
    assert validation["winner_hit"] == 0.5
    assert validation["podium_overlap"] == 2.5
    assert validation["position_score"] == 80.0  # the missing score is skipped, not counted as 0
    holdout = summary_row(summary, "A", "m", "holdout", "all")
    assert (holdout["events"], holdout["predictions"], holdout["mae"]) == (1, 1, 3.0)
    everything = summary_row(summary, "A", "m", "all", "all")
    assert (everything["events"], everything["predictions"]) == (3, 3)
    assert everything["mae"] == 2.0
    assert everything["position_score"] == 60.0
    assert everything["winner_hit"] == pytest.approx(round(2 / 3, 6))


def mode_b_rows(model: str, event_id: int, period: str, cutoffs, mae_scale: float):
    return [
        {
            "mode": "B",
            "model": model,
            "period": period,
            "season": 2023 if period == "validation" else 2024,
            "event_id": event_id,
            "stage_index": index,
            "stages_completed": index,
            "distance_share": share,
            "mae": mae_scale * index,
        }
        for index, share in cutoffs
    ]


def test_summarize_mode_b_groups_by_distance_and_final_stage():
    cutoffs_10 = [(1, 0.25), (2, 0.5), (3, 0.75), (4, 0.8), (5, 0.9)]  # last share < 1
    cutoffs_11 = [(1, 0.1), (2, 1.0)]
    cutoffs_short = [(1, 0.25), (2, 0.5), (3, 0.75)]
    results = result_rows(
        [
            *mode_b_rows("b", 10, "validation", cutoffs_10, 1.0),
            *mode_b_rows("b", 11, "holdout", cutoffs_11, 10.0),
            *mode_b_rows("b2", 10, "validation", cutoffs_short, 1.0),
        ]
    )
    summary = summarize(results)

    def stats(model, period, group):
        row = summary_row(summary, "B", model, period, group)
        return int(row["events"]), int(row["predictions"]), float(row["mae"])

    # The boundaries 0.25, 0.5 and 0.75 belong to the lower group.
    assert stats("b", "validation", "0-25%") == (1, 1, 1.0)
    assert stats("b", "validation", "25-50%") == (1, 1, 2.0)
    assert stats("b", "validation", "50-75%") == (1, 1, 3.0)
    assert stats("b", "validation", "75-100%") == (1, 1, 4.0)
    # The last cut-off of an event is the final stage, also when its share is below 1.
    assert stats("b", "validation", "final stage") == (1, 1, 5.0)
    assert stats("b", "validation", "all") == (1, 5, 3.0)
    assert stats("b", "holdout", "0-25%") == (1, 1, 10.0)
    assert stats("b", "holdout", "final stage") == (1, 1, 20.0)  # share 1.0 is not 75-100%
    assert stats("b", "holdout", "all") == (1, 2, 15.0)
    assert stats("b", "all", "all") == (2, 7, round(45 / 7, 6))
    assert stats("b", "all", "0-25%") == (2, 2, 5.5)
    assert stats("b", "all", "final stage") == (2, 2, 12.5)
    # Groups without predictions are not listed.
    for group in ("25-50%", "50-75%", "75-100%"):
        assert summary[
            (summary["model"] == "b")
            & (summary["period"] == "holdout")
            & (summary["group"] == group)
        ].empty
    # The final cut-off is found per model: b2 stopped at stage 3 of its event.
    assert stats("b2", "validation", "final stage") == (1, 1, 3.0)
    assert summary[(summary["model"] == "b2") & (summary["group"] == "50-75%")].empty
    assert stats("b2", "all", "all") == (1, 3, 2.0)


def test_summarize_final_group_is_per_event():
    results = result_rows(
        [
            *mode_b_rows("b", 10, "validation", [(1, 0.5), (2, 1.0)], 1.0),
            *mode_b_rows("b", 11, "validation", [(1, 0.5), (2, 0.6), (3, 0.7)], 1.0),
        ]
    )
    summary = summarize(results)
    final = summary_row(summary, "B", "b", "validation", "final stage")
    assert (final["events"], final["predictions"]) == (2, 2)
    assert final["mae"] == 2.5  # stage 2 of event 10 and stage 3 of event 11


def test_summarize_mixed_modes_and_models_are_sorted_with_mode_a_first():
    results = result_rows(
        [
            {"model": "z"},
            {"model": "a"},
            *mode_b_rows("c", 10, "validation", [(1, 1.0)], 1.0),
        ]
    )
    summary = summarize(results)
    assert summary["mode"].tolist()[0] == "A"
    pairs = list(dict.fromkeys(zip(summary["mode"], summary["model"], strict=True)))
    assert pairs == [("A", "a"), ("A", "z"), ("B", "c")]
    assert set(summary.loc[summary["mode"] == "A", "group"]) == {"all"}


def test_summarize_position_score_all_missing_is_missing():
    results = result_rows([{"position_score": NAN}])
    summary = summarize(results)
    assert summary["position_score"].isna().all()
    assert (summary["mae"] == 1.0).all()


def test_summarize_empty_results():
    summary = summarize(result_rows([]))
    assert summary.empty
    assert tuple(summary.columns) == SUMMARY_COLUMNS


def test_summarize_rounds_to_six_decimals():
    results = result_rows(
        [{"event_id": 1, "mae": 1.0}, {"event_id": 2, "mae": 1.0}, {"event_id": 3, "mae": 2.0}]
    )
    assert summary_row(summarize(results), "A", "m", "all", "all")["mae"] == round(4 / 3, 6)


# --- write_csv ---------------------------------------------------------------------------------


def test_write_csv_is_byte_identical_with_unix_line_endings(tmp_path):
    df = result_rows([{"mae": 1 / 3, "position_score": NAN}, {"event_id": 2}])
    path = tmp_path / "deeper" / "folder" / "results.csv"
    write_csv(df, path)
    first = path.read_bytes()
    write_csv(df, path)

    assert path.read_bytes() == first
    assert b"\r" not in first
    assert first.endswith(b"\n")
    assert first.splitlines()[0].decode().split(",") == list(RESULT_COLUMNS)
    assert len(first.splitlines()) == 3
    assert not list(path.parent.glob("*.tmp"))


def test_write_csv_has_no_index_column(tmp_path):
    path = tmp_path / "x.csv"
    write_csv(pd.DataFrame({"a": [1, 2]}), path)
    assert path.read_bytes() == b"a\n1\n2\n"


# --- load_event_frames and run_baseline_backtest -----------------------------------------------


@pytest.fixture
def tables_dir(tmp_path) -> Path:
    path = tmp_path / "tables"
    write_synthetic_tables(path)
    return path


def test_load_event_frames_skips_events_without_data_and_sorts_by_date(tables_dir):
    events = load_event_frames(tables_dir)

    assert [event.event_id for event in events] == [1, 2, 3, 4]
    assert [event.season for event in events] == [2022, 2022, 2023, 2023]
    assert [event.name for event in events] == ["Rally 1", "Rally 2", "Rally 3", "Rally 4"]
    assert [event.start_date for event in events] == [
        pd.Timestamp(date) for date in ("2022-03-01", "2022-06-01", "2023-03-01", "2023-06-01")
    ]
    for event in events:
        assert len(event.cutoffs) == 3
        assert event.mode_a["event_id"].unique().tolist() == [event.event_id]
    assert events[0].mode_a["rally_key"].unique().tolist() == ["FIN"]
    assert events[1].mode_a["rally_key"].unique().tolist() == ["SWE"]


def test_load_event_frames_event_without_shakedown_rows_has_missing_times(tables_dir):
    events = {event.event_id: event for event in load_event_frames(tables_dir)}
    assert events[3].mode_a["best_shakedown_ms"].notna().all()
    assert events[4].mode_a["best_shakedown_ms"].isna().all()


def test_load_event_frames_without_any_shakedown(tmp_path):
    write_synthetic_tables(tmp_path / "tables", shakedown=False)
    events = load_event_frames(tmp_path / "tables")
    assert len(events) == 4
    assert all(event.mode_a["best_shakedown_ms"].isna().all() for event in events)


def test_load_event_frames_without_cutoffs_builds_only_the_mode_a_frames(tables_dir):
    full = load_event_frames(tables_dir)
    light = load_event_frames(tables_dir, cutoffs=False)

    assert [event.event_id for event in light] == [event.event_id for event in full]
    assert all(event.cutoffs == () for event in light)
    for lean, complete in zip(light, full, strict=True):
        pd.testing.assert_frame_equal(lean.mode_a, complete.mode_a)
        assert (lean.season, lean.round, lean.name, lean.start_date) == (
            complete.season,
            complete.round,
            complete.name,
            complete.start_date,
        )


def test_load_event_frames_returns_an_empty_list_when_no_event_has_data(tmp_path):
    # The calendar of a new season exists before any of its events is stored: the event tables are
    # not even looked at (they do not exist here).
    folder = tmp_path / "tables"
    rows = [
        {
            "season": 2027,
            "event_id": event_id,
            "round": event_id,
            "name": f"Rally {event_id}",
            "country_iso3": "FIN",
            "start_date": f"2027-0{event_id}-01",
            "has_data": False,
        }
        for event_id in (1, 2)
    ]
    store.write_calendar(folder, 2027, frame("events", rows))

    assert load_event_frames(folder) == []
    assert load_event_frames(folder, cutoffs=False) == []


def test_load_event_frames_returns_an_empty_list_when_has_data_is_missing(tmp_path):
    folder = tmp_path / "tables"
    row = {"season": 2027, "event_id": 1, "round": 1, "name": "Rally 1", "start_date": "2027-01-01"}
    store.write_calendar(folder, 2027, frame("events", [row]))

    assert load_event_frames(folder) == []


def add_broken_event(folder: Path, broken: dict[str, pd.DataFrame]) -> None:
    """Store `broken` as 2023 event 7 ("Rally Broken") next to the synthetic events."""
    store.write_event_tables(folder, 2023, 7, broken)
    calendar = store.read_calendar(folder, 2023)
    extra = frame(
        "events",
        [
            {
                "season": 2023,
                "event_id": 7,
                "round": 4,
                "name": "Rally Broken",
                "country_iso3": "KEN",
                "start_date": "2023-10-01",
                "has_data": True,
            }
        ],
    )
    store.write_calendar(folder, 2023, pd.concat([calendar, extra], ignore_index=True))


def test_load_event_frames_names_the_event_when_it_cannot_be_replayed(tmp_path):
    folder = tmp_path / "tables"
    write_synthetic_tables(folder)
    broken = event_tables(2023, 7)
    broken["stage_times"] = broken["stage_times"].assign(elapsed_ms=pd.NA, status="DNS")
    add_broken_event(folder, broken)

    with pytest.raises(
        ValueError, match=r"2023 Rally Broken \(event 7\): .*no stage with RC1 times"
    ):
        load_event_frames(folder)


@pytest.mark.parametrize("table", ["results", "stage_times", "stage_results", "entries"])
def test_load_event_frames_fails_for_an_event_without_a_required_table(tmp_path, table):
    # Only the shakedown may be missing; anything else would be scored wrongly.
    folder = tmp_path / "tables"
    write_synthetic_tables(folder)
    broken = event_tables(2023, 7)
    broken[table] = broken[table].iloc[0:0]
    add_broken_event(folder, broken)

    with pytest.raises(ValueError, match=rf"2023 Rally Broken \(event 7\) has no \['{table}'\]"):
        load_event_frames(folder)


def test_load_event_frames_without_stored_tables_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="wrc fetch"):
        load_event_frames(tmp_path / "empty")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=True)


def test_baseline_backtest_end_to_end(tables_dir, tmp_path):
    output = tmp_path / "out"
    results, summary = run_baseline_backtest(tables_dir, output, first_season=2023)

    result_path = output / "backtests" / BASELINES_RESULT_FILE
    summary_path = output / "backtests" / BASELINES_SUMMARY_FILE
    assert BASELINES_RESULT_FILE == "backtest_baselines.csv"
    assert BASELINES_SUMMARY_FILE == "backtest_baselines_summary.csv"
    assert result_path.exists()
    assert summary_path.exists()
    assert not list(output.rglob("*.tmp"))

    stored = read_csv(result_path)
    assert tuple(stored.columns) == RESULT_COLUMNS
    assert len(stored) == len(results)
    assert set(stored["season"]) == {2023}  # 2022 is training history only
    assert set(stored["event_id"]) == {3, 4}
    assert set(stored["period"]) == {"validation"}
    mode_a = stored[stored["mode"] == "A"]
    assert set(mode_a["model"]) == set(MODE_A_BASELINES)
    assert len(mode_a) == len(MODE_A_BASELINES) * 2
    mode_b = stored[stored["mode"] == "B"]
    assert set(mode_b["model"]) == {"current_order"}
    assert len(mode_b) == 2 * 3

    stored_summary = read_csv(summary_path)
    assert tuple(stored_summary.columns) == SUMMARY_COLUMNS
    assert len(stored_summary) == len(summary)
    assert set(stored_summary["period"]) == {"validation", "all"}  # no holdout events


def test_baseline_backtest_scores(tables_dir, tmp_path):
    results, _ = run_baseline_backtest(tables_dir, tmp_path / "out", first_season=2023)

    def mae(mode, model, event_id, stage_index=0):
        selected = results[
            (results["mode"] == mode)
            & (results["model"] == model)
            & (results["event_id"] == event_id)
            & (results["stage_index"] == stage_index)
        ]
        return selected["mae"].iloc[0]

    # Event 3 is won by car 1, 2, 3; the entry list is 1, 2, 3 as well: a perfect prediction.
    assert mae("A", "entry_list", 3) == 0.0
    # Event 4 ended 3, 2, 1: the entry list order is reversed.
    assert mae("A", "entry_list", 4) == round(4 / 3, 6)
    # The previous Finnish edition (2022, event 1) ended 3, 2, 1, so 2023 round 1 is predicted
    # wrongly; the last cut-off of mode B is the order after the final stage: 1, 2, 3.
    assert mae("A", "previous_edition", 3) == round(4 / 3, 6)
    assert mae("B", "current_order", 3, 3) == 0.0
    assert mae("B", "current_order", 4, 3) == round(4 / 3, 6)


def test_baseline_backtest_rerun_gives_identical_files(tables_dir, tmp_path):
    output = tmp_path / "out"
    run_baseline_backtest(tables_dir, output, first_season=2023)
    paths = [
        output / "backtests" / BASELINES_RESULT_FILE,
        output / "backtests" / BASELINES_SUMMARY_FILE,
    ]
    first = [path.read_bytes() for path in paths]
    run_baseline_backtest(tables_dir, output, first_season=2023)
    assert [path.read_bytes() for path in paths] == first
    assert all(b"\r" not in content for content in first)


def test_baseline_backtest_scores_the_first_season_when_it_is_the_first_stored(
    tables_dir, tmp_path
):
    results, summary = run_baseline_backtest(tables_dir, tmp_path / "out", first_season=2022)
    assert set(results["event_id"]) == {1, 2, 3, 4}
    # The very first event is predicted without any history.
    assert not results[results["event_id"] == 1].empty
    assert {"validation", "all"} == set(summary["period"])


def test_baseline_backtest_without_a_scored_season_writes_nothing(tables_dir, tmp_path):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="No event in or after the first evaluated season 2030"):
        run_baseline_backtest(tables_dir, output, first_season=2030)
    assert not output.exists()


def test_baseline_backtest_without_tables_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="wrc fetch"):
        run_baseline_backtest(tmp_path / "none", tmp_path / "out", first_season=2023)
    assert not (tmp_path / "out").exists()


def test_event_without_cutoffs_has_no_mode_b_rows_and_adds_no_history():
    events = make_events()
    bare = replace(events[-1], event_id=6, start_date=pd.Timestamp("2024-06-01"), cutoffs=())
    results, log = run_recorded([*events, bare], first_season=2024, a=(), b=("b1",))

    assert set(results["event_id"]) == {5}  # the bare event is "scored" in mode B with no rows
    last_fit = [fit for fit in log.fits if fit[0] == "b1"][-1]
    assert last_fit[1] == frozenset({1, 2, 3, 4, 5})
