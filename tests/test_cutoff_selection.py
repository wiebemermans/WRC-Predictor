"""The mode B experiment log, the tuning and the live rule, on synthetic stored events."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, frame

from wrc_predictor.data import store
from wrc_predictor.evaluation import cutoff_selection as selection
from wrc_predictor.evaluation.backtest import RESULT_COLUMNS, load_event_frames, run_backtest
from wrc_predictor.evaluation.cutoff_selection import (
    ALL_PARTS,
    FEATURE_LOG_COLUMNS,
    FEATURES_LOG_FILE,
    LIVE_QUARTERS,
    QUARTER_COLUMNS,
    QUARTERS,
    QUARTERS_FILE,
    TUNING_COLUMNS,
    TUNING_FILE,
    cutoff_event_frames,
    cutoff_tuning_candidates,
    event_scores,
    kept_groups,
    live_quarters,
    run_cutoff_experiments,
    run_cutoff_feature_backtest,
    run_cutoff_tuning,
)
from wrc_predictor.evaluation.frames import CUTOFF_FRAME_COLUMNS, LABEL_COLUMNS
from wrc_predictor.evaluation.model_selection import select_final_model, select_tuned_models
from wrc_predictor.features.build import with_features
from wrc_predictor.features.cutoff import CUTOFF_FEATURE_GROUPS, cutoff_feature_columns
from wrc_predictor.features.inputs import load_feature_inputs
from wrc_predictor.models.baselines import MODE_B_BASELINES
from wrc_predictor.models.specs import CUTOFF_FEATURE_SETS, CutoffModelSpec, ModelSpec

SEASONS = range(2018, 2025)  # 2024 is the holdout
FIRST_SEASON = 2019
CARS = (1, 2, 3, 4, 5, 6)
STAGES = 5  # cut-offs at 20, 40, 60 and 80% of the distance, and the final stage
MODE_A = ModelSpec("ridge", "kept", params={"alpha": 10.0}, half_life=2.0)
SMALL = [
    CutoffModelSpec("ridge", "core", params={"alpha": 1.0}),
    CutoffModelSpec("ridge", "all", params={"alpha": 1.0}, half_life=2.0),
    CutoffModelSpec("xgb_regressor", "all", params={"max_depth": 1, "n_estimators": 5}),
]


def _event(season: int, event_id: int, rng: np.random.Generator) -> EventBuilder:
    """Six cars with a fixed pace difference and much noise per stage; one retires sometimes."""
    builder = EventBuilder(season=season, event_id=event_id)
    totals = dict.fromkeys(CARS, 0)
    out = 6 if event_id % 4 == 0 else None
    for car in CARS:
        builder.entry(car, entry_list_order=car, manufacturer="Toyota" if car < 4 else "Ford")
        builder.shakedown(car, 90_000 + 400 * car + int(rng.integers(0, 900)))
    for number in range(1, STAGES + 1):
        builder.stage(number)
        for car in CARS:
            if car == out and number >= 3:
                builder.time(car, number, None)
                continue
            elapsed = 300_000 + 1_000 * car + int(rng.normal(0, 4_000))
            totals[car] += elapsed
            builder.time(car, number, elapsed)
    builder.start_list(1, *CARS)
    return builder.classify(*sorted((c for c in CARS if c != out), key=lambda c: totals[c]))


def write_tables(tables_dir: Path, seasons: range = SEASONS) -> None:
    rng = np.random.default_rng(11)
    event_id = 0
    for season in seasons:
        rows = []
        for round_, month in enumerate((3, 6, 9), start=1):
            event_id += 1
            tables = _event(season, event_id, rng).tables()
            store.write_event_tables(tables_dir, season, event_id, tables)
            rows.append(
                {
                    "season": season,
                    "event_id": event_id,
                    "round": round_,
                    "name": f"Rally {event_id}",
                    "country_iso3": "FIN",
                    "start_date": f"{season}-{month:02d}-01",
                    "surface_raw": "Gravel",
                    "surface": "gravel",
                    "has_data": True,
                }
            )
        store.write_calendar(tables_dir, season, frame("events", rows))


@pytest.fixture(scope="module")
def tables_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tables")
    write_tables(path)
    return path


@pytest.fixture(scope="module")
def events(tables_dir):
    return cutoff_event_frames(tables_dir, MODE_A)


@pytest.fixture(scope="module")
def experiments(events) -> tuple[pd.DataFrame, pd.DataFrame]:
    return run_cutoff_experiments(events, FIRST_SEASON)


@pytest.fixture(scope="module")
def tuned(tables_dir, tmp_path_factory) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    output = tmp_path_factory.mktemp("output")
    table, quarters = run_cutoff_tuning(tables_dir, output, FIRST_SEASON, MODE_A, SMALL)
    return table, quarters, output / "backtests"


# ------------------------------------------------------------------ frames


def test_the_frames_are_those_of_the_backtest_plus_the_features(tables_dir, events):
    plain = [event for event in load_event_frames(tables_dir) if event.season <= 2023]

    assert [event.event_id for event in events] == [event.event_id for event in plain]
    for event, expected in zip(events, plain, strict=True):
        pd.testing.assert_frame_equal(event.mode_a, expected.mode_a)
        assert (event.season, event.round, event.name, event.start_date) == (
            expected.season,
            expected.round,
            expected.name,
            expected.start_date,
        )
        for cut, cut_expected in zip(event.cutoffs, expected.cutoffs, strict=True):
            pd.testing.assert_frame_equal(cut[list(CUTOFF_FRAME_COLUMNS)], cut_expected)
            assert set(cutoff_feature_columns()) <= set(cut.columns)


def test_the_holdout_is_left_out_and_changes_nothing(tables_dir, events, tmp_path):
    assert {event.season for event in events} == set(range(2018, 2024))
    write_tables(tmp_path, range(2018, 2024))
    for event, expected in zip(events, cutoff_event_frames(tmp_path, MODE_A), strict=True):
        for cut, cut_expected in zip(event.cutoffs, expected.cutoffs, strict=True):
            pd.testing.assert_frame_equal(cut, cut_expected)


def test_the_mode_a_order_is_the_walk_forward_prediction_of_the_model(tables_dir, events):
    table = with_features(load_feature_inputs(tables_dir).cars)
    for event in (events[0], events[-1]):  # the first has no history: the championship order
        earlier = table[table["start_date"] < event.start_date]
        own = table[table["event_id"] == event.event_id].drop(columns=list(LABEL_COLUMNS))
        rank = MODE_A.predictor().fit(earlier).predict(own)
        running = event.cutoffs[0]["running"].to_numpy()
        expected = np.where(running, (rank - 1) / (len(rank) - 1), np.nan)
        np.testing.assert_allclose(event.cutoffs[0]["mode_a_pct"], expected)


def test_no_label_of_an_event_or_a_later_one_reaches_its_features(tables_dir, events, tmp_path):
    """Reverse the results from one event on: its features and all earlier ones stay the same."""
    write_tables(tmp_path)
    target = events[-2]
    for event in events[-2:]:
        path = store.event_table_path(tmp_path, "results", event.season, event.event_id)
        results = pd.read_parquet(path)
        results.assign(position=results["position"].to_numpy()[::-1]).to_parquet(path, index=False)

    changed = cutoff_event_frames(tmp_path, MODE_A)
    columns = cutoff_feature_columns()
    for event, expected in zip(changed[:-1], events[:-1], strict=True):
        for cut, cut_expected in zip(event.cutoffs, expected.cutoffs, strict=True):
            pd.testing.assert_frame_equal(cut[columns], cut_expected[columns], check_exact=True)
    assert not changed[-2].mode_a.equals(target.mode_a)  # the labels did change


def test_no_stored_event_gives_no_frames(tmp_path):
    write_tables(tmp_path, range(2024, 2025))
    assert cutoff_event_frames(tmp_path, MODE_A) == []


# ------------------------------------------------------------------ scores per rally


def rows_of(scores: dict[str, dict[int, list[float]]]) -> pd.DataFrame:
    """Mode B result rows: per model and event the position score at 20, 40, 60, 80 and 100%."""
    rows = []
    for model, by_event in scores.items():
        for event_id, values in by_event.items():
            for index, value in enumerate(values, start=1):
                row = dict.fromkeys(RESULT_COLUMNS, 0)
                row |= {"mode": "B", "model": model, "event_id": event_id, "stage_index": index}
                row |= {"distance_share": 0.2 * index, "position_score": value}
                rows.append(row)
    return pd.DataFrame(rows)


def test_event_scores_average_the_cutoffs_of_a_rally_first():
    results = rows_of({"m": {1: [10, 20, 60, 90, 100]}})
    # 75-100% and the final stage never count by default.
    assert event_scores(results)["position_score"].tolist() == [30]
    assert event_scores(results, ("75-100%",))["position_score"].tolist() == [90]
    extra = results.query("stage_index == 1").assign(stage_index=0)
    long = pd.concat([results, extra], ignore_index=True)  # two cut-offs in the first quarter
    assert event_scores(long)["position_score"].tolist() == [25]


def test_the_live_rule_needs_a_gain_of_more_than_one_standard_error():
    reference = {1: [10, 10, 10, 10, 10], 2: [10, 10, 10, 10, 10]}
    # Gains per quarter: 1 and 3 (mean 2, SE 1), 0 and 4 (mean 2, SE 2), -1 and -1, 9 and 9.
    model = {1: [11, 10, 9, 19, 10], 2: [13, 14, 9, 19, 10]}
    quarters = live_quarters(rows_of({"current_order": reference, "m": model}), "m")

    assert tuple(quarters.columns) == QUARTER_COLUMNS
    assert quarters["part"].tolist() == list(QUARTERS)
    assert quarters["delta_score_vs_current_order"].tolist() == [2, 2, -1, 9]
    assert quarters["delta_score_vs_current_order_se"].tolist() == [1, 2, 0, 0]
    # Equal to one SE is not more, and the last quarter never goes live, however large the gain.
    assert quarters["live"].tolist() == [True, False, False, False]
    assert quarters["better"].tolist() == [2, 1, 0, 2]


def test_one_rally_has_no_standard_error_so_nothing_goes_live():
    results = rows_of({"current_order": {1: [10] * 5}, "m": {1: [50] * 5}})
    assert not live_quarters(results, "m")["live"].any()


def test_kept_groups_are_the_strictly_positive_gains_over_the_base():
    scores = {
        "base": {1: [10] * 5, 2: [20] * 5},
        "base+mode_a": {1: [12] * 5, 2: [20] * 5},
        "base+gaps": {1: [10] * 5, 2: [20] * 5},
        "base+pace": {1: [9] * 5, 2: [20] * 5},
        # Better in the last quarter only, which does not count.
        "base+setbacks": {1: [10, 10, 10, 90, 90], 2: [20] * 5},
    }
    assert kept_groups(rows_of(scores)) == ("position", "mode_a")


# ------------------------------------------------------------------ the experiment log


def test_the_log_has_every_experiment_in_every_part(experiments):
    log, results = experiments
    names = ["current_order", "base", "base+mode_a", "base+gaps", "base+pace", "base+setbacks"]
    names += ["kept", "kept_h2", "kept_h4", "all"]

    assert tuple(log.columns) == FEATURE_LOG_COLUMNS
    assert log["part"].unique().tolist() == [ALL_PARTS, *LIVE_QUARTERS]
    for _, part in log.groupby("part"):
        assert part["experiment"].tolist() == names
        assert (part["events"] == 15).all()
    assert set(results["model"]) == set(names)
    assert set(results["season"]) == set(range(2019, 2024))


def test_the_log_describes_the_experiments_and_their_gains(experiments):
    log, results = experiments
    overall = log[log["part"] == ALL_PARTS].set_index("experiment")
    kept = kept_groups(results)

    assert overall.loc["all", "groups"] == "+".join(CUTOFF_FEATURE_GROUPS)
    assert overall.loc["all", "features"] == len(cutoff_feature_columns())
    assert overall.loc["kept", "groups"] == overall.loc["kept_h4", "groups"] == "+".join(kept)
    for group in ("mode_a", "gaps", "pace", "setbacks"):
        gain = overall.loc[f"base+{group}", "delta_score_vs_base"]
        decision = "kept" if gain > 0 else "dropped"
        assert overall.loc[f"base+{group}", "decision"] == decision
        assert (group in kept) == (gain > 0)
    assert overall.loc["current_order", ["features", "decision"]].tolist() == [0, "reference"]
    assert pd.isna(overall.loc["current_order", "delta_score_vs_current_order"])
    assert pd.isna(overall.loc["base", "delta_score_vs_base"])

    scores = event_scores(results).pivot(index="event_id", columns="model", values="position_score")
    gain = scores["all"] - scores["current_order"]
    row = overall.loc["all"]
    assert row["position_score"] == pytest.approx(scores["all"].mean(), abs=1e-6)
    assert row["delta_score_vs_current_order"] == pytest.approx(gain.mean(), abs=1e-6)
    assert row["delta_score_vs_current_order_se"] == pytest.approx(gain.sem(), abs=1e-6)
    assert row["better"] == (gain > 0).sum()


def test_the_current_order_is_scored_as_in_the_baseline_backtest(tables_dir, experiments):
    plain = [event for event in load_event_frames(tables_dir) if event.season <= 2023]
    expected = run_backtest(plain, {}, MODE_B_BASELINES, FIRST_SEASON)
    results = experiments[1].query("model == 'current_order'").reset_index(drop=True)
    pd.testing.assert_frame_equal(results, expected)


def test_the_log_is_written_and_several_workers_give_the_same_log(
    tables_dir, experiments, tmp_path
):
    log = run_cutoff_feature_backtest(tables_dir, tmp_path, FIRST_SEASON, MODE_A, workers=2)
    pd.testing.assert_frame_equal(log, experiments[0])  # the fixture ran in this process
    written = pd.read_csv(tmp_path / "backtests" / FEATURES_LOG_FILE, keep_default_na=False)
    assert written.shape == log.shape
    assert written["experiment"].tolist() == log["experiment"].tolist()


# ------------------------------------------------------------------ the tuning


def test_the_candidates_are_unique_and_cover_both_families():
    specs = cutoff_tuning_candidates()
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names)) == (4 + 9) * len(CUTOFF_FEATURE_SETS) * 2
    assert {spec.family for spec in specs} == {"ridge", "xgb_regressor"}
    assert {spec.half_life for spec in specs} == {None, 2.0}


def test_the_tuning_table_marks_the_choice_of_the_rules(tuned):
    table, _, folder = tuned
    assert tuple(table.columns) == TUNING_COLUMNS
    assert table["model"].tolist() == ["current_order", *(spec.name for spec in SMALL)]
    assert (table["events"] == 15).all()

    written = pd.read_csv(folder / TUNING_FILE, keep_default_na=False, na_values=[""])
    chosen = select_tuned_models(written)
    assert set(table.loc[table["selected"], "model"]) == set(chosen.values())
    final = chosen[select_final_model(written, chosen)]
    assert table.loc[table["final"], "model"].tolist() == [final]


def test_the_quarters_are_those_of_the_final_model(tuned):
    table, quarters, folder = tuned
    final = table.loc[table["final"], "model"].item()
    assert (quarters["model"] == final).all()
    assert quarters["part"].tolist() == list(QUARTERS)
    gain = quarters["position_score"] - quarters["current_order_score"]
    np.testing.assert_allclose(gain, quarters["delta_score_vs_current_order"], atol=2e-6)
    assert not quarters.loc[quarters["part"] == "75-100%", "live"].any()
    pd.testing.assert_frame_equal(
        pd.read_csv(folder / QUARTERS_FILE), quarters, check_dtype=False, check_exact=False
    )


def test_the_tuning_uses_the_grid_by_default(tables_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(selection, "cutoff_tuning_candidates", lambda: SMALL[:1])
    table, _ = run_cutoff_tuning(tables_dir, tmp_path, FIRST_SEASON, MODE_A, workers=2)
    assert table["model"].tolist() == ["current_order", SMALL[0].name]
    assert table["final"].tolist() == [False, True]


def test_the_tuning_needs_a_candidate(tables_dir, tmp_path):
    with pytest.raises(ValueError, match="at least one model"):
        run_cutoff_tuning(tables_dir, tmp_path, FIRST_SEASON, MODE_A, [])
