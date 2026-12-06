import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, frame

from wrc_predictor.data import store
from wrc_predictor.evaluation.backtest import (
    DECIMALS,
    VALIDATION_LAST_SEASON,
    EventFrames,
    run_backtest,
)
from wrc_predictor.evaluation.compare import paired_differences
from wrc_predictor.evaluation.frames import LABEL_COLUMNS, MODE_A_COLUMNS
from wrc_predictor.evaluation.model_selection import (
    FEATURE_LOG_COLUMNS,
    FEATURES_EVENTS_FILE,
    FEATURES_LOG_FILE,
    HALF_LIVES,
    INSTRUMENT_ALPHA,
    choose_label,
    feature_event_frames,
    kept_groups,
    run_feature_backtest,
    run_feature_experiments,
)
from wrc_predictor.features.build import (
    BASE_GROUP,
    FEATURE_GROUPS,
    FeatureConfig,
    feature_columns,
    group_columns,
    with_features,
)
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.models.baselines import MODE_A_BASELINES, ChampionshipBaseline
from wrc_predictor.models.linear import RidgeFeaturePredictor

SEASONS = range(2018, 2025)
FIRST_SEASON = 2019
CARS = (1, 2, 3, 4, 5)
MANUFACTURERS = {1: "Toyota", 2: "Toyota", 3: "Hyundai", 4: "Hyundai", 5: "Ford"}
# Two events per season: month, country and surface (gravel in Finland, tarmac in Spain).
EVENT_PLAN = ((3, "FIN", "gravel"), (9, "ESP", "tarmac"))
VALIDATION_SEASONS = [season for season in SEASONS if FIRST_SEASON <= season <= 2023]
BASELINE_NAMES = sorted(MODE_A_BASELINES)
OTHER_GROUPS = [group for group in FEATURE_GROUPS if group != BASE_GROUP]


# --- synthetic stored tables ------------------------------------------------------------------


def _synthetic_event(season: int, event_id: int, rng: np.random.Generator) -> EventBuilder:
    """Five cars; car 1 is usually fastest, car 5 slowest, with some noise in between.

    Every fourth event the last car retires on the last stage; every fifth event has no
    shakedown. The start list of the only leg is a random order.
    """
    strength = np.arange(len(CARS)) + rng.normal(0, 0.5, len(CARS))
    order = [CARS[i] for i in np.argsort(strength)]  # the final order, best first
    retires = event_id % 4 == 0
    builder = EventBuilder(season=season, event_id=event_id)
    for car in CARS:
        builder.entry(car, entry_list_order=car, manufacturer=MANUFACTURERS[car])
    for number in (1, 2, 3):
        builder.stage(number)
        for place, car in enumerate(order):
            out = retires and place == len(order) - 1 and number == 3
            builder.time(car, number, None if out else 60_000 + 1_000 * place + 100 * number)
    builder.classify(*(order[:-1] if retires else order))
    if event_id % 5 != 0:
        for place, car in enumerate(order):
            builder.shakedown(car, 90_000 + 700 * place + int(rng.integers(0, 900)))
    builder.start_list(1, *(int(car) for car in rng.permutation(CARS)))
    return builder


def write_tables(tables_dir: Path) -> None:
    """Seven seasons (2018-2024) of two events each, plus their calendars."""
    rng = np.random.default_rng(7)
    event_id = 0
    for season in SEASONS:
        rows = []
        for round_, (month, country, surface) in enumerate(EVENT_PLAN, start=1):
            event_id += 1
            builder = _synthetic_event(season, event_id, rng)
            store.write_event_tables(tables_dir, season, event_id, builder.tables())
            rows.append(
                {
                    "season": season,
                    "event_id": event_id,
                    "round": round_,
                    "name": f"Rally {event_id}",
                    "country_iso3": country,
                    "start_date": f"{season}-{month:02d}-01",
                    "surface_raw": surface.title(),
                    "surface": surface,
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
def inputs(tables_dir) -> FeatureInputs:
    return load_feature_inputs(tables_dir)


@pytest.fixture(scope="module")
def outcome(tables_dir, tmp_path_factory) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    output = tmp_path_factory.mktemp("output")
    log, results = run_feature_backtest(tables_dir, output, FIRST_SEASON)
    return log, results, output / "backtests"


# --- feature_event_frames ---------------------------------------------------------------------


def test_frames_are_one_per_event_with_mode_a_and_feature_columns(inputs):
    frames = feature_event_frames(inputs)
    expected = [*MODE_A_COLUMNS, *feature_columns()]

    assert len(frames) == len(inputs.events) == len(SEASONS) * len(EVENT_PLAN)
    assert [f.event_id for f in frames] == inputs.events["event_id"].tolist()
    for event_frames, row in zip(frames, inputs.events.itertuples(), strict=True):
        assert (event_frames.season, event_frames.round) == (row.season, row.round)
        assert event_frames.name == row.name
        assert event_frames.start_date == row.start_date
        assert event_frames.cutoffs == ()
        assert list(event_frames.mode_a.columns) == expected
        assert event_frames.mode_a.index.equals(pd.RangeIndex(len(CARS)))
        assert set(event_frames.mode_a["event_id"]) == {event_frames.event_id}


def test_frames_equal_the_slices_of_with_features(inputs):
    table = with_features(inputs.cars)
    columns = [*MODE_A_COLUMNS, *feature_columns()]
    for event in feature_event_frames(inputs):
        expected = table[table["event_id"] == event.event_id][columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(event.mode_a, expected)


def test_last_season_drops_later_events_and_changes_no_feature(inputs):
    everything = feature_event_frames(inputs)
    validation = feature_event_frames(inputs, last_season=VALIDATION_LAST_SEASON)
    assert [f.season for f in validation] == sorted(f.season for f in validation)
    assert max(f.season for f in validation) == VALIDATION_LAST_SEASON
    assert len(validation) == len(everything) - len(EVENT_PLAN)

    # Features computed on the validation events alone are the same: nothing reads the future.
    kept = inputs.events["season"] <= VALIDATION_LAST_SEASON
    cars = inputs.cars[inputs.cars["event_id"].isin(inputs.events.loc[kept, "event_id"])]
    alone = feature_event_frames(FeatureInputs(events=inputs.events[kept], cars=cars))
    assert len(alone) == len(validation)
    for with_future, without in zip(validation, alone, strict=True):
        pd.testing.assert_frame_equal(with_future.mode_a, without.mode_a)


def test_frames_follow_the_config(inputs):
    config = FeatureConfig(groups=(BASE_GROUP, "entry_list"))
    frames = feature_event_frames(inputs, config)
    assert list(frames[0].mode_a.columns) == [*MODE_A_COLUMNS, *feature_columns(config)]
    assert len(feature_columns(config)) == 4


def test_no_cars_gives_no_frames():
    empty = FeatureInputs(events=pd.DataFrame(), cars=pd.DataFrame())
    assert feature_event_frames(empty) == []


def test_an_event_without_cars_is_an_error(inputs):
    events = pd.concat([inputs.events, inputs.events.iloc[[0]].assign(event_id=999)])
    with pytest.raises(ValueError, match="Event 999 .* has no cars"):
        feature_event_frames(FeatureInputs(events=events, cars=inputs.cars))


# --- choose_label and kept_groups -------------------------------------------------------------


def handmade(scores: dict[str, list[float | None]]) -> pd.DataFrame:
    """Backtest result rows (mode A) with the given position scores per model, one per event."""
    rows = [
        {
            "mode": "A",
            "model": model,
            "event_id": event_id,
            "season": 2020,
            "round": event_id,
            "stage_index": 0,
            "position_score": score,
            "mae": 100.0 - (score if score is not None else 0.0),
        }
        for model, values in scores.items()
        for event_id, score in enumerate(values, start=1)
    ]
    return pd.DataFrame(rows).astype({"position_score": "float64"})


def test_choose_label_takes_the_higher_mean_score():
    assert choose_label(handmade({"label_classified": [50, 60], "label_all_cars": [52, 60]})) == (
        "all_cars"
    )
    assert choose_label(handmade({"label_classified": [53, 60], "label_all_cars": [52, 60]})) == (
        "classified"
    )


def test_choose_label_skips_missing_scores_and_ignores_other_models():
    results = handmade(
        {
            "label_classified": [50.0, None],
            "label_all_cars": [49.0, 49.0],  # mean 49 < 50
            "championship": [99.0, 99.0],
        }
    )
    assert choose_label(results) == "classified"


@pytest.mark.parametrize("difference", [0.0, 1e-9])
def test_choose_label_gives_a_tie_to_classified(difference):
    scores = {"label_classified": [50.0, 60.0], "label_all_cars": [50.0 + difference, 60.0]}
    assert choose_label(handmade(scores)) == "classified"


def test_kept_groups_are_the_strictly_positive_gains_in_group_order():
    results = handmade(
        {
            "base": [50, 50, 50],
            "base+shakedown": [51, 52, 53],  # kept, but listed first in the results
            "base+entry_list": [50, 50, 50],  # no gain
            "base+driver_form": [49, 50, 50],  # a loss
            "base+road_position": [40, 60, 51],  # mean gain of 0.33
            "base+pace_form": [50, 50, 49.0000001],  # rounds to a loss of 0
        }
    )
    assert kept_groups(results) == (BASE_GROUP, "road_position", "shakedown")


def test_kept_groups_without_a_gain_is_the_base_alone():
    results = handmade({"base": [50, 50], "base+entry_list": [49, 50], "base+shakedown": [50, 50]})
    assert kept_groups(results) == (BASE_GROUP,)
    assert kept_groups(handmade({"base": [50, 50]})) == (BASE_GROUP,)


def test_kept_groups_rounds_the_gain_like_the_log():
    results = handmade({"base": [50.0, 50.0], "base+entry_list": [50.0000004, 50.0]})
    assert kept_groups(results) == (BASE_GROUP,)


# --- the experiment log -----------------------------------------------------------------------


def expected_names() -> list[str]:
    adds = [f"base+{group}" for group in OTHER_GROUPS]
    return [
        *BASELINE_NAMES,
        "label_classified",
        "label_all_cars",
        "base",
        *adds,
        "kept",
        *(f"kept_h{half_life:g}" for half_life in HALF_LIVES),
    ]


def test_log_has_the_columns_and_the_rows_in_order(outcome):
    log, _, _ = outcome
    assert tuple(log.columns) == FEATURE_LOG_COLUMNS
    assert log["experiment"].tolist() == expected_names()
    assert len(log) == 4 + 2 + 1 + 9 + 3


def test_log_describes_each_experiment(outcome):
    log, _, _ = outcome
    rows = log.set_index("experiment")
    all_features = len(feature_columns())
    chosen = choose_label(outcome[1])

    for name in BASELINE_NAMES:
        row = rows.loc[name]
        assert (row["label"], row["groups"], row["features"], row["decision"]) == (
            "",
            "",
            0,
            "reference",
        )
    assert rows.loc["label_classified", ["label", "features", "decision"]].tolist() == [
        "classified",
        all_features,
        "label",
    ]
    assert rows.loc["label_all_cars", ["label", "features", "decision"]].tolist() == [
        "all_cars",
        all_features,
        "label",
    ]
    assert rows.loc["label_all_cars", "groups"] == "+".join(FEATURE_GROUPS)

    base = rows.loc["base"]
    assert (base["label"], base["groups"], base["features"], base["decision"]) == (
        chosen,
        BASE_GROUP,
        3,
        "base",
    )
    config = FeatureConfig()
    for group in OTHER_GROUPS:
        row = rows.loc[f"base+{group}"]
        assert row["label"] == chosen
        assert row["groups"] == f"{BASE_GROUP}+{group}"
        assert row["features"] == 3 + len(group_columns(group, config))
        assert row["decision"] in {"kept", "dropped"}
    assert (rows["events"] == len(VALIDATION_SEASONS) * len(EVENT_PLAN)).all()


def test_log_decisions_follow_the_keep_rule(outcome):
    log, results, _ = outcome
    rows = log.set_index("experiment")
    paired = paired_differences(results, "base").set_index("model")
    kept = []
    for group in OTHER_GROUPS:
        gain = round(paired.loc[f"base+{group}", "delta_score"], DECIMALS)
        assert rows.loc[f"base+{group}", "delta_score_vs_base"] == gain
        assert rows.loc[f"base+{group}", "decision"] == ("kept" if gain > 0 else "dropped")
        if gain > 0:
            kept.append(group)

    expected = "+".join([BASE_GROUP, *kept])
    for name in ("kept", "kept_h2", "kept_h4"):
        assert rows.loc[name, "groups"] == expected
        assert rows.loc[name, "decision"] == "combined"
        assert rows.loc[name, "label"] == rows.loc["base", "label"]
    assert rows.loc["kept", "features"] == len(
        feature_columns(FeatureConfig(groups=(BASE_GROUP, *kept)))
    )


def test_log_means_and_paired_columns_come_from_the_results(outcome):
    log, results, _ = outcome
    rows = log.set_index("experiment")
    for name in ("championship", "base", "kept_h2"):
        part = results[results["model"] == name]
        assert rows.loc[name, "position_score"] == round(part["position_score"].mean(), DECIMALS)
        assert rows.loc[name, "mae"] == round(part["mae"].mean(), DECIMALS)

    vs_base = paired_differences(results, "base").set_index("model")
    for name in ("championship", "kept", "base+shakedown"):
        assert rows.loc[name, "better_vs_base"] == vs_base.loc[name, "better"]
        assert rows.loc[name, "worse_vs_base"] == vs_base.loc[name, "worse"]
        assert rows.loc[name, "delta_mae_vs_base"] == round(vs_base.loc[name, "delta_mae"], 6)
    vs_champ = paired_differences(results, "championship").set_index("model")
    assert rows.loc["kept", "delta_score_vs_championship"] == round(
        vs_champ.loc["kept", "delta_score"], DECIMALS
    )
    # The reference of a comparison has no row against itself.
    assert rows.loc[["base"], FEATURE_LOG_COLUMNS[10:16]].isna().all().all()
    assert (
        rows.loc["championship", "delta_score_vs_championship"]
        != rows.loc["championship", "delta_score_vs_championship"]
    )  # NaN
    assert pd.isna(rows.loc["championship", "delta_score_vs_championship_se"])
    assert pd.isna(rows.loc["base", "delta_score_vs_base_se"])


def test_results_cover_the_validation_events_only(outcome):
    _, results, _ = outcome
    assert set(results["mode"]) == {"A"}
    assert set(results["period"]) == {"validation"}
    assert sorted(results["season"].unique()) == VALIDATION_SEASONS
    assert set(results["model"]) == set(expected_names())
    assert (results.groupby("model")["event_id"].nunique() == len(VALIDATION_SEASONS) * 2).all()
    assert list(results.columns)[:3] == ["mode", "model", "period"]
    keys = results[["model", "season", "round"]]
    assert keys.equals(keys.sort_values(["model", "season", "round"], kind="stable"))


def test_the_files_hold_the_log_and_the_results(outcome):
    log, results, folder = outcome
    written_log = pd.read_csv(folder / FEATURES_LOG_FILE, keep_default_na=False)
    written_results = pd.read_csv(folder / FEATURES_EVENTS_FILE)
    assert tuple(written_log.columns) == FEATURE_LOG_COLUMNS
    assert written_log["experiment"].tolist() == log["experiment"].tolist()
    assert len(written_results) == len(results)
    assert b"\r" not in (folder / FEATURES_LOG_FILE).read_bytes()


def test_a_rerun_writes_identical_files(tables_dir, outcome, tmp_path):
    _, _, folder = outcome
    run_feature_backtest(tables_dir, tmp_path, FIRST_SEASON)
    for name in (FEATURES_LOG_FILE, FEATURES_EVENTS_FILE):
        assert (tmp_path / "backtests" / name).read_bytes() == (folder / name).read_bytes()


def test_the_holdout_tables_do_not_change_the_files(tables_dir, outcome, tmp_path):
    """The experiment log must not see 2024: deleting its tables changes nothing."""
    _, _, folder = outcome
    pruned = tmp_path / "pruned"
    shutil.copytree(tables_dir, pruned)
    for path in [*pruned.rglob("2024"), *pruned.rglob("2024.parquet")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    assert not list(pruned.rglob("*2024*"))

    run_feature_backtest(pruned, tmp_path / "out", FIRST_SEASON)
    for name in (FEATURES_LOG_FILE, FEATURES_EVENTS_FILE):
        assert (tmp_path / "out" / "backtests" / name).read_bytes() == (folder / name).read_bytes()


# --- run_feature_experiments ------------------------------------------------------------------


def test_a_smaller_config_gives_a_smaller_log(inputs):
    config = FeatureConfig(groups=(BASE_GROUP, "entry_list", "shakedown"))
    events = feature_event_frames(inputs, config, last_season=VALIDATION_LAST_SEASON)
    log, results = run_feature_experiments(events, FIRST_SEASON, config)

    assert log["experiment"].tolist() == [
        *BASELINE_NAMES,
        "label_classified",
        "label_all_cars",
        "base",
        "base+entry_list",
        "base+shakedown",
        "kept",
        "kept_h2",
        "kept_h4",
    ]
    assert log.set_index("experiment").loc["label_classified", "features"] == 7
    assert set(results["model"]) == set(log["experiment"])


def test_the_experiments_need_the_base_group_and_the_feature_columns(inputs):
    events = feature_event_frames(
        inputs, FeatureConfig(groups=(BASE_GROUP,)), last_season=VALIDATION_LAST_SEASON
    )
    with pytest.raises(ValueError, match="lacks the feature columns"):
        run_feature_experiments(events, FIRST_SEASON)
    no_base = FeatureConfig(groups=("entry_list",))
    with pytest.raises(ValueError, match="base group 'championship' must be enabled"):
        run_feature_experiments(events, FIRST_SEASON, no_base)


def test_no_event_to_score_is_an_error(inputs):
    with pytest.raises(ValueError, match="No event"):
        run_feature_experiments([], FIRST_SEASON)
    events = feature_event_frames(inputs, last_season=2019)
    with pytest.raises(ValueError, match="No event"):
        run_feature_experiments(events, 2020)


# --- the measuring instrument -----------------------------------------------------------------


def test_the_instrument_is_ridge_with_alpha_one_and_two_half_lives():
    assert INSTRUMENT_ALPHA == 1.0
    assert HALF_LIVES == (2.0, 4.0)


def test_ridge_on_the_championship_rank_alone_reproduces_the_championship_baseline(inputs):
    """With one monotone feature the instrument is the baseline: same ranks, event by event."""
    frames = feature_event_frames(inputs, last_season=VALIDATION_LAST_SEASON)
    history = [frame_.mode_a for frame_ in frames]
    checked = 0
    for index, event in enumerate(frames):
        train = pd.concat(history[:index], ignore_index=True) if index else history[0].iloc[:0]
        event_input = event.mode_a.drop(columns=list(LABEL_COLUMNS))
        ridge = RidgeFeaturePredictor(["champ_rank_pct"], alpha=INSTRUMENT_ALPHA).fit(train)
        baseline = ChampionshipBaseline().fit(train)
        expected = baseline.predict(event_input)
        pd.testing.assert_series_equal(ridge.predict(event_input), expected)
        checked += 1
    assert checked == len(frames)


def test_ridge_on_the_championship_rank_scores_like_the_baseline_in_the_backtest(inputs):
    frames = feature_event_frames(inputs, last_season=VALIDATION_LAST_SEASON)
    results = run_backtest(
        frames,
        {
            "championship": ChampionshipBaseline,
            "ridge": lambda: RidgeFeaturePredictor(["champ_rank_pct"]),
        },
        {},
        FIRST_SEASON,
    )
    ranks = results.pivot(index="event_id", columns="model", values="position_score")
    assert ranks["ridge"].equals(ranks["championship"])
    assert isinstance(frames[0], EventFrames)
