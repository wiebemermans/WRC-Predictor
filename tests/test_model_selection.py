import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from event_builder import EventBuilder, frame

from wrc_predictor.data import store
from wrc_predictor.evaluation import model_selection
from wrc_predictor.evaluation.backtest import (
    DECIMALS,
    PERIODS,
    RESULT_COLUMNS,
    SUMMARY_COLUMNS,
    VALIDATION_LAST_SEASON,
    EventFrames,
    run_backtest,
    run_baseline_backtest,
)
from wrc_predictor.evaluation.compare import paired_differences
from wrc_predictor.evaluation.frames import LABEL_COLUMNS, MODE_A_COLUMNS
from wrc_predictor.evaluation.model_selection import (
    FEATURE_LOG_COLUMNS,
    FEATURES_EVENTS_FILE,
    FEATURES_LOG_FILE,
    HALF_LIVES,
    INSTRUMENT_ALPHA,
    INTERPRETATION_FILE,
    MODELS_RESULT_FILE,
    MODELS_SUMMARY_FILE,
    SUMMARY_PAIRED_COLUMNS,
    TUNING_COLUMNS,
    TUNING_FILE,
    choose_label,
    feature_event_frames,
    kept_groups,
    run_feature_backtest,
    run_feature_experiments,
    run_model_backtest,
    run_model_tuning,
    select_final_model,
    select_tuned_models,
    tuned_spec,
    tuning_candidates,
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
from wrc_predictor.models.interpret import IMPORTANCE_COLUMNS, feature_importance
from wrc_predictor.models.linear import RidgeFeaturePredictor
from wrc_predictor.models.specs import (
    FEATURE_SETS,
    MODEL_FAMILIES,
    TUNING_HALF_LIVES,
    TUNING_LABEL,
    ModelSpec,
)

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


# --- the tuning candidates --------------------------------------------------------------------


def test_the_candidates_are_the_132_specs_of_the_grid():
    candidates = tuning_candidates()
    names = [spec.name for spec in candidates]

    assert len(candidates) == 132
    assert len(set(names)) == 132
    families = [spec.family for spec in candidates]
    assert [families.count(family) for family in MODEL_FAMILIES] == [24, 54, 54]
    assert families == sorted(families, key=MODEL_FAMILIES.index)  # grouped in family order
    assert {spec.label for spec in candidates} == {TUNING_LABEL}
    assert {spec.half_life for spec in candidates} == set(TUNING_HALF_LIVES)
    assert {spec.feature_set for spec in candidates} == set(FEATURE_SETS)
    assert {spec.params["alpha"] for spec in candidates if spec.family == "ridge"} == {
        0.1,
        1,
        10,
        100,
    }
    for family in ("xgb_regressor", "xgb_ranker"):
        grid = {
            (spec.params["max_depth"], spec.params["n_estimators"])
            for spec in candidates
            if spec.family == family
        }
        assert grid == {(d, n) for d in (1, 2, 3) for n in (50, 100, 300)}
    assert {"ridge_a0.1_base", "ridge_a100_all_h2", "xgb_ranker_d3_n300_kept_h2"} <= set(names)
    assert not set(names) & set(MODE_A_BASELINES)


# --- the selection rules on handmade tuning frames --------------------------------------------


def tuning_frame(*rows):
    """Tuning rows from (model, score, features, params, half_life, mae) tuples of one family;
    the family is the model name up to the first digit-bearing part (given by `family_of`)."""
    records = [
        {
            "model": model,
            "family": family_of(model),
            "feature_set": "x",
            "params": json.dumps(params, sort_keys=True),
            "half_life": half_life,
            "features": features,
            "position_score": score,
            "mae": mae,
        }
        for model, score, features, params, half_life, mae in rows
    ]
    return pd.DataFrame(records)


def family_of(model):
    return next(family for family in MODEL_FAMILIES if model.startswith(family))


def row(model, score=50.0, features=10, params=None, half_life=None, mae=1.0):
    return (model, score, features, params or {}, half_life, mae)


def test_the_best_position_score_wins_per_family():
    tuning = tuning_frame(
        row("ridge_a", 50.0, params={"alpha": 1.0}),
        row("ridge_b", 52.5, params={"alpha": 1.0}),
        row("xgb_ranker_a", 40.0, params={"max_depth": 1, "n_estimators": 50}),
        row("xgb_ranker_b", 39.0, params={"max_depth": 1, "n_estimators": 50}),
        row("xgb_regressor_a", 45.0, params={"max_depth": 1, "n_estimators": 50}),
    )
    assert select_tuned_models(tuning) == {
        "ridge": "ridge_b",
        "xgb_regressor": "xgb_regressor_a",
        "xgb_ranker": "xgb_ranker_a",
    }
    assert list(select_tuned_models(tuning)) == list(MODEL_FAMILIES)


def test_a_difference_below_the_rounding_is_a_tie():
    tuning = tuning_frame(
        row("ridge_a", 50.0000004, features=20, params={"alpha": 1.0}),
        row("ridge_b", 50.0, features=10, params={"alpha": 1.0}),
    )
    assert select_tuned_models(tuning) == {"ridge": "ridge_b"}  # the tie goes to fewer features


XGB_SMALL = {"max_depth": 1, "n_estimators": 50}


@pytest.mark.parametrize(
    ("simpler", "other"),
    [
        # Each pair has the same score; the simpler row is listed second so that order is no help.
        (
            row("xgb_ranker_z", features=3, params=XGB_SMALL),
            row("xgb_ranker_a", features=13, params=XGB_SMALL),
        ),
        (
            row("xgb_ranker_z", params={"max_depth": 1, "n_estimators": 300}),
            row("xgb_ranker_a", params={"max_depth": 2, "n_estimators": 50}),
        ),
        (
            row("xgb_ranker_z", params={"max_depth": 2, "n_estimators": 50}),
            row("xgb_ranker_a", params={"max_depth": 2, "n_estimators": 100}),
        ),
        (
            row("ridge_z", params={"alpha": 100.0}),
            row("ridge_a", params={"alpha": 10.0}),
        ),
        (
            row("ridge_z", params={"alpha": 1.0}, half_life=None),
            row("ridge_a", params={"alpha": 1.0}, half_life=2.0),
        ),
        (
            row("ridge_a", params={"alpha": 1.0}),
            row("ridge_b", params={"alpha": 1.0}),
        ),
    ],
)
def test_ties_go_to_the_simpler_model(simpler, other):
    family = family_of(simpler[0])
    for rows in ([simpler, other], [other, simpler]):
        assert select_tuned_models(tuning_frame(*rows)) == {family: simpler[0]}


def test_a_tie_break_earlier_in_the_list_beats_a_later_one():
    tuning = tuning_frame(
        row("xgb_regressor_deep", features=3, params={"max_depth": 3, "n_estimators": 300}),
        row("xgb_regressor_wide", features=13, params={"max_depth": 1, "n_estimators": 50}),
    )
    assert select_tuned_models(tuning) == {"xgb_regressor": "xgb_regressor_deep"}
    tuning = tuning_frame(
        row("ridge_h2", params={"alpha": 10.0}, half_life=2.0),
        row("ridge_flat", params={"alpha": 1.0}, half_life=None),
    )
    assert select_tuned_models(tuning) == {"ridge": "ridge_h2"}  # a larger alpha comes first


def test_baselines_and_unscored_models_are_not_selected():
    tuning = tuning_frame(
        row("ridge_a", 40.0, params={"alpha": 1.0}),
        row("ridge_nan", np.nan, params={"alpha": 1.0}),
    )
    baseline = pd.DataFrame(
        [{"model": "championship", "family": "baseline", "params": "", "position_score": 99.0}]
    )
    both = pd.concat([tuning, baseline], ignore_index=True)
    assert select_tuned_models(both) == {"ridge": "ridge_a"}
    assert select_tuned_models(both.iloc[:0]) == {}


TUNED = {"ridge": "ridge_x", "xgb_regressor": "regressor_x", "xgb_ranker": "ranker_x"}


def final_frame(scores, maes):
    return pd.DataFrame({"model": list(TUNED.values()), "position_score": scores, "mae": maes})


def test_the_final_family_has_the_highest_position_score():
    assert select_final_model(final_frame([50.0, 52.0, 51.0], [3.0, 3.5, 2.0]), TUNED) == (
        "xgb_regressor"
    )


def test_the_final_family_on_a_tie_has_the_lower_mae_then_the_family_order():
    tie = [50.0, 50.0000004, 50.0]  # equal after rounding
    assert select_final_model(final_frame(tie, [3.0, 2.5, 2.0]), TUNED) == "xgb_ranker"
    assert select_final_model(final_frame(tie, [3.0, 2.0, 2.0]), TUNED) == "xgb_regressor"
    assert select_final_model(final_frame(tie, [2.0, 2.0, 2.0]), TUNED) == "ridge"
    assert select_final_model(final_frame(tie, [2.0, 2.0, 2.0]), {"xgb_ranker": "ranker_x"}) == (
        "xgb_ranker"
    )


def test_the_final_family_needs_tuned_models_that_are_in_the_tuning():
    with pytest.raises(ValueError, match="at least one"):
        select_final_model(final_frame([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), {})
    with pytest.raises(ValueError, match="lacks the models .*nope"):
        select_final_model(final_frame([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]), {"ridge": "nope"})


def test_tuned_spec_rebuilds_the_spec_of_a_row():
    spec = ModelSpec(
        "xgb_ranker", "kept", params={"max_depth": 2, "n_estimators": 50}, half_life=2.0
    )
    plain = ModelSpec("ridge", "base", params={"alpha": 0.1})
    tuning = pd.DataFrame(
        [
            {
                "model": s.name,
                "family": s.family,
                "feature_set": s.feature_set,
                "label": s.label,
                "params": json.dumps(dict(s.params), sort_keys=True),
                "half_life": np.nan if s.half_life is None else s.half_life,
            }
            for s in (spec, plain)
        ]
    )
    assert tuned_spec(tuning, spec.name) == spec
    assert tuned_spec(tuning, plain.name) == plain


# --- the tuning run ---------------------------------------------------------------------------

SMALL = [
    ModelSpec("ridge", "base", params={"alpha": 1.0}),
    ModelSpec("ridge", "kept", params={"alpha": 10.0}, half_life=2.0),
    ModelSpec("xgb_regressor", "base", params={"max_depth": 1, "n_estimators": 5}),
    ModelSpec("xgb_ranker", "kept", params={"max_depth": 2, "n_estimators": 5}, half_life=2.0),
]
VALIDATION_EVENTS = len(VALIDATION_SEASONS) * len(EVENT_PLAN)
# The rows of the tuning: by family order, then by name (a string sort: a10 comes before a1_).
SMALL_ORDER = sorted(SMALL, key=lambda spec: (MODEL_FAMILIES.index(spec.family), spec.name))


@pytest.fixture(scope="module")
def tuning(tables_dir, tmp_path_factory) -> tuple[pd.DataFrame, Path]:
    output = tmp_path_factory.mktemp("tuning")
    table = run_model_tuning(tables_dir, output, FIRST_SEASON, SMALL)
    return table, output / "backtests"


def validation_results(inputs, specs):
    """The results of the baselines and `specs` on the validation events, run directly."""
    frames = feature_event_frames(inputs, last_season=VALIDATION_LAST_SEASON)
    factories = {**MODE_A_BASELINES, **{spec.name: spec.factory() for spec in specs}}
    return run_backtest(frames, factories, {}, FIRST_SEASON)


def test_tuning_has_the_columns_and_the_rows_in_order(tuning):
    table, _ = tuning
    assert tuple(table.columns) == TUNING_COLUMNS
    assert [spec.name for spec in SMALL_ORDER][:2] == ["ridge_a10_kept_h2", "ridge_a1_base"]
    assert table["model"].tolist() == [*BASELINE_NAMES, *(spec.name for spec in SMALL_ORDER)]
    assert table["family"].tolist() == [*["baseline"] * 4, *(spec.family for spec in SMALL_ORDER)]


def test_tuning_rows_are_sorted_by_family_then_name_whatever_the_candidate_order(
    tables_dir, tuning, tmp_path
):
    table, _ = tuning
    shuffled = run_model_tuning(tables_dir, tmp_path, FIRST_SEASON, SMALL[::-1])
    assert shuffled["model"].tolist()[4:] == [spec.name for spec in SMALL_ORDER]
    pd.testing.assert_frame_equal(shuffled, table)


def test_tuning_describes_each_model(tuning):
    table, _ = tuning
    rows = table.set_index("model")
    for name in BASELINE_NAMES:
        assert rows.loc[
            name, ["family", "feature_set", "label", "params", "features"]
        ].tolist() == [
            "baseline",
            "",
            "",
            "",
            0,
        ]
        assert not rows.loc[name, ["selected", "final"]].any()
    for spec in SMALL:
        described = rows.loc[spec.name]
        assert described["feature_set"] == spec.feature_set
        assert described["label"] == TUNING_LABEL
        assert json.loads(described["params"]) == dict(spec.params)
        assert described["features"] == len(spec.feature_columns())
        if spec.half_life is None:
            assert pd.isna(described["half_life"])
        else:
            assert described["half_life"] == spec.half_life
    assert rows.loc["ridge_a10_kept_h2", "params"] == '{"alpha": 10.0}'
    assert rows.loc[SMALL[2].name, "params"] == '{"max_depth": 1, "n_estimators": 5}'


def test_tuning_scores_the_validation_events_only(tuning):
    table, _ = tuning
    assert (table["events"] == VALIDATION_EVENTS).all()
    assert VALIDATION_EVENTS < len(SEASONS) * len(EVENT_PLAN)
    assert not any("holdout" in column for column in table.columns)


def test_tuning_means_and_paired_columns_come_from_one_backtest(inputs, tuning):
    table, _ = tuning
    rows = table.set_index("model")
    results = validation_results(inputs, SMALL)
    paired = paired_differences(results, "championship").set_index("model")
    for name in [*BASELINE_NAMES, *(spec.name for spec in SMALL)]:
        part = results[results["model"] == name]
        for column in ("mae", "spearman", "winner_hit", "podium_overlap", "position_score"):
            assert rows.loc[name, column] == round(part[column].mean(), DECIMALS)
        if name == "championship":
            assert rows.loc[name, ["better", "worse"]].isna().all()
            assert pd.isna(rows.loc[name, "delta_score_vs_championship"])
            continue
        assert rows.loc[name, "delta_score_vs_championship"] == round(
            paired.loc[name, "delta_score"], DECIMALS
        )
        assert rows.loc[name, "delta_mae_vs_championship_se"] == round(
            paired.loc[name, "delta_mae_se"], DECIMALS
        )
        assert rows.loc[name, "better"] == paired.loc[name, "better"]
        assert rows.loc[name, "worse"] == paired.loc[name, "worse"]


def test_tuning_marks_the_family_winners_and_the_final_model(tuning):
    table, _ = tuning
    tuned = select_tuned_models(table)
    final = select_final_model(table, tuned)
    assert set(tuned) == set(MODEL_FAMILIES)
    assert set(table.loc[table["selected"], "model"]) == set(tuned.values())
    assert table["selected"].sum() == len(MODEL_FAMILIES)
    assert table.loc[table["final"], "model"].tolist() == [tuned[final]]
    assert table["selected"].dtype == table["final"].dtype == bool
    assert table.loc[table["final"], "selected"].all()


def test_the_tuning_file_holds_the_table(tuning):
    table, folder = tuning
    path = folder / TUNING_FILE
    written = pd.read_csv(path, keep_default_na=False)
    assert tuple(written.columns) == TUNING_COLUMNS
    assert written["model"].tolist() == table["model"].tolist()
    assert written["selected"].tolist() == table["selected"].tolist()
    assert b"\r" not in path.read_bytes()
    reread = pd.read_csv(path)
    # The selection rules give the same answer from the file as from the table in memory.
    assert select_tuned_models(reread) == select_tuned_models(table)


def test_a_tuning_rerun_writes_an_identical_file(tables_dir, tuning, tmp_path):
    _, folder = tuning
    run_model_tuning(tables_dir, tmp_path, FIRST_SEASON, SMALL)
    assert (tmp_path / "backtests" / TUNING_FILE).read_bytes() == (
        folder / TUNING_FILE
    ).read_bytes()


def test_the_holdout_tables_do_not_change_the_tuning(tables_dir, tuning, tmp_path):
    _, folder = tuning
    pruned = tmp_path / "pruned"
    shutil.copytree(tables_dir, pruned)
    for path in [*pruned.rglob("2024"), *pruned.rglob("2024.parquet")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    assert not list(pruned.rglob("*2024*"))

    run_model_tuning(pruned, tmp_path / "out", FIRST_SEASON, SMALL)
    written = tmp_path / "out" / "backtests" / TUNING_FILE
    assert written.read_bytes() == (folder / TUNING_FILE).read_bytes()


def test_the_tuning_uses_the_candidates_of_the_grid_by_default(tables_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(model_selection, "tuning_candidates", lambda: SMALL[:1])
    table = run_model_tuning(tables_dir, tmp_path, FIRST_SEASON)
    assert table["model"].tolist() == [*BASELINE_NAMES, SMALL[0].name]


def test_the_tuning_without_candidates_selects_nothing(tables_dir, tmp_path):
    table = run_model_tuning(tables_dir, tmp_path, FIRST_SEASON, [])
    assert table["model"].tolist() == BASELINE_NAMES
    assert not table[["selected", "final"]].any().any()


def test_candidate_names_must_be_unique(tables_dir, tmp_path):
    with pytest.raises(ValueError, match="not unique"):
        run_model_tuning(tables_dir, tmp_path, FIRST_SEASON, [SMALL[0], SMALL[0]])
    assert not (tmp_path / "backtests").exists()


def test_tuning_needs_a_validation_event_to_score(tables_dir, tmp_path):
    with pytest.raises(ValueError, match="No event"):
        run_model_tuning(tables_dir, tmp_path, 2024, SMALL)


# --- the model comparison ---------------------------------------------------------------------

MODELS = {
    "ridge": SMALL[1],
    "xgb_regressor": SMALL[2],
    "xgb_ranker": SMALL[3],
}


@pytest.fixture(scope="module")
def comparison(tables_dir, tmp_path_factory) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    output = tmp_path_factory.mktemp("comparison")
    results, summary = run_model_backtest(tables_dir, output, FIRST_SEASON, MODELS)
    return results, summary, output / "backtests"


def test_the_comparison_scores_the_holdout_too(comparison):
    results, _, _ = comparison
    assert set(results["mode"]) == {"A"}
    assert set(results["period"]) == {"validation", "holdout"}
    assert sorted(results["season"].unique()) == list(range(FIRST_SEASON, 2025))
    assert set(results["model"]) == {*BASELINE_NAMES, *(spec.name for spec in MODELS.values())}
    assert (results.groupby("model")["event_id"].nunique() == (2025 - FIRST_SEASON) * 2).all()
    assert list(results.columns) == list(RESULT_COLUMNS)


def test_the_baseline_rows_are_those_of_the_baseline_backtest(tables_dir, comparison, tmp_path):
    results, _, _ = comparison
    baseline_results, _ = run_baseline_backtest(tables_dir, tmp_path, FIRST_SEASON)
    expected = baseline_results[baseline_results["mode"] == "A"].reset_index(drop=True)
    found = results[results["model"].isin(BASELINE_NAMES)].reset_index(drop=True)
    pd.testing.assert_frame_equal(found, expected)


def test_the_validation_rows_of_a_model_are_its_tuning_row(tuning, comparison):
    table, _ = tuning
    _, summary, _ = comparison
    rows = table.set_index("model")
    validation = summary[summary["period"] == "validation"].set_index("model")
    for name in [*BASELINE_NAMES, *(spec.name for spec in MODELS.values())]:
        assert validation.loc[name, "events"] == rows.loc[name, "events"]
        for column in ("mae", "spearman", "winner_hit", "podium_overlap", "position_score"):
            assert validation.loc[name, column] == rows.loc[name, column]
        for column in ("delta_score_vs_championship", "delta_mae_vs_championship_se"):
            assert validation.loc[name, column] == pytest.approx(
                rows.loc[name, column], nan_ok=True
            )


def test_the_summary_has_a_row_per_model_and_period_with_the_paired_columns(comparison):
    results, summary, _ = comparison
    assert list(summary.columns) == [*SUMMARY_COLUMNS, *SUMMARY_PAIRED_COLUMNS]
    assert set(summary["mode"]) == {"A"} and set(summary["group"]) == {"all"}
    assert len(summary) == len(set(results["model"])) * 3
    assert set(summary["period"]) == set(PERIODS)

    for period in PERIODS:
        part = results if period == "all" else results[results["period"] == period]
        paired = paired_differences(part, "championship").set_index("model")
        rows = summary[summary["period"] == period].set_index("model")
        assert rows["events"].nunique() == 1
        assert rows.loc["championship", list(SUMMARY_PAIRED_COLUMNS)].isna().all()
        for name in paired.index:
            assert rows.loc[name, "delta_score_vs_championship"] == round(
                paired.loc[name, "delta_score"], DECIMALS
            )
            assert rows.loc[name, "delta_score_vs_championship_se"] == round(
                paired.loc[name, "delta_score_se"], DECIMALS
            )
            assert rows.loc[name, "delta_mae_vs_championship"] == round(
                paired.loc[name, "delta_mae"], DECIMALS
            )
            assert rows.loc[name, "better"] == paired.loc[name, "better"]
            assert rows.loc[name, "worse"] == paired.loc[name, "worse"]
    holdout = summary[(summary["period"] == "holdout") & (summary["model"] == "championship")]
    assert holdout["events"].item() == 2  # the two events of 2024


def test_the_comparison_files_hold_the_results_the_summary_and_the_interpretation(comparison):
    results, summary, folder = comparison
    written_results = pd.read_csv(folder / MODELS_RESULT_FILE)
    written_summary = pd.read_csv(folder / MODELS_SUMMARY_FILE)
    assert len(written_results) == len(results)
    assert list(written_summary.columns) == list(summary.columns)
    assert len(written_summary) == len(summary)
    assert list(pd.read_csv(folder / INTERPRETATION_FILE).columns) == [
        "model",
        *IMPORTANCE_COLUMNS,
    ]
    for name in (MODELS_RESULT_FILE, MODELS_SUMMARY_FILE, INTERPRETATION_FILE):
        assert b"\r" not in (folder / name).read_bytes()


def test_a_comparison_rerun_writes_identical_files(tables_dir, comparison, tmp_path):
    _, _, folder = comparison
    run_model_backtest(tables_dir, tmp_path, FIRST_SEASON, MODELS)
    for name in (MODELS_RESULT_FILE, MODELS_SUMMARY_FILE, INTERPRETATION_FILE):
        assert (tmp_path / "backtests" / name).read_bytes() == (folder / name).read_bytes()


def test_the_order_of_the_given_models_does_not_matter(tables_dir, comparison, tmp_path):
    _, _, folder = comparison
    reversed_models = dict(reversed(list(MODELS.items())))
    run_model_backtest(tables_dir, tmp_path, FIRST_SEASON, reversed_models)
    for name in (MODELS_RESULT_FILE, MODELS_SUMMARY_FILE, INTERPRETATION_FILE):
        assert (tmp_path / "backtests" / name).read_bytes() == (folder / name).read_bytes()


def test_the_interpretation_is_the_fit_on_all_stored_events(inputs, comparison):
    _, _, folder = comparison
    written = pd.read_csv(folder / INTERPRETATION_FILE)
    assert written["model"].drop_duplicates().tolist() == [s.name for s in MODELS.values()]
    frames = feature_event_frames(inputs)
    data = pd.concat([frame_.mode_a for frame_ in frames], ignore_index=True)
    last = frames[-1]
    assert last.season == 2024

    for spec in MODELS.values():
        part = written[written["model"] == spec.name]
        assert part["feature"].tolist() == spec.feature_columns()
        predictor = spec.predictor().fit(data)
        expected = feature_importance(
            predictor, data, start_date=last.start_date + pd.Timedelta(days=1), season=last.season
        )
        pd.testing.assert_frame_equal(
            part.drop(columns="model").reset_index(drop=True),
            expected.astype({c: "float64" for c in IMPORTANCE_COLUMNS[1:]}).round(DECIMALS),
            check_exact=False,
        )
    # The last event is part of the fit: a fit that stops at its start date differs.
    ridge = MODELS["ridge"]
    before = feature_importance(
        ridge.predictor().fit(data), data, start_date=last.start_date, season=last.season
    )
    ridge_part = written[written["model"] == ridge.name]
    assert not np.allclose(ridge_part["coefficient"], before["coefficient"])


def test_the_interpretation_columns_follow_the_family(comparison):
    _, _, folder = comparison
    written = pd.read_csv(folder / INTERPRETATION_FILE)
    ridge = written[written["model"] == MODELS["ridge"].name]
    assert ridge["coefficient"].notna().all()
    assert ridge[["gain_share", "mean_abs_shap"]].isna().all().all()
    for family in ("xgb_regressor", "xgb_ranker"):
        boosted = written[written["model"] == MODELS[family].name]
        assert boosted["coefficient"].isna().all()
        assert boosted["mean_abs_shap"].notna().all()
        assert boosted["gain_share"].sum() == pytest.approx(1.0, abs=1e-4)


def test_the_comparison_without_holdout_tables_has_no_holdout_rows(tables_dir, tmp_path):
    pruned = tmp_path / "pruned"
    shutil.copytree(tables_dir, pruned)
    for path in [*pruned.rglob("2024"), *pruned.rglob("2024.parquet")]:
        shutil.rmtree(path) if path.is_dir() else path.unlink()

    results, summary = run_model_backtest(
        pruned, tmp_path / "out", FIRST_SEASON, {"ridge": MODELS["ridge"]}
    )
    assert set(results["period"]) == {"validation"}
    assert set(summary["period"]) == {"validation", "all"}
    assert len(summary) == 5 * 2


def test_the_comparison_needs_models_with_distinct_names(tables_dir, tmp_path):
    with pytest.raises(ValueError, match="at least one model"):
        run_model_backtest(tables_dir, tmp_path, FIRST_SEASON, {})
    twin = {"ridge": SMALL[1], "also_ridge": SMALL[1]}
    with pytest.raises(ValueError, match="not unique"):
        run_model_backtest(tables_dir, tmp_path, FIRST_SEASON, twin)
    assert not (tmp_path / "backtests").exists()
