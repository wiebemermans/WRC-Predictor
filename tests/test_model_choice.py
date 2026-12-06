"""The configured models are what the selection rules pick from the recorded tuning run.

This is the pre-registration check: `output/backtests/model_tuning.csv` (written by `wrc tune` on
the validation events) and the `model:` section of `config/config.yaml` are committed before the
holdout is scored, and the configuration must follow from the rules, not from a later look.
"""

import pandas as pd
import pytest

from wrc_predictor.config import load_config
from wrc_predictor.evaluation.model_selection import (
    TUNING_COLUMNS,
    TUNING_FILE,
    select_final_model,
    select_tuned_models,
    tuned_spec,
    tuning_candidates,
)
from wrc_predictor.models.baselines import MODE_A_BASELINES
from wrc_predictor.models.specs import MODEL_FAMILIES
from wrc_predictor.paths import CONFIG_PATH, ROOT

BACKTESTS = ROOT / "output" / "backtests"


@pytest.fixture(scope="module")
def tuning() -> pd.DataFrame:
    path = BACKTESTS / TUNING_FILE
    if not path.exists():
        pytest.skip("model_tuning.csv is created by `wrc tune` in step 12")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def test_the_configured_models_follow_from_the_selection_rules(tuning):
    config = load_config(CONFIG_PATH).model
    tuned = select_tuned_models(tuning)

    assert list(config.tuned) == list(tuned) == list(MODEL_FAMILIES)
    for family, name in tuned.items():
        selected = tuned_spec(tuning, name)
        configured = config.tuned[family]
        assert configured.feature_set == selected.feature_set
        assert configured.label == selected.label
        assert configured.params == dict(selected.params)
        assert configured.half_life == selected.half_life
        assert config.specs()[family] == selected
    assert config.final == select_final_model(tuning, tuned)
    assert config.final_spec() == tuned_spec(tuning, tuned[config.final])


def test_the_marked_rows_of_the_file_are_the_selection(tuning):
    tuned = select_tuned_models(tuning)
    final = select_final_model(tuning, tuned)
    assert set(tuning.loc[tuning["selected"], "model"]) == set(tuned.values())
    assert tuning.loc[tuning["final"], "model"].tolist() == [tuned[final]]


def test_the_one_se_columns_are_filled_where_the_rules_read_them(tuning):
    family = ["delta_score_vs_family_best", "delta_score_vs_family_best_se"]
    winner = ["delta_score_vs_best_winner", "delta_score_vs_best_winner_se"]
    candidates = tuning["family"] != "baseline"
    assert tuning.loc[candidates, family[0]].notna().all()
    assert tuning.loc[~candidates, [*family, *winner]].isna().all().all()
    assert tuning.loc[tuning["selected"], winner[0]].notna().all()
    assert tuning.loc[~tuning["selected"], winner].isna().all().all()
    # Every family has its best: a row that is not behind at all.
    for _, part in tuning[candidates].groupby("family"):
        assert (part[family[0]] == 0).any()


def test_the_file_holds_the_grid_and_the_baselines(tuning):
    assert tuple(tuning.columns) == TUNING_COLUMNS
    expected = [*sorted(MODE_A_BASELINES), *(spec.name for spec in tuning_candidates())]
    assert sorted(tuning["model"]) == sorted(expected)


def test_every_row_is_a_validation_result(tuning):
    baselines = tuning[tuning["family"] == "baseline"]
    assert baselines["events"].nunique() == 1
    validation_events = baselines["events"].iloc[0]
    assert (tuning["events"] == validation_events).all()
    assert not any("holdout" in column for column in tuning.columns)

    # The committed baseline backtest counts the same validation events (it scores both periods).
    summary = pd.read_csv(BACKTESTS / "backtest_baselines_summary.csv")
    championship = summary[
        (summary["mode"] == "A")
        & (summary["model"] == "championship")
        & (summary["period"] == "validation")
    ]
    assert championship["events"].item() == validation_events
