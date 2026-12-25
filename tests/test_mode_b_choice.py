"""The committed mode B files follow from the rules: the choice of the model and the live quarters.

`mode_b_tuning.csv` and `mode_b_quarters.csv` (written by `wrc tune --mode B` on the validation
events) are committed before the holdout is scored with a mode B model.
"""

import pandas as pd
import pytest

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
    cutoff_tuning_candidates,
)
from wrc_predictor.evaluation.model_selection import select_final_model, select_tuned_models
from wrc_predictor.models.baselines import MODE_B_BASELINES
from wrc_predictor.models.specs import CUTOFF_FEATURE_SETS
from wrc_predictor.paths import ROOT

BACKTESTS = ROOT / "output" / "backtests"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(BACKTESTS / name, keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def tuning() -> pd.DataFrame:
    return read(TUNING_FILE)


def test_the_marked_models_are_the_selection(tuning):
    tuned = select_tuned_models(tuning)
    assert set(tuning.loc[tuning["selected"], "model"]) == set(tuned.values())
    final = tuned[select_final_model(tuning, tuned)]
    assert tuning.loc[tuning["final"], "model"].tolist() == [final]
    assert (read(QUARTERS_FILE)["model"] == final).all()


def test_the_file_holds_the_grid_and_the_baseline_on_the_same_events(tuning):
    assert tuple(tuning.columns) == TUNING_COLUMNS
    expected = [*MODE_B_BASELINES, *(spec.name for spec in cutoff_tuning_candidates())]
    assert sorted(tuning["model"]) == sorted(expected)
    assert tuning["events"].nunique() == 1


def test_the_live_quarters_follow_from_the_rule():
    quarters = read(QUARTERS_FILE)
    assert tuple(quarters.columns) == QUARTER_COLUMNS
    assert quarters["part"].tolist() == list(QUARTERS)
    gain = quarters["delta_score_vs_current_order"]
    beats = gain > quarters["delta_score_vs_current_order_se"]
    assert quarters["live"].tolist() == (beats & quarters["part"].isin(LIVE_QUARTERS)).tolist()


def test_the_core_feature_set_is_what_the_experiment_log_kept():
    experiments = read(FEATURES_LOG_FILE)
    assert tuple(experiments.columns) == FEATURE_LOG_COLUMNS
    overall = experiments[experiments["part"] == ALL_PARTS].set_index("experiment")
    assert overall.loc["kept", "groups"].split("+") == list(CUTOFF_FEATURE_SETS["core"])
