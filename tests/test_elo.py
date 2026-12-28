"""The Elo rating and the Elo experiment, on synthetic events."""

from pathlib import Path

import pandas as pd
import pytest
from test_model_selection import write_tables

from wrc_predictor.evaluation import elo_experiment
from wrc_predictor.evaluation.elo_experiment import (
    ADOPT,
    COLUMNS,
    DO_NOT_ADOPT,
    ELO_MODEL,
    MODEL,
    EloPredictor,
    compare_elo,
    elo_candidates,
    elo_name,
    recommend,
    run_elo_experiment,
    select_elo,
)
from wrc_predictor.features.build import FEATURE_GROUPS
from wrc_predictor.features.elo import ELO_COLUMNS, EloParams, elo_columns, elo_ratings
from wrc_predictor.features.inputs import FeatureInputs, load_feature_inputs
from wrc_predictor.models.specs import FEATURE_SETS

PLAIN = EloParams(k=32.0, reversion=0.5, surface=False)


def cars(*events: tuple) -> pd.DataFrame:
    """Events as (event_id, date, surface, {driver: rank, None = not classified})."""
    rows = []
    for event_id, date, surface, ranks in events:
        for entry_id, (driver, rank) in enumerate(ranks.items(), start=1):
            rows.append(
                {
                    "season": int(date[:4]),
                    "event_id": event_id,
                    "entry_id": entry_id,
                    "start_date": pd.Timestamp(date),
                    "surface": surface,
                    "driver_id": entry_id,
                    "driver_key": driver,
                    "classified": rank is not None,
                    "classified_rank": rank,
                }
            )
    return pd.DataFrame(rows).astype({"classified_rank": "Int64"})


def rating(table: pd.DataFrame, params: EloParams, event_id: int) -> dict[str, float]:
    ratings = elo_ratings(table, params)
    part = table["event_id"] == event_id
    return dict(zip(table.loc[part, "driver_key"], ratings[part], strict=True))


def test_rating_by_hand() -> None:
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2, "c": None}),
        (2, "2019-02-01", "gravel", {"a": 2, "b": 1, "c": 3}),
        (3, "2019-03-01", "gravel", {"a": 1, "b": 2, "c": 3, "new": 4}),
    )
    assert rating(table, PLAIN, 1) == {"a": 1500, "b": 1500, "c": 1500}
    # One duel of equals: +-32 * 0.5. The retired car keeps its rating.
    assert rating(table, PLAIN, 2) == pytest.approx({"a": 1516, "b": 1484, "c": 1500})

    def expected(own: float, other: float) -> float:
        return 1 / (1 + 10 ** ((other - own) / 400))

    a = 1516 + 32 * (1 - expected(1516, 1484) - expected(1516, 1500)) / 2
    b = 1484 + 32 * (2 - expected(1484, 1516) - expected(1484, 1500)) / 2
    c = 1500 + 32 * (0 - expected(1500, 1516) - expected(1500, 1484)) / 2
    after = rating(table, PLAIN, 3)
    assert after == pytest.approx({"a": a, "b": b, "c": c, "new": 1500})
    assert a + b + c == pytest.approx(4500)


def test_new_season_reverts_every_known_rating() -> None:
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2}),
        (2, "2020-01-01", "gravel", {"c": 1, "d": 2}),
        (3, "2020-02-01", "gravel", {"a": 1, "b": 2}),
    )
    assert rating(table, PLAIN, 3) == pytest.approx({"a": 1508, "b": 1492})
    keep = EloParams(k=32.0, reversion=0.0, surface=False)
    assert rating(table, keep, 3) == pytest.approx({"a": 1516, "b": 1484})


def test_surface_variant_mixes_in_the_rating_of_the_surface() -> None:
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2}),
        (2, "2019-02-01", "tarmac", {"a": 1, "b": 2}),
        (3, "2019-03-01", None, {"a": 1, "b": 2}),
    )
    mixed = EloParams(k=32.0, reversion=0.5, surface=True)
    general = rating(table, PLAIN, 2)["a"]
    # No tarmac history yet: the surface rating is still 1500.
    assert rating(table, mixed, 2)["a"] == pytest.approx((general + 1500) / 2)
    # A rally without a surface uses the general rating only.
    assert rating(table, mixed, 3) == pytest.approx(rating(table, PLAIN, 3))


def test_same_date_events_do_not_see_each_other() -> None:
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2}),
        (2, "2019-01-01", "gravel", {"c": 1, "d": 2}),
        (3, "2019-02-01", "gravel", {"a": 1, "c": 2}),
    )
    assert set(rating(table, PLAIN, 2).values()) == {1500}
    assert rating(table, PLAIN, 3) == pytest.approx({"a": 1516, "c": 1516})


@pytest.mark.parametrize("surface", [False, True])
def test_no_leakage_and_no_dependence_on_row_order_or_driver_ids(surface: bool) -> None:
    params = EloParams(k=64.0, reversion=0.25, surface=surface)
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2, "c": 3}),
        (2, "2019-02-01", "gravel", {"a": 3, "b": 1, "c": 2}),
        (3, "2020-01-01", "gravel", {"a": 2, "b": 3, "c": 1}),
    )
    full = elo_ratings(table, params)

    changed = table.copy()
    later = changed["event_id"] >= 2  # the rally itself and the later one
    changed.loc[later, "classified_rank"] = 4 - changed.loc[later, "classified_rank"]
    until = table["event_id"] <= 2
    pd.testing.assert_series_equal(elo_ratings(changed, params)[until], full[until])
    assert not elo_ratings(changed, params).equals(full)
    pd.testing.assert_series_equal(elo_ratings(table[until], params), full[until])

    live = table.copy()
    live.loc[live["event_id"] == 3, ["classified", "classified_rank"]] = [False, pd.NA]
    pd.testing.assert_series_equal(elo_ratings(live, params), full)

    renumbered = table.copy()
    renumbered.loc[renumbered["season"] == 2020, "driver_id"] += 500
    pd.testing.assert_series_equal(elo_ratings(renumbered, params), full)

    shuffled = table.sample(frac=1, random_state=1)
    pd.testing.assert_series_equal(
        elo_ratings(shuffled, params).set_axis(shuffled.index).sort_index(), full.sort_index()
    )


def test_two_starts_on_one_date_are_refused() -> None:
    table = cars(
        (1, "2019-01-01", "gravel", {"a": 1, "b": 2}),
        (2, "2019-01-01", "gravel", {"a": 1, "c": 2}),
    )
    with pytest.raises(ValueError, match="one event per start_date"):
        elo_ratings(table, PLAIN)


def test_the_date_sets_the_order_not_the_event_id() -> None:
    table = cars(
        (9, "2019-01-01", "gravel", {"a": 1, "b": 2}),
        (1, "2019-02-01", "gravel", {"a": 1, "b": 2}),
    )
    assert rating(table, PLAIN, 9) == {"a": 1500, "b": 1500}
    assert rating(table, PLAIN, 1) == pytest.approx({"a": 1516, "b": 1484})


def test_elo_columns_are_relative_to_the_field() -> None:
    columns = elo_columns(pd.Series([1, 1, 1, 2]), pd.Series([1600.0, 1500.0, 1400.0, 1700.0]))
    assert list(columns) == ELO_COLUMNS
    assert columns["elo_rank_pct"].tolist() == [0.0, 0.5, 1.0, 0.0]
    assert columns["elo_rating_gap"].tolist() == [0.25, 0.0, -0.25, 0.0]


def test_elo_is_no_part_of_the_model() -> None:
    assert not any("elo" in name for name in (*FEATURE_GROUPS, *FEATURE_SETS))
    assert MODEL.name == "ridge_a100_kept_h2"


def test_predictor_orders_by_rating_highest_first() -> None:
    event = pd.DataFrame(
        {
            "event_id": 1,
            "season": 2019,
            "start_date": pd.Timestamp("2019-01-01"),
            "driver_id": [1, 2, 3, 4],
            "driver_key": ["a", "b", "c", "d"],
            "entry_list_order": [1, 2, 4, 3],
            "elo": [1400.0, 1600.0, 1500.0, 1500.0],
        }
    )
    # The two equal ratings are ordered by the entry list.
    assert EloPredictor("elo").fit(pd.DataFrame()).predict(event).tolist() == [4, 1, 3, 2]


def test_candidates() -> None:
    candidates = elo_candidates()
    assert len({elo_name(params) for params in candidates}) == len(candidates) == 18
    assert candidates[0] == EloParams(32.0, 0.0, False)


def test_tie_goes_to_the_first_candidate() -> None:
    candidates = elo_candidates()[:3]
    scores = [1.0, 2.0, 2.0 + 1e-9]
    results = pd.DataFrame({"model": [elo_name(p) for p in candidates], "position_score": scores})
    assert select_elo(results, candidates) == candidates[1]


@pytest.mark.parametrize(
    ("delta", "se", "with_elo", "without", "expected"),
    [
        (2.0, 1.0, 5, 5, ADOPT),
        (1.0, 1.0, 9, 5, DO_NOT_ADOPT),  # exactly one standard error is not more
        (2.0, 1.0, 4, 5, DO_NOT_ADOPT),
        (-2.0, 1.0, 9, 5, DO_NOT_ADOPT),
        (2.0, float("nan"), 9, 5, DO_NOT_ADOPT),
    ],
)
def test_recommendation(delta, se, with_elo, without, expected) -> None:
    assert recommend(delta, se, with_elo, without) == expected


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic seasons 2018-2023, and unreadable files where 2024 would be."""
    folder = tmp_path_factory.mktemp("elo") / "tables"
    write_tables(folder, range(2018, 2024))
    for table in ("events", "entries", "results", "stages", "stage_times", "stage_results"):
        path = folder / table / ("2024.parquet" if table == "events" else "2024/99.parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not parquet")
    return folder


@pytest.fixture(scope="module")
def inputs(tables: Path) -> FeatureInputs:
    return load_feature_inputs(tables, last_season=2023)


def test_holdout_files_are_never_read(tables: Path, inputs: FeatureInputs) -> None:
    assert inputs.events["season"].max() == 2023
    with pytest.raises(Exception, match="(?i)parquet"):
        load_feature_inputs(tables)


def test_holdout_events_are_refused(inputs: FeatureInputs) -> None:
    events = inputs.events.copy()
    events.loc[events.index[-1], "season"] = 2024
    with pytest.raises(ValueError, match="no season after 2023"):
        compare_elo(FeatureInputs(events=events, cars=inputs.cars))


def test_experiment_table_and_determinism(
    tables: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    few = elo_candidates()[:2]
    monkeypatch.setattr(elo_experiment, "elo_candidates", lambda: few)
    table = run_elo_experiment(tables, tmp_path / "one", workers=1)
    run_elo_experiment(tables, tmp_path / "two", workers=2)
    path = Path("backtests") / "elo_experiment.csv"
    assert (tmp_path / "one" / path).read_bytes() == (tmp_path / "two" / path).read_bytes()

    assert list(table.columns) == list(COLUMNS)
    names = ["championship", *(elo_name(p) for p in few), MODEL.name, ELO_MODEL]
    assert table["model"].tolist() == names
    assert table["step"].tolist() == ["reference", "A", "A", "B", "B"]
    assert (table["events"] == 10).all()  # two rallies in each of 2019-2023
    assert (table["decision"] == "chosen").sum() == 1
    assert table["decision"].iloc[-1] in (ADOPT, DO_NOT_ADOPT)
    assert table["reference"].iloc[-1] == MODEL.name


def test_step_b_uses_the_chosen_set_and_the_rule(
    inputs: FeatureInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, chosen = elo_candidates()[0], elo_candidates()[6]
    calls = []
    real_backtest = elo_experiment.run_backtest

    def backtest(events, factories, *args):
        results = real_backtest(events, factories, *args)
        calls.append((events, factories))
        if ELO_MODEL in factories:
            # Make the model with Elo better and give it more winners, so that the rule adopts
            # it and swapped winner counts would not.
            elo = results["model"] == ELO_MODEL
            base = results.loc[results["model"] == MODEL.name, "position_score"]
            results.loc[elo, "position_score"] = base.to_numpy() + 10
            results.loc[elo, "winner_hit"] = 1
            results.loc[~elo, "winner_hit"] = 0
        return results

    monkeypatch.setattr(elo_experiment, "run_backtest", backtest)
    monkeypatch.setattr(elo_experiment, "select_elo", lambda results, candidates: chosen)
    table = compare_elo(inputs, [first, chosen])

    events, factories = calls[1]
    columns = factories[ELO_MODEL]().feature_columns
    assert columns == [*MODEL.feature_columns(), *ELO_COLUMNS]
    ratings = inputs.cars[["event_id"]].assign(
        entry_id=inputs.cars["entry_id"], rating=elo_ratings(inputs.cars, chosen)
    )
    expected = ratings[["event_id", "entry_id"]].join(
        elo_columns(ratings["event_id"], ratings["rating"])
    )
    used = pd.concat([event.mode_a for event in events])[["event_id", "entry_id", *ELO_COLUMNS]]
    pd.testing.assert_frame_equal(
        used.sort_values(["event_id", "entry_id"]).reset_index(drop=True),
        expected.sort_values(["event_id", "entry_id"]).reset_index(drop=True),
        check_dtype=False,
    )

    without, with_elo = table.iloc[-2], table.iloc[-1]
    assert with_elo["decision"] == ADOPT
    assert with_elo["decision"] == recommend(
        with_elo["delta_score"],
        with_elo["delta_score_se"],
        with_elo["winners"],
        without["winners"],
    )
