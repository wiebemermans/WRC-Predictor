"""Tests of the mode A feature groups: hand-computed values, validation and the leakage harness.

The leakage harness (`assert_no_leakage`) runs on a synthetic cars table with every group enabled,
so a new group falls under it automatically. `test_harness_catches_*` shows that the harness itself
fails for builders that deliberately leak.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from wrc_predictor.evaluation.frames import _DTYPES, MODE_A_COLUMNS
from wrc_predictor.features.build import (
    BASE_GROUP,
    FEATURE_GROUPS,
    FeatureConfig,
    build_features,
    feature_columns,
    group_columns,
    with_features,
)
from wrc_predictor.features.inputs import (
    CAR_COLUMNS,
    CONTEXT_COLUMNS,
    OUTCOME_COLUMNS,
    era_of,
)
from wrc_predictor.models.baselines import ChampionshipBaseline

POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
LABEL_AND_OUTCOME_COLUMNS = (
    "classified",
    "classified_rank",
    "final_rank",
    "points",
    *OUTCOME_COLUMNS,
)
_DTYPES_CARS = {
    **{column: _DTYPES[column] for column in MODE_A_COLUMNS},
    "manufacturer": "str",
    "surface": "str",
    "era": "str",
    "road_order": "Int64",
    "ever_out": "float64",
    "pace_pct": "float64",
    "pace_stages": "int64",
}


# ---------------------------------------------------------------------------------------------
# Building cars tables
# ---------------------------------------------------------------------------------------------


def rows(
    event: int,
    date: str,
    ranks: dict[str, int | None],
    per: dict[str, dict[str, object]] | None = None,
    **common: object,
) -> list[dict[str, object]]:
    """Cars of one event: `ranks` maps driver to classified rank (None = not classified).

    `common` and `per[driver]` set `mfr`, `surface`, `rally`, `points`, `out`, `pace`, `shake`,
    `road`, `entry`, `labelled` and `driver_id` (defaults: Toyota, gravel, one rally, points from
    the table, out only if not classified, and everything else missing).
    """
    per = per or {}
    return [
        {
            "event": event,
            "date": date,
            "driver": driver,
            "rank": rank,
            **common,
            **per.get(driver, {}),
        }
        for driver, rank in ranks.items()
    ]


def make_cars(*events: list[dict[str, object]]) -> pd.DataFrame:
    """The cars table of `features.inputs` from the rows of `rows(...)` (all events given)."""
    records = [record for event in events for record in event]
    ids: dict[str, int] = {}
    rounds: dict[tuple[int, int], int] = {}
    dates = sorted({(str(r["date"]), int(r["event"])) for r in records})  # type: ignore[call-overload]
    for date, event in dates:
        season = int(date[:4])
        rounds[(season, event)] = 1 + sum(1 for (s, _) in rounds if s == season)
    classified_per_event: dict[int, int] = {}
    for record in records:
        if record["rank"] is not None:
            event = int(record["event"])  # type: ignore[call-overload]
            classified_per_event[event] = classified_per_event.get(event, 0) + 1
    others_per_event: dict[int, int] = {}

    labelled_rows, live_rows = [], []
    for entry_id, record in enumerate(records, start=1):
        event, rank = int(record["event"]), record["rank"]  # type: ignore[call-overload]
        season = int(str(record["date"])[:4])
        driver = str(record["driver"])
        ids.setdefault(driver, len(ids) + 1)
        if rank is None:
            others_per_event[event] = others_per_event.get(event, 0) + 1
            final_rank = classified_per_event.get(event, 0) + others_per_event[event]
        else:
            final_rank = rank
        base = {
            "season": season,
            "round": rounds[(season, event)],
            "event_id": event,
            "start_date": pd.Timestamp(str(record["date"])),
            "rally_key": record.get("rally", "rally"),
            "entry_id": entry_id,
            "driver_id": record.get("driver_id", ids[driver]),
            "driver_key": driver,
            "car_number": str(entry_id),
            "entry_list_order": record.get("entry"),
            "best_shakedown_ms": record.get("shake"),
            "manufacturer": record.get("mfr", "Toyota"),
            "surface": record.get("surface", "gravel"),
            "era": era_of(season),
            "road_order": record.get("road"),
        }
        if record.get("labelled", True):
            default_points = POINTS[rank - 1] if rank is not None and rank <= len(POINTS) else 0
            labelled_rows.append(
                {
                    **base,
                    "classified": rank is not None,
                    "classified_rank": rank,
                    "final_rank": final_rank,
                    "points": record.get("points", default_points),
                    "ever_out": record.get("out", 0.0 if rank is not None else 1.0),
                    "pace_pct": record.get("pace"),
                    "pace_stages": 0 if record.get("pace") is None else 5,
                }
            )
        else:
            live_rows.append(base)
    parts = [
        _typed(pd.DataFrame(part), labelled=labelled)
        for part, labelled in ((labelled_rows, True), (live_rows, False))
        if part
    ]
    cars = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    return cars.sort_values(["start_date", "event_id", "entry_id"]).reset_index(drop=True)


def _typed(frame: pd.DataFrame, *, labelled: bool) -> pd.DataFrame:
    columns = [c for c in CAR_COLUMNS if labelled or c not in LABEL_AND_OUTCOME_COLUMNS]
    return frame[columns].astype({column: _DTYPES_CARS[column] for column in columns})


def features_of(cars: pd.DataFrame, event: int, config: FeatureConfig | None = None):
    """The features of one event, indexed by driver key."""
    features = build_features(cars, config)
    mask = cars["event_id"] == event
    return features[mask].set_axis(cars.loc[mask, "driver_key"])


def two_driver_events(ranks: list[tuple[int | None, int | None]], **common: object):
    """Events 1..n a month apart in 2021; drivers a and b with the given classified ranks."""
    return make_cars(
        *(
            rows(number, f"2021-{number:02d}-10", {"a": a, "b": b}, **common)
            for number, (a, b) in enumerate(ranks, start=1)
        )
    )


# ---------------------------------------------------------------------------------------------
# The synthetic table of the leakage harness
# ---------------------------------------------------------------------------------------------

DRIVERS = [f"d{number:02d}" for number in range(1, 15)]
MANUFACTURERS = dict.fromkeys(DRIVERS[:4], "Toyota")
MANUFACTURERS |= dict.fromkeys(DRIVERS[4:8], "Hyundai")
MANUFACTURERS |= dict.fromkeys(DRIVERS[8:12], "Ford")
MANUFACTURERS |= {"d13": None, "d14": "Toyota"}  # d13: no manufacturer

# (event, date, surface, rally key, drivers, shakedown, road order, labels)
PLAN = [
    (1, "2021-01-21", "tarmac", "mc", None, True, True, True),
    (2, "2021-03-04", "snow", "se", None, True, True, True),
    (3, "2021-04-22", "gravel", "pt", None, True, True, True),
    (4, "2021-05-20", "gravel", None, None, True, True, True),  # no rally key
    (5, "2021-06-10", "tarmac", "it", DRIVERS[:6], True, True, True),  # same-day pair, with 6
    (6, "2021-06-10", "gravel", "ke", DRIVERS[6:], True, True, True),
    (7, "2021-09-09", None, "fi", None, True, True, True),  # no surface
    (8, "2021-10-14", "gravel", "gb", None, True, True, True),
    (9, "2022-01-20", "tarmac", "mc", None, True, True, True),  # new era
    (10, "2022-02-24", "snow", "se", None, True, True, True),
    (11, "2022-04-07", "gravel", "pt", None, True, True, True),
    (12, "2022-05-12", "gravel", "ke", None, True, True, True),
    (13, "2022-06-09", "tarmac", "it", None, True, True, True),
    (14, "2022-07-21", "gravel", "fi", None, False, True, True),  # no shakedown
    (15, "2022-08-04", "gravel", "gb", None, True, False, True),  # no road order
    (16, "2022-09-15", "tarmac", "mc", None, True, True, True),
    (17, "2022-10-13", "gravel", "pt", None, True, True, False),  # the live event
]


def synthetic_cars(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    events = []
    for event, date, surface, rally, drivers, shakedown, road, labelled in PLAN:
        pool = drivers or list(rng.choice(DRIVERS, size=9, replace=False))
        order = list(rng.permutation(pool))
        n_classified = int(rng.integers(4, len(order) + 1))
        ranks: dict[str, int | None] = {
            driver: (rank + 1 if rank < n_classified else None) for rank, driver in enumerate(order)
        }
        per = {}
        for number, driver in enumerate(order):
            per[driver] = {
                "mfr": MANUFACTURERS[driver],
                "out": float(ranks[driver] is None or rng.random() < 0.2),
                "pace": None if rng.random() < 0.25 else round(float(rng.exponential(2.0)), 3),
                "shake": int(100_000 + rng.integers(0, 6_000))
                if shakedown and number != 3
                else None,
                "road": number + 1 if road and number != 5 else None,
                "entry": int(rng.integers(1, 40)) if number != 4 else None,
                "driver_id": (500 if event >= 9 and driver == "d03" else 0)
                + DRIVERS.index(driver)
                + 1,
            }
        events.append(
            rows(event, date, ranks, per, surface=surface, rally=rally, labelled=labelled)
        )
    # Two drivers of one event share one shakedown time (a tie).
    cars = make_cars(*events)
    return cars


def event_ids(cars: pd.DataFrame) -> list[int]:
    return list(dict.fromkeys(cars.sort_values(["start_date", "event_id"])["event_id"]))


@pytest.fixture(scope="module")
def cars() -> pd.DataFrame:
    return synthetic_cars()


@pytest.fixture(scope="module")
def base_features(cars: pd.DataFrame) -> pd.DataFrame:
    return build_features(cars)


# ---------------------------------------------------------------------------------------------
# Scrambling labels and outcomes (the leakage harness)
# ---------------------------------------------------------------------------------------------


def scramble(cars: pd.DataFrame, event: int, seed: int = 0) -> pd.DataFrame:
    """The table with the labels and outcomes of one event replaced by different valid ones."""
    rng = np.random.default_rng(seed)
    out = cars.copy()
    mask = (out["event_id"] == event).to_numpy()
    n = int(mask.sum())
    flags = rng.random(n) < 0.6
    flags[0] = True
    flags[-1] = False if n > 1 else flags[-1]
    ranks = np.full(n, np.nan)
    ranks[flags] = rng.permutation(int(flags.sum())) + 1
    out["classified"] = out["classified"].astype(object)
    out.loc[mask, "classified"] = pd.array(flags, dtype="boolean").astype(object)
    out.loc[mask, "classified_rank"] = pd.array(ranks, dtype="Int64")
    out.loc[mask, "final_rank"] = rng.permutation(n) + 1
    out.loc[mask, "points"] = rng.integers(0, 40, size=n)
    out.loc[mask, "ever_out"] = (rng.random(n) < 0.5).astype(float)
    out.loc[mask, "pace_pct"] = np.where(rng.random(n) < 0.3, np.nan, rng.exponential(3.0, n))
    out.loc[mask, "pace_stages"] = rng.integers(0, 12, size=n)
    return out


def labels_missing(cars: pd.DataFrame, event: int) -> pd.DataFrame:
    """The table with the labels and outcomes of one event set to missing."""
    out = cars.copy()
    mask = (out["event_id"] == event).to_numpy()
    out["classified"] = out["classified"].astype(object)
    for column in LABEL_AND_OUTCOME_COLUMNS:
        out.loc[mask, column] = pd.NA if column in ("classified",) else np.nan
    return out


def assert_same(actual: pd.DataFrame, expected: pd.DataFrame, rule: str) -> None:
    try:
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    except AssertionError as error:
        raise AssertionError(f"{rule}: {error}") from error


def assert_no_leakage(builder: Callable[[pd.DataFrame], pd.DataFrame], cars: pd.DataFrame) -> None:
    """Features of event N (and all earlier or same-day events) must not depend on N's labels.

    L1: scrambling the labels and outcomes of N changes nothing on or before N's date; same-day
    events are included, so they cannot see each other either. L2: dropping every later date
    changes nothing. L3: setting N's labels and outcomes to missing changes nothing.
    """
    base = builder(cars)
    for event in event_ids(cars):
        date = cars.loc[cars["event_id"] == event, "start_date"].iloc[0]
        upto = cars["start_date"] <= date
        assert_same(builder(scramble(cars, event)).loc[upto], base.loc[upto], f"L1 (event {event})")
        assert_same(builder(cars.loc[upto]), base.loc[upto], f"L2 (event {event})")
        assert_same(
            builder(labels_missing(cars, event)).loc[upto], base.loc[upto], f"L3 (event {event})"
        )


# ---------------------------------------------------------------------------------------------
# FeatureConfig, columns and validation
# ---------------------------------------------------------------------------------------------


def test_default_columns_and_order() -> None:
    assert list(FEATURE_GROUPS) == [
        "championship",
        "entry_list",
        "driver_form",
        "pace_form",
        "team_form",
        "surface_form",
        "event_history",
        "road_position",
        "shakedown",
        "retirement_rate",
    ]
    assert BASE_GROUP == "championship"
    assert feature_columns() == [
        "champ_rank_pct",
        "champ_points_share",
        "champ_prev_points_share",
        "entry_list_pct",
        "driver_result_mean_3",
        "driver_result_mean_10",
        "driver_points_mean_3",
        "driver_points_mean_10",
        "driver_prior_events",
        "driver_pace_mean_3",
        "driver_pace_mean_10",
        "team_result_mean",
        "team_points_mean",
        "team_pace_mean",
        "surface_prior_events",
        "surface_delta_shrunk",
        "rally_prior_events",
        "rally_delta_shrunk",
        "road_position_pct",
        "road_missing",
        "road_position_gravel",
        "shakedown_rank_pct",
        "shakedown_gap_pct",
        "shakedown_missing",
        "driver_out_rate_shrunk",
        "team_out_rate_shrunk",
    ]
    assert len(feature_columns()) == 26


def test_config_enabled_groups_keep_the_fixed_order() -> None:
    config = FeatureConfig(groups=["shakedown", "championship"], form_windows=[2])  # type: ignore[arg-type]
    assert config.groups == ("shakedown", "championship")
    assert config.form_windows == (2,)
    assert config.enabled_groups == ["championship", "shakedown"]
    assert feature_columns(config) == [
        "champ_rank_pct",
        "champ_points_share",
        "champ_prev_points_share",
        "shakedown_rank_pct",
        "shakedown_gap_pct",
        "shakedown_missing",
    ]
    assert group_columns("driver_form", FeatureConfig(form_windows=(2, 4))) == [
        "driver_result_mean_2",
        "driver_result_mean_4",
        "driver_points_mean_2",
        "driver_points_mean_4",
        "driver_prior_events",
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"groups": ()}, "at least one"),
        ({"groups": ("nope",)}, "Unknown feature groups"),
        ({"groups": ("shakedown", "shakedown")}, "only once"),
        ({"form_windows": ()}, "form_windows"),
        ({"form_windows": (0,)}, "form_windows"),
        ({"form_windows": (True,)}, "form_windows"),
        ({"form_windows": (2.5,)}, "form_windows"),
        ({"form_windows": (3, 3)}, "duplicate"),
        ({"team_window": 0}, "team_window"),
        ({"team_window": True}, "team_window"),
        ({"surface_shrinkage": -1.0}, "surface_shrinkage"),
        ({"rally_shrinkage": float("inf")}, "rally_shrinkage"),
        ({"retirement_shrinkage": float("nan")}, "retirement_shrinkage"),
        ({"retirement_shrinkage": True}, "retirement_shrinkage"),
        ({"surface_shrinkage": "5"}, "surface_shrinkage"),
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FeatureConfig(**kwargs)  # type: ignore[arg-type]


def test_config_accepts_zero_shrinkage_and_integers() -> None:
    config = FeatureConfig(surface_shrinkage=0, rally_shrinkage=0.0, retirement_shrinkage=0)
    assert config.surface_shrinkage == 0


def test_group_columns_rejects_unknown_group() -> None:
    with pytest.raises(ValueError, match="Unknown feature group"):
        group_columns("nope", FeatureConfig())


def test_build_rejects_invalid_input(cars: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="required columns"):
        build_features(cars.drop(columns=["surface"]))
    with pytest.raises(ValueError, match="required columns"):
        build_features(cars.drop(columns=["best_shakedown_ms"]))
    with pytest.raises(ValueError, match="empty data"):
        build_features(cars.iloc[:0])
    for column in ("classified", "classified_rank", "final_rank", "points"):
        with pytest.raises(ValueError, match=f"lacks .*{column}"):
            build_features(cars.drop(columns=[column]))
    with pytest.raises(ValueError, match=r"lacks \['classified', 'classified_rank', 'points'\]"):
        build_features(cars.drop(columns=[*LABEL_AND_OUTCOME_COLUMNS]).assign(final_rank=1))
    with pytest.raises(ValueError, match="missing values"):
        build_features(cars.assign(start_date=cars["start_date"].mask(cars.index == 3)))
    duplicate_entry = pd.concat([cars, cars.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="entry_id"):
        build_features(duplicate_entry)
    duplicate_driver = pd.concat([cars, cars.iloc[[0]].assign(entry_id=999_999)], ignore_index=True)
    with pytest.raises(ValueError, match="driver_key"):
        build_features(duplicate_driver)
    two_dates = cars.copy()
    two_dates.loc[0, "start_date"] = pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError, match="one season and one start_date"):
        build_features(two_dates)


def test_build_rejects_a_driver_in_two_events_on_one_date() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}), rows(2, "2021-01-10", {"a": 1, "c": 2})
    )
    with pytest.raises(ValueError, match="only one event per start_date"):
        build_features(table)


def test_build_rejects_a_group_with_the_wrong_columns(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        FEATURE_GROUPS,
        "entry_list",
        lambda frame, config: pd.DataFrame({"other": 1.0}, index=frame.index),
    )
    with pytest.raises(ValueError, match="entry_list"):
        build_features(cars, FeatureConfig(groups=("entry_list",)))


def test_with_features_drops_context_and_outcomes_and_keeps_order(cars: pd.DataFrame) -> None:
    shuffled = cars.sample(frac=1, random_state=3)
    result = with_features(shuffled)
    features = build_features(shuffled)
    dropped = {*CONTEXT_COLUMNS, *OUTCOME_COLUMNS}
    assert list(result.columns) == [
        *(c for c in shuffled.columns if c not in dropped),
        *feature_columns(),
    ]
    assert result.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(result[feature_columns()], features)
    pd.testing.assert_frame_equal(result[list(MODE_A_COLUMNS)], shuffled[list(MODE_A_COLUMNS)])
    with pytest.raises(ValueError, match="already contains feature columns"):
        with_features(result.assign(**{"champ_rank_pct": 0.0, **{c: 1 for c in CONTEXT_COLUMNS}}))


def test_with_features_without_optional_columns(cars: pd.DataFrame) -> None:
    live = cars.drop(columns=[*LABEL_AND_OUTCOME_COLUMNS])
    result = with_features(live)
    assert not set(result.columns) & {*CONTEXT_COLUMNS, *OUTCOME_COLUMNS}
    assert list(result.columns[-26:]) == feature_columns()


def test_output_is_float64_with_the_input_index(cars: pd.DataFrame) -> None:
    table = cars.set_axis(np.arange(len(cars)) * 10 + 5)
    features = build_features(table)
    assert features.index.equals(table.index)
    assert list(features.columns) == feature_columns()
    assert (features.dtypes == "float64").all()


def test_a_duplicate_index_is_fine() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}), rows(2, "2021-02-10", {"a": 2, "b": 1})
    )
    table.index = [0, 0, 1, 1]
    features = build_features(table)
    assert features.index.equals(table.index)
    assert features["driver_prior_events"].tolist() == [0.0, 0.0, 1.0, 1.0]


# ---------------------------------------------------------------------------------------------
# Hand-computed group values
# ---------------------------------------------------------------------------------------------


def test_driver_form_windows_skip_missing_results() -> None:
    # a: pct 0, 1, 0, missing (not classified, k = 1), then event 5.
    table = two_driver_events([(1, 2), (2, 1), (1, 2), (None, 1), (2, 1)])
    config = FeatureConfig(groups=("driver_form",))
    first = features_of(table, 1, config).loc["a"]
    assert first["driver_prior_events"] == 0
    assert np.isnan(first["driver_result_mean_3"])
    assert np.isnan(first["driver_points_mean_3"])

    last = features_of(table, 5, config).loc["a"]
    assert last["driver_prior_events"] == 4
    assert last["driver_result_mean_3"] == pytest.approx(0.5)  # events 2, 3, 4: 1, 0, missing
    assert last["driver_result_mean_10"] == pytest.approx(1 / 3)  # events 1-4: 0, 1, 0, missing
    assert last["driver_points_mean_3"] == pytest.approx((18 + 25 + 0) / 3)
    assert last["driver_points_mean_10"] == pytest.approx((25 + 18 + 25 + 0) / 4)


def test_driver_result_is_missing_when_the_window_holds_no_result() -> None:
    table = two_driver_events([(None, 1), (None, 1), (1, 2)])
    value = features_of(table, 3, FeatureConfig(groups=("driver_form",))).loc["a"]
    assert np.isnan(value["driver_result_mean_3"])
    assert value["driver_points_mean_3"] == 0
    assert value["driver_prior_events"] == 2


def test_result_pct_with_one_classified_car_is_zero() -> None:
    # Event 1 has a single classified car (k = 1): its pct is 0.0, not NaN.
    table = two_driver_events([(1, None), (1, 2)])
    value = features_of(table, 2, FeatureConfig(groups=("driver_form",)))
    assert value.loc["a", "driver_result_mean_3"] == 0.0
    assert np.isnan(value.loc["b", "driver_result_mean_3"])


def test_driver_form_links_a_renumbered_driver_by_key() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}),
        rows(2, "2022-01-10", {"a": 2, "b": 1}, per={"a": {"driver_id": 77}}),
    )
    value = features_of(table, 2, FeatureConfig(groups=("driver_form",))).loc["a"]
    assert value["driver_prior_events"] == 1
    assert value["driver_result_mean_3"] == 0.0


def test_driver_form_runs_across_eras() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}), rows(2, "2022-01-10", {"a": 2, "b": 1})
    )
    assert (
        features_of(table, 2, FeatureConfig(groups=("driver_form",))).loc["a"][
            "driver_result_mean_3"
        ]
        == 0.0
    )


def test_pace_form_skips_missing_pace() -> None:
    paces = [2.0, None, 4.0, 10.0]
    table = make_cars(
        *(
            rows(number, f"2021-{number:02d}-10", {"a": 1, "b": 2}, per={"a": {"pace": pace}})
            for number, pace in enumerate([*paces, 1.0], start=1)
        )
    )
    config = FeatureConfig(groups=("pace_form",), form_windows=(3, 10))
    assert np.isnan(features_of(table, 1, config).loc["a", "driver_pace_mean_3"])
    assert features_of(table, 2, config).loc["a", "driver_pace_mean_3"] == 2.0
    assert features_of(table, 4, config).loc["a", "driver_pace_mean_3"] == 3.0  # 2.0, missing, 4.0
    assert features_of(table, 5, config).loc["a", "driver_pace_mean_3"] == pytest.approx(7.0)
    assert features_of(table, 5, config).loc["a", "driver_pace_mean_10"] == pytest.approx(16 / 3)
    assert np.isnan(features_of(table, 3, config).loc["b", "driver_pace_mean_3"])


def _team_table() -> pd.DataFrame:
    """Toyota has a and c, Hyundai has b; ranks per event (a, b, c)."""
    per = {"b": {"mfr": "Hyundai"}, "c": {"mfr": "Toyota"}}
    return make_cars(
        rows(
            1,
            "2021-01-10",
            {"a": 1, "b": 2, "c": 3},
            per,
        ),
        rows(2, "2021-02-10", {"a": 2, "b": 3, "c": 1}, per),
        rows(3, "2021-03-10", {"a": 1, "b": 2, "c": 3}, per),
        rows(4, "2022-01-10", {"a": 1, "b": 2, "c": 3}, per),
        rows(5, "2022-02-10", {"a": 3, "b": 1, "c": 2}, per),
    )


def test_team_form_is_the_mean_of_team_event_means() -> None:
    table = _team_table()
    config = FeatureConfig(groups=("team_form",))
    first = features_of(table, 1, config)
    assert first.isna().all().all()
    # Toyota: event 1 pct (0, 1) -> 0.5, event 2 pct (0.5, 0) -> 0.25; points (25+15)/2, (18+25)/2.
    third = features_of(table, 3, config).loc["a"]
    assert third["team_result_mean"] == pytest.approx(0.375)
    assert third["team_points_mean"] == pytest.approx((20 + 21.5) / 2)
    # Every car of the team gets the same value; Hyundai: pct 0.5 and 1.0, points 18 and 15.
    assert features_of(table, 3, config).loc["c", "team_result_mean"] == pytest.approx(0.375)
    assert features_of(table, 3, config).loc["b", "team_result_mean"] == pytest.approx(0.75)
    assert features_of(table, 3, config).loc["b", "team_points_mean"] == pytest.approx(16.5)


def test_team_form_window_and_pace() -> None:
    per = {"c": {"mfr": "Toyota", "pace": 5.0}, "a": {"pace": 1.0}}
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "c": 2}, per),
        rows(2, "2021-02-10", {"a": 1, "c": 2}, {"a": {"pace": 2.0}, "c": {"pace": None}}),
        rows(3, "2021-03-10", {"a": 2, "c": 1}),
    )
    one = features_of(table, 3, FeatureConfig(groups=("team_form",), team_window=1)).loc["a"]
    assert one["team_pace_mean"] == pytest.approx(2.0)  # event 2 only: mean(2.0, missing)
    assert one["team_result_mean"] == pytest.approx(0.5)
    two = features_of(table, 3, FeatureConfig(groups=("team_form",), team_window=2)).loc["a"]
    assert two["team_pace_mean"] == pytest.approx((3.0 + 2.0) / 2)  # mean(1, 5) and mean(2)


def test_team_form_resets_at_each_era() -> None:
    table = _team_table()
    config = FeatureConfig(groups=("team_form",))
    # Event 4 is the first of the 2022 era: no history, although Toyota has three events before.
    assert features_of(table, 4, config).isna().all().all()
    # Event 5 sees event 4 only.
    value = features_of(table, 5, config).loc["a"]
    assert value["team_result_mean"] == pytest.approx(0.5)
    assert value["team_points_mean"] == pytest.approx(20.0)


def test_team_form_missing_without_manufacturer() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}, per={"b": {"mfr": None}}),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per={"b": {"mfr": None}}),
    )
    features = features_of(table, 2, FeatureConfig(groups=("team_form",)))
    assert features.loc["a", ["team_result_mean", "team_points_mean"]].notna().all()
    assert features.loc["b"].isna().all()


def test_team_form_aggregates_same_day_events_into_one_team_event() -> None:
    # Events 1 and 2 are on the same date and both have Toyota cars: a team-event of two cars.
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}),
        rows(2, "2021-01-10", {"c": 1, "d": 2}),
        rows(3, "2021-02-10", {"a": 1, "c": 2}),
    )
    config = FeatureConfig(groups=("team_form",))
    assert features_of(table, 2, config).isna().all().all()
    assert features_of(table, 3, config)["team_result_mean"].iloc[0] == pytest.approx(0.5)


def test_surface_form_shrinks_the_surface_delta() -> None:
    # a: gravel pct 0, gravel 1, tarmac 0, then gravel; b is always the other car.
    surfaces = ["gravel", "gravel", "tarmac", "gravel", "snow"]
    ranks = [(1, 2), (2, 1), (1, 2), (1, 2), (1, 2)]
    table = make_cars(
        *(
            rows(number, f"2021-{number:02d}-10", {"a": a, "b": b}, surface=surface)
            for number, ((a, b), surface) in enumerate(zip(ranks, surfaces, strict=True), start=1)
        )
    )
    config = FeatureConfig(groups=("surface_form",), surface_shrinkage=5.0)
    first = features_of(table, 1, config).loc["a"]
    assert first["surface_prior_events"] == 0 and first["surface_delta_shrunk"] == 0.0
    # Event 4: n = 2, surface mean 0.5, overall mean (0 + 1 + 0) / 3.
    fourth = features_of(table, 4, config).loc["a"]
    assert fourth["surface_prior_events"] == 2
    assert fourth["surface_delta_shrunk"] == pytest.approx(2 / 7 * (0.5 - 1 / 3))
    # A new surface (snow) has no history on it.
    last = features_of(table, 5, config).loc["a"]
    assert last["surface_prior_events"] == 0 and last["surface_delta_shrunk"] == 0.0
    # The shrinkage changes the weight only.
    weak = features_of(table, 4, FeatureConfig(groups=("surface_form",), surface_shrinkage=0.0))
    assert weak.loc["a", "surface_delta_shrunk"] == pytest.approx(0.5 - 1 / 3)
    # b was always the other car: its gravel results are 1, 0 and tarmac 1.
    assert features_of(table, 4, config).loc["b", "surface_delta_shrunk"] == pytest.approx(
        2 / 7 * (0.5 - 2 / 3)
    )


def test_surface_form_counts_only_events_with_a_result_and_a_surface() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": None, "b": 1}, surface="gravel"),  # a not classified
        rows(2, "2021-02-10", {"a": 1, "b": 2}, surface=None),  # no surface
        rows(3, "2021-03-10", {"a": 1, "b": 2}, surface="gravel"),
        rows(4, "2021-04-10", {"a": 1, "b": 2}, surface=None),
    )
    config = FeatureConfig(groups=("surface_form",))
    third = features_of(table, 3, config).loc["a"]
    assert third["surface_prior_events"] == 0 and third["surface_delta_shrunk"] == 0.0
    fourth = features_of(table, 4, config).loc["a"]
    assert fourth["surface_prior_events"] == 0 and fourth["surface_delta_shrunk"] == 0.0
    assert features_of(table, 4, config).loc["b", "surface_prior_events"] == 0  # no surface at 4


def test_event_history_uses_the_rally_key_and_its_shrinkage() -> None:
    rallies = ["mc", "se", "mc", None, "mc"]
    ranks = [(1, 2), (2, 1), (2, 1), (1, 2), (1, 2)]
    table = make_cars(
        *(
            rows(number, f"2021-{number:02d}-10", {"a": a, "b": b}, rally=rally)
            for number, ((a, b), rally) in enumerate(zip(ranks, rallies, strict=True), start=1)
        )
    )
    config = FeatureConfig(groups=("event_history",), rally_shrinkage=3.0)
    third = features_of(table, 3, config).loc["a"]  # mc before: event 1 (pct 0); overall 0, 1
    assert third["rally_prior_events"] == 1
    assert third["rally_delta_shrunk"] == pytest.approx(1 / 4 * (0.0 - 0.5))
    fifth = features_of(table, 5, config).loc["a"]  # mc: pct 0 and 1; overall 0, 1, 1, 0
    assert fifth["rally_prior_events"] == 2
    assert fifth["rally_delta_shrunk"] == pytest.approx(2 / 5 * (0.5 - 0.5))
    # No key: n = 0 and a delta of exactly 0.0.
    fourth = features_of(table, 4, config).loc["a"]
    assert fourth["rally_prior_events"] == 0 and fourth["rally_delta_shrunk"] == 0.0


def test_road_position_pct_gravel_and_missing() -> None:
    table = make_cars(
        rows(
            1,
            "2021-01-10",
            {"a": 1, "b": 2, "c": 3, "d": 4},
            surface="gravel",
            per={"a": {"road": 1}, "b": {"road": 3}, "c": {"road": 2}},
        ),
        rows(
            2,
            "2021-02-10",
            {"a": 1, "b": 2},
            surface="tarmac",
            per={"a": {"road": 2}, "b": {"road": 1}},
        ),
        rows(3, "2021-03-10", {"a": 1, "b": 2}, surface="gravel", per={"a": {"road": 1}}),
        rows(
            4,
            "2021-04-10",
            {"a": 1, "b": 2},
            surface=None,
            per={"a": {"road": 1}, "b": {"road": 2}},
        ),
        rows(5, "2021-05-10", {"a": 1, "b": 2}),
        rows(6, "2021-06-10", {"a": 1, "b": 2}, surface="tarmac"),
        rows(7, "2021-07-10", {"a": 1, "b": 2}, surface=None),
        rows(8, "2021-08-10", {"a": 1, "b": 2}, surface="tarmac", per={"a": {"road": 1}}),
    )
    config = FeatureConfig(groups=("road_position",))
    first = features_of(table, 1, config)
    assert first["road_position_pct"].iloc[:3].tolist() == [0.0, 1.0, 0.5]
    assert np.isnan(first.loc["d", "road_position_pct"])
    assert first["road_missing"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert first.loc["b", "road_position_gravel"] == 1.0
    assert np.isnan(first.loc["d", "road_position_gravel"])
    second = features_of(table, 2, config)  # tarmac: gravel column is 0.0 where a pct exists
    assert second["road_position_pct"].tolist() == [1.0, 0.0]
    assert second["road_position_gravel"].tolist() == [0.0, 0.0]
    third = features_of(table, 3, config)  # one car with a road order: pct 0.0 (m == 1)
    assert third.loc["a", "road_position_pct"] == 0.0
    assert third.loc["a", "road_position_gravel"] == 0.0
    assert np.isnan(third.loc["b", "road_position_gravel"])
    fourth = features_of(table, 4, config)  # missing surface: not gravel
    assert fourth["road_position_gravel"].tolist() == [0.0, 0.0]
    fifth = features_of(table, 5, config)  # nobody has a road order
    assert fifth["road_position_pct"].isna().all()
    assert fifth["road_missing"].tolist() == [1.0, 1.0]
    assert fifth["road_position_gravel"].isna().all()  # gravel without a road position: unknown
    # Not gravel (tarmac or an unknown surface): 0.0 also without a road position.
    sixth = features_of(table, 6, config)
    assert sixth["road_position_pct"].isna().all()
    assert sixth["road_position_gravel"].tolist() == [0.0, 0.0]
    seventh = features_of(table, 7, config)
    assert seventh["road_position_pct"].isna().all()
    assert seventh["road_position_gravel"].tolist() == [0.0, 0.0]
    eighth = features_of(table, 8, config)  # one car with a road order on tarmac, one without
    assert eighth.loc["a", "road_position_pct"] == 0.0
    assert np.isnan(eighth.loc["b", "road_position_pct"])
    assert eighth["road_position_gravel"].tolist() == [0.0, 0.0]


def test_shakedown_rank_ties_and_gap_cap() -> None:
    table = make_cars(
        rows(
            1,
            "2021-01-10",
            {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5},
            per={
                "a": {"shake": 100_000},
                "b": {"shake": 100_000},
                "c": {"shake": 101_000},
                "d": {"shake": 150_000},
            },
        ),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per={"a": {"shake": 90_000}}),
        rows(3, "2021-03-10", {"a": 1, "b": 2}),
    )
    config = FeatureConfig(groups=("shakedown",))
    first = features_of(table, 1, config)
    # Ranks (ties min) 1, 1, 3, 4 among the four cars with a time: pct 0, 0, 2/3, 1.
    assert first["shakedown_rank_pct"].iloc[:4].tolist() == pytest.approx([0, 0, 2 / 3, 1])
    assert first["shakedown_gap_pct"].iloc[:4].tolist() == pytest.approx([0.0, 0.0, 1.0, 5.0])
    assert first["shakedown_missing"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]
    assert first.loc["e", ["shakedown_rank_pct", "shakedown_gap_pct"]].isna().all()
    second = features_of(table, 2, config)  # a single time: pct 0.0, gap 0.0
    assert second.loc["a", "shakedown_rank_pct"] == 0.0
    assert second.loc["a", "shakedown_gap_pct"] == 0.0
    assert second.loc["b", "shakedown_missing"] == 1.0
    third = features_of(table, 3, config)  # no shakedown at all
    assert third[["shakedown_rank_pct", "shakedown_gap_pct"]].isna().all().all()
    assert third["shakedown_missing"].tolist() == [1.0, 1.0]


def test_entry_list_pct() -> None:
    table = make_cars(
        rows(
            1,
            "2021-01-10",
            {"a": 1, "b": 2, "c": 3, "d": 4},
            per={"a": {"entry": 1}, "b": {"entry": 3}, "c": {"entry": 2}},
        ),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per={"a": {"entry": 5}}),
        rows(3, "2021-03-10", {"a": 1, "b": 2}, per={"a": {"entry": 5}, "b": {"entry": 5}}),
    )
    config = FeatureConfig(groups=("entry_list",))
    first = features_of(table, 1, config)["entry_list_pct"]
    assert first.iloc[:3].tolist() == [0.0, 1.0, 0.5]
    assert np.isnan(first.loc["d"])
    assert features_of(table, 2, config).loc["a", "entry_list_pct"] == 0.0
    assert features_of(table, 3, config)["entry_list_pct"].tolist() == [0.0, 0.0]


def test_retirement_rate_shrinks_towards_the_pooled_rate() -> None:
    # Cars out: event 1 a, event 2 nobody; pooled rate before event 3: 1 out of 4 cars.
    per_team = {"b": {"mfr": "Hyundai"}}
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}, per_team | {"a": {"out": 1.0}}),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per_team),
        rows(3, "2021-03-10", {"a": 1, "b": 2}, per_team),
    )
    config = FeatureConfig(groups=("retirement_rate",), retirement_shrinkage=10.0)
    first = features_of(table, 1, config)
    assert first.isna().all().all()  # no earlier event: the pooled rate is undefined
    second = features_of(table, 2, config)  # pooled 1/2; a: 1 out in 1 car; b: 0 in 1
    assert second.loc["a", "driver_out_rate_shrunk"] == pytest.approx((1 + 5) / 11)
    assert second.loc["b", "driver_out_rate_shrunk"] == pytest.approx(5 / 11)
    third = features_of(table, 3, config)  # pooled 1/4
    assert third.loc["a", "driver_out_rate_shrunk"] == pytest.approx((1 + 2.5) / 12)
    assert third.loc["b", "driver_out_rate_shrunk"] == pytest.approx(2.5 / 12)
    assert third.loc["a", "team_out_rate_shrunk"] == pytest.approx((1 + 2.5) / 12)
    assert third.loc["b", "team_out_rate_shrunk"] == pytest.approx(2.5 / 12)


def test_retirement_rate_without_history_is_the_pooled_rate_even_without_shrinkage() -> None:
    # k = 0 and no earlier outcome of the driver (or of the team): 0 / 0 is replaced by the pooled
    # rate. Driver c debuts for Ford in event 2; the pooled rate before it is 1 out of 2 cars.
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}, per={"a": {"out": 1.0}}),
        rows(2, "2021-02-10", {"a": 1, "b": 2, "c": 3}, per={"c": {"mfr": "Ford"}}),
    )
    features = features_of(
        table, 2, FeatureConfig(groups=("retirement_rate",), retirement_shrinkage=0.0)
    )
    assert features.loc["c", "driver_out_rate_shrunk"] == pytest.approx(0.5)
    assert features.loc["c", "team_out_rate_shrunk"] == pytest.approx(0.5)
    # With history the rate is the driver's own (the team's own) rate.
    assert features.loc["a", "driver_out_rate_shrunk"] == pytest.approx(1.0)
    assert features.loc["b", "driver_out_rate_shrunk"] == pytest.approx(0.0)
    assert features.loc["a", "team_out_rate_shrunk"] == pytest.approx(0.5)  # Toyota: a out, b not


def test_retirement_rate_team_pools_cars_and_resets_per_era() -> None:
    # Toyota: event 1 has a (out) and c; event 2 has a only. Hyundai b. Event 3 is a new era.
    table = make_cars(
        rows(
            1,
            "2021-01-10",
            {"a": 1, "b": 2, "c": 3},
            per={"b": {"mfr": "Hyundai"}, "a": {"out": 1.0}},
        ),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per={"b": {"mfr": "Hyundai"}}),
        rows(3, "2021-03-10", {"a": 1, "b": 2, "c": 3}, per={"b": {"mfr": "Hyundai"}}),
        rows(4, "2022-01-10", {"a": 1, "b": 2}, per={"b": {"mfr": "Hyundai"}}),
        rows(5, "2022-02-10", {"a": 1, "b": 2}, per={"b": {"mfr": "Hyundai"}}),
    )
    config = FeatureConfig(groups=("retirement_rate",), retirement_shrinkage=2.0)
    third = features_of(table, 3, config)
    pooled = 1 / 5  # five cars before event 3, one out
    # Toyota cars before event 3: a, c, a (one out in three cars).
    assert third.loc["a", "team_out_rate_shrunk"] == pytest.approx((1 + 2 * pooled) / 5)
    # Driver a: two events, one out.
    assert third.loc["a", "driver_out_rate_shrunk"] == pytest.approx((1 + 2 * pooled) / 4)
    # In the new era the team has no history: only the pooled rate (shrunk to itself); the driver
    # still has all of his own events.
    fourth = features_of(table, 4, config)
    pooled_four = 1 / 8
    assert fourth.loc["a", "team_out_rate_shrunk"] == pytest.approx(pooled_four)
    assert fourth.loc["a", "driver_out_rate_shrunk"] == pytest.approx((1 + 2 * pooled_four) / 5)


def test_retirement_rate_missing_without_manufacturer_and_without_outcomes() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}, per={"b": {"mfr": None}}),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, per={"b": {"mfr": None}}),
    )
    features = features_of(table, 2, FeatureConfig(groups=("retirement_rate",)))
    assert features.loc["b", "driver_out_rate_shrunk"] == pytest.approx(0.0)
    assert np.isnan(features.loc["b", "team_out_rate_shrunk"])
    # Without outcome columns every pooled rate is undefined.
    live = table.drop(columns=[*LABEL_AND_OUTCOME_COLUMNS])
    assert build_features(live, FeatureConfig(groups=("retirement_rate",))).isna().all().all()


def test_championship_points_shares_and_rank() -> None:
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}),
        rows(2, "2021-02-10", {"a": 2, "b": 1}),
        rows(3, "2022-01-10", {"a": 1, "b": 2}),
        rows(4, "2022-02-10", {"a": 2, "b": 1, "c": 3}),
    )
    config = FeatureConfig(groups=("championship",))
    first = features_of(table, 1, config)  # nobody has points: shares 0.0, ties by driver_id
    assert first["champ_points_share"].tolist() == [0.0, 0.0]
    assert first["champ_prev_points_share"].tolist() == [0.0, 0.0]
    assert first["champ_rank_pct"].tolist() == [0.0, 1.0]
    third = features_of(table, 3, config)  # new season: this season 0, last season 43 each
    assert third["champ_points_share"].tolist() == [0.0, 0.0]
    assert third["champ_prev_points_share"].tolist() == [1.0, 1.0]
    fourth = features_of(table, 4, config)  # a 25, b 18; last season equal; c a debutant
    assert fourth["champ_points_share"].tolist() == pytest.approx([1.0, 18 / 25, 0.0])
    assert fourth["champ_prev_points_share"].tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert fourth["champ_rank_pct"].tolist() == [0.0, 0.5, 1.0]


def test_championship_rank_pct_equals_the_baseline_rank(cars: pd.DataFrame) -> None:
    features = build_features(cars, FeatureConfig(groups=("championship",)))
    for event, event_cars in cars.groupby("event_id"):
        baseline = ChampionshipBaseline().fit(
            cars[["season", "start_date", "driver_key", "points"]]
        )
        rank = baseline.predict(event_cars)
        expected = (rank - 1) / (len(event_cars) - 1)
        pd.testing.assert_series_equal(
            features.loc[event_cars.index, "champ_rank_pct"],
            expected.astype("float64"),
            check_names=False,
            obj=f"event {event}",
        )


def test_championship_of_a_single_car_event() -> None:
    table = make_cars(rows(1, "2021-01-10", {"a": 1}), rows(2, "2021-02-10", {"a": 1}))
    features = build_features(table, FeatureConfig(groups=("championship",)))
    assert features["champ_rank_pct"].tolist() == [0.0, 0.0]
    assert features["champ_points_share"].tolist() == [0.0, 1.0]


def test_missing_labels_of_earlier_events_count_as_unknown() -> None:
    # Event 2 has no labels at all (and event 3 is later): driver_prior_events still counts it.
    table = make_cars(
        rows(1, "2021-01-10", {"a": 1, "b": 2}),
        rows(2, "2021-02-10", {"a": 1, "b": 2}, labelled=False),
        rows(3, "2021-03-10", {"a": 1, "b": 2}, labelled=False),
    )
    value = features_of(table, 3, FeatureConfig(groups=("driver_form", "championship"))).loc["a"]
    assert value["driver_prior_events"] == 2
    assert value["driver_result_mean_3"] == 0.0
    assert value["champ_points_share"] == 1.0


def test_a_live_only_table_builds_without_label_columns() -> None:
    table = make_cars(rows(1, "2021-01-10", {"a": 1, "b": 2, "c": 3}, labelled=False))
    assert set(table.columns).isdisjoint(LABEL_AND_OUTCOME_COLUMNS)
    features = build_features(table)
    assert features["driver_prior_events"].tolist() == [0.0] * 3
    assert features["driver_result_mean_3"].isna().all()
    assert features["champ_points_share"].tolist() == [0.0] * 3
    with_nan = table.assign(**{c: np.nan for c in LABEL_AND_OUTCOME_COLUMNS})
    pd.testing.assert_frame_equal(build_features(with_nan), features)


# ---------------------------------------------------------------------------------------------
# Leakage tests
# ---------------------------------------------------------------------------------------------


def test_the_synthetic_table_has_the_required_cases(cars: pd.DataFrame) -> None:
    assert set(cars["season"]) == {2021, 2022}
    assert set(cars["era"]) == {"wrc", "rally1"}
    assert cars["manufacturer"].isna().any() and cars["manufacturer"].nunique() == 3
    assert cars["surface"].isna().any() and cars["surface"].nunique() == 3
    assert cars["rally_key"].isna().any() and cars["rally_key"].duplicated().any()
    assert cars.groupby("start_date")["event_id"].nunique().max() == 2
    assert (~cars["classified"].dropna().astype(bool)).any()
    live = cars[cars["event_id"] == 17]
    assert live[[*LABEL_AND_OUTCOME_COLUMNS]].isna().all().all()
    by_event = cars.groupby("event_id")
    assert by_event["best_shakedown_ms"].count().min() == 0
    assert by_event["road_order"].count().min() == 0
    assert cars["pace_pct"].isna().any()
    renumbered = cars.groupby("driver_key")["driver_id"].nunique()
    assert renumbered.max() == 2


def test_all_features_are_leakage_free(cars: pd.DataFrame) -> None:
    assert_no_leakage(build_features, cars)


def test_features_are_not_all_missing(base_features: pd.DataFrame) -> None:
    # Guards the harness: identical all-NaN tables would pass the leakage tests trivially.
    assert base_features.notna().mean().min() > 0.0
    assert set(base_features.columns) == set(feature_columns())


def test_scrambling_labels_changes_the_features_of_later_events(cars: pd.DataFrame) -> None:
    config = FeatureConfig()
    base = build_features(cars, config)
    changed = dict.fromkeys(FEATURE_GROUPS, False)
    for event in event_ids(cars)[:-1]:
        date = cars.loc[cars["event_id"] == event, "start_date"].iloc[0]
        later = cars["start_date"] > date
        scrambled = build_features(scramble(cars, event), config)
        for group in FEATURE_GROUPS:
            columns = group_columns(group, config)
            differs = (scrambled.loc[later, columns] != base.loc[later, columns]).to_numpy()
            both_nan = scrambled.loc[later, columns].isna() & base.loc[later, columns].isna()
            if (differs & ~both_nan.to_numpy()).any():
                changed[group] = True
    uses_labels = {
        "championship",
        "driver_form",
        "pace_form",
        "team_form",
        "surface_form",
        "event_history",
        "retirement_rate",
    }
    assert {group for group, flag in changed.items() if flag} == uses_labels


def test_pre_event_groups_ignore_labels_of_every_event(cars: pd.DataFrame) -> None:
    config = FeatureConfig(groups=("entry_list", "road_position", "shakedown"))
    stripped = cars.drop(columns=[*LABEL_AND_OUTCOME_COLUMNS])
    pd.testing.assert_frame_equal(build_features(stripped, config), build_features(cars, config))


def test_same_day_events_do_not_affect_each_other(cars: pd.DataFrame) -> None:
    config = FeatureConfig()
    pair = [5, 6]
    assert cars.loc[cars["event_id"].isin(pair), "start_date"].nunique() == 1
    base = build_features(cars, config)
    for event, other in ((5, 6), (6, 5)):
        scrambled = build_features(scramble(cars, event), config)
        mask = cars["event_id"] == other
        assert_same(scrambled[mask], base[mask], f"same-day event {other}")
    # Both events have Toyota cars: the team form of one never includes the other.
    toyota = cars["manufacturer"] == "Toyota"
    assert {5, 6} <= set(cars.loc[toyota, "event_id"])


def test_a_teammates_outcome_does_not_change_the_team_features(cars: pd.DataFrame) -> None:
    config = FeatureConfig()
    base = build_features(cars, config)
    event = cars[(cars["event_id"] == 8) & (cars["manufacturer"] == "Toyota")]
    assert len(event) >= 2, "the synthetic event needs two cars of one manufacturer"
    altered = cars.copy()
    row = event.index[0]
    altered.loc[row, ["classified_rank", "points", "ever_out", "pace_pct"]] = [1, 99, 1.0, 50.0]
    altered.loc[row, "classified"] = True
    other = event.index[1]
    changed = build_features(altered, config)
    assert_same(changed.loc[[other]], base.loc[[other]], "teammate")
    assert_same(changed.loc[[row]], base.loc[[row]], "own row")


def test_labels_missing_and_dropped_columns_give_the_same_features(cars: pd.DataFrame) -> None:
    live = cars[cars["event_id"] == 17]
    no_labels = live.drop(columns=[*LABEL_AND_OUTCOME_COLUMNS])
    history = cars[cars["event_id"] != 17]
    with_history = pd.concat([history, no_labels], ignore_index=True)
    full = build_features(cars)
    only_columns = build_features(with_history)
    pd.testing.assert_frame_equal(
        only_columns.iloc[-len(live) :].reset_index(drop=True),
        full[cars["event_id"] == 17].reset_index(drop=True),
        check_exact=True,
    )


def test_row_order_does_not_matter_and_the_input_is_not_modified(cars: pd.DataFrame) -> None:
    before = cars.copy(deep=True)
    base = build_features(cars)
    shuffled = cars.sample(frac=1, random_state=11)
    features = build_features(shuffled)
    assert features.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(features.reindex(cars.index), base, check_exact=True)
    pd.testing.assert_frame_equal(cars, before)
    assert cars.index.equals(before.index)


def test_changing_pre_event_columns_changes_only_their_features(
    cars: pd.DataFrame, base_features: pd.DataFrame
) -> None:
    event = 8
    mask = (cars["event_id"] == event).to_numpy()
    altered = cars.copy()
    shake = altered.loc[mask, "best_shakedown_ms"].to_numpy()
    road = altered.loc[mask, "road_order"].to_numpy()
    altered.loc[mask, "best_shakedown_ms"] = pd.array(shake[::-1], dtype="Int64")
    altered.loc[mask, "road_order"] = pd.array(road[::-1], dtype="Int64")
    features = build_features(altered)
    pre_event = [
        *group_columns("shakedown", FeatureConfig()),
        *group_columns("road_position", FeatureConfig()),
    ]
    assert not features.loc[mask, pre_event].equals(base_features.loc[mask, pre_event])
    others = [c for c in feature_columns() if c not in pre_event]
    assert_same(features[others], base_features[others], "other features")
    assert_same(features.loc[~mask], base_features.loc[~mask], "other events")


# ---------------------------------------------------------------------------------------------
# The harness itself: deliberately leaky builders must fail
# ---------------------------------------------------------------------------------------------


def _leaky(
    monkeypatch: pytest.MonkeyPatch,
    group: str,
    columns: Callable[[pd.DataFrame], dict[str, pd.Series]],
) -> None:
    """Replace some columns of one group by a leaky computation."""
    original = FEATURE_GROUPS[group]

    def leaky(frame: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
        result = original(frame, config)
        for name, values in columns(frame).items():
            result[name] = values.reindex(result.index)
        return result

    monkeypatch.setitem(FEATURE_GROUPS, group, leaky)


def test_harness_catches_a_rolling_mean_without_shift(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        ordered = frame.sort_values(["driver_key", "_date_index"], kind="stable")
        mean = ordered.groupby("driver_key")["result_pct"].transform(
            lambda series: series.rolling(3, min_periods=1).mean()
        )
        return {"driver_result_mean_3": mean}

    _leaky(monkeypatch, "driver_form", columns)
    with pytest.raises(AssertionError, match="L1"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_team_form_shifted_on_car_rows(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        # `frame` is sorted by (date, event, entry): the previous row can be a teammate in N.
        mean = frame.groupby(["manufacturer", "era"])["result_pct"].transform(
            lambda series: series.shift(1).rolling(5, min_periods=1).mean()
        )
        return {"team_result_mean": mean}

    _leaky(monkeypatch, "team_form", columns)
    with pytest.raises(AssertionError, match="L1"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_a_global_mean(cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        return {"driver_points_mean_3": frame.groupby("driver_key")["points"].transform("mean")}

    _leaky(monkeypatch, "driver_form", columns)
    with pytest.raises(AssertionError, match="L1|L2"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_a_global_normalisation(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the earlier history is used, but scaled by the size of the whole table: only L2 sees it.
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        ordered = frame.sort_values(["driver_key", "_date_index"], kind="stable")
        mean = ordered.groupby("driver_key")["points"].transform(
            lambda series: series.shift(1).expanding().mean()
        )
        return {"driver_points_mean_3": mean / len(frame)}

    _leaky(monkeypatch, "driver_form", columns)
    with pytest.raises(AssertionError, match="L2"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_a_window_that_includes_the_same_date(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        team = (
            frame.groupby(["manufacturer", "era", "_date_index"])["result_pct"]
            .mean()
            .groupby(level=[0, 1])
            .transform(lambda series: series.expanding().mean())
        )
        keys = pd.MultiIndex.from_frame(frame[["manufacturer", "era", "_date_index"]])
        return {"team_result_mean": pd.Series(team.reindex(keys).to_numpy(), index=frame.index)}

    _leaky(monkeypatch, "team_form", columns)
    with pytest.raises(AssertionError, match="L1"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_team_features_shifted_per_event_instead_of_per_date(
    cars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One team row per event and a shift by event: the second event of a same-day pair sees the
    # first one.
    def columns(frame: pd.DataFrame) -> dict[str, pd.Series]:
        per_event = (
            frame.groupby(["manufacturer", "era", "_date_index", "event_id"], sort=True)[
                "result_pct"
            ]
            .mean()
            .groupby(level=[0, 1])
            .transform(lambda series: series.shift(1).rolling(5, min_periods=1).mean())
        )
        keys = pd.MultiIndex.from_frame(frame[["manufacturer", "era", "_date_index", "event_id"]])
        return {
            "team_result_mean": pd.Series(per_event.reindex(keys).to_numpy(), index=frame.index)
        }

    _leaky(monkeypatch, "team_form", columns)
    with pytest.raises(AssertionError, match="L1"):
        assert_no_leakage(build_features, cars)


def test_harness_catches_a_builder_that_reads_the_labels_of_the_event(
    cars: pd.DataFrame,
) -> None:
    # Whole-builder variant: a builder that peeks at the labels of the event itself.
    def builder(table: pd.DataFrame) -> pd.DataFrame:
        features = build_features(table)
        features["champ_rank_pct"] = table["final_rank"].astype("float64").to_numpy() % 2
        return features

    with pytest.raises(AssertionError, match="L1|L3"):
        assert_no_leakage(builder, cars)
