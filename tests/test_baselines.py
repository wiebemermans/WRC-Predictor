import pandas as pd
import pytest

from wrc_predictor.evaluation.frames import LABEL_COLUMNS
from wrc_predictor.models.baselines import (
    MODE_A_BASELINES,
    MODE_B_BASELINES,
    ChampionshipBaseline,
    CurrentOrderBaseline,
    EntryListBaseline,
    PreviousEditionBaseline,
    ShakedownBaseline,
)

ALL_BASELINES = {**MODE_A_BASELINES, **MODE_B_BASELINES}


def make_frame(
    drivers,
    *,
    event_id=1,
    season=2022,
    start="2022-01-20",
    rally="MON",
    entry_order=None,
    shakedown=None,
    final_rank=None,
    points=None,
    current_position=None,
    index=None,
    keys=None,
):
    """A frame of one event with the columns and dtypes of the spec (plus mode B columns).

    `driver_key` is "driver <id>" unless `keys` (one name per car) says otherwise.
    """
    n = len(drivers)
    frame = pd.DataFrame(
        {
            "season": pd.Series([season] * n, dtype="int64"),
            "round": pd.Series([1] * n, dtype="int64"),
            "event_id": pd.Series([event_id] * n, dtype="int64"),
            "start_date": pd.Series([pd.Timestamp(start)] * n, dtype="datetime64[ms]"),
            "rally_key": pd.Series([rally] * n, dtype="str"),
            "entry_id": pd.Series(range(100, 100 + n), dtype="int64"),
            "driver_id": pd.Series(drivers, dtype="int64"),
            "driver_key": pd.Series(
                [f"driver {d}" for d in drivers] if keys is None else list(keys), dtype="str"
            ),
            "car_number": pd.Series([str(i + 1) for i in range(n)], dtype="str"),
            "entry_list_order": pd.Series(
                range(1, n + 1) if entry_order is None else entry_order, dtype="Int64"
            ),
            "best_shakedown_ms": pd.Series(
                [None] * n if shakedown is None else shakedown, dtype="Int64"
            ),
            "classified": pd.Series([True] * n, dtype="bool"),
            "classified_rank": pd.Series(range(1, n + 1), dtype="Int64"),
            "final_rank": pd.Series(range(1, n + 1) if final_rank is None else final_rank),
            "points": pd.Series([0] * n if points is None else points, dtype="int64"),
            "stage_index": pd.Series([3] * n, dtype="int64"),
            "current_position": pd.Series(
                range(1, n + 1) if current_position is None else current_position, dtype="int64"
            ),
        }
    )
    frame["final_rank"] = frame["final_rank"].astype("int64")
    if index is not None:
        frame.index = index
    return frame


def history(*frames):
    return pd.concat(frames, ignore_index=True)


def rank_order(predictions):
    """Driver ids are the row labels in these tests: the order from predicted winner to last."""
    return list(predictions.sort_values().index)


def predicted(baseline_class, train, event):
    """Drivers (as index labels) from predicted winner to last, with driver_id as the index."""
    event = event.set_index("driver_id", drop=False)
    return rank_order(baseline_class().fit(train).predict(event))


# --- contract ----------------------------------------------------------------------------------


@pytest.fixture
def contract_train():
    return history(
        make_frame([1, 2, 3, 4, 5], event_id=1, start="2022-01-20", points=[0, 25, 18, 0, 15]),
        make_frame([1, 2, 3, 4, 5], event_id=2, start="2022-02-20", points=[25, 0, 0, 18, 15]),
    )


@pytest.fixture
def contract_event():
    return make_frame(
        [3, 5, 1, 4, 2],
        event_id=3,
        start="2022-03-20",
        shakedown=[300, None, 100, 200, 400],
        index=[30, 10, 20, 50, 40],
    )


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_contract(name, contract_train, contract_event):
    train, event = contract_train, contract_event
    train_before, event_before = train.copy(), event.copy()
    baseline = ALL_BASELINES[name]()

    assert baseline.fit(train) is baseline
    prediction = baseline.predict(event)

    assert prediction.index.equals(event.index)
    assert prediction.name == "predicted_rank"
    assert prediction.dtype == "int64"
    assert sorted(prediction) == [1, 2, 3, 4, 5]
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(event, event_before)

    without_labels = event.drop(columns=list(LABEL_COLUMNS))
    pd.testing.assert_series_equal(baseline.predict(without_labels), prediction)
    pd.testing.assert_frame_equal(event, event_before)


@pytest.mark.parametrize("name", ALL_BASELINES)
@pytest.mark.parametrize("empty", ["no_columns", "no_rows"])
def test_contract_with_empty_train(name, empty, contract_event, contract_train):
    train = pd.DataFrame() if empty == "no_columns" else contract_train.iloc[0:0]
    prediction = ALL_BASELINES[name]().fit(train).predict(contract_event)
    assert sorted(prediction) == [1, 2, 3, 4, 5]
    assert prediction.index.equals(contract_event.index)


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_predict_without_fit_means_no_history(name, contract_event):
    fresh = ALL_BASELINES[name]().predict(contract_event)
    fitted = ALL_BASELINES[name]().fit(pd.DataFrame()).predict(contract_event)
    pd.testing.assert_series_equal(fresh, fitted)


# --- championship ------------------------------------------------------------------------------


def test_championship_ranks_by_points_of_earlier_events_in_the_season():
    train = history(
        make_frame([1, 2, 3], event_id=1, start="2022-01-20", points=[25, 18, 15]),
        make_frame([1, 2, 3], event_id=2, start="2022-02-20", points=[0, 25, 10]),
    )
    event = make_frame([1, 2, 3], event_id=3, start="2022-03-20")
    assert predicted(ChampionshipBaseline, train, event) == [2, 1, 3]  # 43, 25, 25 (3 < 1: id)


def test_championship_ignores_the_event_itself_and_later_events():
    train = history(
        make_frame([1, 2, 3], event_id=1, start="2022-01-20", points=[25, 18, 15]),
        make_frame([1, 2, 3], event_id=2, start="2022-03-20", points=[0, 0, 100]),  # same event
        make_frame([1, 2, 3], event_id=3, start="2022-05-20", points=[0, 0, 100]),  # later
    )
    event = make_frame([1, 2, 3], event_id=2, start="2022-03-20")
    assert predicted(ChampionshipBaseline, train, event) == [1, 2, 3]


def test_championship_round_one_uses_the_previous_season():
    train = history(
        make_frame([1, 2, 3], event_id=1, season=2021, start="2021-10-20", points=[10, 25, 18]),
        make_frame([1, 2, 3], event_id=2, season=2020, start="2020-10-20", points=[99, 0, 0]),
    )
    event = make_frame([1, 2, 3], event_id=3, season=2022, start="2022-01-20")
    assert predicted(ChampionshipBaseline, train, event) == [2, 3, 1]


def test_championship_round_one_matches_a_renumbered_driver_by_name():
    # The same three drivers got new driver_ids in 2022 (as the API did for 2026).
    train = make_frame(
        [1, 2, 3], event_id=1, season=2021, start="2021-10-20", points=[10, 25, 18], keys="abc"
    )
    event = make_frame([31, 21, 11], event_id=2, season=2022, start="2022-01-20", keys="cba")
    # By name: b (25), c (18), a (10), so the driver_ids 21, 31 and 11 in that order.
    assert predicted(ChampionshipBaseline, train, event) == [21, 31, 11]


def test_championship_season_points_match_a_renumbered_driver_by_name():
    train = history(
        make_frame([1, 2], event_id=1, season=2021, start="2021-10-20", points=[25, 0], keys="ab"),
        make_frame([9, 8], event_id=2, season=2022, start="2022-01-20", points=[0, 18], keys="ab"),
    )
    event = make_frame([9, 8], event_id=3, season=2022, start="2022-02-20", keys="ab")
    # Season points of 2022 decide: b (18) before a (0), whatever the ids were in 2021.
    assert predicted(ChampionshipBaseline, train, event) == [8, 9]


def test_championship_does_not_link_drivers_by_driver_id():
    train = make_frame([1, 2], event_id=1, season=2021, start="2021-10-20", points=[25, 0])
    # Driver id 1 is now another person.
    event = make_frame([1, 2], event_id=2, season=2022, start="2022-01-20", keys=["new", "x"])
    assert predicted(ChampionshipBaseline, train, event) == [1, 2]  # no points: entry list order
    event = make_frame([2, 1], event_id=2, season=2022, start="2022-01-20", keys=["driver 1", "x"])
    assert predicted(ChampionshipBaseline, train, event) == [2, 1]  # driver 1 by name: 25 points


def test_championship_unknown_driver_ranks_after_drivers_with_points():
    train = make_frame([1, 2], event_id=1, start="2022-01-20", points=[25, 18])
    event = make_frame([9, 1, 2], event_id=2, start="2022-02-20", entry_order=[1, 2, 3])
    assert predicted(ChampionshipBaseline, train, event) == [1, 2, 9]


def test_championship_fallback_chain_step_season_points():
    train = make_frame([1, 2, 3], event_id=1, start="2022-01-20", points=[0, 25, 10])
    event = make_frame([1, 2, 3], event_id=2, start="2022-02-20", entry_order=[1, 2, 3])
    assert predicted(ChampionshipBaseline, train, event) == [2, 3, 1]


def test_championship_fallback_chain_step_previous_season_points():
    train = history(
        make_frame([1, 2, 3], event_id=1, season=2021, start="2021-10-20", points=[5, 25, 10]),
        make_frame([1, 2, 3], event_id=2, season=2022, start="2022-01-20", points=[18, 18, 18]),
    )
    event = make_frame([1, 2, 3], event_id=3, start="2022-02-20", entry_order=[1, 2, 3])
    assert predicted(ChampionshipBaseline, train, event) == [2, 3, 1]


def test_championship_fallback_chain_step_entry_list_order():
    event = make_frame([1, 2, 3], event_id=1, entry_order=[3, 1, 2])
    assert predicted(ChampionshipBaseline, pd.DataFrame(), event) == [2, 3, 1]


def test_championship_fallback_chain_missing_entry_order_is_last_then_driver_id():
    event = make_frame([5, 4, 3, 2], entry_order=[None, 1, None, 2])
    assert predicted(ChampionshipBaseline, pd.DataFrame(), event) == [4, 2, 3, 5]


# --- previous edition --------------------------------------------------------------------------


def test_previous_edition_uses_the_latest_earlier_edition_of_the_same_rally():
    train = history(
        make_frame([1, 2, 3], event_id=1, season=2020, start="2020-01-20", final_rank=[1, 2, 3]),
        make_frame([1, 2, 3], event_id=2, season=2021, start="2021-01-20", final_rank=[3, 2, 1]),
        make_frame(
            [1, 2, 3],
            event_id=3,
            season=2021,
            start="2021-06-20",
            rally="FIN",
            final_rank=[1, 2, 3],
        ),
    )
    event = make_frame([1, 2, 3], event_id=4, season=2022, start="2022-01-20")
    assert predicted(PreviousEditionBaseline, train, event) == [3, 2, 1]


def test_previous_edition_matches_a_renumbered_driver_by_name():
    train = make_frame(
        [1, 2, 3], event_id=1, season=2025, start="2025-01-20", final_rank=[3, 1, 2], keys="abc"
    )
    event = make_frame([30, 20, 10], event_id=2, season=2026, start="2026-01-20", keys="cba")
    # Final ranks of the previous edition by name: b (1), c (2), a (3).
    assert predicted(PreviousEditionBaseline, train, event) == [20, 30, 10]


def test_previous_edition_may_be_years_earlier_and_never_the_event_or_later():
    train = history(
        make_frame([1, 2, 3], event_id=1, season=2018, start="2018-01-20", final_rank=[2, 1, 3]),
        make_frame([1, 2, 3], event_id=2, season=2022, start="2022-01-20", final_rank=[1, 2, 3]),
        make_frame([1, 2, 3], event_id=3, season=2023, start="2023-01-20", final_rank=[1, 2, 3]),
    )
    event = make_frame([1, 2, 3], event_id=2, season=2022, start="2022-01-20")
    assert predicted(PreviousEditionBaseline, train, event) == [2, 1, 3]


def test_previous_edition_absent_drivers_fall_back_to_the_chain():
    train = history(
        make_frame([1, 2], event_id=1, season=2021, start="2021-01-20", final_rank=[2, 1]),
        make_frame(
            [7, 8], event_id=2, season=2022, start="2022-01-10", rally="FIN", points=[0, 25]
        ),
    )
    event = make_frame([8, 1, 2, 7, 9], event_id=3, season=2022, start="2022-01-20")
    # Previous edition decides 2, 1; then the chain: 8 (25 points), 7 (0 points, entry 4), 9.
    assert predicted(PreviousEditionBaseline, train, event) == [2, 1, 8, 7, 9]


def test_previous_edition_without_an_edition_equals_championship():
    train = make_frame([1, 2, 3], event_id=1, rally="FIN", start="2022-01-20", points=[0, 25, 10])
    event = make_frame([1, 2, 3], event_id=2, start="2022-02-20")
    assert predicted(PreviousEditionBaseline, train, event) == predicted(
        ChampionshipBaseline, train, event
    )


def test_previous_edition_with_missing_rally_key_equals_championship():
    train = make_frame([1, 2, 3], event_id=1, start="2022-01-20", points=[0, 25, 10])
    train["rally_key"] = pd.Series([None] * 3, dtype="str")
    event = make_frame([1, 2, 3], event_id=2, start="2022-02-20", final_rank=[3, 2, 1])
    event["rally_key"] = pd.Series([None] * 3, dtype="str")
    assert predicted(PreviousEditionBaseline, train, event) == predicted(
        ChampionshipBaseline, train, event
    )


# --- shakedown and entry list ------------------------------------------------------------------


def test_shakedown_fastest_first_missing_last_then_chain():
    train = make_frame([1, 2, 3, 4, 5], event_id=1, start="2022-01-20", points=[0, 0, 0, 5, 9])
    event = make_frame(
        [1, 2, 3, 4, 5],
        event_id=2,
        start="2022-02-20",
        shakedown=[None, 120, None, 100, 120],
    )
    # 4 (100), then 2 and 5 tie on 120 (5 has more points), then 1 and 3 without a time.
    assert predicted(ShakedownBaseline, train, event) == [4, 5, 2, 1, 3]


def test_entry_list_missing_last_then_chain():
    train = make_frame([1, 2, 3, 4], event_id=1, start="2022-01-20", points=[0, 0, 5, 9])
    event = make_frame([1, 2, 3, 4], event_id=2, start="2022-02-20", entry_order=[2, None, 1, None])
    assert predicted(EntryListBaseline, train, event) == [3, 1, 4, 2]


# --- current order -----------------------------------------------------------------------------


def test_current_order_follows_current_position():
    event = make_frame([1, 2, 3, 4], current_position=[3, 1, 4, 2])
    assert predicted(CurrentOrderBaseline, pd.DataFrame(), event) == [2, 4, 1, 3]


def test_current_order_ties_go_by_driver_id():
    event = make_frame([4, 3, 2], current_position=[1, 1, 1])
    assert predicted(CurrentOrderBaseline, pd.DataFrame(), event) == [2, 3, 4]


# --- invalid input -----------------------------------------------------------------------------


def _valid_event():
    return make_frame([1, 2, 3], event_id=2, start="2022-02-20", shakedown=[1, 2, 3])


def _with(frame, **columns):
    frame = frame.copy()
    for name, values in columns.items():
        frame[name] = values
    return frame


@pytest.mark.parametrize("name", ALL_BASELINES)
@pytest.mark.parametrize(
    ("event", "message"),
    [
        (lambda: _valid_event().iloc[0:0], "empty"),
        (lambda: _with(_valid_event(), event_id=[2, 2, 3]), "exactly one event"),
        (lambda: _with(_valid_event(), season=[2022, 2022, 2023]), "exactly one event"),
        (
            lambda: _with(
                _valid_event(), start_date=pd.to_datetime(["2022-02-20"] * 2 + ["2022-02-21"])
            ),
            "exactly one event",
        ),
        (lambda: _with(_valid_event(), driver_id=[1, 2, 2]), "duplicate driver_id"),
        (lambda: _with(_valid_event(), driver_key=["a", "b", "a"]), "duplicate driver_key"),
        (lambda: _with(_valid_event(), driver_key=[None, "b", "c"]), "missing"),
        (lambda: _with(_valid_event(), driver_id=pd.array([1, None, 3], dtype="Int64")), "missing"),
        (lambda: _valid_event().drop(columns=["season"]), "lacks required columns"),
        (lambda: _valid_event().drop(columns=["driver_id"]), "lacks required columns"),
        (lambda: _valid_event().drop(columns=["driver_key"]), "lacks required columns"),
    ],
)
def test_invalid_event_raises(name, event, message):
    with pytest.raises(ValueError, match=message):
        ALL_BASELINES[name]().predict(event())


@pytest.mark.parametrize(
    ("name", "column"),
    [
        ("championship", "entry_list_order"),
        ("entry_list", "entry_list_order"),
        ("previous_edition", "rally_key"),
        ("shakedown", "best_shakedown_ms"),
        ("current_order", "current_position"),
    ],
)
def test_event_without_the_baseline_column_raises(name, column):
    event = _valid_event().drop(columns=[column])
    with pytest.raises(ValueError, match=column):
        ALL_BASELINES[name]().predict(event)


@pytest.mark.parametrize(
    ("name", "column"),
    [
        *[(name, "points") for name in MODE_A_BASELINES],
        *[(name, "driver_key") for name in MODE_A_BASELINES],
        *[(name, "start_date") for name in MODE_A_BASELINES],
        ("previous_edition", "final_rank"),
        ("previous_edition", "rally_key"),
    ],
)
def test_train_without_a_required_column_raises(name, column):
    train = make_frame([1, 2, 3], event_id=1, start="2022-01-20").drop(columns=[column])
    with pytest.raises(ValueError, match=column):
        ALL_BASELINES[name]().fit(train)
