import pandas as pd
import pytest
from event_builder import EventBuilder, changed_after, leakage_event

from wrc_predictor.evaluation import frames
from wrc_predictor.evaluation.frames import (
    CUTOFF_FRAME_COLUMNS,
    LABEL_COLUMNS,
    MODE_A_COLUMNS,
    PRE_EVENT_FRAME_COLUMNS,
    cutoff_frame,
    driver_key,
    event_frame,
    pre_event_frame,
)
from wrc_predictor.evaluation.replay import STATE_COLUMNS, Replay
from wrc_predictor.evaluation.target import final_order


def builder(season: int = 2022, event_id: int = 1) -> EventBuilder:
    """Cars 3, 1, 2 (entry ids), a non-RC1 car, a non-starter and a DNS-only car.

    Stages 1, 2 (leg 1), 3 (leg 2, cancelled) and 4 (leg 2, Power Stage) have different
    distances: 8, 12, 20 and 5 km. Car 2 has no time on the Power Stage and is not classified.
    """
    return (
        EventBuilder(season=season, event_id=event_id)
        .entry(3, entry_list_order=2)
        .entry(1, entry_list_order=0)
        .entry(2, entry_list_order=5)
        .entry(9, rc1=False)
        .entry(4, final_status="NonStarter")
        .entry(5)
        .stage(1, distance_km=8.0)
        .stage(2, distance_km=12.0)
        .stage(3, leg=2, status="Cancelled", distance_km=20.0)
        .stage(4, leg=2, stage_type="PowerStage", distance_km=5.0)
        .times(1, {1: 60000, 2: 61000, 4: 50123})
        .times(2, {1: 59000, 2: 60500})
        .time(2, 4, None)
        .times(3, {1: 65000, 2: 66000, 4: 52000})
        .time(5, 1, None, status="DNS")
        .time(9, 1, 50000)
        .penalty(3, 2, 10000)
        .classify(1, 3)
        .shakedown(1, 90000, 89000, 91000)
        .shakedown(3, 91000)
        .shakedown(9, 80000)
    )


def event_row(**overrides) -> dict[str, object]:
    return {
        "season": 2022,
        "round": 3,
        "event_id": 1,
        "start_date": pd.Timestamp("2022-05-01"),
        "country_iso3": "fin",
        **overrides,
    }


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return builder().tables()


@pytest.fixture
def mode_a(tables) -> pd.DataFrame:
    return event_frame(event_row(), tables)


def same_dtype(series: pd.Series, dtype: str) -> bool:
    return series.dtype == pd.Series([], dtype=dtype).dtype


def check_dtypes(df: pd.DataFrame) -> None:
    for column in df.columns:
        assert same_dtype(df[column], frames._DTYPES[column]), (column, df[column].dtype)


def test_column_constants_are_consistent():
    assert MODE_A_COLUMNS[-len(LABEL_COLUMNS) :] == LABEL_COLUMNS
    assert CUTOFF_FRAME_COLUMNS[: len(MODE_A_COLUMNS)] == MODE_A_COLUMNS
    assert CUTOFF_FRAME_COLUMNS[len(MODE_A_COLUMNS) :] == (*frames.CUTOFF_COLUMNS, *STATE_COLUMNS)
    assert set(CUTOFF_FRAME_COLUMNS) == set(frames._DTYPES)


def test_event_frame_columns_dtypes_and_one_row_per_starter(mode_a):
    assert tuple(mode_a.columns) == MODE_A_COLUMNS
    check_dtypes(mode_a)
    # The non-RC1 car (9), the non-starter (4) and the DNS-only car (5) are left out.
    assert mode_a["entry_id"].tolist() == [1, 2, 3]
    assert mode_a.index.tolist() == [0, 1, 2]


def test_event_frame_rows_are_sorted_by_entry_id_not_by_label(mode_a):
    assert mode_a["entry_id"].is_monotonic_increasing
    # The classified order is 1, 3, 2, so sorting by a label would give a different order.
    assert mode_a["final_rank"].tolist() == [1, 3, 2]


def test_event_frame_event_columns(mode_a):
    assert (mode_a["season"] == 2022).all()
    assert (mode_a["round"] == 3).all()
    assert (mode_a["event_id"] == 1).all()
    assert (mode_a["start_date"] == pd.Timestamp("2022-05-01")).all()
    assert (mode_a["rally_key"] == "FIN").all()
    assert mode_a["driver_id"].tolist() == [101, 102, 103]
    assert mode_a["car_number"].tolist() == ["1", "2", "3"]


def test_event_frame_driver_key_comes_from_the_driver_name():
    tables = (
        EventBuilder()
        .entry(1, name=("Ott", "TÄNAK"))
        .entry(2, name=(" sébastien ", "Ogier"))
        .stage(1)
        .times(1, {1: 60000})
        .times(2, {1: 61000})
        .classify(1, 2)
    ).tables()
    frame = event_frame(event_row(), tables)
    assert frame["driver_key"].tolist() == ["ott tanak", "sebastien ogier"]
    check_dtypes(frame)


def test_driver_key_is_not_a_label():
    assert "driver_key" not in LABEL_COLUMNS
    assert "driver_key" in PRE_EVENT_FRAME_COLUMNS


@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        ("Ott", "TÄNAK", "ott tanak"),
        (" ott ", "Tanak", "ott tanak"),
        ("Sébastien", "OGIER", "sebastien ogier"),
        ("Jari-Matti", "  Latvala ", "jari-matti latvala"),
        ("Esapekka", "Lappi  Jr", "esapekka lappi jr"),
        ("Takamoto", "KATSUTA", "takamoto katsuta"),
        ("Thierry", "Neuville", "thierry neuville"),
    ],
)
def test_driver_key_ignores_accents_case_and_whitespace(first, last, expected):
    assert driver_key(first, last) == expected


def test_driver_key_has_the_same_value_for_decomposed_and_composed_accents():
    assert driver_key("Sébastien", "Ogier") == driver_key("Sébastien", "Ogier")


@pytest.mark.parametrize(("first", "last"), [("", ""), (" ", "	"), (None, None), (pd.NA, "")])
def test_driver_key_without_a_name_raises(first, last):
    with pytest.raises(ValueError, match="empty driver_key"):
        driver_key(first, last)


def test_rally_key_from_an_override_wins_over_the_country():
    tables = builder(event_id=170).tables()
    frame = event_frame(event_row(event_id=170, country_iso3="FIN"), tables)
    assert (frame["rally_key"] == "FIN-arctic").all()


def test_entry_list_order_zero_is_missing(mode_a):
    assert mode_a["entry_list_order"].tolist() == [pd.NA, 5, 2]


def test_best_shakedown_is_the_fastest_run_and_missing_without_runs(mode_a):
    assert mode_a["best_shakedown_ms"].tolist() == [89000, pd.NA, 91000]


def test_event_without_shakedown_has_missing_shakedown_times():
    base = builder()
    tables = base.tables()
    tables["shakedown"] = tables["shakedown"].iloc[0:0]
    frame = event_frame(event_row(), tables)
    assert frame["best_shakedown_ms"].isna().all()
    check_dtypes(frame)


def test_labels_equal_the_final_order(tables, mode_a):
    labels = final_order(tables)
    assert labels["entry_id"].tolist() == mode_a["entry_id"].tolist()
    for column in LABEL_COLUMNS:
        assert mode_a[column].tolist() == labels[column].tolist()
    assert mode_a["classified"].tolist() == [True, False, True]
    assert mode_a["classified_rank"].tolist() == [1, pd.NA, 2]
    # Power Stage: car 1 is the fastest (5 points), car 3 the second (4 points).
    assert mode_a["points"].tolist() == [25 + 5, 0, 18 + 4]


def test_event_frame_with_and_without_an_explicit_replay(tables, mode_a):
    pd.testing.assert_frame_equal(event_frame(event_row(), tables, Replay(tables)), mode_a)


def test_mode_a_frame_uses_no_stage_data(tables, mode_a):
    """Changing every stage time, stage result and the final results changes only the labels."""
    other = (
        EventBuilder(season=2022, event_id=1)
        .entry(3, entry_list_order=2)
        .entry(1, entry_list_order=0)
        .entry(2, entry_list_order=5)
        .entry(9, rc1=False)
        .entry(4, final_status="NonStarter")
        .entry(5)
        .stage(1, distance_km=8.0)
        .stage(2, distance_km=12.0)
        .stage(3, leg=2, status="Cancelled", distance_km=20.0)
        .stage(4, leg=2, stage_type="PowerStage", distance_km=5.0)
        .times(1, {1: 70000, 2: 71000, 4: 59000})
        .times(2, {1: 58000, 2: 59000, 4: 49000})
        .times(3, {1: 55000, 2: 56000, 4: 40000})
        .time(5, 1, None, status="DNS")
        .penalty(1, 2, 20000)
        .classify(3, 2, 1)
        .shakedown(1, 90000, 89000, 91000)
        .shakedown(3, 91000)
        .shakedown(9, 80000)
    ).tables()
    assert not other["stage_results"].equals(tables["stage_results"])
    changed = event_frame(event_row(), other)

    features = [column for column in MODE_A_COLUMNS if column not in LABEL_COLUMNS]
    pd.testing.assert_frame_equal(changed[features], mode_a[features])
    assert changed["final_rank"].tolist() == [3, 2, 1]
    assert not changed[list(LABEL_COLUMNS)].equals(mode_a[list(LABEL_COLUMNS)])


def test_cutoff_frame_columns_dtypes_and_mode_a_part(tables, mode_a):
    replay = Replay(tables)
    before = mode_a.copy()
    frame = cutoff_frame(mode_a, replay, 2)

    assert tuple(frame.columns) == CUTOFF_FRAME_COLUMNS
    check_dtypes(frame)
    pd.testing.assert_frame_equal(frame[list(MODE_A_COLUMNS)], mode_a)
    pd.testing.assert_frame_equal(mode_a, before)  # the mode A frame is not modified
    assert frame["entry_id"].tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    ("k", "number", "completed", "share"),
    [
        (1, 1, 1, 8 / 45),
        (2, 2, 2, 20 / 45),
        # The cancelled stage 3 is not a cut-off of mode B, but its index can be replayed.
        (3, 3, 2, 20 / 45),
        (4, 4, 3, 25 / 45),
    ],
)
def test_cutoff_columns(tables, mode_a, k, number, completed, share):
    frame = cutoff_frame(mode_a, Replay(tables), k)
    assert (frame["stage_index"] == k).all()
    assert (frame["stage_number"] == number).all()
    assert (frame["stages_completed"] == completed).all()
    assert frame["distance_share"].tolist() == pytest.approx([share] * 3)


def test_distance_share_divides_by_the_distance_of_all_stages_including_cancelled(tables, mode_a):
    # After the last stage 25 of the 45 planned km were driven: the cancelled 20 km stay in the
    # denominator, so the share does not reach 1.
    last = cutoff_frame(mode_a, Replay(tables), 4)
    assert last["distance_share"].iloc[0] == pytest.approx(25 / 45)
    assert last["distance_share"].iloc[0] < 1


def test_stage_index_follows_the_driving_order_not_the_stage_number():
    tables = (
        EventBuilder()
        .entry(1)
        .entry(2)
        .stage(5, leg=1)
        .stage(2, leg=2)
        .times(1, {5: 60000, 2: 61000})
        .times(2, {5: 62000, 2: 60000})
        .classify(1, 2)
    ).tables()
    mode_a = event_frame(event_row(), tables)
    replay = Replay(tables)
    first = cutoff_frame(mode_a, replay, 1)
    second = cutoff_frame(mode_a, replay, 2)
    assert (first["stage_number"] == 5).all()
    assert (second["stage_number"] == 2).all()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_cutoff_state_equals_the_replay_state_per_entry(tables, mode_a, k):
    replay = Replay(tables)
    frame = cutoff_frame(mode_a, replay, k)
    expected = replay.state_after(k).set_index("entry_id").reindex(frame["entry_id"])
    for column in STATE_COLUMNS:
        assert frame[column].tolist() == expected[column].tolist(), column
        assert same_dtype(frame[column], frames._DTYPES[column])


def test_cutoff_state_after_the_last_stage(tables, mode_a):
    frame = cutoff_frame(mode_a, Replay(tables), 4)
    by_car = frame.set_index("entry_id")
    assert by_car["running"].to_dict() == {1: True, 2: False, 3: True}
    assert by_car["current_position"].to_dict() == {1: 1, 2: 3, 3: 2}
    assert by_car.loc[2, "last_running_index"] == 2
    assert pd.isna(by_car.loc[2, "gap_to_leader_ms"])


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6])
def test_changing_anything_after_stage_k_does_not_change_the_cutoff_frame_at_k(k):
    # The cut-off columns computed outside the replay (stage number, stages completed, distance
    # share) are guarded too; only the label columns may change.
    original = leakage_event().tables()
    changed = changed_after(original, k)
    row = event_row(event_id=1)

    def inputs_at_k(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        frame = cutoff_frame(event_frame(row, tables), Replay(tables), k)
        return frame.drop(columns=list(LABEL_COLUMNS))

    pd.testing.assert_frame_equal(inputs_at_k(changed), inputs_at_k(original))


def test_cutoff_frame_rejects_a_mode_a_frame_with_another_car_set(tables, mode_a):
    replay = Replay(tables)
    with pytest.raises(ValueError, match="different car sets"):
        cutoff_frame(mode_a.iloc[1:], replay, 2)
    swapped = mode_a.assign(entry_id=[1, 2, 7])
    with pytest.raises(ValueError, match="different car sets"):
        cutoff_frame(swapped, replay, 2)
    extra = pd.concat([mode_a, mode_a.iloc[[0]].assign(entry_id=8)], ignore_index=True)
    with pytest.raises(ValueError, match="different car sets"):
        cutoff_frame(extra, replay, 2)


# --- pre_event_frame ---------------------------------------------------------------------------


def car_index(*entry_ids: int) -> pd.Index:
    return pd.Index(entry_ids, dtype="int64", name="entry_id")


def test_pre_event_columns_are_the_mode_a_columns_without_the_labels():
    assert PRE_EVENT_FRAME_COLUMNS == (*frames.ID_COLUMNS, *frames.PRE_EVENT_COLUMNS)
    assert MODE_A_COLUMNS == (*PRE_EVENT_FRAME_COLUMNS, *LABEL_COLUMNS)


def test_pre_event_frame_is_the_mode_a_frame_without_the_labels(tables, mode_a):
    frame = pre_event_frame(event_row(), tables, Replay(tables).car_set)

    assert tuple(frame.columns) == PRE_EVENT_FRAME_COLUMNS
    check_dtypes(frame)
    pd.testing.assert_frame_equal(frame, mode_a[list(PRE_EVENT_FRAME_COLUMNS)])


def test_event_frame_is_the_pre_event_frame_plus_the_labels(tables, mode_a):
    pre = pre_event_frame(event_row(), tables, Replay(tables).car_set)
    labels = final_order(tables).set_index("entry_id").reindex(pre["entry_id"])
    expected = pre.assign(**{column: labels[column].to_numpy() for column in LABEL_COLUMNS})

    pd.testing.assert_frame_equal(mode_a, expected[list(MODE_A_COLUMNS)], check_dtype=False)
    pd.testing.assert_frame_equal(mode_a[list(PRE_EVENT_FRAME_COLUMNS)], pre)


def test_pre_event_frame_works_without_stage_times_stage_results_or_results(tables):
    """Before the first stage only the entry list and the shakedown exist."""
    before = {
        **tables,
        "stages": tables["stages"].iloc[0:0],
        "stage_times": tables["stage_times"].iloc[0:0],
        "stage_results": tables["stage_results"].iloc[0:0],
        "results": tables["results"].iloc[0:0],
    }

    frame = pre_event_frame(event_row(), before, car_index(1, 2, 3))

    check_dtypes(frame)
    pd.testing.assert_frame_equal(
        frame, pre_event_frame(event_row(), tables, car_index(1, 2, 3)), check_dtype=True
    )


def test_pre_event_frame_reads_only_entries_and_shakedown(tables):
    frame = pre_event_frame(
        event_row(), {"entries": tables["entries"], "shakedown": tables["shakedown"]}, car_index(1)
    )

    assert frame["entry_id"].tolist() == [1]


def test_pre_event_frame_covers_exactly_the_given_cars_sorted_by_entry_id(tables):
    # Car 4 (a non-starter) and car 5 are valid entries; the order of the index is irrelevant.
    frame = pre_event_frame(event_row(), tables, car_index(5, 1, 4))

    assert frame["entry_id"].tolist() == [1, 4, 5]
    assert frame.index.tolist() == [0, 1, 2]
    assert frame["car_number"].tolist() == ["1", "4", "5"]
    assert frame["best_shakedown_ms"].tolist() == [89000, pd.NA, pd.NA]


def test_pre_event_frame_without_shakedown_rows(tables):
    bare = {**tables, "shakedown": tables["shakedown"].iloc[0:0]}

    frame = pre_event_frame(event_row(), bare, car_index(1, 2))

    assert frame["best_shakedown_ms"].isna().all()
    check_dtypes(frame)


def test_pre_event_frame_with_no_cars_is_empty_with_the_columns(tables):
    frame = pre_event_frame(event_row(), tables, car_index())

    assert frame.empty
    assert tuple(frame.columns) == PRE_EVENT_FRAME_COLUMNS
    check_dtypes(frame)


def test_pre_event_frame_rejects_a_car_that_is_not_in_the_entry_list(tables):
    with pytest.raises(ValueError, match=r"\[7, 8\] are not in the entry list"):
        pre_event_frame(event_row(), tables, car_index(1, 8, 7))


def test_pre_event_frame_does_not_use_the_final_status_of_the_entries(tables):
    changed = {**tables, "entries": tables["entries"].assign(final_status="Retired")}

    pd.testing.assert_frame_equal(
        pre_event_frame(event_row(), changed, car_index(1, 2, 3)),
        pre_event_frame(event_row(), tables, car_index(1, 2, 3)),
    )
