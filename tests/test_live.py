"""Tests of the decision logic of `wrc predict --next` (`live.py`), offline.

The first part tests `live_cutoff`, `stages_completed` and every branch of `predict_next` on small
synthetic events (`live.fetch_event` is replaced). The second part is the dry run of the roadmap:
`predict_next` walks over the recorded 2022 Rally Japan fixture (hourly where it matters), served
through a real `WrcClient` and a fake clock; the stored event is then evaluated and put in a
README.
"""

import logging
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import FakeClock, FixtureTransport
from event_builder import EventBuilder, event_tables, frame

from wrc_predictor import live
from wrc_predictor.data import store
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcClient
from wrc_predictor.data.fetch import EventData, fetch_event, fetch_seasons, fetch_single_event
from wrc_predictor.data.schema import EVENT_TABLES, empty
from wrc_predictor.evaluation.history import evaluate_predictions, write_history
from wrc_predictor.live import (
    COMPLETED_STAGE_STATUSES,
    Decision,
    PredictionError,
    live_cutoff,
    predict_next,
    stages_completed,
)
from wrc_predictor.models.common import FeaturePredictor
from wrc_predictor.models.predict import prediction_path, predictions_dir, saved_predictions
from wrc_predictor.models.specs import ModelSpec
from wrc_predictor.output import read_json, write_json
from wrc_predictor.readme import (
    PREDICTION_END,
    PREDICTION_START,
    SCORE_END,
    SCORE_START,
    update_readme,
)

API = Path(__file__).parent / "fixtures" / "api"
MODELS = {"mode_a_model": "championship", "mode_b_model": "current_order"}
SPEC = ModelSpec("ridge", "kept", params={"alpha": 100.0}, half_life=2.0)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- live_cutoff and stages_completed -----------------------------------------------------------


def stage_table(stages: dict[int, str], times: dict[int, dict[int, int | None]], **kwargs):
    """Tables of an event with cars 1-3 (RC1) and 9 (Rally2); `stages` maps number to status."""
    builder = EventBuilder(season=2022, event_id=50)
    for entry_id in (1, 2, 3):
        builder.entry(entry_id)
    builder.entry(9, rc1=False)
    for number, status in stages.items():
        builder.stage(number, status=status, **kwargs.get(number, {}))
    for number, per_car in times.items():
        for entry_id, elapsed in per_car.items():
            builder.time(entry_id, number, elapsed, status=None if elapsed else "ToRun")
    return builder.tables()


def drove(*numbers: int) -> dict[int, dict[int, int]]:
    return {number: {1: 60_000, 2: 61_000, 3: 62_000} for number in numbers}


def test_completed_statuses():
    assert COMPLETED_STAGE_STATUSES == ("Completed", "Interrupted")


def test_no_times_means_no_cutoff():
    tables = stage_table({1: "Running", 2: "Completed"}, {})
    assert live_cutoff(tables) is None
    assert stages_completed(tables, 2) == 0


def test_times_of_other_classes_are_no_cutoff():
    tables = stage_table({1: "Completed"}, {1: {9: 59_000}})
    assert live_cutoff(tables) is None


def test_rows_without_a_time_are_no_cutoff():
    tables = stage_table({1: "Completed"}, {1: {1: None, 2: None, 3: None}})
    assert live_cutoff(tables) is None


def test_the_newest_completed_stage_is_the_cutoff():
    tables = stage_table({1: "Completed", 2: "Completed", 3: "Completed"}, drove(1, 2))
    assert live_cutoff(tables) == 2
    assert stages_completed(tables, 2) == 2


def test_a_running_stage_with_partial_times_is_not_the_cutoff():
    times = {**drove(1), 2: {1: 60_000}}  # only the first car has finished stage 2 so far
    tables = stage_table({1: "Completed", 2: "Running", 3: "Running"}, times)
    assert live_cutoff(tables) == 1
    assert stages_completed(tables, 1) == 1


def test_a_stale_running_status_before_a_completed_stage_does_not_block_it():
    tables = stage_table({1: "Running", 2: "Completed"}, drove(1, 2))
    assert live_cutoff(tables) == 2
    assert stages_completed(tables, 2) == 2


def test_a_cancelled_stage_is_not_counted_but_does_not_block_later_stages():
    times = {**drove(1, 3), 2: {1: None, 2: None, 3: None}}  # `ToRun` rows only
    tables = stage_table({1: "Completed", 2: "Cancelled", 3: "Completed"}, times)
    assert live_cutoff(tables) == 3
    assert stages_completed(tables, 3) == 2
    assert stages_completed(tables, 2) == 1


def test_an_interrupted_stage_is_completed():
    tables = stage_table({1: "Completed", 2: "Interrupted"}, drove(1, 2))
    assert live_cutoff(tables) == 2


def test_a_cancelled_status_with_times_is_not_the_cutoff():
    tables = stage_table({1: "Completed", 2: "Cancelled"}, drove(1, 2))
    assert live_cutoff(tables) == 1


def test_the_cutoff_is_an_index_in_driving_order_not_a_stage_number():
    builder = EventBuilder(season=2022, event_id=50).entry(1).entry(2)
    builder.stage(1, leg=2).stage(2, leg=1)  # leg 1 is driven first: stage 2 has index 1
    builder.times(1, {1: 60_000}).times(2, {1: 61_000})
    tables = builder.tables()
    assert live_cutoff(tables) == 2  # the stage with number 1 is the second one driven
    assert stages_completed(tables, 1) == 0
    assert stages_completed(tables, 2) == 1


# --- predict_next on synthetic events -----------------------------------------------------------

EVENT_ID, ROUND = 50, 5
DUE = {
    1: utc(2022, 6, 2, 8, 0),
    2: utc(2022, 6, 2, 14, 0),
    3: utc(2022, 6, 3, 8, 0),
}
WINDOW_OPEN = utc(2022, 6, 1)
BEFORE_START = utc(2022, 6, 1, 12, 0)  # in the window, before the first stage is due
AFTER_START = utc(2022, 6, 2, 9, 0)  # the first stage is due, nothing has been completed


def live_tables(
    stage_status: dict[int, str] | None = None,
    times: dict[int, dict[int, int | None]] | None = None,
    *,
    shakedown: tuple[int, ...] = (90_000,),
    due: bool = True,
):
    """Cars 1-3 (RC1) and 9, three stages with a first car due time, a start list and shakedown."""
    status = {1: "Completed", 2: "Completed", 3: "Completed", **(stage_status or {})}
    builder = EventBuilder(season=2022, event_id=EVENT_ID)
    for entry_id in (1, 2, 3):
        builder.entry(entry_id, entry_list_order=entry_id)
    builder.entry(9, rc1=False)
    for number, state in status.items():
        builder.stage(number, status=state, first_car_due_utc=DUE[number] if due else None)
    builder.start_list(1, 3, 1, 2, 9)
    if shakedown:
        builder.shakedown(1, *shakedown)
    for number, per_car in (times or {}).items():
        for entry_id, elapsed in per_car.items():
            builder.time(entry_id, number, elapsed)
    return builder.tables()


def event_data(tables, *, final: bool = False, warnings: tuple[str, ...] = ()) -> EventData:
    return EventData(
        season=2022,
        event_id=EVENT_ID,
        name="Rally Live",
        final=final,
        empty=False,
        tables=tables,
        warnings=warnings,
    )


def empty_event() -> EventData:
    return EventData(
        season=2022,
        event_id=EVENT_ID,
        name="Rally Live",
        final=False,
        empty=True,
        tables={table: empty(table) for table in EVENT_TABLES},
        warnings=(),
    )


def calendar_row(event_id: int, round_number: int, start: str, finish: str, has_data=pd.NA):
    return {
        "season": 2022,
        "event_id": event_id,
        "round": round_number,
        "name": f"Rally {event_id}" if event_id != EVENT_ID else "Rally Live",
        "country_iso3": "SWE",
        "start_date": start,
        "finish_date": finish,
        "has_data": has_data,
    }


LIVE_ROW = calendar_row(EVENT_ID, ROUND, "2022-06-02", "2022-06-05")


class World:
    """Temporary tables and output folders and a stand-in for `fetch_event`."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tables_dir = tmp_path / "tables"
        self.output_dir = tmp_path / "output"
        self.client = SimpleNamespace(results_fetched={})
        self.data = event_data(live_tables())
        self.fetches: list[datetime] = []
        self.write_calendar([LIVE_ROW])
        monkeypatch.setattr(live, "fetch_event", self._fetch)

    def _fetch(self, client, event_id, *, now, season=None, fresh_after=None) -> EventData:
        assert event_id == EVENT_ID
        self.fetches.append(now)
        return self.data

    def write_calendar(self, rows: list[dict]) -> None:
        store.write_calendar(self.tables_dir, 2022, frame("events", rows))

    def run(self, now: datetime, **models: str | ModelSpec) -> Decision:
        """`predict_next` with the baselines of `MODELS`, unless `models` overrides them."""
        return predict_next(
            self.client, self.tables_dir, self.output_dir, now=now, **{**MODELS, **models}
        )

    def path(self, stages: int) -> Path:
        return prediction_path(self.output_dir, 2022, ROUND, stages)

    def files(self) -> list[tuple[int, int, int]]:
        return [key for key, _ in saved_predictions(self.output_dir)]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


def test_without_a_calendar_it_fails(world: World):
    shutil.rmtree(world.tables_dir)
    with pytest.raises(PredictionError, match="No calendar for 2022.*wrc fetch"):
        world.run(BEFORE_START)
    assert world.fetches == []


def test_a_season_without_a_future_event_has_nothing_to_do(world: World):
    decision = world.run(utc(2022, 6, 7))  # the event is final from 2022-06-07 00:00 UTC
    assert decision.action == "nothing"
    assert "no event left in the 2022 calendar" in decision.message
    assert decision.path is None
    assert world.fetches == []


def test_before_the_window_opens_nothing_is_requested(world: World):
    decision = world.run(WINDOW_OPEN - timedelta(minutes=1))
    assert decision.action == "nothing"
    assert decision.message == (
        "Nothing to do: next event is Rally Live (2022, round 5); "
        "its window opens 2022-06-01 00:00 UTC"
    )
    assert world.fetches == []


def test_the_window_is_open_from_its_first_moment(world: World):
    world.run(WINDOW_OPEN)
    assert world.fetches == [WINDOW_OPEN]


def test_the_next_event_is_the_first_one_that_is_not_final(world: World):
    world.write_calendar([calendar_row(40, 4, "2022-05-01", "2022-05-03", False), LIVE_ROW])
    assert world.run(BEFORE_START).action == "mode_a"
    assert world.fetches == [BEFORE_START]


def test_a_final_event_is_left_to_wrc_fetch(world: World):
    world.data = event_data(live_tables(), final=True)
    decision = world.run(BEFORE_START)
    assert decision.action == "nothing"
    assert "is final; `wrc fetch` stores it" in decision.message
    assert world.files() == []


def test_an_event_without_data_has_no_entry_list_yet(world: World):
    world.data = empty_event()
    decision = world.run(BEFORE_START)
    assert decision.action == "nothing"
    assert "has no entry list yet" in decision.message
    assert world.files() == []


def test_an_event_with_an_itinerary_but_no_entries_has_no_entry_list_yet(world: World):
    tables = live_tables()
    world.data = event_data({**tables, "entries": empty("entries")})
    assert "has no entry list yet" in world.run(BEFORE_START).message


def test_entries_without_an_rc1_entry_fail(world: World):
    tables = live_tables()
    entries = tables["entries"].assign(is_rc1=False, group_name="WRC27")
    world.data = event_data({**tables, "entries": entries})
    with pytest.raises(PredictionError, match="no RC1 entry.*WRC27"):
        world.run(BEFORE_START)


def test_fetch_warnings_are_logged(world: World, caplog):
    world.data = event_data(live_tables(), warnings=("no shakedown times",))
    with caplog.at_level(logging.WARNING):
        world.run(BEFORE_START)
    assert "Rally Live: no shakedown times" in caplog.text


def test_stale_standings_are_warned_about_once(world: World, caplog):
    world.write_calendar(
        [
            calendar_row(30, 3, "2022-04-01", "2022-04-03", pd.NA),  # final, never stored
            calendar_row(40, 4, "2022-05-01", "2022-05-03", False),  # final, listed without data
            LIVE_ROW,
            calendar_row(60, 6, "2022-07-01", "2022-07-03", pd.NA),  # in the future
        ]
    )
    with caplog.at_level(logging.WARNING):
        world.run(BEFORE_START)
    warnings = [r.getMessage() for r in caplog.records if "stale" in r.getMessage()]
    assert len(warnings) == 1
    assert "Rally 30 (round 3)" in warnings[0]
    assert "Rally 40" not in warnings[0]
    assert "Rally 60" not in warnings[0]


def test_no_stale_warning_when_every_earlier_event_is_stored(world: World, caplog):
    world.write_calendar([calendar_row(40, 4, "2022-05-01", "2022-05-03", False), LIVE_ROW])
    with caplog.at_level(logging.WARNING):
        world.run(BEFORE_START)
    assert "stale" not in caplog.text


def test_mode_a_is_written_before_the_first_stage(world: World):
    decision = world.run(BEFORE_START)

    assert decision == Decision("mode_a", f"Mode A written: {world.path(0)}", world.path(0))
    payload = read_json(world.path(0))
    assert payload["mode"] == "A"
    assert payload["event"]["event_id"] == EVENT_ID
    assert {row["entry_id"] for row in payload["predictions"]} == {1, 3, 2}  # the start list
    assert (predictions_dir(world.output_dir) / "latest.json").read_bytes() == (
        world.path(0).read_bytes()
    )


def test_mode_a_is_recomputed_until_the_first_stage_and_rewritten_only_on_change(world: World):
    world.run(BEFORE_START)
    written = read_json(world.path(0))

    unchanged = world.run(BEFORE_START + timedelta(hours=1))
    assert unchanged.action == "nothing"
    assert "mode A of Rally Live (2022, round 5) is unchanged" in unchanged.message
    assert read_json(world.path(0)) == written  # also generated_at

    world.data = event_data(live_tables(shakedown=(88_000,)))  # late shakedown news
    changed = world.run(BEFORE_START + timedelta(hours=2))
    assert changed.action == "mode_a"
    rewritten = read_json(world.path(0))
    assert [row["best_shakedown_ms"] for row in rewritten["predictions"]].count(88_000) == 1
    assert rewritten["generated_at"] != written["generated_at"]


def test_mode_a_is_frozen_from_the_planned_start_of_the_first_stage(world: World):
    world.run(BEFORE_START)
    frozen = world.path(0).read_bytes()

    world.data = event_data(live_tables(shakedown=(88_000,)))
    decision = world.run(AFTER_START)

    assert decision.action == "nothing"
    assert "mode A of Rally Live (2022, round 5) is final: the first stage has started" in (
        decision.message
    )
    assert world.path(0).read_bytes() == frozen


def test_mode_a_is_frozen_from_the_exact_planned_start(world: World):
    world.run(BEFORE_START)
    assert world.run(DUE[1] - timedelta(seconds=1)).action == "nothing"  # unchanged, not final
    assert "final" in world.run(DUE[1]).message


def test_mode_a_is_written_once_after_the_start_while_no_stage_is_completed(world: World):
    first = world.run(AFTER_START)
    assert first.action == "mode_a"
    assert world.files() == [(2022, ROUND, 0)]

    world.data = event_data(live_tables(shakedown=(88_000,)))
    second = world.run(AFTER_START + timedelta(minutes=30))
    assert second.action == "nothing"
    assert "is final: the first stage has started" in second.message


def test_a_running_first_stage_without_a_completed_stage_counts_as_started(world: World):
    running = live_tables({1: "Running"}, {1: {1: 60_000}}, due=False)  # no due time known
    world.data = event_data(running)
    assert world.run(BEFORE_START).action == "mode_a"
    assert "is final" in world.run(BEFORE_START + timedelta(hours=1)).message


def test_a_missed_mode_a_is_skipped_with_a_warning_once_a_stage_is_completed(world: World, caplog):
    world.data = event_data(live_tables(times=drove(1)))
    with caplog.at_level(logging.WARNING):
        decision = world.run(AFTER_START)

    assert decision.action == "mode_b"
    assert "no mode A before the first completed stage; skipped" in caplog.text
    assert world.files() == [(2022, ROUND, 1)]


def test_mode_b_is_written_after_a_completed_stage(world: World):
    world.run(BEFORE_START)
    world.data = event_data(live_tables(times=drove(1)))
    decision = world.run(AFTER_START)

    assert decision == Decision(
        "mode_b",
        f"Mode B written after SS1 (1 stages completed): {world.path(1)}",
        world.path(1),
    )
    payload = read_json(world.path(1))
    assert payload["mode"] == "B"
    assert payload["stages_completed"] == 1
    assert payload["cutoff"]["stage_code"] == "SS1"
    assert world.files() == [(2022, ROUND, 0), (2022, ROUND, 1)]
    assert read_json(predictions_dir(world.output_dir) / "latest.json") == payload


def test_without_a_new_completed_stage_nothing_is_written(world: World):
    world.run(BEFORE_START)
    world.data = event_data(live_tables(times=drove(1)))
    world.run(AFTER_START)
    before = world.path(1).read_bytes()

    decision = world.run(AFTER_START + timedelta(hours=1))

    assert decision.action == "nothing"
    assert "no new completed stage; latest prediction after 1 stage(s)" in decision.message
    assert world.path(1).read_bytes() == before


def test_a_running_stage_is_not_predicted_until_it_is_completed(world: World):
    world.run(BEFORE_START)
    running = live_tables(
        {2: "Running"}, {**drove(1), 2: {1: 60_000}}
    )  # car 1 has finished stage 2, the others are still driving it
    world.data = event_data(running)
    world.run(AFTER_START)
    assert world.files() == [(2022, ROUND, 0), (2022, ROUND, 1)]

    assert world.run(AFTER_START + timedelta(hours=1)).action == "nothing"
    world.data = event_data(live_tables(times=drove(1, 2)))
    assert world.run(AFTER_START + timedelta(hours=2)).action == "mode_b"
    assert world.files()[-1] == (2022, ROUND, 2)


def test_only_the_newest_cutoff_is_predicted(world: World):
    world.run(BEFORE_START)
    world.data = event_data(live_tables(times=drove(1, 2, 3)))  # two runs were missed

    decision = world.run(AFTER_START + timedelta(days=1))

    assert decision.action == "mode_b"
    assert "SS3 (3 stages completed)" in decision.message
    assert world.files() == [(2022, ROUND, 0), (2022, ROUND, 3)]


def test_a_cancelled_stage_gives_a_prediction_with_fewer_stages_completed(world: World):
    world.run(BEFORE_START)
    world.data = event_data(live_tables({2: "Cancelled"}, drove(1, 3)))

    decision = world.run(AFTER_START + timedelta(days=1))

    assert "SS3 (2 stages completed)" in decision.message
    assert world.files() == [(2022, ROUND, 0), (2022, ROUND, 2)]
    assert read_json(world.path(2))["cutoff"]["stage_index"] == 3


def test_a_stage_without_a_planned_start_is_not_waited_for(world: World, caplog):
    times = {**drove(1), 2: {1: None, 2: None, 3: None}, **drove(3)}
    world.data = event_data(live_tables(times=times, due=False))
    with caplog.at_level(logging.WARNING):
        assert world.run(AFTER_START).action == "mode_b"
    assert "SS2 has times of 0 of 3 running cars" in caplog.text


def test_a_prediction_file_of_another_event_stops_the_run(world: World):
    world.run(BEFORE_START)
    foreign = read_json(world.path(0))
    foreign["event"]["event_id"] = 999
    write_json(world.path(0), foreign)

    # The foreign file is not this event's mode A, so mode A is rebuilt and refused to overwrite.
    with pytest.raises(PredictionError, match="belongs to event 999"):
        world.run(BEFORE_START + timedelta(hours=1))


def test_saved_predictions_of_this_event_are_matched_on_the_event_id(world: World):
    world.run(BEFORE_START)
    moved = predictions_dir(world.output_dir) / "2022-09-00.json"  # wrong name, same event
    moved.write_bytes(world.path(0).read_bytes())
    world.path(0).unlink()

    # Matching on the id finds the mode A in the file with the other name: it is not rewritten.
    assert "is final" in world.run(AFTER_START).message
    assert not world.path(0).exists()


def test_an_unreadable_prediction_file_stops_the_run(world: World):
    path = predictions_dir(world.output_dir) / "2022-01-00.json"
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(PredictionError, match="2022-01-00.json"):
        world.run(BEFORE_START)


def test_the_observations_are_logged(world: World, caplog):
    world.data = event_data(live_tables(times=drove(1)))
    world.client.results_fetched = {
        f"events/{EVENT_ID}/stages/1001/results__rallyId-7.json": "2022-06-02T08:59:00Z",
        f"events/{EVENT_ID}/stages/1002/results__rallyId-7.json": "ignored",
    }
    with caplog.at_level(logging.INFO, logger="wrc_predictor.live"):
        world.run(AFTER_START)

    lines = [record.getMessage() for record in caplog.records]
    text = "\n".join(lines)
    assert "Observed Rally Live (season 2022, round 5, event 50), window 2022-06-01 00:00" in text
    assert "to 2022-06-07 00:00 UTC" in text
    assert (
        "Stage SS1: status Completed, 3 RC1 time(s), x-results-fetched 2022-06-02T08:59:00Z" in text
    )
    assert "Stage SS2" not in text  # not started: due 14:00 and no rows
    assert "Start lists: leg 1: Published, 4 cars" in text
    assert "Shakedown: 1 run, 1 RC1 car with a run" in text
    assert "Live RC1 entry statuses (only logged): Entry 3" in text
    assert all(record.levelno == logging.INFO for record in caplog.records if "Stage" in record.msg)


def test_a_stage_without_a_results_header_logs_a_dash(world: World, caplog):
    world.data = event_data(live_tables(times=drove(1)))
    with caplog.at_level(logging.INFO, logger="wrc_predictor.live"):
        world.run(AFTER_START)
    assert "Stage SS1: status Completed, 3 RC1 time(s), x-results-fetched -" in caplog.text


def test_a_missing_start_list_is_logged_as_missing(world: World, caplog):
    tables = live_tables()
    world.data = event_data({**tables, "start_lists": empty("start_lists")})
    with caplog.at_level(logging.INFO, logger="wrc_predictor.live"):
        world.run(BEFORE_START)
    assert "Start lists: leg 1: missing" in caplog.text
    assert read_json(world.path(0))["inputs"]["start_list"] is None


def test_an_empty_event_logs_only_the_event_line(world: World, caplog):
    world.data = empty_event()
    with caplog.at_level(logging.INFO, logger="wrc_predictor.live"):
        world.run(BEFORE_START)
    assert "Observed Rally Live" in caplog.text
    assert "No entry list or itinerary published yet" in caplog.text
    assert "Stage SS1" not in caplog.text


def test_the_history_of_stored_events_feeds_the_championship(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    store.write_event_tables(world.tables_dir, 2021, 1, event_tables(2021, 1, classify=(3, 2, 1)))
    store.write_calendar(
        world.tables_dir,
        2021,
        frame(
            "events",
            [
                {
                    "season": 2021,
                    "event_id": 1,
                    "round": 1,
                    "name": "Rally 1",
                    "country_iso3": "FIN",
                    "start_date": "2021-03-01",
                    "has_data": True,
                }
            ],
        ),
    )
    world.run(BEFORE_START)

    payload = read_json(world.path(0))
    assert payload["inputs"]["history_events"] == 1
    # Car 3 won in 2021 (the driver ids are 100 + entry id), so it leads on last season's points.
    assert payload["predictions"][0]["entry_id"] == 3


# --- predict_next with a model in mode A


def store_earlier_events(world: World, season: int = 2021) -> None:
    """Two stored events of an earlier season with different final orders (history for a model)."""
    rows = []
    for event_id, start, final in [(1, "2021-03-01", (3, 2, 1)), (2, "2021-05-01", (1, 2, 3))]:
        store.write_event_tables(
            world.tables_dir, season, event_id, event_tables(season, event_id, classify=final)
        )
        rows.append(
            {
                "season": season,
                "event_id": event_id,
                "round": event_id,
                "name": f"Rally {event_id}",
                "country_iso3": "FIN",
                "start_date": start,
                "finish_date": start,
                "has_data": True,
            }
        )
    store.write_calendar(world.tables_dir, season, frame("events", rows))


def unstored_final_row(**changes) -> dict:
    """A calendar row of an event that is final before the live one and has not been stored."""
    return {**calendar_row(30, 3, "2022-04-01", "2022-04-03"), **changes}


def test_a_model_writes_mode_a_with_the_kind_model(world: World):
    store_earlier_events(world)

    decision = world.run(BEFORE_START, mode_a_model=SPEC)

    assert decision.action == "mode_a"
    payload = read_json(world.path(0))
    assert payload["mode"] == "A"
    assert payload["model"] == {"name": SPEC.name, "kind": "model"}
    assert payload["inputs"]["history_events"] == 2
    assert {row["entry_id"] for row in payload["predictions"]} == {1, 2, 3}


def test_a_model_without_any_stored_event_falls_back_to_the_championship(world: World):
    decision = world.run(BEFORE_START, mode_a_model=SPEC)

    assert decision.action == "mode_a"
    payload = read_json(world.path(0))
    assert payload["model"] == {"name": SPEC.name, "kind": "model"}
    assert payload["inputs"]["history_events"] == 0


def test_a_model_run_is_rewritten_like_a_baseline_run_only_on_change(world: World):
    store_earlier_events(world)
    world.run(BEFORE_START, mode_a_model=SPEC)

    unchanged = world.run(BEFORE_START + timedelta(hours=1), mode_a_model=SPEC)

    assert unchanged.action == "nothing"
    assert "is unchanged" in unchanged.message


def test_a_model_is_refused_while_an_earlier_final_event_is_not_stored(world: World):
    store_earlier_events(world)
    world.write_calendar([unstored_final_row(), LIVE_ROW])

    with pytest.raises(PredictionError, match="not stored") as error:
        world.run(BEFORE_START, mode_a_model=SPEC)

    assert "Rally Live (2022, round 5)" in str(error.value)
    assert "2022 Rally 30 (round 3)" in str(error.value)
    assert "wrc fetch" in str(error.value)
    assert world.files() == []


def test_a_model_is_refused_for_a_gap_in_a_previous_season(world: World):
    store_earlier_events(world)
    previous = pd.concat(
        [
            store.read_calendar(world.tables_dir, 2021),
            frame(
                "events",
                [
                    {
                        "season": 2021,
                        "event_id": 9,
                        "round": 3,
                        "name": "Rally Nine",
                        "country_iso3": "FIN",
                        "start_date": "2021-09-01",
                        "finish_date": "2021-09-03",
                        "has_data": pd.NA,
                    }
                ],
            ),
        ],
        ignore_index=True,
    )
    store.write_calendar(world.tables_dir, 2021, previous)

    with pytest.raises(PredictionError, match="not stored.*2021 Rally Nine \\(round 3\\)"):
        world.run(BEFORE_START, mode_a_model=SPEC)

    assert world.files() == []


def test_a_model_is_not_refused_for_events_without_data_or_later_events(world: World):
    world.write_calendar(
        [
            calendar_row(30, 3, "2022-04-01", "2022-04-03", False),  # final, listed without data
            calendar_row(40, 4, "2022-05-01", "2022-05-03", False),
            LIVE_ROW,
            calendar_row(60, 6, "2022-07-01", "2022-07-03", pd.NA),  # starts after the live event
        ]
    )

    assert world.run(BEFORE_START, mode_a_model=SPEC).action == "mode_a"


def test_a_baseline_with_the_same_gap_still_writes_mode_a_and_warns(world: World, caplog):
    world.write_calendar([unstored_final_row(), LIVE_ROW])

    with caplog.at_level(logging.WARNING):
        decision = world.run(BEFORE_START)

    assert decision.action == "mode_a"
    assert "Final but not stored: Rally 30 (round 3)" in caplog.text
    assert read_json(world.path(0))["model"] == {"name": "championship", "kind": "baseline"}


def test_the_gap_is_not_checked_once_mode_a_is_frozen(world: World):
    store_earlier_events(world)
    world.run(BEFORE_START, mode_a_model=SPEC)
    frozen = world.path(0).read_bytes()
    world.write_calendar([unstored_final_row(), LIVE_ROW])

    decision = world.run(AFTER_START, mode_a_model=SPEC)

    assert decision.action == "nothing"
    assert "mode A of Rally Live (2022, round 5) is final" in decision.message
    assert world.path(0).read_bytes() == frozen


def test_a_value_error_while_building_mode_a_becomes_a_prediction_error(
    world: World, monkeypatch: pytest.MonkeyPatch
):
    def boom(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(live, "predict_mode_a", boom)

    with pytest.raises(PredictionError, match="Rally Live .*: mode A failed: boom"):
        world.run(BEFORE_START)
    assert world.files() == []


def test_a_value_error_while_loading_the_history_is_logged_with_its_traceback(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog
):
    def broken(tables_dir):
        raise ValueError("2021 Rally 1 (event 1): a new data quirk")

    monkeypatch.setattr(live, "load_feature_inputs", broken)

    with caplog.at_level(logging.ERROR), pytest.raises(PredictionError, match="new data quirk"):
        world.run(BEFORE_START)
    message = "Rally Live (2022, round 5): mode A failed"
    record = next(r for r in caplog.records if r.getMessage() == message)
    assert record.exc_info is not None
    assert world.files() == []


@pytest.mark.parametrize(
    ("table", "lost"), [("start_lists", "start list"), ("shakedown", "shakedown times")]
)
def test_the_mode_a_of_a_model_is_kept_when_data_disappears(world: World, caplog, table, lost):
    store_earlier_events(world)
    assert world.run(BEFORE_START, mode_a_model=SPEC).action == "mode_a"
    saved = world.path(0).read_bytes()
    world.data = event_data({**live_tables(), table: empty(table)})

    with caplog.at_level(logging.WARNING):
        decision = world.run(BEFORE_START + timedelta(hours=1), mode_a_model=SPEC)

    assert decision.action == "nothing"
    assert f"mode A of Rally Live (2022, round 5) is kept: no {lost}" in decision.message
    assert f"no {lost} any more" in caplog.text
    assert world.path(0).read_bytes() == saved


def test_a_model_that_fails_leaves_the_saved_mode_a_in_place(
    world: World, monkeypatch: pytest.MonkeyPatch
):
    store_earlier_events(world)
    assert world.run(BEFORE_START, mode_a_model=SPEC).action == "mode_a"
    saved = world.path(0).read_bytes()

    def boom(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(FeaturePredictor, "predict", boom)

    with pytest.raises(PredictionError, match="Rally Live .*: mode A failed: boom"):
        world.run(BEFORE_START + timedelta(hours=1), mode_a_model=SPEC)
    assert world.files() == [(2022, ROUND, 0)]
    assert world.path(0).read_bytes() == saved


# --- The dry run over the recorded 2022 Rally Japan ----------------------------------------------
#
# The fixture event (id 212) starts on 2022-11-10 and finishes on 2022-11-13, so its window is
# 2022-11-09 00:00 to 2022-11-15 00:00 UTC. The stages with times are SS1 (due 08:38 on the 10th),
# SS2 (22:02), SS16 (00:12 on the 13th) and SS19 (05:18); SS13 is cancelled. The server answers
# with the recording of the finished rally, but `fetch_event` only asks for the stage times of
# stages that are due, so the rally unfolds as `now` moves. A step costs about 0.4 s once the
# stages are due, so the walk is hourly only around the moments that matter (the window edges and
# the first step after each stage is due) and every midnight in between.

JAPAN = 212
WALK_START = utc(2022, 11, 8, 12)
WALK_END = utc(2022, 11, 15, 6)
WINDOW_FROM = utc(2022, 11, 9)
WINDOW_UNTIL = utc(2022, 11, 15)
# The first hourly step after the first car is due, and the stages completed then.
MODE_B_STEPS = {
    utc(2022, 11, 10, 9): 1,  # SS1, due 08:38
    utc(2022, 11, 10, 23): 2,  # SS2, due 22:02
    utc(2022, 11, 13, 1): 3,  # SS16, due 00:12 (SS13 is cancelled)
    utc(2022, 11, 13, 6): 4,  # SS19, due 05:18
}
SCORED_AT = utc(2022, 11, 20, 12)  # the rally is final and still in 2022
# The first hourly step after a stage is due: SS1, SS2, SS13 (cancelled), SS16, SS19.
DUE_STEPS = (utc(2022, 11, 10, 9), utc(2022, 11, 10, 23), utc(2022, 11, 12, 7), *MODE_B_STEPS)


def japan_client(raw: Path) -> tuple[WrcClient, FixtureTransport]:
    clock = FakeClock(WALK_START)
    transport = FixtureTransport(API)
    client = WrcClient(
        RawCache(raw),
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        now=clock.now,
    )
    return client, transport


def history_event(event_id: int, season: int, drivers: list[int], order: list[int]):
    """A small finished event with the real driver ids of the fixture: entry i drives `drivers[i]`.

    `order` lists the 1-based car numbers from first to last.
    """
    builder = EventBuilder(season=season, event_id=event_id)
    for car, driver in enumerate(drivers, start=1):
        builder.entry(car, driver, entry_list_order=car)
    builder.stage(1).stage(2)
    for number in (1, 2):
        for place, car in enumerate(order):
            builder.time(car, number, 60_000 + 1_000 * place)
    return builder.classify(*order).tables()


@pytest.fixture(scope="module")
def japan_tables(tmp_path_factory) -> Path:
    """Tables with the 2022 calendar (Japan not stored) and two stored events of 2021."""
    tables_dir = tmp_path_factory.mktemp("japan_tables")
    client, _ = japan_client(tmp_path_factory.mktemp("japan_raw_setup"))
    fixture = fetch_event(client, JAPAN, now=SCORED_AT)
    entries = fixture.tables["entries"]
    drivers = [int(d) for d in entries.loc[entries["is_rc1"], "driver_id"]]

    rows = []
    for event_id, start, order in (
        (9001, "2021-03-01", list(range(len(drivers), 0, -1))),  # the reverse of the entry order
        (9002, "2021-06-01", list(range(len(drivers), 0, -1))),
    ):
        tables = history_event(event_id, 2021, drivers, order)
        store.write_event_tables(tables_dir, 2021, event_id, tables)
        rows.append(
            {
                "season": 2021,
                "event_id": event_id,
                "round": len(rows) + 1,
                "name": f"History {event_id}",
                "country_iso3": "FIN",
                "start_date": start,
                "finish_date": start,
                "has_data": True,
            }
        )
    store.write_calendar(tables_dir, 2021, frame("events", rows))
    # Japan is not final on the 8th, so only the 2022 calendar is written.
    assert fetch_seasons(client, tables_dir, 2022, 2022, now=WALK_START) == []
    assert not store.read_calendar(tables_dir, 2022)["has_data"].any()
    return tables_dir


@dataclass
class Step:
    now: datetime
    decision: Decision
    requests: int


@dataclass
class Walk:
    tables_dir: Path
    output_dir: Path
    client: WrcClient
    transport: FixtureTransport
    steps: list[Step]
    round: int


def walk(
    tmp_path: Path,
    template: Path,
    moments: list[datetime],
    *,
    keep: bool = False,
) -> Walk:
    """`predict_next` at each moment with one client; the tables are a private copy."""
    tables_dir = tmp_path / "tables"
    shutil.copytree(template, tables_dir)
    output_dir = tmp_path / "output"
    client, transport = japan_client(tmp_path / "raw")
    round_number = int(store.read_calendar(tables_dir, 2022)["round"].iloc[0])
    steps = []
    for now in moments:
        before = len(transport.requests)
        decision = predict_next(client, tables_dir, output_dir, now=now, **MODELS)
        steps.append(Step(now, decision, len(transport.requests) - before))
    return Walk(tables_dir, output_dir, client, transport, steps, round_number)


def dry_run_moments() -> list[datetime]:
    """Every midnight, and hourly around the window edges and the first step after each stage is
    due (the step before and at it; the window edges also one step after)."""
    hour = timedelta(hours=1)
    key = {WALK_START, WALK_END}
    for edge in (WINDOW_FROM, WINDOW_UNTIL):
        key |= {edge - hour, edge, edge + hour}
    for step in DUE_STEPS:
        key |= {step - hour, step}
    moments = set()
    now = WALK_START
    while now <= WALK_END:
        if now.hour == 0 or now in key:
            moments.add(now)
        now += hour
    return sorted(moments)


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory, japan_tables) -> Walk:
    return walk(tmp_path_factory.mktemp("dry_run"), japan_tables, dry_run_moments())


def written(run: Walk) -> list[Step]:
    return [step for step in run.steps if step.decision.action != "nothing"]


def test_dry_run_requests_nothing_before_the_window_opens(dry_run: Walk):
    before = [step for step in dry_run.steps if step.now < WINDOW_FROM]
    assert before
    for step in before:
        assert step.requests == 0
        assert step.decision.action == "nothing"
        assert "its window opens 2022-11-09 00:00 UTC" in step.decision.message


def test_dry_run_fetches_the_event_at_every_step_in_the_window(dry_run: Walk):
    in_window = [step for step in dry_run.steps if WINDOW_FROM <= step.now < WINDOW_UNTIL]
    assert len(in_window) > 15
    assert all(step.requests > 0 for step in in_window)
    assert dry_run.steps[0].now == WALK_START
    assert dry_run.steps[-1].now == WALK_END


def test_dry_run_writes_mode_a_once_at_the_first_step_in_the_window(dry_run: Walk):
    mode_a = [step for step in written(dry_run) if step.decision.action == "mode_a"]
    assert [step.now for step in mode_a] == [WINDOW_FROM]
    path = mode_a[0].decision.path
    assert path == prediction_path(dry_run.output_dir, 2022, dry_run.round, 0)
    payload = read_json(path)
    assert payload["generated_at"] == WINDOW_FROM.isoformat(timespec="seconds")  # never rewritten
    assert payload["mode"] == "A"
    assert payload["event"]["event_id"] == JAPAN
    assert payload["inputs"]["history_events"] == 2
    assert payload["inputs"]["start_list"] == "Published"
    assert len(payload["predictions"]) == 9  # the starters of the first leg's start list


def test_dry_run_writes_one_mode_b_per_cutoff_at_the_first_step_after_it(dry_run: Walk):
    mode_b = {
        step.now: read_json(step.decision.path)["stages_completed"]
        for step in written(dry_run)
        if step.decision.action == "mode_b"
    }
    assert mode_b == MODE_B_STEPS
    names = [path.name for _, path in saved_predictions(dry_run.output_dir)]
    assert names == [f"2022-{dry_run.round:02d}-{n:02d}.json" for n in (0, 1, 2, 3, 4)]
    codes = [read_json(path)["cutoff"] for _, path in saved_predictions(dry_run.output_dir)][1:]
    assert [cutoff["stage_code"] for cutoff in codes] == ["SS1", "SS2", "SS16", "SS19"]
    assert all(cutoff["stages_planned"] == 5 for cutoff in codes)


def test_dry_run_does_nothing_at_every_other_step(dry_run: Walk):
    others = [step for step in dry_run.steps if step.decision.action == "nothing"]
    assert len(others) == len(dry_run.steps) - 5
    assert all(step.decision.message.startswith("Nothing to do: ") for step in others)
    # Mode A is recomputed until the first stage is due (08:38) and found unchanged each time.
    between_a_and_b = [step for step in others if WINDOW_FROM < step.now < utc(2022, 11, 10, 9)]
    assert utc(2022, 11, 10, 8) in {step.now for step in between_a_and_b}
    assert all("mode A of" in step.decision.message for step in between_a_and_b)
    assert all("is unchanged" in step.decision.message for step in between_a_and_b)
    # After that only the next completed stage matters.
    later = [step for step in others if utc(2022, 11, 10, 9) < step.now < WINDOW_UNTIL]
    assert utc(2022, 11, 12, 7) in {step.now for step in later}  # the cancelled SS13
    assert all("no new completed stage" in step.decision.message for step in later)


def test_dry_run_does_nothing_after_the_window(dry_run: Walk):
    after = [step for step in dry_run.steps if step.now >= WINDOW_UNTIL]
    assert len(after) >= 3
    for step in after:
        assert step.requests == 0
        assert step.decision.action == "nothing"
        assert "no event left in the 2022 calendar" in step.decision.message


def test_dry_run_latest_is_the_last_prediction(dry_run: Walk):
    latest = predictions_dir(dry_run.output_dir) / "latest.json"
    last = saved_predictions(dry_run.output_dir)[-1][1]
    assert latest.read_bytes() == last.read_bytes()


def test_dry_run_leaves_the_tables_alone(dry_run: Walk):
    assert not store.read_calendar(dry_run.tables_dir, 2022)["has_data"].any()
    assert not any((dry_run.tables_dir / "entries" / "2022").glob("*"))


def test_dry_run_scores_and_shows_the_stored_event(dry_run: Walk, tmp_path: Path):
    # Phase 2 of the workflow: the rally is final and `wrc fetch` stores it.
    client = dry_run.client
    data = fetch_single_event(client, dry_run.tables_dir, JAPAN, now=SCORED_AT)
    assert data.final
    assert store.read_calendar(dry_run.tables_dir, 2022)["has_data"].all()

    history = evaluate_predictions(dry_run.output_dir, dry_run.tables_dir, now=SCORED_AT)
    assert write_history(history, dry_run.output_dir) is True
    assert len(history["events"]) == 1
    entry = history["events"][0]
    assert entry["event"]["event_id"] == JAPAN
    assert [p["stages_completed"] for p in entry["predictions"]] == [0, 1, 2, 3, 4]
    assert [p["mode"] for p in entry["predictions"]] == ["A", "B", "B", "B", "B"]
    assert all(p["scores"]["mae"] is not None for p in entry["predictions"])
    assert history["summary"]["mode_a"]["predictions"] == 1
    assert history["summary"]["mode_b"]["predictions"] == 4
    assert entry["mode_b_mean"]["predictions"] == 4
    final = entry["predictions"][-1]
    assert final["stage_code"] == "SS19"
    assert final["scores"]["winner_hit"] == 1  # after the last stage the order picks the winner

    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Test\n\n{PREDICTION_START}\n{PREDICTION_END}\n\n{SCORE_START}\n{SCORE_END}\n",
        encoding="utf-8",
    )
    assert update_readme(readme, dry_run.output_dir) is True
    text = readme.read_text(encoding="utf-8")
    block = text.split(PREDICTION_START)[1].split(PREDICTION_END)[0]
    assert "Rally Japan" in block
    assert "after SS19 (4 of 5 stages" in block
    assert "| Pos | No. | Driver | Team | Now | Gap | Result |" in block
    scores = text.split(SCORE_START)[1].split(SCORE_END)[0]
    assert "| Position score | Before the start | During the rally (mean) |" in scores
    assert "Average (1 rally)" in scores
    assert update_readme(readme, dry_run.output_dir) is False
    assert write_history(history, dry_run.output_dir) is False


def test_dry_run_variant_dropped_runs_write_only_the_newest_cutoff(tmp_path, japan_tables):
    moments = [
        utc(2022, 11, 9),  # mode A
        utc(2022, 11, 10, 9),  # SS1
        utc(2022, 11, 13, 1),  # SS2 and SS16 are done: only the newest one
        utc(2022, 11, 13, 2),
    ]
    run = walk(tmp_path, japan_tables, moments)

    assert [step.decision.action for step in run.steps] == ["mode_a", "mode_b", "mode_b", "nothing"]
    names = [path.name for _, path in saved_predictions(run.output_dir)]
    assert names == [f"2022-{run.round:02d}-{n:02d}.json" for n in (0, 1, 3)]
    assert "SS16 (3 stages completed)" in run.steps[2].decision.message


def test_dry_run_variant_first_run_after_ss1_has_no_mode_a(tmp_path, japan_tables, caplog):
    moments = [utc(2022, 11, 10, 9), utc(2022, 11, 10, 10), utc(2022, 11, 10, 23)]
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        run = walk(tmp_path, japan_tables, moments)

    assert [step.decision.action for step in run.steps] == ["mode_b", "nothing", "mode_b"]
    names = [path.name for _, path in saved_predictions(run.output_dir)]
    assert names == [f"2022-{run.round:02d}-{n:02d}.json" for n in (1, 2)]
    # Warned once, by the run that wrote the first prediction of the event; later runs stay quiet.
    assert caplog.text.count("no mode A before the first completed stage; skipped") == 1
    first = read_json(run.steps[0].decision.path)
    assert first["mode"] == "B"
    assert first["inputs"]["history_events"] == 2
