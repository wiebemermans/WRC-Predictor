"""The rehearsal of the first live rally: a made-up Rallye Monte-Carlo 2027 (`monte_carlo_2027`).

`predict_next` walks over the rally with the clock, through the real client, fetch and parsing,
from new year without a 2027 calendar to the finish; the stored event is then evaluated and put
in a README. The variants cover what the walk does not meet: publications that are late or
missing, and other class names. After that the faults of a live weekend: a failing API, half
published answers, times corrected later and runs that GitHub did not start.
"""

import json
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from monte_carlo_2027 import (
    CANCELLED_STAGE,
    CARS,
    ENTRIES_PATH,
    EVENT_ID,
    HISTORY_ORDER,
    INTERRUPTED_STAGE,
    ITINERARY_ID,
    ITINERARY_PATH,
    NON_STARTER,
    REJOINING_CAR,
    REJOINS_ON,
    RETIRED_CAR,
    RETIRED_ON,
    SEASON,
    SHAKEDOWN_PATH,
    STAGE_DUE,
    STAGES,
    STARTERS,
    STOPPED_ON,
    TIMED_STAGES,
    Correction,
    MonteCarlo2027,
    RallyTransport,
    done_at,
    rally_client,
    running_at,
    stage_path,
    utc,
    write_history_season,
)

from wrc_predictor.data import store
from wrc_predictor.data.client import MAX_ATTEMPTS, WrcApiError, WrcClient
from wrc_predictor.data.fetch import fetch_seasons, fetch_single_event
from wrc_predictor.data.parse import looks_like_top_class
from wrc_predictor.evaluation.history import evaluate_predictions, write_history
from wrc_predictor.live import (
    STAGE_TIMES_WAIT,
    Decision,
    PredictionError,
    predict_next,
)
from wrc_predictor.models.predict import prediction_path, predictions_dir, saved_predictions
from wrc_predictor.output import read_json
from wrc_predictor.readme import (
    PREDICTION_END,
    PREDICTION_START,
    SCORE_END,
    SCORE_START,
    update_readme,
)

MODELS = {"mode_a_model": "championship", "mode_b_model": "current_order"}
NEW_YEAR = utc(2027, 1, 1, 6)
WINDOW_FROM = utc(2027, 1, 20)
BEFORE_START = utc(2027, 1, 20, 23)
SCORED_AT = utc(2027, 1, 27, 6)


@pytest.fixture(scope="module")
def history_tables(tmp_path_factory) -> Path:
    """Tables with the stored 2026 season and no 2027 calendar."""
    tables_dir = tmp_path_factory.mktemp("history_tables")
    write_history_season(tables_dir)
    return tables_dir


@pytest.fixture(scope="module")
def tables_2027(tmp_path_factory, history_tables) -> Path:
    """The history plus the 2027 calendar, as `wrc fetch` writes it in January."""
    tables_dir = tmp_path_factory.mktemp("tables_2027") / "tables"
    shutil.copytree(history_tables, tables_dir)
    client, _ = rally_client(tmp_path_factory.mktemp("calendar_raw"), MonteCarlo2027(), NEW_YEAR)
    assert fetch_seasons(client, tables_dir, SEASON, SEASON, now=NEW_YEAR) == []
    return tables_dir


@dataclass
class Run:
    """One rally, one client and one output folder; `at` does one `predict --next`."""

    tables_dir: Path
    output_dir: Path
    client: WrcClient
    transport: RallyTransport

    def at(self, now: datetime) -> Decision:
        self.transport.now = now
        return predict_next(self.client, self.tables_dir, self.output_dir, now=now, **MODELS)

    def payload(self, stages_completed: int) -> dict:
        return read_json(prediction_path(self.output_dir, SEASON, 1, stages_completed))

    def files(self) -> list[str]:
        return [path.name for _, path in saved_predictions(self.output_dir)]


def new_run(tmp_path: Path, template: Path, rally: MonteCarlo2027) -> Run:
    tables_dir = tmp_path / "tables"
    shutil.copytree(template, tables_dir)
    client, transport = rally_client(tmp_path / "raw", rally, NEW_YEAR)
    return Run(tables_dir, tmp_path / "output", client, transport)


def car_numbers(payload: dict) -> list[int]:
    return [int(row["car_number"]) for row in payload["predictions"]]


def row_of(payload: dict, car: int) -> dict:
    return next(row for row in payload["predictions"] if row["car_number"] == str(car))


# --- The walk over the whole rally ---------------------------------------------------------------

LATE_SHAKEDOWN = utc(2027, 1, 20, 17)
START_LIST = utc(2027, 1, 20, 10)


@dataclass
class Step:
    decision: Decision
    files: list[str]
    mode_a: dict | None


@pytest.fixture(scope="module")
def walk(tmp_path_factory, tables_2027) -> tuple[Run, dict[datetime, Step]]:
    """Every moment that matters, in order. The shakedown is published late."""
    rally = MonteCarlo2027(start_list_at=START_LIST, shakedown_at=LATE_SHAKEDOWN)
    run = new_run(tmp_path_factory.mktemp("walk"), tables_2027, rally)
    moments = [
        utc(2027, 1, 19, 12),
        WINDOW_FROM,  # entry list, no start list, no shakedown
        utc(2027, 1, 20, 12),  # start list
        utc(2027, 1, 20, 18),  # shakedown
        BEFORE_START,
    ]
    for number in STAGES:
        moments += [running_at(number), done_at(number)]
    moments += [utc(2027, 1, 25, 12), utc(2027, 1, 26)]
    steps = {}
    for now in moments:
        decision = run.at(now)
        mode_a = run.payload(0) if now <= BEFORE_START else None
        steps[now] = Step(decision, run.files(), mode_a)
    return run, steps


def test_new_year_without_a_2027_calendar_fails_with_the_fix(tmp_path, history_tables):
    run = new_run(tmp_path, history_tables, MonteCarlo2027())
    with pytest.raises(PredictionError, match=r"No calendar for 2027 .*run `wrc fetch` first"):
        run.at(NEW_YEAR)
    assert run.transport.requests == []
    assert run.files() == []


def test_the_new_calendar_waits_for_the_window(tmp_path, tables_2027):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    decision = run.at(NEW_YEAR)
    assert decision.action == "nothing"
    assert "next event is Rallye Monte-Carlo (2027, round 1)" in decision.message
    assert "its window opens 2027-01-20 00:00 UTC" in decision.message
    assert run.transport.requests == []


def test_without_an_entry_list_nothing_is_written(tmp_path, tables_2027):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027(entry_list_at=None))
    decision = run.at(WINDOW_FROM)
    assert decision.action == "nothing"
    assert "has no entry list yet" in decision.message
    assert run.files() == []


def test_without_a_start_list_every_rc1_entry_is_predicted(walk):
    run, steps = walk
    assert steps[utc(2027, 1, 19, 12)].decision.action == "nothing"
    step = steps[WINDOW_FROM]
    assert step.decision.action == "mode_a"
    assert step.decision.path == prediction_path(run.output_dir, SEASON, 1, 0)
    assert step.mode_a["inputs"]["start_list"] is None
    assert step.mode_a["inputs"]["shakedown_cars"] == 0
    assert NON_STARTER in car_numbers(step.mode_a)
    assert len(step.mode_a["predictions"]) == len(STARTERS) + 1 == 11


def test_the_start_list_rewrites_mode_a_without_the_non_starter(walk):
    _, steps = walk
    step = steps[utc(2027, 1, 20, 12)]
    assert step.decision.action == "mode_a"
    assert step.mode_a["inputs"]["start_list"] == "Published"
    assert step.mode_a["inputs"]["shakedown_cars"] == 0
    assert sorted(car_numbers(step.mode_a)) == sorted(STARTERS)


def test_a_late_shakedown_rewrites_mode_a_once(walk):
    _, steps = walk
    step = steps[utc(2027, 1, 20, 18)]
    assert step.decision.action == "mode_a"
    assert step.mode_a["inputs"]["shakedown_cars"] == len(STARTERS)
    assert row_of(step.mode_a, 1)["best_shakedown_ms"] == 120_300
    assert "mode A of" in steps[BEFORE_START].decision.message
    assert "is unchanged" in steps[BEFORE_START].decision.message
    assert steps[BEFORE_START].mode_a == step.mode_a


def test_a_missing_shakedown_does_not_hold_back_mode_a(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027(shakedown_at=None))
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(BEFORE_START).action == "mode_a"
    assert "no shakedown times" in caplog.text
    payload = run.payload(0)
    assert payload["inputs"]["shakedown_cars"] == 0
    assert {row["best_shakedown_ms"] for row in payload["predictions"]} == {None}


def test_renumbered_drivers_keep_their_championship_history(walk):
    _, steps = walk
    payload = steps[BEFORE_START].mode_a
    assert payload["inputs"]["history_events"] == 2
    # The 2026 results only know the old person ids, so the names have to link them.
    assert car_numbers(payload) == [car for car in HISTORY_ORDER if car in STARTERS]
    assert {row["driver_id"] for row in payload["predictions"]} == {
        CARS[car - 1].person_id for car in STARTERS
    }


def test_every_timed_stage_gives_exactly_one_mode_b(walk):
    run, steps = walk
    for count, number in enumerate(TIMED_STAGES, start=1):
        step = steps[done_at(number)]
        assert step.decision.action == "mode_b"
        assert step.decision.path == prediction_path(run.output_dir, SEASON, 1, count)
        payload = run.payload(count)
        assert payload["cutoff"]["stage_code"] == f"SS{number}"
        assert payload["cutoff"]["stages_planned"] == len(STAGES)
        assert payload["stages_completed"] == count
    assert run.files() == [f"2027-01-{count:02d}.json" for count in range(len(TIMED_STAGES) + 1)]


def test_a_running_stage_writes_nothing(walk):
    _, steps = walk
    for number in STAGES[1:]:
        step = steps[running_at(number)]
        assert step.decision.action == "nothing", number
        assert "no new completed stage" in step.decision.message


def test_the_first_running_stage_leaves_mode_a_final(walk):
    _, steps = walk
    step = steps[running_at(1)]
    assert step.decision.action == "nothing"
    assert "is final: the first stage has started" in step.decision.message


def test_a_cancelled_stage_gives_no_prediction(walk):
    run, steps = walk
    step = steps[done_at(CANCELLED_STAGE)]
    assert step.decision.action == "nothing"
    assert "latest prediction after 5 stage(s)" in step.decision.message
    assert step.files == steps[done_at(CANCELLED_STAGE - 1)].files
    assert run.payload(6)["cutoff"]["stage_code"] == f"SS{CANCELLED_STAGE + 1}"


def test_an_interrupted_stage_counts_with_its_notional_times(walk):
    run, _ = walk
    count = TIMED_STAGES.index(INTERRUPTED_STAGE) + 1
    payload = run.payload(count)
    assert payload["cutoff"]["stage_code"] == f"SS{INTERRUPTED_STAGE}"
    notional = row_of(payload, 7)  # did not drive the stage, got a notional time
    assert notional["running"] is True
    assert notional["stages_missed"] == 0
    assert notional["total_ms"] > row_of(run.payload(count - 1), 7)["total_ms"]


def test_a_retired_car_drops_to_the_end(walk):
    run, _ = walk
    before = row_of(run.payload(TIMED_STAGES.index(RETIRED_ON)), RETIRED_CAR)
    assert before["running"] is True
    for count in (TIMED_STAGES.index(RETIRED_ON) + 1, len(TIMED_STAGES)):
        payload = run.payload(count)
        row = row_of(payload, RETIRED_CAR)
        assert row["running"] is False
        assert row["current_position"] == len(STARTERS)
        assert row["gap_to_leader_ms"] is None
        assert car_numbers(payload)[-1] == RETIRED_CAR


def test_a_returning_car_counts_its_penalty_times_only_after_rejoining(walk):
    run, _ = walk
    stopped = TIMED_STAGES.index(STOPPED_ON) + 1
    for count in (stopped, stopped + 1):  # SS7 and SS8, as published before the rejoin
        row = row_of(run.payload(count), REJOINING_CAR)
        assert (row["running"], row["rejoined"]) == (False, False)
    back = run.payload(TIMED_STAGES.index(REJOINS_ON) + 1)
    row = row_of(back, REJOINING_CAR)
    assert (row["running"], row["rejoined"], row["stages_missed"]) == (True, True, 2)
    # Two penalties of ten minutes put it behind every car that kept going.
    assert row["current_position"] == len(STARTERS) - 1
    assert row["gap_to_leader_ms"] > 1_200_000


def test_after_the_finish_the_run_moves_on_to_the_next_rally(walk):
    run, steps = walk
    assert "no new completed stage" in steps[utc(2027, 1, 25, 12)].decision.message
    final = steps[utc(2027, 1, 26)].decision
    assert final.action == "nothing"
    assert "next event is Rally Sweden (2027, round 2)" in final.message
    latest = predictions_dir(run.output_dir) / "latest.json"
    assert latest.read_bytes() == saved_predictions(run.output_dir)[-1][1].read_bytes()


def test_the_finished_rally_is_stored_scored_and_shown(walk, tmp_path):
    run, _ = walk
    run.transport.now = SCORED_AT
    data = fetch_single_event(run.client, run.tables_dir, EVENT_ID, now=SCORED_AT)
    assert data.final
    calendar = store.read_calendar(run.tables_dir, SEASON)
    assert calendar.set_index("event_id").loc[EVENT_ID, "has_data"]

    history = evaluate_predictions(run.output_dir, run.tables_dir, now=SCORED_AT)
    assert write_history(history, run.output_dir) is True
    (entry,) = history["events"]
    assert entry["event"]["event_id"] == EVENT_ID
    assert [p["stages_completed"] for p in entry["predictions"]] == list(
        range(len(TIMED_STAGES) + 1)
    )
    assert history["summary"]["mode_a"]["predictions"] == 1
    assert history["summary"]["mode_b"]["predictions"] == len(TIMED_STAGES)
    assert entry["predictions"][0]["not_in_result"] == []
    assert entry["predictions"][-1]["scores"]["mae"] == 0  # the order after the last stage
    status = {int(row["car_number"]): row["status"] for row in entry["results"]}
    assert status[RETIRED_CAR] == "not_classified"
    assert status[REJOINING_CAR] == "classified"

    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Test\n\n{PREDICTION_START}\n{PREDICTION_END}\n\n{SCORE_START}\n{SCORE_END}\n",
        encoding="utf-8",
    )
    assert update_readme(readme, run.output_dir) is True
    text = readme.read_text(encoding="utf-8")
    block = text.split(PREDICTION_START)[1].split(PREDICTION_END)[0]
    assert "**Rallye Monte-Carlo 2027** (round 1, 2027-01-21 to 2027-01-24)" in block
    assert "after SS16 (15 of 16 stages" in block
    assert "Aline EXAMPLE" in block
    assert "| DNF |" in block
    scores = text.split(SCORE_START)[1].split(SCORE_END)[0]
    assert "Last rally: Rallye Monte-Carlo 2027 (round 1)" in scores
    assert "Average (1 rally)" in scores


# --- Class names ---------------------------------------------------------------------------------


def test_all_cars_labelled_rc1_are_predicted(walk):
    _, steps = walk
    numbers = car_numbers(steps[BEFORE_START].mode_a)
    assert {CARS[number - 1].kind for number in numbers} == {"wrc27", "kit"}


def test_kit_cars_under_another_class_name_are_left_out_with_a_warning(
    tmp_path, tables_2027, caplog
):
    rally = MonteCarlo2027(kit_classes=("Rally1", "Rally2-WRC-Kit"))
    run = new_run(tmp_path, tables_2027, rally)
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(BEFORE_START).action == "mode_a"
    assert sorted(car_numbers(run.payload(0))) == [1, 2, 3, 4, 5, 6]
    warnings = [r.getMessage() for r in caplog.records if "is not RC1" in r.getMessage()]
    assert len(warnings) == 5  # one per kit car on the entry list
    assert (
        "car 7 (Gaia NOBODY) is not RC1 but looks like Rally1/WRC27 "
        "(group 'Rally1', class 'Rally2-WRC-Kit')" in warnings[0]
    )


@pytest.mark.parametrize(
    "label",
    ["Rally1", "RALLY 1", "Rally1 Kit", "Rally2 Kit", "Rally2-WRC-Kit", "WRC27", "WRC1", "RC1 Kit"],
)
def test_labels_that_look_like_the_top_class(label):
    assert looks_like_top_class(label, None)
    assert looks_like_top_class("Other", f"Other, {label}")


@pytest.mark.parametrize(
    "label",
    ["WRC", "WRC2", "WRC3", "WRC2 Challenger", "RC2", "RC3", "RC4", "RC5", "RGT", "R3", "R5"]
    + ["Rally2", "Rally3", "Rally4", "Rally4 / R2", "Rally5 / R1", "Rally10", "JRCar1", "NAT4"],
)
def test_existing_lower_classes_do_not_look_like_the_top_class(label):
    assert not looks_like_top_class(label, label)


def test_no_class_of_the_recorded_rally_warns_except_rally1():
    api = Path(__file__).parent / "fixtures" / "api" / "events"
    event = json.loads((api / "212.json").read_text(encoding="utf-8"))
    names = {item["name"] for item in event["eventClasses"]}
    assert {name for name in names if looks_like_top_class(None, name)} == {"Rally1"}
    entries = json.loads((api / "212/rallies/238/entries.json").read_text(encoding="utf-8"))
    others = [e for e in entries if e["group"]["name"] != "RC1"]
    assert others
    for entry in others:
        assert not looks_like_top_class(
            entry["group"]["name"], ", ".join(item["name"] for item in entry["eventClasses"])
        )


def test_the_normal_field_gives_no_class_warning(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        run.at(BEFORE_START)
    assert "is not RC1" not in caplog.text


def test_no_recognised_class_fails_the_run(tmp_path, tables_2027, caplog):
    label = ("Rally1", "WRC27")
    run = new_run(tmp_path, tables_2027, MonteCarlo2027(wrc27_classes=label, kit_classes=label))
    with pytest.raises(PredictionError, match="has entries but no RC1 entry"):
        run.at(BEFORE_START)
    assert run.files() == []
    assert caplog.text.count("is not RC1") == len(STARTERS) + 1  # every car is named


# --- A failing API -------------------------------------------------------------------------------

FAULTY_PATHS = {
    "entries": ENTRIES_PATH,
    "itinerary": ITINERARY_PATH,
    "stagetimes": stage_path(2, "stagetimes"),
}
FAULTS = {
    "429": httpx.Response(429, headers={"Retry-After": "1"}),
    "500": httpx.Response(500, json={"error": "Internal error"}),
    "timeout": httpx.ReadTimeout("timed out"),
}


def output_bytes(run: Run) -> dict[str, bytes]:
    """Every file under the output folder, temporary files included."""
    return {
        str(path.relative_to(run.output_dir)): path.read_bytes()
        for path in run.output_dir.rglob("*")
        if path.is_file()
    }


def run_after_the_first_stage(tmp_path: Path, template: Path) -> Run:
    """A run with mode A and the mode B prediction after SS1 saved."""
    run = new_run(tmp_path, template, MonteCarlo2027())
    assert run.at(BEFORE_START).action == "mode_a"
    assert run.at(done_at(1)).action == "mode_b"
    return run


@pytest.mark.parametrize("path", FAULTY_PATHS.values(), ids=FAULTY_PATHS)
def test_a_passing_api_fault_is_retried_and_the_prediction_is_written(
    tmp_path, tables_2027, path, caplog
):
    run = run_after_the_first_stage(tmp_path, tables_2027)
    healthy = run.transport.rally.responses(done_at(2))[path]
    run.transport.overrides[path] = [*FAULTS.values(), httpx.Response(200, json=healthy)]
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.data.client"):
        assert run.at(done_at(2)).action == "mode_b"
    assert run.transport.overrides[path] == []
    for attempt, failure in enumerate(("HTTP 429", "HTTP 500", "ReadTimeout: timed out"), 1):
        assert f"{failure} for " in caplog.text
        assert f"(attempt {attempt}/{MAX_ATTEMPTS})" in caplog.text
    assert run.payload(2)["cutoff"]["stage_code"] == "SS2"
    assert len(run.payload(2)["predictions"]) == len(STARTERS)


@pytest.mark.parametrize("fault", FAULTS.values(), ids=FAULTS)
@pytest.mark.parametrize("path", FAULTY_PATHS.values(), ids=FAULTY_PATHS)
def test_a_lasting_api_fault_fails_the_run_and_the_next_one_catches_up(
    tmp_path, tables_2027, path, fault
):
    run = run_after_the_first_stage(tmp_path, tables_2027)
    before = output_bytes(run)
    run.transport.overrides[path] = fault
    requests = len(run.transport.requests)
    endpoint = path.split("__")[0].removesuffix(".json")
    with pytest.raises(WrcApiError, match=rf"Failed after {MAX_ATTEMPTS} attempts: .*{endpoint}"):
        run.at(done_at(2))
    assert run.transport.requests[requests:].count(path) == MAX_ATTEMPTS
    assert output_bytes(run) == before

    del run.transport.overrides[path]
    assert run.at(done_at(2)).action == "mode_b"
    assert run.files() == ["2027-01-00.json", "2027-01-01.json", "2027-01-02.json"]


# --- Half published answers ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (ENTRIES_PATH, []),
        (ITINERARY_PATH, {"itineraryId": ITINERARY_ID, "eventId": EVENT_ID, "itineraryLegs": []}),
    ],
    ids=["no entries", "no legs"],
)
def test_an_empty_entry_list_or_itinerary_waits(tmp_path, tables_2027, path, body):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    for now, action in ((BEFORE_START, "mode_a"), (done_at(1), "mode_b")):
        before = output_bytes(run)
        run.transport.overrides[path] = httpx.Response(200, json=body)
        decision = run.at(now)
        assert decision.action == "nothing"
        assert "has no entry list yet" in decision.message
        assert output_bytes(run) == before
        del run.transport.overrides[path]
        assert run.at(now).action == action
    assert run.files() == ["2027-01-00.json", "2027-01-01.json"]


@pytest.mark.parametrize(
    ("stage", "message"),
    [(1, "is final: the first stage has started"), (2, "latest prediction after 1 stage(s)")],
)
def test_a_completed_stage_without_stage_times_is_not_predicted(
    tmp_path, tables_2027, stage, message, caplog
):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    run.at(BEFORE_START)
    if stage > 1:
        run.at(done_at(stage - 1))
    before = output_bytes(run)
    path = stage_path(stage, "stagetimes")
    run.transport.overrides[path] = httpx.Response(200, json=[])
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        decision = run.at(done_at(stage))
    assert decision.action == "nothing"
    assert message in decision.message
    assert f"completed stage(s) without stage times: {7000 + stage}" in caplog.text
    assert output_bytes(run) == before

    del run.transport.overrides[path]
    assert run.at(done_at(stage)).action == "mode_b"
    assert run.payload(stage)["cutoff"]["stage_code"] == f"SS{stage}"


@pytest.mark.parametrize(
    "body",
    ["", {"startListId": 2001, "publishedStatus": "Published", "startListItems": []}],
    ids=["empty string", "no cars"],
)
def test_an_unusable_start_list_predicts_every_entry_until_it_is_there(
    tmp_path, tables_2027, body, caplog
):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    path = f"events/{EVENT_ID}/startLists/2001.json"
    run.transport.overrides[path] = httpx.Response(200, json=body)
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(BEFORE_START).action == "mode_a"
    assert "no start list for leg(s) 1" in caplog.text
    assert run.payload(0)["inputs"]["start_list"] is None
    assert NON_STARTER in car_numbers(run.payload(0))

    del run.transport.overrides[path]
    assert run.at(BEFORE_START).action == "mode_a"
    assert run.payload(0)["inputs"]["start_list"] == "Published"
    assert sorted(car_numbers(run.payload(0))) == sorted(STARTERS)


def test_an_empty_shakedown_is_filled_in_by_a_later_run(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    run.transport.overrides[SHAKEDOWN_PATH] = httpx.Response(200, json=[])
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(BEFORE_START).action == "mode_a"
    assert "no shakedown times" in caplog.text
    assert run.payload(0)["inputs"]["shakedown_cars"] == 0

    del run.transport.overrides[SHAKEDOWN_PATH]
    assert run.at(BEFORE_START).action == "mode_a"
    assert run.payload(0)["inputs"]["shakedown_cars"] == len(STARTERS)


# --- Times that change later ---------------------------------------------------------------------


def test_a_correction_leaves_the_written_file_and_counts_in_the_next_one(tmp_path, tables_2027):
    corrected_at = done_at(2) + timedelta(minutes=10)
    rally = MonteCarlo2027(corrections=(Correction(2, 1, 60_000, corrected_at),))
    run = new_run(tmp_path, tables_2027, rally)
    run.at(BEFORE_START)
    run.at(done_at(2))
    before = output_bytes(run)

    decision = run.at(corrected_at)  # before SS3: the correction alone is no news
    assert decision.action == "nothing"
    assert "latest prediction after 2 stage(s)" in decision.message
    assert output_bytes(run) == before

    assert run.at(done_at(3)).action == "mode_b"
    for name, body in before.items():
        if name.endswith(("-00.json", "-02.json")):
            assert output_bytes(run)[name] == body
    old, new = row_of(run.payload(2), 1), row_of(run.payload(3), 1)
    third = MonteCarlo2027().responses(done_at(3))[stage_path(3, "stagetimes")]
    stage_3 = next(r["elapsedDurationMs"] for r in third if r["entryId"] == CARS[0].entry_id)
    assert new["total_ms"] == old["total_ms"] + stage_3 + 60_000
    assert new["current_position"] > old["current_position"]


# --- Runs that GitHub did not start --------------------------------------------------------------

# About what GitHub started in December 2026 (docs/automation.md, "Sparse scheduled runs").
SPARSE_RUNS = [utc(2027, 1, day, hour, 30) for day in (20, 21, 22, 23, 24) for hour in (2, 11, 20)]


def test_three_runs_a_day_predict_only_the_newest_stage(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        written = [run.at(now) for now in SPARSE_RUNS]
    counts = [0, 0, 1, 2, 4, 7, 9, 12, 14, 15]
    assert [d.path.name for d in written if d.path] == [f"2027-01-{n:02d}.json" for n in counts]
    assert run.files() == [f"2027-01-{n:02d}.json" for n in sorted(set(counts))]
    assert run.payload(4)["cutoff"]["stage_code"] == "SS4"
    assert run.payload(7)["cutoff"]["stage_code"] == "SS8"
    assert "no mode A" not in caplog.text


def test_a_missed_mode_a_is_reported_once(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        actions = [run.at(now).action for now in (done_at(2), done_at(2), done_at(3), done_at(4))]
    assert actions == ["mode_b", "nothing", "mode_b", "mode_b"]
    assert caplog.text.count("no mode A before the first completed stage; skipped") == 1
    assert run.files() == ["2027-01-02.json", "2027-01-03.json", "2027-01-04.json"]


def test_a_first_run_after_the_finish_predicts_only_the_end(tmp_path, tables_2027, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(utc(2027, 1, 25, 23, 30)).action == "mode_b"
        assert run.at(utc(2027, 1, 25, 23, 45)).action == "nothing"
    assert caplog.text.count("no mode A before the first completed stage; skipped") == 1
    assert run.files() == [f"2027-01-{len(TIMED_STAGES):02d}.json"]


def test_a_first_run_after_the_event_is_final_predicts_nothing(tmp_path, tables_2027):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    decision = run.at(utc(2027, 1, 26))
    assert decision.action == "nothing"
    assert "next event is Rally Sweden (2027, round 2)" in decision.message
    assert run.transport.requests == []
    assert run.files() == []


# --- Data that disappears before the start -------------------------------------------------------

START_LIST_PATH = f"events/{EVENT_ID}/startLists/2001.json"


@pytest.mark.parametrize(
    ("path", "body", "lost"),
    [(START_LIST_PATH, "", "start list"), (SHAKEDOWN_PATH, [], "shakedown times")],
    ids=["start list", "shakedown"],
)
def test_mode_a_is_kept_when_data_disappears(tmp_path, tables_2027, path, body, lost, caplog):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    assert run.at(BEFORE_START).action == "mode_a"
    before = output_bytes(run)

    run.transport.overrides[path] = httpx.Response(200, json=body)
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        decision = run.at(BEFORE_START + timedelta(hours=1))
    assert decision.action == "nothing"
    assert f"mode A of Rallye Monte-Carlo (2027, round 1) is kept: no {lost}" in decision.message
    assert f"no {lost} any more" in caplog.text
    assert output_bytes(run) == before


def test_mode_a_follows_a_withdrawn_car_and_a_new_start_list(tmp_path, tables_2027):
    run = new_run(tmp_path, tables_2027, MonteCarlo2027())
    assert run.at(BEFORE_START).action == "mode_a"
    start_list = run.transport.rally.responses(BEFORE_START)[START_LIST_PATH]
    items = [i for i in start_list["startListItems"] if i["entryId"] != CARS[1].entry_id]
    run.transport.overrides[START_LIST_PATH] = httpx.Response(
        200, json={**start_list, "startListItems": items}
    )
    assert run.at(BEFORE_START + timedelta(hours=1)).action == "mode_a"
    assert sorted(car_numbers(run.payload(0))) == [car for car in STARTERS if car != 2]


# --- Stage times that are not complete yet -------------------------------------------------------


def publish_only(run: Run, stage: int, now: datetime, cars: int) -> None:
    """From now on the API gives the stage times of the first `cars` rows of the stage only."""
    path = stage_path(stage, "stagetimes")
    rows = run.transport.rally.responses(now)[path]
    run.transport.overrides[path] = httpx.Response(200, json=rows[:cars])


def run_until(tmp_path: Path, template: Path, last_stage: int) -> Run:
    """Mode A and a mode B after every stage up to `last_stage`."""
    run = new_run(tmp_path, template, MonteCarlo2027())
    run.at(BEFORE_START)
    for number in range(1, last_stage + 1):
        run.at(done_at(number))
    return run


@pytest.mark.parametrize("stage", [1, 2])
def test_a_completed_stage_with_some_of_the_times_is_waited_for(tmp_path, tables_2027, stage):
    run = run_until(tmp_path, tables_2027, stage - 1)
    before = output_bytes(run)
    publish_only(run, stage, done_at(stage), 5)

    decision = run.at(done_at(stage))
    assert decision.action == "nothing"
    assert decision.message == (
        f"Nothing to do: waiting for the times of SS{stage}: 5 of {len(STARTERS)} running cars"
    )
    assert output_bytes(run) == before

    del run.transport.overrides[stage_path(stage, "stagetimes")]
    assert run.at(done_at(stage)).action == "mode_b"
    assert all(row["running"] for row in run.payload(stage)["predictions"])
    assert len(run.payload(stage)["predictions"]) == len(STARTERS)


def test_an_incomplete_stage_is_predicted_after_the_wait(tmp_path, tables_2027, caplog):
    run = run_until(tmp_path, tables_2027, 1)
    publish_only(run, 2, done_at(2), 5)
    deadline = STAGE_DUE[2][1] + STAGE_TIMES_WAIT
    assert run.at(deadline - timedelta(seconds=1)).action == "nothing"
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(deadline).action == "mode_b"
    assert "SS2 has times of 5 of 10 running cars" in caplog.text
    assert sum(row["running"] for row in run.payload(2)["predictions"]) == 5


@pytest.mark.parametrize(("missing", "action"), [(2, "mode_b"), (3, "nothing")])
def test_a_few_cars_without_a_time_do_not_hold_back(tmp_path, tables_2027, missing, action):
    run = run_until(tmp_path, tables_2027, 1)
    publish_only(run, 2, done_at(2), len(STARTERS) - missing)
    assert run.at(done_at(2)).action == action


def test_an_earlier_stage_without_times_is_waited_for(tmp_path, tables_2027, caplog):
    run = run_until(tmp_path, tables_2027, 2)
    before = output_bytes(run)
    publish_only(run, 3, done_at(3), 0)

    decision = run.at(done_at(4))
    assert decision.action == "nothing"
    assert "waiting for the times of SS3: 0 of 10 running cars" in decision.message
    assert output_bytes(run) == before

    with caplog.at_level(logging.WARNING, logger="wrc_predictor.live"):
        assert run.at(STAGE_DUE[3][1] + STAGE_TIMES_WAIT).action == "mode_b"
    assert "SS3 has times of 0 of 10 running cars" in caplog.text
    assert run.payload(3)["cutoff"]["stage_code"] == "SS4"

    del run.transport.overrides[stage_path(3, "stagetimes")]
    assert run.at(done_at(4) + timedelta(hours=1)).action == "mode_b"
    assert run.payload(4)["stages_completed"] == 4


def test_an_interrupted_stage_waits_for_its_notional_times(tmp_path, tables_2027):
    run = run_until(tmp_path, tables_2027, INTERRUPTED_STAGE - 1)
    publish_only(run, INTERRUPTED_STAGE, done_at(INTERRUPTED_STAGE), 2)  # cars that drove it
    decision = run.at(done_at(INTERRUPTED_STAGE))
    assert decision.action == "nothing"
    assert f"waiting for the times of SS{INTERRUPTED_STAGE}: 2 of" in decision.message
    deadline = STAGE_DUE[INTERRUPTED_STAGE][1] + STAGE_TIMES_WAIT
    assert run.at(deadline).action == "mode_b"


def test_a_cancelled_stage_is_not_waited_for(tmp_path, tables_2027):
    run = run_until(tmp_path, tables_2027, CANCELLED_STAGE)
    after = CANCELLED_STAGE + 1
    assert done_at(after) < STAGE_DUE[CANCELLED_STAGE][1] + STAGE_TIMES_WAIT
    assert run.at(done_at(after)).action == "mode_b"


def test_cars_that_retired_are_not_waited_for_on_the_next_stage(tmp_path, tables_2027):
    run = run_until(tmp_path, tables_2027, 1)
    retired = {CARS[number - 1].entry_id for number in (7, 8, 9)}
    for stage in (2, 3):
        path = stage_path(stage, "stagetimes")
        rows = run.transport.rally.responses(done_at(stage))[path]
        run.transport.overrides[path] = httpx.Response(
            200, json=[row for row in rows if row["entryId"] not in retired]
        )
    assert run.at(done_at(2)).action == "nothing"
    assert run.at(STAGE_DUE[2][1] + STAGE_TIMES_WAIT).action == "mode_b"
    assert done_at(3) < STAGE_DUE[3][1] + STAGE_TIMES_WAIT
    assert run.at(done_at(3)).action == "mode_b"


@pytest.mark.parametrize("source", ["Rally2", "Assessed"])
def test_a_penalty_time_does_not_count_as_a_driven_time(tmp_path, tables_2027, source):
    run = run_until(tmp_path, tables_2027, 1)
    path = stage_path(2, "stagetimes")
    rows = run.transport.rally.responses(done_at(2))[path]
    fastest = min(row["elapsedDurationMs"] for row in rows if row["elapsedDurationMs"])
    penalised = {CARS[number - 1].entry_id for number in (7, 8, 9)}
    run.transport.overrides[path] = httpx.Response(
        200,
        json=[
            {**row, "elapsedDurationMs": fastest + 600_000, "source": source}
            if row["entryId"] in penalised
            else row
            for row in rows
        ],
    )
    decision = run.at(done_at(2))
    assert decision.action == "nothing"
    assert "waiting for the times of SS2: 7 of 10 running cars" in decision.message


def test_a_partial_stage_after_one_without_times_is_waited_for(tmp_path, tables_2027):
    run = run_until(tmp_path, tables_2027, 2)
    publish_only(run, 3, done_at(3), 0)
    publish_only(run, 4, done_at(4), 5)
    now = STAGE_DUE[3][1] + STAGE_TIMES_WAIT  # SS3 is given up, SS4 not yet
    assert now < STAGE_DUE[4][1] + STAGE_TIMES_WAIT
    decision = run.at(now)
    assert decision.action == "nothing"
    assert "waiting for the times of SS4: 5 of 10 running cars" in decision.message
