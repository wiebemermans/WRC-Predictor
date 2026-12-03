"""Integration test: `wrc fetch` through the real CLI, client, parsing and parquet store.

The WRC API is replaced by the recorded 2022 Rally Japan fixture (`FixtureTransport`) and the
clock by a fake one; every path points into a temporary folder, otherwise the real code runs.
Three runs happen once per module and the tests each check one aspect:

1. `wrc fetch --start 2022 --end 2022` long after the rally: the backfill.
2. The same a year later with an empty raw cache: nothing to do, so no request at all.
3. `wrc fetch --event 212` during the rally: a summary, nothing written.
"""

import json
import socket
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from conftest import API_PATH_PREFIX, FakeClock, FixtureTransport
from typer.testing import CliRunner

from wrc_predictor import cli
from wrc_predictor.data import store
from wrc_predictor.data.cache import RawCache
from wrc_predictor.data.client import WrcClient
from wrc_predictor.data.schema import EVENT_TABLES
from wrc_predictor.paths import ROOT

FIXTURE_API = Path(__file__).parent / "fixtures" / "api"
# Safety net: if a redirect is missing, the pipeline writes into the repository and the test fails.
REPO_PATHS = (ROOT / "data", ROOT / "output", ROOT / "README.md")
BACKFILL_NOW = datetime(2026, 12, 2, 12, tzinfo=UTC)
NEXT_YEAR_NOW = datetime(2027, 6, 1, 12, tzinfo=UTC)
LIVE_NOW = datetime(2022, 11, 12, 12, tzinfo=UTC)
EXPECTED_ROWS = {
    "entries": 14,
    "results": 10,
    "stages": 5,
    "split_points": 12,
    "stage_times": 54,
    "stage_results": 52,
    "splits": 130,
    "start_lists": 44,
    "shakedown": 39,
}


@dataclass
class Run:
    exit_code: int
    stdout: str
    requests: list[str]


@dataclass
class Pipeline:
    raw_dir: Path
    empty_raw_dir: Path
    live_raw_dir: Path
    tables_dir: Path
    backfill: Run
    next_year: Run
    live_event: Run
    tables_before_live: dict[str, tuple[int, int]]
    tables_after_live: dict[str, tuple[int, int]]
    repo_before: dict[str, tuple[int, int]]
    repo_after: dict[str, tuple[int, int]]


def _snapshot(*locations: Path) -> dict[str, tuple[int, int]]:
    """Size and modification time of every file (or every file in a folder)."""
    files = {}
    for location in locations:
        if location.is_file():
            paths = [location]
        else:
            paths = sorted(location.rglob("*")) if location.exists() else []
        for path in paths:
            if path.is_file():
                stat = path.stat()
                files[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return files


def _write_config(path: Path, raw_dir: Path, tables_dir: Path) -> str:
    config = {"paths": {"raw_dir": str(raw_dir), "tables_dir": str(tables_dir)}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> Pipeline:
    root = tmp_path_factory.mktemp("pipeline")
    raw_dir, empty_raw_dir = root / "raw", root / "raw-empty"
    live_raw_dir, tables_dir = root / "raw-live", root / "tables"
    repo_before = _snapshot(*REPO_PATHS)
    runner = CliRunner()
    state = {"now": BACKFILL_NOW, "transport": None}

    def fake_client(config) -> WrcClient:
        clock = FakeClock(state["now"])
        state["transport"] = FixtureTransport(FIXTURE_API)
        return WrcClient(
            RawCache(config.paths.raw_path()),
            base_url=config.api.base_url,
            min_interval=config.api.min_interval_seconds,
            transport=state["transport"],
            monotonic=clock.monotonic,
            sleep=clock.sleep,
            now=clock.now,
        )

    def run(config_name: str, raw: Path, now: datetime, *args: str) -> Run:
        state["now"], state["transport"] = now, None
        config = _write_config(root / config_name, raw, tables_dir)
        result = runner.invoke(cli.app, ["--config", config, "fetch", *args])
        transport = state["transport"]
        requests = [] if transport is None else list(transport.requests)
        return Run(result.exit_code, result.stdout, requests)

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access in tests is not allowed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", refuse)
        patch.setattr(cli, "_client", fake_client)
        patch.setattr(cli, "_now", lambda: state["now"])
        backfill = run("a.yaml", raw_dir, BACKFILL_NOW, "--start", "2022", "--end", "2022")
        next_year = run("b.yaml", empty_raw_dir, NEXT_YEAR_NOW, "--start", "2022", "--end", "2022")
        tables_before_live = _snapshot(tables_dir)
        live_event = run("c.yaml", live_raw_dir, LIVE_NOW, "--event", "212")
        tables_after_live = _snapshot(tables_dir)
    return Pipeline(
        raw_dir=raw_dir,
        empty_raw_dir=empty_raw_dir,
        live_raw_dir=live_raw_dir,
        tables_dir=tables_dir,
        backfill=backfill,
        next_year=next_year,
        live_event=live_event,
        tables_before_live=tables_before_live,
        tables_after_live=tables_after_live,
        repo_before=repo_before,
        repo_after=_snapshot(*REPO_PATHS),
    )


def test_repository_data_output_and_readme_untouched(pipeline):
    assert pipeline.backfill.exit_code == 0
    assert pipeline.repo_after == pipeline.repo_before


def test_fetch_writes_every_table_of_the_fixture_event(pipeline):
    assert pipeline.backfill.exit_code == 0
    assert set(EXPECTED_ROWS) == set(EVENT_TABLES)
    for table, rows in EXPECTED_ROWS.items():
        assert len(store.load_table(pipeline.tables_dir, table, [2022])) == rows
        assert (pipeline.tables_dir / table / "2022" / "212.parquet").is_file()
    calendar = store.read_calendar(pipeline.tables_dir, 2022)
    assert calendar is not None
    assert calendar["event_id"].tolist() == [212]
    assert calendar["has_data"].tolist() == [True]
    assert calendar["surface"].tolist() == ["tarmac"]
    # The backfill asked for the season list, the calendar and the 25 responses of the event.
    assert len(pipeline.backfill.requests) == 27


def test_next_year_run_makes_zero_requests_without_raw_cache(pipeline):
    assert pipeline.next_year.exit_code == 0
    assert pipeline.next_year.requests == []
    assert not pipeline.empty_raw_dir.exists()


def test_raw_cache_holds_verbatim_bodies_with_metadata(pipeline):
    fixture_files = {
        path.relative_to(FIXTURE_API).as_posix()
        for path in FIXTURE_API.rglob("*.json")
        if path.is_file()
    }
    cached = {
        path.relative_to(pipeline.raw_dir).as_posix()
        for path in pipeline.raw_dir.rglob("*.json")
        if not path.name.endswith(".meta.json")
    }
    assert cached == fixture_files
    for relative in fixture_files:
        assert (pipeline.raw_dir / relative).read_bytes() == (FIXTURE_API / relative).read_bytes()

    meta_path = pipeline.raw_dir / "events" / "212.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == 200
    assert meta["url"].endswith(f"{API_PATH_PREFIX}events/212.json")
    assert datetime.fromisoformat(meta["fetched_at"]).utcoffset() is not None


def test_live_event_option_writes_no_tables(pipeline):
    live = pipeline.live_event
    assert live.exit_code == 0
    assert "Rally Japan (2022, event 212): not final" in live.stdout
    assert "Entries: 14, of which 11 RC1" in live.stdout
    assert pipeline.tables_after_live == pipeline.tables_before_live
    assert "seasons.json" not in live.requests  # nothing to register in a calendar
    assert not any("/stages/4070/" in request for request in live.requests)  # not started yet
    assert any("/stages/4067/" in request for request in live.requests)
