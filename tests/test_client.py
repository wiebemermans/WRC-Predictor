import json
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import API_PATH_PREFIX, FakeClock, FixtureTransport

from wrc_predictor.data import client as client_module
from wrc_predictor.data.cache import RawCache, relative_path
from wrc_predictor.data.client import (
    MAX_ATTEMPTS,
    MAX_RETRY_AFTER_SECONDS,
    USER_AGENT,
    WrcApiError,
    WrcClient,
    WrcNotFoundError,
)

JSON_BODY = b'{"id": 1,  "name": "Rally"}'


def make_client(
    tmp_path: Path, clock: FakeClock, transport: httpx.BaseTransport, **kwargs: object
) -> WrcClient:
    return WrcClient(
        RawCache(tmp_path / "raw"),
        transport=transport,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        now=clock.now,
        **kwargs,
    )


def json_response(status: int = 200, body: bytes = JSON_BODY, **headers: str) -> httpx.Response:
    return httpx.Response(status, content=body, headers=headers)


def scripted_transport(tmp_path: Path, replies: list) -> FixtureTransport:
    return FixtureTransport(tmp_path / "no-fixtures", {"events/1.json": replies})


# ---------------------------------------------------------------- relative_path


def test_relative_path_folds_sorted_params():
    assert str(relative_path("/events/643/splittimes.json", {"rallyId": 711})) == (
        "events/643/splittimes__rallyId-711.json"
    )
    assert str(relative_path("x.json", {"b": 2, "a": "1"})) == "x__a-1__b-2.json"


def test_relative_path_without_params():
    assert str(relative_path("events/643.json")) == "events/643.json"
    assert str(relative_path("events/643.json", {})) == "events/643.json"


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("../events.json", None),
        ("a:b.json", None),
        ("events/my file.json", None),
        ("", None),
        ("events//1.json", None),
        ("events/1.json", {"rallyId": "x/y"}),
        ("events/1.json", {"bad key": 1}),
        ("events/1", None),
        ("events/1.json", {"a": "b?c"}),
    ],
)
def test_relative_path_rejects_unsafe(path, params):
    with pytest.raises(ValueError):
        relative_path(path, params)


# ---------------------------------------------------------------- RawCache


def test_store_writes_verbatim_body_and_meta(tmp_path: Path):
    cache = RawCache(tmp_path)
    fetched_at = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)

    cache.store(
        "events/1.json",
        {"rallyId": 7},
        JSON_BODY,
        url="https://example.test/events/1.json?rallyId=7",
        fetched_at=fetched_at,
        x_results_fetched="2026-12-02T11:59:00Z",
    )

    body_path = cache.body_path("events/1.json", {"rallyId": 7})
    assert body_path == tmp_path / "events" / "1__rallyId-7.json"
    assert body_path.read_bytes() == JSON_BODY
    meta_path = cache.meta_path("events/1.json", {"rallyId": 7})
    assert meta_path.name == "1__rallyId-7.meta.json"
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {
        "url": "https://example.test/events/1.json?rallyId=7",
        "fetched_at": "2026-12-02T12:00:00+00:00",
        "status": 200,
        "x_results_fetched": "2026-12-02T11:59:00Z",
    }


def test_store_rejects_naive_datetime(tmp_path: Path):
    with pytest.raises(ValueError, match="timezone-aware"):
        RawCache(tmp_path).store(
            "events/1.json",
            None,
            JSON_BODY,
            url="u",
            fetched_at=datetime(2026, 12, 2, 12, 0),
            x_results_fetched=None,
        )


def stored_cache(tmp_path: Path, fetched_at: datetime) -> RawCache:
    cache = RawCache(tmp_path)
    cache.store(
        "events/1.json", None, JSON_BODY, url="u", fetched_at=fetched_at, x_results_fetched=None
    )
    return cache


def test_load_respects_fresh_after(tmp_path: Path):
    fetched_at = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
    cache = stored_cache(tmp_path, fetched_at)

    assert cache.load("events/1.json", None, fresh_after=fetched_at + timedelta(seconds=1)) is None
    assert cache.load("events/1.json", None, fresh_after=fetched_at) == JSON_BODY
    assert cache.load("events/1.json", None, fresh_after=fetched_at - timedelta(days=1)) == (
        JSON_BODY
    )


def test_load_rejects_naive_fresh_after(tmp_path: Path):
    cache = stored_cache(tmp_path, datetime(2026, 12, 2, tzinfo=UTC))
    with pytest.raises(ValueError, match="timezone-aware"):
        cache.load("events/1.json", None, fresh_after=datetime(2026, 12, 1))


@pytest.mark.parametrize(
    "damage",
    ["no_body", "no_meta", "invalid_json", "missing_key", "naive_timestamp", "not_a_date"],
)
def test_load_returns_none_for_missing_or_corrupt_meta(tmp_path: Path, damage: str):
    cache = stored_cache(tmp_path, datetime(2026, 12, 2, 12, 0, tzinfo=UTC))
    body, meta = cache.body_path("events/1.json", None), cache.meta_path("events/1.json", None)
    match damage:
        case "no_body":
            body.unlink()
        case "no_meta":
            meta.unlink()
        case "invalid_json":
            meta.write_text("{not json", encoding="utf-8")
        case "missing_key":
            meta.write_text('{"url": "u"}', encoding="utf-8")
        case "naive_timestamp":
            meta.write_text('{"fetched_at": "2026-12-02T12:00:00"}', encoding="utf-8")
        case "not_a_date":
            meta.write_text('{"fetched_at": "yesterday"}', encoding="utf-8")

    long_ago = datetime(2000, 1, 1, tzinfo=UTC)
    assert cache.load("events/1.json", None, fresh_after=long_ago) is None


# ---------------------------------------------------------------- WrcClient


def test_get_sends_user_agent_and_params_and_caches_body(tmp_path: Path, clock: FakeClock):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response()

    client = make_client(tmp_path, clock, httpx.MockTransport(handler))
    body = client.get("events/1/splittimes.json", {"rallyId": 7})

    assert body == JSON_BODY
    assert str(seen[0].url) == (
        "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api/events/1/splittimes.json"
        "?rallyId=7"
    )
    assert seen[0].headers["User-Agent"] == USER_AGENT
    cached = tmp_path / "raw" / "events" / "1" / "splittimes__rallyId-7.json"
    assert cached.read_bytes() == JSON_BODY
    meta = json.loads(cached.with_name("splittimes__rallyId-7.meta.json").read_text("utf-8"))
    assert meta["url"] == str(seen[0].url)
    assert meta["fetched_at"] == clock.now().isoformat()
    assert meta["x_results_fetched"] is None


def test_get_normalises_base_url_and_strips_slashes(tmp_path: Path, clock: FakeClock):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return json_response()

    client = make_client(
        tmp_path, clock, httpx.MockTransport(handler), base_url="https://example.test/api"
    )
    client.get("/events.json")

    assert seen == ["https://example.test/api/events.json"]


def test_get_reuses_fresh_cache_without_request(tmp_path: Path, clock: FakeClock):
    transport = FixtureTransport(tmp_path / "none", {"events/1.json": json_response()})
    client = make_client(tmp_path, clock, transport)
    client.get("events/1.json")
    clock.advance(10)

    body = client.get("events/1.json", fresh_after=clock.now() - timedelta(seconds=60))

    assert body == JSON_BODY
    assert transport.requests == ["events/1.json"]
    assert (client.requests_made, client.cache_hits) == (1, 1)


def test_get_refetches_when_fresh_after_none_or_stale(tmp_path: Path, clock: FakeClock):
    transport = FixtureTransport(tmp_path / "none", {"events/1.json": json_response()})
    client = make_client(tmp_path, clock, transport)
    client.get("events/1.json")
    clock.advance(10)

    client.get("events/1.json")  # fresh_after=None: always fetch
    clock.advance(10)
    client.get("events/1.json", fresh_after=clock.now() - timedelta(seconds=5))  # stale

    assert transport.requests == ["events/1.json"] * 3
    assert client.cache_hits == 0


def test_get_paces_request_starts(tmp_path: Path, clock: FakeClock):
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        return json_response()

    client = make_client(tmp_path, clock, httpx.MockTransport(handler))
    client.get("events/1.json")
    assert clock.sleeps == []  # no sleep before the first request
    client.get("events/2.json")
    clock.advance(0.2)
    client.get("events/3.json")

    assert clock.sleeps == pytest.approx([0.5, 0.3])
    assert all(later - earlier >= 0.5 for earlier, later in zip(starts, starts[1:], strict=False))


def test_get_does_not_sleep_when_interval_already_passed(tmp_path: Path, clock: FakeClock):
    client = make_client(tmp_path, clock, httpx.MockTransport(lambda request: json_response()))
    client.get("events/1.json")
    clock.advance(5)
    client.get("events/2.json")

    assert clock.sleeps == []


@pytest.mark.parametrize(
    ("first_reply", "expected_wait"),
    [
        (json_response(429, b"slow down", **{"Retry-After": "3"}), 3),
        (json_response(429, b"slow down", **{"Retry-After": "later"}), 2),
        (json_response(503, b"unavailable"), 2),
        (httpx.ConnectError("boom"), 2),
        (httpx.ReadTimeout("slow"), 2),
    ],
)
def test_get_retries_with_backoff(tmp_path: Path, clock: FakeClock, first_reply, expected_wait):
    transport = scripted_transport(tmp_path, [first_reply, json_response()])
    client = make_client(tmp_path, clock, transport)

    assert client.get("events/1.json") == JSON_BODY

    assert clock.sleeps == [expected_wait]
    assert client.requests_made == 2


def test_get_caps_retry_after(tmp_path: Path, clock: FakeClock):
    reply = json_response(429, b"slow", **{"Retry-After": "3600"})
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, [reply, json_response()]))

    client.get("events/1.json")

    assert clock.sleeps == [MAX_RETRY_AFTER_SECONDS]


def test_get_gives_up_after_max_attempts(tmp_path: Path, clock: FakeClock):
    replies = [json_response(503, b"down") for _ in range(MAX_ATTEMPTS)]
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, replies))

    with pytest.raises(WrcApiError, match="5 attempts.*events/1.json.*HTTP 503"):
        client.get("events/1.json")

    assert clock.sleeps == [2, 4, 8, 16]
    assert client.requests_made == MAX_ATTEMPTS
    assert not (tmp_path / "raw").exists()


def test_get_gives_up_on_transport_errors(tmp_path: Path, clock: FakeClock):
    errors = [httpx.ConnectError("refused") for _ in range(MAX_ATTEMPTS)]
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, errors))

    with pytest.raises(WrcApiError, match="ConnectError: refused"):
        client.get("events/1.json")


def test_get_500_wrapping_upstream_4xx_raises_not_found_without_retry(
    tmp_path: Path, clock: FakeClock
):
    reply = json_response(500, b'{"error":"Request failed with status code 403"}')
    transport = scripted_transport(tmp_path, [reply])
    client = make_client(tmp_path, clock, transport)

    with pytest.raises(WrcNotFoundError, match="status code 403"):
        client.get("events/1.json")

    assert transport.requests == ["events/1.json"]
    assert clock.sleeps == []
    assert issubclass(WrcNotFoundError, WrcApiError)


def test_get_other_4xx_fails_immediately(tmp_path: Path, clock: FakeClock):
    transport = FixtureTransport(tmp_path / "empty")  # unknown file: HTML 404
    client = make_client(tmp_path, clock, transport)

    with pytest.raises(WrcApiError, match="HTTP 404") as error:
        client.get("events/1.json")

    assert not isinstance(error.value, WrcNotFoundError)
    assert transport.requests == ["events/1.json"]
    assert clock.sleeps == []


def test_get_rejects_and_does_not_cache_non_json(tmp_path: Path, clock: FakeClock):
    html = httpx.Response(200, html="<html>Just a moment...</html>")
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, [html]))

    with pytest.raises(WrcApiError, match="not valid JSON"):
        client.get("events/1.json")

    assert not (tmp_path / "raw").exists()


def test_get_caches_empty_list_as_valid_data(tmp_path: Path, clock: FakeClock):
    transport = httpx.MockTransport(lambda request: json_response(body=b"[]"))
    client = make_client(tmp_path, clock, transport)

    assert client.get("events/1/stages.json") == b"[]"

    assert (tmp_path / "raw" / "events" / "1" / "stages.json").read_bytes() == b"[]"


def test_get_stores_x_results_fetched_in_meta(tmp_path: Path, clock: FakeClock):
    reply = json_response(**{"x-results-fetched": "2026-12-02T11:58:00.000Z"})
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, [reply]))

    client.get("events/1.json")

    meta_path = client.cache.meta_path("events/1.json", None)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["x_results_fetched"] == "2026-12-02T11:58:00.000Z"


def test_get_rejects_unsafe_path_before_any_request(tmp_path: Path, clock: FakeClock):
    transport = FixtureTransport(tmp_path)
    client = make_client(tmp_path, clock, transport)

    with pytest.raises(ValueError):
        client.get("../secret.json")

    assert transport.requests == []


def test_client_rejects_interval_below_floor(tmp_path: Path):
    with pytest.raises(ValueError, match="min_interval"):
        WrcClient(RawCache(tmp_path), min_interval=0.1)


def test_utc_now_is_timezone_aware():
    assert client_module.utc_now().utcoffset() == timedelta(0)


def test_counters_and_context_manager(tmp_path: Path, clock: FakeClock):
    transport = httpx.MockTransport(lambda request: json_response())
    with make_client(tmp_path, clock, transport) as client:
        assert (client.requests_made, client.cache_hits) == (0, 0)
        client.get("events/1.json")
        client.get("events/1.json", fresh_after=clock.now() - timedelta(minutes=1))
        assert (client.requests_made, client.cache_hits) == (1, 1)

    with pytest.raises(RuntimeError, match="closed"):
        client.get("events/2.json")


# ---------------------------------------------------------------- test helpers


def test_network_guard_blocks_real_socket_connect():
    with socket.socket() as sock, pytest.raises(RuntimeError, match="not allowed"):
        sock.connect(("127.0.0.1", 9))
    with pytest.raises(RuntimeError, match="not allowed"):
        socket.create_connection(("127.0.0.1", 9))


def test_fixture_transport_serves_file_and_404_for_missing_file(tmp_path: Path):
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "1__rallyId-7.json").write_bytes(JSON_BODY)
    transport = FixtureTransport(tmp_path)
    http = httpx.Client(transport=transport, base_url="https://x.test")

    found = http.get(API_PATH_PREFIX + "events/1.json", params={"rallyId": 7})
    missing = http.get(API_PATH_PREFIX + "events/2.json")
    elsewhere = http.get("/other/events/1.json")

    assert (found.status_code, found.content) == (200, JSON_BODY)
    assert missing.status_code == 404
    assert "html" in missing.headers["content-type"]
    assert elsewhere.status_code == 404
    assert transport.requests == [
        "events/1__rallyId-7.json",
        "events/2.json",
        "/other/events/1.json",
    ]


def test_fixture_transport_serves_overrides_in_order(tmp_path: Path):
    transport = FixtureTransport(
        tmp_path,
        {
            "a.json": [httpx.Response(503), httpx.ConnectError("x"), httpx.Response(200)],
            "b.json": httpx.Response(201, content=b"{}"),
        },
    )
    http = httpx.Client(transport=transport, base_url="https://x.test")

    assert http.get(API_PATH_PREFIX + "a.json").status_code == 503
    with pytest.raises(httpx.ConnectError):
        http.get(API_PATH_PREFIX + "a.json")
    assert http.get(API_PATH_PREFIX + "a.json").status_code == 200
    with pytest.raises(AssertionError, match="No scripted responses left"):
        http.get(API_PATH_PREFIX + "a.json")
    assert http.get(API_PATH_PREFIX + "b.json").status_code == 201
    assert http.get(API_PATH_PREFIX + "b.json").status_code == 201
    assert transport.requests == ["a.json"] * 4 + ["b.json"] * 2


# ---------------------------------------------------------------- results_fetched


def test_results_fetched_is_empty_at_the_start(tmp_path: Path, clock: FakeClock):
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, []))

    assert client.results_fetched == {}


def test_results_fetched_records_the_header_under_the_cache_relative_path(
    tmp_path: Path, clock: FakeClock
):
    reply = json_response(**{"x-results-fetched": "2026-12-02T11:58:00.000Z"})
    transport = FixtureTransport(
        tmp_path / "no-fixtures", {"events/212/stages/4057/results__rallyId-238.json": [reply]}
    )
    client = make_client(tmp_path, clock, transport)

    client.get("events/212/stages/4057/results.json", {"rallyId": 238})

    assert client.results_fetched == {
        "events/212/stages/4057/results__rallyId-238.json": "2026-12-02T11:58:00.000Z"
    }


def test_results_fetched_ignores_responses_without_the_header(tmp_path: Path, clock: FakeClock):
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, [json_response()]))

    client.get("events/1.json")

    assert client.results_fetched == {}


def test_results_fetched_keeps_the_latest_value_per_path(tmp_path: Path, clock: FakeClock):
    replies = [
        json_response(**{"x-results-fetched": "first"}),
        json_response(**{"x-results-fetched": "second"}),
    ]
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, replies))

    client.get("events/1.json")
    client.get("events/1.json")

    assert client.results_fetched == {"events/1.json": "second"}


def test_results_fetched_is_not_touched_by_a_cache_hit(tmp_path: Path, clock: FakeClock):
    reply = json_response(**{"x-results-fetched": "first"})
    transport = scripted_transport(tmp_path, [reply])
    first = make_client(tmp_path, clock, transport)
    first.get("events/1.json")
    second = make_client(tmp_path, clock, transport)

    second.get("events/1.json", fresh_after=clock.now() - timedelta(hours=1))

    assert second.cache_hits == 1
    assert second.requests_made == 0
    assert second.results_fetched == {}


def test_results_fetched_is_not_recorded_for_a_failed_request(tmp_path: Path, clock: FakeClock):
    reply = json_response(404, **{"x-results-fetched": "ignored"})
    client = make_client(tmp_path, clock, scripted_transport(tmp_path, [reply]))

    with pytest.raises(WrcApiError):
        client.get("events/1.json")

    assert client.results_fetched == {}
