"""Shared offline test helpers: network guard, fake clock and a fixture-serving API transport."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

import httpx
import pytest

from wrc_predictor.data.cache import relative_path

API_PATH_PREFIX = "/rb-wrccom-lintegration-yv-prod/api/"


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may open a real connection. `httpx.MockTransport` does not use sockets."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access in tests is not allowed")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


class FakeClock:
    """Deterministic replacement for `time.monotonic`, `time.sleep` and the wall clock.

    `sleep` does not wait: it records the requested seconds in `sleeps` and moves time forward.
    """

    def __init__(self, now: datetime) -> None:
        if now.tzinfo is None:
            raise ValueError("FakeClock needs a timezone-aware start time")
        self._now = now
        self._monotonic = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self._monotonic

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        """Move time forward without recording a sleep."""
        self._monotonic += seconds
        self._now += timedelta(seconds=seconds)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(datetime(2026, 12, 2, 12, 0, tzinfo=UTC))


ScriptedReply = httpx.Response | Exception


class FixtureTransport(httpx.MockTransport):
    """Serves a folder laid out exactly like the raw cache as if it were the WRC API.

    A request is mapped back to `relative_path(api_path, params)` and answered with that file
    (200) or with an HTML 404 if it does not exist. `overrides` maps such a relative path
    (e.g. `"events/1.json"`) to a response, or to a list of responses served in order (to script
    retries). An item may also be an exception, which is raised like a transport failure. A single
    response is served every time; an exhausted list fails the test. Every requested relative
    path is appended to `requests`.
    """

    def __init__(
        self,
        root: Path,
        overrides: Mapping[str, ScriptedReply | list[ScriptedReply]] | None = None,
    ) -> None:
        super().__init__(self._handle)
        self.root = root
        self.requests: list[str] = []
        self._overrides = {
            key: list(value) if isinstance(value, list) else value
            for key, value in (overrides or {}).items()
        }

    def _handle(self, request: httpx.Request) -> httpx.Response:
        relative = self._relative(request)
        self.requests.append(relative or request.url.path)
        if relative is not None and relative in self._overrides:
            return self._scripted(relative)
        if relative is not None and (self.root / relative).is_file():
            return httpx.Response(200, content=(self.root / relative).read_bytes())
        return httpx.Response(404, html="<html><body>Not Found</body></html>")

    @staticmethod
    def _relative(request: httpx.Request) -> str | None:
        path = request.url.path
        if not path.startswith(API_PATH_PREFIX):
            return None
        try:
            relative = relative_path(path.removeprefix(API_PATH_PREFIX), dict(request.url.params))
        except ValueError:
            return None
        return str(PurePosixPath(relative))

    def _scripted(self, relative: str) -> httpx.Response:
        scripted = self._overrides[relative]
        if isinstance(scripted, list):
            if not scripted:
                raise AssertionError(f"No scripted responses left for {relative}")
            scripted = scripted.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        return scripted
