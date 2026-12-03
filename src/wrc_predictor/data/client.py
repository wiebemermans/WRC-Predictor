"""The only module that talks to the WRC API (the undocumented JSON API behind wrc.com).

Project rules for API use are enforced here: one request at a time, at least 0.5 s between
request starts, a generic User-Agent, a timeout, retry with backoff on 429/5xx and an on-disk
cache of the raw JSON.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from types import TracebackType
from typing import Self

import httpx

from wrc_predictor.data.cache import RawCache, relative_path

DEFAULT_BASE_URL = "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api/"
USER_AGENT = "wrc-predictor/0.1 (personal, non-commercial)"
MIN_INTERVAL_SECONDS = 0.5
TIMEOUT_SECONDS = 30.0
MAX_ATTEMPTS = 5
MAX_RETRY_AFTER_SECONDS = 60

# The API answers a request for a non-existent event with HTTP 500 and a body that wraps the
# upstream status, e.g. {"error":"Request failed with status code 403"}.
_UPSTREAM_CLIENT_ERROR = re.compile(r"status code 4\d\d")

log = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


class WrcApiError(RuntimeError):
    """The API failed or returned something unusable."""


class WrcNotFoundError(WrcApiError):
    """The requested object does not exist."""


class WrcClient:
    def __init__(
        self,
        cache: RawCache,
        *,
        base_url: str = DEFAULT_BASE_URL,
        min_interval: float = MIN_INTERVAL_SECONDS,
        transport: httpx.BaseTransport | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        if min_interval < MIN_INTERVAL_SECONDS:
            raise ValueError(
                f"min_interval must be at least {MIN_INTERVAL_SECONDS} s, got {min_interval}"
            )
        self.cache = cache
        self.base_url = base_url if base_url.endswith("/") else base_url + "/"
        self.min_interval = min_interval
        self.requests_made = 0
        self.cache_hits = 0
        # The `x-results-fetched` header of the API responses of this client's lifetime, per
        # cache-relative path (parameters folded in); cache hits add nothing.
        self.results_fetched: dict[str, str] = {}
        self._monotonic = monotonic
        self._sleep = sleep
        self._now = now
        self._last_request_start: float | None = None
        self._http = httpx.Client(
            transport=transport,
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=False,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def get(
        self,
        path: str,
        params: Mapping[str, int | str] | None = None,
        *,
        fresh_after: datetime | None = None,
    ) -> bytes:
        """The raw JSON body of `path`, from the cache or from the API.

        A cached copy fetched at or after `fresh_after` is reused without a request. Without
        `fresh_after` the API is always asked (for the current event, which keeps changing).
        """
        relative_path(path, params)  # fail early on unsafe input
        if fresh_after is not None:
            cached = self.cache.load(path, params, fresh_after=fresh_after)
            if cached is not None:
                self.cache_hits += 1
                return cached
        response = self._request(path, params)
        try:
            json.loads(response.content)
        except ValueError as error:
            raise WrcApiError(f"Response from {response.url} is not valid JSON: {error}") from error
        x_results_fetched = response.headers.get("x-results-fetched")
        self.cache.store(
            path,
            params,
            response.content,
            url=str(response.url),
            fetched_at=self._now(),
            x_results_fetched=x_results_fetched,
        )
        if x_results_fetched is not None:
            self.results_fetched[str(relative_path(path, params))] = x_results_fetched
        return response.content

    def _request(self, path: str, params: Mapping[str, int | str] | None) -> httpx.Response:
        """One logical request: paced, with retries. Returns a 200 response."""
        url = self.base_url + path.strip("/")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._pace()
            self.requests_made += 1
            started = self._monotonic()
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as error:
                failure = f"{type(error).__name__}: {error}"
                wait = self._backoff(attempt, None)
            else:
                log.debug(
                    "GET %s -> %d in %.2f s (x-results-fetched: %s)",
                    response.url,
                    response.status_code,
                    self._monotonic() - started,
                    response.headers.get("x-results-fetched"),
                )
                if response.status_code == 200:
                    return response
                if response.status_code == 500 and _UPSTREAM_CLIENT_ERROR.search(response.text):
                    raise WrcNotFoundError(f"Not found at {response.url}: {response.text[:200]}")
                if response.status_code != 429 and response.status_code < 500:
                    raise WrcApiError(f"HTTP {response.status_code} for {response.url}")
                failure = f"HTTP {response.status_code}"
                wait = self._backoff(attempt, response.headers.get("Retry-After"))
            if attempt == MAX_ATTEMPTS:
                raise WrcApiError(f"Failed after {MAX_ATTEMPTS} attempts: {url} ({failure})")
            log.warning(
                "%s for %s (attempt %d/%d), waiting %d s", failure, url, attempt, MAX_ATTEMPTS, wait
            )
            self._sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover

    def _pace(self) -> None:
        """Sleep until `min_interval` has passed since the previous request started."""
        if self._last_request_start is not None:
            remaining = self.min_interval - (self._monotonic() - self._last_request_start)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_start = self._monotonic()

    @staticmethod
    def _backoff(attempt: int, retry_after: str | None) -> int:
        if retry_after is not None and retry_after.isascii() and retry_after.isdigit():
            return min(int(retry_after), MAX_RETRY_AFTER_SECONDS)
        return 2**attempt
