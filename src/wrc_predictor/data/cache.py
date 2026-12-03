"""Raw JSON cache of the WRC API on disk.

The responses are kept byte-for-byte under a root folder (normally `data/raw/`) that mirrors the
API path, so raw data is never modified. Next to every body sits a `.meta.json` file with the
provenance of the download.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path, PurePosixPath

from wrc_predictor.output import write_atomic

log = logging.getLogger(__name__)

_SEGMENT = re.compile(r"[A-Za-z0-9_-]+")
_FILE_SEGMENT = re.compile(r"[A-Za-z0-9_-]+\.json")
_META_SUFFIX = ".meta.json"


def relative_path(path: str, params: Mapping[str, object] | None = None) -> PurePosixPath:
    """Cache location of an API path, relative to the cache root.

    Only letters, digits, `_` and `-` are allowed in folder and parameter parts and the last
    segment must be `<name>.json`. That keeps the result safe on Windows and rules out path
    traversal. Parameters are sorted by key and folded into the file name:
    `splittimes.json` with `{"rallyId": 711}` becomes `splittimes__rallyId-711.json`.
    """
    segments = path.strip("/").split("/")
    *folders, file_name = segments
    for folder in folders:
        if not _SEGMENT.fullmatch(folder):
            raise ValueError(f"Unsafe segment {folder!r} in API path {path!r}")
    if not _FILE_SEGMENT.fullmatch(file_name):
        raise ValueError(f"Last segment {file_name!r} of API path {path!r} must be '<name>.json'")
    stem = file_name.removesuffix(".json")
    for key, value in sorted((params or {}).items()):
        if not _SEGMENT.fullmatch(key):
            raise ValueError(f"Unsafe parameter name {key!r} for API path {path!r}")
        if not _SEGMENT.fullmatch(str(value)):
            raise ValueError(f"Unsafe value {str(value)!r} of parameter {key!r} for {path!r}")
        stem += f"__{key}-{value}"
    return PurePosixPath(*folders, f"{stem}.json")


def _require_aware(moment: datetime, name: str) -> None:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


class RawCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def body_path(self, path: str, params: Mapping[str, object] | None = None) -> Path:
        return self.root / relative_path(path, params)

    def meta_path(self, path: str, params: Mapping[str, object] | None = None) -> Path:
        body = self.body_path(path, params)
        return body.with_name(body.name.removesuffix(".json") + _META_SUFFIX)

    def store(
        self,
        path: str,
        params: Mapping[str, object] | None,
        body: bytes,
        *,
        url: str,
        fetched_at: datetime,
        x_results_fetched: str | None,
    ) -> None:
        """Write the body verbatim, then the metadata.

        In this order, so a crash in between only leads to a refetch.
        """
        _require_aware(fetched_at, "fetched_at")
        meta = {
            "url": url,
            "fetched_at": fetched_at.isoformat(),
            "status": 200,
            "x_results_fetched": x_results_fetched,
        }
        meta_text = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
        write_atomic(self.body_path(path, params), lambda target: target.write_bytes(body))
        write_atomic(
            self.meta_path(path, params),
            lambda target: target.write_text(meta_text, encoding="utf-8"),
        )

    def load(
        self,
        path: str,
        params: Mapping[str, object] | None,
        *,
        fresh_after: datetime,
    ) -> bytes | None:
        """The cached body if it was fetched at or after `fresh_after`, else `None`.

        A missing or corrupt entry is not an error: it is simply fetched again.
        """
        _require_aware(fresh_after, "fresh_after")
        body_path = self.body_path(path, params)
        meta_path = self.meta_path(path, params)
        if not body_path.is_file() or not meta_path.is_file():
            log.debug("Cache miss for %s: body or metadata file missing", body_path)
            return None
        try:
            fetched_at = datetime.fromisoformat(
                json.loads(meta_path.read_text(encoding="utf-8"))["fetched_at"]
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            log.debug("Cache entry %s ignored: unreadable metadata (%r)", meta_path, error)
            return None
        if fetched_at.tzinfo is None:
            log.debug("Cache entry %s ignored: naive fetched_at", meta_path)
            return None
        if fetched_at < fresh_after:
            log.debug("Cache entry %s is stale (%s < %s)", body_path, fetched_at, fresh_after)
            return None
        return body_path.read_bytes()
