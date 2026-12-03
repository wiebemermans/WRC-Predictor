"""Atomic writing of data and output files, and the JSON files in `output/`.

JSON files are written in the caller's key order with two-space indentation, UTF-8 and LF line
endings on every OS, so a rerun without news gives identical bytes and `write_json_if_changed`
can leave the file (and the Git history) alone.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Keys that change on every run without a change in content: ignored when comparing files.
VOLATILE_KEYS: tuple[str, ...] = ("generated_at",)


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write to a temporary file first and then rename: never a half-written file.

    If `write` fails, the temporary file is removed and the old file stays untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        write(temporary_path)
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def json_ready(value: Any) -> Any:
    """`value` as plain JSON data; unsupported types raise a `TypeError` naming the type.

    Mappings become dicts with `str` keys, lists and tuples lists, numpy scalars Python scalars,
    dates and timestamps ISO strings and paths POSIX strings. Missing values (`None`, `pd.NA`,
    `pd.NaT`, NaN, infinity) become `None`.
    """
    # Before the date check: NaT is a datetime. NA is checked by identity (it has no truth value).
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Cannot write a value of type {type(value).__name__} as JSON")


def _dumps(payload: Mapping[str, Any]) -> str:
    return json.dumps(json_ready(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write `payload` as indented UTF-8 JSON with LF line endings, atomically."""
    text = _dumps(payload)
    write_atomic(path, lambda tmp: tmp.write_text(text, encoding="utf-8", newline="\n"))


def read_json(path: Path) -> dict[str, Any] | None:
    """The JSON object in `path`; `None` if the file does not exist.

    A file that is not valid JSON or not a JSON object raises a `ValueError` naming the path.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def _without(data: Mapping[str, Any], ignore: tuple[str, ...]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key not in ignore}


def write_json_if_changed(
    path: Path, payload: Mapping[str, Any], ignore: tuple[str, ...] = VOLATILE_KEYS
) -> bool:
    """Write `payload` unless the file already has the same content; True if it was written.

    The comparison is on the parsed content without the `ignore` keys, so `generated_at` is the
    moment the content first appeared and a rerun without news writes nothing. A file that cannot
    be read as a JSON object counts as changed: a warning is logged and it is rewritten.
    """
    new = _without(json.loads(_dumps(payload)), ignore)
    try:
        existing = read_json(path)
    except ValueError as error:
        log.warning("Rewriting unreadable file: %s", error)
        existing = None
    if existing is not None and _without(existing, ignore) == new:
        return False
    write_json(path, payload)
    return True
