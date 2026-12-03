"""Calendar rules: when an event or a season is final, and the surface categories."""

import logging
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta

logger = logging.getLogger(__name__)

FINAL_AFTER = timedelta(days=2)


def final_from(finish_date: date) -> datetime:
    """The moment from which an event's data is treated as final.

    From then on the event is never refetched in season mode. The margin of two days after the
    finish date covers time zones and late stewards' decisions.
    """
    final_date = finish_date + FINAL_AFTER
    return datetime(final_date.year, final_date.month, final_date.day, tzinfo=UTC)


def is_final(finish_date: date | None, now: datetime) -> bool:
    """Whether an event with this finish date is final at ``now`` (never for an unknown date)."""
    if now.tzinfo is None:
        raise ValueError("'now' must be timezone-aware")
    if finish_date is None:
        return False
    return now >= final_from(finish_date)


def season_fresh_after(season: int, now: datetime) -> datetime | None:
    """Until when a cached calendar of ``season`` is fresh; ``None`` means always refetch.

    A past season's calendar no longer changes, so it can be cached from the start of the next
    year on; the calendar of the current or a future season is always refetched.
    """
    if season < now.year:
        return datetime(season + 1, 1, 1, tzinfo=UTC)
    return None


SURFACES = ("gravel", "tarmac", "snow", "mixed")

# Keys are normalised raw values (see `_normalise_key`), values are categories from SURFACES.
SURFACE_MAP: Mapping[str, str] = {
    "gravel": "gravel",
    "asphalt": "tarmac",
    "tarmac": "tarmac",
    "tarmac & ice": "tarmac",  # 2019 Rallye Monte-Carlo
    "mixed": "mixed",
    "snow": "snow",
    "ice": "snow",
    "snow, ice": "snow",
    "ice, snow": "snow",
    "tarmac, snow": "tarmac",  # Monte-Carlo
    "asphalt, snow": "tarmac",  # Monte-Carlo
    "gravel, tarmac": "mixed",  # Catalunya 2018-2019
    "tarmac, gravel": "mixed",
    "gravel, asphalt": "mixed",
    "asphalt, gravel": "mixed",
}

# Per event_id; wins over the API value. Used where the API value is blank or does not fit the
# project's categories (Monte-Carlo counts as tarmac).
SURFACE_OVERRIDES: Mapping[int, str] = {
    26: "tarmac",  # 2018 Rallye Monte-Carlo (blank)
    30: "gravel",  # 2018 Rally Argentina (blank)
    33: "gravel",  # 2018 Rally Finland (blank)
    34: "tarmac",  # 2018 Rallye Deutschland (blank)
    35: "gravel",  # 2018 Rally Turkey (blank)
    36: "gravel",  # 2018 Wales Rally GB (blank)
    37: "mixed",  # 2018 Rally Catalunya, gravel and tarmac (blank)
    125: "snow",  # 2020 Rally Sweden (blank)
    146: "gravel",  # 2020 Rally Estonia (blank)
    148: "tarmac",  # 2020 ACI Rally Monza (blank)
    446: "tarmac",  # 2024 Rallye Monte-Carlo (API: Mixed)
    534: "tarmac",  # 2025 Rallye Monte-Carlo (API: Mixed)
}


def _normalise_key(raw: str) -> str:
    return re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", raw.strip().lower()))


def normalise_surface(raw: str | None, event_id: int) -> str | None:
    """Map the raw ``surfaces`` text of an event to a category of SURFACES.

    An override for the event wins; a blank value gives None; an unknown value is logged as a
    warning and gives None, so a new API value is visible but does not stop a run.
    """
    if event_id in SURFACE_OVERRIDES:
        return SURFACE_OVERRIDES[event_id]
    if raw is None or not raw.strip():
        return None
    category = SURFACE_MAP.get(_normalise_key(raw))
    if category is None:
        logger.warning("Unknown surface %r for event %d; add it to SURFACE_MAP", raw, event_id)
    return category
