import logging
from datetime import UTC, date, datetime, timedelta

import pytest

from wrc_predictor.data import calendar
from wrc_predictor.data.calendar import (
    FINAL_AFTER,
    SURFACE_MAP,
    SURFACES,
    final_from,
    is_final,
    normalise_surface,
    season_fresh_after,
)


def test_final_from_is_midnight_utc_two_days_after_finish():
    assert final_from(date(2026, 7, 19)) == datetime(2026, 7, 21, tzinfo=UTC)
    assert final_from(date(2026, 12, 31)) == datetime(2027, 1, 2, tzinfo=UTC)


def test_is_final_boundaries_and_none():
    finish = date(2026, 7, 19)
    moment = final_from(finish)
    assert not is_final(finish, moment - timedelta(microseconds=1))
    assert is_final(finish, moment)
    assert is_final(finish, moment + FINAL_AFTER)
    assert not is_final(None, datetime(2100, 1, 1, tzinfo=UTC))


def test_is_final_rejects_naive_now():
    with pytest.raises(ValueError, match="timezone-aware"):
        is_final(date(2026, 7, 19), datetime(2026, 8, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        is_final(None, datetime(2026, 8, 1))


def test_season_fresh_after():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    assert season_fresh_after(2025, now) == datetime(2026, 1, 1, tzinfo=UTC)
    assert season_fresh_after(2026, now) is None
    assert season_fresh_after(2027, now) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Gravel", "gravel"),
        ("  gravel ", "gravel"),
        ("Asphalt", "tarmac"),
        ("Tarmac", "tarmac"),
        ("Snow", "snow"),
        ("Ice", "snow"),
        ("Snow, Ice", "snow"),
        ("Ice,Snow", "snow"),
        ("Tarmac, Snow", "tarmac"),
        ("Asphalt ,  Snow", "tarmac"),
        ("Gravel, Tarmac", "mixed"),
        ("Asphalt, Gravel", "mixed"),
        ("Tarmac & Ice", "tarmac"),
        ("Mixed", "mixed"),
    ],
)
def test_normalise_surface_known_values(raw, expected):
    assert normalise_surface(raw, 1) == expected


def test_surface_map_only_uses_known_categories():
    assert set(SURFACE_MAP.values()) <= set(SURFACES)


def test_overrides_fill_blank_and_replace_api_value():
    assert normalise_surface("", 26) == "tarmac"  # 2018 Rallye Monte-Carlo, blank
    assert normalise_surface("Mixed", 446) == "tarmac"  # 2024 Rallye Monte-Carlo


def test_normalise_surface_override_blank_and_unknown_warns(monkeypatch, caplog):
    monkeypatch.setattr(calendar, "SURFACE_OVERRIDES", {7: "mixed"})
    assert normalise_surface("Gravel", 7) == "mixed"
    assert normalise_surface("", 8) is None
    assert normalise_surface("   ", 8) is None
    assert normalise_surface(None, 8) is None
    with caplog.at_level(logging.WARNING, logger="wrc_predictor.data.calendar"):
        assert normalise_surface("Mud", 9) is None
    assert "Mud" in caplog.text
    assert "9" in caplog.text
