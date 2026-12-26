import logging
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from wrc_predictor.data import calendar
from wrc_predictor.data.calendar import (
    FINAL_AFTER,
    RALLY_KEY_OVERRIDES,
    SURFACE_MAP,
    SURFACES,
    WINDOW_LEAD,
    final_from,
    is_final,
    next_event,
    normalise_surface,
    prediction_window,
    rally_key,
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
    assert normalise_surface("", 698) == "tarmac"  # 2027 Rallye Monte-Carlo, blank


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


def test_rally_key_override_wins_over_country():
    assert rally_key(170, "FIN") == "FIN-arctic"
    assert rally_key(148, "ITA") == "ITA-monza"
    assert rally_key(189, "ITA") == "ITA-monza"
    assert rally_key(538, "ESP") == "ESP-canarias"
    assert rally_key(639, "ESP") == "ESP-canarias"
    assert rally_key(702, "ESP") == "ESP-canarias"
    assert rally_key(170, None) == "FIN-arctic"


def test_rally_key_is_the_country_code_without_override():
    assert rally_key(33, "FIN") == "FIN"
    assert rally_key(37, "ESP") == "ESP"
    assert rally_key(1, "EUR") == "EUR"


def test_rally_key_normalises_case_and_whitespace():
    assert rally_key(1, " fin ") == "FIN"
    assert rally_key(1, "Esp") == "ESP"


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA, "", "   "])
def test_rally_key_missing_or_blank_country_gives_none(missing):
    assert rally_key(1, missing) is None


def test_rally_key_overrides_do_not_clash_with_a_plain_country_code():
    assert all("-" in key for key in RALLY_KEY_OVERRIDES.values())


# --- prediction_window and next_event ----------------------------------------------------------


def test_prediction_window_runs_from_the_day_before_the_start_until_the_event_is_final():
    opens, closes = prediction_window(date(2027, 1, 22), date(2027, 1, 25))

    assert WINDOW_LEAD == timedelta(days=1)
    assert opens == datetime(2027, 1, 21, tzinfo=UTC)
    assert closes == datetime(2027, 1, 27, tzinfo=UTC)
    assert closes == final_from(date(2027, 1, 25))


def test_prediction_window_crosses_month_and_year_boundaries():
    opens, closes = prediction_window(date(2027, 1, 1), date(2027, 1, 3))
    assert opens == datetime(2026, 12, 31, tzinfo=UTC)
    assert closes == datetime(2027, 1, 5, tzinfo=UTC)


def test_prediction_window_end_is_the_moment_the_event_is_final():
    finish = date(2027, 1, 25)
    _, closes = prediction_window(date(2027, 1, 22), finish)

    # The window end is the moment the event becomes final, the end itself is outside.
    assert not is_final(finish, closes - timedelta(microseconds=1))
    assert is_final(finish, closes)


def events_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["season", "event_id", "round", "name", "start_date", "finish_date"],
    ).astype({"start_date": "datetime64[ms]", "finish_date": "datetime64[ms]"})


def event_row(event_id: int, start: str | None, finish: str | None, **kwargs) -> dict[str, object]:
    return {
        "season": 2027,
        "event_id": event_id,
        "round": event_id,
        "name": f"Rally {event_id}",
        "start_date": pd.Timestamp(start) if start else pd.NaT,
        "finish_date": pd.Timestamp(finish) if finish else pd.NaT,
        **kwargs,
    }


NOW = datetime(2027, 2, 1, 12, 0, tzinfo=UTC)


def test_next_event_is_the_first_event_that_is_not_final():
    table = events_table(
        [
            event_row(3, "2027-03-01", "2027-03-03"),
            event_row(1, "2027-01-20", "2027-01-23"),
            event_row(2, "2027-02-01", "2027-02-04"),
        ]
    )

    event = next_event(table, NOW)

    assert event is not None
    assert event["event_id"] == 2
    assert event["name"] == "Rally 2"
    assert event["start_date"] == pd.Timestamp("2027-02-01")


def test_next_event_returns_a_plain_dict_of_the_row():
    table = events_table([event_row(2, "2027-02-01", "2027-02-04")])

    event = next_event(table, NOW)

    assert isinstance(event, dict)
    assert set(event) == set(table.columns)


def test_an_event_is_next_until_the_moment_it_is_final():
    table = events_table(
        [event_row(1, "2027-01-20", "2027-01-23"), event_row(2, "2027-03-01", "2027-03-03")]
    )
    final = final_from(date(2027, 1, 23))

    assert next_event(table, final - timedelta(microseconds=1))["event_id"] == 1
    assert next_event(table, final)["event_id"] == 2


def test_next_event_ties_on_the_start_date_go_to_the_lower_event_id():
    table = events_table(
        [event_row(9, "2027-02-01", "2027-02-04"), event_row(4, "2027-02-01", "2027-02-04")]
    )

    assert next_event(table, NOW)["event_id"] == 4


def test_next_event_is_none_when_every_event_is_final():
    table = events_table([event_row(1, "2027-01-20", "2027-01-23")])

    assert next_event(table, NOW) is None
    assert next_event(events_table([]), NOW) is None


def test_next_event_skips_rows_without_dates_with_a_warning(caplog):
    table = events_table(
        [
            event_row(1, None, "2027-02-04"),
            event_row(2, "2027-02-01", None),
            event_row(3, None, None),
            event_row(4, "2027-03-01", "2027-03-03"),
        ]
    )

    with caplog.at_level(logging.WARNING):
        event = next_event(table, NOW)

    assert event["event_id"] == 4
    assert caplog.text.count("date is missing") == 3
    assert "event 1" in caplog.text


def test_next_event_without_dates_only_gives_none(caplog):
    with caplog.at_level(logging.WARNING):
        assert next_event(events_table([event_row(1, None, None)]), NOW) is None
    assert "date is missing" in caplog.text


def test_next_event_rejects_a_naive_now():
    table = events_table([event_row(1, "2027-02-01", "2027-02-04")])

    with pytest.raises(ValueError, match="timezone-aware"):
        next_event(table, datetime(2027, 2, 1))
