"""UTC-время: пояс устройства, формат 12.09.2026 19:57:23 UTC."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

from parser.clock import DISPLAY_FORMAT, display, now_utc, parse, stamp


def test_stamp_uses_day_month_year_and_utc_suffix():
    text = stamp(datetime(2026, 9, 12, 19, 57, 23, tzinfo=timezone.utc))
    assert text == "12.09.2026 19:57:23 UTC"


def test_now_utc_is_timezone_aware_utc():
    moment = now_utc()
    assert moment.tzinfo == timezone.utc
    assert moment.microsecond == 0


def test_local_offset_is_converted_to_utc():
    moscow = timezone(timedelta(hours=3))
    local = datetime(2026, 9, 12, 22, 57, 23, tzinfo=moscow)
    assert stamp(local) == "12.09.2026 19:57:23 UTC"


def test_parse_reads_new_and_old_iso():
    expected = datetime(2026, 9, 12, 19, 57, 23, tzinfo=timezone.utc)
    assert parse("12.09.2026 19:57:23 UTC") == expected
    assert parse("2026-09-12T19:57:23+00:00") == expected
    assert parse("2026-09-12T19:57:23Z") == expected


def test_display_rewrites_iso_to_readable():
    assert display("2026-09-12T19:57:23+00:00") == "12.09.2026 19:57:23 UTC"
    assert display("12.09.2026 19:57:23 UTC") == "12.09.2026 19:57:23 UTC"
    assert DISPLAY_FORMAT.endswith(" UTC")
