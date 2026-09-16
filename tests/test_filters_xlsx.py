"""Фильтры таблиц и сборка .xlsx без HTTP."""

from __future__ import annotations

import io
import json
import zipfile

from parser.dashboard.filters import parse_bound, parse_filters, row_matches
from parser.dashboard.xlsx import build_xlsx


def test_parse_filters_and_time_bounds():
    assert parse_filters("") == {}
    assert parse_filters("{") == {}
    spec = parse_filters(
        json.dumps(
            {
                "domain": {"in": ["a.com", None]},
                "created_at": {"gt": "01.09.2026", "lt": "12.09.2026"},
            }
        )
    )
    assert spec["domain"]["in"] == ["a.com", ""]
    start = parse_bound("01.09.2026", end_of_day=False)
    end = parse_bound("12.09.2026", end_of_day=True)
    assert start is not None and end is not None and start < end
    row = {"domain": "a.com", "created_at": "12.09.2026 12:00:00 UTC"}
    assert row_matches(row, spec)
    assert not row_matches({"domain": "b.com", "created_at": row["created_at"]}, spec)
    assert not row_matches({"domain": "a.com", "created_at": "31.08.2026 23:00:00 UTC"}, spec)
    only_gt = {"created_at": {"gt": "12.09.2026 10:00:00 UTC"}}
    only_lt = {"created_at": {"lt": "12.09.2026 13:00:00 UTC"}}
    both = {"created_at": {"gt": "12.09.2026 10:00:00 UTC", "lt": "12.09.2026 13:00:00 UTC"}}
    assert row_matches(row, only_gt) and row_matches(row, only_lt)
    assert row_matches(row, both)


def test_url_filter_ignores_utm_source():
    row = {"url": "https://www.instagram.com/djharps/"}
    dirty = {
        "url": {
            "in": [
                "https://www.instagram.com/djharps/"
                "?utm_source=ig_web_copy_link&igsh=1"
            ]
        }
    }
    assert row_matches(row, dirty)
    assert row_matches(
        {"url": "https://www.instagram.com/djharps/?utm_source=ig_web_copy_link"},
        {"url": {"in": ["https://www.instagram.com/djharps/"]}},
    )
    assert not row_matches(
        {"url": "https://www.instagram.com/miley/"},
        {"url": {"in": ["https://www.instagram.com/djharps/?utm_source=x"]}},
    )
    assert not row_matches(
        {"domain": "instagram.com"},
        {"domain": {"in": ["https://www.instagram.com/djharps/?utm_source=x"]}},
    )


def test_xlsx_is_zip_excel_can_open():
    body = build_xlsx(["id", "url"], [[1, "https://example.com/a"]], sheet_name="Очередь")
    assert body[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "https://example.com/a" in xml
        assert "Очередь" in zf.read("xl/workbook.xml").decode("utf-8")
