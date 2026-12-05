"""Главная: «новых фото за сутки» без потолка 50 000; домены по статусу страниц (нажатие на статус)."""

from __future__ import annotations

from datetime import timedelta

from parser import clock
from parser.dashboard import server
from parser.db import ImageRecord, LinkRepository
from parser.queuefile import add_urls


def test_day_count_has_no_ceiling(db, images, monkeypatch):
    """Раньше счёт шёл по последним 50 000 строкам — при сборе быстрее упирался в «+50 000»."""
    monkeypatch.setattr(server, "_RECENT_IMAGES", 3)  # куски по 3 строки вместо 50 000
    now = clock.now_utc()
    ages = [timedelta(days=5)] * 8 + [timedelta(hours=5)] * 7 + [timedelta(minutes=3)] * 4
    for i, age in enumerate(ages):
        image_id = images.save(ImageRecord(source_url=f"https://cdn.example.com/{i}.jpg",
                                           page_url="https://example.com/p", download_status="downloaded"))
        db.execute("UPDATE images SET downloaded_at = ? WHERE image_id = ?", (clock.stamp(now - age), image_id))
    # ещё не скачанные строки в конце — не обрывают поиск
    for i in range(5):
        images.save(ImageRecord(source_url=f"https://cdn.example.com/p{i}.jpg", page_url="https://example.com/p"))
    server._recent_cache.clear()
    got = server._recent_counts(db, "t")
    assert got["images_hour"] == 4 and got["images_day"] == 11


def test_link_domains_by_status(db):
    links = LinkRepository(db)
    add_urls(links, [f"https://a.example/{i}" for i in range(3)] + ["https://b.example/1", "https://c.example/1"])
    db.execute("UPDATE links SET status = 'failed', last_error = 'Timeout 30000ms' "
               "WHERE domain IN ('a.example', 'b.example')")
    server._link_domains_cache.clear()
    got = server.live_link_domains(db.path, "failed")
    assert got["domains_total"] == 2 and got["links_total"] == 4
    assert [d["domain"] for d in got["domains"]] == ["a.example", "b.example"]  # больше страниц — выше
    assert got["domains"][0]["n"] == 3 and got["domains"][0]["error"] == "Timeout 30000ms"
    pending = server.live_link_domains(db.path, "pending")
    assert [d["domain"] for d in pending["domains"]] == ["c.example"] and "error" not in pending["domains"][0]
    assert server.live_link_domains(db.path, "x; DROP")["domains"] == []  # чужое — не в запрос

