"""«Весь сайт» переживает прогон: «Разобрать очередь» и счётчик очереди его помнят (решение владельца 05.12)."""

from __future__ import annotations

import argparse
import json

import main as collector_main
from parser.cli import build_run_args
from parser.db import LinkRepository
from parser.overview import _queue
from parser.queuefile import effective_depth, last_run_whole_site
from parser.settings import UNLIMITED_DEPTH


def _ns(**over) -> argparse.Namespace:
    base = dict(urls=[], depth=None, max_pages=None, whole_site=False, time_limit=None, headed=False,
                no_profile=True, fast=False, captcha_timeout=None, max_attempts=None, analysis_mode="manual",
                video_mode=None)
    base.update(over)
    return argparse.Namespace(**base)


def _last_run(db, run_id: int, **config) -> None:
    db.execute("INSERT INTO runs (run_id, status, all_dir, started_at, config_json) "
               "VALUES (?, 'finished', '', '2026-12-05T00:00:00', ?)", (run_id, json.dumps(config)))


def _site(links: LinkRepository) -> None:
    """Свой сайт: стартовая разобрана, внутри ждут глубокие страницы; плюс ссылка на чужой сайт."""
    links.add_discovered(["https://own.test/"], source_url="queue.txt", depth=0)
    links.mark_parsed("https://own.test/", depth=0)
    links.add_discovered(["https://own.test/a", "https://own.test/b"], source_url="https://own.test/", depth=2)
    links.add_discovered(["https://other.test/x"], source_url="https://own.test/", depth=1)
    links.add_discovered(["https://fresh.test/"], source_url="queue.txt", depth=0)


def test_config_snapshot_records_whole_site(dataset):
    args = collector_main.build_parser().parse_args(["--whole-site"])
    data = json.loads(collector_main._config_snapshot(args))
    assert data["crawl_whole_site"] is True


def test_queue_run_continues_whole_site_of_last_run(db):
    _last_run(db, 1, crawl_depth=0, crawl_whole_site=True, same_domain_only=True)
    assert last_run_whole_site(db)
    args = build_run_args(_ns(), db)
    assert args.crawl_whole_site and args.same_domain_only
    assert effective_depth(args) == UNLIMITED_DEPTH


def test_explicit_depth_or_old_run_rows_keep_depth(db):
    # записи прогонов до правки флага не несут — очередь идёт как раньше, на записанной глубине
    _last_run(db, 1, crawl_depth=0, max_pages=1_000_000)
    assert not getattr(build_run_args(_ns(), db), "crawl_whole_site", False)
    _last_run(db, 2, crawl_depth=0, crawl_whole_site=True)
    args = build_run_args(_ns(depth=0), db)  # глубина 0 задана явно — «весь сайт» не включается
    assert not getattr(args, "crawl_whole_site", False) and args.crawl_depth == 0


def test_queue_counter_splits_own_and_other_sites(db):
    links = LinkRepository(db)
    _site(links)
    _last_run(db, 1, crawl_depth=0)
    q = _queue(db)
    assert (q["whole_site"], q["due_now"], q["waiting"]) == (False, 1, 4)  # глубина 0 — только fresh.test
    assert (q["own_sites_due"], q["own_sites_waiting"], q["other_sites_waiting"]) == (3, 3, 1)
    _last_run(db, 2, crawl_depth=0, crawl_whole_site=True)
    q = _queue(db)
    # «весь сайт»: свои сайты на любой глубине, чужой домен не в счёт
    assert (q["whole_site"], q["due_now"], q["depth"]) == (True, 3, "без предела")


def _owner_settings() -> None:
    """Как у владельца: галка «весь сайт» и рядом crawl_depth=0, max_pages=1."""
    from parser.settings import settings_path

    with open(settings_path(), "w", encoding="utf-8") as f:
        json.dump({"crawl_whole_site": True, "crawl_depth": 0, "max_pages": 1}, f)


def test_settings_whole_site_beats_depth_zero_and_page_cap(db):
    from parser.settings import UNLIMITED_PAGES

    _owner_settings()
    args = build_run_args(_ns(), db)  # «Разобрать очередь»
    assert args.crawl_whole_site and args.same_domain_only
    assert effective_depth(args) == UNLIMITED_DEPTH and args.max_pages == UNLIMITED_PAGES
    args = build_run_args(_ns(urls=["https://own.test/"]), db)  # «Собрать по ссылкам»
    assert args.crawl_whole_site and effective_depth(args) == UNLIMITED_DEPTH
    links = LinkRepository(db)
    _site(links)
    q = _queue(db)
    assert (q["whole_site"], q["due_now"]) == (True, 3)


def test_explicit_depth_still_beats_settings_whole_site(db):
    _owner_settings()
    args = build_run_args(_ns(urls=["https://own.test/"], depth=0), db)  # «только эта страница»
    assert not args.crawl_whole_site and effective_depth(args) == 0
    args = build_run_args(_ns(depth=2), db)
    assert effective_depth(args) == 2
