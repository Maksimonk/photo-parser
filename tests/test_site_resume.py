"""Досбор сайтов по головным ссылкам и параллельный разбор очереди (D-102)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
from contextlib import contextmanager

import main as collector_main
from parser import config
from parser.cli import _work_probe, main as scraper_main
from parser.crawl import crawl_site
from parser.db import Database, LinkRepository, RunRepository, SiteRepository, initialize_database
from parser.queuefile import QueueFileFollower, import_queue
from parser.settings import UNLIMITED_DEPTH


@contextmanager
def _fake_browser(**kwargs):
    yield object()


def stub_browser(monkeypatch, graph):
    visited: list[str] = []

    def on_page(page, url, store, capture, **kw):
        visited.append(url)
        return page

    monkeypatch.setattr(collector_main, "browser_session", _fake_browser)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    monkeypatch.setattr(collector_main, "collect_site_links", lambda page: graph.get(visited[-1], []))
    return visited


@contextmanager
def opened():
    db = Database(config.db_path())
    try:
        yield LinkRepository(db)
    finally:
        db.close()


def parse(links: LinkRepository, url: str, depth: int) -> None:
    links.add_discovered([url], source_url=url, depth=depth)
    links.mark_parsed(url, depth=depth)
    # разобрано нынешним алгоритмом: иначе первый сбор вернул бы в очередь всё разобранное (D-097)
    links.db.execute("INSERT INTO collector_meta (key, value) VALUES ('crawl_algo', ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (str(config.CRAWL_ALGO_VERSION),))


def run_flags(*extra: str) -> list[str]:
    return ["--no-profile", "--headless", "--analysis", "manual", *extra]


def fake_running_run(db, run_id: int, batch_id: int) -> None:
    """Строка идущего прогона пачки ``batch_id``: живой владелец (родительский процесс тестов)."""
    db.execute(
        "INSERT INTO runs (run_id, status, started_at, pid, host, heartbeat_at, config_json) "
        "VALUES (?, 'running', '2026-12-04T00:00:00Z', ?, ?, ?, ?)",
        (run_id, os.getppid(), socket.gethostname(), 1e10, json.dumps({"batch_id": batch_id})),
    )


# --- задача 1: досбор сайтов ------------------------------------------------------------------


def test_parsed_head_is_reopened_inner_pages_only_unparsed(dataset, monkeypatch, capsys):
    """Головная уже разобрана — открывается заново (новые ссылки), внутренние — только неразобранные."""
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    db = initialize_database()
    try:
        links = LinkRepository(db)
        parse(links, "https://site.test/", 0)
        parse(links, "https://site.test/a", 1)
        links.add_discovered(["https://site.test/b"], source_url="https://site.test/", depth=1)
    finally:
        db.close()
    graph = {"https://site.test/": ["https://site.test/a", "https://site.test/b", "https://site.test/new"]}
    visited = stub_browser(monkeypatch, graph)
    assert scraper_main(["run", "https://site.test/", "--only-given", "--depth", "2", *run_flags()]) == 0
    assert visited[0] == "https://site.test/"
    assert sorted(visited) == ["https://site.test/", "https://site.test/b", "https://site.test/new"]
    out = capsys.readouterr().out
    assert "открою заново" in out and "повторно не открываются" in out
    with opened() as links:
        assert links.get("https://site.test/")["status"] == "parsed"
        assert links.get("https://site.test/new")["status"] == "parsed"


def test_parsed_head_is_reopened_without_only_given_too(dataset, monkeypatch):
    """Без --only-given (вместе с прежней очередью) головная тоже открывается заново."""
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    db = initialize_database()
    try:
        links = LinkRepository(db)
        parse(links, "https://site.test/", 0)
        parse(links, "https://site.test/a", 1)
        links.add_discovered(["https://old.test/"], source_url="queue.txt", depth=0)
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {"https://site.test/": ["https://site.test/a", "https://site.test/c"]})
    assert scraper_main(["run", "https://site.test/", "--depth", "1", *run_flags()]) == 0
    assert sorted(visited) == ["https://old.test/", "https://site.test/", "https://site.test/c"]


def test_adopt_into_batch_takes_unfinished_and_unreached_but_not_running_batches(db):
    links = LinkRepository(db)
    runs = RunRepository(db)
    # ваш сайт: головная и одна внутренняя разобраны, остальное ждёт (в т.ч. ошибка с повтором позже)
    parse(links, "https://site.test/", 0)
    parse(links, "https://site.test/done", 1)
    links.add_discovered(["https://site.test/x", "https://site.test/y"], source_url="https://site.test/", depth=1)
    links.mark_failed("https://site.test/y", error="503", retry_in=3600)
    # введён раньше, до него не дошли
    links.add_discovered(["https://unreached.test/"], source_url="queue.txt", depth=0)
    # начатый чужой сайт: его хвост ждёт
    parse(links, "https://started.test/", 0)
    links.add_discovered(["https://started.test/z"], source_url="https://started.test/", depth=1)
    # не начатый сайт, но его ссылку держит идущий сейчас сбор (пачка 7)
    links.add_discovered(["https://busy.test/"], source_url="queue.txt", depth=0, batch_id=7)
    fake_running_run(db, 1, 7)
    # пачка прошедшего сбора — её недоразобранное можно забрать
    links.add_discovered(["https://site.test/old-batch"], source_url="https://site.test/", depth=1, batch_id=3)

    assert runs.active_batch_ids() == {7}
    batch = links.new_batch_id()
    links.add_discovered(["https://site.test/"], source_url="https://site.test/", depth=0, batch_id=batch)
    got = links.adopt_into_batch(batch, ["site.test"], keep_batches=runs.active_batch_ids())
    assert got == {"domain": 3, "unreached": 1, "unreached_sites": 1}
    in_batch = {r["url"] for r in db.query_all("SELECT url FROM links WHERE batch_id = ?", (batch,))}
    assert {"https://site.test/x", "https://site.test/y", "https://site.test/old-batch",
            "https://unreached.test/"} <= in_batch
    assert "https://started.test/z" not in in_batch and "https://busy.test/" not in in_batch
    assert "https://site.test/done" not in in_batch  # разобранное не трогается
    assert links.get("https://busy.test/")["batch_id"] == 7
    # новая пачка — уже «свой» сайт для режима «весь сайт»
    assert "unreached.test" in links.seed_domains(batch)


def test_orphaned_running_batch_is_not_protected(db):
    db.execute(
        "INSERT INTO runs (run_id, status, started_at, pid, host, heartbeat_at, config_json) "
        "VALUES (1, 'running', 'x', 999999, ?, 0, ?)",
        (socket.gethostname(), json.dumps({"batch_id": 4})),
    )
    db.execute("INSERT INTO runs (run_id, status, started_at, config_json) VALUES (2, 'finished', 'x', ?)",
               (json.dumps({"batch_id": 5}),))
    assert RunRepository(db).active_batch_ids() == set()


def test_adopt_into_batch_chunks_big_lists(db):
    links = LinkRepository(db)
    heads = [f"https://s{i}.test/" for i in range(1200)]
    links.add_discovered(heads, source_url="queue.txt", depth=0)
    batch = links.new_batch_id()
    got = links.adopt_into_batch(batch, [f"s{i}.test" for i in range(1100)])
    assert got["domain"] == 1100 and got["unreached"] == 100
    assert links.count("batch_id = ?", (batch,)) == 1200


def test_cli_only_given_adopts_unreached_sites(dataset, monkeypatch, capsys):
    monkeypatch.setenv("PHOTO_PARSER_MIN_DOMAIN_DELAY", "0")
    db = initialize_database()
    try:
        links = LinkRepository(db)
        parse(links, "https://site.test/", 0)
        links.add_discovered(["https://site.test/x"], source_url="https://site.test/", depth=1)
        links.add_discovered(["https://unreached.test/"], source_url="queue.txt", depth=0)
        parse(links, "https://started.test/", 0)
        links.add_discovered(["https://started.test/z"], source_url="https://started.test/", depth=1)
        links.add_discovered(["https://busy.test/"], source_url="queue.txt", depth=0, batch_id=9)
        fake_running_run(db, 1, 9)
    finally:
        db.close()
    visited = stub_browser(monkeypatch, {})
    assert scraper_main(["run", "site.test", "--only-given", "--whole-site", *run_flags()]) == 0
    assert sorted(v.rstrip("/") for v in visited) == ["https://site.test", "https://site.test/x",
                                                       "https://unreached.test"]
    out = capsys.readouterr().out
    assert "до них не дошли: 1" in out and "Недоразобранных страниц ваших сайтов" in out
    with opened() as links:
        assert links.get("https://started.test/z")["status"] is None
        assert links.get("https://busy.test/")["status"] is None
        assert links.get("https://busy.test/")["batch_id"] == 9


def test_config_snapshot_has_batch_and_lock_keys(dataset):
    args = collector_main.build_parser().parse_args([])
    args.batch_id = 12
    data = json.loads(collector_main._config_snapshot(args))
    assert data["batch_id"] == 12
    assert data["collect_lock"] == os.path.basename(config.collector_lock_path())


def test_unreached_heads_first_and_sites_still_alternate(db):
    """Не начатые сайты (стартовая, глубина 0) — раньше глубоких страниц начатых, но сайты чередуются."""
    links = LinkRepository(db)
    sites = SiteRepository(db)
    for site in ("a.test", "b.test"):
        parse(links, f"https://{site}/", 0)
        links.add_discovered([f"https://{site}/p{i}" for i in range(3)], source_url=f"https://{site}/", depth=2)
        sites.reserve_page_start(site, 0.0)
        db.execute("UPDATE sites SET last_page_at = 1 WHERE domain = ?", (site,))  # давно, «отдохнул»
    links.add_discovered(["https://h1.test/", "https://h2.test/", "https://h3.test/"], source_url="queue.txt",
                         depth=0)
    picked: list[str] = []
    while True:
        row = links.next_unparsed("", UNLIMITED_DEPTH, min_depth=0)
        if row is None:
            break
        picked.append(row["domain"])
        sites.reserve_page_start(row["domain"], 0.0)  # как DomainThrottle: начало страницы
        links.mark_parsed(row["url"], depth=int(row["depth"]))
    assert len(picked) == 9
    assert set(picked[:3]) == {"h1.test", "h2.test", "h3.test"}
    assert all(x != y for x, y in zip(picked, picked[1:], strict=False)), picked


# --- задача 2: разбор очереди -------------------------------------------------------------------


def write_queue(*lines: str) -> None:
    config.ensure_data_layout()
    with open(config.queue_file_path(), "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_queue_follower_imports_only_on_change_and_not_too_often(db):
    links = LinkRepository(db)
    write_queue("https://first.test/")
    import_queue(links)
    clock = Clock()
    follower = QueueFileFollower(links, interval=30, clock=clock, log=lambda _m: None)
    assert follower() == 0  # файл не менялся
    write_queue("https://second.test/")
    assert follower() == 0  # рано: прошло меньше 30 с
    assert links.get("https://second.test/") is None
    clock.now += 31
    assert follower() == 1
    assert links.get("https://second.test/")["depth"] == 0
    clock.now += 31
    assert follower() == 0  # уже подхвачено
    write_queue("https://third.test/")
    assert follower(force=True) == 1  # очередь кончилась — посмотреть сразу


def test_queue_follower_errors_never_raise(db, monkeypatch):
    links = LinkRepository(db)
    write_queue("https://first.test/")
    follower = QueueFileFollower(links, interval=0, log=lambda _m: None)
    write_queue("https://second.test/")

    def boom(*a, **k):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("parser.queuefile.import_queue", boom)
    assert follower() == 0
    monkeypatch.undo()


def test_concurrent_imports_do_not_duplicate(db):
    """Несколько вкладок подхватывают queue.txt одновременно: ни дублей, ни ошибок."""
    LinkRepository(db).add_discovered(["https://done.test/"], source_url="x", depth=0)
    LinkRepository(db).mark_parsed("https://done.test/", depth=0)
    write_queue(*[f"https://q{i}.test/" for i in range(40)], "https://done.test/")
    errors: list[BaseException] = []

    def worker():
        conn = Database(config.db_path())
        try:
            for _ in range(3):
                import_queue(LinkRepository(conn), sanitize=False)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    links = LinkRepository(db)
    assert links.count("url LIKE 'https://q%'") == 40
    with open(config.queue_file_path(), encoding="utf-8") as fh:
        text = fh.read()
    assert text.count("https://done.test/") == 1 and "# спарсено" in text
    assert all(f"https://q{i}.test/" in text for i in range(40))
    leftovers = [n for n in os.listdir(os.path.dirname(config.queue_file_path())) if n.endswith(".tmp")]
    assert leftovers == []


def test_resume_picks_up_queue_txt_written_during_crawl(db):
    links = LinkRepository(db)
    write_queue("https://first.test/")
    import_queue(links)
    follower = QueueFileFollower(links, interval=0, log=lambda _m: None)
    visited: list[str] = []

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if len(visited) == 1:
            write_queue("https://later.test/")  # человек дописал файл, пока сбор идёт
        return []

    crawl_site("", visit=visit, links=links, crawl_depth=0, resume=True, follow_queue=follower)
    assert visited == ["https://first.test", "https://later.test"]


def test_whole_site_resume_refreshes_own_sites(db):
    """«Весь сайт»: стартовая ссылка нового сайта, добавленная во время сбора, — тоже свой сайт."""
    links = LinkRepository(db)
    links.add_discovered(["https://a.test/"], source_url="queue.txt", depth=0)
    visited: list[str] = []
    tree = {"https://a.test": ["https://a.test/1", "https://ext.test/x"], "https://b.test": ["https://b.test/1"]}

    def visit(url, depth, is_first, record_hrefs=None):
        visited.append(url.rstrip("/"))
        if len(visited) == 1:
            links.add_discovered(["https://b.test/"], source_url="dashboard", depth=0)
        return tree.get(url.rstrip("/"), [])

    crawl_site("", visit=visit, links=links, crawl_depth=UNLIMITED_DEPTH, resume=True, same_domain_only=True,
               domains_refresh_seconds=0)
    assert sorted(visited) == ["https://a.test", "https://a.test/1", "https://b.test", "https://b.test/1"]
    assert links.get("https://ext.test/x")["status"] is None  # чужой сайт по-прежнему не обходится


def test_work_probe_sees_sites_added_later(db):
    links = LinkRepository(db)
    links.add_discovered(["https://ext.test/x"], source_url="https://gone.test/", depth=1)
    ns = argparse.Namespace(db=None)
    args = argparse.Namespace(crawl_whole_site=True, same_domain_only=True, crawl_depth=0, batch_id=None,
                              per_site=1)
    probe = _work_probe(ns, args, since=0.0)
    assert probe() == 0  # чужая ссылка, своих сайтов нет (D-126: число сайтов, где можно взять страницу)
    links.add_discovered(["https://new.test/"], source_url="queue.txt", depth=0)
    assert probe() == 1  # каждая проверка открывает базу и берёт свои сайты заново


def test_queue_and_collect_tasks_start_while_others_run(monkeypatch):
    from parser.dashboard import control_api

    monkeypatch.setattr(control_api, "_collecting_holder", lambda: {"pid": 123})
    monkeypatch.setattr(control_api, "_lock_holder", lambda path: None)
    running = [{"kind": "queue", "conflict": "collector", "title": "Разобрать очередь"},
               {"kind": "collect", "conflict": "collector", "title": "Собрать по ссылкам"},
               {"kind": "analyze", "conflict": "analysis", "title": "Анализ"}]
    for kind in ("queue", "collect"):
        assert control_api.conflict_reason(control_api.KINDS[kind], running) is None


def test_many_parallel_collects_get_their_own_locks(dataset, monkeypatch):
    from parser import locks

    monkeypatch.delenv("PHOTO_PARSER_COLLECTOR_LOCK", raising=False)
    assert locks.MAX_PARALLEL_RUNS >= 1000
    held = []
    try:
        for _ in range(70):  # больше прежнего предела 64
            held.append(locks.acquire_collector("test"))
            monkeypatch.delenv("PHOTO_PARSER_COLLECTOR_LOCK", raising=False)
        assert held[-1].path.endswith(".run70")
        assert len(locks.collecting_holders()) == 70
        assert locks.tidy_run_files()["removed"] == 0
    finally:
        for lock in held:
            lock.release()
    assert locks.tidy_run_files()["removed"] >= 69
    assert not locks.any_collecting()

