"""Cookies сбора — из базы: общий браузер и свой браузер грузят их на старте и пишут раз в минуту и на выходе;
профиль парсера — постоянный по умолчанию, занятый — одноразовый с предупреждением."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from contextlib import contextmanager

import main as collector_main
from parser import cli, cookie_jar, shared_browser
from parser.cookie_jar import ContextJar, load_all, open_jar, save
from parser.db import initialize_database


def _cookie(name, domain="site.ru"):
    return {"name": name, "value": "v", "domain": domain, "path": "/", "expires": -1,
            "httpOnly": False, "secure": False, "sameSite": "Lax"}


class FakeContext:
    def __init__(self):
        self.store: dict = {}

    def add_cookies(self, cookies):
        for c in cookies:
            self.store[(c["name"], c["domain"], c["path"])] = dict(c)

    def cookies(self):
        return [dict(v) for v in self.store.values()]


class FakePage:
    def __init__(self):
        self.context = FakeContext()


def _names(path) -> set[str]:
    db = initialize_database(path)
    try:
        return {c["name"] for c in load_all(db)}
    finally:
        db.close()


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


# --- база ------------------------------------------------------------------------------------------


def test_open_jar_brings_schema_up_on_first_connect(dataset, tmp_path):
    """Хозяин общего браузера открывает базу раньше воркеров: таблица cookies создаётся сама."""
    path = str(tmp_path / "fresh.sqlite")
    jar = open_jar(path, log=lambda _line: None)
    ctx = FakeContext()
    assert jar.load(ctx) == 0
    ctx.add_cookies([_cookie("a")])
    assert jar.save(ctx) == 1
    assert _names(path) == {"a"}


# --- занятый профиль ---------------------------------------------------------------------------------


def test_profile_in_use(tmp_path):
    path = tmp_path / "profile"
    path.mkdir()
    assert not shared_browser.profile_in_use(str(path))  # нет замка
    lock = path / "SingletonLock"
    os.symlink(f"{socket.gethostname()}-{os.getppid()}", lock)
    assert shared_browser.profile_in_use(str(path))  # живой чужой Chromium
    lock.unlink()
    os.symlink(f"{socket.gethostname()}-{_dead_pid()}", lock)
    assert not shared_browser.profile_in_use(str(path))  # замок мёртвого — не помеха
    lock.unlink()
    os.symlink(f"{socket.gethostname()}-{os.getpid()}", lock)
    assert not shared_browser.profile_in_use(str(path))  # свой
    lock.unlink()
    os.symlink("other-host.example-1", lock)
    assert shared_browser.profile_in_use(str(path))  # другой компьютер (сетевой диск) — не трогаем


# --- общий браузер (режим «вкладки») ----------------------------------------------------------------------


def _host(dataset, db):
    host = shared_browser.SharedBrowserHost(headed=False, channel="chrome", user_data_dir="",
                                            path=str(dataset / "endpoint.json"))
    clock = [0.0]
    host.cookie_jar = ContextJar(lambda: initialize_database(db.path), log=lambda _l: None,
                                 clock=lambda: clock[0])
    host.page = FakePage()
    return host, clock


def test_shared_host_loads_saves_each_minute_and_at_close(dataset, db):
    save(db, [_cookie("old")])
    host, clock = _host(dataset, db)
    host._load_cookies()
    assert ("old", "site.ru", "/") in host.page.context.store
    host.page.context.add_cookies([_cookie("new")])
    assert host.save_cookies() == 0  # раньше минуты не пишем
    clock[0] += cookie_jar.SAVE_EVERY_SECONDS
    assert host.save_cookies() == 2
    host.page.context.add_cookies([_cookie("last")])
    del host.page.context.store[("old", "site.ru", "/")]  # сайт удалил
    host._close_session()  # чистый выход — дописать сразу
    assert host.page is None
    assert _names(db.path) == {"new", "last"}


def test_shared_host_dead_browser_does_not_save(dataset, db):
    host, _clock = _host(dataset, db)
    host._closed = True
    assert host.save_cookies(force=True) == 0


def test_shared_host_falls_back_to_temp_profile_when_locked(dataset, tmp_path, monkeypatch, capsys):
    profile = tmp_path / "profile"
    profile.mkdir()
    os.symlink(f"{socket.gethostname()}-{os.getppid()}", profile / "SingletonLock")
    seen = {}

    class Stop(Exception):
        pass

    def fake_session(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr("parser.browser.browser_session", fake_session)
    host = shared_browser.SharedBrowserHost(headed=False, channel="chrome", user_data_dir=str(profile),
                                            path=str(dataset / "endpoint.json"))
    try:
        host.open()
    except Stop:
        pass
    finally:
        host._drop_temp()
    assert seen and seen.get("user_data_dir") != str(profile)
    assert "занят другим Chromium" in capsys.readouterr().out


def _args(**kw):
    base = dict(headed=False, channel="chrome", user_data_dir="", system_profile=False, no_user_data_dir=False,
                profile_directory="Default", slow_mo=0, device_scale_factor=2.0)
    base.update(kw)
    return argparse.Namespace(**base)


class _FakeHost:
    made: list = []
    fail_with_profile = False

    def __init__(self, *, user_data_dir, **_kw):
        self.profile_dir = user_data_dir
        self.opened_with: list[str] = []
        _FakeHost.made.append(self)

    def open(self):
        self.opened_with.append(self.profile_dir)
        if self.profile_dir and _FakeHost.fail_with_profile:
            raise RuntimeError("profile locked")

    def close(self):
        pass


def test_tabs_use_persistent_profile_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr("parser.browser.parser_profile_dir", lambda: str(tmp_path / "chrome-profile"))
    monkeypatch.setattr(shared_browser, "SharedBrowserHost", _FakeHost)
    _FakeHost.made, _FakeHost.fail_with_profile = [], False
    host = cli._open_shared_browser(_args(), 2)
    assert host.opened_with == [str(tmp_path / "chrome-profile")]
    host = cli._open_shared_browser(_args(no_user_data_dir=True), 2)  # --no-profile
    assert host.opened_with == [""]


def test_tabs_profile_launch_failure_retries_with_temp_profile(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("parser.browser.parser_profile_dir", lambda: str(tmp_path / "chrome-profile"))
    monkeypatch.setattr(shared_browser, "SharedBrowserHost", _FakeHost)
    _FakeHost.made, _FakeHost.fail_with_profile = [], True
    host = cli._open_shared_browser(_args(), 2)
    assert host is not None and host.opened_with == [str(tmp_path / "chrome-profile"), ""]
    assert "одноразовый профиль" in capsys.readouterr().out


# --- свой браузер (воркер «окна», --browsers, --url) ------------------------------------------------------


def test_browser_holder_saves_before_close_and_reopen(dataset):
    saved: list[str] = []

    @contextmanager
    def factory():
        yield FakePage()

    holder = collector_main._BrowserHolder(factory, before_close=lambda page: saved.append("save"))
    holder.open()
    holder.close()
    assert saved == ["save"]
    holder.close()  # уже закрыт — второй записи нет
    assert saved == ["save"]


def test_browser_holder_close_survives_failing_save(dataset):
    @contextmanager
    def factory():
        yield FakePage()

    def boom(_page):
        raise RuntimeError("browser died")

    holder = collector_main._BrowserHolder(factory, before_close=boom)
    holder.open()
    holder.close()  # не падает
    assert holder.page is None


def test_collect_run_loads_db_cookies_and_saves_site_cookies_at_exit(dataset, monkeypatch):
    """Сбор своим браузером: cookies из базы — в контекст до первой страницы; поставленные сайтом — в базу."""
    from parser import config
    from parser.cli import main as scraper_main
    from test_watch_stop import stub_browser

    page = FakePage()
    seen_on_visit: list[set] = []

    @contextmanager
    def session(**_kw):
        yield page

    def on_page(p, url, store, capture, **kw):
        seen_on_visit.append(set(p.context.store))
        p.context.add_cookies([_cookie("from_site", domain="example.com")])
        return p

    stub_browser(monkeypatch)
    monkeypatch.setattr(collector_main, "browser_session", session)
    monkeypatch.setattr(collector_main, "_run_capture_on_page", on_page)
    db = initialize_database()
    save(db, [_cookie("remembered", domain="example.com")])
    db.close()
    assert scraper_main(["add", "https://example.com/1"]) == 0
    assert scraper_main(["run", "--no-profile", "--headless"]) == 0
    assert seen_on_visit and ("remembered", "example.com", "/") in seen_on_visit[0]
    assert _names(config.db_path()) == {"remembered", "from_site"}
