"""Режим «вкладки»: один браузер, N вкладок — каждую ведёт свой процесс-воркер (D-079).

Устройство:

* **координатор** (``python -m scraper run --workers N``, режим ``tabs``) держит главный
  lock сбора и сам запускает *один* браузер (``SharedBrowserHost``) — тот же профиль и канал,
  что у обычного ``run`` (или одноразовый при ``--no-profile``), с отладочным портом на
  127.0.0.1 (порт выбирает Chromium, ``--remote-debugging-port=0``). Адрес — в файле
  ``<collector.lock>.cdp.json`` (рядом с lock-файлом, только на время прогона);
* **воркеры** — те же процессы, что в режиме «окна» (общая очередь в SQLite, аренды,
  эксклюзивный захват ссылок, crawl-delay и ``--per-site`` на сайт, 429 → одна страница за
  раз), только вместо своего Chromium подключаются к общему по CDP (``connect_over_cdp``) и
  открывают в нём свою вкладку — *в фоне*, не выхватывая фокус у человека
  (``Target.createTarget`` с ``background: true``);
* одна вкладка — один процесс со своим Playwright: прокрутка, окна согласия, капча, загрузчик —
  без изменений, синхронный код как был (sync API Playwright не потокобезопасен, поэтому
  вкладки — не потоки одного процесса, а процессы над одним браузером);
* браузер упал — падают все вкладки: координатор замечает и запускает новый (адрес в файле —
  новое «поколение»), воркеры ловят ``BrowserCrashed``, переподключаются и повторяют свою
  страницу (она осталась за ними в аренде), прочие ссылки ждут в очереди;
* капча во вкладке: вкладка выходит на передний план и ждёт человека; остальные вкладки
  работают дальше в фоне. Две капчи сразу — по очереди (``flock`` ``<collector.lock>.captcha``),
  чтобы вкладки не перетягивали фокус друг у друга.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import urllib.request
from typing import Any, Callable, Optional

from . import config

ENDPOINT_SUFFIX = ".cdp.json"
# вкладка, открытая человеком: через столько секунд всё ещё пустая — закрыть (D-121)
FOREIGN_TAB_GRACE = 2.0
FOREIGN_TAB_URLS = ("", "about:blank", "chrome://newtab/", "chrome://new-tab-page/", "chrome-search://local-ntp/local-ntp.html")
CAPTCHA_FRONT_SUFFIX = ".captcha"
MODES = ("tabs", "windows")
DEFAULT_MODE = "tabs"

# родитель-координатор, каким он был при первом подключении (после его смерти getppid() — уже init)
_COORDINATOR: dict[str, Optional[int]] = {"pid": None}
# targetId вкладок этого процесса: после обрыва соединения (сторож убил драйвер, браузер
# переподключился) старые вкладки закрываются по id из новой сессии
_OWN_TARGETS: set[str] = set()
# targetId вкладки, которую процесс ведёт сейчас, — для сторожа страницы (его поток не может
# звать Playwright, а HTTP-адрес браузера закрыть вкладку может)
_current: dict[str, Optional[str]] = {"target": None, "endpoint": None}


def endpoint_path() -> str:
    return config.collector_lock_path() + ENDPOINT_SUFFIX


def captcha_front_path() -> str:
    return config.collector_lock_path() + CAPTCHA_FRONT_SUFFIX


def normalize_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in MODES else DEFAULT_MODE


def write_endpoint(path: str, data: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    try:
        os.chmod(tmp, 0o600)  # адрес отладочного порта — только владельцу
    except OSError:
        pass
    os.replace(tmp, path)


def read_endpoint(path: str) -> Optional[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not str(data.get("endpoint") or "").startswith("http://127.0.0.1:"):
        return None
    return data


def read_devtools_port(user_data_dir: str, *, timeout: float = 15.0) -> int:
    """Порт, который выбрал Chromium (``--remote-debugging-port=0``): файл DevToolsActivePort профиля."""
    path = os.path.join(user_data_dir, "DevToolsActivePort")
    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(path, encoding="utf-8") as fh:
                first = fh.readline().strip()
            if first.isdigit():
                return int(first)
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"браузер не открыл отладочный порт ({path})")
        time.sleep(0.1)


# --- координатор: один браузер на всех -------------------------------------------------


# одноразовые профили общего браузера (--no-profile) в $TMPDIR: ``photo-parser-tabs-<pid>-<случайное>``
TEMP_PROFILE_PREFIX = "photo-parser-tabs-"
# профиль старого вида (без pid в имени) и без замка Chromium — чей-то остаток, если старше суток
STALE_PROFILE_SECONDS = 24 * 3600


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: процесс есть, но чужой
        return True
    return True


def _profile_owner(path: str, name: str) -> Optional[int]:
    """Pid владельца профиля: из имени (новый вид) или из замка Chromium ``SingletonLock`` → «host-PID»."""
    rest = name[len(TEMP_PROFILE_PREFIX):]
    head = rest.split("-", 1)[0]
    if "-" in rest and head.isdigit():
        return int(head)
    try:
        target = os.readlink(os.path.join(path, "SingletonLock"))
    except OSError:
        return None
    tail = target.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def profile_in_use(path: str) -> bool:
    """Профиль Chromium открыт живым процессом: ``SingletonLock`` → «хост-PID» (чужой хост — занят)."""
    import socket

    try:
        target = os.readlink(os.path.join(path, "SingletonLock"))
    except OSError:
        return False
    host, _, pid = target.rpartition("-")
    if not pid.isdigit():
        return False
    if host and host != socket.gethostname():
        return True
    return int(pid) != os.getpid() and _pid_alive(int(pid))


def cleanup_stale_profiles(directory: Optional[str] = None, *, now: Optional[float] = None) -> int:
    """Убрать свои одноразовые профили, чей процесс умер (SIGKILL не даёт их удалить на выходе).

    Только каталоги с нашим префиксом; живой владелец (или не понять чей и моложе суток) — не трогаем.
    Вернуть, сколько удалено."""
    directory = directory or tempfile.gettempdir()
    now = time.time() if now is None else now
    removed = 0
    try:
        names = [n for n in os.listdir(directory) if n.startswith(TEMP_PROFILE_PREFIX)]
    except OSError:
        return 0
    for name in names:
        path = os.path.join(directory, name)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        owner = _profile_owner(path, name)
        if owner is not None:
            if owner == os.getpid() or _pid_alive(owner):
                continue
        else:
            try:
                if now - os.stat(path).st_mtime < STALE_PROFILE_SECONDS:
                    continue
            except OSError:
                continue
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            removed += 1
    if removed:
        print(f"[*] Удалено старых временных профилей браузера: {removed}")
    return removed


class SharedBrowserHost:
    """Браузер режима «вкладки». ``open`` → адрес в файле; ``pump`` — пока жив; ``restart`` после падения."""

    def __init__(self, *, headed: bool, channel: str, user_data_dir: str, profile_directory: str = "Default",
                 slow_mo: int = 0, device_scale_factor: float = 2.0, tabs: int = 1,
                 path: Optional[str] = None, max_restarts: int = 5, playwright: Any = None,
                 primary: bool = True, label: str = ""):
        self.headed = headed
        self.channel = channel
        self.profile_dir = user_data_dir
        self.temp_dir = ""
        self.profile_directory = profile_directory
        self.slow_mo = slow_mo
        self.device_scale_factor = device_scale_factor
        self.tabs = tabs
        self.path = path or endpoint_path()
        self.max_restarts = max_restarts
        self.restarts = 0
        self.generation = 0
        self.page = None
        self._stack = None
        self._closed = False
        self.released = False  # браузер закрыт намеренно (вкладки закончили / остановка)
        self.idle_closed = False  # закрыт, потому что вкладок не осталось: можно открыть снова
        self.started = time.time()
        self.first_run = last_run_id(config.db_path())  # прогоны воркеров — с номерами больше
        self._board_at = 0.0
        # несколько браузеров вкладок (D-126): один Playwright координатора на все (``tab_shards.SharedPlaywright``);
        # два sync_playwright в одном потоке не живут, а запуск второго добивал браузеры первого
        self.playwright = playwright
        self.primary = primary            # строку прогресса без окна печатает только первый браузер
        self.label = label                # «браузер 2» — в выводе
        self.user_data_dir_used = ""      # каталог профиля, с которым браузер открыт (по нему — его процессы)

    def open(self) -> str:
        from contextlib import ExitStack

        from .browser import browser_session

        user_data_dir = self.profile_dir
        if user_data_dir and profile_in_use(user_data_dir):
            # профиль держит другой Chromium (второй сбор --browsers, ручной запуск): не падаем —
            # одноразовый профиль, а cookies — из базы (parser.cookie_jar)
            print(f"[!] Профиль браузера {user_data_dir} занят другим Chromium — этот сбор идёт с одноразовым "
                  "профилем; cookies сайтов берутся из базы")
            user_data_dir = ""
        if not user_data_dir:
            # одноразовый профиль (--no-profile): свой каталог — из него читается порт
            cleanup_stale_profiles()  # остатки сборов, убитых SIGKILL (сотни МБ каждый)
            self.temp_dir = tempfile.mkdtemp(prefix=f"{TEMP_PROFILE_PREFIX}{os.getpid()}-")
            user_data_dir = self.temp_dir
        stack = ExitStack()
        try:
            if getattr(self, "playwright", None) is not None:
                from contextlib import contextmanager

                from .browser import _browser_session_body

                self.page = stack.enter_context(contextmanager(_browser_session_body)(
                    self.playwright.get(), headed=self.headed, slow_mo=self.slow_mo,
                    device_scale_factor=self.device_scale_factor, channel=self.channel,
                    user_data_dir=user_data_dir, profile_directory=self.profile_directory, cdp_url="",
                    remote_debugging=True,
                ))
            else:
                self.page = stack.enter_context(browser_session(
                    headed=self.headed, slow_mo=self.slow_mo, device_scale_factor=self.device_scale_factor,
                    channel=self.channel, user_data_dir=user_data_dir, profile_directory=self.profile_directory,
                    remote_debugging=True,
                ))
            port = read_devtools_port(user_data_dir)
        except BaseException:
            stack.close()
            self._drop_temp()
            raise
        self._stack = stack
        self._closed = False
        self.user_data_dir_used = user_data_dir
        try:
            self.page.context.on("close", lambda *_: setattr(self, "_closed", True))
            self._foreign = []
            self.page.context.on("page", lambda pg: self._foreign.append((pg, time.monotonic())))
        except Exception:  # noqa: BLE001
            pass
        self._show_home()
        self._load_cookies()
        self.generation += 1
        endpoint = f"http://127.0.0.1:{port}"
        write_endpoint(self.path, {"endpoint": endpoint, "generation": self.generation, "pid": os.getpid(),
                                   "started_at": time.time(), "headed": bool(self.headed)})
        return endpoint

    def _show_home(self) -> None:
        """Первая вкладка — живая сводка прогона; вкладки воркеров открываются рядом, в фоне.

        Убрать её нельзя: без своей вкладки окно браузера закрылось бы вместе с последней
        вкладкой воркера. Числа обновляет ``refresh_board`` (раз в BOARD_REFRESH_SECONDS).
        """
        try:
            self.page.set_content(board_html(int(self.tabs)))
        except Exception:  # noqa: BLE001 — табличка не обязательна
            pass
        self._board_at = 0.0
        self.refresh_board(force=True)

    def refresh_board(self, *, force: bool = False, pace: Optional[dict] = None,
                      stats: Optional[dict] = None, tabs_open: Optional[int] = None) -> None:
        """Обновить числа сводки (из базы сбора, только чтение); ошибки не мешают сбору.

        ``stats`` — сводка уже посчитана (несколько браузеров — один запрос на всех); ``tabs_open`` — вкладок
        во всех браузерах сбора."""
        if self.page is None or self._closed:
            return
        now = time.monotonic()
        headless = not self.headed
        if headless and (force or not getattr(self, "primary", True)):
            return  # табличку без окна никто не видит — и сразу после старта печатать нечего
        if not force and now - self._board_at < (HEADLESS_PROGRESS_SECONDS if headless else BOARD_REFRESH_SECONDS):
            return
        self._board_at = now
        stats = dict(stats) if stats is not None else board_stats(config.db_path(), self.first_run, self.started)
        stats["tabs_open"] = self.worker_tabs() if tabs_open is None else tabs_open
        stats.update(pace or {})  # подбор числа вкладок и подъём упавших (D-101)
        if headless:
            # без окна табличка невидима: вместо запросов к базе раз в 3 с — строка прогресса раз в 5 мин
            print(progress_line(stats), flush=True)
            return
        try:
            self.page.evaluate("s => window.render && window.render(s)", stats)
        except Exception:  # noqa: BLE001
            pass

    def pump(self, seconds: float) -> bool:
        """Подождать ``seconds``, давая Playwright разобрать события. False — браузер умер."""
        if self.page is None or self._closed:
            time.sleep(seconds)
            return False
        try:
            self.page.wait_for_timeout(int(seconds * 1000))
        except Exception:  # noqa: BLE001 — страница/браузер закрыты
            return False
        self._close_foreign_tabs()
        return not self._closed

    def _close_foreign_tabs(self) -> int:
        """Вкладку открыли руками («+» / Ctrl+T) — закрыть (D-121): в браузере сбора только вкладки сбора.

        Вкладки воркеров (адрес-метка ``about:blank#photo-parser-…``, потом сайт) и их всплывающие окна (есть
        opener — их закрывают сами воркеры) не трогаем. Решение — через ``FOREIGN_TAB_GRACE`` с после
        появления: вкладка всё ещё пустая (новая вкладка / about:blank) — значит, не наша."""
        pending = getattr(self, "_foreign", None)
        if not pending:
            return 0
        now = time.monotonic()
        keep, closed = [], 0
        for page, seen in pending:
            if now - seen < FOREIGN_TAB_GRACE:
                keep.append((page, seen))
                continue
            try:
                if page is self.page or page.is_closed():
                    continue
                url = page.url or ""
                opener = page.opener()
            except Exception:  # noqa: BLE001
                continue
            if opener is not None or url not in FOREIGN_TAB_URLS:
                continue
            try:
                page.close()
                closed += 1
            except Exception:  # noqa: BLE001
                continue
        self._foreign = keep
        if closed:
            print(f"[*] Закрыл вкладку, открытую вручную в браузере сбора ({closed})")
            from .activity import log as activity_log

            activity_log("foreign_tab_closed", "tabs", f"n={closed}")
        return closed

    def worker_tabs(self) -> int:
        """Сколько вкладок воркеров открыто сейчас (кроме первой — таблички)."""
        if self.page is None or self._closed:
            return 0
        try:
            return sum(1 for page in self.page.context.pages if page is not self.page)
        except Exception:  # noqa: BLE001
            return 0

    def release(self) -> None:
        """Закрыть браузер: вкладкам он больше не нужен (или остановка) — адрес убрать первым."""
        self.released = True
        self._drop_endpoint()
        self._close_session()

    def restart(self, reason: str = "") -> bool:
        # лимит — за окно, а не на весь сбор: ночью браузер может упасть и шестой раз (D-101)
        now = time.monotonic()
        self._recent = [t for t in getattr(self, "_recent", []) if now - t < RESTART_WINDOW_SECONDS]
        if len(self._recent) >= self.max_restarts:
            return False
        self._recent.append(now)
        self.restarts += 1
        print(f"[!] Общий браузер вкладок{f' ({self.label})' if self.label else ''} упал"
              f"{f' ({reason})' if reason else ''} — перезапуск "
              f"{len(self._recent)}/{self.max_restarts} за {RESTART_WINDOW_SECONDS // 60} мин; вкладки "
              "переподключатся и повторят свои страницы")
        from .activity import log as activity_log

        activity_log("shared_browser_restart", "tabs", f"n={self.restarts} {reason}"[:200], level="warn")
        self._close_session()
        try:
            self.open()
        except Exception as exc:  # noqa: BLE001
            print(f"[!] Общий браузер не запустился: {type(exc).__name__}: {exc}")
            return False
        return True

    def _cookie_jar(self):
        jar = getattr(self, "cookie_jar", None)
        if jar is None:
            from .cookie_jar import open_jar

            jar = self.cookie_jar = open_jar()
        return jar

    def _load_cookies(self) -> None:
        """Cookies из базы — в контекст общего браузера (как у настоящего Chrome: помнит сайты месяцами)."""
        try:
            self._cookie_jar().load(self.page.context)
        except Exception as exc:  # noqa: BLE001 — без cookies сбор идёт, как раньше
            print(f"[!] Cookies из базы не загружены: {type(exc).__name__}")

    def save_cookies(self, *, force: bool = False) -> int:
        """Cookies контекста — в базу: раз в минуту (``force`` — сразу, при чистом выходе)."""
        if self.page is None or getattr(self, "_closed", False):
            return 0
        try:
            jar = self._cookie_jar()
            context = self.page.context
            return jar.save(context) if force else jar.maybe_save(context)
        except Exception:  # noqa: BLE001 — запись cookies не мешает сбору
            return 0

    def _close_session(self) -> None:
        if self.page is not None and not getattr(self, "_closed", False):
            self.save_cookies(force=True)  # чистый выход/перезапуск: дописать cookies
        stack, self._stack = self._stack, None
        self.page = None
        if stack is not None:
            try:
                stack.close()
            except Exception:  # noqa: BLE001 — мёртвый браузер закрывается с ошибкой
                pass
        self._drop_temp()

    def _drop_temp(self) -> None:
        if self.temp_dir:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = ""

    def _drop_endpoint(self) -> None:
        try:
            if (read_endpoint(self.path) or {}).get("pid") == os.getpid():
                os.remove(self.path)
        except OSError:
            pass

    def close(self) -> None:
        self._drop_endpoint()
        self._close_session()


# --- сводка на первой вкладке ---------------------------------------------------------------

BOARD_REFRESH_SECONDS = 3.0
# без окна (headless) — строка прогресса в вывод, а не табличка
HEADLESS_PROGRESS_SECONDS = 300.0
# перезапусков общего браузера — не больше max_restarts за столько секунд
RESTART_WINDOW_SECONDS = 30 * 60
BOARD_ACTIVE_LIMIT = 12


def _read_only(db_path: str):
    import sqlite3

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    return conn


def last_run_id(db_path: str) -> int:
    try:
        conn = _read_only(db_path)
    except Exception:  # noqa: BLE001 — базы ещё нет
        return 0
    try:
        row = conn.execute("SELECT COALESCE(MAX(run_id), 0) AS n FROM runs").fetchone()
        return int(row["n"] or 0)
    except Exception:  # noqa: BLE001
        return 0
    finally:
        conn.close()


def progress_line(stats: dict[str, Any]) -> str:
    """Строка прогресса сбора вкладками (headless): страницы, фото, очередь, вкладки, время."""
    if not stats.get("ok"):
        return f"[*] Сбор идёт {int(stats.get('elapsed') or 0) // 60} мин; вкладок открыто {stats.get('tabs_open', 0)}"
    return (f"[*] Прогресс: страниц {stats.get('parsed', 0)} (без контента {stats.get('failed', 0)}), "
            f"фото {stats.get('saved', 0)}, в очереди {stats.get('queue', 0)}, "
            f"вкладок {stats.get('tabs_open', 0)}, {int(stats.get('elapsed') or 0) // 60} мин")


def board_stats(db_path: str, first_run: int, started: float) -> dict[str, Any]:
    """Сводка прогона вкладок: прогоны воркеров — run_id больше ``first_run``.

    Время в ``runs``/``links`` — текст «дд.мм.гггг», по нему не сравнить; поэтому граница — номер прогона.
    """
    stats: dict[str, Any] = {"elapsed": max(0, int(time.time() - started)), "ok": False}
    try:
        conn = _read_only(db_path)
    except Exception:  # noqa: BLE001
        return stats
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(saved), 0) AS saved, "
            "COALESCE(SUM(skipped_duplicates), 0) AS dups, COALESCE(SUM(capture_errors), 0) AS errors "
            "FROM runs WHERE run_id > ?", (first_run,)).fetchone()
        stats.update(runs=int(row["runs"]), saved=int(row["saved"]), dups=int(row["dups"]),
                     errors=int(row["errors"]))
        pages = {r["status"]: int(r["n"]) for r in conn.execute(
            "SELECT status, COUNT(*) AS n FROM links WHERE last_run_id > ? "
            "AND status IN ('parsed', 'failed', 'captcha', 'blocked', 'robots', 'gone', 'dead') "
            "GROUP BY status", (first_run,))}
        stats["parsed"] = pages.pop("parsed", 0)
        stats["failed"] = sum(pages.values())
        stats["queue"] = int(conn.execute(
            "SELECT COUNT(*) FROM links WHERE status IS NULL").fetchone()[0])
        stats["active"] = [str(r["url"]) for r in conn.execute(
            "SELECT url FROM links WHERE status = 'parsing' AND lease_expires_at > ? "
            "ORDER BY last_attempt_at DESC LIMIT ?", (time.time(), BOARD_ACTIVE_LIMIT))]
        stats["ok"] = True
    except Exception:  # noqa: BLE001 — база занята/старая схема: покажем, что есть
        pass
    finally:
        conn.close()
    return stats


def board_html(tabs: int) -> str:
    """Страница сводки: разметка + ``window.render(stats)``; адреса — только текстом (textContent)."""
    return (
        "<!doctype html><meta charset='utf-8'><title>photo-parser: сбор</title>"
        "<style>body{font:15px/1.5 -apple-system,system-ui,sans-serif;margin:40px;color:#222}"
        "h2{margin:0 0 4px}.sub{color:#777;margin-bottom:24px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;max-width:900px}"
        ".card{border:1px solid #e3e3e3;border-radius:10px;padding:12px 14px}"
        ".n{font-size:26px;font-weight:600}.l{color:#666;font-size:13px}"
        "ol{max-width:900px;padding-left:20px;color:#444}li{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
        ".hint{color:#888;font-size:13px;margin-top:28px;max-width:900px}</style>"
        f"<h2>photo-parser: сбор, вкладок параллельно — до {int(tabs)}</h2>"
        "<div class='sub' id='sub'>запуск…</div><div class='sub' id='pace'></div>"
        "<div class='grid'>"
        "<div class='card'><div class='n' id='saved'>—</div><div class='l'>новых картинок</div></div>"
        "<div class='card'><div class='n' id='parsed'>—</div><div class='l'>страниц разобрано</div></div>"
        "<div class='card'><div class='n' id='queue'>—</div><div class='l'>ссылок в очереди</div></div>"
        "<div class='card'><div class='n' id='dups'>—</div><div class='l'>повторов пропущено</div></div>"
        "<div class='card'><div class='n' id='failed'>—</div><div class='l'>страниц не вышло</div></div>"
        "<div class='card'><div class='n' id='errors'>—</div><div class='l'>картинок с ошибкой</div></div>"
        "</div><h3>Сейчас разбираются</h3><ol id='active'></ol>"
        "<div class='hint'>Вкладки справа открываются в фоне и фокус не забирают. Капча — её вкладка ждёт "
        "вас (терминал и дашборд скажут, где). Остановить: дашборд → «Остановить сбор» или "
        "<code>python -m scraper stop</code>. Окно закроется само.</div>"
        "<script>"
        "function fmt(n){return (n==null)?'—':Number(n).toLocaleString('ru-RU')}"
        "function dur(s){var h=Math.floor(s/3600),m=Math.floor(s%3600/60),c=s%60;"
        "return (h?h+' ч ':'')+(h||m?m+' мин ':'')+c+' с'}"
        "window.render=function(s){"
        "['saved','parsed','queue','dups','failed','errors'].forEach(function(k){"
        "document.getElementById(k).textContent=fmt(s[k])});"
        "document.getElementById('sub').textContent='идёт '+dur(s.elapsed||0)+"
        "' · открыто вкладок: '+(s.tabs_open||0)+(s.ok?'':' · база занята, числа обновятся');"
        "var p=document.getElementById('pace');p.textContent=(s.tabs_allowed==null)?'':"
        "('работают вкладок: '+s.tabs_allowed+' из '+s.tabs_max+(s.tabs_note?' — '+s.tabs_note:''))+"
        "(s.tabs_respawned?' · упавших поднято заново: '+s.tabs_respawned:'');"
        "var ol=document.getElementById('active');ol.textContent='';"
        "(s.active||[]).forEach(function(u){var li=document.createElement('li');li.textContent=u;ol.appendChild(li)});"
        "if(!(s.active||[]).length){var li=document.createElement('li');li.textContent='—';ol.appendChild(li)}"
        "};</script>"
    )


# --- воркер: своя вкладка в общем браузере ----------------------------------------------


class CoordinatorGone(RuntimeError):
    """Координатора вкладок (родителя воркера) больше нет — и общего браузера тоже."""


def wait_endpoint(path: str, *, connect: Callable[[str], Any], timeout: float = 90.0,
                  parent_pid: Optional[int] = None) -> Any:
    """Подключиться к общему браузеру; браузер перезапускается — ждать нового адреса.

    Адрес пишет координатор — родитель воркера (``pid`` в файле). Родитель сменился (его убили,
    воркер усыновлён init) или адрес чужой — ждать нечего.
    """
    deadline = time.monotonic() + timeout
    last_error: Optional[BaseException] = None
    while True:
        parent = os.getppid()
        if parent_pid is not None and parent != parent_pid:
            raise CoordinatorGone("координатор вкладок завершился — общего браузера больше нет")
        data = read_endpoint(path)
        if data is not None and int(data.get("pid") or 0) == parent:
            try:
                return connect(str(data["endpoint"]))
            except Exception as exc:  # noqa: BLE001 — браузер ещё не поднялся
                last_error = exc
        if time.monotonic() >= deadline:
            raise RuntimeError(f"общий браузер вкладок недоступен ({path}): {last_error}")
        time.sleep(0.5)


class SharedTabs:
    """Вкладки одного процесса в общем контексте браузера (висит на ``context._parser_shared``)."""

    def __init__(self, browser, context, endpoint: str):
        self.browser = browser
        self.context = context
        self.endpoint = endpoint
        self.cdp = browser.new_browser_cdp_session()
        self.pages: list = []
        self._serial = 0

    def owns(self, page) -> bool:
        return any(page is own for own in self.pages)

    def opened_by_us(self, page) -> bool:
        """Всплывающее окно одной из наших вкладок (чужие вкладки соседей — не трогаем)."""
        try:
            opener = page.opener()
        except Exception:  # noqa: BLE001
            return False
        return opener is not None and self.owns(opener)

    def close_stale(self) -> int:
        """Вкладки этого процесса из оборванной сессии (сторож, переподключение) — закрыть."""
        closed = 0
        for target in list(_OWN_TARGETS):
            try:
                self.cdp.send("Target.closeTarget", {"targetId": target})
                closed += 1
            except Exception:  # noqa: BLE001 — уже закрыта / браузер новый
                pass
            _OWN_TARGETS.discard(target)
        return closed

    def new_tab(self):
        """Своя вкладка в фоне: фокус остаётся у человека (и у вкладки с капчей)."""
        self._serial += 1
        marker = f"about:blank#photo-parser-{os.getpid()}-{self._serial}"
        with self.context.expect_page(lambda pg: pg.url == marker, timeout=30000) as info:
            try:
                result = self.cdp.send("Target.createTarget", {"url": marker, "background": True})
            except Exception:  # noqa: BLE001 — сборка без фоновых вкладок: обычная
                result = self.cdp.send("Target.createTarget", {"url": marker})
        page = info.value
        target = str((result or {}).get("targetId") or "")
        self.pages.append(page)
        if target:
            _OWN_TARGETS.add(target)
            page._parser_target_id = target  # noqa: SLF001
        _current.update(target=target or None, endpoint=self.endpoint)

        def forget(closed_page, target=target) -> None:
            self.pages[:] = [own for own in self.pages if own is not closed_page]
            _OWN_TARGETS.discard(target)
            if _current.get("target") == target:
                _current["target"] = None

        page.on("close", forget)
        return page

    def close_all(self) -> None:
        for page in list(self.pages):
            try:
                page.close()
            except Exception:  # noqa: BLE001
                pass
        self.pages.clear()
        try:
            self.cdp.detach()
        except Exception:  # noqa: BLE001
            pass


def close_current_tab_http(timeout: float = 5.0) -> bool:
    """Для сторожа страницы (свой поток, Playwright звать нельзя): закрыть зависшую вкладку
    через HTTP отладочного порта — висящий вызов Playwright тут же падает «Target closed»."""
    target, endpoint = _current.get("target"), _current.get("endpoint")
    if not target or not endpoint:
        return False
    try:
        req = urllib.request.Request(f"{endpoint}/json/close/{target}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — только 127.0.0.1
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False
