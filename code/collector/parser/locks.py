"""Блокировка единственного экземпляра: один сборщик на один датасет.

Два процесса сбора на одной базе делают одну и ту же работу и раньше перетирали
файлы друг друга (номер файла считался по листингу каталога). Теперь процесс сбора
держит ``flock`` на ``<database>/collector.lock``; ядро снимает блокировку само,
когда процесс умирает (в том числе от ``kill -9``), поэтому «вечных» lock-файлов нет.

Файл не удаляется при выходе — в нём лежит JSON с pid/host/временем последнего владельца, чтобы
сообщение об отказе было понятным. Все замки — в ``<database>/run/``; лишние (замки прошедших
параллельных сборов и воркеров) убирает ``tidy_run_files`` — только взяв замок самого файла, а
``acquire`` после захвата сверяет, что файл под этим именем тот же (иначе берёт заново): удаление
не даёт двоим «держать» один замок.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import time
from typing import Any, Optional

try:  # на Windows fcntl нет: блокировка тогда только информационная
    import fcntl

    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover
    _HAVE_FCNTL = False


class LockBusy(RuntimeError):
    """Блокировку держит другой живой процесс."""

    def __init__(self, path: str, holder: Optional[dict[str, Any]]):
        self.path = path
        self.holder = holder or {}
        pid = self.holder.get("pid", "?")
        purpose = self.holder.get("purpose", "?")
        super().__init__(f"{path} занят процессом pid={pid} ({purpose})")


def owner_id() -> str:
    """Идентификатор владельца аренды: хост:pid — виден в БД (lease_owner)."""
    return f"{socket.gethostname()}:{os.getpid()}"


class ProcessLock:
    """``with ProcessLock(path, purpose="collector"):`` — эксклюзивно, без ожидания."""

    def __init__(self, path: str, *, purpose: str):
        self.path = path
        self.purpose = purpose
        self._fh = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def acquire(self) -> "ProcessLock":
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        legacy = legacy_path(self.path)
        if legacy and is_locked(legacy, legacy=False):
            raise LockBusy(legacy, read_holder(legacy))  # процесс прежней версии держит замок на старом месте
        for _attempt in range(20):
            fh = open(self.path, "a+", encoding="utf-8")
            if not _HAVE_FCNTL:
                break
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                holder = read_holder(self.path)
                fh.close()
                raise LockBusy(self.path, holder) from None
            if same_file(fh.fileno(), self.path):
                break
            fh.close()  # файл убрали (tidy_run_files), пока мы его открывали — взять новый
        info = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "purpose": self.purpose,
            "started_at": time.time(),
            "argv": sys.argv[1:][:20],
        }
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps(info, ensure_ascii=False))
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
        self._fh = fh
        return self

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            if _HAVE_FCNTL:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def __enter__(self) -> "ProcessLock":
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def read_holder(path: str) -> Optional[dict[str, Any]]:
    """Что записал последний владелец (может быть уже мёртв — см. ``is_locked``)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.loads(fh.read() or "{}")
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def same_file(fd: int, path: str) -> bool:
    """Открытый файл — всё ещё тот, что лежит под этим именем."""
    try:
        a, b = os.fstat(fd), os.stat(path)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def legacy_path(path: str) -> Optional[str]:
    """Где замок лежал до папки ``run/`` (рядом с базой). Пока работает процесс прежней версии, он держит
    замок там — проверки занятости смотрят и туда (переходное: после перезапуска всех процессов не нужно)."""
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.basename(folder) != "run":
        return None
    return os.path.join(os.path.dirname(folder), os.path.basename(path))


def is_locked(path: str, *, legacy: bool = True) -> bool:
    """Держит ли сейчас кто-то блокировку (проба без захвата); и на прежнем месте замка."""
    old = legacy_path(path) if legacy else None
    if old and is_locked(old, legacy=False):
        return True
    if not _HAVE_FCNTL or not os.path.isfile(path):
        return False
    try:
        fh = open(path, "a+", encoding="utf-8")
    except OSError:
        return False
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    finally:
        fh.close()


def locked_holder_pid(path: str) -> Optional[int]:
    """PID процесса, который прямо сейчас держит блокировку, иначе None."""
    if not is_locked(path):
        return None
    old = legacy_path(path)
    holder = read_holder(old if old and is_locked(old, legacy=False) else path) or {}
    try:
        pid = int(holder.get("pid") or 0)
    except (TypeError, ValueError):
        return None
    if holder.get("host") and holder.get("host") != socket.gethostname():
        return None
    return pid or None


# --- несколько сборов сразу (D-082) ------------------------------------------------------------
# Каждый сбор (run / координатор воркеров / watch) держит свой замок: основной ``collector.lock``
# или следующий свободный ``collector.lock.run<N>``. Сборы делят общую очередь в SQLite: аренды и
# эксклюзивный захват не дают двоим открыть одну ссылку, ``reclaim_stale`` трогает только аренды
# умерших владельцев. Свой замок процесс записывает в PHOTO_PARSER_COLLECTOR_LOCK — от него считаются
# слоты воркеров, адрес общего браузера вкладок и файл остановки, поэтому сборы не мешают друг другу.
RUN_SUFFIX = ".run"
# сколько сборов сразу: практически без предела — «Разобрать очередь» можно запускать дополнительно
# сколько угодно раз, не прерывая идущие (D-102); номер берётся первый свободный, файлы — по факту
MAX_PARALLEL_RUNS = 1000


def collector_lock_base() -> str:
    """Основной замок сбора (без суффикса ``.runN`` своего сбора)."""
    import re

    from . import config

    return re.sub(r"\.run\d+$", "", config.collector_lock_path())


def collector_lock_paths() -> list[str]:
    """Основной замок и замки дополнительных сборов, которые есть на диске."""
    import glob
    import re

    base = collector_lock_base()
    numbers = set()
    for root in filter(None, (base, legacy_path(base))):
        numbers |= {int(m.group(1)) for p in glob.glob(root + RUN_SUFFIX + "*")
                    if (m := re.search(r"\.run(\d+)$", p))}
    return [base] + [f"{base}{RUN_SUFFIX}{n}" for n in sorted(numbers)]


def collecting_holders() -> list[dict[str, Any]]:
    """Идущие сборы: владельцы занятых замков (``path`` — какой замок)."""
    out = []
    for path in collector_lock_paths():
        if is_locked(path):
            out.append({**(read_holder(path) or {}), "path": path})
    return out


def live_lock_pids() -> set[int]:
    """Pid тех, кто сейчас держит замки сбора: основной, ``.runN``, вкладки ``.wN`` (и прежнее место).

    Нужен сверке прогонов: pid строки ``running`` жив, но замка не держит — это чужой процесс с тем же
    номером (pid переиспользован после SIGKILL/перезагрузки), а прогон оборван."""
    import glob

    pids: set[int] = set()
    for base in collector_lock_paths():
        for root in filter(None, (base, legacy_path(base))):
            for path in [root, *glob.glob(root + ".w*")]:
                if path.endswith((".json", ".tmp")) or ".tmp" in os.path.basename(path):
                    continue
                if not is_locked(path, legacy=False):
                    continue
                pid = (read_holder(path) or {}).get("pid")
                try:
                    if pid:
                        pids.add(int(pid))
                except (TypeError, ValueError):
                    pass
    return pids


def any_collecting() -> bool:
    return any(is_locked(p) for p in collector_lock_paths())


def collecting_pid() -> Optional[int]:
    """pid первого идущего сбора (для подписей «идёт сбор, pid …»)."""
    for path in collector_lock_paths():
        pid = locked_holder_pid(path)
        if pid:
            return pid
    return None


def acquire_collector(purpose: str, *, parallel: bool = True) -> "ProcessLock":
    """Замок нового сбора: основной, а если он занят — следующий свободный ``.runN``.

    ``parallel=False`` — только основной (как раньше). Занятый своим сбором путь записывается в
    окружение (наследуют воркеры). Все заняты — ``LockBusy`` основного замка.
    """
    from . import config

    base = collector_lock_base()
    try:
        lock = ProcessLock(base, purpose=purpose).acquire()
        os.environ["PHOTO_PARSER_COLLECTOR_LOCK"] = base
        _forget_live(base)
        _tidy_quietly()
        return lock
    except LockBusy:
        if not parallel:
            raise
        first_busy = sys.exc_info()[1]
    for n in range(2, MAX_PARALLEL_RUNS + 1):
        path = f"{base}{RUN_SUFFIX}{n}"
        try:
            lock = ProcessLock(path, purpose=f"{purpose} (сбор {n})").acquire()
        except LockBusy:
            continue
        os.environ["PHOTO_PARSER_COLLECTOR_LOCK"] = path
        _forget_live(path)
        print(f"[*] Уже идёт другой сбор — этот запускаю параллельно (сбор {n}, свои браузеры)", flush=True)
        _ = config  # путь своего сбора — config.collector_lock_path() в этом процессе и потомках
        _tidy_quietly()
        return lock
    raise first_busy  # type: ignore[misc]


def _forget_live(path: str) -> None:
    """Новый сбор с этим замком: параметры на ходу прошлого сбора (D-103) не наследуются."""
    from .live_tune import clear

    clear(path)


# --- уборка run/ ---------------------------------------------------------------------------------
# Замки и файлы прогонов копятся: каждый параллельный сбор — свой ``collector.lock.runN``, у каждого —
# замки воркеров ``.wN``, адрес общего браузера ``.cdp.json``, «окно капчи» ``.captcha``, «стоп» ``.stop``.
# До папки ``run/`` всё это лежало рядом с базами (``database/``).
_LOCK_NAMES = ("collector.lock", "dashboard.lock", "monitor.lock", "env_sync.lock", "analysis.lock",
               "analysis.follow.lock", "probes.lock")
# ``.pace.jsonl`` / ``.tabs.json`` — скорость загрузки страниц и разрешённое число вкладок (D-101);
# ``.live.json`` — параметры сбора, изменённые на ходу (D-103)
# ``.metrics.jsonl`` (и ``.1``) — журнал метрик вкладок; ``.bN.cdp.json`` — адрес браузера N сбора (D-126)
_PLAIN_SUFFIXES = (".cdp.json", ".captcha", ".stop", ".pace.jsonl", ".tabs.json", ".live.json", ".metrics.jsonl",
                   ".metrics.jsonl.1")
_BROWSER_SUFFIX = re.compile(r"\.b\d+$")


def _remove_if_free(path: str) -> bool:
    """Удалить файл замка, если его никто не держит: под своим захватом (см. ``ProcessLock.acquire``)."""
    if not _HAVE_FCNTL:
        return False
    try:
        fh = open(path, "a+", encoding="utf-8")
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        if not same_file(fh.fileno(), path):
            return False
        os.remove(path)
        return True
    except OSError:
        return False
    finally:
        fh.close()


def _owner_of(name: str) -> Optional[str]:
    for suffix in _PLAIN_SUFFIXES:
        if name.endswith(suffix):
            owner = name[: -len(suffix)]
            if suffix == ".cdp.json":  # браузер 2…N сбора вкладками: collector.lock.b2.cdp.json
                owner = _BROWSER_SUFFIX.sub("", owner)
            return owner
    return None


def tidy_run_files(database: Optional[str] = None) -> dict[str, int]:
    """Убрать замки и файлы прогонов, которые никто не держит: прошедшие параллельные сборы (``.runN``) и
    воркеры (``.wN``) в ``run/``; на прежнем месте (рядом с базами) — все свободные замки. Основные замки
    в ``run/`` остаются (их держат по одному). → {"removed": N, "busy": M}."""
    from . import config

    database = database or config.database_dir()
    out = {"removed": 0, "busy": 0}
    run = os.path.join(database, config.RUN_DIRNAME)
    for folder, legacy in ((run, False), (database, True)):
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            owner = _owner_of(name)
            stem = owner or name
            ours = stem.startswith("collector.lock") or stem in _LOCK_NAMES or stem.endswith(".migrate.lock")
            if not ours:
                continue
            if not legacy and (stem in _LOCK_NAMES or stem.endswith(".migrate.lock")) and owner is None:
                continue  # основной замок в run/ — не трогаем
            if owner is not None:  # простой файл прогона: убрать, если его сбор не идёт
                if is_locked(os.path.join(folder, owner), legacy=False):
                    out["busy"] += 1
                    continue
                try:
                    os.remove(path)
                    out["removed"] += 1
                except OSError:
                    pass
                continue
            if _remove_if_free(path):
                out["removed"] += 1
            else:
                out["busy"] += 1
    return out


def _tidy_quietly() -> None:
    try:
        tidy_run_files()
    except Exception:  # noqa: BLE001 — уборка не мешает сбору
        pass
