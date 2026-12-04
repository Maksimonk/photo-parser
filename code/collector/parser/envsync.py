"""Окружение догоняет код само (D-077): после ``git pull`` ничего ставить руками не нужно.

Что нужно коду — «отпечаток» из трёх частей:

* ``packages`` — Python окружения, группы библиотек профиля (``install.json``), содержимое их
  ``requirements*.txt`` (вместе с ``-r``), индекс torch и список установленных пакетов (``*.dist-info``);
* ``browser`` — версия Playwright, ревизия Chromium под неё (``browsers.json`` пакета), каталог
  браузеров и есть ли в нём эта ревизия;
* ``models`` — профиль анализа и выбор моделей/позы из ``analysis_settings.json``, исходники, из которых
  складывается список весов (``analysis/models.py``, ``zoo``, ``pose``, ``doctor.profile_weights``,
  ``configs/pose_selected.yaml``), каталоги моделей и кэша, стоят ли библиотеки анализа; плюс файлы
  весов прошлой синхронизации — на месте и того же размера.

Быстрая проверка (``check``) — только чтение файлов и ``stat``: без сети, без pip, без импорта
библиотек — миллисекунды. Совпало с записанным после последней успешной синхронизации
(``<database>/env_sync.json``) — ничего не делается. Не совпало или записи нет (первый запуск) —
``ensure`` запускает отдельный процесс ``python -m scraper env sync --auto`` (замок ``env_sync.lock``:
двух pip одновременно не будет; тот же замок держит ``--upgrade``). Он делает только устаревшие части:

1. ``pip install -r`` групп профиля с ``--upgrade-strategy only-if-needed``: ставится недостающее и то,
   что не подходит под требования; уже подходящее не трогается; затем ``pip check``;
2. Chromium под версию Playwright — если этой ревизии нет в каталоге браузеров;
3. веса моделей профиля: недостающие и битые (sha256) докачиваются; файл, уже сверенный с тем же
   размером и временем изменения, повторно не хэшируется.

Не делает: ``git pull``, открытые наборы (~7 ГБ — только ``--upgrade`` / ``datasets download``),
резервную копию баз (миграции при открытии базы сами делают ``pre_migration_backup``), системные
пакеты (sudo). Ошибка (нет сети) — статус «ошибка», сам повтор не раньше чем через 30 мин (или кнопкой
«Повторить» в «Управлении», или ``python -m scraper env sync``); изменились требования — сразу.

Обновлённый пакет, который уже загружен работающими процессами, отмечается в ``changed_packages``;
дашборд и служба замечают смену версий сами и перезапускаются, когда сбор и анализ не идут (``upkeep``).

Выключить: настройка ``auto_env_sync = false`` (Настройки сбора) или ``PHOTO_PARSER_AUTO_ENV_SYNC=0``.
Запущено не из виртуального окружения — не ставит никогда (поставило бы глобально).

Модуль только на стандартной библиотеке: работает, когда зависимостей ещё нет.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Any, Callable, Optional, Sequence

from . import config

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
STATE_FILENAME = "env_sync.json"
LOG_FILENAME = "env_sync.log"
LOCK_FILENAME = "env_sync.lock"
SWITCH_ENV = "PHOTO_PARSER_AUTO_ENV_SYNC"
SETTING_KEY = "auto_env_sync"
COMPONENTS = ("packages", "browser", "models")
TITLES = {"packages": "библиотеки", "browser": "браузер", "models": "модели"}
STEP_TITLES = {"packages": "1. Библиотеки", "browser": "2. Браузер", "models": "3. Модели анализа"}
RETRY_AFTER_ERROR = 30 * 60.0  # секунд: после ошибки сам — не чаще (кнопка «Повторить» — сразу)

# откуда складывается список весов профиля (doctor.profile_weights) — от корня проекта
_MODEL_SOURCES = (
    "code/collector/parser/analysis/models.py",
    "code/collector/parser/doctor.py",
    "code/collector/parser/analysis/zoo",
    "code/collector/parser/analysis/pose",
    "configs/pose_selected.yaml",
)
_MODEL_SETTING_KEYS = ("profile", "enable_models", "disable_models")
_DIST = re.compile(r"^(?P<name>.+?)-(?P<version>[^-]+)\.(?:dist-info|egg-info)$")

_state_lock = threading.Lock()
_children: list[subprocess.Popen] = []


# --- пути и состояние ------------------------------------------------------------------------


def state_path() -> str:
    return os.path.join(config.database_dir(), STATE_FILENAME)


def log_path() -> str:
    return os.path.join(config.database_dir(), LOG_FILENAME)


def lock_path() -> str:
    return os.path.join(config.run_dir(), LOCK_FILENAME)


def load_state() -> dict[str, Any]:
    try:
        with open(state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def update_state(**changes: Any) -> dict[str, Any]:
    """Дописать ключи в ``env_sync.json`` (атомарно). Пишет только тот, кто держит замок."""
    with _state_lock:
        state = load_state()
        state.update(changes)
        path = state_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return state


def in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def _setting_off() -> bool:
    path = os.environ.get("PHOTO_PARSER_SETTINGS") or config.settings_file()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get(SETTING_KEY) is False


def enabled() -> tuple[bool, str]:
    """Можно ли синхронизировать само. (False, почему) — выключено или нельзя."""
    if os.environ.get(SWITCH_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return False, f"выключено ({SWITCH_ENV}=0)"
    if _setting_off():
        return False, f"выключено настройкой {SETTING_KEY} = false (Настройки сбора)"
    if not in_venv():
        return False, ("запущено не из виртуального окружения проекта — глобально ничего не ставлю "
                       "(запускайте через photo_parser/bin/python или .venv/bin/python)")
    return True, ""


# --- отпечаток ---------------------------------------------------------------------------------


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:20]


def site_dirs() -> list[str]:
    paths = sysconfig.get_paths()
    out: list[str] = []
    for key in ("purelib", "platlib"):
        path = paths.get(key)
        if path and path not in out and os.path.isdir(path):
            out.append(path)
    return out


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_distributions() -> dict[str, str]:
    """{пакет: версия} по каталогам ``*.dist-info`` окружения — без импорта и без pip."""
    out: dict[str, str] = {}
    for directory in site_dirs():
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            match = _DIST.match(name)
            if match and not name.startswith("__"):
                out[normalize(match.group("name"))] = match.group("version")
    return out


def changed_packages(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Пакеты, которые были и сменили версию или удалены («numpy 1.26 → 2.1»). Новые — не в счёт."""
    return [f"{name} {before[name]} → {after.get(name) or 'удалён'}" for name in sorted(before)
            if after.get(name) != before[name]]


def requirement_closure(files: Sequence[str]) -> list[str]:
    """Файлы требований вместе с подключёнными через ``-r`` (порядок обхода, без повторов)."""
    seen: list[str] = []
    queue = [os.path.abspath(f) for f in files]
    while queue:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.append(path)
        try:
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue
        for line in lines:
            text = line.split("#", 1)[0].strip()
            for prefix in ("-r ", "--requirement ", "--requirement="):
                if text.startswith(prefix):
                    queue.append(os.path.join(os.path.dirname(path), text[len(prefix):].strip()))
    return seen


def _hash_paths(paths: Sequence[str], root: str) -> str:
    """sha256 содержимого файлов (каталог — все файлы в нём); нет файла — тоже часть отпечатка."""
    digest = hashlib.sha256()
    for path in paths:
        full = path if os.path.isabs(path) else os.path.join(root, path)
        files = [full]
        if os.path.isdir(full):
            files = sorted(os.path.join(d, n) for d, dirs, names in os.walk(full)
                           for n in names if n.endswith((".py", ".yaml", ".yml", ".json")) and "__pycache__" not in d)
        for name in files:
            digest.update(os.path.relpath(name, root).encode())
            try:
                with open(name, "rb") as fh:
                    digest.update(fh.read())
            except OSError:
                digest.update(b"<missing>")
    return digest.hexdigest()[:20]


def _playwright_package() -> Optional[str]:
    spec = importlib.util.find_spec("playwright")  # верхний пакет: только поиск, без импорта
    locations = list(spec.submodule_search_locations or []) if spec else []
    return locations[0] if locations else None


def chromium_revision() -> Optional[str]:
    """Ревизия Chromium, которую ждёт установленный Playwright (его ``browsers.json``)."""
    package = _playwright_package()
    if not package:
        return None
    try:
        with open(os.path.join(package, "driver", "package", "browsers.json"), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    for item in data.get("browsers") or []:
        if isinstance(item, dict) and item.get("name") == "chromium":
            return str(item.get("revision") or "") or None
    return None


def chromium_dir(revision: str) -> str:
    from . import browsers

    base = browsers.browsers_path()
    if base == "0":  # PLAYWRIGHT_BROWSERS_PATH=0 — браузеры внутри пакета
        base = os.path.join(_playwright_package() or "", "driver", "package", ".local-browsers")
    return os.path.join(base, f"chromium-{revision}")


def _analysis_settings_subset() -> dict[str, Any]:
    from .install_state import analysis_settings_path

    try:
        with open(analysis_settings_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in _MODEL_SETTING_KEYS or k.startswith("pose")}


def _model_dirs() -> tuple[str, str]:
    from .analysis.config import cache_dir, models_dir  # только стандартная библиотека

    return models_dir(), cache_dir()


def _weights_present(files: Sequence[Sequence[Any]]) -> bool:
    for item in files:
        try:
            path, size = str(item[0]), int(item[1])
        except (IndexError, TypeError, ValueError):
            return False
        try:
            if os.path.getsize(path) != size:
                return False
        except OSError:
            return False
    return True


def fingerprint(root: str = PROJECT_ROOT, *, dists: Optional[dict[str, str]] = None,
                choice: Optional[dict[str, Any]] = None) -> dict[str, str]:
    """Отпечаток нужного: {часть: хэш}. Только файлы и ``stat`` — без сети и без импорта библиотек."""
    from . import browsers
    from .install_state import requirement_paths, resolve_choice

    choice = choice or resolve_choice()
    dists = installed_distributions() if dists is None else dists
    files = requirement_closure(requirement_paths(root, choice["groups"]))
    packages = {"python": [os.path.realpath(sys.executable), sys.version.split()[0]],
                "groups": choice["groups"], "requirements": _hash_paths(files, root),
                "torch_index": os.environ.get("PHOTO_PARSER_TORCH_INDEX"), "installed": _digest(sorted(dists.items()))}
    if "playwright" in dists:
        revision = chromium_revision()
        browser: dict[str, Any] = {"playwright": dists["playwright"], "revision": revision,
                                   "path": browsers.browsers_path(),
                                   "present": bool(revision) and os.path.isdir(chromium_dir(revision or ""))}
    else:
        browser = {"playwright": None}
    if choice["analysis"]:
        models: dict[str, Any] = {"profile": choice["profile"], "settings": _analysis_settings_subset(),
                                  "sources": _hash_paths(_MODEL_SOURCES, root), "dirs": _model_dirs(),
                                  "libraries": any(n.startswith("opencv") for n in dists)}
    else:
        models = {"analysis": False}
    return {"packages": _digest(packages), "browser": _digest(browser), "models": _digest(models)}


def evaluate(root: str = PROJECT_ROOT, *, state: Optional[dict[str, Any]] = None,
             parts: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Что устарело против записанного: {parts, stale, digest}."""
    state = load_state() if state is None else state
    parts = fingerprint(root) if parts is None else parts
    synced = (state.get("synced") or {}).get("parts") or {}
    stale = [c for c in COMPONENTS if parts.get(c) != synced.get(c)]
    if "models" not in stale and not _weights_present(state.get("weights") or []):
        stale.append("models")
    return {"parts": parts, "stale": stale, "digest": _digest({"parts": parts, "stale": stale})}


def _is_running() -> bool:
    from .locks import is_locked

    return is_locked(lock_path())


def check(root: str = PROJECT_ROOT, *, now: Optional[float] = None) -> dict[str, Any]:
    """Быстрая сверка. ``state``: ok | needed | running | error (повтор позже) | disabled."""
    now = time.time() if now is None else now
    on, why = enabled()
    if not on:
        return {"state": "disabled", "reason": why, "stale": []}
    state = load_state()
    result = evaluate(root, state=state)
    failed = state.get("failed") or {}
    if _is_running():
        result["state"] = "running"
    elif not result["stale"]:
        result["state"] = "ok"
    elif failed.get("digest") == result["digest"] and now < float(failed.get("retry_at") or 0):
        result["state"] = "error"
        result["reason"] = failed.get("error") or ""
    else:
        result["state"] = "needed"
    return result


def _reap() -> None:
    _children[:] = [p for p in _children if p.poll() is None]


def spawn(*, force: bool = False, skip_packages: bool = False) -> Optional[int]:
    """``python -m scraper env sync --auto`` отдельным процессом (своя сессия: Ctrl+C его не прерывает).

    ``skip_packages`` — библиотеки не трогать (их сейчас загружает сбор или анализ, запустивший проверку)."""
    _reap()
    cmd = [sys.executable, "-m", "scraper", "env", "sync", "--auto"] + (["--force"] if force else [])
    os.makedirs(config.database_dir(), exist_ok=True)
    env = dict(os.environ, PHOTO_PARSER_DASHBOARD="0", PYTHONUNBUFFERED="1")
    if skip_packages:
        env[SKIP_PACKAGES_ENV] = "1"
    try:
        log_fh = open(log_path(), "a", encoding="utf-8")
    except OSError:
        return None
    try:
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fh,
                                stderr=subprocess.STDOUT, start_new_session=True)
    except OSError:
        return None
    finally:
        log_fh.close()
    _children.append(proc)
    return proc.pid


def ensure(root: str = PROJECT_ROOT, *, force: bool = False, log: Optional[Callable[[str], None]] = None,
           starter: Optional[Callable[..., Optional[int]]] = None, skip_packages: bool = False) -> dict[str, Any]:
    """Проверить и, если окружение отстало от кода, запустить фоновую синхронизацию (не ждёт её).

    ``force`` — запустить и при совпавшем отпечатке, и до срока повтора после ошибки (кнопка
    «Повторить»). ``starter`` — запуск процесса (тесты подставляют свой).
    """
    try:
        result = check(root)
    except Exception as exc:  # noqa: BLE001 — проверка не должна ронять запуск программы
        return {"state": "error", "reason": f"проверка окружения: {type(exc).__name__}: {exc}", "stale": []}
    if result["state"] in ("disabled", "running"):
        return result
    if result["state"] in ("ok", "error") and not force:
        return result
    stale = list(result.get("stale") or [])
    if "packages" in stale and not force:
        why = "эта команда сейчас загрузит библиотеки" if skip_packages else packages_busy()
        if why:
            skip_packages = True
            if stale == ["packages"]:
                # ставить нечего, кроме пакетов, а их сейчас нельзя: подождать простоя (следующая проверка)
                result["state"] = "deferred"
                result["reason"] = f"библиотеки отстали от кода — поставлю, когда освободится ({why})"
                return result
    pid = (starter or spawn)(force=force, **({"skip_packages": True} if skip_packages else {}))
    if pid:
        result["state"] = "running"
        result["pid"] = pid
        if log is not None:
            what = ", ".join(TITLES[c] for c in result["stale"]) or "всё"
            log(f"[*] Окружение: докачиваю нужное новому коду в фоне ({what}) — запуск не ждёт; "
                f"журнал: {log_path()}")
    return result


# --- сама синхронизация (отдельный процесс, под замком) -------------------------------------


DEFER_PACKAGES_SECONDS = 10 * 60.0  # отложенная установка пакетов — повтор не раньше
SKIP_PACKAGES_ENV = "PHOTO_PARSER_ENV_SYNC_SKIP_PACKAGES"  # запуск из run/analyze: эта команда сейчас их загрузит


def packages_busy() -> Optional[str]:
    """Почему сейчас нельзя менять пакеты: работающие процессы сбора/анализа держат их загруженными (pip
    подменил бы onnxruntime/playwright под живым процессом, ленивые импорты упали бы посреди прогона)."""
    try:
        from .upkeep import busy_reason

        why = busy_reason(include_env_sync=False)
    except Exception:  # noqa: BLE001 — не смогли проверить: считаем, что можно (как раньше)
        return None
    if why:
        return why
    try:
        from .locks import is_locked
        from .monitor import lock_path as monitor_lock

        if is_locked(monitor_lock()):
            return "идёт бесконечный парсинг"
    except Exception:  # noqa: BLE001
        pass
    return None


def sync_packages(root: str, report: Any) -> tuple[str, str]:
    from .install_state import resolve_choice
    from .upgrade import install_libraries

    return install_libraries(root, report, groups=resolve_choice()["groups"])


def sync_browser(root: str, report: Any) -> tuple[str, str]:
    from . import browsers

    importlib.invalidate_caches()
    if not browsers.has_playwright():
        return "fail", "нет пакета playwright — библиотеки не поставились"
    revision = chromium_revision()
    if revision and os.path.isdir(chromium_dir(revision)):
        return "ok", f"Chromium {revision} для этой версии Playwright уже на месте"
    return browsers.install(log=report.line, capture=True)


def sync_models(root: str, report: Any, holder: dict[str, Any]) -> tuple[str, str]:
    """Веса профиля: недостающие и битые — докачать; сверенные раньше (размер и время те же) — не хэшировать."""
    from .install_state import resolve_choice

    holder["weights"], holder["verified"] = [], {}
    if not resolve_choice()["analysis"]:
        return "skip", "анализ не выбран — модели не нужны"
    importlib.invalidate_caches()
    if importlib.util.find_spec("cv2") is None:
        return "fail", "библиотеки анализа не установлены (нет OpenCV) — модели после них"
    from .analysis import models
    from .doctor import profile_weights

    profile, weights = profile_weights()
    verified_before = load_state().get("verified") or {}
    fetched, broken, failed = [], [], []
    for item in weights:
        name = item["name"]
        spec = models.get_spec(name)
        if spec.library:  # кэш библиотеки (CLIP, FaceNet): есть — хорошо, нет — пусть она скачает
            if not models.is_available(name):
                try:
                    models.download_model(name, log=report.line)
                    fetched.append(name)
                except models.ModelError as exc:
                    failed.append((name, str(exc)))
            continue
        path = models.model_path(name)
        try:
            st: Optional[os.stat_result] = os.stat(path)
        except OSError:
            st = None
        ok = st is not None and st.st_size == spec.size and (
            verified_before.get(path) == [st.st_size, st.st_mtime_ns] or models.verify_model(name))
        if not ok:
            if st is not None:
                broken.append(name)
            try:
                models.download_model(name, force=st is not None, log=report.line)
                fetched.append(name)
                st = os.stat(path)
            except (models.ModelError, OSError) as exc:
                failed.append((name, str(exc)))
                continue
        assert st is not None
        holder["weights"].append([path, st.st_size])
        holder["verified"][path] = [st.st_size, st.st_mtime_ns]
    text = f"профиль {profile}: весов {len(weights)}, скачано {len(fetched)}"
    if broken:
        text += f", заменено битых {len(broken)} ({', '.join(broken)})"
    if failed:
        for name, why in failed:
            report.line(f"     ✗ {name}: {why}")
        critical = {w["name"] for w in weights if w["critical"]}
        names = [n for n, _ in failed]
        if set(names) & critical:
            return "fail", text + f"; не скачались {', '.join(names)} — без них анализ не идёт"
        holder["partial"] = True
        return "warn", text + f"; не скачались {', '.join(names)} (анализ обойдётся без них)"
    return "ok", text + ("" if fetched else " — все на месте")


def _default_steps() -> dict[str, Callable[..., tuple[str, str]]]:
    return {"packages": sync_packages, "browser": sync_browser, "models": sync_models}


def run_sync(root: str = PROJECT_ROOT, *, force: bool = False, auto: bool = False,
             out: Callable[[str], None] = print, steps: Optional[dict[str, Callable[..., tuple[str, str]]]] = None,
             now: Callable[[], float] = time.time) -> int:
    """Синхронизировать устаревшие части. 0 — в порядке (или уже идёт другим процессом), 1 — ошибка,
    2 — нельзя (не venv / выключено для ``--auto``), 3 — сделано с предупреждениями."""
    from .locks import LockBusy, ProcessLock

    on, why = enabled()
    if not in_venv() or (auto and not on):
        out(f"[*] Синхронизация окружения не запущена: {why}")
        return 2
    try:
        lock = ProcessLock(lock_path(), purpose="env-sync").acquire()
    except LockBusy:
        out("[*] Синхронизация окружения уже идёт (или идёт обновление --upgrade) — второй раз не запускаю")
        return 0
    try:
        return _sync_locked(root, force=force, auto=auto, out=out, steps=steps or _default_steps(), now=now)
    finally:
        lock.release()


def _sync_locked(root: str, *, force: bool, auto: bool, out: Callable[[str], None],
                 steps: dict[str, Callable[..., tuple[str, str]]], now: Callable[[], float]) -> int:
    from .upgrade import EXIT_DEGRADED, EXIT_FAILED, EXIT_OK, Report

    report = Report(log_path=log_path(), out=(lambda _t: None) if auto else out)
    state = load_state()
    first = evaluate(root, state=state)
    todo = list(COMPONENTS) if force else list(first["stale"])
    if not todo:
        update_state(status="ok", checked_at=now(), step=None)
        out("[+] Окружение в порядке: библиотеки, браузер и модели совпадают с нужными коду")
        return EXIT_OK
    started = now()
    update_state(status="running", step=None, started_at=started, pid=os.getpid(), stale=todo, message="")
    report.line(f"photo-parser: синхронизация окружения · {time.strftime('%Y-%m-%d %H:%M')} · {sys.prefix} · "
                f"{'по кнопке/команде' if force else 'устарело: ' + ', '.join(TITLES[c] for c in todo)}")
    dists_before = installed_distributions()
    holder: dict[str, Any] = {}
    results: dict[str, Any] = {}
    deferred = ""
    for comp in COMPONENTS:
        if comp == "packages" and comp in todo:
            deferred = ("библиотеки загружает команда, запустившая проверку"
                        if os.environ.get(SKIP_PACKAGES_ENV) == "1" else (packages_busy() or ""))
            if deferred:
                # pip под живым сбором подменил бы пакеты посреди прогона — откладываем до простоя
                report.line(f"\n== {STEP_TITLES[comp]}\n   [–] отложено: {deferred}")
                continue
        if comp != "packages" and not force:
            # библиотеки могли сменить версию Playwright / поставить анализ — сверяем заново
            if comp not in evaluate(root, state=load_state())["stale"]:
                continue
        elif comp not in todo:
            continue
        update_state(step=TITLES[comp])
        fn = steps[comp]
        if comp == "models":
            results[comp] = report.run(STEP_TITLES[comp], lambda fn=fn: fn(root, report, holder))
        else:
            results[comp] = report.run(STEP_TITLES[comp], lambda fn=fn: fn(root, report))
        importlib.invalidate_caches()
    dists_after = installed_distributions()
    changed = changed_packages(dists_before, dists_after)
    added = sorted(n for n in dists_after if n not in dists_before)
    for text in changed:
        report.line(f"     ~ {text}")
    if added:
        report.line(f"     + новые пакеты: {', '.join(added[:30])}{' …' if len(added) > 30 else ''}")
    parts_after = fingerprint(root, dists=dists_after)
    state = load_state()
    synced_parts = dict((state.get("synced") or {}).get("parts") or {})
    fails = [c for c, s in results.items() if s.status == "fail"]
    warns = [c for c, s in results.items() if s.status == "warn"]
    for comp in results:  # не сделанное с ошибкой остаётся устаревшим — повторится
        if comp not in fails:
            synced_parts[comp] = parts_after[comp]
    changes: dict[str, Any] = {"synced": {"parts": synced_parts, "at": now(), "source": "auto" if auto else "manual"},
                               "step": None, "finished_at": now(), "pid": None,
                               "last_result": {c: [s.status, s.detail] for c, s in results.items()}}
    if "models" in results and results["models"].status in ("ok", "warn", "skip"):
        changes["weights"] = holder.get("weights") or []
        changes["verified"] = holder.get("verified") or {}
    if changed:
        changes["changed_packages"] = changed
        changes["changed_at"] = now()
    state = update_state(**changes)
    after = evaluate(root, state=state)
    if fails:
        error = "; ".join(f"{TITLES[c]}: {results[c].detail}" for c in fails)
        update_state(status="error", message=error,
                     failed={"digest": after["digest"], "retry_at": now() + RETRY_AFTER_ERROR, "error": error,
                             "at": now()})
        report.line(f"[!] Окружение: ошибка — {error}. Сам повторю не раньше чем через "
                    f"{RETRY_AFTER_ERROR / 60:.0f} мин (или «Повторить» в «Управлении»)")
        report.summary()
        return EXIT_FAILED
    message = "; ".join(f"{TITLES[c]}: {results[c].detail}" for c in warns)
    if deferred:
        text = f"библиотеки отложены: {deferred}"
        update_state(status="deferred", message=text,
                     failed={"digest": after["digest"], "retry_at": now() + DEFER_PACKAGES_SECONDS, "error": text,
                             "at": now()})
        report.line(f"[*] Окружение: {text} — повторю через {DEFER_PACKAGES_SECONDS / 60:.0f} мин или после "
                    "окончания сбора")
        report.summary()
        return EXIT_OK
    update_state(status="warn" if warns else "ok", message=message, failed=None, last_ok_at=now())
    code = report.summary()
    if changed:
        report.line("Обновлены пакеты, которые могли быть загружены работающими процессами — дашборд и служба "
                    "перезапустятся сами, когда сбор и анализ не идут; меню и автосбор — перезапустите сами.")
    return EXIT_DEGRADED if warns else code


def mark_synced(root: str = PROJECT_ROOT, *, source: str = "upgrade") -> bool:
    """После успешного ``--upgrade`` (оно уже поставило всё нужное): записать отпечаток, чтобы
    следующий запуск не повторял работу. Список весов — по профилю, без повторного sha256."""
    try:
        holder: dict[str, Any] = {"weights": [], "verified": {}}
        from .install_state import resolve_choice

        if resolve_choice()["analysis"] and importlib.util.find_spec("cv2") is not None:
            from .analysis import models
            from .doctor import profile_weights

            for item in profile_weights()[1]:
                spec = models.get_spec(item["name"])
                if spec.library:
                    continue
                path = models.model_path(item["name"])
                st = os.stat(path)
                holder["weights"].append([path, st.st_size])
                holder["verified"][path] = [st.st_size, st.st_mtime_ns]
        update_state(synced={"parts": fingerprint(root), "at": time.time(), "source": source},
                     weights=holder["weights"], verified=holder["verified"], status="ok", failed=None,
                     message="", last_ok_at=time.time(), step=None)
        return True
    except Exception:  # noqa: BLE001 — не записали: первая проверка просто сверит всё сама
        return False


class EnvSyncBusy(RuntimeError):
    """Фоновая синхронизация окружения идёт дольше, чем обновление готово ждать."""


class hold:
    """``with envsync.hold(wait=…):`` — замок синхронизации для ``--upgrade`` (ждёт идущую фоновую).

    Не дождались — ``EnvSyncBusy``: два pip одновременно (фоновый и обновления) ломают окружение,
    поэтому без замка обновление не идёт."""

    def __init__(self, *, wait: float = 1800.0, log: Callable[[str], None] = print, poll: float = 2.0):
        self.wait, self.log, self.poll = wait, log, poll
        self.lock: Any = None

    def __enter__(self) -> "hold":
        from .locks import LockBusy, ProcessLock

        deadline = time.monotonic() + self.wait
        told = False
        while True:
            try:
                self.lock = ProcessLock(lock_path(), purpose="upgrade").acquire()
                return self
            except LockBusy:
                if time.monotonic() >= deadline:
                    raise EnvSyncBusy(f"фоновая синхронизация окружения идёт дольше {self.wait / 60:.0f} мин "
                                      f"(журнал {log_path()})") from None
                if not told:
                    self.log(f"[*] идёт фоновая синхронизация окружения — жду её окончания (журнал {log_path()})")
                    told = True
                time.sleep(self.poll)
            except OSError:
                return self

    def __exit__(self, *exc: object) -> None:
        if self.lock is not None:
            self.lock.release()


# --- для дашборда и команды ---------------------------------------------------------------


def view(root: str = PROJECT_ROOT) -> dict[str, Any]:
    """Строка «Окружение: …» в «Управлении»."""
    state = load_state()
    result = check(root)
    failed = state.get("failed") or {}
    return {
        "state": result["state"], "reason": result.get("reason") or "",
        "stale": [TITLES[c] for c in result.get("stale") or []],
        "step": state.get("step") if result["state"] == "running" else None,
        "started_at": state.get("started_at"), "finished_at": state.get("finished_at"),
        "last_ok_at": state.get("last_ok_at"), "status": state.get("status"), "message": state.get("message") or "",
        "error": failed.get("error") or "", "retry_at": failed.get("retry_at"),
        "changed_packages": state.get("changed_packages") or [], "changed_at": state.get("changed_at"),
        "source": (state.get("synced") or {}).get("source"), "log": log_path(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m scraper env status|check|sync [--force]``."""
    ap = argparse.ArgumentParser(prog="python -m scraper env",
                                 description="Окружение под текущий код: библиотеки профиля, Chromium, веса моделей. "
                                             "Обычно делается само при запуске (D-077).")
    ap.add_argument("action", choices=("status", "check", "sync"),
                    help="status — что записано и что устарело; check — код 0, если всё совпадает, иначе 1; "
                         "sync — синхронизировать устаревшее сейчас (в этом терминале)")
    ap.add_argument("--force", action="store_true", help="sync: пройти все шаги, даже если отпечаток совпадает")
    ap.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)  # запуск из ensure()
    args = ap.parse_args(list(argv) if argv is not None else None)
    from .envfile import load_dotenv

    load_dotenv()
    if args.action == "sync":
        return run_sync(force=args.force, auto=args.auto)
    result = check()
    if args.action == "check":
        print(result["state"] + (": " + ", ".join(TITLES[c] for c in result["stale"]) if result.get("stale") else ""))
        return 0 if result["state"] in ("ok", "disabled") else 1
    data = view()
    print(json.dumps(data, ensure_ascii=False, indent=1, default=str))
    return 0
