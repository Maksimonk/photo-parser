"""Полное обновление одной командой: ``python main.py --upgrade``.

Шаги (каждый — отметка в журнале ``database/upgrade.log`` и в итоговой таблице):

1. **Проверки:** запущено из виртуального окружения проекта (глобально ничего не
   ставится), git на месте, в отслеживаемых файлах нет ваших правок, сбор и анализ
   сейчас не идут (их базы нельзя мигрировать на ходу), хватает места под копию.
2. **Резервная копия:** ``database/backups/code-<время коммита>_<хэш>__saved-<время копии>Z/`` — обе базы через SQLite
   backup API (согласованный снимок даже с WAL) с проверкой ``quick_check``, настройки,
   очередь, запреты; ``manifest.json`` с коммитом и sha256 файлов. Хранятся все копии (удаляет только человек).
3. **Код:** ``git pull --ff-only`` (история не переписывается; расхождение с сервером —
   остановка с объяснением). Показывается, какие коммиты пришли.
4. **Библиотеки:** ``pip install -r`` групп профиля анализа (``install.json``:
   fast — база + analysis; balanced / max — ещё analysis-full; ``--profile``,
   ``--with`` / ``--without`` меняют выбор и запоминаются): ставится недостающее и
   то, чего требуют новые минимальные версии; ``--latest`` — обновить всё до
   последних допустимых. Затем ``pip check`` (конфликт — предупреждение).
5. **Браузер:** ``playwright install chromium`` — версия браузера под версию Playwright, в
   закреплённый каталог (``parser/browsers.py``); на Linux — проверка системных библиотек
   Chromium (``--system-deps`` — поставить их через sudo, только по явной просьбе).
6. Дальше — **новым кодом** в свежем процессе (``--upgrade-finish``):
   **миграции** обеих баз, **модели** анализа профиля — все веса, в том числе кэш
   библиотек (CLIP, FaceNet): сверка sha256, докачка недостающих и битых; не
   скачался вес детектора/эмбеддера — ошибка, остальных — предупреждение;
   **самопроверка** (``parser/doctor.py``).

Свежая установка (нет баз и ``install.json``, обычно из ``./setup.sh``): копия и
проверка правок в git не нужны, создаются каталоги ``data/`` и шаблоны из ``examples/``.

Коды выхода: 0 — всё в порядке; 1 — ошибка; 2 — отказ до изменений (ничего не
тронуто); 3 — сделано, но с предупреждениями (pip check, необязательная модель).

Служба systemd (``parser/service.py``, Linux): работает — останавливается на время обновления
и запускается снова новым кодом; обновление из дашборда самой службы в конце перезапускает её.

Повторный запуск безопасен (каждый шаг идемпотентен). Откат — в конце печатается
готовая инструкция: ``git checkout <старый коммит>`` и восстановление баз из копии.
Модуль на верхнем уровне импортирует только стандартную библиотеку: запускается,
даже если зависимости проекта сломаны или устарели.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
KEEP_BACKUPS = 0  # 0 — хранить все копии (решение владельца); >0 — сколько последних оставить
CONFIG_FILES = ("settings.json", "analysis_settings.json", "queue.txt")
CONFIG_DIRS = ("block",)

EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_DEGRADED = 0, 1, 2, 3


@dataclass
class Step:
    name: str
    status: str = "pending"  # ok | warn | fail | skip
    detail: str = ""
    seconds: float = 0.0


@dataclass
class Report:
    """Печать в терминал и в журнал; итоговая таблица шагов."""

    log_path: Optional[str] = None
    steps: list[Step] = field(default_factory=list)
    out: Callable[[str], None] = print

    def line(self, text: str) -> None:
        self.out(text)
        if self.log_path:
            try:
                os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d %H:%M:%S}Z {text}\n")
            except OSError:
                pass

    def run(self, name: str, fn: Callable[[], tuple[str, str]]) -> Step:
        step = Step(name)
        self.steps.append(step)
        self.line(f"\n== {name}")
        started = time.monotonic()
        try:
            step.status, step.detail = fn()
        except UpgradeRefused as exc:
            step.status, step.detail = "fail", str(exc)
            raise
        except Exception as exc:  # noqa: BLE001 — шаг упал: в таблицу, дальше решает вызывающий
            step.status, step.detail = "fail", f"{type(exc).__name__}: {exc}"
        step.seconds = time.monotonic() - started
        mark = {"ok": "✓", "warn": "!", "fail": "✗", "skip": "–"}.get(step.status, "?")
        self.line(f"   [{mark}] {step.detail}")
        return step

    def summary(self) -> int:
        self.line("\n== Итог")
        for s in self.steps:
            mark = {"ok": "✓", "warn": "!", "fail": "✗", "skip": "–"}.get(s.status, "?")
            self.line(f"   [{mark}] {s.name:<26} {s.seconds:6.1f} с  {s.detail}")
        if any(s.status == "fail" for s in self.steps):
            return EXIT_FAILED
        if any(s.status == "warn" for s in self.steps):
            return EXIT_DEGRADED
        return EXIT_OK


class UpgradeRefused(RuntimeError):
    """Обновлять сейчас нельзя (проверка не прошла) — ничего не менялось."""


# --- вспомогательное ---------------------------------------------------------------


def _run(cmd: Sequence[str], *, cwd: str, report: Report, check: bool = True,
         timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    report.line(f"   $ {' '.join(cmd)}")
    proc = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, timeout=timeout)
    for stream in (proc.stdout, proc.stderr):
        for text in (stream or "").splitlines()[-40:]:
            if text.strip():
                report.line(f"     {text}")
    if check and proc.returncode != 0:
        raise RuntimeError(f"команда завершилась с кодом {proc.returncode}: {' '.join(cmd[:4])}…")
    return proc


def _git(args: Sequence[str], root: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))


def _paths():
    from . import config

    return config


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- шаги стадии 1 (старый код: до git pull) -------------------------------------


def is_fresh_install() -> bool:
    """Свежая установка: ещё нет ни одной базы и нет ``install.json``."""
    cfg = _paths()
    from .install_state import load_install_state

    return (not any(os.path.isfile(p) for p in (cfg.db_path(), cfg.analysis_db_path()))
            and load_install_state() is None)


def has_local_edits(root: str) -> bool:
    try:
        return bool(_git(["status", "--porcelain", "--untracked-files=no"], root))
    except (subprocess.CalledProcessError, OSError):
        return False


def prepare_layout(root: str) -> list[str]:
    """Каталоги data/ и недостающие шаблоны из examples/ (существующее не трогается)."""
    cfg = _paths()
    created = []
    for directory in (cfg.raw_all_dir(), cfg.database_dir(), cfg.blocklist_path()):
        if not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
            created.append(directory)
    examples = os.path.join(root, "examples")
    pairs = [(os.path.join(examples, "queue.txt"), cfg.queue_file_path())]
    block_src = os.path.join(examples, "block")
    if os.path.isdir(block_src):
        for name in sorted(os.listdir(block_src)):
            pairs.append((os.path.join(block_src, name), os.path.join(cfg.blocklist_path(), name)))
    for src, dest in pairs:
        if os.path.isfile(src) and not os.path.exists(dest):
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            shutil.copy2(src, dest)
            created.append(dest)
    return created


def preflight(root: str, *, pull: bool, deps: bool, fresh: bool = False) -> tuple[str, str]:
    """Можно ли обновляться. Иначе ``UpgradeRefused`` — ничего не тронуто.

    ``fresh`` — свежая установка: правки в файлах не мешают (код тогда не обновляется,
    см. шаг 3), места под копию баз не нужно.
    """
    cfg = _paths()
    from .locks import is_locked

    problems = []
    if deps and not in_venv():
        problems.append("запущено не из виртуального окружения: библиотеки поставились бы глобально. "
                        "Активируйте его (source photo_parser/bin/activate) или добавьте --skip-deps")
    busy = []
    for label, path in (("сбор", cfg.collector_lock_path()),
                        ("анализ", cfg.analysis_lock_path()),
                        ("фоновый анализ", cfg.analysis_follow_lock_path())):
        if is_locked(path):
            busy.append(label)
    from .locks import any_collecting

    if any_collecting() and "сбор" not in busy:
        busy.insert(0, "сбор")
    if busy:
        problems.append(f"сейчас идёт: {', '.join(busy)} — дождитесь окончания или остановите (Ctrl+C), "
                        "базы нельзя мигрировать на ходу")
    if pull:
        if shutil.which("git") is None:
            problems.append("нет git (или добавьте --skip-pull)")
        else:
            try:
                _git(["rev-parse", "--is-inside-work-tree"], root)
            except (subprocess.CalledProcessError, OSError):
                problems.append(f"{root} — не git-репозиторий (или --skip-pull)")
            else:
                dirty = _git(["status", "--porcelain", "--untracked-files=no"], root)
                if dirty and not fresh:
                    files = ", ".join(line[3:] for line in dirty.splitlines()[:5])
                    problems.append(f"в файлах проекта есть ваши правки ({files}…): git pull их бы не "
                                    "принял. Сохраните их (git stash / git commit) или добавьте --skip-pull")
                branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
                if branch == "HEAD":
                    problems.append("git не на ветке (detached HEAD): git switch main или --skip-pull")
    db_bytes = sum(os.path.getsize(p) for p in (cfg.db_path(), cfg.analysis_db_path()) if os.path.isfile(p))
    free = shutil.disk_usage(cfg.database_dir() if os.path.isdir(cfg.database_dir()) else root).free
    if free < db_bytes * 1.2 + 200 * 1024 * 1024:
        problems.append(f"мало места: свободно {free >> 20} МБ, под копию баз нужно ≈ {db_bytes * 1.2 / 2**20:.0f} МБ")
    if problems:
        raise UpgradeRefused("; ".join(problems))
    return "ok", ("свежая установка: " if fresh else "") + "окружение, git, блокировки, место — в порядке"


def backup(root: str, *, stamp: Optional[str] = None, keep: int = KEEP_BACKUPS) -> tuple[str, str, str]:
    """Снимок баз и настроек. Вернуть (статус, текст, каталог копии)."""
    cfg = _paths()
    stamp = stamp or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = os.path.join(cfg.database_dir(), "backups", backup_name(root, stamp))
    ensure_not_tracked(os.path.dirname(dest), root)
    os.makedirs(dest, exist_ok=True)
    files: dict[str, str] = {}
    for path in (cfg.db_path(), cfg.analysis_db_path()):
        if not os.path.isfile(path):
            continue
        target = os.path.join(dest, os.path.basename(path))
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)  # согласованный снимок, WAL учитывается
            verdict = dst.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            dst.close()
            src.close()
        if verdict != "ok":
            raise RuntimeError(f"копия {os.path.basename(path)} не прошла quick_check: {verdict}")
        files[os.path.basename(path)] = _file_sha256(target)
    for name in CONFIG_FILES:
        path = os.path.join(cfg.database_dir(), name)
        if os.path.isfile(path):
            shutil.copy2(path, os.path.join(dest, name))
            files[name] = _file_sha256(path)
    for name in CONFIG_DIRS:
        path = os.path.join(cfg.database_dir(), name)
        if os.path.isdir(path):
            shutil.copytree(path, os.path.join(dest, name), dirs_exist_ok=True)
            files[name + "/"] = "dir"
    commit, commit_time = _commit_info(root)
    with open(os.path.join(dest, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"created_utc": stamp, "git_commit": commit, "git_commit_time_utc": commit_time, "python": sys.version.split()[0],
                   "files": files}, fh, ensure_ascii=False, indent=2)
    pruned = prune_backups(os.path.dirname(dest), keep)
    size = sum(os.path.getsize(os.path.join(b, n)) for b, _d, ns in os.walk(dest) for n in ns)
    text = f"{dest} ({size / 2**20:.1f} МБ, файлов {len(files)})" + (f"; старых копий удалено {pruned}" if pruned else "")
    return "ok", text, dest


def _commit_info(root: str) -> tuple[str, str]:
    """Коммит, на котором работала база, и его время (UTC, ГГГГ-ММ-ДД_ЧЧ-ММ-СС)."""
    try:
        commit = _git(["rev-parse", "HEAD"], root)
        stamp = _git(["show", "-s", "--format=%ct", "HEAD"], root)
        when = _dt.datetime.fromtimestamp(int(stamp), _dt.timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        return commit, when
    except (subprocess.CalledProcessError, OSError, ValueError):
        return "", ""


def backup_name(root: str, stamp: str) -> str:
    """code-<время коммита>_<хэш>__saved-<время копии>Z: видно, с какой версией кода
    работала база; время копии — чтобы копии одного коммита не совпали."""
    commit, when = _commit_info(root)
    try:
        saved = _dt.datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%d_%H-%M-%S")
    except ValueError:
        saved = stamp
    code = f"code-{when}_{commit[:7]}" if commit else "code-unknown"
    return f"{code}__saved-{saved}Z"


def _saved_key(name: str) -> str:
    return name.split("__saved-", 1)[1] if "__saved-" in name else name


def ensure_not_tracked(path: str, root: str) -> None:
    """Копии — только локально: папка внутри репозитория обязана быть в .gitignore."""
    real, repo = os.path.realpath(path), os.path.realpath(root)
    if os.path.commonpath([real, repo]) != repo or not os.path.isdir(os.path.join(repo, ".git")) \
            and not os.path.isfile(os.path.join(repo, ".git")):
        return  # вне проекта (или проект не под git) — в GitHub не попадёт
    probe = os.path.join(os.path.relpath(real, repo), "probe.sqlite")
    ignored = subprocess.run(["git", "check-ignore", "-q", probe], cwd=repo).returncode == 0
    if not ignored:
        raise UpgradeRefused(f"папка копий {path} внутри репозитория и не исключена из git — "
                             "копия могла бы уйти в GitHub; добавьте её в .gitignore")


def prune_backups(directory: str, keep: int) -> int:
    """Оставить ``keep`` последних копий обновлений (только свои каталоги)."""
    # свои копии: новые code-…__saved-…, старые upgrade-…; порядок — по времени копии
    names = sorted((n for n in os.listdir(directory) if (n.startswith("upgrade-") or "__saved-" in n)
                    and os.path.isdir(os.path.join(directory, n))), key=_saved_key)
    removed = 0
    for name in names[:-keep] if keep > 0 else []:
        shutil.rmtree(os.path.join(directory, name), ignore_errors=True)
        removed += 1
    return removed


def pull(root: str, report: Report) -> tuple[str, str, str, str]:
    """git pull --ff-only. Вернуть (статус, текст, старый коммит, новый коммит)."""
    old = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    proc = _run(["git", "pull", "--ff-only"], cwd=root, report=report, check=False, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError("git pull --ff-only не прошёл: локальная ветка разошлась с сервером или нет сети. "
                           "История не переписывается — разберитесь вручную (git status, git log)")
    new = _git(["rev-parse", "HEAD"], root)
    if new == old:
        return "ok", f"{branch}: уже последняя версия ({old[:8]})", old, new
    log = _git(["log", "--oneline", f"{old}..{new}"], root).splitlines()
    for text in log[:30]:
        report.line(f"     + {text}")
    return "ok", f"{branch}: {old[:8]} → {new[:8]}, коммитов {len(log)}", old, new


def requirement_files(root: str, *, groups: Optional[Sequence[str]] = None) -> list[str]:
    """Файлы requirements групп; без ``groups`` — по профилю (``install.json``)."""
    from .install_state import requirement_paths, resolve_choice

    chosen = list(groups) if groups else resolve_choice()["groups"]
    return requirement_paths(root, chosen)


TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def torch_index(files: Sequence[str]) -> Optional[str]:
    """Linux: torch с PyPI — сборка CUDA (несколько ГБ библиотек nvidia), серверу без видеокарты
    нужна CPU-сборка с индекса PyTorch. ``PHOTO_PARSER_TORCH_INDEX`` — свой индекс или пусто (выкл)."""
    if not sys.platform.startswith("linux"):
        return None
    if not any(os.path.basename(f) == "requirements-analysis-full.txt" for f in files):
        return None
    value = os.environ.get("PHOTO_PARSER_TORCH_INDEX")
    return TORCH_CPU_INDEX if value is None else (value.strip() or None)


def install_libraries(root: str, report: Report, *, latest: bool = False,
                      groups: Optional[Sequence[str]] = None,
                      choice: Optional[dict] = None) -> tuple[str, str]:
    """pip install групп; после успеха выбор запоминается в install.json (``choice``)."""
    files = requirement_files(root, groups=groups)
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    cmd += ["--upgrade"] if latest else ["--upgrade-strategy", "only-if-needed"]
    index = torch_index(files)
    if index:
        cmd += ["--extra-index-url", index]  # torch/torchvision — CPU-сборки (+cpu выше по версии)
    for path in files:
        cmd += ["-r", path]
    _run(cmd, cwd=root, report=report, timeout=3600)
    check = _run([sys.executable, "-m", "pip", "check"], cwd=root, report=report, check=False)
    groups_text = ", ".join(os.path.basename(f) for f in files)
    if choice is not None:
        from .install_state import save_install_state

        save_install_state(choice)
    if check.returncode != 0:
        return "warn", f"{groups_text}: установлено, но pip check нашёл конфликты (см. журнал)"
    return "ok", f"{groups_text}: " + ("обновлено до последних допустимых" if latest else "всё нужное на месте")


BROWSER_ATTEMPTS = 3


def install_browser(root: str, report: Report, *, attempts: int = BROWSER_ATTEMPTS,
                    pause: float = 10.0, system_deps: bool = False) -> tuple[str, str]:
    """Chromium под текущую версию Playwright; обрыв/таймаут — повтор (докачка с нуля).

    Та же установка, что ``python -m scraper browser install`` и CI (``parser/browsers.py``):
    один каталог браузеров для установки и для запуска.
    """
    from . import browsers

    return browsers.install(with_deps=system_deps, log=report.line, capture=True, attempts=attempts,
                            pause=pause)


# --- стадия 2 (новый код после pull) ----------------------------------------------


def migrate(report: Report) -> tuple[str, str]:
    cfg = _paths()
    from .analysis_db import initialize_analysis_database
    from .db import initialize_database

    applied: list[str] = []
    targets = (("сбор", initialize_database, cfg.db_path()),
               ("анализ", initialize_analysis_database, cfg.analysis_db_path()))
    # «было» — до открытия любой: база сбора при открытии догоняет и схему анализа
    before = {path: _migration_names(path) for _label, _opener, path in targets}
    for label, opener, path in targets:
        db = opener(path)
        try:
            verdict = db.query_one("PRAGMA quick_check")
            ok = verdict is not None and list(dict(verdict).values())[0] == "ok"
        finally:
            db.close()
        if not ok:
            raise RuntimeError(f"база «{label}» после миграций не прошла quick_check — восстановите из копии")
        new = [n for n in _migration_names(path) if n not in before[path]]
        applied += [f"{label}: {n}" for n in new]
    for text in applied:
        report.line(f"     + {text}")
    return "ok", (f"применено миграций: {len(applied)}" if applied else "схемы обеих баз уже последние")


def renumber_files(report: Report) -> tuple[str, str]:
    """Старые сырые файлы — плоско, по номеру фото (D-096); повторно — ничего не делает."""
    from .renumber import run_renumber

    result = run_renumber(apply=True)
    moved = result.images_moved + result.videos_moved
    if result.missing:
        report.line(f"     файлов нет на диске: {len(result.missing)} (sweep разберёт)")
    return "ok", (f"перенесено: фото {result.images_moved}, видео {result.videos_moved}" if moved
                  else "все файлы уже по номерам")


def site_categories_step(report: Report) -> tuple[str, str]:
    """Категории сайтов (D-099): прежние списки вкладки → база (один раз), правила по адресу — сайтам без
    категории. Модель здесь не запускается (долго) — задача «Разметить категории сайтов»."""
    from . import config
    from . import site_categories as sc
    from .db.connection import Database

    path = config.db_path()
    if not os.path.isfile(path):
        return "skip", "базы сбора ещё нет"
    db = Database(path)
    try:
        if not sc._has_tables(db):
            return "warn", "таблиц категорий нет — миграции не прошли"
        moved = sc.import_legacy(db)
        ruled = sc.apply_rules(db)
    finally:
        db.close()
    return "ok", f"из прежних списков: {moved}, по правилам адреса: {ruled}"


def _migration_names(path: str) -> list[str]:
    if not os.path.isfile(path):
        return []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return [r[0] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY version")]
        finally:
            conn.close()
    except sqlite3.Error:
        return []


def update_models(report: Report) -> tuple[str, str]:
    """Все веса профиля анализа: сверка sha256, докачка недостающих и битых.

    Веса из кэша библиотек (CLIP, FaceNet) — тоже: без torch это ошибка выбора групп,
    а не «пропущено». Не скачался вес детектора или эмбеддера — ``fail`` (анализ не
    пойдёт), остальных — ``warn`` (анализ обойдётся без этой модели).
    """
    from .install_state import resolve_choice

    choice = resolve_choice()
    if not choice["analysis"]:
        return "skip", "анализ не выбран (--without analysis) — модели не нужны"
    if importlib.util.find_spec("cv2") is None:
        return "fail", "библиотеки анализа не установлены (нет OpenCV): python main.py --upgrade"
    from .analysis import models
    from .doctor import profile_weights

    profile, weights = profile_weights()
    fetched, broken, failed = [], [], []
    for item in weights:
        name = item["name"]
        spec = models.get_spec(name)
        if spec.library:
            if models.is_available(name):
                continue
        elif models.is_available(name) and models.verify_model(name):
            continue
        elif os.path.isfile(models.model_path(name)):
            broken.append(name)
        try:
            models.download_model(name, force=name in broken, log=report.line)
            fetched.append(name)
        except models.ModelError as exc:
            failed.append((name, str(exc)))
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
        return "warn", text + f"; не скачались {', '.join(names)} (анализ обойдётся без этих моделей)"
    return "ok", text + ("" if fetched else " — все на месте, sha256 сходится")


def update_datasets(report: Report) -> tuple[str, str]:
    """Открытые размеченные наборы (``analysis/datasets.py``): докачать недостающие, sha256 сверяется.

    Нужны для выбора моделей вместо ручной разметки (``pose select``, ``calibrate`` по наборам);
    анализ без них работает — поэтому сбой загрузки — ``warn``, а не ``fail``.
    """
    from .install_state import resolve_choice

    if not resolve_choice()["analysis"]:
        return "skip", "анализ не выбран (--without analysis) — наборы не нужны"
    if importlib.util.find_spec("cv2") is None:
        return "fail", "библиотеки анализа не установлены (нет OpenCV): python main.py --upgrade"
    from .analysis import datasets

    fetched, failed = [], []
    for name in datasets.REGISTRY:
        if datasets.is_ready(name):
            continue
        try:
            datasets.download_dataset(name, log=report.line)
            fetched.append(name)
        except (datasets.DatasetError, OSError) as exc:
            failed.append((name, str(exc)))
    text = f"наборов {len(datasets.REGISTRY)}, скачано {len(fetched)}"
    if failed:
        for name, why in failed:
            report.line(f"     ✗ {name}: {why}")
        return "warn", text + f"; не скачались {', '.join(n for n, _ in failed)} (анализ работает и без них)"
    return "ok", text + ("" if fetched else " — все на месте")


def run_doctor(report: Report) -> tuple[str, str]:
    """Последний шаг — самопроверка (как ``python -m scraper doctor``)."""
    from .doctor import EXIT_DEGRADED as DOC_DEGRADED, EXIT_FAILED as DOC_FAILED
    from .doctor import exit_code, format_check, run_checks

    checks = run_checks(on_check=lambda c: report.line(format_check(c)))
    code = exit_code(checks)
    bad = [c.name for c in checks if c.status == "fail"]
    warn = [c.name for c in checks if c.status == "warn"]
    if code == DOC_FAILED:
        return "fail", f"ошибки: {', '.join(bad)}"
    if code == DOC_DEGRADED:
        return "warn", f"предупреждения: {', '.join(warn)}"
    return "ok", f"проверок {len(checks)}: всё в порядке"


def self_check(report: Report) -> tuple[str, str]:
    failed = []
    for module in ("parser.browser", "parser.cli", "parser.dashboard.server"):
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{module}: {type(exc).__name__}: {exc}")
    if importlib.util.find_spec("cv2") is not None:
        try:
            importlib.import_module("parser.analysis.pipeline")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"parser.analysis.pipeline: {type(exc).__name__}: {exc}")
    for text in failed:
        report.line(f"     ✗ {text}")
    if failed:
        return "fail", f"не импортируется: {len(failed)}"
    return "ok", "модули сбора, сайта и анализа импортируются"


# --- точки входа --------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python main.py --upgrade",
                                 description="Полное обновление: копия баз → git pull → библиотеки → "
                                             "браузер → миграции → модели → проверка.")
    ap.add_argument("--upgrade", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--upgrade-finish", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--upgrade-log", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--upgrade-backup", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--upgrade-from", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--upgrade-step", action="append", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--skip-pull", action="store_true", help="не обновлять код (git pull)")
    ap.add_argument("--skip-deps", action="store_true", help="не ставить библиотеки")
    ap.add_argument("--skip-browser", action="store_true", help="не ставить Chromium для Playwright")
    ap.add_argument("--system-deps", action="store_true",
                    help="Linux: и системные библиотеки Chromium (sudo python -m playwright install-deps "
                         "chromium) — только по этой явной просьбе")
    ap.add_argument("--skip-models", action="store_true", help="не проверять и не качать модели анализа")
    ap.add_argument("--skip-datasets", action="store_true",
                    help="не качать открытые наборы для выбора моделей (BIWI, CelebA и др., ≈7 ГБ)")
    ap.add_argument("--skip-doctor", action="store_true",
                    help="вместо полной самопроверки — только импорт модулей (быстрее)")
    ap.add_argument("--latest", action="store_true",
                    help="обновить библиотеки до последних допустимых версий (по умолчанию — только нужное)")
    ap.add_argument("--profile", choices=("fast", "balanced", "max"), default=None,
                    help="профиль анализа: fast — лёгкие модели без torch; balanced / max — и "
                         "тяжёлые (CLIP, FaceNet). По умолчанию — запомненный в install.json")
    ap.add_argument("--with", dest="groups", action="append", default=None,
                    choices=("base", "analysis", "analysis-full", "dev"),
                    help="добавить группу библиотек к профилю (запоминается)")
    ap.add_argument("--without", dest="without", action="append", default=None,
                    choices=("analysis", "analysis-full", "dev"),
                    help="не ставить группу (--without analysis — только сбор; запоминается)")
    return ap


def main(argv: Sequence[str], *, out: Callable[[str], None] = print, root: str = PROJECT_ROOT) -> int:
    args = build_parser().parse_args([a for a in argv if a != "--"])
    cfg = _paths()
    report = Report(log_path=args.upgrade_log or os.path.join(cfg.database_dir(), "upgrade.log"), out=out)
    if args.upgrade_finish:
        return finish(args, report)
    from . import service

    # служба systemd держит фоновый анализ (его база не мигрирует на ходу) — на время обновления стоп
    stopped = service.pause_for_upgrade(report.line)
    from .envsync import hold as hold_env_sync

    try:
        # фоновая синхронизация окружения (D-077) и обновление не ставят библиотеки одновременно
        with hold_env_sync(log=report.line):
            code = _stage_one(args, report, root)
    finally:
        if stopped:
            service.resume_after_upgrade(report.line)
    if not stopped and service.inside_service() and code in (EXIT_OK, EXIT_DEGRADED):
        service.restart_later(report.line)  # обновляли из дашборда службы — она должна взять новый код
    return code


def _stage_one(args: argparse.Namespace, report: Report, root: str) -> int:
    report.line(f"photo-parser: обновление · {_dt.datetime.now():%Y-%m-%d %H:%M} · python {sys.version.split()[0]}"
                f" · {sys.prefix}")
    fresh = is_fresh_install()
    from .install_state import resolve_choice, set_analysis_profile

    choice = resolve_choice(profile=args.profile, with_groups=args.groups, without_groups=args.without)
    report.line(f"Профиль анализа: {choice['profile']}; группы библиотек: {', '.join(choice['groups'])}"
                + (" · свежая установка" if fresh else ""))
    try:
        report.run("1. Проверки", lambda: preflight(root, pull=not args.skip_pull, deps=not args.skip_deps,
                                                      fresh=fresh))
    except UpgradeRefused as exc:
        report.line(f"\n[!] Обновление не начато — ничего не изменено. {exc}")
        report.summary()
        return EXIT_REFUSED
    holder: dict[str, str] = {}

    def do_backup() -> tuple[str, str]:
        status, text, dest = backup(root)
        holder["backup"] = dest
        return status, text

    if fresh:
        def do_layout() -> tuple[str, str]:
            made = prepare_layout(root)
            shown = [os.path.relpath(p, root) if p.startswith(root) else p for p in made]
            return "skip", ("свежая установка — копировать нечего; создано: "
                            + (", ".join(shown) if shown else "ничего (всё уже есть)"))

        report.run("2. Резервная копия", do_layout)
    elif report.run("2. Резервная копия", do_backup).status == "fail":
        report.line("\n[!] Без копии дальше не идём.")
        return report.summary()
    if args.profile:
        set_analysis_profile(args.profile)  # анализ и докачка моделей — по тому же профилю
    old_commit = ""
    if args.skip_pull:
        report.steps.append(Step("3. Код (git pull)", "skip", "--skip-pull"))
    elif fresh and has_local_edits(root):
        report.steps.append(Step("3. Код (git pull)", "warn",
                                 "в файлах проекта есть правки — код не обновлял (git stash / commit)"))
    else:
        def do_pull() -> tuple[str, str]:
            status, text, old, _new = pull(root, report)
            holder["old"] = old
            return status, text

        if report.run("3. Код (git pull)", do_pull).status == "fail":
            report.line("\n[!] Код не обновился — библиотеки и миграции не трогаю.")
            return report.summary()
        old_commit = holder.get("old", "")
    if args.skip_deps:
        report.steps.append(Step("4. Библиотеки", "skip", "--skip-deps"))
        if fresh or args.profile or args.groups or args.without:
            from .install_state import save_install_state

            save_install_state(choice)  # выбор запоминается и без установки библиотек
    elif report.run("4. Библиотеки", lambda: install_libraries(
            root, report, latest=args.latest, groups=choice["groups"], choice=choice)).status == "fail":
        report.line("\n[!] Библиотеки не поставились — миграции не запускаю (новый код мог бы не запуститься).")
        return report.summary()
    if args.skip_browser:
        report.steps.append(Step("5. Браузер", "skip", "--skip-browser"))
    else:
        report.run("5. Браузер", lambda: install_browser(root, report,
                                                         system_deps=getattr(args, "system_deps", False)))
    # дальше — новым кодом: этот процесс держит в памяти старый
    cmd = [sys.executable, os.path.join(root, "main.py"), "--upgrade-finish", "--upgrade-log", report.log_path or "",
           "--upgrade-backup", holder.get("backup", ""), "--upgrade-from", old_commit]
    if args.skip_models:
        cmd.append("--skip-models")
    if getattr(args, "skip_datasets", False):
        cmd.append("--skip-datasets")
    if args.skip_doctor:
        cmd.append("--skip-doctor")
    for step in report.steps:
        cmd += ["--upgrade-step", f"{step.status}|{step.seconds:.1f}|{step.name}|{step.detail}"]
    report.line("\n== Дальше — новым кодом (отдельный процесс)")
    sys.stdout.flush()  # иначе вывод первой стадии окажется после второй
    sys.stderr.flush()
    return subprocess.call(cmd, cwd=root)


_ENV_STEPS = ("4. Библиотеки", "5. Браузер", "7. Модели анализа")


def _record_env_sync(report: Report) -> None:
    """Библиотеки, браузер и модели прошли без ошибок и пропусков — окружение совпадает с кодом:
    записать отпечаток, чтобы следующий запуск не повторял ту же работу в фоне (D-077)."""
    done = {s.name: s.status for s in report.steps}
    if all(done.get(name) in ("ok", "warn") for name in _ENV_STEPS):
        from .envsync import mark_synced

        mark_synced(PROJECT_ROOT)


def finish(args: argparse.Namespace, report: Report) -> int:
    for raw in getattr(args, "upgrade_step", None) or []:
        status, seconds, name, detail = raw.split("|", 3)
        report.steps.append(Step(name, status, detail, float(seconds)))
    report.run("6. Миграции баз", lambda: migrate(report))
    report.run("6б. Сырые файлы по номерам", lambda: renumber_files(report))
    report.run("6в. Категории сайтов", lambda: site_categories_step(report))
    if args.skip_models:
        report.steps.append(Step("7. Модели анализа", "skip", "--skip-models"))
    else:
        report.run("7. Модели анализа", lambda: update_models(report))
    if args.skip_models or getattr(args, "skip_datasets", False):
        report.steps.append(Step("7б. Наборы для выбора моделей", "skip", "--skip-datasets"))
    else:
        report.run("7б. Наборы для выбора моделей", lambda: update_datasets(report))
    if getattr(args, "skip_doctor", False):
        report.run("8. Проверка", lambda: self_check(report))
    else:
        report.run("8. Самопроверка", lambda: run_doctor(report))
    code = report.summary()
    _record_env_sync(report)
    if args.upgrade_backup:
        report.line(f"\nКопия до обновления: {args.upgrade_backup}")
    if code != EXIT_OK:
        report.line("Откат, если нужно (сначала остановите сбор и анализ):")
        if args.upgrade_from:
            report.line(f"   git checkout {args.upgrade_from[:12]}   # вернуть код")
        if args.upgrade_backup:
            cfg = _paths()
            db_dir = cfg.database_dir()
            report.line(f"   rm -f '{db_dir}'/*.sqlite-wal '{db_dir}'/*.sqlite-shm   # журналы WAL новой схемы")
            report.line(f"   cp '{args.upgrade_backup}'/*.sqlite '{db_dir}/'   # вернуть базы")
    else:
        report.line("Готово. Журнал: " + (report.log_path or ""))
    return code
