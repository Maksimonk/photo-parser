"""Полное обновление одной командой: ``python main.py --upgrade``.

Шаги (каждый — отметка в журнале ``database/upgrade.log`` и в итоговой таблице):

0. **Остановка работы** (D-133, настройка ``upgrade_pauses_work``, по умолчанию включена): сбор,
   автосбор, бесконечный парсинг, анализ и задачи дашборда мягко останавливаются (записано, что шло), а
   после обновления запускаются снова (``parser/collect_resume.py``). Выключена — как раньше: шаг 1 отказывает.
1. **Проверки:** запущено из виртуального окружения проекта (глобально ничего не
   ставится), git на месте, в отслеживаемых файлах нет ваших правок, сбор и анализ
   сейчас не идут (их базы нельзя мигрировать на ходу), хватает места под копию.
2. **Резервная копия:** ``database/backups/code-<время коммита>_<хэш>__saved-<время копии>Z/`` — обе базы через SQLite
   backup API (согласованный снимок даже с WAL) с проверкой ``quick_check``, настройки,
   очередь, запреты; ``manifest.json`` с коммитом и sha256 файлов. Пишется в ``….partial`` и переименовывается
   в конце. Хранятся 3 последние копии обновлений (решение владельца 04.12.2026); миграции новым кодом
   переиспользуют эту копию (``PHOTO_PARSER_UPGRADE_BACKUP``), а не делают вторую.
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
готовая инструкция: ``git checkout <старый коммит>`` и ``db restore`` пары баз из копии.

Устойчивость (п. 8 разбора 04.12.2026): SIGHUP (обрыв SSH) игнорируется, SIGTERM доводит до ``finally`` —
служба, остановленная на время обновления, запускается снова. Ход записывается в ``run/upgrade.json``
(шаг, копия, коммиты; ``doctor`` и ``health`` показывают прерванное или упавшее обновление). Второе
обновление одновременно — отказ (``run/upgrade.lock``). Запуск не из папки проекта — переход в неё
(путь ``data/`` по умолчанию считается от текущей папки).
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
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# копии перед миграциями — 3 последних (решение владельца 04.12.2026); 0 — хранить все
KEEP_BACKUPS = 3
STATE_FILENAME = "upgrade.json"
LOCK_FILENAME = "upgrade.lock"
UPGRADE_BACKUP_ENV = "PHOTO_PARSER_UPGRADE_BACKUP"  # = db.migrations.UPGRADE_BACKUP_ENV
PIP_FULL_BYTES = 3 * 1024 ** 3  # torch и компания при первой установке analysis-full
MARGIN_BYTES = 200 * 1024 * 1024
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
    on_step: Optional[Callable[[Step], None]] = None

    def line(self, text: str) -> None:
        try:
            self.out(text)
        except (OSError, ValueError):
            pass  # терминал пропал (обрыв SSH → EIO): обновление продолжается, журнал пишется
        if self.log_path:
            try:
                os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d %H:%M:%S}Z {text}\n")
            except OSError:
                pass

    def run(self, name: str, fn: Callable[[], tuple[str, str]]) -> Step:
        step = Step(name, "running")
        self.steps.append(step)
        self.line(f"\n== {name}")
        self._notify(step)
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
        self._notify(step)
        return step

    def _notify(self, step: Step) -> None:
        if self.on_step is not None:
            try:
                self.on_step(step)
            except Exception:  # noqa: BLE001 — запись хода не мешает обновлению
                pass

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
         timeout: Optional[float] = None, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    report.line(f"   $ {' '.join(cmd)}")
    proc = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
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


# --- ход обновления: run/upgrade.json ----------------------------------------------


def state_path() -> str:
    return os.path.join(_paths().run_dir(), STATE_FILENAME)


def _pid_alive(pid: object) -> bool:
    try:
        os.kill(int(pid), 0)  # type: ignore[arg-type]
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    except (TypeError, ValueError):
        return False
    return True


def read_state() -> Optional[dict]:
    """Ход последнего обновления или None. ``interrupted`` — процесс умер посреди работы (kill, обрыв
    питания); ``status`` ``failed`` — завершилось с ошибкой (копия и откат — в ``backup`` / ``log``)."""
    try:
        with open(state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    alive = data.get("status") == "running" and _pid_alive(data.get("pid"))
    data["alive"] = alive
    data["interrupted"] = data.get("status") in ("running", "interrupted") and not alive
    return data


def write_state(**changes: object) -> None:
    path = state_path()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data.update(changes)
    data["pid"] = os.getpid()
    data["updated_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def clear_state() -> None:
    try:
        os.remove(state_path())
    except OSError:
        pass


def describe_state(data: Optional[dict]) -> Optional[str]:
    """Строка для doctor/health: что не так с последним обновлением (None — всё в порядке или идёт)."""
    if not data or data.get("alive"):
        return None
    step = data.get("step") or "?"
    tail = []
    if data.get("backup"):
        tail.append(f"копия {data['backup']}")
    if data.get("from_commit"):
        tail.append(f"коммит до обновления {str(data['from_commit'])[:12]}")
    if data.get("log"):
        tail.append(f"журнал {data['log']}")
    extra = ("; " + "; ".join(tail)) if tail else ""
    if data.get("interrupted"):
        return f"обновление прервано на шаге «{step}» ({data.get('updated_at', '?')}){extra}"
    if data.get("status") == "failed":
        return f"обновление закончилось ошибкой на шаге «{step}» ({data.get('updated_at', '?')}){extra}"
    return None


def _step_writer(step: Step) -> None:
    write_state(step=step.name, step_status=step.status)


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
    busy += _other_busy()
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
    space = space_plan(root, fresh=fresh, deps=deps)
    if space["free"] < space["need"]:
        problems.append(f"мало места: свободно {space['free'] >> 20} МБ, нужно ≈ {space['need'] >> 20} МБ "
                        f"({space['why']})")
    if problems:
        raise UpgradeRefused("; ".join(problems))
    return "ok", ("свежая установка: " if fresh else "") + "окружение, git, блокировки, место — в порядке"


def _other_busy() -> list[str]:
    """Бесконечный парсинг и задачи дашборда (кроме задачи, из которой идёт само обновление)."""
    from .locks import is_locked

    cfg = _paths()
    out = []
    try:
        from .monitor import lock_path as monitor_lock

        if is_locked(monitor_lock()):
            out.append("бесконечный парсинг")
    except Exception:  # noqa: BLE001 — модуль не грузится: проверка по замку не важнее обновления
        pass
    folder = os.path.join(cfg.database_dir(), "tasks")
    try:
        names = sorted(n for n in os.listdir(folder) if n.endswith(".lock"))
    except OSError:
        names = []
    mine = {os.getppid()}  # task_runner задачи «Обновить» — родитель этого процесса
    for name in names:
        path = os.path.join(folder, name)
        if not is_locked(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                holder = json.loads(fh.read() or "{}")
        except (OSError, ValueError):
            holder = {}
        if isinstance(holder, dict) and holder.get("pid") in mine:
            continue  # обновление запущено этой задачей («Обновить» в дашборде)
        title = ""
        try:
            with open(os.path.join(folder, name[:-5] + ".json"), encoding="utf-8") as fh:
                title = str((json.load(fh) or {}).get("title") or "")
        except (OSError, ValueError, AttributeError):
            pass
        out.append(f"задача «{title}»" if title else "задача дашборда")
    return out


def _missing_datasets_bytes() -> int:
    """Сколько займут недостающие наборы (архив + распаковка); 0 — анализа нет или всё на месте."""
    try:
        if importlib.util.find_spec("cv2") is None:
            return 0
        from .analysis import datasets

        return sum(spec.size * 2 for name, spec in datasets.REGISTRY.items() if not datasets.is_ready(name))
    except Exception:  # noqa: BLE001 — оценка, не проверка
        return 0


def space_plan(root: str, *, fresh: bool = False, deps: bool = True, datasets: bool = False) -> dict:
    """Сколько места нужно обновлению: копия баз один раз (миграции её переиспользуют) с запасом, при
    первой установке analysis-full — пакеты torch; ``datasets`` — ещё недостающие наборы (≈7,6 ГБ)."""
    cfg = _paths()
    db_bytes = 0 if fresh else sum(os.path.getsize(p) for p in (cfg.db_path(), cfg.analysis_db_path())
                                   if os.path.isfile(p))
    need = int(db_bytes * 1.15) + MARGIN_BYTES
    why = [f"копия баз {db_bytes * 1.15 / 2**20:.0f} МБ"]
    if deps:
        try:
            from .install_state import resolve_choice

            if "analysis-full" in resolve_choice()["groups"] and importlib.util.find_spec("torch") is None:
                need += PIP_FULL_BYTES
                why.append(f"библиотеки анализа {PIP_FULL_BYTES >> 30} ГБ")
        except Exception:  # noqa: BLE001
            pass
    sets = _missing_datasets_bytes() if datasets else 0
    folder = cfg.database_dir() if os.path.isdir(cfg.database_dir()) else (
        cfg.data_root() if os.path.isdir(cfg.data_root()) else root)
    return {"need": need, "datasets": sets, "free": shutil.disk_usage(folder).free, "why": ", ".join(why)}


def backup(root: str, *, stamp: Optional[str] = None, keep: int = KEEP_BACKUPS) -> tuple[str, str, str]:
    """Снимок баз и настроек. Вернуть (статус, текст, каталог копии)."""
    cfg = _paths()
    stamp = stamp or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final = os.path.join(cfg.database_dir(), "backups", backup_name(root, stamp))
    ensure_not_tracked(os.path.dirname(final), root)
    # недописанная копия (нет места, kill) не выглядит настоящей: пишется в ….partial, переименовывается в конце
    dest = final + ".partial"
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    try:
        files = _fill_backup(root, dest, stamp)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    os.replace(dest, final)
    dest = final
    pruned = prune_backups(os.path.dirname(dest), keep)
    size = sum(os.path.getsize(os.path.join(b, n)) for b, _d, ns in os.walk(dest) for n in ns)
    text = f"{dest} ({size / 2**20:.1f} МБ, файлов {len(files)})" + (f"; старых копий удалено {pruned}" if pruned else "")
    return "ok", text, dest


def _fill_backup(root: str, dest: str, stamp: str) -> dict[str, str]:
    cfg = _paths()
    files: dict[str, str] = {}
    for path in (cfg.db_path(), cfg.analysis_db_path()):
        if not os.path.isfile(path):
            continue
        target = os.path.join(dest, os.path.basename(path))
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
        dst = sqlite3.connect(target)
        try:
            src.backup(dst)  # согласованный снимок, WAL учитывается
            dst.execute("PRAGMA journal_mode=DELETE")  # копия — один файл, без -wal/-shm рядом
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
    return files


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
                    and not n.endswith(".partial") and os.path.isdir(os.path.join(directory, n))),
                   key=_saved_key)
    removed = 0
    for name in names[:-keep] if keep > 0 else []:
        shutil.rmtree(os.path.join(directory, name), ignore_errors=True)
        removed += 1
    return removed


def pull(root: str, report: Report) -> tuple[str, str, str, str]:
    """git pull --ff-only. Вернуть (статус, текст, старый коммит, новый коммит)."""
    old = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    # служба и SSH без терминала: git не должен ждать пароль или «yes» по ключу хоста (зависание до 300 с)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0",
               GIT_SSH_COMMAND=os.environ.get("GIT_SSH_COMMAND") or "ssh -o BatchMode=yes")
    proc = _run(["git", "pull", "--ff-only"], cwd=root, report=report, check=False, timeout=300, env=env)
    if proc.returncode != 0:
        if _run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], cwd=root, report=report,
                check=False, timeout=30).returncode != 0:
            raise RuntimeError(f"git pull --ff-only не прошёл: у ветки «{branch}» нет ветки на сервере (upstream) "
                               f"или это не ветка (detached HEAD). Вернитесь на свою ветку: git switch main "
                               f"(или git branch --set-upstream-to=origin/{branch})")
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


def _to_project_root(root: str, log: Callable[[str], None]) -> None:
    """Путь ``data/`` по умолчанию считается от текущей папки: запуск из другой папки видел бы «свежую
    установку» (без копии баз) и создавал бы чужой ``data/``. Своя папка данных (переменная) — как есть."""
    if os.environ.get("PHOTO_PARSER_DATA_DIR"):
        return
    try:
        if os.path.realpath(os.getcwd()) == os.path.realpath(root):
            return
    except OSError:
        pass
    if os.path.isdir(root):
        os.chdir(root)
        log(f"[*] запуск не из папки проекта — перехожу в {root} (данные: {os.path.abspath('data')})")


class _Signals:
    """SIGHUP (обрыв SSH) — игнорировать; SIGTERM — выйти через ``finally`` (служба поднимется снова).
    Пока работает вторая стадия, SIGTERM только запоминается: она получила свой и остановится сама на
    безопасном месте, а служба не должна стартовать посреди её миграций."""

    def __init__(self) -> None:
        self.saved: dict[int, object] = {}
        self.child = False
        self.terminated = False

    def __enter__(self) -> "_Signals":
        if threading.current_thread() is not threading.main_thread():
            return self
        for sig, handler in ((getattr(signal, "SIGHUP", None), signal.SIG_IGN), (signal.SIGTERM, self._term)):
            if sig is None:
                continue
            try:
                self.saved[sig] = signal.signal(sig, handler)
            except (OSError, ValueError):
                pass
        return self

    def _term(self, signum, _frame) -> None:  # noqa: ANN001
        self.terminated = True
        if not self.child:
            raise SystemExit(128 + signum)

    def __exit__(self, *exc: object) -> None:
        for sig, handler in self.saved.items():
            try:
                signal.signal(sig, handler)  # type: ignore[arg-type]
            except (OSError, ValueError, TypeError):
                pass


_SIGNALS: Optional[_Signals] = None


def _resume_hook(name: str, log: Callable[[str], None]) -> None:
    """Сборы и бесконечный парсинг, остановленные на время обновления (``parser/collect_resume.py``):
    записать перед остановкой и поднять после. Модуля нет (старая версия) — пропустить."""
    try:
        from . import collect_resume  # type: ignore[attr-defined]
    except ImportError:
        return
    try:
        result = getattr(collect_resume, name)(os.path.abspath(_paths().data_root()))
    except Exception as exc:  # noqa: BLE001 — перезапуск сборов не должен ронять обновление
        log(f"[!] {name}: {type(exc).__name__}: {exc}")
        return
    if name == "save_running" and result:
        log(f"[*] записано, что перезапустить после обновления: {result}")
    elif name == "resume_saved" and result:
        log(f"[+] снова запущено после обновления: {', '.join(map(str, result))}")


def main(argv: Sequence[str], *, out: Callable[[str], None] = print, root: str = PROJECT_ROOT) -> int:
    args = build_parser().parse_args([a for a in argv if a != "--"])
    _to_project_root(root, out)
    try:
        from .envfile import load_dotenv

        load_dotenv()  # пути из .env (PHOTO_PARSER_DATA_DIR …) — те же, что у службы и сбора
    except Exception:  # noqa: BLE001
        pass
    cfg = _paths()
    report = Report(log_path=args.upgrade_log or os.path.join(cfg.database_dir(), "upgrade.log"), out=out)
    global _SIGNALS
    with _Signals() as signals:
        _SIGNALS = signals
        try:
            if args.upgrade_finish:
                return _finish_guarded(args, report)
            return _main_stage_one(args, report, root, signals)
        finally:
            _SIGNALS = None


def _main_stage_one(args: argparse.Namespace, report: Report, root: str, signals: "_Signals") -> int:
    from .locks import LockBusy, ProcessLock

    try:
        lock = ProcessLock(os.path.join(_paths().run_dir(), LOCK_FILENAME), purpose="upgrade").acquire()
    except LockBusy as exc:
        report.line(f"[!] Обновление уже идёт (pid {exc.holder.get('pid', '?')}) — второе не запускаю. "
                    "Ничего не изменено.")
        return EXIT_REFUSED
    except OSError:
        lock = None
    try:
        return _stage_one_with_service(args, report, root, signals)
    finally:
        if lock is not None:
            lock.release()


def _stage_one_with_service(args: argparse.Namespace, report: Report, root: str, signals: "_Signals") -> int:
    from . import service

    previous = read_state()
    report.on_step = _step_writer
    if _pause_work(report) is False:
        # не остановилось (или Ctrl+C) — обновление не начато; что успело остановиться — запустить снова
        _resume_hook("resume_saved", report.line)
        report.line("[!] Обновление не начато — ничего не изменено. Повторите позже.")
        return EXIT_REFUSED
    # служба systemd держит фоновый анализ (его база не мигрирует на ходу) — на время обновления стоп
    stopped = service.pause_for_upgrade(report.line)
    if not stopped and previous and previous.get("interrupted") and previous.get("service_stopped") \
            and not service.inside_service() and service.installed():
        # прошлое обновление прервали, пока служба стояла: в конце этого — запустить её
        report.line("[*] прошлое обновление было прервано при остановленной службе — запущу её в конце")
        stopped = True
    write_state(status="running", step="начало", started_at=time.time(), log=report.log_path,
                service_stopped=stopped, backup=None, from_commit=None, exit_code=None)
    from .envsync import EnvSyncBusy, hold as hold_env_sync

    code: Optional[int] = None
    try:
        try:
            # фоновая синхронизация окружения (D-077) и обновление не ставят библиотеки одновременно
            with hold_env_sync(log=report.line):
                code = _stage_one(args, report, root)
        except EnvSyncBusy as exc:
            report.line(f"[!] {exc} — обновление не начато, ничего не изменено. Повторите позже.")
            code = EXIT_REFUSED
        if signals.terminated and code in (EXIT_OK, EXIT_DEGRADED):
            code = EXIT_FAILED  # вторая стадия остановлена по SIGTERM
    finally:
        if code is None:
            write_state(status="interrupted", finished_at=time.time())
            report.line("[!] обновление прервано (сигнал) — служба запускается снова; повторите: ./setup.sh")
        elif code in (EXIT_OK, EXIT_DEGRADED, EXIT_REFUSED):
            clear_state()
        else:
            write_state(status="failed", exit_code=code, finished_at=time.time())
        if stopped:
            service.resume_after_upgrade(report.line)
    if not stopped and service.inside_service() and code in (EXIT_OK, EXIT_DEGRADED):
        # обновляли из дашборда службы — она должна взять новый код; записанное поднимет она сама при старте
        service.restart_later(report.line)
    else:
        _resume_hook("resume_saved", report.line)
    return code


def _pause_work(report: Report) -> Optional[bool]:
    """D-133: настройка ``upgrade_pauses_work`` (по умолчанию да) — мягко остановить сбор, анализ, задачи и
    записать, что поднять после обновления; выключена — только записать (как раньше: идёт что-то — отказ
    в проверках). False — не остановилось; None — модуля нет (старая версия) или сбой — как раньше."""
    try:
        from . import collect_resume  # type: ignore[attr-defined]

        if not hasattr(collect_resume, "pause_for_upgrade"):
            raise ImportError("старая версия collect_resume")
        if not collect_resume.pauses_work():
            _resume_hook("save_running", report.line)
            return None
    except ImportError:
        _resume_hook("save_running", report.line)
        return None
    except Exception as exc:  # noqa: BLE001 — остановка не должна ронять обновление: тогда проверки откажут
        report.line(f"[!] не остановить работу на время обновления: {type(exc).__name__}: {exc}")
        _resume_hook("save_running", report.line)
        return None
    try:
        return collect_resume.pause_for_upgrade(os.path.abspath(_paths().data_root()), log=report.line)
    except KeyboardInterrupt:
        report.line("[!] прервано (Ctrl+C)")
        return False
    except Exception as exc:  # noqa: BLE001
        report.line(f"[!] не остановить работу на время обновления: {type(exc).__name__}: {exc}")
        return None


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
        write_state(backup=dest)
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
            status, text, old, new = pull(root, report)
            holder["old"] = old
            write_state(from_commit=old, to_commit=new)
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
        code = report.summary()
        print_rollback(report, old_commit, holder.get("backup", ""), root)
        return code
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
    skip_datasets = getattr(args, "skip_datasets", False)
    if not skip_datasets and not args.skip_models and choice.get("analysis"):
        space = space_plan(root, fresh=True, deps=False, datasets=True)
        if space["datasets"] and space["free"] - MARGIN_BYTES < space["datasets"]:
            report.steps.append(Step("7б. Наборы для выбора моделей", "warn",
                                     f"мало места: наборам нужно ≈ {space['datasets'] >> 20} МБ, свободно "
                                     f"{space['free'] >> 20} МБ — не качаю (анализ работает и без них)"))
            skip_datasets = True
    if skip_datasets:
        cmd.append("--skip-datasets")
    if args.skip_doctor:
        cmd.append("--skip-doctor")
    for step in report.steps:
        cmd += ["--upgrade-step", f"{step.status}|{step.seconds:.1f}|{step.name}|{step.detail}"]
    report.line("\n== Дальше — новым кодом (отдельный процесс)")
    try:
        sys.stdout.flush()  # иначе вывод первой стадии окажется после второй
        sys.stderr.flush()
    except (OSError, ValueError):
        pass
    # миграции новым кодом берут эту копию вместо второй полной (место, время)
    env = dict(os.environ, **{UPGRADE_BACKUP_ENV: holder.get("backup", "")})
    if _SIGNALS is not None:
        _SIGNALS.child = True
    try:
        return subprocess.call(cmd, cwd=root, env=env)
    finally:
        if _SIGNALS is not None:
            _SIGNALS.child = False


_ENV_STEPS = ("4. Библиотеки", "5. Браузер", "7. Модели анализа")


def _record_env_sync(report: Report) -> None:
    """Библиотеки, браузер и модели прошли без ошибок и пропусков — окружение совпадает с кодом:
    записать отпечаток, чтобы следующий запуск не повторял ту же работу в фоне (D-077)."""
    done = {s.name: s.status for s in report.steps}
    if all(done.get(name) in ("ok", "warn") for name in _ENV_STEPS):
        from .envsync import mark_synced

        mark_synced(PROJECT_ROOT)


def _finish_guarded(args: argparse.Namespace, report: Report) -> int:
    """Вторая стадия: ход — в run/upgrade.json; прервали (SIGTERM) — отметка «прервано»."""
    report.on_step = _step_writer
    code: Optional[int] = None
    try:
        code = finish(args, report)
        return code
    finally:
        if code is None:
            write_state(status="interrupted", finished_at=time.time())
        elif code == EXIT_FAILED:
            write_state(status="failed", exit_code=code, finished_at=time.time())


def finish(args: argparse.Namespace, report: Report) -> int:
    for raw in getattr(args, "upgrade_step", None) or []:
        status, seconds, name, detail = raw.split("|", 3)
        report.steps.append(Step(name, status, detail, float(seconds)))
    if report.run("6. Миграции баз", lambda: migrate(report)).status == "fail":
        # базы в непонятном состоянии: файлы по данным базы не двигаем, категории не пишем
        why = "пропущено после ошибки миграций"
        report.steps.append(Step("6б. Сырые файлы по номерам", "skip", why))
        report.steps.append(Step("6в. Категории сайтов", "skip", why))
    else:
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
    if code != EXIT_OK:
        print_rollback(report, args.upgrade_from or "", args.upgrade_backup or "", PROJECT_ROOT)
    else:
        if args.upgrade_backup:
            report.line(f"\nКопия до обновления: {args.upgrade_backup}")
        report.line("Готово. Журнал: " + (report.log_path or ""))
    return code


def print_rollback(report: Report, old_commit: str, backup_dir: str, root: str) -> None:
    """Как вернуться к состоянию до обновления (печатается при ошибке на любой стадии)."""
    if backup_dir:
        report.line(f"\nКопия до обновления: {backup_dir}")
    if not (old_commit or backup_dir):
        return
    report.line("Откат, если нужно (сначала остановите сбор и анализ: python -m scraper stop):")
    if backup_dir:
        cfg = _paths()
        pair = " ".join(f"'{os.path.join(backup_dir, os.path.basename(p))}'"
                        for p in (cfg.db_path(), cfg.analysis_db_path())
                        if os.path.isfile(os.path.join(backup_dir, os.path.basename(p))))
        if pair:
            # сначала базы (этим, новым кодом: он знает восстановление пары), потом код
            report.line(f"   python -m scraper db restore {pair} --yes   # вернуть базы (с проверкой и копией текущих)")
    if old_commit:
        try:
            branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
        except (subprocess.CalledProcessError, OSError):
            branch = ""
        report.line(f"   git checkout {old_commit[:12]}   # вернуть код (потом к обновлениям: "
                    f"git switch {branch if branch and branch != 'HEAD' else 'main'})")
