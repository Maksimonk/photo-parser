"""Регламентная проверка полноты (D-069): при запуске дашборда и раз в ``completeness_check_minutes``.

``check()`` — один шаг:

1. ``completeness.audit`` по базе анализа только на чтение (запись базы — только у процесса анализа);
2. итог прошлого запуска: пункт, который был ненулевым при запуске и остался после завершённого
   прохода (или проход не завершился), — «не удаётся посчитать» с причиной; снова его не трогаем
   ``completeness_retry_hours`` часов (пока не появится новая работа — число не вырастет);
3. есть что досчитать, анализ и сбор не идут (замки ``analysis.follow.lock``, ``analysis.lock``,
   сбора свободны), режим анализа ``background`` — фоновый проход ``analyze --follow`` тем же
   механизмом, что запускает сбор (пониженный приоритет, журнал ``analysis.log``), только по нужным
   этапам (``--only``); идёт анализ или сбор — ничего, проверим в следующий раз. Режим ``idle`` — то же,
   когда не идёт ни сбор, ни бесконечный парсинг (``analyze --follow --idle``). ``analysis_mode =
   manual`` — только показ (кнопка «Досчитать сейчас» в дашборде запускает и тогда: это решение человека).

Состояние — ``<database>/completeness.json`` (пишет только этот модуль; базы не пишутся). Журнал —
строки ``[полнота]`` в ``analysis.log`` при ненулевом итоге и при запуске.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Callable, Optional

from .. import config as base_config
from . import completeness as cm

STATE_FILENAME = "completeness.json"
TICK_SECONDS = 30.0  # как часто поток смотрит, не пора ли проверить
_lock = threading.Lock()  # проверка из потока и кнопкой дашборда — по одной


def state_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(base_config.analysis_db_path())), STATE_FILENAME)


def load_state() -> dict[str, Any]:
    try:
        with open(state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state: dict[str, Any]) -> None:
    path = state_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _journal(line: str) -> None:
    """Строка в analysis.log (тот же журнал, что у фонового анализа)."""
    from ..analysis_background import analysis_log_path

    try:
        os.makedirs(os.path.dirname(analysis_log_path()), exist_ok=True)
        with open(analysis_log_path(), "a", encoding="utf-8") as fh:
            fh.write(f"[полнота] {time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass


def busy() -> Optional[str]:
    """Почему сейчас не запускать: идёт фоновый/ручной анализ или сбор (он сам запускает анализ)."""
    from ..analysis_background import follow_lock_path
    from ..locks import is_locked
    from .config import lock_path

    if is_locked(os.path.join(base_config.run_dir(), "upgrade.lock")):
        return "идёт обновление программы"  # D-133: оно само остановило анализ — не запускать снова
    if is_locked(follow_lock_path()):
        return "идёт фоновый анализ"
    if is_locked(lock_path(base_config.analysis_db_path())):
        return "идёт анализ (команда или задача дашборда)"
    from ..analysis_background import collection_running, configured_mode
    from ..locks import any_collecting

    if configured_mode() == "idle":
        # режим idle: анализ — только когда сбор (и бесконечный парсинг) не идёт
        why = collection_running()
        return f"{why} — режим idle: досчёт после него" if why else None
    if any_collecting():
        return "идёт сбор — он сам запускает анализ"
    return None


def _pid_alive(pid: Optional[int]) -> bool:
    """Жив ли процесс досчёта. Наш дочерний (запустил этот процесс дашборда) после выхода — зомби:
    ``kill(0)`` его ещё видит, поэтому сначала забрать код выхода (``waitpid``)."""
    if not pid:
        return False
    try:
        done, _status = os.waitpid(int(pid), os.WNOHANG)
        if done:
            return False
    except (ChildProcessError, ValueError, OSError):
        pass  # не наш дочерний — спросим ОС как есть
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def _summary(items: list[cm.Item]) -> str:
    return ", ".join(f"{i.key} {i.count}" for i in items)


def check(*, launch: bool = True, force: bool = False, cfg: Any = None, now: Optional[float] = None,
          log: Callable[[str], None] = lambda _m: None, starter: Optional[Callable[..., Optional[int]]] = None,
          audit_kwargs: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Проверить и при необходимости запустить досчёт. Вернуть состояние (как ``completeness.json``).

    ``launch=False`` — только проверить и показать; ``force`` — запустить и в режиме manual, и по
    пунктам, отложенным как «не удаётся» (кнопка «Досчитать сейчас»). ``starter`` — запуск прохода
    (тесты подставляют свой; по умолчанию ``analysis_background.start_background_analysis``).
    """
    from ..analysis_background import configured_mode, start_background_analysis
    from .config import load_config, photos_dir

    with _lock:
        cfg = cfg if cfg is not None else load_config(warn=log)
        now = time.time() if now is None else float(now)
        retry_hours = float(getattr(cfg, "completeness_retry_hours", 6.0) or 6.0)
        state = load_state()
        db = cm.open_readonly(base_config.analysis_db_path())
        if db is None:
            state.update(last_check=now, report=None, action="базы анализа ещё нет — проверять нечего")
            _save_state(state)
            return state
        try:
            kwargs = {"collector_path": base_config.db_path(), "photos_dir": photos_dir(), **(audit_kwargs or {})}
            report = cm.audit(db, cfg, now=now, retry_hours=retry_hours, log=log, **kwargs)
            last_pass = (cm.read_manifest(db).get("last_pass") or {}).get("at")
        finally:
            db.close()
        running = busy()
        stuck: dict[str, dict[str, Any]] = dict(state.get("stuck") or {})
        launched = state.get("launch") or {}
        # итог прошлого запуска — когда проход кончился (замок свободен, процесса нет)
        if launched and not launched.get("evaluated") and not running and not _pid_alive(launched.get("pid")):
            finished = bool(last_pass and float(last_pass) >= float(launched.get("at") or 0))
            left = []
            for key, before in (launched.get("items") or {}).items():
                item = report.get(key)
                if item is None or item.count <= 0:
                    continue
                left.append(item)
                reason = (f"после прохода анализа осталось {item.count} {item.unit} (было {before})" if finished
                          else "проход анализа не завершился — подробности в analysis.log")
                stuck[key] = {"count": item.count, "since": now, "retry_at": now + retry_hours * 3600.0,
                              "reason": reason}
            launched = {**launched, "evaluated": True, "finished": finished, "left": {i.key: i.count for i in left}}
            if left:
                _journal(f"после прохода не досчитано: {_summary(left)} — снова не раньше чем через "
                         f"{retry_hours:g} ч")
        # отложенные: досчитано — снять; выросло (новая работа) — снова в дело
        for key in list(stuck):
            item = report.get(key)
            if item is None or item.count <= 0 or item.count > int(stuck[key].get("count") or 0):
                del stuck[key]
        def blocked(item: cm.Item) -> bool:
            info = stuck.get(item.key)
            return bool(info) and not force and now < float(info.get("retry_at") or 0)

        todo = [i for i in report.todo if not blocked(i)]
        # задания с кончившимися попытками — ещё раз, когда прошёл срок (сам проход их не берёт)
        retry = [i for i in report.unable if i.key.startswith("failed:") and i.retry_due > 0 and not blocked(i)]
        wanted = todo + retry
        mode = configured_mode()
        action = "всё посчитано" if report.complete else "досчитывать нечего: остальное отложено или не удаётся"
        if wanted:
            stage = cm.earliest_stage(wanted)
            if running:
                action = f"{running} — проверю в следующий раз"
            elif mode == "manual" and not force:
                action = "режим анализа manual — только показ; досчитать — кнопкой или задачей «Анализ лиц»"
            elif not launch:
                action = "только проверка (без запуска)"
            else:
                args: list[str] = []
                if stage != cm.ALL:
                    features = [s for s in cm.stages_from(stage) if s in ("pose", "attributes", "quality", "embed",
                                                                           "cluster", "best")]
                    args += ["--only", ",".join(features)]
                if retry:
                    args += ["--retry-failed-hours", f"{retry_hours:g}"]
                start = starter or start_background_analysis
                pid = start(mode="idle" if mode == "idle" else "background", log=log, extra_args=args)
                if pid:
                    launched = {"at": now, "pid": pid, "args": args, "stage": stage,
                                "items": {i.key: i.count for i in wanted}, "evaluated": False}
                    action = f"запущен фоновый проход (pid {pid}): " + (
                        "все этапы" if stage == cm.ALL else "этапы с «" + cm.STAGE_TITLES[stage] + "»")
                    _journal(f"запуск досчёта pid {pid}: {_summary(wanted)}; analyze --follow {' '.join(args)}".rstrip())
                else:
                    action = "фоновый анализ не запущен (нет библиотек анализа или он выключен) — см. журнал"
        if report.todo or report.unable or report.errors:
            _journal(f"проверка: не посчитано {_summary(report.todo) or '—'}; не удаётся "
                     f"{_summary(report.unable) or '—'}"
                     + (f"; ошибки проверки: {'; '.join(report.errors)}" if report.errors else "")
                     + f" → {action}")
        state.update(last_check=now, report=report.as_dict(), action=action, mode=mode, running=running,
                     stuck=stuck, launch=launched or None)
        _save_state(state)
        return state


def view(cfg: Any = None) -> dict[str, Any]:
    """Состояние для дашборда (без проверки): последний итог, отложенное, запуск, расписание."""
    from ..analysis_background import configured_mode
    from .config import load_config

    cfg = cfg if cfg is not None else load_config(warn=lambda _m: None)
    state = load_state()
    minutes = int(getattr(cfg, "completeness_check_minutes", 30) or 0)
    launched = state.get("launch") or {}
    return {**state, "minutes": minutes, "retry_hours": float(getattr(cfg, "completeness_retry_hours", 6.0)),
            "mode": configured_mode(), "running": busy(),
            "launch_running": bool(launched and not launched.get("evaluated") and _pid_alive(launched.get("pid"))),
            "next_check": (float(state.get("last_check") or 0) + minutes * 60.0) if minutes > 0 else None,
            "enabled": os.environ.get("PHOTO_PARSER_COMPLETENESS", "1") != "0"}


class Watcher:
    """Фоновый поток процесса дашборда: проверка при запуске и по расписанию."""

    def __init__(self, *, first_delay: float = 20.0, tick: float = TICK_SECONDS,
                 log: Callable[[str], None] = print):
        self.first_delay = first_delay
        self.tick = tick
        self.log = log
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="photo-parser-completeness", daemon=True)

    def start(self) -> "Watcher":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def due(self, now: float) -> bool:
        from .config import load_config

        minutes = int(getattr(load_config(warn=lambda _m: None), "completeness_check_minutes", 30) or 0)
        if minutes <= 0:
            return False
        state = load_state()
        launched = state.get("launch") or {}
        if launched and not launched.get("evaluated") and not _pid_alive(launched.get("pid")) and busy() is None:
            return True  # досчёт кончился — подвести итог сразу, а не через полчаса
        return now - float(state.get("last_check") or 0) >= minutes * 60.0

    def _loop(self) -> None:
        if self._stop.wait(self.first_delay):
            return
        first = True
        while not self._stop.is_set():
            try:
                if first or self.due(time.time()):
                    from .config import load_config

                    if int(getattr(load_config(warn=lambda _m: None), "completeness_check_minutes", 30) or 0) > 0:
                        check(log=lambda _m: None)
                first = False
            except Exception as exc:  # noqa: BLE001 — фон не роняет сайт; попробуем позже
                self.log(f"[!] проверка полноты: {type(exc).__name__}: {exc}")
                first = False
            try:
                # суточная уборка 04:00 (ревью 4.12 п. 7): «лиц нет» и мелкие фото — в карантин пакетами,
                # и во время сбора (база занята — отступает); журнал — analysis.log
                from . import housekeeping

                housekeeping.run_if_due()
            except Exception as exc:  # noqa: BLE001
                self.log(f"[!] уборка 04:00: {type(exc).__name__}: {exc}")
            if self._stop.wait(self.tick):
                return
