"""Своя группа процессов (cgroup) для каждой вкладки, вкладки — по группам своих браузеров (D-128).

5 декабря systemd-oomd убил сбор целиком: он выбирает «самую тяжёлую» группу процессов (по активности
вытеснения памяти) и убивает её всю, а координатор, 48 вкладок и их драйверы Playwright жили в одной
группе — юните сбора. Браузеры Chromium уже сами уходят в свои группы (``app-org.chromium.Chromium-<pid>.scope``).

Теперь координатор запускает каждую вкладку через ``systemd-run --user --scope``: у вкладки (процесс
Python + её драйвер Playwright) своя группа ``photoparser-<сбор>-b<K>-tab<N>-<номер>.scope``, вкладки одного
браузера — в общей группе-срезе ``photoparser-<сбор>-b<K>.slice``, все вкладки сбора — в
``photoparser-<сбор>.slice``. При нехватке памяти systemd-oomd убьёт одну вкладку или один браузер (его
группу Chromium), а не координатора: координатор поднимет вкладку (``worker_pool``) или браузер
(``SharedBrowserHost.restart``), и сбор продолжится. ``systemd-run --scope`` запускает команду на месте
(тот же pid, тот же родитель), поэтому всё остальное — сигналы, аренды, замеры — не меняется.

Вкладка в своей группе не попадает под «Прервать» юнита сбора, поэтому при старте она просит ядро убить
её вместе с координатором (``PR_SET_PDEATHSIG``, ``bind_to_coordinator``) — как было, когда все жили в
одном юните. Нет systemd пользователя (Mac, контейнер) или ``PHOTO_PARSER_TAB_SCOPES=0`` — вкладки
запускаются как раньше. Пробный запуск — один раз за сбор; три вкладки подряд не стартовали в своей
группе — группы выключаются до конца сбора.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from typing import Optional

ENV_SWITCH = "PHOTO_PARSER_TAB_SCOPES"
# вкладке: «ты в своей группе — умри вместе с координатором (pid)»
COORDINATOR_ENV = "PHOTO_PARSER_COORDINATOR_PID"
PREFIX = "photoparser"
PROBE_TIMEOUT = 10.0
# вкладка в своей группе вышла с ошибкой быстрее этого — возможно, не запустился сам systemd-run
QUICK_FAIL_SECONDS = 5.0
QUICK_FAILS_OFF = 3


def _clean(text: str) -> str:
    """Часть имени юнита: буквы, цифры, «_» (дефис в имени среза — уровень вложенности)."""
    return re.sub(r"[^A-Za-z0-9_]", "_", text)[:48] or "x"


def own_unit(text: Optional[str] = None) -> Optional[str]:
    """Юнит systemd, в котором идёт этот процесс (``photo-parser-collect-….service``, ``….scope``); нет — None."""
    if text is None:
        try:
            with open("/proc/self/cgroup", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            return None
    for line in text.splitlines():
        if line.startswith("0::"):
            last = line[3:].rstrip("/").rsplit("/", 1)[-1]
            if last.endswith((".service", ".scope")):
                return last
    return None


def collect_id(unit: Optional[str] = None, pid: Optional[int] = None) -> str:
    """Имя сбора для групп: id задачи дашборда (юнит ``photo-parser-collect-<id>.service``) или pid."""
    unit = own_unit() if unit is None else unit
    pid = os.getpid() if pid is None else pid
    if unit and unit.startswith("photo-parser-collect-") and unit.endswith(".service"):
        return _clean(unit[len("photo-parser-collect-"):-len(".service")])
    return f"p{int(pid)}"


def slice_name(collect: str, browser: Optional[int] = None) -> str:
    base = f"{PREFIX}-{collect}"
    return f"{base}-b{int(browser) + 1}.slice" if browser is not None else f"{base}.slice"


class TabScopes:
    """Обёртка команд вкладок в ``systemd-run --user --scope`` (или как раньше, если нельзя)."""

    def __init__(self, *, enabled: Optional[bool] = None, collect: Optional[str] = None,
                 runner=subprocess.run, clock=time.monotonic):
        self.runner = runner
        self.clock = clock
        self.collect = collect or collect_id()
        self.seq = 0
        self.quick_fails = 0
        self.started: dict[int, float] = {}   # pid → когда запущен (быстрые сбои)
        self.reason = ""
        self.enabled = self._probe() if enabled is None else bool(enabled)

    def _probe(self) -> bool:
        if os.environ.get(ENV_SWITCH, "") == "0":
            self.reason = f"выключено ({ENV_SWITCH}=0)"
            return False
        if not sys.platform.startswith("linux"):
            self.reason = "не Linux"
            return False
        if not shutil.which("systemd-run"):
            self.reason = "нет systemd-run"
            return False
        try:
            done = self.runner(["systemd-run", "--user", "--scope", "--quiet", "--collect",
                                f"--slice={slice_name(self.collect)}", "--", "true"],
                               capture_output=True, text=True, timeout=PROBE_TIMEOUT, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.reason = f"systemd-run не ответил ({type(exc).__name__})"
            return False
        if done.returncode != 0:
            self.reason = ((done.stderr or done.stdout or "").strip().splitlines() or [f"код {done.returncode}"])[-1][:200]
            return False
        return True

    def wrap(self, cmd: list[str], *, slot: int, browser: Optional[int] = None) -> list[str]:
        """Команда вкладки → в своей группе (или как есть, если группы выключены)."""
        if not self.enabled:
            return cmd
        self.seq += 1
        where = f"b{int(browser) + 1}-" if browser is not None else ""
        unit = f"{PREFIX}-{self.collect}-{where}tab{int(slot) + 1}-{self.seq}.scope"
        what = f"вкладка {int(slot) + 1}" + (f", браузер {int(browser) + 1}" if browser is not None else "")
        return ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}",
                f"--slice={slice_name(self.collect, browser)}", f"--description=photo-parser: {what}",
                "--", *cmd]

    def env(self, env: dict[str, str]) -> dict[str, str]:
        """Окружение вкладки: pid координатора — чтобы умереть вместе с ним (группы включены)."""
        if self.enabled:
            env = dict(env)
            env[COORDINATOR_ENV] = str(os.getpid())
        return env

    def spawned(self, pid: int) -> None:
        if self.enabled:
            self.started[int(pid)] = self.clock()

    def exited(self, pid: int, code: int, log=print) -> None:
        """Вкладка вышла: подряд быстрые сбои в своей группе — выключить группы (сам systemd-run не может)."""
        started = self.started.pop(int(pid), None)
        if not self.enabled or started is None:
            return
        if code not in (0, 4, 5, 6, 7) and self.clock() - started < QUICK_FAIL_SECONDS:
            self.quick_fails += 1
            if self.quick_fails >= QUICK_FAILS_OFF:
                self.enabled = False
                self.reason = f"{self.quick_fails} вкладки подряд не запустились в своей группе"
                log(f"[!] Вкладки не стартуют в своих группах процессов ({self.reason}) — дальше запускаю "
                    "их как раньше, в группе сбора")
        else:
            self.quick_fails = 0

    def describe(self) -> str:
        if self.enabled:
            return (f"[*] Группы процессов: каждая вкладка — в своей, вкладки одного браузера — в "
                    f"{PREFIX}-{self.collect}-bN.slice; при нехватке памяти systemd-oomd убьёт одну вкладку или "
                    "один браузер, а не весь сбор (координатор поднимет их заново)")
        return f"[*] Группы процессов для вкладок не используются: {self.reason or 'нельзя'}"


def bind_to_coordinator() -> Optional[bool]:
    """Вкладка в своей группе: умереть вместе с координатором (SIGKILL от ядра, ``PR_SET_PDEATHSIG``).

    Без этого «Прервать» (SIGKILL юниту сбора) и systemd-oomd, убивший юнит координатора, оставляли бы
    вкладки сиротами. Родитель уже не координатор (он умер раньше, чем мы успели) — выйти сразу.
    → True — привязана, False — координатора нет (надо выйти), None — не нужно / нельзя (как раньше)."""
    raw = os.environ.get(COORDINATOR_ENV, "")
    if not raw.isdigit() or not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL(None, use_errno=True)
        pr_set_pdeathsig = 1
        if libc.prctl(pr_set_pdeathsig, int(signal.SIGKILL), 0, 0, 0) != 0:
            return None
    except Exception:  # noqa: BLE001 — нет libc/prctl: живём как раньше
        return None
    coordinator = int(raw)
    if os.getppid() == coordinator:
        return True
    try:
        os.kill(coordinator, 0)
    except ProcessLookupError:
        return False  # координатор умер, пока вкладка запускалась
    except OSError:
        pass
    return None  # родитель — не координатор (другая версия systemd-run): живём как раньше


# вкладка (процесс Python и её драйвер): при общей нехватке памяти ядро выбирает её раньше координатора
TAB_OOM_SCORE_ADJ = 300


def prefer_oom_victim(value: int = TAB_OOM_SCORE_ADJ) -> bool:
    """Поднять ``oom_score_adj`` вкладки (без прав — можно только поднимать): если ядру придётся убивать,
    пусть это будет вкладка (координатор поднимет её), а не координатор. Процессы страниц Chromium сами
    ставят себе 300. True — поднято."""
    if not sys.platform.startswith("linux"):
        return False
    path = "/proc/self/oom_score_adj"
    try:
        with open(path, encoding="ascii") as fh:
            current = int((fh.read() or "0").strip())
        if current >= value:
            return False
        with open(path, "w", encoding="ascii") as fh:
            fh.write(str(int(value)))
    except (OSError, ValueError):
        return False
    return True
