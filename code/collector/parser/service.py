"""Служба systemd пользователя (Linux): дашборд и фоновый анализ работают без терминала.

``python -m scraper service install|status|restart|stop|start|logs|show|uninstall``.

* Юнит — ``deploy/photo-parser.service`` (шаблон); ``install`` подставляет пути проекта и
  окружения и кладёт его в ``~/.config/systemd/user/photo-parser.service``, затем
  ``systemctl --user enable --now``. Root не нужен.
* Без входа по SSH службы пользователя останавливаются при выходе из сеанса и не стартуют
  после перезагрузки сервера — это включает один раз ``sudo loginctl enable-linger <user>``
  (команду печатает ``install``; сами мы sudo не делаем).
* Служба запускает ``python -m scraper serve --with-analysis``: дашборд на 127.0.0.1 (доступ —
  SSH-туннелем) и при старте — фоновый анализ того, что ещё не разобрано; сбор, запущенный
  из дашборда, сам запускает свой фоновый анализ (``analysis_background``).
* ``--upgrade`` останавливает работающую службу на время обновления и запускает снова
  (``pause_for_upgrade`` / ``resume_after_upgrade``); если идёт сбор — не трогает, а
  обновление само откажется с объяснением. Обновление, запущенное из дашборда службы
  (внутри неё), в конце просит systemd перезапустить службу новым кодом.

Модуль только на стандартной библиотеке (им пользуется обновление).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from typing import Callable, Optional, Sequence

UNIT = "photo-parser.service"
SERVICE_ENV = "PHOTO_PARSER_SERVICE"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TEMPLATE = os.path.join(PROJECT_ROOT, "deploy", UNIT)


def unit_dir() -> str:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "systemd", "user")


def unit_path() -> str:
    return os.path.join(unit_dir(), UNIT)


def supported() -> tuple[bool, str]:
    if not sys.platform.startswith("linux"):
        return False, ("служба — для Linux с systemd; на macOS держите открытым терминал с "
                       "python -m scraper serve")
    if shutil.which("systemctl") is None:
        return False, "нет systemctl: эта система без systemd — запускайте python -m scraper serve сами"
    return True, ""


def inside_service() -> bool:
    """Этот процесс (или его родитель) — сама служба: останавливать её — значит убить себя."""
    return os.environ.get(SERVICE_ENV) == "1"


def installed() -> bool:
    return os.path.isfile(unit_path())


def _systemctl(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout)


def is_active() -> bool:
    if not supported()[0] or not installed():
        return False
    try:
        return _systemctl("is-active", "--quiet", UNIT, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def linger_enabled() -> Optional[bool]:
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if not user or shutil.which("loginctl") is None:
        return None
    try:
        proc = subprocess.run(["loginctl", "show-user", user, "--property=Linger", "--value"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = proc.stdout.strip().lower()
    return None if proc.returncode != 0 or not value else value == "yes"


def serve_args(*, port: int, host: str = "", allow_remote: bool = False,
               allow_hosts: Sequence[str] = ()) -> list[str]:
    args = ["--port", str(int(port)), "--with-analysis"]
    if host:
        args += ["--host", host]
    if allow_remote:
        args.append("--allow-remote")
    for name in allow_hosts:
        args += ["--allow-host", name]
    return args


def render(*, port: int = 8765, host: str = "", allow_remote: bool = False, allow_hosts: Sequence[str] = (),
           python: Optional[str] = None, root: str = PROJECT_ROOT, template: str = TEMPLATE) -> str:
    """Текст юнита: шаблон из deploy/ с путями этого проекта и окружения."""
    with open(template, encoding="utf-8") as fh:
        text = fh.read()
    exec_args = " ".join(shlex.quote(a) for a in serve_args(port=port, host=host, allow_remote=allow_remote,
                                                            allow_hosts=allow_hosts))
    for key, value in (("@ROOT@", root), ("@PYTHON@", shlex.quote(python or sys.executable)), ("@ARGS@", exec_args),
                       ("@PORT@", str(int(port)))):
        text = text.replace(key, value)
    return text


def _bus_hint(proc: subprocess.CompletedProcess) -> str:
    text = (proc.stderr or proc.stdout or "").strip()
    if "bus" in text.lower() or "XDG_RUNTIME_DIR" in text:
        return (text + "\n    systemctl --user не видит сеанс пользователя: войдите по SSH под этим "
                "пользователем (не через su/sudo) или export XDG_RUNTIME_DIR=/run/user/$(id -u)")
    return text


def _tunnel_hint(port: int) -> str:
    user = os.environ.get("USER") or "user"
    return (f"с вашего компьютера: ssh -N -L {port}:127.0.0.1:{port} {user}@<сервер>  → "
            f"откройте http://127.0.0.1:{port}/")


def install(*, port: int = 8765, host: str = "", allow_remote: bool = False, allow_hosts: Sequence[str] = (),
            start: bool = True, out: Callable[[str], None] = print) -> int:
    ok, why = supported()
    if not ok:
        out(f"[!] {why}")
        return 2
    text = render(port=port, host=host, allow_remote=allow_remote, allow_hosts=allow_hosts)
    os.makedirs(unit_dir(), exist_ok=True)
    tmp = unit_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, unit_path())
    out(f"[+] юнит: {unit_path()}")
    for args in (("daemon-reload",), ("enable", UNIT)) + ((("restart", UNIT),) if start else ()):
        proc = _systemctl(*args)
        if proc.returncode != 0:
            out(f"[!] systemctl --user {' '.join(args)}: {_bus_hint(proc)}")
            return 1
    out(f"[+] служба {UNIT} включена" + (" и запущена" if start else ""))
    out(f"    дашборд: {_tunnel_hint(port)}")
    out(f"    журнал:  journalctl --user -u {UNIT.removesuffix('.service')} -f")
    if linger_enabled() is not True:
        user = os.environ.get("USER") or "$USER"
        out("[!] чтобы служба работала после выхода из SSH и стартовала после перезагрузки, один раз:")
        out(f"      sudo loginctl enable-linger {user}")
    return 0


def uninstall(*, out: Callable[[str], None] = print) -> int:
    ok, why = supported()
    if not ok:
        out(f"[!] {why}")
        return 2
    if not installed():
        out(f"[*] служба не установлена ({unit_path()} нет)")
        return 0
    _systemctl("disable", "--now", UNIT)
    try:
        os.remove(unit_path())
    except OSError as exc:
        out(f"[!] не удалил {unit_path()}: {exc}")
        return 1
    _systemctl("daemon-reload")
    out(f"[+] служба {UNIT} остановлена и удалена (данные и базы не тронуты)")
    return 0


def _dashboard_port() -> Optional[int]:
    """Порт, который на самом деле занял дашборд (lock-файл), — свободный мог быть соседним."""
    try:
        import json

        from . import config

        with open(config.dashboard_lock_path(), encoding="utf-8") as fh:
            return int(json.load(fh).get("port") or 0) or None
    except (OSError, ValueError, TypeError, ImportError):
        return None


def status(*, out: Callable[[str], None] = print) -> int:
    ok, why = supported()
    if not ok:
        out(f"[!] {why}")
        return 2
    if not installed():
        out("[*] служба не установлена. Поставить: python -m scraper service install")
        return 3
    proc = _systemctl("status", UNIT, "--no-pager", "--lines=15")
    out((proc.stdout or _bus_hint(proc)).rstrip())
    active = is_active()
    port = _dashboard_port() or 8765
    if active:
        out(f"\n[+] работает; дашборд: {_tunnel_hint(port)}")
    else:
        out(f"\n[!] не работает: systemctl --user start {UNIT}   журнал: "
            f"journalctl --user -u {UNIT.removesuffix('.service')} -n 100")
    if linger_enabled() is False:
        out(f"[!] linger выключен — служба остановится при выходе из SSH: "
            f"sudo loginctl enable-linger {os.environ.get('USER') or '$USER'}")
    return 0 if active else 1


def control(action: str, *, out: Callable[[str], None] = print) -> int:
    ok, why = supported()
    if not ok:
        out(f"[!] {why}")
        return 2
    if not installed():
        out("[*] служба не установлена: python -m scraper service install")
        return 3
    proc = _systemctl(action, UNIT)
    if proc.returncode != 0:
        out(f"[!] systemctl --user {action}: {_bus_hint(proc)}")
        return 1
    out(f"[+] {action}: {UNIT}")
    return 0


# --- обновление ---------------------------------------------------------------------


def pause_for_upgrade(log: Callable[[str], None] = print) -> bool:
    """Остановить работающую службу на время обновления. True — остановили (потом запустить)."""
    if inside_service() or not is_active():
        return False
    from .locks import any_collecting

    if any_collecting():
        # сбор (часто — запущенный из дашборда службы) не обрываем: обновление само откажется
        log(f"[*] служба {UNIT} работает и идёт сбор — службу не останавливаю")
        return False
    log(f"[*] служба {UNIT} работает — останавливаю на время обновления (фоновый анализ продолжит потом)")
    try:
        proc = _systemctl("stop", UNIT, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"[!] не остановилась: {exc}")
        return False
    if proc.returncode != 0:
        log(f"[!] systemctl --user stop {UNIT}: {_bus_hint(proc)}")
        return False
    return True


def resume_after_upgrade(log: Callable[[str], None] = print) -> None:
    """Запустить службу снова (новым кодом)."""
    try:
        proc = _systemctl("start", UNIT, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"[!] служба не запустилась: {exc} — systemctl --user start {UNIT}")
        return
    if proc.returncode == 0:
        log(f"[+] служба {UNIT} снова запущена (новый код)")
    else:
        log(f"[!] служба не запустилась: {_bus_hint(proc)} — journalctl --user -u "
            f"{UNIT.removesuffix('.service')} -n 100")


def restart_later(log: Callable[[str], None] = print) -> None:
    """Обновление шло внутри службы: перезапуск без ожидания (он завершит и этот процесс)."""
    if not supported()[0] or not installed():
        return
    log(f"[*] обновление шло из службы — перезапускаю {UNIT} новым кодом (дашборд вернётся через несколько секунд)")
    # перезапуск — отдельным временным юнитом через 3 с: при «restart» изнутри своей группы процессов
    # systemd гасит и задачу «Обновить» (KillMode=control-group), и она записывается «остановлено»
    if shutil.which("systemd-run"):
        try:
            proc = subprocess.run(["systemd-run", "--user", "--collect", "--on-active=3",
                                   "systemctl", "--user", "restart", UNIT],
                                  capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        _systemctl("--no-block", "restart", UNIT, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"[!] перезапуск не запросился: {exc} — systemctl --user restart {UNIT}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scraper service",
                                 description="Служба systemd пользователя: дашборд и фоновый анализ без терминала "
                                             "(Linux). Root не нужен; для работы после выхода из SSH — "
                                             "один раз sudo loginctl enable-linger $USER.")
    ap.add_argument("action", choices=("install", "uninstall", "status", "start", "stop", "restart", "logs", "show"),
                    help="install — поставить и запустить; status; start/stop/restart; logs — журнал; "
                         "show — напечатать юнит, ничего не ставя; uninstall — убрать службу (данные целы)")
    ap.add_argument("--port", type=int, default=None, help="порт дашборда (по умолчанию 8765)")
    ap.add_argument("--host", default="", help="адрес дашборда (по умолчанию 127.0.0.1; другой — только с "
                                               "--allow-remote, без пароля — опасно)")
    ap.add_argument("--allow-remote", action="store_true", help="разрешить --host не 127.0.0.1")
    ap.add_argument("--allow-host", action="append", default=[], metavar="ИМЯ",
                    help="имя или адрес, по которому откроют дашборд (с --host)")
    ap.add_argument("--no-start", action="store_true", help="install: только поставить, не запускать")
    ap.add_argument("-n", "--lines", type=int, default=100, help="logs: сколько строк (100)")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.host and args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        ap.error("--host не 127.0.0.1 открывает дашборд без пароля всей сети — нужен явный --allow-remote. "
                 "Безопаснее SSH-туннель: ssh -N -L 8765:127.0.0.1:8765 user@сервер")
    port = args.port or _default_port()
    if args.action == "show":
        print(render(port=port, host=args.host, allow_remote=args.allow_remote, allow_hosts=args.allow_host), end="")
        return 0
    if args.action == "install":
        return install(port=port, host=args.host, allow_remote=args.allow_remote, allow_hosts=args.allow_host,
                       start=not args.no_start)
    if args.action == "uninstall":
        return uninstall()
    if args.action == "status":
        return status()
    if args.action == "logs":
        if shutil.which("journalctl") is None:
            print("[!] нет journalctl")
            return 2
        return subprocess.call(["journalctl", "--user", "-u", UNIT.removesuffix(".service"), "-n",
                                str(args.lines), "--no-pager"])
    return control(args.action)


def _default_port() -> int:
    try:
        from . import config

        return config.dashboard_port()
    except Exception:  # noqa: BLE001 — битая настройка порта: стандартный
        return 8765
