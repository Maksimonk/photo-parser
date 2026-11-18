"""Одна задача раздела «Управление» — отдельным процессом-посредником (только стандартная библиотека).

Сервер дашборда пишет ``<папка>/<id>.json`` (шаги — готовые списки аргументов из белого
списка ``control_api.py``) и запускает этот файл: ``python task_runner.py <папка> <id>``.
Посредник:

* держит ``flock`` на ``<id>.lock`` всё время жизни — по нему сервер (и перезапущенный
  сервер) видит, что задача жива; ядро снимает замок при любой смерти, PID не переиспользуется
  по ошибке;
* запускает шаги по очереди (``subprocess`` без shell, вывод — в ``<id>.log``), ненулевой код —
  остановка;
* SIGTERM / SIGINT / SIGHUP пересылает текущему шагу (мягкая остановка: сбор дособирает
  страницу, анализ продолжится следующим запуском);
* в конце пишет в ``<id>.json`` код выхода, время и итог (``done`` / ``failed`` / ``stopped`` /
  ``warn``).

Сервер не ждёт задачу: закрыли дашборд — задача доработает, итог останется в файлах.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows: замок только информационный
    fcntl = None  # type: ignore[assignment]

TASK_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def _write_json(path: str, data: dict) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _say(log, text: str) -> None:
    log.write((text + "\n").encode("utf-8", "replace"))
    log.flush()


def _feed_input(proc: subprocess.Popen, path: str) -> None:
    """Поток: новые байты файла ``path`` (их дописывает дашборд) — в stdin процесса, пока он жив."""
    import threading

    def run() -> None:
        offset = os.path.getsize(path) if os.path.isfile(path) else 0
        while proc.poll() is None:
            try:
                size = os.path.getsize(path) if os.path.isfile(path) else 0
                if size > offset:
                    with open(path, "rb") as fh:
                        fh.seek(offset)
                        data = fh.read(size - offset)
                    offset = size
                    proc.stdin.write(data)
                    proc.stdin.flush()
            except (OSError, ValueError):
                pass
            time.sleep(0.2)
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass

    threading.Thread(target=run, daemon=True).start()


def main(argv: list[str]) -> int:
    if len(argv) != 3 or not TASK_ID.match(argv[2]):
        print("использование: task_runner.py <папка задач> <id>", file=sys.stderr)
        return 2
    folder, task_id = os.path.abspath(argv[1]), argv[2]
    base = os.path.join(folder, task_id)
    state_path = f"{base}.json"
    lock_fh = open(f"{base}.lock", "a+", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"задача {task_id} уже выполняется", file=sys.stderr)
            return 3
    lock_fh.seek(0)
    lock_fh.truncate()
    lock_fh.write(json.dumps({"pid": os.getpid(), "task": task_id}))
    lock_fh.flush()

    state = _read_json(state_path)
    steps = state.get("steps") or []
    if not steps or not all(isinstance(s, list) and s and all(isinstance(a, str) for a in s) for s in steps):
        state.update(status="failed", exit_code=2, finished_at=time.time(), error="нет шагов")
        _write_json(state_path, state)
        return 2
    ok_codes = set(state.get("ok_codes") or [0])
    warn_codes = set(state.get("warn_codes") or [])
    log = open(f"{base}.log", "ab", buffering=0)
    child: list[subprocess.Popen] = []
    stopping = {"flag": False}

    def forward(signum, _frame) -> None:  # noqa: ANN001
        stopping["flag"] = True
        for proc in child:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)

    state.update(status="running", runner_pid=os.getpid(), running_at=time.time())
    _write_json(state_path, state)
    started = time.monotonic()
    code = 0
    for number, step in enumerate(steps, 1):
        if stopping["flag"]:
            break
        shown = " ".join(step[1:]) if step and step[0] == sys.executable else " ".join(step)
        prefix = f"[{number}/{len(steps)}] " if len(steps) > 1 else ""
        _say(log, f"── {prefix}$ python {shown}")
        try:
            # ввод из терминала «Управления» (D-083): клавиши страницы → <id>.input → stdin шага
            env = dict(os.environ, PHOTO_PARSER_STDIN_PIPE="1")
            proc = subprocess.Popen(step, cwd=state.get("cwd") or None, stdin=subprocess.PIPE,
                                    stdout=log, stderr=subprocess.STDOUT, env=env)
            _feed_input(proc, f"{base}.input")
        except OSError as exc:
            _say(log, f"[!] не запустилось: {exc}")
            code = 127
            break
        child[:] = [proc]
        state["child_pid"] = proc.pid
        _write_json(state_path, state)
        code = proc.wait()
        child.clear()
        if code not in ok_codes and code not in warn_codes:
            break
    seconds = time.monotonic() - started
    stop_file = f"{base}.stop"
    stopped = os.path.isfile(stop_file) or stopping["flag"]
    if stopped:
        status = "stopped"
    elif code in ok_codes:
        status = "done"
    elif code in warn_codes:
        status = "warn"
    else:
        status = "failed"
    words = {"done": "готово", "warn": "готово с предупреждениями", "stopped": "остановлено",
             "failed": "ошибка"}
    _say(log, f"── {words[status]}: код выхода {code}, {seconds:.0f} с")
    state = _read_json(state_path) or state
    state.update(status=status, exit_code=code, finished_at=time.time(), seconds=round(seconds, 1))
    state.pop("child_pid", None)
    _write_json(state_path, state)
    log.close()
    if fcntl is not None:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    lock_fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
