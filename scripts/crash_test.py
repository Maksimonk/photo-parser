"""Crash-test: SIGKILL посреди сбора N раз → перезапуск → тот же итог, что без обрывов.

Сценарий:

1. Локальный сайт-фикстура (``tests/fixture_site.py``) в этом процессе.
2. Эталон: ``python -m scraper run <index> --depth D`` в каталоге A — до конца.
3. Испытание: тот же запуск в каталоге B, но процесс (вместе с Chromium — вся группа
   процессов) убивается ``SIGKILL`` в случайный момент; так ``--kills`` раз, затем
   ``python -m scraper run`` (продолжение) доводится до конца без обрывов.
4. Сравнение A и B: статусы страниц, множество sha256 файлов, строки картинок,
   дубликаты файлов, сироты, ``verify``.

Запуск: ``python scripts/crash_test.py --kills 5 --seed 1`` (нужен Chromium в
``.venv/ms-playwright`` и право открыть локальный порт). Код возврата 0 — всё совпало.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "code", "collector")]

from fixture_site import FixtureSite  # noqa: E402


def scraper_env(data_dir: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        PHOTO_PARSER_DATA_DIR=data_dir,
        PHOTO_PARSER_DASHBOARD="0",
        PHOTO_PARSER_ENV=os.path.join(data_dir, "absent.env"),
    )
    browsers = os.path.join(ROOT, ".venv", "ms-playwright")
    if os.path.isdir(browsers):
        env.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
    for key in ("PHOTO_PARSER_DB", "PHOTO_PARSER_RAW_ALL", "PHOTO_PARSER_UNATTENDED"):
        env.pop(key, None)
    return env


def scraper_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "scraper", *args]


def run_to_completion(data_dir: str, start_args: list[str], log, *, max_rounds: int = 4) -> list[int]:
    """Запускать продолжение, пока прогон не завершится нормально (0)."""
    codes: list[int] = []
    for _ in range(max_rounds):
        proc = subprocess.run(
            scraper_cmd(*start_args), cwd=ROOT, env=scraper_env(data_dir),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=1800,
        )
        codes.append(proc.returncode)
        if proc.returncode == 0:
            break
    return codes


def run_and_kill(data_dir: str, start_args: list[str], delay: float, log) -> str:
    """Запустить сбор и убить всю группу процессов через ``delay`` секунд."""
    proc = subprocess.Popen(
        scraper_cmd(*start_args), cwd=ROOT, env=scraper_env(data_dir),
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,  # своя группа: SIGKILL достанет и Chromium (имитация сбоя питания)
    )
    try:
        proc.wait(timeout=delay)
        return f"завершился сам (rc={proc.returncode}) раньше {delay:.1f} с"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        return f"SIGKILL через {delay:.1f} с"


def snapshot(data_dir: str, base_url: str) -> dict[str, Any]:
    db_path = os.path.join(data_dir, "database", "database.sqlite")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        strip = base_url.rstrip("/")
        links = {
            r["url"].replace(strip, ""): r["status"]
            for r in conn.execute("SELECT url, status FROM links")
        }
        files = {r["sha256"]: r["path"] for r in conn.execute("SELECT sha256, path FROM image_files")}
        images = {
            r["source_url"].replace(strip, ""): (r["download_status"], r["sha256"])
            for r in conn.execute("SELECT source_url, download_status, sha256 FROM images")
        }
        runs = [dict(r) for r in conn.execute("SELECT run_id, status, stop_reason FROM runs")]
        parsing = conn.execute("SELECT COUNT(*) FROM links WHERE status='parsing'").fetchone()[0]
        running = conn.execute("SELECT COUNT(*) FROM runs WHERE status='running'").fetchone()[0]
    finally:
        conn.close()
    raw_all = os.path.join(data_dir, "collector", "raw_all")
    on_disk = []
    tmps = []
    for base, _d, names in os.walk(raw_all):
        for name in names:
            (tmps if name.endswith(".tmp") else on_disk).append(
                os.path.relpath(os.path.join(base, name), data_dir)
            )
    return {
        "links": links, "files": files, "images": images, "runs": runs,
        "parsing_left": parsing, "running_left": running,
        "files_on_disk": sorted(on_disk), "tmp_files": tmps,
    }


def verify_report(data_dir: str) -> dict[str, Any]:
    proc = subprocess.run(
        scraper_cmd("verify"), cwd=ROOT, env=scraper_env(data_dir),
        capture_output=True, text=True, timeout=300,
    )
    return {"rc": proc.returncode, "output": proc.stdout[-2000:]}


def compare(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if a["links"] != b["links"]:
        diff = {k: (a["links"].get(k), b["links"].get(k))
                for k in set(a["links"]) | set(b["links"]) if a["links"].get(k) != b["links"].get(k)}
        problems.append(f"статусы страниц расходятся: {diff}")
    if set(a["files"]) != set(b["files"]):
        problems.append(
            f"разные множества sha256: только эталон {len(set(a['files']) - set(b['files']))}, "
            f"только испытание {len(set(b['files']) - set(a['files']))}"
        )
    if a["images"] != b["images"]:
        diff = {k: (a["images"].get(k), b["images"].get(k))
                for k in set(a["images"]) | set(b["images"]) if a["images"].get(k) != b["images"].get(k)}
        problems.append(f"строки картинок расходятся: {dict(list(diff.items())[:10])}")
    for name, snap in (("эталон", a), ("испытание", b)):
        registered = set(snap["files"].values())
        disk = set(snap["files_on_disk"])
        if disk - registered:
            problems.append(f"{name}: файлы без строк (сироты): {sorted(disk - registered)[:5]}")
        if registered - disk:
            problems.append(f"{name}: строки без файлов: {sorted(registered - disk)[:5]}")
        if len(snap["files_on_disk"]) != len(snap["files"]):
            problems.append(f"{name}: файлов {len(snap['files_on_disk'])} ≠ уникальных sha {len(snap['files'])}")
        if snap["parsing_left"] or snap["running_left"]:
            problems.append(f"{name}: остались parsing={snap['parsing_left']} running={snap['running_left']}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kills", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--min-delay", type=float, default=2.0)
    ap.add_argument("--max-delay", type=float, default=20.0)
    ap.add_argument("--workdir", default=os.path.join(ROOT, ".venv", "tmp", "crash-test"))
    ap.add_argument("--report", default="")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    shutil.rmtree(args.workdir, ignore_errors=True)
    os.makedirs(args.workdir)
    base_dir = os.path.join(args.workdir, "baseline")
    test_dir = os.path.join(args.workdir, "crashed")
    log_path = os.path.join(args.workdir, "scraper.log")
    result: dict[str, Any] = {"kills": [], "seed": args.seed, "depth": args.depth}
    started = time.monotonic()
    with FixtureSite() as site, open(log_path, "w", encoding="utf-8") as log:
        start = [ "run", site.url("/index.html"), "--depth", str(args.depth), "--no-profile",
                  "--fast", "--headless", "--max-pages", "200"]
        t0 = time.monotonic()
        result["baseline_codes"] = run_to_completion(base_dir, start, log)
        result["baseline_seconds"] = round(time.monotonic() - t0, 1)
        for i in range(args.kills):
            delay = rng.uniform(args.min_delay, args.max_delay)
            # первый запуск — со стартовым URL, дальше — «продолжить» одной командой
            what = run_and_kill(test_dir, start if i == 0 else ["run", "--no-profile", "--fast", "--headless"], delay, log)
            result["kills"].append(what)
            print(f"[*] обрыв {i + 1}/{args.kills}: {what}", flush=True)
        result["resume_codes"] = run_to_completion(test_dir, ["run", "--no-profile", "--fast", "--headless"], log)
        a = snapshot(base_dir, site.url("/"))
        b = snapshot(test_dir, site.url("/"))
    result["problems"] = compare(a, b)
    result["verify_baseline"] = verify_report(base_dir)
    result["verify_crashed"] = verify_report(test_dir)
    if result["verify_crashed"]["rc"] != 0:
        result["problems"].append("verify после обрывов нашёл проблемы")
    result["summary"] = {
        "pages": len(a["links"]),
        "link_statuses": {s: list(a["links"].values()).count(s) for s in set(a["links"].values())},
        "unique_files": len(a["files"]),
        "image_rows": len(a["images"]),
        "crashed_runs": [r for r in b["runs"] if r["status"] != "finished"],
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    result["ok"] = not result["problems"]
    text = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
