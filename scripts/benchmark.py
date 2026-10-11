"""Бенчмарк скорости сбора: потолок машины по числу браузерных воркеров.

Локальный сайт-фикстура отвечает под именами d0.localhost … d7.localhost — для
парсера это 8 разных доменов (на домене одна страница за раз, как в бою), так что
рост скорости с числом воркеров упирается в ресурсы машины, а не в вежливость.
Каждая страница — 6 уникальных картинок 800×600 на двух экранах (нужен скролл).

Пишет JSON и таблицу Markdown. Запуск::

    python scripts/benchmark.py --workers 1 2 4 8 --pages 6 --report .venv/tmp/bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "code", "collector")]

from fixture_site import FixtureSite  # noqa: E402


def process_tree(root_pid: int) -> list[tuple[int, float, int]]:
    """(pid, %cpu, rss КБ) процесса и всех потомков."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pcpu=,rss="], capture_output=True,
                         text=True).stdout
    rows = {}
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        pid, ppid = int(parts[0]), int(parts[1])
        rows[pid] = (float(parts[2]), int(parts[3]))
        children.setdefault(ppid, []).append(pid)
    tree, stack = [], [root_pid]
    while stack:
        pid = stack.pop()
        if pid in rows:
            tree.append((pid, *rows[pid]))
        stack.extend(children.get(pid, ()))
    return tree


def run_case(site: FixtureSite, workdir: str, workers: int, pages: int, domains: int,
             fast: bool) -> dict[str, Any]:
    data = os.path.join(workdir, f"w{workers}-{'fast' if fast else 'default'}")
    shutil.rmtree(data, ignore_errors=True)
    env = dict(os.environ, PHOTO_PARSER_DATA_DIR=data, PHOTO_PARSER_DASHBOARD="0",
               PHOTO_PARSER_ENV=os.path.join(data, "absent.env"))
    browsers = os.path.join(ROOT, ".venv", "ms-playwright")
    if os.path.isdir(browsers):
        env.setdefault("PLAYWRIGHT_BROWSERS_PATH", browsers)
    urls = [f"http://d{d}.localhost:{site.port}/bench/{p}.html"
            for p in range(pages) for d in range(domains)]
    cmd = [sys.executable, "-m", "scraper", "run", *urls, "--depth", "0",
           "--workers", str(workers), "--no-profile", "--headless"]
    if fast:
        cmd.append("--fast")
    samples: list[tuple[float, int]] = []
    started = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stop = threading.Event()

    def sample():
        while not stop.wait(1.0):
            tree = process_tree(proc.pid)
            samples.append((sum(c for _, c, _ in tree), sum(r for _, _, r in tree)))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    rc = proc.wait()
    stop.set()
    elapsed = time.monotonic() - started
    db = sqlite3.connect(os.path.join(data, "database", "database.sqlite"))
    try:
        parsed = db.execute("SELECT COUNT(*) FROM links WHERE status='parsed'").fetchone()[0]
        images = db.execute("SELECT COUNT(*) FROM images WHERE download_status='downloaded'").fetchone()[0]
        size = db.execute("SELECT COALESCE(SUM(file_size),0) FROM images WHERE download_status='downloaded'").fetchone()[0]
        stats = [json.loads(r[0]) for r in db.execute("SELECT stats_json FROM runs WHERE stats_json IS NOT NULL")]
    finally:
        db.close()
    p50 = [s.get("page_seconds_p50") for s in stats if s.get("page_seconds_p50")]
    p95 = [s.get("page_seconds_p95") for s in stats if s.get("page_seconds_p95")]
    return {
        "workers": workers, "profile": "fast" if fast else "default", "rc": rc,
        "pages": parsed, "images": images, "seconds": round(elapsed, 1),
        "pages_per_min": round(parsed / elapsed * 60, 1),
        "images_per_min": round(images / elapsed * 60, 1),
        "mb_per_s": round(size / elapsed / 1e6, 2),
        "page_p50_s": round(sum(p50) / len(p50), 2) if p50 else None,
        "page_p95_s": max(p95) if p95 else None,
        "cpu_mean_pct": round(sum(c for c, _ in samples) / len(samples), 0) if samples else None,
        "cpu_peak_pct": round(max(c for c, _ in samples), 0) if samples else None,
        "rss_peak_mb": round(max(r for _, r in samples) / 1024, 0) if samples else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--pages", type=int, default=6, help="страниц на домен")
    ap.add_argument("--domains", type=int, default=8)
    ap.add_argument("--default-profile", action="store_true",
                    help="ещё и с настройками по умолчанию (человеческий темп), 1 и max воркеров")
    ap.add_argument("--workdir", default=os.path.join(ROOT, ".venv", "tmp", "bench"))
    ap.add_argument("--report", default="")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    results = []
    with FixtureSite() as site:
        for workers in args.workers:
            res = run_case(site, args.workdir, workers, args.pages, args.domains, fast=True)
            results.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
        if args.default_profile:
            for workers in (1, max(args.workers)):
                res = run_case(site, args.workdir, workers, max(1, args.pages // 3), args.domains, fast=False)
                results.append(res)
                print(json.dumps(res, ensure_ascii=False), flush=True)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1)
    print("\n| воркеры | профиль | страниц | картинок | с | стр/мин | карт/мин | МБ/с | p50 стр, с | p95 стр, с | CPU ср/пик % | RSS пик МБ |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['workers']} | {r['profile']} | {r['pages']} | {r['images']} | {r['seconds']} | "
              f"{r['pages_per_min']} | {r['images_per_min']} | {r['mb_per_s']} | {r['page_p50_s']} | "
              f"{r['page_p95_s']} | {r['cpu_mean_pct']}/{r['cpu_peak_pct']} | {r['rss_peak_mb']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
