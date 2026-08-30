"""CLI: python main.py --url URL [--headed/--headless]"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone

from parser.browser import capture_page_images
from parser.storage import ImageStore


def main() -> int:
    ap = argparse.ArgumentParser(
        description="MVP: забрать все image-ресурсы страницы (как в Sources/Network)"
    )
    ap.add_argument("--url", required=True, help="URL страницы")
    ap.add_argument(
        "--out",
        default="",
        help="Каталог результата (по умолчанию data/run_YYYYMMDD_HHMMSS)",
    )
    headed = ap.add_mutually_exclusive_group()
    headed.add_argument(
        "--headed",
        dest="headed",
        action="store_true",
        default=True,
        help="Показать окно браузера (по умолчанию)",
    )
    headed.add_argument(
        "--headless",
        dest="headed",
        action="store_false",
        help="Без GUI (для сервера)",
    )
    ap.add_argument("--no-scroll", action="store_true", help="Не скроллить страницу")
    ap.add_argument("--wait-ms", type=int, default=3000, help="Пауза после скролла, мс")
    ap.add_argument(
        "--slow-mo",
        type=int,
        default=0,
        help="Замедление действий Playwright в мс (только с --headed)",
    )
    args = ap.parse_args()

    out = args.out or os.path.join(
        "data",
        "run_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
    )
    store = ImageStore(out)
    capture = capture_page_images(
        args.url,
        store,
        headed=args.headed,
        scroll=not args.no_scroll,
        wait_ms=args.wait_ms,
        slow_mo=args.slow_mo,
    )
    manifest = store.write_manifest()
    print(
        f"[+] Сохранено картинок: {len(store.saved)} "
        f"(дубликаты: {store.skipped_duplicates}, пустые: {store.skipped_empty}, "
        f"ошибки capture: {capture.errors})"
    )
    print(f"[+] Манифест: {manifest}")
    print(f"[+] Каталог: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
