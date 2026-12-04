"""Post-hoc enrichment pipelines: read NULL fields from SQLite, fill them in.

Схема рассчитана на постепенное обогащение: сначала парсер сохраняет то, что
знает сразу, потом отдельные проходы дописывают остальное. Здесь реализован
проход для phash (и поиск дубликатов по нему) — остальные ML-поля добавляются
по этому же образцу.
"""

from __future__ import annotations

import os

from . import config, imageinfo
from .activity import log as activity_log
from .db import ImageRepository

PHASH_ALGO = imageinfo.PHASH_ALGO


def enrich_phash(
    images: ImageRepository,
    *,
    limit: int = 0,
    batch_size: int = 200,
    verbose: bool = True,
) -> int:
    """Посчитать phash для скачанных файлов, у которых он ещё NULL."""
    if not imageinfo.pillow_available():
        raise RuntimeError("Для расчёта phash нужен Pillow: pip install -r requirements.txt")
    processed = 0
    missing = 0
    # коммитим пачками, а не одной транзакцией на весь проход: WAL не разрастается,
    # а прерванный прогон сохраняет уже посчитанное — следующий продолжит с места обрыва
    batch: list[tuple[int, str]] = []

    def flush_batch() -> None:
        nonlocal processed
        if not batch:
            return
        with images.db.transaction():
            for image_id, value in batch:
                images.update(image_id, phash=value, phash_algo=PHASH_ALGO)
        processed += len(batch)
        batch.clear()

    rows = images.iter_where(
        "phash IS NULL AND download_status = 'downloaded' AND path IS NOT NULL",
        columns="image_id, path",
        batch_size=batch_size,
    )
    for row in rows:
        absolute = os.path.join(config.data_dir(), row["path"])
        if not os.path.isfile(absolute):
            missing += 1
            continue
        with open(absolute, "rb") as f:
            value = imageinfo.dhash(f.read())
        if value is None:
            missing += 1
            continue
        batch.append((int(row["image_id"]), value))
        if len(batch) >= batch_size:
            flush_batch()
        if limit and processed + len(batch) >= limit:
            break
    flush_batch()
    if verbose:
        print(f"[db] phash посчитан: {processed}, пропущено (нет файла/битый): {missing}")
    activity_log(
        "enrich_phash",
        "images",
        f"processed={processed} missing={missing}",
        level="ok",
    )
    return processed


def fill_page_titles(images: ImageRepository, *, verbose: bool = True) -> int:
    """Дописать page_title пустым строкам с той же page_url, где заголовок уже есть."""
    n = images.fill_missing_page_titles()
    if verbose:
        print(f"[db] page_title дописан у {n} строк (из соседей с тем же page_url)")
    activity_log("enrich_title", "images", f"updated={n}", level="ok")
    return n


# Кандидаты в визуальные дубли: только реально лежащие на диске (не deleted/failed — иначе живое
# фото привяжется к удалённому «оригиналу») и не однотонные: dHash 0…0 / f…f дают любые
# сплошные заливки и градиенты, хоть 4410×2481, — это не «одна и та же картинка».
_PHASH_ELIGIBLE_SQL = (
    "phash IS NOT NULL AND duplicate_of IS NULL AND download_status = 'downloaded' "
    "AND REPLACE(phash, '0', '') != '' AND REPLACE(LOWER(phash), 'f', '') != ''"
)
# оригинал группы — самый крупный по площади, при равенстве — самый ранний
_ORIGINAL_ORDER_SQL = "COALESCE(width, 0) * COALESCE(height, 0) DESC, image_id"


def _phash_groups(images: ImageRepository, batch_size: int = 200):
    """Группы с одинаковым phash: (оригинал, копии). Считает SQLite, keyset по phash."""
    last = ""
    while True:
        groups = images.db.query_all(
            f"SELECT phash FROM images WHERE {_PHASH_ELIGIBLE_SQL} AND phash > ? "
            "GROUP BY phash HAVING COUNT(*) > 1 ORDER BY phash LIMIT ?",
            (last, batch_size),
        )
        if not groups:
            return
        for group in groups:
            members = images.db.query_all(
                f"SELECT image_id FROM images WHERE {_PHASH_ELIGIBLE_SQL} AND phash = ? "
                f"ORDER BY {_ORIGINAL_ORDER_SQL}",
                (group["phash"],),
            )
            ids = [int(row["image_id"]) for row in members]
            if len(ids) > 1:
                yield ids[0], ids[1:]
        last = groups[-1]["phash"]


def link_phash_duplicates(
    images: ImageRepository, *, max_distance: int = 0, verbose: bool = True
) -> int:
    """Связать визуально одинаковые картинки через duplicate_of.

    ``max_distance=0`` — только точное совпадение phash: группы считает SQLite
    (GROUP BY по индексу), в память ничего не грузится — работает на миллионах строк.
    Большие значения сравнивают хэши в Python (O(N × число оригиналов)),
    поэтому уместны на выборках, а не на всей базе.

    Берутся только скачанные строки (не deleted) и не однотонные хэши; оригинал группы —
    картинка с наибольшим ``width*height``.
    """
    linked = 0
    if max_distance <= 0:
        for original, duplicates in _phash_groups(images):
            with images.db.transaction():
                for duplicate in duplicates:
                    images.mark_duplicate(duplicate, original, reason="duplicate")
            linked += len(duplicates)
    else:
        originals: list[tuple[int, str]] = []
        pairs: list[tuple[int, int]] = []
        rows = sorted(
            images.iter_where(_PHASH_ELIGIBLE_SQL, columns="image_id, phash, width, height"),
            key=lambda r: (-(int(r["width"] or 0) * int(r["height"] or 0)), int(r["image_id"])),
        )
        for row in rows:
            image_id = int(row["image_id"])
            phash = row["phash"]
            match = next(
                (
                    orig_id
                    for orig_id, orig_hash in originals
                    if (d := imageinfo.hamming_distance(phash, orig_hash)) is not None
                    and d <= max_distance
                ),
                None,
            )
            if match is None:
                originals.append((image_id, phash))
            else:
                pairs.append((image_id, match))
        with images.db.transaction():
            for duplicate, original in pairs:
                images.mark_duplicate(duplicate, original, reason="duplicate")
        linked = len(pairs)
    if verbose:
        print(f"[db] помечено визуальных дубликатов: {linked}")
    activity_log("enrich_dups", "images", f"linked={linked}", level="ok")
    return linked
