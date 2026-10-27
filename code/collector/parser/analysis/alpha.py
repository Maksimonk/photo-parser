"""Снимки с прозрачностью (удалённым фоном): замер доли прозрачного и досчёт после смены заливки.

Новые картинки меряются на этапе prefilter (``decode.Decoded``). Картинки, разобранные
до миграции 014, меряются здесь (``backfill``): JPEG и прочие без альфы — по заголовку,
без декодирования. У прозрачных снимков анализ шёл на старой заливке (белой), поэтому
``alpha_fill`` ставится ``white`` и ``requeue_stale`` досчитывает их на текущей:

* есть лица — заново атрибуты (все модели, ``Pipeline._attributes`` видит устаревшую
  заливку), поза и качество; рамки и номера лиц не меняются, ручные метки не трогаются;
* лиц не нашли (``no_face``) — заново детекция (лиц нет — терять нечего);
* прочие отбраковки (дубль, мелкая, не читается) — досчитывать нечего, метка обновляется.

Эмбеддинги лиц не пересчитываются: выровненный кроп 112×112 почти без фона.
"""

from __future__ import annotations

import os
from typing import Callable

from ..db.connection import Database
from .decode import (ALPHA_FILL_TAG, LEGACY_FILL_TAG, DecodeError, MissingFileError, decode, dhash_image,
                     measure_alpha, read_bytes)
from .jobs import STAGE_ATTRIBUTES, STAGE_DETECT, STAGE_POSE, STAGE_QUALITY, JobQueue

REASON_NO_FACE = "no_face"  # как pipeline.REASON_NO_FACE (pipeline сам импортирует этот модуль)


def backfill(db: Database, data_dir: str, *, log: Callable[[str], None] = print) -> dict[str, int]:
    """Измерить прозрачность у разобранных картинок, где её ещё не мерили.

    Прозрачные: ``alpha_fill = white`` (анализ шёл на белом) и перцептивный хэш — по
    текущей заливке (почти-дубли новых копий сравниваются с ним).
    """
    rows = db.query_all("SELECT sha256, path FROM analysis_images WHERE decoded = 1 AND alpha_share IS NULL")
    stats = {"measured": 0, "transparent": 0, "unreadable": 0}
    if not rows:
        return stats
    log(f"[*] прозрачность: замер у {len(rows)} картинок, разобранных раньше")
    updates: list[tuple] = []
    for row in rows:
        path = os.path.join(data_dir, row["path"] or "")
        try:
            share, has_alpha = measure_alpha(path)
        except (MissingFileError, DecodeError, OSError):
            stats["unreadable"] += 1  # файл пропал/битый — решит prefilter при следующем разборе
            continue
        phash = None
        if has_alpha:
            stats["transparent"] += 1
            try:
                phash = dhash_image(decode(read_bytes(path)).rgb)
            except (MissingFileError, DecodeError, OSError):
                phash = None
        updates.append((round(share, 4), LEGACY_FILL_TAG if has_alpha else None, phash, row["sha256"]))
        stats["measured"] += 1
    with db.transaction():
        for share, fill, phash, sha in updates:
            db.execute("UPDATE analysis_images SET alpha_share = ?, alpha_fill = ?, phash = COALESCE(?, phash) "
                       "WHERE sha256 = ?", (share, fill, phash, sha))
    return stats


def requeue_stale(db: Database, queue: JobQueue) -> dict[str, int]:
    """Прозрачные снимки, разобранные на другой заливке, — в очередь на досчёт (без своей транзакции)."""
    rows = db.query_all(
        "SELECT a.sha256, a.status, a.reject_reason, (SELECT COUNT(*) FROM faces f WHERE f.sha256 = a.sha256) AS n "
        "FROM analysis_images a WHERE a.alpha_fill IS NOT NULL AND a.alpha_fill != ?", (ALPHA_FILL_TAG,))
    stats = {"faces": 0, "redetect": 0, "nothing": 0}
    for row in rows:
        sha = row["sha256"]
        if int(row["n"] or 0):
            # метку обновит этап атрибутов, когда пересчитает модели
            for stage in (STAGE_ATTRIBUTES, STAGE_POSE, STAGE_QUALITY):
                queue.requeue_one(sha, stage)
            stats["faces"] += 1
        elif row["reject_reason"] == REASON_NO_FACE:
            db.execute("UPDATE analysis_images SET status = 'pending', reject_reason = NULL, alpha_fill = ? "
                       "WHERE sha256 = ?", (ALPHA_FILL_TAG, sha))
            queue.requeue_one(sha, STAGE_DETECT)
            stats["redetect"] += 1
        else:
            db.execute("UPDATE analysis_images SET alpha_fill = ? WHERE sha256 = ?", (ALPHA_FILL_TAG, sha))
            stats["nothing"] += 1
    return stats


def is_stale(fill: object) -> bool:
    """Анализ этой картинки шёл на другой заливке прозрачности."""
    return fill is not None and fill != ALPHA_FILL_TAG
