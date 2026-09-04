"""Row models and vocabularies for the images table."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# --- словари статусов ------------------------------------------------------
# Значения намеренно строковые: читаются глазами в SQL и расширяются миграцией,
# а не переписыванием численных кодов.

DOWNLOAD_PENDING = "pending"
DOWNLOAD_DOWNLOADING = "downloading"
DOWNLOAD_DOWNLOADED = "downloaded"
# байты пришли, но совпали по sha256 с уже сохранённым файлом: своей копии у этой
# строки нет, path указывает на оригинал
DOWNLOAD_DUPLICATE = "duplicate"
DOWNLOAD_FAILED = "failed"
DOWNLOAD_SKIPPED = "skipped"  # сервер ответил не картинкой — качать нечего
DOWNLOAD_DELETED = "deleted"  # файл убран с диска, метаданные сохранены
DOWNLOAD_STATUSES = (
    DOWNLOAD_PENDING,
    DOWNLOAD_DOWNLOADING,
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_DUPLICATE,
    DOWNLOAD_FAILED,
    DOWNLOAD_SKIPPED,
    DOWNLOAD_DELETED,
)

KEEP_UNKNOWN = "unknown"
KEEP_KEEP = "keep"
KEEP_REVIEW = "review"
KEEP_REJECT = "reject"
KEEP_STATUSES = (KEEP_UNKNOWN, KEEP_KEEP, KEEP_REVIEW, KEEP_REJECT)

# Список открытый: колонка обычный TEXT, новые причины не требуют миграции.
REJECT_REASONS = (
    "duplicate",
    "too_small",
    "bad_quality",
    "not_person",
    "irrelevant",
    "watermark",
    "corrupted",
    "nsfw",
    "run_deleted",
    "other",
)

REVIEWED_BY = ("manual", "model", "rule", "import", "other")

SOURCE_TYPES = ("website", "social", "news", "stock", "forum", "dataset", "other")

# очередь обхода сайта:
# NULL = ещё не брали; parsing = сейчас; failed = вылет; parsed = полный успех
LINK_PARSING = "parsing"
LINK_FAILED = "failed"
LINK_PARSED = "parsed"


def utcnow() -> str:
    """UTC ISO-8601 с секундами: сортируется как строка, читается человеком."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ImageRecord:
    """Одна строка images. Все поля, кроме URL, необязательны.

    Записи живут долго и обогащаются постепенно, поэтому None здесь —
    нормальное состояние «ещё не знаем», а не ошибка.
    """

    source_url: str
    page_url: Optional[str] = None
    source_type: str = "website"
    domain: Optional[str] = None
    page_domain: Optional[str] = None
    image_domain: Optional[str] = None
    page_title: Optional[str] = None
    run_id: Optional[int] = None

    path: Optional[str] = None
    format: Optional[str] = None
    file_size: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    color_mode: Optional[str] = None
    frame_count: Optional[int] = None
    sha256: Optional[str] = None
    phash: Optional[str] = None
    phash_algo: Optional[str] = None
    duplicate_of: Optional[int] = None
    frame_url: Optional[str] = None

    discovered_at: Optional[str] = None
    downloaded_at: Optional[str] = None
    download_status: str = DOWNLOAD_PENDING
    # None = «попытку не считаем»; при апсерте значение прибавляется к накопленному
    download_attempts: Optional[int] = None
    http_status: Optional[int] = None
    error: Optional[str] = None
    etag: Optional[str] = None
    last_modified: Optional[str] = None

    alt_text: Optional[str] = None
    title: Optional[str] = None
    caption: Optional[str] = None

    # None = не трогать: решение о судьбе картинки принимает человек/модель,
    # и повторная встреча URL не должна его сбрасывать в 'unknown'
    keep_status: Optional[str] = None
    reject_reason: Optional[str] = None
    reviewed_at: Optional[str] = None
    reviewed_by: Optional[str] = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        data = asdict(self)
        metadata = data.pop("metadata", None) or None
        if metadata:
            data["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
        return {k: v for k, v in data.items() if v is not None}
