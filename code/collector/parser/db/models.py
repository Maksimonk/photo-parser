"""Row models and vocabularies for the images table."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from ..clock import stamp as utcnow  # noqa: F401 — реэкспорт для repository и db/__init__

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

# очередь обхода сайта:
# NULL = ещё не брали; parsing = сейчас; failed = вылет;
# parsed = полный успех; blocked = пропуск по списку запретов;
# popup_closed = всплывающая вкладка, не парсим
LINK_PARSING = "parsing"
LINK_FAILED = "failed"
LINK_PARSED = "parsed"
LINK_BLOCKED = "blocked"
LINK_POPUP_CLOSED = "popup_closed"
# капча/антибот: повтор не раньше next_retry_at (бэкофф домена)
LINK_CAPTCHA = "captcha"
# 404/410: страницы нет, повторять бессмысленно
LINK_GONE = "gone"
# исчерпаны попытки подряд (страница роняет браузер / стабильно падает)
LINK_DEAD = "dead"
# запрещено robots.txt
LINK_ROBOTS = "robots"
# в очередь попадают: NULL, просроченная аренда parsing, failed/captcha с наступившим сроком
LINK_RETRYABLE = ("failed", LINK_CAPTCHA)
DEFAULT_MAX_ATTEMPTS = 3


# сведения о картинке, которые пишутся, но не ищутся и не фильтруются: лежат в images.metadata_json
# под теми же ключами (своих колонок у них нет с миграции 005, D-067)
METADATA_FIELDS = ("color_mode", "frame_url", "etag", "last_modified")


@dataclass
class ImageRecord:
    """Одна строка images. Все поля, кроме URL, необязательны.

    Записи живут долго и обогащаются постепенно, поэтому None здесь —
    нормальное состояние «ещё не знаем», а не ошибка.
    """

    source_url: str
    page_url: Optional[str] = None
    source_type: str = "website"
    domain: Optional[str] = None  # None — домен страницы (нет страницы — домен картинки)
    page_title: Optional[str] = None
    run_id: Optional[int] = None

    path: Optional[str] = None
    format: Optional[str] = None
    file_size: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    color_mode: Optional[str] = None  # → metadata_json
    sha256: Optional[str] = None
    phash: Optional[str] = None
    phash_algo: Optional[str] = None
    duplicate_of: Optional[int] = None
    frame_url: Optional[str] = None  # → metadata_json

    downloaded_at: Optional[str] = None
    download_status: str = DOWNLOAD_PENDING
    # None = «попытку не считаем»; при апсерте значение прибавляется к накопленному
    download_attempts: Optional[int] = None
    http_status: Optional[int] = None
    error: Optional[str] = None
    etag: Optional[str] = None  # → metadata_json
    last_modified: Optional[str] = None  # → metadata_json

    alt_text: Optional[str] = None
    title: Optional[str] = None
    caption: Optional[str] = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        data = asdict(self)
        metadata = dict(data.pop("metadata", None) or {})
        for key in METADATA_FIELDS:
            value = data.pop(key)
            if value is not None:
                metadata[key] = value
        if metadata:
            data["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
        return {k: v for k, v in data.items() if v is not None}
