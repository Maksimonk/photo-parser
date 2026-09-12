"""Save captured image bytes with sha256 dedup into the global library.

Файлы лежат в ``raw_all``, метаданные — в SQLite (см. parser/db).
БД необязательна: без репозитория класс пишет только файлы.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from . import clock, config, imageinfo, urls
from .activity import log as activity_log
from .db import (
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_DUPLICATE,
    ImageRecord,
    ImageRepository,
    RunRepository,
)
from .filters import ext_for, is_svg, is_tiny_beacon

NUM_WIDTH = 20
DEFAULT_BATCH_SIZE = 1

# digits + optional legacy ``_raw`` + extension
_PHOTO_NAME_RE = re.compile(r"^(\d+)(?:_raw)?\.[^.]+$")


@dataclass
class CapturedImage:
    image_id: str
    path: str
    global_path: str
    url: str
    page_url: str
    content_type: str
    status: int
    size_bytes: int
    sha256: str
    width: Optional[int] = None
    height: Optional[int] = None
    format: Optional[str] = None
    run_no: Optional[int] = None
    db_id: Optional[int] = None
    frame_url: Optional[str] = None


@dataclass
class _Original:
    """Уже сохранённый файл, на который будет ссылаться дубликат.

    Приходит либо из БД (тогда известен ``image_id``), либо из этого же прогона
    (тогда id появляется после ``flush``; при batch_size=1 это сразу после add).
    """

    path: str  # относительный путь внутри датасета
    source_url: str
    format: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    image_id: Optional[int] = None
    item: Optional[CapturedImage] = None

    @classmethod
    def from_item(cls, item: CapturedImage) -> "_Original":
        return cls(
            path=config.relative_to_dataset(item.global_path),
            source_url=item.url,
            format=item.format,
            width=item.width,
            height=item.height,
            item=item,
        )

    @classmethod
    def from_row(cls, row: Any) -> "_Original":
        return cls(
            path=row["path"],
            source_url=row["source_url"],
            format=row["format"],
            width=row["width"],
            height=row["height"],
            image_id=int(row["image_id"]),
        )


@dataclass
class _Pending:
    """Строка, ожидающая записи в БД."""

    record: ImageRecord
    item: Optional[CapturedImage] = None
    # оригинал из текущего прогона: его image_id известен только после flush
    duplicate_of_item: Optional[CapturedImage] = None


def _max_number(directory: str, pattern: re.Pattern[str], dirs_only: bool = False) -> int:
    """Largest number captured by ``pattern`` among entries of ``directory`` (0 if none)."""
    if not os.path.isdir(directory):
        return 0
    highest = 0
    for name in os.listdir(directory):
        m = pattern.match(name)
        if not m:
            continue
        if dirs_only and not os.path.isdir(os.path.join(directory, name)):
            continue
        highest = max(highest, int(m.group(1)))
    return highest


def next_image_number(all_dir: Optional[str] = None) -> int:
    """Next global photo number: max existing + 1, gaps are never reused."""
    return _max_number(all_dir or config.raw_all_dir(), _PHOTO_NAME_RE) + 1


def next_run_number(runs: Optional[RunRepository] = None) -> int:
    """Следующий run_id: MAX из таблицы runs + 1. Папок прогона больше нет."""
    if runs is None:
        return 1
    return runs.max_run_id() + 1


def _atomic_write(path: str, body: bytes) -> None:
    """Пишем во временный файл и переименовываем: обрыв не оставляет обрезанный JPEG."""
    tmp = f"{path}.tmp"
    directory = os.path.dirname(path) or "."
    try:
        with open(tmp, "wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dirfd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    except Exception:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


class ImageStore:
    def __init__(
        self,
        all_dir: Optional[str] = None,
        run_no: Optional[int] = None,
        *,
        images: Optional[ImageRepository] = None,
        source_type: str = "website",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        self.all_dir = all_dir or config.raw_all_dir()
        self.run_no = run_no
        self.images = images
        self.source_type = source_type
        self.batch_size = max(1, batch_size)
        self.page_title: Optional[str] = None
        os.makedirs(self.all_dir, exist_ok=True)
        self.known_sha: dict[str, _Original] = {}
        self.saved: list[CapturedImage] = []
        self.skipped_duplicates = 0
        self.skipped_empty = 0
        self.skipped_trackers = 0
        self.skipped_svg = 0
        self.recorded_failures = 0
        self.started_at = clock.stamp()
        self._counter = next_image_number(self.all_dir) - 1
        self._pending: list[_Pending] = []
        if self.images is not None and self.run_no is not None:
            RunRepository(self.images.db).ensure(
                self.run_no,
                all_dir=self.all_dir,
                started_at=self.started_at,
            )

    # --- запись картинок -----------------------------------------------------

    def add(
        self,
        *,
        body: bytes,
        url: str,
        page_url: str,
        content_type: str,
        status: int,
        frame_url: Optional[str] = None,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
    ) -> Optional[CapturedImage]:
        if not body:
            self.skipped_empty += 1
            activity_log("image_skip_empty", url, f"page={page_url}")
            return None
        if self._skip_svg(url, content_type):
            activity_log("image_skip_svg", url, f"page={page_url}")
            return None
        info = imageinfo.probe(body)
        if self._skip_svg(url, content_type, info.format):
            activity_log("image_skip_svg", url, f"page={page_url} format={info.format}")
            return None
        if is_tiny_beacon(info.width, info.height):
            self.skipped_trackers += 1
            activity_log(
                "image_skip_tracker",
                url,
                f"page={page_url} {info.width}x{info.height}",
            )
            return None
        digest = hashlib.sha256(body).hexdigest()
        original = self.known_sha.get(digest) or self._known_copy(digest, url)
        if original is not None:
            # тот же файл уже есть на диске: второй копии не создаём,
            # но URL сохраняем отдельной строкой со ссылкой на оригинал
            self.skipped_duplicates += 1
            self.known_sha[digest] = original
            self._queue_duplicate(
                original,
                body=body,
                url=url,
                page_url=page_url,
                digest=digest,
                frame_url=frame_url,
            )
            activity_log(
                "image_duplicate",
                url,
                f"page={page_url} sha256={digest[:12]} path={original.path}",
                level="ok",
            )
            return None

        self._counter += 1
        image_id = f"{self._counter:0{NUM_WIDTH}d}"
        ext = ext_for(content_type, url) if not info.format else f".{info.format}"
        if ext == ".jpeg":
            ext = ".jpg"
        filename = f"{image_id}{ext}"
        global_path = os.path.join(self.all_dir, filename)
        _atomic_write(global_path, body)
        item = CapturedImage(
            image_id=image_id,
            path=global_path,
            global_path=global_path,
            url=url,
            page_url=page_url,
            content_type=content_type or "",
            status=status,
            size_bytes=len(body),
            sha256=digest,
            width=info.width,
            height=info.height,
            format=info.format,
            run_no=self.run_no,
            frame_url=frame_url,
        )
        self.saved.append(item)
        self.known_sha[digest] = _Original.from_item(item)
        self._queue(
            ImageRecord(
                source_url=url,
                page_url=page_url,
                page_title=self.page_title,
                source_type=self.source_type,
                run_id=self.run_no,
                path=config.relative_to_dataset(global_path),
                format=info.format,
                file_size=len(body),
                width=info.width,
                height=info.height,
                color_mode=info.color_mode,
                frame_count=info.frame_count,
                sha256=digest,
                frame_url=frame_url,
                downloaded_at=None,
                download_status=DOWNLOAD_DOWNLOADED,
                download_attempts=1,
                http_status=status,
                etag=etag,
                last_modified=last_modified,
            ),
            item,
        )
        activity_log(
            "image_saved",
            url,
            f"file={filename} {info.width}x{info.height} size={len(body)} page={page_url}",
            level="ok",
        )
        return item

    def record_failure(
        self,
        *,
        url: str,
        page_url: str,
        http_status: Optional[int] = None,
        error: Optional[str] = None,
        status: str = "failed",
    ) -> None:
        """Неудачная попытка тоже попадает в БД: URL остаётся в истории.

        Запись сразу коммитится при batch_size=1 (по умолчанию): обрыв прогона
        не теряет уже пойманные URL. Больший batch_size — пачка в одной транзакции.
        """
        if self._skip_svg(url):
            return
        if self.images is None:
            return
        self._queue(
            ImageRecord(
                source_url=url,
                page_url=page_url,
                page_title=self.page_title,
                source_type=self.source_type,
                run_id=self.run_no,
                http_status=http_status,
                error=error[:500] if error else None,
                download_status=status,
                download_attempts=1,
            ),
            None,
        )
        self.recorded_failures += 1
        activity_log(
            "image_fail",
            url,
            f"http={http_status} {error or status} page={page_url}",
            level="warn",
        )

    def set_page_title(self, title: Optional[str], *, page_url: Optional[str] = None) -> None:
        """Заголовок часто появляется после первых image-ответов: дописываем в буфер и БД."""
        title = (title or "").strip() or None
        self.page_title = title
        if not title:
            return
        for pending in self._pending:
            if pending.record.page_title:
                continue
            if page_url and pending.record.page_url != page_url:
                continue
            pending.record.page_title = title
        if self.images is not None and page_url:
            self.images.fill_page_title_for_url(page_url, title)

    def apply_dom_meta(self, meta_by_url: dict[str, dict[str, Any]]) -> int:
        """Дописать alt/title/caption, собранные из DOM, к записям в БД."""
        if self.images is None or not meta_by_url:
            return 0
        self.flush()
        return self.images.update_dom_meta(meta_by_url)

    # --- буферизация записи в БД --------------------------------------------

    def _skip_svg(
        self, url: str, content_type: str = "", fmt: Optional[str] = None
    ) -> bool:
        """Вектор не фото: ни файл, ни строка в images."""
        if fmt == "svg" or is_svg(url, content_type):
            self.skipped_svg += 1
            return True
        return False

    def _queue(
        self,
        record: ImageRecord,
        item: Optional[CapturedImage],
        duplicate_of_item: Optional[CapturedImage] = None,
    ) -> None:
        if self.images is None:
            return
        # даже failed/skipped/duplicate — в images не пишем
        if record.format == "svg" or is_svg(record.source_url):
            return
        if record.download_status == DOWNLOAD_DOWNLOADED:
            record.downloaded_at = record.downloaded_at or self._now()
        self._pending.append(_Pending(record, item, duplicate_of_item))
        if len(self._pending) >= self.batch_size:
            self.flush()

    def _queue_duplicate(
        self,
        original: _Original,
        *,
        body: bytes,
        url: str,
        page_url: str,
        digest: str,
        frame_url: Optional[str],
    ) -> None:
        if self.images is None:
            return
        if urls.url_key(url) == urls.url_key(original.source_url):
            # тот же самый URL, а не второй адрес того же файла: строка уже есть,
            # и переписывать её как дубликат саму на себя нельзя
            return
        record = ImageRecord(
            source_url=url,
            page_url=page_url,
            page_title=self.page_title,
            source_type=self.source_type,
            run_id=self.run_no,
            path=original.path,
            format=original.format,
            file_size=len(body),
            width=original.width,
            height=original.height,
            sha256=digest,
            frame_url=frame_url,
            # своей копии файла нет: path ведёт на оригинал, downloaded_at пуст
            download_status=DOWNLOAD_DUPLICATE,
            download_attempts=1,
        )
        if original.image_id is not None:
            record.duplicate_of = self.images.resolve_original(original.image_id)
            self._queue(record, None)
        else:
            # оригинал ещё не в БД — ссылку доставим в flush, когда получим его id
            self._queue(record, None, duplicate_of_item=original.item)

    def flush(self) -> int:
        """Слить накопленные строки одной транзакцией."""
        if self.images is None or not self._pending:
            return 0
        batch = self._pending
        self._pending = []
        try:
            ids = self.images.save_many([pending.record for pending in batch])
            links: list[tuple[int, int]] = []
            for image_id, pending in zip(ids, batch):
                if pending.item is not None:
                    pending.item.db_id = image_id
                original = pending.duplicate_of_item
                if original is not None and original.db_id is not None:
                    links.append((image_id, original.db_id))
            if links:
                with self.images.db.transaction():
                    for duplicate_id, original_id in links:
                        self.images.mark_duplicate(duplicate_id, original_id)
            self._sync_run_progress()
            return len(ids)
        except Exception:
            # диск/БД отказали: вернём пачку в очередь — close() или следующий
            # flush попробуют ещё раз, а не молча потеряют метаданные
            self._pending = batch + self._pending
            raise

    def _sync_run_progress(self) -> None:
        """Чтобы дашборд видел saved/дубли до конца прогона, а не только после finish."""
        if self.images is None or self.run_no is None:
            return
        RunRepository(self.images.db).update_progress(
            self.run_no,
            saved=len(self.saved),
            skipped_duplicates=self.skipped_duplicates,
            skipped_empty=self.skipped_empty,
            capture_errors=self.recorded_failures,
        )

    def close(self) -> None:
        self.flush()

    def write_manifest(self) -> None:
        """Совместимость: раньше писал manifest.jsonl. Теперь только flush в БД."""
        self.flush()

    def _known_copy(self, digest: str, url: str) -> Optional[_Original]:
        """Строка с тем же sha256, файл которой ещё лежит на диске."""
        if self.images is None:
            return None
        found = [
            row
            for row in self.images.find_stored_by_sha256(digest)
            if os.path.isfile(os.path.join(config.data_dir(), row["path"]))
        ]
        if not found:
            return None
        key = urls.url_key(url)
        # если среди них есть строка этого же URL — берём её: тогда это повторная
        # встреча того же адреса, а не второй адрес того же файла
        for row in found:
            if row["source_url_key"] == key:
                return _Original.from_row(row)
        return _Original.from_row(found[0])

    @staticmethod
    def _now() -> str:
        return clock.stamp()
