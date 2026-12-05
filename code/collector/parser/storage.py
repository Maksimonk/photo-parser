"""Запись пойманных картинок: проверка, хранение, строка в SQLite.

Файлы лежат в ``raw_all`` плоско, по номеру фото (D-096): ``raw_all/<image_id>.<ext>``.
Номер появляется только при записи строки, поэтому байты сначала ложатся во временную
папку по содержимому — ``raw_all/.incoming/<sha256>.<ext>``:

* повторная запись тех же байтов идемпотентна (файл уже есть — не пишем);
* два процесса не могут затереть чужой файл: номер выдаёт SQLite внутри транзакции;
* файл, записанный перед ``kill -9`` до коммита строки, при следующей встрече
  тех же байтов просто «усыновляется», а не дублируется второй копией.

Порядок записи: временный файл → fsync → атомарный rename в ``.incoming`` → одна транзакция
SQLite (реестр ``image_files`` + строка ``images`` + переименование в ``<image_id>.<ext>`` +
связь дубликата + вхождение на странице). Транзакция не прошла — файл возвращается в
``.incoming``. Обрыв в любой точке оставляет либо ничего, либо целый файл без строки (его
подберёт следующая встреча или ``sweep``).

Старые раскладки (``ab/cd/<sha256>``, 20-значные имена) продолжают работать: в БД хранится
путь; ``python -m scraper renumber-files`` переводит их на номера.
БД необязательна: без репозитория класс пишет только файлы (``raw_all/<sha256>.<ext>``).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

from . import clock, config, imageinfo, urls
from .activity import log as activity_log
from .db import (
    DOWNLOAD_DOWNLOADED,
    DOWNLOAD_DUPLICATE,
    DatabaseError,
    ImageRecord,
    ImageRepository,
    RunRepository,
)
from .db.connection import is_transient_db_error
from .filters import ext_for, is_svg
from .outcomes import CrawlInterrupted

DEFAULT_BATCH_SIZE = 1
# минимальная сторона по умолчанию для класса: только пиксели-трекеры 1×N.
# CLI и settings.json ставят своё значение (min_image_side, по умолчанию 32).
DEFAULT_MIN_SIDE = 2
# столько sha256 держим в памяти; дальше — поиск в БД (лишь чуть медленнее)
KNOWN_SHA_CACHE = 50_000


class StorageFatal(CrawlInterrupted):
    """Запись невозможна (диск полон, ошибка ввода-вывода, БД недоступна).

    Это не ошибка страницы: прогон нужно остановить, страницу не помечать ``parsed``.
    """

    stop_reason = "storage_fatal"


_FATAL_ERRNOS = {errno.ENOSPC, errno.EIO, errno.EROFS, errno.EDQUOT}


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
    phash: Optional[str] = None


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
    """Строка, ожидающая записи в БД (вместе с файлом и вхождением — одной транзакцией)."""

    record: ImageRecord
    item: Optional[CapturedImage] = None
    # оригинал из текущего прогона: его image_id известен только после flush
    duplicate_of_item: Optional[CapturedImage] = None
    file_row: Optional[dict[str, Any]] = None
    occurrence_page: Optional[str] = None


def configured_min_image_size() -> tuple[int, int]:
    """(ширина, высота) — меньше по ЛЮБОЙ стороне фото не сохраняется: settings.json
    (min_image_width / min_image_height), иначе значение по умолчанию (settings.default_min_image_size)."""
    from .settings import default_min_image_size, load_settings

    width, height = default_min_image_size()
    try:
        conf = load_settings()
        if conf.min_image_width is not None:
            width = int(conf.min_image_width)
        if conf.min_image_height is not None:
            height = int(conf.min_image_height)
    except Exception:  # noqa: BLE001 — битый settings.json: порог по умолчанию, а не падение сбора
        pass
    return max(0, width), max(0, height)


def next_run_number(runs: Optional[RunRepository] = None) -> int:
    """Следующий run_id: MAX из таблицы runs + 1. Папок прогона больше нет."""
    if runs is None:
        return 1
    return runs.max_run_id() + 1


INCOMING_DIRNAME = ".incoming"


def incoming_path(all_dir: str, digest: str, ext: str) -> str:
    """Временное место байтов до номера: ``raw_all/.incoming/<sha256>.<ext>``."""
    return os.path.join(all_dir, INCOMING_DIRNAME, f"{digest}{ext}")


def is_incoming(rel_or_abs: str) -> bool:
    return os.path.basename(os.path.dirname(rel_or_abs)) == INCOMING_DIRNAME


def numbered_path(all_dir: str, image_id: int, ext: str) -> str:
    """``raw_all/<image_id>.<ext>``; имя занято (тот же адрес отдал новые байты, старые
    ещё нужны своим ссылкам) — ``<image_id>_2.<ext>``, ``_3``…"""
    path = os.path.join(all_dir, f"{int(image_id)}{ext}")
    n = 2
    while os.path.lexists(path):
        path = os.path.join(all_dir, f"{int(image_id)}_{n}{ext}")
        n += 1
    return path


def _fsync_dir(directory: str) -> None:
    try:
        dirfd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dirfd)
    except OSError:
        pass
    finally:
        os.close(dirfd)


def _atomic_write(path: str, body: bytes) -> None:
    """Временный файл (уникальное имя) → fsync → rename → fsync каталога.

    Обрыв не оставляет обрезанный файл под финальным именем. Имя временного
    файла уникально, поэтому два процесса не пишут в один ``.tmp``.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(directory)
    except Exception:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def _same_bytes(path: str, other: str, digest: str) -> bool:
    """Файл ``path`` — те же байты (размер и sha256), что ``other``/``digest``."""
    try:
        if os.path.getsize(path) != os.path.getsize(other):
            return False
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest() == digest
    except OSError:
        return False


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _is_fatal(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno in _FATAL_ERRNOS


DOM_META_CACHE = 20_000  # подписей в памяти (последние страницы)
SAVED_TAIL = 2_000  # сохранённых картинок в памяти (для отчётов/тестов), счёт — полный


class _SavedLog:
    """``len()`` — всего сохранено за процесс; перебор — последние ``SAVED_TAIL`` картинок."""

    def __init__(self, tail: int = SAVED_TAIL):
        from collections import deque

        self._items: "deque[CapturedImage]" = deque(maxlen=tail)
        self._count = 0

    def append(self, item: CapturedImage) -> None:
        self._items.append(item)
        self._count += 1

    def __len__(self) -> int:
        return self._count

    def __iter__(self):
        return iter(list(self._items))

    def __getitem__(self, index):
        return list(self._items)[index]

    def __bool__(self) -> bool:
        return self._count > 0


class ImageStore:
    def __init__(
        self,
        all_dir: Optional[str] = None,
        run_no: Optional[int] = None,
        *,
        images: Optional[ImageRepository] = None,
        source_type: str = "website",
        batch_size: int = DEFAULT_BATCH_SIZE,
        min_side: int = DEFAULT_MIN_SIDE,
        max_bytes: int = imageinfo.DEFAULT_MAX_BYTES,
        min_width: Optional[int] = None,
        min_height: Optional[int] = None,
    ):
        self.all_dir = all_dir or config.raw_all_dir()
        self.run_no = run_no
        self.images = images
        self.source_type = source_type
        self.batch_size = max(1, batch_size)
        self.min_side = max(0, int(min_side))
        self.max_bytes = max(0, int(max_bytes))
        # фото меньше этой ширины / высоты не сохраняется (0 — не проверять); прогон ставит из настроек
        # не задано — порог из настроек (min_image_width / min_image_height, по умолчанию 300 × 300): так
        # его получают все пути сохранения, а не только прогон, который передал порог явно
        if min_width is None or min_height is None:
            conf_w, conf_h = configured_min_image_size()
            min_width = conf_w if min_width is None else min_width
            min_height = conf_h if min_height is None else min_height
        self.min_width = max(0, int(min_width or 0))
        self.min_height = max(0, int(min_height or 0))
        self.page_title: Optional[str] = None
        # заголовок — свой у каждой страницы: картинки прошлой страницы докачиваются,
        # когда браузер уже на следующей, и брать «текущий» заголовок им нельзя
        self._titles: dict[str, str] = {}
        os.makedirs(self.all_dir, exist_ok=True)
        self.known_sha: "OrderedDict[str, _Original]" = OrderedDict()
        # подписи со страниц (alt/title/подпись/контекст) по ключу URL и по ключу без
        # параметров: крупный вариант из srcset часто докачивается позже разбора DOM —
        # подпись прикрепляется в момент сохранения (None — несколько картинок, не угадать)
        self._dom_meta: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        self._dom_meta_loose: "OrderedDict[str, Optional[dict[str, Any]]]" = OrderedDict()
        # счётчик сохранённых (len) + последние SAVED_TAIL картинок: раньше список рос до конца
        # процесса, а нужен почти всегда только len() — на долгих прогонах сервера это память
        self.saved = _SavedLog()
        self.skipped_duplicates = 0
        # из них (D-128): то же фото сайта другим размером/сжатием; адрес уже в базе — тело не читали
        self.skipped_near_duplicates = 0
        self.skipped_known_urls = 0
        # своё соединение только для чтения: «адрес уже сохранён?» спрашивает обработчик ответов браузера,
        # и он не должен ждать замка записи (писатель может ждать базу, занятую другими вкладками)
        self._ro_conn: Any = None
        self._ro_lock = threading.Lock()
        self._known_urls: "OrderedDict[str, int]" = OrderedDict()
        self.skipped_empty = 0
        self.skipped_trackers = 0
        self.skipped_svg = 0
        self.skipped_small = 0
        self.skipped_invalid = 0
        self.recorded_failures = 0
        self.bytes_saved = 0
        # первая фатальная ошибка записи: обработчик ответов не может бросить
        # исключение в обход Playwright, поэтому обход проверяет этот флаг
        self.fatal_error: Optional[StorageFatal] = None
        # причина последнего отказа add() (для очереди загрузок): too_small, not_an_image… — своя у
        # каждого потока (свойство last_reject): add зовут потоки загрузчика и обработчик браузера
        self._tls = threading.local()
        self.started_at = clock.stamp()
        self._pending: list[_Pending] = []
        # обработчик ответов Playwright и загрузчик могут звать add из разных потоков
        self._lock = threading.RLock()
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
        record_rejects: bool = True,
    ) -> Optional[CapturedImage]:
        """Сохранить байты ответа. ``record_rejects=False`` — для спекулятивных URL
        (догадки «оригинала»): не-картинка не оставляет строку в images.

        Проверка байтов (декодирование PIL) и sha256 — вне замка: потоки загрузчика и
        обработчик ответов браузера больше не ждут друг друга на чистых вычислениях. Под замком —
        кэш sha, файл и строка. Причина отказа — ``last_reject`` своего потока."""
        self.last_reject = None
        try:
            checked = self._check(body=body, url=url, page_url=page_url, content_type=content_type)
            with self._lock:
                if checked is None:
                    return None
                verdict, digest = checked
                if not verdict.ok:
                    self.last_reject = verdict.reason
                    self._reject(verdict, url=url, page_url=page_url, status=status,
                                 content_type=content_type, record=record_rejects)
                    return None
                return self._add(
                    body=body, url=url, page_url=page_url, content_type=content_type,
                    status=status, frame_url=frame_url, etag=etag, last_modified=last_modified,
                    verdict=verdict, digest=digest,
                )
        except StorageFatal:
            raise
        except (OSError, DatabaseError) as exc:
            if is_transient_db_error(exc):
                # «база занята» дольше busy_timeout — проходит сама: эта картинка — ошибка
                # capture, а не остановка всей вкладки (D-101)
                raise
            if isinstance(exc, DatabaseError) or _is_fatal(exc):
                fatal = StorageFatal(f"{type(exc).__name__}: {exc}")
                self.fatal_error = self.fatal_error or fatal
                raise fatal from exc
            raise

    @property
    def last_reject(self) -> Optional[str]:
        """Причина последнего отказа ``add()`` в ЭТОМ потоке (too_small, not_an_image, svg…)."""
        return getattr(self._tls, "reject", None)

    @last_reject.setter
    def last_reject(self, value: Optional[str]) -> None:
        self._tls.reject = value

    def _check(self, *, body: bytes, url: str, page_url: str, content_type: str):
        """Чистая часть add (без замка): None — пустое тело или вектор; иначе (вердикт, sha256)."""
        if not body:
            with self._lock:
                self.skipped_empty += 1
            self.last_reject = "empty_body"
            activity_log("image_skip_empty", url, f"page={page_url}")
            return None
        if is_svg(url, content_type):
            with self._lock:
                self.skipped_svg += 1
            self.last_reject = "svg"
            activity_log("image_skip_svg", url, f"page={page_url}")
            return None
        verdict = imageinfo.validate(body, min_side=self.min_side, max_bytes=self.max_bytes,
                                     min_width=self.min_width, min_height=self.min_height)
        if not verdict.ok:
            return verdict, None
        return verdict, hashlib.sha256(body).hexdigest()

    def _add(
        self,
        *,
        body: bytes,
        url: str,
        page_url: str,
        content_type: str,
        status: int,
        frame_url: Optional[str],
        etag: Optional[str],
        last_modified: Optional[str],
        verdict: imageinfo.Verdict,
        digest: str,
    ) -> Optional[CapturedImage]:
        """Проверенные байты → файл и строка (под ``self._lock``)."""
        info = verdict.info
        original = self._known(digest) or self._known_copy(digest, url)
        if original is None:
            # D-128: то же фото этого сайта другим размером / сжатием — дополнительно к sha256
            near = self._near_duplicate(body=body, url=url, page_url=page_url, info=info, phash=verdict.phash)
            if near is not None and near.new_not_larger:
                self.skipped_duplicates += 1
                self.skipped_near_duplicates += 1
                self._queue_near_duplicate(near, body=body, url=url, page_url=page_url, digest=digest,
                                           frame_url=frame_url, phash=verdict.phash, info=info)
                activity_log(
                    "image_near_duplicate",
                    url,
                    f"page={page_url} of={int(near.row['image_id'])} dhash_bits={near.distance} "
                    f"diff={near.mean_diff:.1f} own={info.width}x{info.height} "
                    f"kept={near.row['width']}x{near.row['height']}",
                    level="ok",
                )
                return None
        if original is not None:
            # тот же файл уже есть на диске: второй копии не создаём,
            # но URL сохраняем отдельной строкой со ссылкой на оригинал
            self.skipped_duplicates += 1
            self._remember(digest, original)
            self._queue_duplicate(
                original,
                body=body,
                url=url,
                page_url=page_url,
                digest=digest,
                frame_url=frame_url,
                phash=verdict.phash,
                exif=info.exif,
            )
            activity_log(
                "image_duplicate",
                url,
                f"page={page_url} sha256={digest[:12]} path={original.path}",
                level="ok",
            )
            return None

        ext = imageinfo.ext_for_format(info.format) or ext_for(content_type, url)
        global_path = self._file_location(digest, ext)
        if not (os.path.isfile(global_path) and os.path.getsize(global_path) == len(body)):
            _atomic_write(global_path, body)
        rel_path = config.relative_to_dataset(global_path)
        item = CapturedImage(
            image_id=digest[:20],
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
            phash=verdict.phash,
        )
        self.saved.append(item)
        self.bytes_saved += len(body)
        self._remember(digest, _Original.from_item(item))
        self._queue(
            ImageRecord(
                source_url=url,
                page_url=page_url,
                page_title=self.title_for(page_url),
                source_type=self.source_type,
                run_id=self.run_no,
                path=rel_path,
                format=info.format,
                file_size=len(body),
                width=info.width,
                height=info.height,
                color_mode=info.color_mode,
                sha256=digest,
                phash=verdict.phash,
                phash_algo=imageinfo.PHASH_ALGO if verdict.phash else None,
                frame_url=frame_url,
                downloaded_at=None,
                download_status=DOWNLOAD_DOWNLOADED,
                download_attempts=1,
                http_status=status,
                etag=etag,
                last_modified=last_modified,
                **self._meta_fields(url, info.exif),
            ),
            item,
            file_row=dict(
                sha256=digest,
                path=rel_path,
                file_size=len(body),
                width=info.width,
                height=info.height,
                format=info.format,
                phash=verdict.phash,
                phash_algo=imageinfo.PHASH_ALGO if verdict.phash else None,
            ),
            occurrence_page=page_url,
        )
        activity_log(
            "image_saved",
            url,
            f"file={os.path.basename(item.global_path)} {info.width}x{info.height} "
            f"size={len(body)} page={page_url}",
            level="ok",
        )
        return item

    def _reject(
        self,
        verdict: imageinfo.Verdict,
        *,
        url: str,
        page_url: str,
        status: int,
        content_type: str,
        record: bool = True,
    ) -> None:
        """Ответ не стал файлом. Строку в images заводим только для «не картинки»
        и битых файлов — трекеры, иконки и пустые тела в историю не пишем."""
        reason = verdict.reason or "invalid"
        if reason == "empty_body":
            self.skipped_empty += 1
        elif reason == "svg":
            self.skipped_svg += 1
        elif reason == "tracker":
            self.skipped_trackers += 1
        elif reason == "too_small":
            self.skipped_small += 1
        else:
            self.skipped_invalid += 1
        level = "warn" if verdict.row_status else "info"
        activity_log(
            f"image_skip_{reason}",
            url,
            f"page={page_url} ct={content_type} {verdict.detail}".strip(),
            level=level,
        )
        if verdict.row_status is None or not record:
            return
        self.record_failure(
            url=url,
            page_url=page_url,
            http_status=status,
            error=f"{reason}: {verdict.detail}".strip(": "),
            status=verdict.row_status,
        )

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
        with self._lock:
            self._queue(
                ImageRecord(
                    source_url=url,
                    page_url=page_url,
                    page_title=self.title_for(page_url),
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

    def title_for(self, page_url: Optional[str]) -> Optional[str]:
        """Заголовок именно этой страницы; без адреса — последний известный (как раньше)."""
        if page_url:
            return self._titles.get(page_url)
        return self.page_title

    def set_page_title(self, title: Optional[str], *, page_url: Optional[str] = None) -> None:
        """Заголовок часто появляется после первых image-ответов: дописываем в буфер и БД."""
        title = (title or "").strip() or None
        self.page_title = title
        if not title:
            return
        if page_url:
            with self._lock:
                self._titles[page_url] = title
        with self._lock:
            for pending in self._pending:
                if pending.record.page_title:
                    continue
                if page_url and pending.record.page_url != page_url:
                    continue
                pending.record.page_title = title
        if self.images is not None and page_url:
            # в базе адрес страницы хранится без меток (utm_…): ищем по тому же виду
            self.images.fill_page_title_for_url(urls.stored_http_url(page_url), title)
            from .site_categories import domain_of, note_title

            note_title(self.images.db, domain_of(page_url), title)  # сигнал для категории сайта (D-099)

    def apply_dom_meta(self, meta_by_url: dict[str, dict[str, Any]],
                       page_url: Optional[str] = None) -> int:
        """Дописать alt/title/caption и контекст, собранные из DOM, к записям в БД.

        Уже сохранённым строкам — сразу; ещё не скачанным вариантам — при сохранении.
        """
        if not meta_by_url:
            return 0
        with self._lock:
            # варианты одной <img> приходят с одинаковой подписью; разные картинки с тем же
            # путём (CDN ?id=…) — с разными: тогда по пути без параметров не угадываем
            by_loose: dict[str, dict[str, dict[str, Any]]] = {}
            for url, meta in meta_by_url.items():
                key = urls.url_key(urls.stored_http_url(url))
                if not key:
                    continue
                self._dom_meta[key] = meta
                self._dom_meta.move_to_end(key)
                sig = json.dumps(meta, sort_keys=True, ensure_ascii=False)
                by_loose.setdefault(key.split("?", 1)[0], {})[sig] = meta
            for loose, variants in by_loose.items():
                self._dom_meta_loose[loose] = next(iter(variants.values())) if len(variants) == 1 else None
                self._dom_meta_loose.move_to_end(loose)
            for cache in (self._dom_meta, self._dom_meta_loose):
                while len(cache) > DOM_META_CACHE:
                    cache.popitem(last=False)
        if self.images is None:
            return 0
        self.flush()
        return self.images.update_dom_meta(meta_by_url, page_url=page_url)

    def _meta_fields(self, url: str, exif: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Поля ImageRecord из запомненных подписей страницы и EXIF файла."""
        key = urls.url_key(urls.stored_http_url(url))
        with self._lock:
            meta = self._dom_meta.get(key) or self._dom_meta_loose.get(key.split("?", 1)[0])
        metadata: dict[str, Any] = {}
        if exif:
            metadata["exif"] = exif
        fields: dict[str, Any] = {}
        if meta:
            fields = {"alt_text": meta.get("alt") or None, "title": meta.get("title") or None,
                      "caption": meta.get("caption") or None}
            context = {k: v for k, v in (meta.get("context") or {}).items() if v not in (None, "", [])}
            if context:
                metadata["page"] = context
        fields["metadata"] = metadata
        return fields

    # --- буферизация записи в БД --------------------------------------------

    def _skip_svg(
        self, url: str, content_type: str = "", fmt: Optional[str] = None
    ) -> bool:
        """Вектор не фото: ни файл, ни строка в images."""
        if fmt == "svg" or is_svg(url, content_type):
            self.skipped_svg += 1
            return True
        return False

    def _known(self, digest: str) -> Optional[_Original]:
        found = self.known_sha.get(digest)
        if found is not None:
            self.known_sha.move_to_end(digest)
        return found

    def _remember(self, digest: str, original: _Original) -> None:
        self.known_sha[digest] = original
        self.known_sha.move_to_end(digest)
        while len(self.known_sha) > KNOWN_SHA_CACHE:
            self.known_sha.popitem(last=False)

    def _file_location(self, digest: str, ext: str) -> str:
        """Куда положить байты: уже зарегистрированный файл того же содержимого
        (старое имя тоже годится), иначе ``.incoming`` — номер дадут при записи строки."""
        if self.images is None:
            return os.path.join(self.all_dir, f"{digest}{ext}")
        row = self.images.file_for_sha(digest)
        if row is not None and row["path"]:
            existing = os.path.join(config.data_dir(), row["path"])
            if os.path.isfile(existing):
                return existing
        return incoming_path(self.all_dir, digest, ext)

    def _queue(
        self,
        record: ImageRecord,
        item: Optional[CapturedImage],
        duplicate_of_item: Optional[CapturedImage] = None,
        *,
        file_row: Optional[dict[str, Any]] = None,
        occurrence_page: Optional[str] = None,
    ) -> None:
        if self.images is None:
            return
        # даже failed/skipped/duplicate — в images не пишем
        if record.format == "svg" or is_svg(record.source_url):
            return
        if record.download_status == DOWNLOAD_DOWNLOADED:
            record.downloaded_at = record.downloaded_at or self._now()
        self._pending.append(
            _Pending(record, item, duplicate_of_item, file_row, occurrence_page)
        )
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
        phash: Optional[str],
        exif: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.images is None:
            return
        if urls.url_key(url) == urls.url_key(original.source_url):
            # тот же самый URL, а не второй адрес того же файла: строка уже есть,
            # и переписывать её как дубликат саму на себя нельзя. Помним только,
            # что картинка встретилась и на этой странице.
            if original.image_id is not None:
                self.images.add_occurrence(original.image_id, page_url, self.run_no)
            return
        record = ImageRecord(
            source_url=url,
            page_url=page_url,
            page_title=self.title_for(page_url),
            source_type=self.source_type,
            run_id=self.run_no,
            path=original.path,
            format=original.format,
            file_size=len(body),
            width=original.width,
            height=original.height,
            sha256=digest,
            phash=phash,
            phash_algo=imageinfo.PHASH_ALGO if phash else None,
            **self._meta_fields(url, exif),
            frame_url=frame_url,
            # своей копии файла нет: path ведёт на оригинал, downloaded_at пуст
            download_status=DOWNLOAD_DUPLICATE,
            download_attempts=1,
        )
        if original.image_id is not None:
            record.duplicate_of = self.images.resolve_original(original.image_id)
            self._queue(record, None, occurrence_page=page_url)
        else:
            # оригинал ещё не в БД — ссылку поставим в той же транзакции flush
            self._queue(
                record, None, duplicate_of_item=original.item, occurrence_page=page_url
            )

    # --- D-128: похожие фото сайта и уже сохранённые адреса -------------------------------------

    def _near_duplicate(self, *, body: bytes, url: str, page_url: str, info: Any,
                        phash: Optional[str]):
        """То же фото этого сайта другим размером или сжатием (``near_dups``); проверка не мешает записи."""
        from . import near_dups

        if self.images is None or not phash or self.source_type != "website" or not near_dups.enabled():
            return None
        domain = None
        if page_url:
            domain = urls.normalize_domain(urls.stored_http_url(page_url))
        domain = domain or urls.normalize_domain(urls.stored_http_url(url))
        if not domain:
            return None
        try:
            return near_dups.find(self.images.db, body=body, domain=domain, phash=phash, width=info.width,
                                  height=info.height, data_dir=config.data_dir())
        except Exception as exc:  # noqa: BLE001 — старая схема, база занята: сохраняем как раньше
            activity_log("image_near_duplicate_check", url, f"{type(exc).__name__}: {exc}"[:200], level="warn")
            return None

    def _queue_near_duplicate(self, near: Any, *, body: bytes, url: str, page_url: str, digest: str,
                              frame_url: Optional[str], phash: Optional[str], info: Any) -> None:
        """Строка-дубль похожего фото: путь, размеры и sha256 — найденного (файл один, анализ разберёт его
        один раз), свои байты — только в metadata_json (``near_duplicate``)."""
        if self.images is None:
            return
        row = near.row
        if urls.url_key(urls.stored_http_url(url)) == row["source_url_key"]:
            # тот же адрес отдал другие байты того же фото: строка уже есть — только вхождение
            self.images.add_occurrence(int(row["image_id"]), page_url, self.run_no)
            return
        fields = self._meta_fields(url, info.exif)
        metadata = dict(fields.get("metadata") or {})
        metadata["near_duplicate"] = {
            "of": int(row["image_id"]), "check": "dhash8+gray32", "dhash_bits": int(near.distance),
            "mean_diff": round(float(near.mean_diff), 2), "block_diff": round(float(near.block_diff), 2),
            "width": info.width, "height": info.height, "bytes": len(body), "sha256": digest, "phash": phash,
        }
        fields["metadata"] = metadata
        record = ImageRecord(
            source_url=url,
            page_url=page_url,
            page_title=self.title_for(page_url),
            source_type=self.source_type,
            run_id=self.run_no,
            path=row["path"],
            format=row["format"],
            file_size=row["file_size"],
            width=row["width"],
            height=row["height"],
            sha256=row["sha256"],
            phash=row["phash"],
            phash_algo=imageinfo.PHASH_ALGO if row["phash"] else None,
            frame_url=frame_url,
            download_status=DOWNLOAD_DUPLICATE,
            download_attempts=1,
            **fields,
        )
        record.duplicate_of = self.images.resolve_original(int(row["image_id"]))
        self._queue(record, None, occurrence_page=page_url)

    def _read_only(self):
        """Соединение только для чтения (создаётся при первом вопросе); нет базы — None."""
        if self._ro_conn is None and self.images is not None:
            import pathlib
            import sqlite3

            path = getattr(self.images.db, "path", None)
            if not path or not os.path.isfile(path):
                return None
            uri = f"{pathlib.Path(os.path.abspath(path)).as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=2.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._ro_conn = conn
        return self._ro_conn

    def known_url_image(self, url: str) -> Optional[int]:
        """Адрес уже сохранён (своим файлом или ссылкой на оригинал) и файл на месте → его image_id.

        Для перехвата браузера (D-128): такой ответ не читается вовсе (ни тела, ни декодирования, ни sha256) —
        повторная прокрутка после падения страницы и общие картинки сайта не перекачиваются. Ответ «нет» — None
        (и при любой ошибке: тогда всё идёт как раньше)."""
        key = urls.url_key(urls.stored_http_url(url))
        if not key:
            return None
        with self._ro_lock:
            hit = self._known_urls.get(key)
            if hit is not None:
                self._known_urls.move_to_end(key)
                return hit
            try:
                conn = self._read_only()
                if conn is None:
                    return None
                row = conn.execute(
                    "SELECT image_id, path FROM images WHERE source_url_key = ? "
                    "AND download_status IN ('downloaded', 'duplicate') AND path IS NOT NULL", (key,)).fetchone()
            except Exception:  # noqa: BLE001 — база занята / старая схема: читаем тело, как раньше
                return None
            if row is None or not os.path.isfile(os.path.join(config.data_dir(), str(row["path"]))):
                return None
            image_id = int(row["image_id"])
            self._known_urls[key] = image_id
            while len(self._known_urls) > KNOWN_SHA_CACHE:
                self._known_urls.popitem(last=False)
            return image_id

    def note_known_url(self, image_id: int, page_url: Optional[str]) -> None:
        """Уже сохранённый адрес встретился снова (тело не читали): вхождение на странице, если его ещё нет;
        в счётчиках — как прежний повтор того же адреса («уже собранное» для правила лент, D-097)."""
        with self._lock:
            self.skipped_duplicates += 1
            self.skipped_known_urls += 1
            if self.images is None or not page_url:
                return
            key = urls.page_url_key(urls.stored_http_url(page_url))
            if not key:
                return
            try:
                with self._ro_lock:
                    conn = self._read_only()
                    seen = conn is not None and conn.execute(
                        "SELECT 1 FROM image_occurrences WHERE image_id = ? AND page_key = ?",
                        (int(image_id), key)).fetchone() is not None
            except Exception:  # noqa: BLE001
                seen = False
            if not seen:
                self.images.add_occurrence(int(image_id), page_url, self.run_no)

    def flush(self) -> int:
        """Слить накопленные строки ОДНОЙ транзакцией.

        В ней же: реестр файлов, связь дубликата с оригиналом, вхождения на
        страницах и счётчики прогона. Обрыв не оставит дубликат без duplicate_of.
        """
        with self._lock:
            if self.images is None or not self._pending:
                return 0
            batch = self._pending
            self._pending = []
            moved: list[tuple[str, str]] = []  # (из .incoming, в номер) — откат при сбое
            renamed: dict[str, str] = {}  # путь в .incoming → итоговый (для дублей той же пачки)
            leftovers: list[str] = []  # байты в .incoming, которые уже лежат у другого владельца
            try:
                ids: list[int] = []
                with self.images.db.transaction():
                    for pending in batch:
                        record = pending.record
                        record.path = renamed.get(record.path, record.path)
                        staged = None
                        if pending.file_row is not None:
                            staged = self._register(pending, renamed, leftovers)
                        image_id = self.images.save(record)
                        ids.append(image_id)
                        if staged is not None:
                            self._number_file(staged, image_id, pending, renamed, moved)
                        if pending.item is not None:
                            pending.item.db_id = image_id
                        original = pending.duplicate_of_item
                        if original is not None and original.db_id is not None:
                            self.images.mark_duplicate(image_id, original.db_id)
                        if pending.occurrence_page:
                            self.images.add_occurrence(
                                image_id, pending.occurrence_page, self.run_no
                            )
                    self._sync_run_progress()
                for path in leftovers:
                    _remove_quietly(path)
                for digest_holder in batch:
                    item = digest_holder.item
                    if item is not None and item.db_id is not None:
                        rel = digest_holder.record.path
                        if rel and rel != config.relative_to_dataset(item.global_path):
                            item.path = item.global_path = os.path.join(config.data_dir(), rel)
                        cached = self.known_sha.get(item.sha256)
                        if cached is not None and cached.item is item:
                            cached.image_id = item.db_id
                            cached.path = rel or cached.path
                return len(ids)
            except Exception:
                # диск/БД отказали: файлы — обратно в .incoming, пачку — в очередь: close()
                # или следующий flush попробуют ещё раз, а не молча потеряют метаданные
                for src, dst in reversed(moved):
                    try:
                        os.replace(dst, src)
                    except OSError:
                        pass
                back = {new: old for old, new in renamed.items()}
                for pending in batch:
                    if pending.file_row is not None:
                        pending.record.path = pending.file_row["path"]
                    else:
                        pending.record.path = back.get(pending.record.path, pending.record.path)
                self._pending = batch + self._pending
                raise

    def _register(self, pending: _Pending, renamed: dict[str, str], leftovers: list[str]) -> Optional[str]:
        """Реестр файлов для новой картинки. Вернёт путь в ``.incoming``, если файл надо
        переименовать в номер строки (мы — первый владелец этих байтов)."""
        row = pending.file_row
        record = pending.record
        staged = row["path"] if is_incoming(row["path"]) else None
        if staged is None:
            if not self.images.register_file(**row):
                self._yield_to_owner(pending)
            return None
        existing = self.images.file_for_sha(row["sha256"])
        if existing is not None and existing["path"] != staged and os.path.isfile(
                os.path.join(config.data_dir(), existing["path"])):
            # те же байты уже сохранил другой писатель (другой воркер, поток загрузчика):
            # путь реестра не трогаем, наша копия в .incoming не нужна
            self.images.register_file(**{**row, "path": existing["path"]})
            record.path = existing["path"]
            self._yield_to_owner(pending)
            leftovers.append(os.path.join(config.data_dir(), staged))
            renamed[staged] = record.path
            return None
        self.images.register_file(**row)
        return staged

    def _number_file(self, staged: str, image_id: int, pending: _Pending,
                     renamed: dict[str, str], moved: list[tuple[str, str]]) -> None:
        """``.incoming/<sha>.<ext>`` → ``<image_id>.<ext>``; путь — в реестре и строке."""
        src = os.path.join(config.data_dir(), staged)
        if not os.path.isfile(src):
            return  # байты уже унёс другой писатель — строка останется на его пути
        ext = os.path.splitext(staged)[1]
        dst = numbered_path(self.all_dir, image_id, ext)
        same = os.path.join(self.all_dir, f"{int(image_id)}{ext}")
        if dst != same and _same_bytes(same, src, pending.file_row["sha256"]):
            # после пропадания питания коммит откатился, а переименование — нет: <id>.ext уже
            # наш файл (тот же номер, те же байты) — берём его, а не плодим <id>_2 и сироту
            dst = same
        os.replace(src, dst)
        moved.append((src, dst))
        _fsync_dir(os.path.dirname(dst))
        rel = config.relative_to_dataset(dst)
        self.images.db.execute("UPDATE image_files SET path = ? WHERE sha256 = ?",
                               (rel, pending.file_row["sha256"]))
        self.images.db.execute("UPDATE images SET path = ? WHERE image_id = ?", (rel, image_id))
        pending.record.path = rel
        renamed[staged] = rel

    def _yield_to_owner(self, pending: _Pending) -> None:
        """Те же байты успел сохранить другой писатель (поток загрузчика, другой
        процесс-воркер): наша строка — дубликат его строки, а не второй «оригинал».
        Выполняется внутри транзакции flush (BEGIN IMMEDIATE сериализует писателей)."""
        record = pending.record
        if record.download_status != DOWNLOAD_DOWNLOADED or not record.sha256:
            return
        key = urls.url_key(urls.stored_http_url(record.source_url))
        owners = [
            row for row in self.images.find_stored_by_sha256(record.sha256)
            if row["source_url_key"] != key and row["download_status"] == DOWNLOAD_DOWNLOADED
        ]
        if not owners:
            return
        owner = owners[0]
        record.download_status = DOWNLOAD_DUPLICATE
        record.duplicate_of = self.images.resolve_original(int(owner["image_id"]))
        record.path = owner["path"]
        record.downloaded_at = None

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
        with self._ro_lock:
            conn, self._ro_conn = self._ro_conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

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
