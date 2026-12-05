"""Attach Playwright response listener and collect image bodies.

Обработчик ответа Playwright делает только быстрое: фильтр, ``response.body()`` и постановку
в очередь записи. Проверка байтов (Pillow, dHash), sha256, файл и строка в БД — в отдельном
потоке-писателе: пока обработчик работает, стоят ``wait_for_timeout`` и ``evaluate`` вкладки.
Перед итогами страницы очередь дожидаются (``drain``).

Адрес страницы привязан к вкладке в момент ``attach``: старая вкладка закрывается только после
загрузки новой, и её поздние ответы (ленивые фото, автопрокрутка каруселей) раньше записывались
с адресом новой страницы.
"""

from __future__ import annotations

import contextlib
import queue
import re
import threading
import time
import weakref
from typing import Any, Callable, Optional

from .filters import is_image, is_svg, is_tracker, is_video
from .storage import ImageStore

# запрос картинки, на который так и не пришло событие (вкладку закрыли), — забыть
STALE_INFLIGHT_SECONDS = 15.0
# ответ без тела по определению («No Content»): рекламные пиксели и счётчики
NO_BODY_STATUSES = frozenset({204, 205})
# тело не прочиталось, а заявлено не больше стольких байт — пиксель-счётчик, не фото
TINY_BODY_BYTES = 200
# тип «неизвестные байты»: принимаем, только если браузер запрашивал именно картинку
_OCTET_TYPES = frozenset({"", "application/octet-stream", "binary/octet-stream"})
# очередь записи: дальше обработчик ждёт писателя (память не растёт без предела)
WRITE_QUEUE_MAX = 256


class _Writer:
    """Поток записи пойманных тел: проверка, хэш, файл и БД не держат вкладку."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue(maxsize=WRITE_QUEUE_MAX)
        self._thread = threading.Thread(target=self._run, name="capture-writer", daemon=True)
        self._thread.start()

    def put(self, job: Callable[[], None]) -> None:
        self._q.put(job)

    def _run(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is None:
                    return
                job()
            except Exception:  # noqa: BLE001 — одна запись не убивает поток
                pass
            finally:
                self._q.task_done()

    def pending(self) -> int:
        return self._q.unfinished_tasks

    def drain(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while self._q.unfinished_tasks:
            if time.monotonic() >= deadline or not self._thread.is_alive():
                return False
            time.sleep(0.01)
        return True

    def close(self, timeout: float) -> None:
        self.drain(timeout)
        try:
            self._q.put_nowait(None)
        except queue.Full:
            return
        self._thread.join(timeout=1.0)


class NetworkImageCapture:
    def __init__(self, store: ImageStore, page_url: str):
        self.store = store
        self.page_url = page_url
        self.seen_urls: set[str] = set()
        self.errors = 0
        # браузер ушёл на чужую страницу (stay.py) — её картинки не засчитываем
        self.paused = False
        # сеть самой страницы: сколько image-ответов пришло и что ещё в полёте.
        # «Тишина» страницы считается по ним, а не по store.saved: туда же пишет
        # фоновый загрузчик, и его работа не значит, что страница ещё грузится.
        self.responses = 0
        # что записал именно перехват (не фоновый загрузчик): новые файлы и повторы по sha256
        self.page_saved = 0
        self.page_duplicates = 0
        # из повторов: адрес уже был в базе — тело не читали вовсе (D-128)
        self.page_known = 0
        # видео-ответы страницы (video_mode=frames качает их целиком отдельно)
        self.video_urls: set[str] = set()
        # тело картинки не прочиталось (вкладка закрылась, ресурс вытеснен): url → страница.
        # Это настоящие фото — их докачает фоновый загрузчик (``take_body_lost``), а не failed навсегда
        self.body_lost: dict[str, str] = {}
        # ответ «неизвестные байты» без признаков картинки и не на запрос картинки — отброшен
        self.ignored_untyped = 0
        self._inflight: dict[int, float] = {}
        self._queued: set[str] = set()
        self._lock = threading.Lock()
        self._writer: Optional[_Writer] = None
        try:
            self._bindings: Any = weakref.WeakKeyDictionary()
        except Exception:  # noqa: BLE001
            self._bindings = {}

    # --- вкладки ------------------------------------------------------------------------

    def begin_page(self, page_url: str) -> None:
        """Новая страница: адрес для следующих ``attach`` и снятие паузы прошлой страницы."""
        self.page_url = page_url
        self.paused = False

    def attach(self, page) -> None:
        """Слушать вкладку. Адрес страницы запоминается для этой вкладки сейчас."""
        try:
            binding = self._bindings.get(page)
        except TypeError:  # объект без weakref — по id
            binding = None
        if binding is not None:
            binding["url"] = self.page_url  # та же вкладка, новая страница — без вторых обработчиков
            return
        binding = {"url": self.page_url}
        try:
            self._bindings[page] = binding
        except TypeError:
            pass
        page.on("response", lambda response, b=binding: self._on_response(response, page_url=b["url"]))
        page.on("request", self._on_request)
        page.on("requestfinished", self._on_request_done)
        page.on("requestfailed", self._on_request_failed)
        if self._writer is None:
            self._writer = _Writer()

    # --- очередь записи --------------------------------------------------------------------

    def drain(self, timeout: float = 60.0) -> bool:
        """Дождаться записи всего пойманного. True — очередь пуста."""
        writer = self._writer
        return True if writer is None else writer.drain(timeout)

    def close(self, timeout: float = 60.0) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.close(timeout)

    def pending_writes(self) -> int:
        writer = self._writer
        return 0 if writer is None else writer.pending()

    def _submit(self, url: str, job: Callable[[], None]) -> None:
        writer = self._writer
        if writer is None:
            job()
            return
        with self._lock:
            self._queued.add(url)
        writer.put(job)

    def take_body_lost(self) -> dict[str, str]:
        """Забрать адреса с непрочитанным телом (url → страница) для фонового загрузчика."""
        with self._lock:
            lost = {u: p for u, p in self.body_lost.items() if u not in self.seen_urls}
            self.body_lost.clear()
        return lost

    # --- сеть ------------------------------------------------------------------------------

    @staticmethod
    def _is_image_request(request) -> bool:
        try:
            if request.resource_type == "image":
                return True
            return is_image(request.url, "")
        except Exception:  # noqa: BLE001
            return False

    def _on_request(self, request) -> None:
        if self._is_image_request(request):
            with self._lock:
                self._inflight[id(request)] = time.monotonic()

    def _on_request_failed(self, request) -> None:
        self._on_request_done(request)
        try:
            failure = request.failure or ""
        except Exception:  # noqa: BLE001
            failure = ""
        from . import netguard

        if failure and netguard.is_network_error(failure) and "err_aborted" not in failure.lower():
            netguard.note_network_failure()

    def _on_request_done(self, request) -> None:
        with self._lock:
            self._inflight.pop(id(request), None)

    def inflight(self) -> int:
        """Картинок в полёте (без зависших дольше STALE_INFLIGHT_SECONDS)."""
        now = time.monotonic()
        with self._lock:
            stale = [k for k, t in self._inflight.items() if now - t > STALE_INFLIGHT_SECONDS]
            for key in stale:
                self._inflight.pop(key, None)
            return len(self._inflight)

    @staticmethod
    def _untyped_image_request(response, url: str, content_type: str) -> bool:
        """``application/octet-stream`` / пустой тип без расширения (S3, многие CDN): картинка,
        если браузер запрашивал её как картинку. Байты всё равно проверит ``imageinfo.validate``."""
        ct = (content_type or "").lower().split(";")[0].strip()
        if ct not in _OCTET_TYPES:
            return False
        if is_tracker(url) or is_svg(url, content_type) or is_video(url, content_type):
            return False
        try:
            return response.request.resource_type == "image"
        except Exception:  # noqa: BLE001
            return False

    def _seen_or_queued(self, url: str) -> bool:
        with self._lock:
            return url in self.seen_urls or url in self._queued

    def _on_response(self, response, page_url: Optional[str] = None) -> None:
        if self.paused:
            return  # браузер ушёл на чужую страницу (stay.py) — её картинки не засчитываем
        page_url = page_url or self.page_url
        try:
            url = response.url
            if self._seen_or_queued(url):
                return
            if url.startswith(("blob:", "data:")):
                # blob:/data: — копия в памяти страницы со случайным именем; настоящий
                # сетевой ответ с этими байтами ловится отдельно. Иначе каждое
                # открытие страницы плодило бы новую строку (не идемпотентно).
                self.seen_urls.add(url)
                return
            headers = response.headers or {}
            content_type = headers.get("content-type", "")
            if content_type.lower().startswith("video/"):
                self.video_urls.add(url)
                return
            untyped = False
            if not is_image(url, content_type):
                if not self._untyped_image_request(response, url, content_type):
                    if (content_type or "").lower().split(";")[0].strip() in _OCTET_TYPES:
                        self.ignored_untyped += 1
                    return
                untyped = True
            self.responses += 1
            status = response.status
            if 300 <= status < 400:
                # у редиректа нет тела; конечный ответ придёт отдельным событием
                return
            if status in NO_BODY_STATUSES:
                # «нет содержимого» — пиксель-счётчик: ни строки, ни попытки
                self.seen_urls.add(url)
                return
            if status >= 400:
                self.seen_urls.add(url)
                if untyped:
                    return  # без типа и расширения — не знаем, была ли это картинка
                # страница просила картинку, сервер отказал — это часть истории URL
                self._submit(url, lambda: self._record_failure(url, page_url, status))
                return
            known = self._known_image(url)
            if known is not None:
                # D-128: адрес уже сохранён — тело не читаем (повторная прокрутка после падения страницы,
                # общие картинки сайта); только вхождение на этой странице и счёт «уже собранного»
                self._submit(url, lambda: self._write_known(url, known, page_url))
                return
            try:
                body = response.body()
            except Exception:  # noqa: BLE001 — вкладка закрылась, ресурс вытеснен из кэша…
                self.errors += 1
                self._note_body_lost(url, page_url, headers, untyped)
                return
            frame_url: Optional[str] = None
            try:
                frame = response.frame
                if frame is not None:
                    frame_url = frame.url
            except Exception:  # noqa: BLE001
                frame_url = None
            job = dict(
                body=body, url=url, page_url=page_url, content_type=content_type, status=status,
                frame_url=frame_url, etag=headers.get("etag"),
                last_modified=headers.get("last-modified"), record_rejects=not untyped,
            )
            self._submit(url, lambda: self._write(job))
        except Exception:  # noqa: BLE001 — best-effort capture
            self.errors += 1

    def _note_body_lost(self, url: str, page_url: str, headers: dict, untyped: bool) -> None:
        """Картинка пришла, а тело не прочиталось: настоящую — фоновому загрузчику."""
        if untyped:
            return  # без типа и расширения загрузчик её всё равно не примет
        try:
            declared = int(headers.get("content-length") or 0)
        except (TypeError, ValueError):
            declared = 0
        if 0 < declared <= TINY_BODY_BYTES:
            return  # пиксель-счётчик
        if not looks_like_photo_url(url, headers.get("content-type", "")):
            return  # рекламный пиксель / замер скорости CDN: в загрузчик не отдаём (визит засчитался бы)
        with self._lock:
            self.body_lost.setdefault(url, page_url)

    # --- запись (поток-писатель или сразу, если вкладка не подключена) -------------------------

    def _store_lock(self):
        lock = getattr(self.store, "_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def _write(self, job: dict) -> None:
        url = job["url"]
        try:
            with self._store_lock():
                dups0 = int(getattr(self.store, "skipped_duplicates", 0) or 0)
                item = self.store.add(**job)
                dup = int(getattr(self.store, "skipped_duplicates", 0) or 0) > dups0
            # в seen только после успешной записи: иначе сбой диска навсегда теряет URL
            with self._lock:
                self.seen_urls.add(url)
                self.body_lost.pop(url, None)
            if item is not None:
                self.page_saved += 1
            elif dup:
                self.page_duplicates += 1
        except Exception:  # noqa: BLE001 — фатальную ошибку записи store запомнил сам (fatal_error)
            self.errors += 1
        finally:
            with self._lock:
                self._queued.discard(url)

    def _known_image(self, url: str) -> Optional[int]:
        """image_id уже сохранённого адреса (``ImageStore.known_url_image``) или None — читать тело."""
        lookup = getattr(self.store, "known_url_image", None)
        if lookup is None:
            return None
        try:
            found = lookup(url)
        except Exception:  # noqa: BLE001 — проверка не мешает перехвату
            return None
        return int(found) if isinstance(found, int) else None

    def _write_known(self, url: str, image_id: int, page_url: str) -> None:
        """Уже сохранённый адрес встретился снова: вхождение на странице; для прокрутки — «уже собранное»."""
        try:
            note = getattr(self.store, "note_known_url", None)
            if note is not None:
                note(image_id, page_url)
            with self._lock:
                self.seen_urls.add(url)
                self.body_lost.pop(url, None)
            self.page_duplicates += 1
            self.page_known += 1
        except Exception:  # noqa: BLE001
            self.errors += 1
        finally:
            with self._lock:
                self._queued.discard(url)

    def _record_failure(self, url: str, page_url: str, status: int) -> None:
        try:
            self.store.record_failure(url=url, page_url=page_url, http_status=status, error=f"HTTP {status}")
        except Exception:  # noqa: BLE001
            self.errors += 1
        finally:
            with self._lock:
                self._queued.discard(url)


# --- разовый пересмотр: тела, которые прежний перехват не прочитал -----------------------------------

BODY_LOST_KIND = "capture-retry"
_EXC_PREFIX = re.compile(r"^[A-Z][A-Za-z]*(Error|Exception)?:")
# рекламные пиксели, события и замеры: имя хоста или сегмент пути/параметр
_BEACON_HOST = re.compile(r"(^|\.)(ad|ads|adserver|pixel|px[0-9a-f]*|counter|metrics|stats?|track(ing|er)?|"
                          r"bench(marks?)?|beacon|log|collect)[.-]", re.I)
_BEACON_PATH = re.compile(r"(^|[/_.-])(ads?|adid|ad_id|banner|pixel|px|beacon|counter|track(ing)?|impression|"
                          r"bench(marks?)?)([/_.-]|$)", re.I)
_BEACON_QUERY = re.compile(r"(^|&)(ad_id|adid|camp_id|track|impression|event|err|errv|eid|bid|pid|ssq|"
                           r"ext_uid|mh_user_id)=", re.I)
# только «сбить кэш»: ?r=12345 / ?rnd=… — замер скорости CDN, а не фото
_CACHE_BUSTER_ONLY = re.compile(r"^(r|rnd|rand|random|cb|_|t|ts)=\d+$", re.I)


def looks_like_photo_url(url: str, content_type: str = "") -> bool:
    """Адрес похож на настоящее фото, а не на пиксель-счётчик, событие рекламы или замер CDN.

    Для непрочитанных тел: их отдаём фоновому загрузчику, и запрос к счётчику засчитал бы показ.
    GIF не берём (пиксели — почти всегда GIF), картинка нужна по типу или расширению."""
    from urllib.parse import urlsplit

    if not is_image(url, content_type):
        return False
    ct = (content_type or "").lower()
    parts = urlsplit(url)
    path = parts.path.lower()
    if "gif" in ct or path.endswith((".gif", ".ico", ".cur")):
        return False
    if _BEACON_HOST.search(parts.hostname or ""):
        return False
    if _BEACON_PATH.search(path.rsplit(".", 1)[0] if "." in path.rsplit("/", 1)[-1] else path):
        return False
    if parts.query and (_BEACON_QUERY.search(parts.query) or _CACHE_BUSTER_ONLY.match(parts.query)):
        return False
    return True


def is_body_lost_row(url: str, http_status: Optional[int], error: Optional[str]) -> bool:
    """Строка ``failed`` прежнего перехвата: ответ 2xx с телом, которое не прочиталось
    («No data found…», TargetClosedError…). Не 204, не HTTP-ошибка, не отбраковка байтов
    (у неё причина вида ``truncated: …``), адрес похож на картинку и не счётчик."""
    if http_status is None or not 200 <= int(http_status) < 300 or int(http_status) in NO_BODY_STATUSES:
        return False
    if not error or not _EXC_PREFIX.match(error):
        return False
    return looks_like_photo_url(url, "")


def requeue_lost_bodies(repo, *, limit: int = 20000) -> int:
    """Фото, у которых прежний перехват не прочитал тело и записал ``failed`` навсегда, — в очередь
    фоновых загрузок (вид ``capture-retry``, referer — их страница). Идемпотентно: уже стоящие
    в очереди и уже скачанные ``enqueue`` пропускает; строки images не меняются."""
    db = getattr(repo, "db", None)
    if db is None:
        return 0
    try:
        rows = db.query_all(
            "SELECT i.source_url, i.page_url, i.http_status, i.error FROM images i "
            "WHERE i.download_status = 'failed' AND i.http_status BETWEEN 200 AND 299 "
            "AND i.error IS NOT NULL AND i.error NOT LIKE 'HTTP %' "
            "AND NOT EXISTS (SELECT 1 FROM downloads d WHERE d.source_url_key = i.source_url_key) "
            "LIMIT ?",
            (int(limit),),
        )
    except Exception:  # noqa: BLE001 — старая схема / база занята: в другой раз
        return 0
    by_page: dict[str, list[tuple[str, str]]] = {}
    for row in rows:
        url = row["source_url"] or ""
        if is_body_lost_row(url, row["http_status"], row["error"]):
            by_page.setdefault(row["page_url"] or "", []).append((url, BODY_LOST_KIND))
    added = 0
    for page_url, pairs in by_page.items():
        try:
            added += repo.enqueue(pairs, page_url=page_url or None, run_id=None)
        except Exception:  # noqa: BLE001
            continue
    return added
