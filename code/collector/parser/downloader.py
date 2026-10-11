"""Быстрая часть сбора: прямые HTTP-загрузки картинок, найденных в DOM.

Медленная часть — браузер (рендер, скролл, клики) — остаётся последовательной и
«человеческой». Всё, что браузер сам не скачал, но нашёл в разметке (крупные
варианты srcset, data-src, og:image, noscript, оригиналы по ссылке, догадки
«оригинала» без ?w=), уходит в таблицу ``downloads`` и качается здесь пулом
потоков параллельно с обходом:

* темп — ``DomainThrottle`` (пауза и параллелизм на домен, AIMD по 429/503/таймаутам);
* таймауты раздельно: соединение и чтение; редиректов не больше 5, петли ловит httpx;
* тело читается потоком с лимитом размера; обрыв (меньше Content-Length) — повтор;
* 404/410 — ``gone`` навсегда (отрицательный кэш), 429/503 — ``Retry-After``,
  догадки об «оригинале» на домене, где ни одна не подтвердилась (``GUESS_MISS_LIMIT``
  промахов подряд), дальше не запрашиваются — вежливость и экономия;
  5xx/таймаут/обрыв — экспоненциальный повтор, после N попыток — ``dead``;
* cookies сайта копируются из браузера (в главном потоке) — те же сессии;
* проверка байтов и запись — тем же ``ImageStore`` (по содержимому, одна транзакция).

Очередь живёт в SQLite: после ``kill -9`` недокачанное продолжится следующим
запуском (аренды возвращает ``release_stale``).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Sequence

from . import urls
from .activity import log as activity_log
from .db import DEFAULT_MAX_ATTEMPTS, DownloadRepository, ImageRepository
from .db.repository import backoff_delay
from .filters import is_image, is_video
from .outcomes import parse_retry_after
from .throttle import DomainThrottle

SPECULATIVE = "speculative"
# догадки об «оригинале»: адрес выведен из миниатюры или из <a href="….jpg"> вокруг
# картинки (на MediaWiki это HTML-страница File:…). Вид — как в _DOM_CANDIDATES_JS.
GUESS_KINDS = frozenset({SPECULATIVE, "href-original"})
# столько промахов без единого попадания — и домен в этом прогоне больше не гадаем
GUESS_MISS_LIMIT = 5
DEFAULT_WORKERS = 4
RETRY_BASE_SECONDS = 30.0


class HttpDownloader:
    """Пул потоков над очередью ``downloads``. ``start()`` → ``enqueue…`` → ``drain()``."""

    def __init__(
        self,
        store,
        repo: DownloadRepository,
        throttle: DomainThrottle,
        *,
        owner: str,
        workers: int = DEFAULT_WORKERS,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        max_redirects: int = 5,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        user_agent: Optional[str] = None,
        client_factory: Optional[Callable[[], Any]] = None,
    ):
        self.store = store
        self.repo = repo
        self.throttle = throttle
        self.owner = owner
        self.workers = max(1, int(workers))
        self.max_attempts = max_attempts
        self.max_bytes = int(getattr(store, "max_bytes", 0) or 0)
        self._timeouts = (connect_timeout, read_timeout)
        self._max_redirects = max_redirects
        self._user_agent = user_agent
        self._client_factory = client_factory
        self._client = None
        self._cookies: dict[str, dict[str, str]] = {}
        self._cookie_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._idle = threading.Semaphore(0)
        self._threads: list[threading.Thread] = []
        self._busy = 0
        self._busy_lock = threading.Lock()
        self.stats = {"done": 0, "gone": 0, "failed": 0, "skipped": 0, "dead": 0, "bytes": 0}
        self._stats_lock = threading.Lock()
        # домен → промахи догадок; домены, где догадка хоть раз подтвердилась
        self._guess_misses: dict[str, int] = {}
        self._guess_hits: set[str] = set()
        self._guess_lock = threading.Lock()

    # --- жизненный цикл --------------------------------------------------------

    def _make_client(self):
        if self._client_factory is not None:
            return self._client_factory()
        import httpx

        from .browser import desktop_chrome_user_agent

        connect, read = self._timeouts
        return httpx.Client(
            follow_redirects=True,
            max_redirects=self._max_redirects,
            timeout=httpx.Timeout(connect=connect, read=read, write=read, pool=read),
            headers={
                "User-Agent": self._user_agent or desktop_chrome_user_agent(),
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )

    def start(self) -> "HttpDownloader":
        self._client = self._make_client()
        for i in range(self.workers):
            thread = threading.Thread(target=self._loop, name=f"downloader-{i}", daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    def wake(self) -> None:
        self._wake.set()

    def drain(self, timeout: Optional[float] = None) -> bool:
        """Дождаться, пока очередь опустеет. False — вышло время (остаток — в БД).

        Свои ``in_progress`` при простаивающем пуле — осиротевшие аренды (захват
        прошёл, а до обработки дело не дошло): они возвращаются в очередь, иначе
        «законченный» прогон оставил бы недокачанные картинки до следующего запуска.
        """
        deadline = time.monotonic() + timeout if timeout else None
        self.wake()
        while True:
            with self._busy_lock:
                busy = self._busy
            if busy == 0 and self.repo.owned_in_progress(self.owner):
                with self._busy_lock:
                    still_idle = self._busy == 0
                if still_idle and self.repo.release_owned(self.owner):
                    self.wake()
                    continue
            if busy == 0 and self.repo.pending_count() == 0 and not self.repo.owned_in_progress(self.owner):
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False
            self.wake()
            time.sleep(0.2)

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(timeout=10)
        self._threads.clear()
        try:
            # недокачанное этим процессом — сразу в очередь (не ждать истечения аренды)
            self.repo.release_owned(self.owner)
        except Exception:  # noqa: BLE001
            pass
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # noqa: BLE001
                pass
            self._client = None

    # --- постановка в очередь (главный поток) --------------------------------------

    def enqueue(
        self,
        candidates: Sequence[tuple[str, str]],
        *,
        page_url: str,
        run_id: Optional[int],
        cookies: Sequence[dict[str, Any]] = (),
    ) -> int:
        """Кандидаты со страницы; cookies — из ``context.cookies()`` браузера."""
        self.set_cookies(cookies)
        added = self.repo.enqueue(candidates, page_url=page_url, run_id=run_id)
        if added:
            self.wake()
        return added

    def set_cookies(self, cookies: Sequence[dict[str, Any]]) -> None:
        with self._cookie_lock:
            for cookie in cookies or ():
                domain = str(cookie.get("domain") or "").lstrip(".").lower()
                if not domain or not cookie.get("name"):
                    continue
                self._cookies.setdefault(domain, {})[str(cookie["name"])] = str(cookie.get("value") or "")

    def _cookies_for(self, url: str) -> dict[str, str]:
        host = urls.host_of(url)
        out: dict[str, str] = {}
        with self._cookie_lock:
            for domain, jar in self._cookies.items():
                if host == domain or host.endswith("." + domain):
                    out.update(jar)
        return out

    # --- рабочий цикл ---------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            if getattr(self.store, "fatal_error", None) is not None:
                return  # диск/БД отказали — обход сам остановится, не жжём попытки
            # «занят» — до захвата: drain не должен увидеть пустой пул при уже взятой строке
            with self._busy_lock:
                self._busy += 1
            try:
                row = self.repo.claim(self.owner)
            except Exception:  # noqa: BLE001 — БД занята: подождём
                row = None
            if row is None:
                with self._busy_lock:
                    self._busy -= 1
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            try:
                self._process(row)
            except Exception as exc:  # noqa: BLE001 — одна загрузка не роняет пул
                self._failed(row, None, f"{type(exc).__name__}: {exc}", throttled=False)
            finally:
                with self._busy_lock:
                    self._busy -= 1

    def _count(self, key: str, n: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] = self.stats.get(key, 0) + n

    # --- догадки об «оригинале» ----------------------------------------------

    @staticmethod
    def _guess_domain(row) -> Optional[str]:
        if row["kind"] not in GUESS_KINDS:
            return None
        return row["domain"] or urls.normalize_domain(row["source_url"]) or None

    def _guessing_off(self, domain: str) -> bool:
        with self._guess_lock:
            return (domain not in self._guess_hits
                    and self._guess_misses.get(domain, 0) >= GUESS_MISS_LIMIT)

    def _note_guess(self, row, *, hit: bool) -> None:
        domain = self._guess_domain(row)
        if domain is None:
            return
        with self._guess_lock:
            if hit:
                self._guess_hits.add(domain)
                return
            misses = self._guess_misses.get(domain, 0) + 1
            self._guess_misses[domain] = misses
            turned_off = misses == GUESS_MISS_LIMIT and domain not in self._guess_hits
        if turned_off:
            activity_log("guess_off", domain,
                         f"{GUESS_MISS_LIMIT} промахов догадок, ни одного попадания — "
                         "дальше в этом прогоне не гадаем", level="info")

    def _process(self, row) -> None:
        import httpx

        url = row["source_url"]
        speculative = row["kind"] == SPECULATIVE
        guess_domain = self._guess_domain(row)
        if guess_domain is not None and self._guessing_off(guess_domain):
            # ни запроса, ни паузы домена: догадки на этом хосте не работают
            self.repo.mark_skipped(row["download_id"], http_status=None,
                                   error=f"guess_off: {GUESS_MISS_LIMIT} misses on {guess_domain}")
            self._count("skipped")
            return
        domain = self.throttle.acquire(url)
        ok = False
        throttled = False
        try:
            headers = {}
            if row["page_url"]:
                headers["Referer"] = row["page_url"]
            try:
                with self._client.stream("GET", url, headers=headers,
                                         cookies=self._cookies_for(url) or None) as resp:
                    status = resp.status_code
                    if status in (404, 410):
                        self.repo.mark_gone(row["download_id"], http_status=status, error=f"HTTP {status}")
                        self._count("gone")
                        self._note_guess(row, hit=False)
                        ok = True  # сервер ответил штатно — домен не тормозим
                        return
                    if status in (429, 503):
                        throttled = True
                        retry = parse_retry_after(resp.headers.get("retry-after"))
                        self._failed(row, status, f"HTTP {status}", throttled=True, retry_in=retry)
                        return
                    if status >= 400:
                        if speculative and status < 500:
                            # догадка «оригинала» не подтвердилась — не ошибка
                            self.repo.mark_gone(row["download_id"], http_status=status, error=f"HTTP {status}")
                            self._count("gone")
                            self._note_guess(row, hit=False)
                            ok = True
                            return
                        self._failed(row, status, f"HTTP {status}", throttled=False)
                        return
                    content_type = resp.headers.get("content-type", "")
                    final_url = str(resp.url)
                    if is_video(final_url, content_type) or not is_image(final_url, content_type):
                        self.repo.mark_skipped(row["download_id"], http_status=status,
                                               error=f"not an image: {content_type[:60]}")
                        self._count("skipped")
                        self._note_guess(row, hit=False)
                        ok = True
                        return
                    declared = int(resp.headers.get("content-length") or 0)
                    if self.max_bytes and declared > self.max_bytes:
                        self.repo.mark_skipped(row["download_id"], http_status=status,
                                               error=f"too_large: {declared} bytes")
                        self._count("skipped")
                        ok = True
                        return
                    body = bytearray()
                    for chunk in resp.iter_bytes():
                        body.extend(chunk)
                        if self.max_bytes and len(body) > self.max_bytes:
                            self.repo.mark_skipped(row["download_id"], http_status=status,
                                                   error=f"too_large: >{self.max_bytes} bytes")
                            self._count("skipped")
                            ok = True
                            return
                    etag = resp.headers.get("etag")
                    last_modified = resp.headers.get("last-modified")
            except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                # таймаут/обрыв — признак перегрузки или сети: повтор и тормоз домена
                throttled = isinstance(exc, httpx.TimeoutException)
                self._failed(row, None, f"{type(exc).__name__}: {exc}"[:300], throttled=throttled)
                return
            except httpx.TooManyRedirects as exc:
                self.repo.mark_gone(row["download_id"], http_status=None, error=f"redirect loop: {exc}"[:300])
                self._count("gone")
                return
            except httpx.HTTPError as exc:
                self._failed(row, None, f"{type(exc).__name__}: {exc}"[:300], throttled=False)
                return
            self._store(row, bytes(body), content_type, status, etag, last_modified, speculative)
            ok = True
        finally:
            self.throttle.release(domain, ok=ok, throttled=throttled)

    def _store(self, row, body: bytes, content_type: str, status: int,
               etag: Optional[str], last_modified: Optional[str], speculative: bool) -> None:
        url = row["source_url"]
        with self.store._lock:  # noqa: SLF001 — add и причина отказа под одним замком
            item = self.store.add(
                body=body, url=url, page_url=row["page_url"] or url, content_type=content_type,
                status=status, etag=etag, last_modified=last_modified,
                record_rejects=not speculative,
            )
            reason = self.store.last_reject
        if reason is not None:
            self.repo.mark_skipped(row["download_id"], http_status=status, error=reason)
            self._count("skipped")
            self._note_guess(row, hit=False)  # битые/крошечные байты — догадка не дала фото
            return
        image_id = item.db_id if item is not None else None
        sha = item.sha256 if item is not None else None
        if image_id is None and self.store.images is not None:
            found = ImageRepository(self.store.images.db).find_by_url(url)
            if found is not None:
                image_id, sha = int(found["image_id"]), found["sha256"]
        self.repo.mark_done(row["download_id"], http_status=status, image_id=image_id, sha256=sha)
        self._count("done")
        self._note_guess(row, hit=True)
        self._count("bytes", len(body))
        activity_log("download_ok", url, f"kind={row['kind']} bytes={len(body)}", level="ok")

    def _failed(self, row, http_status: Optional[int], error: str, *, throttled: bool,
                retry_in: Optional[float] = None) -> None:
        attempts = int(row["attempts"] or 1)
        delay = retry_in if retry_in is not None else backoff_delay(attempts, RETRY_BASE_SECONDS)
        final = self.repo.mark_failed(
            row["download_id"], attempts=attempts, http_status=http_status, error=error,
            retry_in=delay, max_attempts=self.max_attempts,
        )
        self._count("dead" if final == "dead" else "failed")
        activity_log("download_fail", row["source_url"], f"{error} → {final}",
                     level="warn" if throttled else "info")
