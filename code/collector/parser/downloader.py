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
* проверка байтов и запись — тем же ``ImageStore`` (файл по номеру фото, одна транзакция).

Очередь живёт в SQLite: после ``kill -9`` недокачанное продолжится следующим
запуском (аренды возвращает ``release_stale``).
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Callable, Optional, Sequence
from urllib.parse import parse_qsl, urlparse

from . import netguard
from . import urls
from .activity import log as activity_log
from .db import DownloadRepository, ImageRepository
from .db.connection import is_transient_db_error
from .filters import is_image, is_svg, is_tracker, is_video
from .outcomes import parse_retry_after
from .throttle import DomainThrottle

SPECULATIVE = "speculative"
# догадки об «оригинале»: адрес выведен из миниатюры или из <a href="….jpg"> вокруг
# картинки (на MediaWiki это HTML-страница File:…). Вид — как в _DOM_CANDIDATES_JS.
GUESS_KINDS = frozenset({SPECULATIVE, "href-original"})
# столько промахов без единого попадания — и домен в этом прогоне больше не гадаем
GUESS_MISS_LIMIT = 5
# на одно фото целиком (соединение + тело); раньше — готово, место следующему
PER_ITEM_SECONDS = 30.0
VIDEO_KIND = "video"
VIDEO_MAX_BYTES = 500 * 1024 * 1024
VIDEO_SECONDS = 300.0
# сетевых отказов подряд (таймаут, обрыв) без единой загрузки — домен «вешает»
# не-браузерные клиенты: в этом прогоне его больше не трогаем, потоки — другим
DEAD_DOMAIN_FAILURES = 3
DEFAULT_WORKERS = 4
# фото не забываем (владелец, 4.12.2026): до 10 попыток за ~сутки, только после 10-й — dead.
# Пауза перед повтором после k-й неудачи — RETRY_SCHEDULE_SECONDS[k-1] (±10 %); Retry-After сервера
# (429/503) важнее расписания. Страницы считают попытки по-своему (DEFAULT_MAX_ATTEMPTS).
DOWNLOAD_MAX_ATTEMPTS = 10
RETRY_SCHEDULE_SECONDS = (60, 300, 900, 1800, 3600, 7200, 10800, 14400, 21600, 25200)


def retry_delay(attempts: int, *, rng: Any = None) -> float:
    """Пауза после ``attempts``-й неудачи: 1, 5, 15, 30 мин, 1, 2, 3, 4, 6, 7 ч (≈ 24 ч на 10 попыток)."""
    import random

    idx = min(max(int(attempts or 1), 1), len(RETRY_SCHEDULE_SECONDS)) - 1
    return RETRY_SCHEDULE_SECONDS[idx] * (rng or random).uniform(0.9, 1.1)

# картинка, которую браузер получил (ответ 200), но тело не прочиталось (вкладка закрылась, буфер
# Chrome очищен): докачиваем здесь с адресом страницы как Referer и куками домена. Тип ответа не
# решает (браузер уже видел картинку) — решают байты; ошибки — повтор с паузой, а не «failed» сразу
CAPTURE_RETRY_KIND = "capture-retry"
# аренда задания; поток продлевает её, пока качает (видео до VIDEO_SECONDS + ожидание темпа домена)
# сколько держать в памяти сохранённые куки хоста (cookie_jar), чтобы не читать базу на каждую картинку
JAR_CACHE_SECONDS = 60.0
LEASE_SECONDS = 300.0
LEASE_RENEW_SECONDS = 60.0
# «в этом прогоне не трогаем» (догадки на хосте без попаданий, папка без картинок) — не навсегда:
# задание откладывается на сутки без расхода попытки, следующий прогон попробует снова
RUN_SKIP_RETRY_SECONDS = 24 * 3600.0
# общий на все процессы предел загрузок с хоста (download_hosts, AIMD): после HOST_GROW_EVERY успехов
# подряд — +1, до HOST_CAP (у общего CDN — картинки ≥ SHARED_CDN_SITES сайтов — до HOST_CAP_SHARED_CDN);
# 429/503/таймаут — вдвое и пауза хоста (Retry-After или HOST_PAUSE_SECONDS). Страница его не ждёт:
# кандидаты сразу в очереди, предел проверяет только захват задания
HOST_GROW_EVERY = 10
HOST_CAP = 8
HOST_CAP_SHARED_CDN = 16
SHARED_CDN_SITES = 3
HOST_PAUSE_SECONDS = 30.0
HOST_TIMEOUT_PAUSE_SECONDS = 5.0
# столько ответов «не картинка» подряд из одной папки сайта (хост + 2 первых сегмента пути) без
# единой картинки — остальное из этой папки в этом прогоне не запрашиваем
NONIMAGE_PREFIX_LIMIT = 5
# счётчики, рекламные пиксели и синхронизация кук: не фото, а запрос к ним — ещё и «визит» с куками
# сайта. Дополняет filters.TRACKER_HOST_SUFFIXES (по данным failed/skipped на 4.12.2026)
AD_TRACKER_HOST_SUFFIXES = (
    "googlesyndication.com", "doubleclick.net", "adlooxtracking.ru", "adloox.com", "viadata.store",
    "tns-counter.ru", "acint.net", "top-fwz1.mail.ru", "top.mail.ru", "traffaret.com",
    "betweendigital.com", "an.yandex.ru", "bs.yandex.ru", "aidata.io", "weborama-tech.ru",
    "csi.gstatic.com", "videonow.ru", "bumlam.com", "adriver.ru", "programmatica.com", "pxltag.com",
    "dvgroup.com", "buzzoola.com", "counter.yadro.ru", "adfox.ru", "smi2.ru", "smi2.net",
    "telecid.ru", "digitaltarget.ru", "bidderstack.com", "ohmy.bid", "bidvol.com", "mediapunch.ru",
    "serving-sys.ru", "smartcallback.ru", "sbermarketing.ru", "event-tracking.samsung.com", "targetads.io",
    "kimberlite.io", "kraken.rambler.ru", "rmp.rakuten.com", "upravel.com", "rtbwave.com", "adx.opera.com",
    "ns1pcdn.net", "compute-pipe.com", "amc.yandex.ru", "ad.mail.ru",
)
_SYNC_QUERY_KEYS = frozenset({"sync_url", "redirect_url_sync", "cookiesync"})
# сегменты пути счётчиков и синхронизации кук: «сильные» — всегда, «слабые» — только у адреса без
# расширения картинки (/match/123/photo.jpg на спортивном сайте — фото, /match?uid= — синхронизация)
_TRACKER_SEGMENTS = frozenset({"sync", "rsync", "cm", "cm.gif", "s.gif", "set_cookie", "pagead",
                               "1p-user-list", "adserver.bs", "cookiesync"})
_WEAK_TRACKER_SEGMENTS = frozenset({"match", "pixel", "an", "count", "cnt", "event", "show"})
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".heic", ".bmp", ".tif", ".tiff")
_SVG_QUERY_KEYS = frozenset({"format", "fm", "output", "ext", "type"})


def looks_like_tracker(url: str) -> bool:
    """Трекер/счётчик/пиксель по адресу — решается до сети (без запроса и без кук сайта)."""
    if is_tracker(url):
        return True
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if any(host == s or host.endswith("." + s) for s in AD_TRACKER_HOST_SUFFIXES):
        return True
    path = parsed.path.lower()
    if "cookiesync" in path or path.rstrip("/").endswith("/rsync"):
        return True
    segments = [p for p in path.split("/") if p]
    if any(p in _TRACKER_SEGMENTS for p in segments):
        return True
    if not path.endswith(_IMAGE_EXTS) and any(p in _WEAK_TRACKER_SEGMENTS for p in segments):
        return True
    return any(k.lower() in _SYNC_QUERY_KEYS for k, _v in parse_qsl(parsed.query, keep_blank_values=True))


def looks_like_svg(url: str) -> bool:
    """Вектор по адресу: ``….svg``, сегмент пути ``/svg`` (аватарки api.dicebear.com/…/svg?seed=),
    ``?format=svg``. Такие адреса не запрашиваем: SVG всё равно не фото."""
    if is_svg(url):
        return True
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if "svg" in parsed.path.lower().split("/"):
        return True
    return any(k.lower() in _SVG_QUERY_KEYS and v.lower() == "svg"
               for k, v in parse_qsl(parsed.query, keep_blank_values=True))


def folder_of(url: str) -> Optional[str]:
    """«Папка» адреса для счётчика «не картинка»: хост + до двух первых сегментов пути (без имени файла)."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    parts = [p for p in parsed.path.split("/") if p][:-1][:2]
    return "/".join([host, *parts])


def _binaryish(content_type: str) -> bool:
    ct = (content_type or "").lower().split(";")[0].strip()
    return ct in ("", "application/octet-stream", "binary/octet-stream", "application/binary")


class _LeaseLost(Exception):
    """Аренду задания перехватил другой поток/процесс: результат не записываем."""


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
        max_attempts: int = DOWNLOAD_MAX_ATTEMPTS,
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
        self._jar_cache: dict[tuple, tuple[float, dict[str, str]]] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._idle = threading.Semaphore(0)
        self._threads: list[threading.Thread] = []
        self._busy = 0
        self._busy_lock = threading.Lock()
        self.stats = {"done": 0, "gone": 0, "failed": 0, "skipped": 0, "dead": 0, "bytes": 0}
        self._stats_lock = threading.Lock()
        # домен → сетевые отказы подряд; домены с удачной загрузкой; «не отвечает»
        self._net_fail: dict[str, int] = {}
        self._net_ok: set[str] = set()
        self.dead_domains: set[str] = set()
        self._offline = threading.Event()  # поток увидел, что связи нет
        self.per_item_seconds = PER_ITEM_SECONDS
        # видео (video_mode=frames): свой потолок размера и времени на файл
        self.video_max_bytes = VIDEO_MAX_BYTES
        self.video_seconds = VIDEO_SECONDS
        # домен → промахи догадок; домены, где догадка хоть раз подтвердилась
        self._guess_misses: dict[str, int] = {}
        self._guess_hits: set[str] = set()
        self._guess_lock = threading.Lock()
        # «папка» сайта → ответы «не картинка» подряд; папки, отдавшие хоть одну картинку
        self._folder_misses: dict[str, int] = {}
        self._folder_hits: set[str] = set()
        # хост → (успехов подряд в этом процессе, с какого времени серия) — для общего роста предела
        self._host_streak: dict[str, tuple[int, float]] = {}
        self.lease_seconds = LEASE_SECONDS
        self.lease_renew_seconds = LEASE_RENEW_SECONDS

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

    def drain(self, timeout: Optional[float] = None, *, stall_seconds: float = 90.0,
              retry_within: float = 60.0, progress_every: float = 5.0,
              progress: bool = False, should_stop: Optional[Callable[[], bool]] = None) -> bool:
        """Докачать очередь. True — работы не осталось; False — застой/лимит (остаток в БД).

        Общего лимита по умолчанию нет: ждём, пока есть движение. Каждое фото и так
        ограничено ``per_item_seconds``. Повторы, назначенные в ближайшие
        ``retry_within`` с, тоже дожидаемся (зачем ждать следующего прогона).
        Ни одной завершённой загрузки за ``stall_seconds`` — выходим. Домены «не
        отвечает» не ждём. ``timeout`` — необязательный общий потолок.

        Свои ``in_progress`` при простаивающем пуле — осиротевшие аренды (захват
        прошёл, а до обработки дело не дошло): они возвращаются в очередь.

        ``should_stop`` — просьба остановиться (``scraper stop``, «Остановить сбор» в дашборде):
        докачка прерывается, остаток ждёт в очереди следующего прогона.
        """
        started = time.monotonic()
        deadline = started + timeout if timeout else None
        last_progress = started
        last_print = started
        finished = self._finished()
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
            left = self.repo.remaining(retry_within=retry_within,
                                       exclude_domains=sorted(self.dead_domains))
            if busy == 0 and left == 0:
                return True
            now = time.monotonic()
            done_now = self._finished()
            if done_now != finished:
                finished, last_progress = done_now, now
            if progress and now - last_print >= progress_every:
                last_print = now
                st = self.stats
                print(f"[*] Загрузки: осталось {left}, в работе {busy}, скачано {st['done']}, "
                      f"нет/пропуск {st['gone'] + st['skipped']}, ошибки {st['failed'] + st['dead']}"
                      f" · {now - started:.0f} с", flush=True)
            if now - last_progress >= stall_seconds:
                print(f"[!] Загрузки: {stall_seconds:.0f} с без движения — остаток {left} "
                      "в очереди до следующего прогона", flush=True)
                return False
            if deadline is not None and now >= deadline:
                return False
            if should_stop is not None and should_stop():
                print(f"[*] Остановка: докачку прервал, остаток {left} — в очереди до следующего прогона",
                      flush=True)
                return False
            self.wake()
            time.sleep(0.2)

    def _finished(self) -> int:
        st = self.stats
        return st["done"] + st["gone"] + st["skipped"] + st["failed"] + st["dead"]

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
        out: dict[str, str] = dict(self._jar_cookies(url))
        with self._cookie_lock:
            for domain, jar in self._cookies.items():
                if host == domain or host.endswith("." + domain):
                    out.update(jar)  # переданные со страницы — свежее сохранённых
        return out

    def _jar_cookies(self, url: str) -> dict[str, str]:
        """Сохранённые куки общего браузера (``cookie_jar.for_url``) — загрузка выглядит как та же
        сессия, меньше 403 и капч. Кэш на хост ~60 с, чтобы не ходить в базу за каждой картинкой.

        Берём куки корня сайта (path=/): куки узкого пути не отправляем — лишнего не шлём никогда.
        Нет модуля или таблицы (старая база, ветка до слияния) — без кук, загрузка не падает.
        Значения кук не пишем ни в журнал, ни в ошибки.
        """
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if not host:
            return {}
        key = (parsed.scheme or "https", host, parsed.port)
        now = time.monotonic()
        with self._cookie_lock:
            hit = self._jar_cache.get(key)
            if hit is not None and hit[0] > now:
                return hit[1]
        jar: dict[str, str] = {}
        try:
            from . import cookie_jar  # модуль агента D; до слияния его может не быть

            db = getattr(self.repo, "db", None)
            if db is not None:
                root = f"{key[0]}://{parsed.netloc}/"
                with getattr(db, "_lock", contextlib.nullcontext()):  # соединение общее для потоков
                    got = cookie_jar.for_url(db, root)
                jar = {str(k): str(v) for k, v in dict(got or {}).items()}
        except Exception:  # ImportError, нет таблицы (OperationalError/DatabaseError) — без кук
            jar = {}
        with self._cookie_lock:
            self._jar_cache[key] = (now + JAR_CACHE_SECONDS, jar)
        return jar

    # --- рабочий цикл ---------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            if getattr(self.store, "fatal_error", None) is not None:
                return  # диск/БД отказали — обход сам остановится, не жжём попытки
            if self._offline.is_set() or netguard.guard().down:
                # нет связи: ждём вместе со сбором (сообщение печатает один поток)
                if netguard.guard().wait_until_online(should_stop=self._stop.is_set) is None:
                    return
                self._offline.clear()
            # «занят» — до захвата: drain не должен увидеть пустой пул при уже взятой строке
            with self._busy_lock:
                self._busy += 1
            try:
                # занятые темпом и «не отвечающие» домены — мимо: поток берёт другую работу
                skip = set(self.throttle.busy_domains()) | self.dead_domains
                row = self.repo.claim(self.owner, lease_seconds=self.lease_seconds,
                                      exclude_domains=sorted(skip))
            except Exception:  # noqa: BLE001 — БД занята: подождём
                row = None
            if row is None:
                with self._busy_lock:
                    self._busy -= 1
                # своё enqueue и drain будят поток сразу (wake); простой — реже опросов базы
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            try:
                self._process(row)
            except _LeaseLost:
                pass  # задание уже у другого: ни вердикта, ни записи
            except Exception as exc:  # noqa: BLE001 — одна загрузка не роняет пул
                try:
                    if self._not_the_files_fault(exc):
                        # диск полон / база занята — не вина файла: задание обратно в очередь
                        # без расхода попытки (раньше после max_attempts такое становилось dead)
                        self.repo.release_download(row["download_id"])
                    else:
                        self._failed(row, None, f"{type(exc).__name__}: {exc}", throttled=False)
                except Exception:  # noqa: BLE001 — и запись ошибки (база занята) не убивает поток:
                    pass           # аренда строки истечёт, её возьмут снова
            finally:
                with self._busy_lock:
                    self._busy -= 1

    @staticmethod
    def _not_the_files_fault(exc: BaseException) -> bool:
        from .storage import StorageFatal

        return isinstance(exc, StorageFatal) or is_transient_db_error(exc)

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

    # --- «папки» без картинок ------------------------------------------------

    def _folder_off(self, folder: Optional[str]) -> bool:
        if not folder:
            return False
        with self._guess_lock:
            return (folder not in self._folder_hits
                    and self._folder_misses.get(folder, 0) >= NONIMAGE_PREFIX_LIMIT)

    def _note_folder(self, row, *, image: bool) -> None:
        if row["kind"] in (VIDEO_KIND, CAPTURE_RETRY_KIND):
            return
        folder = folder_of(row["source_url"])
        if not folder:
            return
        with self._guess_lock:
            if image:
                self._folder_hits.add(folder)
                self._folder_misses.pop(folder, None)
                return
            misses = self._folder_misses.get(folder, 0) + 1
            self._folder_misses[folder] = misses
            turned_off = misses == NONIMAGE_PREFIX_LIMIT and folder not in self._folder_hits
        if turned_off:
            activity_log("nonimage_folder_off", folder,
                         f"{NONIMAGE_PREFIX_LIMIT} ответов «не картинка» подряд — дальше в этом прогоне "
                         "из этой папки не запрашиваем", level="info")

    def _defer(self, row, error: str) -> None:
        """Не в этом прогоне — но и не навсегда: повтор через сутки, попытка не расходуется."""
        self.repo.defer(row["download_id"], retry_in=RUN_SKIP_RETRY_SECONDS, error=error)
        self._count("skipped")

    def _prefilter(self, row) -> bool:
        """Решение без сети. True — задание закрыто, запрос не нужен."""
        url = row["source_url"]
        if looks_like_tracker(url):
            # счётчик/пиксель: запрос к нему — «визит» с куками сайта, а фото там нет
            self.repo.mark_skipped(row["download_id"], http_status=None, error="tracker (без запроса)")
            self._count("skipped")
            return True
        if row["kind"] != VIDEO_KIND and looks_like_svg(url):
            self.repo.mark_skipped(row["download_id"], http_status=None, error="svg (без запроса)")
            self._count("skipped")
            return True
        guess_domain = self._guess_domain(row)
        if guess_domain is not None and self._guessing_off(guess_domain):
            # ни запроса, ни паузы домена: догадки на этом хосте в этом прогоне не работают
            self._defer(row, f"guess_off: {GUESS_MISS_LIMIT} misses on {guess_domain}")
            return True
        if row["kind"] not in (VIDEO_KIND, CAPTURE_RETRY_KIND):
            folder = folder_of(url)
            if self._folder_off(folder):
                self._defer(row, f"nonimage_off: {NONIMAGE_PREFIX_LIMIT} non-images in {folder}")
                return True
        return False

    def _lease_keeper(self, row) -> Callable[[], None]:
        """Аренда — на время загрузки: видео (до VIDEO_SECONDS) и ожидание темпа домена бывают
        дольше LEASE_SECONDS. Продлеваем не чаще раза в ``lease_renew_seconds`` (обычная картинка
        укладывается без лишней записи в базу). Перехватил другой — дальше не качаем и не пишем."""
        renewed = [time.time()]

        def keep() -> None:
            now = time.time()
            if now - renewed[0] < self.lease_renew_seconds:
                return
            if not self.repo.extend_lease(row["download_id"], self.owner, self.lease_seconds):
                raise _LeaseLost(row["download_id"])
            renewed[0] = now

        return keep

    def _process(self, row) -> None:
        import httpx

        url = row["source_url"]
        speculative = row["kind"] == SPECULATIVE
        capture_retry = row["kind"] == CAPTURE_RETRY_KIND
        if self._prefilter(row):
            return
        keep_lease = self._lease_keeper(row)
        domain = self.throttle.acquire(url)
        ok = False
        throttled = False
        retry = None
        fetched = False
        status_throttled = False  # 429/503 (а не таймаут)
        try:
            # пока ждали очередь домена, загрузчик могли остановить (stop закрыл клиент):
            # задание — обратно в очередь, а не «failed: 'NoneType' has no attribute 'stream'»
            client = self._client
            if client is None or self._stop.is_set():
                self.repo.release_download(row["download_id"])
                return
            keep_lease()  # ожидание темпа домена могло съесть часть аренды
            headers = {}
            if row["page_url"]:
                headers["Referer"] = row["page_url"]
            try:
                with client.stream("GET", url, headers=headers,
                                         cookies=self._cookies_for(url) or None) as resp:
                    status = resp.status_code
                    if status in (404, 410):
                        self.repo.mark_gone(row["download_id"], http_status=status, error=f"HTTP {status}")
                        self._count("gone")
                        self._note_guess(row, hit=False)
                        ok = True  # сервер ответил штатно — домен не тормозим
                        return
                    if status in (429, 503):
                        throttled = status_throttled = True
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
                    is_video_job = row["kind"] == VIDEO_KIND
                    if is_video_job:
                        from .videos import looks_like_video

                        wrong = not looks_like_video(final_url, content_type)
                    elif capture_retry:
                        # браузер уже видел здесь картинку: тип ответа не решает, решают байты
                        # (S3/CDN отдают application/octet-stream без расширения)
                        wrong = is_video(final_url, content_type) or looks_like_svg(final_url)
                        if not wrong and not is_image(final_url, content_type) and not _binaryish(content_type):
                            # вместо картинки — HTML/JSON (заглушка, защита от ботов): не вердикт
                            # навсегда, а повтор с паузой; после max_attempts — dead
                            self._failed(row, status, f"not an image yet: {content_type[:60]}", throttled=False)
                            ok = True
                            return
                    else:
                        wrong = is_video(final_url, content_type) or not is_image(final_url, content_type)
                    if wrong:
                        self.repo.mark_skipped(row["download_id"], http_status=status,
                                               error=f"not an image: {content_type[:60]}")
                        self._count("skipped")
                        self._note_guess(row, hit=False)
                        self._note_folder(row, image=False)
                        ok = True
                        return
                    declared = int(resp.headers.get("content-length") or 0)
                    cap = self.video_max_bytes if is_video_job else self.max_bytes
                    if cap and declared > cap:
                        self.repo.mark_skipped(row["download_id"], http_status=status,
                                               error=f"too_large: {declared} bytes")
                        self._count("skipped")
                        ok = True
                        return
                    body = bytearray()
                    limit_s = self.video_seconds if is_video_job else self.per_item_seconds
                    deadline = time.monotonic() + limit_s
                    for chunk in resp.iter_bytes():
                        if time.monotonic() > deadline:
                            raise httpx.ReadTimeout(f"дольше {limit_s:.0f} с на файл")
                        keep_lease()
                        body.extend(chunk)
                        if cap and len(body) > cap:
                            self.repo.mark_skipped(row["download_id"], http_status=status,
                                                   error=f"too_large: >{cap} bytes")
                            self._count("skipped")
                            ok = True
                            return
                    etag = resp.headers.get("etag")
                    last_modified = resp.headers.get("last-modified")
            except (httpx.TimeoutException, httpx.RemoteProtocolError, httpx.ReadError,
                    httpx.ConnectError) as exc:
                if netguard.guard().offline_now(exc, [url]):
                    # пропал интернет: не «домен не отвечает» и не неудача файла —
                    # задание обратно в очередь без попытки, поток подождёт связь
                    self.repo.release_download(row["download_id"])
                    self._offline.set()
                    return
                # таймаут/обрыв — признак перегрузки или сети: повтор и тормоз домена
                throttled = isinstance(exc, httpx.TimeoutException)
                self._failed(row, None, f"{type(exc).__name__}: {exc}"[:300], throttled=throttled)
                self._note_network(row["domain"] or domain, ok=False)
                return
            except httpx.TooManyRedirects as exc:
                self.repo.mark_gone(row["download_id"], http_status=None, error=f"redirect loop: {exc}"[:300])
                self._count("gone")
                return
            except httpx.HTTPError as exc:
                self._failed(row, None, f"{type(exc).__name__}: {exc}"[:300], throttled=False)
                return
            if is_video_job:
                self._store_video(row, bytes(body), content_type, status)
            else:
                self._store(row, bytes(body), content_type, status, etag, last_modified, speculative)
            ok = True
            fetched = True
        finally:
            self.throttle.release(domain, ok=ok, throttled=throttled)
            self._host_result(row["domain"], fetched=fetched, throttled=throttled, retry_after=retry,
                              status_throttle=status_throttled)

    def _note_network(self, domain: Optional[str], *, ok: bool) -> None:
        if not domain:
            return
        with self._guess_lock:
            if ok:
                self._net_ok.add(domain)
                self._net_fail.pop(domain, None)
                return
            if domain in self._net_ok:
                return  # отдавал фото — значит, временный сбой, не «вешает»
            n = self._net_fail.get(domain, 0) + 1
            self._net_fail[domain] = n
            dead = n >= DEAD_DOMAIN_FAILURES and domain not in self.dead_domains
            if dead:
                self.dead_domains.add(domain)
        if dead:
            print(f"[!] {domain}: {n} отказа подряд, ни одного фото — загрузчику не отвечает; "
                  "его фото остаются в очереди до следующего прогона", flush=True)
            activity_log("download_domain_dead", domain, f"failures={n}", level="warn")

    # --- общий на все процессы темп хоста (download_hosts) -------------------------------------

    def _host_result(self, host: Optional[str], *, fetched: bool, throttled: bool,
                     retry_after: Optional[float], status_throttle: bool = False) -> None:
        """Итог загрузки — в общий темп хоста: тормоз сразу, рост — после серии своих успехов."""
        if not host:
            return
        try:
            if throttled:
                with self._guess_lock:
                    self._host_streak[host] = (0, time.time())
                # Retry-After сервера; без него 429/503 — HOST_PAUSE_SECONDS, таймаут — короче
                pause = retry_after if retry_after is not None else (
                    HOST_PAUSE_SECONDS if status_throttle else HOST_TIMEOUT_PAUSE_SECONDS)
                self.repo.host_throttle(host, pause_seconds=max(1.0, float(pause)))
                return
            if not fetched:
                return
            with self._guess_lock:
                count, since = self._host_streak.get(host, (0, time.time()))
                count += 1
                grow = count >= HOST_GROW_EVERY
                self._host_streak[host] = (0, time.time()) if grow else (count, since)
            if grow:
                cap = HOST_CAP_SHARED_CDN if self.repo.host_page_domains(host) >= SHARED_CDN_SITES else HOST_CAP
                self.repo.host_grow(host, successes=count, since=since, cap=cap,
                                    floor_delay=float(getattr(self.throttle, "min_delay", 0.0) or 0.0))
        except Exception:  # noqa: BLE001 — темп хоста не повод ронять загрузку (база занята — в другой раз)
            pass

    def _store_video(self, row, body: bytes, content_type: str, status: int) -> None:
        from .videos import store_video

        _, sha = store_video(self.repo.db, body=body, url=row["source_url"], page_url=row["page_url"],
                             content_type=content_type, run_id=row["run_id"])
        self.repo.mark_done(row["download_id"], http_status=status, image_id=None, sha256=sha)
        self._count("done")
        self._count("bytes", len(body))
        activity_log("video_ok", row["source_url"], f"bytes={len(body)} sha={sha[:12]}", level="ok")

    def _store(self, row, body: bytes, content_type: str, status: int,
               etag: Optional[str], last_modified: Optional[str], speculative: bool) -> None:
        url = row["source_url"]
        # без общего замка снаружи: проверка байтов идёт параллельно, причина отказа — своя у потока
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
        self._note_network(row["domain"], ok=True)
        # попадание догадки — только новый файл: те же байты, что уже есть (дубль миниатюры
        # или заглушка CDN), «оригинала» не дали, и угадывание на таком хосте не должно жить вечно
        self._note_guess(row, hit=item is not None)
        self._note_folder(row, image=True)
        self._count("bytes", len(body))
        activity_log("download_ok", url, f"kind={row['kind']} bytes={len(body)}", level="ok")

    def _failed(self, row, http_status: Optional[int], error: str, *, throttled: bool,
                retry_in: Optional[float] = None) -> None:
        attempts = int(row["attempts"] or 1)
        delay = retry_in if retry_in is not None else retry_delay(attempts)
        final = self.repo.mark_failed(
            row["download_id"], attempts=attempts, http_status=http_status, error=error,
            retry_in=delay, max_attempts=self.max_attempts,
        )
        self._count("dead" if final == "dead" else "failed")
        activity_log("download_fail", row["source_url"], f"{error} → {final}",
                     level="warn" if throttled else "info")


def drain_due(db, *, seconds: float = 120.0, workers: int = 4, log: Callable[[str], None] = print,
              should_stop: Optional[Callable[[], bool]] = None) -> dict[str, int]:
    """Докачать загрузки, срок повтора которых уже настал, — между проходами автосбора (``watch``) и
    бесконечного парсинга (``monitor``), когда своего прогона с загрузчиком нет. Повторы по расписанию
    (1 мин … 7 ч) так действительно происходят, а не ждут следующей открытой страницы.

    Не дольше ``seconds``; пусто — сразу выход без потоков и сети. Те же правила, что у загрузчика
    прогона: темп хоста общий для всех процессов, байты проверяет ``ImageStore`` (порог размера — из
    настроек), sha256 и подписи — как всегда."""
    from .locks import owner_id
    from .storage import ImageStore

    repo = DownloadRepository(db)
    try:
        due = repo.remaining(retry_within=0.0)
    except Exception as exc:  # noqa: BLE001 — база занята: в следующий раз (вызывающий не падает)
        log(f"[!] Загрузки: очередь не прочиталась ({type(exc).__name__}) — повторю позже")
        return {"due": 0, "done": 0, "left": 0}
    if not due:
        return {"due": 0, "done": 0, "left": 0}
    store = ImageStore(run_no=None, images=ImageRepository(db))
    dl = HttpDownloader(store, repo, DomainThrottle(min_delay=0.1, start_concurrency=2, max_concurrency=8),
                        owner=owner_id(), workers=workers)
    log(f"[*] Загрузки: докачиваю {due} с наступившим сроком повтора (до {int(seconds)} с)")
    dl.start()
    try:
        dl.drain(timeout=seconds, retry_within=0.0, stall_seconds=min(60.0, seconds), should_stop=should_stop)
    finally:
        dl.stop()
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass
    left = repo.remaining(retry_within=0.0)
    st = dl.stats
    if st["done"] or st["dead"]:
        log(f"[+] Загрузки: докачано {st['done']}, окончательно не удалось {st['dead']}, ждут срока/повтора {left}")
    return {"due": due, "done": st["done"], "left": left}
