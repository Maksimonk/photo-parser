"""Attach Playwright response listener and collect image bodies."""

from __future__ import annotations

import threading
import time
from typing import Optional

from .filters import is_image
from .storage import ImageStore

# запрос картинки, на который так и не пришло событие (вкладку закрыли), — забыть
STALE_INFLIGHT_SECONDS = 15.0


class NetworkImageCapture:
    def __init__(self, store: ImageStore, page_url: str):
        self.store = store
        self.page_url = page_url
        self.seen_urls: set[str] = set()
        self.errors = 0
        # сеть самой страницы: сколько image-ответов пришло и что ещё в полёте.
        # «Тишина» страницы считается по ним, а не по store.saved: туда же пишет
        # фоновый загрузчик, и его работа не значит, что страница ещё грузится.
        self.responses = 0
        # видео-ответы страницы (video_mode=frames качает их целиком отдельно)
        self.video_urls: set[str] = set()
        self._inflight: dict[int, float] = {}
        self._lock = threading.Lock()

    def attach(self, page) -> None:
        page.on("response", lambda response: self._on_response(response))
        page.on("request", self._on_request)
        page.on("requestfinished", self._on_request_done)
        page.on("requestfailed", self._on_request_failed)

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

    def _on_response(self, response) -> None:
        if getattr(self, "paused", False):
            return  # браузер ушёл на чужую страницу (stay.py) — её картинки не засчитываем
        try:
            url = response.url
            if url in self.seen_urls:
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
            if not is_image(url, content_type):
                return
            self.responses += 1
            status = response.status
            if 300 <= status < 400:
                # у редиректа нет тела; конечный ответ придёт отдельным событием
                return
            if status >= 400:
                # страница просила картинку, сервер отказал — это часть истории URL
                self.store.record_failure(
                    url=url, page_url=self.page_url, http_status=status,
                    error=f"HTTP {status}",
                )
                self.seen_urls.add(url)
                return
            try:
                body = response.body()
            except Exception as e:  # noqa: BLE001 — вкладка закрылась, ресурс вытеснен из кэша…
                self.errors += 1
                self.store.record_failure(
                    url=url, page_url=self.page_url, http_status=status,
                    error=f"{type(e).__name__}: {e}"[:500],
                )
                return
            frame_url: Optional[str] = None
            try:
                frame = response.frame
                if frame is not None:
                    frame_url = frame.url
            except Exception:  # noqa: BLE001
                frame_url = None
            self.store.add(
                body=body,
                url=url,
                page_url=self.page_url,
                content_type=content_type,
                status=status,
                frame_url=frame_url,
                etag=headers.get("etag"),
                last_modified=headers.get("last-modified"),
            )
            # в seen только после успешной записи: иначе сбой диска навсегда теряет URL
            self.seen_urls.add(url)
        except Exception:  # noqa: BLE001 — best-effort capture
            self.errors += 1
