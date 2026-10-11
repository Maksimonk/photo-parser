"""Attach Playwright response listener and collect image bodies."""

from __future__ import annotations

from typing import Optional

from .filters import is_image
from .storage import ImageStore


class NetworkImageCapture:
    def __init__(self, store: ImageStore, page_url: str):
        self.store = store
        self.page_url = page_url
        self.seen_urls: set[str] = set()
        self.errors = 0

    def attach(self, page) -> None:
        page.on("response", lambda response: self._on_response(response))

    def _on_response(self, response) -> None:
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
            if not is_image(url, content_type):
                return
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
