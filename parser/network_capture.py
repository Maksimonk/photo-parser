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
            headers = response.headers or {}
            content_type = headers.get("content-type", "")
            if not is_image(url, content_type):
                return
            # skip failed responses
            status = response.status
            if status >= 400:
                return
            body = response.body()
            self.seen_urls.add(url)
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
            )
        except Exception:  # noqa: BLE001 — best-effort capture
            self.errors += 1
