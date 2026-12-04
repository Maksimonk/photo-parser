"""Клиент сервиса (D-093): только стандартная библиотека + numpy / OpenCV.

Снимок уходит в PNG (без потерь), назад приходит маска; белый фон клиент накладывает сам
(``cutout.compose``) — так пиксели человека гарантированно те же, что были у клиента.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional, Sequence

import numpy as np

from . import protocol


class ServiceError(RuntimeError):
    """Ошибка вызова сервиса; ``transient`` — сервис недоступен (нет связи, таймаут, 5xx, ключ не принят, лимит),
    а не плохой запрос одного снимка."""

    def __init__(self, message: str, *, transient: bool = True):
        super().__init__(message)
        self.transient = transient


class Client:
    def __init__(self, url: str, key: str = "", *, timeout: float = 300.0):
        self.url = url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def _headers(self, ctype: str) -> dict[str, str]:
        out = {"Content-Type": ctype, "User-Agent": "bgremove-client/1"}
        if self.key:
            out["Authorization"] = f"Bearer {self.key}"
        return out

    def _call(self, path: str, body: Optional[bytes] = None, ctype: str = "application/json") -> bytes:
        req = urllib.request.Request(self.url + path, data=body, headers=self._headers(ctype),
                                     method="POST" if body is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 — адрес из настроек
                return resp.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("error")
            except Exception:  # noqa: BLE001
                detail = exc.reason
            raise ServiceError(f"сервис фона: HTTP {exc.code}: {detail}", transient=exc.code >= 500 or exc.code in (401, 403, 429)) from None
        except (urllib.error.URLError, OSError) as exc:
            raise ServiceError(f"сервис фона недоступен ({self.url}): {exc}") from None

    def health(self) -> dict[str, Any]:
        return json.loads(self._call("/health"))

    def info(self) -> dict[str, Any]:
        return {**self.health(), "url": self.url}

    def mask(self, bgr: np.ndarray, points: Optional[np.ndarray] = None, *,
             neighbours: Sequence[Sequence[float]] = (), outside: Optional[np.ndarray] = None,
             trim: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        """Маска человека (uint8 0/1) в размере снимка и ответ сервиса без картинок."""
        req: dict[str, Any] = {"image": protocol.b64(protocol.png(bgr[..., :3])), "trim": trim, "return": ["mask"]}
        if points is not None:
            req["points"] = np.round(np.asarray(points)[:, :2], 2).tolist()
        if neighbours:
            req["neighbours"] = [[float(v) for v in b] for b in neighbours]
        if outside is not None and outside.any():
            req["outside"] = protocol.b64(protocol.mask_png(outside))
        data = json.loads(self._call("/v1/remove", json.dumps(req).encode()))
        mask = protocol.decode_mask(protocol.unb64(data.pop("mask")))
        if mask.shape != bgr.shape[:2]:
            raise ServiceError(f"сервис фона вернул маску {mask.shape}, а снимок {bgr.shape[:2]}")
        return mask, data


__all__ = ["Client", "ServiceError"]
