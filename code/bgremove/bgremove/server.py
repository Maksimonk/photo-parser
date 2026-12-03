"""HTTP-сервис отделения фона (D-093): несколько программ и людей — один сервис с моделью.

Только стандартная библиотека (``ThreadingHTTPServer``): меньше зависимостей в образе.

* ``GET /health`` — без ключа: жив ли, какая модель, CPU / GPU, сколько запросов в работе.
* ``POST /v1/remove`` — с ключом: JSON (см. ``protocol``) или картинка телом → маска и снимок на белом.

Ключи — ``BGREMOVE_API_KEYS`` (через запятую; у каждого свой — заголовок ``Authorization: Bearer <ключ>``
или ``X-API-Key``). Без ключей сервис не стартует, если не разрешено явно ``BGREMOVE_ALLOW_ANONYMOUS=1``
(только для своей машины). ``BGREMOVE_WORKERS`` — сколько снимков считать одновременно (по умолчанию 1:
модель и так занимает все ядра / GPU), остальные ждут в очереди до ``BGREMOVE_QUEUE_TIMEOUT`` секунд.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from . import protocol
from .engine import Engine


class Config:
    def __init__(self, env: Optional[dict[str, str]] = None):
        env = dict(os.environ if env is None else env)
        self.host = env.get("BGREMOVE_HOST", "0.0.0.0")  # noqa: S104 — сервис в контейнере
        self.port = int(env.get("BGREMOVE_PORT", "8080"))
        self.keys = [k.strip() for k in env.get("BGREMOVE_API_KEYS", "").split(",") if k.strip()]
        self.anonymous = env.get("BGREMOVE_ALLOW_ANONYMOUS", "0") == "1"
        self.workers = max(1, int(env.get("BGREMOVE_WORKERS", "1")))
        self.queue_timeout = float(env.get("BGREMOVE_QUEUE_TIMEOUT", "180"))
        self.max_bytes = int(float(env.get("BGREMOVE_MAX_MB", "40")) * 1024 * 1024)
        self.models_dir = env.get("BGREMOVE_MODELS_DIR") or None
        self.device = env.get("BGREMOVE_DEVICE") or None
        self.threads = int(env.get("BGREMOVE_THREADS", "0"))
        self.download = env.get("BGREMOVE_DOWNLOAD", "1") == "1"


def key_id(key: str) -> str:
    """Кто прислал — в журнал не сам ключ, а короткий отпечаток."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class Service:
    def __init__(self, engine: Any, cfg: Config):
        self.engine = engine
        self.cfg = cfg
        self.slots = threading.BoundedSemaphore(cfg.workers)
        self.busy = 0
        self.waiting = 0
        self.done = 0
        self._count = threading.Lock()

    def allowed(self, headers: Any) -> Optional[str]:
        """Отпечаток ключа (или ``anon``), None — нет доступа."""
        if not self.cfg.keys:
            return "anon" if self.cfg.anonymous else None
        auth = headers.get("Authorization") or ""
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else (headers.get("X-API-Key") or "").strip()
        if not given:
            return None
        for key in self.cfg.keys:
            if hmac.compare_digest(given.encode(), key.encode()):
                return key_id(key)
        return None

    def health(self) -> dict[str, Any]:
        return {"ok": True, **self.engine.info(), "workers": self.cfg.workers, "busy": self.busy,
                "waiting": self.waiting, "done": self.done}

    def run(self, fn):
        with self._count:
            self.waiting += 1
        got = self.slots.acquire(timeout=self.cfg.queue_timeout)
        with self._count:
            self.waiting -= 1
            if got:
                self.busy += 1
        if not got:
            raise TimeoutError("очередь занята — повторите позже")
        try:
            return fn()
        finally:
            with self._count:
                self.busy -= 1
                self.done += 1
            self.slots.release()

    def remove_json(self, req: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(req, dict) or not req.get("image"):
            raise ValueError("нужно поле image (base64)")
        bgr = protocol.decode_image(protocol.unb64(str(req["image"])))
        h, w = bgr.shape[:2]
        outside = None
        if req.get("outside"):
            outside = protocol.decode_mask(protocol.unb64(str(req["outside"])))
            if outside.shape != (h, w):
                raise ValueError(f"outside: размер {outside.shape[1]}×{outside.shape[0]}, а снимок {w}×{h}")
        points = protocol.parse_points(req.get("points"))
        res = self.run(lambda: self.engine.remove(bgr, points, neighbours=protocol.parse_boxes(req.get("neighbours")),
                                                  outside=outside, trim=bool(req.get("trim", True)),
                                                  color=protocol.parse_color(req.get("color"))))
        want = req.get("return") or ["mask", "image"]
        out: dict[str, Any] = {"width": w, "height": h, "metrics": res.metrics, "engine": self.engine.info()}
        if "mask" in want:
            out["mask"] = protocol.b64(protocol.mask_png(res.mask))
        if "image" in want:
            out["image"] = protocol.b64(protocol.png(res.image))
        if "rgba" in want:
            out["rgba"] = protocol.b64(protocol.rgba_png(bgr, res.mask))
        return out

    def remove_raw(self, body: bytes, query: dict[str, list[str]]) -> bytes:
        bgr = protocol.decode_image(body)
        color = protocol.parse_color((query.get("color") or ["#FFFFFF"])[0])
        res = self.run(lambda: self.engine.remove(bgr, None, color=color))
        out = (query.get("out") or [""])[0]
        if out == "mask":
            return protocol.mask_png(res.mask)
        if out == "rgba":
            return protocol.rgba_png(bgr, res.mask)
        return protocol.png(res.image)


def handler_for(service: Service, log=print):
    class Handler(BaseHTTPRequestHandler):
        server_version = "bgremove/1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # журнал — свой, одной строкой на запрос
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict[str, Any]) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            if path in ("/health", "/v1/health"):
                self._json(200, service.health())
            else:
                self._json(404, {"error": "нет такого адреса: GET /health, POST /v1/remove"})

        def do_POST(self) -> None:  # noqa: N802
            started = time.time()
            url = urllib.parse.urlparse(self.path)
            who = service.allowed(self.headers)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            status = 200
            body = b""
            if 0 < length <= service.cfg.max_bytes:
                body = self.rfile.read(length)  # тело читается всегда — иначе соединение рвётся у клиента
            else:
                self.close_connection = True  # тело не читаем: соединение закрыть после ответа
            try:
                if url.path != "/v1/remove":
                    status = 404
                    return self._json(404, {"error": "нет такого адреса: POST /v1/remove"})
                if who is None:
                    status = 401
                    return self._json(401, {"error": "нужен ключ: Authorization: Bearer <ключ>"})
                if length <= 0 or length > service.cfg.max_bytes:
                    status = 413
                    return self._json(413, {"error": f"тело пустое или больше {service.cfg.max_bytes >> 20} МБ"})
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype.startswith("image/") or ctype == "application/octet-stream":
                    self._send(200, service.remove_raw(body, urllib.parse.parse_qs(url.query)), "image/png")
                else:
                    self._json(200, service.remove_json(json.loads(body)))
            except TimeoutError as exc:
                status = 503
                self._json(503, {"error": str(exc)})
            except (ValueError, json.JSONDecodeError) as exc:
                status = 400
                self._json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 — один запрос не роняет сервис
                status = 500
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            finally:
                log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.client_address[0]} key={who or '-'} "
                    f"{url.path} {length}B → {status} за {time.time() - started:.2f} с")

    return Handler


def serve(cfg: Optional[Config] = None, *, engine: Any = None, log=print) -> None:
    cfg = cfg or Config()
    if not cfg.keys and not cfg.anonymous:
        sys.exit("bgremove: задайте ключи BGREMOVE_API_KEYS=ключ1,ключ2 (или BGREMOVE_ALLOW_ANONYMOUS=1 "
                 "только для своей машины)")
    if engine is None:
        engine = Engine.load(cfg.models_dir, device=cfg.device, threads=cfg.threads, download=cfg.download, log=log)
    service = Service(engine, cfg)
    httpd = make_server(service, cfg.host, cfg.port, log=log)
    info = engine.info()
    log(f"bgremove: {info['model']} ({info['license']}) на {info['device']}, http://{cfg.host}:{cfg.port}, "
        f"ключей {len(cfg.keys)}, одновременно {cfg.workers}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


CLIENT_GONE = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # клиент сам закрыл соединение (оборвал запрос, сбросил keep-alive) — не ошибка сервиса
        if isinstance(sys.exc_info()[1], CLIENT_GONE):
            return
        super().handle_error(request, client_address)


def make_server(service: Service, host: str, port: int, *, log=print) -> ThreadingHTTPServer:
    return _Server((host, port), handler_for(service, log))


__all__ = ["Config", "Service", "serve", "make_server", "key_id"]
