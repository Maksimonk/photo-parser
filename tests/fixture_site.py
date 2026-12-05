"""Локальный сайт-фикстура для офлайн-тестов сбора, бенчмарка и crash-теста.

Статические страницы лежат в ``tests/fixtures/site/*.html``, картинки рисуются
на лету (детерминированно по имени), поэтому в git нет бинарников.

Маршруты:

* ``/<page>.html`` — страницы из ``tests/fixtures/site``;
* ``/img/<name>.<ext>?w=&h=`` — уникальная картинка (jpg/png/webp/gif/avif);
* ``/redirect/<n>?to=/path`` — цепочка 302 длиной n; ``/redirect-loop/a`` ↔ ``b``;
* ``/moved/<path>`` — 301 на ``/<path>``;
* ``/status/<code>`` — ответ с кодом (429/503 с ``Retry-After``); ``/empty-status/<code>`` — без тела;
* ``/slow/<ms>/<path>`` — задержка перед ответом;
* ``/special/<name>`` — «плохие» картинки: пустая, HTML вместо JPEG, обрезанная,
  огромная, пиксель, иконка, SVG, анимированные GIF/WebP, CMYK, EXIF-поворот;
* ``/robots.txt`` — с ``Crawl-delay`` и запретом ``/private/``;
* ``/fan/index.html`` → ``/fan/<n>.html`` (``FAN_PAGES`` статей, отвечают с задержкой
  ``FAN_DELAY``, ссылаются друг на друга) — «сайт» для нескольких браузеров сразу;
  ``SiteStats`` считает одновременные запросы и время начала каждого;
* ``/__stats`` — JSON-счётчики запросов (для проверки вежливости и дедупа).

Запуск вручную: ``python tests/fixture_site.py --port 8000``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import socket
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "site")
# /fan/: статей и сколько секунд сервер «думает» над каждой
FAN_PAGES = 8
FAN_DELAY = 2.0

_IMAGE_TYPES = {
    "jpg": ("JPEG", "image/jpeg"),
    "jpeg": ("JPEG", "image/jpeg"),
    "png": ("PNG", "image/png"),
    "webp": ("WEBP", "image/webp"),
    "gif": ("GIF", "image/gif"),
    "avif": ("AVIF", "image/avif"),
}


def _rng(name: str) -> random.Random:
    seed = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(seed)


def draw_image(name: str, width: int = 640, height: int = 480, mode: str = "RGB"):
    """Детерминированная «фотография»: фон + прямоугольники и круги.

    Разные имена дают разные sha256 и разные pHash: фигуры крупные и случайные.
    """
    from PIL import Image, ImageDraw

    rng = _rng(name)
    bg = tuple(rng.randint(0, 255) for _ in range(3))
    im = Image.new("RGB", (max(1, width), max(1, height)), bg)
    draw = ImageDraw.Draw(im)
    for _ in range(12):
        x0, y0 = rng.randint(0, width), rng.randint(0, height)
        x1, y1 = x0 + rng.randint(width // 8 + 1, width // 2 + 2), y0 + rng.randint(height // 8 + 1, height // 2 + 2)
        color = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color)
    if mode != "RGB":
        im = im.convert(mode)
    return im


def encode_image(name: str, ext: str, width: int = 640, height: int = 480) -> tuple[bytes, str]:
    fmt, ctype = _IMAGE_TYPES[ext]
    im = draw_image(name, width, height)
    buf = io.BytesIO()
    kwargs = {"quality": 85} if fmt in ("JPEG", "WEBP", "AVIF") else {}
    im.save(buf, format=fmt, **kwargs)
    return buf.getvalue(), ctype


def _special(name: str) -> Optional[tuple[int, dict[str, str], bytes]]:
    """Заведомо проблемные ответы. (status, headers, body) или None."""
    from PIL import Image

    if name == "zero.jpg":
        return 200, {"Content-Type": "image/jpeg"}, b""
    if name == "html.jpg":
        body = b"<!doctype html><html><body><h1>Not an image</h1></body></html>"
        return 200, {"Content-Type": "image/jpeg"}, body
    if name == "html-ct.jpg":
        body = b"<!doctype html><html><body>login required</body></html>"
        return 200, {"Content-Type": "text/html; charset=utf-8"}, body
    if name == "no-ct.jpg":
        body, _ = encode_image("no-ct", "jpg")
        return 200, {}, body
    if name == "octet.jpg":
        body, _ = encode_image("octet", "jpg")
        return 200, {"Content-Type": "application/octet-stream"}, body
    if name == "huge.jpg":
        body, ctype = encode_image("huge", "jpg", 6000, 4000)
        return 200, {"Content-Type": ctype}, body
    if name == "pixel.gif":
        buf = io.BytesIO()
        Image.new("RGB", (1, 1), (255, 255, 255)).save(buf, format="GIF")
        return 200, {"Content-Type": "image/gif"}, buf.getvalue()
    if name == "icon.png":
        body, ctype = encode_image("icon", "png", 16, 16)
        return 200, {"Content-Type": ctype}, body
    if name == "logo.svg":
        body = (
            b'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="80">'
            b'<rect width="200" height="80" fill="#c00"/></svg>'
        )
        return 200, {"Content-Type": "image/svg+xml"}, body
    if name in ("animated.gif", "animated.webp"):
        frames = [draw_image(f"anim-{i}", 320, 240) for i in range(4)]
        buf = io.BytesIO()
        fmt = "GIF" if name.endswith(".gif") else "WEBP"
        frames[0].save(buf, format=fmt, save_all=True, append_images=frames[1:], duration=100, loop=0)
        ctype = "image/gif" if fmt == "GIF" else "image/webp"
        return 200, {"Content-Type": ctype}, buf.getvalue()
    if name == "cmyk.jpg":
        buf = io.BytesIO()
        draw_image("cmyk", 640, 480, mode="CMYK").save(buf, format="JPEG", quality=85)
        return 200, {"Content-Type": "image/jpeg"}, buf.getvalue()
    if name == "exif-rotated.jpg":
        im = draw_image("exif", 640, 360)
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation: повернуть на 90° по часовой
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85, exif=exif.tobytes())
        return 200, {"Content-Type": "image/jpeg"}, buf.getvalue()
    if name == "photo.avif":
        body, ctype = encode_image("avif-photo", "avif")
        return 200, {"Content-Type": ctype}, body
    return None


class SiteStats:
    """Счётчики запросов по пути: тест проверяет, что парсер не долбит сервер."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.hits: Counter[str] = Counter()
        # тот же путь под разными именами хоста (127.0.0.1 / localhost) — разные домены
        self.host_hits: Counter[str] = Counter()
        self.started = time.monotonic()
        # страницы /fan/: сколько запросов одновременно (максимум) и когда начат каждый
        self.fan_inflight = 0
        self.fan_max_inflight = 0
        self.fan_starts: list[float] = []

    def hit(self, path: str, host: str = "") -> None:
        with self._lock:
            self.hits[path] += 1
            self.host_hits[f"{host.split(':')[0]}{path}"] += 1

    def fan_enter(self) -> None:
        with self._lock:
            self.fan_inflight += 1
            self.fan_max_inflight = max(self.fan_max_inflight, self.fan_inflight)
            self.fan_starts.append(time.time())

    def fan_leave(self) -> None:
        with self._lock:
            self.fan_inflight -= 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.hits)

    def snapshot_hosts(self) -> dict[str, int]:
        with self._lock:
            return dict(self.host_hits)

    def reset(self) -> None:
        with self._lock:
            self.hits.clear()
            self.host_hits.clear()
            self.fan_inflight = self.fan_max_inflight = 0
            self.fan_starts.clear()


class _Handler(BaseHTTPRequestHandler):
    server_version = "FixtureSite/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D401 — тихий сервер
        return

    # --- ответы ------------------------------------------------------------

    def _send(self, status: int, headers: dict[str, str], body: bytes, *, head: bool = False) -> None:
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        if "Content-Length" not in headers:
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head and body:
            self.wfile.write(body)

    def _html(self, status: int, text: str, extra: Optional[dict[str, str]] = None) -> None:
        headers = {"Content-Type": "text/html; charset=utf-8", **(extra or {})}
        self._send(status, headers, text.encode("utf-8"))

    def do_HEAD(self) -> None:  # noqa: N802
        self._route(head=True)

    def do_GET(self) -> None:  # noqa: N802
        self._route(head=False)

    def _route(self, *, head: bool) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        stats: SiteStats = self.server.stats  # type: ignore[attr-defined]
        stats.hit(path, self.headers.get("Host", ""))

        if path == "/__stats":
            body = json.dumps(stats.snapshot()).encode("utf-8")
            self._send(200, {"Content-Type": "application/json"}, body, head=head)
            return
        if path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /private/\nCrawl-delay: 1\n"
            self._send(200, {"Content-Type": "text/plain"}, body, head=head)
            return
        if path == "/video/clip.mp4":
            self._send(200, {"Content-Type": "video/mp4"}, fixture_video(), head=head)
            return
        if path == "/video_page.html":
            body = (b"<!doctype html><html><head><meta property='og:video' content='/video/clip.mp4'>"
                    b"</head><body><h1>video</h1><video controls width='320' src='/video/clip.mp4'></video>"
                    b"<img src='/img/video-page-poster.jpg' width='200'></body></html>")
            self._send(200, {"Content-Type": "text/html; charset=utf-8"}, body, head=head)
            return
        if path == "/px_robot.html":
            # заглушка антибота PerimeterX (как у Bloomberg): капча со статусом 403
            body = (b"<!doctype html><html><head><title>Example - Are you a robot?</title></head>"
                    b"<body><h1>Please verify you are a human</h1><div id='px-captcha'></div>"
                    b"<p>Press &amp; Hold to confirm</p></body></html>")
            self._send(403, {"Content-Type": "text/html; charset=utf-8"}, body, head=head)
            return
        if path.startswith("/slow/"):
            _, _, rest = path.partition("/slow/")
            ms, _, target = rest.partition("/")
            try:
                time.sleep(min(30.0, int(ms) / 1000.0))
            except ValueError:
                pass
            self.path = "/" + target + (f"?{parsed.query}" if parsed.query else "")
            self._route(head=head)
            return
        if path.startswith("/redirect-loop/"):
            other = "b" if path.endswith("/a") else "a"
            self._send(302, {"Location": f"/redirect-loop/{other}"}, b"", head=head)
            return
        if path.startswith("/redirect/"):
            try:
                n = int(path.rsplit("/", 1)[1])
            except ValueError:
                n = 0
            target = (query.get("to") or ["/static_gallery.html"])[0]
            location = f"/redirect/{n - 1}?to={target}" if n > 1 else target
            self._send(302, {"Location": location}, b"", head=head)
            return
        if path.startswith("/moved/"):
            self._send(301, {"Location": "/" + path[len("/moved/"):]}, b"", head=head)
            return
        if path.startswith("/empty-status/"):
            # код ошибки без тела: Chromium отвечает net::ERR_HTTP_RESPONSE_CODE_FAILURE (сервер, 05.12.2026)
            try:
                code = int(path.rsplit("/", 1)[1])
            except ValueError:
                code = 403
            self._send(code, {"Content-Length": "0"}, b"", head=head)
            return
        if path.startswith("/status/"):
            try:
                code = int(path.rsplit("/", 1)[1])
            except ValueError:
                code = 500
            extra = {"Retry-After": "2"} if code in (429, 503) else {}
            self._html(code, f"<html><body><h1>{code}</h1></body></html>", extra)
            return
        if path.startswith("/special/"):
            name = path[len("/special/"):]
            if name == "truncated.jpg":
                self._send_truncated()
                return
            found = _special(name)
            if found is None:
                self._html(404, "<h1>404</h1>")
                return
            status, headers, body = found
            self._send(status, headers, body, head=head)
            return
        if path.startswith("/img/"):
            self._send_image(path[len("/img/"):], query, head=head)
            return
        if path.startswith("/bench/"):
            self._send_bench(path, head=head)
            return
        if path.startswith("/fan/"):
            self._send_fan(path, stats, head=head)
            return
        if path in ("", "/"):
            path = "/index.html"
        self._send_page(path, head=head)

    def _send_page(self, path: str, *, head: bool) -> None:
        rel = os.path.normpath(path.lstrip("/"))
        if rel.startswith("..") or os.path.isabs(rel):
            self._html(404, "<h1>404</h1>")
            return
        full = os.path.join(SITE_DIR, rel)
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if not os.path.isfile(full):
            self._html(404, "<html><head><title>404 Not Found</title></head><body><h1>404</h1></body></html>")
            return
        with open(full, "rb") as fh:
            body = fh.read()
        ctype = "text/html; charset=utf-8"
        if full.endswith(".css"):
            ctype = "text/css"
        elif full.endswith(".js"):
            ctype = "application/javascript"
        elif full.endswith(".cp1251.html"):
            ctype = "text/html; charset=windows-1251"
        self._send(200, {"Content-Type": ctype}, body, head=head)

    def _send_bench(self, path: str, *, head: bool) -> None:
        """Страница бенчмарка: 6 уникальных для хоста картинок на двух экранах, ссылки дальше."""
        try:
            n = int(path.rsplit("/", 1)[1].split(".")[0])
        except ValueError:
            n = 0
        label = (self.headers.get("Host", "") or "x").split(":")[0].replace(".", "-")
        imgs = "\n".join(
            f'<div style="height:420px"><img src="/img/bench-{label}-{n}-{k}.jpg?w=800&h=600" '
            f'width="400" alt="b{k}"></div>'
            for k in range(6)
        )
        html = (
            f"<!doctype html><html><head><meta charset='utf-8'><title>Bench {n}</title></head>"
            f"<body><h1>Bench {n}</h1>{imgs}<p><a href='/bench/{n + 1}.html'>next</a></p></body></html>"
        )
        self._html(200, html)

    def _send_fan(self, path: str, stats: "SiteStats", *, head: bool) -> None:
        """Стартовая ``/fan/index.html`` ссылается на все статьи; статья — медленная (FAN_DELAY),
        с картинкой и ссылками на соседей и назад (одни и те же ссылки находятся многократно)."""
        name = path.rsplit("/", 1)[1]
        if name in ("", "index.html"):
            items = "".join(f"<li><a href='/fan/{k}.html'>статья {k}</a></li>" for k in range(1, FAN_PAGES + 1))
            self._html(200, f"<!doctype html><html><head><meta charset='utf-8'><title>Fan</title></head>"
                            f"<body><h1>Fan</h1><ul>{items}</ul></body></html>")
            return
        try:
            n = int(name.split(".")[0])
        except ValueError:
            n = 0
        if not 1 <= n <= FAN_PAGES:
            self._html(404, "<h1>404</h1>")
            return
        stats.fan_enter()
        try:
            time.sleep(FAN_DELAY)  # «тяжёлая» статья: соседние браузеры успевают начать свои
            nxt, far = n % FAN_PAGES + 1, (n + 2) % FAN_PAGES + 1
            html = (f"<!doctype html><html><head><meta charset='utf-8'><title>Fan {n}</title></head>"
                    f"<body><h1>Статья {n}</h1><img src='/img/fan-{n}.jpg?w=400&h=300' width='400'>"
                    f"<p><a href='/fan/index.html'>к началу</a> <a href='/fan/{nxt}.html'>дальше</a> "
                    f"<a href='/fan/{far}.html'>ещё</a></p></body></html>")
            self._html(200, html)
        finally:
            stats.fan_leave()

    def _send_image(self, name: str, query: dict[str, list[str]], *, head: bool) -> None:
        stem, _, ext = name.rpartition(".")
        ext = ext.lower()
        if not stem or ext not in _IMAGE_TYPES:
            self._html(404, "<h1>404</h1>")
            return
        try:
            width = max(1, min(8000, int((query.get("w") or ["640"])[0])))
            height = max(1, min(8000, int((query.get("h") or ["480"])[0])))
        except ValueError:
            width, height = 640, 480
        body, ctype = encode_image(stem, ext, width, height)
        self._send(200, {"Content-Type": ctype, "ETag": f'"{hashlib.md5(body).hexdigest()}"'}, body, head=head)

    def _send_truncated(self) -> None:
        body, ctype = encode_image("truncated", "jpg", 800, 600)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body[: len(body) // 2])
        self.wfile.flush()
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class FixtureSite:
    """Сервер в фоне: ``with FixtureSite() as site: site.url('/lazy.html')``."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.server = ThreadingHTTPServer((host, port), _Handler)
        self.server.daemon_threads = True
        self.server.stats = SiteStats()  # type: ignore[attr-defined]
        self.host = host
        self.port = int(self.server.server_address[1])
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def stats(self) -> SiteStats:
        return self.server.stats  # type: ignore[attr-defined]

    def url(self, path: str = "/") -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"http://{self.host}:{self.port}{path}"

    def start(self) -> "FixtureSite":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> "FixtureSite":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def can_bind_localhost() -> bool:
    """Песочница может запрещать bind: такие тесты пропускаем, а не роняем."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
        finally:
            sock.close()
        return True
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Локальный сайт-фикстура photo-parser")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    site = FixtureSite(args.host, args.port)
    print(f"[*] fixture site: http://{args.host}:{site.port}/  (Ctrl+C — выход)", flush=True)
    try:
        site.server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        site.server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


_VIDEO_CACHE: dict[str, bytes] = {}


def fixture_video() -> bytes:
    """mp4 3 с при 10 к/с: 1 с портрет NASA, 1 с пустая сцена, 1 с отражённый портрет."""
    if "clip" not in _VIDEO_CACHE:
        import tempfile

        import cv2
        import numpy as np

        face = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg"))
        h, w = face.shape[:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clip.mp4")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            for i in range(30):
                frame = face if i < 10 else (np.full_like(face, 128) if i < 20 else cv2.flip(face, 1))
                writer.write(frame)
            writer.release()
            with open(path, "rb") as fh:
                _VIDEO_CACHE["clip"] = fh.read()
    return _VIDEO_CACHE["clip"]
