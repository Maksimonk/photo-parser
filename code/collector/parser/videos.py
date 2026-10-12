"""Видео (режим ``video_mode = frames``): прямые файлы mp4/webm/mov.

По умолчанию видео игнорируются (``video_mode = ignore``). В режиме ``frames``
сбор находит прямые ссылки на видео (``<video>``, ``<source>``, ``og:video``,
сетевые ответы ``video/*``) и отдаёт их фоновому загрузчику; файл кладётся по
содержимому: ``collector/videos/ab/cd/<sha256>.<ext>`` + строка ``videos``.
Кадры с лицами вынимает анализ (стадия ``video``) — дальше это обычные фото.

Потоковое видео (HLS/DASH, MediaSource ``blob:``, YouTube) прямой ссылкой не
скачать — такие видео пропускаются (README).
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Optional

from . import config, urls
from .db.connection import Database

MODES = ("ignore", "frames")
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".m4v", ".mkv")
_CT_EXT = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
           "video/x-m4v": ".m4v", "video/x-matroska": ".mkv"}


def videos_dir() -> str:
    return os.path.join(config.collector_dir(), "videos")


def looks_like_video(url: str, content_type: str = "") -> bool:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct.startswith("video/"):
        return True
    path = (url or "").split("?", 1)[0].split("#", 1)[0].lower()
    return path.endswith(VIDEO_EXTS)


def _ext(url: str, content_type: str) -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct in _CT_EXT:
        return _CT_EXT[ct]
    path = (url or "").split("?", 1)[0].lower()
    for ext in VIDEO_EXTS:
        if path.endswith(ext):
            return ext
    return ".mp4"


def store_video(db: Database, *, body: bytes, url: str, page_url: Optional[str], content_type: str,
                run_id: Optional[int], data_dir: Optional[str] = None) -> tuple[int, str]:
    """Записать файл по содержимому (атомарно) и строку ``videos``. Вернуть (id, sha256).

    Те же байты уже есть — файл не пишется второй раз, добавляется только строка URL.
    """
    sha = hashlib.sha256(body).hexdigest()
    root = data_dir or config.data_dir()
    rel = os.path.join("collector", "videos", sha[:2], sha[2:4], f"{sha}{_ext(url, content_type)}")
    target = os.path.join(root, rel)
    if not os.path.isfile(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.tmp-{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    stored = urls.stored_http_url(url)
    key = urls.url_key(stored)
    with db.transaction():
        db.execute(
            "INSERT INTO videos (source_url, source_url_key, page_url, domain, sha256, path, file_size, "
            "content_type, run_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(source_url_key) DO UPDATE SET sha256 = excluded.sha256, path = excluded.path",
            (stored, key, page_url, urls.normalize_domain(stored) or None, sha, rel, len(body),
             content_type[:100], run_id, time.time()),
        )
        row = db.query_one("SELECT video_id FROM videos WHERE source_url_key = ?", (key,))
    return int(row["video_id"]), sha


# адреса видео со страницы: прямые файлы; blob:/MediaSource и плейлисты HLS/DASH — нет
VIDEO_CANDIDATES_JS = r"""() => {
  const abs = (v) => {
    try { const u = new URL(v, location.href); return /^https?:$/.test(u.protocol) ? u.href : null; }
    catch (e) { return null; }
  };
  const playlist = /\.(m3u8|mpd)(\?|#|$)/i;
  const out = new Set();
  const add = (v) => { const u = v && abs(v); if (u && !playlist.test(u)) out.add(u); };
  for (const v of document.querySelectorAll('video')) {
    add(v.getAttribute('src'));
    if (v.currentSrc && !v.currentSrc.startsWith('blob:')) add(v.currentSrc);
    for (const s of v.querySelectorAll('source[src]')) add(s.getAttribute('src'));
  }
  const meta = 'meta[property="og:video"], meta[property="og:video:url"], meta[property="og:video:secure_url"]';
  for (const m of document.querySelectorAll(meta)) add(m.getAttribute('content'));
  for (const a of document.querySelectorAll('a[href]')) {
    const h = a.getAttribute('href') || '';
    if (/\.(mp4|webm|mov|m4v)(\?|#|$)/i.test(h)) add(h);
  }
  return [...out];
}"""
