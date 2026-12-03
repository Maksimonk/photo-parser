"""Видео (режим ``video_mode = frames``): прямые файлы mp4/webm/mov.

По умолчанию видео игнорируются (``video_mode = ignore``). В режиме ``frames``
сбор находит прямые ссылки на видео (``<video>``, ``<source>``, ``og:video``,
сетевые ответы ``video/*``) и отдаёт их фоновому загрузчику; файл кладётся по
номеру: ``collector/videos/<video_id>.<ext>`` + строка ``videos`` (D-096).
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
    """Записать файл (атомарно) и строку ``videos``. Вернуть (id, sha256).

    Файл — ``collector/videos/<video_id>.<ext>`` (D-096); до номера байты лежат в
    ``videos/.incoming/<sha256>.<ext>``. Те же байты уже есть — файл не пишется второй раз,
    добавляется только строка URL со ссылкой на существующий файл.
    """
    from .storage import incoming_path, numbered_path

    sha = hashlib.sha256(body).hexdigest()
    root = data_dir or config.data_dir()
    folder = os.path.join(root, "collector", "videos")
    stored = urls.stored_http_url(url)
    key = urls.url_key(stored)
    existing = next((r["path"] for r in db.query_all("SELECT path FROM videos WHERE sha256 = ?", (sha,))
                     if r["path"] and os.path.isfile(os.path.join(root, r["path"]))), None)
    staged = None
    if existing is None:
        staged = incoming_path(folder, sha, _ext(url, content_type))
        if not os.path.isfile(staged):
            os.makedirs(os.path.dirname(staged), exist_ok=True)
            tmp = f"{staged}.tmp-{os.getpid()}"
            with open(tmp, "wb") as fh:
                fh.write(body)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, staged)
    rel = existing or os.path.relpath(staged, root)
    moved = None
    try:
        with db.transaction():
            db.execute(
                "INSERT INTO videos (source_url, source_url_key, page_url, domain, sha256, path, file_size, "
                "content_type, run_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(source_url_key) DO UPDATE SET sha256 = excluded.sha256, path = excluded.path",
                (stored, key, page_url, urls.normalize_domain(stored) or None, sha, rel, len(body),
                 content_type[:100], run_id, time.time()),
            )
            row = db.query_one("SELECT video_id FROM videos WHERE source_url_key = ?", (key,))
            if staged is not None and os.path.isfile(staged):
                target = numbered_path(folder, int(row["video_id"]), os.path.splitext(staged)[1])
                os.replace(staged, target)
                moved = (staged, target)
                db.execute("UPDATE videos SET path = ? WHERE video_id = ?",
                           (os.path.relpath(target, root), int(row["video_id"])))
            elif staged is not None:
                # те же байты успел сохранить другой воркер и унёс файл из .incoming — его путь
                other = db.query_one("SELECT path FROM videos WHERE sha256 = ? AND video_id != ? "
                                     "ORDER BY video_id LIMIT 1", (sha, int(row["video_id"])))
                if other is not None:
                    db.execute("UPDATE videos SET path = ? WHERE video_id = ?",
                               (other["path"], int(row["video_id"])))
    except Exception:
        if moved is not None:  # строка не записалась — файл обратно в .incoming
            try:
                os.replace(moved[1], moved[0])
            except OSError:
                pass
        raise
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
