"""Crash-тест анализа с реальными моделями: SIGKILL посреди стадий (кадры видео,
атрибуты, эмбеддинги, кластеры) → та же команда → итог как у прогона без обрывов,
без дубликатов строк. Момент обрыва — по прогрессу в базе, а не по таймеру.

Медленный (``-m slow``) и только при скачанных весах профиля balanced.
"""

from __future__ import annotations

import io
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time

import pytest
from PIL import Image, ImageEnhance, ImageFilter

pytestmark = pytest.mark.slow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "collector"))
sys.path.insert(0, os.path.dirname(__file__))


def _need_models():
    from parser.analysis.zoo import registry as zoo
    from parser.analysis import models

    lacking = sorted({w for n in zoo.select("balanced") for w in zoo.ZOO[n].weights
                      if not models.is_available(w)})
    if lacking:
        pytest.skip(f"нет весов {', '.join(lacking)}")


def _dataset(root: str) -> None:
    """Коллектор: 6 вариантов портрета NASA + ролик (video_mode=frames)."""
    from fixture_site import fixture_video
    from test_analysis_pipeline import store_image

    from parser.db import ImageRepository, initialize_database
    from parser.videos import store_video

    os.environ["PHOTO_PARSER_DATA_DIR"] = root
    raw = open(os.path.join(os.path.dirname(__file__), "fixtures", "faces", "astronaut.jpg"), "rb").read()
    base = Image.open(io.BytesIO(raw)).convert("RGB")

    def png(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return b.getvalue()

    db = initialize_database()
    try:
        repo = ImageRepository(db)
        store_image(repo, "orig", raw, ext="jpg")
        for name, im in {"blur": base.filter(ImageFilter.GaussianBlur(3)), "down": base.resize((256, 256)),
                         "rot": base.rotate(8), "flip": base.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                         "bright": ImageEnhance.Brightness(base).enhance(1.6)}.items():
            store_image(repo, name, png(im))
        store_video(db, body=fixture_video(), url="https://example.com/clip.mp4", page_url=None,
                    content_type="video/mp4", run_id=1, data_dir=root)
    finally:
        db.close()


def _env(root: str, tmp: str) -> dict:
    settings = os.path.join(tmp, "settings.json")
    if not os.path.exists(settings):
        # лица тестовых картинок мельче строгого порога 400 px (D-057, D-084): анализ должен идти целиком
        with open(settings, "w", encoding="utf-8") as fh:
            json.dump({"min_face_height_px": 0, "min_face_frame_px": 0}, fh)
    return dict(os.environ, PHOTO_PARSER_DATA_DIR=root,
                PHOTO_PARSER_ANALYSIS_SETTINGS=os.path.join(tmp, "settings.json"),
                PHOTO_PARSER_ENV=os.path.join(tmp, "absent.env"), PHOTO_PARSER_DASHBOARD="0",
                MPLCONFIGDIR=os.path.join(tmp, "mpl"), GLOG_minloglevel="3")


def _count(root: str, sql: str) -> int:
    path = os.path.join(root, "database", "analysis.sqlite")
    if not os.path.exists(path):
        return 0
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
        try:
            return int(conn.execute(sql).fetchone()[0])
        finally:
            conn.close()
    except sqlite3.Error:
        return 0  # таблицы ещё нет / база занята — попробуем позже


def _analyze(root: str, tmp: str, *, kill_when: str | None = None) -> int:
    """Запустить анализ; ``kill_when`` — SQL-счётчик: >0 → SIGKILL всей группы процессов.

    Убиваем по прогрессу в базе, а не по таймеру: под нагрузкой (полный прогон тестов)
    модели грузятся дольше, и случайное время могло ни разу не попасть в работу.
    """
    cmd = [sys.executable, "-m", "scraper", "analyze", "--profile", "balanced"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=_env(root, tmp), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    if kill_when is None:
        return proc.wait(timeout=900)
    deadline = time.monotonic() + 600
    while proc.poll() is None and time.monotonic() < deadline:
        if _count(root, kill_when) > 0:
            os.killpg(proc.pid, signal.SIGKILL)  # весь процесс, с дочерними
            break
        time.sleep(0.05)
    proc.wait()
    return proc.returncode


# точки обрыва — по одной в каждой тяжёлой стадии
KILL_POINTS = (
    "SELECT COUNT(*) FROM analysis_images WHERE source_kind = 'video_frame'",
    "SELECT COUNT(*) FROM face_attribute_predictions",
    "SELECT COUNT(*) FROM face_embeddings",
    "SELECT COUNT(*) FROM persons",
)


def _summary(root: str) -> dict:
    conn = sqlite3.connect(os.path.join(root, "database", "analysis.sqlite"))
    try:
        q = lambda sql: conn.execute(sql).fetchall()  # noqa: E731
        faces = sorted((s, round(x / 4), round(y / 4)) for s, x, y in q("SELECT sha256, x, y FROM faces"))
        return {
            "faces": faces,
            "predictions": q("SELECT COUNT(*) FROM face_attribute_predictions")[0][0],
            "ensemble": q("SELECT COUNT(*) FROM face_attribute_ensemble")[0][0],
            "persons": q("SELECT COUNT(*) FROM persons WHERE n_faces > 0")[0][0],
            "groups": sorted(s for (s,) in q("SELECT size FROM face_dup_groups")),
            "frames": q("SELECT COUNT(*) FROM analysis_images WHERE source_kind = 'video_frame'")[0][0],
            "embeddings": q("SELECT COUNT(*) FROM face_embeddings")[0][0],
            "unfinished": q("SELECT COUNT(*) FROM analysis_jobs WHERE status IN ('pending', 'in_progress')")[0][0],
            "dup_faces": q("SELECT COUNT(*) FROM (SELECT sha256, x, y FROM faces GROUP BY 1, 2, 3 "
                           "HAVING COUNT(*) > 1)")[0][0],
        }
    finally:
        conn.close()


def test_sigkill_during_analysis_gives_the_same_result(tmp_path):
    _need_models()
    base_root, crash_root = str(tmp_path / "base"), str(tmp_path / "crash")
    _dataset(base_root)
    _dataset(crash_root)
    assert _analyze(base_root, str(tmp_path)) == 0
    expected = _summary(base_root)
    assert expected["faces"] and expected["frames"] > 0 and expected["dup_faces"] == 0
    killed = 0
    for point in KILL_POINTS:
        if _analyze(crash_root, str(tmp_path), kill_when=point) == -signal.SIGKILL:
            killed += 1
    # хотя бы три обрыва пришлись на работу (последняя точка может не успеть: всё готово)
    assert killed >= 3, killed
    assert _analyze(crash_root, str(tmp_path)) == 0
    got = _summary(crash_root)
    assert got == expected
