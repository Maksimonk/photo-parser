"""Автокалибровка: правила ансамбля подстраиваются под ручные метки сами.

``calibrate`` (веса моделей и пороги по ручным меткам) запускается без участия
человека, когда:

* в настройках не выключено (``auto_calibrate``, по умолчанию включено);
* с прошлой калибровки добавилось не меньше ``auto_calibrate_every`` ручных меток;
* хотя бы у одного атрибута меток не меньше ``MIN_LABELS`` (50; да/нет — 25) — иначе калибровать
  нечего.

Где проверяется: в конце ``analyze`` и в фоне сайта — когда человек сделал паузу
в разметке (``IDLE_SECONDS``), чтобы пересчёт ансамбля не мешал работе.
Калибровка не трогает ручные метки и ответы моделей; каждая версия правил
остаётся в ``ensemble_rules`` (видно на вкладке «Модели» раздела «Разметка»).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

from ..db.connection import Database
from .calibration import MIN_LABELS, calibrate, finish_recompute, min_labels_for

IDLE_SECONDS = 120.0  # столько человек не ставил меток — можно пересчитывать
CHECK_SECONDS = 30.0


def labels_count(db: Database) -> int:
    row = db.query_one("SELECT COUNT(*) AS n FROM manual_labels WHERE superseded_by IS NULL "
                       "AND value IS NOT NULL")
    return int(row["n"]) if row else 0


def labels_at_last_calibration(db: Database) -> int:
    row = db.query_one("SELECT labels_at FROM ensemble_rules WHERE labels_at IS NOT NULL "
                       "ORDER BY created_at DESC LIMIT 1")
    return int(row["labels_at"]) if row else 0


def due(db: Database, *, every: int, min_labels: int = MIN_LABELS) -> bool:
    """Пора ли калибровать: хватает новых меток и есть атрибут с ≥ min_labels."""
    if labels_count(db) - labels_at_last_calibration(db) < max(1, every):
        return False
    rows = db.query_all(
        "SELECT attribute, COUNT(DISTINCT face_id) AS n FROM manual_labels "
        "WHERE superseded_by IS NULL AND value IS NOT NULL AND value != 'unable_to_identify' "
        "GROUP BY attribute")
    # у да/нет атрибутов порог ниже (MIN_LABELS_BINARY)
    return any(int(r["n"]) >= min_labels_for(r["attribute"], min_labels) for r in rows)


def run_if_due(db: Database, cfg: Any, *, log: Callable[[str], None] = print,
               now: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Докончить прерванный пересчёт и, если пора, откалибровать. Вернуть отчёт или None."""
    finished = finish_recompute(db, now=now)
    if finished:
        log(f"[*] ансамбль пересчитан по текущим правилам: {finished} лиц")
    if not getattr(cfg, "auto_calibrate", True):
        return None
    if not due(db, every=int(getattr(cfg, "auto_calibrate_every", 50))):
        return None
    result = calibrate(db, now=now, source="auto")
    if result.get("calibrated"):
        log(f"[+] автокалибровка: правила {result['rule_version']}, атрибуты "
            f"{', '.join(sorted(result['calibrated']))}; пересчитано лиц: {result.get('faces_recomputed', 0)}")
    return result


class AutoCalibrator:
    """Фоновая проверка в процессе сайта: калибрует, когда разметка на паузе."""

    def __init__(self, analysis_path: str, *, check_seconds: float = CHECK_SECONDS,
                 idle_seconds: float = IDLE_SECONDS, log: Callable[[str], None] = print):
        self.analysis_path = analysis_path
        self.check_seconds = check_seconds
        self.idle_seconds = idle_seconds
        self.log = log
        self.last_result: Optional[dict[str, Any]] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="photo-parser-autocalibrate", daemon=True)

    def start(self) -> "AutoCalibrator":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.check_seconds):
            try:
                self.check_once()
            except Exception as exc:  # noqa: BLE001 — фон не роняет сайт; попробуем позже
                self.log(f"[!] автокалибровка: {type(exc).__name__}: {exc}")

    def check_once(self, now: Optional[float] = None) -> Optional[dict[str, Any]]:
        if not os.path.isfile(self.analysis_path):
            return None
        from ..analysis_db import initialize_analysis_database
        from .config import load_config

        cfg = load_config(warn=lambda _m: None)
        db = initialize_analysis_database(self.analysis_path)
        try:
            now = now or time.time()
            row = db.query_one("SELECT MAX(created_at) AS t FROM manual_labels")
            if row and row["t"] and now - float(row["t"]) < self.idle_seconds:
                return None  # человек размечает — подождём паузы
            self.last_result = run_if_due(db, cfg, log=self.log, now=now)
            return self.last_result
        finally:
            db.close()
