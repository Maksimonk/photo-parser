"""Поза в базе анализа: ответы оценщиков (``face_pose``) и итог по лицу (``face_pose_decision``).

Итог применяет этап качества: решение reject → причина отказа (``pose_not_frontal`` /
``pose_tilted``; отказ «поворот неясен» — тоже ``pose_not_frontal``: анфас не подтверждён,
подробность — в ``face_pose_decision.reason`` = ``pose_uncertain`` / ``pose_unknown``, во «Найдено →
Отклонённые» это отдельная причина); uncertain (настройка ``pose_uncertain = ask``) → вопрос
человеку (флаг «поворот головы»). Ручная метка «поворот головы» сильнее моделей: «анфас» —
годно, иначе — отказ ``pose_not_frontal``.

Единогласие оценщиков (D-062, ``pose_unanimous``) пересчитывается по сохранённым ответам
(``redecide``): смена настройки моделей позы не перезапускает.
"""

from __future__ import annotations

import json
from typing import Optional

from ...db.connection import Database
from .cone import KEEP, REASON_CONE, REASON_ROLL, REJECT, UNCERTAIN
from .types import PoseEstimate

POSE_REASONS = frozenset({REASON_CONE, REASON_ROLL})  # причины отказа, которые ставит фильтр позы
POSE_CHECK = "head_pose"  # вопрос человеку при uncertain — атрибут «поворот головы»


def store_outcome(db: Database, face_id: int, outcome, filter_version: str, now: float) -> None:
    """Записать ответы оценщиков и итог (без своей транзакции)."""
    db.execute("DELETE FROM face_pose WHERE face_id = ?", (face_id,))
    for name, est in outcome.estimates.items():
        db.execute(
            "INSERT INTO face_pose (face_id, backend, yaw, pitch, roll, cone, confidence, runtime_ms, error, "
            "computed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (face_id, name, est.yaw, est.pitch, est.roll, est.cone, est.confidence, round(est.runtime_ms, 2),
             est.error, now))
    fin = outcome.final
    db.execute(
        """
        INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, yaw, pitch, roll, cone, spread,
            confidence, decision, reason, computed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(face_id) DO UPDATE SET filter_version = excluded.filter_version, used = excluded.used,
            fallback = excluded.fallback, yaw = excluded.yaw, pitch = excluded.pitch, roll = excluded.roll,
            cone = excluded.cone, spread = excluded.spread, confidence = excluded.confidence,
            decision = excluded.decision, reason = excluded.reason, computed_at = excluded.computed_at
        """,
        (face_id, filter_version, outcome.used, int(outcome.fallback), fin.yaw, fin.pitch, fin.roll, fin.cone,
         fin.spread, fin.confidence, outcome.decision.decision, outcome.decision.reason, now))


def faces_missing_pose(db: Database, filter_version: str,
                       tags: Optional[dict[int, str]] = None) -> list[tuple[int, str]]:
    """Лица (face_id, sha256), кроме ложных, где итога позы нет или он посчитан другим фильтром.

    Общий выбор для этапа позы (``images_missing_pose``) и проверки полноты (``completeness``).
    Отбракованные картинки (стали дублем после детекции) не в счёт: этап позы их пропускает,
    иначе они вставали бы в очередь при каждом запуске. ``tags`` — приписка версии лица
    (``isolate.face_tags``): у лица с соседями итог ждётся с версией «фильтр+iso» (D-063).
    """
    from ..quality import NOT_REAL_FACES

    marks = ",".join("?" * len(NOT_REAL_FACES))
    rows = db.query_all(
        f"SELECT f.face_id, f.sha256, d.filter_version FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"LEFT JOIN face_pose_decision d ON d.face_id = f.face_id "
        f"WHERE a.status != 'rejected' AND COALESCE(f.reject_reason, '') NOT IN ({marks})", tuple(sorted(NOT_REAL_FACES)))
    tags = tags or {}
    return [(int(r["face_id"]), str(r["sha256"])) for r in rows
            if r["filter_version"] != filter_version + tags.get(int(r["face_id"]), "")]


def images_missing_pose(db: Database, filter_version: str, tags: Optional[dict[int, str]] = None) -> list[str]:
    """Картинки с лицами, где итога позы нет или он посчитан другим фильтром (``faces_missing_pose``)."""
    return sorted({sha for _, sha in faces_missing_pose(db, filter_version, tags)})


def decision_of(db: Database, face_id: int) -> Optional[dict]:
    row = db.query_one("SELECT * FROM face_pose_decision WHERE face_id = ?", (face_id,))
    return dict(row) if row else None


def manual_pose(db: Database, face_id: int) -> Optional[str]:
    """Текущая ручная метка «поворот головы» (frontal / slight_turn / …) или None."""
    row = db.query_one("SELECT value FROM manual_labels WHERE face_id = ? AND attribute = ? "
                       "AND superseded_by IS NULL ORDER BY id DESC LIMIT 1", (face_id, POSE_CHECK))
    return row["value"] if row and row["value"] else None


def effective(db: Database, face_id: int) -> tuple[str, Optional[str]]:
    """(решение, причина) по позе с учётом ручной метки: keep | reject | uncertain."""
    manual = manual_pose(db, face_id)
    if manual is not None and manual != "unable_to_identify":
        return (KEEP, None) if manual == "frontal" else (REJECT, REASON_CONE)
    d = decision_of(db, face_id)
    if d is None:
        return KEEP, None  # позу ещё не считали — не мешаем остальному анализу
    if d["decision"] == REJECT and d["reason"] not in POSE_REASONS:
        return REJECT, REASON_CONE  # «не уверен» / «не оценить» → отказ: анфас не подтверждён
    return d["decision"], d["reason"]


def apply_manual(db: Database, face_id: int, cfg=None) -> Optional[str]:
    """Ручная метка «поворот головы» поставлена или снята — причина отказа лица сразу, без анализа.

    Как этап качества: меняются только отказы фильтра позы и «размыто» (оно ниже позы по
    тяжести и могло быть скрыто ею); более тяжёлые причины (мелкое, ложное, дубль) — как были.
    Вернуть новую причину.
    """
    from ..quality import REASON_BLURRY, REASON_LOW_QUALITY, most_severe
    from ..quality_bench import threshold as quality_threshold

    row = db.query_one("SELECT f.reject_reason, f.face_height_px, f.h, q.sharpness, q.blur_px, "
                       "e.value_num AS face_quality FROM faces f "
                       "LEFT JOIN face_quality q ON q.face_id = f.face_id "
                       "LEFT JOIN face_attribute_ensemble e ON e.face_id = f.face_id AND e.attribute = 'face_quality' "
                       "WHERE f.face_id = ?", (face_id,))
    if row is None:
        return None
    current = row["reject_reason"]
    if current not in (None, REASON_CONE, REASON_ROLL, REASON_BLURRY, REASON_LOW_QUALITY) or row["sharpness"] is None:
        return current  # тяжелее позы — метка позы ничего не меняет; качество не считали — ждём анализ
    if cfg is None:
        from ..config import load_config

        cfg = load_config(warn=lambda _m: None)
    from ..face_height import size_of
    from ..quality import soft_face

    soft = row["blur_px"] is not None and soft_face(cfg, float(size_of(row["face_height_px"], row["h"])),
                                                    float(row["blur_px"]))
    blurry = REASON_BLURRY if row["sharpness"] < cfg.blur_min_sharpness or soft else None
    fq_min = quality_threshold(cfg)
    low = (REASON_LOW_QUALITY if fq_min is not None and row["face_quality"] is not None
           and row["face_quality"] < fq_min else None)
    pose_reason = None
    if cfg.pose_filter:
        decision, why = effective(db, face_id)
        pose_reason = why if decision == REJECT else None
    new = most_severe(pose_reason, blurry, low)
    if new != current:
        db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?", (new, face_id))
        if new is not None:
            import time

            from ..multimodel import close_face_flags

            close_face_flags(db, face_id, time.time())
    return new


def redecide(db: Database, flt, now: float) -> set[str]:
    """Решения позы текущей версии фильтра — заново по сохранённым ответам оценщиков (без моделей).

    Нужен для правил, не входящих в версию фильтра (единогласие ``pose_unanimous``): поменяли
    настройку — решение лиц меняется сразу при следующем анализе. Вернуть sha256 картинок, где
    решение сменилось (их этап качества пересчитает годность). Повторный вызов ничего не меняет.
    """
    from .cone import decide, resolve

    version = flt.version()
    rows = db.query_all(
        "SELECT d.*, f.sha256 FROM face_pose_decision d JOIN faces f ON f.face_id = d.face_id "
        "WHERE d.filter_version = ? AND d.yaw IS NOT NULL AND d.pitch IS NOT NULL", (version,))
    if not rows:
        return set()
    ests: dict[int, dict[str, PoseEstimate]] = {}
    marks = ",".join("?" * len(rows))
    for p in db.query_all(f"SELECT * FROM face_pose WHERE face_id IN ({marks})", [int(r["face_id"]) for r in rows]):
        ests.setdefault(int(p["face_id"]), {})[p["backend"]] = PoseEstimate(
            p["backend"], p["yaw"], p["pitch"], p["roll"], float(p["confidence"] or 0.0), 0.0, p["error"])
    changed: set[str] = set()
    for r in rows:
        face_id = int(r["face_id"])
        got = ests.get(face_id, {})
        fell_back = bool(r["fallback"])
        guard = got.get(flt.guard) if flt.guard else None
        guard_cone = guard.cone if guard is not None and guard.ok and not fell_back else None
        out = resolve(decide(r["yaw"], r["pitch"], r["roll"], flt.rules, spread=r["spread"], guard_cone=guard_cone,
                             member_cones=flt.member_cones(got), fell_back=fell_back), flt.uncertain)
        if (out.decision, out.reason) != (r["decision"], r["reason"]):
            db.execute("UPDATE face_pose_decision SET decision = ?, reason = ?, computed_at = ? WHERE face_id = ?",
                       (out.decision, out.reason, now, face_id))
            changed.add(r["sha256"])
    return changed


def flag_text(d: dict) -> str:
    parts = [f"поворот головы у границы: конус {d['cone']:.0f}°" if d.get("cone") is not None
             else "позу не удалось оценить"]
    if d.get("spread") is not None:
        parts.append(f"оценщики расходятся на {d['spread']:.0f}°")
    if d.get("used"):
        parts.append(f"оценка: {d['used']}")
    return "; ".join(parts)


def details(d: dict) -> str:
    return json.dumps({k: d.get(k) for k in ("yaw", "pitch", "roll", "cone", "spread", "used", "decision", "reason")},
                      ensure_ascii=False)


def keep_decision() -> str:
    return KEEP


def uncertain() -> str:
    return UNCERTAIN
