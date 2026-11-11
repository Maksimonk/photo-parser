"""Несколько моделей на задачу: консенсус детекторов, атрибуты, ансамбль, флаги.

Здесь всё, что пишет в таблицы миграции 002 (``analysis_db``):

* ``face_detections`` — рамка каждого детектора; консенсус — в ``faces``;
* ``face_attribute_predictions`` — ответ каждой модели (пересчёт — upsert только сюда);
* ``face_attribute_ensemble`` — итог по правилам версии ``rule_version``;
* ``review_flags`` — «нужна ручная проверка»: не удаляются никогда, закрываются
  ручной меткой (``resolved_by = manual``), пересчётом, когда расхождения нет
  (``pipeline:recompute``), или отбраковкой лица (``pipeline:rejected``: у ложного,
  мелкого, дубля и т. п. решать нечего — флаги на таких лицах не ставятся вовсе);
  флаг важностью ниже ``REVIEW_MIN_SEVERITY`` хранится с ``priority = low`` в
  ``details_json`` и в очередь по умолчанию не идёт;
* ``face_embeddings`` / ``image_embeddings`` — векторы по моделям.

Ручные метки (``manual_labels``) этот модуль только читает.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from ..db.connection import Database
from .detectors import Detection, landmarks_from_list
from .ensemble import EnsembleResult, FaceGeometry, FlagSpec, ModelVote, combine
from .taxonomy import ATTRIBUTES, REVIEW_MIN_SEVERITY, EnsembleRules
from .zoo.base import FaceContext, Prediction

PIPELINE_VERSION = "analysis-ensemble-v1"
MATCH_IOU = 0.4  # рамки разных детекторов — одно лицо
DISAGREE_IOU = 0.5  # совпали, но рамки разошлись сильнее — флаг
CONFIDENT_DET = 0.8  # лицо нашёл один детектор с такой уверенностью — флаг
RESOLVED_REJECTED = "pipeline:rejected"
# детекторы ближнего плана: лицо ниже этой доли высоты кадра они не видят по построению —
# их промах на таком лице не флаг (BlazeFace short range: 173 из 184 «детекторы расходятся»)
SHORT_RANGE_DETECTORS = {"mp_detector": 0.20, "mp_detector_full": 0.06}
# поза для отсечения глаз/рта на повёрнутых лицах — от самой надёжной модели к грубой
POSE_SOURCES = ("landmark3d68", "ofiq_pose", "mp_landmarker", "geometric5")
# REVIEW_MIN_SEVERITY (порог очереди «Нужна проверка») импортирован из taxonomy и
# доступен как multimodel.REVIEW_MIN_SEVERITY — рядом с флагами


def iou(a: Detection, b: Detection) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


@dataclass
class ConsensusFace:
    detection: Detection
    members: dict[str, Detection]  # детектор → его рамка
    flags: list[FlagSpec]


# у BlazeFace нет углов рта: они достроены от центра рта (zoo/faces.py) — в среднее точек
# такие идут, только если точных (YuNet, SCRFD) нет; иначе сдвигают кроп для моделей
APPROX_LANDMARKS = frozenset({"mp_detector", "mp_detector_full"})


def _excused(model: str, face_h: float, image_h: Optional[float]) -> bool:
    """Промах детектора ближнего плана на лице мельче его доли кадра — не промах."""
    share = SHORT_RANGE_DETECTORS.get(model)
    return bool(share and image_h and face_h < share * image_h)


def detection_flags(group: dict[str, Detection], models: Sequence[str],
                    image_h: Optional[float] = None) -> list[FlagSpec]:
    """Флаги одного лица: кто-то из детекторов его не нашёл; рамки разошлись."""
    dets = list(group.values())
    face_h = max(d.h for d in dets)
    flags: list[FlagSpec] = []
    missing = [m for m in models if m not in group and not _excused(m, face_h, image_h)]
    best = max(d.score for d in dets)
    if missing and best >= CONFIDENT_DET:
        found = ", ".join(f"{m}: лицо {d.score:.2f}" for m, d in group.items())
        flags.append(FlagSpec("detectors_disagree", round(min(1.0, 0.4 + best / 2), 3),
                              f"{found}; {', '.join(missing)}: лица нет"))
    if len(dets) >= 2:
        worst = min(iou(a, b) for i, a in enumerate(dets) for b in dets[i + 1:])
        if worst < DISAGREE_IOU:
            flags.append(FlagSpec("box_disagreement", round(1.0 - worst, 3),
                                  f"рамки детекторов совпадают слабо: IoU {worst:.2f}"))
    return flags


def count_mismatch(groups: Sequence[dict[str, Detection]], models: Sequence[str],
                   image_h: Optional[float] = None) -> Optional[FlagSpec]:
    """Детекторы насчитали разное число лиц (промахи ближнего плана по дальним — не в счёт).

    Считаются только лица, которые хоть один детектор нашёл уверенно (как у
    ``detectors_disagree``): лишняя неуверенная рамка одного детектора — не повод.
    """
    groups = [g for g in groups if max(d.score for d in g.values()) >= CONFIDENT_DET]
    if not groups:
        return None
    seen = {m: 0 for m in models}
    raw = {m: 0 for m in models}
    for group in groups:
        face_h = max(d.h for d in group.values())
        for m in models:
            raw[m] += m in group
            seen[m] += m in group or _excused(m, face_h, image_h)
    if len(set(seen.values())) <= 1:
        return None
    return FlagSpec("face_count_mismatch", 0.6, ", ".join(f"{m}: {n} лиц(а)" for m, n in raw.items()))


def consensus(per_model: dict[str, list[Detection]],
              image_size: Optional[tuple[int, int]] = None) -> list[ConsensusFace]:
    """Сопоставить рамки детекторов по IoU и усреднить с весом уверенности.

    Точки лица — от детекторов, у которых они полные (взвешенно); так SCRFD/YuNet
    дают глаза, а квадратная рамка BlazeFace лишь уточняет положение.
    ``image_size`` — (ширина, высота) кадра: по нему промахи детекторов ближнего
    плана на дальних лицах не считаются расхождением.
    """
    image_h = float(image_size[1]) if image_size else None
    groups: list[dict[str, Detection]] = []
    for model, dets in per_model.items():
        for det in sorted(dets, key=lambda d: -d.score):
            best, best_iou = None, MATCH_IOU
            for group in groups:
                if model in group:
                    continue
                overlap = max(iou(det, other) for other in group.values())
                if overlap >= best_iou:
                    best, best_iou = group, overlap
            if best is None:
                groups.append({model: det})
            else:
                best[model] = det
    n_models = len(per_model)
    faces: list[ConsensusFace] = []
    for group in groups:
        dets = list(group.values())
        weights = np.array([max(1e-3, d.score) for d in dets])
        weights = weights / weights.sum()
        box = np.array([[d.x, d.y, d.w, d.h] for d in dets]) * weights[:, None]
        x, y, w, h = (float(v) for v in box.sum(axis=0))
        full = [(d, max(1e-3, d.score)) for m, d in group.items()
                if d.has_full_landmarks() and m not in APPROX_LANDMARKS]
        if not full:
            full = [(d, max(1e-3, d.score)) for d in dets if d.has_full_landmarks()]
        landmarks = None
        if full:
            total = sum(s for _, s in full)
            landmarks = sum(np.asarray(d.landmarks, np.float64) * s for d, s in full) / total
            landmarks = landmarks.astype(np.float32)
        elif any(d.landmarks is not None for d in dets):
            landmarks = next(d.landmarks for d in dets if d.landmarks is not None)
        # пропуск одним детектором — флаг, а не обвал уверенности: BlazeFace (ближний
        # план) дальние лица не видит по построению, и штраф ×2/3 ронял их в low_confidence
        found_share = len(dets) / max(1, n_models)
        score = float(np.average([d.score for d in dets], weights=weights)) * (0.85 + 0.15 * found_share)
        flags = detection_flags(group, list(per_model), image_h)
        faces.append(ConsensusFace(Detection(x=x, y=y, w=w, h=h, score=score, landmarks=landmarks),
                                   dict(group), flags))
    faces.sort(key=lambda f: (-f.detection.score, f.detection.x, f.detection.y))
    place_count_mismatch(faces, list(per_model), image_h, [True] * len(faces))
    return faces


def place_count_mismatch(faces: Sequence[ConsensusFace], models: Sequence[str],
                         image_h: Optional[float], usable: Sequence[bool]) -> None:
    """Флаг «разное число лиц» — на первое годное лицо, по годным лицам картинки.

    Лица, отбракованные фильтрами детекции (неуверенные, ложные), не считаются: их
    разногласие уже решено отбраковкой.
    """
    for face in faces:
        face.flags = [f for f in face.flags if f.reason != "face_count_mismatch"]
    kept = [f for f, ok in zip(faces, usable, strict=True) if ok]
    mismatch = count_mismatch([f.members for f in kept], models, image_h)
    if mismatch is not None and kept:
        kept[0].flags.append(mismatch)


RULES_RESOLVER = "pipeline:rules"


def _missing_from_text(text: str) -> list[str]:
    """«yunet: лицо 0.85; mp_detector, x: лица нет» → ['mp_detector', 'x']."""
    if "; " not in text or not text.endswith("лица нет"):
        return []
    tail = text.rsplit("; ", 1)[1][: -len(": лица нет")]
    return [m.strip() for m in tail.split(",") if m.strip()]


def _models_from_count_text(text: str) -> list[str]:
    """«yunet: 3 лиц(а), scrfd: 2 лиц(а)» → ['yunet', 'scrfd']."""
    return [part.split(":", 1)[0].strip() for part in text.split(", ") if ":" in part]


def recheck_detection_flags(db: Database, *, now: float) -> int:
    """Открытые флаги детекции, поставленные прежними правилами, — проверить по сохранённым рамкам.

    Детекция заново не запускается: промахи детектора ближнего плана на мелких лицах и
    «разное число лиц» по уже отбракованным лицам закрываются (``pipeline:rules``), новые
    флаги не ставятся. Возвращает, сколько закрыто.
    """
    rows = db.query_all(
        "SELECT rf.id, rf.reason, rf.details_json, f.face_id, f.sha256, f.h AS face_h, a.height AS image_h "
        "FROM review_flags rf JOIN faces f ON f.face_id = rf.face_id "
        "LEFT JOIN analysis_images a ON a.sha256 = f.sha256 "
        "WHERE rf.status = 'open' AND rf.attribute_or_check = 'face_detection' "
        "AND rf.reason IN ('detectors_disagree', 'face_count_mismatch')")
    stale: list[int] = []
    groups_by_sha: dict[str, list[dict[str, Detection]]] = {}
    for row in rows:
        try:
            details = json.loads(row["details_json"] or "{}")
        except ValueError:
            continue
        text = str(details.get("text") or "")
        image_h = float(row["image_h"]) if row["image_h"] else None
        if row["reason"] == "detectors_disagree":
            missing = _missing_from_text(text)
            boxes = [m.get("box") for m in (details.get("models") or {}).values() if isinstance(m, dict)]
            face_h = max([float(b[3]) for b in boxes if b and len(b) == 4] + [float(row["face_h"] or 0)])
            if missing and all(_excused(m, face_h, image_h) for m in missing):
                stale.append(int(row["id"]))
            continue
        models = _models_from_count_text(text)
        if not models:
            continue
        sha = row["sha256"]
        if sha not in groups_by_sha:
            groups: dict[int, dict[str, Detection]] = {}
            for d in db.query_all(
                    "SELECT d.face_id, d.model_name, d.x, d.y, d.w, d.h, d.score FROM face_detections d "
                    "JOIN faces f ON f.face_id = d.face_id WHERE d.sha256 = ? AND f.reject_reason IS NULL",
                    (sha,)):
                groups.setdefault(int(d["face_id"]), {})[d["model_name"]] = Detection(
                    x=float(d["x"]), y=float(d["y"]), w=float(d["w"]), h=float(d["h"]),
                    score=float(d["score"] or 0))
            groups_by_sha[sha] = list(groups.values())
        if count_mismatch(groups_by_sha[sha], models, image_h) is None:
            stale.append(int(row["id"]))
    if stale:
        with db.transaction():
            for flag_id in stale:
                db.execute("UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
                           "WHERE id = ? AND status = 'open'", (now, RULES_RESOLVER, flag_id))
    return len(stale)


# --- флаги -----------------------------------------------------------------------------


def current_manual(db: Database, face_id: int, attribute: str) -> Optional[Any]:
    return db.query_one(
        "SELECT * FROM manual_labels WHERE face_id = ? AND attribute = ? AND superseded_by IS NULL",
        (face_id, attribute),
    )


def is_rejected(db: Database, face_id: int) -> bool:
    row = db.query_one("SELECT reject_reason FROM faces WHERE face_id = ?", (face_id,))
    return row is not None and row["reject_reason"] is not None


def close_face_flags(db: Database, face_id: int, now: float) -> int:
    """Лицо отбраковано — все его открытые флаги закрыть (``pipeline:rejected``)."""
    cursor = db.execute(
        "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
        "WHERE face_id = ? AND status = 'open'", (now, RESOLVED_REJECTED, face_id))
    return int(cursor.rowcount or 0)


def close_rejected_flags(db: Database, now: float) -> int:
    """Открытые флаги всех отбракованных лиц — закрыть (одним запросом, идемпотентно)."""
    cursor = db.execute(
        "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
        "WHERE status = 'open' AND face_id IN (SELECT face_id FROM faces WHERE reject_reason IS NOT NULL)",
        (now, RESOLVED_REJECTED))
    return int(cursor.rowcount or 0)


# --- необязательные вопросы (D-062) -------------------------------------------------------
# темы, которые модели решают сами (лучшая оценка консенсуса): пол, возраст, этническая группа и
# тон кожи, «лицо ли это» (детекторы, релевантность, живое лицо), признаки поворота. Их вопросы —
# необязательные: важность × OPTIONAL_SCALE (ниже REVIEW_MIN_SEVERITY: вне очереди «Разметить» по
# умолчанию и вне «ждут разметки»), исходная важность — в details_json.severity_full. Годность
# лица от них не зависит. Вопрос «поворот головы» при pose_uncertain = ask — обязательный: его
# включил владелец (причина pose_uncertain)
AUTO_DECIDED_CHECKS = frozenset({
    "face_detection", "relevance", "face_realness",
    "gender", "age_group", "age_estimate",
    "ethnicity", "ethnic_group", "skin_tone", "skin_ita", "skin_group",
    "head_pose", "yaw", "pitch", "roll",
})
STILL_ASKED = frozenset({"pose_uncertain"})
OPTIONAL_SCALE = 0.5
_OPTIONAL: dict[str, Any] = {}


def optional_enabled() -> bool:
    """Настройка ``review_optional_auto`` (кэш по времени файла настроек)."""
    import os

    from .config import load_config, settings_path

    path = settings_path()
    try:
        key: Any = (path, os.path.getmtime(path))
    except OSError:
        key = (path, None)
    if _OPTIONAL.get("key") != key:
        _OPTIONAL.update(key=key, value=bool(getattr(load_config(path, warn=lambda _m: None),
                                                     "review_optional_auto", True)))
    return bool(_OPTIONAL["value"])


def is_optional(check: str, reason: str, enabled: Optional[bool] = None) -> bool:
    """Вопрос по теме, которую модели решают сами (на годность не влияет) — необязательный."""
    if check not in AUTO_DECIDED_CHECKS or reason in STILL_ASKED:
        return False
    return optional_enabled() if enabled is None else bool(enabled)


def retune_optional_flags(db: Database, cfg: Any) -> int:
    """Открытые вопросы тем, которые решают модели, — к текущей настройке ``review_optional_auto``.

    Включена — важность снижается (исходная — в ``severity_full``), выключена — возвращается.
    Повторный вызов ничего не меняет. Вернуть, сколько вопросов изменено.
    """
    enabled = bool(getattr(cfg, "review_optional_auto", True))
    marks = ",".join("?" * len(AUTO_DECIDED_CHECKS))
    rows = db.query_all(f"SELECT id, reason, severity, details_json FROM review_flags WHERE status = 'open' "
                        f"AND face_id IS NOT NULL AND attribute_or_check IN ({marks})", sorted(AUTO_DECIDED_CHECKS))
    changed = 0
    for r in rows:
        if r["reason"] in STILL_ASKED:
            continue
        try:
            body = json.loads(r["details_json"] or "{}")
        except ValueError:
            continue
        if not isinstance(body, dict):
            continue
        marked = bool(body.get("optional"))
        if enabled == marked:
            continue
        severity = float(r["severity"] or 0.0)
        if enabled:
            body.update(optional=True, severity_full=severity, priority="low")
            severity = round(severity * OPTIONAL_SCALE, 3)
        else:
            severity = float(body.pop("severity_full", severity))
            body.pop("optional", None)
            if severity >= REVIEW_MIN_SEVERITY:
                body.pop("priority", None)
        db.execute("UPDATE review_flags SET severity = ?, details_json = ? WHERE id = ?",
                   (severity, json.dumps(body, ensure_ascii=False, default=str), int(r["id"])))
        changed += 1
    return changed


# причины, которые ведёт не ансамбль, а отдельный этап (фильтр позы — у вопроса «поворот головы»):
# пересчёт ансамбля их не закрывает
EXTERNAL_REASONS = frozenset({"pose_uncertain"})


def sync_flags(db: Database, *, face_id: Optional[int], check: str, flags: Sequence[FlagSpec],
               details: Any, now: float, person_id: Optional[int] = None,
               pair: Optional[Sequence[int]] = None, reasons: Optional[Sequence[str]] = None) -> int:
    """Привести открытые флаги (лицо, проверка) к текущему пересчёту. Вернуть новых.

    Ручная метка по этому атрибуту есть — новых флагов нет, открытые закрываются
    как ``manual``. Лицо отбраковано (ложное, мелкое, дубль…) — новых флагов нет,
    открытые закрываются как ``pipeline:rejected``. Флаг с той же причиной
    обновляется (не дублируется); причины, которых больше нет, закрываются как
    ``pipeline:recompute``. Ничего не удаляется. ``reasons`` — какие причины ведёт этот
    вызов (остальные у этой проверки не трогаются); по умолчанию — все, кроме ``EXTERNAL_REASONS``.
    """
    if face_id is not None and is_rejected(db, face_id):
        db.execute(
            "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = ? "
            "WHERE face_id = ? AND attribute_or_check = ? AND status = 'open'",
            (now, RESOLVED_REJECTED, face_id, check),
        )
        return 0
    if face_id is not None and current_manual(db, face_id, check) is not None:
        db.execute(
            "UPDATE review_flags SET status = 'resolved', resolved_at = ?, resolved_by = 'manual' "
            "WHERE face_id = ? AND attribute_or_check = ? AND status = 'open'",
            (now, face_id, check),
        )
        return 0
    pair_json = json.dumps(sorted(pair)) if pair else None
    where = "attribute_or_check = ? AND status = 'open' AND "
    params: list[Any] = [check]
    if face_id is not None:
        where += "face_id = ?"
        params.append(face_id)
    else:
        where += "face_pair_json IS ?"
        params.append(pair_json)
    existing = {r["reason"]: r for r in db.query_all(f"SELECT * FROM review_flags WHERE {where}", params)}
    managed = set(reasons) if reasons else None
    existing = {k: v for k, v in existing.items()
                if (k in managed if managed is not None else k not in EXTERNAL_REASONS)}
    created = 0
    seen = set()
    for flag in flags:
        seen.add(flag.reason)
        body: dict[str, Any] = {"text": flag.text, "models": details}
        severity = flag.severity
        if face_id is not None and is_optional(check, flag.reason):
            # тему решают модели (D-062): вопрос необязательный, на годность не влияет
            body.update(optional=True, severity_full=severity)
            severity = round(severity * OPTIONAL_SCALE, 3)
        if severity < REVIEW_MIN_SEVERITY:
            body["priority"] = "low"  # хранится, но в очередь по умолчанию не идёт
        payload = json.dumps(body, ensure_ascii=False, default=str)
        if flag.reason in existing:
            db.execute("UPDATE review_flags SET severity = ?, details_json = ? WHERE id = ?",
                       (severity, payload, existing[flag.reason]["id"]))
        else:
            db.execute(
                "INSERT INTO review_flags (face_id, person_id, face_pair_json, attribute_or_check, "
                "reason, severity, details_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                (face_id, person_id, pair_json, check, flag.reason, severity, payload, now),
            )
            created += 1
    for reason, row in existing.items():
        if reason not in seen:
            db.execute(
                "UPDATE review_flags SET status = 'resolved', resolved_at = ?, "
                "resolved_by = 'pipeline:recompute' WHERE id = ?",
                (now, row["id"]),
            )
    return created


# --- ответы моделей и ансамбль --------------------------------------------------------------


def has_predictions(db: Database, face_id: int, model: str, version: str) -> bool:
    row = db.query_one(
        "SELECT 1 AS x FROM face_attribute_predictions WHERE face_id = ? AND model_name = ? "
        "AND model_version = ? LIMIT 1",
        (face_id, model, version),
    )
    return row is not None


def missing_model_answers(db: Database, versions: dict[str, str],
                          tags: Optional[dict[int, str]] = None) -> dict[str, list[tuple[int, str]]]:
    """По каждой модели — лица (face_id, sha256), у которых нет её ответа этой версии.

    Общий выбор для этапа атрибутов (``images_missing_models``) и проверки полноты
    (``completeness``): одна выборка на все модели, без загрузки моделей.

    Только картинки, где этап атрибутов уже прошёл: остальные и так в очереди. Только
    годные лица: у отбракованных атрибуты не считаются, а лицо, ставшее годным
    (человек вернул его, файл снова на месте), так попадёт в очередь само.

    ``tags`` — приписка версии лица (``isolate.face_tags``): лицо с соседями ждёт ответ версии
    «модель+iso» (посчитанный с закрытыми соседями, D-063), без соседей — просто «модель».
    """
    out: dict[str, list[tuple[int, str]]] = {model: [] for model in versions}
    if not versions:
        return out
    marks = ",".join("?" * len(versions))
    rows = db.query_all(
        "SELECT f.face_id, f.sha256, (SELECT GROUP_CONCAT(x, char(10)) FROM (SELECT DISTINCT "
        "p.model_name || char(9) || p.model_version AS x FROM face_attribute_predictions p "
        f"WHERE p.face_id = f.face_id AND p.model_name IN ({marks}))) AS answered FROM faces f "
        "JOIN analysis_jobs j ON j.sha256 = f.sha256 AND j.stage = 'attributes' AND j.status = 'done' "
        "WHERE f.reject_reason IS NULL", tuple(versions))
    tags = tags or {}
    for r in rows:
        face_id = int(r["face_id"])
        have = set((r["answered"] or "").split("\n"))
        tag = tags.get(face_id, "")
        for model, version in versions.items():
            if f"{model}\t{version}{tag}" not in have:
                out[model].append((face_id, str(r["sha256"])))
    return out


def images_missing_models(db: Database, versions: dict[str, str], tags: Optional[dict[int, str]] = None) -> list[str]:
    """Картинки, у лиц которых нет ответа какой-то модели этой версии (модель новая/обновлена)."""
    return sorted({sha for faces in missing_model_answers(db, versions, tags).values() for _, sha in faces})


def embedding_eligible_sql() -> str:
    """Лица, которым этап embed считает векторы: годные для персон, картинка не в отказе."""
    from .cluster import CLUSTER_EXCLUDED

    reasons = ",".join(f"'{r}'" for r in sorted(CLUSTER_EXCLUDED))
    return (f"(f.reject_reason IS NULL OR f.reject_reason NOT IN ({reasons})) "
            "AND a.status != 'rejected'")


def missing_embeddings(db: Database, models: Iterable[str]) -> dict[str, list[tuple[int, str]]]:
    """По каждому эмбеддеру — лица (face_id, sha256) без его вектора (любой версии).

    Только картинки, где этап embed уже прошёл (остальные и так в очереди), и лица с точками
    (без пяти точек эмбеддеры не считают — иначе такое лицо вставало бы в очередь каждый проход). Общий выбор
    для досчёта векторов новой модели профиля (``run_analysis``) и проверки полноты.
    Версия не сравнивается: смена версии эмбеддера (например, OpenCV у SFace) не повод
    пересчитывать векторы — шкала та же, а персоны строятся по одной модели.
    """
    names = list(dict.fromkeys(models))
    out: dict[str, list[tuple[int, str]]] = {m: [] for m in names}
    if not names:
        return out
    marks = ",".join("?" * len(names))
    rows = db.query_all(
        "SELECT f.face_id, f.sha256, (SELECT GROUP_CONCAT(DISTINCT e.model_name) FROM face_embeddings e "
        f"WHERE e.face_id = f.face_id AND e.model_name IN ({marks})) AS have FROM faces f "
        "JOIN analysis_images a ON a.sha256 = f.sha256 "
        "JOIN analysis_jobs j ON j.sha256 = f.sha256 AND j.stage = 'embed' AND j.status = 'done' "
        f"WHERE {embedding_eligible_sql()} AND f.landmarks_json IS NOT NULL", tuple(names))
    for r in rows:
        have = set((r["have"] or "").split(","))
        for model in names:
            if model not in have:
                out[model].append((int(r["face_id"]), str(r["sha256"])))
    return out


def store_predictions(db: Database, face_id: int, model: str, version: str,
                      predictions: Iterable[Prediction], now: float) -> int:
    n = 0
    for p in predictions:
        if p.attribute not in ATTRIBUTES:
            continue
        db.execute(
            """
            INSERT INTO face_attribute_predictions (face_id, attribute, value, value_num, confidence,
                raw_scores_json, null_reason, model_name, model_version, pipeline_version, computed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(face_id, attribute, model_name, model_version) DO UPDATE SET
                value = excluded.value, value_num = excluded.value_num,
                confidence = excluded.confidence, raw_scores_json = excluded.raw_scores_json,
                null_reason = excluded.null_reason, pipeline_version = excluded.pipeline_version,
                computed_at = excluded.computed_at
            """,
            (face_id, p.attribute, p.value, p.value_num, p.confidence,
             json.dumps({k: round(v, 5) for k, v in p.scores.items()}) if p.scores else None,
             p.null_reason, model, version, PIPELINE_VERSION, now),
        )
        n += 1
    return n


def load_votes(db: Database, face_id: int) -> dict[str, list[ModelVote]]:
    """Последняя версия каждой модели по каждому атрибуту лица."""
    rows = db.query_all(
        "SELECT * FROM face_attribute_predictions WHERE face_id = ? ORDER BY computed_at", (face_id,)
    )
    latest: dict[tuple[str, str], Any] = {}
    for row in rows:
        latest[(row["attribute"], row["model_name"])] = row
    votes: dict[str, list[ModelVote]] = {}
    for (attribute, model), row in latest.items():
        scores = json.loads(row["raw_scores_json"]) if row["raw_scores_json"] else {}
        pred = Prediction(attribute, value=row["value"], confidence=row["confidence"] or 0.0,
                          scores=scores, value_num=row["value_num"], null_reason=row["null_reason"])
        votes.setdefault(attribute, []).append(ModelVote(model, row["model_version"], pred))
    return votes


def _face_landmarks(row: Any) -> Optional[np.ndarray]:
    if row is None or not row["landmarks_json"]:
        return None
    try:
        return landmarks_from_list(json.loads(row["landmarks_json"]))
    except (TypeError, ValueError):
        return None


def inter_eye(landmarks: Optional[np.ndarray]) -> Optional[float]:
    if landmarks is None:
        return None
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2 or not np.all(np.isfinite(points[:2])):
        return None
    return float(np.hypot(*(points[1] - points[0])))


def pose_yaw(votes: dict[str, list[ModelVote]]) -> Optional[float]:
    """Поворот головы для отсечения глаз/рта: ответ самой надёжной модели позы."""
    by_model = {v.model: v.prediction.value_num for v in votes.get("yaw", [])
                if v.prediction.value_num is not None and math.isfinite(v.prediction.value_num)}
    for model in POSE_SOURCES:
        if model in by_model:
            return float(by_model[model])
    return next(iter(by_model.values()), None)


def face_geometry(db: Database, face_id: int, votes: dict[str, list[ModelVote]]) -> FaceGeometry:
    row = db.query_one("SELECT landmarks_json FROM faces WHERE face_id = ?", (face_id,))
    return FaceGeometry(inter_eye=inter_eye(_face_landmarks(row)), yaw=pose_yaw(votes))


def recompute_ensemble(db: Database, face_id: int, rules: EnsembleRules, now: float) -> dict[str, EnsembleResult]:
    """Пересчитать ансамбль и флаги лица. Ответы моделей и ручные метки не трогаются.

    На отбракованном лице ансамбль считается (дёшево, нужен выгрузке), а флаги — нет:
    ``sync_flags`` закрывает их как ``pipeline:rejected``.
    """
    from . import agegender, demographics

    results: dict[str, EnsembleResult] = {}
    all_votes = load_votes(db, face_id)
    geometry = face_geometry(db, face_id, all_votes)
    for attribute, votes in all_votes.items():
        if attribute not in ATTRIBUTES:
            continue
        result = combine(attribute, votes, rules, geometry)
        if result is not None:
            results[attribute] = result
    # возраст и пол — по правилу, выбранному на открытых наборах (agegender select), если оно есть
    agegender.apply(results, all_votes)
    # этническая группа и грубый тон кожи для баланса датасета (D-058)
    demographics.apply(results, all_votes, geometry)
    for attribute, result in results.items():
        db.execute(
            """
            INSERT INTO face_attribute_ensemble (face_id, attribute, value, value_num, confidence,
                agreement_score, n_models, contributing_models_json, rule_version, computed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(face_id, attribute) DO UPDATE SET
                value = excluded.value, value_num = excluded.value_num,
                confidence = excluded.confidence, agreement_score = excluded.agreement_score,
                n_models = excluded.n_models,
                contributing_models_json = excluded.contributing_models_json,
                rule_version = excluded.rule_version, computed_at = excluded.computed_at
            """,
            (face_id, attribute, result.value, result.value_num, result.confidence, result.agreement,
             result.n_models, json.dumps(result.contributing, ensure_ascii=False), rules.version, now),
        )
        sync_flags(db, face_id=face_id, check=attribute, flags=result.flags,
                   details={"ensemble": {"value": result.value, "value_num": result.value_num,
                                         "confidence": round(result.confidence, 4),
                                         "agreement": round(result.agreement, 4)},
                            "models": result.contributing},
                   now=now)
    return results


def run_attribute_models(models: dict[str, Any], ctx: FaceContext, *, db: Database, face_id: int,
                         now: float, force: bool = False,
                         only: Optional[Iterable[str]] = None,
                         log: Callable[[str], None] = print) -> dict[str, int]:
    """Прогнать атрибутные модели по лицу; уже посчитанное этой версией — пропустить."""
    wanted = set(only) if only is not None else None
    done: dict[str, int] = {}
    for name, model in models.items():
        if wanted is not None and name not in wanted:
            continue
        if not force and has_predictions(db, face_id, name, model.version):
            continue
        try:
            preds = model.predict(ctx)
        except Exception as exc:  # noqa: BLE001 — одна модель не роняет лицо
            log(f"[!] {name}: лицо {face_id}: {type(exc).__name__}: {exc}")
            preds = [Prediction(a, null_reason=f"error: {type(exc).__name__}")
                     for a in getattr(model, "attributes", ())]
        done[name] = store_predictions(db, face_id, name, model.version, preds, now)
    return done


def store_detections(db: Database, sha256: str, per_model: dict[str, tuple[str, list[Detection]]],
                     matched: list[tuple[int, ConsensusFace]], now: float) -> None:
    """Сырые рамки каждого детектора; совпавшие помечены face_id консенсуса."""
    owner: dict[int, int] = {}
    for face_id, face in matched:
        for det in face.members.values():
            owner[id(det)] = face_id
    db.execute("DELETE FROM face_detections WHERE sha256 = ?", (sha256,))
    for model, (version, dets) in per_model.items():
        for det in dets:
            db.execute(
                "INSERT INTO face_detections (sha256, face_id, model_name, model_version, x, y, w, h, "
                "score, landmarks_json, computed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sha256, owner.get(id(det)), model, version, det.x, det.y, det.w, det.h, det.score,
                 json.dumps(det.landmarks_list()) if det.landmarks is not None else None, now),
            )


def store_embedding(db: Database, face_id: int, model: str, version: str, vector: np.ndarray,
                    now: float) -> None:
    db.execute(
        "INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(face_id, model_name, model_version) DO UPDATE SET "
        "vector = excluded.vector, dim = excluded.dim, computed_at = excluded.computed_at",
        (face_id, model, version, int(vector.size), np.asarray(vector, "<f4").tobytes(), now),
    )


def store_image_embedding(db: Database, sha256: str, image_id: Optional[int], model: str,
                          version: str, vector: np.ndarray, now: float) -> None:
    db.execute(
        "INSERT INTO image_embeddings (sha256, image_id, model_name, model_version, dim, vector, "
        "computed_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(sha256, model_name, model_version) "
        "DO UPDATE SET vector = excluded.vector, computed_at = excluded.computed_at",
        (sha256, image_id, model, version, int(vector.size), np.asarray(vector, "<f4").tobytes(), now),
    )


def load_rules(db: Database) -> EnsembleRules:
    """Последняя сохранённая версия правил (``calibrate``) или правила по умолчанию.

    Метка весов по открытым наборам (``configs/attribute_weights.yaml``) — в версии правил:
    сменился файл — строки ансамбля, посчитанные по прежним весам, пересчитаются сами.
    """
    from . import agegender, demographics
    from .taxonomy import public_weights

    row = db.query_one("SELECT rules_json FROM ensemble_rules ORDER BY created_at DESC LIMIT 1")
    rules = EnsembleRules() if row is None else EnsembleRules.from_dict(json.loads(row["rules_json"]))
    base = "+".join(part for part in rules.version.split("+") if not part.startswith(("pw", "ag", "dm")))
    # метки весов по открытым наборам, правила возраста/пола и этнической группы / тона кожи:
    # сменились — ансамбль пересчитается
    rules.version = "+".join(part for part in (base, public_weights()[0], agegender.tag(), demographics.tag())
                             if part)
    return rules


# --- пересчёт по уже сохранённым данным (без повторного прогона моделей) ------------------


def _stored_groups(db: Database, sha256: str) -> tuple[list[tuple[int, dict[str, Detection]]], list[str]]:
    """Группы рамок детекторов по лицам консенсуса и список детекторов, что работали."""
    faces = db.query_all(
        "SELECT face_id, detector_version FROM faces WHERE sha256 = ? AND detector = 'consensus' "
        "ORDER BY face_id", (sha256,))
    if not faces:
        return [], []
    models = [m for m in (faces[0]["detector_version"] or "").split("+") if m]
    groups: dict[int, dict[str, Detection]] = {int(f["face_id"]): {} for f in faces}
    for r in db.query_all("SELECT face_id, model_name, x, y, w, h, score FROM face_detections "
                          "WHERE sha256 = ? AND face_id IS NOT NULL", (sha256,)):
        face_id = int(r["face_id"])
        if face_id in groups:
            groups[face_id][r["model_name"]] = Detection(
                x=float(r["x"]), y=float(r["y"]), w=float(r["w"]), h=float(r["h"]), score=float(r["score"]))
    return [(fid, g) for fid, g in groups.items() if g], models


def recompute_detection_flags(db: Database, sha256: str, now: float) -> None:
    """Флаги «детекторы расходятся» картинки по сохранённым рамкам — по текущим правилам.

    Нужен, когда правила флагов поменялись (промахи ближнего плана больше не флаг), а
    детекция уже прошла: детекторы заново не запускаются. Вызывается в транзакции.
    """
    groups, models = _stored_groups(db, sha256)
    if len(models) < 2 or not groups:
        return
    row = db.query_one("SELECT height FROM analysis_images WHERE sha256 = ?", (sha256,))
    image_h = float(row["height"]) if row and row["height"] else None
    accepted = [(fid, g) for fid, g in groups if not is_rejected(db, fid)]
    mismatch = count_mismatch([g for _, g in accepted], models, image_h)
    first = accepted[0][0] if accepted else None
    for face_id, group in groups:
        flags = detection_flags(group, models, image_h)
        if face_id == first and mismatch is not None:
            flags.append(mismatch)
        sync_flags(db, face_id=face_id, check="face_detection", flags=flags,
                   details={m: {"score": round(d.score, 3),
                                "box": [round(d.x), round(d.y), round(d.w), round(d.h)]}
                            for m, d in group.items()},
                   now=now)


def stored_visible_pct(db: Database, face_id: int) -> Optional[float]:
    """Средняя видимая доля лица (%) по последним ответам моделей разбора/окклюзии."""
    votes = load_votes(db, face_id).get("visible_pct", [])
    values = [v.prediction.value_num for v in votes
              if v.prediction.value_num is not None and math.isfinite(v.prediction.value_num)]
    return float(sum(values) / len(values)) if values else None


def stored_false_face(db: Database, face_id: int, cfg: Any) -> Optional[str]:
    """``not_face`` по уже сохранённым данным лица (разбор, рамки детекторов, точки)."""
    from .quality import false_face_reason

    face = db.query_one("SELECT * FROM faces WHERE face_id = ?", (face_id,))
    if face is None or face["detector"] == "manual":
        return None  # лицо, нарисованное человеком, — не ложное по определению
    dets = db.query_all("SELECT score FROM face_detections WHERE face_id = ?", (face_id,))
    detectors = len([m for m in (face["detector_version"] or "").split("+") if m]) \
        if face["detector"] == "consensus" else 1
    return false_face_reason(
        cfg, visible_pct=stored_visible_pct(db, face_id),
        found=len(dets) if dets else None, detectors=detectors,
        best_score=max((float(d["score"]) for d in dets), default=None),
        landmarks=_face_landmarks(face), box_w=float(face["w"] or 0.0))
