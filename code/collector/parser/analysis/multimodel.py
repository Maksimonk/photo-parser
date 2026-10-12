"""Несколько моделей на задачу: консенсус детекторов, атрибуты, ансамбль, флаги.

Здесь всё, что пишет в таблицы миграции 002 (``analysis_db``):

* ``face_detections`` — рамка каждого детектора; консенсус — в ``faces``;
* ``face_attribute_predictions`` — ответ каждой модели (пересчёт — upsert только сюда);
* ``face_attribute_ensemble`` — итог по правилам версии ``rule_version``;
* ``review_flags`` — «нужна ручная проверка»: не удаляются никогда, закрываются
  ручной меткой (``resolved_by = manual``) или пересчётом, когда расхождения нет;
* ``face_embeddings`` / ``image_embeddings`` — векторы по моделям.

Ручные метки (``manual_labels``) этот модуль только читает.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from ..db.connection import Database
from .detectors import Detection
from .ensemble import EnsembleResult, FlagSpec, ModelVote, combine
from .taxonomy import ATTRIBUTES, EnsembleRules
from .zoo.base import FaceContext, Prediction

PIPELINE_VERSION = "analysis-ensemble-v1"
MATCH_IOU = 0.4  # рамки разных детекторов — одно лицо
DISAGREE_IOU = 0.5  # совпали, но рамки разошлись сильнее — флаг
CONFIDENT_DET = 0.8  # лицо нашёл один детектор с такой уверенностью — флаг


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
APPROX_LANDMARKS = frozenset({"mp_detector"})


def consensus(per_model: dict[str, list[Detection]]) -> list[ConsensusFace]:
    """Сопоставить рамки детекторов по IoU и усреднить с весом уверенности.

    Точки лица — от детекторов, у которых они полные (взвешенно); так SCRFD/YuNet
    дают глаза, а квадратная рамка BlazeFace лишь уточняет положение.
    """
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
        flags: list[FlagSpec] = []
        missing = [m for m in per_model if m not in group]
        if missing and max(d.score for d in dets) >= CONFIDENT_DET:
            found = ", ".join(f"{m}: лицо {d.score:.2f}" for m, d in group.items())
            flags.append(FlagSpec("detectors_disagree", round(min(1.0, 0.4 + max(d.score for d in dets) / 2), 3),
                                  f"{found}; {', '.join(missing)}: лица нет"))
        if len(dets) >= 2:
            worst = min(iou(a, b) for i, a in enumerate(dets) for b in dets[i + 1:])
            if worst < DISAGREE_IOU:
                flags.append(FlagSpec("box_disagreement", round(1.0 - worst, 3),
                                      f"рамки детекторов совпадают слабо: IoU {worst:.2f}"))
        faces.append(ConsensusFace(Detection(x=x, y=y, w=w, h=h, score=score, landmarks=landmarks),
                                   dict(group), flags))
    counts = {m: len(d) for m, d in per_model.items()}
    if len(set(counts.values())) > 1 and faces:
        text = ", ".join(f"{m}: {n} лиц(а)" for m, n in counts.items())
        faces[0].flags.append(FlagSpec("face_count_mismatch", 0.6, text))
    faces.sort(key=lambda f: (-f.detection.score, f.detection.x, f.detection.y))
    return faces


# --- флаги -----------------------------------------------------------------------------


def current_manual(db: Database, face_id: int, attribute: str) -> Optional[Any]:
    return db.query_one(
        "SELECT * FROM manual_labels WHERE face_id = ? AND attribute = ? AND superseded_by IS NULL",
        (face_id, attribute),
    )


def sync_flags(db: Database, *, face_id: Optional[int], check: str, flags: Sequence[FlagSpec],
               details: Any, now: float, person_id: Optional[int] = None,
               pair: Optional[Sequence[int]] = None) -> int:
    """Привести открытые флаги (лицо, проверка) к текущему пересчёту. Вернуть новых.

    Ручная метка по этому атрибуту есть — новых флагов нет, открытые закрываются
    как ``manual``. Флаг с той же причиной обновляется (не дублируется); причины,
    которых больше нет, закрываются как ``pipeline:recompute``. Ничего не удаляется.
    """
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
    created = 0
    seen = set()
    for flag in flags:
        seen.add(flag.reason)
        payload = json.dumps({"text": flag.text, "models": details}, ensure_ascii=False, default=str)
        if flag.reason in existing:
            db.execute("UPDATE review_flags SET severity = ?, details_json = ? WHERE id = ?",
                       (flag.severity, payload, existing[flag.reason]["id"]))
        else:
            db.execute(
                "INSERT INTO review_flags (face_id, person_id, face_pair_json, attribute_or_check, "
                "reason, severity, details_json, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)",
                (face_id, person_id, pair_json, check, flag.reason, flag.severity, payload, now),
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


def images_missing_models(db: Database, versions: dict[str, str]) -> list[str]:
    """Картинки, у лиц которых нет ответа какой-то модели этой версии (модель новая/обновлена).

    Только картинки, где этап атрибутов уже прошёл: остальные и так в очереди.
    """
    shas: set[str] = set()
    for model, version in versions.items():
        rows = db.query_all(
            "SELECT DISTINCT f.sha256 FROM faces f "
            "JOIN analysis_jobs j ON j.sha256 = f.sha256 AND j.stage = 'attributes' AND j.status = 'done' "
            "WHERE NOT EXISTS (SELECT 1 FROM face_attribute_predictions p WHERE p.face_id = f.face_id "
            "AND p.model_name = ? AND p.model_version = ?)", (model, version))
        shas.update(r["sha256"] for r in rows)
    return sorted(shas)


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


def recompute_ensemble(db: Database, face_id: int, rules: EnsembleRules, now: float) -> dict[str, EnsembleResult]:
    """Пересчитать ансамбль и флаги лица. Ответы моделей и ручные метки не трогаются."""
    results: dict[str, EnsembleResult] = {}
    for attribute, votes in load_votes(db, face_id).items():
        result = combine(attribute, votes, rules)
        if result is None:
            continue
        results[attribute] = result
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
    """Последняя сохранённая версия правил (``calibrate``) или правила по умолчанию."""
    row = db.query_one("SELECT rules_json FROM ensemble_rules ORDER BY created_at DESC LIMIT 1")
    if row is None:
        return EnsembleRules()
    return EnsembleRules.from_dict(json.loads(row["rules_json"]))
