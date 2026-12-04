"""Строгий отбор лиц (D-057): «лучше меньше, но точно подходящих», отсеянное — на ручной просмотр.

Правила поверх прежних фильтров (детекция, «анфас», размытие, качество):

* **размер** — высота кадра лица на исходном фото (кадр кропа «как на документы», ``frame.py``;
  ``quality.frame_size_px``, D-084), не меньше ``min_face_frame_px`` (400 px): ``too_small``. Высота
  самого лица (линия роста волос — подбородок, ``face_height``, D-078; ``min_face_height_px``) по
  умолчанию не отбор, а фильтр «Высота лица»;
* **паспортное соответствие** — грубые нарушения ICAO / ISO/IEC 29794-5 (``analysis/passport``):
  ``passport``; мягкие — только предупреждения в карточке лица;
* **живое лицо** — CLIP по кропу лица (``face_realness``): вероятность «рисунок, статуя, маска,
  рендер, логотип» у моделей в среднем не ниже ``NOT_LIVE_MIN`` — ``not_live``.

**Ручное решение** — метка ``selection`` в ``manual_labels`` (история, отмена — как у всех
меток): ``accept`` («всё же годное») снимает любой отказ фильтров, кроме повтора картинки,
удалённого файла и убранного вручную лица; ``reject`` («подтвердить отказ») держит лицо в
отказе, даже если пороги потом ослабнут (причина — прежняя или ``manual_rejected``). Анализ
метку не перетирает: этап качества применяет её последней. Перекрытая причина хранится в
заметке метки (``was:<причина>``) — снятие метки «всё же годное» её возвращает сразу.

Пересчёт по сохранённому (``refilter``) — в начале анализа: порог размера сменился — лица
выходят в отказ или возвращаются (вернувшимся досчитываются модели); пороги паспорта/«живого»
сменились — картинки уходят на этап качества.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..db.connection import Database
from .config import AnalysisConfig
from .quality import (NOT_REAL_FACES, REASON_BLURRY, REASON_DUPLICATE, REASON_LOW_QUALITY, REASON_MANUAL_REJECTED,
                      REASON_MANUAL_REMOVED, REASON_NOT_LIVE, REASON_PASSPORT, REASON_SOURCE_DELETED,
                      REASON_TOO_SMALL, face_size_px, most_severe, size_reason)

SELECTION = "selection"  # атрибут ручного решения в manual_labels (вне таксономии: модели его не ставят)
ACCEPT, REJECT = "accept", "reject"
SELECTION_VALUES = (ACCEPT, REJECT)
# эти отказы человек не отменяет: картинка — повтор, файла нет, лицо убрано им самим
NOT_OVERRIDABLE = frozenset({REASON_DUPLICATE, REASON_SOURCE_DELETED, REASON_MANUAL_REMOVED})
# «не живое»: средняя по моделям CLIP вероятность «не живое лицо» (1 − real) не ниже —
# отказ. Выбор на копии базы, CelebA, LFW и стилизациях CelebA (D-057)
NOT_LIVE_MIN = 0.6
REALNESS_MODELS = ("clip_b16", "clip_b32")
_WAS = "was:"
# причины легче отказов строгого отбора: годное лицо с ними может стать passport / not_live
_LIGHTER = (None, REASON_BLURRY, REASON_LOW_QUALITY, REASON_MANUAL_REJECTED)


# --- ручное решение ------------------------------------------------------------------------------


def manual_selection(db: Database, face_id: int) -> Optional[str]:
    row = db.query_one("SELECT value FROM manual_labels WHERE face_id = ? AND attribute = ? "
                       "AND superseded_by IS NULL", (int(face_id), SELECTION))
    return row["value"] if row is not None and row["value"] in SELECTION_VALUES else None


def manual_selections(db: Database, face_ids: list[int]) -> dict[int, str]:
    if not face_ids:
        return {}
    rows = db.query_all(f"SELECT face_id, value FROM manual_labels WHERE attribute = ? AND superseded_by IS NULL "
                        f"AND face_id IN ({', '.join('?' * len(face_ids))})", (SELECTION, *face_ids))
    return {int(r["face_id"]): r["value"] for r in rows if r["value"] in SELECTION_VALUES}


def final_reason(reason: Optional[str], manual: Optional[str]) -> Optional[str]:
    """Причина отказа с учётом ручного решения (последний шаг этапа качества)."""
    if manual == ACCEPT and reason not in NOT_OVERRIDABLE:
        return None
    if manual == REJECT:
        return reason or REASON_MANUAL_REJECTED
    return reason


def set_selection(db: Database, face_id: int, value: Optional[str], *, reviewer: str, now: float,
                  cfg: Optional[AnalysisConfig] = None) -> dict[str, Any]:
    """«Всё же годное» (accept) / «подтвердить отказ» (reject) / снять (None) — сразу, без анализа."""
    from . import cluster as clustering
    from .jobs import STAGE_ATTRIBUTES, STAGE_POSE, STAGE_QUALITY, JobQueue
    from .multimodel import close_face_flags

    if value not in (None, *SELECTION_VALUES):
        raise ValueError(f"решение {value!r}: есть {', '.join(SELECTION_VALUES)}")
    face = db.query_one("SELECT face_id, sha256, reject_reason FROM faces WHERE face_id = ?", (int(face_id),))
    if face is None:
        raise KeyError(f"нет лица {face_id}")
    current = face["reject_reason"]
    if value == ACCEPT and current in NOT_OVERRIDABLE:
        raise ValueError("это лицо вернуть нельзя: картинка — повтор другой, файла нет или лицо убрано вручную")
    previous = db.query_one("SELECT * FROM manual_labels WHERE face_id = ? AND attribute = ? AND superseded_by IS NULL",
                            (int(face_id), SELECTION))
    # что перекрыто меткой: отказ фильтров на момент решения (при снятии «всё же годное» — вернуть его)
    was = _was(previous["note"]) if previous is not None else None
    before = previous["value"] if previous is not None else None
    note = f"{_WAS}{current}" if current else (f"{_WAS}{was}" if was and before == value else None)
    queue = JobQueue(db)
    with db.transaction():
        from .history import append_current

        new_id, _ = append_current(db, "manual_labels", {"face_id": int(face_id), "attribute": SELECTION},
                                   {"value": value, "reviewer": reviewer, "created_at": now, "note": note})
        if value == ACCEPT:
            new = None
        elif value == REJECT:
            new = current or REASON_MANUAL_REJECTED
        elif before == ACCEPT:
            new = was  # «всё же годное» снято — отказ фильтров, который оно перекрывало
        elif before == REJECT and current == REASON_MANUAL_REJECTED:
            new = None  # отказ держался только меткой
        else:
            new = current
        # дальше этап качества пересчитает всё заново по текущим порогам
        if new != current:
            db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?", (new, int(face_id)))
            # лицо ↔ персона сразу (контракт F1): негодное — из персоны, «всё же годное» — снова в персоны
            clustering.sync_eligibility(db, [int(face_id)], now)
        if new is not None and current is None:
            close_face_flags(db, int(face_id), now)
        if new is None and current is not None:
            # годное лицо без ответов моделей (отсеяно до них) — досчитать атрибуты и позу
            has = db.query_one("SELECT 1 AS x FROM face_attribute_predictions WHERE face_id = ? LIMIT 1",
                               (int(face_id),))
            if has is None:
                queue.requeue_one(face["sha256"], STAGE_ATTRIBUTES)
                queue.requeue_one(face["sha256"], STAGE_POSE)
        # люди на снимке, лучший кадр, эмбеддинг для персон — пересчитает этап качества
        queue.requeue_one(face["sha256"], STAGE_QUALITY)
    return {"face_id": int(face_id), "selection": value, "reject_reason": new, "label_id": new_id}


def _was(note: Optional[str]) -> Optional[str]:
    if note and note.startswith(_WAS):
        return note[len(_WAS):] or None
    return None


# --- «живое лицо» -------------------------------------------------------------------------------


def not_live_score(db: Database, face_id: int) -> Optional[float]:
    """Средняя по моделям CLIP вероятность «не живое лицо» (последние версии); None — не считали."""
    rows = db.query_all(
        f"SELECT model_name, raw_scores_json FROM face_attribute_predictions WHERE face_id = ? "
        f"AND attribute = 'face_realness' AND raw_scores_json IS NOT NULL "
        f"AND model_name IN ({', '.join('?' * len(REALNESS_MODELS))}) ORDER BY computed_at",
        (int(face_id), *REALNESS_MODELS))
    latest: dict[str, float] = {}
    for r in rows:
        try:
            scores = json.loads(r["raw_scores_json"])
        except ValueError:
            continue
        if "real" in scores:
            latest[r["model_name"]] = 1.0 - float(scores["real"])
    return sum(latest.values()) / len(latest) if latest else None


def not_live_min(cfg: AnalysisConfig) -> float:
    return float(getattr(cfg, "not_live_min", NOT_LIVE_MIN))


def strict_reasons(db: Database, face_id: int, cfg: AnalysisConfig) -> Optional[str]:
    """Отказы строгого отбора по сохранённым ответам моделей: not_live, passport (или None)."""
    from .passport import face_verdict

    reasons = []
    score = not_live_score(db, face_id)
    if score is not None and score >= not_live_min(cfg):
        reasons.append(REASON_NOT_LIVE)
    if cfg.passport_filter and face_verdict(db, face_id).hard:
        reasons.append(REASON_PASSPORT)
    return most_severe(*reasons)


# --- пересчёт по сохранённому ------------------------------------------------------------------


def refilter(db: Database, cfg: AnalysisConfig, queue: Any, now: float) -> dict[str, int]:
    """Порог размера / паспорта / «живого» сменился: применить к уже разобранным лицам.

    * лицо стало мельче порога — ``too_small`` сразу (из персон, флаги закрыть) и этап качества;
    * ``too_small`` по высоте, а порог теперь ниже — причина снимается, лицу досчитываются модели
      (атрибуты и поза; они ставят этап качества);
    * отказы паспорта и «не живое» разошлись с сохранёнными ответами моделей — этап качества.
    Ручное решение (``selection``) не трогается. Повторный вызов ничего не меняет.
    """
    from . import cluster as clustering
    from .jobs import STAGE_ATTRIBUTES, STAGE_POSE, STAGE_QUALITY
    from .multimodel import close_face_flags
    from .detectors import Detection

    out = {"too_small": 0, "returned": 0, "requeued": 0, "frames": 0}
    rows = db.query_all(
        "SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.det_score, f.reject_reason, f.detector, f.face_height_px, "
        "f.frame_height_px, a.width, a.height, q.inter_eye_px, q.computed_at AS q_at, q.sharpness, q.blur_px FROM faces f "
        "JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
        "LEFT JOIN face_quality q ON q.face_id = f.face_id ORDER BY f.face_id")
    frames = frame_heights(db, rows, cfg)
    out["frames"] = len(frames["changed"])
    manual = manual_selections(db, [int(r["face_id"]) for r in rows])
    stale: set[str] = set()
    for r in rows:
        face_id, reason = int(r["face_id"]), r["reject_reason"]
        if face_id in manual or reason in NOT_REAL_FACES or reason in NOT_OVERRIDABLE:
            continue
        det = Detection(x=float(r["x"] or 0), y=float(r["y"] or 0), w=float(r["w"] or 0), h=float(r["h"] or 0),
                        score=float(r["det_score"] or 0),
                        face_height_px=None if r["face_height_px"] is None else float(r["face_height_px"]),
                        frame_height_px=frames["height"].get(face_id))
        small = size_reason(cfg, det, r["width"], r["height"]) is not None or (
            cfg.min_inter_eye_px > 0 and r["inter_eye_px"] is not None
            and float(r["inter_eye_px"]) < cfg.min_inter_eye_px)
        if small and most_severe(reason, REASON_TOO_SMALL) == REASON_TOO_SMALL and reason != REASON_TOO_SMALL:
            with db.transaction():
                db.execute("UPDATE faces SET reject_reason = ? WHERE face_id = ?", (REASON_TOO_SMALL, face_id))
                clustering.sync_eligibility(db, [face_id], now, model=cfg.cluster_embedder)
                close_face_flags(db, face_id, now)
                queue.requeue_one(r["sha256"], STAGE_QUALITY)
            out["too_small"] += 1
            continue
        if reason == REASON_TOO_SMALL and not small:
            with db.transaction():
                db.execute("UPDATE faces SET reject_reason = NULL WHERE face_id = ?", (face_id,))
                # снова годное: вектор есть — сразу в очередь персон (контракт F1), нет — embed
                clustering.sync_eligibility(db, [face_id], now, model=cfg.cluster_embedder)
                queue.requeue_one(r["sha256"], STAGE_ATTRIBUTES)
                queue.requeue_one(r["sha256"], STAGE_POSE)
            out["returned"] += 1
            continue
        if reason in _LIGHTER and r["q_at"] is not None and _blur_stale(r, reason, det, cfg):
            stale.add(r["sha256"])  # размытие в px не мерилось (лица до D-095) или порог сменился
            continue
        if reason in _LIGHTER or reason in (REASON_PASSPORT, REASON_NOT_LIVE):
            has = db.query_one("SELECT 1 AS x FROM face_attribute_predictions WHERE face_id = ? LIMIT 1", (face_id,))
            if has is None:
                continue  # модели лицо не смотрели — пересчитывать нечего
            wanted = strict_reasons(db, face_id, cfg)
            if reason in (REASON_PASSPORT, REASON_NOT_LIVE):
                changed = wanted != reason  # отказ строгого отбора больше не тот
            else:
                changed = wanted is not None  # годное или легче — теперь отказ строгого отбора
            if changed:
                stale.add(r["sha256"])
    if stale:
        with db.transaction():
            for sha in sorted(stale):
                queue.requeue_one(sha, STAGE_QUALITY)
        out["requeued"] = len(stale)
    if out["too_small"]:
        with db.transaction():
            clustering.update_best_shots(db, now)
        # лица ушли из персон — группы «Дубли лиц» сразу без них (D-078): иначе до конца прохода
        # группа показывала бы ушедшие кадры и лучший кадр, которого у человека больше нет
        from .face_groups import rebuild

        rebuild(db, now=now, auto_remove=cfg.face_dup_auto_remove, one_per_person=cfg.person_one_face)
    return out


def _blur_stale(r: Any, reason: Optional[str], det: Any, cfg: AnalysisConfig) -> bool:
    """Этап качества нужен заново: размытие в px не измерено или «размыто» разошлось с порогами (D-095)."""
    from .quality import face_size_px, soft_face

    if r["blur_px"] is None:
        return float(getattr(cfg, "min_sharp_height_px", 0) or 0) > 0
    blurry = (r["sharpness"] is not None and float(r["sharpness"]) < cfg.blur_min_sharpness) or soft_face(
        cfg, face_size_px(det), float(r["blur_px"]))
    return blurry != (reason == REASON_BLURRY) and (blurry or reason == REASON_BLURRY)


def frame_heights(db: Database, rows: list[Any], cfg: AnalysisConfig) -> dict[str, Any]:
    """Высота кадра кропа (D-084) каждого лица ``rows`` по рамкам всех детекторов — и в базу, где её нет
    или она другая (сменились настройки кропа: запас, пропорция). → {"height": {face_id: px}, "changed": [...]}."""
    from .folders import frame_height
    from .frame import attach_boxes

    faces = [{"face_id": int(r["face_id"]), "x": float(r["x"] or 0), "y": float(r["y"] or 0),
              "w": float(r["w"] or 0), "h": float(r["h"] or 0)} for r in rows]
    attach_boxes(db.query_all, faces)
    stored = {int(r["face_id"]): r["frame_height_px"] for r in rows}
    height: dict[int, float] = {}
    changed: list[tuple[float, int]] = []
    for f in faces:
        value = round(frame_height(f, cfg), 1)
        height[f["face_id"]] = value
        old = stored.get(f["face_id"])
        if old is None or abs(float(old) - value) > 0.5:
            changed.append((value, f["face_id"]))
    if changed:
        with db.transaction():
            for value, face_id in changed:
                db.execute("UPDATE faces SET frame_height_px = ? WHERE face_id = ?", (value, face_id))
    return {"height": height, "changed": [face_id for _, face_id in changed]}


def frame_text(height: Optional[float], cfg: AnalysisConfig) -> str:
    """«мелкий кадр лица: 312 px по высоте, нужно от 400 px» — для «почему отклонено» (D-084)."""
    if height is None:
        return "мелкий кадр лица"
    return f"мелкий кадр лица: {height:.0f} px по высоте, нужно от {cfg.min_face_frame_px} px"


def size_text(height: Optional[float], cfg: AnalysisConfig) -> str:
    """«мелкое лицо: 312 px по высоте, нужно от 400 px» — для «почему отклонено» (высота — D-078)."""
    if height is None:
        return "мелкое лицо"
    return f"мелкое лицо: {height:.0f} px по высоте, нужно от {cfg.min_face_height_px} px"


__all__ = ["ACCEPT", "REJECT", "SELECTION", "final_reason", "manual_selection", "set_selection",
           "not_live_score", "strict_reasons", "refilter", "face_size_px", "size_text", "frame_text", "frame_heights"]
