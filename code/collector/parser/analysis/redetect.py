"""Повторный поиск лиц текущими детекторами (F12, ``analyze --redetect``) — только по команде.

Обычный проход лица, уже найденные на снимке, не ищет заново. ``--redetect`` ставит на этап поиска лиц
снимки, разобранные другим набором детекторов (``analysis_images.detector_version``), и снимки «лиц нет».
Новые рамки сопоставляются со старыми по IoU ≥ ``IOU_MATCH``:

* совпала — то же лицо: ``face_id``, ручные метки и решения, векторы остаются; рамка, точки и уверенность —
  новые; причина отказа этапа детекции — по новой рамке (у лица с ручными метками причина не меняется);
* новая рамка без пары — новое лицо;
* старое лицо без пары — не удаляется: причина ``not_face`` (текущие детекторы его не видят), из персон
  выходит; лицо с ручными метками и ручное лицо не трогаются.

«Лиц нет» уходит в карантин (автоудаление D-078, уборка 04:00) только если снимок перепроверен текущим
набором детекторов: версия детекции снимка совпадает с записанной проходом (``analysis_state``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..db.connection import Database
from .quality import REASON_LOW_CONFIDENCE, REASON_NOT_FACE, REASON_NOT_PHOTO, REASON_TOO_SMALL

IOU_MATCH = 0.5
# причины, которые ставит этап поиска лиц (relevance_reason): по новой рамке пересчитываются
DETECTION_REASONS = frozenset({REASON_LOW_CONFIDENCE, REASON_TOO_SMALL, REASON_NOT_PHOTO, REASON_NOT_FACE})
MANIFEST_KEY = "detector_version"


def current_version(detectors: Sequence[Any]) -> str:
    """Версия детекции, которую пишет ``_detect`` при всех работающих детекторах набора."""
    if not detectors:
        return ""
    if len(detectors) > 1:
        return "+".join(d.name for d in detectors)
    return str(detectors[0].version)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Пересечение / объединение рамок (x, y, w, h)."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match(old: Sequence[Sequence[float]], new: Sequence[Sequence[float]],
          threshold: float = IOU_MATCH) -> list[tuple[int, int]]:
    """Пары (индекс старой, индекс новой): жадно по убыванию IoU, каждая рамка — не больше одной пары."""
    scored = sorted(((iou(o, n), i, j) for i, o in enumerate(old) for j, n in enumerate(new)), reverse=True)
    used_old: set[int] = set()
    used_new: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for value, i, j in scored:
        if value < threshold:
            break
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        pairs.append((i, j))
    return sorted(pairs)


def manual_faces(db: Database, sha256: str) -> set[int]:
    """Лица снимка с ручным: нарисованные человеком, с ручными метками или решениями."""
    from .housekeeping import _MANUAL_FACE

    return {int(r["face_id"]) for r in db.query_all(
        f"SELECT f.face_id FROM faces f WHERE f.sha256 = ? AND ({_MANUAL_FACE})", (sha256,))}


def requeue(db: Database, queue: Any, version: str, *, limit: Optional[int] = None) -> int:
    """Снимки, разобранные не текущим набором детекторов, и снимки «лиц нет» — снова на этап поиска лиц."""
    from .jobs import STAGE_DETECT

    if not version:
        return 0
    sql = ("SELECT sha256 FROM analysis_images WHERE (status = 'done' OR (status = 'rejected' "
           "AND reject_reason = 'no_face')) AND COALESCE(detector_version, '') != ? ORDER BY sha256")
    params: list[Any] = [version]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    rows = db.query_all(sql, params)
    with db.transaction():
        return sum(int(queue.requeue_one(str(r["sha256"]), STAGE_DETECT)) for r in rows)


def checked_version(db: Database) -> Optional[str]:
    """Версия детекции последнего прохода с поиском лиц (``analysis_state``) или None."""
    from .completeness import read_manifest

    value = read_manifest(db).get(MANIFEST_KEY)
    return str(value) if value else None


__all__ = ["DETECTION_REASONS", "IOU_MATCH", "checked_version", "current_version", "iou", "manual_faces",
           "match", "requeue"]
