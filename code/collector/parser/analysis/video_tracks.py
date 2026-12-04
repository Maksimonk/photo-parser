"""Видео: лица прослеживаются по кадрам — один след = один человек (D-066).

Владелец: «если запускается с видео — анализировать каждый кадр, понимать, что эти кадры — один
человек, склеивать их, выбирать лучшие; на кадрах может быть несколько человек».

* Детектор смотрит каждый кадр (``video_frame_interval`` = 0) или кадр раз в столько секунд.
* Лица соседних кадров связываются в **следы** по пересечению рамок (IoU ≥ ``LINK_IOU``, жадно по
  убыванию — каждое лицо в один след); несколько людей в кадре — несколько следов; след рвётся,
  если лица не было дольше ``MAX_GAP_S``.
* У каждого следа сохраняются лучшие ``video_frames_per_track`` кадров (резкость лица × размер ×
  уверенность детектора × «анфасность» по 5 точкам), разнесённые по времени; кадры уходят в анализ
  как обычные картинки.
* После кластеризации лица одного следа сводятся в одну персону (``merge_tracks``): след — сильнее
  сходства эмбеддингов (повёрнутую голову ArcFace мог отнести к другому человеку); дальше «один
  человек — одно лицо» (D-064) оставляет лучший кадр.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

LINK_IOU = 0.3  # рамка в следующем кадре пересекается с последней рамкой следа не меньше — тот же человек
MAX_GAP_S = 1.0  # лица не было дольше — след закончен (человек вышел из кадра)
MIN_GAP_S = 0.3  # сохраняемые кадры одного следа — не ближе друг к другу (иначе почти одинаковые)


@dataclass
class Sighting:
    frame_ms: int
    box: tuple[float, float, float, float]  # x, y, w, h
    score: float  # для выбора лучших кадров
    det_score: float


@dataclass
class Track:
    track_id: int
    sightings: list[Sighting] = field(default_factory=list)

    @property
    def last(self) -> Sighting:
        return self.sightings[-1]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def frame_score(gray: np.ndarray, det: Any) -> float:
    """Насколько кадр хорош для этого лица: резкость × размер × уверенность × анфас по 5 точкам."""
    import cv2

    x0, y0 = max(0, int(det.x)), max(0, int(det.y))
    x1, y1 = min(gray.shape[1], int(det.x + det.w)), min(gray.shape[0], int(det.y + det.h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    sharp = float(cv2.Laplacian(gray[y0:y1, x0:x1], cv2.CV_64F).var())
    sharp_s = min(1.0, sharp / 300.0)
    size_s = min(1.0, float(det.h) / 300.0)
    frontal = 0.5
    lm = getattr(det, "landmarks", None)
    if lm is not None:
        pts = np.asarray(lm, dtype=np.float64).reshape(-1, 2)
        if len(pts) >= 3 and np.all(np.isfinite(pts[:3])):
            eye_mid = (pts[0] + pts[1]) / 2.0
            iod = float(np.hypot(*(pts[1] - pts[0]))) or 1.0
            # нос посередине между глазами — голова прямо; смещение на пол-межглазья — сильный поворот
            frontal = max(0.0, 1.0 - abs(float(pts[2][0] - eye_mid[0])) / (0.5 * iod))
    return (0.35 * sharp_s + 0.25 * size_s + 0.15 * float(det.score) + 0.25 * frontal)


class Tracker:
    """Следы лиц по кадрам (жадная привязка по IoU к последней рамке следа)."""

    def __init__(self, *, link_iou: float = LINK_IOU, max_gap_ms: int = int(MAX_GAP_S * 1000)) -> None:
        self.link_iou, self.max_gap_ms = link_iou, max_gap_ms
        self.tracks: list[Track] = []
        self._next = 1

    def update(self, frame_ms: int, sightings: list[Sighting]) -> list[int]:
        """Привязать лица кадра к следам; вернуть номер следа на каждое лицо (в том же порядке)."""
        alive = [t for t in self.tracks if frame_ms - t.last.frame_ms <= self.max_gap_ms]
        pairs = sorted(((iou(t.last.box, s.box), ti, si) for ti, t in enumerate(alive)
                        for si, s in enumerate(sightings)), reverse=True)
        taken_t, out = set(), [0] * len(sightings)
        for overlap, ti, si in pairs:
            if overlap < self.link_iou:
                break
            if ti in taken_t or out[si]:
                continue
            taken_t.add(ti)
            alive[ti].sightings.append(sightings[si])
            out[si] = alive[ti].track_id
        for si, s in enumerate(sightings):
            if not out[si]:
                track = Track(self._next, [s])
                self._next += 1
                self.tracks.append(track)
                out[si] = track.track_id
        return out


def pick_frames(tracks: Sequence[Track], per_track: int, *, min_gap_ms: int = int(MIN_GAP_S * 1000)) -> dict[int, set[int]]:
    """Лучшие кадры каждого следа: ``{frame_ms: {номера следов}}`` — кадр сохраняется один раз,
    даже если он лучший сразу для нескольких людей."""
    chosen: dict[int, set[int]] = {}
    for t in tracks:
        picked: list[int] = []
        for s in sorted(t.sightings, key=lambda s: -s.score):
            if len(picked) >= per_track:
                break
            if all(abs(s.frame_ms - p) >= min_gap_ms for p in picked):
                picked.append(s.frame_ms)
        for ms in picked:
            chosen.setdefault(ms, set()).add(t.track_id)
    return chosen


def store(db: Any, video_sha: str, tracks: Sequence[Track], frames: dict[int, str]) -> int:
    """Записать рамки следов на сохранённых кадрах (``frames``: frame_ms → sha кадра)."""
    db.execute("DELETE FROM video_face_tracks WHERE video_sha256 = ?", (video_sha,))
    n = 0
    for t in tracks:
        for s in t.sightings:
            sha = frames.get(s.frame_ms)
            if sha is None:
                continue
            x, y, w, h = s.box
            db.execute("INSERT INTO video_face_tracks (video_sha256, track_id, frame_sha256, frame_ms, x, y, w, h) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (video_sha, t.track_id, sha, s.frame_ms, x, y, w, h))
            n += 1
    return n


def _match_face(faces: Sequence[Any], box: tuple[float, float, float, float]) -> Optional[int]:
    best, best_iou = None, LINK_IOU
    for f in faces:
        overlap = iou((f["x"], f["y"], f["w"], f["h"]), box)
        if overlap >= best_iou:
            best, best_iou = int(f["face_id"]), overlap
    return best


def merge_tracks(db: Any, now: float, model: Optional[str] = None) -> dict[str, int]:
    """Лица одного следа — в одну персону (большинство); вернуть, сколько лиц перенесено."""
    from . import cluster

    rows = db.query_all("SELECT video_sha256, track_id, frame_sha256, x, y, w, h FROM video_face_tracks")
    if not rows:
        return {"tracks": 0, "moved": 0}
    faces_by_sha: dict[str, list[Any]] = {}
    for sha in {r["frame_sha256"] for r in rows}:
        faces_by_sha[sha] = db.query_all(
            "SELECT f.face_id, f.x, f.y, f.w, f.h, fp.person_id FROM faces f "
            "LEFT JOIN face_person fp ON fp.face_id = f.face_id WHERE f.sha256 = ?", (sha,))
    tracks: dict[tuple[str, int], list[tuple[int, Optional[int]]]] = {}
    for r in rows:
        faces = faces_by_sha.get(r["frame_sha256"], [])
        fid = _match_face(faces, (r["x"], r["y"], r["w"], r["h"]))
        if fid is None:
            continue
        person = next((f["person_id"] for f in faces if int(f["face_id"]) == fid), None)
        tracks.setdefault((r["video_sha256"], int(r["track_id"])), []).append((fid, person))
    # ручные решения сильнее следа (D-NEW): перенесённое человеком лицо остаётся, где он решил; в
    # персону, где есть лицо «другой человек» для этого лица, след его не переносит
    cons = cluster.load_identity_constraints(db)
    moved, touched = 0, set()
    with db.transaction():
        for members in tracks.values():
            persons = [p for _, p in members if p is not None]
            if not persons:
                continue
            target = max(set(persons), key=lambda p: (persons.count(p), -p))
            target_faces: Optional[list[int]] = None
            for fid, p in members:
                if p is None or p == target:
                    continue
                if fid in cons.pins:
                    continue
                if cons:
                    if target_faces is None:
                        target_faces = [int(r["face_id"]) for r in db.query_all(
                            "SELECT face_id FROM face_person WHERE person_id = ?", (target,))]
                    if any(cons.cannot(fid, other) for other in target_faces):
                        continue
                db.execute("UPDATE face_person SET person_id = ?, is_best = 0 WHERE face_id = ?", (target, fid))
                touched.update({p, target})
                if target_faces is not None:
                    target_faces.append(fid)
                moved += 1
        if touched:
            cluster.refresh_persons(db, touched, now, model=model)
            cluster.prune_empty_persons(db, touched)
    return {"tracks": len(tracks), "moved": moved}


def interval_step(fps: float, interval_s: float) -> int:
    """Шаг по кадрам: 0 — каждый кадр."""
    if interval_s <= 0:
        return 1
    return max(1, int(math.floor(fps * interval_s + 0.5)))
