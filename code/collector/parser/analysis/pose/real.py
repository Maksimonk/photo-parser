"""Ваши фото в выборе позы — без разметки: ответы оценщиков на лицах из базы и устойчивость решения.

AFLW2000-3D меряет точность, но не показывает, как оценщик ведёт себя на ваших снимках:
на копии рабочей базы insight68_pnp не ответил на 14 % лиц, судьбу которых решает поза
(на AFLW — на 3 %), а решение прежнего фильтра менялось от отражения фото. Без разметки
здесь проверяется:

* доля лиц, на которых оценщик не отвечает (больше ``MAX_FAIL`` — в выбор не берётся);
* устойчивость решения варианта: отражение фото и поворот кадра на ±``ROTATE``°
  направление лица относительно камеры не меняют — решение «анфас / нет» по конусу
  (наклон при повороте кадра меняется законно и не сравнивается) меняться не должно.
  Смены у самой границы (±``BORDER``° от порога решения) ожидаемы и не считаются.

Лица — те, судьбу которых решает поза: годные и отклонённые фильтром позы (мелкие,
размытые, ложные — нет). Ответы — в кэше ``<cache>/pose_bench/real/`` в сырых осях (как у
замера на AFLW): лицо × вид (прямо, зеркало фото, поворот ±10°) × (как есть, по
отражению — для прогона по отражению). База открывается только для чтения.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence

import numpy as np

from .benchmark import Record, _read_cache, bench_cache_dir
from .cone import KEEP, REASON_CONE, REASON_ROLL, ConeRules, decide, resolve
from .ensemble import EnsembleSpec, combine
from .mirror import merge, mirror_input, unmirror
from .types import Convention, PoseEstimate, PoseInput

ROTATE = 10.0  # градусы поворота кадра
BORDER = 3.0  # смена решения ближе к порогу — ожидаема, не считается
MAX_FAIL = 0.10  # оценщик молчит на большей доле ваших лиц — в выбор не берётся
VIEWS = ("direct", "mirror", "rot+", "rot-")
LIMIT = 500  # лиц по умолчанию


def rotate_input(inp: PoseInput, degrees: float) -> PoseInput:
    """Кадр, повёрнутый вокруг центра лица (против часовой при degrees > 0); рамка — та же."""
    import cv2

    x, y, w, h = inp.box
    center = (x + w / 2.0, y + h / 2.0)
    m = cv2.getRotationMatrix2D(center, degrees, 1.0)
    height, width = inp.bgr.shape[:2]
    bgr = cv2.warpAffine(inp.bgr, m, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lm = None
    if inp.landmarks5 is not None:
        pts = np.asarray(inp.landmarks5, dtype=np.float64).reshape(-1, 2)
        lm = pts @ m[:, :2].T + m[:, 2]
    return PoseInput(bgr, inp.box, lm, inp.det_score)


def views_of(inp: PoseInput) -> dict[str, PoseInput]:
    return {"direct": inp, "mirror": mirror_input(inp), "rot+": rotate_input(inp, ROTATE),
            "rot-": rotate_input(inp, -ROTATE)}


@dataclass
class Face:
    face_id: int
    path: str
    box: tuple[float, float, float, float]
    landmarks5: Optional[np.ndarray]
    score: float

    @property
    def key(self) -> str:
        """Лицо и его рамка: пересчитали детекцию — ответы считаются заново."""
        return f"{self.face_id}@" + ",".join(f"{v:.1f}" for v in self.box)


def load_faces(analysis_path: str, data_dir: str, *, limit: int = LIMIT, pose_only: bool = True) -> list[Face]:
    """Лица из базы анализа (только чтение). ``pose_only`` — только те, судьбу которых решает
    поза (годные и отклонённые фильтром позы); иначе — все, через которые проходит фильтр."""
    from ...db.connection import Database
    from ..detectors import landmarks_from_list
    from ..quality import NOT_REAL_FACES

    db = Database(analysis_path, read_only=True)
    try:
        if pose_only:
            where, params = "(f.reject_reason IS NULL OR f.reject_reason IN (?, ?))", [REASON_CONE, REASON_ROLL]
        else:
            where = f"COALESCE(f.reject_reason, '') NOT IN ({','.join('?' * len(NOT_REAL_FACES))})"
            params = sorted(NOT_REAL_FACES)
        rows = db.query_all(
            f"SELECT f.face_id, f.x, f.y, f.w, f.h, f.landmarks_json, f.det_score, a.path FROM faces f "
            f"JOIN analysis_images a ON a.sha256 = f.sha256 WHERE a.status != 'rejected' AND {where} "
            f"ORDER BY f.face_id LIMIT ?", (*params, int(limit)))
    finally:
        db.close()
    out = []
    for r in rows:
        lm = None
        if r["landmarks_json"]:  # как в анализе (pipeline._detection_from_row)
            try:
                lm = landmarks_from_list(json.loads(r["landmarks_json"]))
            except (TypeError, ValueError):
                lm = None
        out.append(Face(int(r["face_id"]), os.path.join(data_dir, r["path"] or ""),
                        (float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])), lm, float(r["det_score"] or 0.0)))
    return out


def _rid(key: str, view: str, mirrored: bool) -> str:
    return f"{key}|{view}|{int(mirrored)}"


def _cache_path(name: str, version: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{name}@{version}")
    return os.path.join(bench_cache_dir(), "real", safe + ".jsonl")


@dataclass
class RealSet:
    """Ответы оценщиков на ваших лицах: ``records[оценщик][лицо|вид|отражение]`` (сырые оси)."""

    keys: list[str]
    records: dict[str, dict[str, Record]]

    @property
    def n(self) -> int:
        return len(self.keys)

    def fail_rate(self, name: str) -> float:
        recs = self.records.get(name) or {}
        failed = sum(1 for k in self.keys if (r := recs.get(_rid(k, "direct", False))) is None or r.error is not None
                     or r.yaw is None)
        return failed / max(1, self.n)

    def estimates(self, name: str, conv: Convention, *, mirror: bool) -> dict[str, list[PoseEstimate]]:
        """Вид → ответы по лицам (в осях анализа; с отражением — сведённые с ним, как в анализе)."""
        recs = self.records.get(name) or {}

        def one(key: str, view: str, mirrored: bool) -> PoseEstimate:
            r = recs.get(_rid(key, view, mirrored))
            return r.estimate(conv) if r is not None else PoseEstimate.failed(name, "not_run")

        out = {}
        for view in VIEWS:
            direct = [one(k, view, False) for k in self.keys]
            if mirror:
                direct = [merge(d, unmirror(one(k, view, True))) for d, k in zip(direct, self.keys, strict=True)]
            out[view] = direct
        return out


def collect(faces: Sequence[Face], names: Sequence[str], *, log: Callable[[str], None] = print) -> RealSet:
    """Ответы оценщиков на лицах (досчитывается только недостающее; кэш — по версии оценщика)."""
    from ..decode import DecodeError, MissingFileError, load_bgr
    from . import backends

    created = {n: backends.create(n) for n in names}
    paths = {n: _cache_path(n, b.version) for n, b in created.items()}
    records = {n: _read_cache(p) for n, p in paths.items()}
    wanted = [(v, m) for v in VIEWS for m in (False, True)]
    todo = [f for f in faces if any(_rid(f.key, v, m) not in records[n] for n in names for v, m in wanted)]
    if todo:
        log(f"[*] поза: ваши фото — {len(todo)} лиц × {len(VIEWS)} вида × {len(names)} оценщиков")
    started = time.monotonic()
    handles = {}
    try:
        for i, face in enumerate(todo, 1):
            try:
                bgr = load_bgr(face.path)
            except (DecodeError, MissingFileError, OSError):
                bgr = None
            views = views_of(PoseInput(bgr, face.box, face.landmarks5, face.score)) if bgr is not None else {}
            mirrored = {v: mirror_input(x) for v, x in views.items()}
            for name in names:
                backend = created[name]
                for view, is_mirror in wanted:
                    rid = _rid(face.key, view, is_mirror)
                    if rid in records[name]:
                        continue
                    if bgr is None:
                        rec = Record(rid, name, None, None, None, 0.0, 0.0, "unreadable")
                    else:
                        problem = backend.ensure_loaded()
                        est = PoseEstimate.failed(name, problem) if problem else \
                            backend.estimate(mirrored[view] if is_mirror else views[view])
                        rec = Record(rid, name, est.yaw, est.pitch, est.roll, est.confidence,
                                     round(est.runtime_ms, 3), est.error)
                    records[name][rid] = rec
                    if name not in handles:
                        os.makedirs(os.path.dirname(paths[name]), exist_ok=True)
                        handles[name] = open(paths[name], "a", encoding="utf-8")
                    handles[name].write(json.dumps(rec.__dict__) + "\n")
            if i % 50 == 0:
                log(f"[*] поза: ваши фото {i}/{len(todo)} · {time.monotonic() - started:.0f} с")
    finally:
        for fh in handles.values():
            fh.close()
    return RealSet([f.key for f in faces], records)


@dataclass
class Stability:
    n: int
    keep: int  # принято «анфас» (прямой вид)
    unstable: int  # решение меняется от отражения фото или поворота кадра — не у границы
    failed: int  # хоть один участник не ответил (итог держится на меньшинстве или нет ответа)

    def to_dict(self) -> dict:
        return {"faces": self.n, "keep": self.keep, "unstable": self.unstable, "failed": self.failed}


def stability(per_view: dict[str, dict[str, list[PoseEstimate]]], spec: Optional[EnsembleSpec],
              rules: ConeRules, *, policy: str = "reject",
              guard: Optional[dict[str, list[PoseEstimate]]] = None) -> Stability:
    """Устойчивость варианта: ``per_view[участник][вид]`` — ответы по лицам (уже с отражением,
    если вариант с ним); ``spec`` — ансамбль (None — одиночный оценщик); ``guard`` — страховка."""
    names = list(per_view)
    n = len(next(iter(per_view.values()))["direct"]) if names else 0
    cone_rules = replace(rules, max_roll=None)
    keep = unstable = failed = 0
    for i in range(n):
        decisions, final_direct = {}, None
        for view in VIEWS:
            ests = {m: per_view[m][view][i] for m in names}
            if spec is None:
                fin = ests[names[0]]
            else:
                fin = combine(spec, {k: e for k, e in ests.items() if e.ok})
            if guard is not None and fin.ok and guard[view][i].ok:
                fin = replace(fin, guard_cone=guard[view][i].cone)
            if view == "direct":
                final_direct = fin
                failed += int(not fin.ok or any(not e.ok for e in ests.values()))
            if not fin.ok:
                decisions[view] = False
                continue
            d = resolve(decide(fin.yaw, fin.pitch, None, cone_rules, spread=fin.spread, guard_cone=fin.guard_cone),
                        policy)
            decisions[view] = d.decision == KEEP
        keep += int(decisions["direct"])
        flipped = any(decisions[v] != decisions["direct"] for v in VIEWS[1:])
        near = final_direct is not None and final_direct.ok and abs(final_direct.cone - rules.threshold) <= BORDER
        unstable += int(flipped and not near)
    return Stability(n, keep, unstable, failed)


def face_sample_id(keys: Sequence[str]) -> str:
    """Отпечаток набора лиц (в файле выбора — на каких ваших фото проверялся выбор)."""
    return hashlib.sha1("\n".join(keys).encode("utf-8")).hexdigest()[:12]
