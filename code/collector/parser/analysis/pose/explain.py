"""Разбор позы по лицу: как фильтр «анфас» пришёл к решению — для вкладки «Фото» («показывать анализ поворота»).

Два слоя:

* ``stored`` — из базы, мгновенно: ответ каждого оценщика (поворот, наклон, крен, конус),
  итог ансамбля и решение, почему лицо не в годных, выравнивание (``face_level``);
* ``live`` — модели прогоняются заново на этом лице (в процессе дашборда, под замком): что
  видел каждый оценщик — кадр, по которому считала сеть, точки (5 точек детектора, 68 точек
  InsightFace — контур лица от уха до уха, глаза, нос, рот; 478 точек MediaPipe), прямой ответ,
  ответ по отражению и как они сведены, порядок участников по конусу и кто дал итог.
  Результат кэшируется на диске (ключ — лицо, рамка, версия фильтра).

Решения не меняет: только показывает.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from typing import Any, Callable, Optional

from .cone import facing_vector

_LOCK = threading.Lock()  # модели в процессе дашборда — по одному лицу за раз
_FILTERS: dict[str, Any] = {}  # фильтр (с загруженными моделями) — один на версию
CACHE_VERSION = 3  # 3: insight68_pnp и pnp5 — ещё попытки, если PnP не сошёлся; 2: соседние лица закрыты (D-063), MediaPipe берёт лицо на месте рамки

MODE_TEXT = {
    "median_cone": "итог — ответ участника со средним по величине конусом: для трёх участников это "
                   "голосование большинства «анфас / не анфас»",
    "median": "итог — медиана участников по каждой оси",
    "weighted": "итог — среднее участников с весами по их точности на AFLW2000-3D",
    "agreement": "итог — медиана; участники спорят сильнее порога — «не уверен»",
}
ROLE_TEXT = {"member": "участник ансамбля", "guard": "страховка", "extra": "для сравнения (в решении не участвует)",
             "fallback": "запасной (участники не ответили)"}


def _est(e: Any) -> Optional[dict[str, Any]]:
    if e is None:
        return None
    d = e.to_dict() if hasattr(e, "to_dict") else dict(e)
    out = {k: (round(float(d[k]), 2) if isinstance(d.get(k), (int, float)) and d.get(k) is not None else d.get(k))
           for k in ("yaw", "pitch", "roll", "cone", "spread", "confidence")}
    out["error"] = d.get("error")
    out["ms"] = round(float(d.get("runtime_ms") or 0.0), 1)
    return out


def _filter_info(flt: Any) -> dict[str, Any]:
    mode = flt.ensemble.mode if flt.ensemble else None
    return {"name": flt.name, "members": list(flt.primary), "mode": mode,
            "mode_text": MODE_TEXT.get(mode or "", "итог — ответ одного оценщика" if not mode else mode)
            + ("; годно, только если каждый оценщик видит анфас (единогласие)" if flt.rules.unanimous and mode else ""),
            "unanimous": bool(flt.rules.unanimous), "member_limit": round(flt.rules.member_limit, 2),
            "mirror": bool(flt.mirror), "threshold": round(flt.rules.threshold, 2),
            "max_cone": flt.rules.max_cone, "max_roll": flt.rules.max_roll, "guard": flt.guard,
            "source": flt.source}


def _describe(name: str) -> tuple[str, str]:
    from . import backends

    try:
        b = backends.create(name)
        return b.description, b.family
    except Exception:  # noqa: BLE001 — неизвестный оценщик (старая запись): без описания
        return "", ""


def _filter(cfg: Any, extra: bool) -> Any:
    from .runtime import PoseFilter

    flt = PoseFilter.from_config(cfg, override="all" if extra else None, log=lambda _m: None)
    key = flt.decision_key() + ("|all" if extra else "")
    if key not in _FILTERS:
        _FILTERS.clear()  # сменился выбор — прежние модели не держим
        _FILTERS[key] = flt
    return _FILTERS[key]


def stored(db: Any, face_id: int, cfg: Any) -> Optional[dict[str, Any]]:
    """Из базы: рамка, точки, ответы оценщиков, итог, выравнивание."""
    face = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.landmarks_json, f.det_score, "
                        "f.reject_reason, a.width, a.height FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
                        "WHERE f.face_id = ?", (int(face_id),))
    if face is None:
        return None
    from ..search import face_status
    from .runtime import PoseFilter

    flt = PoseFilter.from_config(cfg, log=lambda _m: None)
    info = _filter_info(flt)
    decision = db.query_one("SELECT * FROM face_pose_decision WHERE face_id = ?", (int(face_id),))
    rows = {r["backend"]: dict(r) for r in db.query_all("SELECT * FROM face_pose WHERE face_id = ?", (int(face_id),))}
    level = db.query_one("SELECT * FROM face_level WHERE face_id = ?", (int(face_id),))
    estimators = []
    for name in sorted(rows, key=lambda n: (n not in info["members"], n != info["guard"], n)):
        r = rows[name]
        role = "member" if name in info["members"] else "guard" if name == info["guard"] else "extra"
        text, family = _describe(name)
        estimators.append({"name": name, "title": text, "family": family, "role": role, "role_text": ROLE_TEXT[role],
                           "stored": _est(r)})
    status = face_status(db, int(face_id), cfg) or {}
    try:
        landmarks = json.loads(face["landmarks_json"]) if face["landmarks_json"] else None
    except ValueError:
        landmarks = None
    return {
        "face_id": int(face["face_id"]), "sha256": face["sha256"],
        "box": [float(face["x"]), float(face["y"]), float(face["w"]), float(face["h"])],
        "landmarks5": landmarks, "image": [face["width"], face["height"]],
        "filter": info,
        "decision": {**(_est(decision) or {}), "used": decision["used"] if decision else None,
                     "decision": decision["decision"] if decision else None,
                     "reason": decision["reason"] if decision else None,
                     "status": status.get("status"), "why": status.get("why"),
                     "manual_pose": status.get("manual_pose"), "reject_reason": face["reject_reason"]},
        "estimators": estimators,
        "level": ({"measured": level["measured"], "rotated": level["rotated"], "note": level["note"],
                   "votes": json.loads(level["votes_json"] or "{}")} if level else None),
    }


def _mirror_points(info: dict[str, Any], width: int) -> dict[str, Any]:
    """Кадр и точки, записанные по отражённому лицу, — в оси исходного кадра."""
    out = dict(info)
    if out.get("crop"):
        x0, y0, x1, y1 = out["crop"]
        out["crop"] = [width - x1, y0, width - x0, y1]
    if out.get("points"):
        out["points"] = [[round(width - p[0], 1), p[1]] for p in out["points"]]
    return out


def live(bgr: Any, face: dict[str, Any], cfg: Any, *, extra: bool = False) -> dict[str, Any]:
    """Прогнать оценщики фильтра на лице заново и записать, что видел каждый."""
    import numpy as np

    from .cone import angle_between
    from .types import PoseInput

    x, y, w, h = face["box"]
    lm = np.asarray(face["landmarks5"], np.float32).reshape(-1, 2) if face.get("landmarks5") else None
    with _LOCK:
        flt = _filter(cfg, extra)
        inp = PoseInput(bgr, (x, y, w, h), lm, float(face.get("det_score") or 1.0))
        trace: dict[str, Any] = {}
        outcome = flt.evaluate(inp, trace=trace)
    width = bgr.shape[1]
    notes = inp.cache.get("explain", {})
    mnotes = trace["_mirror_input"].cache.get("explain", {}) if "_mirror_input" in trace else {}
    members = list(flt.primary)
    per: dict[str, Any] = {}
    for name, t in trace.items():
        if name.startswith("_"):
            continue
        direct, mirrored, merged = t.get("direct"), t.get("mirrored"), t.get("merged") or t.get("direct")
        rule = None
        if mirrored is not None and direct is not None and direct.ok and mirrored.ok:
            gap = angle_between((direct.yaw, direct.pitch), (mirrored.yaw, mirrored.pitch))
            from .mirror import MAX_GAP

            rule = (f"прямой и зеркальный ответы близки ({gap:.1f}° ≤ {MAX_GAP:g}°) — среднее" if gap <= MAX_GAP
                    else f"прямой и зеркальный расходятся на {gap:.1f}° (> {MAX_GAP:g}°) — взят осторожный (бо́льший конус)")
        seen = dict(notes.get(name, {}))
        role = ("member" if name in members else "guard" if name == flt.guard
                else "fallback" if outcome.fallback and outcome.used.startswith(name) else "extra")
        per[name] = {"direct": _est(direct), "mirrored": _est(mirrored), "merged": _est(merged), "merge_rule": rule,
                     "seen": seen, "seen_mirrored": _mirror_points(mnotes.get(name, {}), width) if name in mnotes else None,
                     "role": role, "role_text": ROLE_TEXT[role]}
    order = sorted([(n, per[n]["merged"]["cone"]) for n in members if n in per and per[n]["merged"]
                    and per[n]["merged"].get("cone") is not None], key=lambda t: t[1])
    chosen = order[len(order) // 2][0] if order and flt.ensemble and flt.ensemble.mode == "median_cone" else None
    fin = outcome.final
    return {"estimators": per, "order": [[n, round(c, 2)] for n, c in order], "chosen": chosen,
            "final": _est(fin), "used": outcome.used, "decision": outcome.decision.decision,
            "reason": outcome.decision.reason, "filter": _filter_info(flt),
            "facing": [round(float(v), 4) for v in facing_vector(fin.yaw, fin.pitch)] if fin.ok else None}


def explain(db: Any, face_id: int, cfg: Any, *, data_dir: str, cache_dir: str, live_run: bool = False,
            extra: bool = False, load_bgr: Optional[Callable[[str], Any]] = None) -> Optional[dict[str, Any]]:
    """Разбор лица: ``stored`` всегда; ``live`` — по запросу (с кэшем на диске)."""
    out = stored(db, face_id, cfg)
    if out is None or not live_run:
        return out
    from .runtime import PoseFilter

    version = PoseFilter.from_config(cfg, override="all" if extra else None, log=lambda _m: None).decision_key()
    me = _with_neighbours(db, out["sha256"], face_id, cfg)
    hidden = sorted(o["face_id"] for o in me["hits"]) if me else []
    key = hashlib.sha1(json.dumps([CACHE_VERSION, face_id, out["box"], out["landmarks5"], version, extra, hidden],
                                  default=str).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"{face_id}-{key}.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            out["live"] = json.load(fh)
        return out
    row = db.query_one("SELECT path FROM analysis_images WHERE sha256 = ?", (out["sha256"],))
    if row is None or not row["path"]:
        out["live_error"] = "исходный файл не найден"
        return out
    try:
        bgr = (load_bgr or _load_bgr)(os.path.join(data_dir, row["path"]))
    except Exception as exc:  # noqa: BLE001 — файла нет / битый: без живого разбора
        out["live_error"] = f"исходник не читается ({type(exc).__name__})"
        return out
    if me and me["hits"]:  # как в анализе: соседние лица закрыты, модели смотрят только на это лицо
        from ..isolate import isolate

        bgr, _ = isolate(bgr, me, me["others"])
        out["hidden_neighbours"] = hidden
    out["live"] = live(bgr, out, cfg, extra=extra)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out["live"], fh, ensure_ascii=False)
    os.replace(tmp, path)
    return out


def _with_neighbours(db: Any, sha256: str, face_id: int, cfg: Any) -> Optional[dict[str, Any]]:
    """Лицо с соседями для ``isolate`` (``hits`` — кого закрыть); выключено или лица нет — None."""
    if not getattr(cfg, "face_isolate_models", True):
        return None
    from .. import isolate
    from ..quality import NOT_REAL_FACES

    me = isolate.image_faces(db.query_all, sha256, NOT_REAL_FACES).get(int(face_id))
    if me is not None:
        me["hits"] = isolate.neighbours(me, me["others"])
    return me


def _load_bgr(path: str) -> Any:
    from ..decode import decode, read_bytes, to_bgr

    return to_bgr(decode(read_bytes(path)).rgb)
