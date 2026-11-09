"""Разбор возраста и пола по лицу — для карточки лица («Разбор возраста и пола» ↔ «Признаки»).

Как разбор поворота (``pose/explain.py``), два слоя:

* ``stored`` — из базы, мгновенно: ответ каждой модели (пол, возраст, группа), итог ансамбля,
  ваша метка и действующее значение (ручная метка сильнее модели), какое правило дало итог,
  честная пометка «точность на открытых наборах» для возраста этого лица;
* ``live`` — модели прогоняются заново на этом лице (в процессе дашборда, под замком): ответ
  каждой модели прямо и по зеркальному отражению, какой кусок снимка она видела (рамка на фото:
  у FairFace — повёрнутая по глазам, у остальных — прямоугольник вокруг рамки лица), итог по
  выбранному правилу. Кэш на диске (ключ — лицо, рамка, версии моделей, правило).

Решения не меняет: только показывает.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from typing import Any, Callable, Optional

import numpy as np

# модели возраста и пола (MiVOLO — в правиле; остальные — для сравнения)
MODELS = ("mivolo", "fairface", "genderage", "clip_b16", "clip_b32")
TITLES = {
    "mivolo": "MiVOLO v2 (Kuprashevich, Tolstykh 2024) — кроп лица с полем вокруг рамки",
    "fairface": "FairFace ResNet34 — лицо, выровненное по глазам (как dlib)",
    "genderage": "InsightFace genderage — квадрат 1,5 рамки, без выравнивания",
    "clip_b16": "CLIP ViT-B/16 (без обучения, по подсказкам) — квадрат 2 рамки",
    "clip_b32": "CLIP ViT-B/32 (без обучения, по подсказкам) — квадрат 2 рамки",
}
ATTRS = ("gender", "age_estimate", "age_group")
CACHE_VERSION = 1
_LOCK = threading.Lock()  # модели в процессе дашборда — по одному лицу за раз


def band_key(age: float) -> str:
    """Возраст → полоса отчёта замера (как ``agegender_bench.BANDS``): «26-35», «66-120»."""
    from .agegender_bench import BANDS

    a = int(math.floor(max(0.0, float(age))))
    for lo, hi in BANDS:
        if a <= hi:
            return f"{lo}-{hi}"
    lo, hi = BANDS[-1]
    return f"{lo}-{hi}"


def accuracy_note(age: Optional[float], doc: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Точность выбранного правила на открытых наборах — для полосы возраста этого лица."""
    from . import agegender

    doc = doc if doc is not None else agegender.selection()
    test = (doc or {}).get("test") or {}
    if not test:
        return None
    pick = lambda ds: (test.get(ds) or {}).get("выбрано") or {}  # noqa: E731
    utk, ff, celeba, cacd = pick("utkface"), pick("fairface"), pick("celeba"), pick("cacd")
    out: dict[str, Any] = {
        "overall": {"utk_age_mae": (utk.get("age") or {}).get("mae"),
                    "utk_gender": (utk.get("gender") or {}).get("balanced_accuracy"),
                    "fairface_age_inside": (ff.get("age") or {}).get("inside"),
                    "fairface_gender": (ff.get("gender") or {}).get("balanced_accuracy"),
                    "celeba_gender": (celeba.get("gender") or {}).get("balanced_accuracy"),
                    "cacd_age_mae": (cacd.get("age") or {}).get("mae")},
        "faces": {k: (test.get(k) or {}).get("faces") for k in ("utkface", "fairface", "celeba", "cacd")},
    }
    if age is None or not math.isfinite(float(age)):
        out["text"] = "возраста нет — полосу точности не выбрать"
        return out
    band = band_key(age)
    ab = ((utk.get("age") or {}).get("bands") or {}).get(band) or {}
    gb = ((utk.get("gender") or {}).get("bands") or {}).get(band) or {}
    out.update(band=band, band_n=ab.get("n"), age_mae=ab.get("mae"), age_bias=ab.get("bias"),
               gender_accuracy=gb.get("accuracy"), gender_n=gb.get("n"))
    parts = []
    label = band.replace("66-120", "66+").replace("-", "–")
    if ab.get("mae") is not None:
        bias = ab.get("bias") or 0.0
        drift = (f", в среднем {'старит' if bias > 0 else 'молодит'} на {abs(bias):.1f}"
                 if abs(bias) >= 1.0 else "")
        parts.append(f"возраст {label} лет: ошибка ±{ab['mae']:.1f} года{drift} (UTKFace, {ab.get('n')} лиц)")
    if gb.get("accuracy") is not None:
        parts.append(f"пол в этом возрасте верен в {gb['accuracy'] * 100:.1f} % (UTKFace, {gb.get('n')} лиц)")
    if band == "13-17" and (cacd.get("age") or {}).get("bands", {}).get("13-17"):
        c = cacd["age"]["bands"]["13-17"]
        parts.append(f"подростки — слабое место: на CACD ошибка ±{c['mae']:.1f}, старит на {c['bias']:.1f}")
    out["text"] = "; ".join(parts) or "для этой полосы возраста замера нет"
    return out


def _rule_info(doc: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not doc:
        return {"present": False, "text": "правила нет (configs/age_gender_selected.yaml): возраст и пол — "
                                          "прежнее сведение моделей (взвешенная медиана, голосование)"}
    a, g = doc["age"], doc["gender"]
    flip = list(doc.get("flip") or [])
    margin = (doc.get("mivolo") or {}).get("margin")
    level = bool((doc.get("mivolo") or {}).get("level"))
    single = a["members"] == g["members"] and len(a["members"]) == 1
    text = (f"итог — ответ {a['members'][0]}" if single else
            f"возраст — {' + '.join(a['members'])} ({a['mode']}), пол — {' + '.join(g['members'])}")
    text += "; выбрано на открытых наборах (UTKFace, проверка — UTKFace-тест, FairFace, CACD, CelebA)"
    if "mivolo" in a["members"] + g["members"] and margin is not None:
        text += f"; MiVOLO видит рамку лица с полем {margin:g}" + (", выпрямленную по линии глаз" if level else "")
    text += "; отражение: " + (", ".join(flip) if flip else "не нужно (MiVOLO учили на отражённых лицах)")
    return {"present": True, "age_members": list(a["members"]), "gender_members": list(g["members"]),
            "age_mode": a["mode"], "flip": flip, "margin": margin, "level": level, "text": text,
            "created": doc.get("created")}


def _answer(preds: list[Any]) -> dict[str, Any]:
    """Ответ модели: доля «мужчина», возраст, группа (по возрасту), уверенность в возрасте."""
    from . import agegender

    out: dict[str, Any] = {"male": None, "age": None, "age_conf": None, "group": None, "null": None}
    for p in preds:
        if p.attribute == "gender" and p.scores:
            out["male"] = round(float(p.scores.get("male", 0.0)) / (sum(p.scores.values()) or 1.0), 4)
        elif p.attribute == "age_estimate" and p.value_num is not None and math.isfinite(p.value_num):
            out["age"], out["age_conf"] = round(float(p.value_num), 2), round(float(p.confidence or 0.0), 3)
        elif p.null_reason and not out["null"]:
            out["null"] = p.null_reason
    if out["age"] is not None:
        out["group"] = agegender.group_of(out["age"])
    return out


def stored(db: Any, face_id: int) -> Optional[dict[str, Any]]:
    """Из базы: ответы моделей, итог ансамбля, ручные метки, действующее значение, правило, точность."""
    from . import agegender
    from .multimodel import load_votes

    face = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.landmarks_json, f.det_score, "
                        "a.width, a.height FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
                        "WHERE f.face_id = ?", (int(face_id),))
    if face is None:
        return None
    votes = load_votes(db, int(face_id))
    names = sorted({v.model for a in ATTRS for v in votes.get(a, [])},
                   key=lambda n: (MODELS.index(n) if n in MODELS else 99, n))
    models = []
    for name in names:
        preds = [v.prediction for a in ATTRS for v in votes.get(a, []) if v.model == name]
        version = next((v.version for a in ATTRS for v in votes.get(a, []) if v.model == name), "")
        models.append({"name": name, "title": TITLES.get(name, ""), "version": version, **_answer(preds)})
    ens = {r["attribute"]: dict(r) for r in db.query_all(
        "SELECT attribute, value, value_num, confidence, agreement_score, n_models, contributing_models_json, "
        "rule_version FROM face_attribute_ensemble WHERE face_id = ? AND attribute IN (?, ?, ?)",
        (int(face_id), *ATTRS))}
    manual = {r["attribute"]: dict(r) for r in db.query_all(
        "SELECT attribute, value, reviewer, created_at FROM manual_labels WHERE face_id = ? AND superseded_by IS NULL "
        "AND attribute IN (?, ?, ?)", (int(face_id), *ATTRS))}
    doc = agegender.selection()
    decided = agegender.decide(votes) or {}
    model_gender = (ens.get("gender") or {}).get("value")
    model_age = (ens.get("age_estimate") or {}).get("value_num")
    model_group = (ens.get("age_group") or {}).get("value")
    eff = effective(manual, model_gender, model_age, model_group)
    try:
        landmarks = json.loads(face["landmarks_json"]) if face["landmarks_json"] else None
    except ValueError:
        landmarks = None
    rule = _rule_info(doc)
    members = set(rule.get("age_members", [])) | set(rule.get("gender_members", []))
    rule["applied"] = bool(decided)
    rule["source_text"] = (
        "итог дал выбранное правило" if decided else
        f"у лица нет ответа {', '.join(sorted(members))} — итог по прежнему сведению моделей (до нового анализа)"
        if doc else "итог по прежнему сведению моделей")
    return {
        "face_id": int(face["face_id"]), "sha256": face["sha256"],
        "box": [float(face["x"]), float(face["y"]), float(face["w"]), float(face["h"])],
        "landmarks5": landmarks, "det_score": face["det_score"], "image": [face["width"], face["height"]],
        "models": models,
        "ensemble": {"gender": model_gender, "gender_conf": (ens.get("gender") or {}).get("confidence"),
                     "age": model_age, "age_group": model_group,
                     "agreement": {a: (ens.get(a) or {}).get("agreement_score") for a in ATTRS},
                     "rule_version": (ens.get("gender") or ens.get("age_estimate") or {}).get("rule_version")},
        "manual": {a: {"value": m["value"], "reviewer": m["reviewer"], "at": m["created_at"]} for a, m in manual.items()},
        "effective": eff,
        "rule": rule,
        "accuracy": accuracy_note(eff.get("age"), doc),
    }


def effective(manual: dict[str, Any], gender: Optional[str], age: Optional[float],
              group: Optional[str]) -> dict[str, Any]:
    """Действующие пол, возраст, группа: ручная метка сильнее модели.

    Ручной возраст без ручной группы задаёт и группу (иначе «вы: 40 лет», а группа — моделей «18–25»).
    «Не определить» вручную — значение пустое, модель не подставляется.
    """
    from . import agegender
    from .taxonomy import UNABLE

    def man(a: str) -> Optional[str]:
        m = manual.get(a)
        return (m.get("value") if isinstance(m, dict) else m) if m else None

    out: dict[str, Any] = {"gender": gender, "gender_source": "model" if gender else None,
                           "age": round(float(age), 1) if age is not None else None,
                           "age_source": "model" if age is not None else None,
                           "age_group": group, "age_group_source": "model" if group else None}
    if group is None and age is not None:  # группы в ансамбле нет (модели её не дали) — по возрасту
        out["age_group"], out["age_group_source"] = agegender.group_of(float(age)), "model"
    if man("gender"):
        out["gender"] = None if man("gender") == UNABLE else man("gender")
        out["gender_source"] = "manual"
    if man("age_estimate"):
        try:
            out["age"] = None if man("age_estimate") == UNABLE else round(float(man("age_estimate")), 1)
        except ValueError:
            out["age"] = None
        out["age_source"] = "manual"
        if out["age"] is not None:
            out["age_group"], out["age_group_source"] = agegender.group_of(out["age"]), "manual_age"
    if man("age_group"):
        out["age_group"] = None if man("age_group") == UNABLE else man("age_group")
        out["age_group_source"] = "manual"
    return out


# --- что видела каждая модель ------------------------------------------------------------------


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[round(x0, 1), round(y0, 1)], [round(x1, 1), round(y0, 1)], [round(x1, 1), round(y1, 1)],
            [round(x0, 1), round(y1, 1)]]


def region(name: str, model: Any, ctx: Any) -> Optional[list[list[float]]]:
    """Кусок снимка, который видит модель (4 угла в осях снимка ``ctx``) — повторяет её кроп."""
    import cv2

    inner = getattr(model, "model", model)  # agegender.Mirrored
    if name == "mivolo":
        lvl = getattr(inner, "level_angle", None)
        angle = lvl(ctx) if callable(lvl) else None
        if angle:
            from .agegender import level_context

            lctx, m = level_context(ctx, angle)
            crop, (x0, y0) = lctx.crop(margin=inner.margin)
            pts = np.array(_rect(x0, y0, x0 + crop.shape[1], y0 + crop.shape[0]), np.float64)
            inv = cv2.invertAffineTransform(m)
            return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts @ inv[:, :2].T + inv[:, 2]]
        crop, (x0, y0) = ctx.crop(margin=inner.margin)
        return _rect(x0, y0, x0 + crop.shape[1], y0 + crop.shape[0])
    if name == "genderage":
        x0, y0, x1, y1 = ctx.box
        side = max(x1 - x0, y1 - y0) * 1.5
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return _rect(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    if name == "fairface":
        lm = ctx.detection.landmarks
        if lm is not None:
            src = np.asarray(lm, dtype=np.float32).reshape(-1, 2)[:2]
            dst = (inner._DLIB_EYES + inner.PADDING) / (1 + 2 * inner.PADDING) * 224
            if np.all(np.isfinite(src)) and float(np.linalg.norm(src[1] - src[0])) > 2:
                m, _ = cv2.estimateAffinePartial2D(src, dst)
                if m is not None:
                    inv = cv2.invertAffineTransform(m)
                    corners = np.array([[0, 0], [224, 0], [224, 224], [0, 224]], np.float64)
                    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in corners @ inv[:, :2].T + inv[:, 2]]
        crop, (x0, y0) = ctx.crop(margin=0.1, square=True)
        return _rect(x0, y0, x0 + crop.shape[1], y0 + crop.shape[0])
    if name in ("clip_b16", "clip_b32"):
        crop, (x0, y0) = ctx.crop(margin=0.5, square=True)
        return _rect(x0, y0, x0 + crop.shape[1], y0 + crop.shape[0])
    return None


def _merge(direct: dict[str, Any], mirrored: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Как ``agegender.Mirrored``: пол — среднее логитов, возраст — среднее."""
    from . import agegender

    if not mirrored:
        return dict(direct)
    out = dict(direct)
    if direct.get("male") is not None and mirrored.get("male") is not None:
        lg = (agegender._logit(direct["male"]) + agegender._logit(mirrored["male"])) / 2
        out["male"] = round(1 / (1 + math.exp(-lg)), 4)
    if direct.get("age") is not None and mirrored.get("age") is not None:
        out["age"] = round((direct["age"] + mirrored["age"]) / 2, 2)
        out["group"] = agegender.group_of(out["age"])
    return out


def _votes(per: dict[str, dict[str, Any]]) -> dict[str, list[Any]]:
    from .ensemble import ModelVote
    from .zoo.base import Prediction

    votes: dict[str, list[Any]] = {}
    for name, info in per.items():
        m = info.get("merged") or {}
        if m.get("male") is not None:
            votes.setdefault("gender", []).append(ModelVote(name, "", Prediction.categorical(
                "gender", {"male": m["male"], "female": 1 - m["male"]})))
        if m.get("age") is not None:
            votes.setdefault("age_estimate", []).append(ModelVote(name, "", Prediction.numeric(
                "age_estimate", m["age"], m.get("age_conf") or 0.0)))
    return votes


def _load_models() -> tuple[dict[str, Any], dict[str, str]]:
    from .zoo import registry

    loaded = registry.load(MODELS, log=lambda _m: None, reuse=True, flip=False)
    return dict(loaded.instances), dict(loaded.skipped)


def live(bgr: Any, face: dict[str, Any], *, models: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Прогнать модели возраста и пола на лице заново: прямо и в отражении, что видела каждая."""
    from . import agegender
    from .agegender_bench import mirrored
    from .detectors import Detection
    from .zoo.base import FaceContext

    x, y, w, h = face["box"]
    lm = np.asarray(face["landmarks5"], np.float32).reshape(-1, 2) if face.get("landmarks5") else None
    det = Detection(x, y, w, h, float(face.get("det_score") or 1.0), lm)
    width = bgr.shape[1]
    flip = agegender.flip_models()
    with _LOCK:
        skipped: dict[str, str] = {}
        if models is None:
            models, skipped = _load_models()
        ctx = FaceContext(bgr, det, face_count=1)
        fbgr, fdet = mirrored(bgr, det)
        fctx = FaceContext(fbgr, fdet, face_count=1)
        per: dict[str, Any] = {}
        for name in [n for n in MODELS if n in models] + [n for n in models if n not in MODELS]:
            model = models[name]
            try:
                direct = _answer(model.predict(ctx))
                mirror = _answer(model.predict(fctx))
            except Exception as exc:  # noqa: BLE001 — одна модель не роняет разбор
                per[name] = {"error": f"{type(exc).__name__}: {exc}", "title": TITLES.get(name, "")}
                continue
            seen = region(name, model, ctx)
            fseen = region(name, model, fctx)
            per[name] = {
                "title": TITLES.get(name, ""), "version": getattr(model, "version", ""),
                "direct": direct, "mirrored": mirror,
                "merged": _merge(direct, mirror) if name in flip else dict(direct),
                "merge_rule": ("в правиле — среднее прямого и зеркального" if name in flip
                               else "в правиле — только прямой ответ"),
                "seen": seen,
                "seen_mirrored": [[round(width - p[0], 1), p[1]] for p in fseen] if fseen else None,
            }
    final = agegender.decide(_votes(per)) or {}
    if "age" in final:
        final["age"] = round(final["age"], 2)
        final["group"] = agegender.group_of(final["age"])
    if "gender_conf" in final:
        final["gender_conf"] = round(final["gender_conf"], 4)
    ages = [p["merged"]["age"] for p in per.values() if (p.get("merged") or {}).get("age") is not None]
    males = [p["merged"]["male"] for p in per.values() if (p.get("merged") or {}).get("male") is not None]
    return {"models": per, "skipped": skipped, "final": final,
            "spread": {"age": round(max(ages) - min(ages), 1) if len(ages) > 1 else None,
                       "gender_split": bool(males) and min(males) < 0.5 < max(males)}}


def explain(db: Any, face_id: int, *, data_dir: str, cache_dir: str, live_run: bool = False,
            load_bgr: Optional[Callable[[str], Any]] = None,
            models: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Разбор лица: ``stored`` всегда; ``live`` — по запросу (с кэшем на диске)."""
    from . import agegender

    out = stored(db, face_id)
    if out is None or not live_run:
        return out
    versions = sorted(f"{m['name']}={m['version']}" for m in out["models"])
    key = hashlib.sha1(json.dumps([CACHE_VERSION, face_id, out["box"], out["landmarks5"], versions,
                                   agegender.tag(), models is None], default=str).encode()).hexdigest()[:16]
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
    out["live"] = live(bgr, out, models=models)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out["live"], fh, ensure_ascii=False)
    os.replace(tmp, path)
    return out


def _load_bgr(path: str) -> Any:
    from .decode import decode, read_bytes, to_bgr

    return to_bgr(decode(read_bytes(path)).rgb)
