"""Возраст и пол в анализе — по правилу, выбранному на открытых наборах (``agegender_bench``).

Правило — ``configs/age_gender_selected.yaml`` (пишет ``python -m scraper agegender select``):

* какие модели голосуют за возраст и пол и смотрят ли они ещё и зеркальное отражение лица
  (``flip``: ответ — среднее прямого и зеркального, как в замере);
* поправка возраста каждой модели (``a·x + b``: genderage, например, «старит») и сведение
  поправленных ответов; пол — взвешенная сумма логитов «мужчина» моделей;
* возрастная группа — по итоговому возрасту (иначе группа и возраст могли разойтись).

Лицо по возрасту и полу не отбраковывается никогда (решение владельца): правило даёт лучшую
оценку, вопросы в очередь разметки — как раньше, по спору моделей. Нет файла или нет ответа
нужных моделей — сведение по-прежнему (``ensemble.combine``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any, Optional

import numpy as np

ATTRS = ("gender", "age_estimate", "age_group")
_CACHE: dict[str, Any] = {}


def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_AGE_GENDER") or os.path.join(project_root(), "configs",
                                                                      "age_gender_selected.yaml")


def selection() -> Optional[dict[str, Any]]:
    """Выбранное правило (кэш по времени файла); нет файла или он битый — None."""
    path = selection_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _CACHE.update(key=None, value=None, tag="")
        return None
    if _CACHE.get("key") != (path, mtime):
        doc = None
        try:
            import yaml

            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh) or None
            if doc and not (doc.get("age") and doc.get("gender")):
                doc = None
        except Exception:  # noqa: BLE001 — битый файл: сведение по-прежнему, анализ не падает
            doc = None
        tag = ("ag" + hashlib.sha1(json.dumps({k: doc.get(k) for k in ("age", "gender", "flip", "mivolo")},
                                              sort_keys=True).encode()).hexdigest()[:8]) if doc else ""
        _CACHE.update(key=(path, mtime), value=doc, tag=tag)
    return _CACHE["value"]


def tag() -> str:
    """Метка правила для версии ансамбля: сменилось — строки пересчитаются сами."""
    selection()
    return _CACHE.get("tag", "")


def flip_models() -> set[str]:
    doc = selection()
    return set(doc.get("flip") or []) if doc else set()


def mivolo_margin(default: float) -> float:
    doc = selection()
    return float((doc.get("mivolo") or {}).get("margin", default)) if doc else default


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class Mirrored:
    """Модель, которая смотрит лицо и его зеркальное отражение: пол и возраст — среднее двух ответов.

    Остальные признаки модели — только по прямому лицу (их правило не выбиралось). В версии —
    «+flip»: ответы, посчитанные без отражения, пересчитаются сами.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self.name = model.name
        self.version = f"{model.version}+flip"
        self.attributes = model.attributes

    def __getattr__(self, item: str) -> Any:
        return getattr(self.model, item)

    def predict(self, ctx: Any) -> list[Any]:
        from .agegender_bench import mirrored
        from .zoo.base import FaceContext, Prediction

        direct = self.model.predict(ctx)
        fbgr, fdet = mirrored(ctx.bgr, ctx.detection)
        other = {p.attribute: p for p in self.model.predict(FaceContext(fbgr, fdet, face_count=ctx.face_count))}
        out = []
        for p in direct:
            q = other.get(p.attribute)
            if q is None or p.attribute not in ATTRS:
                out.append(p)
            elif p.attribute == "gender" and p.scores and q.scores:
                male = [_logit(s.get("male", 0.0) / (sum(s.values()) or 1.0)) for s in (p.scores, q.scores)]
                m = 1 / (1 + math.exp(-sum(male) / 2))
                out.append(Prediction.categorical("gender", {"male": m, "female": 1 - m}))
            elif p.attribute == "age_estimate" and p.value_num is not None and q.value_num is not None:
                out.append(Prediction.numeric("age_estimate", (p.value_num + q.value_num) / 2,
                                              (p.confidence + q.confidence) / 2))
            elif p.attribute == "age_group" and p.scores and q.scores:
                keys = set(p.scores) | set(q.scores)
                out.append(Prediction.categorical("age_group", {k: (p.scores.get(k, 0.0) + q.scores.get(k, 0.0)) / 2
                                                                for k in keys}))
            else:
                out.append(p)
        return out


def _member(votes: dict[str, list[Any]], attribute: str, model: str) -> Optional[Any]:
    return next((v.prediction for v in votes.get(attribute, []) if v.model == model), None)


def decide(votes: dict[str, list[Any]]) -> Optional[dict[str, Any]]:
    """Итог по выбранному правилу: {gender, gender_conf, age} — или None (нет правила / ответов)."""
    doc = selection()
    if not doc:
        return None
    out: dict[str, Any] = {}
    g = doc["gender"]
    total, used = float(g.get("bias", 0.0)), 0
    for m in g["members"]:
        p = _member(votes, "gender", m)
        if p is None or not p.scores:
            continue
        total += float(g["weights"].get(m, 1.0)) * _logit(p.scores.get("male", 0.0) / (sum(p.scores.values()) or 1.0))
        used += 1
    if used:
        out["gender"] = "male" if total > 0 else "female"
        out["gender_conf"] = 1 / (1 + math.exp(-abs(total)))
    a = doc["age"]
    xs, ws = [], []
    for m in a["members"]:
        p = _member(votes, "age_estimate", m)
        if p is None or p.value_num is None or not math.isfinite(p.value_num):
            continue
        k, b = (a.get("calibration") or {}).get(m, (1.0, 0.0))
        xs.append(float(k) * float(p.value_num) + float(b))
        ws.append(float(a["weights"].get(m, 1.0)))
    if xs:
        if a["mode"] == "median":
            from .ensemble import weighted_median

            age = weighted_median(xs, ws)
        elif a["mode"] == "stack" and len(xs) == len(a["members"]):
            age = float(a.get("intercept", 0.0)) + sum(w * x for w, x in zip(ws, xs, strict=True))
        else:
            age = sum(w * x for w, x in zip(ws, xs, strict=True)) / (sum(ws) or 1.0)
        out["age"] = float(np.clip(age, 0.0, 110.0))
    return out or None


def apply(results: dict[str, Any], votes: dict[str, list[Any]]) -> None:
    """Подставить итог правила в результаты ансамбля (пол, возраст, группа); флаги — как были."""
    got = decide(votes)
    if not got:
        return
    from .zoo.attributes import age_group_scores

    if "gender" in got and "gender" in results:
        r = results["gender"]
        r.value, r.confidence = got["gender"], round(got["gender_conf"], 4)
    if "age" in got:
        if "age_estimate" in results:
            results["age_estimate"].value_num = round(got["age"], 2)
        if "age_group" in results:
            scores = age_group_scores(got["age"])
            total = sum(scores.values()) or 1.0
            best = group_of(got["age"])
            r = results["age_group"]
            r.value, r.confidence = best, round(scores.get(best, 0.0) / total, 4)


def group_of(age: float) -> str:
    """Возраст → группа таксономии (0–12, 13–17, 18–25, 26–35, 36–50, 51–65, 65+)."""
    for label, hi in (("0-12", 13), ("13-17", 18), ("18-25", 26), ("26-35", 36), ("36-50", 51), ("51-65", 66)):
        if age < hi:
            return label
    return "65+"


LEVEL_PAD = 0.6  # кусок вокруг лица при выпрямлении: поле MiVOLO (0.2) и запас на углы


def level_context(ctx: Any, angle: float, pad: float = LEVEL_PAD) -> tuple[Any, Any]:
    """Лицо, выпрямленное на ``angle`` градусов (как ``cv2.getRotationMatrix2D``: > 0 — против часовой).

    Опыт D-059: MiVOLO по выпрямленному лицу на открытых наборах (поворот 0–30°) — в анализ не
    внедрено (выигрыш только у лиц с наклоном ≥ 20°, их на копии базы < 2 %; при малом наклоне —
    чуть хуже). Оставлено для повторения опыта.

    Поворачивается только кусок вокруг лица (не весь снимок); за краем фото — чёрное, как поля
    MiVOLO. Вернуть (новый ``FaceContext`` — кусок и рамка в нём, матрицу 2×3 «снимок → кусок»).
    """
    import cv2

    from .detectors import Detection
    from .zoo.base import FaceContext

    d = ctx.detection
    cx, cy = d.x + d.w / 2.0, d.y + d.h / 2.0
    side = int(math.ceil(max(d.w, d.h) * (1 + 2 * pad)))
    m = cv2.getRotationMatrix2D((cx, cy), float(angle), 1.0)
    m[0, 2] += side / 2.0 - cx
    m[1, 2] += side / 2.0 - cy
    patch = cv2.warpAffine(ctx.bgr, m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0, 0, 0))
    lm = None
    if d.landmarks is not None:
        pts = np.asarray(d.landmarks, dtype=np.float64).reshape(-1, 2)
        lm = (pts @ m[:, :2].T + m[:, 2]).astype(np.float32)
    det = Detection(side / 2.0 - d.w / 2.0, side / 2.0 - d.h / 2.0, d.w, d.h, d.score, lm)
    return FaceContext(patch, det, face_count=ctx.face_count), m
