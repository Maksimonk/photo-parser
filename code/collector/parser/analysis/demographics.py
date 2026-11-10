"""Этническая группа и тон кожи для баланса датасета — по правилу, выбранному на открытых наборах (D-058).

Это **оценки по внешности** (так размечали FairFace люди-разметчики, так ITA° читает пиксели
снимка), а не сведения о человеке. Чувствительные атрибуты (D-035): флагов не поднимают, в
очередь разметки не идут, в выгрузку — только по ``--include-sensitive``.

* **Этническая принадлежность (7 классов)** — сведение моделей по ``configs/demographics_selected.yaml``
  (пишет ``python -m scraper demographics select``): кто голосует, смотрит ли модель и зеркальное
  отражение лица; итог — среднее лог-вероятностей участников. Нет файла — как раньше (ансамбль).
* **Крупная группа** ``ethnic_group`` — сумма вероятностей 7 классов по группам (``COARSE``):
  восточная и юго-восточная Азия — одна группа (их путают и модели, и разметчики FairFace).
* **Тон кожи грубо** ``skin_group`` — по итоговому ITA° лица: светлая / средняя / тёмная
  (границы — ``skin`` в том же файле, по умолчанию ``LIGHT_ABOVE`` / ``DARK_BELOW``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

ETHNICITY = ("white", "black", "latino_hispanic", "east_asian", "southeast_asian", "indian", "middle_eastern")
GROUPS = ("white", "black", "asian", "indian", "middle_eastern", "latino_hispanic")
COARSE = {"white": "white", "black": "black", "east_asian": "asian", "southeast_asian": "asian",
          "indian": "indian", "middle_eastern": "middle_eastern", "latino_hispanic": "latino_hispanic"}
# грубый тон кожи по ITA° (градусы): выше LIGHT_ABOVE — светлая, ниже DARK_BELOW — тёмная
LIGHT_ABOVE = 41.0
DARK_BELOW = 10.0
SKIN_SOFT = 4.0  # ширина «размытия» границы, градусы: у границы уверенность ≈ 0.5
_CACHE: dict[str, Any] = {}
# имя участника правила (как в замере) → модель анализа, чей ответ «ethnicity» он означает
PRODUCTION_MODEL = {"fairface": "fairface", "arcface": "eth_arcface", "clip_b16": "clip_b16", "clip_b32": "clip_b32"}


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


@dataclass
class Head:
    """Линейная голова по эмбеддингу: стандартизация + softmax по 7 классам (порядок ETHNICITY)."""

    embedder: str
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray  # (7, d)
    intercept: np.ndarray  # (7,)
    C: float = 1.0

    def log_proba(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        return log_softmax(z)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}.npz"
        np.savez(tmp, mean=self.mean.astype(np.float32), scale=self.scale.astype(np.float32),
                 coef=self.coef.astype(np.float32), intercept=self.intercept.astype(np.float32),
                 classes=np.array(ETHNICITY), embedder=np.array(self.embedder), C=np.array([self.C]))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Head":
        with np.load(path, allow_pickle=False) as d:
            if tuple(str(c) for c in d["classes"]) != ETHNICITY:
                raise ValueError(f"{path}: другой порядок классов")
            return cls(str(d["embedder"]), d["mean"].astype(np.float64), d["scale"].astype(np.float64),
                       d["coef"].astype(np.float64), d["intercept"].astype(np.float64), float(d["C"][0]))




def selection_path() -> str:
    from .config import project_root

    return os.environ.get("PHOTO_PARSER_DEMOGRAPHICS") or os.path.join(project_root(), "configs",
                                                                      "demographics_selected.yaml")


def selection() -> Optional[dict[str, Any]]:
    """Выбранное правило (кэш по времени файла); нет файла или он битый — None."""
    path = selection_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        _CACHE.update(key=None, value=None, tag="", heads={})
        return None
    if _CACHE.get("key") != (path, mtime):
        doc = None
        try:
            import yaml

            with open(path, encoding="utf-8") as fh:
                doc = yaml.safe_load(fh) or None
            if doc and not (doc.get("ethnicity") or {}).get("members"):
                doc = None
        except Exception:  # noqa: BLE001 — битый файл: сведение по-прежнему, анализ не падает
            doc = None
        tag = ""
        if doc:
            keyed = {k: doc.get(k) for k in ("ethnicity", "skin")}
            tag = "dm" + hashlib.sha1(json.dumps(keyed, sort_keys=True, default=str).encode()).hexdigest()[:8]
        _CACHE.update(key=(path, mtime), value=doc, tag=tag, heads={})
    return _CACHE["value"]


def head_for(member: str) -> Optional[tuple[Head, str]]:
    """Голова участника правила (``arcface`` / ``clip_b16`` / ``clip_b32``) и метка её файла (sha256[:8])
    — или None: правила нет, участник не выбран, файла нет."""
    doc = selection()
    rule = (doc or {}).get("ethnicity") or {}
    rel = (rule.get("heads") or {}).get(member)
    if member not in rule.get("members", []) or not rel:
        return None
    path = os.path.join(os.path.dirname(selection_path()), rel)
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:8]
    return Head.load(path), digest


def tag() -> str:
    """Метка правила для версии ансамбля: сменилось — строки пересчитаются сами."""
    selection()
    return _CACHE.get("tag", "")


def skin_bounds() -> tuple[float, float]:
    doc = selection() or {}
    skin = doc.get("skin") or {}
    return float(skin.get("light_above", LIGHT_ABOVE)), float(skin.get("dark_below", DARK_BELOW))


def skin_method_tag() -> Optional[str]:
    """Способ измерения тона (``appearance.SkinMethod.tag``), выбранный замером; None — прежний."""
    doc = selection() or {}
    return (doc.get("skin") or {}).get("method")


def monk_shift() -> float:
    """Поправка ITA° снимка к ITA эталонов шкалы Монка (на фото кожа темнее плашки)."""
    doc = selection() or {}
    return float((doc.get("skin") or {}).get("monk_shift", 0.0))


def monk_group(k: int) -> str:
    """Тон по Монку (ручная метка) → грубая группа: ITA эталона, сдвинутый обратно к снимку."""
    from .zoo.appearance import MONK_ITA

    light, dark = skin_bounds()
    ita = MONK_ITA[min(max(int(k), 1), 10) - 1] - monk_shift()
    return "light" if ita > light else "dark" if ita < dark else "medium"


def skin_group_scores(ita: float, light: Optional[float] = None, dark: Optional[float] = None) -> dict[str, float]:
    """Вероятности «светлая / средняя / тёмная» по ITA°: логистические у границ (ширина ``SKIN_SOFT``)."""
    if light is None or dark is None:
        light, dark = skin_bounds()

    def sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))

    p_light = sig((ita - light) / SKIN_SOFT)
    p_dark = sig((dark - ita) / SKIN_SOFT)
    p_medium = max(0.0, 1.0 - p_light - p_dark)
    total = p_light + p_dark + p_medium
    return {"light": p_light / total, "medium": p_medium / total, "dark": p_dark / total}


def coarse(scores: dict[str, float]) -> dict[str, float]:
    """Вероятности 7 классов → крупных групп."""
    out = dict.fromkeys(GROUPS, 0.0)
    total = sum(float(scores.get(c, 0.0)) for c in ETHNICITY) or 1.0
    for c in ETHNICITY:
        out[COARSE[c]] += float(scores.get(c, 0.0)) / total
    return out


def _probs(pred: Any) -> Optional[np.ndarray]:
    if pred is None or not getattr(pred, "scores", None):
        return None
    p = np.array([float(pred.scores.get(c, 0.0)) for c in ETHNICITY], dtype=np.float64)
    s = p.sum()
    return p / s if s > 0 else None


def combine_ethnicity(votes: Sequence[Any], rule: Optional[dict[str, Any]]) -> Optional[dict[str, float]]:
    """7 классов по голосам (уже отсеянным по размеру лица): правило — среднее лог-вероятностей
    участников; без правила — среднее вероятностей всех моделей. Нет ответа — None."""
    by_model = {v.model: _probs(v.prediction) for v in votes if v.prediction.null_reason is None}
    by_model = {m: p for m, p in by_model.items() if p is not None}
    if not by_model:
        return None
    members = [PRODUCTION_MODEL.get(m, m) for m in (rule or {}).get("members", [])]
    members = [m for m in members if m in by_model]
    if members:
        logp = np.mean([np.log(np.clip(by_model[m], 1e-9, 1.0)) for m in members], axis=0)
        e = np.exp(logp - logp.max())
        p = e / e.sum()
    else:
        p = np.mean(list(by_model.values()), axis=0)
    return {c: float(x) for c, x in zip(ETHNICITY, p, strict=True)}


def apply(results: dict[str, Any], votes: dict[str, list[Any]], geometry: Any = None) -> None:
    """Подставить итог правила (этническая принадлежность) и досчитать крупную группу и грубый тон кожи."""
    from .ensemble import EnsembleResult, gate
    from .taxonomy import ATTRIBUTES, UNABLE

    doc = selection()
    eth_votes = gate("ethnicity", votes.get("ethnicity", []), geometry)
    p7 = combine_ethnicity(eth_votes, (doc or {}).get("ethnicity"))
    if p7 is not None:
        used = sorted({v.model for v in eth_votes if v.prediction.null_reason is None and v.prediction.scores})
        if doc and "ethnicity" in results:
            r = results["ethnicity"]
            best = max(p7, key=p7.get)
            r.value = best if p7[best] >= ATTRIBUTES["ethnicity"].threshold else UNABLE
            r.confidence = round(p7[best], 4)
        g = coarse(p7)
        best = max(g, key=g.get)
        results["ethnic_group"] = EnsembleResult(
            "ethnic_group", value=best if g[best] >= ATTRIBUTES["ethnic_group"].threshold else UNABLE,
            confidence=round(g[best], 4), agreement=1.0, n_models=len(used),
            contributing=list(results["ethnicity"].contributing) if "ethnicity" in results
            else [{"model": m} for m in used])
    elif "ethnicity" in results:
        results["ethnic_group"] = EnsembleResult("ethnic_group", value=UNABLE)
    ita = results.get("skin_ita")
    if ita is not None and ita.value_num is not None and math.isfinite(ita.value_num):
        scores = skin_group_scores(float(ita.value_num))
        best = max(scores, key=scores.get)
        results["skin_group"] = EnsembleResult(
            "skin_group", value=best if scores[best] >= ATTRIBUTES["skin_group"].threshold else UNABLE,
            confidence=round(scores[best], 4), agreement=ita.agreement, n_models=ita.n_models,
            contributing=list(ita.contributing))
    elif ita is not None:
        results["skin_group"] = EnsembleResult("skin_group", value=UNABLE)
