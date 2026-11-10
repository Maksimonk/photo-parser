"""Этническая принадлежность по внешности — голова по эмбеддингу ArcFace (D-058).

Линейная голова (7 классов FairFace), обученная на обучающей части FairFace (CC BY 4.0) замером
``python -m scraper demographics select``; файл — ``configs/ethnicity_heads/arcface.npz`` (только
числа, без pickle). Это **оценка по внешности**, а не факт о человеке: чувствительный атрибут,
флагов не даёт. Голосует, только если замер выбрал её в правило сведения.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import FaceContext, Prediction

CLASSES = ("white", "black", "latino_hispanic", "east_asian", "southeast_asian", "indian", "middle_eastern")


class EthnicityArcFace:
    name = "eth_arcface"
    attributes = ("ethnicity",)

    def __init__(self, arcface_path: str):
        from .. import demographics
        from .faces import ArcFaceEmbedder

        got = demographics.head_for("arcface")
        if got is None:
            raise RuntimeError("голова не выбрана замером (python -m scraper demographics select)")
        self._head, digest = got
        self._embedder: Any = ArcFaceEmbedder(arcface_path)
        self.version = f"{self._embedder.version}/eth{digest}"

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        emb = self._embedder.embed(ctx.bgr, ctx.detection)
        if emb is None:
            return [Prediction("ethnicity", null_reason="no_landmarks")]
        p = np.exp(self._head.log_proba(np.asarray(emb, dtype=np.float64)[None])[0])
        return [Prediction.categorical("ethnicity", dict(zip(CLASSES, (float(x) for x in p), strict=True)))]
