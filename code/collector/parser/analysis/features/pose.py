"""Функция ``pose``: поза головы и фильтр «анфас» (конус) — тот же ``PoseFilter``, что в анализе.

``--pose-backend``: ``auto`` (выбор ``pose select``), имя оценщика, ``ensemble`` или
``all`` — все оценщики рядом (каждый — отдельная колонка отчёта и своя ось на
отладочной картинке); решение — по выбранному варианту.
"""

from __future__ import annotations

from .base import FaceItem, Feature, FeatureResult, ImageItem, RunContext


class PoseFeature(Feature):
    name = "pose"
    scope = "face"

    def __init__(self, ctx: RunContext):
        super().__init__(ctx)
        from ..pose.runtime import PoseFilter

        self.filter = PoseFilter.from_config(ctx.cfg, override=ctx.pose_backend, log=ctx.log)
        ctx.log(f"[*] поза: {self.filter.source}")

    def run_face(self, item: ImageItem, face: FaceItem) -> None:
        from ..pose.types import PoseInput

        def work() -> FeatureResult:
            out = self.filter.evaluate(PoseInput(item.bgr, face.box, face.landmarks5, face.det_score))
            fin = out.final
            face.extra["pose"] = out
            values = {"yaw": fin.yaw, "pitch": fin.pitch, "roll": fin.roll, "cone": fin.cone,
                      "confidence": fin.confidence, "spread": fin.spread, "used": out.used,
                      "fallback": out.fallback}
            return FeatureResult(self.name, out.used, values, out.decision.decision, out.decision.reason)

        res = self.timed(work)
        res.feature = self.name
        face.results[self.name] = res
