"""Функция ``attributes``: модели атрибутов профиля (очки, маска, возраст, выражение…) и их ансамбль.

Без базы: ответы моделей сводятся тем же ``ensemble.combine`` (правила по умолчанию).
Решение: reject ``not_face``, если по разбору лица видно меньше порога (как в анализе),
``low_quality`` — обученная оценка качества (``face_quality``) ниже порога (quality_bench),
иначе функция ничего не решает (значения — в отчёт). ``--attribute-models a,b`` —
только эти модели; по умолчанию — профиль.
"""

from __future__ import annotations

import math

from .base import REJECT, FaceItem, Feature, FeatureResult, ImageItem, RunContext


class AttributesFeature(Feature):
    name = "attributes"
    scope = "face"

    def __init__(self, ctx: RunContext):
        super().__init__(ctx)
        from ..zoo import registry

        cfg = ctx.cfg
        names = ctx.attribute_models or registry.select(ctx.profile or cfg.profile, task="attributes",
                                                         enable=cfg.enable_models, disable=cfg.disable_models)
        self.models = registry.load(names, log=ctx.log, reuse=True).instances

    def run_face(self, item: ImageItem, face: FaceItem) -> None:
        from ..ensemble import FaceGeometry, ModelVote, combine
        from ..taxonomy import ATTRIBUTES
        from ..zoo.base import FaceContext

        def work() -> FeatureResult:
            ctx = FaceContext(item.bgr, face.detection(), face_count=len(item.faces))
            votes: dict[str, list] = {}
            for name, model in self.models.items():
                try:
                    preds = model.predict(ctx)
                except Exception as exc:  # noqa: BLE001
                    self.ctx.log(f"[!] {name}: {type(exc).__name__}: {exc}")
                    continue
                for p in preds:
                    votes.setdefault(p.attribute, []).append(ModelVote(name, model.version, p))
            lm = face.landmarks5
            iod = float(math.hypot(*(lm[1] - lm[0]))) if lm is not None else None
            yaw = face.results.get("pose").values.get("yaw") if "pose" in face.results else None
            geometry = FaceGeometry(inter_eye=iod, yaw=yaw)
            values = {}
            for attribute, vs in votes.items():
                if attribute not in ATTRIBUTES:
                    continue
                res = combine(attribute, vs, None, geometry)
                if res is None:
                    continue
                values[attribute] = res.value if res.value is not None else (
                    round(res.value_num, 2) if res.value_num is not None else None)
            visible = values.get("visible_pct")
            if isinstance(visible, (int, float)) and visible < self.ctx.cfg.not_face_visible_pct:
                return FeatureResult(self.name, "+".join(self.models), values, REJECT, "not_face")
            from ..quality_bench import threshold as quality_threshold

            fq, fq_min = values.get("face_quality"), quality_threshold(self.ctx.cfg)
            if fq_min is not None and isinstance(fq, (int, float)) and fq < fq_min:
                return FeatureResult(self.name, "+".join(self.models), values, REJECT, "low_quality")
            return FeatureResult(self.name, "+".join(self.models), values, None, None)

        res = self.timed(work)
        res.feature = self.name
        face.results[self.name] = res
