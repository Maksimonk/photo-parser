"""Функция ``detect``: лица на снимке — как в анализе (детекторы профиля → консенсус) + «лицо по делу».

Решение по лицу: reject с причиной фильтра детекции (низкая уверенность, мелкое,
не фото, не лицо) или keep. Бэкенды: ``consensus`` (по умолчанию — все детекторы
профиля) или имя одного детектора (``--detect-backend yunet``).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .base import KEEP, REJECT, FaceItem, Feature, FeatureResult, ImageItem, RunContext


class FaceDetector:
    """Детекторы профиля и их консенсус — одна реализация для анализа, замера позы и прогонов по папке."""

    def __init__(self, cfg, *, profile: Optional[str] = None, only: Optional[str] = None,
                 log: Callable[[str], None] = print):
        from ..zoo import registry

        self.cfg = cfg
        prof = profile or cfg.profile
        names = [only] if only else registry.select(prof, task="detect", enable=cfg.enable_models,
                                                    disable=cfg.disable_models)
        loaded = registry.load(names, log=log, reuse=True)
        self.models = list(loaded.instances.values())
        if not self.models:
            from .. import models
            from ..detectors import YuNetDetector

            self.models = [YuNetDetector(models.model_path("yunet"))]
        self.tag = "+".join(f"{m.name}-{m.version}" for m in self.models)

    def detect(self, bgr: np.ndarray) -> list[tuple]:
        """[(Detection, {детектор: рамка})] — консенсус нескольких или ответ одного детектора."""
        from .. import multimodel
        from ..detectors import detect_scaled

        per_model = {}
        for m in self.models:
            try:
                per_model[m.name] = detect_scaled(m, bgr, self.cfg.detect_max_side)
            except Exception:  # noqa: BLE001 — один детектор не роняет картинку
                continue
        if len(per_model) > 1:
            faces = multimodel.consensus(per_model, image_size=(bgr.shape[1], bgr.shape[0]))
            return [(c.detection, dict(c.members)) for c in faces]
        only = next(iter(per_model.values()), [])
        only.sort(key=lambda d: (-d.score, d.x, d.y))
        return [(d, {}) for d in only]


class DetectFeature(Feature):
    name = "detect"
    scope = "image"

    def __init__(self, ctx: RunContext):
        super().__init__(ctx)
        backend = ctx.state.get("detect_backend")
        self.detector = FaceDetector(ctx.cfg, profile=ctx.profile,
                                     only=None if backend in (None, "", "consensus") else backend, log=ctx.log)

    def run_image(self, item: ImageItem) -> None:
        from ..pipeline import relevance_reason

        def work() -> FeatureResult:
            found = self.detector.detect(item.bgr)
            for i, (det, members) in enumerate(found, 1):
                lm = None if det.landmarks is None else np.asarray(det.landmarks, np.float64).reshape(-1, 2)
                face = FaceItem(i, (det.x, det.y, det.w, det.h), lm, float(det.score), members)
                reason = relevance_reason(self.ctx.cfg, det, item.bgr, members or None,
                                          len(self.detector.models))
                face.results[self.name] = FeatureResult(
                    self.name, self.detector.tag, {"score": round(float(det.score), 3),
                                                   "detectors": sorted(members) if members else []},
                    REJECT if reason else KEEP, reason)
                item.faces.append(face)
            return FeatureResult(self.name, self.detector.tag, {"faces": len(found)},
                                 None if found else REJECT, None if found else "no_face")

        item.results[self.name] = self.timed(work)
        item.results[self.name].feature = self.name
