"""Функция ``quality``: резкость, экспозиция, размер, глаза, поза по 5 точкам — как этап качества анализа.

Решение: reject с причиной (``blurry``, ``too_small``, ``extreme_pose``…) или keep.
"""

from __future__ import annotations

from .base import KEEP, REJECT, FaceItem, Feature, FeatureResult, ImageItem


class QualityFeature(Feature):
    name = "quality"
    scope = "face"

    def run_face(self, item: ImageItem, face: FaceItem) -> None:
        from ..quality import assess_face, quality_reject_reason

        def work() -> FeatureResult:
            if "gray" not in item.__dict__:
                import cv2

                item.__dict__["gray"] = cv2.cvtColor(item.bgr, cv2.COLOR_BGR2GRAY)
            det = face.detection()
            q = assess_face(item.bgr, det, self.ctx.cfg, gray=item.__dict__["gray"])
            reason = quality_reject_reason(q, det, self.ctx.cfg)
            values = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in {
                "total": q.total, "sharpness": q.sharpness, "sharpness_score": q.sharpness_score,
                "inter_eye_px": q.inter_eye_px, "exposure_score": q.exposure_score,
                "eyes_open_score": q.eyes_open_score, "pose_score": q.pose_score,
                "yaw5": q.yaw, "pitch5": q.pitch, "roll5": q.roll}.items()}
            return FeatureResult(self.name, "quality", values, REJECT if reason else KEEP, reason)

        res = self.timed(work)
        res.feature = self.name
        face.results[self.name] = res
