"""Функция ``dedup``: одинаковые (sha256) и почти одинаковые (dHash ≤ ``phash_threshold``) снимки прогона.

Как этап prefilter анализа: канон группы — самая крупная картинка, остальные —
reject ``duplicate`` (дальше их не анализируют). Решение по картинке целиком.
"""

from __future__ import annotations

import hashlib

from .base import KEEP, REJECT, Feature, FeatureResult, ImageItem


class DedupFeature(Feature):
    name = "dedup"
    scope = "image"

    def prepare(self, items: list[ImageItem]) -> None:
        """Все снимки прогона сразу: группы и каноны (порядок файлов на итог не влияет)."""
        from PIL import Image

        from ..decode import dhash_image
        from ..dedup import NearDupIndex, decide

        threshold = int(self.ctx.cfg.phash_threshold)
        index = NearDupIndex(threshold) if threshold >= 0 else None
        canon: dict[str, str] = {}  # ключ → канон
        info = []
        for item in items:
            if item.bgr is None:
                continue
            with open(item.path, "rb") as fh:
                item.sha256 = hashlib.sha256(fh.read()).hexdigest()
            h, w = item.bgr.shape[:2]
            phash = dhash_image(Image.fromarray(item.bgr[:, :, ::-1]))
            info.append((item, phash, w * h))
        # сначала крупные: канон группы — самая крупная картинка
        info.sort(key=lambda t: (-t[2], t[0].rel))
        seen_sha: dict[str, str] = {}
        for item, phash, area in info:
            if item.sha256 in seen_sha:
                canon[item.rel] = seen_sha[item.sha256]
                continue
            seen_sha[item.sha256] = item.rel
            if index is not None and phash:
                matches = index.query(phash)
                decision = decide(item.rel, area, matches)
                if decision.canonical:
                    canon[item.rel] = decision.canonical
                    continue
                index.add(item.rel, phash, area)
        for item, phash, _ in info:
            dup_of = canon.get(item.rel)
            item.results[self.name] = FeatureResult(
                self.name, f"sha256+dhash≤{threshold}", {"sha256": item.sha256, "dhash": phash, "duplicate_of": dup_of},
                REJECT if dup_of else KEEP, "duplicate" if dup_of else None)
