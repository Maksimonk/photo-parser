"""Save captured image bytes with sha256 dedup."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from typing import Optional

from .filters import ext_for


@dataclass
class CapturedImage:
    image_id: str
    path: str
    url: str
    page_url: str
    content_type: str
    status: int
    size_bytes: int
    sha256: str
    frame_url: Optional[str] = None


class ImageStore:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.images_dir = os.path.join(out_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
        self.known_sha: set[str] = set()
        self.saved: list[CapturedImage] = []
        self.skipped_duplicates = 0
        self.skipped_empty = 0
        self._counter = 0

    def add(
        self,
        *,
        body: bytes,
        url: str,
        page_url: str,
        content_type: str,
        status: int,
        frame_url: Optional[str] = None,
    ) -> Optional[CapturedImage]:
        if not body:
            self.skipped_empty += 1
            return None
        digest = hashlib.sha256(body).hexdigest()
        if digest in self.known_sha:
            self.skipped_duplicates += 1
            return None
        self.known_sha.add(digest)
        self._counter += 1
        image_id = f"img_{self._counter:04d}"
        ext = ext_for(content_type, url)
        path = os.path.join(self.images_dir, f"{image_id}{ext}")
        with open(path, "wb") as f:
            f.write(body)
        item = CapturedImage(
            image_id=image_id,
            path=path,
            url=url,
            page_url=page_url,
            content_type=content_type or "",
            status=status,
            size_bytes=len(body),
            sha256=digest,
            frame_url=frame_url,
        )
        self.saved.append(item)
        return item

    def write_manifest(self) -> str:
        manifest_path = os.path.join(self.out_dir, "manifest.jsonl")
        with open(manifest_path, "w", encoding="utf-8") as f:
            for item in self.saved:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
        summary = {
            "saved": len(self.saved),
            "skipped_duplicates": self.skipped_duplicates,
            "skipped_empty": self.skipped_empty,
            "out_dir": self.out_dir,
            "manifest": manifest_path,
        }
        summary_path = os.path.join(self.out_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return manifest_path
