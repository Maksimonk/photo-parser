"""Отделение человека от фона: модель → чёткая маска → белый фон (D-093).

``Engine.remove`` — всё, что делает сервис: снимок (BGR) и, если есть, точки лица / соседи / поле за краем
снимка → маска 0/1 и снимок на белом. Пиксели человека не меняются (``cutout.compose``).
"""

from __future__ import annotations

import dataclasses
import os
import threading
from typing import Any, Optional, Sequence

import numpy as np

from . import cutout, models

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
VERSION = "1"


def providers(device: Optional[str] = None) -> list[str]:
    """Исполнители ONNX Runtime: ``cpu`` / ``cuda`` / ``auto`` (CUDA, если есть, иначе CPU)."""
    import onnxruntime as ort

    device = (device or os.environ.get("BGREMOVE_DEVICE") or "auto").lower()
    have = ort.get_available_providers()
    if device != "cpu" and "CUDAExecutionProvider" in have and hasattr(ort, "preload_dlls"):
        try:  # onnxruntime-gpu[cuda,cudnn]: библиотеки CUDA / cuDNN из pip-пакетов nvidia-*
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 — CUDA из системы тоже годится
            pass
    if device in ("cuda", "gpu", "auto") and "CUDAExecutionProvider" in have:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device in ("cuda", "gpu"):
        raise RuntimeError("CUDA недоступна в этом onnxruntime (нужен образ с onnxruntime-gpu и --gpus all)")
    return ["CPUExecutionProvider"]


class Segmenter:
    """BiRefNet в ONNX Runtime: снимок → уверенность «человек» 0…1 в размере снимка."""

    def __init__(self, weights_path: str, *, device: Optional[str] = None, threads: int = 0,
                 input_size: int = models.BIREFNET_PORTRAIT.input_size):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        # без «арены» памяти: с ней ONNX Runtime держит ≈ 8,7 ГБ после первого снимка и на втором выходит за
        # предел контейнера (замер в Docker: арена — 8,7 ГБ и падение; без неё — 1,1 ГБ между снимками, пик ≈ 7 ГБ)
        opts.enable_cpu_mem_arena = False
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(weights_path, opts, providers=providers(device))
        self.input = self.session.get_inputs()[0].name
        self.size = input_size
        self.device = self.session.get_providers()[0]

    def prob(self, bgr: np.ndarray) -> np.ndarray:
        import cv2

        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(np.ascontiguousarray(bgr[..., :3]), cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if max(h, w) > self.size else cv2.INTER_CUBIC
        x = cv2.resize(rgb, (self.size, self.size), interpolation=interp).astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input: np.ascontiguousarray(x)})[0][0, 0]
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        return cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


@dataclasses.dataclass
class Result:
    mask: np.ndarray  # uint8 0/1 — человек
    oval: np.ndarray  # uint8 0/1 — овал лица по точкам (пусто без точек)
    image: np.ndarray  # BGR: человек как на снимке, фон — цвет
    metrics: dict[str, Any]


class Engine:
    """Одна модель на процесс; ``run`` ONNX Runtime потокобезопасен, число одновременных — у сервера."""

    _lock = threading.Lock()
    _shared: Optional["Engine"] = None

    def __init__(self, segmenter: Segmenter, name: str = models.DEFAULT):
        self.segmenter = segmenter
        self.name = name

    @classmethod
    def load(cls, directory: Optional[str] = None, *, device: Optional[str] = None, threads: int = 0,
             download: bool = False, log=print) -> "Engine":
        if not models.present(directory=directory):
            if not download:
                raise FileNotFoundError(f"нет весов {models.path(directory=directory)} — python -m bgremove download")
            models.download(directory=directory, log=log)
        return cls(Segmenter(models.path(directory=directory), device=device, threads=threads))

    @classmethod
    def shared(cls, directory: Optional[str] = None, **kw: Any) -> "Engine":
        with cls._lock:
            if cls._shared is None:
                cls._shared = cls.load(directory, **kw)
            return cls._shared

    def info(self) -> dict[str, Any]:
        spec = models.WEIGHTS[self.name]
        return {"model": spec.name, "license": spec.license, "sha256": spec.sha256, "device": self.segmenter.device,
                "version": VERSION}

    def mask(self, bgr: np.ndarray, points: Optional[np.ndarray] = None, *, neighbours: Sequence[cutout.Box] = (),
             outside: Optional[np.ndarray] = None, trim: bool = True) -> tuple[np.ndarray, np.ndarray]:
        prob = self.segmenter.prob(bgr)
        return cutout.person_mask(prob, points, neighbours=neighbours, outside=outside, trim=trim)

    def remove(self, bgr: np.ndarray, points: Optional[np.ndarray] = None, *, neighbours: Sequence[cutout.Box] = (),
               outside: Optional[np.ndarray] = None, trim: bool = True,
               color: tuple[int, int, int] = (255, 255, 255)) -> Result:
        bgr = bgr[..., :3]
        mask, oval = self.mask(bgr, points, neighbours=neighbours, outside=outside, trim=trim)
        image = cutout.compose(bgr, mask, color)
        return Result(mask, oval, image, cutout.metrics(bgr, image, mask, oval))


__all__ = ["Engine", "Segmenter", "Result", "providers", "VERSION"]
