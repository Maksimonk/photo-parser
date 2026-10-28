"""6DRepNet (RepVGG-B1g2): глубокий регрессор позы головы по кропу лица.

Сеть выдаёт 6D-представление поворота → матрица вращения → углы Эйлера (код и порядок
осей — как в официальном репозитории thohemp/6DRepNet, ``utils.py``). Предобработка —
как в официальном ``demo.py``: рамка лица, расширенная на 20 % с каждой стороны,
кроп (за кадром — чёрный фон, как у PIL), Resize(224) по короткой стороне,
CenterCrop(224), RGB, /255, нормализация ImageNet.

Веса ``6DRepNet_300W_LP_AFLW2000.pth`` — «deploy»-вариант RepVGG (слитые свёртки,
58 тензоров); читаются только через ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..types import PoseInput
from .base import PoseBackend, PoseFailure

# загруженные сети — одна на процесс (по пути к весам)
_NETS: dict[tuple[str, str], Any] = {}

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_SIZE = 224
_PAD = 0.2  # расширение рамки лица с каждой стороны (доля размера рамки)


def _shared(kind: str, path: str, build) -> Any:
    key = (kind, path)
    if key not in _NETS:
        _NETS[key] = build()
    return _NETS[key]


def _build_net(path: str):
    """RepVGG-B1g2 в режиме deploy + линейная голова на 6 чисел; веса — только ``weights_only``."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int, groups: int) -> None:
            super().__init__()
            self.rbr_reparam = nn.Conv2d(cin, cout, 3, stride, 1, groups=groups, bias=True)
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(self.rbr_reparam(x))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0 = Block(3, 64, 2, 1)
            cin, cur, stages = 64, 1, []
            # B1g2: ширины 64·2, 128·2, 256·2, 512·4; блоки 4/6/16/1; группы 2 у слоёв 2, 4, … 26
            for width, count in zip((128, 256, 512, 2048), (4, 6, 16, 1), strict=True):
                blocks = []
                for stride in [2] + [1] * (count - 1):
                    groups = 2 if cur in range(2, 27, 2) else 1
                    blocks.append(Block(cin, width, stride, groups))
                    cin, cur = width, cur + 1
                stages.append(nn.Sequential(*blocks))
            self.layer1, self.layer2, self.layer3, self.layer4 = stages
            self.linear_reg = nn.Linear(2048, 6)

        def forward(self, x):
            x = self.layer4(self.layer3(self.layer2(self.layer1(self.layer0(x)))))
            return self.linear_reg(x.mean((2, 3)))

    net = Net()
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval()


def _rotation_from_6d(v: np.ndarray) -> np.ndarray:
    """Официальная ``compute_rotation_matrix_from_ortho6d``: столбцы матрицы — x, y, z."""
    x = v[:3] / max(float(np.linalg.norm(v[:3])), 1e-8)
    z = np.cross(x, v[3:6])
    z = z / max(float(np.linalg.norm(z)), 1e-8)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def _euler_official(r: np.ndarray) -> tuple[float, float, float]:
    """Официальная ``compute_euler_angles_from_rotation_matrices``: (pitch, yaw, roll), градусы."""
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy >= 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:  # вырожденный случай (взгляд вверх/вниз ровно)
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def _crop_black(bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Вырезать [x0:x1, y0:y1]; что за кадром — чёрное (как ``PIL.Image.crop``)."""
    h, w = bgr.shape[:2]
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = bgr[sy0:sy1, sx0:sx1]
    return out


def _prepare(inp: PoseInput) -> np.ndarray:
    """Кроп как в официальном демо → тензор 1×3×224×224 (float32)."""
    import cv2

    if "sixd_in" in inp.cache:
        return inp.cache["sixd_in"]
    x, y, w, h = inp.box
    if w < 8 or h < 8:
        raise PoseFailure("face_too_small")
    x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
    bw, bh = abs(x1 - x0), abs(y1 - y0)
    # как в demo.py: по x — 0.2·высоты рамки, по y — 0.2·ширины (у лиц рамки почти квадратные)
    x0, x1 = x0 - int(_PAD * bh), x1 + int(_PAD * bh)
    y0, y1 = y0 - int(_PAD * bw), y1 + int(_PAD * bw)
    inp.note(crop=[x0, y0, x1, y1], crop_text="кроп лица +20 % → 224×224")
    crop = _crop_black(inp.bgr, x0, y0, x1, y1)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Resize(224) по короткой стороне, затем CenterCrop(224)
    ch, cw = rgb.shape[:2]
    scale = _SIZE / min(ch, cw)
    nw, nh = max(_SIZE, round(cw * scale)), max(_SIZE, round(ch * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
    top, left = (nh - _SIZE) // 2, (nw - _SIZE) // 2
    rgb = rgb[top:top + _SIZE, left:left + _SIZE]
    arr = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    out = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
    inp.cache["sixd_in"] = out
    return out


class SixDRepNet(PoseBackend):
    """6DRepNet (RepVGG-B1g2), веса 300W-LP/AFLW2000: 6D-поворот → матрица → Эйлер."""

    name = "sixdrepnet"
    family = "deep"
    version = "6drepnet-repvgg-b1g2/300wlp-aflw2000/v1"
    license = "MIT (код); веса обучены на 300W-LP — только исследования"
    weights = ("pose_sixdrepnet",)
    description = ("6DRepNet: глубокая регрессия поворота головы (6D-представление → матрица → углы), "
                   "кроп лица +20 %, 224×224")

    def __init__(self, path: Optional[str] = None) -> None:
        super().__init__()
        self._path = path  # явный путь к весам (для проверок до появления записи в реестре)
        self._net = None

    def unavailable_reason(self) -> Optional[str]:
        if self._path:
            import os

            return None if os.path.isfile(self._path) else f"нет файла весов {self._path}"
        return super().unavailable_reason()

    def _load(self) -> None:
        from ... import models

        path = self._path or models.model_path(self.weights[0])
        self._net = _shared("sixdrepnet", path, lambda: _build_net(path))

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import torch

        x = _prepare(inp)
        with torch.no_grad():
            six = self._net(torch.from_numpy(x))[0].numpy().astype(np.float64)
        if not np.all(np.isfinite(six)):
            raise PoseFailure("bad_output")
        pitch, yaw, roll = _euler_official(_rotation_from_6d(six))
        # Соглашение официальных draw_axis (yaw рисуется со знаком «−», ось носа — sin(−yaw)):
        # yaw > 0 — нос к левому краю кадра (совпадает с проектом), roll > 0 — по часовой
        # (совпадает), pitch > 0 — голова поднята, в проекте наоборот → знак меняем.
        return yaw, -pitch, roll, 0.8
