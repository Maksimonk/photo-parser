"""Глубокие регрессоры позы по кропу лица: 6DRepNet360, WHENet, HopeNet, FSA-Net.

Кроп, цвет, нормализация и разбор выходов — как в официальном коде каждой модели
(выяснено и проверено на портрете NASA; источники — в ``MODELS.md``). Углы
переводятся в соглашение анализа (yaw > 0 — нос к левому краю кадра, pitch > 0 —
голова опущена, roll > 0 — по часовой); поверх — поправка осей из выбора (``selector``).

Веса — pickle PyTorch (только ``torch.load(weights_only=True)``) или ONNX (CPU:
CoreML даёт другие числа и пишет временные файлы). Все обучены на 300W-LP —
только для исследований.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..types import PoseInput
from .base import PoseBackend, PoseFailure

_NETS: dict[tuple[str, str], Any] = {}
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _shared(kind: str, path: str, build) -> Any:
    key = (kind, path)
    if key not in _NETS:
        _NETS[key] = build()
    return _NETS[key]


def _session(path: str):
    import onnxruntime as ort

    def build():
        from ...models import ort_options  # потоки и spinning — общие для анализа (ревью 4.12 п. 9)

        return ort.InferenceSession(path, sess_options=ort_options(), providers=["CPUExecutionProvider"])

    return _shared("onnx", path, build)


def expanded_crop(inp: PoseInput, *, left: float, top: float, right: float, bottom: float,
                  black: bool = True) -> np.ndarray:
    """Рамка лица, расширенная на доли её ширины (left/right) и высоты (top/bottom).

    За кадром — чёрный фон (как кроп PIL в коде моделей) или копия края (``black=False``).
    """
    x, y, w, h = inp.box
    x0, y0 = int(round(x - left * w)), int(round(y - top * h))
    x1, y1 = int(round(x + w + right * w)), int(round(y + h + bottom * h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise PoseFailure("face_too_small")
    inp.note(crop=[x0, y0, x1, y1], crop_text="кроп головы, которым сеть обучена")
    H, W = inp.bgr.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    img = inp.bgr
    if pad:
        img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="constant" if black else "edge")
    return img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]


def resize_center_crop(bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize(size) по короткой стороне + CenterCrop(size) — как ``torchvision.transforms``."""
    import cv2

    h, w = bgr.shape[:2]
    scale = size / min(h, w)
    nh, nw = max(size, int(round(h * scale))), max(size, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    img = cv2.resize(bgr, (nw, nh), interpolation=interp)
    top, left = (nh - size) // 2, (nw - size) // 2
    return img[top:top + size, left:left + size]


def imagenet_blob(bgr: np.ndarray) -> np.ndarray:
    """BGR → RGB, /255, нормализация ImageNet, NCHW float32."""
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None])


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def matrix_to_euler(r: np.ndarray) -> tuple[float, float, float]:
    """Углы (pitch, yaw, roll) в градусах — формулы ``utils.compute_euler_angles_from_rotation_matrices`` 6DRepNet."""
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def rotation_from_6d(v: np.ndarray) -> np.ndarray:
    """6D-представление → матрица поворота (Грам–Шмидт; столбцы x, y, z — как в 6DRepNet)."""
    a, b = np.asarray(v[:3], np.float64), np.asarray(v[3:6], np.float64)
    x = a / max(np.linalg.norm(a), 1e-8)
    z = np.cross(x, b)
    z = z / max(np.linalg.norm(z), 1e-8)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class SixDRepNet360(PoseBackend):
    """6DRepNet360 (ResNet-50, 6D-поворот, обучение 300W-LP + CMU Panoptic — вся сфера поворотов)."""

    name = "sixdrepnet360"
    family = "deep"
    version = "6drepnet360-r50/fullrot-300wlp-panoptic/v1"
    license = "MIT (код); веса обучены на 300W-LP + CMU Panoptic — только исследования"
    weights = ("pose_6drepnet360",)
    description = "6DRepNet360: ResNet-50, 6D-представление поворота"

    _weight = "pose_6drepnet360"

    def _load(self) -> None:
        from ... import models

        path = models.model_path(self._weight)

        def build():
            import torch
            import torchvision

            net = torchvision.models.resnet50(weights=None)
            net.fc = torch.nn.Identity()
            head = torch.nn.Linear(2048, 6)
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = {k.removeprefix("module."): v for k, v in state.items()}
            head.load_state_dict({"weight": state.pop("linear_reg.weight"), "bias": state.pop("linear_reg.bias")})
            net.load_state_dict(state, strict=True)
            model = torch.nn.Sequential(net, head).eval()
            return model

        self._net = _shared(self._weight, path, build)

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import torch

        crop = expanded_crop(inp, left=0.2, top=0.2, right=0.2, bottom=0.2)
        blob = imagenet_blob(resize_center_crop(crop, 224))
        with torch.no_grad():
            out = self._net(torch.from_numpy(blob)).numpy()[0]
        pitch, yaw, roll = matrix_to_euler(rotation_from_6d(out))
        # как у 6DRepNet: yaw > 0 — нос к левому краю кадра, roll > 0 — по часовой; pitch > 0 — голова вверх
        return yaw, -pitch, roll, 0.8


class SixDRepNet360Lp(SixDRepNet360):
    """6DRepNet360, веса, обученные только на 300W-LP (лица до ±90°, без CMU Panoptic)."""

    name = "sixdrepnet360_lp"
    version = "6drepnet360-r50/300wlp/v1"
    license = "MIT (код); веса обучены на 300W-LP — только исследования"
    weights = ("pose_6drepnet360_lp",)
    description = "6DRepNet360: ResNet-50, 6D-поворот; обучение только 300W-LP"
    _weight = "pose_6drepnet360_lp"


class WHENet(PoseBackend):
    """WHENet (EfficientNet-B0, бины yaw 3° на ±180°, pitch/roll на ±99°; обучение 300W-LP + Panoptic).

    Обучен на рамках головы, а не лица: рамка детектора расширяется (+25 % по бокам,
    +40 % сверху, +10 % снизу) и сжимается в 224×224 без сохранения пропорций.
    """

    name = "whenet"
    family = "deep"
    version = "whenet-224/pinto-onnx/v2-axes"
    license = "BSD-3-Clause (код, Huawei); веса обучены на 300W-LP + CMU Panoptic — только исследования"
    weights = ("pose_whenet",)
    description = "WHENet: EfficientNet, классификация по бинам + матожидание"

    def _load(self) -> None:
        from ... import models

        self._sess = _session(models.model_path("pose_whenet"))
        self._input = self._sess.get_inputs()[0].name

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import cv2

        crop = expanded_crop(inp, left=0.25, top=0.4, right=0.25, bottom=0.1)
        blob = imagenet_blob(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
        yaw_l, second_l, third_l = self._sess.run(None, {self._input: blob})
        p_yaw, p_2, p_3 = _softmax(yaw_l[0]), _softmax(second_l[0]), _softmax(third_l[0])
        yaw = float(np.sum(p_yaw * np.arange(p_yaw.size)) * 3 - 180)
        second = float(np.sum(p_2 * np.arange(p_2.size)) * 3 - 99)
        third = float(np.sum(p_3 * np.arange(p_3.size)) * 3 - 99)
        confidence = float(min(p_yaw.max() * 4, 1.0) * 0.5 + 0.3)
        # у этой конвертации выходы — yaw, roll, pitch (pitch > 0 — голова вверх): замер на
        # валидации AFLW2000 (ошибка pitch/roll 17° → 6°/4.6° при перестановке)
        return yaw, -third, second, confidence


class HopeNet(PoseBackend):
    """HopeNet (ResNet-50, три головы по 66 бинам 3°, вариант robust_alpha1; обучение 300W-LP)."""

    name = "hopenet"
    family = "deep"
    version = "hopenet-r50/robust_alpha1/v2-axes"
    license = "Apache-2.0 (код); веса обучены на 300W-LP — только исследования"
    weights = ("pose_hopenet",)
    description = "HopeNet: ResNet-50, классификация по бинам + матожидание"

    def _load(self) -> None:
        from ... import models

        path = models.model_path("pose_hopenet")

        def build():
            import torch
            import torchvision

            class Hopenet(torchvision.models.ResNet):
                def __init__(self):
                    super().__init__(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3])
                    del self.fc
                    self.fc_yaw = torch.nn.Linear(2048, 66)
                    self.fc_pitch = torch.nn.Linear(2048, 66)
                    self.fc_roll = torch.nn.Linear(2048, 66)

                def forward(self, x):
                    x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
                    x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
                    x = torch.flatten(self.avgpool(x), 1)
                    return self.fc_yaw(x), self.fc_pitch(x), self.fc_roll(x)

            net = Hopenet()
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith("fc_finetune")}
            net.load_state_dict(state, strict=True)
            return net.eval()

        self._net = _shared("hopenet", path, build)

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import torch

        crop = expanded_crop(inp, left=0.4, top=0.4, right=0.4, bottom=0.2)
        blob = imagenet_blob(resize_center_crop(crop, 224))
        with torch.no_grad():
            yaw_l, pitch_l, roll_l = (t.numpy()[0] for t in self._net(torch.from_numpy(blob)))
        idx = np.arange(66)
        p_yaw, p_pitch, p_roll = _softmax(yaw_l), _softmax(pitch_l), _softmax(roll_l)
        yaw = float(np.sum(p_yaw * idx) * 3 - 99)
        pitch = float(np.sum(p_pitch * idx) * 3 - 99)
        roll = float(np.sum(p_roll * idx) * 3 - 99)
        confidence = float(min(p_yaw.max() * 4, 1.0) * 0.5 + 0.3)
        return yaw, -pitch, roll, confidence  # у HopeNet pitch > 0 — голова вверх


class FSANet(PoseBackend):
    """FSA-Net (два варианта: 1×1 и var, ответы усредняются; переобучение на PyTorch, 300W-LP).

    Кроп — рамка лица +60 % с каждой стороны (в пределах кадра, как в демо), 64×64,
    цвет BGR (как кадр OpenCV), (x − 127.5)/128.
    """

    name = "fsanet"
    family = "deep"
    version = "fsanet-1x1+var/iter-688590/v2-axes"
    license = "MIT (код, переобучение на PyTorch); веса обучены на 300W-LP — только исследования"
    weights = ("pose_fsanet_1x1", "pose_fsanet_var")
    description = "FSA-Net: лёгкая регрессия по кропу 64×64 (среднее двух вариантов)"

    def _load(self) -> None:
        from ... import models

        self._sessions = [_session(models.model_path(w)) for w in self.weights]

    def _predict(self, inp: PoseInput) -> Optional[tuple[float, float, float, float]]:
        import cv2

        x, y, w, h = inp.box
        H, W = inp.bgr.shape[:2]
        x0, y0 = max(int(x - 0.6 * w), 0), max(int(y - 0.6 * h), 0)
        x1, y1 = min(int(x + w + 0.6 * w), W), min(int(y + h + 0.6 * h), H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise PoseFailure("face_too_small")
        crop = cv2.resize(inp.bgr[y0:y1, x0:x1], (64, 64), interpolation=cv2.INTER_AREA)
        blob = np.ascontiguousarray(((crop.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None])
        outs = [s.run(None, {s.get_inputs()[0].name: blob})[0][0] for s in self._sessions]
        yaw, pitch, roll = (float(v) for v in np.mean(outs, axis=0))
        spread = float(np.abs(outs[0] - outs[1]).max()) if len(outs) > 1 else 0.0
        return yaw, -pitch, roll, float(math.exp(-spread / 15.0) * 0.7)  # pitch > 0 у FSA-Net — голова вверх
