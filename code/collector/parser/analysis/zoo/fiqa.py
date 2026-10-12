"""Обученная оценка качества лица (FIQA): MagFace из OFIQ и CR-FIQA.

Отвечают на вопрос «насколько это лицо пригодно для распознавания» одним
числом. Оба мнения сводятся к шкале OFIQ 0–100 (``face_quality``), сырой выход
сети сохраняется отдельно (``face_quality_native``) — для сравнения моделей.

* **MagFace** (``magface_iresnet50_norm.onnx``) — модель «единой оценки качества»
  OFIQ, эталонной реализации ISO/IEC 29794-5; архив моделей — с портала ISO.
  Предобработка повторяет OFIQ (``UnifiedQualityScore.cpp``, ``utils.cpp``):
  5 точек → подобие на опорные точки кадра 616×616 (у нас — наименьшими квадратами,
  а не LMEDS: оценка качества чувствительна к кропу, а LMEDS на 5 точках выбирает
  случайную пару и «прыгает»), уменьшение до 192×192,
  центральный кроп 112×112, BGR, /255. Шкала: 100 / (1 + e^((23 − x) / 2.6)).
* **CR-FIQA** (Boutros et al., CVPR 2023): iResNet с головой качества ``qs``;
  выравнивание ArcFace 112×112, RGB, (x/255 − 0.5)/0.5. Шкалы 0–100 у авторов нет:
  сырое ``qs`` переводится той же сигмоидой с параметрами, подобранными по
  совпадению распределений с MagFace на живых данных (MODELS.md).

Веса CR-FIQA — pickle PyTorch: только ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .base import FaceContext, Prediction
from .faces import similarity_lstsq

# опорные точки OFIQ (кадр 616×616): глаз и угол рта слева на снимке — первые
_OFIQ_REF = np.array([[251, 272], [364, 272], [308, 336], [262, 402], [355, 402]], dtype=np.float32)


def ofiq_scale(x: float, x0: float, w: float) -> float:
    """Сигмоида OFIQ: сырое значение → 0–100."""
    z = (x0 - x) / w
    if z > 50:
        return 0.0
    return 100.0 / (1.0 + math.exp(z))


def _points(ctx: FaceContext) -> Optional[np.ndarray]:
    lm = ctx.detection.landmarks
    if lm is None:
        return None
    points = np.asarray(lm, dtype=np.float32).reshape(-1, 2)
    if points.shape != (5, 2) or not np.all(np.isfinite(points)):
        return None
    return points


def ofiq_crop(ctx: FaceContext) -> Optional[np.ndarray]:
    """Кроп 112×112 (BGR) ровно как у OFIQ перед MagFace."""
    key = "ofiq:magface112"
    if key not in ctx._cache:
        points = _points(ctx)
        crop = None
        if points is not None:
            matrix = similarity_lstsq(points, _OFIQ_REF)
            if matrix is not None:
                aligned = cv2.warpAffine(ctx.bgr, matrix, (616, 616))
                small = cv2.resize(aligned, (192, 192))
                crop = small[33:192 - 47, 40:192 - 40]
        ctx._cache[key] = crop
    return ctx._cache[key]


def arcface_crop(ctx: FaceContext) -> Optional[np.ndarray]:
    """Кроп ArcFace 112×112 подобием по наименьшим квадратам (как InsightFace/skimage)."""
    from .faces import ARCFACE_TEMPLATE

    key = "align:arcface112:lstsq"
    if key not in ctx._cache:
        points = _points(ctx)
        matrix = None if points is None else similarity_lstsq(points, ARCFACE_TEMPLATE)
        ctx._cache[key] = None if matrix is None else cv2.warpAffine(ctx.bgr, matrix, (112, 112))
    return ctx._cache[key]


def _no_landmarks(attrs: tuple[str, ...]) -> list[Prediction]:
    return [Prediction(a, null_reason="no_landmarks") for a in attrs]


class MagFaceQuality:
    """MagFace iResNet50 из OFIQ: норма эмбеддинга = качество."""

    name = "magface"
    version = "ofiq/magface_iresnet50_norm/uqs-23-2.6/lstsq"
    attributes = ("face_quality", "face_quality_native")
    X0, W = 23.0, 2.6  # параметры сигмоиды OFIQ (ofiq_config.jaxn)

    def __init__(self, model_path: str):
        import onnxruntime as ort

        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        crop = ofiq_crop(ctx)
        if crop is None:
            return _no_landmarks(self.attributes)
        blob = (crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        raw = float(np.asarray(self._session.run(None, {self._input: blob})[0]).reshape(-1)[0])
        return [Prediction.numeric("face_quality", round(ofiq_scale(raw, self.X0, self.W)), 0.8),
                Prediction.numeric("face_quality_native", raw, 1.0)]


class CrFiqa:
    """CR-FIQA: iResNet50 (S, CASIA-WebFace) или iResNet100 (L, MS1MV2)."""

    attributes = ("face_quality", "face_quality_native")
    # сырое qs → шкала OFIQ: линейная подгонка квантилей 10–90 % к сырому MagFace на тех же
    # лицах и пересчёт сигмоиды OFIQ (x0 = 23, w = 2.6). 57 лиц Википедии; корреляция
    # с MagFace: S — 0.54, L — 0.73
    SCALE = {"crfiqa_s": (2.29, 0.24), "crfiqa_l": (2.39, 0.29)}

    def __init__(self, name: str, model_path: str):
        import torch

        depth = {"crfiqa_s": 50, "crfiqa_l": 100}[name]
        self.name = name
        x0, w = self.SCALE[name]
        self.version = f"cr-fiqa/iresnet{depth}/qs-{x0}-{w}/lstsq"
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        net = iresnet(depth)
        net.load_state_dict(state, strict=True)
        net.eval()
        self._torch = torch
        self._net = net

    def predict(self, ctx: FaceContext) -> list[Prediction]:
        crop = arcface_crop(ctx)
        if crop is None:
            return _no_landmarks(self.attributes)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((rgb / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        with self._torch.no_grad():
            _, qs = self._net(self._torch.from_numpy(np.ascontiguousarray(x)))
        raw = float(qs.reshape(-1)[0])
        x0, w = self.SCALE[self.name]
        return [Prediction.numeric("face_quality", round(ofiq_scale(raw, x0, w)), 0.7),
                Prediction.numeric("face_quality_native", raw, 1.0)]


def iresnet(depth: int):
    """iResNet с головой качества — как ``backbones/iresnet.py`` CR-FIQA (без SE)."""
    from torch import nn

    layers = {50: (3, 4, 14, 3), 100: (3, 13, 30, 3)}[depth]

    class Block(nn.Module):
        def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
            super().__init__()
            self.bn1 = nn.BatchNorm2d(inplanes, eps=1e-05)
            self.conv1 = nn.Conv2d(inplanes, planes, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes, eps=1e-05)
            self.prelu = nn.PReLU(planes)
            self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(planes, eps=1e-05)
            self.downsample = downsample

        def forward(self, x):
            out = self.bn3(self.conv2(self.prelu(self.bn2(self.conv1(self.bn1(x))))))
            return out + (self.downsample(x) if self.downsample is not None else x)

    class IResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(64, eps=1e-05)
            self.prelu = nn.PReLU(64)
            self.layer1 = self._layer(64, layers[0])
            self.layer2 = self._layer(128, layers[1])
            self.layer3 = self._layer(256, layers[2])
            self.layer4 = self._layer(512, layers[3])
            self.bn2 = nn.BatchNorm2d(512, eps=1e-05)
            self.dropout = nn.Dropout(p=0)
            self.fc = nn.Linear(512 * 7 * 7, 512)
            self.features = nn.BatchNorm1d(512, eps=1e-05)
            self.qs = nn.Linear(512, 1)

        def _layer(self, planes: int, blocks: int):
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, 2, bias=False),
                                 nn.BatchNorm2d(planes, eps=1e-05))
            seq = [Block(self.inplanes, planes, 2, down)]
            self.inplanes = planes
            seq += [Block(planes, planes) for _ in range(1, blocks)]
            return nn.Sequential(*seq)

        def forward(self, x):
            x = self.prelu(self.bn1(self.conv1(x)))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            x = self.dropout(self.bn2(x).flatten(1))
            x = self.features(self.fc(x))
            return x, self.qs(x)

    return IResNet()
