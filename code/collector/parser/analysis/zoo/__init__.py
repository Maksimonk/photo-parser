"""Зоопарк моделей: по несколько независимых моделей на каждую задачу.

Общие интерфейсы (протоколы):

* ``FaceDetector`` (``detectors.py``) — ``detect(bgr) -> list[Detection]``;
* ``FaceEmbedder`` (``embedders.py``) — ``embed(bgr, detection) -> вектор``;
* :class:`AttributeModel` — ``predict(ctx) -> list[Prediction]``: поза, глаза,
  рот, выражение, пол/возраст, очки, головной убор, видимость лица и т. д.

Модели регистрируются в :mod:`.registry` (задача, профиль скорости, нужные
веса); включаются/выключаются конфигом. Любая модель, которой нет на диске
или чья библиотека не установлена, просто пропускается — ансамбль работает с
тем, что есть (минимум одна модель на задачу; одиночная помечается в LABELS.md).
"""

from .base import AttributeModel, FaceContext, Prediction

__all__ = ["AttributeModel", "FaceContext", "Prediction"]
