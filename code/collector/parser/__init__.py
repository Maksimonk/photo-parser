"""photo-parser: capture all image network responses from a page."""

import os as _os

# Служебные предупреждения C++-части MediaPipe / TFLite («Sets FaceBlendshapesGraph acceleration…»,
# «Feedback manager requires a model…») — шум в журнале, на работу не влияют. Уровень задаётся до
# первого импорта mediapipe; явная настройка в окружении сильнее.
_os.environ.setdefault("GLOG_minloglevel", "2")
_os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
