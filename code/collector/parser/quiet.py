"""Тишина нативного stderr на время создания моделей MediaPipe (служебные W0000-строки).

MediaPipe/TFLite при создании графа пишут прямо в поток ошибок процесса («Sets FaceBlendshapesGraph
acceleration to xnnpack by default», «Feedback manager requires a model with a single signature…») —
ни glog-, ни absl-переменные окружения их не глушат. На время создания поток ошибок (fd 2)
перенаправляется в /dev/null; создание занимает доли секунды, замок не даёт двум потокам
перепутать дескрипторы. Ошибки самого создания (исключения Python) не теряются.
"""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

_LOCK = threading.Lock()


@contextmanager
def quiet_native_stderr() -> Iterator[None]:
    if os.environ.get("PHOTO_PARSER_VERBOSE_NATIVE") == "1":
        yield
        return
    with _LOCK:
        try:
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            saved = os.dup(2)
            devnull = os.open(os.devnull, os.O_WRONLY)
        except OSError:
            yield
            return
        try:
            os.dup2(devnull, 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(devnull)
