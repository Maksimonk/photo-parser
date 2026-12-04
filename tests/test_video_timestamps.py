"""Ревью 4.12 п. 10: время кадра видео — по метке кадра, а не номер / fps (переменная частота кадров)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from parser.analysis.pipeline import _frame_ms  # noqa: E402


class FakeCapture:
    def __init__(self, pos):
        self.pos = pos

    def get(self, prop):
        assert prop == cv2.CAP_PROP_POS_MSEC
        return self.pos


def test_frame_time_prefers_the_frame_timestamp():
    assert _frame_ms(FakeCapture(1234.4), 10, 25.0) == 1234  # метка кадра
    assert _frame_ms(FakeCapture(0.0), 10, 25.0) == 400  # метки нет — номер / fps


def test_frame_times_of_a_real_video_grow_and_match_on_second_read(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("нет кодека MJPG в этой сборке OpenCV")
    for i in range(6):
        writer.write(np.full((48, 64, 3), i * 30, np.uint8))
    writer.release()

    def times():
        cap = cv2.VideoCapture(path)
        out, index = [], 0
        while cap.grab():
            out.append(_frame_ms(cap, index, 10.0))
            index += 1
        cap.release()
        return out

    first = times()
    assert len(first) == 6 and first == sorted(first) and len(set(first)) == 6
    assert first == times()  # второе чтение (сохранение кадров) находит те же времена
    assert first[-1] == pytest.approx(500, abs=100)
