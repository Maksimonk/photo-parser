"""Поддельные оценщики позы для тестов: отвечают тем, что им задали."""

from __future__ import annotations

from parser.analysis.pose.backends.base import PoseBackend, PoseFailure

ANSWERS: dict[str, tuple] = {}  # имя оценщика → (yaw, pitch, roll, confidence) или исключение
LOADS: dict[str, int] = {}


class Fake(PoseBackend):
    family = "heuristic"
    version = "fake-1"

    def _load(self) -> None:
        LOADS[self.name] = LOADS.get(self.name, 0) + 1

    def _predict(self, inp):
        answer = ANSWERS.get(self.name)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            raise PoseFailure("no_pose")
        return answer


class FakeA(Fake):
    name = "fake_a"


class FakeB(Fake):
    name = "fake_b"


class FakeC(Fake):
    name = "fake_c"


BY_SCORE: dict[float, tuple] = {}  # уверенность детектора лица → ответ (для прогонов анализа)


class FakeByScore(Fake):
    """Отвечает по уверенности детектора: разным лицам — разные позы."""

    name = "fake_score"

    def _predict(self, inp):
        answer = BY_SCORE.get(round(float(inp.det_score), 2))
        if answer is None:
            raise PoseFailure("no_pose")
        return answer


class FakeLeftBright(Fake):
    """Смотрит на картинку: левая половина светлее — «поворот» 20°, иначе анфас (для проверок по отражению)."""

    name = "fake_lb"

    def _predict(self, inp):
        w = inp.bgr.shape[1]
        left, right = float(inp.bgr[:, : w // 2].mean()), float(inp.bgr[:, w // 2:].mean())
        return (20.0 if left > right else 0.0), 0.0, 0.0, 0.9


class FakeNoting(Fake):
    """Как ``Fake``, но записывает, что видел (кадр и 5 точек) — для разбора позы во вкладке «Фото»."""

    name = "fake_note"

    def _predict(self, inp):
        x, y, w, h = inp.box
        inp.note(crop=[int(x), int(y), int(x + w), int(y + h)], crop_text="рамка лица",
                 points=[[float(px), float(py)] for px, py in inp.landmarks5], points_kind="5")
        return super()._predict(inp)
