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
