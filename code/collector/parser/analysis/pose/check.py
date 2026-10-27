"""Проверка фильтра позы на ваших фото без разметки: устойчивость и согласие оценщиков.

Разметки нет, но есть свойства, которые обязан соблюдать любой честный оценщик:

* отражение лица по горизонтали — тот же конус (поворот меняет знак, величина — нет);
* поворот кадра вокруг центра лица на ±``ROTATE``° (наклон головы) — тот же конус:
  наклон в плоскости кадра не меняет направление лица относительно оси камеры;
* оценщики разных семейств на одном лице — близкие ответы.

По каждому оценщику — доля ответов, расхождение конуса по отражению и повороту кадра
(медиана и 90-й процентиль, градусы) и отличие от медианы остальных. По фильтру
целиком (как он настроен для анализа) — доля лиц, у которых решение «анфас / нет»
меняется от отражения или поворота кадра: чем она меньше, тем надёжнее фильтр на ваших
фото; и сколько лиц у самой границы конуса. При повороте кадра наклон головы (roll)
меняется законно, поэтому сравнивается только решение по конусу. Лица — те, судьбу которых
решает поза (годные и отклонённые фильтром позы). База открывается только для чтения.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

from .cone import KEEP, decide, resolve
from .mirror import unmirror
from .real import BORDER, ROTATE, Face, views_of
from .types import PoseEstimate, PoseInput


@dataclass
class BackendStats:
    name: str
    answered: int = 0
    total: int = 0
    mirror_gap: list = field(default_factory=list)  # |Δконус| прямой ↔ отражение
    rotate_gap: list = field(default_factory=list)  # |Δконус| прямой ↔ повёрнутый кадр
    others_gap: list = field(default_factory=list)  # |конус − медиана остальных|
    ms: list = field(default_factory=list)

    def row(self) -> dict:
        def q(values, p):
            return round(float(np.percentile(values, p)), 1) if values else None

        return {"name": self.name, "answered": f"{self.answered}/{self.total}",
                "mirror_med": q(self.mirror_gap, 50), "mirror_p90": q(self.mirror_gap, 90),
                "rotate_med": q(self.rotate_gap, 50), "rotate_p90": q(self.rotate_gap, 90),
                "others_med": q(self.others_gap, 50), "others_p90": q(self.others_gap, 90),
                "ms": round(float(np.mean(self.ms)), 1) if self.ms else None}


def run_check(flt, faces: Sequence[Face], backend_names: Sequence[str], *,
              log: Callable[[str], None] = print) -> dict:
    """Прогон: по каждому лицу — оценщики (прямо, по отражению, поворот ±ROTATE) и фильтр целиком."""
    from ..decode import DecodeError, MissingFileError, load_bgr

    stats = {n: BackendStats(n) for n in backend_names}
    decisions = {"faces": 0, "keep": 0, "flip_mirror": 0, "flip_rotate": 0, "flip_far": 0, "border": 0,
                 "unreadable": 0}
    threshold = flt.rules.threshold
    cone_rules = replace(flt.rules, max_roll=None)

    def cone_keep(out) -> bool:
        f = out.final
        if not f.ok:
            return False
        d = decide(f.yaw, f.pitch, None, cone_rules, spread=f.spread, guard_cone=f.guard_cone)
        return resolve(d, flt.uncertain).decision == KEEP

    for i, face in enumerate(faces, 1):
        try:
            bgr = load_bgr(face.path)
        except (DecodeError, MissingFileError, OSError):
            decisions["unreadable"] += 1
            continue
        inp = PoseInput(bgr, face.box, face.landmarks5, face.score)
        views = views_of(inp)
        cones: dict[str, dict[str, Optional[float]]] = {}
        for name in backend_names:
            backend = flt._backend(name)
            got: dict[str, PoseEstimate] = {v: backend.estimate(x) for v, x in views.items()}
            got["mirror"] = unmirror(got["mirror"])
            s = stats[name]
            s.total += 1
            direct = got["direct"]
            cones[name] = {v: (e.cone if e.ok else None) for v, e in got.items()}
            if not direct.ok:
                continue
            s.answered += 1
            s.ms.append(direct.runtime_ms)
            if got["mirror"].ok:
                s.mirror_gap.append(abs(got["mirror"].cone - direct.cone))
            for v in ("rot+", "rot-"):
                if got[v].ok:
                    s.rotate_gap.append(abs(got[v].cone - direct.cone))
        for name in backend_names:
            mine = cones[name]["direct"]
            others = [c["direct"] for n, c in cones.items() if n != name and c["direct"] is not None]
            if mine is not None and others:
                stats[name].others_gap.append(abs(mine - float(np.median(others))))
        # фильтр целиком: решение на каждом виде (смены — по конусу: наклон при повороте кадра
        # меняется законно)
        outs = {v: flt.evaluate(x) for v, x in views.items()}
        keep = {v: cone_keep(o) for v, o in outs.items()}
        decisions["faces"] += 1
        decisions["keep"] += int(outs["direct"].decision.decision == KEEP)
        flip_mirror = keep["mirror"] != keep["direct"]
        flip_rotate = keep["rot+"] != keep["direct"] or keep["rot-"] != keep["direct"]
        decisions["flip_mirror"] += int(flip_mirror)
        decisions["flip_rotate"] += int(flip_rotate)
        final = outs["direct"].final
        near = final.ok and abs(final.cone - threshold) <= BORDER
        decisions["border"] += int(near)
        decisions["flip_far"] += int((flip_mirror or flip_rotate) and not near)
        if i % 50 == 0:
            log(f"[*] поза: проверено {i}/{len(faces)} лиц")
    return {"backends": [stats[n].row() for n in backend_names], "filter": decisions,
            "filter_name": flt.name + (" +отражение" if flt.mirror else ""), "threshold": threshold}


def report(result: dict) -> str:
    from .commands import _table

    d = result["filter"]
    n = max(1, d["faces"])
    lines = [
        f"Фильтр: {result['filter_name']}, порог решения {result['threshold']:g}°; лиц {d['faces']}"
        + (f" (не прочитано {d['unreadable']})" if d["unreadable"] else ""),
        f"* принято «анфас»: {d['keep']} ({d['keep'] / n:.0%})",
        f"* решение меняется от отражения: {d['flip_mirror']} ({d['flip_mirror'] / n:.1%})",
        f"* решение меняется от поворота кадра на ±{ROTATE:g}°: {d['flip_rotate']} ({d['flip_rotate'] / n:.1%})",
        f"* у самой границы (±{BORDER:g}° от порога): {d['border']} ({d['border'] / n:.0%}); смен решения "
        f"не у границы (настоящая неустойчивость): {d['flip_far']} ({d['flip_far'] / n:.1%})",
        "",
        "Оценщики: расхождение конуса, градусы (медиана / 90-й процентиль) — с отражением, с поворотом "
        "кадра и с медианой остальных оценщиков",
        "",
        _table(result["backends"], ("name", "answered", "mirror_med", "mirror_p90", "rotate_med", "rotate_p90",
                                    "others_med", "others_p90", "ms")),
    ]
    return "\n".join(lines)
