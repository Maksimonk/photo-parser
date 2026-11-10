"""Замер единогласия оценщиков позы (D-062): ``python -m scraper pose unanimity``.

Выбранный ансамбль (``configs/pose_selected.yaml``) решает большинством: итог — средний по конусу
участник. Единогласие добавляет условие: каждый ответивший участник видит конус ≤ порога решения +
запас; иначе «поворот неясен» — отказ без вопроса человеку. Замер — по сохранённым ответам оценщиков
(кэш ``pose_bench``; модели запускаются, только если ответов нет): запас выбирается на валидации
AFLW2000-3D, проверка — отложенный тест AFLW2000-3D и независимый BIWI (там «ноль» разметки
сдвигается так же, как в ``pose report``).

Ошибка среди принятых — лицо с истинным конусом больше порога + допуск (15° + 3°: граница
примерная, как во всём фильтре); полнота — доля настоящих анфасов (конус ≤ 15°), которые прошли.
Правило выбора: самый мягкий запас, при котором ошибок на валидации хотя бы вдвое меньше, чем у
большинства (курс владельца: «только заведомо годные, можно немного пожертвовать количеством»).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Callable, Optional

from .cone import KEEP, ConeRules, decide

SLACKS = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
ERROR_GAIN = 0.5  # ошибок на валидации — не больше этой доли от решения большинством


def _rows(dataset: str, split: str, log: Callable[[str], None]) -> list[dict]:
    from .commands import _prepare, align_signs, frame_offset
    from .ensemble import EnsembleSpec, combine
    from .mirror import merge, unmirror
    from .selector import read_selection
    from .types import Convention

    sel = read_selection() or {}
    choice = sel.get("choice") or {}
    if not choice.get("ensemble"):
        raise SystemExit("[!] выбран не ансамбль: единогласию не из кого состоять (python -m scraper pose select)")
    spec = EnsembleSpec.from_dict(choice["ensemble"])
    conv = {k: Convention.from_dict(v) for k, v in (sel.get("conventions") or {}).items()}
    args = argparse.Namespace(limit=None, backends=",".join(spec.members))
    samples, records, _faces, mirrors = _prepare(args, split, log, mirror=bool(choice.get("mirror")), dataset=dataset)

    def ests(recs: dict, name: str) -> list:
        return [recs[s.sample_id].estimate(conv.get(name, Convention())) for s in samples]

    est = {n: ests(r, n) for n, r in records.items()}
    if mirrors:
        est = {n: [merge(d, unmirror(m)) for d, m in zip(e, ests(mirrors[n], n), strict=True)] for n, e in est.items()}
    final = [combine(spec, {n: est[n][i] for n in spec.members}) for i in range(len(samples))]
    if dataset == "biwi":
        align_signs(samples, final)
        off_y, off_p = frame_offset(samples, {n: ests(r, n) for n, r in records.items()})
        for s in samples:
            s.yaw, s.pitch = s.yaw + off_y, s.pitch + off_p
    return [{"gt": s.cone, "final": final[i], "members": [est[n][i].cone for n in spec.members if est[n][i].ok]}
            for i, s in enumerate(samples)]


def measure(rows: list[dict], rules: ConeRules, tolerance: float) -> dict:
    """Принято, полнота, ошибок среди принятых (истинный конус > порога + допуска)."""
    accepted = [r for r in rows if r["final"].ok and decide(
        r["final"].yaw, r["final"].pitch, None, replace(rules, max_roll=None), spread=r["final"].spread,
        member_cones=r["members"]).decision == KEEP]
    positives = sum(r["gt"] <= rules.max_cone for r in rows)
    wrong = sum(r["gt"] > rules.max_cone + tolerance for r in accepted)
    return {"faces": len(rows), "accepted": len(accepted),
            "recall": sum(r["gt"] <= rules.max_cone for r in accepted) / positives if positives else 0.0,
            "errors": wrong, "error_rate": wrong / len(accepted) if accepted else 0.0}


def run(cfg, *, log: Callable[[str], None] = print) -> dict:
    from .selector import read_selection

    shift = cfg.pose_shift if cfg.pose_shift is not None else float(
        (((read_selection() or {}).get("choice") or {}).get("rules") or {}).get("shift") or 0.0)
    base = ConeRules(cfg.pose_max_cone, None, shift=shift)
    parts = {"AFLW2000-3D валидация (выбор)": ("aflw2000", "val"), "AFLW2000-3D тест": ("aflw2000", "test")}
    from .benchmark import find_biwi

    if find_biwi() is not None:
        parts["BIWI (независимый тест)"] = ("biwi", "test")
    data = {name: _rows(ds, split, log) for name, (ds, split) in parts.items()}
    variants: dict[str, Optional[ConeRules]] = {"большинство (до D-062)": base}
    variants.update({f"единогласие, запас {s:+g}°": replace(base, unanimous=True, unanimous_slack=s) for s in SLACKS})
    table = {v: {p: measure(rows, r, cfg.pose_tolerance) for p, rows in data.items()} for v, r in variants.items()}
    val = next(iter(parts))
    limit = table["большинство (до D-062)"][val]["error_rate"] * ERROR_GAIN
    ok = [s for s in SLACKS if table[f"единогласие, запас {s:+g}°"][val]["error_rate"] <= limit]
    chosen = max(ok) if ok else None
    return {"table": table, "chosen_slack": chosen, "threshold": base.threshold, "tolerance": cfg.pose_tolerance}


def report(result: dict) -> str:
    lines = [f"Единогласие оценщиков позы: порог решения {result['threshold']:g}°, ошибка — истинный конус "
             f"больше 15° + {result['tolerance']:g}° среди принятых", ""]
    for variant, parts in result["table"].items():
        cells = [f"{p}: принято {m['accepted']}/{m['faces']}, полнота {m['recall']:.3f}, ошибок {m['errors']} "
                 f"({m['error_rate']:.1%})" for p, m in parts.items()]
        lines.append(f"- {variant}: " + "; ".join(cells))
    chosen = result["chosen_slack"]
    lines += ["", "Выбор по валидации (ошибок вдвое меньше, чем у большинства; из таких — самый мягкий): "
              + (f"запас {chosen:+g}° (настройка pose_unanimous_slack)" if chosen is not None else "нет")]
    return "\n".join(lines)
