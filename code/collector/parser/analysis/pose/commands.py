"""Команды ``python -m scraper pose …``: замер, автовыбор, итоговый отчёт, текущий выбор.

* ``pose bench [--split val|test] [--backends a,b]`` — таблица метрик оценщиков;
* ``pose select`` — замер на валидации, выбор, запись ``configs/pose_selected.yaml``;
* ``pose report`` — отложенный тест: выбранный вариант, все оценщики и ансамбли
  выбора (метрики только для отчёта, на тесте ничего не подбирается);
* ``pose show`` — что выбрано сейчас и как будет работать фильтр.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Callable, Optional, Sequence


def register(subparsers) -> None:
    pose = subparsers.add_parser(
        "pose", help="поза головы: замер оценщиков, автовыбор лучшего, отчёт",
        description="Фильтр «анфас» (конус вокруг оси камеры): оценщики позы, ансамбли и выбор лучшего "
                    "по размеченному набору AFLW2000-3D (валидация / отложенный тест).")
    sub = pose.add_subparsers(dest="pose_command", required=True)
    for name, help_text in (("bench", "метрики каждого оценщика на наборе"),
                            ("select", "замер на валидации и выбор → configs/pose_selected.yaml"),
                            ("report", "итог на отложенном тесте (только для отчёта)"),
                            ("show", "текущий выбор и настройки фильтра")):
        p = sub.add_parser(name, help=help_text)
        if name != "show":
            p.add_argument("--backends", default=None, help="через запятую (по умолчанию все)")
            p.add_argument("--limit", type=int, default=None, help="не больше N лиц (для быстрой проверки)")
            p.add_argument("--json", action="store_true")
        if name == "bench":
            p.add_argument("--split", choices=("val", "test"), default="val")
        if name == "report":
            p.add_argument("--out", default=None, help="куда записать markdown-отчёт")
        p.set_defaults(func=cmd_pose)


def _table(rows: Sequence[dict], cols: Sequence[str]) -> str:
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return "—" if not math.isfinite(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)

    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows])


COLS = ("name", "score", "f_beta_w", "f_beta", "f1", "precision", "recall", "fp_severe", "uncertain", "failures",
        "mae_yaw", "mae_pitch", "mae_roll", "mae_cone", "ms")


def _prepare(args, split: str, log: Callable[[str], None]):
    from . import backends
    from .benchmark import Detector, detect_samples, find_aflw2000, load_aflw2000, run_backend

    folder = find_aflw2000()
    if folder is None:
        raise SystemExit("[!] нет набора AFLW2000-3D: распакуйте AFLW2000-3D.zip в "
                         "<.cache>/pose_gt/aflw2000/ (см. README, раздел «Поза головы»)")
    samples = [s for s in load_aflw2000(folder) if s.split == split]
    if args.limit:
        samples = samples[: args.limit]
    names = [n.strip() for n in args.backends.split(",")] if args.backends else backends.names()
    detector = Detector(log=log)
    faces = detect_samples(samples, "aflw2000", detector, log=log)
    records = {n: run_backend(n, samples, faces, "aflw2000", detector.tag, log=log) for n in names}
    fallback = sum(1 for f in faces.values() if f.fallback)
    log(f"[*] поза: {split}: лиц {len(samples)}, детектор не нашёл {fallback} (рамка из разметки)")
    return samples, records, faces


def cmd_pose(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from ..config import load_config
    from .cone import ConeRules
    from .selector import Objective, read_selection, select, to_document, write_selection

    cfg = load_config(warn=lambda m: out(f"[!] {m}"))
    rules = ConeRules(cfg.pose_max_cone, cfg.pose_max_roll)
    if args.pose_command == "show":
        return _show(cfg, out)
    sel = read_selection() or {}
    objective = Objective.from_dict(sel.get("objective"))
    if args.pose_command == "bench":
        samples, records, _ = _prepare(args, args.split, out)
        if args.split == "test":
            out("[*] отложенный тест: только для отчёта — по этим цифрам ничего не подбирайте")
        result = select(samples, records, rules=rules, objective=objective, log=lambda _m: None) \
            if args.split == "val" else None
        rows = _single_rows(samples, records, rules, objective, sel if args.split == "test" else None, result)
        out(json.dumps(rows, ensure_ascii=False, indent=1) if args.json else _table(rows, COLS))
        return 0
    if args.pose_command == "select":
        samples, records, faces = _prepare(args, "val", out)
        result = select(samples, records, rules=rules, objective=objective, log=out)
        doc = to_document(result, rules=rules, objective=objective, dataset={
            "name": "AFLW2000-3D", "split": "val", "faces": len(samples),
            "detector_misses": sum(1 for s in samples if faces[s.sample_id].fallback)})
        path = write_selection(doc)
        out(_table(doc["ranking"][:15], COLS))
        out(f"[+] записано: {path}")
        return 0
    if args.pose_command == "report":
        return _report(args, cfg, rules, objective, sel, out)
    return 2


def _single_rows(samples, records, rules, objective, selection: Optional[dict], result) -> list[dict]:
    from .benchmark import evaluate
    from .selector import Candidate
    from .types import Convention

    conventions = {}
    if result is not None:
        conventions = result.conventions
    elif selection:
        conventions = {k: Convention.from_dict(v) for k, v in (selection.get("conventions") or {}).items()}
    rows = []
    for name, recs in records.items():
        conv = conventions.get(name, Convention())
        ests = [recs[s.sample_id].estimate(conv) for s in samples]
        m = evaluate(samples, ests, rules, beta=objective.beta)
        rows.append(Candidate(name, "single", name, None, rules, m, objective.score(m)).row())
    rows.sort(key=lambda r: -r["score"])
    return rows


def _report(args, cfg, rules, objective, sel: dict, out) -> int:
    """Отложенный тест: выбранный вариант (как в файле выбора) + каждый оценщик (его соглашение из выбора)."""
    from dataclasses import replace

    from .benchmark import evaluate
    from .ensemble import EnsembleSpec, combine
    from .selector import Candidate
    from .types import Convention

    if not sel:
        out("[!] выбора нет: сначала python -m scraper pose select")
        return 1
    samples, records, faces = _prepare(args, "test", out)
    conv = {k: Convention.from_dict(v) for k, v in (sel.get("conventions") or {}).items()}
    est = {n: [r[s.sample_id].estimate(conv.get(n, Convention())) for s in samples] for n, r in records.items()}
    rows = _single_rows(samples, records, rules, objective, sel, None)
    choice = sel["choice"]
    crules = replace(rules, margin=float(choice["rules"].get("margin") or 0.0),
                     max_spread=choice["rules"].get("max_spread"))
    if choice["kind"] == "single":
        chosen = est[choice["backend"]]
    else:
        spec = EnsembleSpec.from_dict(choice["ensemble"])
        chosen = [combine(spec, {n: est[n][i] for n in spec.members if n in est}) for i in range(len(samples))]
    m = evaluate(samples, chosen, crules, beta=objective.beta)
    best = Candidate(f"ВЫБРАН: {choice['name']}", choice["kind"], None, None, crules, m, objective.score(m)).row()
    text = [f"Отложенный тест AFLW2000-3D: лиц {len(samples)}, детектор не нашёл "
            f"{sum(1 for s in samples if faces[s.sample_id].fallback)}; конус ≤ {rules.max_cone:g}°",
            "", _table([best] + rows, COLS)]
    report = "\n".join(text)
    out(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        out(f"[+] записано: {args.out}")
    return 0


def _show(cfg, out) -> int:
    from .runtime import PoseFilter
    from .selector import read_selection, selection_path

    sel = read_selection()
    f = PoseFilter.from_config(cfg, selection=sel or {}, log=lambda _m: None)
    out(f"Фильтр позы: {'включён' if cfg.pose_filter else 'выключен'} · конус ≤ {f.rules.max_cone:g}° · "
        f"наклон ≤ {f.rules.max_roll if f.rules.max_roll is not None else '—'}° · полоса ±{f.rules.margin:g}° · "
        f"расхождение ≤ {f.rules.max_spread if f.rules.max_spread is not None else '—'}°")
    out(f"Источник: {f.source}")
    out(f"Оценщики: {', '.join(f.primary) or '—'}; запасные: {', '.join(f.fallback_order) or '—'}")
    if sel:
        out(f"Файл выбора: {selection_path()} ({sel.get('created')}, {sel.get('dataset', {}).get('name')})")
        out(_table(sel.get("ranking", [])[:10], COLS))
    return 0
