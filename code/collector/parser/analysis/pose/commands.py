"""Команды ``python -m scraper pose …``: замер, автовыбор, итоговый отчёт, текущий выбор.

* ``pose bench [--split val|test] [--backends a,b]`` — таблица метрик оценщиков;
* ``pose select`` — замер на валидации, выбор, запись ``configs/pose_selected.yaml``; если
  есть база анализа — с проверкой на ваших фото без разметки (``--no-real`` — без неё);
* ``pose report`` — отложенный тест AFLW2000-3D и независимый тест BIWI: выбранный вариант
  и все оценщики (метрики только для отчёта, на тестах ничего не подбирается);
* ``pose check`` — проверка на ваших фото без разметки: меняется ли решение от отражения
  и поворота кадра, насколько оценщики согласны (база — только чтение);
* ``pose show`` — что выбрано сейчас и как будет работать фильтр;
* ``pose unanimity`` — единогласие оценщиков (D-062): запас на валидации AFLW2000-3D, проверка
  на отложенном тесте и BIWI (по сохранённым ответам оценщиков).
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
                            ("check", "проверка на ваших фото без разметки: устойчивость решения и согласие"),
                            ("unanimity", "единогласие оценщиков (D-062): запас на валидации, проверка на тестах"),
                            ("show", "текущий выбор и настройки фильтра")):
        p = sub.add_parser(name, help=help_text)
        if name != "show":
            p.add_argument("--backends", default=None,
                           help="через запятую (по умолчанию все; у check — оценщики фильтра, all — все)")
            p.add_argument("--limit", type=int, default=None, help="не больше N лиц (для быстрой проверки)")
            p.add_argument("--json", action="store_true")
        if name == "bench":
            p.add_argument("--split", choices=("val", "test"), default="val")
        if name in ("bench", "report"):
            p.add_argument("--dataset", choices=("aflw2000", "biwi", "all"), default="aflw2000" if name == "bench"
                           else "all", help="набор: AFLW2000-3D, BIWI (только тест) или оба")
        if name == "select":
            p.add_argument("--no-real", action="store_true",
                           help="не смотреть на ваши фото (только AFLW2000-3D)")
            p.add_argument("--real-limit", type=int, default=None,
                           help="ваших лиц для проверки устойчивости (по умолчанию 500)")
        if name in ("report", "check"):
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


COLS = ("name", "score", "f_beta_w", "f_beta", "f1", "precision", "recall", "fp", "fp_severe", "near", "uncertain",
        "failures", "mae_yaw", "mae_pitch", "mae_roll", "mae_cone", "ms")


def objective_from(cfg):
    """Цель выбора из настроек: допуск у порога; «не уверен» → отказ — штрафа за uncertain нет."""
    from .cone import UNCERTAIN_REJECT
    from .selector import Objective

    reject = getattr(cfg, "pose_uncertain", UNCERTAIN_REJECT) == UNCERTAIN_REJECT
    return Objective(uncertain_penalty=0.0 if reject else 0.2, tolerance=float(cfg.pose_tolerance))


def grid_from(cfg) -> dict:
    """Перебор правил: при отказе «не уверен» полоса у порога равна сдвигу вниз — перебираются сдвиги;
    при вопросе человеку — полосы (как раньше)."""
    from .cone import UNCERTAIN_REJECT

    if getattr(cfg, "pose_uncertain", UNCERTAIN_REJECT) == UNCERTAIN_REJECT:
        return {"margins": (0.0,), "shifts": (-3.0, -1.5, 0.0, 1.5, 3.0)}
    return {"margins": (0.0, 1.5, 3.0), "shifts": (0.0,)}


def _prepare(args, split: str, log: Callable[[str], None], *, mirror: bool = False, dataset: str = "aflw2000"):
    from . import backends
    from .benchmark import Detector, detect_samples, find_aflw2000, find_biwi, load_aflw2000, load_biwi, run_backend

    if dataset == "biwi":
        folder = find_biwi()
        if folder is None:
            raise SystemExit("[!] нет набора BIWI: python -m scraper datasets download biwi")
        samples = load_biwi(folder)  # весь набор — тест
    else:
        folder = find_aflw2000()
        if folder is None:
            raise SystemExit("[!] нет набора AFLW2000-3D: python -m scraper datasets download aflw2000")
        samples = [s for s in load_aflw2000(folder) if s.split == split]
    if args.limit:
        samples = samples[: args.limit]
    names = [n.strip() for n in args.backends.split(",")] if args.backends else backends.names()
    detector = Detector(log=log)
    faces = detect_samples(samples, dataset, detector, log=log)
    records = {n: run_backend(n, samples, faces, dataset, detector.tag, log=log) for n in names}
    mirrors = {n: run_backend(n, samples, faces, dataset, detector.tag, mirror=True, log=log)
               for n in names} if mirror else None
    fallback = sum(1 for f in faces.values() if f.fallback)
    log(f"[*] поза: {dataset} {split}: лиц {len(samples)}, детектор не нашёл {fallback} (рамка из разметки)")
    return samples, records, faces, mirrors


def cmd_pose(args: argparse.Namespace, *, out: Callable[[str], None] = print) -> int:
    from ..config import load_config
    from .cone import ConeRules
    from .selector import Objective, read_selection, select, to_document, write_selection

    cfg = load_config(warn=lambda m: out(f"[!] {m}"))
    rules = ConeRules(cfg.pose_max_cone, cfg.pose_max_roll)
    if args.pose_command == "show":
        return _show(cfg, out)
    if args.pose_command == "check":
        return _check(args, cfg, out)
    if args.pose_command == "unanimity":
        from . import unanimity

        result = unanimity.run(cfg, log=out)
        out(json.dumps(result, ensure_ascii=False, indent=1) if args.json else unanimity.report(result))
        return 0
    sel = read_selection() or {}
    if args.pose_command == "bench":
        objective = objective_from(cfg)
        dataset = "biwi" if args.dataset == "biwi" else "aflw2000"
        split = "test" if dataset == "biwi" else args.split
        samples, records, _, _ = _prepare(args, split, out, dataset=dataset)
        if split == "test":
            out("[*] отложенный тест: только для отчёта — по этим цифрам ничего не подбирайте")
        result = select(samples, records, rules=rules, objective=objective, log=lambda _m: None, **grid_from(cfg)) \
            if split == "val" else None
        rows = _single_rows(samples, records, rules, objective, sel if split == "test" else None, result)
        out(json.dumps(rows, ensure_ascii=False, indent=1) if args.json else _table(rows, COLS))
        return 0
    if args.pose_command == "select":
        objective = objective_from(cfg)
        samples, records, faces, mirrors = _prepare(args, "val", out, mirror=True)
        real = None if args.no_real else _real_set(args, list(records), out)
        result = select(samples, records, rules=rules, objective=objective, mirrors=mirrors, real=real,
                        policy=cfg.pose_uncertain, log=out, **grid_from(cfg))
        dataset = {"name": "AFLW2000-3D", "split": "val", "faces": len(samples),
                   "detector_misses": sum(1 for s in samples if faces[s.sample_id].fallback)}
        if real is not None:
            from .real import face_sample_id

            dataset["real_faces"] = real.n
            dataset["real_sample"] = face_sample_id(real.keys)
        doc = to_document(result, rules=rules, objective=objective, dataset=dataset)
        path = write_selection(doc)
        out(_table(doc["ranking"][:15], COLS))
        out(f"[+] записано: {path}")
        return 0
    if args.pose_command == "report":
        return _report(args, cfg, rules, Objective.from_dict(sel.get("objective")), sel, out)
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
        m = evaluate(samples, ests, rules, beta=objective.beta, tolerance=objective.tolerance)
        rows.append(Candidate(name, "single", name, None, rules, m, objective.score(m)).row())
    rows.sort(key=lambda r: -r["score"])
    return rows


def _report(args, cfg, rules, objective, sel: dict, out) -> int:
    """Отложенный тест AFLW2000-3D и независимый тест BIWI: выбранный вариант (как в файле выбора)
    и каждый оценщик (его соглашение осей из выбора). Ничего не подбирается."""
    from .benchmark import find_biwi

    if not sel:
        out("[!] выбора нет: сначала python -m scraper pose select")
        return 1
    parts = []
    if args.dataset in ("aflw2000", "all"):
        parts.append(_report_one(args, rules, objective, sel, "aflw2000", out))
    if args.dataset == "biwi" or (args.dataset == "all" and find_biwi() is not None):
        parts.append(_report_one(args, rules, objective, sel, "biwi", out))
    elif args.dataset == "all":
        out("[*] BIWI нет — только AFLW2000-3D (python -m scraper datasets download biwi)")
    report = "\n\n".join(parts)
    out(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report + "\n")
        out(f"[+] записано: {args.out}")
    return 0


def align_signs(samples, estimates) -> list[str]:
    """Знаки осей разметки — по ответам оценщика (только направление осей: на конус не влияет).

    У BIWI оси камеры и знаки углов из матрицы поворота не описаны однозначно; для MAE yaw/pitch
    знак разметки берётся тот, с которым согласно большинство лиц с заметным поворотом. Это
    сверка осей разметки, а не подгонка оценщика: решение «анфас / нет» от знаков не зависит.
    """
    flipped = []
    for axis in ("yaw", "pitch"):
        agree = total = 0
        for s, e in zip(samples, estimates, strict=True):
            truth, guess = getattr(s, axis), getattr(e, axis) if e.ok else None
            if guess is None or abs(truth) < 10 or abs(guess) < 5:
                continue
            total += 1
            agree += int((truth > 0) == (guess > 0))
        if total and agree < total / 2:
            for s in samples:
                setattr(s, axis, -getattr(s, axis))
            flipped.append(axis)
    return flipped


def frame_offset(samples, estimates: dict) -> tuple[float, float]:
    """Сдвиг «нуля» разметки относительно оси камеры: медиана ошибок yaw и pitch всех оценщиков вместе
    (лица до 40° от камеры). Один сдвиг на весь набор — поправка системы отсчёта разметки, а не
    подгонка: у BIWI «ноль» задан шаблоном головы, а не направлением в камеру, и смещение у всех
    семейств оценщиков одно и то же."""
    dy, dp = [], []
    for ests in estimates.values():
        for s, e in zip(samples, ests, strict=True):
            if e.ok and s.cone < 40:
                dy.append(e.yaw - s.yaw)
                dp.append(e.pitch - s.pitch)
    import numpy as np

    return (float(np.median(dy)), float(np.median(dp))) if dy else (0.0, 0.0)


def _report_one(args, rules, objective, sel: dict, dataset: str, out) -> str:
    from dataclasses import replace

    from .benchmark import evaluate
    from .ensemble import EnsembleSpec, combine
    from .mirror import merge, unmirror
    from .selector import Candidate
    from .types import Convention

    choice = sel["choice"]
    samples, records, faces, mirrors = _prepare(args, "test", out, mirror=bool(choice.get("mirror")),
                                                dataset=dataset)
    conv = {k: Convention.from_dict(v) for k, v in (sel.get("conventions") or {}).items()}

    def ests(recs: dict, name: str) -> list:
        return [recs[s.sample_id].estimate(conv.get(name, Convention())) for s in samples]

    est = {n: ests(r, n) for n, r in records.items()}
    if mirrors:
        est = {n: [merge(d, unmirror(m)) for d, m in zip(e, ests(mirrors[n], n), strict=True)]
               for n, e in est.items()}
    crules = replace(rules, margin=float(choice["rules"].get("margin") or 0.0),
                     max_spread=choice["rules"].get("max_spread"), shift=float(choice["rules"].get("shift") or 0.0))
    if choice["kind"] == "single":
        chosen = est[choice["backend"]]
    else:
        spec = EnsembleSpec.from_dict(choice["ensemble"])
        chosen = [combine(spec, {n: est[n][i] for n in spec.members if n in est}) for i in range(len(samples))]
    guard = choice.get("guard") or {}
    if guard.get("backend") in est:
        crules = replace(crules, guard_max=float(guard["max_cone"]))
        chosen = [replace(e, guard_cone=est[guard["backend"]][i].cone) for i, e in enumerate(chosen)]
    note, extra = "", []
    if dataset == "biwi":
        flipped = align_signs(samples, chosen)
        note = f"; знаки осей разметки сверены по выбранному варианту{' (перевёрнуты: ' + ', '.join(flipped) + ')' if flipped else ''}"
        raw = evaluate(samples, chosen, crules, beta=objective.beta, tolerance=objective.tolerance)
        extra.append(Candidate(f"ВЫБРАН, разметка как есть: {choice['name']}", choice["kind"], None, None, crules, raw,
                               objective.score(raw), mirror=bool(choice.get("mirror"))).row())
        plain = {n: ests(r, n) for n, r in records.items()}
        off_y, off_p = frame_offset(samples, plain)
        for s in samples:
            s.yaw, s.pitch = s.yaw + off_y, s.pitch + off_p
        note += (f"; «ноль» разметки BIWI сдвинут на yaw {off_y:+.1f}°, pitch {off_p:+.1f}° — медиана ошибок всех "
                 f"{len(plain)} оценщиков (система отсчёта шаблона головы, а не ось камеры); строка «как есть» — без сдвига")
    rows = _single_rows(samples, records, rules, objective, sel, None)
    m = evaluate(samples, chosen, crules, beta=objective.beta, tolerance=objective.tolerance)
    best = Candidate(f"ВЫБРАН: {choice['name']}", choice["kind"], None, None, crules, m, objective.score(m),
                     mirror=bool(choice.get("mirror"))).row()
    title = "Отложенный тест AFLW2000-3D" if dataset == "aflw2000" else \
        "Независимый тест BIWI Kinect (поза с датчика глубины)"
    inside = sum(1 for s in samples if s.cone <= rules.max_cone)
    return "\n".join([
        f"{title}: лиц {len(samples)} (в конусе {inside}), детектор не нашёл "
        f"{sum(1 for s in samples if faces[s.sample_id].fallback)}; конус ≤ {rules.max_cone:g}° "
        f"(допуск {objective.tolerance:g}°: лицо за порогом не дальше — не ошибка){note}",
        "", _table([best] + extra + rows, COLS)])


def _real_set(args, names: list[str], out):
    """Ответы оценщиков на ваших лицах (база анализа — только чтение); базы или лиц нет — None."""
    from ... import config as base_config
    from ...db.connection import DatabaseError
    from .real import LIMIT, collect, load_faces

    path = base_config.analysis_db_path()
    if not os.path.isfile(path):
        out("[*] поза: базы анализа нет — выбор только по AFLW2000-3D")
        return None
    try:
        faces = load_faces(path, base_config.data_dir(), limit=args.real_limit or LIMIT)
    except DatabaseError as exc:
        out(f"[!] поза: ваши фото не прочитать ({exc}) — выбор только по AFLW2000-3D")
        return None
    if not faces:
        out("[*] поза: в базе нет лиц, судьбу которых решает поза — выбор только по AFLW2000-3D")
        return None
    return collect(faces, names, log=out)


CHECK_LIMIT = 500  # лиц в проверке без разметки по умолчанию


def _check(args, cfg, out) -> int:
    """Проверка фильтра на лицах из базы анализа (только чтение) — см. ``pose.check``."""
    from ... import config as base_config
    from . import backends
    from .check import report, run_check
    from .real import load_faces
    from .runtime import PoseFilter

    path = base_config.analysis_db_path()
    if not os.path.isfile(path):
        out(f"[!] нет базы анализа: {path}")
        return 1
    flt = PoseFilter.from_config(cfg, log=out)
    names = [*flt.primary, *((flt.guard,) if flt.guard else ())]
    if args.backends:
        names = backends.names() if args.backends.strip() == "all" else [n.strip() for n in args.backends.split(",")]
    unknown = [n for n in names if n not in backends.BACKENDS]
    if unknown:
        out(f"[!] нет оценщиков: {', '.join(unknown)}; есть {', '.join(backends.BACKENDS)}")
        return 2
    faces = load_faces(path, base_config.data_dir(), limit=args.limit or CHECK_LIMIT)
    if not faces:
        out("[!] лиц нет: сначала python -m scraper analyze")
        return 1
    out(f"[*] поза: проверка без разметки на {len(faces)} лицах; оценщики: {', '.join(names)}")
    result = run_check(flt, faces, names, log=out)
    if args.json:
        out(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    text = report(result)
    out(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        out(f"[+] записано: {args.out}")
    return 0


def _show(cfg, out) -> int:
    from .runtime import PoseFilter
    from .selector import read_selection, selection_path

    sel = read_selection()
    f = PoseFilter.from_config(cfg, selection=sel or {}, log=lambda _m: None)
    out(f"Фильтр позы: {'включён' if cfg.pose_filter else 'выключен'} · конус ≤ {f.rules.max_cone:g}° "
        f"(порог решения {f.rules.threshold:g}°) · "
        f"наклон ≤ {f.rules.max_roll if f.rules.max_roll is not None else '—'}° · полоса ±{f.rules.margin:g}° · "
        f"расхождение ≤ {f.rules.max_spread if f.rules.max_spread is not None else '—'}° · "
        f"отражение: {'да' if f.mirror else 'нет'} · «не уверен»: "
        f"{'отказ' if f.uncertain == 'reject' else 'вопрос в «Разметке»'}")
    out(f"Источник: {f.source}")
    out(f"Оценщики: {', '.join(f.primary) or '—'}; запасные: {', '.join(f.fallback_order) or '—'}")
    if sel:
        out(f"Файл выбора: {selection_path()} ({sel.get('created')}, {sel.get('dataset', {}).get('name')})")
        out(_table(sel.get("ranking", [])[:10], COLS))
    return 0
