"""Проверка строгого отбора (D-057) на открытых наборах: «как на паспорт» и «живое лицо».

Запуск: ``python -m parser.analysis.passport_bench [--limit 500]`` (из ``code/collector``).

* Лица: CelebA (``valid`` — выбор порогов, ``test`` — проверка) и FairFace (половины по хэшу), как в
  ``attr_bench``; ответы моделей атрибутов берутся из его кэша (копия в ``.cache/strict_bench``),
  недостающие досчитываются.
* Метки CelebA: очки (Eyeglasses), головной убор (Wearing_Hat), приоткрытый рот
  (Mouth_Slightly_Open), улыбка (Smiling) — сверка предупреждений и того, что «рот широко
  открыт» (отказ) не ловит обычные лица с закрытым ртом.
* Свет (OFIQ-меры ``zoo/icao``): на каждом лице — исходник и три порчи (темно ×0.25, пересвет
  ×2.2 + 40, свет сбоку — левая половина ×0.3); доля пойманных порч и ложных отказов на исходниках.
* «Живое лицо» (CLIP ``face_realness``): ложные отказы на настоящих снимках, пойманные стилизации
  (рисунок OpenCV, карандаш, мультфильм) тех же лиц.

Пишет ``.cache/strict_bench/report.json`` и печатает сводку. Без LLM.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from typing import Any, Callable, Optional

import cv2
import numpy as np

from . import attr_bench, passport
from .attr_bench import Item

MODELS = ("mp_landmarker", "landmark2d106", "parsing_r18", "parsing_r34", "ofiq_occlusion", "ofiq_expression",
          "clip_b16", "clip_b32")
DEGRADE = ("dark", "bright", "side")
STYLES = ("stylization", "pencil", "cartoon")
LIVE_GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)


def degrade(bgr: np.ndarray, kind: str) -> np.ndarray:
    x = bgr.astype(np.float32)
    if kind == "dark":
        x = x * 0.25
    elif kind == "bright":
        x = x * 2.2 + 40.0
    elif kind == "side":
        ramp = np.ones(x.shape[1], np.float32)
        half = x.shape[1] // 2
        ramp[:half] = 0.3
        x = x * ramp[None, :, None]
    return np.clip(x, 0, 255).astype(np.uint8)


def stylize(bgr: np.ndarray, kind: str) -> np.ndarray:
    if kind == "stylization":
        return cv2.stylization(bgr, sigma_s=60, sigma_r=0.45)
    if kind == "pencil":
        gray, _ = cv2.pencilSketch(bgr, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    col = bgr
    for _ in range(4):
        col = cv2.bilateralFilter(col, 9, 40, 9)
    col = (col // 40) * 40 + 20
    edges = cv2.adaptiveThreshold(cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 5)
    return cv2.bitwise_and(col, col, mask=edges)



def inputs_from(answers: dict[str, list[dict]], rules, inter_eye: Optional[float]) -> passport.FaceInputs:
    """Ответы моделей одного лица → значения как в базе (ансамбль по правилам анализа)."""
    from .ensemble import FaceGeometry, ModelVote, combine
    from .zoo.base import Prediction

    votes: dict[str, list] = {}
    numbers: dict[str, list[float]] = {}
    for model, preds in answers.items():
        for p in preds:
            votes.setdefault(p["attribute"], []).append(ModelVote(model, "", Prediction(
                p["attribute"], value=p["value"], confidence=float(p["confidence"] or 0.0),
                scores=p.get("scores") or {}, value_num=p["value_num"], null_reason=p.get("null_reason"))))
            want = passport.PER_MODEL.get(p["attribute"], "-")
            if want != "-" and p["value_num"] is not None and (want is None or want == model):
                numbers.setdefault(p["attribute"], []).append(float(p["value_num"]))
    inp = passport.FaceInputs(inter_eye_px=inter_eye)
    geometry = FaceGeometry(inter_eye=inter_eye, yaw=None)
    for attr in passport.EFFECTIVE:
        if attr in votes:
            res = combine(attr, votes[attr], rules, geometry)
            if res is not None and res.value is not None:
                inp.attributes[attr] = (res.value, float(res.confidence or 0.0))
    inp.numbers = {k: sum(v) / len(v) for k, v in numbers.items()}
    return inp


def not_live(answers: dict[str, list[dict]]) -> Optional[float]:
    vals = []
    for model, preds in answers.items():
        if not model.startswith("clip"):
            continue
        for p in preds:
            if p["attribute"] == "face_realness" and p.get("scores"):
                vals.append(1.0 - float(p["scores"].get("real", 0.0)))
    return sum(vals) / len(vals) if vals else None


def run(*, limit: int = 500, log: Callable[[str], None] = print) -> dict[str, Any]:
    from .config import cache_dir
    from .datasets import dataset_dir, is_ready
    from .pose.benchmark import Detector
    from .taxonomy import EnsembleRules
    from .zoo import registry
    from .zoo.base import FaceContext
    from .zoo.icao import IcaoMeasures

    items: list[Item] = []
    if is_ready("celeba"):
        items += list(attr_bench.celeba_items(dataset_dir("celeba"), limit=limit))
    if is_ready("fairface"):
        items += list(attr_bench.fairface_items(dataset_dir("fairface"), limit=limit))
    if not items:
        raise RuntimeError("нет наборов CelebA/FairFace: python -m scraper datasets download celeba fairface")
    detector = Detector(log=log)
    tag = hashlib.sha1(detector.tag.encode()).hexdigest()[:10]
    folder = os.path.join(cache_dir(), "strict_bench")
    os.makedirs(folder, exist_ok=True)
    cache = os.path.join(folder, f"answers@{tag}.jsonl")
    shared = os.path.join(cache_dir(), "attr_bench", f"answers@{tag}.jsonl")
    if not os.path.isfile(cache) and os.path.isfile(shared):
        shutil.copyfile(shared, cache)  # ответы прежних замеров: те же модели и версии не считаются заново
    models = dict(registry.load(list(MODELS), log=log, reuse=True).instances)
    bench = attr_bench.run_models(items, models, detector, cache, log=log)
    rules = EnsembleRules()

    # меры света и стилизации — свой проход (нужна рамка лица: детекция один раз на исходнике)
    extra_path = os.path.join(folder, f"extra@{tag}-{IcaoMeasures.version}.jsonl")
    extra: dict[str, dict] = {}
    if os.path.isfile(extra_path):
        for line in open(extra_path, encoding="utf-8"):
            row = json.loads(line)
            extra[row["sid"]] = row
    icao = IcaoMeasures()
    clips = {k: v for k, v in models.items() if k.startswith("clip")}
    todo = [it for it in items if it.sid not in extra]
    with open(extra_path, "a", encoding="utf-8") as fh:
        for i, it in enumerate(todo, 1):
            row: dict[str, Any] = {"sid": it.sid}
            try:
                bgr = attr_bench._prepare(it)
                found = detector.detect(bgr)
            except Exception:  # noqa: BLE001 — битая картинка
                found = []
            if found:
                h, w = bgr.shape[:2]
                det = min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)
                for kind in ("clean", *DEGRADE):
                    img = bgr if kind == "clean" else degrade(bgr, kind)
                    preds = icao.predict(FaceContext(img, det))
                    row[kind] = {p.attribute: p.value_num for p in preds if p.value_num is not None}
                if it.split == "test" and it.source == "celeba":
                    kind = STYLES[int(hashlib.sha1(it.sid.encode()).hexdigest()[:4], 16) % len(STYLES)]
                    styled = stylize(bgr, kind)
                    vals = []
                    for model in clips.values():
                        for p in model.predict(FaceContext(styled, det)):
                            if p.attribute == "face_realness" and p.scores:
                                vals.append(1.0 - float(p.scores.get("real", 0.0)))
                    row["styled"] = {"kind": kind, "not_live": sum(vals) / len(vals) if vals else None}
            extra[it.sid] = row
            fh.write(json.dumps(row) + "\n")
            if i % 100 == 0:
                fh.flush()
                log(f"[*] свет и стилизации: {i}/{len(todo)}")

    report: dict[str, Any] = {"faces": {}, "checks": {}, "labels": {}, "light": {}, "live": {}}
    groups: dict[str, list] = {}
    for it in items:
        ans = bench.of(it.sid)
        if not ans or not any(ans.values()):
            continue
        geo = bench.geometry.get(it.sid) or {}
        inp = inputs_from(ans, rules, geo.get("inter_eye"))
        clean = (extra.get(it.sid) or {}).get("clean") or {}
        inp.numbers.update(clean)
        verdict = passport.assess(inp)
        groups.setdefault(f"{it.source}:{it.split}", []).append((it, verdict, ans))
    for g, rows in sorted(groups.items()):
        n = len(rows)
        report["faces"][g] = n
        counts: dict[str, int] = {}
        for _, v, _ in rows:
            for x in v.violations:
                counts[("hard:" if x.hard else "warn:") + x.code] = counts.get(("hard:" if x.hard else "warn:") + x.code, 0) + 1
        report["checks"][g] = {"hard_any": round(sum(1 for _, v, _ in rows if v.hard) / n, 4),
                               **{k: round(c / n, 4) for k, c in sorted(counts.items())}}
        log(f"[+] {g}: лиц {n}, отказ «паспорт» {report['checks'][g]['hard_any']:.1%}")
        if g.startswith("celeba"):
            lab = report["labels"].setdefault(g, {})
            for label, codes in (("glasses", ("eyeglasses", "sunglasses")), ("headwear", ("headwear",)),
                                 ("mouth", ("mouth_open", "mouth_wide_open")), ("expression", ("smile", "expression"))):
                tp = fp = pos = neg = 0
                for it, v, _ in rows:
                    truth = bool(it.truth.get(label))
                    hit = any(x.code in codes for x in v.violations)
                    pos += truth
                    neg += not truth
                    tp += truth and hit
                    fp += (not truth) and hit
                lab[label] = {"caught": round(tp / max(1, pos), 3), "false": round(fp / max(1, neg), 3),
                              "pos": pos, "neg": neg}
            wide_closed = [any(x.code == "mouth_wide_open" for x in v.violations)
                           for it, v, _ in rows if not it.truth.get("mouth")]
            lab["mouth_wide_open_on_closed"] = round(sum(wide_closed) / max(1, len(wide_closed)), 4)
        # свет: исходник против порч
        light: dict[str, Any] = {}
        for kind, code in (("dark", "too_dark"), ("bright", "overexposed"), ("side", "side_light")):
            caught = clean_hit = total = 0
            for it, _, _ in rows:
                ex = extra.get(it.sid) or {}
                if kind not in ex or "clean" not in ex:
                    continue
                total += 1
                bad = passport.assess(passport.FaceInputs(numbers=ex[kind]))
                good = passport.assess(passport.FaceInputs(numbers=ex["clean"]))
                caught += any(x.code == code for x in bad.hard)
                clean_hit += any(x.code == code for x in good.hard)
            if total:
                light[kind] = {"caught": round(caught / total, 3), "false_on_clean": round(clean_hit / total, 4),
                               "n": total}
        report["light"][g] = light
        # «живое лицо»
        scores = [not_live(ans) for _, _, ans in rows]
        scores = [s for s in scores if s is not None]
        if scores:
            report["live"][g] = {"false": {f"{t:g}": round(float(np.mean([s >= t for s in scores])), 4)
                                           for t in LIVE_GRID}, "n": len(scores)}
        styled = [(extra.get(it.sid) or {}).get("styled") for it, _, _ in rows]
        styled = [s for s in styled if s and s.get("not_live") is not None]
        if styled:
            report["live"][g]["styled_caught"] = {
                f"{t:g}": round(float(np.mean([s["not_live"] >= t for s in styled])), 3) for t in LIVE_GRID}
            report["live"][g]["styled_n"] = len(styled)
    out = os.path.join(folder, "report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    log(f"[+] отчёт: {out}")
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="строгий отбор на открытых наборах (D-057)")
    parser.add_argument("--limit", type=int, default=500, help="лиц на часть набора")
    args = parser.parse_args()
    report = run(limit=args.limit)
    print(json.dumps({k: report[k] for k in ("checks", "labels", "light", "live")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
