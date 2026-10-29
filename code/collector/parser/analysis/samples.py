"""Прогон по папке с фото (``test_samples``): весь анализ или выбранные функции/оценщики — без базы.

``test_samples/input/<любые подпапки>/`` → ``test_samples/output/<время>/`` — та же
раскладка, что у настоящего разбора (``data/photos``), только подпапки входа вместо
доменов:

* ``raw/<подпапка>/<файл>`` — исходник;
* ``faces/accepted|uncertain|rejected/<причина>/<подпапка>/<имя>_face<N>.jpg`` — кроп
  лица (как на документы, ``layout.face_bucket``); ложные срабатывания не кладутся;
* ``annotated/<подпапка>/<имя>.jpg`` — фото с рамками (зелёная — годное, жёлтая —
  uncertain, оранжевая — отказ);
* ``debug/<подпапка>/<имя>_face<N>.jpg`` — лицо с точками детектора и осями позы
  каждого оценщика (свой цвет, подпись с углами);
* ``report.csv`` — строка на картинку × лицо × функцию × оценщик: углы, конус,
  уверенность, решение, причина; ``report.html`` — то же для глаз, с подсветкой
  лиц, где оценщики позы расходятся; ``run.json`` — параметры прогона.
"""

from __future__ import annotations

import csv
import datetime as _dt
import html
import json
import math
import os
import shutil
from typing import Callable, Optional, Sequence

import numpy as np

from . import features as feats
from .features.base import KEEP, REJECT, UNCERTAIN, FaceItem, ImageItem, RunContext, face_verdict
from .layout import face_bucket
from .quality import NOT_REAL_FACES

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".heic")
DISAGREE_DEG = 12.0  # модели позы расходятся сильнее — лицо подсвечено в отчёте
# в расхождение не входят оценщики по 5 точкам детектора: это страховка, их ошибка 7–13°
BASELINES = frozenset({"heuristic5", "pnp5"})
# цвета осей оценщиков на отладочных картинках (BGR) — по порядку реестра
PALETTE = [(60, 60, 230), (60, 180, 60), (230, 120, 40), (0, 200, 230), (200, 60, 200), (40, 200, 200),
           (120, 120, 120), (0, 120, 255), (255, 0, 120), (150, 90, 20), (90, 20, 150), (20, 150, 90)]


def samples_root() -> str:
    from .config import project_root

    return os.path.join(project_root(), "test_samples")


def list_images(folder: str) -> list[tuple[str, str]]:
    """(путь, путь относительно папки) всех картинок, по алфавиту."""
    out = []
    for base, dirs, files in os.walk(folder):
        dirs.sort()
        for name in sorted(files):
            if name.startswith(".") or not name.lower().endswith(IMAGE_EXT):
                continue
            path = os.path.join(base, name)
            out.append((path, os.path.relpath(path, folder)))
    return out


def _load(item: ImageItem) -> None:
    from .decode import DecodeError, load_rgb

    try:
        rgb = np.asarray(load_rgb(item.path))
        item.bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    except (DecodeError, OSError) as exc:
        item.error = f"не прочитать: {exc}"


# --- прогон --------------------------------------------------------------------------------------


def run(input_dir: str, output_dir: str, *, only: Sequence[str] = (), skip: Sequence[str] = (),
        pose_backend: Optional[str] = None, detect_backend: Optional[str] = None,
        attribute_models: Optional[list[str]] = None, profile: Optional[str] = None,
        cfg=None, log: Callable[[str], None] = print) -> dict:
    from .config import load_config

    cfg = cfg or load_config(warn=lambda m: log(f"[!] {m}"))
    order, requested = feats.resolve(only, skip)
    ctx = RunContext(cfg, requested, pose_backend=pose_backend, attribute_models=attribute_models,
                     profile=profile, log=log)
    ctx.state["detect_backend"] = detect_backend
    items = [ImageItem(path, rel) for path, rel in list_images(input_dir)]
    if not items:
        log(f"[!] нет картинок в {input_dir}")
    for item in items:
        _load(item)
    log(f"[*] картинок: {len(items)}; функции: {', '.join(order)} (решают: {', '.join(sorted(requested))})")
    features = {name: feats.create(name, ctx) for name in order}
    if "dedup" in features:
        features["dedup"].prepare(items)
    for i, item in enumerate(items, 1):
        if item.bgr is None:
            continue
        dup = item.results.get("dedup")
        if dup is not None and dup.decision == REJECT and "dedup" in requested:
            continue  # дубликат: дальше не анализируется (как в анализе)
        for name in order:
            f = features[name]
            if f.scope == "image" and name != "dedup":
                f.run_image(item)
        for face in item.faces:
            for name in order:
                f = features[name]
                if f.scope == "face":
                    f.run_face(item, face)
        if i % 10 == 0:
            log(f"[*] {i}/{len(items)}")
    os.makedirs(output_dir, exist_ok=True)
    summary = write_outputs(items, output_dir, cfg, requested, order, ctx)
    run_info = {"input": os.path.abspath(input_dir), "output": os.path.abspath(output_dir),
                "features": order, "requested": sorted(requested), "pose_backend": pose_backend or cfg.pose_backend,
                "detect_backend": detect_backend or "consensus", "profile": profile or cfg.profile,
                "pose": {"max_cone": cfg.pose_max_cone, "max_roll": cfg.pose_max_roll},
                "summary": summary,
                "created": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    if "pose" in features:
        run_info["pose"]["source"] = features["pose"].filter.source
        run_info["pose"]["rules"] = features["pose"].filter.rules.to_dict()
    with open(os.path.join(output_dir, "run.json"), "w", encoding="utf-8") as fh:
        json.dump(run_info, fh, ensure_ascii=False, indent=2)
    log(f"[+] готово: {output_dir} · лиц: годных {summary['accepted']}, под вопросом {summary['uncertain']}, "
        f"отбраковано {summary['rejected']}, не лиц {summary['false']}; картинок без лиц {summary['no_face']}")
    return run_info


def default_output(root: Optional[str] = None) -> str:
    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join(root or samples_root(), "output", stamp)


# --- выход ---------------------------------------------------------------------------------------


def _stem(rel: str) -> tuple[str, str]:
    sub, name = os.path.split(rel)
    return sub, os.path.splitext(name)[0]


def _write_jpeg(path: str, image: np.ndarray) -> None:
    import cv2

    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        with open(path, "wb") as fh:
            fh.write(buf.tobytes())


def _face_dict(face: FaceItem, verdict: str, reason: Optional[str]) -> dict:
    x, y, w, h = face.box
    return {"x": x, "y": y, "w": w, "h": h, "det_score": face.det_score, "face_id": face.index,
            "landmarks": face.landmarks5, "reject_reason": reason if verdict == REJECT else None, "decision": verdict}


def write_outputs(items: list[ImageItem], out: str, cfg, requested: set[str], order: Sequence[str],
                  ctx: RunContext) -> dict:
    from .folders import CropSettings, annotate, face_crop

    crop = CropSettings.from_config(cfg)
    summary = {"images": len(items), "accepted": 0, "uncertain": 0, "rejected": 0, "false": 0, "no_face": 0,
               "duplicates": 0, "unreadable": 0}
    rows: list[dict] = []
    cards: list[dict] = []
    for item in items:
        sub, stem = _stem(item.rel)
        raw_dst = os.path.join(out, "raw", item.rel)
        os.makedirs(os.path.dirname(raw_dst), exist_ok=True)
        shutil.copy2(item.path, raw_dst)
        for name, res in item.results.items():
            rows.append(_row(item, None, name, res.backend, res.values, res.decision, res.reason, res.runtime_ms,
                             res.error))
        if item.error:
            summary["unreadable"] += 1
            rows.append(_row(item, None, "load", "", {}, REJECT, "unreadable", 0.0, item.error))
            cards.append({"item": item, "faces": [], "note": item.error})
            continue
        dup = item.results.get("dedup")
        if dup is not None and dup.decision == REJECT and "dedup" in requested:
            summary["duplicates"] += 1
            cards.append({"item": item, "faces": [], "note": f"дубликат {dup.values.get('duplicate_of')}"})
            continue
        if not item.faces:
            summary["no_face"] += 1
            cards.append({"item": item, "faces": [], "note": "лиц не найдено"})
            continue
        face_cards = []
        real: list[dict] = []
        judged = []
        for face in item.faces:
            verdict, reason = face_verdict(face, requested)
            det = face.results.get("detect")
            is_false = (det is not None and det.reason in NOT_REAL_FACES) or reason in NOT_REAL_FACES
            judged.append((face, verdict, reason, is_false))
        # настоящие лица снимка: чужие, попавшие в кадр кропа, размываются
        dicts = {face.index: _face_dict(face, verdict, reason) for face, verdict, reason, is_false in judged
                 if not is_false}
        for face, verdict, reason, is_false in judged:
            fname = f"{stem}_face{face.index}.jpg"
            crop_rel = debug_rel = None
            if is_false:
                summary["false"] += 1
            else:
                summary[{KEEP: "accepted", UNCERTAIN: "uncertain", REJECT: "rejected"}[verdict]] += 1
                bucket = face_bucket(verdict, reason)
                crop_rel = os.path.join("faces", bucket, sub, fname)
                mine = dicts[face.index]
                image, _ = face_crop(item.bgr, mine, crop, others=[d for i, d in dicts.items() if i != face.index])
                _write_jpeg(os.path.join(out, crop_rel), image)
                real.append(mine)
            debug_rel = os.path.join("debug", sub, fname)
            _write_jpeg(os.path.join(out, debug_rel), debug_image(item, face))
            for name, res in face.results.items():
                rows.append(_row(item, face, name, res.backend, res.values, res.decision, res.reason,
                                 res.runtime_ms, res.error))
                if name == "pose" and "pose" in face.extra:
                    for bname, est in face.extra["pose"].estimates.items():
                        rows.append(_row(item, face, "pose", bname, est.to_dict(), None, None, est.runtime_ms,
                                         est.error))
            face_cards.append({"face": face, "verdict": verdict, "reason": reason, "false": is_false,
                               "crop": crop_rel, "debug": debug_rel, "spread": _pose_spread(face)})
        ann_rel = None
        if real:
            ann_rel = os.path.join("annotated", sub, f"{stem}.jpg")
            _write_jpeg(os.path.join(out, ann_rel), annotate(item.bgr, real))
        cards.append({"item": item, "faces": face_cards, "annotated": ann_rel})
    _write_csv(os.path.join(out, "report.csv"), rows)
    _write_html(os.path.join(out, "report.html"), cards, summary, order, requested, ctx)
    return summary


def _pose_spread(face: FaceItem) -> Optional[float]:
    """Наибольшее отклонение модели позы от их медианного направления (градусы); без оценщиков по 5 точкам."""
    from .pose.cone import angle_between

    out = face.extra.get("pose")
    if out is None:
        return None
    ok = [e for n, e in out.estimates.items() if e.ok and n not in BASELINES]
    if len(ok) < 2:
        return None
    mid = (float(np.median([e.yaw for e in ok])), float(np.median([e.pitch for e in ok])))
    return max(angle_between((e.yaw, e.pitch), mid) for e in ok)


CSV_COLUMNS = ("image", "face", "feature", "backend", "decision", "reason", "yaw", "pitch", "roll", "cone",
               "confidence", "runtime_ms", "error", "values")


def _row(item: ImageItem, face: Optional[FaceItem], feature: str, backend: str, values: dict,
         decision: Optional[str], reason: Optional[str], runtime_ms: float, error: Optional[str]) -> dict:
    def num(key):
        v = values.get(key)
        return round(float(v), 3) if isinstance(v, (int, float)) and v is not None and math.isfinite(v) else ""

    rest = {k: v for k, v in values.items() if k not in ("yaw", "pitch", "roll", "cone", "confidence", "backend",
                                                         "runtime_ms", "error")}
    return {"image": item.rel, "face": face.index if face else "", "feature": feature, "backend": backend,
            "decision": decision or "", "reason": reason or "", "yaw": num("yaw"), "pitch": num("pitch"),
            "roll": num("roll"), "cone": num("cone"), "confidence": num("confidence"),
            "runtime_ms": round(runtime_ms, 2), "error": error or "",
            "values": json.dumps(rest, ensure_ascii=False, default=str) if rest else ""}


def _write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


# --- отладочная картинка: точки и оси позы каждого оценщика --------------------------------------


def debug_image(item: ImageItem, face: FaceItem) -> np.ndarray:
    import cv2

    from .folders import head_box
    from .quality import rotation_matrix

    H, W = item.bgr.shape[:2]
    x0, y0, x1, y1 = head_box(*face.box, W, H)
    side = int(max(x1 - x0, y1 - y0) * 1.3)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    bx0, by0 = max(0, cx - side // 2), max(0, cy - side // 2)
    bx1, by1 = min(W, bx0 + side), min(H, by0 + side)
    crop = item.bgr[by0:by1, bx0:bx1].copy()
    scale = 360.0 / max(1, max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    def pt(x, y):
        return int(round((x - bx0) * scale)), int(round((y - by0) * scale))

    fx, fy, fw, fh = face.box
    cv2.rectangle(crop, pt(fx, fy), pt(fx + fw, fy + fh), (200, 200, 200), 1, cv2.LINE_AA)
    if face.landmarks5 is not None:
        for p in np.asarray(face.landmarks5).reshape(-1, 2):
            if np.all(np.isfinite(p)):
                cv2.circle(crop, pt(*p), 3, (0, 255, 255), -1, cv2.LINE_AA)
    origin = pt(*(np.asarray(face.landmarks5)[2] if face.landmarks5 is not None and np.all(np.isfinite(face.landmarks5[2]))
                  else (fx + fw / 2, fy + fh / 2)))
    length = 0.5 * fw * scale
    canvas = np.full((crop.shape[0], crop.shape[1] + 260, 3), 255, np.uint8)
    canvas[:, :crop.shape[1]] = crop
    out = face.extra.get("pose")
    lines = []
    if out is not None:
        from .pose import backends

        names = list(backends.BACKENDS)
        for name, est in out.estimates.items():
            color = PALETTE[names.index(name) % len(PALETTE)] if name in names else (0, 0, 0)
            if est.ok:
                r = rotation_matrix(est.yaw, est.pitch, est.roll or 0.0)
                fwd = -r[:, 2]
                end = (int(origin[0] + fwd[0] * length), int(origin[1] + fwd[1] * length))
                cv2.arrowedLine(canvas, origin, end, color, 2, cv2.LINE_AA, tipLength=0.15)
                lines.append((f"{name}: {est.yaw:+.0f}/{est.pitch:+.0f}/{(est.roll or 0):+.0f} c{est.cone:.0f}", color))
            else:
                lines.append((f"{name}: — {str(est.error)[:18]}", color))
        fin = out.final
        if fin.ok:  # итог — полные оси: x (красный), y (зелёный), направление лица (синий)
            r = rotation_matrix(fin.yaw, fin.pitch, fin.roll or 0.0)
            for axis, color in ((r[:, 0], (0, 0, 255)), (r[:, 1], (0, 180, 0)), (-r[:, 2], (255, 0, 0))):
                end = (int(origin[0] + axis[0] * length * 0.7), int(origin[1] + axis[1] * length * 0.7))
                cv2.line(canvas, origin, end, color, 1, cv2.LINE_AA)
        lines.insert(0, (f"ИТОГ {out.decision.decision} {out.decision.reason or ''}".strip(), (0, 0, 0)))
        if fin.ok:
            lines.insert(1, (f"{out.used}: конус {fin.cone:.1f}", (0, 0, 0)))
    for i, (text, color) in enumerate(lines[:24]):
        cv2.putText(canvas, text[:34], (crop.shape[1] + 6, 16 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1,
                    cv2.LINE_AA)
    return canvas


# --- HTML-отчёт ----------------------------------------------------------------------------------

_VERDICT_RU = {KEEP: "годно", UNCERTAIN: "под вопросом", REJECT: "отказ"}


def _write_html(path: str, cards: list[dict], summary: dict, order, requested, ctx: RunContext) -> None:
    esc = html.escape
    parts = [f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Прогон test_samples</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:14px -apple-system,Segoe UI,sans-serif;margin:16px;color:#222;background:#fafafa}}
h1{{font-size:20px}} .sum span{{margin-right:14px}} .img{{background:#fff;border:1px solid #ddd;margin:12px 0;padding:10px}}
.img h2{{font-size:15px;margin:0 0 6px}} .faces{{display:flex;flex-wrap:wrap;gap:10px}}
.face{{border:2px solid #ddd;padding:6px;width:640px;max-width:100%}} .face img{{max-width:100%;vertical-align:top}}
.keep{{border-color:#3c3}} .uncertain{{border-color:#fc0}} .reject{{border-color:#f80}} .false{{opacity:.6}}
.disagree{{box-shadow:0 0 0 3px #e33 inset}} .tag{{display:inline-block;padding:0 6px;border-radius:3px;background:#eee;margin-right:4px}}
.tag.disagree{{background:#e33;color:#fff;box-shadow:none}}
table{{border-collapse:collapse;font-size:12px;margin-top:4px}} td,th{{border:1px solid #ddd;padding:2px 6px;text-align:right}}
td:first-child,th:first-child{{text-align:left}} .muted{{color:#888}} .annot{{max-width:640px;max-height:360px}}
.filters label{{margin-right:12px}}
</style></head><body>
<h1>Прогон test_samples</h1>
<div class="sum">{"".join(f"<span>{esc(k)}: <b>{v}</b></span>" for k, v in summary.items())}</div>
<p class="muted">Функции: {esc(", ".join(order))} · решают: {esc(", ".join(sorted(requested)))}.
Рамка: зелёная — годно, жёлтая — под вопросом, оранжевая — отказ; красная тень — какая-то модель позы
отклоняется от их медианы больше чем на {DISAGREE_DEG:g}° (оценщики по 5 точкам не в счёт). Время у первого
лица включает загрузку моделей.</p>
<div class="filters"><label><input type="checkbox" id="onlyDis"> только расхождения</label>
<label><input type="checkbox" id="onlyBad"> только отказ / под вопросом</label></div>
"""]
    for card in cards:
        item = card["item"]
        parts.append(f'<div class="img"><h2>{esc(item.rel)}</h2>')
        if card.get("note"):
            parts.append(f'<div class="muted">{esc(card["note"])}</div>')
        if card.get("annotated"):
            parts.append(f'<img class="annot" src="{esc(card["annotated"])}" loading="lazy">')
        parts.append('<div class="faces">')
        for fc in card.get("faces", []):
            face, verdict = fc["face"], fc["verdict"]
            dis = fc["spread"] is not None and fc["spread"] > DISAGREE_DEG
            cls = f'face {verdict}{" false" if fc["false"] else ""}{" disagree" if dis else ""}'
            parts.append(f'<div class="{cls}" data-dis="{int(dis)}" data-bad="{int(verdict != KEEP)}">')
            label = "не лицо" if fc["false"] else _VERDICT_RU[verdict]
            parts.append(f'<div><b>лицо {face.index}</b> <span class="tag">{esc(label)}</span>'
                         f'{esc(fc["reason"] or "")}'
                         + (f' <span class="tag disagree">расхождение {fc["spread"]:.0f}°</span>' if dis else "")
                         + "</div>")
            if fc["debug"]:
                parts.append(f'<img src="{esc(fc["debug"])}" loading="lazy">')
            if fc["crop"]:
                parts.append(f' <img src="{esc(fc["crop"])}" style="max-height:200px" loading="lazy">')
            parts.append(_feature_table(face))
            parts.append("</div>")
        parts.append("</div></div>")
    parts.append("""<script>
const f=()=>{const d=document.getElementById('onlyDis').checked,b=document.getElementById('onlyBad').checked;
document.querySelectorAll('.face').forEach(e=>{e.style.display=(d&&e.dataset.dis!=='1')||(b&&e.dataset.bad!=='1')?'none':'';});};
document.getElementById('onlyDis').onchange=f;document.getElementById('onlyBad').onchange=f;</script></body></html>""")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return "—" if not math.isfinite(v) else f"{v:.1f}"
    return str(v)


def _feature_table(face: FaceItem) -> str:
    esc = html.escape
    rows = []
    for name, res in face.results.items():
        vals = ", ".join(f"{k}={_fmt(v)}" for k, v in res.values.items()
                         if k not in ("used", "fallback") and not isinstance(v, (dict, list)))[:220]
        rows.append(f"<tr><td>{esc(name)}</td><td>{esc(res.decision or '')}</td><td>{esc(res.reason or '')}</td>"
                    f"<td style='text-align:left'>{esc(vals)}</td><td>{res.runtime_ms:.0f}</td></tr>")
    pose = face.extra.get("pose")
    if pose is not None:
        rows.append("<tr><th>оценщик</th><th>yaw</th><th>pitch</th><th>roll</th><th>конус · мс</th></tr>")
        for name, est in pose.estimates.items():
            mark = " ★" if name == pose.used.split(" ")[0] or name in pose.used else ""
            if est.ok:
                rows.append(f"<tr><td>{esc(name)}{mark}</td><td>{_fmt(est.yaw)}</td><td>{_fmt(est.pitch)}</td>"
                            f"<td>{_fmt(est.roll)}</td><td>{_fmt(est.cone)} · {est.runtime_ms:.0f}</td></tr>")
            else:
                rows.append(f"<tr><td>{esc(name)}</td><td colspan=4 class=muted>{esc(str(est.error)[:60])}</td></tr>")
    return "<table><tr><th>функция</th><th>решение</th><th>причина</th><th>значения</th><th>мс</th></tr>" + \
        "".join(rows) + "</table>"
