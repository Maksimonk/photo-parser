"""Тон кожи: какой способ измерения устойчив к свету и балансу белого (D-058).

Размеченного открытого набора тона кожи с подходящей лицензией нет (Google MST-E — только для
исследований и обучения разметчиков, учить на нём модели нельзя, скачивание — через согласие на
сайте), поэтому способ выбирается без меток тона — по устойчивости:

* **один человек — разные фото.** LFW: новостные снимки одних и тех же людей при разном свете и
  камерах. Мера — доля разброса ITA° между людьми в общем разбросе (ICC(1): 1 — тон зависит только от
  человека, 0 — только от снимка) и разброс ITA° одного человека. Люди делятся по хэшу имени: на
  ``select`` выбирается способ, на ``test`` — проверка;
* **искусственный свет.** Лица FairFace (валидация) с наложенным сдвигом баланса белого (теплее,
  холоднее, зеленее), экспозиции и гаммы: на сколько градусов ITA уходит тон и как часто меняется
  грубая группа (светлая / средняя / тёмная);
* **копия базы** — персоны с несколькими снимками (проверка на своих данных).

Варианты (``appearance.SkinMethod``): баланс белого × маска кожи × отсев по светлоте. Медиана Lab
в маске → ITA° = atan((L* − 50) / b*). Разбор лица — та же BiSeNet, что в анализе (parsing_r18).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .agegender_bench import PAD, _bucket, _prepare, sample
from .zoo.appearance import (MASK_MODES, MIN_SKIN_PX, TRIMS, WB_MODES, SkinMethod, _lab, ita_degrees,
                             skin_regions, wb_gains, zones_lab)

LFW_MIN_IMAGES = 6
LFW_PER_PERSON = 6
LFW_PERSONS = 160
FF_FACES = 700
# искусственные порчи: имя → (множители B, G, R; гамма)
PERTURB: dict[str, tuple[tuple[float, float, float], float]] = {
    "warm": ((0.82, 1.0, 1.15), 1.0), "cool": ((1.18, 1.0, 0.86), 1.0), "green": ((0.95, 1.12, 0.92), 1.0),
    "dark": ((0.6, 0.6, 0.6), 1.0), "bright": ((1.3, 1.3, 1.3), 1.0), "gamma_up": ((1.0, 1.0, 1.0), 1.35),
    "gamma_down": ((1.0, 1.0, 1.0), 0.75)}
TIE = 0.01  # ICC: разница меньше — шум; из равных — ближе к прежнему способу


def methods() -> list[SkinMethod]:
    return [SkinMethod(w, m, t) for w, m, t in product(WB_MODES, MASK_MODES, TRIMS)]


CURRENT = SkinMethod("gw_frame", "skin", (10, 90))


@dataclass
class Face:
    source: str
    sid: str
    load: Callable[[], bytes]
    person: str = ""
    race: str = ""
    split: str = "test"


def lfw_faces(folder: str) -> list[Face]:
    root = os.path.join(folder, "lfw")
    people = sorted(p for p in os.listdir(root) if os.path.isdir(os.path.join(root, p))
                    and len(os.listdir(os.path.join(root, p))) >= LFW_MIN_IMAGES)
    people.sort(key=lambda p: hashlib.sha1(p.encode()).hexdigest())
    out = []
    for person in people[:LFW_PERSONS]:
        files = sorted(os.listdir(os.path.join(root, person)), key=lambda f: hashlib.sha1(f.encode()).hexdigest())
        for f in files[:LFW_PER_PERSON]:
            path = os.path.join(root, person, f)
            out.append(Face("lfw", f"lfw:{person}/{f}", lambda p=path: open(p, "rb").read(), person=person,
                            split="select" if _bucket(person) % 2 == 0 else "test"))
    return out


def fairface_faces(folder: str) -> list[Face]:
    from .demographics_bench import fairface_val_items

    return [Face("fairface", it.sid, it.load, race=it.race) for it in sample(fairface_val_items(folder), FF_FACES)]


def perturb(bgr: np.ndarray, name: str) -> np.ndarray:
    gains, gamma = PERTURB[name]
    x = np.clip(bgr.astype(np.float64) * np.asarray(gains), 0, 255) / 255.0
    return np.clip(255.0 * x ** gamma, 0, 255).astype(np.uint8)


class Measurer:
    """Детектор и разбор лица, как в анализе; ``lab(bgr, det)`` → {способ: (L, a, b) | None}."""

    def __init__(self, *, threads: int = 3, log: Callable[[str], None] = print):
        import cv2

        from . import models as weights
        from .pose.benchmark import Detector
        from .zoo.attributes import _C, FaceParsing

        cv2.setNumThreads(threads)
        self.detector = Detector(log=log)
        self.parsing = FaceParsing("parsing_r18", weights.model_path("parsing_r18"))
        self.classes = _C
        self.methods = methods()

    def lab(self, bgr: np.ndarray, det: Any, frame: Optional[np.ndarray] = None) -> dict[str, Optional[list[float]]]:
        """``frame`` — кадр для «серого мира» по кадру (без серой рамки замера; по умолчанию ``bgr``)."""
        from .zoo.base import FaceContext

        ctx = FaceContext(bgr, det, face_count=1)
        crop, _ = ctx.crop(margin=0.4, square=True)
        if crop.size == 0 or min(crop.shape[:2]) < 32:
            return {m.tag: None for m in self.methods}
        seg, _, _ = self.parsing.segment(ctx)
        crop, _ = ctx.square_crop(margin=0.4)  # маска разбора — по квадратному кропу (у края — дополнен)
        regions = skin_regions(crop, seg, self.classes)
        out: dict[str, Optional[list[float]]] = {}
        for wb in WB_MODES:
            gains = wb_gains(wb, crop, regions, bgr if frame is None else frame)
            for mask in MASK_MODES:
                # то же, что skin_lab для каждого отсева, но Lab считается один раз на маску
                pixels = crop[regions[mask]].astype(np.float64)
                ok = len(pixels) >= MIN_SKIN_PX and (pixels > 250).any(axis=1).mean() <= 0.25
                lab = _lab(np.clip(pixels * gains, 0, 255)[:, ::-1]) if ok else None
                for trim in TRIMS:
                    tag = SkinMethod(wb, mask, trim).tag
                    out[tag] = None
                    if lab is None:
                        continue
                    if mask == "zones":  # по зонам; зон мало — по всей маске, как в анализе
                        z = zones_lab(crop, regions["zone_list"], gains, trim)
                        if z is not None:
                            out[tag] = [round(float(v), 3) for v in z]
                            continue
                    lo, hi = np.percentile(lab[:, 0], list(trim))
                    core = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
                    if len(core) >= MIN_SKIN_PX // 3:
                        out[tag] = [round(float(v), 3) for v in np.median(core, axis=0)]
        return out

    def face(self, bgr: np.ndarray) -> Optional[Any]:
        found = self.detector.detect(bgr)
        if not found:
            return None
        h, w = bgr.shape[:2]
        return min(found, key=lambda d: (d.x + d.w / 2 - w / 2) ** 2 + (d.y + d.h / 2 - h / 2) ** 2)


def measure(faces: Sequence[Face], m: Measurer, cache_path: str, *, conditions: Sequence[str] = ("orig",),
            log: Callable[[str], None] = print) -> dict[str, dict[str, dict[str, Optional[list[float]]]]]:
    """``got[sid][условие][способ] = Lab``; досчитывается недостающее (кэш JSONL)."""
    got: dict[str, dict[str, dict[str, Optional[list[float]]]]] = {}
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                got[row["sid"]] = row["res"]
    todo = [f for f in faces if f.sid not in got]
    if todo:
        log(f"[*] тон кожи: {len(todo)} лиц × {len(conditions)} условий")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, f in enumerate(todo, 1):
            res: dict[str, dict[str, Optional[list[float]]]] = {}
            try:
                bgr = _prepare(f)  # type: ignore[arg-type]
                det = m.face(bgr)
            except Exception:  # noqa: BLE001 — битая картинка
                det = None
            if det is not None:
                p = int(round(PAD * max(bgr.shape[:2]) / (1 + 2 * PAD)))
                for cond in conditions:
                    img = bgr if cond == "orig" else perturb(bgr, cond)
                    res[cond] = m.lab(img, det, frame=img[p:img.shape[0] - p, p:img.shape[1] - p])
            got[f.sid] = res
            fh.write(json.dumps({"sid": f.sid, "res": res}) + "\n")
            if i % 100 == 0:
                fh.flush()
                log(f"[*] тон кожи: {i}/{len(todo)}")
    return got


# --- метрики -----------------------------------------------------------------------------------

def ita_of(lab: Optional[Sequence[float]]) -> float:
    if not lab:
        return float("nan")
    return ita_degrees(float(lab[0]), float(lab[2]))


def icc(groups: dict[str, list[float]]) -> dict[str, Any]:
    """ICC(1) по людям (≥ 3 снимков с ответом): доля разброса между людьми; и разброс одного человека."""
    vals = {k: [x for x in v if x == x] for k, v in groups.items()}
    vals = {k: v for k, v in vals.items() if len(v) >= 3}
    if len(vals) < 5:
        return {"persons": len(vals)}
    allv = np.concatenate([np.asarray(v) for v in vals.values()])
    grand = allv.mean()
    k = np.mean([len(v) for v in vals.values()])
    n = len(vals)
    msb = sum(len(v) * (np.mean(v) - grand) ** 2 for v in vals.values()) / (n - 1)
    msw = sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in vals.values()) / (len(allv) - n)
    return {"persons": n, "faces": int(len(allv)), "icc": round(float((msb - msw) / (msb + (k - 1) * msw)), 4),
            "within_sd": round(float(np.sqrt(msw)), 2), "between_sd": round(float(np.std([np.mean(v) for v in vals.values()])), 2)}


def group_agreement(groups: dict[str, list[float]], light_above: float, dark_below: float) -> Optional[float]:
    """Доля пар снимков одного человека в одной грубой группе."""
    from .zoo.appearance import skin_group

    same, total = 0, 0
    for v in groups.values():
        g = [skin_group(x, light_above, dark_below) for x in v if x == x]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                same += g[i] == g[j]
                total += 1
    return round(same / total, 4) if total else None


def perturb_metrics(got: dict[str, Any], method: str, light_above: float, dark_below: float) -> dict[str, Any]:
    from .zoo.appearance import skin_group

    out: dict[str, Any] = {}
    for cond in PERTURB:
        d, flips = [], []
        for res in got.values():
            a, b = ita_of((res.get("orig") or {}).get(method)), ita_of((res.get(cond) or {}).get(method))
            if a == a and b == b:
                d.append(abs(a - b))
                flips.append(skin_group(a, light_above, dark_below) != skin_group(b, light_above, dark_below))
        if d:
            out[cond] = {"mean_abs_dita": round(float(np.mean(d)), 2), "group_changed": round(float(np.mean(flips)), 4)}
    if out:
        out["mean"] = round(float(np.mean([v["mean_abs_dita"] for v in out.values()])), 2)
    return out


def by_person(got: dict[str, Any], faces: Sequence[Face], method: str, split: Optional[str] = None) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    for f in faces:
        if split and f.split != split:
            continue
        groups.setdefault(f.person, []).append(ita_of((got.get(f.sid, {}).get("orig") or {}).get(method)))
    return groups


def race_table(got: dict[str, Any], faces: Sequence[Face], method: str, light_above: float,
               dark_below: float) -> dict[str, Any]:
    """Справочно: ITA° и грубые группы по этнической метке FairFace (медиана, доли групп)."""
    from .zoo.appearance import skin_group

    out: dict[str, Any] = {}
    for race in sorted({f.race for f in faces}):
        xs = [ita_of((got.get(f.sid, {}).get("orig") or {}).get(method)) for f in faces if f.race == race]
        xs = [x for x in xs if x == x]
        if xs:
            g = [skin_group(x, light_above, dark_below) for x in xs]
            out[race] = {"n": len(xs), "median_ita": round(float(np.median(xs)), 1),
                         "p10": round(float(np.percentile(xs, 10)), 1), "p90": round(float(np.percentile(xs, 90)), 1),
                         **{k: round(g.count(k) / len(g), 3) for k in ("light", "medium", "dark")}}
    return out


def db_persons(data_dir: str, m: Measurer, method: Sequence[str], log: Callable[[str], None] = print) -> dict[str, Any]:
    """Копия базы: персоны с ≥ 2 разными снимками — ITA° каждого лица (рамка и точки — из базы)."""
    import sqlite3

    from .decode import decode, to_bgr
    from .detectors import Detection

    con = sqlite3.connect(f"file:{os.path.join(data_dir, 'database', 'analysis.sqlite')}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT f.face_id, f.x, f.y, f.w, f.h, f.landmarks_json, f.det_score, a.path, fp.person_id
             FROM face_person fp JOIN faces f ON f.face_id = fp.face_id JOIN analysis_images a ON a.sha256 = f.sha256
            WHERE fp.person_id IN (SELECT person_id FROM face_person GROUP BY person_id HAVING COUNT(*) >= 2)""").fetchall()
    groups: dict[str, dict[str, list[float]]] = {t: {} for t in method}
    for r in rows:
        try:
            with open(os.path.join(data_dir, r["path"]), "rb") as fh:
                bgr = to_bgr(decode(fh.read()).rgb)
        except Exception:  # noqa: BLE001
            continue
        lm = np.asarray(json.loads(r["landmarks_json"]), dtype=np.float32) if r["landmarks_json"] else None
        res = m.lab(bgr, Detection(r["x"], r["y"], r["w"], r["h"], r["det_score"] or 1.0, lm))
        for t in method:
            groups[t].setdefault(str(r["person_id"]), []).append(ita_of(res.get(t)))
    con.close()
    log(f"[*] тон кожи, копия базы: {len(rows)} лиц персон с несколькими снимками")
    return groups


def run(*, data_dir: Optional[str] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    from .config import cache_dir
    from .datasets import dataset_dir, is_ready

    for d in ("lfw", "fairface"):
        if not is_ready(d):
            raise RuntimeError(f"нет набора {d}: python -m scraper datasets download lfw fairface")
    m = Measurer(log=log)
    root = os.path.join(cache_dir(), "skintone_bench")
    stem = f"lab@{hashlib.sha1((m.detector.tag + '|v4').encode()).hexdigest()[:10]}"
    lfw = lfw_faces(dataset_dir("lfw"))
    ff = fairface_faces(dataset_dir("fairface"))
    got_lfw = measure(lfw, m, os.path.join(root, f"{stem}-lfw.jsonl"), log=log)
    got_ff = measure(ff, m, os.path.join(root, f"{stem}-fairface.jsonl"), conditions=("orig", *PERTURB), log=log)
    return {"m": m, "lfw": lfw, "got_lfw": got_lfw, "ff": ff, "got_ff": got_ff, "data_dir": data_dir,
            "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "detector": m.detector.tag}


def coverage(got: dict[str, Any], method: str) -> float:
    vals = [ita_of((res.get("orig") or {}).get(method)) for res in got.values() if res]
    return round(float(np.mean([v == v for v in vals])), 4) if vals else 0.0


def table(r: dict[str, Any], light_above: float, dark_below: float) -> list[dict[str, Any]]:
    """Все способы: ICC на LFW (select / test), устойчивость к порчам (FairFace), доля лиц с ответом."""
    rows = []
    for m in methods():
        t = m.tag
        rows.append({"method": t,
                     "select": icc(by_person(r["got_lfw"], r["lfw"], t, "select")),
                     "test": icc(by_person(r["got_lfw"], r["lfw"], t, "test")),
                     "perturb": perturb_metrics(r["got_ff"], t, light_above, dark_below),
                     "coverage_lfw": coverage(r["got_lfw"], t), "coverage_ff": coverage(r["got_ff"], t)})
    return rows


def bounds(got_ff: dict[str, Any], method: str) -> tuple[float, float]:
    """Границы «светлая / средняя / тёмная» — трети ITA° на FairFace (набор уравновешен по 7 группам
    внешности: «светлая» — светлейшая треть такого «мирового» набора, а не цветовые классы дерматологии —
    те мерены колориметром на коже, а фото читается темнее и зависит от экспозиции)."""
    xs = [ita_of((res.get("orig") or {}).get(method)) for res in got_ff.values() if res]
    xs = [x for x in xs if x == x]
    lo, hi = np.percentile(xs, [100 / 3, 200 / 3])
    return round(float(hi), 1), round(float(lo), 1)


def select(*, data_dir: Optional[str] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Весь замер тона кожи → раздел ``skin`` правила (способ, границы, сдвиг шкалы Монка, цифры)."""
    from .zoo.appearance import MONK_ITA

    r = run(data_dir=data_dir, log=log)
    first = table(r, 0.0, 0.0)  # границы ещё не известны: ICC от них не зависит
    best = choose(first)
    light, dark = bounds(r["got_ff"], best["method"])
    cur_light, cur_dark = bounds(r["got_ff"], CURRENT.tag)
    rows = {x["method"]: x for x in table(r, light, dark)}
    chosen, current = rows[best["method"]], rows[CURRENT.tag]
    xs = [ita_of((res.get("orig") or {}).get(best["method"])) for res in r["got_ff"].values() if res]
    median = float(np.nanmedian(xs))
    # шкала Монка: середина «мирового» набора — между тонами 5 и 6 (одна точка привязки)
    shift = round((MONK_ITA[4] + MONK_ITA[5]) / 2 - median, 1)
    groups_lfw = by_person(r["got_lfw"], r["lfw"], best["method"], "test")
    out = {"method": best["method"], "light_above": light, "dark_below": dark, "monk_shift": shift,
           "chosen": {k: chosen[k] for k in ("select", "test", "perturb", "coverage_lfw", "coverage_ff")},
           "current": {"method": CURRENT.tag, **{k: current[k] for k in ("select", "test", "coverage_lfw")},
                       "perturb": perturb_metrics(r["got_ff"], CURRENT.tag, cur_light, cur_dark)},
           "lfw_test_same_group": group_agreement(groups_lfw, light, dark),
           "by_fairface_label": race_table(r["got_ff"], r["ff"], best["method"], light, dark),
           "top": [{"method": x["method"], "icc_select": x["select"].get("icc"), "icc_test": x["test"].get("icc"),
                    "perturb": x["perturb"].get("mean")}
                   for x in sorted(rows.values(), key=lambda x: -x["select"].get("icc", 0))[:10]]}
    if data_dir:
        dbg = db_persons(data_dir, r["m"], [best["method"], CURRENT.tag], log=log)
        out["db_persons"] = {t: {**icc(g), "same_group": group_agreement(g, light, dark)} for t, g in dbg.items()}
    log(f"[+] тон кожи: {best['method']} — ICC LFW {chosen['test'].get('icc')} (было {current['test'].get('icc')}), "
        f"уход на порчах {chosen['perturb'].get('mean')}° (было {current['perturb'].get('mean')}°); "
        f"светлая > {light}°, тёмная < {dark}°")
    return out


def choose(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Лучший ICC на LFW-select среди способов, отвечающих не реже 95 % лучшего; из равных в пределах
    ``TIE`` — меньший уход тона на искусственных порчах."""
    best_cov = max(x["coverage_lfw"] for x in rows)
    ok = [x for x in rows if x["coverage_lfw"] >= 0.95 * best_cov and "icc" in x["select"]]
    top = max(x["select"]["icc"] for x in ok)
    pool = [x for x in ok if x["select"]["icc"] >= top - TIE]
    return min(pool, key=lambda x: x["perturb"].get("mean", 99.0))

