"""PDF-отчёт «фон как на паспорт» (D-091): до / после на реальных лицах базы — чтобы решить, какой режим брать.

``python -m scraper bg-report`` (или задача «Отчёт по фону (PDF)» в «Управлении») → ``export/background-
report-<время>.pdf``: первая страница — как устроено, настройки и сводка анализа границ; дальше по 4 лица на
странице: исходный кроп · сильное размытие и осветление · однотонный · маска с линией лица (зелёная — по
точкам, её обработка не трогает), под ними — сайт, номер лица и числа: сохранность линии лица, разброс
яркости фона до → после, светлота фона после.

Лица — годные (как «Лица → Годные»), по очереди с разных сайтов, лучшие по качеству. Исходники и базы не
меняются; файлы не пишутся никуда, кроме самого отчёта.
"""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Any, Callable, Optional

import numpy as np

PAGE = (1240, 1754)  # A4 при 150 dpi
MARGIN = 60
ROWS = 4
FONT_PATHS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/TTF/DejaVuSans.ttf", "C:\\Windows\\Fonts\\arial.ttf")


def _font(size: int) -> Any:
    from PIL import ImageFont

    for path in FONT_PATHS:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    try:
        import matplotlib  # шрифт DejaVu идёт с matplotlib (кириллица есть)

        path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    except ImportError:
        pass
    return ImageFont.load_default()


def _wrap(draw: Any, text: str, font: Any, width: int) -> list[str]:
    """Строка по словам — в ширину страницы."""
    if not text:
        return [""]
    out, cur = [], ""
    for word in text.split(" "):
        probe = f"{cur} {word}".strip()
        if cur and draw.textlength(probe, font=font) > width:
            out.append(cur)
            cur = "  " + word
        else:
            cur = probe if not cur.startswith("  ") or probe.startswith("  ") else probe
    out.append(cur)
    return out


def pick_faces(db: Any, cfg: Any, *, collector_path: Optional[str], limit: int,
               domain: Optional[str] = None) -> list[dict[str, Any]]:
    """Годные лица по очереди с разных сайтов, лучшие по качеству."""
    from . import search

    params: dict[str, Any] = {"status": "good"}
    if domain:
        params["domain"] = domain
    res = search.search(db, search.Query.from_params(params), cfg, sort="quality", limit=max(limit * 20, 200),
                        collector_path=collector_path)
    by_site: dict[str, list[dict[str, Any]]] = {}
    for it in res["items"]:
        by_site.setdefault(it.get("domain") or "?", []).append(it)
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(by_site.values()):
        for site in sorted(by_site, key=lambda d: -len(by_site[d])):
            if by_site[site] and len(out) < limit:
                out.append(by_site[site].pop(0))
    return out


def _crop_for(db: Any, face_id: int, crop: Any, data_dir: str) -> Optional[tuple[np.ndarray, Any, dict[str, Any]]]:
    from . import frame as fr
    from .decode import decode, read_bytes, to_bgr
    from .folders import crop_frame, face_crop
    from .pose import level as lv
    from .quality import NOT_REAL_FACES

    row = db.query_one("SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.landmarks_json, a.path FROM faces f "
                       "JOIN analysis_images a ON a.sha256 = f.sha256 WHERE f.face_id = ?", (face_id,))
    if row is None or not row["path"]:
        return None
    face = dict(row)
    lv.attach(db.query_all, [face])
    fr.attach_boxes(db.query_all, [face])
    fr.attach_others(db.query_all, [face], skip=NOT_REAL_FACES)
    try:
        bgr = to_bgr(decode(read_bytes(os.path.join(data_dir, face["path"]))).rgb)
    except Exception:  # noqa: BLE001 — файла нет / битый
        return None
    return face_crop(bgr, face, crop)[0], crop_frame(face, crop)[0], face


def _overlay(bgr: np.ndarray, alpha: np.ndarray, oval: np.ndarray) -> np.ndarray:
    """Маска поверх снимка: фон затемнён, линия лица — зелёным."""
    import cv2

    shade = (bgr.astype(np.float32) * (0.25 + 0.75 * alpha[..., None])).astype(np.uint8)
    contours, _ = cv2.findContours(oval.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(shade, contours, -1, (60, 220, 60), max(1, bgr.shape[0] // 250))
    return shade


def build(cfg: Any, *, analysis_path: str, collector_path: Optional[str], data_dir: str, out_path: str,
          limit: int = 40, domain: Optional[str] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    import cv2
    from PIL import Image, ImageDraw

    from ..db.connection import Database
    from .background import MODE_LABELS, BgSettings, Tools, compose, metrics, neighbour_boxes, person_alpha
    from .folders import CropSettings

    tools = Tools.get(log=log)
    if tools is None:
        raise RuntimeError("нет модели сегментации — python -m scraper models download mp_selfie")
    base = BgSettings.from_config(cfg)
    modes = {m: dataclasses.replace(base, mode=m) for m in ("blur_white", "white")}
    crop = CropSettings.from_config(cfg)
    db = Database(analysis_path, read_only=True)
    rows: list[dict[str, Any]] = []
    try:
        for it in pick_faces(db, cfg, collector_path=collector_path, limit=limit, domain=domain):
            got = _crop_for(db, int(it["face_id"]), crop, data_dir)
            if got is None:
                continue
            image, frame, face = got
            k = min(1.0, 900 / max(image.shape[:2]))
            if k < 1.0:
                image = cv2.resize(image, (int(image.shape[1] * k), int(image.shape[0] * k)), interpolation=cv2.INTER_AREA)
            boxes = [tuple(v * k for v in b) for b in neighbour_boxes(frame, face, face.get("others") or [])]
            points = tools.face_points(image)
            alpha, oval = person_alpha(image, tools.person(image), points, boxes)
            outs = {m: compose(image, alpha, s) for m, s in modes.items()}
            rows.append({"face_id": it["face_id"], "domain": it.get("domain") or "?", "images": [
                image, outs["blur_white"], outs["white"], _overlay(image, alpha, oval)],
                "m": metrics(image, outs["blur_white"], alpha, oval),
                "m_white": metrics(image, outs["white"], alpha, oval), "points": points is not None})
            if len(rows) % 10 == 0:
                log(f"[*] отчёт по фону: {len(rows)} лиц")
    finally:
        db.close()
    if not rows:
        raise RuntimeError("нет годных лиц с читаемыми снимками")

    title, body, small = _font(34), _font(22), _font(18)
    pages: list[Any] = []

    def page() -> tuple[Any, Any]:
        img = Image.new("RGB", PAGE, "white")
        return img, ImageDraw.Draw(img)

    def mean(key: str, src: str = "m") -> Optional[float]:
        vals = [r[src].get(key) for r in rows if r[src].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    lines = [vals for vals in [r["m"].get("face_line") for r in rows] if vals is not None]
    first, draw = page()
    y = MARGIN
    draw.text((MARGIN, y), "Фон «как на паспорт»: до / после", font=title, fill="black")
    y += 60
    text = [
        f"Лиц: {len(rows)} (годные, по очереди с разных сайтов, лучшие по качеству). {time.strftime('%d.%m.%Y %H:%M')}.",
        "",
        "Как устроено: маска человека — сегментация MediaPipe (волосы, лицо, кожа, одежда); овал лица",
        "по 478 точкам MediaPipe закрашен в маску целиком — внутри линии лица ничего не меняется;",
        "остаётся только этот человек (головы соседей — фон); край маски выровнен управляемым фильтром",
        "по самому снимку. Фон: сильное размытие по Гауссу (без цветов человека) и осветление — или",
        "однотонный цвет.",
        "",
        f"Настройки сейчас: режим — {MODE_LABELS.get(base.mode)}; размытие {base.blur:g} (σ = {base.blur * 25:g} % высоты",
        f"кадра); осветление {base.lighten:g}; цвет {base.color}.",
        "",
        "Анализ границ:",
        f"• линия лица сохранена (доля контура овала с маской ≥ 0,99): среднее {np.mean(lines):.3f}, "
        f"минимум {min(lines):.3f} — по {len(lines)} лицам с точками" if lines else "• точки лица не нашлись",
        f"• пиксели внутри линии лица не изменились: {sum(1 for r in rows if r['m'].get('face_untouched'))} из {len(rows)}",
        f"• разброс яркости фона (L*, стандартное отклонение): до {mean('bg_std_before'):.1f} → размытие "
        f"{mean('bg_std_after'):.1f} · однотонный {mean('bg_std_after', 'm_white'):.1f}"
        if mean("bg_std_before") is not None else "• фона почти нет на кропах",
        f"• светлота фона (L*, 100 — белый): до {mean('bg_light_before'):.0f} → размытие {mean('bg_light_after'):.0f} · "
        f"однотонный {mean('bg_light_after', 'm_white'):.0f}" if mean("bg_light_before") is not None else "",
        "",
        "Колонки на страницах: исходный кроп · сильное размытие и осветление · однотонный · маска",
        "(затемнено — фон, зелёная линия — контур лица по точкам).",
        "Включить / выключить, режим, сила размытия и осветления, цвет — «Управление → Настройки анализа →",
        "Фон «как на паспорт»». Исходные кропы остаются: photos/faces и photos/faces_bg, в zip — faces/ и faces_bg/.",
    ]
    for line in text:
        for part in _wrap(draw, line, body, PAGE[0] - 2 * MARGIN):
            draw.text((MARGIN, y), part, font=body, fill="black")
            y += 34
    pages.append(first)

    cell_w = (PAGE[0] - 2 * MARGIN - 3 * 12) // 4
    row_h = (PAGE[1] - 2 * MARGIN) // ROWS
    img_h = row_h - 70
    for start in range(0, len(rows), ROWS):
        pg, draw = page()
        for i, r in enumerate(rows[start:start + ROWS]):
            top = MARGIN + i * row_h
            for j, im in enumerate(r["images"]):
                pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                pil.thumbnail((cell_w, img_h))
                pg.paste(pil, (MARGIN + j * (cell_w + 12) + (cell_w - pil.width) // 2, top))
            m, mw = r["m"], r["m_white"]
            caption = (f"лицо №{r['face_id']} · {r['domain']} · линия лица "
                       f"{m.get('face_line') if m.get('face_line') is not None else 'нет точек'}")
            if m.get("bg_std_before") is not None:
                caption2 = (f"фон: разброс {m['bg_std_before']:.1f} → {m['bg_std_after']:.1f} (одноцв. {mw.get('bg_std_after', 0):.1f}); "
                            f"светлота {m['bg_light_before']:.0f} → {m['bg_light_after']:.0f}; доля фона {m['bg_share']:.0%}")
            else:
                caption2 = "фона на кропе почти нет"
            draw.text((MARGIN, top + img_h + 8), caption, font=small, fill="black")
            draw.text((MARGIN, top + img_h + 32), caption2, font=small, fill=(90, 90, 90))
        pages.append(pg)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".part"
    pages[0].save(tmp, "PDF", save_all=True, append_images=pages[1:], resolution=150)
    os.replace(tmp, out_path)
    return {"path": out_path, "faces": len(rows), "pages": len(pages),
            "face_line_min": min(lines) if lines else None,
            "face_line_mean": round(float(np.mean(lines)), 4) if lines else None}


__all__ = ["build", "pick_faces"]
