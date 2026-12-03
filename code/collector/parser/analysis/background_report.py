"""PDF-отчёт «фон как на паспорт» (D-091, D-093): до / после на реальных лицах базы.

``python -m scraper bg-report`` (или задача «Отчёт по фону (PDF)» в «Управлении») → ``export/background-
report-<время>.pdf``: первая страница — как устроено, настройки и сводка анализа границ; дальше по 4 лица на
странице: исходный кроп · белый фон · маска выреза (чёрно-белая, как хранится) · маска поверх снимка с линией
лица (зелёная — по точкам), под ними — сайт, номер лица, движок и числа: человек не тронут, линия лица,
доля фона, проверка выреза.

Лица — годные (как «Лица → Годные»), по очереди с разных сайтов, лучшие по качеству. Исходники и базы не
меняются; файлы не пишутся никуда, кроме самого отчёта.
"""

from __future__ import annotations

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


BAD_BACKGROUND = 60.0  # однородность фона ICAO ниже — фон «не под паспорт» (пёстрый, предметы, люди)


def _domains(collector_path: Optional[str], image_ids: list[int]) -> dict[int, str]:
    import sqlite3

    if not collector_path or not os.path.isfile(collector_path) or not image_ids:
        return {}
    conn = sqlite3.connect(f"file:{collector_path}?mode=ro", uri=True)
    try:
        out = {}
        for i in range(0, len(image_ids), 900):
            part = image_ids[i:i + 900]
            for image_id, dom in conn.execute(f"SELECT image_id, domain FROM images WHERE image_id IN "
                                              f"({', '.join('?' * len(part))})", part):
                out[int(image_id)] = (dom or "?").removeprefix("www.")
        return out
    finally:
        conn.close()


def _interleave(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_site: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_site.setdefault(it.get("domain") or "?", []).append(it)
    out: list[dict[str, Any]] = []
    while len(out) < limit and any(by_site.values()):
        for site in sorted(by_site, key=lambda d: -len(by_site[d])):
            if by_site[site] and len(out) < limit:
                out.append(by_site[site].pop(0))
    return out


def pick_faces(db: Any, cfg: Any, *, collector_path: Optional[str], limit: int,
               domain: Optional[str] = None, bad_share: float = 0.75) -> list[dict[str, Any]]:
    """Лица для отчёта: ¾ — с изначально неподходящим фоном (однородность ICAO < 60: пёстрый, предметы,
    люди; голова в анфас по фильтру поворота), остальное — годные лучшего качества; по очереди с разных сайтов."""
    from . import search
    from .quality import NOT_REAL_FACES

    false = sorted(NOT_REAL_FACES)
    rows = db.query_all(
        f"""SELECT f.face_id, f.image_id, MIN(p.value_num) AS bg FROM face_attribute_predictions p
              JOIN faces f ON f.face_id = p.face_id
              JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected'
              JOIN face_pose_decision d ON d.face_id = f.face_id AND d.decision = 'keep'
             WHERE p.attribute = 'icao_background'
               AND COALESCE(f.reject_reason, '') NOT IN ({', '.join('?' * (len(false) + 2))})
             GROUP BY f.face_id HAVING bg < ? ORDER BY bg LIMIT ?""",
        (*false, "duplicate", "source_deleted", BAD_BACKGROUND, max(limit * 20, 400)))
    doms = _domains(collector_path, [int(r["image_id"]) for r in rows if r["image_id"] is not None])
    bad = [{"face_id": int(r["face_id"]), "domain": doms.get(int(r["image_id"] or 0), "?"), "bad_background": True}
           for r in rows]
    if domain:
        bad = [b for b in bad if domain in b["domain"]]
    out = _interleave(bad, int(round(limit * bad_share)))
    params: dict[str, Any] = {"status": "good"}
    if domain:
        params["domain"] = domain
    res = search.search(db, search.Query.from_params(params), cfg, sort="quality", limit=max(limit * 20, 200),
                        collector_path=collector_path)
    taken = {o["face_id"] for o in out}
    good = [it for it in res["items"] if int(it["face_id"]) not in taken]
    return out + _interleave(good, limit - len(out))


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
    from .background import frame_outside

    frame = crop_frame(face, crop)[0]
    return face_crop(bgr, face, crop)[0], frame, {**face, "_outside": frame_outside(frame, bgr.shape)}


def _overlay(bgr: np.ndarray, mask: np.ndarray, oval: np.ndarray) -> np.ndarray:
    """Маска поверх снимка: фон затемнён, линия лица — зелёным."""
    import cv2

    shade = (bgr.astype(np.float32) * (0.25 + 0.75 * (mask > 0)[..., None])).astype(np.uint8)
    contours, _ = cv2.findContours(oval.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(shade, contours, -1, (60, 220, 60), max(1, bgr.shape[0] // 250))
    return shade


def build(cfg: Any, *, analysis_path: str, collector_path: Optional[str], data_dir: str, out_path: str,
          limit: int = 40, domain: Optional[str] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    import cv2
    from PIL import Image, ImageDraw

    from ..db.connection import Database
    from .background import BgSettings, Tools, neighbour_boxes, oval_mask, passport_version
    from .folders import CropSettings

    base = BgSettings.from_config(cfg)
    tools = Tools.get(log=log, service=bool(base.service))
    if tools is None:
        raise RuntimeError("нет модели сегментации — python -m scraper models download birefnet_portrait")
    crop = CropSettings.from_config(cfg)
    db = Database(analysis_path, read_only=True)
    rows: list[dict[str, Any]] = []
    try:
        for it in pick_faces(db, cfg, collector_path=collector_path, limit=limit, domain=domain):
            got = _crop_for(db, int(it["face_id"]), crop, data_dir)
            if got is None:
                continue
            image, frame, face = got
            outside = face["_outside"]
            k = min(1.0, 900 / max(image.shape[:2]))
            if k < 1.0:
                size = (int(image.shape[1] * k), int(image.shape[0] * k))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                outside = cv2.resize(outside, size, interpolation=cv2.INTER_NEAREST)
            boxes = [tuple(v * k for v in b) for b in neighbour_boxes(frame, face, face.get("others") or [])]
            cut = passport_version(image, base, tools, boxes, outside=outside)
            points = tools.face_points(image)
            oval = oval_mask(image.shape[:2], points)
            mask_bgr = cv2.cvtColor(cut.mask_image(), cv2.COLOR_GRAY2BGR)
            rows.append({"face_id": it["face_id"], "domain": it.get("domain") or "?",
                         "check": cut.info.get("check") or {}, "bad": bool(it.get("bad_background")),
                         "images": [image, cut.image, mask_bgr, _overlay(image, cut.mask, oval)],
                         "m": cut.info, "points": cut.info.get("face_points")})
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
    engines = sorted({str(r["m"].get("engine")) for r in rows})
    first, draw = page()
    y = MARGIN
    draw.text((MARGIN, y), "Фон «как на паспорт»: до / после", font=title, fill="black")
    y += 60
    bad_n = sum(1 for r in rows if r.get("bad"))
    doubtful = [r for r in rows if r.get("check") and not r["check"].get("ok")]
    untouched = sum(1 for r in rows if r["m"].get("person_untouched"))
    text = [
        f"Лиц: {len(rows)}: {bad_n} — с изначально неподходящим фоном (пёстрый, предметы, люди; однородность ICAO "
        f"< {BAD_BACKGROUND:g}), остальные — годные лучшего качества; по очереди с разных сайтов. "
        f"{time.strftime('%d.%m.%Y %H:%M')}.",
        "",
        "Каждая строка — одно лицо, четыре картинки: 1 — исходный кроп (как в папке faces); 2 — белый фон (папка "
        "faces_bg); 3 — маска выреза, как она хранится (папка faces_mask): белое — человек, чёрное — фон; 4 — маска "
        "поверх снимка: затемнено то, что стало фоном, зелёная линия — контур лица по точкам.",
        "",
        "Как устроено: каждый пиксель — либо человек (ровно как на кропе, бит в бит), либо фон (белый). Ни "
        "размытия, ни осветления, ни смешивания на краю — граница чёткая. Маска — BiRefNet-portrait (сервис "
        "bgremove или эта машина; без весов — MediaPipe + BiSeNet), порог 0,5. Овал лица по 478 точкам — всегда "
        "человек. Чёрные поля за краем фото — фон. Соседи: пиксель — тому, к чьему лицу ближе (тело — под своей "
        "головой). Лишнее вне силуэта «голова + плечи» — фон. Остаются только куски, связанные со своим лицом.",
        "",
        "Проверка выреза: голова над лбом, симметрия головы, прямые разрезы, кто-то ещё в кадре, согласие с "
        f"MediaPipe. Сомнительных: {len(doubtful)} из {len(rows)}"
        + (" — " + ", ".join(f"№{r['face_id']}" for r in doubtful[:20]) if doubtful else "") + ".",
        "",
        f"Движок: {', '.join(engines)}. Цвет фона {base.color}.",
        "",
        "Анализ границ:",
        f"• пиксели человека не изменились (бит в бит): {untouched} из {len(rows)}",
        f"• линия лица в маске (доля контура овала): среднее {np.mean(lines):.3f}, минимум {min(lines):.3f} — по "
        f"{len(lines)} лицам с точками" if lines else "• точки лица не нашлись",
        f"• доля фона на кропе: в среднем {mean('bg_share'):.0%}" if mean("bg_share") is not None else "",
        f"• разброс яркости фона (L*): до {mean('bg_std_before'):.1f} → после {mean('bg_std_after'):.1f}"
        if mean("bg_std_before") is not None else "• фона почти нет на кропах",
        "",
        "Включить / выключить, движок, адрес сервиса, маска, цвет — «Управление → Настройки анализа → Фон «как на "
        "паспорт»». Исходные кропы остаются: photos/faces, photos/faces_bg, photos/faces_mask; в zip — faces/, "
        "faces_bg/, faces_mask/.",
    ]
    for line in text:
        for part in _wrap(draw, line, body, PAGE[0] - 2 * MARGIN):
            draw.text((MARGIN, y), part, font=body, fill="black")
            y += 34
    pages.append(first)

    cell_w = (PAGE[0] - 2 * MARGIN - 3 * 12) // 4
    head = 40
    row_h = (PAGE[1] - 2 * MARGIN - head) // ROWS
    img_h = row_h - 70
    titles = ("1. исходный кроп", "2. белый фон", "3. маска выреза", "4. маска поверх, линия лица")
    for start in range(0, len(rows), ROWS):
        pg, draw = page()
        for j, title_text in enumerate(titles):
            draw.text((MARGIN + j * (cell_w + 12), MARGIN), title_text, font=small, fill=(60, 60, 60))
        for i, r in enumerate(rows[start:start + ROWS]):
            top = MARGIN + head + i * row_h
            for j, im in enumerate(r["images"]):
                pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                pil.thumbnail((cell_w, img_h))
                pg.paste(pil, (MARGIN + j * (cell_w + 12) + (cell_w - pil.width) // 2, top))
            m = r["m"]
            chk = r.get("check") or {}
            verdict = "" if not chk else (" · вырез в порядке" if chk.get("ok") else
                                          " · СОМНИТЕЛЬНЫЙ: " + "; ".join(chk.get("reasons") or []))
            caption = (f"лицо №{r['face_id']} · {r['domain']}{' · фон не под паспорт' if r.get('bad') else ''} · "
                       f"линия лица {m.get('face_line') if m.get('face_line') is not None else 'нет точек'}{verdict}")
            caption2 = (f"{m.get('engine')} · человек не тронут: {'да' if m.get('person_untouched') else 'НЕТ'} · "
                        f"доля фона {m.get('bg_share', 0):.0%}")
            draw.text((MARGIN, top + img_h + 8), caption[:150], font=small,
                      fill=(200, 0, 0) if chk and not chk.get("ok") else "black")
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
