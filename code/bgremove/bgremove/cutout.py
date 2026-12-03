"""Вырез человека на белом фоне: чистые функции (без моделей), D-093.

Правило владельца: **внутри маски человека ни один пиксель не меняется** — лицо настоящее. Фон заменяется
цветом (по умолчанию белый) целиком; ни размытия, ни осветления, ни пересчёта цвета края. Граница — чёткая:
каждый пиксель либо человек (как на снимке), либо фон (белый).

Маска:

1. уверенность «человек» от сегментации (BiRefNet; 0…1, в размере кадра) → порог 0,5 — чёткий контур;
2. овал лица по 478 точкам (контур ``FACE_OVAL``) — всегда человек: линия лица не теряется никогда;
3. соседи: пиксель — тому, к чьему лицу он ближе (в размерах лица; ниже лица вертикаль «короче» — тело
   под своей головой); своя голова по точкам — всегда своя;
4. поле за краем исходного снимка (``outside``, по геометрии кадра) — фон;
5. лишнее вне силуэта «голова + плечи» по точкам — фон (``trim``);
6. остаются куски, связанные с овалом своего лица; мелкие дыры внутри человека закрываются.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

# контур лица MediaPipe Face Mesh (36 точек по часовой от середины лба)
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
TOP, CHIN, LEFT, RIGHT = 10, 152, 234, 454
THRESHOLD = 0.5
HOLE_SHARE = 0.004  # дыры внутри человека мельче этой доли кадра — закрыть (блик, тень, шум сегментации)

Box = tuple[float, float, float, float]


def has_points(points: Optional[np.ndarray]) -> bool:
    return points is not None and len(points) > max(RIGHT, max(FACE_OVAL))


def face_geometry(points: np.ndarray) -> dict[str, float]:
    top, chin, left, right = points[TOP], points[CHIN], points[LEFT], points[RIGHT]
    return {"face_h": float(np.hypot(*(chin - top))), "face_w": float(abs(right[0] - left[0])),
            "cx": float((left[0] + right[0]) / 2), "top_y": float(top[1]), "chin_y": float(chin[1])}


def upright(points: Optional[np.ndarray]) -> bool:
    """Лицо стоит головой вверх: подбородок ниже лба хотя бы на половину высоты лица.

    Перевёрнутый снимок (или кроп без выравнивания) давал эллипсу головы отрицательную высоту — OpenCV
    падал, и у лица не было версии на белом."""
    if not has_points(points):
        return False
    g = face_geometry(points)
    return g["chin_y"] - g["top_y"] >= 0.5 * g["face_h"] > 0 and g["face_w"] > 0


def oval_mask(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Овал лица по точкам контура (1 — внутри линии лица)."""
    import cv2

    out = np.zeros(shape, np.uint8)
    if has_points(points):
        cv2.fillPoly(out, [np.round(points[list(FACE_OVAL)]).astype(np.int32)], 1)
    return out


def head_zone(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Своя голова (эллипс от макушки ≈ 0,45 высоты лица над лбом до подбородка, шириной 1,5 лица)."""
    import cv2

    out = np.zeros(shape, np.uint8)
    if not upright(points):  # нет точек или лицо лежит / вниз головой — «макушка над лбом» не определена
        return out
    g = face_geometry(points)
    crown = g["top_y"] - 0.45 * g["face_h"]
    cv2.ellipse(out, (int(g["cx"]), int((crown + g["chin_y"]) / 2)),
                (int(0.75 * g["face_w"]), int((g["chin_y"] - crown) / 2)), 0, 0, 360, 1, -1)
    return out


def silhouette(shape: tuple[int, int], points: Optional[np.ndarray]) -> np.ndarray:
    """Где может быть этот человек: голова с запасом на пышные волосы и плечи, расширяющиеся вниз."""
    import cv2

    h, w = shape
    if not upright(points):  # лицо лежит / вниз головой: силуэт «голова над плечами» не строится — не обрезать
        return np.ones(shape, np.uint8)
    g = face_geometry(points)
    out = np.zeros(shape, np.uint8)
    crown = g["top_y"] - 0.7 * g["face_h"]
    cv2.ellipse(out, (int(g["cx"]), int((crown + g["chin_y"]) / 2)),
                (int(1.4 * g["face_w"]), int((g["chin_y"] - crown) / 2 + 0.15 * g["face_h"])), 0, 0, 360, 1, -1)
    y_neck = g["chin_y"] - 0.15 * g["face_h"]
    fw, fh, cx = g["face_w"], g["face_h"], g["cx"]
    body = np.array([[cx - 1.0 * fw, y_neck], [cx + 1.0 * fw, y_neck], [cx + 2.4 * fw, y_neck + 1.6 * fh],
                     [cx + 2.4 * fw, h + fh], [cx - 2.4 * fw, h + fh], [cx - 2.4 * fw, y_neck + 1.6 * fh]], np.int32)
    cv2.fillPoly(out, [body], 1)
    return out


def closer_to_others(shape: tuple[int, int], points: Optional[np.ndarray], others: Sequence[Box]) -> np.ndarray:
    """1 — пиксель ближе к лицу соседа (его рамка лица x0, y0, x1, y1), чем к своему.

    Расстояние до центров лиц — в одних единицах (размер своего лица): деление «в размерах каждого лица»
    отдавало крупному соседу свои волосы ниже щеки (коллаж, лицо 28247). Ниже лица вертикаль «короче»:
    тело — под своей головой."""
    h, w = shape
    if has_points(points):
        g = face_geometry(points)
        own_c, own_s = (g["cx"], (g["top_y"] + g["chin_y"]) / 2), max(1.0, g["face_h"])
    else:
        own_c, own_s = (w / 2, h * 0.45), h * 0.35
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def dist(cx: float, cy: float) -> np.ndarray:
        dy = yy - cy
        dy = np.where(dy > 0, dy * 0.35, dy)
        return np.hypot(xx - cx, dy) / own_s

    mine = dist(*own_c)
    theirs = np.full((h, w), np.inf, np.float32)
    for x0, y0, x1, y1 in others:
        theirs = np.minimum(theirs, dist((x0 + x1) / 2, (y0 + y1) / 2))
    return (theirs < mine).astype(np.uint8)


def person_mask(prob: np.ndarray, points: Optional[np.ndarray], *, neighbours: Sequence[Box] = (),
                outside: Optional[np.ndarray] = None, trim: bool = True,
                threshold: float = THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    """Чёткая маска этого человека (uint8 0/1) и овал его лица."""
    import cv2

    h, w = prob.shape
    oval = oval_mask((h, w), points)
    mask = (prob >= threshold).astype(np.uint8)
    neighbours = [b for b in neighbours if _neighbour_in_mask(mask, b)]
    if neighbours:
        own = np.maximum(oval, head_zone((h, w), points))
        mask &= np.maximum(1 - closer_to_others((h, w), points, neighbours), own).astype(np.uint8)
    if outside is not None and outside.shape == (h, w):
        mask &= (1 - (outside > 0)).astype(np.uint8)
    if trim and has_points(points):
        mask &= silhouette((h, w), points)
    mask |= oval
    seed = oval if oval.any() else _center_seed(h, w)
    count, labels = cv2.connectedComponents(mask)
    keep = set(np.unique(labels[seed > 0]).tolist()) - {0}
    if count > 1 and keep:
        mask = np.isin(labels, sorted(keep)).astype(np.uint8)
    mask = _fill_small_holes(mask, outside)
    return np.maximum(mask, oval), oval


def _neighbour_in_mask(mask: np.ndarray, box: Box, share: float = 0.5) -> bool:
    """Сосед попал в маску (модель слила двух людей в одно пятно): середина его лица — «человек».

    Если модель сама отделила соседа (середина его лица — фон), делить нечего: иначе деление по расстоянию
    отрезало свои волосы у крупного соседа рядом (коллаж, лицо 28247)."""
    h, w = mask.shape
    x0, y0, x1, y1 = box
    cx, cy, rw, rh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
    a, b = int(max(0, cx - rw)), int(min(w, cx + rw))
    c, d = int(max(0, cy - rh)), int(min(h, cy + rh))
    if b - a < 2 or d - c < 2:  # середина лица соседа вне кадра — по кадру не понять: делить
        return True
    return float(mask[c:d, a:b].mean()) >= share


def _fill_small_holes(mask: np.ndarray, outside: Optional[np.ndarray]) -> np.ndarray:
    import cv2

    h, w = mask.shape
    holes = (1 - mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    out = mask.copy()
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches and area <= HOLE_SHARE * h * w:
            region = labels == i
            if outside is not None and outside.shape == (h, w) and (outside[region] > 0).any():
                continue
            out[region] = 1
    return out


def _center_seed(h: int, w: int) -> np.ndarray:
    seed = np.zeros((h, w), np.uint8)
    seed[int(h * 0.35):int(h * 0.55), int(w * 0.4):int(w * 0.6)] = 1
    return seed


def compose(bgr: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """Человек — пиксель в пиксель как на снимке, всё остальное — ``color`` (BGR). Ничего не смешивается."""
    out = bgr[..., :3].copy()
    out[mask == 0] = np.array(color, dtype=out.dtype)
    return out


def metrics(before: np.ndarray, after: np.ndarray, mask: np.ndarray, oval: np.ndarray) -> dict[str, Any]:
    """Человек не тронут (пиксель в пиксель), линия лица в маске, доля фона."""
    import cv2

    inside = mask > 0
    out: dict[str, Any] = {"person_untouched": bool(np.array_equal(before[..., :3][inside], after[inside])),
                           "bg_share": round(float((~inside).mean()), 3)}
    if oval.any():
        edge = cv2.morphologyEx(oval, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & oval
        out["face_line"] = round(float(inside[edge > 0].mean()), 4) if edge.any() else None
    else:
        out["face_line"] = None
    return out


__all__ = ["FACE_OVAL", "person_mask", "compose", "metrics", "face_geometry", "oval_mask", "head_zone", "silhouette",
           "closer_to_others", "has_points"]
