"""Кадр кропа лица «как на документы»: общая рамка моделей, запас, пропорция 3:4, выравнивание к 0°.

Решение владельца (2026-10-29): кадр — по самому лицу, без лишнего фона.

* Лицо — общая рамка всех детекторов (``face_detections``: YuNet, SCRFD, MediaPipe…) и
  итоговой рамки лица: самые левая, верхняя, правая и нижняя границы. Рамка детектора, которая
  с итоговой почти не пересекается (IoU < ``AGREE_IOU``), — чужое лицо или сбой, не в счёт.
* Рамка увеличивается на ``expand`` (0.4 — на 40 % по ширине и высоте), но каждый её край — не
  дальше ``max_margin`` (0.3 — 30 % размера лица) от итоговой рамки лица: когда один детектор
  обвёл лицо намного шире остальных, запас не раздувается вслед за ним. Затем кадр дополняется
  до 3:4 (ширина : высота) — как фото на паспорт. Свободная высота делится: ``top_share`` — над
  лицом (лоб, волосы), остальное — под подбородком.
* Наклон набок выпрямляется поворотом вокруг центра лица (угол — ``pose/level.py``). Кадр
  никогда не сдвигается и не сужается: лицо всегда на своём месте в кадре, а часть кадра за
  краем фото (лицо у края, поворот) заливается чёрным (прозрачным — у снимков с альфой).
* Другие лица того же снимка, попавшие в кадр, размываются (``hide_others``): черты соседа
  неразличимы, своё лицо не трогается — модель, обучаемая на кропах, смотрит только на него.

Модуль без OpenCV на уровне импорта: кадр считается и для разметки (рамки на фото в дашборде).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

AGREE_IOU = 0.3  # рамка детектора пересекается с итоговой слабее — не это лицо
EXPAND = 0.15  # на сколько увеличить общую рамку моделей (доля её размера)
MAX_MARGIN = 0.3  # край кадра до 3:4 — не дальше этой доли размера лица от итоговой рамки лица
ASPECT = 0.75  # ширина / высота кадра: 3:4
TOP_SHARE = 0.55  # доля свободной высоты кадра над лицом


@dataclass(frozen=True)
class Frame:
    """Кадр в осях выпрямленного фото: поворот на ``angle`` вокруг (``cx``, ``cy``) — центра лица.

    ``angle`` — как у ``cv2.getRotationMatrix2D``: > 0 — снимок поворачивается против часовой
    (наклон головы по часовой выпрямляется). В осях исходного фото кадр — тот же прямоугольник,
    повёрнутый по часовой на ``angle`` (``corners``).
    """

    x0: int
    y0: int
    x1: int
    y1: int
    angle: float = 0.0
    cx: float = 0.0
    cy: float = 0.0

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0

    def corners(self) -> list[tuple[float, float]]:
        """Углы кадра в осях исходного фото: левый верхний, правый верхний, правый нижний, левый нижний."""
        a, b = math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle))
        out = []
        for x, y in ((self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)):
            dx, dy = x - self.cx, y - self.cy
            out.append((self.cx + a * dx - b * dy, self.cy + b * dx + a * dy))
        return out

    def inside(self, img_w: int, img_h: int) -> bool:
        """Кадр целиком внутри фото (чёрных полей не будет)."""
        return all(-0.5 <= x <= img_w + 0.5 and -0.5 <= y <= img_h + 0.5 for x, y in self.corners())

    def as_dict(self) -> dict[str, Any]:
        """Для дашборда: прямоугольник в выпрямленных осях, угол и центр поворота, углы в осях фото."""
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "angle": round(self.angle, 2),
                "cx": round(self.cx, 1), "cy": round(self.cy, 1),
                "corners": [[round(x, 1), round(y, 1)] for x, y in self.corners()]}

    def cut(self, image: Any) -> Any:
        """Вырезать кадр (BGR или BGRA): поворот вокруг центра лица, за краем фото — чёрное/прозрачное."""
        import cv2

        w, h = self.size
        m = cv2.getRotationMatrix2D((self.cx, self.cy), self.angle, 1.0)
        m[0, 2] -= self.x0
        m[1, 2] -= self.y0
        channels = 1 if image.ndim == 2 else image.shape[2]
        return cv2.warpAffine(image, m, (max(1, w), max(1, h)), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0,) * min(4, channels))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def attach_boxes(query_all: Callable[..., Sequence[Any]], faces: Iterable[dict[str, Any]]) -> None:
    """Каждому лицу — ``boxes``: рамки детекторов (``face_detections``), совпавшие с ним; ``query_all(sql, params)``."""
    faces = list(faces)
    ids = sorted({int(f["face_id"]) for f in faces if f.get("face_id") is not None})
    found: dict[int, list[tuple[str, float, float, float, float]]] = {}
    for i in range(0, len(ids), 900):
        part = ids[i:i + 900]
        rows = query_all(f"SELECT face_id, model_name, x, y, w, h FROM face_detections "
                         f"WHERE face_id IN ({', '.join('?' * len(part))}) ORDER BY det_id", part)
        for r in rows:
            if None not in (r["x"], r["y"], r["w"], r["h"]):
                found.setdefault(int(r["face_id"]), []).append(
                    (str(r["model_name"]), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))
    for f in faces:
        f["boxes"] = found.get(int(f["face_id"]), []) if f.get("face_id") is not None else []


def extent(face: dict[str, Any]) -> tuple[float, float, float, float]:
    """Общая рамка лица (x0, y0, x1, y1): итоговая рамка и согласные с ней рамки детекторов."""
    box = (float(face["x"]), float(face["y"]), float(face["w"]), float(face["h"]))
    x0, y0, x1, y1 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    for _name, bx, by, bw, bh in face.get("boxes") or []:
        if bw <= 0 or bh <= 0 or _iou(box, (bx, by, bw, bh)) < AGREE_IOU:
            continue
        x0, y0, x1, y1 = min(x0, bx), min(y0, by), max(x1, bx + bw), max(y1, by + bh)
    return x0, y0, x1, y1


def _grow(e0: float, e1: float, c0: float, c: float, expand: float, max_margin: float) -> tuple[float, float]:
    """Отрезок общей рамки [e0, e1], увеличенный на ``expand``; край — не дальше ``max_margin`` лица [c0, c0 + c]."""
    pad = max(1.0, e1 - e0) * max(0.0, expand) / 2.0
    lo, hi = e0 - pad, e1 + pad
    if max_margin > 0:
        lo, hi = max(lo, c0 - max_margin * c), min(hi, c0 + c + max_margin * c)
    return lo, max(hi, lo + 1.0)


def id_frame(face: dict[str, Any], *, angle: float = 0.0, expand: float = EXPAND, aspect: float = ASPECT,
             top_share: float = TOP_SHARE, max_margin: float = MAX_MARGIN) -> Frame:
    """Кадр «как на документы» для лица (см. описание модуля); ``max_margin`` ≤ 0 — без ограничения запаса."""
    ex0, ey0, ex1, ey1 = extent(face)
    fx, fy, fw, fh = (float(face[k]) for k in ("x", "y", "w", "h"))
    gx0, gx1 = _grow(ex0, ex1, fx, fw, expand, max_margin)
    gy0, gy1 = _grow(ey0, ey1, fy, fh, expand, max_margin)
    gw, gh = gx1 - gx0, gy1 - gy0
    aspect = min(max(aspect, 0.2), 5.0)
    width = max(gw, gh * aspect)
    height = width / aspect
    left = (gx0 + gx1) / 2.0 - width / 2.0
    top = gy0 - min(max(top_share, 0.0), 1.0) * (height - gh)
    x0, y0 = int(round(left)), int(round(top))
    return Frame(x0, y0, x0 + max(2, int(round(width))), y0 + max(2, int(round(height))), float(angle),
                 *face_center(face))


def square_frame(box: tuple[float, float, float, float], face: dict[str, Any], *, margin: float,
                 angle: float = 0.0) -> Frame:
    """Квадрат вокруг ``box`` (x0, y0, x1, y1) с полем ``margin`` (режим ``tight``)."""
    bx0, by0, bx1, by1 = box
    side = max(bx1 - bx0, by1 - by0) * (1 + 2 * margin)
    x0, y0 = int(round((bx0 + bx1) / 2 - side / 2)), int(round((by0 + by1) / 2 - side / 2))
    side_i = max(2, int(round(side)))
    return Frame(x0, y0, x0 + side_i, y0 + side_i, float(angle), *face_center(face))


def face_center(face: dict[str, Any]) -> tuple[float, float]:
    return float(face["x"]) + float(face["w"]) / 2.0, float(face["y"]) + float(face["h"]) / 2.0


def frames_overlap(frame: Frame, box: tuple[float, float, float, float]) -> Optional[tuple[float, float, float, float]]:
    """Часть ``box`` (x0, y0, x1, y1 в осях фото) в осях кропа ``frame`` — или None, если не пересекаются."""
    a, b = math.cos(math.radians(frame.angle)), math.sin(math.radians(frame.angle))
    pts = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        dx, dy = x - frame.cx, y - frame.cy
        # в выпрямленные оси (как cv2.getRotationMatrix2D) и в оси кропа
        pts.append((frame.cx + a * dx + b * dy - frame.x0, frame.cy - b * dx + a * dy - frame.y0))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    w, h = frame.size
    x0, y0, x1, y1 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


# --- размытие соседних лиц в кропе -------------------------------------------------------------
HIDE_GROW = 1.1  # эллипс соседа — общая рамка его детекторов с запасом
KEEP_GROW = 1.3  # эллипс своего лица (с запасом) — не размывается никогда


def attach_others(query_all: Callable[..., Sequence[Any]], faces: Iterable[dict[str, Any]],
                  skip: Iterable[str] = ()) -> None:
    """Каждому лицу — ``others``: остальные лица того же снимка (с рамками детекторов) для ``hide_others``.

    Нужны ``face_id`` и ``sha256``; ``skip`` — причины отказа, при которых это не лицо (ложные срабатывания).
    """
    faces = [f for f in faces if f.get("sha256")]
    shas = sorted({str(f["sha256"]) for f in faces})
    skip = sorted(set(skip))
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for i in range(0, len(shas), 900):
        part = shas[i:i + 900]
        cond = f" AND COALESCE(reject_reason, '') NOT IN ({', '.join('?' * len(skip))})" if skip else ""
        for r in query_all(f"SELECT face_id, sha256, x, y, w, h FROM faces WHERE sha256 IN ({', '.join('?' * len(part))})"
                           f"{cond}", [*part, *skip]):
            by_sha.setdefault(str(r["sha256"]), []).append(
                {"face_id": int(r["face_id"]), "x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]})
    attach_boxes(query_all, [o for group in by_sha.values() for o in group])
    for f in faces:
        f["others"] = [o for o in by_sha.get(str(f["sha256"]), []) if o["face_id"] != f.get("face_id")]


def neighbours(frame: Frame, others: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Чужие лица, хоть краем попавшие в кадр."""
    return [o for o in others if frames_overlap(frame, extent(o)) is not None]


def others_key(frame: Frame, others: Iterable[dict[str, Any]]) -> str:
    """Подпись размытых соседей (номера лиц): сменились — кроп пересобирается."""
    return ",".join(str(o["face_id"]) for o in sorted(neighbours(frame, others), key=lambda o: o["face_id"]))


def hide_others(image: Any, frame: Frame, face: dict[str, Any], others: Iterable[dict[str, Any]]) -> tuple[Any, Frame, int]:
    """Размыть в кадре чужие лица; своё лицо (эллипс с запасом ``KEEP_GROW``) не трогается.

    Работает в осях фото и только на куске вокруг кадра: → (кусок фото, кадр в его осях, сколько лиц
    размыто). Соседей нет — исходное фото и тот же кадр. Прозрачность (BGRA) не размывается.
    """
    hits = neighbours(frame, others)
    if not hits:
        return image, frame, 0
    import cv2
    import numpy as np

    img_h, img_w = image.shape[:2]
    axes = [((x1 - x0) / 2 * HIDE_GROW, (y1 - y0) / 2 * HIDE_GROW) for x0, y0, x1, y1 in map(extent, hits)]
    size = max(2 * ax for ax, _ in axes)
    fw, fh = frame.size
    sigma = float(np.clip(size / 8, 3.0, max(3.0, min(fw, fh) / 14)))  # черты соседа неразличимы, фон не в кашу
    feather = max(3, int(size / 10)) | 1
    soft = max(3, int(size / 8)) | 1
    pad = int(3 * sigma + 2 * max(feather, soft)) + 2
    xs, ys = [p[0] for p in frame.corners()], [p[1] for p in frame.corners()]
    rx0, ry0 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    rx1, ry1 = min(img_w, int(math.ceil(max(xs))) + pad), min(img_h, int(math.ceil(max(ys))) + pad)
    if rx1 <= rx0 or ry1 <= ry0:
        return image, frame, 0
    part = image[ry0:ry1, rx0:rx1].copy()
    ph, pw = part.shape[:2]

    def ellipse(box: tuple[float, float, float, float], ax: float, ay: float) -> Any:
        m = np.zeros((ph, pw), np.float32)
        cx, cy = (box[0] + box[2]) / 2 - rx0, (box[1] + box[3]) / 2 - ry0
        cv2.ellipse(m, (int(round(cx)), int(round(cy))), (max(1, int(ax)), max(1, int(ay))), 0, 0, 360, 1.0, -1)
        return m

    mask = np.zeros((ph, pw), np.float32)
    for o, (ax, ay) in zip(hits, axes, strict=True):
        mask = np.maximum(mask, ellipse(extent(o), ax, ay))
    own = extent(face)
    keep = ellipse(own, (own[2] - own[0]) / 2 * KEEP_GROW, (own[3] - own[1]) / 2 * KEEP_GROW)
    keep = cv2.GaussianBlur(keep, (soft * 2 + 1, soft * 2 + 1), 0)
    mask = np.clip(mask - keep, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)[:, :, None]
    color = part[:, :, :3] if part.ndim == 3 else part[:, :, None]
    blurred = cv2.GaussianBlur(color, (0, 0), sigma)
    if blurred.ndim == 2:
        blurred = blurred[:, :, None]
    mixed = color.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask
    mixed = np.clip(np.rint(mixed), 0, 255).astype(part.dtype)
    if part.ndim == 3:
        part[:, :, :3] = mixed
    else:
        part = mixed[:, :, 0]
    shifted = Frame(frame.x0 - rx0, frame.y0 - ry0, frame.x1 - rx0, frame.y1 - ry0, frame.angle,
                    frame.cx - rx0, frame.cy - ry0)
    return part, shifted, len(hits)
