"""Одно лицо в кадре: соседние лица закрываются — перед моделями и в кропе (D-063).

Жалоба владельца (лица №626/№627 — щека к щеке): MediaPipe, получив кроп «лицо +50 %», искал
лицо в нём сам и брал соседнее (478 точек ложились на чужое лицо); в карточке лица сосед был
виден — размытие D-055 его не прятало. Правило теперь одно на весь конвейер:

* **Голова соседа** — его общая рамка детекторов (``frame.extent``), расширенная на волосы
  (``HEAD_SIDE``/``HEAD_TOP``/``HEAD_BOTTOM``), эллипсом.
* **Своё лицо не трогается никогда**: эллипс своей рамки с запасом ``KEEP`` вычитается из маски.
  Между своим лицом и соседом граница — по «ближе к кому» (расстояние до центра в долях
  размеров голов): щека к щеке половина общей полосы — своя, половина — соседа.
* **Соседи** — другие настоящие лица того же снимка (ложные срабатывания не в счёт), чья
  голова попадает в окрестность лица ``REACH`` (самый широкий кроп моделей: MediaPipe и CLIP —
  +50 %, разбор лица — +40 %, OFIQ шире). Рамка, почти совпадающая со своей, — то же лицо
  (повторная рамка), не сосед.
* Для моделей сосед заливается нейтральным серым (``FILL``, как прозрачный фон): размытое лицо
  остаётся «лицом» для детектора MediaPipe, серое — нет. В кропе — по настройке
  ``face_crop_others``: ``blur`` (по умолчанию, D-070) — размытие по Гауссу всей головы с
  волосами; сила подбирается проверкой: детектор (YuNet, порог чувствительнее рабочего) смотрит
  кроп, пока видит чужое лицо — размытие усиливается, затем ещё ×``BLUR_EXTRA`` с запасом;
  ``cover`` — серым, ``trim`` — кадр со стороны соседа подрезается (чёрным) и остаток головы
  закрывается; ``off`` — не трогать.

Ответы моделей у лица, которому закрыли соседа, пишутся с версией ``модель + ISO_TAG``: старые
ответы (посчитанные с соседом в кадре) не совпадают по версии и пересчитываются, а лица без
соседей не пересчитываются вовсе.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from . import frame as fr

ISO_VERSION = 1
ISO_TAG = f"+iso{ISO_VERSION}"  # к версии модели/фильтра позы: ответ посчитан с закрытыми соседями
REACH = 1.4  # окрестность лица для моделей: ±REACH·max(w, h) от центра своей рамки
HEAD_SIDE = 0.35  # голова соседа: рамка лица + доля ширины с каждой стороны (уши, волосы)
HEAD_TOP = 0.6  # … + доля высоты сверху (лоб, волосы)
HEAD_BOTTOM = 0.3  # … + доля высоты снизу (подбородок, борода)
KEEP = 1.12  # своё лицо: эллипс рамки × KEEP — не закрывается никогда
FILL = (128, 128, 128)  # нейтральный серый (как заливка прозрачного фона, decode.ALPHA_FILL)
MODES = ("cover", "trim", "blur", "off")
BLUR_START = 1 / 6  # начальная сигма размытия: доля размера головы соседа
BLUR_GROW = 1.6  # детектор ещё видит чужое лицо — сигма × столько
BLUR_STEPS = 8  # не больше стольких усилений
BLUR_EXTRA = 1.5  # детектор перестал видеть лицо — ещё сильнее, с запасом (просьба владельца)
BLUR_SCORE = 0.3  # порог проверочного детектора: чувствительнее рабочего (лицо «едва видно» — тоже лицо)
_CHECKER: dict[str, Any] = {}

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 в осях фото


def tag(covered: int) -> str:
    """Приписка к версии модели: соседей закрыли — ``ISO_TAG``, иначе пусто."""
    return ISO_TAG if covered else ""


def head_box(face: dict[str, Any]) -> Box:
    """Голова лица с волосами: общая рамка детекторов, расширенная на ``HEAD_*``."""
    x0, y0, x1, y1 = fr.extent(face)
    w, h = x1 - x0, y1 - y0
    return x0 - HEAD_SIDE * w, y0 - HEAD_TOP * h, x1 + HEAD_SIDE * w, y1 + HEAD_BOTTOM * h


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def same_face(face: dict[str, Any], other: dict[str, Any]) -> bool:
    """Рамка ``other`` — то же лицо (повторная рамка): сильно пересекается или центр внутри своей."""
    a, b = fr.extent(face), fr.extent(other)
    ox, oy = _center(b)
    if a[0] <= ox <= a[2] and a[1] <= oy <= a[3]:
        return True
    return fr._iou((a[0], a[1], a[2] - a[0], a[3] - a[1]), (b[0], b[1], b[2] - b[0], b[3] - b[1])) >= fr.AGREE_IOU


def _intersects(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def reach_box(face: dict[str, Any], reach: float = REACH) -> Box:
    """Окрестность лица, которую видят модели (квадрат вокруг центра своей рамки)."""
    x, y, w, h = (float(face[k]) for k in ("x", "y", "w", "h"))
    half = reach * max(w, h)
    cx, cy = x + w / 2.0, y + h / 2.0
    return cx - half, cy - half, cx + half, cy + half


def neighbours(face: dict[str, Any], others: Iterable[dict[str, Any]], area: Optional[Box] = None) -> list[dict[str, Any]]:
    """Соседи, чья голова попадает в ``area`` (по умолчанию — окрестность моделей ``reach_box``)."""
    area = reach_box(face) if area is None else area
    own = face.get("face_id")
    return [o for o in others
            if (own is None or o.get("face_id") != own) and not same_face(face, o) and _intersects(head_box(o), area)]


def _ellipse(box: Box, grow: float = 1.0) -> tuple[float, float, float, float]:
    """Эллипс по рамке: центр и полуоси (вписан в рамку, × ``grow``)."""
    cx, cy = _center(box)
    return cx, cy, max(1.0, (box[2] - box[0]) / 2.0 * grow), max(1.0, (box[3] - box[1]) / 2.0 * grow)


def _dist(xx: np.ndarray, yy: np.ndarray, e: tuple[float, float, float, float]) -> np.ndarray:
    """Расстояние до центра эллипса в долях его полуосей (1 — на границе)."""
    cx, cy, ax, ay = e
    return np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)


def _grid(region: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    rx0, ry0, rx1, ry1 = region
    ys, xs = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
    return xs + 0.5, ys + 0.5


def face_box(face: dict[str, Any]) -> Box:
    """Итоговая рамка лица (консенсус детекторов) — x0, y0, x1, y1."""
    x, y, w, h = (float(face[k]) for k in ("x", "y", "w", "h"))
    return x, y, x + w, y + h


def keep_mask(face: dict[str, Any], region: tuple[int, int, int, int],
              hits: Sequence[dict[str, Any]] = ()) -> np.ndarray:
    """Своё лицо в ``region`` (x0, y0, x1, y1 в осях фото): 1 — не трогать никогда.

    Эллипс итоговой рамки (не общей рамки детекторов — у пары щека к щеке широкая рамка одного
    детектора заходит на лицо соседа); запас до ``KEEP`` — только там, где точка ближе к своему
    лицу, чем к лицу соседа из ``hits``.
    """
    xx, yy = _grid(region)
    d_own = _dist(xx, yy, _ellipse(face_box(face)))
    keep = d_own <= 1.0
    margin = d_own <= KEEP
    for o in hits:
        margin &= d_own <= _dist(xx, yy, _ellipse(face_box(o)))
    return (keep | margin).astype(np.float32)


def cover_mask(face: dict[str, Any], hits: Sequence[dict[str, Any]], region: tuple[int, int, int, int]) -> np.ndarray:
    """Где закрыть соседей (0/1) в ``region``: голова соседа с волосами — там, где точка ближе к лицу
    соседа, чем к своему (расстояния в долях размеров лиц: граница посередине между ними; свои
    волосы над своим лицом остаются)."""
    xx, yy = _grid(region)
    d_own = _dist(xx, yy, _ellipse(face_box(face)))
    mask = np.zeros(xx.shape, np.float32)
    for o in hits:
        inside = _dist(xx, yy, _ellipse(head_box(o))) <= 1.0
        mask = np.maximum(mask, (inside & (_dist(xx, yy, _ellipse(face_box(o))) < d_own)).astype(np.float32))
    return mask


def trim_mask(face: dict[str, Any], hits: Sequence[dict[str, Any]], region: tuple[int, int, int, int]) -> np.ndarray:
    """Кадр, подрезанный со стороны каждого соседа (0/1): всё за прямой между своим лицом и соседом.

    Прямая — вертикальная (сосед сбоку) или горизонтальная (сосед сверху/снизу): посередине между
    краем своего лица (эллипс ``KEEP``) и ближним краем лица соседа, но не ближе края своего — своё
    лицо она не задевает никогда.
    """
    xx, yy = _grid(region)
    ox0, oy0, ox1, oy1 = face_box(face)
    ocx, ocy = (ox0 + ox1) / 2.0, (oy0 + oy1) / 2.0
    ohw, ohh = (ox1 - ox0) / 2.0 * KEEP, (oy1 - oy0) / 2.0 * KEEP
    mask = np.zeros(xx.shape, np.float32)
    for o in hits:
        nx0, ny0, nx1, ny1 = face_box(o)
        dx, dy = (nx0 + nx1) / 2.0 - ocx, (ny0 + ny1) / 2.0 - ocy
        if abs(dx) / max(1.0, ohw) >= abs(dy) / max(1.0, ohh):  # сбоку: режем по x
            edge, near, coord, sign = ohw, (nx0 - ocx if dx > 0 else ocx - nx1), xx - ocx, 1.0 if dx > 0 else -1.0
        else:  # сверху или снизу: режем по y
            edge, near, coord, sign = ohh, (ny0 - ocy if dy > 0 else ocy - ny1), yy - ocy, 1.0 if dy > 0 else -1.0
        cut = max(edge, (edge + near) / 2.0)
        mask = np.maximum(mask, (coord * sign > cut).astype(np.float32))
    return mask


def _feather(mask: np.ndarray, size: float) -> np.ndarray:
    import cv2

    k = max(1, int(size)) | 1
    return cv2.GaussianBlur(mask, (k * 2 + 1, k * 2 + 1), 0) if k > 1 else mask


def _blend(part: np.ndarray, mask: np.ndarray, paint: np.ndarray) -> None:
    """Смешать цвет ``part`` (BGR/BGRA, на месте) с ``paint`` по маске; альфа не меняется."""
    color = part[:, :, :3] if part.ndim == 3 else part[:, :, None]
    m = mask[:, :, None]
    mixed = color.astype(np.float32) * (1.0 - m) + paint.astype(np.float32) * m
    mixed = np.clip(np.rint(mixed), 0, 255).astype(part.dtype)
    if part.ndim == 3:
        part[:, :, :3] = mixed
    else:
        part[:, :] = mixed[:, :, 0]


def paint(part: np.ndarray, face: dict[str, Any], hits: Sequence[dict[str, Any]],
          region: tuple[int, int, int, int], mode: str = "cover") -> None:
    """Закрыть соседей ``hits`` на куске фото ``part`` (его место в фото — ``region``), на месте.

    ``cover`` — серым, ``trim`` — чёрная полоса со стороны соседа + серым остаток головы,
    ``blur`` — сильное размытие головы (черт не различить). Своё лицо не меняется ни на пиксель.
    """

    if mode == "off" or not hits:
        return
    size = max(max(b[2] - b[0], b[3] - b[1]) for b in map(head_box, hits))
    keep = keep_mask(face, region, hits)
    channels = 1 if part.ndim == 2 else 3
    mask = _feather(cover_mask(face, hits, region), size / 40) * (1.0 - keep)
    if mode == "blur":
        color = np.ascontiguousarray(part[:, :, :3] if part.ndim == 3 else part)
        sigma = max(4.0, size * BLUR_START)
        checker = _checker()
        for _ in range(BLUR_STEPS):
            if checker is None:
                sigma = max(sigma, size / 3.0)  # проверить нечем — заведомо сильное размытие
                break
            trial = part.copy()
            _blend(trial, mask, _strong_blur(color, sigma))
            if not _foreign_faces(checker, trial, face, region):
                break
            sigma *= BLUR_GROW
        _blend(part, mask, _strong_blur(color, sigma * BLUR_EXTRA))
        return
    gray = np.empty(part.shape[:2] + (channels,), np.uint8)
    gray[:] = FILL[:channels]
    _blend(part, mask, gray)
    if mode == "trim":
        cut = trim_mask(face, hits, region) * (1.0 - keep)
        _blend(part, cut, np.zeros_like(gray))


def _strong_blur(color: np.ndarray, sigma: float) -> np.ndarray:
    """Размытие по Гауссу с сигмой ``sigma`` (BGR или серое → BGR/1 канал с осью каналов).

    Большая сигма считается на уменьшенной копии (то же размытие, в разы быстрее).
    """
    import cv2

    h, w = color.shape[:2]
    if sigma >= 2.0 * max(h, w):
        # размытие шире самого куска — это уже ровный средний цвет (а ядро такой ширины считалось бы минутами)
        mean = color.reshape(-1, 1 if color.ndim == 2 else color.shape[2]).mean(axis=0)
        out = np.empty(color.shape, color.dtype)
        out[...] = np.round(mean).astype(color.dtype) if color.ndim == 3 else np.round(mean[0]).astype(color.dtype)
        return out if out.ndim == 3 else out[:, :, None]
    # большая сигма — на уменьшенной копии; узкий кусок уменьшается, насколько позволяет меньшая сторона
    # (раньше узкий кусок с огромной сигмой размывался в полном размере — минуты на одно лицо)
    f = min(max(1.0, sigma / 8.0), max(1.0, min(h, w) / 4.0))
    if f > 1.0:
        small = cv2.resize(color, (max(1, int(round(w / f))), max(1, int(round(h / f)))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out = cv2.GaussianBlur(color, (0, 0), sigma)
    return out if out.ndim == 3 else out[:, :, None]


def _checker() -> Optional[Any]:
    """Проверочный детектор (YuNet с порогом ``BLUR_SCORE``) — свой на поток; весов нет — None."""
    import threading

    key = f"det-{threading.get_ident()}"
    if key not in _CHECKER:
        det = None
        try:
            from . import models
            from .detectors import YuNetDetector

            if models.is_available("yunet"):
                det = YuNetDetector(models.model_path("yunet"), score_threshold=BLUR_SCORE)
        except Exception:  # noqa: BLE001 — нет проверки: размытие берётся заведомо сильным
            det = None
        _CHECKER[key] = det
    return _CHECKER[key]


def _foreign_faces(checker: Any, part: np.ndarray, face: dict[str, Any], region: tuple[int, int, int, int]) -> bool:
    """Видит ли детектор на куске ``part`` лицо, кроме своего (центр вне своего эллипса ×KEEP)."""
    import cv2

    img = part
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = np.ascontiguousarray(img[:, :, :3])
    own = _ellipse(face_box(face), KEEP)
    try:
        found = checker.detect(np.ascontiguousarray(img))
    except Exception:  # noqa: BLE001 — проверка не удалась: считаем, что лицо ещё видно (размыть сильнее)
        return True
    for d in found:
        cx, cy = region[0] + d.x + d.w / 2.0, region[1] + d.y + d.h / 2.0
        if float(_dist(np.float32(cx), np.float32(cy), own)) > 1.0:
            return True
    return False


def isolate(bgr: np.ndarray, face: dict[str, Any], others: Optional[Iterable[dict[str, Any]]],
            *, mode: str = "cover") -> tuple[np.ndarray, int]:
    """Снимок для моделей этого лица: соседние головы закрыты (копия), своё лицо — как было.

    Соседей нет — тот же снимок без копирования. Вернуть (снимок, сколько соседей закрыто).
    """
    hits = neighbours(face, others or [])
    if not hits or mode == "off":
        return bgr, 0
    img_h, img_w = bgr.shape[:2]
    area = reach_box(face)
    boxes = [head_box(o) for o in hits]
    rx0 = max(0, int(math.floor(max(area[0], min(b[0] for b in boxes)))))
    ry0 = max(0, int(math.floor(max(area[1], min(b[1] for b in boxes)))))
    rx1 = min(img_w, int(math.ceil(min(area[2], max(b[2] for b in boxes)))))
    ry1 = min(img_h, int(math.ceil(min(area[3], max(b[3] for b in boxes)))))
    if rx1 <= rx0 or ry1 <= ry0:
        return bgr, 0
    out = bgr.copy()
    paint(out[ry0:ry1, rx0:rx1], face, hits, (rx0, ry0, rx1, ry1), mode)
    return out, len(hits)


# --- лица снимка из базы ---------------------------------------------------------------------


def with_others(query_all: Callable[..., Sequence[Any]], faces: Iterable[Any],
                skip: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Строки ``faces`` → словари с рамками детекторов и ``others`` (остальные лица того же снимка).

    Нужны face_id, sha256, x, y, w, h, reject_reason; лица со ``skip`` (ложные срабатывания) —
    ничьи не соседи. Соседи берутся только из переданных строк: давать все лица снимка.
    """
    skip = set(skip)
    rows = [{"face_id": int(f["face_id"]), "sha256": str(f["sha256"]), "x": f["x"], "y": f["y"], "w": f["w"],
             "h": f["h"], "reject_reason": f["reject_reason"]} for f in faces]
    fr.attach_boxes(query_all, rows)
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if (r["reject_reason"] or "") not in skip:
            by_sha.setdefault(r["sha256"], []).append(r)
    for r in rows:
        r["others"] = [o for o in by_sha.get(r["sha256"], []) if o["face_id"] != r["face_id"]]
    return rows


def image_faces(query_all: Callable[..., Sequence[Any]], sha256: str, skip: Iterable[str] = ()) -> dict[int, dict[str, Any]]:
    """Лица снимка (с рамками и ``others``) по номеру лица."""
    rows = query_all("SELECT face_id, sha256, x, y, w, h, reject_reason FROM faces WHERE sha256 = ?", (sha256,))
    return {f["face_id"]: f for f in with_others(query_all, rows, skip)}


def face_tags(query_all: Callable[..., Sequence[Any]], skip: Iterable[str] = ()) -> dict[int, str]:
    """Каждому лицу базы — приписка версии по нынешним соседям (``tag``): «+iso» или пусто.

    Для проверки «ответ посчитан на нынешнем входе»: лицо с соседями ждёт версию ``+iso``.
    """
    rows = query_all("SELECT face_id, sha256, x, y, w, h, reject_reason FROM faces", ())
    count: dict[str, int] = {}
    for r in rows:
        count[str(r["sha256"])] = count.get(str(r["sha256"]), 0) + 1
    out = {int(r["face_id"]): "" for r in rows}
    skip = set(skip)
    for f in with_others(query_all, [r for r in rows if count[str(r["sha256"])] > 1], skip):
        if (f["reject_reason"] or "") not in skip:  # ложному лицу модели не считаются
            out[f["face_id"]] = tag(len(neighbours(f, f["others"])))
    return out
