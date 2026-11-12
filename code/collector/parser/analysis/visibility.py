"""Видимость лица по зонам (D-075): где зона должна быть — по точкам, что там видно — по разбору.

Зоны: полный овал лица, левый и правый глаз, рот, левая и правая ноздря (крыло носа с ноздрёй),
левое и правое ухо. «Левый / правый» — **с точки зрения человека на фото** (левый глаз человека
на обычном, не зеркальном снимке анфас — справа на картинке): так названы точки MediaPipe
(``LEFT_EYE`` = 263…, ``RIGHT_EYE`` = 33…). Классы разбора l_eye / r_eye здесь не различаются:
глаз ищется в своей зоне, классы обоих глаз — «свои» (так же уши).

Ожидаемая зона (где зона ДОЛЖНА быть) — по 478 точкам MediaPipe Face Landmarker: контур овала,
глаз — эллипс по уголкам с веками, внешний контур губ, половина низа носа с крылом и ноздрёй.
У ушей точек нет — ухо строится по геометрии головы: опорная точка — край овала у уха (234 /
454), оси головы — по 3D-точкам MediaPipe (вправо — между щеками, вверх — подбородок→лоб, вперёд —
к кончику носа); ухо — эллипс высотой «бровь — основание носа», шириной 0,2 ширины лица, на 0,08
ширины лица позади щеки, отогнутый от головы на 30°; его проекция на снимок — ожидаемая зона.

Что видно — по разбору лица BiSeNet (19 классов CelebAMask-HQ, веса ``parsing_r18``) и по маске
перекрытий OFIQ (FaceOcclusionSegmentation, веса ``ofiq_occlusion``, если скачаны). Видимость
зоны — меньшее из двух мер:

* **не закрыто** — доля пикселей зоны, которые разбор относит к лицу (кожа, брови, глаза, нос,
  губы, рот; прозрачные очки — тоже) **и** которые OFIQ не считает закрытыми (пятно «закрыто»
  и «не лицо» по разбору берутся, только если пятно связано с тем, что вне овала: предмет заходит
  на лицо снаружи, а пятна посреди чистого лица у обеих моделей бывают ложными — ``attached_cover``). Остальное — волосы,
  головной убор, фон / одежда / предмет — перекрытие. Разбор сам предмет у лица часто «дорисовывает»
  лицом (оранжевый микрофон у рта №4148 он назвал губами, руку — кожей): поэтому нужен второй
  взгляд — модель, обученная именно на перекрытиях. Прозрачные очки OFIQ считает перекрытием —
  для их пикселей решает разбор; тёмные (даже светлые места стёкол втрое темнее кожи) закрывают глаз
  — порог строгий, слегка тонированные стёкла считаются прозрачными (для них есть признак «очки»). На повороте
  сильнее 45° маска OFIQ не используется (модель рассчитана на лица, близкие к анфас);
* **своё на месте** (рот, ноздри; только когда маски OFIQ нет — весов нет, поворот больше 45°,
  зона за её кадром) — доля пикселей «своего» класса (рот — губы и рот, ноздря — нос), делённая на
  долю, с которой зона видна полностью (``OWN_SHARE``): ловит ладонь, которую разбор назвал кожей.
  С маской OFIQ эта мера не нужна и вредна: на рабочей базе она «закрывала» сомкнутые тонкие губы
  мелких лиц и губы под усами (разбор их не размечает). У глаз мера не берётся вовсе: глаза за
  очками и у мелких лиц разбор почти не размечает (медиана доли класса глаза в зоне на чистых
  лицах — 0,26, нижняя четверть — 0).

Уши — только «своё на месте» и с запасом вокруг ожидаемого места (геометрия уха
приблизительна): сколько пикселей уха нашлось рядом против ожидаемой площади.

Ракурс: зона на дальней стороне повёрнутой головы (дальнее ухо при |yaw| > 25°, дальняя ноздря
> 40°, дальний глаз > 50°) — **не видна по ракурсу** (``null_reason = pose_hidden``), а не
перекрыта: в итог не идёт. Зона больше чем наполовину за краем фото — ``out_of_frame``.

Итог (``vis_total``) — взвешенное среднее посчитанных зон: овал 0,30, глаза по 0,15, рот 0,15,
ноздри по 0,075, уши по 0,05 (уши под волосами — обычное дело, а не «лицо закрыто»: вес мал).
Минимум главных зон (``vis_key_min``: овал, глаза, рот, ноздри; без ушей) — «самая закрытая
важная часть»: микрофон у рта заметно снижает итог, а минимум — до десятков процентов. Оба — для
отбора; в отказ сами не ставят (D-062: отказ только за неясный поворот).

Модуль без моделей — геометрия и подсчёт (тесты в test_visibility.py); модель зоопарка, которая
даёт точки и разбор, — ``zoo/zones.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

VERSION = "zones-v1"

ZONES = ("face_oval", "left_eye", "right_eye", "mouth", "left_nostril", "right_nostril", "left_ear", "right_ear")
KEY_ZONES = ("face_oval", "left_eye", "right_eye", "mouth", "left_nostril", "right_nostril")
ATTR = {z: f"vis_{z}" for z in ZONES}
TOTAL = "vis_total"
KEY_MIN = "vis_key_min"
ATTRIBUTES = (*ATTR.values(), TOTAL, KEY_MIN)
WEIGHTS = {"face_oval": 0.30, "left_eye": 0.15, "right_eye": 0.15, "mouth": 0.15,
           "left_nostril": 0.075, "right_nostril": 0.075, "left_ear": 0.05, "right_ear": 0.05}
ZONE_LABELS = {"face_oval": "овал лица", "left_eye": "левый глаз", "right_eye": "правый глаз", "mouth": "рот",
               "left_nostril": "левая ноздря", "right_nostril": "правая ноздря", "left_ear": "левое ухо",
               "right_ear": "правое ухо"}

# причины «не посчитано» (null_reason)
POSE_HIDDEN = "pose_hidden"  # не видна по ракурсу (дальняя сторона повёрнутой головы)
OUT_OF_FRAME = "out_of_frame"  # больше половины зоны за краем фото
NO_MESH = "no_mesh"  # MediaPipe не нашёл точки лица
TOO_SMALL = "too_small"

# поворот (градусы), с которого зона дальней стороны не видна по ракурсу
HIDDEN_YAW = {"ear": 25.0, "nostril": 40.0, "eye": 50.0}
MIN_INTER_EYE = 10.0  # px: мельче — зоны в пару пикселей, разбор там частей не различает

# --- точки MediaPipe Face Landmarker (478) ---------------------------------------------------

FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
LIPS_OUTER = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
# глаз: (наружный уголок, внутренний, верхнее веко, нижнее веко)
EYE_POINTS = {"right_eye": (33, 133, 159, 145), "left_eye": (263, 362, 386, 374)}
# половина низа носа: кончик → вверх → крыло → основание крыла → подносовая точка → по средней линии
NOSTRIL_RING = {"right_nostril": (1, 4, 45, 220, 115, 48, 64, 98, 240, 99, 97, 2, 94, 19),
                "left_nostril": (1, 4, 275, 440, 344, 278, 294, 327, 460, 328, 326, 2, 94, 19)}
CHEEK = {"right_ear": 234, "left_ear": 454}  # край овала у уха
BROWS = (105, 334)
NOSE_TIP, SUBNASALE, FOREHEAD, CHIN = 1, 2, 10, 152

# ухо в долях ширины лица (между точками 234 и 454): позади щеки, ширина, отгиб от головы
EAR_BACK = 0.08
EAR_WIDTH = 0.20
EAR_TILT = math.radians(30.0)
EAR_SEARCH = 0.06  # запас поиска пикселей уха вокруг ожидаемого места
OVAL_ERODE = 0.02  # край овала (линия волос, челюсть) — допуск расхождения точек и разбора
EYE_A, EYE_B = 0.60, 0.28  # полуоси эллипса глаза в долях ширины глаза (уголок — уголок)
EYE_CLOSED_RATIO = 0.12  # веки / ширина глаза меньше — глаз закрыт
OCC_MAX_YAW = 45.0  # градусы: поворот сильнее — маска перекрытий OFIQ не используется
# тёмные очки: даже светлые места стёкол (90-й процентиль яркости) темнее кожи лица больше чем втрое.
# Порог строгий: у прозрачных очков рабочей базы (12 лиц) этот процентиль — от 0,48 яркости кожи,
# медиана стекла — от 0,29 (оправа, ресницы, тени), и мягкая проверка ловила их как тёмные (D-075)
DARK_GLASSES = 0.3

# --- классы разбора (BiSeNet, CelebAMask-HQ; тот же порядок, что zoo.attributes.PARSING_CLASSES) --

PARSING_CLASSES = ("background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g",
                   "l_ear", "r_ear", "ear_r", "nose", "mouth", "u_lip", "l_lip", "neck",
                   "neck_l", "cloth", "hair", "hat")
_C = {name: i for i, name in enumerate(PARSING_CLASSES)}
FACE_CLASSES = tuple(_C[n] for n in ("skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "nose", "mouth",
                                     "u_lip", "l_lip"))
OWN = {"mouth": (_C["mouth"], _C["u_lip"], _C["l_lip"]),
       "nostril": (_C["nose"],), "ear": (_C["l_ear"], _C["r_ear"], _C["ear_r"])}
# доля «своего» класса в зоне, с которой зона видна на 100 %: ≈ 0,6 медианы по чистым лицам рабочей
# базы (рот и ноздря — 0,91, нижняя четверть — 0,81; D-075), ухо — по листу проверки
OWN_SHARE = {"mouth": 0.55, "nostril": 0.55, "ear": 0.35}
# чем закрыто: группы классов
OCCLUDER = {"hair": (_C["hair"],), "headwear": (_C["hat"],), "glasses": (_C["eye_g"],),
            "object": (_C["background"], _C["cloth"], _C["neck"], _C["neck_l"])}
OCCLUDER_LABELS = {"hair": "волосы", "headwear": "головной убор", "glasses": "тёмные очки",
                   "object": "предмет / фон", "skin": "что-то цвета кожи (рука?)"}

GRID = 384  # сторона сетки подсчёта (px): кроп разбора приводится к ней


def kind_of(zone: str) -> str:
    return "oval" if zone == "face_oval" else zone.split("_", 1)[1] if "_" in zone else zone


def side_of(zone: str) -> Optional[str]:
    return zone.split("_", 1)[0] if zone.startswith(("left_", "right_")) else None


# --- геометрия ----------------------------------------------------------------------------------


@dataclass
class Head:
    """Точки лица (px снимка) и что из них следует для зон."""

    points: np.ndarray  # (≥468, 3): x, y, z (z — px шкалы x; меньше — ближе к камере)
    yaw: float  # |поворот головы|, градусы (по 3D-точкам)
    far: Optional[str]  # дальняя сторона головы: "left" / "right" (человека); анфас — None
    face_width: float  # px между краями овала у ушей (234 — 454) на снимке
    inter_eye: float  # px между центрами глаз


def _axes(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Оси головы: вправо (к левой щеке человека), вверх, вперёд (к носу); ширина лица в 3D."""
    across = p[CHEEK["left_ear"]] - p[CHEEK["right_ear"]]
    width = float(np.linalg.norm(across)) or 1.0
    r = across / width
    up = p[FOREHEAD] - p[CHIN]
    up = up - np.dot(up, r) * r
    u = up / (np.linalg.norm(up) or 1.0)
    f = np.cross(r, u)
    f /= np.linalg.norm(f) or 1.0
    mid = (p[CHEEK["left_ear"]] + p[CHEEK["right_ear"]]) / 2.0
    if np.dot(p[NOSE_TIP] - mid, f) < 0:  # «вперёд» — туда, где кончик носа
        f = -f
    return r, u, f, width


def head_from_points(points: np.ndarray) -> Head:
    p = np.asarray(points, dtype=np.float64)
    _, _, f, _ = _axes(p)
    # к камере — минус z: |yaw| — угол между «вперёд» головы и направлением на камеру по горизонтали
    yaw = math.degrees(math.atan2(abs(f[0]), max(1e-6, -f[2])))
    right, left = p[CHEEK["right_ear"]], p[CHEEK["left_ear"]]
    far = None
    if yaw > 5.0:
        far = "right" if right[2] > left[2] else "left"
    eyes = [np.mean(p[[a, b], :2], axis=0) for a, b, _, _ in EYE_POINTS.values()]
    return Head(p, yaw, far, float(np.linalg.norm((left - right)[:2])), float(np.linalg.norm(eyes[0] - eyes[1])))


def _ellipse(center: np.ndarray, a: float, b: float, angle: float, n: int = 32) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = math.cos(angle), math.sin(angle)
    x, y = a * np.cos(t), b * np.sin(t)
    return np.stack([center[0] + x * ca - y * sa, center[1] + x * sa + y * ca], axis=1)


def ear_polygon(points: np.ndarray, zone: str) -> np.ndarray:
    """Проекция ожидаемого уха на снимок (px): эллипс в плоскости, отогнутой от головы."""
    p = np.asarray(points, dtype=np.float64)
    r, u, f, width = _axes(p)
    cheek = p[CHEEK[zone]]
    out = r if zone == "left_ear" else -r
    brow = p[list(BROWS)].mean(axis=0)
    top, bottom = float(np.dot(brow - cheek, u)), float(np.dot(p[SUBNASALE] - cheek, u))
    height = max(abs(top - bottom), 0.2 * width)
    root = cheek + u * (top + bottom) / 2.0 - f * EAR_BACK * width
    e = -f * math.cos(EAR_TILT) + out * math.sin(EAR_TILT)
    center = root + e * EAR_WIDTH * width / 2.0
    t = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    ring = (center[None, :] + np.outer(np.cos(t), u * height / 2.0)
            + np.outer(np.sin(t), e * EAR_WIDTH * width / 2.0))
    return ring[:, :2]


def eye_polygon(points: np.ndarray, zone: str) -> tuple[np.ndarray, bool]:
    """Эллипс глаза с веками по уголкам (px) и закрыт ли глаз (веки сомкнуты)."""
    p = np.asarray(points, dtype=np.float64)[:, :2]
    outer, inner, top, bottom = (p[i] for i in EYE_POINTS[zone])
    width = float(np.linalg.norm(inner - outer)) or 1.0
    angle = math.atan2(inner[1] - outer[1], inner[0] - outer[0])
    closed = float(np.linalg.norm(top - bottom)) / width < EYE_CLOSED_RATIO
    return _ellipse((outer + inner) / 2.0, EYE_A * width, EYE_B * width, angle), closed


def zone_polygons(points: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Ожидаемые зоны (многоугольники, px снимка) и сомкнутые веки по глазам."""
    p = np.asarray(points, dtype=np.float64)
    polys: dict[str, np.ndarray] = {"face_oval": p[list(FACE_OVAL), :2]}
    closed: dict[str, bool] = {}
    for zone in ("left_eye", "right_eye"):
        polys[zone], closed[zone] = eye_polygon(p, zone)
    polys["mouth"] = p[list(LIPS_OUTER), :2]
    for zone, ring in NOSTRIL_RING.items():
        polys[zone] = p[list(ring), :2]
    for zone in ("left_ear", "right_ear"):
        polys[zone] = ear_polygon(p, zone)
    return {z: polys[z] for z in ZONES}, closed


def pose_hidden(zone: str, head: Head) -> bool:
    """Зона на дальней стороне головы при повороте больше порога — не видна по ракурсу."""
    side = side_of(zone)
    limit = HIDDEN_YAW.get(kind_of(zone))
    return bool(side and limit is not None and head.far == side and head.yaw > limit)


# --- подсчёт по разбору -----------------------------------------------------------------------


@dataclass
class Grid:
    """Разбор на сетке: ``labels[y, x]`` — класс; точка снимка (x, y) → ((x - x0)·s, (y - y0)·s)."""

    labels: np.ndarray
    x0: float
    y0: float
    scale: float
    # перекрытие по OFIQ (FaceOcclusionSegmentation) на той же сетке: 0 — закрыто, 1 — видно,
    # 2 — модель сюда не смотрела (за её кадром); None — модели нет
    occ: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None  # яркость кропа на сетке (тёмные очки)
    cover: Optional[np.ndarray] = None  # закрытые пиксели, связанные с тем, что вне лица (``measure``)

    @classmethod
    def from_segmentation(cls, seg: np.ndarray, offset: tuple[int, int], crop_size: tuple[int, int]) -> "Grid":
        """Маска разбора (любого размера, растянута на кроп ``crop_size`` = (w, h)) → сетка ``GRID``.

        Кроп у края фото не квадратный, а маска — 512×512: оси растягиваются по-разному, поэтому
        маска возвращается к пропорциям кропа, а не делится на один общий масштаб."""
        cw, ch = max(1, int(crop_size[0])), max(1, int(crop_size[1]))
        s = GRID / float(max(cw, ch))
        size = (max(1, round(cw * s)), max(1, round(ch * s)))
        labels = cv2.resize(np.asarray(seg, dtype=np.uint8), size, interpolation=cv2.INTER_NEAREST)
        return cls(labels, float(offset[0]), float(offset[1]), s)

    def to_grid(self, poly: np.ndarray) -> np.ndarray:
        return (np.asarray(poly, dtype=np.float64)[:, :2] - [self.x0, self.y0]) * self.scale

    def mask(self, poly: np.ndarray) -> np.ndarray:
        m = np.zeros(self.labels.shape, np.uint8)
        pts = np.round(self.to_grid(poly) * 16).astype(np.int32)
        cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
        return m.astype(bool)


@dataclass
class ZoneResult:
    zone: str
    visible: Optional[float] = None  # 0–100
    null_reason: Optional[str] = None
    occluders: dict[str, float] = field(default_factory=dict)  # группа → доля зоны (0–1)
    closed: bool = False  # глаз закрыт веками (для подписи; перекрытием это не считается)

    @property
    def main_occluder(self) -> Optional[str]:
        if not self.occluders:
            return None
        best = max(self.occluders, key=lambda k: self.occluders[k])
        return best if self.occluders[best] >= 0.05 else None


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def measure_zone(grid: Grid, zone: str, poly: np.ndarray, *, closed: bool = False,
                 face_width: Optional[float] = None) -> ZoneResult:
    """Видимость одной зоны по разбору (ракурс решает ``measure``)."""
    kind = kind_of(zone)
    region = grid.mask(poly)
    expected = abs(float(cv2.contourArea(grid.to_grid(poly).astype(np.float32))))
    if expected < 4.0:
        return ZoneResult(zone, null_reason=TOO_SMALL)
    if int(region.sum()) < 0.5 * expected:
        return ZoneResult(zone, null_reason=OUT_OF_FRAME)
    labels = grid.labels
    width = (face_width or math.sqrt(expected / grid.scale ** 2)) * grid.scale
    if kind == "ear":
        # геометрия уха приблизительна: пиксели уха ищутся с запасом вокруг ожидаемого места
        search = cv2.dilate(region.astype(np.uint8), _disk(max(1, int(round(EAR_SEARCH * width))))).astype(bool)
        found = float(np.isin(labels[search], OWN["ear"]).sum())
        vis = min(1.0, found / (expected * OWN_SHARE["ear"]))
        missing = 1.0 - vis
        n = max(1, int(region.sum()))
        occ = {g: float(np.isin(labels[region], cls).sum()) / n for g, cls in OCCLUDER.items() if g != "glasses"}
        total = sum(occ.values())
        if missing <= 0:
            occluders: dict[str, float] = {}
        elif total > 0:
            occluders = {g: missing * v / total for g, v in occ.items() if v > 0}
        else:
            occluders = {"skin": missing}
        return ZoneResult(zone, round(100.0 * vis, 1), occluders=occluders)
    if kind == "oval":
        eroded = cv2.erode(region.astype(np.uint8), _disk(max(1, int(round(OVAL_ERODE * width)))))
        if eroded.any():
            region = eroded.astype(bool)
    n = max(1, int(region.sum()))
    zl = labels[region]
    cover = (grid.cover if grid.cover is not None else covered_pixels(grid))[region].copy()
    glass = zl == _C["eye_g"]
    dark = kind == "eye" and glass.mean() > 0.25 and _dark_glasses(grid, region)
    if dark:  # глаз за тёмными стёклами не видно — очки закрывают глаз
        cover |= glass
    face = np.isin(zl, FACE_CLASSES)
    occluders: dict[str, float] = {}
    for group, classes in OCCLUDER.items():
        hit = cover & np.isin(zl, classes)
        if group == "glasses" and not dark:
            continue
        occluders[group] = float(hit.sum()) / n
    # разбор назвал пиксель лицом, а модель перекрытий OFIQ — нет: предмет поверх лица (микрофон
    # в цвет губ, ладонь — «что-то цвета кожи»)
    by_mask = cover & face & ~glass
    occluders["skin"] = float((by_mask & (zl == _C["skin"])).sum()) / n
    occluders["object"] = occluders.get("object", 0.0) + float((by_mask & (zl != _C["skin"])).sum()) / n
    own_vis = 1.0
    # «своё на месте» — только без маски OFIQ (весов нет, сильный поворот, зона за её кадром): с маской
    # ладонь и микрофон ловит она, а эта мера ошибается на сомкнутых тонких губах и мелких лицах
    no_mask = grid.occ is None or float((grid.occ[region] == 2).mean()) > 0.5
    if kind in ("mouth", "nostril") and no_mask:
        own_vis = min(1.0, float(np.isin(zl, OWN[kind]).sum()) / n / OWN_SHARE[kind])
    not_covered = 1.0 - float(cover.sum()) / n
    vis = min(not_covered, own_vis)
    if own_vis < not_covered:
        # «лица» хватает, своего класса нет — закрыто чем-то цвета кожи
        occluders["skin"] = occluders.get("skin", 0.0) + not_covered - own_vis
    occluders = {g: v for g, v in occluders.items() if v > 0}
    return ZoneResult(zone, round(100.0 * vis, 1), occluders=occluders, closed=closed)


def covered_pixels(grid: Grid) -> np.ndarray:
    """Пиксели сетки, которые не видны как лицо: не лицо по разбору или закрыто по OFIQ (кроме очков)."""
    face = np.isin(grid.labels, FACE_CLASSES)
    if grid.occ is not None:
        face &= (grid.occ != 0) | (grid.labels == _C["eye_g"])
    return ~face


def attached_cover(cover: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Перекрытие, связанное с тем, что вне лица: остальное — ошибки моделей, а не предметы.

    Предмет перед лицом (микрофон, ладонь, волосы, чужая голова) заходит на лицо снаружи — его пятно
    сливается с фоном за овалом. Пятна посреди лица, со всех сторон окружённые видимым лицом, у моделей
    бывают ложными: на мелких и размытых лицах разбор оставляет «дыры фона» у глаза или ноздри, OFIQ —
    пятна на носу и глазах (рабочая база: чистые лица №7041, №7042, №8504) — они снимаются.
    ``inside`` — овал лица по точкам (чуть сжатый): компонента без пикселей вне его — ложная."""
    n, comp = cv2.connectedComponents(cover.astype(np.uint8), connectivity=8)
    if n <= 1:
        return cover
    outer = np.unique(comp[cover & ~inside])
    return np.isin(comp, outer[outer > 0])


def _dark_glasses(grid: Grid, region: np.ndarray) -> bool:
    """Стёкла в зоне глаза — тёмные очки: даже светлые места стёкол темнее кожи втрое (без яркости — нет)."""
    if grid.gray is None:
        return False
    glass = region & (grid.labels == _C["eye_g"])
    skin = grid.labels == _C["skin"]
    if not glass.any() or skin.sum() < 20:
        return False
    return float(np.percentile(grid.gray[glass], 90)) < DARK_GLASSES * float(np.median(grid.gray[skin]))


def measure(grid: Grid, points: np.ndarray) -> tuple[dict[str, ZoneResult], Head, dict[str, np.ndarray], Grid]:
    """Все зоны лица: результат по зоне, голова (поворот, дальняя сторона), многоугольники зон и сетка
    с итоговой маской перекрытия (для картинки зон)."""
    head = head_from_points(points)
    polys, closed = zone_polygons(head.points)
    occ = grid.occ if head.yaw <= OCC_MAX_YAW else None  # OFIQ обучена на лицах, близких к анфас
    grid = Grid(grid.labels, grid.x0, grid.y0, grid.scale, occ, grid.gray)
    oval = grid.mask(polys["face_oval"]).astype(np.uint8)
    inside = cv2.erode(oval, _disk(max(1, int(round(OVAL_ERODE * head.face_width * grid.scale))))).astype(bool)
    grid.cover = attached_cover(covered_pixels(grid), inside)
    out: dict[str, ZoneResult] = {}
    for zone in ZONES:
        if head.inter_eye < MIN_INTER_EYE:
            out[zone] = ZoneResult(zone, null_reason=TOO_SMALL)
        elif pose_hidden(zone, head):
            out[zone] = ZoneResult(zone, null_reason=POSE_HIDDEN)
        else:
            out[zone] = measure_zone(grid, zone, polys[zone], closed=closed.get(zone, False),
                                     face_width=head.face_width)
    return out, head, polys, grid


def summary(results: dict[str, ZoneResult]) -> tuple[Optional[float], Optional[float]]:
    """(итог — взвешенное среднее посчитанных зон, минимум главных зон); нечего считать — None."""
    done = {z: r.visible for z, r in results.items() if r.visible is not None}
    if not done:
        return None, None
    weight = sum(WEIGHTS[z] for z in done)
    total = sum(WEIGHTS[z] * float(v) for z, v in done.items()) / weight
    key = [float(v) for z, v in done.items() if z in KEY_ZONES]
    return round(total, 1), (min(key) if key else None)


def predictions(results: dict[str, ZoneResult], confidence: float = 0.7) -> list[Any]:
    """Ответы модели: по зоне (чем закрыто — в scores), итог и минимум главных зон."""
    from .zoo.base import Prediction

    out = []
    for zone in ZONES:
        r = results[zone]
        if r.visible is None:
            out.append(Prediction(ATTR[zone], null_reason=r.null_reason or "not_computed"))
            continue
        p = Prediction.numeric(ATTR[zone], r.visible, confidence)
        p.scores = {k: round(v, 4) for k, v in r.occluders.items() if v >= 0.005}
        if r.closed:
            p.scores["eye_closed"] = 1.0
        out.append(p)
    total, key = summary(results)
    reasons = {r.null_reason for r in results.values()}
    why = TOO_SMALL if reasons == {TOO_SMALL} else "no_zones"
    out.append(Prediction.numeric(TOTAL, total, confidence, null_reason=why))
    out.append(Prediction.numeric(KEY_MIN, key, confidence, null_reason=why))
    return out


def null_predictions(reason: str) -> list[Any]:
    from .zoo.base import Prediction

    return [Prediction(a, null_reason=reason) for a in ATTRIBUTES]


def as_dict(results: dict[str, ZoneResult], head: Optional[Head] = None) -> dict[str, Any]:
    """Итог для дашборда (живой разбор): зоны, итог, поворот."""
    total, key = summary(results)
    return {"zones": {z: {"visible": r.visible, "null_reason": r.null_reason,
                          "occluders": {k: round(v, 3) for k, v in r.occluders.items()}, "closed": r.closed}
                      for z, r in results.items()},
            "total": total, "key_min": key,
            "yaw": round(head.yaw, 1) if head else None, "far": head.far if head else None}


# --- картинка зон (лист «до/после», карточка лица) ------------------------------------------

OK_PCT, BAD_PCT = 90.0, 50.0  # видна / частично / закрыта (подписи в дашборде — те же пороги)
_COLORS = {"ok": (60, 180, 60), "part": (0, 170, 255), "bad": (40, 40, 230), "hidden": (170, 170, 170)}


def status_of(r: ZoneResult) -> str:
    if r.visible is None:
        return "hidden"
    return "ok" if r.visible >= OK_PCT else "part" if r.visible >= BAD_PCT else "bad"


def render(bgr: np.ndarray, grid: Optional[Grid], results: dict[str, ZoneResult], polys: dict[str, np.ndarray],
           *, box: tuple[float, float, float, float], size: int = 360, labels: bool = True) -> np.ndarray:
    """Кроп лица с зонами: контур по итогу зоны (зелёный — видна, оранжевый — частично, красный —
    закрыта, серый пунктир — не видна по ракурсу / за краем), перекрытые пиксели зон — красным."""
    x, y, w, h = box
    side = max(w, h) * 1.9
    cx, cy = x + w / 2.0, y + h / 2.0
    x0, y0 = cx - side / 2, cy - side / 2
    k = size / side
    # кроп с полями за краем фото (чёрное) — аффинным переносом
    m = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], dtype=np.float64)
    canvas = cv2.warpAffine(bgr, m, (size, size), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    if grid is not None:
        occluded = np.zeros(grid.labels.shape, bool)
        for zone, r in results.items():
            if r.visible is None or zone not in polys or kind_of(zone) == "ear":
                continue
            occluded |= grid.mask(polys[zone]) & (grid.cover if grid.cover is not None else covered_pixels(grid))
        if occluded.any():
            g2c = np.array([[k / grid.scale, 0, (grid.x0 - x0) * k], [0, k / grid.scale, (grid.y0 - y0) * k]])
            over = cv2.warpAffine(occluded.astype(np.uint8) * 255, g2c, (size, size),
                                  flags=cv2.INTER_NEAREST) > 0
            red = canvas.copy()
            red[over] = (40, 40, 230)
            canvas = cv2.addWeighted(canvas, 0.45, red, 0.55, 0)
    for zone in ZONES:
        if zone not in polys:
            continue
        r = results[zone]
        st = status_of(r)
        pts = np.round((np.asarray(polys[zone])[:, :2] - [x0, y0]) * k).astype(np.int32)
        if st == "hidden":
            for i in range(0, len(pts), 2):
                cv2.line(canvas, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[(i + 1) % len(pts)]),
                         _COLORS[st], 1, cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [pts], True, _COLORS[st], 1 if zone == "face_oval" else 2, cv2.LINE_AA)
        if labels:
            c = pts.mean(axis=0).astype(int)
            if zone == "face_oval":
                c = np.array([pts[:, 0].mean(), pts[:, 1].min() + 14]).astype(int)
            text = "-" if r.visible is None else f"{r.visible:.0f}"
            org = (int(c[0]) - 8, int(c[1]) + 4)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
