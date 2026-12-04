"""Фон кропа «как на паспорт» (D-091, D-093): человек как есть, фон белый, граница чёткая.

Владелец (2026-12-03): «граница должна быть чёткой и верной… размытие по Гауссу иногда уходило на остаток
лица, это теперь не нужно»; «самое главное: ни в каких участках кода не должны происходить модификации лиц
внутри маски — мне нужно настоящее лицо».

Поэтому (D-093): каждый пиксель кропа — либо человек (ровно как на кропе, бит в бит), либо фон (цвет
``face_bg_color``, по умолчанию белый). Ни размытия, ни осветления, ни пересчёта цвета края, ни мягкой маски.

Как устроено:

1. **Точки лица** — 478 точек MediaPipe Face Landmarker на этом кропе (модель ``mp_landmarker``).
2. **Отделение фона** (``face_bg_engine``) — отдельный компонент ``code/bgremove``:
   * сервис bgremove (Docker; ``face_bg_service``) — по HTTP уходят кроп, точки, соседи, поле за краем
     снимка; назад — только маска;
   * без сервиса — тот же пакет bgremove здесь же (BiRefNet-portrait, ``birefnet_portrait``);
   * нет весов BiRefNet — MediaPipe ``selfie_multiclass`` + BiSeNet, порог 0,5.
   Маска (``bgremove.cutout.person_mask``): порог 0,5 → овал лица по точкам всегда человек → соседи по
   расстоянию до лиц → поле за краем снимка — фон → лишнее вне силуэта — фон → только куски, связанные
   с овалом своего лица.
3. **Фон** — ``bgremove.cutout.compose``: ``np.where(маска, кроп, белый)``; пиксели человека не меняются.
4. **Проверка** (``check_cut``) — голова над лбом, симметрия, прямой разрез, кто-то у края, согласие с
   другой моделью (MediaPipe).

Хранится: исходный кроп (``photos/faces``), кроп на белом (``photos/faces_bg``, PNG без потерь), маска
выреза (``photos/faces_mask``, чёрно-белый PNG: белое — человек). Анализ, ICAO и критерии — по исходникам.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import sys
import threading
from typing import Any, Iterable, Optional

import numpy as np

MODES = ("white",)
MODE_LABELS = {"white": "белый фон, чёткая граница"}
BG_CODE_VERSION = 4  # 4: чёткая маска (BiRefNet / сервис bgremove), без размытия и смешивания; 3: поля, силуэт
CHECK_ACTIONS = ("keep", "skip")
ENGINES = ("auto", "birefnet", "mediapipe")
KEY_ENV = "PHOTO_PARSER_BGREMOVE_KEY"


def _bgremove():
    """Пакет ``code/bgremove`` (сервис отделения фона) — тот же код здесь, без копий."""
    try:
        import bgremove  # noqa: F401
    except ImportError:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "bgremove")
        sys.path.insert(0, os.path.normpath(root))
    from bgremove import cutout

    return cutout


cutout = _bgremove()
FACE_OVAL = cutout.FACE_OVAL
oval_mask = cutout.oval_mask
head_zone = cutout.head_zone
silhouette = cutout.silhouette


@dataclasses.dataclass(frozen=True)
class BgSettings:
    enabled: bool = True
    mode: str = "white"
    color: str = "#FFFFFF"
    engine: str = "auto"  # auto | birefnet | mediapipe
    service: str = ""  # адрес сервиса bgremove; пусто — без сервиса
    mask: bool = True  # хранить маску выреза
    parsing: bool = True  # второе мнение BiSeNet (только движок mediapipe)
    check: bool = True  # проверка выреза на адекватность
    suspicious: str = "keep"  # сомнительный вырез: keep — сохранить и отметить, skip — версию с фоном не делать
    fill: bool = True  # поле за краем исходного снимка — всегда фон
    trim: bool = True  # лишнее вне силуэта «голова + плечи» по точкам — фон
    service_key: str = dataclasses.field(default="", repr=False, compare=False)  # не в отпечаток и не в выгрузку

    @classmethod
    def from_config(cls, cfg: Any) -> "BgSettings":
        enabled = bool(getattr(cfg, "face_bg_enabled", True)) and os.environ.get("PHOTO_PARSER_FACE_BG") != "0"
        action = str(getattr(cfg, "face_bg_suspicious", "keep"))
        engine = str(getattr(cfg, "face_bg_engine", "auto"))
        return cls(enabled=enabled,
                   engine=engine if engine in ENGINES else "auto",
                   service=str(getattr(cfg, "face_bg_service", "") or "").strip().rstrip("/"),
                   service_key=str(getattr(cfg, "face_bg_service_key", "") or "").strip()
                   or os.environ.get(KEY_ENV, "").strip(),
                   mask=bool(getattr(cfg, "face_bg_mask", True)),
                   parsing=bool(getattr(cfg, "face_bg_parsing", True)),
                   check=bool(getattr(cfg, "face_bg_check", True)),
                   suspicious=action if action in CHECK_ACTIONS else "keep",
                   fill=bool(getattr(cfg, "face_bg_fill", True)),
                   trim=bool(getattr(cfg, "face_bg_trim", True)),
                   color=parse_color(getattr(cfg, "face_bg_color", "#FFFFFF")))

    def public(self) -> dict[str, Any]:
        """Настройки без ключа сервиса (для выгрузки и отпечатка)."""
        out = dataclasses.asdict(self)
        out.pop("service_key", None)
        return out

    def key(self, engine: str = "") -> str:
        """Отпечаток настроек (и движка, которым считали): сменился — версии с фоном пересчитываются."""
        data = {**self.public(), "code": BG_CODE_VERSION, "used": engine}
        data.pop("service", None)  # тот же движок на другом адресе — тот же результат
        data.pop("mask", None)  # хранить ли маску — на вырез не влияет
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]

    def bgr(self) -> tuple[int, int, int]:
        h = parse_color(self.color).lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return b, g, r


def parse_color(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"#?[0-9a-fA-F]{6}", text):
        return "#" + text.lstrip("#").upper()
    if re.fullmatch(r"#?[0-9a-fA-F]{3}", text):
        return "#" + "".join(ch * 2 for ch in text.lstrip("#")).upper()
    return "#FFFFFF"


# --- модели ---------------------------------------------------------------------------------------


class Tools:
    """Точки лица и запасная сегментация (MediaPipe, BiSeNet), по одному экземпляру на процесс.

    Сегментатор MediaPipe необязателен, если фон отделяет BiRefNet (сервис или эта машина): тогда он — только
    второе мнение для проверки выреза."""

    _lock = threading.Lock()
    _shared: Optional["Tools"] = None
    _failed: Optional[str] = None

    def __init__(self, segmenter_path: Optional[str], landmarker_path: Optional[str],
                 parsing_path: Optional[str] = None):
        from mediapipe.tasks.python import BaseOptions, vision

        self.parser = None
        if parsing_path:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            self.parser = ort.InferenceSession(parsing_path, options, providers=["CPUExecutionProvider"])

        from ..quiet import quiet_native_stderr

        with quiet_native_stderr():
            self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=segmenter_path),
                output_confidence_masks=True, output_category_mask=False)) if segmenter_path else None
            self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=landmarker_path), num_faces=4)) if landmarker_path else None
        self.lock = threading.Lock()  # графы MediaPipe не потокобезопасны

    @classmethod
    def get(cls, log=lambda _m: None, *, service: bool = False) -> Optional["Tools"]:
        """Общие модели; нет весов / mediapipe — None (и одна строка в журнал)."""
        with cls._lock:
            if cls._shared is not None:
                return cls._shared
            if cls._failed:
                return None
            from . import models

            try:
                selfie = models.is_available("mp_selfie")
                if not selfie and not models.is_available("birefnet_portrait") and not service:
                    cls._failed = "нет весов"
                    log("[!] фон «как на паспорт»: нет модели сегментации — python -m scraper models download "
                        "birefnet_portrait (или mp_selfie), либо адрес сервиса bgremove")
                    return None
                landmarker = models.model_path("mp_landmarker") if models.is_available("mp_landmarker") else None
                parsing = next((models.model_path(n) for n in ("parsing_r34", "parsing_r18") if models.is_available(n)),
                               None)
                cls._shared = cls(models.model_path("mp_selfie") if selfie else None, landmarker, parsing)
            except Exception as exc:  # noqa: BLE001 — нет mediapipe / модель не грузится
                cls._failed = f"{type(exc).__name__}: {exc}"
                log(f"[!] фон «как на паспорт»: модели не загрузились ({cls._failed})")
                return None
            return cls._shared

    def person(self, bgr: np.ndarray) -> np.ndarray:
        """Уверенность «это человек» (0…1) для каждого пикселя."""
        import cv2
        import mediapipe as mp

        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        with self.lock:
            masks = self.segmenter.segment(image).confidence_masks
        background = np.asarray(masks[0].numpy_view(), dtype=np.float32).reshape(h, w)
        return np.clip(1.0 - background, 0.0, 1.0)

    def parse_person(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """Второе мнение — BiSeNet (CelebAMask-HQ, обучен на лицах с волосами): уверенность «не фон», 0…1.

        Кроп дополняется до квадрата (как учили модель), 512 px; нет модели — None."""
        if self.parser is None:
            return None
        import cv2

        h, w = bgr.shape[:2]
        side = max(h, w)
        sq = np.zeros((side, side, 3), np.uint8)
        ox, oy = (side - w) // 2, (side - h) // 2
        sq[oy:oy + h, ox:ox + w] = bgr
        rgb = cv2.cvtColor(cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) \
            / np.array([0.229, 0.224, 0.225], np.float32)
        with self.lock:
            logits = self.parser.run(None, {self.parser.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        e = np.exp(logits - logits.max(axis=0))
        fg = 1.0 - e[0] / e.sum(axis=0)  # класс 0 — фон
        fg = cv2.resize(fg.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
        return np.clip(fg[oy:oy + h, ox:ox + w], 0.0, 1.0)

    def face_points(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """478 точек лица, ближайшего к центру кропа (кроп строится вокруг лица), px; нет — None."""
        if self.landmarker is None:
            return None
        import cv2
        import mediapipe as mp

        h, w = bgr.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        with self.lock:
            res = self.landmarker.detect(image)
        if not res.face_landmarks:
            return None
        best = min(res.face_landmarks, key=lambda pts: (np.mean([p.x for p in pts]) - 0.5) ** 2
                   + (np.mean([p.y for p in pts]) - 0.45) ** 2)
        return np.array([[p.x * w, p.y * h] for p in best], dtype=np.float64)


# --- отделение фона: сервис / BiRefNet здесь / MediaPipe ---------------------------------------------


class ServiceDown(RuntimeError):
    """Сервис фона недоступен (предохранитель разомкнут): белый фон — следующим проходом, без ожидания."""


SERVICE_TIMEOUT = 90.0  # на одно лицо (было 300 с: лёгший сервис держал проход часами)
SERVICE_HEALTH_TIMEOUT = 10.0
SERVICE_FAILS_TO_OPEN = 3  # столько сбоев связи подряд — предохранитель размыкается
SERVICE_PAUSE = 600.0  # на столько секунд; потом — проверка /health и снова в работу


class _Service:
    """Сервис bgremove по HTTP: туда кроп, точки, соседи, поле за краем; назад — маска.

    Предохранитель (ревью 4.12): сервис не отвечает (нет связи, 5xx, таймаут) ``SERVICE_FAILS_TO_OPEN`` раз
    подряд — на ``SERVICE_PAUSE`` секунд все вызовы сразу ``ServiceDown`` (папки откладывают белый фон, а не
    ждут на каждом лице); пауза кончилась — короткая проверка ``/health``, ответил — снова в работу."""

    def __init__(self, url: str, key: str, *, clock=None):
        import time as _time

        _bgremove()
        from bgremove.client import Client

        self.client = Client(url, key, timeout=SERVICE_TIMEOUT)
        self._probe = Client(url, key, timeout=SERVICE_HEALTH_TIMEOUT)
        self.name = "birefnet"
        self.where = url
        self.clock = clock or _time.monotonic
        self.fails = 0
        self.open_until = 0.0
        self.checked = False  # /health проверен (первый вызов и после паузы)
        self.last_error = ""

    def _trip(self, error: str) -> None:
        self.fails = 0
        self.checked = False
        self.open_until = self.clock() + SERVICE_PAUSE
        self.last_error = error

    def _down(self) -> ServiceDown:
        return ServiceDown(f"сервис фона {self.where} недоступен ({self.last_error}); следующая попытка через "
                           f"{max(0, round(self.open_until - self.clock()))} с")

    def mask(self, bgr, points, neighbours, outside, trim):
        from bgremove.client import ServiceError

        if self.clock() < self.open_until:
            raise self._down()
        if not self.checked:
            try:
                self._probe.health()
            except (ServiceError, ValueError) as exc:
                self._trip(str(exc))
                raise self._down() from None
            self.checked = True
        try:
            mask, _info = self.client.mask(bgr, points, neighbours=neighbours, outside=outside, trim=trim)
        except ServiceError as exc:
            if getattr(exc, "transient", True):
                self.fails += 1
                if self.fails >= SERVICE_FAILS_TO_OPEN:
                    self._trip(str(exc))
                    raise self._down() from None
            raise
        self.fails = 0
        return mask


class _Local:
    """Тот же пакет bgremove в этом процессе (BiRefNet-portrait, веса ``birefnet_portrait``)."""

    def __init__(self, weights: str):
        _bgremove()
        from bgremove.engine import Segmenter

        self.segmenter = Segmenter(weights)
        self.name = "birefnet"
        self.where = "local"

    def mask(self, bgr, points, neighbours, outside, trim):
        prob = self.segmenter.prob(bgr)
        return cutout.person_mask(prob, points, neighbours=neighbours, outside=outside, trim=trim)[0]


_cutters: dict[tuple[str, str, str], Any] = {}
_cutters_lock = threading.Lock()


def cutter_for(s: BgSettings, log=lambda _m: None) -> Optional[Any]:
    """Чем отделять фон по настройкам; None — MediaPipe + BiSeNet (``Tools``)."""
    if s.engine == "mediapipe":
        return None
    want = (s.engine, s.service, s.service_key)
    with _cutters_lock:
        if want in _cutters:
            return _cutters[want]
        cut = None
        if s.service:
            cut = _Service(s.service, s.service_key)
            log(f"[*] фон «как на паспорт»: сервис bgremove {s.service}")
        else:
            from . import models

            if models.is_available("birefnet_portrait"):
                try:
                    cut = _Local(models.model_path("birefnet_portrait"))
                    log("[*] фон «как на паспорт»: BiRefNet-portrait на этой машине")
                except Exception as exc:  # noqa: BLE001 — нет onnxruntime / файл битый
                    log(f"[!] фон «как на паспорт»: BiRefNet не загрузился ({type(exc).__name__}: {exc})")
            elif s.engine == "birefnet":
                log("[!] фон «как на паспорт»: нет BiRefNet — python -m scraper models download birefnet_portrait "
                    "(или адрес сервиса bgremove); пока — MediaPipe")
        _cutters[want] = cut
        return cut


# --- маска и фон ------------------------------------------------------------------------------------


def frame_outside(frame: Any, image_shape: tuple[int, ...]) -> np.ndarray:
    """Пиксели кропа за краем исходного снимка (1) — по геометрии кадра, не по цвету.

    Кадр кропа никогда не сдвигается (лицо на месте), часть за краем снимка заливается чёрным — сегментация
    принимает её за тёмные волосы (лица 606, 2547, 4452). Угадывать «чёрное у края» по цвету нельзя: тёмный
    костюм на маленьком снимке бывает ровно (0, 0, 0) (лицо 737)."""
    inside = frame.cut(np.full(image_shape[:2], 255, np.uint8))
    return (inside < 128).astype(np.uint8)


def check_cut(alpha: np.ndarray, points: Optional[np.ndarray], *, first: Optional[np.ndarray] = None,
              second: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Проверка выреза на адекватность (по точкам лица): ok и причины, если сомнительный.

    * **голова над лбом** — полоса от лба вверх на 25 % высоты лица, по ширине лица: маска (волосы или
      лысина) закрывает ≥ 60 %;
    * **симметрия** — от оси лица до края маски влево и вправо на уровне глаз…рта: медианы различаются не
      больше чем в 1,8 раза (и не больше чем на 15 % ширины лица) — иначе срезан бок головы;
    * **прямой разрез** — край маски вдоль головы не идёт прямой длиннее 30 % высоты кадра;
    * **модели согласны** — пересечение / объединение масок MediaPipe и BiSeNet в зоне головы ≥ 0,75.
    """
    import cv2

    out: dict[str, Any] = {"ok": True, "reasons": []}
    if points is None or len(points) <= 454:
        out["reasons"].append("нет точек лица — проверить нельзя")
        return out
    h, w = alpha.shape
    top, chin = points[10], points[152]
    left, right = points[234], points[454]
    face_h = float(np.hypot(*(chin - top)))
    face_w = float(abs(right[0] - left[0]))
    axis_x = float((left[0] + right[0]) / 2)
    mask = alpha >= 0.5
    # голова над лбом
    y0, y1 = int(max(0, top[1] - 0.25 * face_h)), int(max(0, top[1] - 0.03 * face_h))
    x0, x1 = int(max(0, axis_x - 0.4 * face_w)), int(min(w, axis_x + 0.4 * face_w))
    if y1 > y0 + 2 and x1 > x0 + 2 and top[1] - 0.25 * face_h >= -0.05 * h:
        crown = float(mask[y0:y1, x0:x1].mean())
        out["crown"] = round(crown, 3)
        if crown < 0.6:
            out["reasons"].append(f"над лбом мало головы ({crown:.0%})")
    # симметрия
    eye_y, mouth_y = float(top[1]) + 0.38 * face_h, float(top[1]) + 0.78 * face_h  # уровни глаз и рта
    lefts, rights = [], []
    for y in np.linspace(eye_y, mouth_y, 9).astype(int):
        if not 0 <= y < h:
            continue
        row = mask[y]
        ax = int(min(max(axis_x, 0), w - 1))
        lx = ax
        while lx > 0 and row[lx - 1]:
            lx -= 1
        rx = ax
        while rx < w - 1 and row[rx + 1]:
            rx += 1
        if lx > 0 and rx < w - 1:  # край головы в кадре с обеих сторон
            lefts.append(ax - lx)
            rights.append(rx - ax)
    if len(lefts) >= 4:
        lm, rm = float(np.median(lefts)), float(np.median(rights))
        out["half_widths"] = [round(lm), round(rm)]
        if max(lm, rm) > 1.8 * max(1.0, min(lm, rm)) and abs(lm - rm) > 0.15 * face_w:
            out["reasons"].append(f"голова несимметрична: {round(lm)} / {round(rm)} px от оси лица")
    # прямой разрез вдоль головы
    edge = cv2.Canny((mask * 255).astype(np.uint8), 50, 150)
    edge[:, :3] = edge[:, -3:] = 0
    edge[:3, :] = edge[-3:, :] = 0
    edge[int(chin[1] + 0.15 * face_h):, :] = 0  # плечи и одежда бывают прямыми — не в счёт
    lines = cv2.HoughLinesP(edge, 1, np.pi / 180, threshold=40, minLineLength=int(0.3 * h), maxLineGap=4)
    if lines is not None and len(lines):  # OpenCV на Linux без линий отдаёт пустой массив, а не None
        longest = max(float(np.hypot(x2 - x1_, y2 - y1_)) for x1_, y1_, x2, y2 in np.asarray(lines).reshape(-1, 4))
        out["straight"] = round(longest / h, 3)
        out["reasons"].append(f"прямой разрез по силуэту ({longest / h:.0%} высоты кадра)")
    # кто-то ещё в кадре: кусок маски выше подбородка, вне своей головы, у края кадра
    zone = head_zone((h, w), points)
    zone = cv2.dilate(zone, np.ones((max(3, int(0.3 * face_w)),) * 2, np.uint8))
    stray = mask.copy()
    stray[int(max(0, chin[1])):, :] = False
    stray &= zone == 0
    border = np.zeros_like(stray)
    border[:, :2] = border[:, -2:] = border[:2, :] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(stray.astype(np.uint8))
    extra = sum(int(stats[i][4]) for i in range(1, count) if (border & (labels == i)).any())
    if extra > 0.1 * h * w:  # длинные волосы до края кадра — 2…8 %, чужой человек — от 15 %
        out["stray"] = round(extra / (h * w), 3)
        out["reasons"].append(f"в кадре остался кто-то ещё или предмет у края ({extra / (h * w):.0%} кадра)")
    # согласие моделей в зоне головы
    if first is not None and second is not None:
        hy0, hy1 = int(max(0, top[1] - 0.4 * face_h)), int(min(h, chin[1]))
        a, b = first[hy0:hy1] >= 0.5, second[hy0:hy1] >= 0.5
        union = int((a | b).sum())
        iou = float((a & b).sum()) / union if union else 1.0
        out["models_agree"] = round(iou, 3)
        if iou < 0.75:
            out["reasons"].append(f"модели расходятся в зоне головы (согласие {iou:.0%})")
    out["ok"] = not [r for r in out["reasons"] if "проверить нельзя" not in r]
    return out


def compose(bgr: np.ndarray, mask: np.ndarray, s: BgSettings) -> np.ndarray:
    """Человек — пиксель в пиксель как на кропе, всё остальное — цвет фона. Ничего не смешивается."""
    return cutout.compose(bgr, mask, s.bgr())


def metrics(before: np.ndarray, after: np.ndarray, mask: np.ndarray, oval: np.ndarray) -> dict[str, Any]:
    """Анализ границ: человек и лицо не тронуты (бит в бит), линия лица в маске, фон до / после."""
    import cv2

    out = cutout.metrics(before, after, mask, oval)
    out["face_untouched"] = bool(np.array_equal(before[..., :3][oval > 0], after[oval > 0])) if oval.any() else None
    bg = mask == 0
    if bg.sum() >= 50:
        lb = cv2.cvtColor(before[..., :3], cv2.COLOR_BGR2LAB)[..., 0][bg].astype(np.float32) * (100 / 255)
        la = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)[..., 0][bg].astype(np.float32) * (100 / 255)
        out.update(bg_std_before=round(float(lb.std()), 2), bg_std_after=round(float(la.std()), 2),
                   bg_light_before=round(float(lb.mean()), 1), bg_light_after=round(float(la.mean()), 1))
    return out


@dataclasses.dataclass
class Cut:
    image: np.ndarray  # кроп на белом (BGR)
    mask: np.ndarray  # uint8 0/1: 1 — человек
    info: dict[str, Any]

    def mask_image(self) -> np.ndarray:
        """Чёрно-белая маска для хранения: 255 — человек, 0 — фон."""
        return (self.mask > 0).astype(np.uint8) * 255


def passport_version(bgr: np.ndarray, s: BgSettings, tools: Optional["Tools"],
                     exclude: Iterable[tuple[float, float, float, float]] = (),
                     outside: Optional[np.ndarray] = None, *, cutter: Any = "auto") -> Cut:
    """Кроп → версия на белом фоне, маска выреза и анализ границ. Прозрачный кроп (BGRA) — по цветной части."""
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = bgr[..., :3].copy()
    h, w = bgr.shape[:2]
    neighbours = list(exclude)
    outside = outside if s.fill and outside is not None and outside.shape == (h, w) else None
    points = tools.face_points(bgr) if tools is not None else None
    cut = cutter_for(s) if cutter == "auto" else cutter
    other = None  # маска другой модели — для проверки согласия
    if cut is not None:
        mask = cut.mask(bgr, points, neighbours, outside, s.trim)
        engine = f"{cut.name}@{cut.where}"
        if s.check and _can_segment(tools):
            other = (tools.person(bgr) >= 0.5).astype(np.uint8)
    else:
        if not _can_segment(tools):
            raise RuntimeError("нет модели сегментации — python -m scraper models download birefnet_portrait "
                               "(или mp_selfie), либо адрес сервиса bgremove")
        first = tools.person(bgr)
        second = tools.parse_person(bgr) if s.parsing and hasattr(tools, "parse_person") else None
        prob = first if second is None else np.maximum(first, second)
        mask = cutout.person_mask(prob, points, neighbours=neighbours, outside=outside, trim=s.trim)[0]
        engine = "mediapipe" + ("+bisenet" if second is not None else "")
        if second is not None:
            other = (first >= 0.5).astype(np.uint8)
    oval = oval_mask((h, w), points)
    mask = np.maximum(mask.astype(np.uint8), oval)  # линия лица — всегда человек, кто бы ни считал маску
    out = compose(bgr, mask, s)
    info = metrics(bgr, out, mask, oval)
    info["face_points"] = points is not None
    info["engine"] = engine
    if s.check:
        info["check"] = check_cut(mask, points, first=mask if other is not None else None, second=other)
    return Cut(out, mask, info)


def _can_segment(tools: Any) -> bool:
    """Есть ли сегментатор MediaPipe (он необязателен, когда фон отделяет BiRefNet)."""
    return tools is not None and hasattr(tools, "person") and getattr(tools, "segmenter", True) is not None


def acceptable(info: dict[str, Any], s: BgSettings) -> bool:
    """Делать ли версию с фоном: сомнительный вырез при «не делать» — нет."""
    return not (s.check and s.suspicious == "skip" and not (info.get("check") or {}).get("ok", True))


def neighbour_boxes(frame: Any, face: dict[str, Any], others: Iterable[dict[str, Any]]
                    ) -> list[tuple[float, float, float, float]]:
    """Лица соседей, чья голова попала в кадр, — их рамки лица в осях кропа (для деления маски)."""
    from . import frame as fr

    out = []
    for other in fr.neighbours(frame, others, face):
        x, y, w_, h_ = (float(other[k]) for k in ("x", "y", "w", "h"))
        part = _box_in_crop(frame, (x, y, x + w_, y + h_))
        if part is not None:
            out.append(part)
    return out


def _box_in_crop(frame: Any, box: tuple[float, float, float, float]) -> Optional[tuple[float, float, float, float]]:
    """Рамка в осях кропа без обрезки краем кадра (центр и размер соседа нужны целиком)."""
    import math

    a, b = math.cos(math.radians(frame.angle)), math.sin(math.radians(frame.angle))
    pts = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        dx, dy = x - frame.cx, y - frame.cy
        pts.append((frame.cx + a * dx + b * dy - frame.x0, frame.cy - b * dx + a * dy - frame.y0))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


__all__ = ["ServiceDown", "frame_outside", "BgSettings", "MODES", "MODE_LABELS", "Tools", "compose", "metrics", "passport_version",
           "check_cut", "acceptable", "CHECK_ACTIONS", "ENGINES", "Cut", "cutter_for", "neighbour_boxes", "parse_color",
           "oval_mask", "head_zone", "silhouette", "FACE_OVAL", "BG_CODE_VERSION"]
