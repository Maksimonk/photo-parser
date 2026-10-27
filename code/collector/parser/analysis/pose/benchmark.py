"""Замер оценщиков позы на размеченных наборах: AFLW2000-3D (валидация и отложенный тест) и BIWI.

* Набор: ``<cache>/pose_gt/aflw2000/AFLW2000/*.jpg`` + ``*.mat`` (``Pose_Para``: pitch, yaw,
  roll в радианах; ``pt3d_68`` — 68 точек). По протоколу 3DDFA/HopeNet отбрасываются
  лица с любым углом > 99°. Лицензия набора — только исследования (в git не кладём).
* Разбиение — устойчивое, по хэшу имени файла: ``val`` (подбор и выбор) и ``test``
  (только итоговый отчёт; на нём ничего не подбирается).
* Лицо для оценщиков — как в анализе: детектор(ы) профиля и их консенсус; из
  найденных берётся совпадающее с разметкой (IoU ≥ 0.3). Не нашлось — рамка и 5 точек
  из разметки (помечается ``det_fallback``): все оценщики получают один и тот же вход.
* Ответы оценщиков кэшируются (``<cache>/pose_bench/``) в «сырых» осях — без
  поправки соглашения: её подбирает ``selector`` на валидации. Ответы по отражению
  лица (``mirror``) — отдельный кэш ``<оценщик>~mirror``.
* Соглашение осей разметки приводится к соглашению анализа автоматически — по
  геометрии её же 68 точек (нос/глаза/рот), а не на глаз.
* BIWI Kinect Head Pose (``load_biwi``) — второй, независимый тест: поза с датчика
  глубины (точнее подгонки 3D-модели по фото у AFLW), другие камера и люди. Только отчёт:
  на нём ничего не подбирается. Углы считаются из матрицы поворота головы в осях RGB-камеры;
  конус — угол между направлением лица и осью камеры (от выбора осей Эйлера не зависит).
* Допуск (``tolerance``): 15° — граница примерная, лицо на пару градусов за ней ошибкой
  не считается. Лица с истинным конусом в (порог, порог + допуск] — нейтральные: их
  принятие не ошибка, отказ — не пропуск; в точность и полноту они не входят.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .cone import ConeRules, cone_angle, decide, KEEP
from .types import IDENTITY, Convention, PoseEstimate, PoseInput

MAX_GT_ANGLE = 99.0  # протокол AFLW2000: позы шире — отбрасываются
VAL, TEST = "val", "test"
VAL_SHARE = 50  # % набора в валидации


@dataclass
class Sample:
    """Одно размеченное лицо: путь, истинные углы (соглашение анализа), рамка и 5 точек разметки."""

    sample_id: str
    path: str
    yaw: float
    pitch: float
    roll: float
    gt_box: tuple[float, float, float, float]
    gt_landmarks5: Optional[np.ndarray]  # нет у BIWI
    split: str = VAL

    @property
    def cone(self) -> float:
        return cone_angle(self.yaw, self.pitch)


def split_of(sample_id: str) -> str:
    """Устойчивое разбиение по хэшу имени: не зависит от порядка и состава набора."""
    h = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8], 16)
    return VAL if h % 100 < VAL_SHARE else TEST


def gt_root() -> str:
    from ..config import cache_dir

    return os.path.join(cache_dir(), "pose_gt")


def bench_cache_dir() -> str:
    from ..config import cache_dir

    return os.path.join(cache_dir(), "pose_bench")


# --- AFLW2000-3D ---------------------------------------------------------------------------------


def _five_from_68(pts: np.ndarray) -> np.ndarray:
    """5 точек (как у детектора) из 68: центры глаз, кончик носа, углы рта."""
    right_eye = pts[36:42].mean(axis=0)
    left_eye = pts[42:48].mean(axis=0)
    return np.array([right_eye, left_eye, pts[30], pts[48], pts[54]], dtype=np.float64)


def find_aflw2000(root: Optional[str] = None) -> Optional[str]:
    """Папка с *.jpg/*.mat AFLW2000-3D (внутри ``pose_gt/aflw2000``), иначе ``None``."""
    base = root or os.path.join(gt_root(), "aflw2000")
    for cand in (os.path.join(base, "AFLW2000"), os.path.join(base, "AFLW2000-3D"), base):
        if os.path.isdir(cand) and any(n.endswith(".mat") for n in os.listdir(cand)):
            return cand
    return None


def load_aflw2000(folder: str, *, raw: bool = False) -> list[Sample]:
    """Разметка AFLW2000-3D. ``raw`` — углы как в файле (pitch, yaw, roll → градусы), без приведения."""
    from scipy.io import loadmat

    samples = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".mat"):
            continue
        sid = name[:-4]
        image = os.path.join(folder, sid + ".jpg")
        if not os.path.isfile(image):
            continue
        mat = loadmat(os.path.join(folder, name))
        pitch, yaw, roll = (math.degrees(float(v)) for v in np.asarray(mat["Pose_Para"]).reshape(-1)[:3])
        if max(abs(pitch), abs(yaw), abs(roll)) > MAX_GT_ANGLE:
            continue
        pts = np.asarray(mat["pt3d_68"], dtype=np.float64)[:2].T  # 68 × (x, y)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        samples.append(Sample(sid, image, yaw, pitch, roll, (float(x0), float(y0), float(x1 - x0), float(y1 - y0)),
                              _five_from_68(pts), split_of(sid)))
    if raw:
        return samples
    conv = gt_convention(samples)
    for s in samples:
        s.yaw, s.pitch, s.roll = conv.apply(s.yaw, s.pitch, s.roll)
    return samples


def gt_convention(samples: Sequence[Sample]) -> Convention:
    """Соглашение осей разметки → соглашение анализа: по геометрии 5 точек самой разметки.

    Для каждого из 16 вариантов (перестановка yaw/pitch × знаки) — согласие знаков с
    геометрической позой по точкам (``quality.geometric_pose``, она в соглашении анализа)
    на лицах с заметным поворотом; берётся вариант с наибольшим согласием.
    """
    from ..quality import geometric_pose

    pairs = []
    for s in samples:
        geo = geometric_pose(s.gt_landmarks5)
        if geo is not None:
            pairs.append(((s.yaw, s.pitch, s.roll), geo))
    if not pairs:
        return IDENTITY
    best, best_score = IDENTITY, -1.0
    for conv in Convention.all():
        agree = total = 0
        for (yaw, pitch, roll), geo in pairs:
            mapped = conv.apply(yaw, pitch, roll)
            for axis in range(3):
                if abs(mapped[axis]) > 10 and abs(geo[axis]) > 5:
                    total += 1
                    agree += int(math.copysign(1, mapped[axis]) == math.copysign(1, geo[axis]))
        score = agree / total if total else 0.0
        if score > best_score:
            best, best_score = conv, score
    return best


# --- BIWI Kinect Head Pose -----------------------------------------------------------------------

BIWI_FACE_MM = 150.0  # примерный размер рамки лица детектора на голове, мм (для сопоставления)


def find_biwi(root: Optional[str] = None) -> Optional[str]:
    """Папка BIWI (записи 01…24 с ``rgb.cal`` и кадрами), иначе ``None``."""
    if root is None:
        from ..datasets import dataset_dir

        root = dataset_dir("biwi")
    if os.path.isdir(root) and any(os.path.isfile(os.path.join(root, d, "rgb.cal")) for d in os.listdir(root)):
        return root
    return None


def _floats(path: str) -> list[float]:
    with open(path, encoding="utf-8") as fh:
        return [float(v) for v in fh.read().split()]


def biwi_direction(rotation: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Направление лица (единичный вектор) в осях анализа (z — к камере) по матрице поворота
    головы BIWI: ось z модели головы в осях камеры (камера смотрит вдоль +z), со знаком ``sign``."""
    face = sign * rotation[:, 2]
    return np.array([face[0], face[1], -face[2]])


def load_biwi(folder: str, *, step: int = 10) -> list[Sample]:
    """Кадры BIWI с позой (каждый ``step``-й по номеру): углы в соглашении анализа, рамка — проекция
    центра головы. Все — ``TEST``: набор только для отчёта."""
    samples: list[Sample] = []
    raw: list[tuple[str, str, np.ndarray, tuple[float, float, float, float]]] = []
    for record in sorted(d for d in os.listdir(folder) if d.isdigit()):
        base = os.path.join(folder, record)
        cal_path = os.path.join(base, "rgb.cal")
        if not os.path.isfile(cal_path):
            continue
        cal = _floats(cal_path)
        k = np.asarray(cal[:9]).reshape(3, 3)
        r_cam = np.asarray(cal[13:22]).reshape(3, 3)  # глубина → RGB (после 4 коэффициентов дисторсии)
        t_cam = np.asarray(cal[22:25])
        for name in sorted(os.listdir(base)):
            if not name.endswith("_pose.txt"):
                continue
            number = int(name.split("_")[1])
            if number % step:
                continue
            image = os.path.join(base, name.replace("_pose.txt", "_rgb.png"))
            if not os.path.isfile(image):
                continue
            pose = _floats(os.path.join(base, name))
            rot = r_cam @ np.asarray(pose[:9]).reshape(3, 3)
            center = r_cam @ np.asarray(pose[9:12]) + t_cam
            if center[2] <= 0:
                continue
            u = k[0, 0] * center[0] / center[2] + k[0, 2]
            v = k[1, 1] * center[1] / center[2] + k[1, 2]
            side = k[0, 0] * BIWI_FACE_MM / center[2]
            raw.append((f"biwi{record}_{number:05d}", image, rot, (u - side / 2, v - side / 2, side, side)))
    # куда смотрит ось z модели головы — по самим данным: почти все кадры BIWI — лицом к камере
    # (поворот до ±75°), значит знак, при котором направление «из лица» в среднем к камере, — верный
    z = [biwi_direction(rot)[2] for _, _, rot, _ in raw]
    sign = 1.0 if not z or float(np.median(z)) >= 0 else -1.0
    for sid, image, rot, box in raw:
        d = biwi_direction(rot, sign)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, d[1]))))
        yaw = math.degrees(math.atan2(-d[0], d[2]))
        samples.append(Sample(sid, image, yaw, pitch, float("nan"), box, None, TEST))
    return samples


# --- вход для оценщиков: лицо, как его видит анализ ----------------------------------------------


@dataclass
class FaceInput:
    box: tuple[float, float, float, float]
    landmarks5: Optional[list[list[float]]]
    score: float
    fallback: bool  # детектор не нашёл — рамка и точки из разметки


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_face(sample: Sample, detections: Sequence) -> FaceInput:
    """Найденное детектором лицо, совпадающее с разметкой; иначе — рамка и точки разметки."""
    best, best_iou = None, 0.3
    for d in detections:
        overlap = _iou((d.x, d.y, d.w, d.h), sample.gt_box)
        if overlap >= best_iou:
            best, best_iou = d, overlap
    if best is not None:
        lm = None if best.landmarks is None else np.asarray(best.landmarks, np.float64).reshape(-1, 2).tolist()
        return FaceInput((best.x, best.y, best.w, best.h), lm, float(best.score), False)
    x, y, w, h = sample.gt_box
    pad = 0.1 * max(w, h)  # рамка детектора обычно чуть шире облака точек
    lm = sample.gt_landmarks5.tolist() if sample.gt_landmarks5 is not None else None
    return FaceInput((x - pad, y - pad, w + 2 * pad, h + 2 * pad), lm, 1.0, True)


# --- прогон и кэш --------------------------------------------------------------------------------


@dataclass
class Record:
    """Ответ одного оценщика на одном лице набора (сырые оси — без поправки соглашения)."""

    sample_id: str
    backend: str
    yaw: Optional[float]
    pitch: Optional[float]
    roll: Optional[float]
    confidence: float
    runtime_ms: float
    error: Optional[str]

    def estimate(self, convention: Convention = IDENTITY) -> PoseEstimate:
        if self.error is not None or self.yaw is None or self.pitch is None:
            return PoseEstimate.failed(self.backend, self.error or "no_pose", self.runtime_ms)
        yaw, pitch, roll = convention.apply(self.yaw, self.pitch, self.roll if self.roll is not None else 0.0)
        return PoseEstimate(self.backend, yaw, pitch, roll if self.roll is not None else None,
                            self.confidence, self.runtime_ms)


def _cache_path(dataset: str, backend: str, version: str, detector_tag: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{backend}@{version}@{detector_tag}")
    return os.path.join(bench_cache_dir(), dataset, safe + ".jsonl")


def _read_cache(path: str) -> dict[str, Record]:
    out: dict[str, Record] = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                out[row["sample_id"]] = Record(**row)
            except (ValueError, KeyError, TypeError):
                continue
    return out


class Detector:
    """Детекция как в анализе: детекторы профиля → консенсус (кэш по картинке)."""

    def __init__(self, profile: Optional[str] = None, log: Callable[[str], None] = print):
        from ..config import load_config
        from ..zoo import registry

        self.cfg = load_config(warn=lambda _m: None)
        prof = profile or self.cfg.profile
        names = registry.select(prof, task="detect", enable=self.cfg.enable_models, disable=self.cfg.disable_models)
        loaded = registry.load(names, log=log, reuse=True)
        self.models = list(loaded.instances.values())
        if not self.models:
            from .. import models
            from ..detectors import YuNetDetector

            self.models = [YuNetDetector(models.model_path("yunet"))]
        self.tag = "+".join(f"{m.name}-{m.version}" for m in self.models)

    def detect(self, bgr: np.ndarray) -> list:
        from .. import multimodel
        from ..detectors import detect_scaled

        per_model = {}
        for m in self.models:
            try:
                per_model[m.name] = detect_scaled(m, bgr, self.cfg.detect_max_side)
            except Exception:  # noqa: BLE001
                continue
        if len(per_model) > 1:
            return [c.detection for c in multimodel.consensus(per_model, image_size=(bgr.shape[1], bgr.shape[0]))]
        return next(iter(per_model.values()), [])


def detect_samples(samples: Sequence[Sample], dataset: str, detector: Detector,
                   log: Callable[[str], None] = print) -> dict[str, FaceInput]:
    """Лица для оценщиков по каждому образцу (кэш: детекция одна на набор и детектор)."""
    import cv2

    path = os.path.join(bench_cache_dir(), dataset, f"faces@{hashlib.sha1(detector.tag.encode()).hexdigest()[:10]}.jsonl")
    cached: dict[str, FaceInput] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    cached[row["sample_id"]] = FaceInput(tuple(row["box"]), row["landmarks5"], row["score"], row["fallback"])
                except (ValueError, KeyError):
                    continue
    todo = [s for s in samples if s.sample_id not in cached]
    if todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log(f"[*] поза: детекция {len(todo)} лиц набора {dataset} ({detector.tag})")
        with open(path, "a", encoding="utf-8") as fh:
            for s in todo:
                bgr = cv2.imread(s.path, cv2.IMREAD_COLOR)
                face = match_face(s, detector.detect(bgr) if bgr is not None else [])
                cached[s.sample_id] = face
                fh.write(json.dumps({"sample_id": s.sample_id, "box": list(face.box), "landmarks5": face.landmarks5,
                                     "score": face.score, "fallback": face.fallback}) + "\n")
    return cached


def run_backend(name: str, samples: Sequence[Sample], faces: dict[str, FaceInput], dataset: str,
                detector_tag: str, *, mirror: bool = False, log: Callable[[str], None] = print) -> dict[str, Record]:
    """Ответы оценщика на образцах (кэш по версии оценщика и детектора; досчитывается недостающее).

    ``mirror`` — по отражению лица (сырые оси отражённого кадра: в оси исходного их
    переводит ``selector`` после поправки соглашения).
    """
    import cv2

    from . import backends
    from .mirror import SUFFIX, mirror_input

    backend = backends.create(name)
    tag = name + (SUFFIX if mirror else "")
    path = _cache_path(dataset, tag, backend.version, hashlib.sha1(detector_tag.encode()).hexdigest()[:10])
    records = _read_cache(path)
    todo = [s for s in samples if s.sample_id not in records]
    if not todo:
        return records
    problem = backend.ensure_loaded()
    if problem:
        log(f"[!] поза: {name} недоступен: {problem}")
        return {s.sample_id: Record(s.sample_id, name, None, None, None, 0.0, 0.0, problem) for s in samples}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    started = time.monotonic()
    with open(path, "a", encoding="utf-8") as fh:
        for i, s in enumerate(todo, 1):
            bgr = cv2.imread(s.path, cv2.IMREAD_COLOR)
            face = faces[s.sample_id]
            if bgr is None:
                rec = Record(s.sample_id, name, None, None, None, 0.0, 0.0, "unreadable")
            else:
                lm = None if face.landmarks5 is None else np.asarray(face.landmarks5, np.float64)
                inp = PoseInput(bgr, tuple(face.box), lm, face.score)
                est = backend.estimate(mirror_input(inp) if mirror else inp)
                rec = Record(s.sample_id, name, est.yaw, est.pitch, est.roll, est.confidence,
                             round(est.runtime_ms, 3), est.error)
            records[s.sample_id] = rec
            fh.write(json.dumps(rec.__dict__) + "\n")
            if i % 250 == 0:
                log(f"[*] поза: {tag} {i}/{len(todo)} · {time.monotonic() - started:.0f} с")
    return records


# --- метрики -------------------------------------------------------------------------------------


@dataclass
class Metrics:
    n: int
    failures: int
    mae_yaw: float
    mae_pitch: float
    mae_roll: float
    mae_cone: float
    precision: float
    recall: float
    f1: float
    f_beta: float
    uncertain: float  # доля лиц с ответом uncertain
    ms_mean: float
    ms_p95: float
    tp: int = 0
    fp: int = 0
    fn: int = 0
    f_beta_w: float = 0.0  # Fβ, где ложное «годно» весит больше, чем дальше лицо от конуса
    fp_severe: int = 0  # ложных «годно» с истинным конусом больше порога + 10°
    near: int = 0  # принятых из нейтральной полосы (порог, порог + допуск] — не ошибка
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d.pop("extra", None)
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def _nanmean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    return float(np.nanmean(arr)) if arr.size and np.any(np.isfinite(arr)) else float("nan")


FP_FREE = 5.0  # ложное «годно» в пределах столько градусов за допуском — обычный вес 1
FP_SCALE = 10.0  # дальше вес растёт на 1 каждые столько градусов (профиль при 75° ≈ 6.5)
TOLERANCE = 3.0  # градусы за порогом, которые ошибкой не считаются (15° — граница примерная)


def fp_weight(gt_cone: float, max_cone: float, tolerance: float = 0.0) -> float:
    """Вес ложного «годно»: чем дальше лицо от конуса, тем хуже (профиль среди «анфас»)."""
    return 1.0 + max(0.0, gt_cone - max_cone - tolerance - FP_FREE) / FP_SCALE


def truth(gt_cone: float, max_cone: float, tolerance: float) -> int:
    """Класс по разметке: 1 — в конусе, −1 — за конусом дальше допуска, 0 — нейтральная полоса."""
    if gt_cone <= max_cone:
        return 1
    return -1 if gt_cone > max_cone + tolerance else 0


def outcomes(samples: Sequence[Sample], estimates: Sequence[PoseEstimate], rules: ConeRules, *,
             tolerance: float = 0.0) -> np.ndarray:
    """Исходы по лицам (n × 5): в конусе по разметке, принято (keep), uncertain, без ответа,
    вес ложного «годно» (0, если не ложное; нейтральная полоса — не ложное). Из них метрики
    считаются сложением — так быстро считается бутстреп выбора.
    """
    out = np.zeros((len(samples), 5), dtype=np.float64)
    r = replace(rules, max_roll=None)
    for i, (s, e) in enumerate(zip(samples, estimates, strict=True)):
        cls = truth(s.cone, rules.max_cone, tolerance)
        out[i, 0] = cls == 1
        if not e.ok:
            out[i, 3] = 1
            continue
        d = decide(e.yaw, e.pitch, e.roll, r, spread=e.spread, guard_cone=e.guard_cone)
        out[i, 1] = d.decision == KEEP
        out[i, 2] = d.decision not in (KEEP, "reject")
        if d.decision == KEEP and cls == -1:
            out[i, 4] = fp_weight(s.cone, rules.max_cone, tolerance)
    return out


def counts_score(pos_acc: np.ndarray, fpw: np.ndarray, pos: np.ndarray, unc: np.ndarray, fail: np.ndarray,
                 n: np.ndarray, *, beta: float, uncertain_penalty: float, failure_penalty: float) -> np.ndarray:
    """Цель по счётчикам (векторно): Fβ с весами ложных «годно» − штраф·uncertain − штраф·без ответа."""
    tp = pos_acc
    fp = fpw
    fn = pos - pos_acc
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
        recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
        b2 = beta * beta
        fb = np.where(precision + recall > 0, (1 + b2) * precision * recall / np.maximum(b2 * precision + recall, 1e-12), 0.0)
    return fb - uncertain_penalty * unc / n - failure_penalty * fail / n


def evaluate(samples: Sequence[Sample], estimates: Sequence[PoseEstimate], rules: ConeRules, *,
             beta: float = 0.5, tolerance: float = 0.0) -> Metrics:
    """Метрики набора: MAE углов (по ответившим), конус keep/reject (P/R/F1/Fβ), доля uncertain, скорость.

    Положительный класс — лицо в конусе по разметке; ложное «годно» — принятое лицо за
    конусом дальше допуска (нейтральная полоса не считается ни ошибкой, ни пропуском).
    «Принято» — только ответ keep (uncertain и отказ оценщика — не приняты).
    """
    tp = fp = fn = failures = uncertain = severe = near = 0
    fp_w = 0.0
    err = {"yaw": [], "pitch": [], "roll": [], "cone": []}
    times = []
    for s, e in zip(samples, estimates, strict=True):
        times.append(e.runtime_ms)
        cls = truth(s.cone, rules.max_cone, tolerance)
        positive = cls == 1
        if not e.ok:
            failures += 1
            fn += int(positive)
            continue
        err["yaw"].append(abs(e.yaw - s.yaw))
        err["pitch"].append(abs(e.pitch - s.pitch))
        if e.roll is not None and math.isfinite(e.roll):
            err["roll"].append(abs(e.roll - s.roll))
        err["cone"].append(abs(e.cone - s.cone))
        d = decide(e.yaw, e.pitch, e.roll, replace(rules, max_roll=None), spread=e.spread, guard_cone=e.guard_cone)
        if d.decision == KEEP:
            tp += int(positive)
            fp += int(cls == -1)
            near += int(cls == 0)
            if cls == -1:
                fp_w += fp_weight(s.cone, rules.max_cone, tolerance)
                severe += int(s.cone > rules.max_cone + 10)
        else:
            uncertain += int(d.decision != "reject")
            fn += int(positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    b2 = beta * beta
    fb = (1 + b2) * precision * recall / (b2 * precision + recall) if precision + recall else 0.0
    pw = tp / (tp + fp_w) if tp + fp_w else 0.0
    fbw = (1 + b2) * pw * recall / (b2 * pw + recall) if pw + recall else 0.0
    n = len(samples)
    t = np.asarray(times, dtype=np.float64) if times else np.zeros(1)
    return Metrics(n, failures, _nanmean(err["yaw"]), _nanmean(err["pitch"]), _nanmean(err["roll"]),
                   _nanmean(err["cone"]), precision, recall, f1, fb, uncertain / n if n else 0.0,
                   float(t.mean()), float(np.percentile(t, 95)), tp, fp, fn, fbw, severe, near)
