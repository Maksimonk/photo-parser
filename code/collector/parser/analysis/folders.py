"""Папки для человека: все фото, каждое лицо отдельно, фото с рамками.

``data/photos/`` (``PHOTO_PARSER_PHOTOS_DIR``):

* ``raw/<домен>/<номер>_<подпись>.<ext>`` — все скачанные фото, по одному файлу на
  содержимое, с понятными именами (служебное хранилище ``collector/raw_all`` — по
  хэшам). На APFS файл — клон (места не занимает, правка копии оригинал не меняет),
  иначе обычная копия;
* ``faces/<решение>/<домен>/<номер>_<подпись>_face<N>.jpg`` — каждое лицо отдельным снимком
  (на командном фото 10 лиц — 10 файлов), разложено по решению (``layout.py``):
  ``accepted`` — годные, ``uncertain`` — нужен взгляд человека (только при настройке
  ``pose_uncertain = ask``: поза у границы конуса или оценщики спорят; по умолчанию такое
  лицо — отказ «не анфас»), ``rejected/<причина>`` — отбракованные (мелкое, размыто, не анфас…). Кроп «как на документы» (``face_crop_mode = id``):
  лицо занимает не больше ``face_crop_face_height`` высоты кадра (по умолчанию 60 %),
  кадр ``face_crop_aspect`` (3:4), над лицом запас под волосы. Лицо и так больше порога
  (исходник уже обрезан по лицу) — берётся фото целиком, а лицо уходит в «Нужна
  проверка» (``face_fills_frame``); не хватает только ширины — кадр по ширине исходника.
  Наклон головы выпрямляется к 0° (``face_crop_level``, ``pose/level.py``): угол — медиана голосов
  линии глаз и оценщиков позы; повёрнутый кадр, выходящий за фото, сдвигается и сужается
  вокруг лица — края не дорисовываются никогда. Измеренный наклон и поворот — ``face_level``.
  ``tight`` — голова целиком с полем ``face_crop_tight_margin``, без дорисовки (у края фото кадр обрезается);
* ``annotated/<домен>/<номер>_<подпись>.jpg`` — фото с лицами: рамка и номер каждого
  лица, уверенность детектора в процентах; зелёная — годное лицо, жёлтая — под вопросом,
  оранжевая — отбраковано (причина подписана).

Ложные срабатывания (``low_confidence``, ``not_face``) в ``faces`` не попадают, на ``annotated``
видны оранжевыми. Картинка читается тем же кодом, что в анализе (``decode``): AVIF, GIF,
EXIF-поворот; прозрачный фон (фон удалён) — нейтральный серый, в ``raw/`` — исходник
с прозрачностью. Папки — производные: пересобираются (``--rebuild``) или
досчитываются при каждом анализе; удаляются только файлы, записанные сюда же
(список — ``.manifest.json``). Исходные фото и базы не меняются.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from typing import Any, Callable, Optional
from urllib.parse import unquote

import cv2
import numpy as np

from ..db.connection import Database
from .config import AnalysisConfig
from .decode import ALPHA_FILL_TAG, DecodeError, MissingFileError, load_bgr
from .quality import NOT_REAL_FACES

FOLDERS = ("raw", "faces", "annotated")
FALSE_FACES = NOT_REAL_FACES
CROP_CODE_VERSION = 6  # 6: выпрямление голосованием (глаза + оценщики позы), кадр сдвигается/сужается у края; 5: выпрямление по линии глаз; 4: голова +50 % со всех сторон; 2: tight — голова целиком (head_box); 3: tight без дорисовки краёв
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_SPACES = re.compile(r"\s+")


@dataclasses.dataclass(frozen=True)
class CropSettings:
    mode: str = "id"  # id | tight
    face_height: float = 0.6  # доля высоты кадра под лицо (id)
    aspect: float = 0.75  # ширина / высота кадра (id): 3:4, как фото на документы
    top_share: float = 0.55  # доля свободной высоты над лицом (волосы выше рамки детектора)
    margin: float = 0.15  # tight: поле вокруг головы (доля её размера) — немного окружения
    padding: str = "replicate"  # replicate | white
    level: bool = True  # выпрямить к 0° (pose/level.py; края не дорисовываются)

    @classmethod
    def from_config(cls, cfg: AnalysisConfig) -> "CropSettings":
        return cls(mode=cfg.face_crop_mode, face_height=cfg.face_crop_face_height,
                   aspect=cfg.face_crop_aspect, margin=cfg.face_crop_tight_margin,
                   padding=cfg.face_crop_padding, level=getattr(cfg, "face_crop_level", True))

    def key(self) -> str:
        # версия кода кропа в ключе: поменялась геометрия — лица пересобираются сами
        data = {**dataclasses.asdict(self), "code": CROP_CODE_VERSION}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


# рамка детектора — брови…подбородок; голова целиком (лоб, волосы, уши) — с запасом
HEAD_PAD = {"top": 0.50, "side": 0.50, "bottom": 0.50}  # доля высоты/ширины рамки детектора


def head_box(x: float, y: float, w: float, h: float, img_w: Optional[int] = None,
             img_h: Optional[int] = None) -> tuple[int, int, int, int]:
    """Рамка головы целиком (для показа и кропа tight); в пределах кадра, если он задан."""
    x0 = x - w * HEAD_PAD["side"]
    x1 = x + w * (1 + HEAD_PAD["side"])
    y0 = y - h * HEAD_PAD["top"]
    y1 = y + h * (1 + HEAD_PAD["bottom"])
    if img_w is not None and img_h is not None:
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(img_w), x1), min(float(img_h), y1)
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def crop_box(x: float, y: float, w: float, h: float, s: CropSettings) -> tuple[int, int, int, int]:
    """Рамка кропа (может выходить за кадр): (x0, y0, x1, y1)."""
    if s.mode == "tight":
        # голова целиком плюс поле ``margin`` (немного окружения), квадрат
        hx0, hy0, hx1, hy1 = head_box(x, y, w, h)
        side = int(round(max(hx1 - hx0, hy1 - hy0) * (1 + 2 * s.margin)))
        x0 = int(round((hx0 + hx1) / 2 - side / 2))
        y0 = int(round((hy0 + hy1) / 2 - side / 2))
        return x0, y0, x0 + side, y0 + side
    height = int(round(h / max(0.05, min(1.0, s.face_height))))
    # ширина — по пропорции кадра; только очень широкое лицо (профиль, шапка) раздвигает
    # кадр, чтобы лицо не упиралось в края (не больше 85 % ширины)
    width = int(round(max(height * s.aspect, w / 0.85)))
    x0 = int(round(x + w / 2 - width / 2))
    y0 = int(round(y - s.top_share * (height - h)))
    return x0, y0, x0 + width, y0 + height


def fit_box(box: tuple[int, int, int, int], img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Сдвинуть рамку внутрь кадра, если помещается (доля лица не меняется)."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= img_w:
        x0 = min(max(0, x0), img_w - bw)
    if bh <= img_h:
        y0 = min(max(0, y0), img_h - bh)
    return x0, y0, x0 + bw, y0 + bh


def cut(bgr: np.ndarray, box: tuple[int, int, int, int], padding: str = "replicate") -> np.ndarray:
    """Вырезать рамку; часть за краем кадра — дорисовать (а не сжать лицо)."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    pad = (max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w))
    inner = bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if not any(pad):
        return inner.copy()
    if padding == "white":
        return cv2.copyMakeBorder(inner, *pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.copyMakeBorder(inner, *pad, cv2.BORDER_REPLICATE)


ANNOTATE_VERSION = "annotated-v7-pose"
FACE_CROP_CHECK = "face_crop"  # проверка в review_flags: лицо не уложить в долю кадра


def face_crop(bgr: np.ndarray, face: dict[str, Any], s: CropSettings) -> tuple[np.ndarray, Optional[float]]:
    """Кроп лица. Вернуть (снимок, доля высоты лица) — доля не None, если лицо не уложить
    в ``face_height`` (исходник уже обрезан по лицу): тогда снимок — фото целиком.

    id: рамка выше кадра — порог не выполнить, берётся всё фото (решение владельца: лицо
    уже вырезано, дорисовывать не нужно) и лицо уходит в «Нужна проверка»; не хватает
    только ширины — кадр обрезается по ширине исходника (порог соблюдён). tight — поле
    за краем дорисовывается (``padding``).
    """
    img_h, img_w = bgr.shape[:2]
    box = crop_box(face["x"], face["y"], face["w"], face["h"], s)
    if s.mode == "tight":
        # без дорисовки: кадр сдвигается внутрь фото, лишнее за краем обрезается —
        # только настоящее окружение (полосы «продолжения краёв» выглядели плохо)
        x0, y0, x1, y1 = fit_box(box, img_w, img_h)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img_w, x1), min(img_h, y1)
        return _cut_level(bgr, face, (x0, y0, x1, y1), s), None
    x0, y0, x1, y1 = box
    if y1 - y0 > img_h:
        return bgr.copy(), float(face["h"]) / max(1, img_h)
    if x1 - x0 > img_w:
        x0, x1 = 0, img_w
    return _cut_level(bgr, face, fit_box((x0, y0, x1, y1), img_w, img_h), s), None


def eye_angle(face: dict[str, Any]) -> Optional[float]:
    """Наклон линии глаз (градусы; > 0 — по часовой) по 5 точкам детектора; точек нет — None."""
    from .pose.level import eye_line

    return eye_line(face.get("landmarks") if face.get("landmarks") is not None else face.get("landmarks_json"))


def _cut_level(bgr: np.ndarray, face: dict[str, Any], box: tuple[int, int, int, int], s: CropSettings) -> np.ndarray:
    """Вырезать рамку (внутри кадра) с выравниванием к 0° (``pose/level.py``).

    Угол — ``face["level"]`` (голосование глаз и оценщиков позы); его нет — по линии глаз.
    Итог (на сколько повёрнут, почему нет) — в ``face["level_done"]`` для ``face_level``.
    """
    from .pose import level as lv

    if not s.level:
        x0, y0, x1, y1 = box
        face["level_done"] = (0.0, "выравнивание выключено (face_crop_level)")
        return bgr[y0:y1, x0:x1].copy()
    lvl = face.get("level") or lv.measure(face.get("landmarks") if face.get("landmarks") is not None
                                          else face.get("landmarks_json"), {})
    image, rotated, note = lv.cut(bgr, box, (float(face["x"]), float(face["y"]), float(face["w"]), float(face["h"])), lvl)
    face["level_done"] = (rotated, note)
    return image


# короткие подписи причин отказа (полные — в базе и в разделе «Разметка»)
_SHORT_REASON = {"blurry": "blur", "extreme_pose": "pose", "low_confidence": "low", "not_face": "not face", "too_small": "small",
                 "not_photo": "not photo", "duplicate": "dup", "low_quality": "quality",
                 "pose_not_frontal": "not frontal", "pose_tilted": "tilted", "pose_uncertain": "pose?"}
_GREEN, _YELLOW, _ORANGE = (60, 200, 60), (0, 210, 255), (0, 150, 255)


def _face_color(f: dict[str, Any]) -> tuple[int, int, int]:
    if f["reject_reason"] is not None:
        return _ORANGE
    return _YELLOW if f.get("decision") == "uncertain" else _GREEN


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def annotate(bgr: np.ndarray, faces: list[dict[str, Any]]) -> np.ndarray:
    """Тонкие рамки лиц и короткие подписи «#номер уверенность%» на полупрозрачной подложке.

    Подпись ставится туда, где она не перекрывает другие подписи и чужие рамки: над
    рамкой, под ней, справа, слева или внутри; если свободного места нет — где
    перекрытие меньше. Зелёная — годное лицо, оранжевая — отбраковано (причина коротко).
    """
    out = bgr.copy()
    h, w = out.shape[:2]
    side = max(h, w)
    thick = max(1, round(side / 1600))
    scale = max(0.35, min(0.9, side / 2600))
    text_thick = 1
    pad = max(2, round(scale * 4))
    boxes = [head_box(f["x"], f["y"], f["w"], f["h"], w, h) for f in faces]
    for f, box in zip(faces, boxes, strict=True):
        cv2.rectangle(out, box[:2], box[2:], _face_color(f), thick, cv2.LINE_AA)
    placed: list[tuple[int, int, int, int]] = []
    overlay = out.copy()
    labels = []
    for n, (f, box) in enumerate(zip(faces, boxes, strict=True), 1):
        color = _face_color(f)
        label = f"#{n} {round(100 * float(f['det_score'] or 0))}%"
        if f["reject_reason"] is not None:
            label += f" {_SHORT_REASON.get(f['reject_reason'], f['reject_reason'])}"
        elif f.get("decision") == "uncertain":
            label += " pose?"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, text_thick)
        lw, lh = tw + 2 * pad, th + base + 2 * pad
        x0, y0, x1, y1 = box
        candidates = [(x0, y0 - lh - thick), (x0, y1 + thick), (x1 + thick, y0), (x0 - lw - thick, y0),
                      (x0 + thick, y0 + thick)]
        others = [b for b in boxes if b != box]
        best, best_cost = None, None
        for cx, cy in candidates:
            rect = (cx, cy, cx + lw, cy + lh)
            if rect[0] < 0 or rect[1] < 0 or rect[2] > w or rect[3] > h:
                continue
            cost = sum(_overlap(rect, r) for r in placed) * 4 + sum(_overlap(rect, b) for b in others)
            if best_cost is None or cost < best_cost:
                best, best_cost = rect, cost
                if cost == 0:
                    break
        if best is None:  # картинка меньше подписи — прижать к краю
            cx, cy = min(max(0, x0), max(0, w - lw)), min(max(0, y0 - lh), max(0, h - lh))
            best = (cx, cy, cx + lw, cy + lh)
        placed.append(best)
        cv2.rectangle(overlay, best[:2], best[2:], color, -1)
        labels.append((label, best, base))
    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)  # подложка полупрозрачная
    for label, rect, base in labels:
        cv2.putText(out, label, (rect[0] + pad, rect[3] - pad - base), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (20, 20, 20), text_thick, cv2.LINE_AA)
    return out


def slug(text: Optional[str], limit: int = 60) -> str:
    """Подпись → кусок имени файла (кириллица сохраняется, запрещённое — «_»)."""
    text = unicodedata.normalize("NFC", text or "")
    text = _SPACES.sub("_", _UNSAFE.sub(" ", text)).strip("._ ")
    return text[:limit].rstrip("._ ")


def _name_part(row: dict[str, Any]) -> str:
    for key in ("alt_text", "caption", "title"):
        part = slug(row.get(key))
        if part:
            return part
    url = (row.get("source_url") or "").split("?", 1)[0].rstrip("/")
    name = unquote(os.path.splitext(os.path.basename(url))[0])
    return slug(name) or (row.get("sha256") or "")[:12]


def clone_or_copy(src: str, dst: str) -> None:
    """Копия файла: на APFS (macOS) — клон без занятого места; иначе обычная копия."""
    tmp = f"{dst}.tmp-{os.getpid()}"
    if sys.platform == "darwin":
        try:
            import ctypes

            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
            if libc.clonefile(os.fsencode(src), os.fsencode(tmp), 0) == 0:
                os.replace(tmp, dst)
                return
        except (OSError, AttributeError):
            pass
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def jpeg_bytes(image: np.ndarray, quality: int = 92) -> bytes:
    """BGR → байты JPEG (для папок и выгрузки в zip)."""
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("не удалось закодировать JPEG")
    return buf.tobytes()


def png_bytes(image: np.ndarray) -> bytes:
    """BGR / BGRA → байты PNG (кроп с прозрачностью в выгрузке)."""
    # сжатие 6 (по умолчанию у OpenCV 1): портрет с альфой в ~1,6 раза меньше, без потерь
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise ValueError("не удалось закодировать PNG")
    return buf.tobytes()


def _write_jpeg(path: str, image: np.ndarray, quality: int = 92) -> None:
    data = jpeg_bytes(image, quality)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class _Manifest:
    """Что эта программа записала в папку: только эти файлы она может заменить/удалить."""

    def __init__(self, root: str):
        self.path = os.path.join(root, ".manifest.json")
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = {}
        self.files: dict[str, str] = data.get("files", {})  # путь → подпись источника
        self.params: str = data.get("params", "")

    def save(self, params: str) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp-{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"params": params, "files": self.files}, fh, ensure_ascii=False)
        os.replace(tmp, self.path)


def _collector_rows(collector_path: str) -> dict[str, dict[str, Any]]:
    """sha256 → первая строка коллектора с этим содержимым (имя, домен, подписи)."""
    from .source import CollectorUnavailableError, open_collector_readonly

    try:
        conn = open_collector_readonly(collector_path)
    except CollectorUnavailableError:
        return {}
    try:
        rows = conn.execute(
            "SELECT image_id, sha256, path, domain, source_url, alt_text, caption, title FROM images "
            "WHERE sha256 IS NOT NULL AND path IS NOT NULL AND download_status = 'downloaded' "
            "ORDER BY image_id").fetchall()
    finally:
        conn.close()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out.setdefault(r["sha256"], dict(r))
    return out


def sync(adb: Database, *, data_dir: str, collector_path: str, out_dir: str, crop: CropSettings,
         rebuild: bool = False, log: Callable[[str], None] = print) -> dict[str, int]:
    """Досчитать три папки; ``rebuild`` — переписать всё своё заново."""
    collector = _collector_rows(collector_path)
    stats = {"raw": 0, "faces": 0, "annotated": 0, "removed": 0, "errors": 0, "whole_photo": 0, "leveled": 0}
    os.makedirs(out_dir, exist_ok=True)

    # --- raw: все скачанные фото, по одному файлу на содержимое ---------------------
    raw_root = os.path.join(out_dir, "raw")
    man = _Manifest(raw_root)
    wanted: dict[str, str] = {}
    for sha, row in collector.items():
        ext = os.path.splitext(row["path"])[1].lower() or ".jpg"
        rel = os.path.join(slug(row["domain"]) or "_", f"{row['image_id']:06d}_{_name_part(row)}{ext}")
        wanted[rel] = sha
        dst = os.path.join(raw_root, rel)
        if not rebuild and man.files.get(rel) == sha and os.path.isfile(dst):
            continue
        src = os.path.join(data_dir, row["path"])
        if not os.path.isfile(src):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            clone_or_copy(src, dst)
        except OSError as exc:
            stats["errors"] += 1
            log(f"[!] photos/raw: {rel}: {exc}")
            continue
        man.files[rel] = sha
        stats["raw"] += 1
    stats["removed"] += _drop_stale(raw_root, man, wanted)
    man.save("raw-v1")

    # --- лица и рамки: по картинкам анализа -----------------------------------------
    faces_by_sha: dict[str, list[dict[str, Any]]] = {}
    from . import alpha
    from .layout import bucket_for_reason
    from .pose import store as pose_store

    # прозрачность у картинок, разобранных до её замера: их кропы были на чёрном — пересобрать
    alpha.backfill(adb, data_dir, log=log)
    for r in adb.query_all(
            "SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.det_score, f.reject_reason, f.landmarks_json, a.path, "
            "a.source_kind, a.video_sha256, a.frame_ms, a.alpha_fill FROM faces f "
            "JOIN analysis_images a ON a.sha256 = f.sha256 ORDER BY f.sha256, f.x, f.face_id"):
        face = dict(r)
        # «под вопросом» — итог фильтра позы (ручная метка «поворот головы» сильнее)
        face["decision"] = pose_store.effective(adb, int(face["face_id"]))[0] if face["reject_reason"] is None else "reject"
        face["bucket"] = bucket_for_reason(face["reject_reason"], face["decision"])
        faces_by_sha.setdefault(r["sha256"], []).append(face)
    from .pose import level as lv

    # наклон для выравнивания: линия глаз + наклон по каждому оценщику позы (медиана)
    lv.attach(adb.query_all, [f for faces in faces_by_sha.values() for f in faces])
    leveled: list[tuple[int, Any, float, str]] = []
    face_root, ann_root = os.path.join(out_dir, "faces"), os.path.join(out_dir, "annotated")
    face_man, ann_man = _Manifest(face_root), _Manifest(ann_root)
    crop_key = crop.key()
    redo_faces = rebuild or face_man.params != crop_key
    redo_ann = rebuild or ann_man.params != ANNOTATE_VERSION  # сменился вид рамок — перерисовать
    want_faces: dict[str, str] = {}
    want_ann: dict[str, str] = {}
    too_big: dict[int, Optional[float]] = {}  # лицо → доля высоты, если в порог не уложить
    for sha, faces in faces_by_sha.items():
        row = collector.get(sha)
        if row is not None:
            base = os.path.join(slug(row["domain"]) or "_", f"{row['image_id']:06d}_{_name_part(row)}")
        elif faces[0]["source_kind"] == "video_frame":
            base = os.path.join("video", f"{(faces[0]['video_sha256'] or sha)[:12]}_{int(faces[0]['frame_ms'] or 0):08d}ms")
        else:
            base = os.path.join("_", sha[:12])
        # ложные срабатывания (низкая уверенность детектора на технике, узорах) — не лица:
        # ни в faces/, ни рамкой на annotated/; номера — только настоящим лицам
        real = [f for f in faces if f["reject_reason"] not in FALSE_FACES]
        # прозрачный снимок: заливка — в подписи (сменилась — файлы пересоберутся)
        fill = f":{ALPHA_FILL_TAG}" if faces[0]["alpha_fill"] else ""
        sig_ann = json.dumps([(f["face_id"], round(f["x"]), round(f["y"]), round(f["w"]), round(f["h"]),
                               f["reject_reason"], f["decision"]) for f in real]) + fill
        good = list(enumerate(real, 1))
        ann_rel = f"{base}.jpg"
        if real:
            want_ann[ann_rel] = sig_ann  # без настоящих лиц фото с рамками не нужно (старое уберётся)
        # угол выравнивания — в подписи: сменился (новые ответы оценщиков) — кроп пересоберётся
        face_rels = {os.path.join(f["bucket"], f"{base}_face{n}.jpg"):
                     f"{f['face_id']}:{crop_key}{fill}:L{f['level'].wanted or 0:.1f}" for n, f in good}
        want_faces.update(face_rels)
        need_ann = bool(real) and (redo_ann or ann_man.files.get(ann_rel) != sig_ann
                                   or not os.path.isfile(os.path.join(ann_root, ann_rel)))
        need_faces = [rel for rel, sig in face_rels.items()
                      if redo_faces or face_man.files.get(rel) != sig or not os.path.isfile(os.path.join(face_root, rel))]
        if not need_ann and not need_faces:
            continue
        try:
            bgr = load_bgr(os.path.join(data_dir, faces[0]["path"] or ""))
        except (MissingFileError, DecodeError, OSError) as exc:
            stats["errors"] += 1
            log(f"[!] photos: {faces[0]['path']}: не читается ({type(exc).__name__}: {exc})")
            continue
        if need_ann:
            dst = os.path.join(ann_root, ann_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            _write_jpeg(dst, annotate(bgr, real))
            ann_man.files[ann_rel] = sig_ann
            stats["annotated"] += 1
        by_rel = {os.path.join(f["bucket"], f"{base}_face{n}.jpg"): f for n, f in good}
        for rel in need_faces:
            dst = os.path.join(face_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            face = by_rel[rel]
            image, share = face_crop(bgr, face, crop)
            _write_jpeg(dst, image)
            face_man.files[rel] = face_rels[rel]
            stats["faces"] += 1
            too_big[int(face["face_id"])] = share
            rotated, note = face.get("level_done") or (0.0, "кадр — фото целиком (лицо крупнее порога)")
            leveled.append((int(face["face_id"]), face["level"], rotated, note))
            stats["leveled"] += int(bool(rotated))
    stats["whole_photo"] = _sync_crop_flags(adb, too_big, crop)
    if leveled:
        import time

        with adb.transaction():
            lv.store(adb, leveled, time.time())
    stats["removed"] += _drop_stale(face_root, face_man, want_faces)
    stats["removed"] += _drop_stale(ann_root, ann_man, want_ann)
    face_man.save(crop_key)
    ann_man.save(ANNOTATE_VERSION)
    return stats


def _sync_crop_flags(adb: Database, shares: dict[int, Optional[float]], crop: CropSettings) -> int:
    """Лица, которые не уложить в порог (взято фото целиком), — в «Нужна проверка».

    Пересобранные лица, которые теперь укладываются (другой порог), — флаг закрывается.
    """
    import time

    from .ensemble import FlagSpec
    from .multimodel import sync_flags

    flagged = 0
    now = time.time()
    with adb.transaction():
        for face_id, share in shares.items():
            flags = []
            if share is not None:
                flagged += 1
                flags.append(FlagSpec(
                    "face_fills_frame", 0.5,
                    f"лицо занимает {round(100 * share)} % высоты исходника — больше порога "
                    f"{round(100 * crop.face_height)} %: в папку лиц взято фото целиком; проверьте снимок"))
            sync_flags(adb, face_id=face_id, check=FACE_CROP_CHECK, flags=flags,
                       details={"face_share": share, "limit": crop.face_height}, now=now)
    return flagged


def _drop_stale(root: str, man: _Manifest, wanted: dict[str, Any]) -> int:
    """Свои файлы, которых больше нет в выборке (лицо удалено, переименование)."""
    removed = 0
    for rel in [r for r in man.files if r not in wanted]:
        try:
            os.remove(os.path.join(root, rel))
            removed += 1
        except FileNotFoundError:
            pass
        except OSError:
            continue
        del man.files[rel]
    return removed


def run(cfg: AnalysisConfig, *, rebuild: bool = False, analysis_path: Optional[str] = None,
        collector_path: Optional[str] = None, data_dir: Optional[str] = None,
        out_dir: Optional[str] = None, log: Callable[[str], None] = print) -> dict[str, int]:
    """Точка входа для CLI и конца анализа."""
    from .. import config as base_config
    from ..analysis_db import initialize_analysis_database
    from .config import photos_dir

    adb = initialize_analysis_database(analysis_path or base_config.analysis_db_path())
    try:
        return sync(adb, data_dir=data_dir or base_config.data_dir(),
                    collector_path=collector_path or base_config.db_path(),
                    out_dir=out_dir or photos_dir(), crop=CropSettings.from_config(cfg),
                    rebuild=rebuild, log=log)
    finally:
        adb.close()

