"""Папки для человека: все фото, каждое лицо отдельно, фото с рамками.

``data/photos/`` (``PHOTO_PARSER_PHOTOS_DIR``):

Имена — только номера (D-096): фото — ``image_id`` (как в ``collector/raw_all``), кроп лица —
``face_id`` (как в дашборде и базе анализа). Файлы прежних версий (``номер_подпись_faceN``)
переименовываются на месте по манифесту — кропы, белый фон и маски не пересчитываются.

* ``raw/<домен>/<номер фото>.<ext>`` — все скачанные фото, по одному файлу на
  содержимое. На APFS файл — клон (места не занимает, правка копии оригинал не меняет),
  иначе обычная копия;
* ``faces/<решение>/<домен>/<номер лица>.jpg`` — каждое лицо отдельным снимком
  (на командном фото 10 лиц — 10 файлов), разложено по решению (``layout.py``):
  ``accepted`` — годные, ``uncertain`` — нужен взгляд человека (только при настройке
  ``pose_uncertain = ask``: поза у границы конуса или оценщики спорят; по умолчанию такое
  лицо — отказ «не анфас»), ``rejected/<причина>`` — отбракованные (мелкое, размыто, не анфас…). Кроп «как на документы» (``face_crop_mode = id``,
  ``frame.py``): общая рамка всех детекторов лица, увеличенная на ``face_crop_expand`` (по
  умолчанию 40 %: голова целиком, как на паспорт), дополненная до ``face_crop_aspect`` (3:4);
  свободная высота — больше над лицом (волосы). Наклон головы выпрямляется к 0°
  (``face_crop_level``, ``pose/level.py``): угол — медиана голосов линии глаз и оценщиков позы.
  Кадр никогда не сдвигается: лицо всегда на своём месте, часть кадра за краем фото — чёрная.
  Измеренный наклон и поворот — ``face_level``.
  Запас ограничен: край кадра — не дальше ``face_crop_max_margin`` (30 % размера лица) от самого
  лица, даже если один детектор обвёл его намного шире. Другие лица, попавшие в кадр, не видны
  (``face_crop_others``, D-063: trim — кадр подрезан со стороны соседа, cover — голова соседа
  закрыта серым, blur — сильно размыта): модель, обучаемая на кропах, смотрит только на это лицо.
  ``tight`` — квадрат: голова целиком с полем ``face_crop_tight_margin``;
* ``annotated/<домен>/<номер фото>.jpg`` — фото с лицами: рамка и номер каждого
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
import time
import unicodedata
from typing import Any, Callable, Optional

import cv2
import numpy as np

from ..db.connection import Database
from . import frame as fr
from .config import AnalysisConfig
from .decode import ALPHA_FILL_TAG, DecodeError, MissingFileError, load_bgr
from .quality import NOT_REAL_FACES

FOLDERS = ("raw", "faces", "annotated")
SAVE_EVERY_SECONDS = 60.0  # манифесты папок — по ходу прохода (обрыв не теряет сделанное, ревью 4.12)
FALSE_FACES = NOT_REAL_FACES
CROP_CODE_VERSION = 10  # 10: соседи по умолчанию размыты по Гауссу до «детектор не видит лица» (D-070); 9: соседние лица закрыты целиком (голова с волосами, cover/trim/blur, D-063); 8: запас не дальше max_margin лица, соседние лица размыты; 7: общая рамка моделей +expand, 3:4, без сдвига, за краем — чёрное; 6: выпрямление голосованием (глаза + оценщики позы), кадр сдвигается/сужается у края; 5: выпрямление по линии глаз; 4: голова +50 % со всех сторон; 2: tight — голова целиком (head_box); 3: tight без дорисовки краёв
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_SPACES = re.compile(r"\s+")


@dataclasses.dataclass(frozen=True)
class CropSettings:
    mode: str = "id"  # id | tight
    expand: float = 0.4  # id: на сколько увеличить общую рамку моделей (доля её размера)
    max_margin: float = 0.3  # id: край кадра до 3:4 — не дальше этой доли размера лица от него (0 — без предела)
    aspect: float = 0.75  # ширина / высота кадра (id): 3:4, как фото на документы
    top_share: float = 0.7  # доля свободной высоты над лицом (волосы выше рамки детектора)
    margin: float = 0.15  # tight: поле вокруг головы (доля её размера) — немного окружения
    padding: str = "replicate"  # не используется: за краем фото — всегда чёрное
    level: bool = True  # выпрямить к 0° (pose/level.py)
    others: str = "blur"  # соседние лица в кадре: blur — размыть по Гауссу (по умолчанию), trim — подрезать и закрыть, cover — закрыть, off

    @property
    def blur_others(self) -> bool:
        """Соседние лица в кадре как-то прячутся (любой режим, кроме off)."""
        return self.others != "off"

    @classmethod
    def from_config(cls, cfg: AnalysisConfig) -> "CropSettings":
        return cls(mode=cfg.face_crop_mode, expand=cfg.face_crop_expand,
                   max_margin=getattr(cfg, "face_crop_max_margin", 0.3),
                   aspect=cfg.face_crop_aspect, margin=cfg.face_crop_tight_margin,
                   padding=cfg.face_crop_padding, level=getattr(cfg, "face_crop_level", True),
                   others=crop_others(cfg))

    def key(self) -> str:
        # версия кода кропа в ключе: поменялась геометрия — лица пересобираются сами
        data = {**dataclasses.asdict(self), "code": CROP_CODE_VERSION}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def crop_others(cfg: AnalysisConfig) -> str:
    """Режим соседних лиц в кропе: ``face_crop_others``.

    Прежнее ``face_crop_blur_others = false`` (D-055) — off, пока режим не выбран явно (не blur).
    """
    mode = str(getattr(cfg, "face_crop_others", "blur"))
    if mode not in ("trim", "cover", "blur", "off"):
        mode = "blur"
    if mode == "blur" and not getattr(cfg, "face_crop_blur_others", True):
        return "off"
    return mode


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


ANNOTATE_VERSION = "annotated-v8-frames"
FACE_CROP_CHECK = "face_crop"  # проверка в review_flags прежних версий: «лицо крупнее кадра — фото целиком»


def _frame_for(face: dict[str, Any], s: CropSettings, angle: float) -> fr.Frame:
    if s.mode == "tight":
        head = head_box(float(face["x"]), float(face["y"]), float(face["w"]), float(face["h"]))
        return fr.square_frame(head, face, margin=s.margin, angle=angle)
    return fr.id_frame(face, angle=angle, expand=s.expand, aspect=s.aspect, top_share=s.top_share,
                       max_margin=s.max_margin)


def frame_height(face: dict[str, Any], cfg: AnalysisConfig) -> float:
    """Высота кадра кропа лица на исходном фото, px (D-084): тот же кадр, что в папке лиц и рамкой на фото.

    ``face`` — x, y, w, h и (по возможности) ``boxes`` — рамки детекторов (``frame.attach_boxes``).
    Наклон головы размер кадра не меняет (кадр только поворачивается) — считается без него.
    """
    return float(_frame_for(face, CropSettings.from_config(cfg), 0.0).size[1])


def crop_box(x: float, y: float, w: float, h: float, s: CropSettings) -> tuple[int, int, int, int]:
    """Рамка кропа без поворота по одной рамке лица (может выходить за кадр): (x0, y0, x1, y1)."""
    frame = _frame_for({"x": x, "y": y, "w": w, "h": h}, s, 0.0)
    return frame.x0, frame.y0, frame.x1, frame.y1


def crop_frame(face: dict[str, Any], s: CropSettings) -> tuple[fr.Frame, str]:
    """Кадр кропа лица (с выравниванием к 0°) и пояснение про поворот — для ``face_level``.

    Рамки детекторов — ``face["boxes"]`` (``frame.attach_boxes``), наклон — ``face["level"]``
    (``pose.level.attach``); нет наклона — по линии глаз.
    """
    from .pose import level as lv

    if not s.level:
        return _frame_for(face, s, 0.0), "выравнивание выключено (face_crop_level)"
    lvl = face.get("level") or lv.measure(face.get("landmarks") if face.get("landmarks") is not None
                                          else face.get("landmarks_json"), {})
    angle, note = lv.decide(lvl)
    return _frame_for(face, s, angle), note


def face_crop(bgr: np.ndarray, face: dict[str, Any], s: CropSettings,
              others: Optional[list[dict[str, Any]]] = None) -> tuple[np.ndarray, Optional[float]]:
    """Кроп лица по кадру ``crop_frame``: лицо на своём месте, часть кадра за краем фото — чёрная.

    ``others`` — остальные лица снимка (по умолчанию ``face["others"]``, ``frame.attach_others``):
    попавшие в кадр, закрываются (``s.others``), сколько — ``face["blurred_others"]``.
    Второе значение — всегда None (раньше — доля лица, когда бралось фото целиком). Итог
    выравнивания (на сколько повёрнут, пояснение) — в ``face["level_done"]`` для ``face_level``.
    """
    frame, note = crop_frame(face, s)
    img_h, img_w = bgr.shape[:2]
    face["black_fill"] = not frame.inside(img_w, img_h)
    if face["black_fill"]:
        note += "; часть кадра за краем фото — чёрная"
    face["level_done"] = (frame.angle, note)
    others = face.get("others") if others is None else others
    src, cut, face["blurred_others"] = (fr.hide_others(bgr, frame, face, others, s.others)
                                        if s.blur_others and others else (bgr, frame, 0))
    return cut.cut(src), None


def eye_angle(face: dict[str, Any]) -> Optional[float]:
    """Наклон линии глаз (градусы; > 0 — по часовой) по 5 точкам детектора; точек нет — None."""
    from .pose.level import eye_line

    return eye_line(face.get("landmarks") if face.get("landmarks") is not None else face.get("landmarks_json"))


# короткие подписи причин отказа (полные — в базе и в разделе «Разметка»)
_SHORT_REASON = {"blurry": "blur", "extreme_pose": "pose", "low_confidence": "low", "not_face": "not face", "too_small": "small",
                 "not_photo": "not photo", "duplicate": "dup", "low_quality": "quality",
                 "pose_not_frontal": "not frontal", "pose_tilted": "tilted", "pose_uncertain": "pose?",
                 "not_live": "not live", "passport": "passport", "manual_rejected": "you: no"}
_GREEN, _YELLOW, _ORANGE = (60, 200, 60), (0, 210, 255), (0, 150, 255)


def _face_color(f: dict[str, Any]) -> tuple[int, int, int]:
    if f["reject_reason"] is not None:
        return _ORANGE
    return _YELLOW if f.get("decision") == "uncertain" else _GREEN


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def annotate(bgr: np.ndarray, faces: list[dict[str, Any]], crop: Optional[CropSettings] = None) -> np.ndarray:
    """Тонкие рамки лиц и короткие подписи «#номер уверенность%» на полупрозрачной подложке.

    Рамка — кадр кропа этого лица (``crop_frame``: как в папке лиц, с наклоном).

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
    polys = [np.round(np.array(crop_frame(f, crop or CropSettings())[0].corners())).astype(np.int32) for f in faces]
    boxes = [(max(0, int(p[:, 0].min())), max(0, int(p[:, 1].min())), min(w, int(p[:, 0].max())), min(h, int(p[:, 1].max())))
             for p in polys]
    for f, poly in zip(faces, polys, strict=True):
        cv2.polylines(out, [poly], True, _face_color(f), thick, cv2.LINE_AA)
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


FICLONE = 0x40049409  # ioctl Linux: общий блок данных (btrfs, XFS с reflink); ext4 — не умеет


def clone_or_copy(src: str, dst: str) -> None:
    """Копия файла без занятого места, где ФС умеет клоны: APFS (macOS), btrfs / XFS (Linux, FICLONE);
    иначе обычная копия. Правка копии оригинал не меняет (не жёсткая ссылка)."""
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
    elif sys.platform.startswith("linux") and _linux_clone(src, tmp):
        os.replace(tmp, dst)
        return
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


_CLONE_UNSUPPORTED: set[int] = set()  # устройства, где FICLONE не прошёл: дальше сразу копия


def _linux_clone(src: str, tmp: str) -> bool:
    import fcntl

    try:
        dev = os.stat(src).st_dev
    except OSError:
        return False
    if dev in _CLONE_UNSUPPORTED:
        return False
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            fcntl.ioctl(fout.fileno(), FICLONE, fin.fileno())
        shutil.copystat(src, tmp)
        return True
    except OSError:
        _CLONE_UNSUPPORTED.add(dev)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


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
    """sha256 → первая строка коллектора с этим содержимым (номер, путь, домен)."""
    from .source import CollectorUnavailableError, open_collector_readonly

    try:
        conn = open_collector_readonly(collector_path)
    except CollectorUnavailableError:
        return {}
    try:
        rows = conn.execute(
            "SELECT image_id, sha256, path, domain FROM images "
            "WHERE sha256 IS NOT NULL AND path IS NOT NULL AND download_status = 'downloaded' "
            "ORDER BY image_id").fetchall()
    finally:
        conn.close()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out.setdefault(r["sha256"], dict(r))
    return out


def sync(adb: Database, *, data_dir: str, collector_path: str, out_dir: str, crop: CropSettings,
         rebuild: bool = False, log: Callable[[str], None] = print, bg: Any = None,
         bg_seconds: Optional[float] = None) -> dict[str, int]:
    """Досчитать папки; ``rebuild`` — переписать всё своё заново.

    ``bg`` (``background.BgSettings``, включено) — ещё ``faces_bg/``: те же кропы на белом фоне (D-091, D-093;
    PNG без потерь — пиксели человека как на кропе) и ``faces_mask/`` — маски выреза (чёрно-белый PNG: белое —
    человек); выключено — эти папки не трогаются (что было — остаётся). Белый фон (BiRefNet, секунды на лицо)
    — только годным лицам (папка ``accepted``: «Критерии годных» владельца, ревью 4.12); у остальных уже
    сделанное остаётся, новое не считается. Критерии сменились или лицо новое — недостающее досчитает проход.
    ``bg_seconds`` — сколько секунд на белый фон за этот вызов (остаток — следующим проходом, чтобы фон не
    задерживал разбор новых фото). Манифесты пишутся по ходу (``SAVE_EVERY_SECONDS``): обрыв не теряет работу."""
    collector = _collector_rows(collector_path)
    stats = {"raw": 0, "faces": 0, "annotated": 0, "removed": 0, "errors": 0, "leveled": 0}
    bg_tools = None
    if bg is not None and bg.enabled:
        from .background import Tools

        bg_tools = Tools.get(log=log, service=bool(bg.service))
        stats["faces_bg"] = 0
        stats["faces_mask"] = 0
    os.makedirs(out_dir, exist_ok=True)

    # --- raw: все скачанные фото, по одному файлу на содержимое ---------------------
    raw_root = os.path.join(out_dir, "raw")
    man = _Manifest(raw_root)
    _rename_legacy(raw_root, man, _legacy_photo_name)
    wanted: dict[str, str] = {}
    for sha, row in collector.items():
        ext = os.path.splitext(row["path"])[1].lower() or ".jpg"
        rel = os.path.join(slug(row["domain"]) or "_", f"{row['image_id']}{ext}")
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
    from .criteria import CRITERIA_REASON, RELAXED, custom_good
    from .layout import ACCEPTED, bucket_for_reason, face_bucket
    from .pose import store as pose_store

    verdicts = ({int(r["face_id"]): bool(r["good"]) for r in adb.query_all("SELECT face_id, good FROM face_verdicts")}
                if custom_good() else None)

    # прозрачность у картинок, разобранных до её замера: их кропы были на чёрном — пересобрать
    alpha.backfill(adb, data_dir, log=log)
    for r in adb.query_all(
            "SELECT f.face_id, f.sha256, f.x, f.y, f.w, f.h, f.det_score, f.reject_reason, f.landmarks_json, a.path, "
            "a.source_kind, a.video_sha256, a.frame_ms, a.alpha_fill FROM faces f "
            "JOIN analysis_images a ON a.sha256 = f.sha256 "
            # склеенная худшая копия снимка (D-076): файла нет (карантин), её лица есть у лучшей копии;
            # удалённый снимок (кнопка, автоудаление фото без лиц): файл в карантине collector/deleted/ —
            # не читать его на каждом проходе («не читается: MissingFileError»), его кропы — убрать из папки
            # файла нет / не читается — не пытаться каждый проход (в журнале повторялось «не читается»)
            "WHERE COALESCE(a.reject_reason, '') NOT IN ('merged', 'source_deleted', 'missing_file', 'decode_error') "
            "AND COALESCE(f.reject_reason, '') != 'source_deleted' ORDER BY f.sha256, f.x, f.face_id"):
        face = dict(r)
        # «под вопросом» — итог фильтра позы (ручная метка «поворот головы» сильнее)
        face["decision"] = pose_store.effective(adb, int(face["face_id"]))[0] if face["reject_reason"] is None else "reject"
        face["bucket"] = bucket_for_reason(face["reject_reason"], face["decision"])
        if verdicts is not None and int(face["face_id"]) in verdicts and (
                face["reject_reason"] is None or face["reject_reason"] in RELAXED):
            # «Критерии годных» владельца (D-088): годное — в accepted, не прошедшее — rejected/criteria
            face["bucket"] = ACCEPTED if verdicts[int(face["face_id"])] else face_bucket("reject", CRITERIA_REASON)
        faces_by_sha.setdefault(r["sha256"], []).append(face)
    from .pose import level as lv

    # наклон для выравнивания: линия глаз + наклон по каждому оценщику позы (медиана)
    lv.attach(adb.query_all, [f for faces in faces_by_sha.values() for f in faces])
    # общая рамка лица — по всем детекторам (кадр кропа и рамки на annotated)
    fr.attach_boxes(adb.query_all, [f for faces in faces_by_sha.values() for f in faces])
    leveled: list[tuple[int, Any, float, str]] = []
    face_root, ann_root = os.path.join(out_dir, "faces"), os.path.join(out_dir, "annotated")
    face_man, ann_man = _Manifest(face_root), _Manifest(ann_root)
    bg_root, mask_root = os.path.join(out_dir, "faces_bg"), os.path.join(out_dir, "faces_mask")
    bg_man = _Manifest(bg_root) if bg_tools is not None else None
    mask_man = _Manifest(mask_root) if bg_tools is not None and bg.mask else None
    # имена прежних версий (номер_подпись_faceN) → номера (D-096): переименовать, а не пересчитывать
    _rename_legacy(ann_root, ann_man, _legacy_photo_name)
    for root, legacy_man in ((face_root, face_man), (bg_root, bg_man), (mask_root, mask_man)):
        if legacy_man is not None:
            _rename_legacy(root, legacy_man, _legacy_face_name)
    video_ids = _video_ids(adb)
    bg_key = bg_settings_key(bg) if bg_tools is not None else ""
    want_bg: dict[str, str] = {}
    want_mask: dict[str, str] = {}
    crop_key = crop.key()
    redo_faces = rebuild or face_man.params != crop_key
    redo_ann = rebuild or ann_man.params != ANNOTATE_VERSION  # сменился вид рамок — перерисовать
    want_faces: dict[str, str] = {}
    want_ann: dict[str, str] = {}
    cropped: list[int] = []
    # белый фон по подписи: лицо перешло в другую папку (сменились критерии) — файл переносится, а не считается
    bg_by_sig = {sig: rel for rel, sig in bg_man.files.items()} if bg_man is not None else {}
    bg_started = time.monotonic()
    bg_paused = ""  # почему белый фон в этом вызове больше не считается (сервис недоступен, кончилось время)
    last_save = time.monotonic()

    def save_progress(force: bool = False) -> None:
        """Манифесты — по ходу (атомарно): SIGTERM посреди прохода не теряет сделанное и не оставляет сирот.
        Фото с рамками — с прежней версией вида: их подпись версии не содержит."""
        nonlocal last_save
        if not force and time.monotonic() - last_save < SAVE_EVERY_SECONDS:
            return
        for man_, params in ((face_man, crop_key), (ann_man, ann_man.params), (bg_man, f"{crop_key}:bg={bg_key}"),
                             (mask_man, f"{crop_key}:bg={bg_key}")):
            if man_ is not None:
                man_.save(params)
        last_save = time.monotonic()

    for sha, faces in faces_by_sha.items():
        save_progress()
        row = collector.get(sha)
        # имена — только номера (D-096): фото с рамками — номер фото, кроп — номер лица (face_id)
        if row is not None:
            base = os.path.join(slug(row["domain"]) or "_", str(row["image_id"]))
        elif faces[0]["source_kind"] == "video_frame":
            video = video_ids.get(faces[0]["video_sha256"] or "") or (faces[0]["video_sha256"] or sha)[:12]
            base = os.path.join("video", f"{video}_{int(faces[0]['frame_ms'] or 0)}")
        else:
            base = os.path.join("_", sha[:12])
        # ложные срабатывания (низкая уверенность детектора на технике, узорах) — не лица:
        # ни в faces/, ни рамкой на annotated/; номера — только настоящим лицам
        real = [f for f in faces if f["reject_reason"] not in FALSE_FACES]
        # прозрачный снимок: заливка — в подписи (сменилась — файлы пересоберутся)
        fill = f":{ALPHA_FILL_TAG}" if faces[0]["alpha_fill"] else ""
        frames = {f["face_id"]: crop_frame(f, crop)[0] for f in real}
        for f in real:  # соседние лица в кадре размываются
            f["others"] = [o for o in real if o is not f]
        # кадр (рамки детекторов, наклон, параметры) — в подписи: сменился — файл пересоберётся
        sigs = {i: f"{fm.x0},{fm.y0},{fm.x1},{fm.y1},{fm.angle:.1f}" for i, fm in frames.items()}
        if crop.blur_others:  # и кого размыли: сосед появился или ушёл — кроп пересоберётся
            for f in real:
                hidden = fr.others_key(frames[f["face_id"]], f["others"], f)
                sigs[f["face_id"]] += f";hide={hidden}" if hidden else ""
        sig_ann = json.dumps([(f["face_id"], sigs[f["face_id"]], f["reject_reason"], f["decision"]) for f in real]) + fill
        good = list(enumerate(real, 1))
        ann_rel = f"{base}.jpg"
        if real:
            want_ann[ann_rel] = sig_ann  # без настоящих лиц фото с рамками не нужно (старое уберётся)
        folder = os.path.dirname(base)
        face_rels = {os.path.join(f["bucket"], folder, f"{f['face_id']}.jpg"):
                     f"{f['face_id']}:{crop_key}{fill}:{sigs[f['face_id']]}" for _n, f in good}
        want_faces.update(face_rels)
        need_ann = bool(real) and (redo_ann or ann_man.files.get(ann_rel) != sig_ann
                                   or not os.path.isfile(os.path.join(ann_root, ann_rel)))
        need_faces = [rel for rel, sig in face_rels.items()
                      if redo_faces or face_man.files.get(rel) != sig or not os.path.isfile(os.path.join(face_root, rel))]
        need_bg: list[str] = []  # имена кропов (faces/…jpg), для которых пересчитать белый фон / маску
        if bg_man is not None:
            bucket_of = {os.path.join(f["bucket"], folder, f"{f['face_id']}.jpg"): f["bucket"] for _n, f in good}
            bg_rels = {png_name(rel): f"{sig}:bg={bg_key}" for rel, sig in face_rels.items()}
            for rel in face_rels:
                name = png_name(rel)
                if _move_bg(bg_root, mask_root, bg_man, mask_man, bg_by_sig, name, bg_rels[name]):
                    stats["bg_moved"] = stats.get("bg_moved", 0) + 1
                if bucket_of[rel] != ACCEPTED and bg_man.files.get(name) != bg_rels[name]:
                    del bg_rels[name]  # не годное и версии с фоном нет — не считаем (сделанное раньше — остаётся)
            want_bg.update(bg_rels)
            if mask_man is not None:
                want_mask.update(bg_rels)
            need_bg = [rel for rel in face_rels if png_name(rel) in bg_rels and (
                       rebuild or bg_man.files.get(png_name(rel)) != bg_rels[png_name(rel)]
                       or not os.path.isfile(os.path.join(bg_root, png_name(rel)))
                       or (mask_man is not None and (mask_man.files.get(png_name(rel)) != bg_rels[png_name(rel)]
                                                     or not os.path.isfile(os.path.join(mask_root, png_name(rel))))))]
            if bg_paused:
                need_bg = []
            elif need_bg and bg_seconds is not None and time.monotonic() - bg_started > bg_seconds:
                bg_paused = f"на белый фон в этом проходе ушло больше {bg_seconds:g} с — остальное следующим проходом"
                log(f"[*] photos/faces_bg: {bg_paused}")
                need_bg = []
        if not need_ann and not need_faces and not need_bg:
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
            _write_jpeg(dst, annotate(bgr, real, crop))
            ann_man.files[ann_rel] = sig_ann
            stats["annotated"] += 1
        by_rel = {os.path.join(f["bucket"], folder, f"{f['face_id']}.jpg"): f for _n, f in good}
        for rel in need_faces:
            dst = os.path.join(face_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            face = by_rel[rel]
            image, _ = face_crop(bgr, face, crop)
            _write_jpeg(dst, image)
            face_man.files[rel] = face_rels[rel]
            stats["faces"] += 1
            if rel in need_bg:
                need_bg.remove(rel)
                if not bg_paused:
                    bg_paused = _write_bg(bg_root, mask_root, rel, image, face, crop, bg, bg_tools, bg_man, mask_man,
                                          want_bg, stats, log, bgr.shape)
            cropped.append(int(face["face_id"]))
            rotated, note = face["level_done"]
            leveled.append((int(face["face_id"]), face["level"], rotated, note))
            stats["leveled"] += int(bool(rotated))
            save_progress()
        for rel in need_bg:  # кроп не менялся, а версии с фоном нет (включили / сменили параметры фона)
            if bg_paused:
                break
            face = by_rel[rel]
            image, _ = face_crop(bgr, face, crop)
            bg_paused = _write_bg(bg_root, mask_root, rel, image, face, crop, bg, bg_tools, bg_man, mask_man,
                                  want_bg, stats, log, bgr.shape)
    if bg_paused:
        stats["bg_paused"] = bg_paused  # type: ignore[assignment]
    save_progress(force=True)
    if bg_man is not None:
        stats["removed"] += _drop_stale(bg_root, bg_man, want_bg)
        bg_man.save(f"{crop_key}:bg={bg_key}")
    if mask_man is not None:
        stats["removed"] += _drop_stale(mask_root, mask_man, want_mask)
        mask_man.save(f"{crop_key}:bg={bg_key}")
    _close_crop_flags(adb, cropped)
    if leveled:
        with adb.transaction():
            lv.store(adb, leveled, time.time())
    stats["removed"] += _drop_stale(face_root, face_man, want_faces)
    stats["removed"] += _drop_stale(ann_root, ann_man, want_ann)
    face_man.save(crop_key)
    ann_man.save(ANNOTATE_VERSION)
    return stats


_LEGACY_PHOTO = re.compile(r"^0*(\d+)_.+$")
_LEGACY_FACE = re.compile(r"^.+_face\d+$")


def _legacy_photo_name(rel: str, _sig: str) -> Optional[str]:
    """``домен/003679_подпись.jpg`` → ``домен/3679.jpg``."""
    stem, ext = os.path.splitext(os.path.basename(rel))
    m = _LEGACY_PHOTO.match(stem)
    return os.path.join(os.path.dirname(rel), f"{int(m.group(1))}{ext}") if m else None


def _legacy_face_name(rel: str, sig: str) -> Optional[str]:
    """``решение/домен/003679_подпись_face2.jpg`` → ``решение/домен/<face_id>.jpg`` (face_id — начало подписи)."""
    stem, ext = os.path.splitext(os.path.basename(rel))
    face_id = sig.split(":", 1)[0]
    if not _LEGACY_FACE.match(stem) or not face_id.isdigit():
        return None
    return os.path.join(os.path.dirname(rel), f"{int(face_id)}{ext}")


def _rename_legacy(root: str, man: "_Manifest", new_name: Callable[[str, str], Optional[str]]) -> int:
    """Свои файлы со старыми именами — переименовать на месте (манифест — сразу): кроп, белый фон
    и маска не пересчитываются. Чужие файлы (не из манифеста) не трогаются."""
    moved = 0
    for rel in list(man.files):
        new = new_name(rel, man.files[rel])
        if not new or new == rel or new in man.files or os.path.lexists(os.path.join(root, new)):
            continue
        src = os.path.join(root, rel)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(root, new)), exist_ok=True)
            os.replace(src, os.path.join(root, new))
        man.files[new] = man.files.pop(rel)
        moved += 1
    if moved:
        man.save(man.params)
    return moved


def _video_ids(adb: Database) -> dict[str, int]:
    try:
        return {r["sha256"]: int(r["video_id"]) for r in adb.query_all(
            "SELECT sha256, video_id FROM analysis_videos WHERE video_id IS NOT NULL")}
    except Exception:  # noqa: BLE001 — старая схема
        return {}


def png_name(rel: str) -> str:
    """faces/…/имя.jpg → то же имя .png (белый фон и маска — без потерь)."""
    return os.path.splitext(rel)[0] + ".png"


def bg_settings_key(bg: Any) -> str:
    """Отпечаток белого фона с движком, которым он считается сейчас (сменили движок — пересчитать)."""
    from .background import cutter_for

    cut = cutter_for(bg) if bg.enabled else None
    return bg.key(cut.name if cut is not None else "mediapipe")


def _write_bg(bg_root: str, mask_root: str, rel: str, image: Any, face: dict[str, Any], crop: CropSettings, bg: Any,
              tools: Any, man: "_Manifest", mask_man: Optional["_Manifest"], wanted: dict[str, str],
              stats: dict[str, int], log: Callable[[str], None], photo_shape: Optional[tuple[int, ...]] = None) -> str:
    """Кроп на белом фоне (D-091, D-093): ``faces_bg/<то же имя>.png`` и маска ``faces_mask/<то же имя>.png``.

    Вернуть причину остановки белого фона в этом проходе (сервис недоступен — предохранитель) или «»."""
    from .background import ServiceDown, acceptable, frame_outside, neighbour_boxes, passport_version

    name = png_name(rel)
    try:
        frame = crop_frame(face, crop)[0]
        outside = frame_outside(frame, photo_shape) if photo_shape is not None else None
        cut = passport_version(image, bg, tools, neighbour_boxes(frame, face, face.get("others") or []),
                               outside=outside)
    except ServiceDown as exc:
        # сервис фона лёг: не ждать его на каждом лице — одна строка в журнал, остальное следующим проходом
        log(f"[!] photos/faces_bg: {exc} — белый фон отложен до следующего прохода")
        return str(exc)
    except Exception as exc:  # noqa: BLE001 — одно лицо не роняет папки
        stats["errors"] += 1
        log(f"[!] photos/faces_bg: {rel}: {type(exc).__name__}: {exc}")
        return ""
    if not (cut.info.get("check") or {}).get("ok", True):
        stats["bg_suspicious"] = stats.get("bg_suspicious", 0) + 1
    if mask_man is not None:  # маска — всегда (и у сомнительного выреза: по ней видно, что не так)
        _write_png(os.path.join(mask_root, name), cut.mask_image())
        mask_man.files[name] = wanted[name]
        stats["faces_mask"] += 1
    if not acceptable(cut.info, bg):  # сомнительный вырез при «не делать»: версии с фоном нет
        man.files[name] = wanted[name]  # решение принято — не пересчитывать каждый проход
        dst = os.path.join(bg_root, name)
        if os.path.isfile(dst):
            os.remove(dst)  # своя прежняя версия (манифест)
        return ""
    _write_png(os.path.join(bg_root, name), cut.image)
    man.files[name] = wanted[name]
    stats["faces_bg"] += 1
    return ""


def _move_bg(bg_root: str, mask_root: str, man: "_Manifest", mask_man: Optional["_Manifest"],
             by_sig: dict[str, str], name: str, sig: str) -> bool:
    """Тот же кроп (та же подпись) уже посчитан под другим именем (лицо перешло в другую папку) — перенести
    файлы белого фона и маски, а не считать BiRefNet заново. Вернуть, перенесено ли."""
    old = by_sig.get(sig)
    if not old or old == name or man.files.get(name) == sig or not os.path.isfile(os.path.join(bg_root, old)):
        return False
    pairs = [(bg_root, man)] + ([(mask_root, mask_man)] if mask_man is not None else [])
    for root, m in pairs:
        src, dst = os.path.join(root, old), os.path.join(root, name)
        if m.files.get(old) == sig and os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(src, dst)
            m.files[name] = m.files.pop(old)
    by_sig[sig] = name
    return True


def _write_png(path: str, image: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = png_bytes(image)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _close_crop_flags(adb: Database, face_ids: list[int]) -> None:
    """Флаги прежних версий «лицо крупнее кадра — взято фото целиком» — закрыть: кадр теперь строится всегда."""
    if not face_ids:
        return
    import time

    from .multimodel import sync_flags

    open_ids = {int(r["face_id"]) for r in adb.query_all(
        "SELECT DISTINCT face_id FROM review_flags WHERE attribute_or_check = ? AND status = 'open' "
        "AND face_id IS NOT NULL", (FACE_CROP_CHECK,))}
    ids = [i for i in face_ids if i in open_ids]
    if not ids:
        return
    now = time.time()
    with adb.transaction():
        for face_id in ids:
            sync_flags(adb, face_id=face_id, check=FACE_CROP_CHECK, flags=[], details={}, now=now)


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
    from .background import BgSettings
    from .config import photos_dir

    adb = initialize_analysis_database(analysis_path or base_config.analysis_db_path())
    try:
        return sync(adb, data_dir=data_dir or base_config.data_dir(),
                    collector_path=collector_path or base_config.db_path(),
                    out_dir=out_dir or photos_dir(), crop=CropSettings.from_config(cfg),
                    rebuild=rebuild, log=log, bg=BgSettings.from_config(cfg))
    finally:
        adb.close()

