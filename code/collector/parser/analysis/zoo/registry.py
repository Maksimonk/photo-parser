"""Реестр зоопарка: какие модели есть, в каких профилях, как их создать.

Профили скорости (``analysis_settings.json``: ``profile``):

* ``fast`` — по одной лёгкой модели на задачу;
* ``balanced`` — по две-три на ключевые задачи;
* ``max`` (по умолчанию) — все доступные.

``enable`` / ``disable`` в настройках добавляют/убирают модели поверх профиля.
Модель, у которой нет весов или библиотеки, пропускается с сообщением —
ансамбль работает с тем, что есть.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from .. import models

PROFILES = ("fast", "balanced", "max")


@dataclass(frozen=True)
class ZooEntry:
    name: str
    task: str  # detect | embed | attributes
    profiles: tuple[str, ...]
    weights: tuple[str, ...]  # имена из models.REGISTRY
    factory: Callable[[], Any]
    note: str = ""
    # модели, на ответах которых держится эта (face_zones — на точках MediaPipe и разборе): выключили
    # одну из них (disable_models, профиль) — выключается и эта, её веса не скачиваются
    requires: tuple[str, ...] = ()


def _path(name: str) -> str:
    return models.model_path(name)


def _yunet():
    from ..detectors import YuNetDetector

    return YuNetDetector(_path("yunet"))


def _scrfd():
    from .faces import ScrfdDetector

    return ScrfdDetector(_path("scrfd"))


def _mp_detector():
    from .faces import MediaPipeDetector

    return MediaPipeDetector(_path("mp_detector"))


def _mp_detector_full():
    from .faces import MediaPipeDetector

    return MediaPipeDetector(_path("mp_detector_full"), name="mp_detector_full",
                             version="blaze_face_full_range/float16/1")


def _mivolo():
    from .. import agegender
    from .mivolo import MiVolo

    # поле вокруг рамки лица — как выбрано на открытых наборах (agegender select)
    return MiVolo(_path("mivolo"), margin=agegender.mivolo_margin(MiVolo.MARGIN))


def _eth_arcface():
    from .ethnicity import EthnicityArcFace

    return EthnicityArcFace(_path("arcface"))


def _ofiq(cls_name: str, *weights: str):
    def build():
        from . import ofiq

        return getattr(ofiq, cls_name)(*(_path(w) for w in weights))

    return build


def _icao():
    from .icao import IcaoMeasures

    return IcaoMeasures()


def _zones():
    from .zones import FaceZones

    # перекрытия OFIQ — по желанию: весов нет — зоны по одному разбору (версия ответа другая)
    occlusion = _path("ofiq_occlusion") if models.is_available("ofiq_occlusion") else None
    return FaceZones(_path("mp_landmarker"), _path("parsing_r18"), occlusion)


def _sface():
    from ..embedders import SFaceEmbedder

    return SFaceEmbedder(_path("sface"))


def _arcface():
    from .faces import ArcFaceEmbedder

    return ArcFaceEmbedder(_path("arcface"))


def _facenet():
    from .faces import FaceNetEmbedder

    return FaceNetEmbedder()


def _attr(cls_name: str, *args: str):
    def build():
        from . import attributes

        return getattr(attributes, cls_name)(*args)

    return build


def _attr_path(cls_name: str, weight: str, *, named: bool = False):
    def build():
        from . import attributes, fiqa

        cls = getattr(attributes, cls_name, None) or getattr(fiqa, cls_name)
        return cls(weight, _path(weight)) if named else cls(_path(weight))

    return build


def _fiqa(name: str):
    def build():
        from .fiqa import CrFiqa

        return CrFiqa(name, _path(name))

    return build


ALL = ("fast", "balanced", "max")
BAL = ("balanced", "max")
MAX = ("max",)

ZOO: dict[str, ZooEntry] = {e.name: e for e in (
    ZooEntry("yunet", "detect", ALL, ("yunet",), _yunet),
    ZooEntry("scrfd", "detect", BAL, ("scrfd",), _scrfd, "веса InsightFace — некоммерческие"),
    # BlazeFace ближнего плана не видит лица мельче ~20 % кадра (173 из 184 «детекторы
    # расходятся» в живой базе) — в max теперь полный диапазон; ближний — через enable_models
    ZooEntry("mp_detector", "detect", (), ("mp_detector",), _mp_detector),
    ZooEntry("mp_detector_full", "detect", MAX, ("mp_detector_full",), _mp_detector_full),
    ZooEntry("arcface", "embed", ALL, ("arcface",), _arcface, "веса InsightFace — некоммерческие"),
    ZooEntry("sface", "embed", BAL, ("sface",), _sface),
    ZooEntry("facenet", "embed", MAX, ("facenet",), _facenet, "нужен requirements-analysis-full"),
    ZooEntry("geometric5", "attributes", ALL, (), _attr("GeometricPose")),
    ZooEntry("cv", "attributes", ALL, (), _attr("CvHeuristics")),
    ZooEntry("genderage", "attributes", ALL, ("genderage",), _attr_path("InsightGenderAge", "genderage")),
    ZooEntry("mp_landmarker", "attributes", ALL, ("mp_landmarker",),
             _attr_path("MediaPipeLandmarker", "mp_landmarker")),
    ZooEntry("landmark2d106", "attributes", BAL, ("landmark2d106",),
             _attr_path("InsightLandmark2D", "landmark2d106")),
    ZooEntry("landmark3d68", "attributes", BAL, ("landmark3d68",),
             _attr_path("InsightLandmark3D", "landmark3d68")),
    ZooEntry("parsing_r18", "attributes", ALL, ("parsing_r18",),
             _attr_path("FaceParsing", "parsing_r18", named=True)),
    ZooEntry("parsing_r34", "attributes", MAX, ("parsing_r34",),
             _attr_path("FaceParsing", "parsing_r34", named=True)),
    # видимость по зонам (D-075): те же веса MediaPipe и BiSeNet, точки и маска — из кэша лица
    ZooEntry("face_zones", "attributes", ALL, ("mp_landmarker", "parsing_r18"), _zones,
             "видимость овала, глаз, рта, ноздрей и ушей: точки MediaPipe + разбор BiSeNet",
             requires=("mp_landmarker", "parsing_r18")),
    ZooEntry("fairface", "attributes", BAL, ("fairface",), _attr_path("FairFace", "fairface"),
             "нужен requirements-analysis-full; веса исследовательские"),
    # этническая группа по внешности: голова по ArcFace (D-058) — только если её выбрал замер
    ZooEntry("eth_arcface", "attributes", BAL, ("arcface",), _eth_arcface,
             "голова по ArcFace (обучена на FairFace): этническая группа по внешности, demographics select"),
    ZooEntry("mivolo", "attributes", ALL, ("mivolo",), _mivolo,
             "нужен requirements-analysis-full; MiVOLO v2: возраст и пол (выбор — agegender select)"),
    ZooEntry("magface", "attributes", BAL, ("magface",), _attr_path("MagFaceQuality", "magface"),
             "оценка качества OFIQ (ISO/IEC 29794-5)"),
    ZooEntry("crfiqa_s", "attributes", MAX, ("crfiqa_s",), _fiqa("crfiqa_s"),
             "нужен requirements-analysis-full; веса CC BY-NC"),
    ZooEntry("crfiqa_l", "attributes", MAX, ("crfiqa_l",), _fiqa("crfiqa_l"),
             "нужен requirements-analysis-full; веса CC BY-NC"),
    ZooEntry("ofiq_pose", "attributes", MAX, ("ofiq_pose",), _ofiq("OfiqHeadPose", "ofiq_pose"),
             "3DDFA_V2 из OFIQ: поворот головы"),
    ZooEntry("ofiq_occlusion", "attributes", MAX, ("ofiq_occlusion",),
             _ofiq("OfiqOcclusion", "ofiq_occlusion"), "FaceExtraction из OFIQ: перекрытие лица"),
    ZooEntry("ofiq_expression", "attributes", MAX, ("ofiq_hse_b0", "ofiq_hse_b2", "ofiq_expr_adaboost"),
             _ofiq("OfiqExpression", "ofiq_hse_b0", "ofiq_hse_b2", "ofiq_expr_adaboost"),
             "HSEmotion + AdaBoost из OFIQ: нейтральность выражения"),
    ZooEntry("icao", "attributes", ALL, (), _icao,
             "меры «как на паспорт» по OFIQ (яркость, свет, цвет, фон) — без весов"),
    ZooEntry("clip_b32", "attributes", BAL, ("clip_b32",),
             # веса OpenAI обучены с QuickGELU: обычный ViT-B-32 давал чуть искажённые ответы
             _attr("ClipZeroShot", "clip_b32", "ViT-B-32-quickgelu", "openai"), "нужен requirements-analysis-full"),
    ZooEntry("clip_b16", "attributes", MAX + ("balanced",), ("clip_b16",),
             _attr("ClipZeroShot", "clip_b16", "ViT-B-16", "laion2b_s34b_b88k"),
             "нужен requirements-analysis-full"),
)}


def select(profile: str = "balanced", *, task: Optional[str] = None,
           enable: Iterable[str] = (), disable: Iterable[str] = ()) -> list[str]:
    """Имена моделей профиля (с правками enable/disable), в порядке реестра."""
    if profile not in PROFILES:
        raise ValueError(f"профиль {profile!r}: есть {', '.join(PROFILES)}")
    on, off = set(enable), set(disable)
    names = []
    for entry in ZOO.values():
        if task is not None and entry.task != task:
            continue
        if (profile in entry.profiles or entry.name in on) and entry.name not in off:
            names.append(entry.name)
    chosen = set(select(profile, enable=enable, disable=disable)) if task is not None else set(names)
    return [n for n in names if all(r in chosen for r in ZOO[n].requires)]


def missing_weights(name: str) -> list[str]:
    return [w for w in ZOO[name].weights if not models.is_available(w)]


@dataclass
class Loaded:
    instances: dict[str, Any]
    skipped: dict[str, str]  # имя → причина


# загруженные модели для повторных проходов одного процесса (фоновый анализ: CLIP и
# остальные — гигабайты и секунды загрузки на каждый проход)
_LOADED: dict[tuple[str, str, str], Any] = {}


def load(names: Iterable[str], *, log: Callable[[str], None] = print, reuse: bool = False,
         flip: bool = True) -> Loaded:
    """Создать модели; без весов/библиотеки — пропустить с причиной.

    ``reuse`` — вернуть уже загруженные в этом процессе (те же папки весов и кэша). ``flip`` —
    модели, которым выбранное правило возраста и пола велит смотреть и зеркальное отражение
    лица, обернуть (``agegender.Mirrored``); замер на открытых наборах берёт их как есть.
    """
    from ..config import apply_cache_env, cache_dir

    apply_cache_env(offline=True)
    instances: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for name in names:
        key = (name, models.models_dir(), cache_dir())
        if reuse and key in _LOADED:
            instances[name] = _LOADED[key]
            continue
        lacking = missing_weights(name)
        if lacking:
            skipped[name] = f"нет весов {', '.join(lacking)}: python -m scraper models download"
            continue
        try:
            instances[name] = ZOO[name].factory()
            if reuse:
                _LOADED[key] = instances[name]
        except ImportError as exc:
            skipped[name] = f"нет библиотеки ({exc.name or exc}): см. requirements-analysis*.txt"
        except Exception as exc:  # noqa: BLE001 — одна модель не роняет анализ
            skipped[name] = f"{type(exc).__name__}: {exc}"
    for name, why in skipped.items():
        log(f"[!] модель {name} пропущена: {why}")
    if flip:
        from .. import agegender

        mirror = agegender.flip_models()
        instances = {n: agegender.Mirrored(m) if n in mirror and ZOO[n].task == "attributes" else m
                     for n, m in instances.items()}
    return Loaded(instances, skipped)
