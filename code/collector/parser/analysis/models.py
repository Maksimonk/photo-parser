"""Реестр весов моделей: откуда качать, какой sha256 ожидать, куда положить.

Веса в git не коммитятся (``models/`` и ``*.onnx`` в .gitignore). Скачивание —
только явной командой (``models download`` или ``analyze --download-models``):
анализ никогда не ходит в сеть молча.

Файл сначала пишется во временный ``.part`` рядом с целевым, sha256 сверяется
по ходу чтения, и только совпавший файл атомарно переименовывается на место.
Оборванная или подменённая загрузка не оставляет «почти модель».
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from typing import IO, Callable, Optional

from .config import models_dir

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    name: str
    url: str
    sha256: str
    filename: str
    size: int
    description: str
    task: str = ""  # detect | embed | landmarks | attributes | parsing | clip
    license: str = ""
    non_commercial: bool = False  # веса только для некоммерческих исследований
    # член архива: url — сам архив (sha256 архива — archive_sha256), filename —
    # куда положить член ``member`` (его sha256/size — sha256/size)
    archive_sha256: str = ""
    member: str = ""
    # веса, которые хранит сама библиотека (open_clip / facenet-pytorch) в ./.cache
    library: str = ""  # "" | open_clip | facenet
    library_args: tuple[str, ...] = ()
    # запасные адреса того же файла (sha256 тот же — подмена не пройдёт)
    mirrors: tuple[str, ...] = ()
    # pickle PyTorch: после сверки sha256 файл ещё и открывается torch.load(weights_only=True) —
    # только тензоры, без исполнения кода; иначе отбрасывается
    torch_pickle: bool = False


def _drive(file_id: str) -> str:
    """Прямая загрузка файла Google Drive (без страницы «не удалось проверить на вирусы»)."""
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


FAIRFACE_SHA = "37f2e74c0e7da196f8edd7dae0c88cffdbef7923beebebcc27381f0ad0fdb2c1"
CRFIQA_S_SHA, CRFIQA_S_SIZE = "b9f457a6f00e0363a0cfb47ba4075e866d29e4e03c7989afe84faa61054dc8d4", 174_679_421
CRFIQA_L_SHA, CRFIQA_L_SIZE = "5fca24736e4f8df5fbfc0f31ca533fbcca5eb119e2bad8fff751fe72c4c4d0fd", 261_219_071
OFIQ_SHA = "8ceb6cec30c95056044e9191bbf8aa26e3e29a639b40a7636a60e13063987f36"
MAGFACE_MEMBER = "models/unified_quality_score/magface_iresnet50_norm.onnx"
MAGFACE_SHA, MAGFACE_SIZE = "bc03f082a59ccb3189c6c9aec429f376523fe6586e207c401ab8d1694888babb", 174_394_035
OFIQ_URL = "https://standards.iso.org/iso-iec/29794/-5/ed-1/en/OFIQ-MODELS.zip"
_OFIQ_LICENSE = "MIT (OFIQ, BSI)"


def _ofiq(name: str, member: str, sha: str, size: int, task: str, description: str,
          license: str) -> "ModelSpec":
    """Член архива моделей OFIQ: sha256 закреплены по архиву с портала ISO (2026-10-19)."""
    return ModelSpec(
        name=name, url=OFIQ_URL, archive_sha256=OFIQ_SHA, member=f"models/{member}",
        sha256=sha, filename=f"ofiq/{os.path.basename(member)}", size=size,
        description=description, task=task, license=license,
    )

_BUFFALO_L = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
_BUFFALO_L_SHA = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
_INSIGHTFACE_LICENSE = (
    "код MIT; предобученные веса InsightFace — только некоммерческие исследования"
)


def _buffalo(name: str, member: str, sha: str, size: int, task: str, description: str) -> ModelSpec:
    return ModelSpec(
        name=name, url=_BUFFALO_L, sha256=sha, filename=f"buffalo_l/{member}", size=size,
        description=description, task=task, license=_INSIGHTFACE_LICENSE,
        non_commercial=True, archive_sha256=_BUFFALO_L_SHA, member=member,
    )


_POSE_300WLP = "веса обучены на 300W-LP (только исследования)"
_WHENET_TAR = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/106_WHENet/resources.tar.gz"


def _pose(name: str, url: str, sha: str, size: int, filename: str, description: str, license: str, *,
          torch_pickle: bool = False, archive_sha256: str = "", member: str = "") -> ModelSpec:
    """Веса оценщиков позы головы (analysis/pose): sha256 закреплены по скачанным 2026-10-27."""
    return ModelSpec(name=name, url=url, sha256=sha, filename=f"pose/{filename}", size=size,
                     description=description, task="pose", license=license, non_commercial=True,
                     torch_pickle=torch_pickle, archive_sha256=archive_sha256, member=member)


# Маленькая языковая модель для окон согласия (cookie / «использование ваших данных», D-073):
# Qwen3-0.6B (Apache-2.0) — самая маленькая instruct-модель линейки Qwen3, 119 языков. Сравнение с
# Qwen2.5-0.5B-Instruct на одних и тех же окнах — в DECISIONS D-073 (0,5B выбирала кнопку
# заметно хуже). Ревизия Hugging Face закреплена коммитом; sha256 весов и tokenizer.json — LFS-хэши
# Hugging Face (совпали с загрузкой), мелких файлов — посчитаны по загрузке 2026-11-12.
CONSENT_LLM_REPO = "Qwen/Qwen3-0.6B"
CONSENT_LLM_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CONSENT_LLM_DIR = "consent-llm/qwen3-0.6b"
_CONSENT_LLM_FILES = (
    # (имя в реестре, файл, sha256, размер)
    ("consent_llm", "model.safetensors",
     "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b", 1_503_300_328),
    ("consent_llm_config", "config.json",
     "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd", 726),
    ("consent_llm_generation", "generation_config.json",
     "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2", 239),
    ("consent_llm_tokenizer", "tokenizer.json",
     "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", 11_422_654),
    ("consent_llm_tokenizer_config", "tokenizer_config.json",
     "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101", 9_732),
    ("consent_llm_vocab", "vocab.json",
     "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2_776_833),
    ("consent_llm_merges", "merges.txt",
     "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", 1_671_853),
    ("consent_llm_license", "LICENSE",
     "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e", 11_343),
)
CONSENT_LLM_NAMES = tuple(name for name, *_rest in _CONSENT_LLM_FILES)


def _consent_llm_specs() -> dict[str, "ModelSpec"]:
    base = f"https://huggingface.co/{CONSENT_LLM_REPO}/resolve/{CONSENT_LLM_REVISION}"
    out = {}
    for name, filename, sha, size in _CONSENT_LLM_FILES:
        what = "веса" if filename == "model.safetensors" else filename
        out[name] = ModelSpec(
            name=name, url=f"{base}/{filename}", sha256=sha, filename=f"{CONSENT_LLM_DIR}/{filename}",
            size=size, task="consent", license="Apache-2.0 (Qwen3-0.6B)",
            description=f"Qwen3-0.6B ({what}): выбор кнопки согласия в окне cookie (сбор, D-073)",
        )
    return out


# Категории сайтов (D-099): Qwen3-Embedding-0.6B (Apache-2.0) — смысловое сравнение «адрес + заголовки
# страниц» с описаниями категорий и с уже размеченными сайтами. Генеративная Qwen3-0.6B окон согласия на
# этой задаче не годится (на 52 сайтах — 21 верно по названиям, буквами — 11–12; эмбеддинги — 39).
# Ревизия закреплена; sha256 посчитаны по загрузке 2026-12-03.
SITE_EMBED_REPO = "Qwen/Qwen3-Embedding-0.6B"
SITE_EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
SITE_EMBED_DIR = "site-embed/qwen3-embedding-0.6b"
_SITE_EMBED_FILES = (
    ("site_embed", "model.safetensors",
     "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd", 1_191_586_416),
    ("site_embed_config", "config.json",
     "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9", 727),
    ("site_embed_tokenizer", "tokenizer.json",
     "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a", 11_423_705),
    ("site_embed_tokenizer_config", "tokenizer_config.json",
     "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0", 9_706),
    ("site_embed_vocab", "vocab.json",
     "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", 2_776_833),
    ("site_embed_merges", "merges.txt",
     "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", 1_671_853),
)
SITE_EMBED_NAMES = tuple(name for name, *_rest in _SITE_EMBED_FILES)


def _site_embed_specs() -> dict[str, "ModelSpec"]:
    base = f"https://huggingface.co/{SITE_EMBED_REPO}/resolve/{SITE_EMBED_REVISION}"
    out = {}
    for name, filename, sha, size in _SITE_EMBED_FILES:
        what = "веса" if filename == "model.safetensors" else filename
        out[name] = ModelSpec(
            name=name, url=f"{base}/{filename}", sha256=sha, filename=f"{SITE_EMBED_DIR}/{filename}",
            size=size, task="site_category", license="Apache-2.0 (Qwen3-Embedding-0.6B)",
            description=f"Qwen3-Embedding-0.6B ({what}): категория сайта по заголовкам страниц (D-099)",
        )
    return out


REGISTRY: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        name="yunet",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        filename="face_detection_yunet_2023mar.onnx",
        size=232_589,
        description="детектор лиц YuNet (OpenCV Zoo), 5 точек лица",
        task="detect",
        license="MIT",
    ),
    "sface": ModelSpec(
        name="sface",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        filename="face_recognition_sface_2021dec.onnx",
        size=38_696_353,
        description="эмбеддинги лиц SFace (OpenCV Zoo), 128 чисел",
        task="embed",
        license="Apache-2.0",
    ),
    "scrfd": _buffalo("scrfd", "det_10g.onnx",
                      "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
                      16_923_827, "detect", "детектор лиц SCRFD-10G (InsightFace buffalo_l), 5 точек"),
    "arcface": _buffalo("arcface", "w600k_r50.onnx",
                        "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
                        174_383_860, "embed", "эмбеддинги ArcFace R50 (WebFace600K), 512 чисел"),
    "genderage": _buffalo("genderage", "genderage.onnx",
                          "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
                          1_322_532, "attributes", "пол и возраст (InsightFace)"),
    "landmark3d68": _buffalo("landmark3d68", "1k3d68.onnx",
                             "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
                             143_607_619, "landmarks", "3D-ориентиры 68 точек и поза (InsightFace)"),
    "landmark2d106": _buffalo("landmark2d106", "2d106det.onnx",
                              "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
                              5_030_888, "landmarks", "2D-ориентиры 106 точек: глаза, рот (InsightFace)"),
    "mp_detector": ModelSpec(
        name="mp_detector",
        url=("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"),
        sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        filename="blaze_face_short_range.tflite",
        size=229_746,
        description="детектор лиц MediaPipe BlazeFace (ближний план)",
        task="detect",
        license="Apache-2.0",
    ),
    # полный диапазон: видит лица от ~8 % высоты кадра (ближний план — от ~20 %); sha256
    # закреплён по загрузке 2026-10-19 (Google публикует только файл)
    "mp_detector_full": ModelSpec(
        name="mp_detector_full",
        url=("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_full_range/float16/1/blaze_face_full_range.tflite"),
        sha256="3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
        filename="blaze_face_full_range.tflite",
        size=1_083_786,
        description="детектор лиц MediaPipe BlazeFace (полный диапазон: дальние лица)",
        task="detect",
        license="Apache-2.0",
    ),
    "mp_landmarker": ModelSpec(
        name="mp_landmarker",
        url=("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        filename="face_landmarker.task",
        size=3_758_596,
        description="MediaPipe Face Landmarker: 478 точек, радужка, blendshapes, поза",
        task="landmarks",
        license="Apache-2.0",
    ),
    # сегментация человека (D-091): фон кропа — светлый / белый, человек целиком (волосы, плечи, одежда);
    # sha256 закреплён по загрузке 2026-12-03 (Google публикует только файл, версия 1 = latest)
    "mp_selfie": ModelSpec(
        name="mp_selfie",
        url=("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"),
        sha256="c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
        filename="selfie_multiclass_256x256.tflite",
        size=16_371_837,
        description="MediaPipe Image Segmenter selfie_multiclass: фон, волосы, кожа, лицо, одежда, аксессуары",
        task="segment",
        license="Apache-2.0",
    ),
    # отделение фона (D-093): то же, что в сервисе code/bgremove (bgremove.models.BIREFNET_PORTRAIT —
    # сверяется тестом); файл — в подпапке bgremove/, как его ищет пакет bgremove
    "birefnet_portrait": ModelSpec(
        name="birefnet_portrait",
        url="https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-portrait-epoch_150.onnx",
        sha256="1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99",
        filename="bgremove/BiRefNet-portrait-epoch_150.onnx",
        size=972_666_916,
        description="BiRefNet-portrait: отделение человека от фона для белого фона кропов (волосы, плечи), 1024×1024",
        task="segment",
        license="MIT",
    ),
    "parsing_r18": ModelSpec(
        name="parsing_r18",
        url="https://github.com/yakhyo/face-parsing/releases/download/v0.0.1/resnet18.onnx",
        sha256="0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f",
        filename="face_parsing_resnet18.onnx",
        size=53_205_364,
        description="разбор лица BiSeNet ResNet18 (CelebAMask-HQ, 19 классов)",
        task="parsing",
        license="MIT (yakhyo/face-parsing); обучен на CelebAMask-HQ — некоммерческое",
        non_commercial=True,
    ),
    "parsing_r34": ModelSpec(
        name="parsing_r34",
        url="https://github.com/yakhyo/face-parsing/releases/download/v0.0.1/resnet34.onnx",
        sha256="5b805bba7b5660ab7070b5a381dcf75e5b3e04199f1e9387232a77a00095102e",
        filename="face_parsing_resnet34.onnx",
        size=93_632_554,
        description="разбор лица BiSeNet ResNet34 (CelebAMask-HQ, 19 классов)",
        task="parsing",
        license="MIT (yakhyo/face-parsing); обучен на CelebAMask-HQ — некоммерческое",
        non_commercial=True,
    ),
    "clip_b32": ModelSpec(
        name="clip_b32", url="hf://timm/vit_base_patch32_clip_224.openai", sha256="",
        filename="", size=0, task="clip", license="MIT (OpenAI CLIP)",
        description="CLIP ViT-B/32 (OpenAI) — zero-shot атрибуты, эмбеддинг картинки",
        library="open_clip", library_args=("ViT-B-32-quickgelu", "openai"),
    ),
    "clip_b16": ModelSpec(
        name="clip_b16", url="hf://laion/CLIP-ViT-B-16-laion2B-s34B-b88K", sha256="",
        filename="", size=0, task="clip", license="MIT (OpenCLIP, LAION-2B)",
        description="CLIP ViT-B/16 (LAION-2B) — второе независимое мнение zero-shot",
        library="open_clip", library_args=("ViT-B-16", "laion2b_s34b_b88k"),
    ),
    # FairFace: папка моделей в README dchen236/FairFace больше не открывается (404);
    # файл — по ссылке из README авторов датасета (joojs/fairface) на Google Drive.
    # sha256 авторы не публикуют: закреплён по первой загрузке и совпал с независимой
    # копией на Hugging Face (зеркало ниже)
    "fairface": ModelSpec(
        name="fairface",
        url=_drive("11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB"),
        mirrors=("https://huggingface.co/anning01/fairface/resolve/main/res34_fair_align_multi_7_20190809.pt",),
        sha256=FAIRFACE_SHA,
        filename="fairface/res34_fair_align_multi_7_20190809.pt",
        size=85_283_042,
        description="FairFace ResNet34: пол и возраст (датасет, сбалансированный по возрасту и полу)",
        task="attributes",
        license="CC BY 4.0 (датасет FairFace); веса — исследовательские, лицензия не указана",
        non_commercial=True,
        torch_pickle=True,
    ),
    # MiVOLO v2 (Kuprashevich, Tolstykh 2023–2024): возраст и пол по лицу и фигуре, вход 384×384;
    # обучена авторами на LAGENDA и открытых данных (LAION-5B). Код модели — свой (mivolo.py по
    # исходникам WildChlamydia/MiVOLO, Apache-2.0): пакет авторов тянет старые timm и torch
    "mivolo": ModelSpec(
        name="mivolo",
        url="https://huggingface.co/iitolstykh/mivolo_v2/resolve/53393526c220e34cdd7b722b36d22b6f9e5f4241/model.safetensors",
        sha256="96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18",
        filename="mivolo/mivolo_v2_384.safetensors",
        size=115_078_528,
        description="MiVOLO v2 (VOLO-D1, 384): возраст и пол",
        task="attributes",
        license="Apache-2.0",
    ),
    # CR-FIQA (fdbtrs/CR-FIQA): Google Drive авторов, sha256 закреплён по первой загрузке
    "crfiqa_s": ModelSpec(
        name="crfiqa_s",
        url=_drive("1tC1mdlqcqGARLD-hGJYCEHayTo4zezbf"),
        sha256=CRFIQA_S_SHA,
        filename="cr-fiqa/32572backbone.pth",
        size=CRFIQA_S_SIZE,
        description="CR-FIQA(S) iResNet50 (CASIA-WebFace): обученная оценка качества лица",
        task="quality",
        license="CC BY-NC 4.0 (Fraunhofer IGD) — некоммерческое",
        non_commercial=True,
        torch_pickle=True,
    ),
    "crfiqa_l": ModelSpec(
        name="crfiqa_l",
        url=_drive("1shjrP033GY3ihMqKIDIy_H8JiLqfto9k"),
        sha256=CRFIQA_L_SHA,
        filename="cr-fiqa/181952backbone.pth",
        size=CRFIQA_L_SIZE,
        description="CR-FIQA(L) iResNet100 (MS1MV2): обученная оценка качества лица",
        task="quality",
        license="CC BY-NC 4.0 (Fraunhofer IGD) — некоммерческое",
        non_commercial=True,
        torch_pickle=True,
    ),
    # MagFace из архива моделей OFIQ (эталон ISO/IEC 29794-5) — с портала ISO; архив
    # (422 МБ, после извлечения удаляется) и член сверяются по sha256. Копия архива у
    # eu-LISA собрана позже и побайтно другая — зеркалом не годится
    "magface": ModelSpec(
        name="magface",
        url="https://standards.iso.org/iso-iec/29794/-5/ed-1/en/OFIQ-MODELS.zip",
        archive_sha256=OFIQ_SHA,
        member=MAGFACE_MEMBER,
        sha256=MAGFACE_SHA,
        filename="ofiq/magface_iresnet50_norm.onnx",
        size=MAGFACE_SIZE,
        description="MagFace iResNet50 из OFIQ: единая оценка качества лица (ISO/IEC 29794-5)",
        task="quality",
        license="MIT (OFIQ, BSI) + Apache-2.0 (MagFace)",
    ),
    # остальные модели того же архива OFIQ (sha256 членов — по архиву OFIQ_SHA)
    "ofiq_pose": _ofiq(
        "ofiq_pose", "head_pose_estimation/mb1_120x120.onnx",
        "efeb77517d067c197a314bc3d72aa04f03ceb6468f121d6c9f185dd44736e4ae", 13_046_240, "attributes",
        "3DDFA_V2 MobileNet (OFIQ): поворот головы yaw/pitch/roll", f"{_OFIQ_LICENSE} + MIT (3DDFA_V2)"),
    "ofiq_occlusion": _ofiq(
        "ofiq_occlusion", "face_occlusion_segmentation/face_occlusion_segmentation_ort.onnx",
        "e847464bd8c0c596e8921c18d303fc6bf0ddb4a127ba4d1213c19701ed8790d0", 57_307_779, "attributes",
        "FaceExtraction (OFIQ): маска видимой, ничем не закрытой кожи лица",
        f"{_OFIQ_LICENSE} + MIT (FaceExtraction)"),
    "ofiq_hse_b0": _ofiq(
        "ofiq_hse_b0", "expression_neutrality/hsemotion/enet_b0_8_best_vgaf_embed_zeroed.onnx",
        "467e6c31152cd6db94f50c5d0b8e2ce4d1280f2fbd7b826609aefb92779a9e15", 16_052_940, "attributes",
        "HSEmotion EfficientNet-B0 (OFIQ): признаки выражения (классификатор обнулён)",
        f"{_OFIQ_LICENSE} + Apache-2.0 (HSEmotion)"),
    "ofiq_hse_b2": _ofiq(
        "ofiq_hse_b2", "expression_neutrality/hsemotion/enet_b2_8_embed_zeroed.onnx",
        "9a62be277daf63e553900ff15fe2124fb4ba9b4d759364e21f07464f351e8b44", 30_800_917, "attributes",
        "HSEmotion EfficientNet-B2 (OFIQ): признаки выражения (классификатор обнулён)",
        f"{_OFIQ_LICENSE} + Apache-2.0 (HSEmotion)"),
    "ofiq_expr_adaboost": _ofiq(
        "ofiq_expr_adaboost", "expression_neutrality/grimmer/hse_1_2_C_adaboost.yml.gz",
        "6555645c47dd2d3ff290a6e881890fa8ca8adeaf31d4678a4bd2a3524d25ad87", 19_368_922, "attributes",
        "AdaBoost Grimmer et al. (OFIQ): нейтральность выражения по признакам HSEmotion",
        f"{_OFIQ_LICENSE} + MIT (dasec)"),
    "facenet": ModelSpec(
        name="facenet", url="https://github.com/timesler/facenet-pytorch/releases",
        sha256="", filename="", size=0, task="embed",
        license="MIT (код); веса VGGFace2 — исследовательские",
        non_commercial=True,
        description="эмбеддинги FaceNet InceptionResnetV1 (VGGFace2), 512 чисел",
        library="facenet", library_args=("vggface2",),
    ),
    "pose_sixdrepnet": _pose(
        "pose_sixdrepnet", "https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth",
        "9bdcd0e072df0d21e92288b40ea1d1b3cf7173c44728ab9c45c4d673f361e018", 157_315_191,
        "6drepnet/6DRepNet_300W_LP_AFLW2000.pth", "6DRepNet (RepVGG-B1g2): поза головы, 6D-поворот",
        f"MIT (код); {_POSE_300WLP}", torch_pickle=True),
    "pose_6drepnet360": _pose(
        "pose_6drepnet360",
        "https://cloud.ovgu.de/s/TewGC9TDLGgKkmS/download/6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth",
        "3ee08f1e04b8d452a6c4a40926a6f38051894ae6d0aaa6d191fe6d8bc6e4f9c6", 94_397_849,
        "6drepnet360/6DRepNet360_Full-Rotation_300W_LP+Panoptic.pth",
        "6DRepNet360 (ResNet-50): поза головы на полный круг", f"MIT (код); {_POSE_300WLP} + CMU Panoptic",
        torch_pickle=True),
    "pose_6drepnet360_lp": _pose(
        "pose_6drepnet360_lp", "https://cloud.ovgu.de/s/wWCitDxp9t79xkP/download/6DRepNet360_300W_LP.pth",
        "f4af3f74ed7dc4919c8db0af8911731c93b7780df44a268a561b45ab8265a536", 94_395_273,
        "6drepnet360/6DRepNet360_300W_LP.pth", "6DRepNet360 (ResNet-50), обучение только 300W-LP",
        f"MIT (код); {_POSE_300WLP}", torch_pickle=True),
    "pose_whenet": _pose(
        "pose_whenet", _WHENET_TAR, "7e5dc9dd52836b2029a599e74134f1a0f03e416db3e40e932f69609adb0238ad",
        17_315_434, "whenet/whenet_224x224.onnx", "WHENet (EfficientNet): поза головы, бины yaw/pitch/roll",
        f"BSD-3-Clause (код, Huawei); {_POSE_300WLP} + CMU Panoptic",
        archive_sha256="9e0bc44a539612fbc0922a0eb5a520ecc358a70083ea11288d4a4de8e862b125",
        member="saved_model_224x224/model_float32.onnx"),
    "pose_hopenet": _pose(
        "pose_hopenet", "https://huggingface.co/public-data/Hopenet/resolve/main/models/hopenet_robust_alpha1.pkl",
        "8bdbf401f65f0904cf92bc2d97575cb49dbb82414629e6622a8925ba96d8b456", 95_972_383,
        "hopenet/hopenet_robust_alpha1.pkl", "HopeNet (ResNet-50): поза головы, бины 3°",
        f"Apache-2.0 (код); {_POSE_300WLP}", torch_pickle=True),
    "pose_fsanet_1x1": _pose(
        "pose_fsanet_1x1",
        "https://github.com/omasaht/headpose-fsanet-pytorch/raw/master/pretrained/fsanet-1x1-iter-688590.onnx",
        "d85e90cb4b9d3a87e81bbfdcfcd130cbe0e175407042e439a570aa396c44eda6", 1_247_488,
        "fsanet/fsanet-1x1-iter-688590.onnx", "FSA-Net (1×1): поза головы, лёгкая регрессия 64×64",
        f"MIT (код, переобучение на PyTorch); {_POSE_300WLP}"),
    "pose_fsanet_var": _pose(
        "pose_fsanet_var",
        "https://github.com/omasaht/headpose-fsanet-pytorch/raw/master/pretrained/fsanet-var-iter-688590.onnx",
        "2877b1db98e3dc66468e90df8db4a21059facd1c3f107af91c6d4fe6476a03e1", 1_246_963,
        "fsanet/fsanet-var-iter-688590.onnx", "FSA-Net (var): поза головы, лёгкая регрессия 64×64",
        f"MIT (код, переобучение на PyTorch); {_POSE_300WLP}"),
}
REGISTRY.update(_consent_llm_specs())
REGISTRY.update(_site_embed_specs())


class ModelError(RuntimeError):
    """Модель не найдена в реестре, не скачалась или не прошла проверку."""


# --- сессии ONNX Runtime (ревью 4.12 п. 9) ---------------------------------------------------------
# Без настроек ORT берёт все ядра и крутит их в ожидании работы (spinning): фоновый анализ отнимал
# процессор у сбора. Потоки — ``PHOTO_PARSER_ORT_THREADS`` (0 — как решит ORT), иначе ``OMP_NUM_THREADS``
# (фоновый анализ ставит половину ядер); в фоне (``PHOTO_PARSER_ORT_BACKGROUND=1``) — без spinning.


def ort_threads() -> int:
    for var in ("PHOTO_PARSER_ORT_THREADS", "OMP_NUM_THREADS"):
        raw = (os.environ.get(var) or "").strip()
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                continue
    return 0


def ort_options():  # -> onnxruntime.SessionOptions
    """Настройки сессии ONNX Runtime для всех моделей анализа."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    threads = ort_threads()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    if os.environ.get("PHOTO_PARSER_ORT_BACKGROUND") == "1":
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def ort_session(path: str):  # -> onnxruntime.InferenceSession
    """Сессия ONNX Runtime на CPU с ``ort_options``."""
    import onnxruntime as ort

    return ort.InferenceSession(path, ort_options(), providers=["CPUExecutionProvider"])


def get_spec(name: str) -> ModelSpec:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(REGISTRY))
        raise ModelError(f"неизвестная модель {name!r}; есть: {known}") from exc


def model_path(name: str, directory: Optional[str] = None) -> str:
    return os.path.join(directory or models_dir(), get_spec(name).filename)


def _library_present(spec: ModelSpec) -> bool:
    """Веса в кэше библиотеки (./.cache): open_clip — снимок HuggingFace, facenet — .pt."""
    from .config import cache_dir

    root = cache_dir()
    if spec.library == "open_clip":
        repo = spec.url.removeprefix("hf://").replace("/", "--")
        snaps = os.path.join(root, "huggingface", "hub", f"models--{repo}", "snapshots")
        try:
            return any(
                f.endswith((".safetensors", ".bin"))
                for d in os.listdir(snaps)
                for f in os.listdir(os.path.join(snaps, d))
            )
        except OSError:
            return False
    if spec.library == "facenet":
        ckpt = os.path.join(root, "torch", "checkpoints")
        try:
            return any(spec.library_args[0] in f for f in os.listdir(ckpt))
        except OSError:
            return False
    return False


def is_available(name: str, directory: Optional[str] = None) -> bool:
    """Файл на месте и нужного размера (или веса в кэше библиотеки)."""
    spec = get_spec(name)
    if spec.library:
        return _library_present(spec)
    path = model_path(name, directory)
    try:
        return os.path.getsize(path) == spec.size
    except OSError:
        return False


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(name: str, directory: Optional[str] = None) -> bool:
    if get_spec(name).library:
        return is_available(name, directory)
    path = model_path(name, directory)
    if not os.path.isfile(path):
        return False
    return file_sha256(path) == get_spec(name).sha256


def download_hint(name: str) -> str:
    """Готовая команда для терминала: что запустить, чтобы модель появилась."""
    return f"python -m scraper models download {name}"


def _default_fetch(url: str, timeout: float, offset: int = 0) -> IO[bytes]:
    # urllib сам берёт HTTPS_PROXY/HTTP_PROXY из окружения
    headers = {"User-Agent": "photo-parser-analysis"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 — URL из реестра


def download_model(
    name: str,
    *,
    directory: Optional[str] = None,
    timeout: float = 60.0,
    force: bool = False,
    fetch: Optional[Callable[[str, float], IO[bytes]]] = None,
    spec: Optional[ModelSpec] = None,
    log: Callable[[str], None] = print,
) -> str:
    """Скачать модель во временный файл, сверить sha256, атомарно переименовать.

    Уже скачанная и совпадающая по sha256 модель повторно не качается.
    ``fetch``/``spec`` подменяются в тестах (без сети).
    """
    spec = spec or get_spec(name)
    target_dir = directory or models_dir()
    os.makedirs(target_dir, exist_ok=True)
    if spec.library:
        return _download_library(spec, log=log)
    if spec.archive_sha256:
        return _download_member(spec, target_dir, timeout=timeout, force=force, fetch=fetch, log=log)
    target = os.path.join(target_dir, spec.filename)
    if not force and os.path.isfile(target) and file_sha256(target) == spec.sha256:
        log(f"[=] модель {spec.name} уже на месте: {target}")
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    size = _fetch_any(spec, (spec.url, *spec.mirrors), spec.sha256, target, timeout=timeout,
                      fetch=fetch, label=spec.name, log=log)
    _fsync_dir(os.path.dirname(target))
    log(f"[+] модель {spec.name}: {target} ({size} байт, sha256 ok)")
    return target


def _fetch_any(spec: ModelSpec, urls: tuple[str, ...], sha256: str, target: str, *, timeout: float,
               fetch: Optional[Callable[[str, float], IO[bytes]]], label: str,
               log: Callable[[str], None]) -> int:
    """Основной адрес, потом зеркала: первый, чей файл совпал по sha256 (и прошёл проверку)."""
    errors = []
    for url in urls:
        try:
            size = _fetch_verified(url, sha256, target, timeout=timeout, fetch=fetch, label=label, log=log)
        except ModelError as exc:
            errors.append(str(exc))
            log(f"[!] {exc}")
            continue
        if spec.torch_pickle:
            _check_torch_pickle(target, label)
        return size
    raise ModelError("; ".join(errors) or f"нет адреса для {label}")


def _check_torch_pickle(path: str, label: str) -> None:
    """Pickle PyTorch открывается только как набор тензоров; иначе файл удаляется."""
    try:
        import torch
    except ImportError:
        return  # без torch модель всё равно не загрузится; проверка — при загрузке
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(hasattr(v, "shape") for v in state.values()):
            raise ValueError("внутри не словарь тензоров")
    except Exception as exc:  # noqa: BLE001
        _remove_quietly(path)
        raise ModelError(f"{label}: файл не открывается как веса (weights_only): {exc} — удалён") from exc


def _fetch_verified(url: str, sha256: str, target: str, *, timeout: float,
                    fetch: Optional[Callable[[str, float], IO[bytes]]], label: str,
                    log: Callable[[str], None], attempts: int = 6) -> int:
    """Скачать ``url`` в ``target`` через ``.part`` со сверкой sha256. Вернуть размер.

    Оборванная загрузка докачивается с места обрыва (HTTP Range), если сервер
    умеет; sha256 считается по всему файлу. Пустой ``sha256`` (новая модель, хэш
    ещё не закреплён) — ошибка: файл не сохраняется, полученный хэш печатается.
    """
    _remove_stale_parts(target)
    part = f"{target}.part-{os.getpid()}"
    digest = hashlib.sha256()
    size = 0
    log(f"[*] скачиваю {label}: {url}")
    try:
        with open(part, "wb") as out:
            for attempt in range(attempts):
                try:
                    if fetch is not None:
                        response = fetch(url, timeout)
                    else:
                        response = _default_fetch(url, timeout, offset=size)
                        if size and getattr(response, "status", 200) != 206:
                            # сервер не докачивает — заново с нуля
                            out.seek(0)
                            out.truncate()
                            digest, size = hashlib.sha256(), 0
                    with response:
                        while True:
                            chunk = response.read(_CHUNK)
                            if not chunk:
                                break
                            digest.update(chunk)
                            out.write(chunk)
                            size += len(chunk)
                    break
                except OSError as exc:
                    if fetch is not None or attempt == attempts - 1:
                        raise
                    log(f"[!] {label}: обрыв на {size} байтах ({type(exc).__name__}), докачиваю")
            out.flush()
            os.fsync(out.fileno())
        actual = digest.hexdigest()
        if actual != sha256:
            raise ModelError(
                f"sha256 не совпал для {label}: ожидали {sha256 or '(не закреплён)'}, "
                f"получили {actual} ({size} байт) — файл отброшен")
        os.replace(part, target)
    except ModelError:
        _remove_quietly(part)
        raise
    except Exception as exc:  # noqa: BLE001 — сеть/диск: понятное сообщение вместо трейса
        _remove_quietly(part)
        raise ModelError(f"не удалось скачать {label}: {type(exc).__name__}: {exc}") from exc
    return size


@contextlib.contextmanager
def _open_member(archive: str, member: str):
    """Член архива на чтение: zip или tar(.gz). Пишем только в свой файл — пути из архива не используются."""
    import tarfile
    import zipfile

    if archive.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as tf:
            info = tf.getmember(member)
            if not info.isfile():
                raise ModelError(f"{member}: не обычный файл в архиве")
            src = tf.extractfile(info)
            if src is None:
                raise ModelError(f"{member}: не прочитать из архива")
            with src:
                yield src
        return
    with zipfile.ZipFile(archive) as zf, zf.open(member) as src:
        yield src


def _download_member(spec: ModelSpec, target_dir: str, *, timeout: float, force: bool,
                     fetch: Optional[Callable[[str, float], IO[bytes]]],
                     log: Callable[[str], None]) -> str:
    """Член архива (buffalo_l.zip, tar.gz PINTO): архив сверяется целиком, член — своим sha256."""
    target = os.path.join(target_dir, spec.filename)
    if not force and os.path.isfile(target) and file_sha256(target) == spec.sha256:
        log(f"[=] модель {spec.name} уже на месте: {target}")
        return target
    downloads = os.path.join(target_dir, "_downloads")
    os.makedirs(downloads, exist_ok=True)
    name = os.path.basename(spec.url)
    if name in ("resources.tar.gz", "resources.zip"):  # у PINTO все архивы зовутся одинаково
        name = f"{spec.name}_{name}"
    archive = os.path.join(downloads, name)
    if not (os.path.isfile(archive) and file_sha256(archive) == spec.archive_sha256):
        _fetch_any(dataclasses.replace(spec, torch_pickle=False), (spec.url, *spec.mirrors),
                   spec.archive_sha256, archive, timeout=max(timeout, 600.0), fetch=fetch,
                   label=os.path.basename(spec.url), log=log)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = f"{target}.part-{os.getpid()}"
    digest = hashlib.sha256()
    try:
        with _open_member(archive, spec.member) as src, open(part, "wb") as out:
            while True:
                chunk = src.read(_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if digest.hexdigest() != spec.sha256:
            raise ModelError(f"sha256 не совпал для {spec.name} в архиве — файл отброшен")
        os.replace(part, target)
    except ModelError:
        _remove_quietly(part)
        raise
    except Exception as exc:  # noqa: BLE001
        _remove_quietly(part)
        raise ModelError(f"не удалось извлечь {spec.name}: {type(exc).__name__}: {exc}") from exc
    # все члены этого архива на месте — сам архив больше не нужен
    siblings = [s for s in REGISTRY.values() if s.archive_sha256 == spec.archive_sha256]
    if all(is_available(s.name, target_dir) for s in siblings):
        _remove_quietly(archive)
    log(f"[+] модель {spec.name}: {target} (sha256 ok)")
    return target


def _download_library(spec: ModelSpec, *, log: Callable[[str], None]) -> str:
    """Веса, которые хранит сама библиотека: сеть разрешена только здесь."""
    from .config import apply_cache_env, cache_dir

    if _library_present(spec):
        log(f"[=] модель {spec.name} уже в кэше: {cache_dir()}")
        return cache_dir()
    apply_cache_env(offline=False)
    log(f"[*] скачиваю {spec.name} ({spec.description}) в {cache_dir()}")
    try:
        if spec.library == "open_clip":
            import open_clip

            open_clip.create_model_and_transforms(spec.library_args[0], pretrained=spec.library_args[1])
        elif spec.library == "facenet":
            from facenet_pytorch import InceptionResnetV1

            InceptionResnetV1(pretrained=spec.library_args[0])
    except ImportError as exc:
        raise ModelError(
            f"{spec.name}: нет библиотеки ({exc}); pip install -r requirements-analysis-full.txt"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"не удалось скачать {spec.name}: {type(exc).__name__}: {exc}") from exc
    finally:
        apply_cache_env(offline=True)
    log(f"[+] модель {spec.name}: в кэше {cache_dir()}")
    return cache_dir()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_stale_parts(target: str) -> None:
    """Обрывки прошлых загрузок (`<target>.part-<pid>`), чей процесс уже мёртв."""
    directory, base = os.path.split(target)
    prefix = f"{base}.part-"
    try:
        names = os.listdir(directory or ".")
    except OSError:
        return
    for name in names:
        if not name.startswith(prefix):
            continue
        try:
            pid = int(name[len(prefix):])
        except ValueError:
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            _remove_quietly(os.path.join(directory, name))


def _fsync_dir(directory: str) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def list_models(directory: Optional[str] = None) -> list[dict[str, object]]:
    """Сводка для ``models list``: что есть в реестре и что уже лежит на диске."""
    rows: list[dict[str, object]] = []
    for name, spec in sorted(REGISTRY.items()):
        rows.append(
            {
                "name": name,
                "task": spec.task,
                "license": spec.license,
                "non_commercial": spec.non_commercial,
                "filename": spec.filename or f"{spec.library}:{'/'.join(spec.library_args)}",
                "path": model_path(name, directory),
                "present": is_available(name, directory),
                "size": spec.size,
                "sha256": spec.sha256,
                "description": spec.description,
            }
        )
    return rows
