"""Таксономия атрибутов лица — данные, а не код.

Новый атрибут или значение добавляется сюда (и подсказками CLIP в
``zoo/clip_prompts.json``) без изменения схемы БД: предсказания хранятся
строками (face_id, attribute, value). Значения — по-английски, как в задании.

Поля атрибута:

* ``kind`` — ``categorical`` | ``numeric`` | ``per_model`` (числа разных шкал,
  ансамбль не сводит: EAR у 2D-106 и «моргание» у MediaPipe несравнимы);
* ``values`` — допустимые значения без ``unable_to_identify`` (он есть всегда);
* ``threshold`` — ниже этой уверенности ансамбля значение = ``unable_to_identify``;
* ``critical`` — влияет на «паспортность»/релевантность: одиночная модель ниже
  порога поднимает флаг ручной проверки;
* ``tolerance`` — для чисел: разброс моделей больше — флаг;
* ``value_range`` — для чисел: какие значения можно ввести вручную;
* ``magnitude`` — сравнивать модули (yaw/pitch: знаки между моделями не
  выверены на повёрнутых лицах — см. DECISIONS D-016).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

UNABLE = "unable_to_identify"


@dataclass(frozen=True)
class AttributeSpec:
    name: str
    kind: str = "categorical"
    values: tuple[str, ...] = ()
    threshold: float = 0.6
    critical: bool = False
    tolerance: Optional[float] = None
    magnitude: bool = False
    description: str = ""
    has_unable: bool = True
    value_range: Optional[tuple[float, float]] = None  # допустимый диапазон ручного числа

    def allowed(self) -> tuple[str, ...]:
        return (*self.values, UNABLE) if self.has_unable else self.values


def _cat(name: str, values: tuple[str, ...], *, threshold: float = 0.6, critical: bool = False,
         description: str = "", has_unable: bool = True) -> AttributeSpec:
    return AttributeSpec(name, "categorical", values, threshold, critical,
                         description=description, has_unable=has_unable)


ATTRIBUTES: dict[str, AttributeSpec] = {a.name: a for a in (
    _cat("gender", ("male", "female"), threshold=0.75,
         description="видимый пол по изображению"),
    _cat("age_group", ("0-12", "13-17", "18-25", "26-35", "36-50", "51-65", "65+"),
         threshold=0.45, description="возрастная группа"),
    AttributeSpec("age_estimate", "numeric", tolerance=10.0, description="возраст, лет",
                  value_range=(0.0, 110.0)),
    _cat("glasses", ("none", "eyeglasses", "sunglasses"), threshold=0.6, critical=True),
    _cat("headwear", ("none", "hat", "cap", "hood", "headscarf", "helmet", "other"),
         threshold=0.55, critical=True),
    _cat("face_mask", ("none", "medical_mask", "other_covering"), threshold=0.6, critical=True),
    _cat("facial_hair", ("none", "stubble", "mustache", "beard"), threshold=0.5),
    _cat("tattoo_visible", ("yes", "no"), threshold=0.65, description="лицо/шея"),
    _cat("piercing_visible", ("yes", "no"), threshold=0.65, description="лицо/уши"),
    _cat("heavy_makeup_or_filter", ("yes", "no"), threshold=0.65),
    _cat("eyes", ("open", "closed"), threshold=0.65, critical=True),
    _cat("mouth", ("closed", "open"), threshold=0.6, critical=True),
    _cat("expression", ("neutral", "smile", "other"), threshold=0.55, critical=True),
    _cat("gaze_at_camera", ("yes", "no"), threshold=0.6, critical=True),
    _cat("head_pose", ("frontal", "slight_turn", "strong_turn", "profile"), threshold=0.5,
         critical=True),
    AttributeSpec("yaw", "numeric", tolerance=15.0, magnitude=True, description="градусы"),
    AttributeSpec("pitch", "numeric", tolerance=15.0, magnitude=True, description="градусы"),
    AttributeSpec("roll", "numeric", tolerance=15.0, description="градусы"),
    _cat("hair_over_eyes", ("yes", "no"), threshold=0.6, critical=True),
    _cat("face_visibility", ("full", "mostly", "partial", "low"), threshold=0.5, critical=True),
    AttributeSpec("visible_pct", "numeric", tolerance=20.0, description="% видимой площади лица"),
    _cat("lighting", ("even", "uneven", "too_dark", "overexposed"), threshold=0.5, critical=True),
    _cat("background", ("plain", "busy"), threshold=0.6),
    _cat("image_type", ("photo", "drawing", "screenshot", "render"), threshold=0.6, critical=True),
    _cat("color_mode", ("color", "black_and_white", "toned"), threshold=0.6,
         description="цветное, чёрно-белое или тонированное (сепия) фото"),
    AttributeSpec("face_quality", "numeric", tolerance=20.0, value_range=(0.0, 100.0),
                  description="качество лица для распознавания, 0–100 (шкала OFIQ)"),
    _cat("multiple_faces", ("yes", "no"), threshold=0.5, has_unable=False),
    _cat("relevance", ("relevant", "irrelevant"), threshold=0.6, critical=True,
         description="пригодность снимка для датасета"),
    AttributeSpec("eye_openness", "per_model", description="открытость глаз, своя шкала у модели"),
    AttributeSpec("mouth_openness", "per_model", description="открытость рта, своя шкала у модели"),
    AttributeSpec("face_quality_native", "per_model",
                  description="сырой выход модели качества (норма MagFace, qs CR-FIQA)"),
)}

# подписи для человека (сайт «Разметка»): в базе значения остаются английскими
ATTRIBUTE_LABELS: dict[str, str] = {
    "gender": "пол", "age_group": "возрастная группа", "age_estimate": "возраст", "glasses": "очки",
    "headwear": "головной убор", "face_mask": "маска", "facial_hair": "борода и усы",
    "tattoo_visible": "татуировка", "piercing_visible": "пирсинг", "heavy_makeup_or_filter": "макияж/фильтр",
    "eyes": "глаза", "mouth": "рот", "expression": "выражение", "gaze_at_camera": "взгляд в камеру",
    "head_pose": "поворот головы", "yaw": "поворот (yaw)", "pitch": "наклон (pitch)", "roll": "крен (roll)",
    "hair_over_eyes": "волосы на глазах", "face_visibility": "видимость лица", "visible_pct": "видно лица, %",
    "lighting": "свет", "background": "фон", "image_type": "тип кадра", "color_mode": "цвет снимка",
    "face_quality": "качество лица", "multiple_faces": "несколько лиц", "relevance": "пригодность",
}
_YES_NO = {"yes": "да", "no": "нет"}
VALUE_LABELS: dict[str, dict[str, str]] = {
    "gender": {"male": "мужской", "female": "женский"},
    "age_group": {g: g.replace("-", "–") + " лет" for g in ("0-12", "13-17", "18-25", "26-35", "36-50", "51-65", "65+")},
    "glasses": {"none": "нет", "eyeglasses": "очки", "sunglasses": "солнцезащитные"},
    "headwear": {"none": "нет", "hat": "шляпа", "cap": "кепка", "hood": "капюшон", "headscarf": "платок",
                 "helmet": "шлем", "other": "другое"},
    "face_mask": {"none": "нет", "medical_mask": "медицинская маска", "other_covering": "другое закрытие"},
    "facial_hair": {"none": "нет", "stubble": "щетина", "mustache": "усы", "beard": "борода"},
    "tattoo_visible": _YES_NO, "piercing_visible": _YES_NO, "heavy_makeup_or_filter": _YES_NO,
    "gaze_at_camera": _YES_NO, "hair_over_eyes": _YES_NO, "multiple_faces": _YES_NO,
    "eyes": {"open": "открыты", "closed": "закрыты"},
    "mouth": {"closed": "закрыт", "open": "открыт"},
    "expression": {"neutral": "нейтральное", "smile": "улыбка", "other": "другое"},
    "head_pose": {"frontal": "анфас", "slight_turn": "лёгкий поворот", "strong_turn": "сильный поворот",
                  "profile": "профиль"},
    "face_visibility": {"full": "полностью", "mostly": "почти полностью", "partial": "частично", "low": "мало"},
    "lighting": {"even": "ровный", "uneven": "неровный", "too_dark": "темно", "overexposed": "пересвет"},
    "background": {"plain": "однотонный", "busy": "пёстрый"},
    "image_type": {"photo": "фото", "drawing": "рисунок", "screenshot": "скриншот", "render": "3D/рендер"},
    "color_mode": {"color": "цветное", "black_and_white": "чёрно-белое", "toned": "тонированное (сепия)"},
    "relevance": {"relevant": "годится", "irrelevant": "не годится"},
}
UNABLE_LABEL = "не определить"


def value_labels(attribute: str) -> dict[str, str]:
    labels = dict(VALUE_LABELS.get(attribute, {}))
    labels[UNABLE] = UNABLE_LABEL
    return labels


# горячие клавиши режима проверки: цифра → значение (порядок values)
def hotkeys(attribute: str) -> dict[str, str]:
    spec = ATTRIBUTES[attribute]
    return {str(i + 1): v for i, v in enumerate(spec.values[:9])}


@dataclass
class EnsembleRules:
    """Правила сведения (версия правил хранится с каждой строкой ансамбля)."""

    # смена логики сведения в коде — новая версия: analyze сам пересчитает старые строки
    version: str = "default-v2-median"
    model_weights: dict[str, float] = field(default_factory=dict)  # model → вес (по умолчанию 1)
    attribute_weights: dict[str, dict[str, float]] = field(default_factory=dict)  # attr → model → вес
    thresholds: dict[str, float] = field(default_factory=dict)  # attr → порог (поверх таксономии)
    confident: float = 0.7  # две модели не ниже — каждая «уверена»: разные ответы → флаг
    strong: float = 0.8  # обе не ниже — сильный конфликт: значение unable_to_identify
    min_agreement: float = 0.6  # доля веса за победителя ниже — флаг

    def weight(self, attribute: str, model: str) -> float:
        per_attr = self.attribute_weights.get(attribute, {})
        if model in per_attr:
            return float(per_attr[model])
        return float(self.model_weights.get(model, 1.0))

    def threshold(self, attribute: str) -> float:
        return float(self.thresholds.get(attribute, ATTRIBUTES[attribute].threshold))

    def to_dict(self) -> dict:
        return {
            "version": self.version, "model_weights": self.model_weights,
            "attribute_weights": self.attribute_weights, "thresholds": self.thresholds,
            "confident": self.confident, "strong": self.strong, "min_agreement": self.min_agreement,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EnsembleRules":
        known = {k: data[k] for k in cls().to_dict() if k in data}
        return cls(**known)
