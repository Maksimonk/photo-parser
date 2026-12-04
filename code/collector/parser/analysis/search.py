"""Поиск по найденным лицам — вкладка «Найдено» в «Разметке» и ``export --zip --max-cone``.

Результат сбора — годные лица в анфас; здесь их можно отобрать без ручной разметки:

* **строгость поворота**: порог 15° задаётся в анализе, но он примерный — поиск сужает его
  (только лица с конусом ≤ 10°, 12°) или расширяет: «почти анфас» — лица, которые фильтр
  отклонил *только* поворотом (конус до 18°, 20°; наклон и резкость в норме). Анализ заново
  не запускается — всё по сохранённым оценкам позы;
* **признаки** (пол, возраст, очки, маска…) — действующее значение: ручное, иначе ансамбль;
* **возраст** — диапазон лет (от / до) по итоговому возрасту: ручная метка, иначе модели (правило
  ``agegender``); ручной возраст задаёт и возрастную группу, если группу вручную не ставили;
* **сайт, размер лица, качество**; сортировка — лучшие, ближе к анфас, крупнее, новые, по возрасту;
* **почему отклонено** — человеческой фразой с числами («повёрнута на 22° влево»).

Ложные лица (``low_confidence``, ``not_face``, убранные вручную) показываются, только если
их попросили причиной отказа: в общем списке это помидоры и логотипы.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from ..db.connection import Database
from .config import AnalysisConfig
from .quality import (NOT_REAL_FACES, REASON_BLURRY, REASON_DUPLICATE, REASON_EXTREME_POSE, REASON_LOW_CONFIDENCE,
                      REASON_LOW_QUALITY, REASON_MANUAL_REJECTED, REASON_MANUAL_REMOVED, REASON_NOT_FACE,
                      REASON_NOT_LIVE, REASON_NOT_PHOTO, REASON_PASSPORT, REASON_POSE_NOT_FRONTAL, REASON_POSE_TILTED,
                      REASON_SOURCE_DELETED, REASON_TOO_SMALL, SOFT_BLUR_PX, blur_degree, sharp_height_sql,
                      sharpness_for_blur)
from .face_height import size_sql
from .taxonomy import UNABLE

# признаки для фильтров: только наблюдаемые (чувствительные — тон кожи, этничность — нет)
# тон кожи, цвет глаз, этническая группа — оценка моделей по внешности; отбор и по ним (D-071)
FILTER_ATTRS = ("gender", "age_group", "glasses", "face_mask", "headwear", "facial_hair", "expression", "teeth", "eyes",
                "skin_tone", "skin_group", "eye_color", "ethnic_group", "ethnicity")
STATUSES = ("good", "rejected", "all")
# варианты в интерфейсе: (значение, подпись); «» — порог анализа (15°)
ANGLES = (("8", "до 8°"), ("", "до {max}°"), ("any", "все"),
          ("gt8", "больше 8°"), ("gt15", "больше 15°"))
CRITERIA = "criteria"  # псевдо-причина: не прошло «Критерии годных» владельца (D-088)
DUP_HIDDEN = "dup_hidden"  # псевдо-причина: скрыто как дубль (решение по дублям), а не отказ фильтра
USER_DROPPED = "user_dropped"  # псевдо-причина: человек сказал «не выгружать» вне группы дублей
POSE_UNCERTAIN = "pose_uncertain"  # отказ «поворот неясен» — в faces.reject_reason это pose_not_frontal
POSE_UNKNOWN = "pose_unknown"  # ни один оценщик не дал позу — во «Найдено» та же причина «поворот неясен»
_UNCLEAR = (POSE_UNCERTAIN, POSE_UNKNOWN)
_MANUAL_NOT_FRONTAL = ("slight_turn", "strong_turn", "profile")

# ключ сортировки: (выражение над колонками выборки, направление)
SORTS = {
    "quality": ("COALESCE(quality, -1)", "desc"),
    "frontal": ("COALESCE(cone, 1e9)", "asc"),
    "size": ("COALESCE(size_px, 0)", "desc"),  # высота лица от линии волос до подбородка (D-057, D-078)
    "frame": ("COALESCE(frame_px, 0)", "desc"),  # высота кадра лица (D-084)
    "date": ("face_id", "desc"),
    "age": ("COALESCE(age, 1e9)", "asc"),  # сначала младшие; без возраста — в конце
    "age_desc": ("COALESCE(age, -1)", "desc"),  # сначала старшие
    "sharp": ("COALESCE(sharpness, -1)", "desc"),  # сначала резкие (D-074)
    "blurry": ("COALESCE(sharpness, 1e9)", "asc"),  # сначала размытые
}
# возраст → группа таксономии (как agegender.group_of): ручной возраст задаёт группу
_AGE_GROUP_SQL = ("CASE WHEN {a} IS NULL THEN NULL WHEN {a} < 13 THEN '0-12' WHEN {a} < 18 THEN '13-17' "
                  "WHEN {a} < 26 THEN '18-25' WHEN {a} < 36 THEN '26-35' WHEN {a} < 51 THEN '36-50' "
                  "WHEN {a} < 66 THEN '51-65' ELSE '65+' END")


@dataclass
class Query:
    """Условия поиска. ``max_cone`` None — как в настройках анализа (обычно 15°).

    Поворот (параметр ``angle``): «8» — до 8°; «» — как в анализе (15°); «any» — поворот не важен
    (у «годных» — ещё и отклонённые только поворотом); «gt8» / «gt15» — строго больше 8° / 15°
    (для разбора, что отсёк фильтр: у «годных» — годные и отклонённые только поворотом).
    """

    status: str = "good"
    max_cone: Optional[float] = None
    min_cone: Optional[float] = None  # строго больше (разбор того, что отсечено поворотом)
    any_angle: bool = False  # поворот не важен
    reason: Optional[str] = None  # причина отказа (для «отклонённых»), DUP_HIDDEN, POSE_UNCERTAIN
    attributes: dict[str, str] = field(default_factory=dict)
    min_eye: Optional[float] = None  # px между глазами
    min_size: Optional[float] = None  # px: высота лица от линии волос до подбородка (D-057, D-078)
    min_frame: Optional[float] = None  # px: высота кадра лица на исходном фото (D-084)
    min_sharp: Optional[float] = None  # px: резкая высота лица (D-095, quality.sharp_height_px)
    # ручное решение по отбору: unreviewed — ещё нет; accept — «всё же годное»; reject — отказ подтверждён
    review: Optional[str] = None
    min_quality: Optional[float] = None  # 0–1
    domain: Optional[str] = None
    person: Optional[int] = None
    age_min: Optional[float] = None  # итоговый возраст, лет (включительно)
    age_max: Optional[float] = None
    ita_min: Optional[float] = None  # тон кожи ITA° (ваша метка, иначе оценка по фото), включительно
    ita_max: Optional[float] = None
    blur_min: Optional[float] = None  # размытость лица 0–100 (quality.blur_degree), включительно
    blur_max: Optional[float] = None
    vis_min: Optional[float] = None  # видимость лица по зонам (D-075), %: не ниже
    vis_zone: str = "total"  # чья: total — итог, key_min — самая закрытая главная зона, иначе зона (face_oval…)

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Query":
        """Из параметров запроса (строки; пустые — не заданы)."""
        def num(key: str) -> Optional[float]:
            raw = params.get(key)
            return float(raw) if raw not in (None, "") else None

        status = params.get("status") or "good"
        if status not in STATUSES:
            raise ValueError(f"status {status!r}: есть {', '.join(STATUSES)}")
        angle = params.get("angle", params.get("max_cone"))
        angle = None if angle in (None, "") else str(angle).replace(">", "gt")
        min_cone = float(angle[2:]) if angle and angle.startswith("gt") else None
        attrs = {}
        for name in FILTER_ATTRS:
            value = params.get(f"a_{name}")
            if value not in (None, ""):
                attrs[name] = str(value)
        person = params.get("person")
        return cls(status=status, max_cone=None if angle in (None, "any", "all") or min_cone is not None else float(angle),
                   min_cone=min_cone, any_angle=angle in ("any", "all"), reason=params.get("reason") or None, attributes=attrs,
                   min_eye=num("min_eye"), min_size=num("min_size"), min_frame=num("min_frame"), min_sharp=num("min_sharp"), review=_review(params.get("review")),
                   min_quality=num("min_quality"), domain=params.get("domain") or None,
                   person=int(person) if person not in (None, "") else None,
                   age_min=num("age_min"), age_max=num("age_max"), ita_min=num("ita_min"), ita_max=num("ita_max"),
                   blur_min=num("blur_min"), blur_max=num("blur_max"), **_visibility_params(params))


REVIEWS = ("unreviewed", "accept", "reject")


def _review(value: Any) -> Optional[str]:
    if value in (None, ""):
        return None
    if value not in REVIEWS:
        raise ValueError(f"review {value!r}: есть {', '.join(REVIEWS)}")
    return str(value)


_URI_ATTACH: Optional[bool] = None


def _uri_attach_supported() -> bool:
    """SQLite собран с USE_URI: ``ATTACH 'file:…?mode=ro'`` понимается как URI и на соединении без uri=True.
    Иначе такая строка стала бы именем нового файла — тогда подключаем по пути, как раньше."""
    global _URI_ATTACH
    if _URI_ATTACH is None:
        import sqlite3

        try:
            conn = sqlite3.connect(":memory:")
            try:
                _URI_ATTACH = any(str(r[0]).upper() == "USE_URI"
                                  for r in conn.execute("PRAGMA compile_options").fetchall())
            finally:
                conn.close()
        except sqlite3.Error:
            _URI_ATTACH = False
    return bool(_URI_ATTACH)


def attach_collector(db: Database, collector_path: Optional[str]) -> bool:
    """Подключить базу сбора как ``col`` — только на чтение (``mode=ro``), если SQLite это умеет.

    Подключённая на запись база сбора связывала замки: любой ``BEGIN IMMEDIATE`` анализа брал замок
    записи и в database.sqlite (ревью 2026-12-04, perf SQLite п. 6)."""
    if not collector_path or not os.path.isfile(collector_path):
        return False
    target = collector_path
    if _uri_attach_supported():
        from .source import readonly_uri

        target = readonly_uri(collector_path)
    try:
        db.execute("ATTACH DATABASE ? AS col", (target,))
    except Exception:  # noqa: BLE001 — уже подключена
        pass
    return True


_attach = attach_collector  # прежнее имя (criteria, balance, review)


def _inner_sql(cfg: AnalysisConfig, joined: bool, *, base: bool = False) -> tuple[str, list[Any]]:
    """Все лица (кроме лиц на отбракованных картинках) с позой, качеством и статусом поиска.

    ``st``: good — годно и не скрыто дублем; near — отклонено только поворотом (наклон и
    резкость и оценка качества в норме, ручной метки «не анфас» нет); rejected — остальное.
    «Критерии годных» владельца включены (D-088, ``criteria``) — good / rejected по их вердикту
    (``face_verdicts``), причина отказа — ``criteria``; ``base`` — статус по правилам анализа (для
    самих критериев).
    """
    from . import criteria as crit

    custom = not base and crit.custom_good()
    from .quality_bench import threshold as quality_threshold

    roll = cfg.pose_max_roll
    roll_ok = "1" if roll is None else "(d.roll IS NULL OR ABS(d.roll) <= ?)"
    params: list[Any] = [] if roll is None else [float(roll)]
    params.append(float(cfg.blur_min_sharpness))
    sharp_px = sharp_height_sql(size_sql('f'))
    sharp_min = float(getattr(cfg, "min_sharp_height_px", 0) or 0)
    sharp_ok = "1" if sharp_min <= 0 else f"(q.blur_px IS NULL OR q.blur_px <= {SOFT_BLUR_PX} OR {sharp_px} >= ?)"
    params += [] if sharp_min <= 0 else [sharp_min]
    fq_min = quality_threshold(cfg)
    fq_ok = "1" if fq_min is None else "(fq.value_num IS NULL OR fq.value_num >= ?)"
    params += [] if fq_min is None else [float(fq_min)]
    manual_not = ", ".join("?" * len(_MANUAL_NOT_FRONTAL))
    params += list(_MANUAL_NOT_FRONTAL)
    domain = "ci.domain" if joined else "NULL"
    collector_join = "LEFT JOIN col.images ci ON ci.image_id = f.image_id" if joined else ""
    # итоговый возраст: ручная метка (число; «не определить» — пусто), иначе ансамбль (правило agegender)
    age = (f"(CASE WHEN mage.value IS NOT NULL THEN (CASE WHEN mage.value = '{UNABLE}' THEN NULL "
           f"ELSE CAST(mage.value AS REAL) END) ELSE eage.value_num END)")
    age_group = _AGE_GROUP_SQL.format(a=age)
    relaxed = ", ".join(f"'{r}'" for r in crit.RELAXED)
    if custom:
        # вердикт критериев: годно — good; не прошло (а причина анализа — из тех, что критерии заменяют) — отказ
        status = f"""
                 WHEN fv.good = 1 THEN 'good'
                 WHEN fv.good = 0 AND (f.reject_reason IS NULL OR f.reject_reason IN ({relaxed})) THEN 'rejected'"""
        crit_cols = (f"CASE WHEN fv.good = 0 AND (f.reject_reason IS NULL OR f.reject_reason IN ({relaxed})) "
                     "THEN 1 ELSE 0 END AS crit_failed, fv.why AS crit_why,")
        crit_join = "LEFT JOIN face_verdicts fv ON fv.face_id = f.face_id"
    else:
        status, crit_cols, crit_join = "", "0 AS crit_failed, NULL AS crit_why,", ""
    sql = f"""
        SELECT f.face_id, f.sha256, f.image_id, f.w, f.h, {size_sql('f')} AS size_px, f.face_height_src AS size_src,
               {crit_cols}
               f.frame_height_px AS frame_px,
               f.det_score, f.reject_reason, f.detector,
               q.total AS quality, q.sharpness, q.inter_eye_px, fq.value_num AS face_quality,
               q.blur_px, {sharp_px} AS sharp_px,
               d.cone, d.yaw, d.pitch, d.roll, d.spread, d.reason AS pose_reason, d.fallback AS pose_fallback,
               d.used AS pose_used, d.decision AS pose_decision,
               ml.value AS manual_pose, (ex.face_id IS NOT NULL) AS dup_hidden, sel.value AS selection,
               EXISTS (SELECT 1 FROM face_dup_face_decisions fd WHERE fd.face_id = f.face_id
                        AND fd.superseded_by IS NULL AND fd.decision = 'drop' AND fd.group_key IS NULL
                        AND fd.source = 'manual') AS user_dropped,
               fp.person_id, COALESCE(fp.is_best, 0) AS is_best, {domain} AS domain,
               {age} AS age, CASE WHEN mage.value IS NOT NULL THEN 'manual'
                                  WHEN eage.value_num IS NOT NULL THEN 'model' END AS age_source,
               CASE WHEN mgrp.value IS NOT NULL THEN mgrp.value
                    WHEN mage.value IS NOT NULL THEN COALESCE({age_group}, '{UNABLE}')
                    ELSE egrp.value END AS age_grp,
               CASE
                 WHEN ex.face_id IS NOT NULL THEN 'rejected'
                 -- поворот ещё не посчитан, а задание анализа ждёт: не «годно», а «ожидает анализа»
                 WHEN f.reject_reason IS NULL AND d.face_id IS NULL AND EXISTS (
                      SELECT 1 FROM analysis_jobs j WHERE j.sha256 = f.sha256 AND j.stage IN ('pose', 'attributes')
                         AND j.status NOT IN ('done', 'skipped', 'failed')) THEN 'pending'{status}
                 WHEN f.reject_reason IS NULL THEN 'good'
                 WHEN f.reject_reason = '{REASON_POSE_NOT_FRONTAL}' AND d.cone IS NOT NULL AND {roll_ok}
                      AND (q.sharpness IS NULL OR q.sharpness >= ?) AND {sharp_ok} AND {fq_ok}
                      AND COALESCE(ml.value, '') NOT IN ({manual_not}) THEN 'near'
                 ELSE 'rejected'
               END AS st
          FROM faces f
          JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected'
          LEFT JOIN face_quality q ON q.face_id = f.face_id
          LEFT JOIN face_pose_decision d ON d.face_id = f.face_id
          LEFT JOIN face_attribute_ensemble fq ON fq.face_id = f.face_id AND fq.attribute = 'face_quality'
          LEFT JOIN (SELECT face_id, value FROM manual_labels
                      WHERE attribute = 'head_pose' AND superseded_by IS NULL) ml ON ml.face_id = f.face_id
          LEFT JOIN (SELECT face_id, value FROM manual_labels
                      WHERE attribute = 'selection' AND superseded_by IS NULL) sel ON sel.face_id = f.face_id
          LEFT JOIN (SELECT DISTINCT face_id FROM excluded_faces) ex ON ex.face_id = f.face_id
          {crit_join}
          LEFT JOIN face_person fp ON fp.face_id = f.face_id
          LEFT JOIN face_attribute_ensemble eage ON eage.face_id = f.face_id AND eage.attribute = 'age_estimate'
          LEFT JOIN face_attribute_ensemble egrp ON egrp.face_id = f.face_id AND egrp.attribute = 'age_group'
          LEFT JOIN manual_labels mage ON mage.face_id = f.face_id AND mage.attribute = 'age_estimate'
                                      AND mage.superseded_by IS NULL
          LEFT JOIN manual_labels mgrp ON mgrp.face_id = f.face_id AND mgrp.attribute = 'age_group'
                                      AND mgrp.superseded_by IS NULL
          {collector_join}
    """
    return sql, params


def _reason_expr() -> str:
    """Причина для фильтра «почему отклонено»: скрыто дублем / «не уверен» / reject_reason."""
    return (f"CASE WHEN user_dropped THEN '{USER_DROPPED}' WHEN dup_hidden THEN '{DUP_HIDDEN}' "
            f"WHEN crit_failed = 1 THEN '{CRITERIA}' "
            f"WHEN reject_reason = '{REASON_POSE_NOT_FRONTAL}' AND pose_reason IN ('{POSE_UNCERTAIN}', '{POSE_UNKNOWN}') "
            f"THEN '{POSE_UNCERTAIN}' ELSE reject_reason END")


def _default_cone(cfg: AnalysisConfig) -> float:
    return float(cfg.pose_max_cone)


def _decision_cone(cfg: AnalysisConfig) -> Optional[float]:
    """Порог решения фильтра «анфас» по оценке моделей (``max_cone + shift`` выбранного правила)."""
    try:
        from .pose.runtime import PoseFilter

        return float(PoseFilter.from_config(cfg, log=lambda _m: None).rules.threshold)
    except Exception:  # noqa: BLE001 — правила нет: порог как в настройках
        return None


def _where(q: Query, cfg: AnalysisConfig, joined: bool, *, skip_attr: Optional[str] = None,
           with_false: bool = False) -> tuple[list[str], list[Any]]:
    where: list[str] = []
    params: list[Any] = []
    false_faces = sorted(NOT_REAL_FACES)
    if q.status == "good" and (q.any_angle or q.min_cone is not None):
        # поворот не важен / больше порога: годные и отклонённые только поворотом
        where.append("(st = 'good' OR st = 'near')")
        if q.min_cone is not None:
            where.append("cone IS NOT NULL AND cone > ?")
            params.append(float(q.min_cone))
    elif q.status == "good":
        limit = q.max_cone if q.max_cone is not None else _default_cone(cfg)
        if limit < _default_cone(cfg):
            # строже настроек: конус известен и в пределах (или ручная метка «анфас»)
            where.append("st = 'good' AND (manual_pose = 'frontal' OR (cone IS NOT NULL AND cone <= ?))")
            params.append(float(limit))
        elif limit > _default_cone(cfg):
            # мягче настроек: годные + отклонённые только поворотом в пределах
            where.append("(st = 'good' OR (st = 'near' AND cone <= ?))")
            params.append(float(limit))
        else:
            where.append("st = 'good'")
    elif q.status == "rejected":
        where.append("st NOT IN ('good', 'pending')")
    if q.status in ("rejected", "all"):
        # поворот у отклонённых и у всех — просто условие на конус
        if q.max_cone is not None:
            where.append("cone IS NOT NULL AND cone <= ?")
            params.append(float(q.max_cone))
        if q.min_cone is not None:
            where.append("cone IS NOT NULL AND cone > ?")
            params.append(float(q.min_cone))
        if q.reason:
            where.append(f"{_reason_expr()} = ?")
            params.append(q.reason)
        elif not with_false:
            # ложные лица — только по явной просьбе: в общем списке это не лица
            where.append(f"COALESCE(reject_reason, '') NOT IN ({', '.join('?' * len(false_faces))})")
            params += false_faces
    for name, value in q.attributes.items():
        if name == skip_attr:
            continue
        if name == "age_group":  # группа — по итоговому возрасту, если возраст отмечен вручную
            where.append("age_grp = ?")
            params.append(value)
            continue
        where.append("EXISTS (SELECT 1 FROM effective_attributes ea WHERE ea.face_id = b.face_id "
                     "AND ea.attribute = ? AND ea.value = ?)")
        params += [name, value]
    if q.age_min is not None:
        where.append("age IS NOT NULL AND age >= ?")
        params.append(float(q.age_min))
    if q.age_max is not None:
        where.append("age IS NOT NULL AND age < ?")  # «до 30» — включая 30 лет и 11 месяцев
        params.append(float(q.age_max) + 1.0)
    for bound, op in ((q.ita_min, ">="), (q.ita_max, "<=")):
        if bound is not None:
            where.append("EXISTS (SELECT 1 FROM effective_attributes ea WHERE ea.face_id = b.face_id AND "
                         f"ea.attribute = 'skin_ita' AND CAST(COALESCE(ea.value, ea.value_num) AS REAL) {op} ?)")
            params.append(float(bound))
    if q.blur_max is not None:  # не размытее — резкость не ниже
        where.append("sharpness IS NOT NULL AND sharpness >= ?")
        params.append(sharpness_for_blur(q.blur_max) - 1e-9)
    if q.blur_min is not None:
        where.append("sharpness IS NOT NULL AND sharpness <= ?")
        params.append(sharpness_for_blur(q.blur_min) + 1e-9)
    _visibility_where(q, where, params)
    if q.min_eye is not None:
        where.append("inter_eye_px >= ?")
        params.append(float(q.min_eye))
    if q.min_size is not None:
        where.append("size_px >= ?")
        params.append(float(q.min_size))
    if q.min_frame is not None:
        where.append("frame_px >= ?")
        params.append(float(q.min_frame))
    if q.min_sharp is not None:
        where.append("sharp_px IS NOT NULL AND sharp_px >= ?")
        params.append(float(q.min_sharp))
    if q.review == "unreviewed":
        where.append("selection IS NULL")
    elif q.review:
        where.append("selection = ?")
        params.append(q.review)
    if q.min_quality is not None:
        where.append("quality >= ?")
        params.append(float(q.min_quality))
    if q.domain and joined:  # точный сайт из списка или вписанная часть адреса
        text = q.domain.strip().lower()
        like = "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        where.append("(domain = ? OR domain LIKE ? ESCAPE '\\')")
        params += [text, like]
    if q.person is not None:
        where.append("person_id = ?")
        params.append(int(q.person))
    return where, params


def _filtered(q: Query, cfg: AnalysisConfig, joined: bool, **kw: Any) -> tuple[str, list[Any]]:
    inner, inner_params = _inner_sql(cfg, joined)
    where, params = _where(q, cfg, joined, **kw)
    return (f"SELECT * FROM ({inner}) b" + (f" WHERE {' AND '.join(where)}" if where else ""),
            inner_params + params)


def search(db: Database, q: Query, cfg: AnalysisConfig, *, sort: str = "quality", after: Optional[list] = None,
           limit: int = 60, collector_path: Optional[str] = None) -> dict[str, Any]:
    """Страница результатов + счётчики (всего, людей, по признакам, причинам, сайтам)."""
    joined = _attach(db, collector_path)
    base, params = _filtered(q, cfg, joined)
    key, direction = SORTS.get(sort, SORTS["quality"])
    page_where, page_params = [], []
    if after:
        if key == "face_id":
            page_where.append("face_id < ?")
            page_params.append(int(after[-1]))
        else:
            op = "<" if direction == "desc" else ">"
            page_where.append(f"({key} {op} ? OR ({key} = ? AND face_id > ?))")
            page_params += [after[0], after[0], int(after[1])]
    order = "face_id DESC" if key == "face_id" else f"{key} {direction.upper()}, face_id ASC"
    rows = db.query_all(
        f"SELECT *, {key} AS sort_key FROM ({base}) s" + (f" WHERE {' AND '.join(page_where)}" if page_where else "")
        + f" ORDER BY {order} LIMIT ?", (*params, *page_params, int(limit)))
    items = [dict(r) for r in rows]
    _attach_attributes(db, items)
    _attach_visibility(db, items)
    for it in items:
        st = it.pop("st")
        # «почти анфас» — только в годных при смягчённом пороге; в отклонённых — обычная причина
        it["status"] = st if st != "near" or q.status == "good" else "rejected"
        _strict_details(db, it, cfg)
    _pose_members(db, items, cfg)
    for it in items:
        it["why"] = why(it, cfg)
        it["blur"] = blur_degree(it.get("sharpness"))
    cursor = None
    if len(items) == limit:
        last = items[-1]
        cursor = [last["face_id"]] if key == "face_id" else [last["sort_key"], last["face_id"]]
    totals = db.query_one(f"SELECT COUNT(*) AS n, COUNT(DISTINCT person_id) AS persons FROM ({base}) s", params)
    return {"items": items, "next": cursor, "total": int(totals["n"]), "persons": int(totals["persons"]),
            "facets": facets(db, q, cfg, joined), "reasons": reason_counts(db, q, cfg, joined),
            "domains": domain_counts(db, q, cfg, joined) if joined else {},
            "settings": {"max_cone": _default_cone(cfg), "max_roll": cfg.pose_max_roll,
                         "min_inter_eye_px": cfg.min_inter_eye_px, "min_face_height_px": cfg.min_face_height_px,
                         "min_face_frame_px": cfg.min_face_frame_px,
                         "min_sharp_height_px": getattr(cfg, "min_sharp_height_px", 0),
                         "angles": [[v, t.format(max=f"{_default_cone(cfg):g}")] for v, t in ANGLES]}}


def search_ids(db: Database, q: Query, cfg: AnalysisConfig, *, collector_path: Optional[str] = None) -> list[int]:
    """Все найденные лица (для выгрузки), без страниц."""
    joined = _attach(db, collector_path)
    base, params = _filtered(q, cfg, joined)
    return [int(r["face_id"]) for r in db.query_all(f"SELECT face_id FROM ({base}) s ORDER BY face_id", params)]


def face_status(db: Database, face_id: int, cfg: AnalysisConfig) -> Optional[dict[str, Any]]:
    """Поза, статус и «почему» одного лица — для карточки (те же правила, что у поиска)."""
    inner, params = _inner_sql(cfg, joined=False)
    row = db.query_one(f"SELECT * FROM ({inner}) b WHERE face_id = ?", (*params, int(face_id)))
    if row is None:
        return None
    out = dict(row)
    st = out.pop("st")
    out["status"] = "rejected" if st == "near" else st
    _strict_details(db, out, cfg, warnings=True)
    _pose_members(db, [out], cfg)
    out["why"] = why(out, cfg)
    out["blur"] = blur_degree(out.get("sharpness"))
    out["direction"] = direction(out.get("yaw"), out.get("pitch"))
    out["max_cone"] = _default_cone(cfg)
    out["size_src"] = out.get("size_src")
    out["min_face_height_px"] = cfg.min_face_height_px
    out["min_face_frame_px"] = cfg.min_face_frame_px
    out["min_sharp_height_px"] = getattr(cfg, "min_sharp_height_px", 0)
    return {k: out.get(k) for k in ("sharp_px", "blur_px", "min_sharp_height_px", "status", "why", "cone", "yaw", "pitch", "roll", "direction", "max_cone",
                                    "manual_pose", "pose_reason", "reject_reason", "selection", "size_px",
                                    "size_src", "min_face_height_px", "frame_px", "min_face_frame_px",
                                    "passport", "not_live")}


def _strict_details(db: Database, it: dict[str, Any], cfg: AnalysisConfig, *, warnings: bool = False) -> None:
    """Строгий отбор (D-057): нарушения «как на паспорт» и вероятность «не живое» для «почему»."""
    from . import passport, strict

    reason = it.get("reject_reason")
    if warnings or reason == REASON_PASSPORT:
        verdict = passport.face_verdict(db, int(it["face_id"]))
        it["passport"] = verdict.as_dict() if verdict.assessed else None
    if warnings or reason == REASON_NOT_LIVE:
        score = strict.not_live_score(db, int(it["face_id"]))
        it["not_live"] = None if score is None else round(score, 3)


def _attach_attributes(db: Database, items: list[dict[str, Any]]) -> None:
    for it in items:
        it["attributes"] = {}
    if not items:
        return
    by_id = {it["face_id"]: it for it in items}
    ids = list(by_id)
    rows = db.query_all(
        f"SELECT face_id, attribute, value, source FROM effective_attributes WHERE face_id IN "
        f"({', '.join('?' * len(ids))}) AND attribute IN ({', '.join('?' * len(FILTER_ATTRS))})",
        (*ids, *FILTER_ATTRS))
    for r in rows:
        if r["value"] not in (None, UNABLE):
            by_id[r["face_id"]]["attributes"][r["attribute"]] = r["value"]
    for it in items:  # группа — по итоговому возрасту (ручной возраст сильнее группы моделей)
        if "age_grp" in it:
            if it["age_grp"] not in (None, UNABLE):
                it["attributes"]["age_group"] = it["age_grp"]
            else:
                it["attributes"].pop("age_group", None)


# --- видимость лица по зонам (D-075) ---------------------------------------------------------------

VIS_ZONES = ("total", "key_min", "face_oval", "left_eye", "right_eye", "mouth", "left_nostril", "right_nostril",
             "left_ear", "right_ear")


def _vis_attr(zone: str) -> str:
    return "vis_total" if zone == "total" else "vis_key_min" if zone == "key_min" else f"vis_{zone}"


def _visibility_params(params: dict[str, Any]) -> dict[str, Any]:
    """Параметры запроса ``vis_min`` (%) и ``vis_zone`` (итог / минимум главных / зона)."""
    raw = params.get("vis_min")
    zone = params.get("vis_zone") or "total"
    if zone not in VIS_ZONES:
        raise ValueError(f"vis_zone {zone!r}: есть {', '.join(VIS_ZONES)}")
    return {"vis_min": float(raw) if raw not in (None, "") else None, "vis_zone": zone}


def _visibility_where(q: Query, where: list[str], params: list[Any]) -> None:
    """«Видимость не ниже N %»: по итоговому значению (ваша метка, иначе модель). Лицо без оценки
    (ещё не посчитано, зона не видна по ракурсу) условию не отвечает."""
    if q.vis_min is None:
        return
    where.append("EXISTS (SELECT 1 FROM effective_attributes ea WHERE ea.face_id = b.face_id AND ea.attribute = ? "
                 "AND CAST(COALESCE(ea.value, ea.value_num) AS REAL) >= ?)")
    params += [_vis_attr(q.vis_zone), float(q.vis_min)]


def _attach_visibility(db: Database, items: list[dict[str, Any]]) -> None:
    """Колонки таблицы «Найдено»: итог видимости и самая закрытая главная зона (%), какая именно."""
    if not items:
        return
    by_id = {it["face_id"]: it for it in items}
    ids = list(by_id)
    attrs = [_vis_attr(z) for z in VIS_ZONES]
    rows = db.query_all(
        f"SELECT face_id, attribute, value, value_num FROM effective_attributes WHERE face_id IN "
        f"({', '.join('?' * len(ids))}) AND attribute IN ({', '.join('?' * len(attrs))})", (*ids, *attrs))
    zones: dict[int, dict[str, float]] = {}
    for r in rows:
        try:
            value = float(r["value"] if r["value"] is not None else r["value_num"])
        except (TypeError, ValueError):
            continue
        zones.setdefault(r["face_id"], {})[r["attribute"]] = value
    for face_id, it in by_id.items():
        got = zones.get(face_id, {})
        it["vis_total"] = got.get("vis_total")
        it["vis_key_min"] = got.get("vis_key_min")
        worst = [(v, z) for z in VIS_ZONES[2:] if (v := got.get(_vis_attr(z))) is not None
                 and not z.endswith("_ear")]
        it["vis_worst"] = min(worst)[1] if worst else None


def facets(db: Database, q: Query, cfg: AnalysisConfig, joined: bool) -> dict[str, dict[str, int]]:
    """Сколько лиц с каждым значением признака среди найденного (фильтр самого признака не в счёт)."""
    out: dict[str, dict[str, int]] = {name: {} for name in FILTER_ATTRS}
    groups = [(None, [n for n in FILTER_ATTRS if n not in q.attributes])]
    groups += [(name, [name]) for name in q.attributes]
    for skip, names in groups:
        if not names:
            continue
        base, params = _filtered(q, cfg, joined, skip_attr=skip)
        if "age_group" in names:
            names = [n for n in names if n != "age_group"]
            for r in db.query_all(f"SELECT age_grp, COUNT(*) AS n FROM ({base}) s WHERE age_grp IS NOT NULL "
                                  f"GROUP BY age_grp", params):
                out["age_group"][str(r["age_grp"])] = int(r["n"])
            if not names:
                continue
        rows = db.query_all(
            f"SELECT ea.attribute, ea.value, COUNT(DISTINCT s.face_id) AS n FROM ({base}) s "
            f"JOIN effective_attributes ea ON ea.face_id = s.face_id "
            f"WHERE ea.attribute IN ({', '.join('?' * len(names))}) GROUP BY ea.attribute, ea.value",
            (*params, *names))
        for r in rows:
            out[r["attribute"]][str(r["value"])] = int(r["n"])
    return out


def reason_counts(db: Database, q: Query, cfg: AnalysisConfig, joined: bool) -> dict[str, int]:
    """Причины отказа среди отклонённых при тех же признаках (для выбора «почему отклонено»)."""
    probe = Query(**{**q.__dict__, "status": "rejected", "reason": None})
    inner, inner_params = _inner_sql(cfg, joined)
    where, params = _where(probe, cfg, joined, with_false=True)  # ложные лица — тоже посчитать
    rows = db.query_all(
        f"SELECT {_reason_expr()} AS reason, COUNT(*) AS n FROM ({inner}) b "
        + (f"WHERE {' AND '.join(where)} " if where else "") + "GROUP BY 1", (*inner_params, *params))
    return {str(r["reason"]): int(r["n"]) for r in rows if r["reason"]}


def domain_counts(db: Database, q: Query, cfg: AnalysisConfig, joined: bool) -> dict[str, int]:
    probe = Query(**{**q.__dict__, "domain": None})
    base, params = _filtered(probe, cfg, joined)
    rows = db.query_all(f"SELECT domain, COUNT(*) AS n FROM ({base}) s WHERE domain IS NOT NULL "
                        f"GROUP BY domain ORDER BY n DESC LIMIT 200", params)
    return {str(r["domain"]): int(r["n"]) for r in rows}


# --- «почему» человеческой фразой ----------------------------------------------------------


def direction(yaw: Optional[float], pitch: Optional[float], *, min_deg: float = 5.0) -> str:
    """«влево и вверх»: куда повёрнута голова (лево/право — по кадру, как видит зритель)."""
    parts = []
    if yaw is not None and abs(yaw) >= min_deg:
        parts.append("влево" if yaw > 0 else "вправо")  # yaw > 0 — нос к левому краю кадра
    if pitch is not None and abs(pitch) >= min_deg:
        parts.append("вниз" if pitch > 0 else "вверх")  # pitch > 0 — голова опущена
    return " и ".join(parts)


def _deg(value: float, limit: Optional[float] = None) -> str:
    """Градусы целыми; у самой границы — с десятой, чтобы не выходило «15°, допустимо до 15°»."""
    if limit is not None and round(abs(value)) == round(limit):
        return f"{abs(value):.1f}°"
    return f"{abs(value):.0f}°"


def _turned(row: dict[str, Any], limit: Optional[float] = None) -> str:
    where = direction(row.get("yaw"), row.get("pitch"))
    return f"повёрнута на {_deg(row['cone'], limit)}" + (f" ({where})" if where else "")


def _soft(row: dict[str, Any], cfg: AnalysisConfig) -> bool:
    """Не в фокусе для своей высоты (D-095): резкая высота ниже порога."""
    limit = float(getattr(cfg, "min_sharp_height_px", 0) or 0)
    sharp, blur = row.get("sharp_px"), row.get("blur_px")
    return limit > 0 and sharp is not None and float(sharp) < limit and float(blur or 0) > SOFT_BLUR_PX


def soft_text(sharp: Optional[float], height: Optional[float], blur: Optional[float], cfg: AnalysisConfig) -> str:
    limit = float(getattr(cfg, "min_sharp_height_px", 0) or 0)
    detail = f" (лицо {height:.0f} px, размытие {blur:.1f} px)" if height is not None and blur is not None else ""
    return f"размыто: резкое лишь как лицо {sharp:.0f} px{detail}, нужно от {limit:.0f}"


def why(row: dict[str, Any], cfg: AnalysisConfig) -> Optional[str]:
    """Почему лицо не в годных (или почему «почти анфас»); None — годно."""
    status = row.get("status")
    if status == "good":
        return None
    if status == "pending":
        return "ожидает анализа: поворот головы и признаки ещё не посчитаны (фоновый анализ)"
    limit = _default_cone(cfg)
    if status == "near":
        if row.get("pose_reason") in _UNCLEAR:
            return f"поворот неясен: {unclear_text(row, cfg)}; голова {_turned(row, limit)}"
        return f"за порогом {limit:.0f}°: голова {_turned(row, limit)}"
    if row.get("user_dropped"):
        return "вы убрали: не выгружать (файл остаётся)"
    if row.get("dup_hidden"):
        return "скрыто как дубль: у человека есть лицо лучше"
    if row.get("crit_failed"):
        return "не по вашим критериям: " + (row.get("crit_why") or "не прошло")
    reason = row.get("reject_reason")
    if reason == REASON_MANUAL_REJECTED or (row.get("selection") == "reject" and reason):
        base = "вы подтвердили отказ"
        return base if reason == REASON_MANUAL_REJECTED else f"{base}: {_reason_text(row, cfg, reason)}"
    return _reason_text(row, cfg, reason)


def _reason_text(row: dict[str, Any], cfg: AnalysisConfig, reason: Optional[str]) -> Optional[str]:
    """Причина отказа человеческой фразой с числами."""
    limit = _default_cone(cfg)
    cone = row.get("cone")
    if reason == REASON_POSE_NOT_FRONTAL:
        if row.get("manual_pose") in _MANUAL_NOT_FRONTAL:
            return "вы отметили: не анфас"
        if row.get("pose_reason") in _UNCLEAR:
            return f"поворот неясен — анфас не подтверждён: {unclear_text(row, cfg)}"
        if cone is None:
            return "поворот головы не удалось оценить"
        text = f"голова {_turned(row, limit)}, допустимо до {limit:.0f}°"
        decision_at = _decision_cone(cfg)
        if decision_at is not None and decision_at < limit and float(cone) <= limit:
            # правило фильтра сдвигает порог по оценке моделей (они завышают угол на открытых наборах)
            text = (f"голова {_turned(row, limit)}: по оценке моделей годно до {decision_at:g}° "
                    f"(порог {limit:.0f}° с поправкой {decision_at - limit:+g}°, подобранной на открытых наборах)")
        sharp = row.get("sharpness")
        if (sharp is not None and sharp < cfg.blur_min_sharpness) or _soft(row, cfg):
            text += "; ещё и размыто"
        roll = row.get("roll")
        if cfg.pose_max_roll is not None and roll is not None and abs(roll) > cfg.pose_max_roll:
            text += f"; наклонена набок на {_deg(roll, cfg.pose_max_roll)}"
        if _low_quality(row, cfg):
            text += "; ещё и низкое качество лица"
        return text
    if reason == REASON_POSE_TILTED:
        roll = row.get("roll")
        return (f"голова наклонена набок на {_deg(roll, cfg.pose_max_roll)}, допустимо до {cfg.pose_max_roll:.0f}°"
                if roll is not None and cfg.pose_max_roll is not None else "голова наклонена набок")
    if reason == REASON_TOO_SMALL:
        height = row.get("size_px")
        frame_h = row.get("frame_px")
        if frame_h is not None and cfg.min_face_frame_px > 0 and frame_h < cfg.min_face_frame_px:
            from .strict import frame_text

            return frame_text(frame_h, cfg)
        if height is not None and cfg.min_face_height_px > 0 and height < cfg.min_face_height_px:
            from .strict import size_text

            return size_text(height, cfg)
        eye = row.get("inter_eye_px")
        if eye is not None and cfg.min_inter_eye_px > 0 and eye < cfg.min_inter_eye_px:
            return f"мелкое лицо: {eye:.0f} px между глазами, нужно от {cfg.min_inter_eye_px:.0f}"
        side = min(row.get("w") or 0, row.get("h") or 0)
        if side >= cfg.min_face_px:  # отказ прежнего правила (межглазье убрано, D-083): пересчёт снимет
            return f"мелкое лицо: {side:.0f} px — меньше 5 % кадра или по прежнему порогу"
        return f"мелкое лицо: {side:.0f} px — меньше {cfg.min_face_px} px или 5 % кадра"
    if reason == REASON_PASSPORT:
        hard = [v["text"] for v in ((row.get("passport") or {}).get("hard") or [])]
        return "не как на документ: " + ("; ".join(hard) if hard else "грубое нарушение ICAO")
    if reason == REASON_NOT_LIVE:
        score = row.get("not_live")
        return ("не живое лицо: рисунок, статуя, маска, рендер или логотип"
                + (f" (уверенность {score:.0%})" if score is not None else ""))
    if reason == REASON_LOW_QUALITY:
        from .quality_bench import threshold as quality_threshold

        fq, fq_min = row.get("face_quality"), quality_threshold(cfg)
        detail = f": {fq:.0f} из 100, нужно от {fq_min:g}" if fq is not None and fq_min is not None else ""
        return f"низкое качество лица{detail} — маска, перекрытие, сильное размытие или не живое лицо"
    if reason == REASON_BLURRY:
        if _soft(row, cfg):
            return soft_text(row.get("sharp_px"), row.get("size_px"), row.get("blur_px"), cfg)
        sharp = row.get("sharpness")
        return (f"размыто: резкость {sharp:.0f}, нужно от {cfg.blur_min_sharpness:.0f}"
                if sharp is not None else "размыто")
    texts = {
        REASON_EXTREME_POSE: "сильный поворот головы (по точкам лица больше 45°)",
        REASON_DUPLICATE: "повтор: та же картинка уже разобрана",
        REASON_LOW_CONFIDENCE: "детектор не уверен, что это лицо",
        REASON_NOT_FACE: "не лицо: черт лица почти не видно",
        REASON_NOT_PHOTO: "рисунок или графика, не фото",
        REASON_SOURCE_DELETED: "исходный файл удалён",
        REASON_MANUAL_REMOVED: "убрано вручную",
    }
    return texts.get(reason, reason)


def _pose_members(db: Database, items: list[dict[str, Any]], cfg: AnalysisConfig) -> None:
    """Лицам с неясным поворотом — конусы участников ансамбля и предел единогласия (для «почему»)."""
    unclear = [it for it in items if it.get("pose_reason") in _UNCLEAR and it.get("face_id") is not None]
    if not unclear:
        return
    from .pose.selector import read_selection

    choice = (read_selection() or {}).get("choice") or {}
    members = list((choice.get("ensemble") or {}).get("members") or [])
    shift = cfg.pose_shift if cfg.pose_shift is not None else float((choice.get("rules") or {}).get("shift") or 0.0)
    limit = float(cfg.pose_max_cone) + float(shift) + float(getattr(cfg, "pose_unanimous_slack", 0.0) or 0.0)
    ids = [int(it["face_id"]) for it in unclear]
    got: dict[int, dict[str, float]] = {}
    if members:
        rows = db.query_all(
            f"SELECT face_id, backend, yaw, pitch FROM face_pose WHERE error IS NULL AND yaw IS NOT NULL "
            f"AND face_id IN ({','.join('?' * len(ids))})", ids)
        from .pose.cone import cone_angle

        for r in rows:
            if r["backend"] in members and r["pitch"] is not None:
                got.setdefault(int(r["face_id"]), {})[r["backend"]] = cone_angle(float(r["yaw"]), float(r["pitch"]))
    for it in unclear:
        it["pose_members"] = got.get(int(it["face_id"]), {})
        it["member_limit"] = limit if getattr(cfg, "pose_unanimous", True) else None


def unclear_text(row: dict[str, Any], cfg: AnalysisConfig) -> str:
    """Почему поворот неясен (D-062): кто из оценщиков не видит анфас, запасной оценщик, разброс."""
    if row.get("pose_reason") == POSE_UNKNOWN or row.get("cone") is None:
        return "ни один оценщик позы не дал ответа"
    if row.get("pose_fallback"):
        return "ответил только запасной оценщик — согласия моделей нет"
    members = row.get("pose_members") or {}
    limit = row.get("member_limit")
    if members and limit is not None:
        over = [f"{n} — {c:.0f}°" for n, c in members.items() if c is not None and c > limit]
        if over:
            return f"не все оценщики видят анфас ({', '.join(over)}; нужно до {limit:.1f}°)"
    spread = row.get("spread")
    return "оценщики позы расходятся" + (f" на {spread:.0f}°" if spread is not None else "")


def _low_quality(row: dict[str, Any], cfg: AnalysisConfig) -> bool:
    from .quality_bench import threshold as quality_threshold

    fq, fq_min = row.get("face_quality"), quality_threshold(cfg)
    return fq is not None and fq_min is not None and fq < fq_min


# --- таблица в Excel ---------------------------------------------------------------------------


CSV_LIMIT = 200_000


def table_csv(db: Database, q: Query, cfg: AnalysisConfig, *, sort: str = "quality",
              collector_path: Optional[str] = None) -> Iterator[bytes]:
    """Найденное — таблицей CSV (UTF-8 с BOM, чтобы Excel открыл кириллицу): все параметры лица."""
    import csv
    import io

    from .taxonomy import ATTRIBUTE_LABELS, value_labels

    res = search(db, q, cfg, sort=sort, limit=CSV_LIMIT, collector_path=collector_path)
    head = ["лицо №", "статус", "почему не в годных", "поворот от камеры, °",
            "влево (+) / вправо (−), °", "вниз (+) / вверх (−), °", "наклон набок, °",
            "высота кадра лица, px", "высота лица, px", "качество 0–1", "качество лица 0–100", "возраст, лет",
            *[ATTRIBUTE_LABELS.get(a, a) for a in FILTER_ATTRS], "сайт", "человек", "фото №"]
    status_ru = {"good": "годно", "near": "почти анфас", "rejected": "не годно", "pending": "ожидает анализа"}
    labels = {a: value_labels(a) for a in FILTER_ATTRS}

    def num(v: Any, d: int = 1) -> Any:
        return "" if v is None else round(float(v), d)

    buf = io.StringIO()
    out = csv.writer(buf, delimiter=";")  # «;» — Excel с русскими настройками делит столбцы сам
    out.writerow(head)
    yield ("\ufeff" + buf.getvalue()).encode("utf-8")
    for it in res["items"]:
        buf.seek(0)
        buf.truncate()
        attrs = it.get("attributes") or {}
        out.writerow([it["face_id"], status_ru.get(it["status"], it["status"]), it.get("why") or "",
                      num(it.get("cone")), num(it.get("yaw")), num(it.get("pitch")), num(it.get("roll")),
                      num(it.get("frame_px"), 0), num(it.get("size_px"), 0), num(it.get("quality"), 2), num(it.get("face_quality"), 0),
                      num(it.get("age"), 0),
                      *[labels[a].get(attrs[a], attrs[a]) if a in attrs else "" for a in FILTER_ATTRS],
                      it.get("domain") or "", it.get("person_id") or "", it.get("image_id") or ""])
        yield buf.getvalue().encode("utf-8")


# --- для выгрузки: лица в пределах поворота -------------------------------------------------


def angle_ids_sql(max_cone: float, cfg: AnalysisConfig) -> tuple[str, list[Any]]:
    """SQL «годные лица с конусом ≤ max_cone» (мягче настроек — и «почти анфас»): ``SELECT face_id``."""
    q = Query(status="good", max_cone=float(max_cone))
    base, params = _filtered(q, cfg, joined=False)
    return f"SELECT face_id FROM ({base}) s", params
