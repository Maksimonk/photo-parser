"""Критерии владельца (D-088): «Критерии годных» и «Удаление из базы» — «Управление → Критерии».

Владелец: «в разделе настроек — отдельные критерии для годных фото, чтобы я мог их менять, а от этого
зависела выгрузка годных (поворот, пиксели… все параметры)»; «соседний раздел — когда фотографии точно
удаляются из базы (по пикселям лица, повороту… все параметры; не заполнен параметр — любое значение
подходит)».

* Параметры — замеры, которые анализ уже посчитал (размер фото, кадра и лица, поворот по осям,
  размытость, качество, уверенность детектора, «как на документ», «не живое», видимость, возраст, тон
  кожи, признаки, сайт, дубли). Каждый — диапазон «от … до» (или да / нет / любое, или список значений);
  пусто — не проверяется. Новые пороги действуют сразу, без нового анализа: вердикты считаются по
  сохранённым замерам (``face_verdicts``) — при сохранении критериев и после каждого прохода анализа.
* **Годные.** Выключено — годные как раньше (правила анализа, «Настройки анализа»). Включено — годно
  лицо, все замеры которого в пределах критериев; правила анализа, которые эти критерии заменяют
  (размер, размытость, поворот, качество, «как на документ», «не живое»), больше не отсеивают. Не
  отменяются: не лицо, повтор картинки, удалённый файл, рисунок, ваши решения («не годно», «не
  выгружать», скрыто дублем). Ваше «всё же годное» — годно всегда. Замер не посчитан (например,
  признаки у лица, отсеянного до моделей) — критерий с ним не пройден. По этим вердиктам — «Лица →
  Годные», выгрузка zip и папка ``photos/faces/accepted``.
* **Удаление из базы.** Снимок уходит в карантин ``collector/deleted/<время>-criteria/`` (как кнопка
  «Удалить», D-065; вернуть — ``python -m scraper restore-deleted``), если *каждое* его лицо подходит
  под *все* заполненные критерии удаления. Замер не посчитан — не подходит (не удаляем вслепую).
  Ничего не заполнено — не удаляется ничего. Снимки с вашими метками и решениями и возвращённые из
  карантина не трогаются. Кнопкой «Удалить сейчас» (с предпросмотром числа) или само после каждого
  прохода анализа (галка); пока идёт сбор — отложится.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

FILENAME = "selection_criteria.json"
RELAXED = ("too_small", "blurry", "pose_not_frontal", "pose_tilted", "extreme_pose", "low_quality", "passport",
           "not_live", "low_confidence_pose")
# эти отказы критерии не отменяют: не лицо, повтор, файла нет, рисунок, ваши решения
HARD = ("not_face", "low_confidence", "duplicate", "source_deleted", "manual_removed", "not_photo", "manual_rejected")
CRITERIA_REASON = "criteria"


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    group: str
    kind: str  # range | flag | values | domains
    unit: str = ""
    help: str = ""
    step: float = 1


FIELDS: tuple[Field, ...] = (
    Field("photo_w", "Ширина фото", "Фото", "range", "px"),
    Field("photo_h", "Высота фото", "Фото", "range", "px"),
    Field("frame", "Высота кадра лица", "Размер лица", "range", "px",
          "вся рамка с лицом на исходном фото — кадр выгрузки (D-084)"),
    Field("face_h", "Высота самого лица", "Размер лица", "range", "px", "от линии волос до подбородка (D-078)"),
    Field("box", "Меньшая сторона рамки лица", "Размер лица", "range", "px"),
    Field("cone", "Поворот головы от камеры", "Поворот", "range", "°", "угол от оси камеры, итог фильтра «анфас»"),
    Field("yaw", "Поворот влево-вправо (по модулю)", "Поворот", "range", "°"),
    Field("pitch", "Наклон вверх-вниз (по модулю)", "Поворот", "range", "°"),
    Field("roll", "Наклон набок (по модулю)", "Поворот", "range", "°"),
    Field("pose_keep", "Фильтр «анфас» пропустил", "Поворот", "flag",
          help="решение фильтра поворота: угол и согласие оценщиков (D-045); ваша метка «анфас» — да"),
    Field("blur", "Размытость", "Качество", "range", "0–100", "0 — резкое, 100 — сильно размыто"),
    Field("sharp", "Резкость лица", "Качество", "range", "px",
          "до какой высоты лицо можно уменьшить, чтобы оно стало резким (D-095): крупное, но не в фокусе — мало"),
    Field("quality", "Качество снимка лица", "Качество", "range", "0–1", step=0.05),
    Field("face_quality", "Качество лица (модели)", "Качество", "range", "0–100"),
    Field("det_score", "Уверенность детектора", "Качество", "range", "0–1", step=0.05),
    Field("visibility", "Видимость лица", "Качество", "range", "%", "сколько лица не закрыто (D-075)"),
    Field("not_live", "«Не живое лицо» (рисунок, статуя…)", "Строгий отбор", "range", "0–1", step=0.05),
    Field("passport", "Как на документ (без грубых нарушений)", "Строгий отбор", "flag"),
    Field("age", "Возраст", "Человек", "range", "лет"),
    Field("ita", "Тон кожи, ITA°", "Человек", "range", "°", "больше — светлее"),
    Field("attrs", "Признаки", "Человек", "values", help="пусто — любое значение"),
    Field("dup_hidden", "Скрыто как дубль", "Дубли", "flag"),
    Field("best", "Лучший кадр человека", "Дубли", "flag"),
    Field("domains", "Сайты", "Источник", "domains", help="только эти / кроме этих"),
)
FIELD_BY_KEY = {f.key: f for f in FIELDS}
_NEED_PASSPORT = "passport"
_NEED_LIVE = "not_live"


# --- хранение -------------------------------------------------------------------------------------


def path() -> str:
    from .. import config as base_config

    return os.environ.get("PHOTO_PARSER_CRITERIA") or os.path.join(base_config.database_dir(), FILENAME)


def defaults(cfg: Any = None) -> dict[str, Any]:
    """Годные — по нынешним правилам анализа (включив, ничего не поменяете); удаление — пусто и выключено."""
    from .config import load_config
    from .quality import blur_degree

    cfg = cfg or load_config(warn=lambda _m: None)
    from .quality_bench import threshold as quality_threshold

    good: dict[str, Any] = {"cone_max": float(cfg.pose_max_cone), "det_score_min": float(cfg.min_det_score),
                            "pose_keep": "yes"}
    fq_min = quality_threshold(cfg)
    if fq_min is not None:
        good["face_quality_min"] = float(fq_min)
    if cfg.pose_max_roll is not None:
        good["roll_max"] = float(cfg.pose_max_roll)
    if getattr(cfg, "min_face_frame_px", 0):
        good["frame_min"] = float(cfg.min_face_frame_px)
    if cfg.min_face_height_px:
        good["face_h_min"] = float(cfg.min_face_height_px)
    blur = blur_degree(cfg.blur_min_sharpness)
    if blur is not None:
        good["blur_max"] = float(blur)
    if getattr(cfg, "min_sharp_height_px", 0):
        good["sharp_min"] = float(cfg.min_sharp_height_px)
    if cfg.passport_filter:
        good["passport"] = "yes"
    if cfg.not_live_min <= 1:
        good["not_live_max"] = round(float(cfg.not_live_min) - 0.001, 3)
    return {"good": {"enabled": False, "values": good},
            "drop": {"enabled": False, "auto": False, "values": {}}}


def load(file: Optional[str] = None) -> dict[str, Any]:
    target = file or path()
    data = defaults()
    try:
        with open(target, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        return data
    for part in ("good", "drop"):
        if isinstance(saved.get(part), dict):
            data[part].update({k: v for k, v in saved[part].items() if k in ("enabled", "auto", "values")})
            data[part]["values"] = clean(data[part].get("values") or {})
    return data


def clean(values: Any) -> dict[str, Any]:
    """Проверить и привести значения формы: числа, да/нет, списки; пустое — выкинуть."""
    if not isinstance(values, dict):
        raise ValueError("критерии: нужен объект")
    out: dict[str, Any] = {}
    for f in FIELDS:
        if f.kind == "range":
            for side in ("min", "max"):
                raw = values.get(f"{f.key}_{side}")
                if raw in (None, ""):
                    continue
                try:
                    num = float(str(raw).replace(",", "."))
                except ValueError:
                    raise ValueError(f"{f.label}, {'от' if side == 'min' else 'до'}: нужно число") from None
                out[f"{f.key}_{side}"] = num
            lo, hi = out.get(f"{f.key}_min"), out.get(f"{f.key}_max")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"{f.label}: «от» больше «до»")
        elif f.kind == "flag":
            raw = values.get(f.key)
            if raw in ("yes", "no"):
                out[f.key] = raw
            elif raw not in (None, "", "any"):
                raise ValueError(f"{f.label}: да / нет / любое")
        elif f.kind == "values":
            raw = values.get(f.key) or {}
            if not isinstance(raw, dict):
                raise ValueError(f"{f.label}: нужен объект «признак → список значений»")
            from .search import FILTER_ATTRS

            got = {a: [str(v) for v in vals] for a, vals in raw.items()
                   if a in FILTER_ATTRS and isinstance(vals, list) and vals}
            if got:
                out[f.key] = got
        elif f.kind == "domains":
            for side in ("include", "exclude"):
                raw = values.get(f"domains_{side}")
                items = raw.splitlines() if isinstance(raw, str) else raw or []
                items = sorted({_domain(x) for x in items if _domain(x)})
                if items:
                    out[f"domains_{side}"] = items
    return out


def _domain(text: Any) -> str:
    from urllib.parse import urlsplit

    t = str(text or "").strip().lower()
    if not t or t.startswith("#"):
        return ""
    host = urlsplit(t if "//" in t else f"//{t}").hostname or ""
    return host[4:] if host.startswith("www.") else host


def save(data: dict[str, Any], file: Optional[str] = None) -> dict[str, Any]:
    """Записать критерии; ``data["reset"]`` — вернуть: годные как правила анализа, удаление выключено и пусто."""
    out = defaults()
    if data.get("reset"):
        data = out
    for part in ("good", "drop"):
        src = data.get(part) or {}
        out[part]["enabled"] = bool(src.get("enabled"))
        if part == "drop":
            out[part]["auto"] = bool(src.get("auto"))
        out[part]["values"] = clean(src.get("values") or {})
    target = file or path()
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    tmp = f"{target}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, target)
    return out


def key(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def custom_good(file: Optional[str] = None) -> bool:
    """Годные — по критериям владельца (а не по правилам анализа)."""
    return bool(load(file)["good"]["enabled"])


# --- сколько годных: одно число для шапки, «Сейчас», значка «Найдено» и вкладки «Лица» ---------------


def good_count_sql(custom: Optional[bool] = None, *, file: Optional[str] = None) -> str:
    """SQL → одна строка ``(good, pending)``: годные — ровно как «Лица → Годные» по умолчанию
    (``search._inner_sql``, ``st = 'good'``), но без тяжёлых соединений — шапка спрашивает часто.

    ``pending`` — лица, у которых поворот ещё не посчитан, а задание анализа ждёт: «Лица» их не
    показывают (ни годными, ни отклонёнными); раньше шапка считала их годными — числа не сходились,
    особенно когда сбор шёл без анализа в фоне и анализ доделывал очередь позже.
    """
    custom = custom_good(file) if custom is None else custom
    pending = ("f.reject_reason IS NULL AND d.face_id IS NULL AND EXISTS (SELECT 1 FROM analysis_jobs j "
               "WHERE j.sha256 = f.sha256 AND j.stage IN ('pose', 'attributes') "
               "AND j.status NOT IN ('done', 'skipped', 'failed'))")
    # критерии владельца: годно по вердикту; без вердикта (ещё не пересчитан) — по правилам анализа
    good = "(fv.good = 1 OR (fv.good IS NULL AND f.reject_reason IS NULL))" if custom else "f.reject_reason IS NULL"
    verdicts = "LEFT JOIN face_verdicts fv ON fv.face_id = f.face_id" if custom else ""
    return (f"SELECT COALESCE(SUM(CASE WHEN {pending} THEN 0 WHEN {good} THEN 1 ELSE 0 END), 0) AS good, "
            f"COALESCE(SUM(CASE WHEN {pending} THEN 1 ELSE 0 END), 0) AS pending "
            "FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 AND a.status != 'rejected' "
            f"LEFT JOIN face_pose_decision d ON d.face_id = f.face_id {verdicts} "
            "WHERE f.face_id NOT IN (SELECT face_id FROM excluded_faces)")


# --- замеры лиц -----------------------------------------------------------------------------------


def features(db: Any, cfg: Any, *, collector_path: Optional[str] = None, need: frozenset[str] = frozenset()
             ) -> list[dict[str, Any]]:
    """Замеры каждого лица (кроме лиц на отбракованных целиком картинках) — из того же запроса, что «Лица»."""
    from . import search
    from .quality import blur_degree

    joined = search._attach(db, collector_path)  # noqa: SLF001 — тот же запрос, что у «Лиц»
    inner, params = search._inner_sql(cfg, joined, base=True)  # noqa: SLF001
    rows = [dict(r) for r in db.query_all(
        f"SELECT b.*, a.width AS photo_w, a.height AS photo_h FROM ({inner}) b "
        "JOIN analysis_images a ON a.sha256 = b.sha256", params)]
    by_id = {r["face_id"]: r for r in rows}
    attrs = (*search.FILTER_ATTRS, "vis_total", "skin_ita")
    ids = list(by_id)
    for start in range(0, len(ids), 900):
        part = ids[start:start + 900]
        for r in db.query_all(
                f"SELECT face_id, attribute, value, value_num FROM effective_attributes WHERE face_id IN "
                f"({', '.join('?' * len(part))}) AND attribute IN ({', '.join('?' * len(attrs))})", (*part, *attrs)):
            by_id[r["face_id"]].setdefault("_attrs", {})[r["attribute"]] = (
                r["value"] if r["value"] is not None else r["value_num"])
    for r in rows:
        got = r.get("_attrs") or {}
        r["box"] = min(float(r["w"] or 0), float(r["h"] or 0))
        r["blur"] = blur_degree(r.get("sharpness"))
        r["visibility"] = _num(got.get("vis_total"))
        r["ita"] = _num(got.get("skin_ita"))
        r["face_h"] = r.get("size_px")
        r["sharp"] = r.get("sharp_px")
        # решение фильтра «анфас»: ваша метка сильнее; поворота нет — не посчитано
        manual = r.get("manual_pose")
        r["pose_keep"] = (True if manual == "frontal" else False if manual in search._MANUAL_NOT_FRONTAL  # noqa: SLF001
                          else None if r.get("pose_decision") is None else r.get("pose_decision") == "keep")
        r["frame"] = r.get("frame_px")
        # «лучший кадр человека»: лицо без персоны (не кластеризовано) — не посчитано
        r["best"] = bool(r.get("is_best")) if r.get("person_id") is not None else None
        for axis in ("yaw", "pitch", "roll"):
            r[axis] = abs(float(r[axis])) if r.get(axis) is not None else None
        r["attrs"] = {a: str(v) for a, v in got.items() if a in search.FILTER_ATTRS and v is not None}
        if r.get("age_grp") is not None:
            r["attrs"]["age_group"] = str(r["age_grp"])
    if _NEED_LIVE in need or _NEED_PASSPORT in need:
        from . import strict
        from .passport import face_verdict

        modelled = {int(x["face_id"]) for x in db.query_all("SELECT DISTINCT face_id FROM face_attribute_predictions")}
        for r in rows:
            if int(r["face_id"]) not in modelled:
                continue  # модели лицо не смотрели — замера нет
            if _NEED_LIVE in need:
                r["not_live"] = strict.not_live_score(db, int(r["face_id"]))
            if _NEED_PASSPORT in need:
                verdict = face_verdict(db, int(r["face_id"]))
                r["passport"] = (not verdict.hard) if verdict.assessed else None
    return rows


def _num(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def needs(*profiles: dict[str, Any]) -> frozenset[str]:
    keys = {k.rsplit("_", 1)[0] if k.endswith(("_min", "_max")) else k for p in profiles for k in p}
    return frozenset(k for k in (_NEED_LIVE, _NEED_PASSPORT) if k in keys)


# --- проверка -------------------------------------------------------------------------------------


def _fmt(v: float) -> str:
    return f"{v:g}"


def check(values: dict[str, Any], face: dict[str, Any]) -> tuple[list[str], list[str]]:
    """→ (что не прошло, чего не посчитано) по заполненным критериям ``values``."""
    failed: list[str] = []
    unknown: list[str] = []
    for f in FIELDS:
        if f.kind == "range":
            lo, hi = values.get(f"{f.key}_min"), values.get(f"{f.key}_max")
            if lo is None and hi is None:
                continue
            got = face.get(f.key)
            if got is None:
                unknown.append(f.label.lower())
                continue
            got = float(got)
            unit = "°" if f.unit == "°" else f" {f.unit}" if f.unit in ("px", "%", "лет") else ""
            if lo is not None and got < lo:
                failed.append(f"{f.label.lower()} {_fmt(round(got, 2))}{unit} — нужно от {_fmt(lo)}")
            elif hi is not None and got > hi:
                failed.append(f"{f.label.lower()} {_fmt(round(got, 2))}{unit} — нужно до {_fmt(hi)}")
        elif f.kind == "flag":
            want = values.get(f.key)
            if want is None:
                continue
            got = face.get(f.key)
            if got is None:
                unknown.append(f.label.lower())
            elif bool(got) != (want == "yes"):
                failed.append(f"{f.label.lower()}: {'да' if got else 'нет'}")
        elif f.kind == "values":
            for attr, allowed in (values.get(f.key) or {}).items():
                got = (face.get("attrs") or {}).get(attr)
                if got is None:
                    unknown.append(attr)
                elif got not in allowed:
                    failed.append(f"{attr}: {got}")
        elif f.kind == "domains":
            dom = _domain(face.get("domain"))
            inc, exc = values.get("domains_include"), values.get("domains_exclude")
            if inc and not any(dom == d or dom.endswith("." + d) for d in inc):
                failed.append(f"сайт {dom or '?'} — не из списка")
            if exc and any(dom == d or dom.endswith("." + d) for d in exc):
                failed.append(f"сайт {dom} — в исключённых")
    return failed, unknown


def good_verdict(values: dict[str, Any], face: dict[str, Any]) -> tuple[bool, Optional[str]]:
    reason = face.get("reject_reason")
    if face.get("user_dropped"):
        return False, "вы убрали: не выгружать"
    if face.get("selection") == "reject":
        return False, "вы подтвердили отказ"
    if reason in HARD and not (face.get("selection") == "accept" and reason not in ("duplicate", "source_deleted",
                                                                                    "manual_removed")):
        return False, None  # прежняя причина остаётся причиной
    if face.get("selection") == "accept":
        return True, None
    failed, unknown = check(values, face)
    if unknown:
        failed.append("не посчитано: " + ", ".join(unknown))
    return (not failed), ("; ".join(failed) or None)


def drop_match(values: dict[str, Any], face: dict[str, Any]) -> bool:
    """Лицо подходит под удаление: заполнен хоть один критерий, все заполненные выполнены, всё посчитано."""
    if not values:
        return False
    failed, unknown = check(values, face)
    return not failed and not unknown


# --- пересчёт ------------------------------------------------------------------------------------


def fingerprint(db: Any) -> str:
    """Отпечаток данных, от которых зависят вердикты: лица и причины, замеры, позы, ваши метки, дубли,
    персоны и лучшие кадры (``decisions_fingerprint``)."""
    parts = []
    for sql in ("SELECT COUNT(*) AS a, MAX(face_id) AS b, SUM(LENGTH(COALESCE(reject_reason, ''))) AS c, "
                "SUM(COALESCE(frame_height_px, 0)) AS d FROM faces",
                "SELECT MAX(computed_at) AS a, COUNT(*) AS b FROM face_attribute_predictions",
                "SELECT MAX(computed_at) AS a, COUNT(*) AS b FROM face_pose_decision",
                "SELECT MAX(created_at) AS a, COUNT(*) AS b FROM manual_labels",
                "SELECT COUNT(*) AS a FROM excluded_faces",
                "SELECT COUNT(*) AS a, SUM(LENGTH(status)) AS b FROM analysis_images"):
        try:
            row = db.query_one(sql)
            parts.append("|".join(str(row[k]) for k in row.keys()))
        except Exception:  # noqa: BLE001 — таблицы нет в старой базе
            parts.append("-")
    parts.append(decisions_fingerprint(db))
    return hashlib.sha256("#".join(parts).encode()).hexdigest()[:12]


# решения о дублях и личности: таблицы только дописываются (прежняя строка — superseded_by), поэтому
# число строк и наибольший id меняются при каждом решении, в том числе при «Сделать лучшим», где число
# скрытых лиц остаётся прежним (скрытые меняются местами)
_DECISION_SQL = (
    "SELECT COUNT(*) AS a, MAX(id) AS b FROM face_dup_face_decisions",
    "SELECT COUNT(*) AS a, MAX(id) AS b FROM face_dup_decisions",
    "SELECT COUNT(*) AS a, MAX(id) AS b FROM manual_best_face",
    "SELECT COUNT(*) AS a, MAX(id) AS b FROM manual_face_constraints",
    "SELECT COUNT(*) AS a, MAX(id) AS b FROM manual_person_assignments",
    # кто в какой персоне и кто лучший кадр (перекластеризация, перенос, объединение)
    "SELECT COUNT(*) AS a, SUM(face_id * person_id) AS b, SUM(is_best * face_id) AS c FROM face_person",
    # какие именно лица скрыты, а не только сколько
    "SELECT SUM(face_id) AS a, SUM(face_id * face_id % 1000003) AS b FROM excluded_faces",
)


def decisions_fingerprint(db: Any) -> str:
    """Отпечаток ручных решений о дублях и личности, персон и лучших кадров (для пересчёта вердиктов).

    Если в ``face_groups`` есть общий ``manual_decisions_fingerprint`` — он тоже входит в отпечаток."""
    parts = []
    for sql in _DECISION_SQL:
        try:
            row = db.query_one(sql)
            parts.append("|".join(str(row[k]) for k in row.keys()))
        except Exception:  # noqa: BLE001 — таблицы нет в старой базе
            parts.append("-")
    try:
        from . import face_groups

        shared = getattr(face_groups, "manual_decisions_fingerprint", None)
        if shared is not None:
            parts.append(str(shared(db)))
    except Exception:  # noqa: BLE001 — общий отпечаток необязателен
        pass
    return hashlib.sha256("#".join(parts).encode()).hexdigest()[:12]


def stamp(db: Any, data: dict[str, Any]) -> str:
    return f"{key(data)}:{fingerprint(db)}"


def recompute(db: Any, cfg: Any, *, collector_path: Optional[str] = None, file: Optional[str] = None,
              now: Optional[float] = None, force: bool = False) -> dict[str, Any]:
    """Вердикты всех лиц по нынешним критериям → ``face_verdicts`` (целиком, одной транзакцией).

    Ни критерии, ни данные не менялись с прошлого раза — ничего не делает (проход анализа в фоне частый)."""
    data = load(file)
    mark = stamp(db, data)
    if not force:
        row = db.query_one("SELECT criteria_key FROM face_verdicts LIMIT 1")
        if row is not None and row["criteria_key"] == mark:
            return {"skipped": True}
    good_on, drop_on = data["good"]["enabled"], data["drop"]["enabled"] and bool(data["drop"]["values"])
    started = time.monotonic()
    rows = features(db, cfg, collector_path=collector_path,
                    need=needs(data["good"]["values"] if good_on else {}, data["drop"]["values"] if drop_on else {}))
    ckey = mark
    now = time.time() if now is None else now
    out = {"faces": len(rows), "good": 0, "drop_faces": 0}
    values = []
    for face in rows:
        good, why = good_verdict(data["good"]["values"], face) if good_on else (face.get("st") == "good", None)
        dropping = drop_on and drop_match(data["drop"]["values"], face)
        out["good"] += int(good)
        out["drop_faces"] += int(dropping)
        values.append((int(face["face_id"]), int(good), why, int(dropping), ckey, now))
    with db.transaction():
        db.execute("DELETE FROM face_verdicts")
        for i in range(0, len(values), 500):
            for v in values[i:i + 500]:
                db.execute("INSERT INTO face_verdicts (face_id, good, why, drop_match, criteria_key, computed_at) "
                           "VALUES (?, ?, ?, ?, ?, ?)", v)
    out["seconds"] = round(time.monotonic() - started, 2)
    return out


def stale(db: Any, file: Optional[str] = None) -> bool:
    row = db.query_one("SELECT criteria_key FROM face_verdicts LIMIT 1")
    return row is None or row["criteria_key"] != stamp(db, load(file))


def refresh_if_stale(db: Any, cfg: Any = None, *, collector_path: Optional[str] = None,
                     file: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Вердикты устарели (поменялись критерии, замеры, решения о дублях или лучший кадр) — пересчитать сейчас.

    Для выгрузки и ручных решений в дашборде: не ждать следующего прохода анализа. ``db`` — на запись.
    Вернуть сводку пересчёта или None, если пересчитывать было нечего."""
    try:
        if not stale(db, file):
            return None
    except Exception:  # noqa: BLE001 — таблицы вердиктов нет (старая база): пересчёт её не создаст
        return None
    if cfg is None:
        from .config import load_config

        cfg = load_config(warn=lambda _m: None)
    return recompute(db, cfg, collector_path=collector_path, file=file)


_refresh_lock = threading.Lock()
_refresh_state = {"running": False, "again": False}


def refresh_soon(analysis_path: str, collector_path: Optional[str] = None) -> Optional[threading.Thread]:
    """Пересчитать устаревшие вердикты в фоне (после ручного решения в дашборде: ответ — сразу, вердикты —
    через секунду-две). Несколько решений подряд сливаются в один-два пересчёта. Вернуть поток (или None,
    если пересчёт уже идёт — он повторится по его окончании)."""
    with _refresh_lock:
        if _refresh_state["running"]:
            _refresh_state["again"] = True
            return None
        _refresh_state["running"] = True

    def run() -> None:
        from ..db.connection import Database

        while True:
            try:
                db = Database(analysis_path)
                try:
                    refresh_if_stale(db, collector_path=collector_path)
                finally:
                    db.close()
            except Exception:  # noqa: BLE001 — не вышло сейчас: пересчитает проход анализа или выгрузка
                pass
            with _refresh_lock:
                if not _refresh_state["again"]:
                    _refresh_state["running"] = False
                    return
                _refresh_state["again"] = False

    thread = threading.Thread(target=run, name="criteria-refresh", daemon=True)
    thread.start()
    return thread


def accepted_definition(file: Optional[str] = None) -> dict[str, Any]:
    """Что значит «годно» (столбец ``accepted`` выгрузки): критерии владельца, если включены, иначе правила анализа."""
    data = load(file)
    if data["good"]["enabled"]:
        return {"source": "criteria", "criteria_key": key(data), "values": data["good"]["values"],
                "text": "вердикт «Критериев годных» владельца (face_verdicts.good = 1) и лицо не скрыто дублем"}
    return {"source": "analysis_rules", "criteria_key": None, "values": {},
            "text": "reject_reason IS NULL (правила анализа) и лицо не скрыто дублем"}


# --- удаление из базы ----------------------------------------------------------------------------


_PROTECTED = """
    EXISTS (SELECT 1 FROM faces g WHERE g.sha256 = a.sha256 AND EXISTS (
            SELECT 1 FROM manual_labels l WHERE l.face_id = g.face_id AND l.superseded_by IS NULL))
"""


def drop_candidates(db: Any, collector_path: Optional[str] = None) -> list[str]:
    """sha256 снимков, у которых каждое настоящее лицо подходит под «Удаление из базы».

    Не трогаются: снимки с вашими метками / решениями, возвращённые из карантина (keep_no_face)."""
    from .photo_base import KEEP_KEY
    from .quality import NOT_REAL_FACES

    false = sorted(NOT_REAL_FACES)
    rows = db.query_all(
        f"""
        SELECT a.sha256 FROM analysis_images a
         WHERE a.status != 'rejected'
           AND EXISTS (SELECT 1 FROM faces f WHERE f.sha256 = a.sha256
                        AND COALESCE(f.reject_reason, '') NOT IN ({', '.join('?' * len(false))}))
           AND NOT EXISTS (SELECT 1 FROM faces f LEFT JOIN face_verdicts v ON v.face_id = f.face_id
                            WHERE f.sha256 = a.sha256
                              AND COALESCE(f.reject_reason, '') NOT IN ({', '.join('?' * len(false))})
                              AND COALESCE(v.drop_match, 0) = 0)
           AND NOT {_PROTECTED}
         ORDER BY a.sha256""", (*false, *false))
    shas = [r["sha256"] for r in rows]
    if shas and collector_path and os.path.isfile(collector_path):
        from ..db.connection import Database

        cdb = Database(collector_path, read_only=True)
        try:
            kept = set()
            for i in range(0, len(shas), 900):
                part = shas[i:i + 900]
                kept |= {r["sha256"] for r in cdb.query_all(
                    f"SELECT sha256 FROM images WHERE sha256 IN ({', '.join('?' * len(part))}) "
                    f"AND json_extract(metadata_json, '$.{KEEP_KEY}') IS NOT NULL", part)}
        finally:
            cdb.close()
        shas = [s for s in shas if s not in kept]
    return shas


def drop_now(db: Any, collector_path: str, *, data_dir: str, now: Optional[float] = None,
             log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Снимки под «Удаление из базы» — в карантин ``collector/deleted/<время>-criteria/`` (вернуть можно)."""
    from ..activity import log as activity_log
    from .photo_base import quarantine_photos

    data = load()
    if not data["drop"]["values"]:
        return {"photos": 0, "files": 0, "deleted": 0, "note": "критерии удаления не заполнены — не удаляю ничего"}
    shas = drop_candidates(db, collector_path)
    if not shas:
        return {"photos": 0, "files": 0, "deleted": 0}
    res = quarantine_photos(collector_path, shas, data_dir=data_dir, now=time.time() if now is None else now,
                            tag="criteria", reason="удалено по «Удаление из базы» (критерии владельца)")
    if res.get("photos"):
        where = res.get("quarantine") or ""
        log(f"[+] удаление из базы по критериям: {res['photos']} снимков → карантин {where}; вернуть: "
            f"python -m scraper restore-deleted \"{where}\"")
        activity_log("photos_criteria_deleted", where, f"снимков {res['photos']}, файлов {res['files']}", level="warn")
    return res


def view(db: Optional[Any], collector_path: Optional[str] = None) -> dict[str, Any]:
    """Для «Управления»: поля, сохранённые значения, сколько годных и сколько снимков ушло бы."""
    from .search import FILTER_ATTRS
    from .taxonomy import ATTRIBUTE_LABELS, value_labels

    data = load()
    out: dict[str, Any] = {
        "fields": [f.__dict__ for f in FIELDS], "path": path(), **data,
        "attrs": [{"name": a, "label": ATTRIBUTE_LABELS.get(a, a), "values": value_labels(a)} for a in FILTER_ATTRS],
    }
    if db is not None:
        try:
            row = db.query_one("SELECT COUNT(*) AS n, SUM(good) AS good, SUM(drop_match) AS d, MAX(criteria_key) AS k "
                               "FROM face_verdicts")
            out["stats"] = {"faces": int(row["n"] or 0), "good": int(row["good"] or 0),
                            "drop_faces": int(row["d"] or 0), "fresh": row["k"] == stamp(db, data),
                            "drop_photos": len(drop_candidates(db, collector_path)) if data["drop"]["values"] else 0}
        except Exception:  # noqa: BLE001 — таблицы ещё нет (анализ не запускался)
            out["stats"] = None
    return out


__all__ = ["FIELDS", "load", "save", "defaults", "custom_good", "good_count_sql", "recompute", "drop_candidates", "drop_now", "view",
           "good_verdict", "drop_match", "check", "CRITERIA_REASON", "RELAXED", "HARD", "stale", "refresh_if_stale",
           "fingerprint", "decisions_fingerprint", "accepted_definition", "refresh_soon"]
