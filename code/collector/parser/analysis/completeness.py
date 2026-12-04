"""Проверка полноты расчёта (D-069): у каждого фото посчитаны все параметры текущей версией.

``audit(db, cfg)`` — дешёвые запросы к analysis.sqlite (без загрузки моделей) по каждому этапу и
параметру: сколько фото / лиц ещё не посчитаны или посчитаны прежней версией кода, модели или
настроек. Выбор «что досчитать» — те же функции, которыми его делает сам анализ
(``multimodel.missing_model_answers``, ``pose.store.faces_missing_pose``,
``calibration.stale_ensemble_faces``, ``cluster.persons_on_other_model`` / ``plan_best_shots``,
``face_groups.plan``, ``face_dups.pair_search_backlog``…): проверка и конвейер не расходятся.

Версии моделей не узнать без их загрузки (в версии — хэши подсказок, параметры обёрток), поэтому
проход анализа записывает в ``analysis_state`` (ключ ``manifest``), какими моделями он шёл, и
отпечаток (``fingerprint``) кода анализа, весов, библиотек, файлов выбора (``configs/``) и
настроек. Отпечаток сейчас другой, чем у последнего полного прохода, — пункт «сверка»: полный
проход загрузит модели и сам найдёт, что пересчитать (новые версии ответов, пороги, правила).

Каждый пункт — ``Item``: сколько, единица, с какого этапа анализ его досчитывает (``stage``) и
вид: ``todo`` — досчитает обычный проход; ``unable`` — не удаётся (попытки задания кончились,
модель не загружается): показывается отдельно, с причиной.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from ..db.connection import Database
from .jobs import JOB_STAGES

STAGE_ORDER = (*JOB_STAGES, "best")  # порядок этапов анализа (как pipeline.ALL_STAGES)
ALL = "all"  # пункт досчитывает только полный проход
STATE_KEY = "manifest"

# этапы → названия по-русски (для таблицы)
STAGE_TITLES = {"video": "разбор видео", "prefilter": "регистрация и почти-дубли", "detect": "поиск лиц",
                "pose": "поворот головы", "attributes": "признаки моделей", "quality": "качество",
                "embed": "векторы лиц", "cluster": "персоны", "best": "лучший кадр"}

# модули пакета анализа, не влияющие на результат (команды, замеры, выгрузки, сама проверка):
# их правка не повод для полной сверки
_CODE_SKIP = frozenset({"cli.py", "__main__.py", "completeness.py", "completeness_schedule.py", "export.py",
                        "export_zip.py", "samples.py", "datasets.py", "explain.py"})
_CODE_SKIP_SUFFIX = ("_bench.py", "_report.py", "_explain.py")
_CODE_EXT = (".py", ".json", ".yaml", ".yml", ".txt")
# настройки, не влияющие на посчитанное (очередь, выгрузка, расписание, дообучение)
_SETTINGS_SKIP = frozenset({
    "completeness_check_minutes", "completeness_retry_hours", "batch_size", "max_attempts", "retry_base_seconds",
    "retry_max_seconds", "lease_seconds", "export_jpeg_quality", "cutout_min_share", "face_crop_margin",
    "auto_calibrate", "auto_calibrate_every", "probe_auto", "probe_auto_min_new_labels",
    "probe_auto_min_interval_minutes", "probe_auto_time_budget_seconds", "pose_tolerance",
    "auto_delete_no_face",
    # ключ и адрес сервиса фона: ключ не должен попадать открытым текстом в analysis_state (и в её копии),
    # а тот же движок на другом адресе даёт тот же результат (ревью 4.12)
    "face_bg_service_key", "face_bg_service"})
# секреты, которые прежние версии успели записать в отпечаток (``scrub_secrets`` убирает их из базы)
_SECRET_SETTINGS = ("face_bg_service_key",)
# библиотеки, от которых зависят версии ответов (OpenCV — в версии SFace/YuNet, open_clip — CLIP…)
_LIBS = ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "onnxruntime", "numpy", "torch",
         "open_clip_torch", "mediapipe", "facenet-pytorch", "timm", "insightface")
# файлы выбора по открытым наборам, заданные окружением (тесты, своя папка configs)
_SELECTION_ENV = ("PHOTO_PARSER_AGE_GENDER", "PHOTO_PARSER_DEMOGRAPHICS", "PHOTO_PARSER_POSE_SELECTED",
                  "PHOTO_PARSER_ATTRIBUTE_WEIGHTS", "PHOTO_PARSER_IDENTITY_THRESHOLDS",
                  "PHOTO_PARSER_QUALITY_THRESHOLDS")


@dataclass
class Item:
    key: str
    title: str
    count: int
    stage: str  # с какого этапа анализ досчитывает пункт (ALL — только полный проход)
    unit: str = "фото"
    detail: str = ""
    kind: str = "todo"  # todo — досчитает проход; unable — не удаётся посчитать (причина в detail)
    retry_due: int = 0  # unable: сколько из них пора попробовать снова (задания с кончившимися попытками)


@dataclass
class Report:
    at: float
    seconds: float = 0.0
    items: list[Item] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def get(self, key: str) -> Optional[Item]:
        return next((i for i in self.items if i.key == key), None)

    @property
    def todo(self) -> list[Item]:
        return [i for i in self.items if i.kind == "todo" and i.count > 0]

    @property
    def unable(self) -> list[Item]:
        return [i for i in self.items if i.kind == "unable" and i.count > 0]

    @property
    def complete(self) -> bool:
        return not self.todo and not self.unable and not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {"at": self.at, "seconds": round(self.seconds, 3), "items": [asdict(i) for i in self.items],
                "errors": list(self.errors), "complete": self.complete}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Report":
        return cls(at=float(data.get("at") or 0), seconds=float(data.get("seconds") or 0),
                   items=[Item(**i) for i in data.get("items") or []], errors=list(data.get("errors") or []))


# --- что посчитал последний проход (пишет только процесс анализа) -------------------------------


def read_manifest(db: Database) -> dict[str, Any]:
    try:
        row = db.query_one("SELECT value_json FROM analysis_state WHERE key = ?", (STATE_KEY,))
    except Exception:  # noqa: BLE001 — база до миграции 022
        return {}
    try:
        return json.loads(row["value_json"]) if row else {}
    except ValueError:
        return {}


def scrub_secrets(db: Database, now: float) -> bool:
    """Убрать из записи прохода секреты, записанные прежними версиями (ключ сервиса фона). Вернуть, было ли что.

    Без своей транзакции не вызывать посреди чужой; повтор ничего не меняет."""
    data = read_manifest(db)
    settings = (data.get("fingerprint") or {}).get("settings") or {}
    found = [k for k in _SECRET_SETTINGS if k in settings]
    if not found:
        return False
    for k in found:
        settings.pop(k, None)
    db.execute("UPDATE analysis_state SET value_json = ?, updated_at = ? WHERE key = ?",
               (json.dumps(data, ensure_ascii=False, sort_keys=True), now, STATE_KEY))
    return True


def write_manifest(db: Database, changes: dict[str, Any], now: float) -> dict[str, Any]:
    """Обновить разделы записи прохода (без своей транзакции не вызывать посреди чужой)."""
    data = read_manifest(db)
    data.update(changes)
    db.execute("INSERT INTO analysis_state (key, value_json, updated_at) VALUES (?, ?, ?) "
               "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
               (STATE_KEY, json.dumps(data, ensure_ascii=False, sort_keys=True), now))
    return data


# --- отпечаток кода, весов, библиотек и настроек ------------------------------------------------

_FILE_CACHE: dict[str, tuple[tuple[int, int], str]] = {}


def _file_digest(path: str) -> str:
    try:
        st = os.stat(path)
    except OSError:
        return "absent"
    key = (st.st_size, st.st_mtime_ns)
    cached = _FILE_CACHE.get(path)
    if cached and cached[0] == key:
        return cached[1]
    try:
        with open(path, "rb") as fh:
            digest = hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return "absent"
    _FILE_CACHE[path] = (key, digest)
    return digest


def code_digest() -> str:
    """Хэш исходников пакета анализа (кроме команд, замеров и выгрузок)."""
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(files):
            if not name.endswith(_CODE_EXT) or name in _CODE_SKIP or name.endswith(_CODE_SKIP_SUFFIX):
                continue
            path = os.path.join(base, name)
            h.update(os.path.relpath(path, root).encode())
            h.update(_file_digest(path).encode())
    return h.hexdigest()[:16]


def configs_digest() -> dict[str, str]:
    """Файлы выбора по открытым наборам (``configs/``, пороги, правила возраста/пола, позы…)."""
    from .config import project_root

    out: dict[str, str] = {}
    root = os.path.join(project_root(), "configs")
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(dirs)
        for name in sorted(files):
            path = os.path.join(base, name)
            out[os.path.relpath(path, root)] = _file_digest(path)
    for var in _SELECTION_ENV:
        if os.environ.get(var):
            out[f"${var}"] = _file_digest(os.environ[var])
    return out


def weights_digest(cfg: Any) -> dict[str, str]:
    """Веса моделей профиля: размер и время файла (докачали / заменили — сверка)."""
    from . import models
    from .zoo import registry as zoo

    out: dict[str, str] = {}
    try:
        names = zoo.select(cfg.profile, enable=cfg.enable_models, disable=cfg.disable_models)
    except ValueError:
        return {"profile": f"неизвестный профиль {cfg.profile!r}"}
    for name in names:
        entry = zoo.ZOO.get(name)
        for weight in entry.weights if entry is not None else ():
            try:
                st = os.stat(models.model_path(weight))
                out[weight] = f"{st.st_size}:{st.st_mtime_ns}"
            except (OSError, KeyError):
                out[weight] = "absent"
    return out


def libs_digest() -> dict[str, str]:
    from importlib import metadata

    out: dict[str, str] = {}
    for name in _LIBS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def settings_digest(cfg: Any) -> dict[str, Any]:
    return {k: v for k, v in sorted(cfg.to_dict().items()) if k not in _SETTINGS_SKIP}


def fingerprint(cfg: Any) -> dict[str, Any]:
    """Всё, от чего зависят ответы анализа, кроме данных: код, веса, библиотеки, выбор, настройки."""
    return {"code": code_digest(), "configs": configs_digest(), "weights": weights_digest(cfg),
            "libs": libs_digest(), "settings": json.loads(json.dumps(settings_digest(cfg), default=str))}


def fingerprint_changes(old: Optional[dict[str, Any]], new: dict[str, Any]) -> list[str]:
    """Что поменялось с отпечатка последнего полного прохода — словами."""
    if not old:
        return ["полного прохода с записью версий ещё не было"]
    out: list[str] = []
    if old.get("code") != new.get("code"):
        out.append("код анализа")
    for part, title in (("configs", "файлы выбора"), ("weights", "веса"), ("libs", "библиотеки"),
                        ("settings", "настройки")):
        a, b = old.get(part) or {}, new.get(part) or {}
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if changed:
            shown = ", ".join(changed[:6]) + (f" и ещё {len(changed) - 6}" if len(changed) > 6 else "")
            out.append(f"{title}: {shown}")
    return out


# --- проверка ------------------------------------------------------------------------------------


def _scalar(db: Database, sql: str, params: tuple = ()) -> int:
    row = db.query_one(sql, params)
    return int(row[0] or 0) if row else 0


def eligible_without_person(db: Database, model: str) -> list[tuple[int, str]]:
    """Годные для персон лица с вектором модели личности, но без персоны: (face_id, sha256).

    Так оставалось лицо, ставшее годным после кластеризации снимка (снижен порог, «всё же годное»):
    этап персон по снимку уже выполнен. Проход анализа ставит такие снимки на этап персон заново."""
    from .quality import CLUSTER_EXCLUDED

    excluded = sorted(CLUSTER_EXCLUDED)
    rows = db.query_all(
        f"SELECT f.face_id, f.sha256 FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
        f"WHERE a.status != 'rejected' AND a.near_dup_of IS NULL "
        f"AND (f.reject_reason IS NULL OR f.reject_reason NOT IN ({','.join('?' * len(excluded))})) "
        f"AND NOT EXISTS (SELECT 1 FROM face_person fp WHERE fp.face_id = f.face_id) "
        f"AND EXISTS (SELECT 1 FROM face_embeddings e WHERE e.face_id = f.face_id AND e.model_name = ?)",
        (*excluded, model))
    return [(int(r["face_id"]), str(r["sha256"])) for r in rows]


def _plural_faces(faces: list[tuple[int, str]]) -> tuple[int, str]:
    images = len({sha for _, sha in faces})
    return images, f"лиц {len(faces)}" if faces else ""


def _sync_items(db: Database, collector_path: Optional[str]) -> list[Item]:
    """Новые фото и видео сбора, которых нет в анализе, и удалённые в сборе, ещё не убранные."""
    from .source import CollectorUnavailableError, iter_videos, open_collector_readonly, work_unit_shas

    if not collector_path:
        return []
    try:
        conn = open_collector_readonly(collector_path)
    except CollectorUnavailableError:
        return []
    try:
        shas = work_unit_shas(conn)
        videos = {sha for sha, _vid, _path in iter_videos(conn)}
    finally:
        conn.close()
    known = {str(r["sha256"]) for r in db.query_all("SELECT sha256 FROM analysis_images")}
    new = len(shas - known)
    # как Pipeline._sweep_deleted: в анализе есть, в сборе нет — лица выйдут из персон
    gone = sum(1 for r in db.query_all(
        "SELECT sha256 FROM analysis_images WHERE (reject_reason IS NULL OR reject_reason NOT IN "
        "('source_deleted', 'merged')) "  # merged: копия склеена с лучшей (D-076) — как в _sweep_deleted
        "AND source_kind != 'video_frame'") if str(r["sha256"]) not in shas)
    known_videos = {str(r["sha256"]) for r in db.query_all("SELECT sha256 FROM analysis_videos")}
    return [Item("sync", "Новые фото сбора ещё не в анализе", new + gone, "prefilter",
                 detail=f"удалены в сборе, ещё в персонах: {gone}" if gone else ""),
            Item("videos", "Новые видео сбора ещё не в анализе", len(videos - known_videos), "video",
                 unit="видео")]


def _job_items(db: Database, now: float, retry_hours: float) -> list[Item]:
    from .jobs import SKIP_NO_MODEL

    rows = db.query_all(
        "SELECT stage, status, (next_retry_at IS NOT NULL) AS will_retry, COUNT(*) AS n FROM analysis_jobs "
        "WHERE status != 'done' GROUP BY stage, status, will_retry")
    waiting: dict[str, int] = {}
    for r in rows:
        if r["status"] in ("pending", "in_progress") or (r["status"] == "failed" and int(r["will_retry"])):
            waiting[r["stage"]] = waiting.get(r["stage"], 0) + int(r["n"])
    items = [Item(f"jobs:{stage}", f"Ждут этапа «{STAGE_TITLES[stage]}»", waiting.get(stage, 0), stage)
             for stage in JOB_STAGES]
    # попытки кончились — анализ сам их больше не берёт; раз в retry_hours — ещё одна попытка
    due_before = now - retry_hours * 3600.0
    for stage in JOB_STAGES:
        failed = db.query_all(
            "SELECT substr(COALESCE(last_error, '?'), 1, 160) AS err, COUNT(*) AS n, "
            "SUM(updated_at < ?) AS due FROM analysis_jobs WHERE stage = ? AND status = 'failed' "
            "AND next_retry_at IS NULL GROUP BY err ORDER BY n DESC", (due_before, stage))
        if failed:
            total = sum(int(r["n"]) for r in failed)
            reasons = "; ".join(f"{r['err']} ({r['n']})" for r in failed[:3])
            items.append(Item(f"failed:{stage}", f"Не удаётся: этап «{STAGE_TITLES[stage]}» (попытки кончились)",
                              total, stage, detail=reasons, kind="unable",
                              retry_due=sum(int(r["due"] or 0) for r in failed)))
        skipped = db.query_all(
            "SELECT substr(COALESCE(last_error, '?'), 1, 160) AS err, COUNT(*) AS n FROM analysis_jobs "
            "WHERE stage = ? AND status = 'skipped' AND substr(last_error, 1, ?) = ? GROUP BY err ORDER BY n DESC",
            (stage, len(SKIP_NO_MODEL), SKIP_NO_MODEL))
        if skipped:
            items.append(Item(f"skipped:{stage}", f"Не удаётся: этап «{STAGE_TITLES[stage]}» — нет модели",
                              sum(int(r["n"]) for r in skipped), stage, kind="unable",
                              detail="; ".join(f"{r['err']} ({r['n']})" for r in skipped[:3])
                              + " — вернутся в очередь сами, когда модель появится"))
    return items


def audit(db: Database, cfg: Any = None, *, collector_path: Optional[str] = None,
          photos_dir: Optional[str] = None, pose_filter: Any = None, now: Optional[float] = None,
          retry_hours: Optional[float] = None, log: Callable[[str], None] = lambda _m: None) -> Report:
    """Проверить полноту расчёта по открытой (можно только на чтение) analysis.sqlite.

    ``collector_path`` — база сбора (новые фото); ``photos_dir`` — папки фото (кропы);
    ``pose_filter`` — фильтр позы, если не из настроек (тесты, ``--pose-backend``).
    """
    from .config import load_config

    cfg = cfg if cfg is not None else load_config(warn=log)
    started = time.monotonic()
    now = time.time() if now is None else float(now)
    retry_hours = float(retry_hours if retry_hours is not None else getattr(cfg, "completeness_retry_hours", 6.0))
    report = Report(at=now)
    manifest = read_manifest(db)

    def step(name: str, fn: Callable[[], list[Item]]) -> None:
        try:
            report.items.extend(fn())
        except Exception as exc:  # noqa: BLE001 — один пункт не мешает остальным
            report.errors.append(f"{name}: {type(exc).__name__}: {exc}")

    step("sync", lambda: _sync_items(db, collector_path))
    step("jobs", lambda: _job_items(db, now, retry_hours))

    from .quality import NOT_REAL_FACES

    tags_cache: list[Optional[dict[int, str]]] = []

    def tags() -> Optional[dict[int, str]]:
        if not tags_cache:
            from . import isolate

            tags_cache.append(isolate.face_tags(db.query_all, NOT_REAL_FACES)
                              if getattr(cfg, "face_isolate_models", True) else None)
        return tags_cache[0]

    def pose_items() -> list[Item]:
        if not cfg.pose_filter:
            return []
        from .pose import store as pose_store
        from .pose.runtime import PoseFilter

        flt = pose_filter or PoseFilter.from_config(cfg, log=lambda _m: None)
        faces = pose_store.faces_missing_pose(db, flt.version(), tags())
        images, detail = _plural_faces(faces)
        return [Item("pose", "Поворот головы не посчитан или посчитан прежним фильтром", images, "pose",
                     detail=detail),
                # пороги позы сменились: решения — по сохранённым ответам, модели не перезапускаются (F13)
                Item("pose_rules", "Решения о повороте головы по прежним порогам", pose_store.rules_stale(db, flt),
                     "pose", unit="лиц", detail="пересчёт по сохранённым ответам, без моделей")]

    def attribute_items() -> list[Item]:
        from . import multimodel

        versions: dict[str, str] = dict(manifest.get("attributes") or {})
        out: list[Item] = []
        if not versions and "attributes" not in manifest:
            out.append(Item("attributes", "Ответы моделей признаков", 0, "attributes",
                            detail="версии моделей запишет первый проход анализа"))
        missing = multimodel.missing_model_answers(db, versions, tags())
        for model in sorted(versions):
            images, detail = _plural_faces(missing[model])
            out.append(Item(f"attributes:{model}", f"Нет ответа модели {model} текущей версии", images,
                            "attributes", detail=f"{detail}; версия {versions[model]}" if detail else ""))
        for model, reason in sorted((manifest.get("attributes_skipped") or {}).items()):
            out.append(Item(f"model:{model}", f"Не удаётся: модель {model} не загружается", 1, "attributes",
                            unit="модель", detail=str(reason), kind="unable"))
        return out

    def ensemble_items() -> list[Item]:
        from . import multimodel
        from .calibration import stale_ensemble_faces

        stale = stale_ensemble_faces(db, multimodel.load_rules(db).version)
        return [Item("ensemble", "Ансамбль признаков посчитан по прежним правилам", len(stale), "attributes",
                     unit="лиц")]

    def alpha_items() -> list[Item]:
        from .decode import ALPHA_FILL_TAG

        unmeasured = _scalar(db, "SELECT COUNT(*) FROM analysis_images WHERE decoded = 1 AND alpha_share IS NULL")
        refill = _scalar(db, "SELECT COUNT(*) FROM analysis_images WHERE alpha_fill IS NOT NULL AND alpha_fill != ?",
                         (ALPHA_FILL_TAG,))
        return [Item("alpha", "Прозрачность не измерена или разобрано на прежней заливке", unmeasured + refill,
                     "attributes", detail=f"не измерено {unmeasured}, прежняя заливка {refill}"
                     if unmeasured + refill else "")]

    def embed_items() -> list[Item]:
        from . import multimodel

        names = list(manifest.get("embedders") or [])
        missing = multimodel.missing_embeddings(db, names)
        out = []
        for model in names:
            images, detail = _plural_faces(missing[model])
            out.append(Item(f"embed:{model}", f"Нет вектора лица модели {model}", images, "embed", detail=detail))
        for model, reason in sorted((manifest.get("embedders_skipped") or {}).items()):
            out.append(Item(f"model:{model}", f"Не удаётся: модель {model} не загружается", 1, "embed",
                            unit="модель", detail=str(reason), kind="unable"))
        wait = manifest.get("identity_wait") or {}
        if wait:
            # модель личности не загрузилась: лица ждут её (проход повторяет загрузку каждый раз)
            waiting = _scalar(db, "SELECT COUNT(DISTINCT sha256) FROM analysis_jobs WHERE stage IN ('embed', 'cluster') "
                                  "AND status IN ('pending', 'in_progress', 'failed')")
            since = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(wait.get("since") or now)))
            out.append(Item("identity_wait", f"Модель личности {wait.get('model')} не загрузилась — лица ждут её",
                            waiting, "embed", detail=f"с {since}: {wait.get('error') or ''}", kind="unable"))
        return out

    def person_items() -> list[Item]:
        from . import cluster

        loose = eligible_without_person(db, cfg.cluster_embedder)
        images, detail = _plural_faces(loose)
        return [Item("persons", f"Персоны собраны не моделью личности ({cfg.cluster_embedder})",
                     cluster.persons_on_other_model(db, cfg.cluster_embedder), "cluster", unit="персон"),
                Item("unclustered", "Годные лица без персоны", images, "cluster", detail=detail),
                # контракт F1 (cluster.membership_problems): негодное лицо осталось в персоне — проход убирает
                Item("ineligible_in_person", "Негодные лица в персонах",
                     cluster.membership_problems(db, cfg.cluster_embedder)["ineligible_in_persons"], "cluster",
                     unit="лиц"),
                Item("best", "Лучший кадр персоны не пересчитан", cluster.best_shots_stale(db), "best",
                     unit="персон")]

    def pair_items() -> list[Item]:
        from .face_dups import pair_search_backlog

        return [Item("pairs", "Лица без поиска пар «тот же человек»",
                     pair_search_backlog(db, cfg.cluster_embedder), "cluster", unit="лиц")]

    def group_items() -> list[Item]:
        from .face_groups import groups_stale

        from .face_groups import problems

        bad = problems(db)
        return [Item("groups", "Группы дублей и «один человек — одно лицо» устарели",
                     groups_stale(db, auto_remove=cfg.face_dup_auto_remove, one_per_person=cfg.person_one_face),
                     "best", unit="групп"),
                Item("groups_best", "Группы дублей без видимого лучшего кадра", len({b["group_key"] for b in bad}),
                     "best", unit="групп", detail="; ".join(f"группа {b['group_key']}: {b['problem']}"
                                                            for b in bad[:3]))]

    def folder_items() -> list[Item]:
        if not cfg.photos_folders or not photos_dir:
            return []
        if not os.path.isfile(os.path.join(photos_dir, "faces", ".manifest.json")):
            return []
        return [folders_stale(db, cfg, photos_dir), accepted_without_bg(cfg, photos_dir)]

    def height_items() -> list[Item]:
        from .face_height import stale_count

        # последний проход шёл без измерителя (подставленные модели, нет весов MediaPipe) — мерить нечем
        if manifest.get("face_height_meter") is False:
            return []
        return [Item("face_height", "Высота лица (линия волос — подбородок) не измерена", stale_count(db),
                     "attributes", unit="лиц")]

    def no_face_items() -> list[Item]:
        if not getattr(cfg, "auto_delete_no_face", False) or not collector_path or not os.path.isfile(collector_path):
            return []
        from .photo_base import auto_candidates

        return [Item("no_face_delete", "Фото без лиц ждут автоудаления (в карантин)",
                     len(auto_candidates(db, collector_path)), "best",
                     detail="удаляются после прохода анализа (во время сбора — после него) и суточной уборкой в 04:00 "
                            "(она — и во время сбора, малыми пакетами)"),
                # «лиц нет» по прежнему набору детекторов — в карантин только после перепроверки (F12)
                Item("no_face_old_detector", "Фото без лиц разобраны прежним набором детекторов",
                     len(auto_candidates(db, collector_path, stale=True)), "detect", kind="unable",
                     detail="в карантин не уходят, пока их не перепроверит текущий набор: analyze --redetect")]

    def changed_items() -> list[Item]:
        changes = fingerprint_changes(manifest.get("fingerprint"), fingerprint(cfg))
        return [Item("changed", "Код, веса или настройки анализа менялись после полного прохода",
                     1 if changes else 0, ALL, unit="сверка", detail="; ".join(changes))]

    for name, fn in (("pose", pose_items), ("attributes", attribute_items), ("ensemble", ensemble_items),
                     ("alpha", alpha_items), ("embed", embed_items), ("persons", person_items),
                     ("pairs", pair_items), ("groups", group_items), ("folders", folder_items),
                     ("face_height", height_items), ("no_face", no_face_items), ("changed", changed_items)):
        step(name, fn)
    report.seconds = time.monotonic() - started
    return report


def folders_stale(db: Database, cfg: Any, photos_dir: str) -> Item:
    """Кропы (faces/) и фото с рамками (annotated/) прежней версии кода или параметров, или без файла."""
    from .folders import ANNOTATE_VERSION, FALSE_FACES, CropSettings

    def manifest(name: str) -> dict[str, Any]:
        try:
            with open(os.path.join(photos_dir, name, ".manifest.json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    faces_man, ann_man = manifest("faces"), manifest("annotated")
    marks = ",".join("?" * len(FALSE_FACES))
    # как folders.run: лица склеенной худшей копии снимка (D-076) в папки не идут — файла нет
    real = db.query_all(f"SELECT f.face_id, f.sha256 FROM faces f JOIN analysis_images a ON a.sha256 = f.sha256 "
                        f"WHERE COALESCE(f.reject_reason, '') NOT IN ({marks}) "
                        "AND COALESCE(a.reject_reason, '') != 'merged'", tuple(sorted(FALSE_FACES)))
    key = CropSettings.from_config(cfg).key()
    parts = []
    if faces_man.get("params") != key:
        stale_faces = len(real)
        parts.append("кропы — прежние параметры или версия кода")
    else:
        have = {str(sig).split(":", 1)[0] for sig in (faces_man.get("files") or {}).values()}
        stale_faces = sum(1 for r in real if str(r["face_id"]) not in have)
    images = {str(r["sha256"]) for r in real}
    if ann_man.get("params") != ANNOTATE_VERSION:
        stale_ann = len(images)
        parts.append("рамки — прежняя версия")
    else:
        stale_ann = 0  # подпись рамок зависит от решений по лицам — её сверяет сам проход
    detail = "; ".join(parts + [f"кропов {stale_faces}, фото с рамками {stale_ann}"]) if stale_faces or stale_ann else ""
    return Item("folders", "Папки фото: кропы и рамки прежней версии или не созданы", stale_faces + stale_ann,
                "quality", unit="файлов", detail=detail)


def accepted_without_bg(cfg: Any, photos_dir: str) -> Item:
    """Годные лица (папка ``faces/accepted`` — «Критерии годных» владельца) без кропа на белом фоне текущих
    настроек. Белый фон считается только годным: новые лица и смена критериев досчитываются проходом."""
    from .background import BgSettings
    from .layout import ACCEPTED

    if not BgSettings.from_config(cfg).enabled:
        return Item("faces_bg", "Годные лица без белого фона", 0, "quality", unit="лиц")

    def manifest(name: str) -> dict[str, Any]:
        try:
            with open(os.path.join(photos_dir, name, ".manifest.json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    faces, bg = manifest("faces"), manifest("faces_bg")
    key = str(bg.get("params") or "").split(":bg=", 1)[-1] if bg.get("params") else ""
    have = bg.get("files") or {}
    missing = 0
    for rel, sig in (faces.get("files") or {}).items():
        if not rel.startswith(ACCEPTED + os.sep) and not rel.startswith(ACCEPTED + "/"):
            continue
        png = os.path.splitext(rel)[0] + ".png"
        if not key or have.get(png) != f"{sig}:bg={key}":
            missing += 1
    return Item("faces_bg", "Годные лица без белого фона", missing, "quality", unit="лиц",
                detail="белый фон — только годным (критерии владельца); досчитает проход" if missing else "")


def earliest_stage(items: list[Item]) -> str:
    """С какого этапа нужен проход, чтобы досчитать эти пункты (ALL — полный)."""
    stages = {i.stage for i in items}
    if not stages or ALL in stages:
        return ALL
    first = min(stages, key=STAGE_ORDER.index)
    return ALL if first in ("video", "prefilter", "detect") else first


def stages_from(stage: str) -> list[str]:
    """Этапы прохода: с ``stage`` до конца (позже стоящие ставят себе задания по ходу)."""
    if stage == ALL:
        return list(STAGE_ORDER)
    return list(STAGE_ORDER[STAGE_ORDER.index(stage):])


def render(report: Report, *, out: Callable[[str], None] = print) -> None:
    """Таблица для терминала."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report.at))
    out(f"Полнота расчёта на {when} (проверка {report.seconds:.2f} с)")
    width = max((len(i.title) for i in report.items), default=20)
    for kind, head in (("todo", "Досчитает анализ"), ("unable", "Не удаётся посчитать")):
        rows = [i for i in report.items if i.kind == kind]
        if not rows:
            continue
        out(f"\n{head}:")
        for i in rows:
            mark = "  " if i.count == 0 else "! "
            stage = "полный проход" if i.stage == ALL else STAGE_TITLES.get(i.stage, i.stage)
            out(f"{mark}{i.title.ljust(width)}  {i.count:>7} {i.unit:<7} [{stage}]"
                + (f"  {i.detail}" if i.detail else ""))
    for err in report.errors:
        out(f"[!] проверка не удалась: {err}")
    out("\nИтог: " + ("всё посчитано" if report.complete else
                      f"не посчитано пунктов {len(report.todo)}, не удаётся {len(report.unable)}"))


def open_readonly(path: str) -> Optional[Database]:
    """analysis.sqlite только на чтение (как GET дашборда); нет файла — None."""
    if not os.path.isfile(path):
        return None
    return Database(path, read_only=True)
