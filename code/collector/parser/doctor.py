"""Самопроверка установки: ``python -m scraper doctor`` / ``python main.py --doctor``.

Тот же набор — последний шаг ``python main.py --upgrade``. Проверяется:

* Python (3.11–3.14) и виртуальное окружение;
* версии библиотек против requirements выбранных групп (``install.json``), ``pip check``;
* импорт модулей сбора, сайта и анализа;
* Chromium: запуск без окна и ``about:blank`` за 30 с;
* запись в каталоги данных, свободное место;
* обе базы: ``quick_check`` и версия схемы (код старее базы — ошибка, база старее
  кода — предупреждение: миграции сделает ``--upgrade``);
* веса профиля анализа: на месте и sha256 (кэш по размеру и времени изменения,
  ``--deep`` — пересчитать всё);
* отдельным процессом: FAISS; модели профиля грузятся без сети; пробное фото
  ``tests/fixtures/faces/astronaut.jpg`` через детекторы и эмбеддеры профиля
  (лицо найдено, эмбеддинг нормирован, зеркальная копия похожа на исходник).

Итог — таблица (✓ / ! / ✗ и что сделать) или ``--json``. Коды выхода: 0 — всё в
порядке, 1 — ошибка (сбор или анализ работать не будут), 3 — работает, но с
предупреждениями. Модуль на верхнем уровне — только стандартная библиотека:
запускается и тогда, когда зависимости проекта сломаны.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
COLLECTOR_DIR = os.path.join(PROJECT_ROOT, "code", "collector")
SMOKE_IMAGE = os.path.join(PROJECT_ROOT, "tests", "fixtures", "faces", "astronaut.jpg")

EXIT_OK, EXIT_FAILED, EXIT_DEGRADED = 0, 1, 3
PYTHON_MIN, PYTHON_MAX = (3, 11), (3, 14)
CHROMIUM_TIMEOUT = 30.0
SMOKE_TIMEOUT = 600.0
FLIP_COSINE_MIN = 0.5  # зеркальная копия того же лица: ниже — эмбеддер выдаёт мусор
NORM_TOLERANCE = 0.05
DISK_FAIL_MB, DISK_WARN_MB = 500, 2048
MARKS = {"ok": "✓", "warn": "!", "fail": "✗", "skip": "–"}


@dataclass
class Check:
    name: str
    status: str = "ok"  # ok | warn | fail | skip
    detail: str = ""
    hint: str = ""
    seconds: float = 0.0


def _config():
    from . import config

    return config


def in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))


def _choice() -> dict[str, Any]:
    from .install_state import resolve_choice

    return resolve_choice()


# --- проверки (каждая → (статус, текст, подсказка)) -------------------------------------


def check_python(ctx: dict[str, Any]) -> tuple[str, str, str]:
    version = sys.version_info[:2]
    text = f"{sys.version.split()[0]} · {sys.prefix}"
    if not (PYTHON_MIN <= version <= PYTHON_MAX):
        return ("fail", text, f"нужен Python {PYTHON_MIN[0]}.{PYTHON_MIN[1]}–{PYTHON_MAX[0]}.{PYTHON_MAX[1]}: "
                "./setup.sh создаст окружение с подходящим")
    if not in_venv():
        return "warn", text + " (не виртуальное окружение)", "запускайте через ./setup.sh или venv проекта"
    return "ok", text, ""


_REQ = re.compile(r"^\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(?:(>=|==|~=)\s*([0-9][0-9A-Za-z.\-]*))?")


def parse_requirements(path: str) -> list[tuple[str, Optional[str]]]:
    """``name>=1.2`` из requirements (без ``-r``, комментариев и маркеров)."""
    out: list[tuple[str, Optional[str]]] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.split("#", 1)[0].strip()
                if not line or line.startswith("-"):
                    continue
                match = _REQ.match(line)
                if match:
                    out.append((match.group(1), match.group(4)))
    except OSError:
        pass
    return out


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def check_packages(ctx: dict[str, Any]) -> tuple[str, str, str]:
    from importlib import metadata

    from .install_state import requirement_paths

    groups = ctx["choice"]["groups"]
    missing, old, seen = [], [], 0
    for path in requirement_paths(ctx["root"], groups):
        for name, minimum in parse_requirements(path):
            seen += 1
            try:
                have = metadata.version(name)
            except metadata.PackageNotFoundError:
                missing.append(name)
                continue
            if minimum and _version_tuple(have) < _version_tuple(minimum):
                old.append(f"{name} {have} < {minimum}")
    groups_text = ", ".join(groups)
    if missing or old:
        detail = "; ".join(filter(None, [f"нет: {', '.join(missing)}" if missing else "",
                                          f"старые: {', '.join(old)}" if old else ""]))
        return "fail", f"группы {groups_text}: {detail}", "python main.py --upgrade (или ./setup.sh)"
    return "ok", f"группы {groups_text}: пакетов {seen}, версии подходят", ""


def check_pip(ctx: dict[str, Any]) -> tuple[str, str, str]:
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True,
                              timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "warn", f"pip check не запустился: {exc}", ""
    if proc.returncode != 0:
        lines = [x for x in (proc.stdout or proc.stderr or "").splitlines() if x.strip()]
        return ("warn", f"конфликты версий: {'; '.join(lines[:3])}" + (" …" if len(lines) > 3 else ""),
                "python main.py --upgrade --latest")
    return "ok", "конфликтов нет", ""


def check_imports(ctx: dict[str, Any]) -> tuple[str, str, str]:
    modules = ["parser.browser", "parser.cli", "parser.dashboard.server"]
    if ctx["choice"]["analysis"]:
        modules.append("parser.analysis.pipeline")
    failed = []
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{module}: {type(exc).__name__}: {exc}")
    if failed:
        return "fail", "; ".join(failed), "python main.py --upgrade"
    return "ok", f"импортируется: {', '.join(m.split('.', 1)[1] for m in modules)}", ""


_CHROMIUM_SCRIPT = (
    "from playwright.sync_api import sync_playwright\n"
    "with sync_playwright() as p:\n"
    "    b = p.chromium.launch(headless=True)\n"
    "    page = b.new_page()\n"
    "    page.goto('about:blank')\n"
    "    print(b.version)\n"
    "    b.close()\n"
)


def _chromium_hint() -> str:
    """Что делать, если Chromium не стартует: на Linux чаще всего — нет системных библиотек."""
    from . import browsers

    try:
        lack = browsers.missing_system_packages()
    except Exception:  # noqa: BLE001 — подсказка не должна ронять проверку
        lack = []
    if lack:
        return f"не хватает системных библиотек ({', '.join(lack[:4])}…): {browsers.deps_hint()}"
    return "python -m scraper browser install"


def check_chromium(ctx: dict[str, Any]) -> tuple[str, str, str]:
    if importlib.util.find_spec("playwright") is None:
        return "fail", "нет пакета playwright", "python main.py --upgrade"
    from . import browsers

    browsers.pin()  # тот же каталог, куда ставит --upgrade (D-068)
    try:
        proc = subprocess.run([sys.executable, "-c", _CHROMIUM_SCRIPT], capture_output=True, text=True,
                              timeout=CHROMIUM_TIMEOUT)
    except subprocess.TimeoutExpired:
        return ("fail", f"Chromium не открыл about:blank за {int(CHROMIUM_TIMEOUT)} с", _chromium_hint())
    if proc.returncode != 0:
        tail = [x for x in (proc.stderr or proc.stdout or "").splitlines() if x.strip()][-2:]
        return "fail", "Chromium не запустился: " + " ".join(tail)[:300], _chromium_hint()
    return "ok", f"Chromium {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''} открыл about:blank", ""


def check_write(ctx: dict[str, Any]) -> tuple[str, str, str]:
    cfg = _config()
    bad = []
    dirs = [cfg.data_root(), cfg.database_dir(), cfg.raw_all_dir()]
    for directory in dirs:
        try:
            os.makedirs(directory, exist_ok=True)
            probe = os.path.join(directory, f".doctor-{os.getpid()}.tmp")
            with open(probe, "w", encoding="utf-8") as fh:
                fh.write("ok")
            os.remove(probe)
        except OSError as exc:
            bad.append(f"{directory}: {exc.strerror or exc}")
    if bad:
        return "fail", "; ".join(bad), "проверьте права на папку данных (PHOTO_PARSER_DATA_DIR)"
    return "ok", f"запись есть: {os.path.abspath(cfg.data_root())}", ""


def check_disk(ctx: dict[str, Any]) -> tuple[str, str, str]:
    cfg = _config()
    root = cfg.data_root() if os.path.isdir(cfg.data_root()) else ctx["root"]
    free = shutil.disk_usage(root).free // (1024 * 1024)
    text = f"свободно {free} МБ"
    if free < DISK_FAIL_MB:
        return "fail", text, f"сбор остановится сам при < {DISK_FAIL_MB} МБ: освободите место"
    if free < DISK_WARN_MB:
        return "warn", text, "места мало: фото и копии баз занимают гигабайты"
    return "ok", text, ""


def _db_state(path: str) -> tuple[str, set[int]]:
    """(quick_check, набор применённых версий миграций) — только чтение."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    try:
        verdict = conn.execute("PRAGMA quick_check").fetchone()[0]
        try:
            versions = {int(r[0]) for r in conn.execute("SELECT version FROM schema_migrations")}
        except sqlite3.Error:
            versions = set()
        return str(verdict), versions
    finally:
        conn.close()


def known_versions() -> dict[str, set[int]]:
    """Версии миграций, которые знает код: {база: набор}."""
    from .analysis_db import ANALYSIS_MIGRATIONS
    from .db.migrations import MIGRATIONS

    return {"сбор": {m.version for m in MIGRATIONS}, "анализ": {m.version for m in ANALYSIS_MIGRATIONS}}


def latest_versions() -> dict[str, int]:
    return {label: max(versions) for label, versions in known_versions().items()}


def check_databases(ctx: dict[str, Any]) -> tuple[str, str, str]:
    cfg = _config()
    known_all = known_versions()
    parts, status, hints = [], "ok", []
    for label, path in (("сбор", cfg.db_path()), ("анализ", cfg.analysis_db_path())):
        if not os.path.isfile(path):
            parts.append(f"{label}: ещё нет (создастся при первом запуске)")
            continue
        try:
            verdict, done = _db_state(path)
        except sqlite3.Error as exc:
            parts.append(f"{label}: не открывается ({exc})")
            status = "fail"
            hints.append("восстановите базу из data/database/backups/")
            continue
        if verdict != "ok":
            parts.append(f"{label}: quick_check — {verdict[:80]}")
            status = "fail"
            hints.append("восстановите базу из data/database/backups/")
            continue
        known = known_all[label]
        version = max(done, default=0)
        unknown = sorted(done - known)
        missing = sorted(known - done) if done else []
        if unknown:
            parts.append(f"{label}: схема v{version}, в базе миграции {', '.join(f'v{v}' for v in unknown)}, "
                         f"которых нет в коде (код знает до v{max(known)}) — код старее базы")
            status = "fail"
            hints.append("обновите код: python main.py --upgrade")
        elif missing:
            parts.append(f"{label}: схема v{version}, не применены {', '.join(f'v{v}' for v in missing)}")
            status = "warn" if status == "ok" else status
            hints.append("миграции: python main.py --upgrade (или python -m scraper migrate)")
        else:
            parts.append(f"{label}: v{version}, quick_check ok")
    return status, "; ".join(parts), "; ".join(dict.fromkeys(hints))


# --- веса моделей ------------------------------------------------------------------------


def profile_weights(profile: Optional[str] = None) -> tuple[str, list[dict[str, Any]]]:
    """(профиль, [{name, critical, library}]) — веса моделей профиля анализа.

    Критичные — веса детекторов и эмбеддеров: без них анализ не идёт; остальные
    (атрибуты, качество) — без них анализ работает, но беднее.
    """
    from .analysis.config import load_config
    from .analysis import models
    from .analysis.zoo import registry as zoo

    cfg = load_config(warn=lambda _m: None)
    chosen = profile or cfg.profile
    names = zoo.select(chosen, enable=cfg.enable_models, disable=cfg.disable_models)
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        entry = zoo.ZOO[name]
        for weight in entry.weights:
            item = out.setdefault(weight, {"name": weight, "critical": False,
                                           "library": bool(models.get_spec(weight).library),
                                           "models": []})
            item["critical"] = item["critical"] or entry.task in ("detect", "embed")
            item["models"].append(name)
    # фильтр позы «анфас»: выбранные оценщики, страховка и запасные (configs/pose_selected.yaml)
    try:
        from .analysis.pose.runtime import required_weights

        for weight, users in required_weights(cfg).items():
            item = out.setdefault(weight, {"name": weight, "critical": False,
                                           "library": bool(models.get_spec(weight).library), "models": []})
            item["models"] += [f"pose:{u}" for u in users]
    except Exception:  # noqa: BLE001 — без фильтра позы список весов профиля всё равно нужен
        pass
    # маленькая LLM окон согласия при сборе (D-073): нужна torch — только balanced / max
    if chosen in ("balanced", "max"):
        for weight in models.CONSENT_LLM_NAMES:
            out.setdefault(weight, {"name": weight, "critical": False, "library": False,
                                    "models": ["consent_llm"]})
        # категории сайтов (D-099): модель эмбеддингов текста
        for weight in models.SITE_EMBED_NAMES:
            out.setdefault(weight, {"name": weight, "critical": False, "library": False,
                                    "models": ["site_categories"]})
    return chosen, sorted(out.values(), key=lambda w: w["name"])


def _hash_cache_path() -> str:
    return os.path.join(_config().database_dir(), "doctor_hashes.json")


def _load_hash_cache() -> dict[str, Any]:
    try:
        with open(_hash_cache_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_hash_cache(data: dict[str, Any]) -> None:
    path = _hash_cache_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_sha256(path: str, cache: dict[str, Any], *, deep: bool = False) -> str:
    """sha256 файла; пересчёт, только если изменились размер или время (или ``deep``)."""
    st = os.stat(path)
    key = os.path.abspath(path)
    hit = cache.get(key)
    if not deep and isinstance(hit, dict) and hit.get("size") == st.st_size \
            and hit.get("mtime_ns") == st.st_mtime_ns and hit.get("sha256"):
        return str(hit["sha256"])
    sha = _sha256(path)
    cache[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
    return sha


def weight_problems(*, deep: bool = False, profile: Optional[str] = None,
                    progress: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Сверка весов профиля: {profile, total, missing: [...], broken: [...], critical: set}."""
    from .analysis import models

    chosen, weights = profile_weights(profile)
    cache = _load_hash_cache()
    missing, broken = [], []
    for item in weights:
        name = item["name"]
        spec = models.get_spec(name)
        if spec.library:
            if not models.is_available(name):
                missing.append(name)
            continue
        path = models.model_path(name)
        if not os.path.isfile(path):
            missing.append(name)
            continue
        if os.path.getsize(path) != spec.size:
            broken.append(name)
            continue
        if spec.sha256:
            progress(name)
            if cached_sha256(path, cache, deep=deep) != spec.sha256:
                broken.append(name)
    _save_hash_cache(cache)
    critical = {w["name"] for w in weights if w["critical"]}
    return {"profile": chosen, "total": len(weights), "missing": missing, "broken": broken,
            "critical": critical}


def check_weights(ctx: dict[str, Any]) -> tuple[str, str, str]:
    if not ctx["choice"]["analysis"]:
        return "skip", "анализ не выбран (--without analysis)", ""
    try:
        found = weight_problems(deep=ctx.get("deep", False))
    except ImportError as exc:
        return "fail", f"пакет анализа не грузится: {exc}", "python main.py --upgrade"
    bad = found["missing"] + found["broken"]
    text = f"профиль {found['profile']}: весов {found['total']}"
    if not bad:
        return "ok", text + ", все на месте, sha256 сходится", ""
    parts = []
    if found["missing"]:
        parts.append(f"нет {', '.join(found['missing'])}")
    if found["broken"]:
        parts.append(f"битые {', '.join(found['broken'])}")
    status = "fail" if set(bad) & found["critical"] else "warn"
    return status, f"{text}; " + "; ".join(parts), "python main.py --upgrade (докачает и заменит)"


_FAISS_SCRIPT = (
    "import numpy as np, faiss\n"
    "x = np.eye(8, dtype='float32')\n"
    "index = faiss.IndexFlatIP(8)\n"
    "index.add(x)\n"
    "d, i = index.search(x[:2], 1)\n"
    "assert int(i[0][0]) == 0 and int(i[1][0]) == 1, (d, i)\n"
    "print(faiss.__version__ if hasattr(faiss, '__version__') else 'ok')\n"
)


def check_faiss(ctx: dict[str, Any]) -> tuple[str, str, str]:
    if not ctx["choice"]["analysis"]:
        return "skip", "анализ не выбран", ""
    if importlib.util.find_spec("faiss") is None:
        return "fail", "нет faiss", "python main.py --upgrade"
    try:
        proc = subprocess.run([sys.executable, "-c", _FAISS_SCRIPT], capture_output=True, text=True,
                              timeout=120)
    except subprocess.TimeoutExpired:
        return "fail", "FAISS завис (120 с)", "python main.py --upgrade --latest"
    if proc.returncode != 0:
        tail = [x for x in (proc.stderr or "").splitlines() if x.strip()][-1:]
        return ("fail", f"FAISS упал отдельным процессом (код {proc.returncode}) {' '.join(tail)[:200]}",
                "python main.py --upgrade --latest")
    return "ok", f"индекс и поиск работают (faiss {proc.stdout.strip()})", ""


_SMOKE_SCRIPT = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import cv2, numpy as np
from parser.analysis.config import load_config
from parser.analysis.zoo import registry as zoo
cfg = load_config(warn=lambda _m: None)
names = zoo.select(cfg.profile, enable=cfg.enable_models, disable=cfg.disable_models)
loaded = zoo.load(names, log=lambda _m: None)
img = cv2.imread(sys.argv[2])
flip = cv2.flip(img, 1)
out = {"profile": cfg.profile, "loaded": sorted(loaded.instances), "skipped": loaded.skipped,
       "detectors": {}, "embedders": {}}
best = {}
for name in names:
    if zoo.ZOO[name].task != "detect" or name not in loaded.instances:
        continue
    det = loaded.instances[name]
    found, found_flip = det.detect(img), det.detect(flip)
    out["detectors"][name] = len(found)
    full = [d for d in found if d.has_full_landmarks()]
    full_flip = [d for d in found_flip if d.has_full_landmarks()]
    if full and full_flip and "det" not in best:
        best["det"] = max(full, key=lambda d: d.score)
        best["flip"] = max(full_flip, key=lambda d: d.score)
for name in names:
    if zoo.ZOO[name].task != "embed" or name not in loaded.instances or "det" not in best:
        continue
    emb = loaded.instances[name]
    a = emb.embed(img, best["det"])
    b = emb.embed(flip, best["flip"])
    if a is None or b is None:
        out["embedders"][name] = {"error": "нет эмбеддинга"}
        continue
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(a))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    out["embedders"][name] = {"norm": norm, "flip_cos": cos}
print("DOCTOR_JSON " + json.dumps(out, ensure_ascii=False))
"""


def run_smoke_subprocess(timeout: float = SMOKE_TIMEOUT) -> dict[str, Any]:
    """Модели профиля без сети и пробное фото — отдельным процессом (падение не роняет нас)."""
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GLOG_minloglevel="3",
               TF_CPP_MIN_LOG_LEVEL="3", PYTHONUNBUFFERED="1")
    proc = subprocess.run([sys.executable, "-c", _SMOKE_SCRIPT, COLLECTOR_DIR, SMOKE_IMAGE],
                          capture_output=True, text=True, timeout=timeout, env=env, cwd=PROJECT_ROOT)
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("DOCTOR_JSON "):
            return json.loads(line[len("DOCTOR_JSON "):])
    tail = [x for x in (proc.stderr or proc.stdout or "").splitlines() if x.strip()][-2:]
    raise RuntimeError(f"код {proc.returncode}: {' '.join(tail)[:300]}")


def check_models_smoke(ctx: dict[str, Any]) -> tuple[str, str, str]:
    if not ctx["choice"]["analysis"]:
        return "skip", "анализ не выбран", ""
    if not os.path.isfile(SMOKE_IMAGE):
        return "skip", f"нет пробного фото {SMOKE_IMAGE}", ""
    try:
        data = run_smoke_subprocess()
    except subprocess.TimeoutExpired:
        return "fail", f"модели не загрузились за {int(SMOKE_TIMEOUT)} с", "python -m scraper doctor --deep"
    except Exception as exc:  # noqa: BLE001
        return "fail", f"пробный прогон упал: {exc}", "python main.py --upgrade"
    return judge_smoke(data, critical=ctx.get("critical_models"))


def judge_smoke(data: dict[str, Any], *, critical: Optional[set[str]] = None) -> tuple[str, str, str]:
    """Оценка пробного прогона: лицо найдено, эмбеддинг нормирован, зеркало похоже."""
    problems, warnings = [], []
    skipped = data.get("skipped") or {}
    for name, why in skipped.items():
        if critical is None or name in critical:
            problems.append(f"{name} не загрузилась ({why})")
        else:
            warnings.append(f"{name} не загрузилась")
    detectors = data.get("detectors") or {}
    for name, count in detectors.items():
        if int(count) < 1:
            problems.append(f"{name}: лицо не найдено")
    if not detectors:
        problems.append("ни один детектор не сработал")
    embedders = data.get("embedders") or {}
    for name, res in embedders.items():
        if "error" in res:
            problems.append(f"{name}: {res['error']}")
            continue
        if abs(float(res["norm"]) - 1.0) > NORM_TOLERANCE:
            problems.append(f"{name}: норма эмбеддинга {res['norm']:.3f} ≠ 1")
        if float(res["flip_cos"]) < FLIP_COSINE_MIN:
            problems.append(f"{name}: зеркальная копия не похожа (cos {res['flip_cos']:.2f})")
    faces = ", ".join(f"{k} {v}" for k, v in detectors.items())
    embeds = ", ".join(f"{k} cos {v.get('flip_cos', 0):.2f}" for k, v in embedders.items() if "error" not in v)
    text = (f"профиль {data.get('profile')}: загружено {len(data.get('loaded') or [])}; лиц: {faces or '—'}"
            + (f"; зеркало: {embeds}" if embeds else ""))
    if problems:
        return "fail", text + "; " + "; ".join(problems), "python main.py --upgrade; затем doctor --deep"
    if warnings:
        return "warn", text + "; " + "; ".join(warnings), "python main.py --upgrade"
    return "ok", text, ""


def check_formats(ctx: dict[str, Any]) -> tuple[str, str, str]:
    """Какие форматы фото читает Pillow (анализ, папки, выгрузка читают только через него)."""
    try:
        from PIL import __version__ as pil_version, features
    except ImportError:
        return "fail", "нет Pillow", "python main.py --upgrade"
    missing = [name.upper() for name in ("webp", "avif") if not features.check(name)]
    heic = importlib.util.find_spec("pillow_heif") is not None
    text = f"Pillow {pil_version}: " + ("WebP, AVIF" if not missing else f"не читает {', '.join(missing)}")
    text += "; HEIC — " + ("да" if heic else "нет (pillow_heif не установлен, такие фото — decode_error)")
    if missing:
        return "warn", text + " — такие фото будут decode_error", "python main.py --upgrade --latest"
    return "ok", text, ""


def check_datasets(ctx: dict[str, Any]) -> tuple[str, str, str]:
    """Открытые размеченные наборы для выбора моделей (поза, признаки, «тот же человек»)."""
    if not ctx["choice"]["analysis"]:
        return "skip", "анализ не выбран", ""
    try:
        from parser.analysis import datasets
    except ImportError as exc:
        return "fail", f"пакет анализа не грузится: {exc}", "python main.py --upgrade"
    rows = datasets.list_datasets()
    missing = [r["name"] for r in rows if not r["ready"]]
    if not missing:
        return "ok", f"все {len(rows)} на месте ({', '.join(r['name'] for r in rows)})", ""
    return ("warn", f"нет {', '.join(missing)} — выбор моделей по ним не запустится (анализ работает)",
            "python main.py --upgrade (или python -m scraper datasets download)")


def _folder_sizes(database: str) -> str:
    """Сколько занимают копии баз и журналы (на сервере растут незаметно)."""
    def size_of(folder: str) -> int:
        total = 0
        for root, _dirs, files in os.walk(folder):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        return total

    backups = size_of(os.path.join(database, "backups"))
    logs = 0
    for folder in (database, os.path.join(database, "tasks")):
        try:
            logs += sum(os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder) if n.endswith(".log"))
        except OSError:
            pass
    parts = [f"копии баз {backups / 2**30:.1f} ГБ" if backups else "",
             f"журналы {logs / 2**20:.0f} МБ" if logs else ""]
    return ", ".join(p for p in parts if p)


def check_operations(ctx: dict[str, Any]) -> tuple[str, str, str]:
    """Прерванное обновление (run/upgrade.json), возраст ежедневных копий баз, служба — как в ``health``."""
    from parser import health

    rank = {"ok": 0, "warn": 1, "fail": 2}
    found = []
    now = time.time()
    paths = health._Paths(None)
    for fn in (health.check_upgrade, health.check_backups, health.check_service):
        try:
            found.append(fn(paths, now))
        except Exception as exc:  # noqa: BLE001
            found.append({"name": fn.__name__, "level": "warn", "detail": f"{type(exc).__name__}: {exc}"})
    level = max((c["level"] for c in found), key=rank.__getitem__)
    detail = "; ".join(f"{c['name']}: {c['detail']}" for c in found)
    sizes = _folder_sizes(paths.database)
    if sizes:
        detail += f"; {sizes}"
    hint = ""
    if any(c["name"] == "Обновление" and c["level"] == "fail" for c in found):
        hint = "./setup.sh (или python main.py --upgrade) — повторить обновление; копия баз — в строке выше"
    elif level != "ok":
        hint = "python -m scraper health — подробности"
    return level, detail, hint


# --- прогон -------------------------------------------------------------------------------

CHECKS: tuple[tuple[str, str, bool], ...] = (
    # (название, функция, тяжёлая — пропускается с --quick)
    ("Python и окружение", "check_python", False),
    ("Библиотеки", "check_packages", False),
    ("pip check", "check_pip", False),
    ("Импорт модулей", "check_imports", False),
    ("Форматы фото", "check_formats", False),
    ("Chromium", "check_chromium", True),
    ("Запись в data/", "check_write", False),
    ("Место на диске", "check_disk", False),
    ("Базы данных", "check_databases", False),
    ("Обновление, копии, служба", "check_operations", False),
    ("Веса моделей", "check_weights", False),
    ("Наборы для выбора моделей", "check_datasets", False),
    ("FAISS", "check_faiss", True),
    ("Модели и пробное фото", "check_models_smoke", True),
)


def run_checks(*, root: str = PROJECT_ROOT, deep: bool = False, quick: bool = False,
               on_check: Callable[[Check], None] = lambda _c: None) -> list[Check]:
    if COLLECTOR_DIR not in sys.path:
        sys.path.insert(0, COLLECTOR_DIR)
    module = sys.modules[__name__]
    try:
        choice = _choice()
    except Exception:  # noqa: BLE001 — битый install.json не мешает проверке
        choice = {"profile": "max", "groups": ["base", "analysis", "analysis-full"], "analysis": True}
    ctx: dict[str, Any] = {"root": root, "deep": deep, "choice": choice}
    try:
        _profile, weights = profile_weights()
        ctx["critical_models"] = {m for w in weights if w["critical"] for m in w["models"]}
    except Exception:  # noqa: BLE001 — анализ не установлен: решит check_weights
        ctx["critical_models"] = None
    results: list[Check] = []
    for title, fn_name, heavy in CHECKS:
        check = Check(title)
        started = time.monotonic()
        if heavy and quick:
            check.status, check.detail = "skip", "--quick"
        else:
            try:
                check.status, check.detail, check.hint = getattr(module, fn_name)(ctx)
            except Exception as exc:  # noqa: BLE001 — проверка сама упала: это тоже ответ
                check.status, check.detail = "fail", f"{type(exc).__name__}: {exc}"
        check.seconds = time.monotonic() - started
        results.append(check)
        on_check(check)
    return results


def exit_code(checks: Sequence[Check]) -> int:
    if any(c.status == "fail" for c in checks):
        return EXIT_FAILED
    if any(c.status == "warn" for c in checks):
        return EXIT_DEGRADED
    return EXIT_OK


def verdict(code: int) -> str:
    return {EXIT_OK: "всё в порядке", EXIT_DEGRADED: "работает, но есть предупреждения",
            EXIT_FAILED: "есть ошибки — сбор или анализ работать не будут"}[code]


def format_check(check: Check) -> str:
    line = f"   [{MARKS.get(check.status, '?')}] {check.name:<24} {check.detail}"
    if check.hint and check.status in ("warn", "fail"):
        line += f"\n        → {check.hint}"
    return line


def main(argv: Optional[Sequence[str]] = None, *, out: Callable[[str], None] = print) -> int:
    ap = argparse.ArgumentParser(prog="python -m scraper doctor",
                                 description="Самопроверка установки photo-parser")
    ap.add_argument("--json", action="store_true", help="результат в JSON")
    ap.add_argument("--deep", action="store_true", help="пересчитать sha256 всех весов (без кэша)")
    ap.add_argument("--quick", action="store_true", help="без Chromium, FAISS и загрузки моделей")
    args = ap.parse_args(list(argv) if argv is not None else None)
    from .upgrade import _to_project_root

    _to_project_root(PROJECT_ROOT, (lambda _t: None) if args.json else out)
    try:
        from .envfile import load_dotenv

        load_dotenv()
    except Exception:  # noqa: BLE001
        pass
    if not args.json:
        out(f"== Самопроверка photo-parser · python {sys.version.split()[0]}")
    checks = run_checks(deep=args.deep, quick=args.quick,
                        on_check=(lambda c: None) if args.json else (lambda c: out(format_check(c))))
    code = exit_code(checks)
    if args.json:
        out(json.dumps({"exit_code": code, "verdict": verdict(code),
                        "checks": [asdict(c) for c in checks]}, ensure_ascii=False, indent=1))
    else:
        out(f"== Итог: {verdict(code)} (код {code})")
    return code


if __name__ == "__main__":
    sys.exit(main())
