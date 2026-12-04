"""Что установлено: ``data/database/install.json`` (профиль анализа и группы библиотек).

Выбор делается один раз (``./setup.sh`` / ``python main.py --upgrade``) и дальше
повторяется сам: ``--upgrade`` ставит те же группы и качает веса того же профиля.

* профиль: ``--profile`` → ``install.json`` → ``analysis_settings.json`` → ``max``
  (как у анализа по умолчанию);
* группы — по профилю: ``fast`` — база + analysis; ``balanced`` / ``max`` — ещё
  analysis-full (torch: CLIP, FaceNet, FairFace, CR-FIQA); профиль анализа из дашборда
  (``analysis_settings.json``) другой — группы обоих профилей (иначе его модели не встанут);
* ``--with dev`` / ``--without analysis`` поверх профиля, запоминаются.

Модуль только на стандартной библиотеке: им пользуется обновление до установки
зависимостей.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any, Optional, Sequence

from . import config

INSTALL_FILENAME = "install.json"
PROFILES = ("fast", "balanced", "max")
DEFAULT_PROFILE = "max"
GROUP_FILES = {
    "base": "requirements.txt",
    "analysis": "requirements-analysis.txt",
    "analysis-full": "requirements-analysis-full.txt",
    "dev": "requirements-dev.txt",
}
GROUP_ORDER = ("base", "analysis", "analysis-full", "dev")
PROFILE_GROUPS = {
    "fast": ("base", "analysis"),
    "balanced": ("base", "analysis", "analysis-full"),
    "max": ("base", "analysis", "analysis-full"),
}
# группа тянет за собой те, что ниже: без analysis нет и analysis-full
_DEPENDS = {"analysis-full": "analysis", "analysis": "base"}


def install_path() -> str:
    return os.path.join(config.database_dir(), INSTALL_FILENAME)


def load_install_state() -> Optional[dict[str, Any]]:
    try:
        with open(install_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def save_install_state(state: dict[str, Any]) -> str:
    path = install_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = dict(state)
    data["updated_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def analysis_settings_path() -> str:
    return os.environ.get("PHOTO_PARSER_ANALYSIS_SETTINGS") or os.path.join(
        config.database_dir(), "analysis_settings.json")


def analysis_profile_setting() -> Optional[str]:
    """Профиль из analysis_settings.json (без импорта пакета анализа)."""
    try:
        with open(analysis_settings_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    profile = data.get("profile") if isinstance(data, dict) else None
    return profile if profile in PROFILES else None


def set_analysis_profile(profile: str) -> str:
    """Записать профиль в analysis_settings.json (остальные ключи не трогаются)."""
    path = analysis_settings_path()
    data: dict[str, Any] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError):
        pass
    if data.get("profile") == profile:
        return path
    data["profile"] = profile
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def _ordered(groups: Sequence[str]) -> list[str]:
    return [g for g in GROUP_ORDER if g in set(groups)]


def resolve_choice(*, profile: Optional[str] = None, with_groups: Optional[Sequence[str]] = None,
                   without_groups: Optional[Sequence[str]] = None,
                   state: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Профиль и группы: аргументы сильнее запомненного, запомненное — сильнее умолчаний."""
    state = state if state is not None else (load_install_state() or {})
    chosen = (profile or state.get("profile") or analysis_profile_setting() or DEFAULT_PROFILE)
    if chosen not in PROFILES:
        chosen = DEFAULT_PROFILE
    extra = list(with_groups) if with_groups is not None else list(state.get("with") or [])
    minus = list(without_groups) if without_groups is not None else list(state.get("without") or [])
    groups = set(PROFILE_GROUPS[chosen]) | set(extra) | {"base"}
    active = analysis_profile_setting()
    if profile is None and active and active != chosen:
        # профиль анализа переключили в дашборде (max), а установка помнит fast: модели max без torch не
        # скачаются и не запустятся — ставим библиотеки обоих профилей
        groups |= set(PROFILE_GROUPS[active])
    for group in extra:  # --with analysis-full тянет analysis
        dep = _DEPENDS.get(group)
        while dep:
            groups.add(dep)
            dep = _DEPENDS.get(dep)
    removed = set(minus) - {"base"}
    if "analysis" in removed:
        removed.add("analysis-full")
    groups -= removed
    return {
        "profile": chosen,
        "analysis_profile": active or chosen,
        "groups": _ordered(groups),
        "with": _ordered(extra),
        "without": _ordered(minus),
        "analysis": "analysis" in groups,
    }


def requirement_paths(root: str, groups: Sequence[str]) -> list[str]:
    return [os.path.join(root, GROUP_FILES[g]) for g in _ordered(groups)
            if os.path.isfile(os.path.join(root, GROUP_FILES[g]))]
