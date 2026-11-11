"""./setup.sh, свежая установка через --upgrade, install.json и самопроверка (doctor)."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys

import pytest

from parser import config, doctor, upgrade
from parser.install_state import load_install_state, resolve_choice, save_install_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- setup.sh -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["setup.sh", "setup.command"])
def test_scripts_parse_and_are_executable(name):
    path = os.path.join(ROOT, name)
    assert os.stat(path).st_mode & stat.S_IXUSR
    assert subprocess.run(["bash", "-n", path], capture_output=True).returncode == 0
    text = open(path, encoding="utf-8").read()
    assert text.startswith("#!/usr/bin/env bash")
    if name == "setup.sh":
        assert "set -euo pipefail" in text and '"$PY" "$ROOT/main.py" --upgrade "$@" || code=$?' in text


FAKE_PY = """#!/usr/bin/env bash
# поддельный python окружения: версия — {version}, остальное записывается в журнал
if [ "$1" = "-c" ]; then
    case "$2" in
        *sys.exit*) [ "{ok}" = "1" ] && exit 0 || exit 1 ;;
        *) echo "{version}"; exit 0 ;;
    esac
fi
echo "{name}: $*" >> "{log}"
"""


def fake_venv(root, name, log, *, ok=True, version="3.12.4"):
    bindir = root / name / "bin"
    bindir.mkdir(parents=True)
    py = bindir / "python"
    py.write_text(FAKE_PY.format(version=version, ok="1" if ok else "0", log=log, name=name))
    py.chmod(0o755)


def run_setup(root, *args):
    shutil.copy2(os.path.join(ROOT, "setup.sh"), root / "setup.sh")
    env = dict(os.environ, PATH="/usr/bin:/bin")
    return subprocess.run(["bash", str(root / "setup.sh"), *args], capture_output=True, text=True,
                          env=env, cwd=str(root), timeout=60)


def test_setup_reuses_project_venv_and_hands_over_to_upgrade(tmp_path):
    log = tmp_path / "calls.log"
    fake_venv(tmp_path, "photo_parser", log, ok=False, version="3.9.6")  # старый — пропустить
    fake_venv(tmp_path, ".venv", log)
    proc = run_setup(tmp_path, "--skip-pull", "--profile", "fast")
    assert proc.returncode == 0, proc.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == ".venv: -m pip install --disable-pip-version-check --quiet --upgrade pip"
    assert calls[1] == f".venv: {tmp_path}/main.py --upgrade --skip-pull --profile fast"
    assert "photo_parser: Python 3.9.6 не подходит" in proc.stdout
    assert not any(c.startswith("photo_parser") for c in calls)


def test_setup_skip_deps_does_not_touch_pip(tmp_path):
    log = tmp_path / "calls.log"
    fake_venv(tmp_path, "photo_parser", log)
    proc = run_setup(tmp_path, "--skip-deps")
    assert proc.returncode == 0, proc.stderr
    assert log.read_text().splitlines() == [f"photo_parser: {tmp_path}/main.py --upgrade --skip-deps"]


# --- install.json и свежая установка -----------------------------------------------------


def test_groups_follow_profile_and_are_remembered(dataset):
    assert resolve_choice(profile="fast")["groups"] == ["base", "analysis"]
    assert resolve_choice(profile="max")["groups"] == ["base", "analysis", "analysis-full"]
    assert resolve_choice(profile="balanced", without_groups=["analysis"])["groups"] == ["base"]
    choice = resolve_choice(profile="fast", with_groups=["dev"])
    assert choice["groups"] == ["base", "analysis", "dev"]
    save_install_state(choice)
    again = resolve_choice()  # без аргументов — запомненное
    assert again["profile"] == "fast" and again["groups"] == ["base", "analysis", "dev"]
    assert resolve_choice(profile="max")["groups"] == ["base", "analysis", "analysis-full", "dev"]


def test_fresh_install_skips_backup_creates_layout_and_saves_choice(dataset, tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "examples" / "block").mkdir(parents=True)
    (root / "examples" / "queue.txt").write_text("# пример\n")
    (root / "examples" / "block" / "domains.txt").write_text("# домены\n")
    calls = []
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    monkeypatch.setattr(upgrade.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    assert upgrade.is_fresh_install()
    out = []
    code = upgrade.main(["--upgrade", "--skip-pull", "--skip-deps", "--skip-browser", "--profile", "fast"],
                        out=out.append, root=str(root))
    assert code == 0
    assert not os.path.isdir(os.path.join(config.database_dir(), "backups"))
    assert os.path.isfile(os.path.join(config.blocklist_path(), "domains.txt"))
    assert os.path.isdir(config.raw_all_dir())
    state = load_install_state()
    assert state["profile"] == "fast" and state["groups"] == ["base", "analysis"]
    steps = [c for c in calls[0] if "Резервная копия" in c]
    assert steps and "свежая установка" in steps[0]
    assert not upgrade.is_fresh_install()  # второй запуск — уже обычное обновление
    settings = json.load(open(os.path.join(config.database_dir(), "analysis_settings.json")))
    assert settings["profile"] == "fast"


def test_summary_codes(dataset):
    report = upgrade.Report(out=lambda _l: None)
    report.steps = [upgrade.Step("a", "ok"), upgrade.Step("b", "warn")]
    assert report.summary() == upgrade.EXIT_DEGRADED
    report.steps.append(upgrade.Step("c", "fail"))
    assert report.summary() == upgrade.EXIT_FAILED


def test_models_step_critical_weight_fails_optional_warns(dataset, monkeypatch):
    pytest.importorskip("cv2")
    from parser.analysis import models

    weights = [{"name": "yunet", "critical": True, "library": False, "models": ["yunet"]},
               {"name": "clip_b32", "critical": False, "library": True, "models": ["clip_b32"]}]
    monkeypatch.setattr(doctor, "profile_weights", lambda profile=None: ("max", weights))
    monkeypatch.setattr(models, "is_available", lambda name, directory=None: name == "yunet")
    monkeypatch.setattr(models, "verify_model", lambda name, directory=None: True)

    def no_network(name, force=False, log=print):
        raise models.ModelError("нет сети")

    monkeypatch.setattr(models, "download_model", no_network)
    status, text = upgrade.update_models(upgrade.Report(out=lambda _l: None))
    assert status == "warn" and "clip_b32" in text  # библиотечный вес больше не «пропущено»
    monkeypatch.setattr(models, "is_available", lambda name, directory=None: False)
    status, text = upgrade.update_models(upgrade.Report(out=lambda _l: None))
    assert status == "fail" and "yunet" in text


# --- doctor ------------------------------------------------------------------------------


def fake_heavy(monkeypatch, **results):
    for name in ("check_chromium", "check_faiss", "check_models_smoke", "check_pip", "check_weights",
                 "check_packages", "check_imports", "check_datasets"):
        value = results.get(name, ("ok", "подменено", ""))
        monkeypatch.setattr(doctor, name, lambda ctx, value=value: value)


def test_doctor_exit_codes_and_json(dataset, monkeypatch, capsys):
    fake_heavy(monkeypatch)
    assert doctor.main([]) in (doctor.EXIT_OK, doctor.EXIT_DEGRADED)  # окружение теста — не venv?
    out = capsys.readouterr().out
    assert "Самопроверка" in out and "[✓] Базы данных" in out
    monkeypatch.setattr(doctor, "check_python", lambda ctx: ("ok", "3.12", ""))
    assert doctor.main([]) == doctor.EXIT_OK
    fake_heavy(monkeypatch, check_pip=("warn", "конфликт", "python main.py --upgrade --latest"))
    assert doctor.main([]) == doctor.EXIT_DEGRADED
    assert "→ python main.py --upgrade --latest" in capsys.readouterr().out
    fake_heavy(monkeypatch, check_chromium=("fail", "не запустился", "playwright install"))
    assert doctor.main(["--json"]) == doctor.EXIT_FAILED
    data = json.loads(capsys.readouterr().out)
    assert data["exit_code"] == 1 and {c["name"]: c["status"] for c in data["checks"]}["Chromium"] == "fail"
    assert doctor.main(["--quick", "--json"]) == doctor.EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert {c["name"]: c["status"] for c in data["checks"]}["Chromium"] == "skip"


def test_doctor_detects_code_older_than_database(dataset):
    from parser.db import initialize_database

    initialize_database().close()
    status, text, _hint = doctor.check_databases({})
    assert status == "ok" and "quick_check ok" in text
    conn = sqlite3.connect(config.db_path())
    conn.execute("INSERT INTO schema_migrations (version, name, applied_at) VALUES (999, 'future', 'x')")
    conn.commit()
    conn.close()
    status, text, hint = doctor.check_databases({})
    assert status == "fail" and "код старее базы" in text and "--upgrade" in hint


def test_doctor_hash_cache_and_requirements(dataset, tmp_path, monkeypatch):
    path = tmp_path / "w.bin"
    path.write_bytes(b"abc")
    cache: dict = {}
    first = doctor.cached_sha256(str(path), cache)
    calls = []
    monkeypatch.setattr(doctor, "_sha256", lambda p: calls.append(p) or "x")
    assert doctor.cached_sha256(str(path), cache) == first and calls == []  # из кэша
    assert doctor.cached_sha256(str(path), cache, deep=True) == "x" and calls  # --deep
    req = tmp_path / "r.txt"
    req.write_text("# c\n-r other.txt\nnumpy>=1.24  # x\nopencv-python-headless>=4.8\nplain\n")
    assert doctor.parse_requirements(str(req)) == [("numpy", "1.24"), ("opencv-python-headless", "4.8"),
                                                   ("plain", None)]


def test_doctor_judges_smoke_run():
    good = {"profile": "fast", "loaded": ["yunet", "sface"], "skipped": {},
            "detectors": {"yunet": 1}, "embedders": {"sface": {"norm": 1.0, "flip_cos": 0.8}}}
    assert doctor.judge_smoke(good)[0] == "ok"
    assert doctor.judge_smoke({**good, "detectors": {"yunet": 0}})[0] == "fail"
    assert doctor.judge_smoke({**good, "embedders": {"sface": {"norm": 3.0, "flip_cos": 0.8}}})[0] == "fail"
    assert doctor.judge_smoke({**good, "embedders": {"sface": {"norm": 1.0, "flip_cos": 0.1}}})[0] == "fail"
    skipped = {**good, "skipped": {"clip_b32": "нет весов"}}
    assert doctor.judge_smoke(skipped, critical={"yunet", "sface"})[0] == "warn"
    assert doctor.judge_smoke(skipped, critical={"clip_b32"})[0] == "fail"


def test_doctor_runs_without_project_dependencies_check(dataset):
    """``python main.py --doctor`` доходит до doctor раньше проверки зависимостей."""
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), "--doctor", "--help"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "Самопроверка" in proc.stdout


@pytest.mark.skipif(os.environ.get("PHOTO_PARSER_REAL_DOCTOR") != "1",
                    reason="настоящие модели и Chromium: PHOTO_PARSER_REAL_DOCTOR=1")
def test_doctor_real_smoke(dataset):  # pragma: no cover — ручная проверка на машине с моделями
    status, text, _ = doctor.check_models_smoke({"choice": {"analysis": True}})
    assert status in ("ok", "warn"), text
