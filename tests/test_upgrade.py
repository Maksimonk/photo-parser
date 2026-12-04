"""python main.py --upgrade: проверки, копия баз, git pull --ff-only, миграции, модели."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess

import pytest

from parser import config, upgrade
from parser.locks import ProcessLock

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="нужен git")


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    """Сервер (bare), рабочая копия пользователя и копия «разработчика»."""
    server = tmp_path / "server.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(server))
    dev = tmp_path / "dev"
    git(tmp_path, "clone", str(server), str(dev))
    (dev / "README.md").write_text("v1\n")
    git(dev, "add", ".")
    git(dev, "commit", "-m", "v1")
    git(dev, "push", "-q", "origin", "HEAD:main")
    user = tmp_path / "user"
    git(tmp_path, "clone", str(server), str(user))
    return server, dev, user


def lines():
    out = []
    return out, upgrade.Report(log_path=None, out=out.append)


def test_preflight_refuses_and_changes_nothing(repos, monkeypatch):
    _server, _dev, user = repos
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    assert upgrade.preflight(str(user), pull=True, deps=True)[0] == "ok"
    monkeypatch.setattr(upgrade, "in_venv", lambda: False)
    with pytest.raises(upgrade.UpgradeRefused, match="виртуального окружения"):
        upgrade.preflight(str(user), pull=True, deps=True)
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    (user / "README.md").write_text("моя правка\n")
    with pytest.raises(upgrade.UpgradeRefused, match="ваши правки"):
        upgrade.preflight(str(user), pull=True, deps=True)
    assert upgrade.preflight(str(user), pull=False, deps=True)[0] == "ok"  # --skip-pull
    git(user, "checkout", "README.md")
    with ProcessLock(config.collector_lock_path(), purpose="test"):
        with pytest.raises(upgrade.UpgradeRefused, match="сбор"):
            upgrade.preflight(str(user), pull=True, deps=True)


def _make_db(path, rows=3):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x)")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    conn.commit()
    return conn  # открыто: часть данных ещё в -wal


def test_backup_is_consistent_and_rotated(repos):
    _server, _dev, user = repos
    conn = _make_db(config.db_path(), rows=5)
    with open(os.path.join(config.database_dir(), "settings.json"), "w") as fh:
        fh.write('{"x": 1}')
    os.makedirs(os.path.join(config.database_dir(), "block"), exist_ok=True)
    open(os.path.join(config.database_dir(), "block", "domains.txt"), "w").close()
    status, text, dest = upgrade.backup(str(user), stamp="20261012T000000Z")
    conn.close()
    commit = git(user, "rev-parse", "HEAD")
    name = os.path.basename(dest)
    assert status == "ok" and name.startswith("code-20") and f"_{commit[:7]}__saved-2026-10-12_00-00-00Z" in name
    copy = sqlite3.connect(os.path.join(dest, "database.sqlite"))
    assert copy.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 5  # с данными из WAL
    copy.close()
    manifest = json.load(open(os.path.join(dest, "manifest.json")))
    assert manifest["git_commit"] == git(user, "rev-parse", "HEAD")
    assert "settings.json" in manifest["files"] and os.path.isfile(os.path.join(dest, "block", "domains.txt"))
    for i in range(12):
        upgrade.backup(str(user), stamp=f"20261013T0000{i:02d}Z", keep=0)
    assert len(os.listdir(os.path.dirname(dest))) == 13  # keep=0 — хранятся все
    upgrade.prune_backups(os.path.dirname(dest), 10)
    kept = sorted(os.listdir(os.path.dirname(dest)))
    assert len(kept) == 10 and max(kept, key=upgrade._saved_key).endswith("saved-2026-10-13_00-00-11Z")
    upgrade.backup(str(user), stamp="20261014T000000Z")  # по умолчанию — 3 последние (решение 04.12.2026)
    kept = sorted(os.listdir(os.path.dirname(dest)))
    assert len(kept) == 3 and max(kept, key=upgrade._saved_key).endswith("saved-2026-10-14_00-00-00Z")
    assert not any(n.endswith(".partial") for n in kept)


def test_pull_fast_forward_and_divergence(repos):
    _server, dev, user = repos
    out, report = lines()
    assert "уже последняя" in upgrade.pull(str(user), report)[1]
    (dev / "new.txt").write_text("x")
    git(dev, "add", ".")
    git(dev, "commit", "-m", "feat: новое")
    git(dev, "push", "-q", "origin", "HEAD:main")
    status, text, old, new = upgrade.pull(str(user), report)
    assert status == "ok" and old != new and "коммитов 1" in text
    assert any("feat: новое" in line for line in out)
    # локальный коммит пользователя + новый на сервере: ff невозможен — остановка, история цела
    (user / "mine.txt").write_text("y")
    git(user, "add", ".")
    git(user, "commit", "-m", "local")
    (dev / "other.txt").write_text("z")
    git(dev, "add", ".")
    git(dev, "commit", "-m", "remote")
    git(dev, "push", "-q", "origin", "HEAD:main")
    before = git(user, "rev-parse", "HEAD")
    with pytest.raises(RuntimeError, match="ff-only"):
        upgrade.pull(str(user), report)
    assert git(user, "rev-parse", "HEAD") == before


def test_stage_one_hands_over_to_new_code(repos, monkeypatch):
    _server, _dev, user = repos
    monkeypatch.setattr(upgrade, "in_venv", lambda: True)
    calls = []
    monkeypatch.setattr(upgrade, "install_libraries", lambda *a, **k: ("ok", "библиотеки"))
    monkeypatch.setattr(upgrade, "install_browser", lambda *a, **k: ("ok", "браузер"))
    monkeypatch.setattr(upgrade.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    out = []
    assert upgrade.main(["--upgrade", "--skip-models"], out=out.append, root=str(user)) == 0
    cmd = calls[0]
    assert cmd[1].endswith("main.py") and "--upgrade-finish" in cmd and "--skip-models" in cmd
    assert cmd[cmd.index("--upgrade-from") + 1] == git(user, "rev-parse", "HEAD")
    steps = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--upgrade-step"]
    assert [s.split("|")[2] for s in steps] == ["1. Проверки", "2. Резервная копия", "3. Код (git pull)",
                                                 "4. Библиотеки", "5. Браузер"]
    assert os.path.isfile(os.path.join(config.database_dir(), "upgrade.log"))


def test_refusal_returns_code_2_without_backup(repos, monkeypatch):
    _server, _dev, user = repos
    monkeypatch.setattr(upgrade, "in_venv", lambda: False)
    out = []
    assert upgrade.main(["--upgrade"], out=out.append, root=str(user)) == upgrade.EXIT_REFUSED
    assert not os.path.isdir(os.path.join(config.database_dir(), "backups"))
    assert any("ничего не изменено" in line for line in out)


def test_finish_migrates_and_checks(tmp_path, monkeypatch):
    out = []
    report = upgrade.Report(log_path=str(tmp_path / "u.log"), out=out.append)
    args = argparse.Namespace(upgrade_step=["ok|1.0|1. Проверки|ok"], skip_models=True, skip_doctor=True,
                              upgrade_backup=str(tmp_path / "b"), upgrade_from="abc")
    code = upgrade.finish(args, report)
    names = [s.name for s in report.steps]
    assert names == ["1. Проверки", "6. Миграции баз", "6б. Сырые файлы по номерам", "6в. Категории сайтов",
                     "7. Модели анализа", "7б. Наборы для выбора моделей", "8. Проверка"]
    assert report.steps[1].status == "ok" and "миграций" in report.steps[1].detail
    assert code == 0 and os.path.isfile(config.db_path()) and os.path.isfile(config.analysis_db_path())
    # второй раз — схемы уже последние
    report2 = upgrade.Report(log_path=None, out=out.append)
    upgrade.finish(argparse.Namespace(upgrade_step=None, skip_models=True, skip_doctor=True, upgrade_backup=None,
                                      upgrade_from=None), report2)
    assert "уже последние" in report2.steps[0].detail


def test_models_step_replaces_broken_weights(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from parser.analysis import models

    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "m"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "s.json"))
    with open(tmp_path / "s.json", "w") as fh:
        # фильтр позы выключен: его веса (configs/pose_selected.yaml) здесь не проверяются
        json.dump({"profile": "fast", "disable_models": ["arcface", "genderage", "mivolo", "mp_landmarker",
                                                          "parsing_r18"], "pose_filter": False}, fh)
    os.makedirs(tmp_path / "m", exist_ok=True)
    (tmp_path / "m" / models.get_spec("yunet").filename).write_bytes(b"broken")
    fetched = []
    monkeypatch.setattr(models, "download_model", lambda name, force=False, log=print: fetched.append((name, force)))
    out = []
    status, text = upgrade.update_models(upgrade.Report(log_path=None, out=out.append))
    assert fetched == [("yunet", True)] and "битых 1" in text


def test_repeated_update_downloads_nothing_already_present(monkeypatch):
    """Повторное обновление: веса на месте и sha256 сходится, наборы готовы — ничего не качается заново."""
    pytest.importorskip("cv2")
    from parser.analysis import datasets, models

    def no_download(*_a, **_k):
        raise AssertionError("скачивание при всё на месте")

    monkeypatch.setattr(models, "is_available", lambda _name, *_a: True)
    monkeypatch.setattr(models, "verify_model", lambda _name, *_a: True)
    monkeypatch.setattr(models, "download_model", no_download)
    monkeypatch.setattr(datasets, "is_ready", lambda _name: True)
    monkeypatch.setattr(datasets, "download_dataset", no_download)
    out = []
    status, text = upgrade.update_models(upgrade.Report(log_path=None, out=out.append))
    assert status == "ok" and "скачано 0" in text and "все на месте" in text
    status, text = upgrade.update_datasets(upgrade.Report(log_path=None, out=out.append))
    assert status == "ok" and "скачано 0" in text


def test_browser_step_retries_with_long_timeout(monkeypatch, tmp_path):
    runs = []

    def fake_run(cmd, **kw):
        runs.append(kw["env"]["PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT"])
        ok = len(runs) == 3
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, "", "" if ok else "Error: timed out after 30000ms")

    from parser import browsers

    # системные библиотеки Chromium (Linux) — отдельный тест в test_linux_server
    monkeypatch.setattr(browsers, "missing_system_packages", lambda: [])
    monkeypatch.setattr(upgrade.subprocess, "run", fake_run)
    out = []
    status, _ = upgrade.install_browser(str(tmp_path), upgrade.Report(out=out.append), pause=0)
    assert status == "ok" and runs == ["600000"] * 3
    runs.clear()
    monkeypatch.setattr(upgrade.subprocess, "run", lambda cmd, **kw: (runs.append(1), subprocess.CompletedProcess(
        cmd, 1, "", "timeout"))[1])
    status, text = upgrade.install_browser(str(tmp_path), upgrade.Report(out=out.append), attempts=2, pause=0)
    assert status == "fail" and "повторите" in text and len(runs) == 2


def test_backups_never_land_in_git(repos, monkeypatch):
    """Папка данных внутри репозитория без .gitignore — копию не делаем (ушла бы в GitHub)."""
    _server, _dev, user = repos
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", str(user / "mydata"))
    with pytest.raises(upgrade.UpgradeRefused, match="gitignore"):
        upgrade.backup(str(user))
    (user / ".gitignore").write_text("backups/\n")
    status, _text, dest = upgrade.backup(str(user))
    assert status == "ok" and git(user, "status", "--porcelain", "--untracked-files=all") == "?? .gitignore"


def test_pull_without_upstream_says_so(repos):
    _server, _dev, user = repos
    git(user, "switch", "-q", "-c", "local-only")
    _out, report = lines()
    with pytest.raises(RuntimeError, match="upstream"):
        upgrade.pull(str(user), report)
