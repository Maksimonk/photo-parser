"""``parser.health`` (F9): контракт ``collect(data_dir, deep=False)``, уровни проверок и коды выхода для cron."""

from __future__ import annotations

import json
import os
import time
from collections import namedtuple

import pytest

from parser import config, health, service
from parser import db_maintenance as dm
from parser.db import Database, initialize_database


@pytest.fixture(autouse=True)
def _no_real_service(monkeypatch):
    # на сервере владельца служба может стоять по-настоящему — проверки не должны её видеть
    monkeypatch.setattr(service, "installed", lambda: False)


def _by_name(result: dict) -> dict:
    return {c["name"]: c for c in result["checks"]}


def _make_bases() -> None:
    initialize_database().close()


def test_contract_shape_on_empty_data_dir():
    result = health.collect(config.data_root())
    assert set(result) == {"ok", "checks", "at"}
    assert result["ok"] is True
    for check in result["checks"]:
        assert set(check) == {"name", "ok", "level", "detail"}
        assert check["level"] in ("ok", "warn", "fail")
        assert check["ok"] == (check["level"] != "fail")
    assert health.exit_code(result) == health.EXIT_OK


def test_missing_daily_copies_warn_then_ok_after_backup():
    _make_bases()
    check = _by_name(health.collect())["Копии баз"]
    assert check["level"] == "warn" and "ежедневных копий нет" in check["detail"]
    for path in (config.db_path(), config.analysis_db_path()):
        dm.backup_daily(path)
    assert _by_name(health.collect())["Копии баз"]["level"] == "ok"


def test_data_dir_may_be_the_database_folder():
    _make_bases()
    a = _by_name(health.collect(config.data_root()))
    b = _by_name(health.collect(config.database_dir()))
    assert a.keys() == b.keys()
    assert a["Копии баз"]["detail"] == b["Копии баз"]["detail"]


def test_errors_in_last_hour(monkeypatch):
    from parser import errors

    monkeypatch.setattr(health, "ERRORS_WARN", 3)
    monkeypatch.setattr(health, "ERRORS_FAIL", 5)
    for i in range(3):
        errors.report("x", f"w{i}", "boom", quiet=True)
    assert _by_name(health.collect())["Ошибки за час"]["level"] == "warn"
    for i in range(2):
        errors.report("x", f"v{i}", "boom", quiet=True)
    result = health.collect()
    assert _by_name(result)["Ошибки за час"]["level"] == "fail"
    assert result["ok"] is False and health.exit_code(result) == health.EXIT_FAIL


def test_interrupted_upgrade_is_a_failure():
    from parser import upgrade

    os.makedirs(os.path.dirname(upgrade.state_path()), exist_ok=True)
    with open(upgrade.state_path(), "w", encoding="utf-8") as fh:
        json.dump({"status": "running", "step": "6. миграции", "pid": 2 ** 22 + 12345,
                   "backup": "/x/backups/upgrade-1", "updated_at": "04.12.2026 10:00:00 UTC"}, fh)
    check = _by_name(health.collect())["Обновление"]
    assert check["level"] == "fail"
    assert "прервано" in check["detail"] and "6. миграции" in check["detail"]


def test_stale_running_heartbeat_warns_when_nothing_collects():
    _make_bases()
    db = Database(config.db_path())
    try:
        db.execute("INSERT INTO runs (status, started_at, heartbeat_at, host) VALUES ('running', 'x', ?, NULL)",
                   (time.time() - 3 * 3600,))
    finally:
        db.close()
    check = _by_name(health.collect())["Прогоны сбора"]
    assert check["level"] == "warn" and "без признаков жизни" in check["detail"]


def test_low_disk_space_fails(monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(health.shutil, "disk_usage", lambda _p: usage(10**12, 10**12, 100 * 2**20))
    check = _by_name(health.collect())["Место на диске"]
    assert check["level"] == "fail"


def test_a_crashing_check_becomes_a_warning(monkeypatch):
    def boom(_p, _now):
        raise RuntimeError("сломалось")

    monkeypatch.setattr(health, "CHECKS", health.CHECKS + (boom,))
    result = health.collect()
    bad = [c for c in result["checks"] if c["name"] == "boom"]
    assert bad and bad[0]["level"] == "warn" and "сломалось" in bad[0]["detail"]


def test_deep_adds_database_check():
    _make_bases()
    names = [c["name"] for c in health.collect(deep=True)["checks"]]
    assert "Базы (глубоко)" in names
    deep = _by_name(health.collect(deep=True))["Базы (глубоко)"]
    assert deep["level"] == "ok", deep


def test_cli_json_and_exit_code(capsys):
    from parser.cli import main

    _make_bases()
    code = main(["health", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == data["exit_code"] == health.EXIT_WARN  # копий ещё нет
    assert {c["name"] for c in data["checks"]} >= {"Служба", "Копии баз", "Обновление"}
    code = health.main([])
    out = capsys.readouterr().out
    assert code == health.EXIT_WARN and "Есть предупреждения" in out
