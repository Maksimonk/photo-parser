"""Пароль для --clean-all и работа с .env."""

from __future__ import annotations

import os


from parser.clean import (
    CLEAN_PASSWORD_ENV,
    clean_all_dataset,
    hash_password,
    set_clean_password,
    stored_password_hash,
    verify_password,
)
from parser.envfile import load_dotenv, read_env_file, upsert_env_value


def test_hash_password_roundtrip():
    stored = hash_password("secret")
    assert verify_password("secret", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("secret", "not-a-hash")


def test_upsert_env_preserves_other_keys(tmp_path):
    path = tmp_path / ".env"
    path.write_text("FOO=1\nBAR=2\n", encoding="utf-8")
    upsert_env_value(str(path), "BAR", "changed")
    upsert_env_value(str(path), "BAZ", "3")
    values = read_env_file(str(path))
    assert values == {"FOO": "1", "BAR": "changed", "BAZ": "3"}


def test_load_dotenv_does_not_override_existing_env(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("PHOTO_PARSER_DATA_DIR=/from-file\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_DATA_DIR", "/from-process")
    load_dotenv(str(path))
    assert os.environ["PHOTO_PARSER_DATA_DIR"] == "/from-process"


def test_set_clean_password_writes_hash(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    monkeypatch.setenv("PHOTO_PARSER_ENV", str(env_path))
    monkeypatch.delenv(CLEAN_PASSWORD_ENV, raising=False)

    written = set_clean_password("s3cret", env_path=str(env_path))
    assert written == str(env_path)
    stored = stored_password_hash()
    assert stored and verify_password("s3cret", stored)
    assert "s3cret" not in env_path.read_text(encoding="utf-8")


def test_clean_all_removes_db_and_raw_dirs(dataset):
    from parser.db import initialize_database

    db = initialize_database()
    db_path = db.path
    db.close()

    from parser import config

    analysis = config.analysis_db_path()
    raw_all = dataset / "collector" / "raw_all"
    raw_run = dataset / "collector" / "raw_run" / "run_1"
    sorted_cats = dataset / "collector" / "sorted_by_categories"
    raw_all.mkdir(parents=True)
    raw_run.mkdir(parents=True)
    sorted_cats.mkdir(parents=True)
    (raw_all / "photo.jpg").write_bytes(b"x")
    (raw_run / "photo.jpg").write_bytes(b"x")
    (sorted_cats / "keep").mkdir()
    wal = f"{db_path}-wal"
    open(wal, "wb").close()
    lock = dataset / "database" / "run" / "dashboard.lock"  # замки — в run/ (D-096)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("{}", encoding="utf-8")
    errors_log = dataset / "database" / "errors.log"
    errors_log.write_text("old\n", encoding="utf-8")
    console_log = dataset / "database" / "console.log"
    console_log.write_text("[*] hi\n", encoding="utf-8")
    activity_log = dataset / "database" / "activity.log"
    activity_log.write_text("# at\tlevel\taction\twhere\tdetail\n", encoding="utf-8")

    removed = clean_all_dataset()
    assert db_path in removed and wal in removed
    assert str(lock) in removed
    assert str(errors_log) in removed
    assert str(console_log) in removed
    assert str(activity_log) in removed
    assert not os.path.exists(lock)
    assert not os.path.exists(errors_log)
    assert not os.path.exists(console_log)
    assert not os.path.exists(activity_log)
    assert analysis in removed or not os.path.exists(analysis)
    assert str(dataset / "collector" / "raw_all") in removed
    assert str(dataset / "collector" / "raw_run") in removed
    assert str(sorted_cats) in removed
    assert not os.path.exists(db_path)
    assert not os.path.exists(analysis)
    assert not os.path.isdir(dataset / "collector" / "raw_all")
    assert not os.path.isdir(dataset / "collector" / "raw_run")
    assert not os.path.isdir(sorted_cats)


def test_clean_all_lists_what_it_leaves(dataset, monkeypatch):
    """--clean-all не удаляет карантин, orphans, видео и photos — но перечисляет их с объёмом."""
    from parser.clean import clean_all_leftovers

    monkeypatch.delenv("PHOTO_PARSER_PHOTOS_DIR", raising=False)
    quarantine = dataset / "collector" / "deleted" / "20261201-120000"
    quarantine.mkdir(parents=True)
    (quarantine / "a.jpg").write_bytes(b"x" * 100)
    (dataset / "collector" / "orphans").mkdir(parents=True)  # пустая — не показываем
    photos = dataset / "photos" / "all"
    photos.mkdir(parents=True)
    (photos / "b.jpg").write_bytes(b"y" * 10)

    clean_all_dataset()
    left = {os.path.basename(path): (files, size) for path, _what, files, size in clean_all_leftovers()}
    assert left == {"deleted": (1, 100), "photos": (1, 10)}
    assert (quarantine / "a.jpg").exists()


def test_ensure_clean_password_offers_set_on_enter(tmp_path, monkeypatch):
    from parser.clean import ensure_clean_password

    env_path = tmp_path / ".env"
    monkeypatch.setenv("PHOTO_PARSER_ENV", str(env_path))
    monkeypatch.delenv(CLEAN_PASSWORD_ENV, raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "")
    monkeypatch.setattr("parser.clean.getpass", lambda _prompt="": "new-pass")

    ensure_clean_password()
    stored = stored_password_hash()
    assert stored and verify_password("new-pass", stored)


def test_menu_quit_immediately(dataset, monkeypatch):
    from parser.menu import run_menu

    monkeypatch.setattr("builtins.input", lambda _prompt="": "0")
    code = run_menu(
        print_db_stats=lambda *a, **k: None,
        run_capture=lambda *a, **k: 0,
        make_capture_args=lambda **k: None,
    )
    assert code == 0
