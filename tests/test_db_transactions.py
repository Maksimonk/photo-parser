"""Транзакции Database: настоящая ошибка не подменяется «cannot rollback», после сбоя COMMIT
соединение снова открывает транзакции (п. 7 разбора 04.12.2026)."""

from __future__ import annotations

import sqlite3

import pytest

from parser.db.connection import Database, DatabaseError


def _db(tmp_path) -> Database:
    db = Database(str(tmp_path / "t.sqlite"))
    db.execute("CREATE TABLE t (x BLOB)")
    return db


def test_disk_full_inside_transaction_keeps_the_real_error(tmp_path):
    db = _db(tmp_path)
    try:
        pages = int(db.query_one("PRAGMA page_count")[0])
        db.execute(f"PRAGMA max_page_count = {pages + 2}")  # «диск полон» через пару страниц
        with pytest.raises(DatabaseError) as info:
            with db.transaction():
                for _ in range(50):
                    db.execute("INSERT INTO t VALUES (?)", (b"x" * 8192,))
        text = str(info.value).lower()
        assert "full" in text and "cannot rollback" not in text
        assert not db.conn.in_transaction
        db.execute("PRAGMA max_page_count = 1073741823")
        with db.transaction():  # соединение живо
            db.execute("INSERT INTO t VALUES (?)", (b"ok",))
        assert db.query_one("SELECT COUNT(*) FROM t")[0] == 1
    finally:
        db.close()


def test_failed_commit_leaves_connection_usable(tmp_path):
    db = Database(str(tmp_path / "fk.sqlite"))
    try:
        db.execute("CREATE TABLE p (id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE c (pid INTEGER REFERENCES p(id) DEFERRABLE INITIALLY DEFERRED)")
        with pytest.raises(DatabaseError, match="COMMIT"):
            with db.transaction():
                db.execute("INSERT INTO c VALUES (42)")  # внешний ключ проверится только на COMMIT
        assert not db.conn.in_transaction
        with db.transaction():
            db.execute("INSERT INTO p VALUES (1)")
            db.execute("INSERT INTO c VALUES (1)")
        assert db.query_one("SELECT COUNT(*) FROM c")[0] == 1
        assert db.query_one("SELECT COUNT(*) FROM p")[0] == 1
    finally:
        db.close()


def test_leftover_open_transaction_does_not_block_new_ones(tmp_path):
    db = _db(tmp_path)
    try:
        db.conn.execute("BEGIN")  # хвост чужого кода на том же соединении
        db.conn.execute("INSERT INTO t VALUES (1)")
        with db.transaction():
            db.execute("INSERT INTO t VALUES (2)")
        assert [r[0] for r in db.query_all("SELECT x FROM t")] == [2]
    finally:
        db.close()


def test_nested_rollback_still_rolls_back_everything(tmp_path):
    db = _db(tmp_path)
    try:
        with pytest.raises(RuntimeError):
            with db.transaction():
                db.execute("INSERT INTO t VALUES (1)")
                with db.transaction():
                    db.execute("INSERT INTO t VALUES (2)")
                    raise RuntimeError("стоп")
        assert db.query_one("SELECT COUNT(*) FROM t")[0] == 0
        assert not db.conn.in_transaction
    finally:
        db.close()


def test_wal_size_is_limited():
    conn = Database(":memory:")
    try:
        assert int(conn.query_one("PRAGMA journal_size_limit")[0]) == 67108864
    finally:
        conn.close()
    assert sqlite3.sqlite_version_info >= (3, 8, 0)
