"""SQLite connection: PRAGMA tuning, nestable transactions, one writer per process."""

from __future__ import annotations

import os
import pathlib
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

# десятки вкладок двух-трёх параллельных сборов, загрузчики и анализ пишут в одну базу: 10 с ожидания
# записи не хватало — вкладка падала с «database is locked» и больше не поднималась (D-101)
DEFAULT_BUSY_TIMEOUT_MS = 30_000

# RETURNING появился в SQLite 3.35; ниже используем fallback-SELECT
SUPPORTS_RETURNING = sqlite3.sqlite_version_info >= (3, 35, 0)


def is_transient_db_error(exc: BaseException) -> bool:
    """«База занята» (соседи пишут дольше busy_timeout) — проходит сама, повторить позже."""
    # своя обёртка ``DatabaseError`` прячет исходную ошибку sqlite в ``__cause__``
    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, (sqlite3.OperationalError, DatabaseError)):
            text = str(exc).lower()
            if "locked" in text or "busy" in text:
                return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


class DatabaseError(RuntimeError):
    """Ошибка уровня БД, уже с понятным текстом для CLI."""


class Database:
    """Одно соединение на процесс + блокировка на запись.

    Парсер однопроцессный, но Playwright дергает колбэки из своего потока,
    поэтому соединение создаётся с ``check_same_thread=False`` и все запросы
    идут через ``RLock``: так исключены и гонки, и «database is locked».
    """

    def __init__(
        self,
        path: str,
        *,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        wal: bool = True,
        read_only: bool = False,
    ):
        """``read_only``: SQLite ``mode=ro`` — ни записи, ни миграций, ни checkpoint
        WAL при закрытии (байты файла БД не меняются). Для status/verify/dry-run."""
        self.path = path
        self.read_only = read_only
        parent = os.path.dirname(os.path.abspath(path))
        if read_only:
            if not os.path.isfile(path):
                raise DatabaseError(f"Нет файла БД: {path}")
        elif parent:
            os.makedirs(parent, exist_ok=True)
        try:
            self.conn = sqlite3.connect(
                f"{pathlib.Path(os.path.abspath(path)).as_uri()}?mode=ro" if read_only else path,
                uri=read_only,
                timeout=busy_timeout_ms / 1000,
                # автокоммит: границы транзакций задаём сами через transaction()
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.Error as e:
            raise DatabaseError(f"Не удалось открыть БД {path}: {e}") from e
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._depth = 0
        if read_only:
            self.conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        else:
            self._apply_pragmas(busy_timeout_ms, wal)

    def _apply_pragmas(self, busy_timeout_ms: int, wal: bool) -> None:
        pragmas = [
            # WAL: читатели не блокируют писателя — можно смотреть БД во время сбора
            ("journal_mode", "WAL") if wal else ("journal_mode", "DELETE"),
            # NORMAL вместо FULL: на порядок быстрее вставки, при падении процесса
            # теряется максимум последняя транзакция (файлы-картинки при этом целы)
            ("synchronous", "NORMAL"),
            # duplicate_of ссылается на images(image_id) — без этого FK не проверяется
            ("foreign_keys", "ON"),
            ("busy_timeout", str(busy_timeout_ms)),
            ("temp_store", "MEMORY"),
            # 64 МБ страничного кэша: хватает на индексы при десятках млн строк
            ("cache_size", "-65536"),
            # после контрольной точки -wal обрезается до 64 МБ, а не остаётся размером с пик записи
            ("journal_size_limit", "67108864"),
        ]
        for name, value in pragmas:
            try:
                self.conn.execute(f"PRAGMA {name}={value}")
            except sqlite3.Error:
                # WAL недоступен на некоторых сетевых ФС — работаем дальше на journal
                continue

    # --- запросы -------------------------------------------------------------

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            try:
                return self.conn.execute(sql, params)
            except sqlite3.Error as e:
                raise DatabaseError(f"SQL error: {e}\n{sql}") from e

    def execute_returning(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """``INSERT/UPDATE … RETURNING``: выполнить и дочитать строки под замком.

        Соединение общее для потоков (обработчик Playwright, загрузчик). Если
        дочитывать курсор вне замка, другой поток успеет выполнить свой запрос на
        том же соединении посреди незавершённого оператора — изменение уже
        применено, а строка до вызывающего не доходит («захват» теряется).
        """
        with self._lock:
            try:
                return self.conn.execute(sql, params).fetchall()
            except sqlite3.Error as e:
                raise DatabaseError(f"SQL error: {e}\n{sql}") from e

    # дочитывать под замком: недочитанный SELECT держит снимок чтения, и запись другого потока
    # на том же соединении получает «database is locked» сразу, без busy_timeout (снимок устарел);
    # к тому же потоки перемешивали курсоры («another row available»)
    def query_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            try:
                cur = self.conn.execute(sql, params)
                try:
                    return cur.fetchone()
                finally:
                    cur.close()
            except sqlite3.Error as e:
                raise DatabaseError(f"SQL error: {e}\n{sql}") from e

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            try:
                return self.conn.execute(sql, params).fetchall()
            except sqlite3.Error as e:
                raise DatabaseError(f"SQL error: {e}\n{sql}") from e

    # --- версия схемы --------------------------------------------------------

    @property
    def user_version(self) -> int:
        """``PRAGMA user_version``: зеркало последней применённой миграции."""
        row = self.query_one("PRAGMA user_version")
        return int(row[0]) if row else 0

    @user_version.setter
    def user_version(self, value: int) -> None:
        # PRAGMA не принимает параметры: только целое из кода, не ввод пользователя
        self.execute(f"PRAGMA user_version = {int(value)}")

    # --- транзакции ----------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator["Database"]:
        """Вложенные вызовы объединяются в одну внешнюю транзакцию.

        BEGIN IMMEDIATE берёт запись сразу: писатель узнаёт о конфликте на входе,
        а не после накопленных изменений.
        """
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                if self.conn.in_transaction:
                    # хвост прошлой неудачи (COMMIT упал вне этого объекта, ручной BEGIN): иначе
                    # «cannot start a transaction within a transaction» до перезапуска процесса
                    self._rollback_quietly()
                self.conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self
            except BaseException:
                self._depth -= 1
                if outermost:
                    # SQLite сам откатывает транзакцию при «database or disk is full», I/O-ошибке и
                    # т. п.: ROLLBACK без открытой транзакции дал бы «cannot rollback» и подменил бы
                    # настоящую причину
                    self._rollback_quietly()
                raise
            else:
                self._depth -= 1
                if outermost:
                    try:
                        self.conn.execute("COMMIT")
                    except sqlite3.Error as e:
                        # COMMIT не прошёл (отложенный внешний ключ, диск полон, база занята): транзакция
                        # может остаться открытой — откатить, чтобы соединение могло начинать новые
                        self._rollback_quietly()
                        raise DatabaseError(f"COMMIT не прошёл: {e}") from e

    def _rollback_quietly(self) -> None:
        """Откатить, только если транзакция открыта; ошибка отката не заслоняет исходную."""
        if not self.conn.in_transaction:
            return
        try:
            self.conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    # --- жизненный цикл ------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if not self.read_only:
                try:
                    # даёт планировщику свежую статистику для следующих запусков
                    # (только у пишущего соединения: чтение базу не трогает); analysis_limit — на
                    # SQLite < 3.46 без него optimize мог запустить полный ANALYZE под замком записи
                    self.conn.execute("PRAGMA analysis_limit=400")
                    self.conn.execute("PRAGMA optimize")
                except sqlite3.Error:
                    pass
            self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
