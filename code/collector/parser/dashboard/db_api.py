"""Страница «Базы данных»: только чтение обеих SQLite (сбор и анализ).

Безопасность: соединения ``mode=ro`` + ``PRAGMA query_only = ON``; имена таблиц и
колонок из запроса сверяются со ``sqlite_master`` / ``pragma_table_info`` и только
потом попадают в SQL (в кавычках); значения — всегда параметрами. Свободного SQL нет.
Долгие запросы прерываются по времени (progress handler).

Маршруты (server.py): ``GET /api/db``, ``/api/db/<db>/<table>/schema[?fill=1]``,
``/api/db/<db>/<table>/rows?after=&limit=&sort=&dir=&f.<col>=``, ``/api/db/<db>/<table>.csv``.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import pathlib
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from .. import data_dictionary as dd

DB_LABELS = {dd.COLLECTOR: "database.sqlite — сбор", dd.ANALYSIS: "analysis.sqlite — анализ лиц"}
PAGE_DEFAULT = 50
PAGE_MAX = 200
CSV_MAX_ROWS = 100_000
TEXT_MAX = 20_000          # длиннее — обрезается в просмотре (CSV — целиком)
ROWS_DEADLINE_S = 10.0
COUNT_DEADLINE_S = 2.0
FILL_DEADLINE_S = 30.0
FILL_TTL_S = 600.0
OFFSET_MAX = 1_000_000
_TEXT_TYPES = ("CHAR", "CLOB", "TEXT")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# --- соединение -------------------------------------------------------------------------


def db_paths(ctx: Any) -> dict[str, str]:
    return {dd.COLLECTOR: ctx.db_path, dd.ANALYSIS: ctx.analysis_path}


def _path_of(ctx: Any, name: str) -> str:
    paths = db_paths(ctx)
    if name not in paths:
        raise ApiError(404, f"нет базы «{name}»")
    path = paths[name]
    if not os.path.isfile(path):
        raise ApiError(404, f"файла базы нет: {os.path.basename(path)}")
    return path


def open_ro(path: str) -> sqlite3.Connection:
    """Только чтение: mode=ro (файл не создаётся и не меняется) + query_only."""
    uri = f"{pathlib.Path(os.path.abspath(path)).as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
    except sqlite3.Error as e:
        raise ApiError(503, f"база недоступна: {e}") from e
    return conn


class _Deadline:
    """Прервать запрос, если он идёт дольше ``seconds`` (sqlite3.OperationalError: interrupted)."""

    def __init__(self, conn: sqlite3.Connection, seconds: float):
        self.conn, self.until = conn, time.monotonic() + seconds

    def __enter__(self) -> "_Deadline":
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > self.until else 0, 20_000)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.conn.set_progress_handler(None, 0)


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


# --- схема ------------------------------------------------------------------------------


def objects(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    out = {}
    for name, type_, sql in conn.execute(
        "SELECT name, type, sql FROM sqlite_master WHERE type IN ('table', 'view') "
        "AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ):
        out[name] = {"type": type_, "sql": sql or ""}
    return out


def resolve_table(conn: sqlite3.Connection, name: str) -> dict[str, Any]:
    found = objects(conn).get(name)
    if found is None:
        raise ApiError(404, f"нет таблицы «{name}»")
    return {"name": name, **found}


def table_columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT cid, name, type, \"notnull\", dflt_value, pk FROM pragma_table_info(?) ORDER BY cid",
        (table,),
    ).fetchall()
    return [{"name": r[1], "type": r[2] or "", "notnull": bool(r[3]), "default": r[4], "pk": int(r[5])}
            for r in rows]


def table_indexes(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    out = []
    for _seq, name, unique, origin, partial in conn.execute(
        "SELECT seq, name, \"unique\", origin, partial FROM pragma_index_list(?)", (table,)
    ).fetchall():
        cols = [r[0] for r in conn.execute("SELECT name FROM pragma_index_info(?) ORDER BY seqno", (name,))]
        out.append({"name": name, "unique": bool(unique), "origin": origin, "partial": bool(partial),
                    "columns": cols})
    return out


def table_fks(conn: sqlite3.Connection, table: str) -> dict[str, dict[str, Any]]:
    return {r[0]: {"table": r[1], "column": r[2]} for r in conn.execute(
        'SELECT "from", "table", "to" FROM pragma_foreign_key_list(?)', (table,))}


def _has_rowid(obj: dict[str, Any]) -> bool:
    return obj["type"] == "table" and "WITHOUT ROWID" not in obj["sql"].upper()


def _key_columns(obj: dict[str, Any], cols: list[dict[str, Any]]) -> list[str]:
    """Ключ для постраничного просмотра: rowid, у WITHOUT ROWID — первичный ключ, у
    представлений — нет (просмотр по смещению)."""
    if obj["type"] != "table":
        return []
    if _has_rowid(obj):
        return ["rowid"]
    return [c["name"] for c in sorted((c for c in cols if c["pk"]), key=lambda c: c["pk"])]


def _sortable(obj: dict[str, Any], cols: list[dict[str, Any]], indexes: list[dict[str, Any]]) -> list[str]:
    """Сортировать можно только по ключу и по первой колонке полного (не частичного) индекса."""
    if obj["type"] != "table":
        return []
    names = {c["name"] for c in cols}
    out = []
    pk = [c["name"] for c in cols if c["pk"]]
    if _has_rowid(obj) and len(pk) == 1 and next(c for c in cols if c["name"] == pk[0])["type"].upper() == "INTEGER":
        out.append(pk[0])  # INTEGER PRIMARY KEY — это и есть rowid
    elif _has_rowid(obj):
        out.append("rowid")
    for index in indexes:
        first = index["columns"][0] if index["columns"] else None
        if not index["partial"] and first in names and first not in out:
            out.append(first)
    return out


# --- ссылки между таблицами (лицо, фото, человек) ------------------------------------------

_FACE_COLS = {"face_id", "face_a", "face_b", "best_face_id", "suggested_keep"}
_PERSON_COLS = {"person_id", "person_a", "person_b"}
_VIDEO_TABLES = {"videos", "analysis_videos"}


def column_link(kind: str, table: str, col: str) -> Optional[dict[str, Any]]:
    """Куда ведёт значение колонки: тип миниатюры и таблица для перехода."""
    if col in _FACE_COLS or (col == "group_key" and table in ("face_dup_groups", "face_dup_face_decisions")):
        return {"kind": "face", "db": dd.ANALYSIS, "table": "v_face_full", "col": "face_id"}
    if col in _PERSON_COLS:
        return {"kind": "person", "db": dd.ANALYSIS, "table": "persons", "col": "person_id"}
    if col in ("sha256", "near_dup_of") and table not in _VIDEO_TABLES:
        if kind == dd.ANALYSIS:
            return {"kind": "sha", "db": dd.ANALYSIS, "table": "analysis_images", "col": "sha256"}
        return {"kind": "sha", "db": dd.COLLECTOR, "table": "image_files", "col": "sha256"}
    if col == "video_sha256":
        return {"kind": "nav", "db": dd.ANALYSIS, "table": "analysis_videos", "col": "sha256"}
    if col in ("image_id", "duplicate_of"):
        return {"kind": "image", "db": dd.COLLECTOR, "table": "images", "col": "image_id"}
    if col in ("run_id", "last_run_id"):
        return {"kind": "nav", "db": dd.COLLECTOR, "table": "runs", "col": "run_id"}
    if col == "video_id":
        return {"kind": "nav", "db": dd.COLLECTOR, "table": "videos", "col": "video_id"}
    if col == "pair_id" and table != "face_pairs":
        return {"kind": "nav", "db": dd.ANALYSIS, "table": "face_pairs", "col": "pair_id"}
    if col == "rule_version" and table != "ensemble_rules":
        return {"kind": "nav", "db": dd.ANALYSIS, "table": "ensemble_rules", "col": "rule_version"}
    if col == "superseded_by":
        return {"kind": "nav", "db": kind, "table": table, "col": "id"}
    return None


# --- сводка по базам ----------------------------------------------------------------------

_list_cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
_fill_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def _file_signature(path: str) -> tuple[Any, ...]:
    sig: list[Any] = []
    for p in (path, path + "-wal"):
        try:
            st = os.stat(p)
            sig += [st.st_mtime_ns, st.st_size]
        except OSError:
            sig += [None, None]
    return tuple(sig)


def fmt_epoch(value: Any) -> Optional[str]:
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _stamp_sort_expr(col: str) -> str:
    """'дд.мм.гггг ЧЧ:ММ:СС UTC' и ISO → сортируемая строка 'гггг-мм-дд ЧЧ:ММ:СС'."""
    q = quote_ident(col)
    return (f"CASE WHEN {q} LIKE '__.__.____ %' THEN substr({q},7,4)||'-'||substr({q},4,2)||'-'||"
            f"substr({q},1,2)||' '||substr({q},12,8) ELSE replace(substr({q},1,19),'T',' ') END")


def _last_modified(conn: sqlite3.Connection, kind: str, table: str, cols: set[str]) -> Optional[str]:
    col = dd.TIME_COLUMNS.get(kind, {}).get(table)
    if not col or col not in cols:
        return None
    entry = dd.column(kind, table, col)
    unit = entry.unit if entry else None
    try:
        with _Deadline(conn, COUNT_DEADLINE_S):
            if unit == "epoch":
                row = conn.execute(f"SELECT MAX({quote_ident(col)}) FROM {quote_ident(table)}").fetchone()
                return fmt_epoch(row[0]) if row and row[0] is not None else None
            row = conn.execute(f"SELECT MAX({_stamp_sort_expr(col)}) FROM {quote_ident(table)}").fetchone()
    except sqlite3.Error:
        return None
    if not row or not row[0]:
        return None
    text = str(row[0])
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").strftime("%d.%m.%Y %H:%M:%S UTC")
    except ValueError:
        return text


def _sizes(conn: sqlite3.Connection) -> Optional[dict[str, int]]:
    """Байты по таблицам и индексам (dbstat); None — модуль dbstat недоступен."""
    try:
        with _Deadline(conn, 10.0):
            return {name: int(size) for name, size in conn.execute(
                "SELECT name, SUM(pgsize) FROM dbstat GROUP BY name")}
    except sqlite3.Error:
        return None


def describe_db(kind: str, path: str) -> dict[str, Any]:
    info: dict[str, Any] = {"name": kind, "label": DB_LABELS[kind], "file": os.path.basename(path),
                            "exists": os.path.isfile(path), "objects": []}
    if not info["exists"]:
        return info
    signature = _file_signature(path)
    with _cache_lock:
        cached = _list_cache.get(path)
    if cached and cached[0] == signature:
        return cached[1]
    info["size_bytes"] = sum(os.path.getsize(p) for p in (path, path + "-wal") if os.path.isfile(p))
    conn = open_ro(path)
    try:
        info["user_version"] = conn.execute("PRAGMA user_version").fetchone()[0]
        try:
            row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
            info["schema_version"] = row[0] if row else None
        except sqlite3.Error:
            info["schema_version"] = None
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        info["page_bytes"] = page_size * page_count
        sizes = _sizes(conn)
        info["dbstat"] = sizes is not None
        index_owner = {r[0]: r[1] for r in conn.execute(
            "SELECT name, tbl_name FROM sqlite_master WHERE type = 'index'")}
        for name, obj in objects(conn).items():
            cols = {c["name"] for c in table_columns(conn, name)}
            item: dict[str, Any] = {
                "name": name, "type": obj["type"], "description": dd.table_description(kind, name),
                "columns": len(cols),
            }
            try:
                with _Deadline(conn, COUNT_DEADLINE_S if obj["type"] == "table" else 1.0):
                    item["rows"] = conn.execute(f"SELECT COUNT(*) FROM {quote_ident(name)}").fetchone()[0]
            except sqlite3.Error:
                item["rows"] = None  # долго — не считаем
            if obj["type"] == "table":
                item["last_modified"] = _last_modified(conn, kind, name, cols)
                if sizes is not None:
                    item["bytes"] = sizes.get(name, 0)
                    item["indexes"] = [{"name": i, "bytes": sizes.get(i, 0)}
                                       for i, owner in sorted(index_owner.items()) if owner == name]
                    item["index_bytes"] = sum(i["bytes"] for i in item["indexes"])
            info["objects"].append(item)
    finally:
        conn.close()
    with _cache_lock:
        _list_cache[path] = (signature, info)
    return info


def list_databases(ctx: Any) -> dict[str, Any]:
    return {"databases": [describe_db(kind, path) for kind, path in db_paths(ctx).items()],
            "limits": {"page": PAGE_DEFAULT, "csv_max_rows": CSV_MAX_ROWS}}


# --- описание таблицы ------------------------------------------------------------------------


def _column_meta(kind: str, table: str, cols: list[dict[str, Any]], fks: dict[str, Any],
                 sortable: list[str]) -> list[dict[str, Any]]:
    out = []
    for c in cols:
        entry = dd.column(kind, table, c["name"])
        out.append({
            **c,
            "fk": fks.get(c["name"]),
            "description": entry.description if entry else None,
            "unit": entry.unit if entry else None,
            "deprecated": bool(entry.deprecated) if entry else False,
            "note": entry.note if entry else None,
            "link": column_link(kind, table, c["name"]),
            "sortable": c["name"] in sortable,
        })
    return out


def _fill_rates(conn: sqlite3.Connection, path: str, table: str, cols: list[str]) -> dict[str, Any]:
    key = (path, table)
    with _cache_lock:
        cached = _fill_cache.get(key)
    if cached and time.monotonic() - cached[0] < FILL_TTL_S:
        return cached[1]
    exprs = ", ".join(f"COUNT({quote_ident(c)})" for c in cols)
    try:
        with _Deadline(conn, FILL_DEADLINE_S):
            row = conn.execute(f"SELECT COUNT(*){', ' + exprs if exprs else ''} FROM {quote_ident(table)}").fetchone()
    except sqlite3.Error as e:
        return {"error": f"не посчитано: {e}"}
    total = int(row[0])
    result = {"total": total, "computed_at": fmt_epoch(time.time()),
              "columns": {c: (int(n) / total if total else None) for c, n in zip(cols, row[1:], strict=True)}}
    with _cache_lock:
        _fill_cache[key] = (time.monotonic(), result)
    return result


def table_schema(ctx: Any, kind: str, table: str, *, fill: bool = False) -> dict[str, Any]:
    path = _path_of(ctx, kind)
    conn = open_ro(path)
    try:
        obj = resolve_table(conn, table)
        cols = table_columns(conn, table)
        indexes = table_indexes(conn, table) if obj["type"] == "table" else []
        fks = table_fks(conn, table) if obj["type"] == "table" else {}
        sortable = _sortable(obj, cols, indexes)
        out = {
            "db": kind, "table": table, "type": obj["type"], "sql": obj["sql"],
            "description": dd.table_description(kind, table),
            "columns": _column_meta(kind, table, cols, fks, sortable),
            "indexes": indexes, "sortable": sortable,
            "paging": "keyset" if obj["type"] == "table" else "offset",
        }
        if fill:
            out["fill"] = _fill_rates(conn, path, table, [c["name"] for c in cols])
        return out
    finally:
        conn.close()


# --- строки ------------------------------------------------------------------------------------

_OPS = {"eq": "=", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}


def _coerce(value: str, decl_type: str) -> Any:
    """Число для нетекстовых колонок (у представлений тип часто пуст — сравнение с '1' иначе ложно)."""
    if any(t in decl_type.upper() for t in _TEXT_TYPES):
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


_STAMP_INPUT = re.compile(
    r"^\s*(?:(?P<d>\d{1,2})\.(?P<m>\d{1,2})\.(?P<y>\d{4})|(?P<Y>\d{4})-(?P<M>\d{1,2})-(?P<D>\d{1,2}))"
    r"(?:[ T](?P<h>\d{1,2}):(?P<mi>\d{2})(?::(?P<s>\d{2}))?)?\s*(?:UTC)?\s*$")


def stamp_bounds(text: str) -> Optional[tuple[str, str]]:
    """«дд.мм.гггг [ЧЧ:ММ[:СС]]» или ISO → (начало, конец) в виде «гггг-мм-дд ЧЧ:ММ:СС» (как ``_stamp_sort_expr``).

    Только дата — весь день; с минутами — вся минута. Непонятно — None."""
    m = _STAMP_INPUT.match(text or "")
    if not m:
        return None
    y, mo, d = (m["y"], m["m"], m["d"]) if m["y"] else (m["Y"], m["M"], m["D"])
    day = f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    if m["h"] is None:
        return f"{day} 00:00:00", f"{day} 23:59:59"
    hm = f"{day} {int(m['h']):02d}:{m['mi']}"
    if m["s"] is not None:
        return f"{hm}:{m['s']}", f"{hm}:{m['s']}"
    return f"{hm}:00", f"{hm}:59"


def _stamp_filter(q: str, op: str, arg: str) -> Optional[tuple[str, list[Any]]]:
    """Фильтр по колонке-штампу: сравнение по времени, а не строк «дд.мм.гггг» (иначе 11.10 > 01.12)."""
    bounds = stamp_bounds(arg)
    if bounds is None:
        return None
    lo, hi = bounds
    if op == "eq":
        return f"({q}) BETWEEN ? AND ?", [lo, hi]
    if op == "ne":
        return f"({q}) NOT BETWEEN ? AND ?", [lo, hi]
    if op == "gt":
        return f"({q}) > ?", [hi]
    if op == "ge":
        return f"({q}) >= ?", [lo]
    if op == "lt":
        return f"({q}) < ?", [lo]
    if op == "le":
        return f"({q}) <= ?", [hi]
    return None


def parse_filters(query: dict[str, list[str]], cols: list[dict[str, Any]], *, kind: str = "",
                  table: str = "") -> tuple[list[str], list[Any]]:
    """``f.<колонка>=<оп>:<значение>``: eq, ne, gt, ge, lt, le, like, range:a..b, null, notnull.

    Колонки-штампы (``unit == "stamp"`` в словаре данных) сравниваются по времени: значение — дата
    «дд.мм.гггг [ЧЧ:ММ]» или ISO; «до» с одной датой — включая весь этот день."""
    types = {c["name"]: c["type"] for c in cols}
    where: list[str] = []
    params: list[Any] = []
    for key, values in query.items():
        if not key.startswith("f."):
            continue
        col = key[2:]
        if col not in types:
            raise ApiError(400, f"нет колонки «{col}»")
        q = quote_ident(col)
        entry = dd.column(kind, table, col) if kind and table else None
        stamp = _stamp_sort_expr(col) if entry is not None and entry.unit == "stamp" else None
        for raw in values:
            op, _, arg = raw.partition(":")
            if stamp and (op in _OPS or op == "range"):
                parts = [(o, a) for o, a in zip(("ge", "le"), arg.partition("..")[::2], strict=True) if a] \
                    if op == "range" else [(op, arg)]
                if op == "range" and ".." not in arg:
                    raise ApiError(400, "диапазон: range:от..до")
                built = [_stamp_filter(stamp, o, a) for o, a in parts]
                if all(built):
                    for clause, values_ in built:  # type: ignore[misc]
                        where.append(clause)
                        params.extend(values_)
                    continue
                # не дата — как раньше, сравнением строк
            if op == "null" and not arg:
                where.append(f"{q} IS NULL")
            elif op == "notnull" and not arg:
                where.append(f"{q} IS NOT NULL")
            elif op in _OPS:
                where.append(f"{q} {_OPS[op]} ?")
                params.append(_coerce(arg, types[col]))
            elif op == "like":
                where.append(f"{q} LIKE ?")
                params.append(arg if "%" in arg else f"%{arg}%")
            elif op == "range":
                lo, sep, hi = arg.partition("..")
                if not sep:
                    raise ApiError(400, "диапазон: range:от..до")
                if lo:
                    where.append(f"{q} >= ?")
                    params.append(_coerce(lo, types[col]))
                if hi:
                    where.append(f"{q} <= ?")
                    params.append(_coerce(hi, types[col]))
            else:
                raise ApiError(400, f"непонятный фильтр «{raw}»")
    return where, params


def _encode_cursor(payload: dict[str, Any]) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")


def _decode_cursor(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
    except (ValueError, TypeError) as e:
        raise ApiError(400, "плохой курсор") from e
    if not isinstance(data, dict):
        raise ApiError(400, "плохой курсор")
    return data


def _scalar(v: Any) -> bool:
    return v is None or isinstance(v, (int, float, str))


def encode_cell(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"$blob": len(value)}
    if isinstance(value, str) and len(value) > TEXT_MAX:
        return {"$trunc": value[:TEXT_MAX], "len": len(value)}
    return value


class _Query:
    """Разобранный запрос строк: всё, что попадает в SQL, проверено по схеме."""

    def __init__(self, conn: sqlite3.Connection, table: str, query: dict[str, list[str]], kind: str = ""):
        self.obj = resolve_table(conn, table)
        self.table = table
        self.cols = table_columns(conn, table)
        indexes = table_indexes(conn, table) if self.obj["type"] == "table" else []
        self.sortable = _sortable(self.obj, self.cols, indexes)
        self.keys = _key_columns(self.obj, self.cols)
        sort = (query.get("sort") or [""])[0]
        if sort and sort not in self.sortable:
            raise ApiError(400, f"сортировать можно только по: {', '.join(self.sortable) or '—'}")
        direction = (query.get("dir") or ["asc"])[0].lower()
        if direction not in ("asc", "desc"):
            raise ApiError(400, "dir: asc или desc")
        self.desc = direction == "desc"
        # сортировка по самому ключу (rowid/INTEGER PRIMARY KEY) — это сортировка по ключу
        if sort in ("rowid", "") or (self.keys == ["rowid"] and sort == (self.sortable[0] if self.sortable else None)):
            sort = ""
        if len(self.keys) > 1 and sort == self.keys[0]:
            sort = ""
        self.sort = sort
        self.where, self.params = parse_filters(query, self.cols, kind=kind, table=table)

    def _key_exprs(self) -> list[str]:
        return ["rowid" if k == "rowid" else quote_ident(k) for k in self.keys]

    def select(self, cursor: Optional[dict[str, Any]], limit: int) -> tuple[str, list[Any], int]:
        """SQL, параметры и число служебных колонок в начале строки."""
        where, params = list(self.where), list(self.params)
        t = quote_ident(self.table)
        if not self.keys:  # представление: по смещению
            offset = 0
            if cursor is not None:
                offset = cursor.get("o")
                if not isinstance(offset, int) or not (0 <= offset <= OFFSET_MAX):
                    raise ApiError(400, "плохой курсор")
            sql = f"SELECT * FROM {t}" + (f" WHERE {' AND '.join(where)}" if where else "")
            return sql + " LIMIT ? OFFSET ?", params + [limit, offset], 0
        keys = self._key_exprs()
        prefix = [f"{k} AS __k{i}" for i, k in enumerate(keys)]
        s = quote_ident(self.sort) if self.sort else None
        if s:
            prefix.append(f"{s} AS __s")
        cmp = "<" if self.desc else ">"
        krow = f"({', '.join(keys)})"
        if cursor is not None:
            kv = cursor.get("k")
            if not isinstance(kv, list) or len(kv) != len(keys) or not all(_scalar(v) for v in kv):
                raise ApiError(400, "плохой курсор")
            marks = f"({', '.join('?' for _ in keys)})"
            if not s:
                where.append(f"{krow} {cmp} {marks}")
                params += kv
            else:
                sv = cursor.get("s")
                if not _scalar(sv):
                    raise ApiError(400, "плохой курсор")
                if sv is None and not self.desc:
                    where.append(f"(({s} IS NULL AND {krow} > {marks}) OR {s} IS NOT NULL)")
                    params += kv
                elif sv is None:
                    where.append(f"({s} IS NULL AND {krow} < {marks})")
                    params += kv
                else:
                    tail = f" OR {s} IS NULL" if self.desc else ""
                    where.append(f"({s} {cmp} ? OR ({s} = ? AND {krow} {cmp} {marks}){tail})")
                    params += [sv, sv, *kv]
        direction = "DESC" if self.desc else "ASC"
        order = ([f"{s} {direction}"] if s else []) + [f"{k} {direction}" for k in keys]
        sql = (f"SELECT {', '.join(prefix)}, * FROM {t}"
               + (f" WHERE {' AND '.join(where)}" if where else "")
               + f" ORDER BY {', '.join(order)} LIMIT ?")
        return sql, params + [limit], len(prefix)

    def next_cursor(self, last: tuple[Any, ...], cursor: Optional[dict[str, Any]], n: int) -> str:
        if not self.keys:
            return _encode_cursor({"o": (cursor or {}).get("o", 0) + n})
        payload: dict[str, Any] = {"k": list(last[:len(self.keys)])}
        if self.sort:
            payload["s"] = last[len(self.keys)]
        return _encode_cursor(payload)


def _limit(query: dict[str, list[str]]) -> int:
    raw = (query.get("limit") or [""])[0]
    if not raw:
        return PAGE_DEFAULT
    try:
        value = int(raw)
    except ValueError as e:
        raise ApiError(400, "limit — число") from e
    return max(1, min(PAGE_MAX, value))


def table_rows(ctx: Any, kind: str, table: str, query: dict[str, list[str]]) -> dict[str, Any]:
    path = _path_of(ctx, kind)
    conn = open_ro(path)
    try:
        q = _Query(conn, table, query, kind)
        limit = _limit(query)
        after = (query.get("after") or [""])[0]
        cursor = _decode_cursor(after) if after else None
        sql, params, skip = q.select(cursor, limit + 1)
        try:
            with _Deadline(conn, ROWS_DEADLINE_S):
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as e:
            if "interrupt" in str(e):
                raise ApiError(504, "запрос идёт слишком долго — сузьте фильтр") from e
            raise ApiError(400, f"ошибка запроса: {e}") from e
        more = len(rows) > limit
        rows = rows[:limit]
        names = [c["name"] for c in q.cols]
        units = {}
        for name in names:
            entry = dd.column(kind, table, name)
            if entry and entry.unit:
                units[name] = entry.unit
        return {
            "db": kind, "table": table, "columns": names,
            "rows": [[encode_cell(v) for v in r[skip:]] for r in rows],
            "next": q.next_cursor(rows[-1], cursor, len(rows)) if more and rows else None,
            "sort": q.sort or (q.sortable[0] if q.sortable else None), "dir": "desc" if q.desc else "asc",
            "units": units,
            "links": {n: link for n in names if (link := column_link(kind, table, n))},
        }
    finally:
        conn.close()


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<blob {len(value)} байт>"
    return "" if value is None else value


def table_csv(ctx: Any, kind: str, table: str, query: dict[str, list[str]]) -> tuple[str, Iterator[bytes]]:
    """Имя файла и поток CSV (UTF-8 с BOM для Excel), не больше ``CSV_MAX_ROWS`` строк.

    Проверка имён — до первого байта ответа: ошибка — обычный JSON с кодом.
    """
    path = _path_of(ctx, kind)
    conn = open_ro(path)
    try:
        q = _Query(conn, table, query, kind)
        sql, params, skip = q.select(None, CSV_MAX_ROWS)
        cur = conn.execute(sql, params)
    except BaseException:
        conn.close()
        raise
    names = [c["name"] for c in q.cols]

    def chunks() -> Iterator[bytes]:
        try:
            buf = io.StringIO()
            writer = csv.writer(buf)
            buf.write("﻿")
            writer.writerow(names)
            while True:
                batch = cur.fetchmany(500)
                if not batch:
                    break
                for r in batch:
                    writer.writerow([_csv_cell(v) for v in r[skip:]])
                yield buf.getvalue().encode("utf-8")
                buf.seek(0)
                buf.truncate()
            tail = buf.getvalue()
            if tail:
                yield tail.encode("utf-8")
        finally:
            conn.close()

    return f"{kind}-{table}.csv", chunks()


# --- маршрутизация --------------------------------------------------------------------------


def handle_get(path: str, query: dict[str, list[str]], ctx: Any) -> tuple[int, Any]:
    try:
        if path in ("/api/db", "/api/db/"):
            return 200, list_databases(ctx)
        parts = path[len("/api/db/"):].split("/")
        if len(parts) == 3 and parts[2] == "schema":
            fill = (query.get("fill") or ["0"])[0] == "1"
            return 200, table_schema(ctx, parts[0], parts[1], fill=fill)
        if len(parts) == 3 and parts[2] == "rows":
            return 200, table_rows(ctx, parts[0], parts[1], query)
        return 404, {"error": "not found"}
    except ApiError as e:
        return e.status, {"error": e.message}


def csv_route(path: str) -> Optional[tuple[str, str]]:
    """``/api/db/<db>/<table>.csv`` → (db, table) или None."""
    if not path.startswith("/api/db/") or not path.endswith(".csv"):
        return None
    parts = path[len("/api/db/"):-len(".csv")].split("/")
    return (parts[0], parts[1]) if len(parts) == 2 and all(parts) else None
