"""Внешние базы ссылок (D-089): ссылки, которые уже есть в других базах, рабочая база не берёт.

Владелец: «у меня будут такие же базы ссылок в других форматах: JSONL, Excel (csv, xls, xlsx…), SQL
(SQLite, PostgreSQL, MySQL…) — отдельный раздел, чтобы настроить интеграцию: рабочая база не будет
брать ссылки, которые есть в других базах».

* Источник — файл или база: JSONL / JSON, CSV / TSV / TXT, XLSX / XLSM, XLS, ODS, SQLite, PostgreSQL,
  MySQL / MariaDB. Где брать ссылки: лист и столбец (имя из шапки, буква или номер), поле JSON (путь
  через точку: ``data.url``; список — каждый элемент), таблица и столбец SQL (+ условие ``WHERE``) или
  свой запрос ``SELECT`` (первый столбец). Не указано — ссылки и домены ищутся в любой ячейке / поле.
* Сравнение (``match``): ``auto`` — адрес со страницей — эта страница, голый домен — весь домен;
  ``url`` — только точные страницы; ``domain`` — домен каждой ссылки целиком (с поддоменами).
* Источники читаются в локальный индекс ``<database>/external_links.sqlite`` (только чтение источника:
  SQL — в транзакции READ ONLY, SQLite и файлы — ``mode=ro``): проверка ссылки — один запрос по
  индексу, сбор не зависит от того, доступна ли внешняя база в эту минуту. Обновление — при запуске
  сбора, если файл изменился или прошло ``refresh_minutes`` (SQL, по умолчанию 60); кнопкой — сразу.
* В сборе — как «Запреты» (``block.policy``): ссылка из внешней базы не открывается, у неё статус
  ``blocked`` и пометка, в какой базе нашлась. Источник выключили или удалили — ссылки вернутся в
  очередь при следующем сборе (как при снятии запрета).

Пароли баз — лучше переменной окружения (``.env``, поле «пароль из переменной»); введённый в форме —
в файле настроек с правами 600 рядом с базой, в git не попадает.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import time
import zipfile
from typing import Any, Callable, Iterable, Iterator, Optional
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from . import config, urls

FILENAME = "external_sources.json"
INDEX_FILENAME = "external_links.sqlite"
KINDS = ("jsonl", "csv", "xlsx", "xls", "ods", "sqlite", "postgres", "mysql")
KIND_LABELS = {"jsonl": "JSONL / JSON", "csv": "CSV / TSV / TXT", "xlsx": "Excel XLSX / XLSM", "xls": "Excel XLS (старый)",
               "ods": "LibreOffice ODS", "sqlite": "SQLite", "postgres": "PostgreSQL", "mysql": "MySQL / MariaDB"}
MATCHES = ("auto", "url", "domain")
EXT_KIND = {".jsonl": "jsonl", ".ndjson": "jsonl", ".json": "jsonl", ".csv": "csv", ".tsv": "csv", ".txt": "csv",
            ".xlsx": "xlsx", ".xlsm": "xlsx", ".xls": "xls", ".ods": "ods", ".sqlite": "sqlite", ".sqlite3": "sqlite",
            ".db": "sqlite"}
DEFAULT_REFRESH_MINUTES = 60
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*(\.[A-Za-z_][A-Za-z0-9_$]*)?$")
# адрес или голый домен; домен и по-русски (``сайт.рф``): ``\w`` — с кириллицей
_LINK_RE = re.compile(r"(?:https?://[^\s\"'<>]+|(?<![\w@.-])(?:[^\W_](?:[\w-]*[^\W_])?\.)+(?:[a-z]{2,}|[^\W\d_]{2,})"
                      r"(?:/[^\s\"'<>]*)?)", re.I)


class SourceError(Exception):
    """Источник не читается: понятный текст для раздела."""


# --- настройки ------------------------------------------------------------------------------------


def sources_path() -> str:
    return os.environ.get("PHOTO_PARSER_EXTERNAL_SOURCES") or os.path.join(config.database_dir(), FILENAME)


def index_path() -> str:
    return os.environ.get("PHOTO_PARSER_EXTERNAL_INDEX") or os.path.join(config.database_dir(), INDEX_FILENAME)


def load_sources(file: Optional[str] = None) -> list[dict[str, Any]]:
    try:
        with open(file or sources_path(), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return [clean_source(s) for s in data.get("sources", []) if isinstance(s, dict)] if isinstance(data, dict) else []


def clean_source(raw: dict[str, Any]) -> dict[str, Any]:
    """Проверить источник из формы: тип, путь / подключение, где ссылки, как сравнивать."""
    src: dict[str, Any] = {}
    src["id"] = re.sub(r"[^a-z0-9_-]", "", str(raw.get("id") or "").lower())[:40] or f"s{int(time.time() * 1000)}"
    src["name"] = str(raw.get("name") or "").strip()[:80] or src["id"]
    kind = str(raw.get("kind") or "").strip().lower()
    path = str(raw.get("path") or "").strip()
    if not kind and path:
        kind = EXT_KIND.get(os.path.splitext(path)[1].lower(), "")
    if kind not in KINDS:
        raise ValueError(f"«{src['name']}»: тип — один из {', '.join(KINDS)}")
    src["kind"] = kind
    src["enabled"] = raw.get("enabled") is not False
    match = str(raw.get("match") or "auto")
    if match not in MATCHES:
        raise ValueError(f"«{src['name']}»: сравнение — auto, url или domain")
    src["match"] = match
    for k in ("path", "dsn", "host", "database", "user", "password", "password_env", "table", "column", "where",
              "query", "sheet", "field", "delimiter", "encoding"):
        v = raw.get(k)
        if v not in (None, ""):
            src[k] = str(v).strip() if k != "password" else str(v)
    for k in ("port", "header_row", "refresh_minutes"):
        v = raw.get(k)
        if v not in (None, ""):
            try:
                src[k] = int(v)
            except (TypeError, ValueError):
                raise ValueError(f"«{src['name']}»: {k} — целое число") from None
    if kind in ("jsonl", "csv", "xlsx", "xls", "ods", "sqlite") and not src.get("path"):
        raise ValueError(f"«{src['name']}»: укажите путь к файлу")
    if kind in ("postgres", "mysql") and not (src.get("dsn") or src.get("host")):
        raise ValueError(f"«{src['name']}»: укажите адрес базы (строка подключения или хост)")
    if kind in ("sqlite", "postgres", "mysql"):
        if src.get("query"):
            if not re.match(r"^\s*(select|with)\b", src["query"], re.I) or ";" in src["query"].rstrip().rstrip(";"):
                raise ValueError(f"«{src['name']}»: свой запрос — один SELECT")
        elif not src.get("table"):
            raise ValueError(f"«{src['name']}»: укажите таблицу (или свой запрос SELECT)")
        for k in ("table", "column"):
            if src.get(k) and not _IDENT.match(src[k]):
                raise ValueError(f"«{src['name']}»: {k} — имя (буквы, цифры, _; схема через точку)")
    return src


def save_sources(sources: Iterable[dict[str, Any]], file: Optional[str] = None) -> list[dict[str, Any]]:
    cleaned = [clean_source(s) for s in sources]
    ids = [s["id"] for s in cleaned]
    if len(ids) != len(set(ids)):
        raise ValueError("у двух источников один id")
    target = file or sources_path()
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    tmp = f"{target}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"sources": cleaned}, fh, ensure_ascii=False, indent=1)
    os.chmod(tmp, 0o600)  # в источниках бывают пароли баз
    os.replace(tmp, target)
    return cleaned


# --- значения → ключи ------------------------------------------------------------------------------


def keys_of(value: Any, match: str) -> Iterator[tuple[str, str]]:
    """Значение ячейки → пары (вид, ключ): ``url`` — ключ страницы (как у очереди), ``domain`` — домен.

    В ячейке может быть несколько ссылок (через пробел, запятую, перевод строки) — берутся все."""
    if value is None:
        return
    text = str(value).strip()
    if not text:
        return
    found = _LINK_RE.findall(text) or [text]
    for item in found:
        item = item.strip().strip(".,;)(\"'")
        if not item:
            continue
        full = item if "://" in item else f"http://{item}"
        try:
            parts = urlsplit(full)
        except ValueError:
            continue
        host = (parts.hostname or "").lower()
        if not host or "." not in host:
            continue
        domain = urls.normalize_domain(full)
        has_page = bool(parts.path.strip("/") or parts.query)
        if match == "domain" or (match == "auto" and not has_page):
            yield "domain", domain
        else:
            key = urls.page_url_key(full)
            if key:
                yield "url", key


# --- чтение источников ----------------------------------------------------------------------------


def _dig(obj: Any, path: str) -> Iterator[Any]:
    """Поле JSON по пути через точку; списки по дороге — каждый элемент."""
    if not path:
        yield obj
        return
    head, _, rest = path.partition(".")
    if isinstance(obj, list):
        for item in obj:
            yield from _dig(item, path)
    elif isinstance(obj, dict) and head in obj:
        yield from _dig(obj[head], rest)


def _flatten(obj: Any) -> Iterator[Any]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _flatten(v)
    elif isinstance(obj, str):
        yield obj


def read_jsonl(src: dict[str, Any]) -> Iterator[Any]:
    path, field = src["path"], src.get("field") or ""
    with open(path, "rb") as fh:
        head = fh.read(2048).lstrip()
    if head.startswith(b"[") or (head.startswith(b"{") and src.get("kind") == "jsonl" and path.endswith(".json")):
        with open(path, encoding="utf-8-sig") as fh:  # обычный JSON: массив или объект
            data = json.load(fh)
        items = data if isinstance(data, list) else [data]
    else:
        def lines() -> Iterator[Any]:
            with open(path, encoding="utf-8-sig", errors="replace") as fh:
                for n, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        if n == 1:
                            raise SourceError("первая строка — не JSON: это точно JSONL?") from None
        items = lines()
    for item in items:
        yield from (_dig(item, field) if field else _flatten(item))


def _decode(data: bytes, encoding: Optional[str]) -> str:
    for enc in ([encoding] if encoding else ["utf-8-sig", "cp1251", "latin-1"]):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def _col_index(column: str, header: list[str]) -> int:
    """Столбец: имя из шапки (без учёта регистра), буква Excel (A, B, AA) или номер с 1."""
    c = column.strip()
    low = [h.strip().lower() for h in header]
    if c.lower() in low:
        return low.index(c.lower())
    if c.isdigit():
        return int(c) - 1
    if re.fullmatch(r"[A-Za-z]{1,2}", c):  # буквы столбца Excel: A … ZZ
        n = 0
        for ch in c.upper():
            n = n * 26 + ord(ch) - 64
        return n - 1
    raise SourceError(f"нет столбца «{column}»; есть: {', '.join(h for h in header if h)[:300]}")


def _rows_values(rows: Iterable[list[Any]], src: dict[str, Any]) -> Iterator[Any]:
    column = src.get("column") or ""
    header_row = int(src.get("header_row") or 1)
    idx: Optional[int] = None
    for n, row in enumerate(rows, 1):
        if n < header_row:
            continue
        if n == header_row and column:
            idx = _col_index(column, [str(x or "") for x in row])
            if column.strip().lower() not in [str(x or "").strip().lower() for x in row]:
                # столбец задан буквой / номером — первая строка тоже данные
                if idx < len(row):
                    yield row[idx]
            continue
        if column:
            if idx is not None and idx < len(row):
                yield row[idx]
        else:
            yield from row


def read_csv(src: dict[str, Any]) -> Iterator[Any]:
    with open(src["path"], "rb") as fh:
        text = _decode(fh.read(), src.get("encoding"))
    delim = src.get("delimiter")
    if delim in ("\\t", "tab"):
        delim = "\t"
    if not delim:
        try:
            delim = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
        except csv.Error:
            delim = "\t" if src["path"].lower().endswith(".tsv") else ","
    yield from _rows_values(csv.reader(io.StringIO(text), delimiter=delim), src)


_NS_X = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
         "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _xlsx_sheets(path: str) -> list[tuple[str, list[list[str]]]]:
    """Листы XLSX: (имя, строки ячеек) — без внешних библиотек (как ``domains_file``)."""
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise SourceError(f"не открывается как XLSX: {exc}") from None
    with zf:
        names = zf.namelist()
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_NS_X['m']}}}t")) for si in root.findall("m:si", _NS_X)]
        book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        rels = {}
        if "xl/_rels/workbook.xml.rels" in names:
            for rel in ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels")):
                rels[rel.get("Id")] = rel.get("Target") or ""
        out = []
        for sheet in book.iter(f"{{{_NS_X['m']}}}sheet"):
            rid = sheet.get(f"{{{_NS_X['r']}}}id")
            target = rels.get(rid, "")
            target = target.lstrip("/")
            target = target if target.startswith("xl/") else f"xl/{target}"
            if target not in names:
                continue
            rows: dict[int, dict[int, str]] = {}
            for row_no, row_el in enumerate(ElementTree.fromstring(zf.read(target)).iter(f"{{{_NS_X['m']}}}row"), 1):
                row_no = int(row_el.get("r") or row_no)
                for pos, c in enumerate(row_el.findall("m:c", _NS_X)):
                    # адрес ячейки (A1) — у Excel и LibreOffice; у нашего файла его нет — по порядку
                    m = re.fullmatch(r"([A-Z]+)(\d+)", c.get("r") or "")
                    col = pos
                    if m:
                        col = 0
                        for ch in m.group(1):
                            col = col * 26 + ord(ch) - 64
                        col -= 1
                    v = c.find("m:v", _NS_X)
                    if c.get("t") == "s":
                        i = int(v.text) if v is not None and (v.text or "").isdigit() else -1
                        text = shared[i] if 0 <= i < len(shared) else ""
                    elif c.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in c.iter(f"{{{_NS_X['m']}}}t"))
                    else:
                        text = v.text if v is not None and v.text else ""
                    rows.setdefault(row_no, {})[col] = text
            table = [[r.get(i, "") for i in range(max(r) + 1)] if r else [] for _, r in sorted(rows.items())]
            out.append((sheet.get("name") or f"Лист{len(out) + 1}", table))
        return out


def _ods_sheets(path: str) -> list[tuple[str, list[list[str]]]]:
    ns = {"table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
          "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0"}
    try:
        with zipfile.ZipFile(path) as zf:
            root = ElementTree.fromstring(zf.read("content.xml"))
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise SourceError(f"не открывается как ODS: {exc}") from None
    out = []
    for t in root.iter(f"{{{ns['table']}}}table"):
        rows = []
        for r in t.iter(f"{{{ns['table']}}}table-row"):
            row: list[str] = []
            for c in r:
                if not c.tag.endswith("table-cell"):
                    continue
                text = "\n".join("".join(p.itertext()) for p in c.iter(f"{{{ns['text']}}}p"))
                rep = min(int(c.get(f"{{{ns['table']}}}number-columns-repeated") or 1), 50)
                row += [text] * (rep if text else 1)
            rep_rows = min(int(r.get(f"{{{ns['table']}}}number-rows-repeated") or 1), 1 if not any(row) else 1000)
            rows += [row] * rep_rows
        out.append((t.get(f"{{{ns['table']}}}name") or f"Лист{len(out) + 1}", rows))
    return out


def _xls_sheets(path: str) -> list[tuple[str, list[list[str]]]]:
    try:
        import xlrd  # старый двоичный Excel (.xls)
    except ImportError:
        raise SourceError("для .xls нужна библиотека xlrd: python main.py --upgrade (или pip install xlrd)") from None
    try:
        book = xlrd.open_workbook(path, on_demand=True)
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"не открывается как XLS: {exc}") from None
    out = []
    for sheet in book.sheets():
        out.append((sheet.name, [[str(v) if v not in (None, "") else "" for v in sheet.row_values(i)]
                                 for i in range(sheet.nrows)]))
    return out


def sheets(src: dict[str, Any]) -> list[tuple[str, list[list[str]]]]:
    kind = src["kind"]
    return _xlsx_sheets(src["path"]) if kind == "xlsx" else _ods_sheets(src["path"]) if kind == "ods" \
        else _xls_sheets(src["path"])


def read_book(src: dict[str, Any]) -> Iterator[Any]:
    all_sheets = sheets(src)
    want = (src.get("sheet") or "").strip()
    if want and want not in ("*", "все"):
        names = [n for n, _ in all_sheets]
        pick = [t for n, t in all_sheets if n.lower() == want.lower()]
        if not pick and want.isdigit() and 1 <= int(want) <= len(all_sheets):
            pick = [all_sheets[int(want) - 1][1]]
        if not pick:
            raise SourceError(f"нет листа «{want}»; есть: {', '.join(names)}")
        all_sheets = [(want, pick[0])]
    for _name, rows in all_sheets:
        yield from _rows_values(rows, src)


def _sql_text(src: dict[str, Any], quote: str) -> str:
    if src.get("query"):
        return src["query"].rstrip().rstrip(";")

    def q(name: str) -> str:
        return ".".join(f"{quote}{p}{quote}" for p in name.split("."))

    col = q(src["column"]) if src.get("column") else "*"
    sql = f"SELECT {'DISTINCT ' if src.get('column') else ''}{col} FROM {q(src['table'])}"
    if src.get("where"):
        sql += f" WHERE {src['where']}"
    return sql


def _cursor_values(cur: Any) -> Iterator[Any]:
    while True:
        rows = cur.fetchmany(5000)
        if not rows:
            return
        for row in rows:
            yield from (row if isinstance(row, (tuple, list)) else tuple(row))


def read_sqlite(src: dict[str, Any]) -> Iterator[Any]:
    path = os.path.abspath(src["path"])
    if not os.path.isfile(path):
        raise SourceError(f"нет файла {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    try:
        cur = conn.execute(_sql_text(src, '"'))
        yield from _cursor_values(cur)
    except sqlite3.Error as exc:
        raise SourceError(f"SQLite: {exc}") from None
    finally:
        conn.close()


def _password(src: dict[str, Any]) -> Optional[str]:
    if src.get("password_env"):
        return os.environ.get(src["password_env"])
    return src.get("password")


def _connect_postgres(src: dict[str, Any]) -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError:
        try:
            import psycopg2 as psycopg  # type: ignore[import-not-found,no-redef]
        except ImportError:
            raise SourceError("для PostgreSQL нужна библиотека psycopg: python main.py --upgrade "
                              "(или pip install \"psycopg[binary]\")") from None
    kwargs: dict[str, Any] = {}
    if src.get("dsn"):
        kwargs["conninfo" if psycopg.__name__ == "psycopg" else "dsn"] = src["dsn"]
    for k, name in (("host", "host"), ("port", "port"), ("database", "dbname"), ("user", "user")):
        if src.get(k):
            kwargs[name] = src[k]
    if _password(src):
        kwargs["password"] = _password(src)
    kwargs["connect_timeout"] = 15
    try:
        return psycopg.connect(**kwargs)
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"PostgreSQL: не подключиться: {exc}") from None


def _connect_mysql(src: dict[str, Any]) -> Any:
    try:
        import pymysql  # type: ignore[import-not-found]
    except ImportError:
        raise SourceError("для MySQL / MariaDB нужна библиотека PyMySQL: python main.py --upgrade "
                          "(или pip install pymysql)") from None
    kwargs: dict[str, Any] = {"connect_timeout": 15, "charset": "utf8mb4"}
    if src.get("dsn"):
        parts = urlsplit(src["dsn"])
        kwargs.update(host=parts.hostname, port=parts.port or 3306, user=unquote(parts.username or ""),
                      password=unquote(parts.password or ""), database=parts.path.lstrip("/") or None)
    for k in ("host", "port", "database", "user"):
        if src.get(k):
            kwargs[k] = src[k]
    if _password(src):
        kwargs["password"] = _password(src)
    try:
        return pymysql.connect(**{k: v for k, v in kwargs.items() if v not in (None, "")})
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"MySQL: не подключиться: {exc}") from None


def read_server_sql(src: dict[str, Any], connect: Optional[Callable[[dict[str, Any]], Any]] = None) -> Iterator[Any]:
    """PostgreSQL / MySQL: только чтение (транзакция READ ONLY), по 5000 строк."""
    postgres = src["kind"] == "postgres"
    conn = (connect or (_connect_postgres if postgres else _connect_mysql))(src)
    try:
        cur = conn.cursor()
        try:
            cur.execute("SET TRANSACTION READ ONLY" if postgres else "START TRANSACTION READ ONLY")
        except Exception:  # noqa: BLE001 — старый сервер без READ ONLY: только SELECT и так
            pass
        cur.execute(_sql_text(src, '"' if postgres else "`"))
        yield from _cursor_values(cur)
    except SourceError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"{KIND_LABELS[src['kind']]}: {exc}") from None
    finally:
        try:
            conn.rollback()
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def values(src: dict[str, Any], **kw: Any) -> Iterator[Any]:
    kind = src["kind"]
    if kind in ("jsonl", "csv", "xlsx", "xls", "ods", "sqlite") and not os.path.isfile(src["path"]):
        raise SourceError(f"нет файла {src['path']}")
    if kind == "jsonl":
        return read_jsonl(src)
    if kind == "csv":
        return read_csv(src)
    if kind in ("xlsx", "xls", "ods"):
        return read_book(src)
    if kind == "sqlite":
        return read_sqlite(src)
    return read_server_sql(src, **kw)


def describe(src: dict[str, Any], **kw: Any) -> dict[str, Any]:
    """«Проверить»: что внутри (листы, таблицы, столбцы, поля) и первые найденные ссылки."""
    out: dict[str, Any] = {}
    try:
        if src["kind"] in ("xlsx", "xls", "ods"):
            out["sheets"] = [{"name": n, "header": [h for h in (rows[0] if rows else []) if h][:40], "rows": len(rows)}
                             for n, rows in sheets(src)]
        elif src["kind"] == "sqlite":
            conn = sqlite3.connect(f"file:{os.path.abspath(src['path'])}?mode=ro", uri=True, timeout=10)
            try:
                out["tables"] = [{"name": t, "columns": [c[1] for c in conn.execute(f'PRAGMA table_info("{t}")')]}
                                 for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type IN "
                                                          "('table', 'view') ORDER BY name")]
            finally:
                conn.close()
        elif src["kind"] == "jsonl":
            first = next(iter(read_jsonl({**src, "field": ""})), None)
            out["first_value"] = first
        sample: list[str] = []
        count = 0
        for value in values(src, **kw) if (src.get("table") or src.get("query") or src["kind"] not in
                                            ("sqlite", "postgres", "mysql")) else ():
            for kind, k in keys_of(value, src.get("match", "auto")):
                count += 1
                if len(sample) < 10:
                    sample.append(f"{'домен ' if kind == 'domain' else ''}{k}")
            if count >= 200_000:
                break
        out.update(found=count, sample=sample)
    except SourceError as exc:
        out["error"] = str(exc)
    except (OSError, ValueError, sqlite3.Error) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# --- локальный индекс ----------------------------------------------------------------------------


def _index(path: Optional[str] = None, *, write: bool = False) -> Optional[sqlite3.Connection]:
    target = path or index_path()
    if not write and not os.path.isfile(target):
        return None
    if write:
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        conn = sqlite3.connect(target, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            "CREATE TABLE IF NOT EXISTS ext (source TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL);"
            "CREATE INDEX IF NOT EXISTS ext_key ON ext(kind, key);"
            "CREATE INDEX IF NOT EXISTS ext_source ON ext(source);"
            "CREATE TABLE IF NOT EXISTS sync (source TEXT PRIMARY KEY, synced_at REAL, signature TEXT, "
            " urls INTEGER, domains INTEGER, error TEXT, seconds REAL);")
        return conn
    return sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=30)


def _signature(src: dict[str, Any]) -> str:
    """Файл: размер и время изменения; SQL — пусто (обновляется по сроку)."""
    path = src.get("path")
    if src["kind"] in ("postgres", "mysql") or not path:
        return ""
    try:
        st = os.stat(path)
    except OSError:
        return "missing"
    # правила ключей (urls.py) — в подписи: поменялись (например, punycode доменов) — перечитать файл
    return f"{st.st_size}:{int(st.st_mtime)}:{json.dumps(src, sort_keys=True)}:{urls.rules_fingerprint()}"


def sync(*, source_id: Optional[str] = None, force: bool = False, file: Optional[str] = None,
         index: Optional[str] = None, log: Callable[[str], None] = lambda _m: None, **kw: Any) -> list[dict[str, Any]]:
    """Перечитать источники в индекс: изменившиеся файлы, SQL по сроку; ``force`` — все сразу.

    Источник не прочитался — его прежние ссылки остаются в индексе (лучше старое, чем пропустить)."""
    sources = load_sources(file)
    conn = _index(index, write=True)
    assert conn is not None
    out = []
    try:
        known = {s["id"] for s in sources if s["enabled"]}
        gone = [r[0] for r in conn.execute("SELECT DISTINCT source FROM ext") if r[0] not in known]
        for sid in gone:  # выключен / удалён — его ссылки больше не мешают
            with conn:
                conn.execute("DELETE FROM ext WHERE source = ?", (sid,))
                conn.execute("DELETE FROM sync WHERE source = ?", (sid,))
        for src in sources:
            if not src["enabled"] or (source_id and src["id"] != source_id):
                continue
            row = conn.execute("SELECT synced_at, signature, error FROM sync WHERE source = ?", (src["id"],)).fetchone()
            sig = _signature(src)
            refresh = max(1, int(src.get("refresh_minutes") or DEFAULT_REFRESH_MINUTES)) * 60
            fresh = row is not None and not row[2] and (
                (sig and row[1] == sig) or (not sig and time.time() - float(row[0] or 0) < refresh))
            if fresh and not force:
                continue
            started = time.monotonic()
            got: set[tuple[str, str]] = set()
            error = None
            try:
                for value in values(src, **kw):
                    got.update(keys_of(value, src["match"]))
            except SourceError as exc:
                error = str(exc)
            except (OSError, ValueError, sqlite3.Error) as exc:
                error = f"{type(exc).__name__}: {exc}"
            seconds = round(time.monotonic() - started, 2)
            n_url = sum(1 for k, _ in got if k == "url") if error is None else None
            n_dom = (len(got) - n_url) if n_url is not None else None
            with conn:
                if error is None:
                    conn.execute("DELETE FROM ext WHERE source = ?", (src["id"],))
                    conn.executemany("INSERT INTO ext (source, kind, key) VALUES (?, ?, ?)",
                                     ((src["id"], k, key) for k, key in got))
                conn.execute("INSERT OR REPLACE INTO sync (source, synced_at, signature, urls, domains, error, seconds) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (src["id"], time.time(), sig if error is None else "", n_url, n_dom, error, seconds))
            res = {"id": src["id"], "name": src["name"], "error": error, "urls": n_url, "domains": n_dom,
                   "seconds": seconds}
            out.append(res)
            log(f"[!] внешняя база «{src['name']}»: {error} — прежний список остаётся" if error else
                f"[*] внешняя база «{src['name']}»: ссылок {n_url}, доменов {n_dom} ({seconds} с)")
    finally:
        conn.close()
    return out


def status(file: Optional[str] = None, index: Optional[str] = None) -> list[dict[str, Any]]:
    """Источники с итогом последнего чтения — для раздела."""
    sources = load_sources(file)
    conn = _index(index)
    rows: dict[str, Any] = {}
    if conn is not None:
        try:
            rows = {r[0]: r for r in conn.execute("SELECT source, synced_at, urls, domains, error, seconds FROM sync")}
        except sqlite3.Error:
            rows = {}
        finally:
            conn.close()
    out = []
    for s in sources:
        r = rows.get(s["id"])
        shown = {k: v for k, v in s.items() if k != "password"}
        shown["has_password"] = bool(s.get("password"))
        out.append({**shown, "synced_at": r[1] if r else None, "urls": r[2] if r else None,
                    "domains": r[3] if r else None, "error": r[4] if r else None, "seconds": r[5] if r else None})
    return out


class ExternalIndex:
    """Проверка ссылки по индексу внешних баз: страница целиком или её домен (и домены выше)."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or index_path()
        self.conn = _index(self.path)
        self.names = {s["id"]: s["name"] for s in load_sources()}
        self.empty = True
        if self.conn is not None:
            try:
                self.empty = self.conn.execute("SELECT 1 FROM ext LIMIT 1").fetchone() is None
            except sqlite3.Error:
                self.conn = None

    def match(self, url: str) -> Optional[str]:
        """Имя внешней базы, где есть эта страница или её домен; None — нигде."""
        if self.conn is None or self.empty:
            return None
        key = urls.page_url_key(url)
        domain = urls.normalize_domain(url)
        parts = domain.split(".")
        domains = [".".join(parts[i:]) for i in range(len(parts) - 1)]
        try:
            row = self.conn.execute(
                f"SELECT source FROM ext WHERE (kind = 'url' AND key = ?) OR (kind = 'domain' AND key IN "
                f"({', '.join('?' * len(domains))})) LIMIT 1", (key, *domains)).fetchone()
        except sqlite3.Error:
            return None
        return self.names.get(row[0], row[0]) if row else None

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def load_index(*, refresh: bool = True, log: Callable[[str], None] = print) -> Optional[ExternalIndex]:
    """Для сбора: обновить изменившиеся источники и открыть индекс; источников нет — None."""
    if not load_sources():
        return None
    if refresh:
        try:
            sync(log=log)
        except Exception as exc:  # noqa: BLE001 — внешняя база не роняет сбор: работаем по прежнему индексу
            log(f"[!] внешние базы ссылок: {type(exc).__name__}: {exc} — проверяю по прежнему списку")
    index = ExternalIndex()
    return None if index.conn is None else index


__all__ = ["KINDS", "KIND_LABELS", "load_sources", "save_sources", "clean_source", "keys_of", "values", "describe",
           "sync", "status", "ExternalIndex", "load_index", "SourceError"]
