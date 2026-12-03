"""Файл учёта доменов для коллег: ``<data>/Excel/domains.xlsx`` — один столбец, без заголовка.

В файле — домены, которые **спарсены или парсятся прямо сейчас**, по базе сбора:

* есть разобранная страница этого домена (``links.status = 'parsed'``);
* с его страниц сохранены картинки (``images.domain`` строк со страницей) — так виден и сбор, прерванный
  посреди страницы или прогона (kill, сбой питания): страница уже открывалась и разбиралась;
* прогон по нему завершён (``runs.status = 'finished'``);
* его страница в работе сейчас: ``links.status = 'parsing'`` с живой арендой или идущий прогон
  с живым процессом (оборванный прогон — не «сейчас», см. ``effective_run``).

Найденные, но не открытые ссылки (просто попали в очередь) — не в счёт.

Источник правды — база: из файла в базу не попадает ничего. Файл сверяется с базой
периодически (сбор — на каждой странице, автосбор — каждый круг, дашборд — раз в
``CHECK_SECONDS``, ``scraper domains``); если в нём что-то не так (лишняя строка, заголовок,
второй лист, правка руками, файл удалён или битый) — он переписывается как в базе (атомарно:
временный файл → замена), что убрано и добавлено — в журнал действий.
"""

from __future__ import annotations

import os
import re
import threading
import time
import zipfile
from typing import Any, Callable, Iterator, Optional
from xml.etree import ElementTree

from . import config
from .urls import normalize_domain

FILE_NAME = "domains.xlsx"
CHECK_SECONDS = 300.0  # полная сверка с файлом не реже (сбор между ними сверяет только список)
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_state: dict[str, Any] = {}  # путь → (домены, mtime файла, время сверки)
_lock = threading.Lock()


def excel_dir() -> str:
    return os.environ.get("PHOTO_PARSER_EXCEL_DIR") or os.path.join(config.data_dir(), "Excel")


def domains_path() -> str:
    return os.path.join(excel_dir(), FILE_NAME)


def _clean(domain: Optional[str]) -> Optional[str]:
    d = (domain or "").strip().lower().rstrip(".")
    d = d[4:] if d.startswith("www.") else d
    return d or None


def parsed_domains(db: Any) -> list[str]:
    """Домены «спарсены или парсятся сейчас» по базе сбора, по алфавиту."""
    from .db.repository import effective_run

    now = time.time()
    out: set[str] = set()
    for sql, params in (
            ("SELECT DISTINCT domain FROM links WHERE status = 'parsed'", ()),
            ("SELECT DISTINCT domain FROM links WHERE status = 'parsing' AND lease_expires_at > ?", (now,)),
            # домен страницы картинки (без страницы domain — домен самой картинки, CDN: не сайт)
            ("SELECT DISTINCT domain FROM images WHERE page_url IS NOT NULL AND domain IS NOT NULL "
             "AND domain != ''", ())):
        for row in db.query_all(sql, params):
            d = _clean(row[0])
            if d:
                out.add(d)
    for row in db.query_all("SELECT * FROM runs WHERE status IN ('finished', 'running') AND url IS NOT NULL"):
        run = effective_run(dict(row))
        if run["status"] in ("finished", "running"):
            d = _clean(normalize_domain(str(run["url"])) if "://" in str(run["url"]) else
                       normalize_domain("http://" + str(run["url"])))
            if d and "." in d:
                out.add(d)
    return sorted(out)


# --- файл ------------------------------------------------------------------------------------


def build(domains: list[str]) -> bytes:
    from .dashboard.xlsx import build_xlsx

    return build_xlsx(None, ([d] for d in domains), sheet_name="domains")


def _column(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def _cells_with_refs(root: Any) -> Iterator[tuple[Any, str]]:
    """Ячейки листа с адресом (``B3``): адрес можно не писать (так пишут иные генераторы) — тогда он
    восстанавливается по порядку строк и ячеек: строки .xlsx сопоставляются по номеру (столбец категории)."""
    for row_no, row in enumerate(root.iter(f"{{{_NS['m']}}}row"), start=1):
        number = row.get("r") or str(row_no)
        for col_no, c in enumerate(row.findall("m:c", _NS)):
            yield c, c.get("r") or f"{_column(col_no)}{number}"


def read(path: str) -> Optional[list[list[tuple[str, str]]]]:
    """Непустые ячейки файла по листам: ``[[(адрес ячейки, текст), …], …]``; не читается — None.

    Понимает и наш файл (строки в ячейках, без адресов), и сохранённый Excel/LibreOffice
    (общие строки, адреса ``A1``).
    """
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            shared: list[str] = []
            if "xl/sharedStrings.xml" in names:
                root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
                shared = ["".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")) for si in root.findall("m:si", _NS)]
            sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
            out = []
            for name in sheets:
                root = ElementTree.fromstring(zf.read(name))
                cells = []
                for c, ref in _cells_with_refs(root):
                    v = c.find("m:v", _NS)
                    if c.get("t") == "s":
                        i = int(v.text) if v is not None and (v.text or "").isdigit() else -1
                        text = shared[i] if 0 <= i < len(shared) else ""
                    elif c.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
                    else:
                        text = v.text if v is not None and v.text else ""
                    if text.strip():
                        cells.append((ref, text.strip()))
                out.append(cells)
            return out
    except (OSError, zipfile.BadZipFile, ElementTree.ParseError, KeyError, ValueError):
        return None


def _matches(got: Optional[list[list[tuple[str, str]]]], domains: list[str]) -> bool:
    """Ровно один лист, в нём только столбец A с первой строки — домены по порядку."""
    if got is None or len(got) != 1:
        return False
    cells = got[0]
    return ([text for _, text in cells] == domains
            and all(ref in ("", f"A{i}") for i, (ref, _) in enumerate(cells, 1)))


def matches_file(path: str, domains: list[str]) -> bool:
    return _matches(read(path), domains)


def write(path: str, domains: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(build(domains))
    os.replace(tmp, path)


def sync(db: Any, *, path: Optional[str] = None, force: bool = False,
         log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Сверить файл с базой и, если надо, переписать как в базе. Ничего из файла в базу не идёт.

    Без ``force`` файл читается, только если сменился список доменов, сам файл (mtime) или
    прошло ``CHECK_SECONDS`` с прошлой сверки — дёшево звать на каждой странице сбора.
    """
    path = path or domains_path()
    domains = parsed_domains(db)
    with _lock:
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = None
        last = _state.get(path)
        now = time.monotonic()
        if (not force and last is not None and last[0] == domains and last[1] == mtime and mtime is not None
                and now - last[2] < CHECK_SECONDS):
            return {"path": path, "domains": len(domains), "changed": False, "checked": False}
        got = read(path) if mtime is not None else None
        result: dict[str, Any] = {"path": path, "domains": len(domains), "changed": False, "checked": True}
        if not _matches(got, domains):
            before = [text for sheet in (got or []) for _, text in sheet]
            result.update(changed=True, added=sorted(set(domains) - set(before)),
                          removed=sorted(set(before) - set(domains)),
                          reason="файла не было" if mtime is None else "не читается" if got is None
                          else "отличается от базы")
            try:
                write(path, domains)
            except OSError as exc:  # файл открыт и заперт, нет прав — повторим при следующей сверке
                result.update(changed=False, error=f"{type(exc).__name__}: {exc}")
                _state.pop(path, None)
                if log:
                    log(f"[!] domains.xlsx: не записать ({exc}) — повторю при следующей сверке")
                return result
            _report(result, log)
            mtime = os.path.getmtime(path)
        _state[path] = (domains, mtime, now)
        return result


def _report(result: dict[str, Any], log: Optional[Callable[[str], None]]) -> None:
    from .activity import log as activity_log

    added, removed = result.get("added") or [], result.get("removed") or []
    detail = (f"{result['reason']}; доменов {result['domains']}"
              + (f"; добавлено: {', '.join(added[:20])}" if added else "")
              + (f"; убрано лишнее: {', '.join(removed[:20])}" if removed else ""))
    activity_log("domains_file", result["path"], detail, level="ok")
    if log:
        log(f"[*] domains.xlsx приведён к базе: {detail}")


def sync_collector(db_path: Optional[str] = None, *, force: bool = False,
                   log: Optional[Callable[[str], None]] = None) -> Optional[dict[str, Any]]:
    """Сверка по пути к базе сбора (только чтение базы); базы нет — None. Сбой не роняет вызывающего."""
    from .db.connection import Database

    path = db_path or config.db_path()
    if not os.path.isfile(path):
        return None
    try:
        db = Database(path, read_only=True)
    except Exception:  # noqa: BLE001 — база занята/битая: сверка в следующий раз
        return None
    try:
        return sync(db, force=force, log=log)
    except Exception as exc:  # noqa: BLE001 — учёт доменов не останавливает сбор и сайт
        if log:
            log(f"[!] domains.xlsx: сверка не удалась: {type(exc).__name__}: {exc}")
        return None
    finally:
        db.close()


class Checker:
    """Фоновая сверка раз в ``CHECK_SECONDS`` (дашборд работает постоянно — он и сверяет)."""

    def __init__(self, db_path: str, interval: float = CHECK_SECONDS):
        self.db_path, self.interval = db_path, interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="photo-parser-domains", daemon=True)

    def start(self) -> "Checker":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            sync_collector(self.db_path, force=True)
            self._stop.wait(self.interval)
