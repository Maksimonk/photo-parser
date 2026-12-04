"""Очередь страниц: файл ``data/database/queue.txt`` и общий смысл «разобрать очередь».

Не путать с ``data/database/block/urls.txt`` — тот файл только запрещает.
Формат тот же: один URL на строку, ``#`` — комментарий.

Ссылки, которые поставил человек (``queue.txt``, ``scraper add``, стартовые URL), лежат
в очереди с глубиной 0 и разбираются всегда, какой бы ни была глубина обхода. Глубина
ограничивает только ссылки, найденные обходом на страницах. Одно и то же значение
у всех входов: пункт меню «Разобрать очередь», ``--parse-queue``, ``scraper run`` без
URL, ``scraper resume`` и ``scraper watch`` — см. ``begin_queue_run``.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from . import config, urls
from .activity import log as activity_log
from .block.lists import normalize_listed_url
from .crawl import _SKIP_SCHEMES, is_followable

if TYPE_CHECKING:
    from .db import LinkRepository

QUEUE_FILENAME = "queue.txt"
_HEADER = (
    "# Ссылки на разбор — один URL на строку.\n"
    "# Не путать с data/database/block/urls.txt (это запреты).\n"
    "# http/https и слэш в конце не важны: это одна страница.\n"
    "# Метки ?ysclid= / ?gclid= / ?utm_* (в любом месте query) снимаются.\n"
    "# Пустые строки и комментарии (# …) пропускаются.\n"
    "# Разобранные ссылки парсер сам комментирует: «# спарсено ГГГГ-ММ-ДД: URL».\n"
    "#\n"
    "# Сбор подхватывает файл сам: python -m scraper run (без URL), scraper watch,\n"
    "# меню «Разобрать очередь». Только добавить в очередь, не разбирая:\n"
    "#   python -m scraper import   (или меню: «Добавить ссылки из queue.txt в очередь»)\n"
    "\n"
)


@dataclass
class ImportResult:
    path: str
    added: int = 0
    known: int = 0
    skipped: int = 0
    known_status: list[tuple[str, Optional[str]]] = field(default_factory=list)
    skipped_lines: list[str] = field(default_factory=list)
    commented: int = 0
    # уже известные ссылки из файла, у которых глубина была > 0 (старые версии клали 1)
    repaired: int = 0


def queue_file_path() -> str:
    return config.queue_file_path()


def ensure_queue_file(path: Optional[str] = None) -> str:
    target = os.path.abspath(path or queue_file_path())
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if not os.path.isfile(target):
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(_HEADER)
    return target


def read_queue_lines(path: Optional[str] = None) -> list[str]:
    target = path or queue_file_path()
    if not os.path.isfile(target):
        return []
    items: list[str] = []
    with open(target, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            items.append(line)
    return items


def import_queue(
    links: "LinkRepository",
    *,
    path: Optional[str] = None,
    sanitize: bool = True,
) -> ImportResult:
    """Прочитать txt и дописать новые URL в ``links``. Уже известные не сбрасывает.

    Повторный вызов (в том числе одновременно из нескольких вкладок) ничего не дублирует: новые
    строки вставляются в транзакции BEGIN IMMEDIATE с проверкой ``url_key``. ``sanitize=False`` —
    без прохода по всем ссылкам базы (подхват файла во время сбора: его уже сделал старт прогона)."""
    target = ensure_queue_file(path)
    result = ImportResult(path=target)
    cleaned = links.sanitize_stored_urls() if sanitize else 0
    if cleaned:
        activity_log("link_strip_tracking", "links", f"count={cleaned}", level="ok")
    from .site_categories import split_lines

    raw_lines = split_lines(read_queue_lines(target), links.db)  # «адрес #3» — метка категории (D-099)
    seen: set[str] = set()
    fresh: list[str] = []
    lowered: list[str] = []
    source = os.path.basename(target)
    for line in raw_lines:
        scheme = line.split(":", 1)[0].lower()
        if scheme in _SKIP_SCHEMES or scheme == "ftp":
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        host_part = line.split("/")[0]
        if "://" not in line and ("." not in host_part or " " in line):
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        url = normalize_listed_url(line)
        key = urls.page_url_key(url) if url else ""
        if not url or not key or not is_followable(url):
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        if key in seen:
            result.skipped += 1
            result.skipped_lines.append(line)
            continue
        seen.add(key)
        row = links.get(url)
        if row is not None:
            result.known += 1
            result.known_status.append((url, row["status"]))
            if row["status"] != "parsed" and int(row["depth"] or 0) > 0:
                lowered.append(url)
            continue
        fresh.append(url)
    # глубина 0: ссылку поставил человек — разбирается при любой глубине обхода
    if fresh:
        result.added = links.add_discovered(fresh, source_url=source, depth=0)
    if lowered:
        links.add_discovered(lowered, source_url=source, depth=0)  # MIN(depth, 0)
        result.repaired = len(lowered)
    result.commented = comment_parsed(links, path=target)
    activity_log(
        "queue_import",
        target,
        f"added={result.added} known={result.known} skipped={result.skipped}",
        level="ok" if result.added else "info",
    )
    return result


# разбор очереди подхватывает queue.txt, дописанный во время сбора, — проверка не чаще (с)
QUEUE_FOLLOW_SECONDS = 30.0


class QueueFileFollower:
    """Подхват ``queue.txt`` во время разбора очереди (D-102): ссылки, дописанные в файл, пока сбор
    идёт, попадают в очередь этого же сбора, а не ждут следующего запуска.

    Дёшево: не чаще раза в ``interval`` секунд смотрит только размер и время изменения файла;
    читает и импортирует, лишь когда они поменялись. Ошибки (файл занят, база занята) не роняют
    сбор — попробуем в следующий раз. Вызов ``follower(force=True)`` — проверить сейчас (очередь
    кончилась: прежде чем закончить, взглянуть на файл ещё раз).
    """

    def __init__(self, links: "LinkRepository", *, path: Optional[str] = None,
                 interval: float = QUEUE_FOLLOW_SECONDS, clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] = print):
        self.links = links
        self.path = path or queue_file_path()
        self.interval = float(interval)
        self.clock = clock
        self.log = log
        self._seen = self._signature()  # старт прогона файл уже подхватил (begin_queue_run)
        self._next = clock() + self.interval

    def _signature(self) -> Optional[tuple[int, int]]:
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def __call__(self, force: bool = False) -> int:
        """Сколько ссылок добавлено (0 — файл не менялся, рано или не вышло)."""
        now = self.clock()
        if not force and now < self._next:
            return 0
        self._next = now + self.interval
        current = self._signature()
        if current is None or current == self._seen:
            return 0
        try:
            result = import_queue(self.links, path=self.path, sanitize=False)
        except Exception as exc:  # noqa: BLE001 — подхват файла никогда не роняет сбор
            from .errors import report

            report("queue_follow", self.path, f"{type(exc).__name__}: {exc}")
            return 0
        # своё «закомментировано спарсенное» тоже меняет файл — запомнить уже после него
        self._seen = self._signature()
        added = result.added + result.repaired
        if added:
            self.log(f"[+] queue.txt дописан во время сбора: новых в очереди {result.added}"
                     + (f", поправлена глубина у {result.repaired}" if result.repaired else ""))
        return added


def print_import_result(result: ImportResult) -> None:
    print(
        f"[+] {os.path.basename(result.path)}: добавлено {result.added}, "
        f"уже в базе {result.known}, пропущено {result.skipped}"
    )
    print(f"[*] файл: {result.path}")
    if result.commented:
        print(f"[*] закомментировано уже разобранных: {result.commented}")
    for url, status in result.known_status[:8]:
        label = "очередь" if status is None else status
        print(f"    уже была: {url} ({label})")
    extra = len(result.known_status) - 8
    if extra > 0:
        print(f"    … ещё {extra}")
    for line in result.skipped_lines[:5]:
        print(f"    пропуск: {line}")
    extra_skip = len(result.skipped_lines) - 5
    if extra_skip > 0:
        print(f"    … ещё {extra_skip} пропусков")


PARSED_MARK = "# спарсено"


def comment_parsed(links: "LinkRepository", *, path: Optional[str] = None) -> int:
    """Закомментировать в файле очереди строки, чьи страницы успешно разобраны.

    Строки не удаляются: ``URL`` → ``# спарсено ГГГГ-ММ-ДД: URL``. Только статус
    ``parsed``; отложенные (капча, ошибки, robots) остаются активными. Остальное
    в файле (порядок, комментарии, пустые строки) не меняется; запись атомарная.
    Возвращает число закомментированных строк.
    """
    import time

    target = path or queue_file_path()
    for _attempt in range(5):
        if not os.path.isfile(target):
            return 0
        changed = _comment_parsed_once(links, target, time.strftime("%Y-%m-%d"))
        if changed is not None:
            return changed
        time.sleep(0.05)  # файл дописали, пока мы его переписывали: ещё раз, ничего не теряя
    return 0


def _comment_parsed_once(links: "LinkRepository", target: str, today: str) -> Optional[int]:
    """Один проход; None — файл изменился между чтением и заменой (строки не потеряны)."""
    before = os.stat(target)
    with open(target, encoding="utf-8") as fh:
        lines = fh.readlines()
    changed = 0
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line and not line.startswith("#"):
            from .site_categories import split_label

            # «адрес #3» — метка категории (D-099): ключ — по адресу без метки
            url = normalize_listed_url(split_label(line)[0])
            row = links.get(url) if url else None
            if row is not None and row["status"] == "parsed":
                newline = "\n" if raw.endswith("\n") else ""
                out.append(f"{PARSED_MARK} {today}: {line}{newline}")
                changed += 1
                continue
        out.append(raw)
    if not changed:
        return 0
    # своё имя у каждого процесса и потока: вкладки сбора подхватывают файл одновременно (D-102)
    tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.writelines(out)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        now = os.stat(target)
    except OSError:
        now = None
    if now is None or (now.st_size, now.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        os.remove(tmp)
        return None
    os.replace(tmp, target)
    activity_log("queue_commented", target, f"count={changed}", level="ok")
    return changed


# --- общий смысл «разобрать очередь» --------------------------------------------------


def last_run_config(db: Any) -> dict[str, Any]:
    """Настройки последнего прогона (``runs.config_json``) — для продолжения с места обрыва."""
    import json

    row = db.query_one(
        "SELECT config_json FROM runs WHERE config_json IS NOT NULL ORDER BY run_id DESC LIMIT 1"
    )
    if row is None:
        return {}
    try:
        data = json.loads(row["config_json"] or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def last_run_whole_site(db: Any) -> bool:
    """Прошлый прогон шёл с «весь сайт». Записи прогонов до этой правки флага не несут — для них False
    (как и было: очередь продолжала на записанной глубине)."""
    cfg = last_run_config(db)
    return bool(cfg.get("crawl_whole_site") or cfg.get("same_domain_only"))


def effective_depth(args: Any) -> int:
    """Глубина, с которой пойдёт сбор: «весь сайт» без явной глубины — без предела."""
    from .settings import UNLIMITED_DEPTH

    depth = int(getattr(args, "crawl_depth", 0) or 0)
    if getattr(args, "crawl_whole_site", False) and depth == 0:
        return UNLIMITED_DEPTH
    return max(0, depth)


def due_count(links: "LinkRepository", max_depth: int, *,
              allowed_domains: Optional[list[str]] = None, batch_id: Optional[int] = None) -> int:
    """Сколько страниц можно разобрать прямо сейчас: глубина ≤ ``max_depth``, срок
    повтора наступил, домен не на паузе. ``batch_id`` — только эта пачка (``--only-given``)."""
    import time

    import json

    from .db.repository import _DOMAIN_READY_SQL, DOMAIN_IN_JSON_SQL, QUEUE_PREDICATE_SQL

    now = time.time()
    sql = (f"SELECT COUNT(*) AS n FROM links WHERE {QUEUE_PREDICATE_SQL} AND {_DOMAIN_READY_SQL} "
           "AND depth <= ?")
    params: list[Any] = [now, now, now, max_depth]
    if allowed_domains is not None:
        sql += " AND " + DOMAIN_IN_JSON_SQL  # тысячи сайтов — один параметр
        params.append(json.dumps(list(allowed_domains)))
    if batch_id is not None:
        sql += " AND batch_id = ?"
        params.append(int(batch_id))
    row = links.db.query_one(sql, params)
    return int(row["n"]) if row else 0


def waiting_count(links: "LinkRepository", *, min_depth: int = 0,
                  domains: Optional[list[str]] = None) -> int:
    """Ждут разбора (в том числе с отложенным повтором) с глубиной ≥ ``min_depth``;
    ``domains`` — только эти сайты."""
    import json

    from .db.repository import DOMAIN_IN_JSON_SQL

    sql = ("SELECT COUNT(*) AS n FROM links WHERE (status IS NULL OR status IN "
           "('parsing', 'failed', 'captcha')) AND depth >= ?")
    params: list[Any] = [min_depth]
    if domains is not None:
        sql += " AND " + DOMAIN_IN_JSON_SQL
        params.append(json.dumps(list(domains)))
    row = links.db.query_one(sql, params)
    return int(row["n"]) if row else 0


def resolve_queue_depth(args: Any, db: Any, *, explicit: Optional[int], settings: Any) -> int:
    """Глубина для разбора очереди: флаг → settings.json → прерванный прогон → умолчание.

    ``args`` уже прошли ``settings.apply_to_args``: там 0 (только явно заданные ссылки)
    или «без предела», если в настройках «весь сайт» / лимит страниц.
    """
    if explicit is not None:
        return max(0, int(explicit))
    if getattr(settings, "crawl_depth", None) is not None:
        return int(args.crawl_depth)
    last = last_run_config(db).get("crawl_depth")
    if last is not None:
        try:
            return max(0, int(last))
        except (TypeError, ValueError):
            pass
    return int(getattr(args, "crawl_depth", 0) or 0)


def begin_queue_run(
    args: Any,
    links: "LinkRepository",
    *,
    explicit_depth: Optional[int],
    settings: Any,
    import_file: bool = True,
    log: Callable[[str], None] = print,
) -> None:
    """Подготовить ``args`` к разбору очереди — одинаково для меню, флагов и команд.

    1. ``queue.txt`` подхватывается (новые строки — в очередь с глубиной 0);
    2. глубина — ``resolve_queue_depth``; ссылки, поставленные человеком, — всегда;
    3. режим продолжения: страницы очереди и новые ссылки в пределах глубины;
    4. сколько найденных обходом ссылок ждут за пределом глубины — подсказка.
    """
    from .settings import UNLIMITED_DEPTH

    if import_file and os.path.isfile(queue_file_path()):
        result = import_queue(links)
        if result.added or result.repaired:
            log(f"[+] queue.txt: новых в очереди {result.added}"
                + (f", поправлена глубина у {result.repaired}" if result.repaired else ""))
    args.crawl_depth = resolve_queue_depth(args, links.db, explicit=explicit_depth, settings=settings)
    args.resume = True
    args.queue_only = False
    depth = effective_depth(args)
    beyond = waiting_count(links, min_depth=depth + 1) if depth < UNLIMITED_DEPTH else 0
    if beyond:
        log(f"[*] Ещё {beyond} найденных обходом ссылок ждут за пределом глубины {depth}; "
            f"разобрать и их: --depth {depth + 1} (или crawl_depth в настройках)")


@dataclass
class AddResult:
    added: list[str] = field(default_factory=list)
    known: list[tuple[str, Optional[str]]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    reset: int = 0


def add_urls(links: "LinkRepository", raw_urls: list[str], *, force: bool = False) -> AddResult:
    """Поставить URL в очередь (глубина 0), ничего не открывая. ``force`` — разобрать заново."""
    from .site_categories import split_lines

    result = AddResult()
    for raw in split_lines(raw_urls, links.db):  # «адрес #3» — метка категории (D-099)
        text = (raw or "").strip()
        scheme = text.split(":", 1)[0].lower() if ":" in text else ""
        if not text or scheme in _SKIP_SCHEMES or scheme == "ftp":
            result.skipped.append(raw)
            continue
        url = urls.stored_http_url(text if "://" in text else f"https://{text}")
        if not is_followable(url):
            result.skipped.append(raw)
            continue
        row = links.get(url)
        if row is not None and force and row["status"] is not None:
            result.reset += links.reset_links(url=url)
            row = links.get(url)
        if links.add_discovered([url], source_url=url, depth=0):
            result.added.append(url)
        else:
            result.known.append((url, row["status"] if row is not None else None))
    activity_log("queue_add", "links", f"added={len(result.added)} known={len(result.known)}",
                 level="ok" if result.added else "info")
    return result


def pending_file_lines(links: Optional["LinkRepository"] = None,
                       path: Optional[str] = None) -> tuple[int, int]:
    """(активных строк в queue.txt, из них ещё не в базе — не подхвачены)."""
    lines = read_queue_lines(path)
    if links is None:
        return len(lines), len(lines)
    from .site_categories import split_label

    missing = 0
    for line in lines:
        url = normalize_listed_url(split_label(line)[0])  # «адрес #3» — без метки категории
        if url and links.get(url) is None:
            missing += 1
    return len(lines), missing
