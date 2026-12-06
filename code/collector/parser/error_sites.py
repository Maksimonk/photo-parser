"""D-132: «Спарсить сайты с ошибками» — вручную вернуть в работу ссылки, которые уже прошли сбор с ошибкой
(HTTP 403, «запрещено подключение с IP сервера», капча, 5xx/429, тайм-ауты и сеть, прочие, по желанию 404/410).

Ничего не теряется:

* ищутся все виды, в которых такие ссылки лежат в базе: ``failed`` / ``dead`` / ``captcha`` / ``gone``, «отложенные»
  D-131 (пометка «запрещено подключение с IP сервера»), «повтор: временная ошибка (была dead) — HTTP 403» и уже
  возвращённые, но ещё не пройденные (``status`` пуст, ``last_error`` есть) — повторный запуск подхватит их же;
* разобранные (``parsed``), идущие (``parsing``), отсечённые (``blocked``, ``robots``) не трогаются;
* до любых изменений список ссылок пишется в файл (``database/retry_sites/…tsv``);
* ``last_error`` остаётся — история ошибки видна; меняются только статус, попытки, срок повтора, аренда, пачка;
* сайт снова не пустит — правила сбора (D-120/D-131) вернут ссылки в карантин, а не удалят.
"""

from __future__ import annotations

import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from . import config, link_rules, urls
from .activity import log as activity_log
from .db.repository import ACCESS_NOTE_PREFIX, SQL_CHUNK

# вид ошибки → подпись (порядок — как в форме дашборда)
KINDS: tuple[tuple[str, str], ...] = (
    ("403", "HTTP 403 (сайт не пускает)"),
    ("ip", "запрещено подключение с IP (451, Access denied)"),
    ("captcha", "капча / антибот"),
    ("server", "ошибки сервера 5xx, 429"),
    ("network", "тайм-ауты и сеть (DNS, соединение, TLS)"),
    ("other", "прочие ошибки"),
    ("gone", "404 / 410 (страницы нет)"),
)
KIND_IDS = tuple(k for k, _ in KINDS)
DEFAULT_KINDS = ("403", "ip")
RETRY_DIRNAME = "retry_sites"

# статусы ссылок, которые прошли сбор с ошибкой; пустой статус с ``last_error`` — уже возвращённые
ERROR_STATUSES = ("failed", "dead", "captcha", "gone")
_CANDIDATES_SQL = ("(status IN ('failed', 'dead', 'captcha', 'gone') "
                   "OR (status IS NULL AND COALESCE(last_error, '') != ''))")

_HTTP_403 = re.compile(r"\bHTTP 403\b")
_SERVER_TEXT = re.compile(r"\bHTTP (?:5\d\d|429|408|425)\b|err_http_response_code_failure", re.I)
_CAPTCHA_TEXT = re.compile(r"капча|антибот|captcha", re.I)


def classify(status: Optional[str], http_status: Optional[int], last_error: Optional[str]) -> str:
    """Вид ошибки ссылки (``KIND_IDS``). 403 — и отложенные D-131 (они тоже с пометкой «запрещено с IP»)."""
    text = last_error or ""
    code = int(http_status) if http_status not in (None, "") else None
    if status == "gone":
        return "gone"
    if code == 403 or _HTTP_403.search(text):
        return "403"
    if text.startswith(ACCESS_NOTE_PREFIX) or code == 451:
        return "ip"
    if status == "captcha" or _CAPTCHA_TEXT.search(text):
        return "captcha"
    if (code is not None and (code >= 500 or code in (408, 425, 429))) or _SERVER_TEXT.search(text):
        return "server"
    if link_rules.is_network_error(text):
        return "network"
    return "other"


def parse_kinds(text: Optional[str]) -> tuple[str, ...]:
    """``"403,ip"`` → ("403", "ip"); ``all`` — все, кроме 404/410; пусто — по умолчанию. Неизвестное — ValueError."""
    parts = [p.strip().lower() for p in re.split(r"[,\s]+", text or "") if p.strip()]
    if not parts:
        return DEFAULT_KINDS
    if parts == ["all"]:
        return tuple(k for k in KIND_IDS if k != "gone")
    bad = [p for p in parts if p not in KIND_IDS]
    if bad:
        raise ValueError(f"неизвестный вид ошибки: {', '.join(bad)} (есть: {', '.join(KIND_IDS)}, all)")
    return tuple(dict.fromkeys(parts))


@dataclass
class Found:
    rows: list[dict[str, Any]] = field(default_factory=list)  # выбранные ссылки
    by_kind: Counter = field(default_factory=Counter)  # ссылок по видам (всех, не только выбранных)
    domains_by_kind: dict[str, set[str]] = field(default_factory=dict)

    @property
    def domains(self) -> list[str]:
        return sorted({r["domain"] for r in self.rows if r["domain"]})


def find(db: Any, kinds: Iterable[str] = DEFAULT_KINDS, *, domain: Optional[str] = None) -> Found:
    """Все ссылки с ошибкой; ``rows`` — только видов ``kinds`` (и домена ``domain`` с поддоменами)."""
    wanted = set(kinds)
    sql = ("SELECT link_id, url, domain, status, http_status, last_error, depth FROM links WHERE "
           + _CANDIDATES_SQL)
    params: list[Any] = []
    if domain:
        host = urls.normalize_domain(domain) or domain.strip().lower()
        like = host.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        sql += " AND (domain = ? OR domain LIKE ? ESCAPE '\\')"
        params += [host, "%." + like]
    found = Found()
    for row in db.query_all(sql + " ORDER BY domain, link_id", params):
        kind = classify(row["status"], row["http_status"], row["last_error"])
        found.by_kind[kind] += 1
        found.domains_by_kind.setdefault(kind, set()).add(row["domain"] or "")
        if kind in wanted:
            item = dict(row)
            item["kind"] = kind
            found.rows.append(item)
    return found


def summary_lines(found: Found, kinds: Sequence[str]) -> list[str]:
    labels = dict(KINDS)
    out = []
    for kind in KIND_IDS:
        n = found.by_kind.get(kind, 0)
        if not n:
            continue
        mark = "→" if kind in kinds else " "
        sites = len(found.domains_by_kind.get(kind, ()))
        out.append(f"  {mark} {labels[kind]}: ссылок {n}, сайтов {sites}")
    return out or ["  ссылок с ошибками нет"]


def default_path(kinds: Sequence[str]) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return os.path.join(config.database_dir(), RETRY_DIRNAME, f"{stamp}-{'-'.join(kinds) or 'none'}.tsv")


def save_list(rows: Sequence[dict[str, Any]], path: str, *, note: str = "") -> str:
    """Список ссылок — в файл (сначала во временный, потом переименовать): адрес, вид, статус, код, ошибка."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(f"# ссылки с ошибками, возвращённые в работу (D-132){' — ' + note if note else ''}\n")
        fh.write("# url\tвид\tбыл статус\tHTTP\tпоследняя ошибка\n")
        for r in rows:
            error = re.sub(r"\s+", " ", str(r.get("last_error") or ""))[:300]
            fh.write(f"{r['url']}\t{r['kind']}\t{r.get('status') or ''}\t{r.get('http_status') or ''}\t{error}\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


@dataclass
class Reopened:
    batch_id: int
    links: int = 0  # ссылок с ошибкой — снова в очереди
    pending: int = 0  # ещё не пробованных страниц тех же сайтов — в ту же пачку
    sites_resumed: list[str] = field(default_factory=list)  # снята пауза / метка «запрещено с IP»
    sites_kept_paused: list[str] = field(default_factory=list)  # пауза вручную — не трогаю


def reopen(links: Any, sites: Any, rows: Sequence[dict[str, Any]], *,
           busy_batches: Iterable[int] = ()) -> Reopened:
    """Ссылки ``rows`` — снова в очередь, в новую пачку (с ними — ждущие страницы тех же сайтов); паузы сайтов
    сняты (кроме поставленных вручную). Одна транзакция; меняются только строки, которые всё ещё с ошибкой."""
    db = links.db
    keep = {int(b) for b in busy_batches}
    now = time.time()
    ids = [int(r["link_id"]) for r in rows]
    domains = sorted({r["domain"] for r in rows if r["domain"]})
    with db.transaction():
        result = Reopened(batch_id=links.new_batch_id())
        for i in range(0, len(ids), SQL_CHUNK):
            part = ids[i:i + SQL_CHUNK]
            cur = db.execute(
                "UPDATE links SET status = NULL, attempts = 0, next_retry_at = NULL, lease_owner = NULL, "
                f"lease_expires_at = NULL, batch_id = ? WHERE link_id IN ({','.join('?' * len(part))}) "
                f"AND {_CANDIDATES_SQL}", [result.batch_id, *part])
            result.links += int(getattr(cur, "rowcount", 0) or 0)
        for i in range(0, len(domains), SQL_CHUNK):
            part = domains[i:i + SQL_CHUNK]
            keep_sql = f" AND batch_id NOT IN ({','.join('?' * len(keep))})" if keep else ""
            cur = db.execute(
                f"UPDATE links SET batch_id = ? WHERE domain IN ({','.join('?' * len(part))}) AND status IS NULL "
                f"AND (batch_id IS NULL OR batch_id != ?{keep_sql})",
                [result.batch_id, *part, result.batch_id, *sorted(keep)])
            result.pending += int(getattr(cur, "rowcount", 0) or 0)
        for domain in domains:
            row = sites.get(domain)
            if row is None:
                continue
            manual = row["status"] == "paused" and float(row["backoff_until"] or 0) > now
            if manual:
                result.sites_kept_paused.append(domain)
                continue
            if float(row["backoff_until"] or 0) > now or row["status"] not in (None, "", "active"):
                db.execute("UPDATE sites SET backoff_until = NULL, status = 'active', updated_at = ? "
                           "WHERE domain = ?", (now, domain))
                result.sites_resumed.append(domain)
    activity_log("retry_error_sites", f"пачка {result.batch_id}",
                 f"links={result.links} pending={result.pending} sites={len(domains)} "
                 f"resumed={len(result.sites_resumed)} kept_paused={len(result.sites_kept_paused)}", level="ok")
    return result
