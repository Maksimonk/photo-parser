"""Site crawl: photos, then same-domain unparsed, then external sites."""

from __future__ import annotations

import re
import sqlite3

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urljoin, urlparse

from . import link_rules, urls
from .activity import log as activity_log
from .block import BlockPolicy, notify_blocked
from .db import DEFAULT_MAX_ATTEMPTS, BlockedAttemptRepository, LinkRepository
from .db.connection import DatabaseError, is_transient_db_error
from .db.repository import (
    ACCESS_NOTE_PREFIX,
    DOMAIN_FULL,
    FORBIDDEN_403_NOTE,
    POLICY_NOTE_PREFIX,
    SiteRepository,
    backoff_delay,
    policy_block_reason,
)
from .errors import report
from .filters import IMAGE_EXT
from . import netguard
from .netguard import NetworkDown
from .outcomes import (ACCESS_RETRY_SECONDS, AccessRestricted, BlockedRedirect, BrowserCrashed, CrawlInterrupted,
                       DomainPaused, HttpErrorPage, PageOutcome)
from .stopkey import pause_keys

# первая пауза перед повтором временного отказа (429/503/5xx), дальше ×2
RETRY_BASE_SECONDS = 60.0
# сколько раз подряд можно перезапустить упавший браузер на одной странице
MAX_CRASH_RETRIES_PER_PAGE = 2
# «весь сайт» при возобновлении: список своих сайтов (домены стартовых ссылок) — заново раз в столько с
SEED_DOMAINS_REFRESH_SECONDS = 60.0
# сетевые ошибки домена подряд (тайм-аут, сброс, DNS, TLS) — с этой пауза всего домена (растущая)
NETWORK_ERROR_STREAK = 3
# robots.txt не скачался: пауза домена, если сам ответ не назвал срок
ROBOTS_UNAVAILABLE_PAUSE_SECONDS = 600.0
# наша сеть перегружена (много вкладок): страница не дождалась загрузки — вернуть в очередь без
# попытки и чуть подождать, не наказывая сайт
CONGESTION_PAUSE_SECONDS = 5.0

# не уводить залогиненную сессию
_SKIP_PATH_MARKERS = (
    "/logout", "/log-out", "/signout", "/sign-out", "/sign_out",
)
_SKIP_SCHEMES = ("mailto", "tel", "javascript", "data", "blob", "file")
# вход, регистрация, сброс пароля: фото людей там нет, зато капча в форме (declarator.org/accounts/…)
# — найденные обходом такие страницы не открываются; вписанные человеком — открываются
_AUTH_PATH = re.compile(
    r"/(accounts?|auth|users?|profile)/(login|log-in|signin|sign-in|signup|sign-up|register|registration|"
    r"reset-password|password[-_]?reset|forgot[-_]?password|recover)(/|$)|"
    r"/(login|log-in|signin|sign-in|signup|sign-up|register|registration|reset-password|password[-_]?reset|"
    r"forgot[-_]?password|wp-login\.php)(/|$)",
    re.I,
)


def is_auth_page(url: str) -> bool:
    """Страница входа / регистрации / сброса пароля (по пути адреса)."""
    try:
        return bool(_AUTH_PATH.search(urlparse(url).path or ""))
    except ValueError:
        return False
# ловушки обхода: календари/фильтры генерируют бесконечные URL
MAX_URL_LENGTH = 2048
# сегмент пути, повторённый столько раз (/a/b/a/b/a/b), — петля относительных ссылок
MAX_SEGMENT_REPEATS = 3
# не страницы: скачивание файлов, медиа, служебные ресурсы
NON_PAGE_EXT = (
    ".pdf", ".zip", ".rar", ".7z", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".exe", ".dmg",
    ".pkg", ".apk", ".msi", ".iso", ".bin", ".doc", ".docx", ".xls", ".xlsx", ".ppt",
    ".pptx", ".odt", ".ods", ".rtf", ".csv", ".mp3", ".wav", ".ogg", ".flac", ".m4a",
    ".mp4", ".webm", ".avi", ".mov", ".mkv", ".m3u8", ".css", ".js", ".mjs", ".json",
    ".xml", ".ics", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".ico", ".svg",
)


VisitFn = Callable[..., Sequence[str]]
ConfirmReparse = Callable[[str, Mapping[str, Any]], bool]

_STATUS_RU = {
    None: "ещё не спарсена (в очереди)",
    "parsing": "не дошла до конца (parsing)",
    "failed": "не была спарсена (ошибка)",
    "parsed": "уже спарсена",
    "blocked": "в запрете",
    "popup_closed": "всплывающая вкладка (не парсим)",
    "captcha": "закрыта капчей (повтор позже)",
    "gone": "страницы нет (404/410)",
    "dead": "исчерпаны попытки",
    "robots": "запрещена robots.txt",
}


class HrefList(list):
    """Ссылки со страницы плюс финальный URL после редиректов (если отличается)."""

    final_url: Optional[str] = None


@dataclass
class CrawlStats:
    pages: int = 0
    skipped_parsed: int = 0
    links_stored: int = 0
    visit_errors: int = 0
    blocked_skipped: int = 0
    blocked_warned: int = 0
    aborted: bool = False
    rolled_back: int = 0
    yielded: bool = False  # вкладка уступила место: координатор сбавил число вкладок (D-101)
    limit_reached: bool = False  # обход закончен своим --max-pages (не нехваткой работы)
    browser_restarts: int = 0
    links_blocked: int = 0  # найденные ссылки, сразу отсечённые правилом «не страница» или запретом
    congestion_released: int = 0  # тайм-ауты при перегрузке сети: в очередь без попытки
    visited: list[str] = field(default_factory=list)
    # вердикты без контента: gone / failed(HTTP) / captcha / robots
    outcomes: Counter = field(default_factory=Counter)


def link_status_text(status: Optional[str]) -> str:
    return _STATUS_RU.get(status, f"статус={status}")


def announce_known_link(
    url: str, row: Mapping[str, Any], *, verbose: bool = False
) -> None:
    if not verbose:
        return
    source = (row["source_url"] or "").strip()
    extra = f" · раньше нашли с {source}" if source and source != url else ""
    print(f"[*] ссылка уже в базе: {url} — {link_status_text(row['status'])}{extra}")
    activity_log(
        "link_known",
        url,
        f"status={row['status'] or 'pending'}{extra}",
    )


def resolve_pagination_same_depth(explicit: Optional[bool]) -> bool:
    """F3: страницы 2, 3, … ленты — на той же глубине (по умолчанию включено)."""
    if explicit is not None:
        return bool(explicit)
    from .settings import load_settings

    return load_settings().pagination_same_depth is not False


# ссылки, уже возвращённые без попытки из-за перегрузки, — в этом процессе (D-126)
_CONGESTION_FORGIVEN: set[str] = set()


def network_congested() -> bool:
    """Перегружена ли наша сеть/машина (много вкладок) — ``tabs_pace.congestion()``, если есть.

    Нет такой функции или она упала — «не перегружено» (как раньше)."""
    try:
        from . import tabs_pace

        probe = getattr(tabs_pace, "congestion", None)
        if probe is None:
            return False
        state = probe()
        return bool(state.get("congested")) if isinstance(state, Mapping) else bool(state)
    except Exception:  # noqa: BLE001 — оценка перегрузки не роняет обход
        return False


def resolve_log_known_links(explicit: Optional[bool]) -> bool:
    if explicit is not None:
        return bool(explicit)
    from .settings import load_settings

    return load_settings().log_known_links is True


_REPARSE_NOTED = False  # пояснение «не интерактивный запуск» — один раз за процесс, а не на каждую ссылку


def ask_reparse(url: str) -> bool:
    """y/n в терминале. Не TTY и обрыв ввода — нет (ничего не трогаем)."""
    global _REPARSE_NOTED
    from .interactive import can_ask

    if not can_ask():
        if not _REPARSE_NOTED:
            _REPARSE_NOTED = True
            print("[*] ссылки на уже разобранные страницы других сайтов пропускаю (запуск без вопросов; "
                  "разобрать их заново — «Разобрать заново» / --force). Дальше об этом не пишу")
        return False
    try:
        with pause_keys():
            answer = input("парсить повторно? y/n\n> ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes", "д", "да")


def _row_map(row: Any) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def page_domain(url: str) -> str:
    """Домен страницы без www: свой сайт vs внешние ссылки."""
    return urls.normalize_domain(url)


def is_followable(url: str) -> bool:
    """Страница в очередь: http(s), не mailto/картинка/logout. Свой сайт и внешние."""
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    scheme = (parsed.scheme or "").lower()
    if scheme in _SKIP_SCHEMES:
        return False
    if scheme not in ("http", "https"):
        return False
    if not page_domain(url):
        return False
    path = (parsed.path or "").lower()
    if any(marker in path for marker in _SKIP_PATH_MARKERS):
        return False
    if path.endswith(IMAGE_EXT) or path.endswith(NON_PAGE_EXT):
        return False
    if len(url) > MAX_URL_LENGTH:
        return False
    segments = [seg for seg in path.split("/") if seg]
    if segments and max(segments.count(seg) for seg in set(segments)) >= MAX_SEGMENT_REPEATS:
        return False
    try:
        parsed.port  # noqa: B018 — битый порт: ValueError
    except ValueError:
        return False
    return True


def resolve_hrefs(raw: Sequence[str], page_url: str) -> list[str]:
    """Абсолютные http(s) URL из href, без дублей по page_url_key."""
    seen: set[str] = set()
    out: list[str] = []
    for href in raw:
        if not href:
            continue
        try:
            absolute = urljoin(page_url, href.strip())
            absolute = urls.stored_http_url(absolute)
            key = urls.page_url_key(absolute)
        except ValueError:
            # один кривой href не должен валить разбор всей страницы
            continue
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(absolute)
    return out


def crawl_site(
    start_url: str,
    *,
    visit: VisitFn,
    links: LinkRepository,
    crawl_depth: int,
    max_pages: int = 200,
    site_domain: Optional[str] = None,
    stop: Optional[Callable[[], bool]] = None,
    same_domain_only: bool = False,
    time_limit_seconds: Optional[float] = None,
    block_policy: Optional[BlockPolicy] = None,
    blocked_attempts: Optional[BlockedAttemptRepository] = None,
    run_id: Optional[int] = None,
    confirm_reparse: Optional[ConfirmReparse] = None,
    queue_only: bool = False,
    abort_requested: Optional[Callable[[], bool]] = None,
    confirm_abort: Optional[Callable[[], bool]] = None,
    log_known_links: Optional[bool] = None,
    owner: Optional[str] = None,
    lease_seconds: Optional[float] = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    on_browser_crash: Optional[Callable[[BaseException], bool]] = None,
    on_outcome: Optional[Callable[[str, PageOutcome], None]] = None,
    resume: bool = False,
    robots: Optional[Callable[[str], Optional[str]]] = None,
    worker_mode: bool = False,
    idle_wait_seconds: float = 2.0,
    per_site: int = 1,
    solo_since: Optional[float] = None,
    batch_id: Optional[int] = None,
    yield_turn: Optional[Callable[[], bool]] = None,
    follow_queue: Optional[Callable[..., int]] = None,
    domains_refresh_seconds: float = SEED_DOMAINS_REFRESH_SECONDS,
    tune: Optional[Callable[[], Optional[Mapping[str, Any]]]] = None,
    pause_step_seconds: float = 2.0,
    pagination_same_depth: Optional[bool] = None,
    congested: Optional[Callable[[], bool]] = None,
) -> CrawlStats:
    """Сначала стартовая страница (фото + сбор ссылок), потом unparsed.

    Ссылки берутся по очереди доменов (D-101): сайт, которого дольше не было и который не открыт
    в соседней вкладке, раньше; на нём — самая неглубокая страница. ``same_domain_only`` без
    возобновления — только свой сайт. ``yield_turn`` (воркер) — перед каждой ссылкой: True —
    координатор сбавил число вкладок, эта вкладка заканчивает (``stats.yielded``).

    ``visit(url, depth, is_first)`` возвращает сырые href со страницы.
    ``crawl_depth=0`` — только старт; ``1`` — старт и ссылки с него, и т.д.
    Страницы со ``status='parsed'`` не открываются сами. Если ссылка уже в базе
    и уже спарсена — пишем в терминал и спрашиваем y/n (старт и ссылки с
    другого сайта). ``n`` — не трогаем. ``y`` — обходим снова, фото по sha256
    не перезаписываются. Свой сайт: уже спарсенные страницы только сообщаем.
    ``confirm_reparse`` — подмена вопроса в тестах.
    ``queue_only`` — не открывать start_url, а разобрать снимок очереди
    (уже собранные, не parsed, не blocked). Новые ссылки с этих страниц
    пишутся в ``links``, но в этом прогоне по ним не ходят.
    ``same_domain_only`` — не уходить на внешние домены (режим «весь сайт»).
    ``time_limit_seconds`` — потолок времени прогона; None = без лимита.
    ``block_policy`` — в списке = пропуск, пока allow_* не true.
    ``abort_requested`` — два пробела (или тест): закончить текущую страницу
    и спросить. ``confirm_abort`` — y/n; да — новые неспарсенные ссылки
    удаляются, разобранная страница остаётся.
    ``log_known_links`` — печатать «ссылка уже в базе». None — из
    settings.json (по умолчанию выключено).

    Отказоустойчивость: ``owner``/``lease_seconds`` — аренда ссылки на время
    разбора; ``max_attempts`` — после стольких падений подряд ссылка ``dead``.
    Внешний вердикт (``PageOutcome``: 404/429/капча/robots) даёт ссылке свой
    статус, обход идёт дальше; ``on_outcome`` — для паузы домена.
    ``robots(url)`` — причина запрета robots.txt или None. Найденные обходом
    ссылки с запретом получают статус ``robots``; явно заданные человеком
    (стартовая, depth 0) открываются с предупреждением.
    ``worker_mode`` — один из нескольких процессов-воркеров над общей очередью:
    захват страницы эксклюзивный (``mark_parsing(exclusive=True)``), домены,
    где у соседей уже ``per_site`` страниц в работе, пропускаются (по умолчанию —
    одна страница на домен за раз; 1 и после 429/503/капчи на домене с ``solo_since``,
    начала прогона), а пустая очередь при живых соседях — повод подождать: они
    могут найти ссылки (так 8 воркеров на одной стартовой странице ждут, пока первый
    её разберёт, и расходятся по найденным).
    ``batch_id`` — только ссылки этой пачки (``run --only-given``): ваши ссылки и
    найденное обходом от них; прежний хвост очереди не трогается.
    ``resume`` — продолжить очередь без стартовой страницы: все не разобранные
    ссылки глубиной 0…``crawl_depth`` (включая прерванные стартовые), новые
    ссылки в пределах глубины тоже берутся — до пустой очереди.
    ``follow_queue`` (разбор очереди без пачки, D-102) — перед выбором ссылки: подхватить
    ``queue.txt``, дописанный во время сбора (сам решает, пора ли; ``force=True`` — проверить сейчас,
    когда очередь кончилась). Возвращает, сколько ссылок добавлено. Ссылки, добавленные в базу
    другими (дашборд, ``scraper add``, соседние сборы), берутся и так — выбор идёт по базе.
    Режим «весь сайт» при возобновлении: список «своих» сайтов (домены стартовых ссылок)
    обновляется раз в ``domains_refresh_seconds`` — сайты, введённые во время сбора, тоже идут.
    ``CrawlInterrupted`` (диск, лимит времени) возвращает ссылку в очередь и
    останавливает обход. ``BrowserCrashed`` передаётся в ``on_browser_crash``:
    True — браузер перезапущен, продолжаем; иначе обход останавливается.
    ``tune()`` — параметры на ходу (D-103), перед каждой ссылкой: ``per_site``, ``max_pages``,
    ``crawl_depth``, ``time_left`` (секунд до лимита, None — без лимита), ``paused`` — пока True,
    новые ссылки не берутся (шаг ``pause_step_seconds``; ``stop``, лимит времени и уступка вкладки
    по-прежнему действуют).
    ``pagination_same_depth`` (F3) — страницы 2, 3, … ленты на той же глубине; None — из
    settings.json (по умолчанию включено).

    Ошибки (решение владельца): временные (сеть, тайм-аут, 5xx, 429, капча, падение браузера) не
    делают ссылку ``dead`` — растущая пауза до суток; серия сетевых ошибок домена — пауза домена;
    недоступный robots.txt — пауза домена, ссылка не отмечается. ``congested()`` — наша сеть
    перегружена (по умолчанию ``tabs_pace.congestion``): тайм-аут тогда не вина сайта — страница
    возвращается в очередь без попытки.
    """
    show_known = resolve_log_known_links(log_known_links)
    same_depth_pages = resolve_pagination_same_depth(pagination_same_depth)
    is_congested = congested or network_congested
    sites = SiteRepository(links.db)
    add_block_reason = policy_block_reason(block_policy)
    start_url = urls.stored_http_url(start_url)
    cleaned = links.sanitize_stored_urls()
    if cleaned:
        print(f"[*] убрал tracking-метки у {cleaned} ссылок в базе")
        activity_log("link_strip_tracking", "links", f"count={cleaned}", level="ok")
    # правила ошибок стали мягче — ссылки, «умершие» по старым, снова в очереди (до выбора первой страницы)
    try:
        revived = links.revive_transient_dead()
    except (sqlite3.OperationalError, DatabaseError) as exc:
        report("revive_dead", "links", f"{type(exc).__name__}: {exc}")
        revived = 0
    if revived:
        print(f"[*] Снова в очереди ссылок, «умерших» на временной ошибке: {revived}")
        activity_log("queue_revive_dead", "links", f"count={revived}", level="ok")
    # D-131: накопленные 403 сайтов, которые ни разу не открылись, — в список «запрещено подключение с IP сервера»
    try:
        with links.db.transaction():
            parked = links.park_forbidden_sites(retry_in=ACCESS_RETRY_SECONDS)
            for domain in parked:
                sites.mark_ip_blocked(domain, ACCESS_RETRY_SECONDS, reason=ACCESS_NOTE_PREFIX + FORBIDDEN_403_NOTE)
    except (sqlite3.OperationalError, DatabaseError) as exc:
        report("park_forbidden", "links", f"{type(exc).__name__}: {exc}")
        parked = []
    if parked:
        print(f"[*] Сайтов с HTTP 403, ни разу не открывшихся: {len(parked)} — ссылки сохранены и ждут, список — "
              "«Управление → Карантин → Запрещено подключение с IP сервера»")
        activity_log("queue_park_forbidden", ", ".join(parked)[:200], f"count={len(parked)}", level="warn")

    planned: Optional[set[str]] = None
    resume_domains: Optional[list[str]] = None
    if queue_only:
        planned = {row["url_key"] for row in links.iter_queue()}
        if not planned:
            print("[*] очередь пуста: нет неспарсенных ссылок")
            activity_log("parse_queue", "links", "empty")
            return CrawlStats()
        print(
            f"[*] разобрать очередь: {len(planned)} ссылок "
            "(уже собранные, не запрещённые, не parsed)"
        )
        activity_log("parse_queue", "links", f"count={len(planned)}")
        seed = links.next_queued("", planned, ())
        start_domain = site_domain or (
            (seed["domain"] if seed is not None else "") or page_domain(start_url)
        )
    elif resume:
        if follow_queue is not None:
            follow_queue(True)  # дописанное в queue.txt между стартом прогона и этим местом
        resume_domains = links.seed_domains(batch_id) if same_domain_only else None
        seed = links.next_unparsed("", max_depth=max(crawl_depth, 0), min_depth=0,
                                   allowed_domains=resume_domains, batch_id=batch_id)
        start_domain = site_domain or ((seed["domain"] if seed is not None else "") or "")
        # воркер: стартовую уже взял сосед — не уходим, ждём найденных им ссылок
        if seed is None and not (worker_mode and links.others_busy(owner, batch_id)):
            print("[*] очередь пуста: продолжать нечего")
            activity_log("resume", "links", "empty")
            return CrawlStats()
    else:
        start_domain = site_domain or page_domain(start_url)
    current_domain = start_domain
    stats = CrawlStats()
    if crawl_depth < 0:
        crawl_depth = 0
    max_pages = max(1, max_pages)
    deadline = (
        time.monotonic() + time_limit_seconds
        if time_limit_seconds is not None and time_limit_seconds >= 0
        else None
    )

    # url_key страниц, которые уже трогали в этом запуске (успех или вылет).
    # Нужен, чтобы сломанный URL со status NULL не крутился в цикле до max_pages.
    attempted: set[str] = set()
    announced: set[str] = set()

    def timed_out() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def decide_reparse(
        url: str,
        row: Mapping[str, Any],
        *,
        is_start: bool,
        from_url: str,
    ) -> bool:
        if row["status"] != "parsed":
            return False
        if not is_start and page_domain(from_url) == page_domain(url):
            return False
        if confirm_reparse is not None:
            return bool(confirm_reparse(url, row))
        return ask_reparse(url)

    def note_known(url: str, row: Mapping[str, Any]) -> None:
        key = urls.page_url_key(url)
        if not key or key in announced:
            return
        announced.add(key)
        announce_known_link(url, row, verbose=show_known)

    # правила «не страница» и запреты — к уже лежащей очереди; проход только когда правила или списки
    # поменялись (один процесс из многих вкладок), снятые запреты возвращают ссылки в очередь
    try:
        ruled = links.sync_queue_rules(block_policy)
    except (sqlite3.OperationalError, DatabaseError) as exc:
        report("queue_rules", "links", f"{type(exc).__name__}: {exc}")
        ruled = {}
    if ruled.get("reopened"):
        print(f"[*] Снова в очереди после снятия запрета: {ruled['reopened']}")
        activity_log("queue_reopen", "links", f"count={ruled['reopened']}", level="ok")
    if ruled.get("blocked"):
        print(f"[*] Не страницы и ссылки в запрете убраны из очереди (обратимо): {ruled['blocked']}")

    # откат «двумя пробелами»: всё, что найдено после этой отметки (номера только растут)
    keep_upto = links.max_link_id()

    def note_network_error(url: str, error: str) -> None:
        """Серия сетевых ошибок домена — пауза всего домена (растущая), а не только этой ссылки."""
        domain = page_domain(url)
        if not domain:
            return
        try:
            streak = sites.record_error(domain)
            if streak >= NETWORK_ERROR_STREAK:
                seconds = link_rules.transient_retry_seconds(streak - NETWORK_ERROR_STREAK + 1)
                sites.backoff(domain, seconds, reason=f"сетевые ошибки подряд: {streak}; {error[:120]}")
                print(f"[*] Домен {domain} на паузе {int(seconds) // 60} мин: {streak} сетевых ошибок подряд")
        except (sqlite3.OperationalError, DatabaseError) as exc:
            report("site_backoff", url, f"{type(exc).__name__}: {exc}")

    def maybe_abort_after_page() -> bool:
        if abort_requested is None or not abort_requested():
            return False
        print("[*] Страница закончена.")
        if confirm_abort is not None:
            yes = bool(confirm_abort())
        else:
            with pause_keys():
                try:
                    answer = input("прекратить парсинг? y/n\n> ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return False
            yes = answer in ("y", "yes", "д", "да")
        if not yes:
            return False
        stats.aborted = True
        stats.rolled_back = links.drop_new_unparsed(keep_upto)
        print(
            f"[*] Прогон остановлен. Новых неспарсенных ссылок откатил: "
            f"{stats.rolled_back}. Разобранные страницы и фото на месте."
        )
        activity_log(
            "run_abort",
            current_domain,
            f"rolled_back={stats.rolled_back}",
            level="warn",
        )
        return True

    def process(url: str, depth: int, is_first: bool) -> None:
        url = urls.stored_http_url(url)
        attempted.add(urls.page_url_key(url))
        existing = links.get(url)
        existing_row = _row_map(existing) if existing is not None else None
        if existing_row is not None:
            note_known(url, existing_row)
            if existing_row["status"] == "parsed":
                if not decide_reparse(
                    url, existing_row, is_start=is_first, from_url=url
                ):
                    print("[*] оставляю как есть, повторно не открываю")
                    activity_log("reparse_no", url, "status=parsed")
                    stats.skipped_parsed += 1
                    return
                print("[*] собираю повторно, те же фото не перезапишу")
                activity_log("reparse_yes", url, "status=parsed", level="ok")
        if block_policy is not None:
            hit = block_policy.evaluate(url)
            notify_blocked(
                url, hit, attempts=blocked_attempts, run_id=run_id
            )
            if hit.skip:
                links.mark_blocked(url, source_url=url, depth=depth)
                stats.blocked_skipped += 1
                return
            if hit.matched:
                stats.blocked_warned += 1
        if robots is not None:
            reason = robots(url)
            if reason and getattr(reason, "temporary", False) and depth != 0:
                # robots.txt не скачался (сайт не ответил): пауза всего домена, ссылка не отмечается —
                # остальные ссылки домена тоже ждут, а не получают каждая свою ошибку
                pause = float(getattr(reason, "retry_in", None) or ROBOTS_UNAVAILABLE_PAUSE_SECONDS)
                domain = page_domain(url)
                try:
                    sites.backoff(domain, pause, reason=str(reason))
                except (sqlite3.OperationalError, DatabaseError) as exc:
                    report("site_backoff", url, f"{type(exc).__name__}: {exc}")
                stats.outcomes["robots_wait"] += 1
                print(f"[*] {url}: {reason} — домен {domain} подождёт {int(pause) // 60} мин")
                return
            if reason:
                if depth == 0:
                    print(f"[!] {url}: {reason} — открываю, потому что URL задан явно")
                    activity_log("robots_override", url, reason, level="warn")
                else:
                    links.mark_outcome(url, "robots", error=reason)
                    stats.outcomes["robots"] += 1
                    print(f"[*] {url}: {reason} — пропускаю")
                    activity_log("robots_skip", url, reason)
                    return
        attempt = links.mark_parsing(
            url,
            source_url=url,
            depth=depth,
            allow_reparse=bool(existing_row and existing_row["status"] == "parsed"),
            owner=owner,
            # число или функция: аренда по нынешним лимитам прокрутки (меняют на ходу, D-103)
            lease_seconds=lease_seconds() if callable(lease_seconds) else lease_seconds,
            run_id=run_id,
            exclusive=worker_mode,
            per_site=per_site if worker_mode else None,
            solo_since=solo_since,
        )
        if worker_mode and attempt == DOMAIN_FULL:
            # на домене уже столько страниц у соседей, сколько разрешено: ссылка ждёт в очереди
            attempted.discard(urls.page_url_key(url))
            return
        if worker_mode and attempt == 0:
            return  # страницу перехватил другой воркер

        def record_hrefs(raw_hrefs: Sequence[str]) -> None:
            followable = [
                u for u in resolve_hrefs(raw_hrefs, url) if is_followable(u) and not is_auth_page(u)
            ]
            if not followable:
                return
            for found in followable:
                known = links.get(found)
                if known is None:
                    continue
                known_row = _row_map(known)
                note_known(found, known_row)
                if known_row["status"] != "parsed":
                    continue
                if not decide_reparse(
                    found, known_row, is_start=False, from_url=url
                ):
                    continue
                print("[*] собираю повторно, те же фото не перезапишу")
                activity_log(
                    "reparse_yes", found, f"from={url}", level="ok"
                )
                links.reset_links(url=found)
            # F3: следующая страница той же ленты — не глубже (но не 0: глубина 0 — ссылки человека)
            pages = [u for u in followable if link_rules.is_pagination_link(u, url)] if same_depth_pages else []
            rest = [u for u in followable if u not in set(pages)] if pages else followable
            stored = 0
            for group, level in ((pages, max(depth, 1)), (rest, depth + 1)):
                if group:
                    stored += links.add_discovered(
                        group, source_url=url, depth=level, batch_id=batch_id,
                        block_reason=add_block_reason,
                    )
                    stats.links_blocked += links.last_blocked
                    for blocked_url, why in getattr(links, "last_blocked_urls", ()):
                        if block_policy is not None and why.startswith(POLICY_NOTE_PREFIX):
                            # в запрете владельца: как раньше при открытии — сообщение и учёт попытки
                            notify_blocked(blocked_url, block_policy.evaluate(blocked_url),
                                           attempts=blocked_attempts, run_id=run_id)
                            stats.blocked_skipped += 1
            stats.links_stored += stored

        failures_before = netguard.network_failures()
        try:
            raw_hrefs = visit(url, depth, is_first, record_hrefs=record_hrefs)
            if netguard.network_failures() > failures_before and netguard.enabled() \
                    and not netguard.guard().online([url], force=True):
                # связь пропала посреди страницы: собранное сохранено, но страница —
                # не «готово»: вернётся в очередь без попытки (обработчик CrawlInterrupted
                # ниже) и откроется заново
                raise NetworkDown("связь пропала во время разбора страницы")
            record_hrefs(raw_hrefs)
            final_url = getattr(raw_hrefs, "final_url", None)
            # parsed — только после полного успеха (фото + ссылки).
            links.mark_parsed(url, source_url=url, depth=depth, final_url=final_url)
            if final_url and urls.page_url_key(final_url) != urls.page_url_key(url):
                # редирект: конечный адрес — та же страница, второй раз не открываем
                links.mark_parsed(final_url, source_url=url, depth=depth)
            try:
                links.note_page_done(url)  # F2: «выход» фото по шаблонам адресов домена
            except (sqlite3.OperationalError, DatabaseError) as exc:
                report("url_patterns", url, f"{type(exc).__name__}: {exc}")
        except PageOutcome as outcome:
            handle_outcome(url, outcome, attempt)
            return
        except DomainPaused as paused:
            # сосед поймал 429/капчу, пока мы ждали очереди к домену: страницу не открывали
            links.release(url, keep_attempt=False, forget_run=True)
            attempted.discard(urls.page_url_key(url))
            print(f"[*] {url}: {paused} — вернул в очередь, не открывая")
            return
        except CrawlInterrupted as exc:
            links.release(url, keep_attempt=exc.keep_attempt)
            raise
        except KeyboardInterrupt:
            links.release(url, keep_attempt=False)
            raise
        except Exception as exc:
            if netguard.guard().offline_now(exc, [url]):
                # не страница сломалась — пропал интернет: без попытки, ждём связь
                links.release(url, keep_attempt=False)
                raise NetworkDown(f"{type(exc).__name__}: {exc}"[:300]) from exc
            error = f"{type(exc).__name__}: {exc}"[:500]
            key = urls.page_url_key(url)
            if link_rules.is_timeout(error) and is_congested() and key not in _CONGESTION_FORGIVEN:
                # не дождались загрузки, потому что перегружены мы сами (много вкладок): не вина
                # сайта — в очередь без попытки, без серии ошибок домена; короткая передышка
                # без попытки — один раз за жизнь вкладки (D-126): иначе медленный сайт брался снова и снова,
                # давал новые тайм-ауты и держал подбор в «перегрузке»; второй раз — обычная временная ошибка
                _CONGESTION_FORGIVEN.add(key)
                links.release(url, keep_attempt=False, forget_run=True)
                attempted.discard(key)
                stats.congestion_released += 1
                print(f"[*] {url}: не загрузилась при перегрузке сети — вернул в очередь без попытки")
                time.sleep(CONGESTION_PAUSE_SECONDS)
                return
            kind = link_rules.error_kind(error)
            if kind == link_rules.NOT_PAGE:
                # вместо страницы — скачивание файла: не страница, повторять незачем (обратимо)
                links.mark_not_page(url, "скачивание файла")
                stats.outcomes["blocked"] += 1
                print(f"[*] {url}: не страница (скачивание файла) — убрал из очереди")
                return
            stats.visit_errors += 1
            # временная ошибка (сеть, тайм-аут, падение браузера) — растущая пауза, никогда не dead
            links.mark_failed(url, error=error, max_attempts=max_attempts,
                              transient=kind == link_rules.TRANSIENT)
            if link_rules.is_network_error(error):
                note_network_error(url, error)
            raise
        stats.pages += 1
        stats.visited.append(url)

    def handle_outcome(url: str, outcome: PageOutcome, attempt: int) -> None:
        """404 → gone; 429/503/5xx → failed с повтором; капча → пауза; robots; переход на запрещённое."""
        if isinstance(outcome, HttpErrorPage) and outcome.http_status == 403:
            try:
                never = not links.domain_ever_parsed(page_domain(url))
            except (sqlite3.OperationalError, DatabaseError):
                never = False
            if never:
                # D-131: сайт ни разу не открылся и отвечает 403 — не пускает адрес сервера: ссылки ждут в базе
                # (список «Управление → Карантин», «Попробовать снова»), вкладки не тратятся на повторы
                outcome = AccessRestricted(FORBIDDEN_403_NOTE, http_status=403, final_url=outcome.final_url)
        status = outcome.link_status
        if isinstance(outcome, BlockedRedirect):
            links.mark_redirect_blocked(url, outcome.detail)
            stats.outcomes["blocked"] += 1
            stats.blocked_skipped += 1
            print(f"[!] {url}: {outcome.detail} — не собираю")
            activity_log("page_blocked_redirect", url, outcome.detail, level="warn")
            return
        if isinstance(outcome, AccessRestricted):
            # сайт не пускает с IP сервера: ссылка ждёт, попытка не засчитана; метку и паузу домену ставит on_outcome
            links.mark_access_restricted(url, outcome.detail, retry_in=ACCESS_RETRY_SECONDS,
                                         http_status=outcome.http_status)
            stats.outcomes["ip_blocked"] += 1
            print(f"[!] {url}: {outcome.detail} — сайт откладываю, ссылки сохранены")
            activity_log("page_ip_blocked", url, outcome.detail, level="warn")
            if on_outcome is not None:
                try:
                    on_outcome(url, outcome)
                except Exception as exc:  # noqa: BLE001
                    report("site_backoff", url, f"{type(exc).__name__}: {exc}")
            return
        if status == "failed":
            retry_in = outcome.retry_after
            if retry_in is None and isinstance(outcome, HttpErrorPage):
                retry_in = backoff_delay(max(1, attempt), RETRY_BASE_SECONDS)
            final = links.mark_failed(
                url, error=outcome.detail, http_status=outcome.http_status,
                retry_in=retry_in, max_attempts=max_attempts,
            )
        else:
            final = links.mark_outcome(
                url, status, error=outcome.detail, http_status=outcome.http_status,
                retry_in=outcome.retry_after, max_attempts=max_attempts,
            )
        stats.outcomes[final] += 1
        print(f"[!] {url}: {outcome.detail} → {final}")
        activity_log(f"page_{final}", url, outcome.detail, level="warn")
        if on_outcome is not None:
            try:
                on_outcome(url, outcome)
            except Exception as exc:  # noqa: BLE001 — пауза домена не должна ронять обход
                report("site_backoff", url, f"{type(exc).__name__}: {exc}")

    def _demoted(url: str) -> bool:
        from .db.repository import SiteRepository

        try:
            return SiteRepository(links.db).is_demoted(page_domain(url))
        except Exception:  # noqa: BLE001 — проверка не роняет обход
            return False

    def process_with_restarts(url: str, depth: int, is_first: bool) -> None:
        """Падение браузера на странице: перезапуск и повтор (не больше N раз подряд)."""
        crashes = 0
        while True:
            try:
                process(url, depth, is_first)
                return
            except NetworkDown as down:
                print(f"[!] {url}: {down}")
                if netguard.guard().wait_until_online([url], should_stop=stop) is None:
                    raise  # остановили во время ожидания: страница уже в очереди
                continue  # та же страница, попытка не засчитана
            except BrowserCrashed as exc:
                crashes += 1
                if on_browser_crash is None or crashes > MAX_CRASH_RETRIES_PER_PAGE:
                    raise
                if not on_browser_crash(exc):
                    raise
                stats.browser_restarts += 1
                manual = getattr(getattr(on_browser_crash, "__self__", None), "last_manual", None)
                if manual:
                    crashes -= 1  # закрыли руками — не сбой страницы: ни попытки, ни счёта падений
                if not (same_domain_only and not resume) and _demoted(url):
                    # D-121: вкладку/браузер закрывали вручную — домен в конце очереди, и эта страница тоже
                    links.forgive_attempt(url, forget_run=True, keep_attempt=not manual)
                    attempted.discard(urls.page_url_key(url))
                    print(f"[*] {url}: сайт ушёл в конец очереди — страница подождёт, беру другой сайт")
                    return
                if manual:
                    links.forgive_attempt(url)
                row = links.get(url)
                if row is not None and row["status"] not in (None, "parsing"):
                    return  # страница уже получила вердикт (например, dead)
                if row is not None and int(row["attempts"] or 0) >= max_attempts:
                    links.mark_failed(url, error=f"browser crashed: {exc}", max_attempts=max_attempts)
                    return

    first_in_run = True
    if not queue_only and not resume:
        process_with_restarts(start_url, 0, True)
        first_in_run = False
        if maybe_abort_after_page():
            return stats

    domains_at = time.monotonic()

    def refresh_domains(force: bool = False) -> bool:
        """«Весь сайт» при возобновлении: стартовые ссылки, добавленные во время сбора, — тоже свои
        сайты. True — список изменился."""
        nonlocal resume_domains, domains_at
        if resume_domains is None:
            return False
        if not force and time.monotonic() - domains_at < domains_refresh_seconds:
            return False
        domains_at = time.monotonic()
        try:
            fresh = links.seed_domains(batch_id)
        except (sqlite3.OperationalError, DatabaseError) as exc:
            report("seed_domains", current_domain, f"{type(exc).__name__}: {exc}")
            return False
        if set(fresh) == set(resume_domains):
            return False
        added = len(set(fresh) - set(resume_domains))
        resume_domains = fresh
        if added:
            print(f"[*] Новых сайтов в очереди: {added} — тоже обхожу целиком")
        return True

    def follow_new(force: bool = False) -> bool:
        """Новые ссылки во время сбора: queue.txt и новые сайты. True — что-то добавилось."""
        found = False
        if follow_queue is not None:
            try:
                found = bool(follow_queue(force))
            except Exception as exc:  # noqa: BLE001 — подхват файла не роняет сбор
                report("queue_follow", current_domain, f"{type(exc).__name__}: {exc}")
        return refresh_domains(force=force or found) or found

    def pick_next() -> Optional[Mapping[str, Any]]:
        if queue_only:
            return links.next_queued(current_domain, planned or (), attempted)
        return links.next_unparsed(
            current_domain,
            max_depth=crawl_depth,
            # с run_id «уже пробовали» отсекает колонка last_run_id в SQL
            exclude_keys=() if run_id is not None else attempted,
            same_domain_only=same_domain_only and not resume,
            start_domain=start_domain,
            run_id=run_id,
            min_depth=0 if resume else 1,
            allowed_domains=resume_domains,
            busy_owner=owner if worker_mode else None,
            per_site=per_site,
            solo_since=solo_since,
            batch_id=batch_id,
        )

    paused_said = False

    def apply_tune() -> bool:
        """Параметры на ходу; пауза — ждать здесь. True — обход заканчивается (стоп, уступка вкладки)."""
        nonlocal per_site, max_pages, crawl_depth, deadline, paused_said
        while True:
            try:
                values = tune() or {}
            except Exception as exc:  # noqa: BLE001 — файл на ходу не роняет обход
                report("live_tune", current_domain, f"{type(exc).__name__}: {exc}")
                return False
            if values.get("per_site") is not None:
                per_site = max(1, int(values["per_site"]))
            if values.get("max_pages") is not None:
                max_pages = max(1, int(values["max_pages"]))
            if values.get("crawl_depth") is not None:
                crawl_depth = max(0, int(values["crawl_depth"]))
            if "time_left" in values:
                left = values["time_left"]
                deadline = None if left is None else time.monotonic() + float(left)
            if not values.get("paused"):
                if paused_said:
                    print("[*] Пауза снята — продолжаю сбор")
                    activity_log("crawl_resume", current_domain, "пауза снята")
                    paused_said = False
                return False
            if not paused_said:
                print("[*] Сбор на паузе (параметры на ходу): новые ссылки не беру, вкладка ждёт; "
                      "продолжить — python -m scraper tune paused=off")
                activity_log("crawl_pause", current_domain, "пауза на ходу", level="warn")
                paused_said = True
            if timed_out():
                return False  # лимит времени идёт и в паузе: обход закончится ниже
            if stop and stop():
                return False
            if yield_turn is not None and yield_turn():
                stats.yielded = True
                return True
            time.sleep(pause_step_seconds)

    while True:
        if tune is not None and apply_tune():
            break
        if not (stats.pages < max_pages and (crawl_depth >= 1 or queue_only or resume)):
            stats.limit_reached = stats.pages >= max_pages
            break
        if timed_out():
            print("[*] Лимит времени прогона исчерпан")
            activity_log(
                "crawl_time_limit", current_domain, "лимит времени прогона", level="warn"
            )
            break
        if stop and stop():
            activity_log("crawl_stop", current_domain, "остановлено")
            break
        if yield_turn is not None and yield_turn():
            stats.yielded = True  # подбор числа вкладок: лишняя сейчас вкладка уступает (D-101)
            break
        if resume:
            follow_new()
        try:
            nxt = pick_next()
        except (sqlite3.OperationalError, DatabaseError) as exc:
            if not is_transient_db_error(exc):
                raise
            # база занята соседями дольше busy_timeout: подождать, а не ронять вкладку
            report("queue_busy", current_domain, f"{type(exc).__name__}: {exc}")
            time.sleep(idle_wait_seconds)
            continue
        if nxt is None and worker_mode:
            if links.others_busy(owner, batch_id):
                # соседи ещё разбирают страницы и могут добавить ссылки — подождём
                time.sleep(idle_wait_seconds)
                continue
            # сосед мог дописать ссылки и закончить между двумя запросами — взглянуть ещё раз
            nxt = pick_next()
        if nxt is None and resume and follow_new(force=True):
            nxt = pick_next()  # очередь кончилась, но в queue.txt / в базе появились новые сайты
        if nxt is None:
            break
        url = nxt["url"]
        depth = int(nxt["depth"])
        nxt_domain = nxt["domain"] or page_domain(url)
        if nxt_domain and nxt_domain != current_domain:
            if same_domain_only and not queue_only and not resume:
                break
            # домены идут по очереди (D-101): смена домена — обычный шаг, не «домен исчерпан»
            print(f"[*] Следующий сайт: {nxt_domain}")
            current_domain = nxt_domain
        if links.is_parsed(url):
            stats.skipped_parsed += 1
            continue
        before = stats.pages
        try:
            process_with_restarts(url, depth, first_in_run)
        except CrawlInterrupted:
            raise
        except Exception as e:  # noqa: BLE001 — страница сломалась, идём дальше
            report(
                "page_parse",
                url,
                f"{type(e).__name__}: {e}; status=failed",
            )
        else:
            if stats.pages > before:
                first_in_run = False
        if maybe_abort_after_page():
            break

    return stats
