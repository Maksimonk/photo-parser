"""Сохраняемые настройки прогона. None = не задано.

Файл: ``<data>/database/settings.json``. Меню «6» правит ключи вида ``max_pages=2``.
Списки запрещённых доменов/ссылок/шаблонов — отдельно в ``<data>/database/block/``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, fields
from typing import Any, Optional

from . import config
from .block import Blocklist, apply_blocklist_assignment, format_blocklist_lines

_GREEN = "\033[32m"
_RED = "\033[31m"
_RESET = "\033[0m"

UNLIMITED_DEPTH = 1_000_000
UNLIMITED_PAGES = 1_000_000
# фото меньше 300 × 300 px не собираются и не хранятся (владелец, 2026-11-19): ширина и высота —
# отдельные настройки (min_image_width / min_image_height), 0 — не проверять. Тесты и их подпроцессы
# выключают правило переменной PHOTO_PARSER_MIN_IMAGE_SIZE=0x0 (conftest): тестовые картинки мелкие
MIN_IMAGE_WIDTH = 300
MIN_IMAGE_HEIGHT = 300


def default_min_image_size() -> tuple[int, int]:
    """(ширина, высота) по умолчанию: ``PHOTO_PARSER_MIN_IMAGE_SIZE`` («300x300», «0x0») или 300 × 300."""
    raw = (os.environ.get("PHOTO_PARSER_MIN_IMAGE_SIZE") or "").lower().replace("×", "x").strip()
    if raw:
        try:
            w, _, h = raw.partition("x")
            return max(0, int(w)), max(0, int(h or w))
        except ValueError:
            pass
    return MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT

CHANNELS = ("chromium", "chrome", "chrome-beta", "msedge")

_ASSIGN = re.compile(r"^([a-z][a-z0-9_]*)\s*(\+=|-=|=)\s*(.*)$", re.IGNORECASE)


def settings_path() -> str:
    return os.environ.get("PHOTO_PARSER_SETTINGS") or config.settings_file()


@dataclass(frozen=True)
class SettingSpec:
    key: str
    field: str
    kind: str  # bool, int, float, str, channel
    help: str
    minimum: Optional[float] = None
    group: str = ""
    # что берётся, если в settings.json None / ключ опущен
    default: str = "None"


SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        "crawl_whole_site", "crawl_whole_site", "bool",
        "Обходить все страницы текущего домена (без ухода на чужие сайты). "
        "true = весь сайт; None = нет. Если глубина/лимиты тоже None, "
        "по умолчанию crawl_depth=0 (только стартовый URL).",
        group="volume", default="false",
    ),
    SettingSpec(
        "crawl_depth", "crawl_depth", "int",
        "Сколько уровней ссылок открывать: 0 = только стартовая страница, "
        "1 = ссылки с неё, 2 = ещё уровень, и т.д. None = 0.",
        minimum=0, group="volume", default="0",
    ),
    SettingSpec(
        "max_pages", "max_pages", "int",
        "Максимум страниц за прогон. None = без лимита (пока не сработают "
        "другие ограничения).",
        minimum=1, group="volume", default="∞",
    ),
    SettingSpec(
        "max_images", "max_images", "int",
        "Максимум сохранённых медиа за прогон. None = без лимита. "
        "На ленте при лимите показываем заход и спрашиваем "
        "«спарсить ещё N картинок? y/n» (можно вписать своё число).",
        minimum=1, group="volume", default="∞",
    ),
    SettingSpec(
        "time_limit_seconds", "time_limit_seconds", "int",
        "Лимит секунд на весь прогон. None = без лимита (бесконечно).",
        minimum=0, group="time", default="∞",
    ),
    SettingSpec(
        "blocked_domains", "", "domain_list",
        "Домены, которые никогда не парсить (включая поддомены: "
        "youtube.com → music.youtube.com). Файл data/database/block/domains.txt. "
        "Добавить: blocked_domains+=example.com  "
        "Убрать: blocked_domains-=example.com  "
        "Через запятую (=) заменяет список целиком, none — очистить. "
        "Сайт может быть сразу в нескольких списках — это нормально.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "blocked_urls", "", "url_list",
        "Ссылки (сайты), которые никогда не парсить. Файл data/database/block/urls.txt. "
        "Добавить: blocked_urls+=https://example.com/login  "
        "Убрать: blocked_urls-=https://example.com/login  "
        "none — очистить. Совпадение по нормализованному URL страницы.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "blocked_patterns", "", "pattern_list",
        "Регулярные выражения (Python), которые никогда не парсить. "
        "Файл data/database/block/patterns.txt, один шаблон на строку. "
        "Ищутся в URL, ключе страницы и домене; регистр не важен. "
        "Добавить: blocked_patterns+=/(login|cart)(/|$)  "
        "Запятая — часть шаблона, не разделитель. none — очистить.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "allow_blocked_domains", "allow_blocked_domains", "bool",
        "Разрешить парсить запрещённые домены. "
        "None и false — не парсить. true — парсить несмотря на список.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "allow_blocked_urls", "allow_blocked_urls", "bool",
        "Разрешить парсить запрещённые ссылки/сайты. "
        "None и false — не парсить. true — парсить несмотря на список.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "allow_blocked_patterns", "allow_blocked_patterns", "bool",
        "Разрешить парсить URL, попавшие под запрещённый шаблон. "
        "None и false — не парсить. true — парсить несмотря на список.",
        group="blocklist", default="None",
    ),
    SettingSpec(
        "headed", "headed", "bool",
        "Показать окно браузера. false = headless. None = как в CLI (окно).",
        group="browser", default="true",
    ),
    SettingSpec(
        "channel", "channel", "channel",
        "Браузер Playwright: chromium, chrome, chrome-beta, msedge. "
        "None = chromium; при профиле парсера (по умолчанию) код сам "
        "переключит на chrome, чтобы работали сохранённые пароли Google Chrome.",
        group="browser", default="chromium",
    ),
    SettingSpec(
        "user_data_dir", "user_data_dir", "str",
        "Каталог профиля браузера. AUTO и пустая строка = "
        "~/.photo-parser/chrome-profile (логины и пароли сохраняются, "
        "обычный Chrome можно не закрывать). off = одноразовое окно. "
        "None = как в CLI (тоже профиль парсера).",
        group="browser", default="AUTO",
    ),
    SettingSpec(
        "system_profile", "system_profile", "bool",
        "Взять профиль вашего Google Chrome (браузер должен быть закрыт).",
        group="browser", default="false",
    ),
    SettingSpec(
        "profile_directory", "profile_directory", "str",
        "Имя профиля внутри user_data_dir: Default, Profile 1, …",
        group="browser", default="Default",
    ),
    SettingSpec(
        "cdp", "cdp", "str",
        "Подключиться к уже запущенному Chrome, например http://127.0.0.1:9222.",
        group="browser", default='""',
    ),
    SettingSpec(
        "pause_after_load", "pause_after_load", "bool",
        "После загрузки первой страницы ждать Enter (логин, cookies, капча).",
        group="browser", default="false",
    ),
    SettingSpec(
        "video_mode", "video_mode", "str",
        "Видео: ignore — пропускать (по умолчанию); frames — качать прямые файлы "
        "(mp4/webm), анализ вынет кадры с лицами и дальше обработает их как фото, "
        "дубли кадров соберутся в группы. Потоковое видео (YouTube, HLS) не качается.",
        group="browser", default="ignore",
    ),
    SettingSpec(
        "parallel_mode", "parallel_mode", "str",
        "Несколько страниц параллельно (--workers N): tabs — один браузер, у каждой страницы своя "
        "вкладка (общие cookies и вход на сайты, меньше памяти; по умолчанию); windows — у каждой "
        "свой браузер в своём окне. Очередь, «одну ссылку двое не откроют» и вежливость к сайту — "
        "одинаковые.",
        group="browser", default="tabs",
    ),
    SettingSpec(
        "auto_tabs", "auto_tabs", "bool",
        "Подбор числа вкладок (--workers / --tabs N до 100 — это максимум): сбор начинает с 2 и добавляет "
        "(сначала ×1.25, после первого сбавления по одной), пока страницы грузятся полностью и не медленнее "
        "обычного, растёт число страниц в минуту и хватает процессора и памяти; при замедлении, тайм-аутах, "
        "нехватке ресурсов сбавляет, а страницы ждут дольше. false — сразу все N (флаг --fixed-tabs).",
        group="browser", default="true",
    ),
    SettingSpec(
        "analysis_mode", "analysis_mode", "str",
        "Анализ лиц: background — отдельным фоновым процессом параллельно со сбором (по "
        "умолчанию): сам досчитывает новые фото, сбор не ждёт, журнал — "
        "database/analysis.log; manual — только командой analyze / пунктом меню; idle — когда "
        "сбор не идёт (сбор запускает анализ, а тот ждёт конца сбора).",
        group="browser", default="background",
    ),
    SettingSpec(
        "captcha_assist", "captcha_assist", "bool",
        "Если страница похожа на капчу: в headed — пауза в том же окне, "
        "пока капча не исчезнет или не нажмёте Enter; в headless — отдельное "
        "окно Chrome с теми же cookies. false — не вмешиваться. "
        "None = включено.",
        group="captcha", default="true",
    ),
    SettingSpec(
        "captcha_timeout", "captcha_timeout", "int",
        "Сколько секунд ждать ручного прохождения капчи. "
        "None = 300. 0 = ждать, пока капча не пропадёт или Enter (без потолка).",
        minimum=0, group="captcha", default="300",
    ),
    SettingSpec(
        "prevent_sleep", "prevent_sleep", "bool",
        "Пока идёт сбор, компьютер не засыпает (macOS — caffeinate, Ubuntu — systemd-inhibit, Windows — "
        "SetThreadExecutionState). Системные настройки не меняются: сбор кончился или процесс убит — запрет "
        "снимается сам, дальше — как было. None = включено.",
        group="robust", default="true",
    ),
    SettingSpec(
        "prevent_lock", "prevent_lock", "bool",
        "Пока идёт сбор, экран не гаснет и не блокируется сам по бездействию: при заблокированном экране "
        "браузер перестаёт отрисовывать страницы, и прокрутка ленты идёт вхолостую. Ручная блокировка — "
        "по-прежнему ваша. Системные настройки не меняются: после сбора — как было. None = включено.",
        group="robust", default="true",
    ),
    SettingSpec(
        "captcha_bring_to_front", "captcha_bring_to_front", "bool",
        "Выводить окно браузера поверх других программ при капче (и открывать отдельное окно для капчи "
        "в режиме без окна). По умолчанию нет: окна сбора не всплывают никогда — капча ждёт вас в окне "
        "браузера, где оно есть; без окна — домен уходит в карантин. None = нет.",
        group="captcha", default="false",
    ),
    SettingSpec(
        "captcha_quarantine_minutes", "captcha_quarantine_minutes", "int",
        "Карантин домена после капчи, мин: столько программа не открывает его страницы (капчу не "
        "проходит сама — только вы в окне браузера). Капча снова подряд — вдвое дольше, до суток. "
        "Карантин и кнопка «Продолжить сейчас» — «Управление → Карантин». None = 60.",
        minimum=1, group="captcha", default="60",
    ),
    SettingSpec(
        "captcha_auto_resume", "captcha_auto_resume", "bool",
        "Карантин истёк — дашборд сам продолжает сбор домена с места остановки (в новом браузере, "
        "параллельно с другими сборами). false — только кнопкой. None = включено.",
        group="captcha", default="true",
    ),
    SettingSpec(
        "consent_llm", "consent_llm", "bool",
        "Окна согласия (cookie, «сайт запрашивает согласие на использование ваших данных»): "
        "кнопку «Принять»/«Соглашаюсь» жмут правила (известные CMP, надписи на 20+ языках). "
        "Если правила кнопку не узнали, а окно перекрывает страницу, маленькая локальная модель "
        "Qwen3-0.6B выбирает кнопку согласия (один раз на окно сайта; профили balanced/max, "
        "веса — models download). Возрастной барьер, вход, подписку, оплату и формы с "
        "паролем/e-mail/телефоном не трогает никогда. false — только правила. None = включено "
        "(если модель скачана).",
        group="page", default="true",
    ),
    SettingSpec(
        "humanize", "humanize", "bool",
        "Человекоподобные скролл и мышь: случайные паузы между мини-шагами колеса, "
        "иногда чуть прокрутить назад, курсор к стрелке карусели по кривой. "
        "false — ровный scrollBy и мгновенный click. None = включено.",
        group="page", default="true",
    ),
    SettingSpec(
        "scroll", "scroll", "bool",
        "Скроллить страницу, чтобы подгрузить lazy-image. false = не скроллить.",
        group="page", default="true",
    ),
    SettingSpec(
        "reveal_tabs", "reveal_tabs", "bool",
        "Кликать вкладки и стрелки слайдеров, чтобы открыть скрытые картинки. "
        "Кнопки «Показать ещё» жмутся отдельно, этот флаг их не выключает.",
        group="page", default="true",
    ),
    SettingSpec(
        "settle_ms", "settle_ms", "int",
        "После загрузки страницы ждать, пока сеть затихнет, но не дольше стольких мс.",
        minimum=0, group="page", default="5000",
    ),
    SettingSpec(
        "scroll_passes", "scroll_passes", "int",
        "Сколько раз повторить полный цикл прокрутки страницы.",
        minimum=0, group="page", default="2",
    ),
    SettingSpec(
        "idle_rounds", "idle_rounds", "int",
        "Стоп скролла после стольких проверок у низа без новых картинок.",
        minimum=0, group="page", default="3",
    ),
    SettingSpec(
        "max_scrolls", "max_scrolls", "int",
        "Максимум прокруток за один проход (защита от бесконечной ленты). "
        "При лимите показываем заход и спрашиваем "
        "«спарсить ещё N прокруток? y/n» (можно вписать своё число).",
        minimum=0, group="page", default="300",
    ),
    SettingSpec(
        "max_scroll_seconds", "max_scroll_seconds", "int",
        "Лимит секунд на скролл одной страницы (не таймер всего прогона). "
        "0 = без лимита. При лимите не продлеваем секунды: пишем заход "
        "(прокрутки, фото, время) и спрашиваем y/n про ещё столько же "
        "прокруток (можно вписать своё число).",
        minimum=0, group="page", default="600",
    ),
    SettingSpec(
        "quiet_ms", "quiet_ms", "int",
        "Считать загрузку законченной, если столько мс нет новых картинок.",
        minimum=0, group="page", default="2500",
    ),
    SettingSpec(
        "wait_ms", "wait_ms", "int",
        "Наименьшее ожидание после прокрутки страницы, мс (0 — без постоянной паузы: ждём только "
        "тишины сети; дальше — пока сеть не затихнет).",
        minimum=0, group="page", default="0",
    ),
    SettingSpec(
        "in_page_budget_s", "in_page_budget_s", "int",
        "Сколько секунд на страницу браузер сам докачивает крупные версии фото из DOM; "
        "остальное сразу уходит фоновому загрузчику (с адресом страницы и cookies сайта). "
        "0 = без лимита.",
        minimum=0, group="page", default="30",
    ),
    SettingSpec(
        "slow_mo", "slow_mo", "int",
        "Замедление действий Playwright, мс (удобно смотреть в headed).",
        minimum=0, group="page", default="0",
    ),
    SettingSpec(
        "device_scale_factor", "device_scale_factor", "float",
        "DPR браузера (2 или 3 — чаще качает 2x из srcset). Обычно с headless.",
        minimum=0.5, group="page", default="2.0",
    ),
    SettingSpec(
        "db_batch_size", "db_batch_size", "int",
        "Сколько строк копить перед записью в SQLite. 1 = сразу (обрыв не теряет фото).",
        minimum=1, group="page", default="1",
    ),
    SettingSpec(
        "unattended", "unattended", "bool",
        "Автономный режим: ни одного вопроса в терминале (y/n, Enter), капча не "
        "ждёт человека, а откладывается с паузой домена. Для ночных прогонов.",
        group="robust", default="false",
    ),
    SettingSpec(
        "max_attempts", "max_attempts", "int",
        "Сколько раз подряд страница может упасть, прежде чем получит статус dead "
        "(вернуть в очередь: python -m scraper retry-failed).",
        minimum=1, group="robust", default="3",
    ),
    SettingSpec(
        "min_image_side", "min_image_side", "int",
        "Минимальная сторона картинки, px. Меньше — иконка/спрайт, не сохраняем.",
        minimum=1, group="robust", default="32",
    ),
    SettingSpec(
        "min_image_width", "min_image_width", "int",
        "Минимальная ширина фото, px. Уже — не собираем и не храним (ни файла, ни строки в базе). "
        "0 — не проверять.",
        minimum=0, group="robust", default="300",
    ),
    SettingSpec(
        "min_image_height", "min_image_height", "int",
        "Минимальная высота фото, px. Ниже — не собираем и не храним (ни файла, ни строки в базе). "
        "0 — не проверять.",
        minimum=0, group="robust", default="300",
    ),
    SettingSpec(
        "max_image_mb", "max_image_mb", "int",
        "Максимальный размер одной картинки, МБ. Больше — строка skipped (too_large).",
        minimum=1, group="robust", default="50",
    ),
    SettingSpec(
        "min_free_disk_mb", "min_free_disk_mb", "int",
        "Если свободного места меньше, прогон мягко останавливается (0 — не проверять).",
        minimum=0, group="robust", default="500",
    ),
    SettingSpec(
        "page_deadline_seconds", "page_deadline_seconds", "int",
        "Сторож страницы: дольше — браузер перезапускается, страница повторяется. "
        "None = с запасом над лимитами скролла.",
        minimum=30, group="robust", default="auto",
    ),
    SettingSpec(
        "respect_robots", "respect_robots", "bool",
        "Учитывать robots.txt: найденные обходом ссылки под запретом получают статус "
        "robots, Crawl-delay задаёт паузу домена. URL, заданный явно в --url / run URL, "
        "открывается всегда (с предупреждением). None = true.",
        group="robust", default="true",
    ),
    SettingSpec(
        "min_domain_delay", "min_domain_delay", "float",
        "Минимум секунд между запросами к одному домену (дальше темп подстраивается сам: "
        "AIMD по 429/503/капче).",
        minimum=0.0, group="robust", default="1.0",
    ),
    SettingSpec(
        "auto_env_sync", "auto_env_sync", "bool",
        "Окружение догоняет код само (D-077): при запуске и раз в 30 мин быстрая сверка (без сети) "
        "библиотек профиля, Chromium и весов моделей с тем, что нужно текущему коду; отстало (после "
        "git pull) — докачка в фоне, работа не ждёт. Дашборд и служба на новый код перезапускаются "
        "сами, когда сбор и анализ не идут. false — только вручную: python main.py --upgrade. "
        "None = включено.",
        group="robust", default="true",
    ),
    SettingSpec(
        "upgrade_pauses_work", "upgrade_pauses_work", "bool",
        "Обновление (пункт 12 меню, python main.py --upgrade, ./setup.sh) само мягко останавливает сбор, "
        "автосбор, бесконечный парсинг, анализ лиц и задачи дашборда (сбор дособирает начатые страницы, анализ "
        "сохраняет сделанное), а после обновления запускает их снова. false — как раньше: обновление "
        "отказывается, пока что-то идёт. None = включено.",
        group="robust", default="true",
    ),
    SettingSpec(
        "log_known_links", "log_known_links", "bool",
        "Писать в терминал «ссылка уже в базе» на каждую известную ссылку. "
        "None и false — молчать (по умолчанию: таких сообщений слишком много). "
        "true — снова печатать.",
        group="page", default="false",
    ),
    SettingSpec(
        "pagination_same_depth", "pagination_same_depth", "bool",
        "Страницы 2, 3, … одной ленты (?page=2, /page/3/, ?PAGEN_1=4) — на той же глубине, что и "
        "первая: архив ленты обходится целиком при любой глубине. None и true — включено; "
        "false — каждая следующая страница ленты на шаг глубже, как обычная ссылка.",
        group="volume", default="true",
    ),
)

SPECS_BY_KEY = {spec.key: spec for spec in SETTING_SPECS}
LIST_KINDS = frozenset({"domain_list", "url_list", "pattern_list"})

# как показывать spec.kind в таблице настроек
KIND_LABELS = {
    "bool": "boolean",
    "int": "integer",
    "float": "float",
    "str": "string",
    "channel": "string",
    "domain_list": "list",
    "url_list": "list",
    "pattern_list": "regexp",
}


@dataclass
class RunSettings:
    """Все поля Optional: None значит «не выбрано»."""

    crawl_whole_site: Optional[bool] = None
    crawl_depth: Optional[int] = None
    max_pages: Optional[int] = None
    max_images: Optional[int] = None
    time_limit_seconds: Optional[int] = None
    allow_blocked_domains: Optional[bool] = None
    allow_blocked_urls: Optional[bool] = None
    allow_blocked_patterns: Optional[bool] = None
    headed: Optional[bool] = None
    channel: Optional[str] = None
    user_data_dir: Optional[str] = None
    system_profile: Optional[bool] = None
    profile_directory: Optional[str] = None
    cdp: Optional[str] = None
    pause_after_load: Optional[bool] = None
    captcha_assist: Optional[bool] = None
    captcha_timeout: Optional[int] = None
    captcha_quarantine_minutes: Optional[int] = None
    captcha_bring_to_front: Optional[bool] = None
    prevent_sleep: Optional[bool] = None
    prevent_lock: Optional[bool] = None
    captcha_auto_resume: Optional[bool] = None
    video_mode: Optional[str] = None
    parallel_mode: Optional[str] = None
    auto_tabs: Optional[bool] = None
    analysis_mode: Optional[str] = None
    humanize: Optional[bool] = None
    consent_llm: Optional[bool] = None
    scroll: Optional[bool] = None
    reveal_tabs: Optional[bool] = None
    settle_ms: Optional[int] = None
    scroll_passes: Optional[int] = None
    idle_rounds: Optional[int] = None
    max_scrolls: Optional[int] = None
    max_scroll_seconds: Optional[int] = None
    quiet_ms: Optional[int] = None
    wait_ms: Optional[int] = None
    in_page_budget_s: Optional[int] = None
    slow_mo: Optional[int] = None
    device_scale_factor: Optional[float] = None
    db_batch_size: Optional[int] = None
    log_known_links: Optional[bool] = None
    upgrade_pauses_work: Optional[bool] = None
    pagination_same_depth: Optional[bool] = None
    unattended: Optional[bool] = None
    max_attempts: Optional[int] = None
    min_image_side: Optional[int] = None
    min_image_width: Optional[int] = None
    min_image_height: Optional[int] = None
    max_image_mb: Optional[int] = None
    min_free_disk_mb: Optional[int] = None
    page_deadline_seconds: Optional[int] = None
    respect_robots: Optional[bool] = None
    min_domain_delay: Optional[float] = None
    auto_env_sync: Optional[bool] = None

    def resolve_crawl(self) -> dict[str, Any]:
        """Конкретные лимиты для crawl.

        Если volume-ключи все None — crawl_depth=0: только стартовый URL.
        """
        whole = self.crawl_whole_site is True
        if self.crawl_depth is not None:
            depth = max(0, self.crawl_depth)
        elif whole or self.max_pages is not None or self.max_images is not None:
            depth = UNLIMITED_DEPTH
        else:
            depth = 0
        if whole and depth == 0:
            # «весь сайт» с глубиной 0 — как флаг --whole-site: без предела глубины (решение владельца
            # 05.12; у владельца crawl_depth=0 рядом с галкой сводил обход сайта к стартовой странице)
            depth = UNLIMITED_DEPTH
        pages = self.max_pages if self.max_pages is not None else UNLIMITED_PAGES
        if whole:
            pages = UNLIMITED_PAGES  # «весь сайт» — все страницы: max_pages его не обрезает (D-081)
        images = self.max_images if self.max_images is not None else 0
        return {
            "crawl_depth": depth,
            "max_pages": max(1, pages),
            "max_images": max(0, images),
            "same_domain_only": whole,
            "time_limit_seconds": self.time_limit_seconds,
        }

    def apply_to_args(self, args: Any) -> Any:
        """Подставить не-None поля в argparse Namespace (меню / CLI)."""
        crawl = self.resolve_crawl()
        args.crawl_depth = crawl["crawl_depth"]
        args.max_pages = crawl["max_pages"]
        args.max_images = crawl["max_images"]
        args.same_domain_only = crawl["same_domain_only"]
        if crawl["same_domain_only"]:
            args.crawl_whole_site = True  # «весь сайт» из настроек — как галка в форме
        args.time_limit_seconds = crawl["time_limit_seconds"]

        if self.headed is not None:
            args.headed = self.headed
        if self.channel is not None:
            args.channel = self.channel
        if self.user_data_dir is not None:
            args.user_data_dir = self.user_data_dir
        if self.system_profile is not None:
            args.system_profile = self.system_profile
        if self.profile_directory is not None:
            args.profile_directory = self.profile_directory
        if self.cdp is not None:
            args.cdp = self.cdp
        if self.pause_after_load is not None:
            args.pause_after_load = self.pause_after_load
        if self.captcha_assist is not None:
            args.captcha_assist = self.captcha_assist
        if self.video_mode in ("ignore", "frames"):
            args.video_mode = self.video_mode
        if self.analysis_mode in ("background", "manual", "idle"):
            args.analysis_mode = self.analysis_mode
        if self.parallel_mode in ("tabs", "windows"):
            args.parallel_mode = self.parallel_mode
        if self.auto_tabs is not None:
            args.auto_tabs = self.auto_tabs
        if self.captcha_timeout is not None:
            args.captcha_timeout = self.captcha_timeout
        if self.humanize is not None:
            args.humanize = self.humanize
        if self.scroll is not None:
            args.no_scroll = not self.scroll
        if self.reveal_tabs is not None:
            args.no_reveal_tabs = not self.reveal_tabs
        if self.settle_ms is not None:
            args.settle_ms = self.settle_ms
        if self.scroll_passes is not None:
            args.scroll_passes = self.scroll_passes
        if self.idle_rounds is not None:
            args.idle_rounds = self.idle_rounds
        if self.max_scrolls is not None:
            args.max_scrolls = self.max_scrolls
        if self.max_scroll_seconds is not None:
            args.max_scroll_seconds = self.max_scroll_seconds
        if self.quiet_ms is not None:
            args.quiet_ms = self.quiet_ms
        if self.wait_ms is not None:
            args.wait_ms = self.wait_ms
        if self.in_page_budget_s is not None:
            args.in_page_budget_s = self.in_page_budget_s
        if self.slow_mo is not None:
            args.slow_mo = self.slow_mo
        if self.device_scale_factor is not None:
            args.device_scale_factor = self.device_scale_factor
        if self.db_batch_size is not None:
            args.db_batch_size = self.db_batch_size
        if self.log_known_links is not None:
            args.log_known_links = self.log_known_links
        for name in ("unattended", "max_attempts", "min_image_side", "min_image_width", "min_image_height",
                     "max_image_mb", "captcha_quarantine_minutes", "captcha_bring_to_front",
                     "min_free_disk_mb", "page_deadline_seconds", "respect_robots",
                     "min_domain_delay"):
            value = getattr(self, name)
            if value is not None:
                setattr(args, name, value)
        return args

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "RunSettings":
        allowed = {f.name for f in fields(cls)}
        mapped = {key: value for key, value in data.items() if key in allowed}
        return cls(**mapped)


def parse_setting_value(spec: SettingSpec, raw: str) -> Any:
    text = raw.strip()
    if text.lower() in ("none", "null", "-"):
        return None
    if spec.kind == "bool":
        low = text.lower()
        if low in ("y", "yes", "true", "1"):
            return True
        if low in ("n", "no", "false", "0"):
            return False
        raise ValueError(f"{spec.key}: true/false/none")
    if spec.kind == "int":
        try:
            value = int(text)
        except ValueError as e:
            raise ValueError(f"{spec.key}: целое число") from e
        if spec.minimum is not None and value < spec.minimum:
            raise ValueError(f"{spec.key}: минимум {int(spec.minimum)}")
        return value
    if spec.kind == "float":
        try:
            value = float(text.replace(",", "."))
        except ValueError as e:
            raise ValueError(f"{spec.key}: число") from e
        if spec.minimum is not None and value < spec.minimum:
            raise ValueError(f"{spec.key}: минимум {spec.minimum}")
        return value
    if spec.kind == "channel":
        if text not in CHANNELS:
            raise ValueError(f"{spec.key}: {', '.join(CHANNELS)}")
        return text
    if spec.field == "user_data_dir":
        if text.upper() == "AUTO":
            return ""
        if text.lower() in ("off", "ephemeral"):
            return "off"
        return text
    return text


def apply_assignment(
    settings: RunSettings,
    line: str,
    *,
    blocklist: Optional[Blocklist] = None,
) -> RunSettings:
    """Применить строку ``max_pages=2`` или ``blocked_domains+=example.com``."""
    match = _ASSIGN.match(line.strip())
    if not match:
        raise ValueError("формат: max_pages=2  (или help / reset / back)")
    key, op, raw = match.group(1).lower(), match.group(2), match.group(3)
    spec = SPECS_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"неизвестный ключ: {key}  (help — список)")
    if spec.kind in ("domain_list", "url_list", "pattern_list"):
        if blocklist is None:
            raise ValueError(f"{key}: список запретов недоступен")
        apply_blocklist_assignment(blocklist, spec.kind, op, raw)
        from .activity import log as activity_log

        activity_log("settings_change", key, f"{op}{raw}")
        return settings
    if op != "=":
        raise ValueError(f"{key}: используйте {key}=значение")
    setattr(settings, spec.field, parse_setting_value(spec, raw))
    from .activity import log as activity_log

    activity_log("settings_change", key, f"{op}{raw}")
    return settings


def format_value(value: Any) -> str:
    if value is None:
        return "None"
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


def settings_use_color() -> bool:
    if (os.environ.get("NO_COLOR") or "").strip():
        return False
    forced = (os.environ.get("FORCE_COLOR") or "").strip().lower()
    if forced in ("0", "false", "no", "off"):
        return False
    if forced:
        return True
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - len(text))


def _color_bool_token(text: str) -> str:
    if text == "true":
        return f"{_GREEN}{text}{_RESET}"
    if text == "false":
        return f"{_RED}{text}{_RESET}"
    return text


def _paint_cell(text: str, width: int, *, color: bool) -> str:
    padded = _pad(text, width)
    if not color:
        return padded
    painted = _color_bool_token(text)
    if painted == text:
        return padded
    return painted + " " * max(0, width - len(text))


def current_setting_lines(
    spec: SettingSpec,
    settings: RunSettings,
    blocklist: Optional[Blocklist] = None,
) -> list[str]:
    if spec.kind == "domain_list":
        return format_blocklist_lines(blocklist.domains if blocklist else [])
    if spec.kind == "url_list":
        return format_blocklist_lines(blocklist.urls if blocklist else [])
    if spec.kind == "pattern_list":
        return format_blocklist_lines(blocklist.patterns if blocklist else [])
    return [format_value(getattr(settings, spec.field))]


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, kind)


def format_assignment(
    spec: SettingSpec,
    settings: RunSettings,
    *,
    width: int = 28,
    value_width: int = 8,
    default_width: int = 8,
    type_width: int = 8,
    blocklist: Optional[Blocklist] = None,
    color: Optional[bool] = None,
) -> str:
    if color is None:
        color = settings_use_color()
    values = current_setting_lines(spec, settings, blocklist)
    first = (
        f"{spec.key.ljust(width)}  {_paint_cell(values[0], value_width, color=color)}  "
        f"{_paint_cell(spec.default, default_width, color=color)}  "
        f"{kind_label(spec.kind).ljust(type_width)}"
    )
    if len(values) == 1:
        return first
    extra = [
        f"{''.ljust(width)}  {_pad(line, value_width)}"
        for line in values[1:]
    ]
    return "\n".join([first, *extra])


def format_settings_table(
    settings: RunSettings,
    blocklist: Optional[Blocklist] = None,
    *,
    color: Optional[bool] = None,
) -> str:
    """Четыре колонки: ключ, текущее значение, default, тип.

    Списки запретов — по строке и по алфавиту. true зелёный, false красный.
    """
    if color is None:
        color = settings_use_color()
    key_width = max(len("key"), max(len(spec.key) for spec in SETTING_SPECS))
    rows = [
        (spec, current_setting_lines(spec, settings, blocklist)) for spec in SETTING_SPECS
    ]
    value_width = max(
        len("value"),
        max(len(line) for _, lines in rows for line in lines),
    )
    default_width = max(len("default"), max(len(spec.default) for spec in SETTING_SPECS))
    type_width = max(len("type"), max(len(kind_label(spec.kind)) for spec in SETTING_SPECS))
    lines: list[str] = [
        f"  {'key'.ljust(key_width)}  {'value'.ljust(value_width)}  "
        f"{'default'.ljust(default_width)}  {'type'.ljust(type_width)}"
    ]
    current_group = None
    for spec, values in rows:
        if spec.group != current_group:
            if current_group is not None:
                lines.append("")
            current_group = spec.group
            lines.append(f"  [{current_group}]")
        lines.append(
            f"  {spec.key.ljust(key_width)}  "
            f"{_paint_cell(values[0], value_width, color=color)}  "
            f"{_paint_cell(spec.default, default_width, color=color)}  "
            f"{kind_label(spec.kind).ljust(type_width)}"
        )
        for extra in values[1:]:
            lines.append(f"  {''.ljust(key_width)}  {_pad(extra, value_width)}")
    return "\n".join(lines)


def help_text(key: Optional[str] = None) -> str:
    """Описание всех ключей или одного."""
    if key:
        spec = SPECS_BY_KEY.get(key.lower())
        if spec is None:
            raise ValueError(f"неизвестный ключ: {key}")
        extra = ""
        if spec.kind == "channel":
            extra = f" Значения: {', '.join(CHANNELS)}."
        elif spec.kind == "bool":
            extra = " Значения: true, false, none."
        elif spec.kind in ("domain_list", "url_list", "pattern_list"):
            extra = " Операторы: = (заменить), += (добавить), -= (убрать), none (очистить)."
        return f"{spec.key}  ({spec.kind})\n  {spec.help}{extra}"
    lines = [
        "Ввод: max_pages=2    сброс: max_pages=none    справка: help  или  help max_pages",
        "true/false, число, строка. None = не задано.",
        "Списки запретов: data/database/block/{domains,urls,patterns}.txt",
        "  blocked_domains+=example.com   blocked_patterns+=/(login|cart)(/|$)",
        "",
    ]
    current_group = None
    for spec in SETTING_SPECS:
        if spec.group != current_group:
            current_group = spec.group
            lines.append(f"[{current_group}]")
        lines.append(f"  {spec.key}")
        lines.append(f"    {spec.help}")
    return "\n".join(lines)


_BROKEN_WARNED: set[str] = set()


def _read_json_dict(path: str) -> Optional[dict]:
    """Словарь из JSON-файла; пустой/битый/не словарь — ``None``."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _newest_backup(path: str) -> Optional[tuple[str, dict]]:
    """Последняя читаемая копия файла настроек (``<database>/settings_backups/<имя>-*``, пишет дашборд)."""
    folder = os.path.join(config.database_dir(), "settings_backups")
    stem, ext = os.path.splitext(os.path.basename(path))
    try:
        names = sorted((n for n in os.listdir(folder) if n.startswith(stem + "-") and n.endswith(ext or ".bak")),
                       reverse=True)
    except OSError:
        return None
    for name in names:
        data = _read_json_dict(os.path.join(folder, name))
        if data is not None:
            return os.path.join(folder, name), data
    return None


def load_settings(path: Optional[str] = None) -> RunSettings:
    """Настройки сбора. Пустой или битый файл (запись оборвалась) не роняет ``run``: берётся последняя
    копия из ``settings_backups``, а нет её — умолчания; сам файл не трогаем (его можно поправить)."""
    path = path or settings_path()
    if not os.path.isfile(path):
        return RunSettings()
    raw = _read_json_dict(path)
    if raw is not None:
        return RunSettings.from_json(raw)
    backup = _newest_backup(path)
    if path not in _BROKEN_WARNED:
        _BROKEN_WARNED.add(path)
        where = f"беру последнюю копию {backup[0]}" if backup else "беру умолчания"
        print(f"[!] Файл настроек пуст или испорчен: {path} — {where}. "
              "Поправьте файл или пересохраните настройки в меню (python main.py) или дашборде", file=sys.stderr)
    return RunSettings.from_json(backup[1]) if backup else RunSettings()


def save_settings(settings: RunSettings, path: Optional[str] = None) -> str:
    """Записать атомарно (временный файл + rename): оборванная запись не оставляет пустой settings.json."""
    path = path or settings_path()
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(settings.to_json(), f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    _BROKEN_WARNED.discard(path)
    return path
