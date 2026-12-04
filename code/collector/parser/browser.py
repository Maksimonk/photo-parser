"""Launch Playwright Chromium/Chrome and drive a page visit tuned for hi-res capture."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlparse, urlunparse

from .activity import log as activity_log
from .captcha import bind_session, handle_if_captcha, page_captcha_verdict, unbind_session
from . import consent
from .consent import AGE_GATE_PATTERN, is_cookie_accept_label  # noqa: F401 — реэкспорт для старых импортов
from .errors import report
from .filters import is_image
from .hostenv import sandbox_for
from .outcomes import BrowserCrashed, CaptchaBlocked, HttpErrorPage, parse_retry_after
from .humanize import Humanize, click_locator, from_flag, human_scroll_down
from .humanize.input_guard import INPUT_SHIELD_JS, mark_shielded, own_input, user_control
from .humanize.input_guard import click as guarded_click
from .humanize.pointer import CURSOR_OVERLAY_JS
from .humanize.timing import scale_ms
from .stay import StayOnPage
from . import scroller
from .network_capture import NetworkImageCapture
from .storage import ImageStore
from .stopkey import pause_keys
from .tabs import BLOCK_WINDOW_OPEN_JS, install_popup_guard, open_url_in_new_tab, owned_new_page

DEFAULT_VIEWPORT = {"width": 1920, "height": 1080}
# спекулятивные URL из srcset/ресайза: без потолка 20 с × N легко съедают весь прогон
MAX_HIRES_CANDIDATES = 150
# в очередь загрузок со страницы — не больше (каждый URL качается один раз навсегда)
MAX_QUEUED_CANDIDATES = 1000
# getComputedStyle по каждому узлу DOM — O(N) layout; больше 4000 почти не даёт новых URL
MAX_BG_STYLE_NODES = 4000

# Headless Chrome ставит HeadlessChrome в UA — povarenok.ru и другие nginx режут это 403.
_HIDE_WEBDRIVER = (
    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
)


def desktop_chrome_user_agent(version: str = "144.0.0.0") -> str:
    if sys.platform == "darwin":
        platform_token = "Macintosh; Intel Mac OS X 10_15_7"
    elif sys.platform.startswith("win"):
        platform_token = "Windows NT 10.0; Win64; x64"
    else:
        platform_token = "X11; Linux x86_64"
    return (
        f"Mozilla/5.0 ({platform_token}) AppleWebKit/537.36 (KHTML, like Gecko) "
        f"Chrome/{version} Safari/537.36"
    )


def _prepare_stealth_context(context) -> None:
    try:
        context.add_init_script(_HIDE_WEBDRIVER)
    except Exception:  # noqa: BLE001
        pass
    try:
        context.add_init_script(BLOCK_WINDOW_OPEN_JS)
    except Exception:  # noqa: BLE001
        pass


def _show_parser_cursor(page) -> None:
    """Красная точка поверх страницы и щит от мыши человека (окно с окном)."""
    mark_shielded(page)
    for script in (INPUT_SHIELD_JS, CURSOR_OVERLAY_JS):
        try:
            page.evaluate(script)
        except Exception:  # noqa: BLE001
            pass


def _prepare_headed_context(context, page=None) -> None:
    try:
        # add_init_script выполняет исходник как скрипт, не как функцию.
        # Щит — до курсора: его слушатели на window срабатывают раньше точки.
        context.add_init_script(f"({INPUT_SHIELD_JS.strip()})()")
        context.add_init_script(f"({CURSOR_OVERLAY_JS.strip()})()")
    except Exception:  # noqa: BLE001
        pass
    try:
        context.add_init_script(BLOCK_WINDOW_OPEN_JS)
    except Exception:  # noqa: BLE001
        pass
    if page is not None:
        _show_parser_cursor(page)


def system_chrome_user_data_dir() -> str:
    """Путь к профилю обычного Google Chrome на этой машине."""
    home = os.path.expanduser("~")
    mac = os.path.join(home, "Library", "Application Support", "Google", "Chrome")
    linux = os.path.join(home, ".config", "google-chrome")
    win = os.path.join(home, "AppData", "Local", "Google", "Chrome", "User Data")
    for path in (mac, linux, win):
        if os.path.isdir(path):
            return path
    return mac


def parser_profile_dir() -> str:
    """Отдельный профиль под парсер: логины сохраняются, обычный Chrome не мешает."""
    return os.path.join(os.path.expanduser("~"), ".photo-parser", "chrome-profile")


def resolve_launch_profile(
    *,
    user_data_dir: Optional[str],
    system_profile: bool = False,
    no_user_data_dir: bool = False,
    channel: str = "chromium",
) -> tuple[str, str]:
    """Каталог профиля и канал браузера.

    По умолчанию — ``~/.photo-parser/chrome-profile`` и Google Chrome: сессия
    и сохранённые пароли переживают перезапуск. Обычный Chrome можно не
    закрывать. ``system_profile`` — повседневный профиль (Chrome должен быть
    закрыт). ``no_user_data_dir`` / ``off`` — одноразовое окно.
    """
    ch = channel or "chromium"
    if no_user_data_dir:
        return "", ch
    if system_profile:
        if ch == "chromium":
            ch = "chrome"
        return system_chrome_user_data_dir(), ch
    raw = "" if user_data_dir is None else str(user_data_dir).strip()
    if raw.lower() in ("off", "ephemeral"):
        return "", ch
    if raw.upper() in ("", "AUTO"):
        if ch == "chromium":
            ch = _auto_chrome_channel()
        return parser_profile_dir(), ch
    return os.path.expanduser(raw), ch


def _auto_chrome_channel() -> str:
    """Профиль парсера — в Google Chrome, если он есть; иначе (сервер Linux) — Chromium Playwright."""
    from .hostenv import google_chrome_installed

    if google_chrome_installed():
        return "chrome"
    print("[*] Google Chrome не установлен — профиль парсера открываю во встроенном Chromium Playwright")
    return "chromium"


_CHROME_PROCESS_PATTERNS = {
    "darwin": "Google Chrome.app/Contents/MacOS/Google Chrome",
    "linux": "(^|/)(google-)?chrome( |$)",
}


def system_chrome_is_running() -> bool:
    """Запущен ли системный Chrome (его профиль нельзя открывать вторым процессом)."""
    pattern = _CHROME_PROCESS_PATTERNS.get(sys.platform)
    if pattern is None:  # windows: pgrep нет, проверку пропускаем
        return False
    try:
        out = subprocess.run(
            ["pgrep", "-f", pattern],
            capture_output=True, text=True, timeout=5,
        )
        return bool(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return False


# Признаки «браузер/вкладка мертвы»: дальше работать с этой сессией нельзя.
_DEAD_BROWSER_MARKERS = (
    "target page, context or browser has been closed",
    "browser has been closed",
    "target closed",
    "target crashed",
    "page crashed",
    "browser closed",
    "connection closed",
    "has been disconnected",
    "websocket error",
)


def is_browser_dead(exc: BaseException) -> bool:
    """Исключение Playwright означает смерть браузера/вкладки, а не ошибку страницы."""
    if type(exc).__name__ == "TargetClosedError":
        return True
    text = str(exc).lower()
    return any(marker in text for marker in _DEAD_BROWSER_MARKERS)


def page_scroll_height(page) -> int:
    try:
        return int(page.evaluate(
            "Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)"
        ))
    except Exception:  # noqa: BLE001
        return 0


def _safe_emit_hrefs(page, on_hrefs) -> None:
    """Ссылки в очередь сразу, не дожидаясь конца страницы. Сбой записи не роняет сбор фото."""
    if on_hrefs is None:
        return
    try:
        on_hrefs(collect_site_links(page))
    except Exception:  # noqa: BLE001
        pass


_FEED_LIMIT_FORMS = {
    "scrolls": ("прокрутка", "прокрутки", "прокруток"),
    "images": ("картинка", "картинки", "картинок"),
}

ConfirmExtend = Callable[..., object]


def ru_count(n: int, one: str, few: str, many: str) -> str:
    n = int(n)
    abs_n = abs(n)
    if abs_n % 100 in (11, 12, 13, 14):
        word = many
    else:
        rem = abs_n % 10
        if rem == 1:
            word = one
        elif rem in (2, 3, 4):
            word = few
        else:
            word = many
    return f"{n} {word}"


def format_duration(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} ч")
    if minutes:
        parts.append(f"{minutes} мин")
    if secs or not parts:
        parts.append(f"{secs} с")
    return " ".join(parts)


def format_feed_batch(scrolls: int, images: int, elapsed: float) -> str:
    return (
        f"{ru_count(scrolls, *_FEED_LIMIT_FORMS['scrolls'])}, "
        f"{ru_count(images, *_FEED_LIMIT_FORMS['images'])} "
        f"за {format_duration(elapsed)}"
    )


def parse_extend_amount(raw: str, default: int) -> tuple[bool, Optional[int]]:
    """y / Enter — default; n / 0 — стоп; число — свой шаг.

    ``(False, None)`` — строка не разобралась, спросить снова.
    """
    text = raw.strip().lower()
    if text in ("", "y", "yes", "д", "да"):
        return True, (default if default > 0 else None)
    if text in ("0", "n", "no", "н", "нет"):
        return True, None
    try:
        value = int(text)
    except ValueError:
        return False, None
    if value <= 0:
        return True, None
    return True, value


def ask_extend_feed(kind: str, amount: int) -> Optional[int]:
    """y/n с числом по умолчанию, либо своё число. Не TTY и обрыв — стоп."""
    forms = _FEED_LIMIT_FORMS.get(kind, (kind, kind, kind))
    label = ru_count(amount, *forms)
    prompt = f"спарсить ещё {label}? y/n (или своё число)"
    from .interactive import can_ask

    if not can_ask():
        print("[*] лимит ленты: не спрашиваю (не интерактивный запуск) — останавливаюсь")
        return None
    while True:
        try:
            with pause_keys():
                answer = input(f"{prompt}\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        ok, extra = parse_extend_amount(answer, amount)
        if not ok:
            print("[*] y — столько же, n — стоп, либо число")
            continue
        break
    if extra is None:
        activity_log("scroll_extend_no", "stdin", f"kind={kind} default={amount}")
        return None
    print(f"[*] Продолжаю ещё {ru_count(extra, *forms)}")
    activity_log(
        "scroll_extend", "stdin", f"kind={kind} amount={extra}", level="ok"
    )
    return extra


def adaptive_scroll(
    page,
    capture: NetworkImageCapture,
    store: ImageStore,
    *,
    idle_rounds: int = 3,
    max_scrolls: int = 300,
    max_seconds: int = 600,
    max_images: int = 0,
    pause_ms: int = 300,
    reveal_carousels: bool = False,
    on_hrefs=None,
    humanize: Optional[Humanize] = None,
    confirm_extend: Optional[ConfirmExtend] = None,
    stay: Optional[StayOnPage] = None,
    known_stop: int = 0,
    report: Optional[dict[str, Any]] = None,
) -> tuple[int, bool]:
    """Крутим ленту, пока приходят новые картинки или растёт страница.

    ``stay`` — сторож «не уходить со страницы»: документ сменился — стоп сразу.

    ``known_stop`` (D-097): лента растёт, а ``known_stop`` экранов подряд приходят только уже
    собранные фото (повторы по sha256, ни одного нового) — дальше она уже собрана, стоп.
    0 — правило выключено (прошлый заход не докрутил ленту до конца: крутим глубже).
    ``report`` — сюда пишется итог: ``reason`` (end / known / limit / left), ``grew`` (лента росла),
    ``clicks`` («Показать ещё» / «Далее»).

    Останавливаемся, когда idle_rounds подряд ничего нового не появилось
    (лента закончилась) либо сработал лимит по числу прокруток/времени/картинок.
    Лимит: в терминале пишем заход (прокрутки, фото, время) и спрашиваем
    y/n «ещё столько же» прокруток или картинок (своё число тоже можно;
    секунды не продлеваем).
    Возвращает ``(прокруток, limited)``: ``limited`` — упёрлись в лимит
    и не продлили (другие проходы скролла не нужны).
    """
    scroll_step = max(0, int(max_scrolls))
    time_step = max(0, int(max_seconds))
    image_step = max(0, int(max_images))
    scroll_budget = scroll_step
    time_budget = time_step
    image_budget = image_step
    started = time.monotonic()
    batch_started = started
    batch_scrolls0 = 0
    batch_images0 = len(store.saved)
    scrolls = 0
    idle = 0
    limited = False

    def page_images() -> int:
        # новые картинки самой страницы; store.saved растёт и от фонового загрузчика,
        # из-за чего лента считалась «живой» и крутилась лишние круги
        responses = getattr(capture, "responses", None)
        return len(store.saved) if responses is None else responses

    last_count = page_images()
    last_height = int(scroller.metrics(page).get("height") or page_scroll_height(page))
    scroll_target: Optional[str] = "window"  # что листаем: окно или внутренний блок (scroller.py)

    def batch_stats() -> tuple[int, int, float]:
        return (
            scrolls - batch_scrolls0,
            len(store.saved) - batch_images0,
            time.monotonic() - batch_started,
        )

    def reset_batch() -> None:
        nonlocal batch_started, batch_scrolls0, batch_images0
        batch_started = time.monotonic()
        batch_scrolls0 = scrolls
        batch_images0 = len(store.saved)

    def coerce_extra(result: object, default: int) -> Optional[int]:
        if result is True:
            return default if default > 0 else None
        if result is False or result is None:
            return None
        try:
            value = int(result)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def offer(hit: str) -> Optional[tuple[str, int]]:
        done_scrolls, done_images, elapsed = batch_stats()
        print(f"[*] За этот заход: {format_feed_batch(done_scrolls, done_images, elapsed)}")
        if hit == "images":
            ask_kind = "images"
            default = image_step or done_images
        else:
            ask_kind = "scrolls"
            default = done_scrolls or scroll_step
        if default <= 0:
            default = 1
        if confirm_extend is not None:
            extra = coerce_extra(
                confirm_extend(
                    ask_kind,
                    default,
                    {
                        "hit": hit,
                        "scrolls": done_scrolls,
                        "images": done_images,
                        "elapsed": elapsed,
                    },
                ),
                default,
            )
        else:
            extra = ask_extend_feed(ask_kind, default)
        if extra is None:
            return None
        return ask_kind, extra

    def apply_extra(hit: str, ask_kind: str, extra: int) -> None:
        nonlocal scroll_budget, image_budget, time_step
        if ask_kind == "images":
            image_budget = len(store.saved) + extra
        else:
            scroll_budget = scrolls + extra
        if hit == "seconds":
            time_step = 0
        reset_batch()

    if scroll_step <= 0:
        _safe_emit_hrefs(page, on_hrefs)
        return 0, False

    try_accept_cookies(page, wait_ms=0)
    try_dismiss_auth(page)
    out = report if report is not None else {}
    out.setdefault("clicks", 0)
    out.setdefault("grew", False)
    out["reason"] = "end"
    saved_prev, dups_prev = len(store.saved), int(getattr(store, "skipped_duplicates", 0) or 0)
    known_streak = 0  # экранов подряд: лента подгружает, но только уже собранное
    first_height = last_height  # высота не растёт — страница конечная, а не бесконечная лента
    extend_top = 0  # позиция при прошлом продлении: продлеваем, только если прокрутка движется
    at_bottom = False  # прошлый шаг упёрся в дно
    while True:
        if scrolls >= scroll_budget:
            # лимит прокруток — защита от бесконечной ленты; конечную страницу (высота не
            # менялась с начала) долистываем до низа — время всё равно ограничено
            state = scroller.metrics(page)
            height_now = int(state.get("height") or 0)
            top_now = int(state.get("top") or 0)
            if (height_now and height_now <= first_height and not state.get("atBottom")
                    and top_now > extend_top):
                extend_top = top_now
                step_px = max(300, int((state.get("client") or 800) * 0.9))
                left = int((height_now - int(state.get("top") or 0) - int(state.get("client") or 0)) / step_px) + 3
                scroll_budget = scrolls + max(1, left)
                print(f"[*] Лимит прокруток {scrolls}, но страница конечная (высота {height_now}px не растёт) — "
                      f"долистываю до низа: ещё ~{left}")
                activity_log("scroll_extend", page.url, f"finite height={height_now} extra={left}", level="info")
                continue
            if height_now and height_now <= first_height and extend_top and top_now <= extend_top:
                # конечная страница, прокрутка больше не двигается — это низ, а не лимит
                print(f"[*] Стоп: конец страницы (прокруток: {scrolls}, картинок: {len(store.saved)})")
                activity_log("scroll_stop", page.url, f"reason=end scrolls={scrolls} images={len(store.saved)}")
                break
            print(f"[*] Стоп: достигнут лимит прокруток {scroll_budget}")
            activity_log(
                "scroll_stop",
                page.url,
                f"reason=max_scrolls limit={scroll_budget} images={len(store.saved)}",
            )
            decided = offer("scrolls")
            if decided is None:
                limited = True
                out["reason"] = "limit"
                break
            apply_extra("scrolls", *decided)
            continue
        if time_step and time.monotonic() - started > time_budget:
            print(f"[*] Стоп: лимит времени {time_budget} с")
            activity_log(
                "scroll_stop",
                page.url,
                f"reason=time limit={time_budget}s scrolls={scrolls} images={len(store.saved)}",
            )
            decided = offer("seconds")
            if decided is None:
                limited = True
                out["reason"] = "limit"
                break
            apply_extra("seconds", *decided)
            continue
        if image_step and len(store.saved) >= image_budget:
            print(f"[*] Стоп: набрано {len(store.saved)} картинок (лимит {image_budget})")
            activity_log(
                "scroll_stop",
                page.url,
                f"reason=images limit={image_budget} scrolls={scrolls}",
            )
            decided = offer("images")
            if decided is None:
                limited = True
                out["reason"] = "limit"
                break
            apply_extra("images", *decided)
            continue

        # шагаем по одному экрану: прыжок сразу вниз пропускает lazy-картинки. Уже у дна и ничего
        # не подгрузилось — не крутим колесо впустую (D-083: тратило время), только ждём подгрузки
        if idle > 0 and at_bottom:
            page.wait_for_timeout(min(pause_ms, 700))
        elif humanize is not None and humanize.enabled:
            humanize.pause_ms = pause_ms
            human_scroll_down(page, humanize)
        else:
            scroller.step(page, max(600, int((scroller.metrics(page).get("client") or 800) * 0.9)))
            page.wait_for_timeout(pause_ms)
        scrolls += 1
        state = scroller.metrics(page)
        if state.get("target") != scroll_target:
            scroll_target = state.get("target")
            if scroll_target and scroll_target != "window":
                print(f"[*] Окно не прокручивается — листаю внутреннюю область страницы ({scroll_target})")
                activity_log("scroll_target", page.url, str(scroll_target), level="info")
        clicks_ok = stay is None or stay.interactions_allowed
        # карусель в кадре — прокликать сейчас, иначе слайды так и не запросят фото
        if reveal_carousels and clicks_ok:
            advance_carousels(
                page, store, in_viewport_only=True, humanize=humanize
            )
        if stay is not None and stay.should_stop():
            print("[*] Стоп прокрутки: страница сменилась (клик увёл на другую) — возвращаюсь")
            out["reason"] = "left"
            break

        count = len(store.saved)
        seen = page_images()
        height = int(state.get("height") or page_scroll_height(page))
        grew = height > last_height
        got_new = seen > last_count
        at_bottom = bool(state.get("atBottom"))

        if grew:
            out["grew"] = True
        dups_now = int(getattr(store, "skipped_duplicates", 0) or 0)
        if count > saved_prev:
            known_streak = 0
        elif (got_new or grew) and dups_now > dups_prev:
            known_streak += 1
        saved_prev, dups_prev = count, dups_now
        if known_stop and known_streak >= known_stop:
            print(f"[*] Стоп: дальше лента уже собрана — {known_streak} экранов подряд только уже известные фото "
                  f"(прокруток: {scrolls}, картинок: {count})")
            activity_log("scroll_stop", page.url, f"reason=known screens={known_streak} scrolls={scrolls} images={count}")
            out["reason"] = "known"
            break

        if got_new or grew:
            idle = 0
        elif at_bottom:
            more = click_load_more(
                page, store, on_hrefs=on_hrefs, humanize=humanize, max_clicks=1
            ) if clicks_ok else 0
            if stay is not None and stay.should_stop():
                print("[*] Стоп прокрутки: страница сменилась (клик увёл на другую) — возвращаюсь")
                out["reason"] = "left"
                break
            if more:
                out["clicks"] += more
                idle = 0
                last_height = max(last_height, page_scroll_height(page))
                last_count = page_images()
                continue
            # дно достигнуто и лента больше ничего не подгружает
            idle += 1
            if idle >= idle_rounds:
                print(f"[*] Стоп: конец ленты, {idle_rounds} проверки подряд без нового "
                      f"(прокруток: {scrolls}, картинок: {count})")
                activity_log(
                    "scroll_stop",
                    page.url,
                    f"reason=end scrolls={scrolls} images={count}",
                )
                break
            page.wait_for_timeout(pause_ms)

        if scrolls % 10 == 0:
            print(f"[*] Прокруток: {scrolls}, картинок: {count}, высота: {height}px")
            _safe_emit_hrefs(page, on_hrefs)

        last_count = seen
        last_height = max(height, last_height)

        # окно согласия, которое CMP дорисовал позже (Funding Choices грузится асинхронно):
        # первые прокрутки и раз в 5; после нажатия на этом документе — флаг, повторов нет
        if scrolls <= 3 or scrolls % 5 == 0:
            try_accept_cookies(page, wait_ms=0)
        if scrolls == 1 or scrolls % 5 == 0:
            try_dismiss_auth(page)
            dismiss_modals(page)

    _safe_emit_hrefs(page, on_hrefs)
    scroller.reset(page)
    page.wait_for_timeout(scale_ms(500))
    return scrolls, limited


AUTH_SKIP_LABELS = (
    "Not now", "Not Now", "Не сейчас", "Позже",
    "Skip", "Пропустить", "Maybe later",
    "No thanks", "Нет, спасибо", "Не надо",
)

AUTH_CLOSE_SELECTORS = (
    '[role="dialog"] [aria-label="Close"]',
    '[role="dialog"] [aria-label="Закрыть"]',
    '[aria-modal="true"] [aria-label="Close"]',
    '[aria-modal="true"] [aria-label="Закрыть"]',
    'div[role="presentation"] [aria-label="Close"]',
    'div[role="presentation"] [aria-label="Закрыть"]',
)

_AUTH_DIALOG_RE = re.compile(
    r"log\s*in|sign\s*up|войти|войдите|входа|регистрац|password|пароль|"
    r"username|имя пользователя|create (an )?account|создайте аккаунт|"
    r"facebook|продолжить как|mail\.ru",
    re.I,
)
_AUTH_CLOSE_LABEL_RE = re.compile(r"^(close|закрыть|dismiss|закрыть окно|×|✕)$", re.I)


def is_auth_skip_label(label: str) -> bool:
    text = (label or "").strip()
    if not text:
        return False
    return any(text.lower() == item.lower() or item.lower() in text.lower()
               for item in AUTH_SKIP_LABELS)


def looks_like_auth_dialog(text: str) -> bool:
    """Оверлей входа/регистрации, а не просмотрщик фото."""
    return bool(text and _AUTH_DIALOG_RE.search(text[:2500]))


def is_auth_close_label(label: str) -> bool:
    return bool(label and _AUTH_CLOSE_LABEL_RE.match(label.strip()))


_DISMISS_AUTH_CLOSE_JS = """() => {
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.1;
  };
  const authRe = /log\\s*in|sign\\s*up|войти|войдите|входа|регистрац|password|пароль|username|имя пользователя|create (an )?account|создайте аккаунт|facebook|продолжить как/i;
  const closeRe = /^(close|закрыть|dismiss|закрыть окно)$/i;
  const roots = [];
  document.querySelectorAll('[role="dialog"], [aria-modal="true"], div[role="presentation"]').forEach((el) => {
    const blob = ((el.innerText || '') + (el.querySelector('input[type="password"]') ? ' password' : '')).slice(0, 2500);
    if (vis(el) && authRe.test(blob)) roots.push(el);
  });
  document.querySelectorAll('input[type="password"]').forEach((inp) => {
    const root = inp.closest('[role="dialog"], [aria-modal="true"], div[role="presentation"]');
    if (root && vis(root) && !roots.includes(root)) roots.push(root);
  });
  for (const root of roots) {
    for (const el of root.querySelectorAll('button, [role="button"], svg[aria-label], [aria-label]')) {
      const label = (el.getAttribute('aria-label') || '').trim();
      if (!closeRe.test(label) || !vis(el)) continue;
      (el.closest('button, [role="button"]') || el).click();
      return label;
    }
  }
  return null;
}"""


# вкладки / переключатели панелей: кликаем, чтобы lazy-img в скрытом блоке загрузились
REVEAL_TAB_SELECTOR = (
    '[role="tab"], button.service-tab, [role="tablist"] button, button[data-tab]'
)
_SKIP_REVEAL = re.compile(
    r"запис|купить|оплат|отправ|войти|login|sign.?in|logout|log.?out|"
    r"cookie|согласи|закрыть|close|удалить|delete|скачать|download",
    re.I,
)
MAX_REVEAL_CLICKS = 24
# слайдеры: мало каруселей × мало шагов, стоп если картинки не растут
MAX_CAROUSELS = 6
MAX_SLIDE_STEPS = 10
# альбом в посте: до 20 фото; стрелка одна и та же, DOM после клика пересобирается
MAX_ALBUM_SLIDES = 20
# сторис/хайлайт: до 100 кадров; на вебе листается стрелкой / ArrowRight
MAX_STORY_STEPS = 100
CAROUSEL_IDLE_STOP = 2
CAROUSEL_PAUSE_MS = scale_ms(280)
ALBUM_SLIDE_PAUSE_MS = scale_ms(650)
STORY_PAUSE_MS = scale_ms(800)
# хеши Instagram (сейчас next=_9zm2, prev=_9zm0); если сменятся — останется aria-label
_IG_NEXT_CLASSES = frozenset({"_9zm2"})
_IG_PREV_CLASSES = frozenset({"_9zm0"})
REVEAL_PAUSE_MS = scale_ms(700)
MAX_LOAD_MORE_CLICKS = 40
LOAD_MORE_IDLE_STOP = 2
LOAD_MORE_PAUSE_MS = scale_ms(900)

_LOAD_MORE_TEXT = re.compile(
    r"показать\s*ещ[её]|загрузить\s*ещ[её]|load\s*more|show\s*more|"
    r"more\s*(posts|articles|items)|ещ[её]\s*↓",
    re.I,
)
_LOAD_MORE_CLASS = re.compile(
    r"show-more|load-more|loadmore|showmore|show_more|load_more|more-btn",
    re.I,
)

_CAROUSEL_PREV = re.compile(
    r"назад|prev|previous|back|(?:^|[^a-zа-я])left(?:$|[^a-zа-я])",
    re.I,
)
_CAROUSEL_NEXT = re.compile(
    r"вперёд|вперед|следующ|next|forward|далее|"
    r"(?:^|[^a-zа-я])right(?:$|[^a-zа-я])",
    re.I,
)
_CAROUSEL_WIDGET = re.compile(
    r"carousel|slider|swiper|slick|flickity|splide|glide|owl",
    re.I,
)
_CAROUSEL_ARROW = re.compile(r"arrow|button-next|--next|--right", re.I)


def skip_reveal_label(text: str) -> bool:
    """Не жать CTA/логин/cookies — только переключатели контента."""
    return bool(text and _SKIP_REVEAL.search(text.strip()))


def is_load_more_control(label: str = "", class_name: str = "", *, slug: str = "") -> bool:
    """Кнопка догрузки ленты: «Показать ещё», .postlist__show-more-btn, data-slug=more."""
    if skip_reveal_label(label):
        return False
    if _LOAD_MORE_TEXT.search(label or "") or _LOAD_MORE_CLASS.search(class_name or ""):
        return True
    return (slug or "").strip().lower() == "more"


def load_more_stays_on_page(href: str, page_url: str) -> bool:
    """Кликать <a> только если это не уход на другой путь. Иначе ссылку заберёт обход."""
    href = (href or "").strip()
    if not href or href == "#" or href.startswith("#") or href.lower().startswith("javascript:"):
        return True
    try:
        target = urlparse(href if "://" in href else urljoin(page_url, href))
        here = urlparse(page_url)
    except ValueError:
        return False
    if target.scheme and target.scheme not in ("http", "https"):
        return False
    return (target.netloc or here.netloc) == here.netloc and target.path == here.path


_SOCIAL_HOST_SUFFIXES = (
    "instagram.com",
    "cdninstagram.com",
    "facebook.com",
    "fb.com",
    "fb.watch",
    "messenger.com",
    "threads.net",
    "threads.com",
    "vk.com",
    "vk.ru",
    "vk.me",
    "ok.ru",
    "tiktok.com",
    "twitter.com",
    "x.com",
    "t.me",
    "telegram.org",
    "telegram.me",
    "snapchat.com",
    "pinterest.com",
    "pinterest.ru",
    "linkedin.com",
    "youtube.com",
    "youtu.be",
    "tumblr.com",
    "bsky.app",
    "reddit.com",
    "whatsapp.com",
    "weibo.com",
    "xiaohongshu.com",
    "xhslink.com",
)


def _hostname(url: str) -> str:
    host = (urlparse(url or "").hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _host_is(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_social_host(url: str) -> bool:
    host = _hostname(url)
    return bool(host) and any(_host_is(host, domain) for domain in _SOCIAL_HOST_SUFFIXES)


def is_instagram_host(url: str) -> bool:
    return _host_is(_hostname(url), "instagram.com")


def is_instagram_post_path(url: str) -> bool:
    return is_social_album_path(url) and is_instagram_host(url)


def is_stories_path(url: str) -> bool:
    """Сторис/хайлайт: /stories/, /highlights/id, VK /story123_456, аналог в других сетях."""
    path = urlparse(url or "").path.lower()
    if re.search(r"/stories(?:/|$)", path):
        return True
    if is_social_host(url) and re.search(
        r"/highlights/\d+|/(?:story|highlight|moments)(?:/|$)|/story[\d_-]",
        path,
    ):
        return True
    return False


def is_instagram_stories_path(url: str) -> bool:
    return is_instagram_host(url) and is_stories_path(url)


def is_social_album_path(url: str) -> bool:
    """Мультифото поста: IG /p|/reel, FB photo.php, VK /photo, Threads /post/…"""
    parsed = urlparse(url or "")
    path = parsed.path.lower()
    if re.search(r"/(?:p|reel|reels|tv)/[^/]+", path):
        return True
    if not is_social_host(url):
        return False
    if re.search(r"/(?:photo|photos|album|albums|clips|shorts)/", path):
        return True
    if re.search(r"/photo[\d_-]", path):
        return True
    if "photo.php" in path:
        return True
    if re.search(r"/(?:post|posts)/[^/]+", path):
        return True
    return False


def story_highlight_id(url: str) -> str:
    parsed = urlparse(url or "")
    path = parsed.path
    for pattern in (
        r"/highlights/(\d+)",
        r"/stories/(\d+)",
        r"/story[\-_]?(\d+)",
        r"/stories/[^/]+/(\d+)",
    ):
        match = re.search(pattern, path, re.I)
        if match:
            return match.group(1)
    query = {key.lower(): value for key, value in parse_qsl(parsed.query)}
    for key in ("story_id", "highlight_id", "highlightid"):
        value = (query.get(key) or "").strip()
        if value.isdigit():
            return value
    return ""


def instagram_highlight_id(url: str) -> str:
    return story_highlight_id(url)


def should_advance_media_viewer(url: str) -> bool:
    """Альбом или сторис в соцсети — не лента клиники и не случайный /post/ блога."""
    return is_social_host(url) or is_stories_path(url) or is_social_album_path(url)


_STORY_OPEN_RE = re.compile(
    r"просмотреть\s*профиль|посмотреть\s*профиль|view\s*profile|"
    r"view\s*stor(?:y|ies)|watch\s*stor(?:y|ies)|see\s*stor(?:y|ies)|"
    r"open\s*stor(?:y|ies)|play\s*stor(?:y|ies)|"
    r"смотреть\s*истор|посмотреть\s*истор|просмотреть\s*истор|открыть\s*истор|"
    r"смотреть\s*сторис|посмотреть\s*сторис|"
    r"watch\s*highlight|view\s*highlight|see\s*highlight|"
    r"смотреть\s*хайлайт|посмотреть\s*хайлайт|"
    r"^(смотреть|watch)$",
    re.I,
)
_STORY_OPEN_SKIP_RE = re.compile(
    r"войти|log\s*in|sign\s*up|регистрац|password|пароль|facebook",
    re.I,
)
STORY_OPEN_LABELS = (
    "Просмотреть профиль",
    "Посмотреть профиль",
    "View profile",
    "View story",
    "Watch story",
    "See story",
    "Open story",
    "Play story",
    "Смотреть историю",
    "Посмотреть историю",
    "Просмотреть историю",
    "Открыть историю",
    "Смотреть сторис",
    "View highlight",
    "Watch highlight",
)


def is_story_open_label(text: str) -> bool:
    """CTA перед просмотрщиком: «Просмотреть профиль», View story, не логин."""
    blob = re.sub(r"\s+", " ", (text or "").strip())
    if not blob or len(blob) > 80:
        return False
    if _STORY_OPEN_SKIP_RE.search(blob):
        return False
    return bool(_STORY_OPEN_RE.search(blob))


def is_instagram_next_class(class_name: str) -> bool:
    classes = {part for part in (class_name or "").split() if part}
    if classes & _IG_PREV_CLASSES:
        return False
    return bool(classes & _IG_NEXT_CLASSES)


def is_carousel_next_control(label: str = "", class_name: str = "", elem_id: str = "") -> bool:
    """Стрелка «вперёд», не «назад». Без next-признака — не кликаем."""
    if is_instagram_next_class(class_name):
        return True
    blob = f"{label} {class_name} {elem_id}"
    if _CAROUSEL_PREV.search(blob) and not _CAROUSEL_NEXT.search(blob):
        return False
    if _CAROUSEL_NEXT.search(blob):
        return True
    if _CAROUSEL_WIDGET.search(class_name) and _CAROUSEL_ARROW.search(class_name):
        return not _CAROUSEL_PREV.search(blob)
    return False


_MARK_CAROUSEL_NEXT_JS = """() => {
  const prev = /назад|prev|previous|back|(?:^|[^a-zа-яё])left(?:$|[^a-zа-яё])/i;
  const next = /вперёд|вперед|следующ|next|forward|далее|(?:^|[^a-zа-яё])right(?:$|[^a-zа-яё])/i;
  const widget = /carousel|slider|swiper|slick|flickity|splide|glide|owl/i;
  const arrow = /arrow|button-next|--next|--right/i;
  let n = 0;
  for (const el of document.querySelectorAll('button, [role="button"]')) {
    if (el.getAttribute('data-parser-carousel-done') === '1') {
      el.removeAttribute('data-parser-next');
      continue;
    }
    el.removeAttribute('data-parser-next');
    const label = (el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
    const id = el.id || '';
    const cls = (typeof el.className === 'string' ? el.className : '').toString();
    const parent = (el.parentElement && el.parentElement.className || '').toString();
    const blob = label + ' ' + id + ' ' + cls;
    if (prev.test(blob) && !next.test(blob)) continue;
    const looksNext = next.test(blob) || /--right|--next|button-next|arrow--next|arrow-next/i.test(cls);
    const inWidget = widget.test(cls) || widget.test(parent);
    if (!looksNext && !(inWidget && arrow.test(cls))) continue;
    el.setAttribute('data-parser-next', '1');
    n += 1;
  }
  return n;
}"""


_STORY_VIEWER_OPEN_JS = """() => {
  /* data-parser-story-viewer data-parser-ig-story-viewer */
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.05;
  };
  const path = (location.pathname || '');
  const isStories = /\\/stories(?:\\/|$)|\\/highlights\\/\\d+|\\/story(?:\\/|$)|\\/story[\\d_-]|\\/moments(?:\\/|$)|\\/highlight(?:\\/|$)/.test(path);
  if (!isStories) return false;
  for (const el of document.querySelectorAll('video')) {
    const r = el.getBoundingClientRect();
    if (vis(el) && r.width > 120 && r.height > 120) return true;
  }
  const nextRe = /^(next|go to next|go forward|next story|next card|следующ|далее)/i;
  for (const el of document.querySelectorAll('button, [role="button"], svg[aria-label], [aria-label]')) {
    const label = (el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
    if (!nextRe.test(label)) continue;
    const target = el.closest('button, [role="button"]') || el;
    if (vis(target) || vis(el)) return true;
  }
  return false;
}"""

_CLICK_STORY_OPEN_JS = """() => {
  /* data-parser-story-open data-parser-ig-story-open */
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.1;
  };
  const fullBleed = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > window.innerWidth * 0.9 && r.height > window.innerHeight * 0.9;
  };
  const profileRe = /просмотреть\\s*профиль|посмотреть\\s*профиль|view\\s*profile/i;
  const storyRe = /view\\s*stor|watch\\s*stor|see\\s*stor|open\\s*stor|play\\s*stor|смотреть\\s*истор|посмотреть\\s*истор|просмотреть\\s*истор|открыть\\s*истор|смотреть\\s*сторис|посмотреть\\s*сторис|watch\\s*highlight|view\\s*highlight|see\\s*highlight|смотреть\\s*хайлайт|^\\s*(смотреть|watch)\\s*$/i;
  const skip = /войти|log\\s*in|sign\\s*up|регистрац|password|пароль|facebook/i;
  const roots = [];
  document.querySelectorAll('[role="dialog"], [aria-modal="true"], div[role="presentation"]').forEach((el) => {
    if (!vis(el)) return;
    if ((el.getAttribute('role') || '') === 'presentation' && fullBleed(el)) return;
    roots.push(el);
  });
  if (!roots.length) roots.push(document.body);
  const found = [];
  for (const root of roots) {
    for (const el of root.querySelectorAll('button, [role="button"], a[href], div[tabindex]')) {
      const aria = (el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
      const text = ((el.innerText || '') + '').replace(/\\s+/g, ' ').trim();
      const blob = (text + ' ' + aria).trim();
      if (!blob || blob.length > 80 || skip.test(blob) || !vis(el)) continue;
      if (!storyRe.test(blob) && !profileRe.test(blob)) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 64 || r.height < 24) continue;
      found.push({ el, area: r.width * r.height, blob: blob.slice(0, 80) });
    }
  }
  if (!found.length) return null;
  found.sort((a, b) => a.area - b.area);
  found[0].el.click();
  return found[0].blob;
}"""

_CLICK_HIGHLIGHT_JS = """(id) => {
  /* data-parser-highlight data-parser-ig-highlight */
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.1;
  };
  const needle = String(id || '');
  if (!needle) return null;
  for (const a of document.querySelectorAll('a[href]')) {
    const href = a.getAttribute('href') || '';
    if (!href.includes(needle)) continue;
    if (!/highlights\\//.test(href) && !/\\/stories\\//.test(href) && !/\\/story/.test(href)) continue;
    if (!vis(a)) continue;
    a.click();
    return href;
  }
  return null;
}"""

_STORY_MEDIA_JS = """() => {
  /* data-parser-story-media data-parser-ig-story-media */
  let best = null, bestArea = 0;
  for (const el of document.querySelectorAll('video, img')) {
    const r = el.getBoundingClientRect();
    const area = r.width * r.height;
    if (r.width > 80 && r.height > 80 && area > bestArea) {
      best = el;
      bestArea = area;
    }
  }
  if (!best) return '';
  return String(best.currentSrc || best.src || '');
}"""

_STORY_TAP_JS = """() => {
  /* data-parser-story-tap data-parser-ig-story-tap */
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.05;
  };
  let best = null;
  let bestArea = 0;
  for (const el of document.querySelectorAll('video, img')) {
    if (!vis(el)) continue;
    const r = el.getBoundingClientRect();
    const area = r.width * r.height;
    if (r.width > 80 && r.height > 80 && area > bestArea) {
      best = r;
      bestArea = area;
    }
  }
  if (!best) return 0;
  const x = best.left + best.width * 0.82;
  const y = best.top + best.height * 0.45;
  const hit = document.elementFromPoint(x, y);
  (hit || document.body).click();
  return 1;
}"""

_MARK_ALBUM_NEXT_JS = """() => {
  const vis = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 6 && r.height > 6 && s.visibility !== 'hidden'
      && s.display !== 'none' && Number(s.opacity) > 0.05;
  };
  document.querySelectorAll('[data-parser-ig-next], [data-parser-slide-next]').forEach((el) => {
    el.removeAttribute('data-parser-ig-next');
    el.removeAttribute('data-parser-slide-next');
  });
  const path = (location.pathname || '');
  const isAlbum = /\\/(p|reel|reels|tv|photo|photos|album|albums|clips|shorts)\\/|\\/photo[\\d_-]|photo\\.php/.test(path)
    || /\\/(post|posts)\\/[^/]+/.test(path);
  const isStories = /\\/stories(?:\\/|$)|\\/highlights\\/\\d+|\\/story(?:\\/|$)|\\/story[\\d_-]|\\/moments(?:\\/|$)|\\/highlight(?:\\/|$)/.test(path);
  const inDialog = !!document.querySelector(
    '[role="dialog"] img, [role="dialog"] video'
  );
  if (!isAlbum && !isStories && !inDialog) return 0;

  const skip = isStories
    ? /prev|previous|back|назад|close|закрыть|comment|like|share/i
    : /prev|previous|back|назад|close|закрыть|comment|like|share|story|highlight|сторис|истор/i;
  const nextRe = /^(next|go to next|go forward|next story|next card|следующ|далее)/i;

  const mark = (el) => {
    const target = el.closest('button, [role="button"]') || el;
    if (!vis(target) && !vis(el)) return false;
    target.setAttribute('data-parser-slide-next', '1');
    target.setAttribute('data-parser-ig-next', '1');
    return true;
  };

  for (const el of document.querySelectorAll('button, [role="button"], svg[aria-label], [aria-label]')) {
    const label = (el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
    if (!label || skip.test(label) || !nextRe.test(label)) continue;
    if (mark(el)) return 1;
  }

  for (const el of document.querySelectorAll('._9zm2')) {
    if (mark(el)) return 1;
  }
  return 0;
}"""

def _control_disabled(btn) -> bool:
    try:
        if btn.get_attribute("disabled") is not None:
            return True
        if (btn.get_attribute("aria-disabled") or "").lower() == "true":
            return True
        cls = btn.get_attribute("class") or ""
        return "swiper-button-disabled" in cls or "slick-disabled" in cls
    except Exception:  # noqa: BLE001
        return True


def _in_viewport(btn, pad: int = 80) -> bool:
    """Стрелка реально в кадре, не просто display≠none где-то внизу страницы."""
    try:
        return bool(btn.evaluate(
            """(el, pad) => {
              const r = el.getBoundingClientRect();
              return r.bottom > -pad && r.top < window.innerHeight + pad
                  && r.right > 0 && r.left < window.innerWidth;
            }""",
            pad,
        ))
    except Exception:  # noqa: BLE001
        return False


def _page_wait(page, ms: int) -> None:
    try:
        page.wait_for_timeout(ms)
    except Exception:  # noqa: BLE001
        pass


def _story_viewer_open(page) -> bool:
    try:
        return bool(page.evaluate(_STORY_VIEWER_OPEN_JS))
    except Exception:  # noqa: BLE001
        return False


def _click_story_open_js(page) -> str:
    try:
        return str(page.evaluate(_CLICK_STORY_OPEN_JS) or "")
    except Exception:  # noqa: BLE001
        return ""


def _click_story_open_role(page) -> str:
    roots: list = []
    try:
        dialog = page.get_by_role("dialog")
        if dialog.count():
            roots.append(dialog)
    except Exception:  # noqa: BLE001
        pass
    if not roots:
        roots.append(page)
    for root in roots:
        for name in STORY_OPEN_LABELS:
            try:
                loc = root.get_by_role("button", name=name, exact=True)
                if loc.count() == 0:
                    loc = root.get_by_role("button", name=name, exact=False)
                if loc.count() == 0:
                    continue
                target = loc.first
                try:
                    if not target.is_visible():
                        continue
                except Exception:  # noqa: BLE001
                    pass
                guarded_click(target, timeout=1500)
                return name
            except Exception:  # noqa: BLE001
                continue
    return ""


def _click_story_highlight(page, highlight_id: str) -> str:
    if not highlight_id:
        return ""
    try:
        return str(page.evaluate(_CLICK_HIGHLIGHT_JS, highlight_id) or "")
    except Exception:  # noqa: BLE001
        return ""


def open_story_viewer(page) -> str:
    """На сторис/хайлайте жмёт «Просмотреть профиль» / View story, если лента ещё не открыта."""
    try:
        url = page.url or ""
    except Exception:  # noqa: BLE001
        url = ""
    if not is_stories_path(url):
        return ""
    highlight_id = story_highlight_id(url)
    last = ""
    for _ in range(3):
        if _story_viewer_open(page):
            return last or "viewer"
        if last:
            return last
        label = _click_story_open_js(page) or _click_story_open_role(page)
        if label:
            last = label
            print(f"[*] Сторис: нажал «{label}»")
            activity_log("story_open", url, f"label={label}")
            _page_wait(page, STORY_PAUSE_MS)
            continue
        href = _click_story_highlight(page, highlight_id)
        if href:
            last = href
            print("[*] Сторис: открыл хайлайт с профиля")
            activity_log("story_open", url, f"highlight={highlight_id}")
            _page_wait(page, STORY_PAUSE_MS)
            continue
        _page_wait(page, scale_ms(400))
    return last


def _story_media_key(page) -> str:
    try:
        return str(page.evaluate(_STORY_MEDIA_JS) or "")
    except Exception:  # noqa: BLE001
        return ""


def _advance_story_step(page) -> bool:
    try:
        with own_input(page):
            page.keyboard.press("ArrowRight")
        return True
    except Exception:  # noqa: BLE001
        pass
    try:
        return bool(page.evaluate(_STORY_TAP_JS))
    except Exception:  # noqa: BLE001
        return False


def _left_story_viewer(start_url: str, now: str) -> bool:
    if is_stories_path(start_url) and not is_stories_path(now):
        return True
    start_id = story_highlight_id(start_url)
    now_id = story_highlight_id(now)
    return bool(start_id and now_id and start_id != now_id)


def advance_social_slides(
    page,
    store=None,
    *,
    pause_ms: int = ALBUM_SLIDE_PAUSE_MS,
    in_viewport_only: bool = False,
) -> int:
    """Листает альбом или сторис, пока есть «вперёд».

    Стрелка часто хешированная (Instagram ``_9zm2``) или только aria-label
    Next / Next story. Кнопка после клика часто новая — ищем заново.
    На сторис сначала CTA «Просмотреть профиль» / View story, затем
    все кадры (стрелка, иначе ArrowRight).
    """
    try:
        url = page.url or ""
    except Exception:  # noqa: BLE001
        url = ""
    if not should_advance_media_viewer(url):
        return 0
    stories = is_stories_path(url)
    if stories:
        open_story_viewer(page)
        if pause_ms > 0:
            pause_ms = max(pause_ms, STORY_PAUSE_MS)
        in_viewport_only = False
    clicks = 0
    idle = 0
    limit = MAX_STORY_STEPS if stories else MAX_ALBUM_SLIDES
    for _ in range(limit):
        try_dismiss_auth(page)
        try:
            now = page.url or ""
        except Exception:  # noqa: BLE001
            now = url
        if stories and _left_story_viewer(url, now):
            break
        try:
            found = int(page.evaluate(_MARK_ALBUM_NEXT_JS) or 0)
        except Exception:  # noqa: BLE001
            break
        if found > 0:
            loc = page.locator("[data-parser-slide-next='1'], [data-parser-ig-next='1']")
            try:
                if loc.count() == 0:
                    found = 0
                else:
                    btn = loc.first
                    if not btn.is_visible():
                        found = 0
                    elif in_viewport_only and not _in_viewport(btn):
                        break
                    else:
                        try:
                            guarded_click(btn, timeout=1500)
                        except Exception:  # noqa: BLE001
                            guarded_click(btn, timeout=800, force=True)
                        clicks += 1
                        idle = 0
                        page.wait_for_timeout(pause_ms)
                        continue
            except Exception:  # noqa: BLE001
                found = 0
        if stories:
            before = _story_media_key(page)
            if not _advance_story_step(page):
                break
            clicks += 1
            page.wait_for_timeout(pause_ms)
            after = _story_media_key(page)
            try:
                now = page.url or ""
            except Exception:  # noqa: BLE001
                now = url
            if _left_story_viewer(url, now):
                break
            if after == before:
                idle += 1
                if idle >= 2:
                    break
            else:
                idle = 0
            continue
        break
    if clicks:
        kind = "сторис" if stories else "альбом"
        event = "story_advance" if stories else "album_carousel"
        print(f"[*] {kind.capitalize()}: пролистал, «вперёд» {clicks} раз")
        activity_log(event, url, f"clicks={clicks}")
    return clicks


# Карусели без стрелок — только точки пагинации (span/li без текста), в т.ч. в
# открытом shadow DOM веб-компонентов (pk-carousel у UEFA, swiper, slick, glide…).
# Группа = соседние «точки» под общим родителем внутри карусели. Каждой точке —
# data-parser-bullet="<группа>-<номер>"; пройденная группа — data-parser-bullets-done.
_MARK_CAROUSEL_BULLETS_JS = """() => {
  const all = [];
  const walk = (root) => {
    for (const el of root.querySelectorAll('*')) {
      all.push(el);
      if (el.shadowRoot) walk(el.shadowRoot);
    }
  };
  walk(document);
  const cls = (el) => (el.getAttribute && el.getAttribute('class')) || '';
  const bulletRe = /bullet|pagination__page|pagination-item|(^|[-_ ])dots?($|[-_ ])|indicator|owl-dot|glide__bullet/i;
  const widgetRe = /carousel|slider|swiper|slick|splide|glide|owl|gallery|slideshow/i;
  const groups = new Map();
  for (const el of all) {
    if (!bulletRe.test(cls(el))) continue;
    if ((el.textContent || '').trim().length > 3) continue;  // не «страница 2 из 10»
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || r.width > 80 || r.height > 80) continue;
    const parent = el.parentElement;
    if (!parent || parent.hasAttribute('data-parser-bullets-done')) continue;
    if (!groups.has(parent)) groups.set(parent, []);
    groups.get(parent).push(el);
  }
  let gi = 0;
  for (const [parent, items] of groups) {
    if (items.length < 2 || items.length > 60) continue;
    let ctx = parent, inCarousel = false;
    for (let k = 0; k < 8 && ctx; k++) {
      if (widgetRe.test(cls(ctx) + ' ' + (ctx.tagName || ''))) { inCarousel = true; break; }
      const up = ctx.parentElement;
      ctx = up || (ctx.getRootNode && ctx.getRootNode().host) || null;
    }
    if (!inCarousel) continue;
    items.forEach((el, bi) => el.setAttribute('data-parser-bullet', gi + '-' + bi));
    gi += 1;
  }
  return gi;
}"""


def advance_carousel_bullets(page, store=None, *, pause_ms: int = CAROUSEL_PAUSE_MS,
                             in_viewport_only: bool = False,
                             humanize: Optional[Humanize] = None) -> int:
    """Прокликать точки пагинации каруселей по очереди, пока появляются новые фото."""
    try:
        groups = int(page.evaluate(_MARK_CAROUSEL_BULLETS_JS) or 0)
    except Exception:  # noqa: BLE001
        return 0
    saved = (lambda: len(store.saved)) if store is not None else (lambda: 0)
    clicks = 0
    for gi in range(min(groups, MAX_CAROUSELS)):
        # Playwright-селекторы проходят открытый shadow DOM сами
        bullets = page.locator(f"[data-parser-bullet^='{gi}-']")
        try:
            count = bullets.count()
        except Exception:  # noqa: BLE001
            continue
        idle = 0
        for bi in range(1, min(count, MAX_SLIDE_STEPS * 3)):
            bullet = bullets.nth(bi)
            try:
                if in_viewport_only and not _in_viewport(bullet):
                    break
                before = saved()
                if humanize is not None and humanize.enabled:
                    if not click_locator(page, bullet, humanize.rng):
                        break
                else:
                    guarded_click(bullet, timeout=1200)
                clicks += 1
                page.wait_for_timeout(pause_ms)
                if store is not None and saved() <= before:
                    idle += 1
                    if idle >= CAROUSEL_IDLE_STOP:
                        break
                else:
                    idle = 0
            except Exception:  # noqa: BLE001
                break
        try:
            bullets.first.evaluate(
                "el => el.parentElement && el.parentElement.setAttribute('data-parser-bullets-done', '1')"
            )
        except Exception:  # noqa: BLE001
            pass
    if clicks:
        print(f"[*] Карусель без стрелок: прокликал точки пагинации {clicks} раз")
        activity_log("slider_bullets", page.url, f"clicks={clicks} groups={groups}")
    return clicks


def advance_carousels(page, store=None, *, pause_ms: int = CAROUSEL_PAUSE_MS,
                      in_viewport_only: bool = False,
                      humanize: Optional[Humanize] = None) -> int:
    """Кликает только «вперёд» у каруселей, пока появляются новые фото.

    ``in_viewport_only``: во время скролла — только то, что сейчас на экране,
    без scrollIntoView (иначе сбивается позиция прокрутки). Уже пройденные
    помечаются и на следующих шагах пропускаются.
    """
    ig = advance_social_slides(
        page, store, in_viewport_only=in_viewport_only
    )
    ig += advance_carousel_bullets(page, store, pause_ms=pause_ms,
                                   in_viewport_only=in_viewport_only, humanize=humanize)
    try:
        found = int(page.evaluate(_MARK_CAROUSEL_NEXT_JS) or 0)
    except Exception:  # noqa: BLE001
        return ig
    if found <= 0:
        return ig
    loc = page.locator("[data-parser-next='1']")
    try:
        n = loc.count()
    except Exception:  # noqa: BLE001
        return ig
    def saved() -> int:
        return len(store.saved) if store is not None else 0

    limit = min(n, MAX_CAROUSELS)
    generic = 0
    for i in range(limit):
        btn = loc.nth(i)
        try:
            if not btn.is_visible():
                continue
            if in_viewport_only and not _in_viewport(btn):
                continue
        except Exception:  # noqa: BLE001
            continue
        idle = 0
        for _ in range(MAX_SLIDE_STEPS):
            try:
                if _control_disabled(btn):
                    break
                before = saved()
                if not in_viewport_only:
                    try:
                        btn.scroll_into_view_if_needed(timeout=600)
                    except Exception:  # noqa: BLE001
                        pass
                if humanize is not None and humanize.enabled:
                    if not click_locator(page, btn, humanize.rng):
                        break
                else:
                    guarded_click(btn, timeout=1200)
                generic += 1
                page.wait_for_timeout(pause_ms)
                if saved() <= before:
                    idle += 1
                    if idle >= CAROUSEL_IDLE_STOP:
                        break
                else:
                    idle = 0
            except Exception:  # noqa: BLE001
                break
        try:
            btn.evaluate("el => el.setAttribute('data-parser-carousel-done', '1')")
        except Exception:  # noqa: BLE001
            pass
    if generic:
        print(f"[*] Слайдер: нажал «вперёд» {generic} раз")
        activity_log("slider", page.url, f"clicks={generic}")
    return ig + generic


_MARK_LOAD_MORE_JS = """() => {
  const textRe = /показать\\s*ещ[её]|загрузить\\s*ещ[её]|load\\s*more|show\\s*more|more\\s*(posts|articles|items)|ещ[её]\\s*↓/i;
  const classRe = /show-more|load-more|loadmore|showmore|show_more|load_more|more-btn/i;
  const skip = /запис|купить|оплат|отправ|войти|login|sign.?in|logout|cookie|согласи|закрыть|удалить|скачать|download/i;
  // «следующая страница» без адреса (D-097): посты меняются на месте — нажимать, как «Показать ещё»;
  // только внутри пагинации (или rel=next), чтобы не листать слайдеры и галереи
  const nextRe = /^(далее|дальше|следующая( страница)?|вперёд|вперед|ещё новости|next( page)?|older( posts| entries)?|›|»|→|>)$/i;
  const pagerRe = /pagin|pager|page-numbers|nav-links|navigation|pages/i;
  const inPager = (el) => {
    for (let p = el, i = 0; p && i < 5; p = p.parentElement, i++) {
      const id = ((typeof p.className === 'string' ? p.className : '') + ' ' + (p.id || '') + ' '
        + (p.getAttribute('aria-label') || '') + ' ' + (p.getAttribute('role') || ''));
      if (pagerRe.test(id)) return true;
    }
    return false;
  };
  const realHref = (href) => href && href !== '#' && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:');
  let n = 0;
  for (const el of document.querySelectorAll('button, [role="button"], a[href], a:not([href])')) {
    el.removeAttribute('data-parser-more');
    el.removeAttribute('data-parser-more-kind');
    if (el.getAttribute('data-parser-more-done') === '1') continue;
    const label = ((el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '')
      .replace(/\\s+/g, ' ').trim());
    const cls = (typeof el.className === 'string' ? el.className : '').toString();
    const slug = (el.getAttribute('data-slug') || '').toLowerCase();
    if (skip.test(label)) continue;
    const href = el.tagName === 'A' ? (el.getAttribute('href') || '') : '';
    const looks = textRe.test(label) || classRe.test(cls) || slug === 'more'
      || el.hasAttribute('data-load-more');
    // кнопка «далее» с настоящим адресом — это ссылка: её возьмёт обход (?page=2, /page/2/)
    const next = !looks && !realHref(href) && (nextRe.test(label) || el.getAttribute('rel') === 'next')
      && (inPager(el) || el.getAttribute('rel') === 'next');
    if (!looks && !next) continue;
    if (el.tagName === 'A' && realHref(href)) {
      try {
        const u = new URL(href, location.href);
        if (u.origin !== location.origin || u.pathname !== location.pathname) continue;
      } catch (e) { continue; }
    }
    el.setAttribute('data-parser-more', '1');
    if (next) el.setAttribute('data-parser-more-kind', 'next');
    n += 1;
  }
  return n;
}"""


# сколько разных адресов видела страница за всё время: растёт и когда лента дописывается, и когда
# «Далее» меняет посты на месте (число ссылок в DOM тогда то же)
_SEEN_HREFS_JS = """() => {
  const seen = window.__ppSeenHrefs || (window.__ppSeenHrefs = new Set());
  for (const a of document.querySelectorAll('a[href]')) seen.add(a.href);
  return seen.size;
}"""


def _dom_href_count(page) -> int:
    try:
        return int(page.evaluate(_SEEN_HREFS_JS) or 0)
    except Exception:  # noqa: BLE001
        return 0


def _load_more_progress(page, store: Optional[ImageStore]) -> tuple[int, int, int]:
    saved = len(store.saved) if store is not None else 0
    return page_scroll_height(page), saved, _dom_href_count(page)


def click_load_more(
    page,
    store=None,
    *,
    on_hrefs=None,
    humanize: Optional[Humanize] = None,
    max_clicks: int = MAX_LOAD_MORE_CLICKS,
    pause_ms: int = LOAD_MORE_PAUSE_MS,
) -> int:
    """Жмёт «Показать ещё», пока растут лента, фото или ссылки.

    ``<a href="/other">`` не кликаем: это другой URL, его заберёт очередь обхода.
    """
    clicked = 0
    idle = 0
    while clicked < max_clicks:
        try:
            found = int(page.evaluate(_MARK_LOAD_MORE_JS) or 0)
        except Exception:  # noqa: BLE001
            break
        if found <= 0:
            break
        loc = page.locator("[data-parser-more='1']")
        try:
            n = loc.count()
        except Exception:  # noqa: BLE001
            break
        target = None
        for i in range(n):
            btn = loc.nth(i)
            try:
                if btn.is_visible() and not _control_disabled(btn):
                    target = btn
                    break
            except Exception:  # noqa: BLE001
                continue
        if target is None:
            break
        before = _load_more_progress(page, store)
        try:
            is_next = target.get_attribute("data-parser-more-kind", timeout=500) == "next"
        except Exception:  # noqa: BLE001
            is_next = False
        try:
            target.scroll_into_view_if_needed(timeout=1500)
        except Exception:  # noqa: BLE001
            pass
        try:
            if humanize is not None and humanize.enabled:
                if not click_locator(page, target, humanize.rng):
                    break
            else:
                guarded_click(target, timeout=2000)
        except Exception:  # noqa: BLE001
            try:
                target.evaluate("el => el.setAttribute('data-parser-more-done', '1')")
            except Exception:  # noqa: BLE001
                pass
            idle += 1
            if idle >= LOAD_MORE_IDLE_STOP:
                break
            continue
        clicked += 1
        page.wait_for_timeout(pause_ms)
        after = _load_more_progress(page, store)
        grew = any(a > b for a, b in zip(after, before, strict=False))
        if grew:
            idle = 0
            _safe_emit_hrefs(page, on_hrefs)
            if is_next:
                # посты заменились на месте: наверх — ленивые фото новой страницы подгрузятся при прокрутке
                scroller.reset(page)
                print(f"[*] «Далее»: клик {clicked}, на странице новые посты")
            else:
                print(f"[*] «Показать ещё»: клик {clicked}, лента выросла")
        else:
            try:
                target.evaluate("el => el.setAttribute('data-parser-more-done', '1')")
            except Exception:  # noqa: BLE001
                pass
            idle += 1
            if idle >= LOAD_MORE_IDLE_STOP:
                break
    if clicked:
        print(f"[*] «Показать ещё»: нажал {clicked} раз")
        activity_log("load_more", page.url, f"clicks={clicked}", level="ok")
    return clicked


def reveal_hidden_panels(page, store=None, *, pause_ms: int = REVEAL_PAUSE_MS,
                         max_clicks: int = MAX_REVEAL_CLICKS,
                         humanize: Optional[Humanize] = None) -> int:
    """Кликает вкладки (role=tab). Слайдеры — отдельно, после скролла."""
    clicked = 0
    try:
        loc = page.locator(REVEAL_TAB_SELECTOR)
        n = loc.count()
    except Exception:  # noqa: BLE001
        n = 0
    seen: set[str] = set()
    for i in range(min(n, max_clicks)):
        try:
            btn = loc.nth(i)
            if not btn.is_visible():
                continue
            label = (btn.inner_text() or btn.get_attribute("aria-label") or "").strip()
            key = label.casefold() or f"#{i}"
            if key in seen or skip_reveal_label(label):
                continue
            seen.add(key)
            try:
                btn.scroll_into_view_if_needed(timeout=1500)
            except Exception:  # noqa: BLE001
                pass
            if humanize is not None and humanize.enabled:
                if not click_locator(page, btn, humanize.rng):
                    continue
            else:
                guarded_click(btn, timeout=2000)
            clicked += 1
            print(f"[*] Вкладка «{label or i}»")
            page.wait_for_timeout(pause_ms)
        except Exception:  # noqa: BLE001 — перекрыто, detached после клика соседа
            continue
    if clicked:
        print(f"[*] Переключил вкладок: {clicked}")
        activity_log("reveal_tabs", page.url, f"count={clicked}")
    return clicked


# Рассылка/промо-окно: можно закрыть крестиком, ничего не подтверждая.
NEWSLETTER_PATTERN = r"подпиш|подпис|рассылк|newsletter|subscribe|скидк|discount|promo|акци"
MODAL_CLOSE_PATTERN = (
    r"^\s*(×|✕|✖|x|close|закрыть|закрыть окно|нет,?\s*спасибо|no,?\s*thanks|не сейчас|"
    r"not now|позже|later|skip|пропустить|dismiss)\s*$"
)

_MODALS_JS = r"""(args) => {
  const age = new RegExp(args.age, 'i');
  const news = new RegExp(args.news, 'i');
  const close = new RegExp(args.close, 'i');
  const vis = (el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 4 && r.height > 4 && s.visibility !== 'hidden' && s.display !== 'none'
      && Number(s.opacity) > 0.05;
  };
  document.querySelectorAll('[data-parser-close]').forEach((el) => el.removeAttribute('data-parser-close'));
  const result = { age: null, closed: null };
  const sel = '[role="dialog"], [aria-modal="true"], [role="alertdialog"], .modal, .popup, '
    + '[class*="newsletter" i], [id*="newsletter" i], [class*="subscribe" i], [class*="popup" i], '
    + '[class*="age-gate" i], [id*="age-gate" i], [class*="agegate" i]';
  for (const el of document.querySelectorAll(sel)) {
    if (!vis(el)) continue;
    const text = (el.innerText || '').slice(0, 2000);
    if (age.test(text)) { result.age = text.replace(/\s+/g, ' ').slice(0, 120); continue; }
    if (!news.test(text)) continue;
    // крупные фото внутри — это просмотрщик галереи, его не закрываем
    const viewer = [...el.querySelectorAll('img, video')].some((m) => {
      const r = m.getBoundingClientRect();
      return r.width > 300 && r.height > 300;
    });
    if (viewer) continue;
    for (const b of el.querySelectorAll('button, [role="button"], a, [aria-label]')) {
      const label = ((b.getAttribute('aria-label') || b.innerText || b.getAttribute('title') || '') + '')
        .replace(/\s+/g, ' ').trim();
      if (label && close.test(label) && vis(b)) {
        (b.closest('button, [role="button"], a') || b).setAttribute('data-parser-close', '1');
        result.closed = label;
        return result;
      }
    }
    result.closed = 'Escape';
    return result;
  }
  return result;
}"""


def try_accept_cookies(page, *, wait_ms: Optional[int] = None) -> Optional[str]:
    """Закрыть окно согласия (cookie / «использование ваших данных») кнопкой согласия.

    Правила (известные CMP по селектору, надпись согласия на 20+ языках в окне про cookie/данные,
    все фреймы и shadow DOM), а если не нажали и окно перекрывает экран — маленькая LLM
    (``consent_llm``, D-073). ``wait_ms`` — сколько ждать появления баннера (None — само:
    до 4 с, если на странице есть CMP). Возрастной барьер, вход, подписка, формы с
    паролем/e-mail/телефоном не трогаются никогда. Возвращает надпись нажатой кнопки или None.
    """
    try:
        return consent.accept_consent(page, wait_ms=wait_ms)
    except Exception as exc:  # noqa: BLE001 — согласие не должно ронять сбор страницы
        if is_browser_dead(exc):
            raise
        report("cookies", getattr(page, "url", ""), f"{type(exc).__name__}: {exc}")
        return None


def dismiss_modals(page) -> dict:
    """Закрыть окно рассылки/промо; возрастной барьер только записать.

    Подтверждать возраст или другие юридические заявления за человека нельзя:
    такой барьер логируется (``age_gate``), страница собирается как есть.
    """
    try:
        found = page.evaluate(
            _MODALS_JS,
            {"age": AGE_GATE_PATTERN, "news": NEWSLETTER_PATTERN, "close": MODAL_CLOSE_PATTERN},
        ) or {}
    except Exception:  # noqa: BLE001
        return {}
    url = getattr(page, "url", "")
    if found.get("age"):
        seen = getattr(page, "_parser_age_logged", False)
        if not seen:
            print("[*] Возрастной барьер — не подтверждаю (решает человек), собираю, что видно")
            activity_log("age_gate", url, str(found["age"]), level="warn")
            try:
                page._parser_age_logged = True
            except Exception:  # noqa: BLE001
                pass
    closed = found.get("closed")
    if closed:
        try:
            if closed == "Escape":
                with own_input(page):
                    page.keyboard.press("Escape")
            else:
                guarded_click(page.locator('[data-parser-close="1"]').first, timeout=1500)
            page.wait_for_timeout(300)
            print(f"[*] Закрыл всплывающее окно: «{closed}»")
            activity_log("modal_close", url, f"label={closed}")
        except Exception:  # noqa: BLE001
            found["closed"] = None
    return found


def try_dismiss_auth(page) -> int:
    """Закрыть оверлей входа (крестик / «Не сейчас»), не нажимая «Войти».

    Как cookies: часть ленты часто доступна без регистрации, если убрать модалку.
    Крестик жмём только у диалога, который похож на логин — не у просмотрщика фото.
    """
    clicked = 0
    frames = [page]
    try:
        frames.extend(page.frames)
    except Exception:  # noqa: BLE001
        pass
    for frame in frames:
        for label in AUTH_SKIP_LABELS:
            try:
                loc = frame.get_by_role("button", name=label, exact=False)
                if loc.count() == 0:
                    continue
                target = loc.first
                try:
                    if not target.is_visible():
                        continue
                except Exception:  # noqa: BLE001
                    pass
                guarded_click(target, timeout=1500)
                page.wait_for_timeout(400)
                print(f"[*] Закрыл окно входа: «{label}»")
                activity_log("auth_dismiss", page.url, f"label={label}")
                clicked += 1
                break
            except Exception:  # noqa: BLE001
                continue
        if clicked:
            break
    try:
        label = page.evaluate(_DISMISS_AUTH_CLOSE_JS)
    except Exception:  # noqa: BLE001
        label = None
    if label:
        page.wait_for_timeout(400)
        print(f"[*] Закрыл окно входа (крестик «{label}»)")
        activity_log("auth_dismiss", page.url, f"close={label}")
        clicked += 1
    return clicked


def wait_until_quiet(page, capture: NetworkImageCapture, quiet_ms: int = 2500,
                     max_ms: int = 20000) -> None:
    """Ждать, пока страница затихнет: ``quiet_ms`` без новых ответов и без запросов
    картинок в полёте (реклама и lazy-load подтягиваются не сразу).

    Считается сеть самой страницы (``capture``), а не ``store.saved``: туда же пишет
    фоновый загрузчик, и раньше каждая его загрузка сбрасывала ожидание браузера.
    Медленная картинка в полёте теперь держит ожидание (раньше его мог закончить
    случайный тихий промежуток), а пустая страница отпускается через ``quiet_ms``.
    """
    step = 100
    waited = 0
    stable_for = 0
    last = getattr(capture, "responses", None)
    if last is None:  # старый объект без счётчиков (тесты-подделки)
        last = len(capture.store.saved)
    while waited < max_ms:
        page.wait_for_timeout(step)
        waited += step
        current = getattr(capture, "responses", None)
        if current is None:
            current = len(capture.store.saved)
        busy = capture.inflight() if hasattr(capture, "inflight") else 0
        if current == last and busy == 0:
            stable_for += step
            if stable_for >= quiet_ms:
                return
        else:
            stable_for = 0
            last = current


# Атрибуты «ленивой» загрузки у img: значение — URL картинки (без srcset).
LAZY_URL_ATTRS = (
    "src", "data-src", "data-original", "data-lazy-src", "data-lazy", "data-full",
    "data-large", "data-original-src", "data-hi-res-src", "data-zoom-image",
    "data-large_image", "data-image", "data-full-src", "data-orig-file", "data-medium-file",
)
LAZY_SRCSET_ATTRS = ("srcset", "data-srcset", "data-lazy-srcset")
# у любого элемента: фон, который проставит скрипт ленивой загрузки
LAZY_BG_ATTRS = ("data-bg", "data-background", "data-background-image", "data-bg-src")

# Сбор кандидатов из DOM. Возвращает пары [url, вид]; вид нужен для статистики
# и для очереди загрузок. Разбор srcset — по алгоритму HTML: URL идёт до пробела,
# поэтому запятая внутри URL (?crop=0,0,600,400) не режет кандидата.
_DOM_CANDIDATES_JS = r"""(opts) => {
  const out = new Map();
  const base = document.baseURI || location.href;
  const abs = (v) => { try { return new URL(v, base).href; } catch (e) { return null; } };
  const push = (v, kind) => {
    if (v === null || v === undefined) return;
    v = String(v).trim();
    if (!v || /^(data|blob|javascript|about):/i.test(v)) return;
    const a = abs(v);
    if (a && /^https?:/i.test(a) && !out.has(a)) out.set(a, kind);
  };
  const isWs = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\f';
  const parseSrcset = (s) => {
    const res = [];
    s = String(s || '');
    let i = 0;
    const n = s.length;
    while (i < n) {
      while (i < n && (isWs(s[i]) || s[i] === ',')) i++;
      if (i >= n) break;
      let j = i;
      while (j < n && !isWs(s[j])) j++;
      let url = s.slice(i, j);
      let k = url.length;
      while (k > 0 && url[k - 1] === ',') k--;
      const endsCandidate = k < url.length;
      url = url.slice(0, k);
      i = j;
      let desc = '';
      if (!endsCandidate) {
        let depth = 0, d = i;
        while (d < n) {
          const c = s[d];
          if (c === '(') depth++;
          else if (c === ')') depth = Math.max(0, depth - 1);
          else if (c === ',' && depth === 0) break;
          d++;
        }
        desc = s.slice(i, d).trim();
        i = d + 1;
      }
      if (url) res.push({ url, desc });
    }
    return res;
  };
  const largest = (srcset) => {
    let best = null, bestScore = -1;
    for (const { url, desc } of parseSrcset(srcset)) {
      if (/^data:/i.test(url)) continue;
      let score = 1;
      const w = /(\d+(?:\.\d+)?)w(?![a-z])/i.exec(desc);
      const x = /(\d+(?:\.\d+)?)x(?![a-z])/i.exec(desc);
      if (w) score = parseFloat(w[1]);
      else if (x) score = parseFloat(x[1]) * 2000;
      if (score >= bestScore) { bestScore = score; best = url; }
    }
    return best;
  };
  const urlsInCss = (value) => {
    const found = [];
    const re = /url\(\s*(['"]?)(.*?)\1\s*\)/g;
    let m;
    while ((m = re.exec(value || '')) !== null) if (m[2]) found.push(m[2]);
    return found;
  };
  const fromImg = (el, kind) => {
    for (const attr of opts.srcsetAttrs) push(largest(el.getAttribute(attr)), kind + ':srcset');
    for (const attr of opts.urlAttrs) push(el.getAttribute(attr), kind);
  };
  const roots = [document];
  // открытые shadow root (веб-компоненты галерей)
  const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_ELEMENT);
  let guard = 0;
  while (walker.nextNode() && guard < opts.maxShadowScan) {
    guard++;
    if (walker.currentNode.shadowRoot) roots.push(walker.currentNode.shadowRoot);
  }
  for (const root of roots) {
    for (const el of root.querySelectorAll('img')) fromImg(el, 'img');
    for (const el of root.querySelectorAll('source')) {
      for (const attr of opts.srcsetAttrs) push(largest(el.getAttribute(attr)), 'source');
    }
    for (const el of root.querySelectorAll('video[poster]')) push(el.getAttribute('poster'), 'poster');
    for (const el of root.querySelectorAll('[style*="url("]')) {
      for (const u of urlsInCss(el.getAttribute('style'))) push(u, 'inline-bg');
    }
    for (const attr of opts.bgAttrs) {
      for (const el of root.querySelectorAll('[' + attr + ']')) push(el.getAttribute(attr), 'data-bg');
    }
  }
  for (const a of document.querySelectorAll('a[href]')) {
    const href = a.getAttribute('href') || '';
    if (/\.(jpe?g|png|webp|gif|avif|bmp|tiff?)(\?|#|$)/i.test(href)) push(href, 'href-original');
  }
  const metaSel = [
    'meta[property="og:image"]', 'meta[property="og:image:url"]', 'meta[property="og:image:secure_url"]',
    'meta[name="twitter:image"]', 'meta[name="twitter:image:src"]', 'meta[property="twitter:image"]',
    'meta[itemprop="image"]', 'link[rel="image_src"]', 'link[rel="preload"][as="image"]',
  ].join(',');
  for (const el of document.querySelectorAll(metaSel)) {
    push(el.getAttribute('content') || el.getAttribute('href'), 'meta');
  }
  // <noscript><img src>: браузер с JS этот HTML не разбирает — разбираем сами
  const parser = new DOMParser();
  for (const ns of document.querySelectorAll('noscript')) {
    const html = ns.textContent || ns.innerHTML || '';
    if (!/<img|<source/i.test(html)) continue;
    const doc = parser.parseFromString(html, 'text/html');
    for (const el of doc.querySelectorAll('img')) fromImg(el, 'noscript');
    for (const el of doc.querySelectorAll('source')) push(largest(el.getAttribute('srcset')), 'noscript');
  }
  // JSON-LD: "image" / "contentUrl" / "thumbnailUrl" — строки, массивы, {url}
  const walk = (node, depth) => {
    if (!node || depth > 6) return;
    if (Array.isArray(node)) { for (const v of node) walk(v, depth + 1); return; }
    if (typeof node !== 'object') return;
    for (const key of ['image', 'contentUrl', 'thumbnailUrl']) {
      const v = node[key];
      if (typeof v === 'string') push(v, 'jsonld');
      else if (v && typeof v === 'object' && typeof v.url === 'string') push(v.url, 'jsonld');
    }
    for (const v of Object.values(node)) if (v && typeof v === 'object') walk(v, depth + 1);
  };
  for (const sc of document.querySelectorAll('script[type="application/ld+json"]')) {
    try { walk(JSON.parse(sc.textContent || 'null'), 0); } catch (e) {}
  }
  // computed background-image: все url(), включая image-set() и несколько слоёв
  const skip = new Set(['SCRIPT', 'STYLE', 'LINK', 'META', 'HEAD', 'NOSCRIPT', 'BR', 'HR', 'SOURCE', 'TRACK']);
  const all = document.getElementsByTagName('*');
  const limit = Math.min(all.length, opts.maxBgNodes);
  for (let i = 0; i < limit; i++) {
    const el = all[i];
    if (skip.has(el.tagName)) continue;
    const bg = getComputedStyle(el).backgroundImage || '';
    if (bg && bg !== 'none') for (const u of urlsInCss(bg)) push(u, 'css-bg');
  }
  return [...out.entries()];
}"""


def collect_dom_candidates(page) -> list[tuple[str, str]]:
    """Все URL картинок из DOM: ``[(url, вид)]``, без дублей, абсолютные http(s)."""
    raw = page.evaluate(
        _DOM_CANDIDATES_JS,
        {
            "urlAttrs": list(LAZY_URL_ATTRS),
            "srcsetAttrs": list(LAZY_SRCSET_ATTRS),
            "bgAttrs": list(LAZY_BG_ATTRS),
            "maxBgNodes": MAX_BG_STYLE_NODES,
            "maxShadowScan": 20000,
        },
    )
    return [(str(url), str(kind)) for url, kind in (raw or [])]


def collect_dom_image_meta(page) -> dict[str, dict[str, Any]]:
    """URL картинки → alt/title/подпись и контекст со страницы (для метаданных датасета).

    Ключи — все варианты одной картинки (``currentSrc``, ``src``, каждый URL из
    ``srcset`` и ``<picture><source>``): сохраняется обычно самый крупный, а не тот,
    что показан. Подпись — ``<figcaption>``; если её нет — текст ссылки/карточки
    вокруг картинки (на новостных сайтах это заголовок). Откуда взята — в контексте.
    """
    try:
        raw = page.evaluate(
            """() => {
              const abs = (v) => { try { return new URL(v, location.href).href; } catch (e) { return null; } };
              const fromSrcset = (v) => (v || '').split(',').map((p) => p.trim().split(/\\s+/)[0]).filter(Boolean);
              const clean = (t, n) => (t || '').replace(/\\s+/g, ' ').trim().slice(0, n);
              const out = {};
              for (const el of document.querySelectorAll('img')) {
                const urls = new Set();
                for (const v of [el.currentSrc, el.getAttribute('src'), ...fromSrcset(el.getAttribute('srcset'))]) {
                  const u = v && abs(v);
                  if (u && !u.startsWith('data:')) urls.add(u);
                }
                const picture = el.closest('picture');
                if (picture) for (const s of picture.querySelectorAll('source[srcset]'))
                  for (const v of fromSrcset(s.getAttribute('srcset'))) { const u = abs(v); if (u) urls.add(u); }
                if (!urls.size) continue;
                const alt = clean(el.getAttribute('alt'), 500);
                const title = clean(el.getAttribute('title'), 500);
                const figure = el.closest('figure');
                let caption = figure ? clean(figure.querySelector('figcaption')?.innerText, 1000) : '';
                let source = caption ? 'figcaption' : '';
                const link = el.closest('a[href]');
                const card = link || el.closest('article, li, [class*="card"], [class*="teaser"]');
                const cardText = card ? clean(card.innerText, 300) : '';
                if (!caption && cardText && cardText !== alt) { caption = cardText; source = 'card_text'; }
                const context = {
                  caption_source: source || null,
                  link: link ? abs(link.getAttribute('href')) : null,
                  shown_px: el.clientWidth && el.clientHeight ? [el.clientWidth, el.clientHeight] : null,
                  natural_px: el.naturalWidth ? [el.naturalWidth, el.naturalHeight] : null,
                  srcset_variants: urls.size > 1 ? urls.size : null,
                  loading: el.getAttribute('loading') || null,
                };
                if (!alt && !title && !caption && !context.link) continue;
                for (const u of urls) out[u] = {alt, title, caption, context};
              }
              return out;
            }"""
        )
        return raw or {}
    except Exception:  # noqa: BLE001
        return {}


RESIZE_QUERY_KEYS = {
    "w", "h", "width", "height", "resize", "fit", "quality", "q",
    "maxwidth", "maxheight", "size", "dpr", "crop", "format",
}


# хост миниатюр → хост полноразмерных оригиналов (известные CDN)
ORIGINAL_HOSTS = {"thumb.wikimedia.org": "upload.wikimedia.org"}


def upgrade_candidates(urls: list[str]) -> list[str]:
    """Heuristics for a bigger original: drop resize path segments and query params."""
    extra: list[str] = []
    for url in urls:
        extra.append(url)
        cleaned = re.sub(r"/resize/\d+x\d*/", "/", url, flags=re.I)
        cleaned = re.sub(r"/\d{2,4}x\d{2,4}/", "/", cleaned)
        cleaned = re.sub(r"[-_](\d{2,4}x\d{2,4})(?=\.[a-z]{3,4})", "", cleaned, flags=re.I)
        cleaned = re.sub(r"[-_](thumb|small|preview|mini|low)(?=\.[a-z]{3,4})", "", cleaned, flags=re.I)
        if "/thumb/" in cleaned:
            base, _, rest = cleaned.partition("/thumb/")
            parts = rest.split("/")
            if len(parts) >= 3:
                # MediaWiki: …/thumb/a/ab/Имя.jpg/500px-Имя.jpg → …/a/ab/Имя.jpg
                original = base + "/" + "/".join(parts[:-1])
                # Wikimedia отдаёт миниатюры с thumb.wikimedia.org, а оригиналы — только
                # с upload.wikimedia.org (thumb.* на путь оригинала отвечает HTML)
                for thumb_host, upload_host in ORIGINAL_HOSTS.items():
                    original = original.replace(f"//{thumb_host}/", f"//{upload_host}/", 1)
                extra.append(original)
        if cleaned != url:
            extra.append(cleaned)
        parsed = urlparse(url)
        if parsed.query:
            qs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                  if k.lower() not in RESIZE_QUERY_KEYS]
            stripped = urlunparse(parsed._replace(query=urlencode(qs)))
            if stripped != url:
                extra.append(stripped)
    seen: set[str] = set()
    out: list[str] = []
    for u in extra:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _enqueue_videos(page, capture: NetworkImageCapture, downloader, page_url: str,
                    run_id: Optional[int]) -> int:
    """Режим video_mode=frames: прямые файлы видео страницы — в фоновую очередь."""
    from .videos import VIDEO_CANDIDATES_JS

    try:
        found = set(page.evaluate(VIDEO_CANDIDATES_JS) or [])
    except Exception:  # noqa: BLE001
        found = set()
    found |= {u for u in getattr(capture, "video_urls", set()) if not u.startswith(("blob:", "data:"))}
    found = {u for u in found if not u.lower().split("?", 1)[0].endswith((".m3u8", ".mpd"))}
    if not found:
        return 0
    added = downloader.enqueue([(u, "video") for u in sorted(found)], page_url=page_url, run_id=run_id)
    print(f"[*] Видео на странице: {len(found)}, в очередь загрузок новых: {added} "
          "(кадры с лицами вынет анализ)")
    activity_log("video_queued", page_url, f"found={len(found)} added={added}")
    return added


# Догрузка кандидатов самим браузером в текущей вкладке: new Image() с пулом.
# Сеть браузера (его TLS, HTTP/2, cookies) — защиты вроде Akamai, которые «вешают»
# не-браузерные клиенты, её пропускают. Тело ловит NetworkImageCapture.
_LOAD_IN_PAGE_JS = """
async ({urls, ms, parallel}) => {
  const out = {};
  let next = 0;
  const one = (u) => new Promise((resolve) => {
    const img = new Image();
    let done = false;
    const finish = (result) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      img.onload = img.onerror = null;
      img.removeAttribute('src');  // отпустить память и оборвать незавершённую загрузку
      out[u] = result;
      resolve();
    };
    const timer = setTimeout(() => finish('timeout'), ms);
    img.onload = () => finish('load');
    img.onerror = () => finish('error');
    img.src = u;
  });
  const worker = async () => {
    while (next < urls.length) {
      const u = urls[next++];
      await one(u);
    }
  };
  await Promise.all(Array.from({length: Math.min(parallel, urls.length)}, worker));
  return out;
}
"""

IN_PAGE_PARALLEL = 16
IN_PAGE_CHUNK = 48
IN_PAGE_PER_IMAGE_MS = 30000


def load_in_page(page, capture: NetworkImageCapture, urls: list[str], *,
                 per_image_ms: int = IN_PAGE_PER_IMAGE_MS,
                 parallel: int = IN_PAGE_PARALLEL) -> list[str]:
    """Докачать кандидатов браузером в этой же вкладке. Вернуть то, что не вышло.

    До ``per_image_ms`` на картинку, ``parallel`` одновременно; готовая сразу
    уступает место следующей. Отдаются фоновому загрузчику только оборванные по
    времени и не пойманные перехватом; ``error`` (404, HTML вместо картинки) — нет.
    Порция целиком без единой картинки — сайт браузеру не отдаёт, дальше не ждём.
    """
    leftovers: list[str] = []
    loaded_urls: list[str] = []
    total = len(urls)
    loaded = failed = 0
    started = time.monotonic()
    for start in range(0, total, IN_PAGE_CHUNK):
        chunk = urls[start:start + IN_PAGE_CHUNK]
        try:
            result = page.evaluate(_LOAD_IN_PAGE_JS,
                                   {"urls": chunk, "ms": per_image_ms, "parallel": parallel}) or {}
        except Exception as exc:  # noqa: BLE001 — вкладка ушла: остаток — загрузчику
            if is_browser_dead(exc):
                raise
            leftovers.extend(urls[start:])
            break
        loaded_urls.extend(u for u in chunk if result.get(u) == "load")
        ok = sum(1 for u in chunk if result.get(u) == "load")
        loaded += ok
        failed += sum(1 for u in chunk if result.get(u) == "error")
        leftovers.extend(u for u in chunk if result.get(u) not in ("load", "error"))
        done = min(start + len(chunk), total)
        print(f"[*] Браузер докачивает: {done}/{total} (есть {loaded}, нет {failed}, "
              f"не успели {len(leftovers)}) · {time.monotonic() - started:.0f} с", flush=True)
        if ok == 0 and len(chunk) >= 4 and all(result.get(u) == "timeout" for u in chunk):
            print("[!] Сайт не отдаёт картинки браузеру — остаток фоновому загрузчику")
            leftovers.extend(urls[start + len(chunk):])
            break
    # ответы приходят событиями: дать перехвату дописать тела
    wait_until_quiet(page, capture, quiet_ms=500, max_ms=5000)
    # загрузилось, но перехват не сохранил (тело вытеснено из буфера браузера) — загрузчику
    leftovers.extend(u for u in loaded_urls if u not in capture.seen_urls)
    return list(dict.fromkeys(leftovers))


def fetch_hires_candidates(page, urls: list[str], store: ImageStore, page_url: str,
                           timeout_ms: int = 20000) -> int:
    """Догрузить кандидатов из srcset тем же контекстом (те же cookies).

    Неудачи не пишем в БД: это спекулятивные URL, которых на сайте могло не быть.
    Реальные 4xx со страницы фиксирует NetworkImageCapture. Каждый ответ
    освобождается (``dispose``): иначе тела копятся в памяти драйвера весь прогон.
    Тело больше лимита хранилища не читается вовсе (смотрим Content-Length).
    """
    saved = 0
    request = page.context.request
    referer = quote(page_url, safe=":/?&=#%+,;@!$'()*~")
    limit = getattr(store, "max_bytes", 0) or 0
    for url in urls[:MAX_HIRES_CANDIDATES]:
        response = None
        try:
            response = request.get(url, timeout=timeout_ms, headers={"referer": referer})
            headers = response.headers or {}
            content_type = headers.get("content-type", "")
            if not response.ok or not is_image(url, content_type):
                continue
            try:
                declared = int(headers.get("content-length") or 0)
            except ValueError:
                declared = 0
            if limit and declared > limit:
                continue
            if store.add(
                body=response.body(), url=url, page_url=page_url,
                content_type=content_type, status=response.status,
                etag=headers.get("etag"), last_modified=headers.get("last-modified"),
            ):
                saved += 1
        except Exception as exc:  # noqa: BLE001 — таймаут, не картинка
            if is_browser_dead(exc) or getattr(store, "fatal_error", None) is not None:
                raise
            continue
        finally:
            if response is not None:
                try:
                    response.dispose()
                except Exception:  # noqa: BLE001
                    pass
    return saved


def _run_capture_on_page(page, url: str, store: ImageStore, capture: NetworkImageCapture,
                         **kwargs):
    """Разобрать одну страницу. Смерть браузера/вкладки → ``BrowserCrashed``.

    Внешние вердикты страницы (HTTP 4xx/5xx документа, капча) выходят как
    ``PageOutcome``; фатальная ошибка записи — как ``StorageFatal``.
    """
    try:
        page = _capture_page(page, url, store, capture, **kwargs)
    except (HttpErrorPage, CaptchaBlocked):
        raise
    except Exception as exc:
        if store.fatal_error is not None:
            raise store.fatal_error from exc
        if is_browser_dead(exc):
            raise BrowserCrashed(f"{type(exc).__name__}: {exc}"[:300]) from exc
        raise
    if store.fatal_error is not None:
        raise store.fatal_error
    return page


def _check_document(page, response, *, captcha_assist: bool = False,
                    captcha_timeout: Optional[int] = 300, headed: bool = True) -> None:
    """HTTP-статус документа и капча сразу после перехода.

    403/429/503 со страницей-заглушкой антибота — это капча, а не «нет страницы».
    Есть окно и человек — сбор ждёт, пока он пройдёт капчу, и продолжает ту же
    страницу (раньше капча при открытии сразу откладывала страницу).
    """
    status = getattr(response, "status", None) if response is not None else None
    if status is None or status < 400:
        return
    reason, blocking = page_captcha_verdict(page)
    if reason and (blocking or status in (403, 429, 503)) and captcha_assist:
        handle_if_captcha(page, enabled=True, timeout_seconds=captcha_timeout, headed=headed)
        still, _ = page_captcha_verdict(page)
        if not still:
            print("[+] Капча пройдена — продолжаю эту страницу")
            return
    try:
        final_url = page.url
    except Exception:  # noqa: BLE001
        final_url = None
    if reason and (blocking or status in (403, 429, 503)):
        raise CaptchaBlocked(f"капча/антибот: {reason} (HTTP {status})",
                             http_status=status, final_url=final_url, strong=True)
    headers = {}
    try:
        headers = response.headers or {}
    except Exception:  # noqa: BLE001
        pass
    raise HttpErrorPage(status, retry_after=parse_retry_after(headers.get("retry-after")),
                        final_url=final_url)


def _capture_page(
    page,
    url: str,
    store: ImageStore,
    capture: NetworkImageCapture,
    *,
    scroll: bool,
    scroll_passes: int,
    settle_ms: int,
    wait_ms: int,
    quiet_ms: int,
    timeout_ms: int,
    pause_after_load: bool,
    idle_rounds: int,
    max_scrolls: int,
    max_seconds: int,
    max_images: int,
    attach: bool = True,
    reveal_tabs: bool = True,
    captcha_assist: bool = True,
    captcha_timeout: Optional[int] = 300,
    headed: bool = True,
    humanize: bool = True,
    on_hrefs: Optional[Callable[[Sequence[str]], None]] = None,
    new_tab: bool = False,
    on_page: Optional[Callable] = None,
    confirm_extend: Optional[ConfirmExtend] = None,
    downloader=None,
    video_mode: str = "ignore",
):
    print(f"[*] Открываю: {url}")
    activity_log("page_open", url)
    response = None
    from . import tabs_pace

    timing = tabs_pace.begin_page()  # скорость загрузки — для подбора числа вкладок (D-101)
    try:
        if new_tab:
            page = open_url_in_new_tab(
                page,
                url,
                timeout_ms=timeout_ms,
                on_created=capture.attach if attach else None,
            )
            response = getattr(page, "_parser_nav_response", None)
        else:
            if attach:
                capture.attach(page)
            # вперёд не выводим (D-087): окно сбора не всплывает поверх других программ
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as e:  # noqa: BLE001
        timing.timeout = tabs_pace.is_timeout(e)
        report(
            "page_open",
            url,
            f"{type(e).__name__}: {e}; вкладка={getattr(page, 'url', '')}",
        )
        raise
    tabs_pace.mark("opened")
    if on_page is not None:
        on_page(page)
    _check_document(page, response, captcha_assist=captcha_assist,
                    captcha_timeout=captcha_timeout, headed=headed)
    print(f"[*] Загружено: {page.url}")
    activity_log("page_loaded", page.url, f"requested={url}", level="ok")
    if headed:
        _show_parser_cursor(page)

    def grab_title() -> None:
        try:
            title = (page.title() or "").strip() or None
        except Exception:  # noqa: BLE001
            return
        if not title:
            return
        store.set_page_title(title, page_url=url)
        try:
            current = page.url
        except Exception:  # noqa: BLE001
            current = ""
        if current and current != url:
            store.set_page_title(title, page_url=current)

    grab_title()
    try:
        page.wait_for_load_state("load", timeout=timeout_ms)
        tabs_pace.mark("load")  # всё загружено: картинки, стили, скрипты
    except Exception:  # noqa: BLE001
        pass
    grab_title()
    try:
        page.wait_for_load_state("networkidle", timeout=15000)
        tabs_pace.mark("idle")
    except Exception:  # noqa: BLE001
        pass
    tabs_pace.read_nav_timing(page)
    grab_title()
    # баннер согласия: ждём его появления (до 4 с, если на странице есть CMP)
    try_accept_cookies(page)
    if not pause_after_load:
        try_dismiss_auth(page)
        dismiss_modals(page)
    motion = from_flag(humanize)
    handle_if_captcha(
        page,
        enabled=captcha_assist,
        timeout_seconds=captcha_timeout,
        headed=headed,
    )
    # капча так и осталась (человек не прошёл / автономный режим) — не собираем
    # картинки заглушки и не помечаем страницу parsed: ссылка получит captcha
    reason, blocking = page_captcha_verdict(page)
    if blocking:
        from .captcha.detect import is_strong_signal_on_page

        raise CaptchaBlocked(f"капча/антибот: {reason}", final_url=page.url,
                             strong=is_strong_signal_on_page(page))

    _safe_emit_hrefs(page, on_hrefs)

    if pause_after_load:
        print("[!] Пауза: залогиньтесь / примите cookies / пройдите капчу в окне браузера.")
        print("[!] Затем нажмите Enter в этом терминале, чтобы продолжить сбор…")
        with user_control(page, "пауза после загрузки"):
            try:
                with pause_keys():
                    input()
            except EOFError:
                print("[!] Enter недоступен (нет TTY) — жду 60 с")
                page.wait_for_timeout(60000)
        handle_if_captcha(
            page,
            enabled=captcha_assist,
            timeout_seconds=captcha_timeout,
            headed=headed,
        )
        try_accept_cookies(page, wait_ms=0)
        try_dismiss_auth(page)
        _safe_emit_hrefs(page, on_hrefs)

    # дальше — «помогающие» клики: страницу не покидаем (ссылки не открываются, а
    # если документ всё же сменился — возврат; см. stay.py)
    stay = StayOnPage(page, url, capture=capture, on_hrefs=on_hrefs)
    stay.install()

    if reveal_tabs:
        advance_social_slides(page, store)
        reveal_hidden_panels(page, store=store, humanize=motion)
        stay.check()
        _safe_emit_hrefs(page, on_hrefs)

    if settle_ms > 0:
        print(f"[*] Даю странице догрузиться {settle_ms} ms …")
        page.wait_for_timeout(settle_ms)
        grab_title()
        try_accept_cookies(page, wait_ms=0)
        try_dismiss_auth(page)
        if reveal_tabs and stay.interactions_allowed:
            advance_carousels(page, store, humanize=motion)
            stay.check()
        _safe_emit_hrefs(page, on_hrefs)

    if scroll:
        def page_shape() -> tuple[int, int, int]:
            try:
                return int(page_scroll_height(page)), int(page.evaluate("document.images.length")), len(store.saved)
            except Exception:  # noqa: BLE001
                return (-1, -1, len(store.saved))

        from . import feeds

        feed_db = store.images.db if getattr(store, "images", None) is not None else None
        feed_report: dict[str, Any] = {}
        feed_scrolls, feed_saved0 = 0, len(store.saved)
        known_stop = feeds.known_stop_for(feed_db, url)
        for i in range(1, max(1, scroll_passes) + 1):
            print(f"[*] Скролл, проход {i}/{scroll_passes} …")
            done_scrolls, limited = adaptive_scroll(
                page, capture, store,
                idle_rounds=idle_rounds,
                max_scrolls=max_scrolls,
                max_seconds=max_seconds,
                max_images=max_images,
                reveal_carousels=reveal_tabs,
                on_hrefs=on_hrefs,
                humanize=motion,
                confirm_extend=confirm_extend,
                stay=stay,
                known_stop=known_stop,
                report=feed_report,
            )
            feed_scrolls += done_scrolls
            if feed_report.get("reason") == "known":
                feeds.record(feed_db, url, feed_report, scrolls=feed_scrolls,
                             new_images=len(store.saved) - feed_saved0)
                break  # дальше уже собрано — второй проход не нужен
            shape_scrolled = page_shape()
            if stay.check():
                continue  # вернулись на страницу — следующий проход прокрутки
            # слайдеры часто ниже первого экрана и оживают только после скролла
            if reveal_tabs and stay.interactions_allowed:
                advance_carousels(page, store, humanize=motion)
            if stay.interactions_allowed:
                click_load_more(page, store, on_hrefs=on_hrefs, humanize=motion)
            stay.check()
            wait_until_quiet(page, capture, quiet_ms=quiet_ms)
            _safe_emit_hrefs(page, on_hrefs)
            if limited or i == scroll_passes or page_shape() == shape_scrolled:
                feeds.record(feed_db, url, feed_report, scrolls=feed_scrolls,
                             new_images=len(store.saved) - feed_saved0)
            if limited:
                break
            if i < scroll_passes and page_shape() == shape_scrolled:
                # после прокрутки ничего не догрузилось (высота, картинки, сохранённое) — второй проход
                # прошёл бы по тому же самому (D-083: тратило время)
                print("[*] Скролл: повторный проход не нужен — после прокрутки ничего не догрузилось")
                break
    else:
        if reveal_tabs and stay.interactions_allowed:
            advance_carousels(page, store)
        if stay.interactions_allowed:
            click_load_more(page, store, on_hrefs=on_hrefs, humanize=motion)
        stay.check()
        _safe_emit_hrefs(page, on_hrefs)

    if wait_ms > 0:
        print(f"[*] Пауза {wait_ms} ms …")
        page.wait_for_timeout(wait_ms)
    wait_until_quiet(page, capture, quiet_ms=quiet_ms)
    stay.check()
    _safe_emit_hrefs(page, on_hrefs)
    print(f"[*] После загрузки страницы собрано: {len(store.saved)}")
    activity_log(
        "page_done",
        page.url,
        f"saved={len(store.saved)} requested={url}",
        level="ok",
    )

    tabs_pace.mark("scrolled")  # итог страницы (F16): прокрутка и подписи кончились
    dom_meta = collect_dom_image_meta(page)
    if dom_meta:
        updated = store.apply_dom_meta(dom_meta, page_url=page.url)
        print(f"[*] Подписей (alt/title/caption) записано в БД: {updated}")

    print("[*] Ищу максимальные варианты (srcset / без resize-параметров) …")
    try:
        dom_candidates = collect_dom_candidates(page)
    except Exception as e:  # noqa: BLE001 — DOM уже разобран, картинки собраны
        if is_browser_dead(e):
            raise
        report("srcset", url, f"{type(e).__name__}: {e}")
        dom_candidates = []
    raw_candidates = [u for u, _kind in dom_candidates]
    candidates = [u for u in upgrade_candidates(raw_candidates) if u not in capture.seen_urls]
    tabs_pace.mark("candidates")
    if downloader is not None:
        candidates = candidates[:MAX_QUEUED_CANDIDATES]
        try:
            # уже скачанное/отбракованное раньше (значки и логотипы оформления сайта
            # повторяются на каждой странице) — ни браузер, ни фон заново не грузят
            seen_before = downloader.repo.known(candidates)
        except Exception:  # noqa: BLE001 — проверка не обязательна для сбора
            seen_before = set()
        if seen_before:
            candidates = [u for u in candidates if u not in seen_before]
            print(f"[*] Уже известны базе, не докачиваю: {len(seen_before)}")
        if candidates:
            # сначала сам браузер, в этой же вкладке и параллельно: его сеть пропускают
            # защиты, которые «вешают» не-браузерные клиенты; остаток — фоновому HTTP-пулу
            print(f"[*] Докачиваю найденное в DOM в браузере: {len(candidates)} "
                  f"(до {IN_PAGE_PER_IMAGE_MS // 1000} с на фото, {IN_PAGE_PARALLEL} одновременно)")
            candidates = load_in_page(page, capture, candidates)
        kinds = dict(dom_candidates)
        pairs = [(u, kinds.get(u, "speculative")) for u in candidates]
        try:
            cookies = page.context.cookies()
        except Exception:  # noqa: BLE001
            cookies = []
        added = downloader.enqueue(pairs, page_url=url, run_id=store.run_no, cookies=cookies)
        if pairs:
            print(f"[*] Фоновому загрузчику: {added} новых из {len(pairs)} не докачанных браузером")
        if video_mode == "frames":
            _enqueue_videos(page, capture, downloader, url, store.run_no)
        if added:
            activity_log("hires_queued", url, f"added={added} candidates={len(pairs)}")
    else:
        if len(candidates) > MAX_HIRES_CANDIDATES:
            print(f"[*] Кандидатов {len(candidates)}, беру первые {MAX_HIRES_CANDIDATES}")
            candidates = candidates[:MAX_HIRES_CANDIDATES]
        print(f"[*] Кандидатов на догрузку: {len(candidates)}")
        extra = fetch_hires_candidates(page, candidates, store, url)
        print(f"[*] Догружено крупных версий: {extra}")
        if extra:
            activity_log("hires", url, f"extra={extra} candidates={len(candidates)}")
    tabs_pace.mark("drained")
    wait_until_quiet(page, capture, quiet_ms=quiet_ms)
    _safe_emit_hrefs(page, on_hrefs)
    return page


def collect_site_links(page) -> list[str]:
    """href со страницы. ``a.href`` уже разрешён браузером относительно
    конечного URL (после редиректов) и ``<base href>``; фильтр — в crawl.is_followable."""
    try:
        raw = page.evaluate(
            """() => {
              const out = [];
              for (const a of document.querySelectorAll('a[href]')) {
                const href = a.href || a.getAttribute('href');
                if (href) out.push(href);
              }
              return out;
            }"""
        )
        return list(raw or [])
    except Exception:  # noqa: BLE001
        return []


# Прерванные сессии Playwright этого процесса. Держим ссылки до выхода: иначе сборщик
# мусора в случайный момент «доделает» их greenlet (GreenletExit), и тот снимет
# пометку цикла уже у новой сессии — «loop … is not the running loop».
_ABANDONED_SESSIONS: list = []


def _clear_asyncio_marks():
    """Снять с потока пометки «цикл работает» и «задача выполняется». → (цикл, задача) или (None, None).

    С Python 3.14 обе пометки живут в состоянии потока, а не у цикла: задача
    прерванного запуска (``Connection.run_as_sync``) остаётся «текущей», и новый
    цикл падает «Cannot enter into task … while another task … is being executed».
    """
    from asyncio import events, tasks

    stale = events._get_running_loop()  # noqa: SLF001
    probe = stale if stale is not None else object()
    swap = getattr(tasks, "_swap_current_task", None)  # 3.12+
    stale_task = None
    try:
        if swap is not None:
            if stale is None:
                events._set_running_loop(probe)  # noqa: SLF001 — снять задачу можно только «изнутри» цикла
            try:
                stale_task = swap(probe, None)
            except (KeyError, RuntimeError):  # до 3.14 задачи хранятся по циклу — пустой цикл без задачи
                stale_task = None
    finally:
        events._set_running_loop(None)  # noqa: SLF001 — единственный способ снять пометку
    return stale, stale_task


def _stop_abandoned_drivers() -> None:
    """Драйвер Playwright (node) прерванной сессии без цикла сам не закроется — гасим."""
    for manager in _ABANDONED_SESSIONS:
        proc = getattr(getattr(getattr(manager, "_connection", None), "_transport", None), "_proc", None)
        try:
            if proc is not None and proc.returncode is None:
                proc.kill()
        except Exception:  # noqa: BLE001
            pass


def recover_after_interrupted_playwright() -> bool:
    """Убрать следы прерванного Playwright в этом процессе. True — было что убирать.

    Sync API Playwright крутит свой asyncio-цикл в отдельном greenlet. Ctrl+C,
    пришедший внутрь этого цикла (запуск/закрытие браузера), оставляет поток
    помеченным «цикл работает» (а с Python 3.14 — ещё и «задача выполняется»).
    Следующий ``sync_playwright()`` либо цепляется к мёртвому циклу
    (``'PlaywrightContextManager' … '_playwright'``), либо отказывается: «Sync API
    inside the asyncio loop», либо его задачи не стартуют: «Cannot enter into
    task …». В синхронном коде своего цикла у нас нет — значит, пометки чужие:
    снимаем их и добиваем осиротевшие Chromium и драйвер этого процесса. Так меню
    и перезапуск браузера живут дальше.
    """
    stale, stale_task = _clear_asyncio_marks()
    if stale is None and stale_task is None:
        return False
    try:
        if stale is not None and not stale.is_running():
            stale.close()
    except Exception:  # noqa: BLE001
        pass
    _stop_abandoned_drivers()
    try:
        from .watchdog import kill_browser_processes

        killed = kill_browser_processes()
    except Exception:  # noqa: BLE001
        killed = 0
    print(f"[*] Браузер прошлого запуска был прерван — состояние сброшено"
          f"{f', добил процессов Chromium: {killed}' if killed else ''}")
    activity_log("playwright_recovered", "browser", f"killed={killed}", level="warn")
    return True


@contextmanager
def browser_session(
    *,
    headed: bool = True,
    slow_mo: int = 0,
    device_scale_factor: float = 2.0,
    channel: str = "chromium",
    user_data_dir: str = "",
    profile_directory: str = "Default",
    cdp_url: str = "",
    cdp_file: str = "",
    remote_debugging: bool = False,
) -> Iterator:
    """Один браузер на весь обход: следующая ссылка — новая вкладка, старая закрывается.

    ``cdp_file`` — режим «вкладки» (D-079): не свой браузер, а вкладка в общем браузере
    координатора (адрес — в этом файле). ``remote_debugging`` — так запускает общий браузер
    сам координатор: отладочный порт на 127.0.0.1, сигналы терминала драйвер не обрабатывает
    (браузер закрывает координатор, когда вкладки дособерут свои страницы).
    """
    from playwright.sync_api import sync_playwright

    from .hostenv import effective_headed

    headed = effective_headed(headed)  # сервер без экрана — сам headless (D-068)
    recover_after_interrupted_playwright()
    try:
        with _playwright_session(sync_playwright) as p:
            if cdp_file:
                yield from _shared_tab_body(p, cdp_file=cdp_file, headed=headed, channel=channel)
                return
            yield from _browser_session_body(
                p, headed=headed, slow_mo=slow_mo, device_scale_factor=device_scale_factor,
                channel=channel, user_data_dir=user_data_dir,
                profile_directory=profile_directory, cdp_url=cdp_url,
                remote_debugging=remote_debugging,
            )
    finally:
        # прервали посреди запуска/закрытия (Ctrl+C) — следующий запуск в этом же
        # процессе (меню, перезапуск браузера) не должен об это споткнуться
        recover_after_interrupted_playwright()


def _shared_tab_body(p, *, cdp_file: str, headed: bool, channel: str):
    """Режим «вкладки»: своя вкладка в общем браузере координатора (D-079)."""
    from .shared_browser import _COORDINATOR, SharedTabs, captcha_front_path, wait_endpoint

    if _COORDINATOR["pid"] is None:
        _COORDINATOR["pid"] = os.getppid()  # первое подключение: родитель — координатор
    seen: dict[str, str] = {}

    def connect(endpoint: str):
        browser = p.chromium.connect_over_cdp(endpoint, timeout=15000)
        seen["endpoint"] = endpoint
        return browser

    browser = wait_endpoint(cdp_file, connect=connect, parent_pid=_COORDINATOR["pid"])
    shared = None
    try:
        context = browser.contexts[0] if browser.contexts else browser.new_context()
        shared = SharedTabs(browser, context, seen["endpoint"])
        context._parser_shared = shared
        install_popup_guard(context)
        if headed:
            _prepare_headed_context(context)
        else:
            _prepare_stealth_context(context)
        if shared.close_stale():
            print("[*] Закрыл свои вкладки прошлого подключения")
        page = shared.new_tab()
        if headed:
            _show_parser_cursor(page)
        bind_session(playwright=p, headed=headed, channel=channel, front_lock=captcha_front_path())
        print(f"[*] Вкладка в общем браузере ({seen['endpoint']}), headed={headed}")
        yield page
    finally:
        unbind_session()
        if shared is not None:
            shared.close_all()
        try:
            browser.close()  # подключение по CDP: только отключиться — браузер и вкладки соседей живут
        except Exception:  # noqa: BLE001
            pass


CLOSE_DEADLINE = 10.0  # с: дольше закрытие браузера не ждём


def _close_deadline(seconds: float = CLOSE_DEADLINE):
    """Таймер на закрытие сессии: не успели — SIGKILL своим браузерам и драйверу Playwright."""
    import threading

    def force() -> None:
        from .watchdog import kill_browser_processes, kill_own_driver

        killed = kill_browser_processes() + kill_own_driver()
        if killed:
            print(f"[!] Браузер не закрылся за {seconds:.0f} с — процессы браузера завершены принудительно ({killed})",
                  flush=True)

    timer = threading.Timer(seconds, force)
    timer.daemon = True
    timer.start()
    return timer


@contextmanager
def _playwright_session(factory):
    manager = factory()
    try:
        playwright = manager.__enter__()
    except BaseException:
        _ABANDONED_SESSIONS.append(manager)
        recover_after_interrupted_playwright()
        raise
    closed = False
    try:
        yield playwright
    finally:
        try:
            manager.__exit__(None, None, None)
            closed = True
        except Exception as exc:  # noqa: BLE001 — закрытие не должно маскировать причину
            report("playwright_stop", "browser", f"{type(exc).__name__}: {exc}")
        finally:
            if not closed:  # второй Ctrl+C посреди закрытия — сессия брошена
                _ABANDONED_SESSIONS.append(manager)


def _browser_session_body(
    p,
    *,
    headed: bool,
    slow_mo: int,
    device_scale_factor: float,
    channel: str,
    user_data_dir: str,
    profile_directory: str,
    cdp_url: str,
    remote_debugging: bool = False,
):
    from .browser_guard import ensure_guard

    if True:
        browser = None
        context = None
        page = None
        close_context = False
        close_browser = False
        close_page = False
        try:
            if cdp_url:
                print(f"[*] Подключаюсь к Chrome по CDP: {cdp_url}")
                browser = p.chromium.connect_over_cdp(cdp_url)
                context = browser.contexts[0] if browser.contexts else browser.new_context()
                install_popup_guard(context)
                page = owned_new_page(context)
                close_page = True
                print("[*] CDP: headed=как у вас, dpr контекста может отличаться")
                _prepare_headed_context(context, page)
                bind_session(playwright=p, headed=True, channel=channel)
                yield page
                return

            launch_args: list[str] = []
            if user_data_dir and profile_directory and profile_directory != "Default":
                launch_args.append(f"--profile-directory={profile_directory}")

            common: dict = {"locale": "ru-RU", "slow_mo": slow_mo if headed else 0}
            if headed:
                common["no_viewport"] = True
                launch_args.append("--start-maximized")
            else:
                common["viewport"] = DEFAULT_VIEWPORT
                common["device_scale_factor"] = device_scale_factor
                common["user_agent"] = desktop_chrome_user_agent()
                launch_args.append("--disable-blink-features=AutomationControlled")

            if user_data_dir:
                print(
                    f"[*] Канал={channel or 'chromium'}, профиль={user_data_dir} "
                    f"({profile_directory}), headed={headed}, dpr={device_scale_factor}"
                )
                is_system_profile = os.path.abspath(user_data_dir) == os.path.abspath(
                    system_chrome_user_data_dir()
                )
                if os.path.abspath(user_data_dir) == os.path.abspath(parser_profile_dir()):
                    print(
                        "[*] Логины и сохранённые пароли остаются в этом профиле; "
                        "обычный Chrome закрывать не нужно"
                    )
                if is_system_profile and system_chrome_is_running():
                    raise RuntimeError(
                        "Google Chrome сейчас запущен, а вы просите его системный профиль.\n"
                        "Закройте Chrome полностью (Cmd+Q) или используйте отдельный профиль "
                        "парсера: --user-data-dir без значения."
                    )
                os.makedirs(user_data_dir, exist_ok=True)
                context_kwargs = {
                    **common,
                    "headless": not headed,
                    "args": launch_args,
                    "chromium_sandbox": sandbox_for(channel or "chromium"),
                    "ignore_default_args": ["--enable-automation"],
                }
                if channel and channel != "chromium":
                    context_kwargs["channel"] = channel
                if remote_debugging:
                    # общий браузер вкладок: воркеры подключатся по CDP; порт выбирает Chromium
                    launch_args.append("--remote-debugging-port=0")
                    context_kwargs.update(handle_sigint=False, handle_sigterm=False, handle_sighup=False)
                context = p.chromium.launch_persistent_context(user_data_dir, **context_kwargs)
                context._parser_persistent = True  # свои вкладки — в фоне (tabs._background_page, D-087)
                close_context = True
                ensure_guard()  # убьёт браузер, если этот процесс умрёт, не закрыв его
                if not remote_debugging:
                    # общий браузер вкладок: вкладки открывают воркеры — их popup режут они сами
                    install_popup_guard(context)
                page = context.pages[0] if context.pages else owned_new_page(context)
                if headed:
                    _prepare_headed_context(context, page)
                else:
                    _prepare_stealth_context(context)
                for other in context.pages[1:]:
                    try:
                        other.close()
                    except Exception:  # noqa: BLE001
                        pass
                bind_session(playwright=p, headed=headed, channel=channel)
                yield page
                return

            print(f"[*] Канал={channel}, headed={headed}, dpr={device_scale_factor}")
            launch_kwargs = dict(headless=not headed, slow_mo=slow_mo if headed else 0)
            if headed:
                launch_kwargs["args"] = ["--start-maximized"]
            else:
                launch_kwargs["args"] = ["--disable-blink-features=AutomationControlled"]
            if channel and channel != "chromium":
                launch_kwargs["channel"] = channel
                launch_kwargs["chromium_sandbox"] = sandbox_for(channel)
                launch_kwargs["ignore_default_args"] = ["--enable-automation"]
            browser = p.chromium.launch(**launch_kwargs)
            close_browser = True
            ensure_guard()
            context_kwargs: dict = {
                "locale": "ru-RU",
                "user_agent": desktop_chrome_user_agent(),
            }
            if headed:
                context_kwargs["no_viewport"] = True
            else:
                context_kwargs["viewport"] = DEFAULT_VIEWPORT
                context_kwargs["device_scale_factor"] = device_scale_factor
            context = browser.new_context(**context_kwargs)
            install_popup_guard(context)
            if headed:
                _prepare_headed_context(context)
            else:
                _prepare_stealth_context(context)
            page = owned_new_page(context)
            if headed:
                _show_parser_cursor(page)
            bind_session(playwright=p, headed=headed, channel=channel)
            yield page
        finally:
            unbind_session()
            # закрытие может зависнуть навсегда, если остановка (SIGTERM → StopRequested) прервала
            # вызов Playwright посередине: через CLOSE_DEADLINE с — добить свой браузер и драйвер
            # (D-079: иначе процесс висит, а окно Chrome for Testing остаётся открытым)
            closer = _close_deadline()
            if close_page and page is not None:
                try:
                    page.close()
                except Exception:  # noqa: BLE001
                    pass
            if close_context and context is not None:
                try:
                    context.close()
                except Exception:  # noqa: BLE001
                    pass
            if close_browser and browser is not None:
                try:
                    browser.close()
                except Exception:  # noqa: BLE001
                    pass
            closer.cancel()
