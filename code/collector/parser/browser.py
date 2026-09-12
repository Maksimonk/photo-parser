"""Launch Playwright Chromium/Chrome and drive a page visit tuned for hi-res capture."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlparse, urlunparse

from .activity import log as activity_log
from .captcha import bind_session, handle_if_captcha, unbind_session
from .errors import report
from .filters import is_image
from .humanize import Humanize, click_locator, from_flag, human_scroll_down
from .humanize.pointer import CURSOR_OVERLAY_JS
from .humanize.timing import scale_ms
from .network_capture import NetworkImageCapture
from .storage import ImageStore
from .stopkey import pause_keys
from .tabs import BLOCK_WINDOW_OPEN_JS, install_popup_guard, open_url_in_new_tab, owned_new_page

DEFAULT_VIEWPORT = {"width": 1920, "height": 1080}
# спекулятивные URL из srcset/ресайза: без потолка 20 с × N легко съедают весь прогон
MAX_HIRES_CANDIDATES = 150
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
    """Красная точка поверх страницы: системный курсор Playwright не двигает."""
    try:
        page.evaluate(CURSOR_OVERLAY_JS)
    except Exception:  # noqa: BLE001
        pass


def _prepare_headed_context(context, page=None) -> None:
    try:
        # add_init_script выполняет исходник как скрипт, не как функцию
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
    if not sys.stdin or not sys.stdin.isatty():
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
) -> tuple[int, bool]:
    """Крутим ленту, пока приходят новые картинки или растёт страница.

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
    last_count = len(store.saved)
    last_height = page_scroll_height(page)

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

    while True:
        if scrolls >= scroll_budget:
            print(f"[*] Стоп: достигнут лимит прокруток {scroll_budget}")
            activity_log(
                "scroll_stop",
                page.url,
                f"reason=max_scrolls limit={scroll_budget} images={len(store.saved)}",
            )
            decided = offer("scrolls")
            if decided is None:
                limited = True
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
                break
            apply_extra("images", *decided)
            continue

        # шагаем по одному экрану: прыжок сразу вниз пропускает lazy-картинки
        if humanize is not None and humanize.enabled:
            humanize.pause_ms = pause_ms
            human_scroll_down(page, humanize)
        else:
            page.evaluate("window.scrollBy(0, Math.max(600, window.innerHeight * 0.9))")
            page.wait_for_timeout(pause_ms)
        scrolls += 1
        # карусель в кадре — прокликать сейчас, иначе слайды так и не запросят фото
        if reveal_carousels:
            advance_carousels(
                page, store, in_viewport_only=True, humanize=humanize
            )

        count = len(store.saved)
        height = page_scroll_height(page)
        grew = height > last_height
        got_new = count > last_count
        try:
            at_bottom = bool(page.evaluate(
                "(window.innerHeight + window.scrollY) >= "
                "(Math.max(document.body.scrollHeight, document.documentElement.scrollHeight) - 100)"
            ))
        except Exception:  # noqa: BLE001
            at_bottom = False

        if got_new or grew:
            idle = 0
        elif at_bottom:
            more = click_load_more(
                page, store, on_hrefs=on_hrefs, humanize=humanize, max_clicks=1
            )
            if more:
                idle = 0
                last_height = max(last_height, page_scroll_height(page))
                last_count = len(store.saved)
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

        last_count = count
        last_height = max(height, last_height)

    _safe_emit_hrefs(page, on_hrefs)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(scale_ms(500))
    return scrolls, limited


COOKIE_LABELS = (
    "Принять все", "Принять всё", "Принять", "Разрешить все", "Разрешить",
    "Хорошо", "Понятно", "Согласен", "Соглашаюсь",
    "Allow all cookies", "Accept all", "Accept All", "Accept", "I agree",
    "Agree", "Got it", "OK",
)

COOKIE_SELECTORS = (
    "#onetrust-accept-btn-handler",
    "button[data-testid='cookie-policy-manage-dialog-accept-button']",
    "button[data-cookiebanner='accept_button']",
    ".cookie-accept, .cookies-accept, .accept-cookies",
)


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
CAROUSEL_IDLE_STOP = 2
CAROUSEL_PAUSE_MS = scale_ms(280)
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


def is_carousel_next_control(label: str = "", class_name: str = "", elem_id: str = "") -> bool:
    """Стрелка «вперёд», не «назад». Без next-признака — не кликаем."""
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


def advance_carousels(page, store=None, *, pause_ms: int = CAROUSEL_PAUSE_MS,
                      in_viewport_only: bool = False,
                      humanize: Optional[Humanize] = None) -> int:
    """Кликает только «вперёд» у каруселей, пока появляются новые фото.

    ``in_viewport_only``: во время скролла — только то, что сейчас на экране,
    без scrollIntoView (иначе сбивается позиция прокрутки). Уже пройденные
    помечаются и на следующих шагах пропускаются.
    """
    try:
        found = int(page.evaluate(_MARK_CAROUSEL_NEXT_JS) or 0)
    except Exception:  # noqa: BLE001
        return 0
    if found <= 0:
        return 0
    loc = page.locator("[data-parser-next='1']")
    try:
        n = loc.count()
    except Exception:  # noqa: BLE001
        return 0
    total = 0
    saved = lambda: len(store.saved) if store is not None else 0
    limit = min(n, MAX_CAROUSELS)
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
                    btn.click(timeout=1200)
                total += 1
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
    if total:
        print(f"[*] Слайдер: нажал «вперёд» {total} раз")
        activity_log("slider", page.url, f"clicks={total}")
    return total


_MARK_LOAD_MORE_JS = """() => {
  const textRe = /показать\\s*ещ[её]|загрузить\\s*ещ[её]|load\\s*more|show\\s*more|more\\s*(posts|articles|items)|ещ[её]\\s*↓/i;
  const classRe = /show-more|load-more|loadmore|showmore|show_more|load_more|more-btn/i;
  const skip = /запис|купить|оплат|отправ|войти|login|sign.?in|logout|cookie|согласи|закрыть|удалить|скачать|download/i;
  let n = 0;
  for (const el of document.querySelectorAll('button, [role="button"], a[href]')) {
    el.removeAttribute('data-parser-more');
    if (el.getAttribute('data-parser-more-done') === '1') continue;
    const label = ((el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || '')
      .replace(/\\s+/g, ' ').trim());
    const cls = (typeof el.className === 'string' ? el.className : '').toString();
    const slug = (el.getAttribute('data-slug') || '').toLowerCase();
    if (skip.test(label)) continue;
    const looks = textRe.test(label) || classRe.test(cls) || slug === 'more'
      || el.hasAttribute('data-load-more');
    if (!looks) continue;
    if (el.tagName === 'A') {
      const href = el.getAttribute('href') || '';
      if (href && href !== '#' && !href.startsWith('#') && !href.toLowerCase().startsWith('javascript:')) {
        try {
          const u = new URL(href, location.href);
          if (u.origin !== location.origin || u.pathname !== location.pathname) continue;
        } catch (e) { continue; }
      }
    }
    el.setAttribute('data-parser-more', '1');
    n += 1;
  }
  return n;
}"""


def _dom_href_count(page) -> int:
    try:
        return int(page.evaluate("document.querySelectorAll('a[href]').length") or 0)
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
            target.scroll_into_view_if_needed(timeout=1500)
        except Exception:  # noqa: BLE001
            pass
        try:
            if humanize is not None and humanize.enabled:
                if not click_locator(page, target, humanize.rng):
                    break
            else:
                target.click(timeout=2000)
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
        grew = after > before
        if grew:
            idle = 0
            _safe_emit_hrefs(page, on_hrefs)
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
                btn.click(timeout=2000)
            clicked += 1
            print(f"[*] Вкладка «{label or i}»")
            page.wait_for_timeout(pause_ms)
        except Exception:  # noqa: BLE001 — перекрыто, detached после клика соседа
            continue
    if clicked:
        print(f"[*] Переключил вкладок: {clicked}")
        activity_log("reveal_tabs", page.url, f"count={clicked}")
    return clicked


def try_accept_cookies(page) -> None:
    """Best-effort click on cookie banners, including ones inside iframes."""
    for selector in COOKIE_SELECTORS:
        try:
            loc = page.locator(selector)
            if loc.count() > 0:
                loc.first.click(timeout=1500)
                page.wait_for_timeout(500)
                return
        except Exception:  # noqa: BLE001
            continue
    for frame in [page, *page.frames]:
        for label in COOKIE_LABELS:
            try:
                loc = frame.get_by_role("button", name=label, exact=False)
                if loc.count() == 0:
                    continue
                target = loc.first
                try:
                    target.scroll_into_view_if_needed(timeout=1000)
                except Exception:  # noqa: BLE001
                    pass
                target.click(timeout=1500)
                page.wait_for_timeout(500)
                print(f"[*] Нажал кнопку cookies: «{label}»")
                activity_log("cookies", page.url, f"label={label}")
                return
            except Exception:  # noqa: BLE001
                continue


def wait_until_quiet(page, capture: NetworkImageCapture, quiet_ms: int = 2500,
                     max_ms: int = 20000) -> None:
    """Wait until no new images arrive for quiet_ms (ads/lazy-load keep trickling in)."""
    waited = 0
    last_count = len(capture.store.saved)
    stable_for = 0
    step = 500
    while waited < max_ms:
        page.wait_for_timeout(step)
        waited += step
        count = len(capture.store.saved)
        if count == last_count:
            stable_for += step
            if stable_for >= quiet_ms:
                return
        else:
            stable_for = 0
            last_count = count


def collect_largest_srcset_urls(page) -> list[str]:
    """Parse DOM srcset/src/background-image and return the widest candidates."""
    return page.evaluate(
        """() => {
          const out = new Set();
          const pickLargest = (srcset) => {
            if (!srcset) return null;
            let bestUrl = null, bestW = -1;
            for (const part of srcset.split(',')) {
              const bits = part.trim().split(/\\s+/);
              if (!bits[0]) continue;
              let w = 0;
              for (const b of bits.slice(1)) {
                if (b.endsWith('w')) w = parseInt(b, 10) || 0;
                if (b.endsWith('x')) w = Math.round((parseFloat(b) || 1) * 2000);
              }
              if (w >= bestW) { bestW = w; bestUrl = bits[0]; }
            }
            return bestUrl;
          };
          const abs = (v) => { try { return new URL(v, location.href).href; } catch (e) { return null; } };
          const push = (v) => { if (v && !v.startsWith('data:')) { const a = abs(v); if (a) out.add(a); } };

          for (const el of document.querySelectorAll('img')) {
            push(pickLargest(el.getAttribute('srcset') || el.getAttribute('data-srcset')));
            for (const attr of ['src', 'data-src', 'data-original', 'data-lazy-src', 'data-full', 'data-large']) {
              push(el.getAttribute(attr));
            }
          }
          for (const el of document.querySelectorAll('source[srcset], source[data-srcset]')) {
            push(pickLargest(el.getAttribute('srcset') || el.getAttribute('data-srcset')));
          }
          for (const a of document.querySelectorAll('a[href]')) {
            const href = a.getAttribute('href') || '';
            if (/\\.(jpe?g|png|webp|gif|avif|bmp)(\\?|$)/i.test(href)) push(href);
          }
          const skip = new Set(['SCRIPT','STYLE','LINK','META','HEAD','NOSCRIPT','BR','HR','SOURCE','TRACK']);
          const all = document.getElementsByTagName('*');
          const n = Math.min(all.length, """ + str(MAX_BG_STYLE_NODES) + """);
          for (let i = 0; i < n; i++) {
            const el = all[i];
            if (skip.has(el.tagName)) continue;
            const bg = getComputedStyle(el).backgroundImage || '';
            const m = /url\\(["']?(.*?)["']?\\)/.exec(bg);
            if (m && m[1]) push(m[1]);
          }
          return [...out];
        }"""
    )


def collect_dom_image_meta(page) -> dict[str, dict[str, str]]:
    """URL картинки → alt/title/подпись из DOM (для метаданных датасета)."""
    try:
        raw = page.evaluate(
            """() => {
              const abs = (v) => { try { return new URL(v, location.href).href; } catch (e) { return null; } };
              const out = {};
              for (const el of document.querySelectorAll('img')) {
                const src = abs(el.currentSrc || el.getAttribute('src') || '');
                if (!src || src.startsWith('data:')) continue;
                const figure = el.closest('figure');
                const caption = figure ? (figure.querySelector('figcaption')?.innerText || '') : '';
                const alt = el.getAttribute('alt') || '';
                const title = el.getAttribute('title') || '';
                if (!alt && !title && !caption) continue;
                out[src] = {
                  alt: alt.trim().slice(0, 500),
                  title: title.trim().slice(0, 500),
                  caption: caption.trim().slice(0, 1000),
                };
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
                extra.append(base + "/" + "/".join(parts[:-1]))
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


def fetch_hires_candidates(page, urls: list[str], store: ImageStore, page_url: str,
                           timeout_ms: int = 20000) -> int:
    """Догрузить кандидатов из srcset тем же контекстом (те же cookies).

    Неудачи не пишем в БД: это спекулятивные URL, которых на сайте могло не быть.
    Реальные 4xx со страницы фиксирует NetworkImageCapture.
    """
    saved = 0
    request = page.context.request
    referer = quote(page_url, safe=":/?&=#%+,;@!$'()*~")
    for url in urls[:MAX_HIRES_CANDIDATES]:
        try:
            response = request.get(url, timeout=timeout_ms, headers={"referer": referer})
            headers = response.headers or {}
            content_type = headers.get("content-type", "")
            if not response.ok or not is_image(url, content_type):
                continue
            if store.add(
                body=response.body(), url=url, page_url=page_url,
                content_type=content_type, status=response.status,
                etag=headers.get("etag"), last_modified=headers.get("last-modified"),
            ):
                saved += 1
        except Exception:  # noqa: BLE001 — таймаут, закрытая вкладка, не картинка
            continue
    return saved


def _run_capture_on_page(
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
):
    print(f"[*] Открываю: {url}")
    activity_log("page_open", url)
    try:
        if new_tab:
            page = open_url_in_new_tab(
                page,
                url,
                timeout_ms=timeout_ms,
                on_created=capture.attach if attach else None,
            )
        else:
            if attach:
                capture.attach(page)
            try:
                page.bring_to_front()
            except Exception:  # noqa: BLE001
                pass
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as e:  # noqa: BLE001
        report(
            "page_open",
            url,
            f"{type(e).__name__}: {e}; вкладка={getattr(page, 'url', '')}",
        )
        raise
    if on_page is not None:
        on_page(page)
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
    except Exception:  # noqa: BLE001
        pass
    grab_title()
    try:
        page.wait_for_load_state("networkidle", timeout=15000)
    except Exception:  # noqa: BLE001
        pass
    grab_title()
    try_accept_cookies(page)
    motion = from_flag(humanize)
    handle_if_captcha(
        page,
        enabled=captcha_assist,
        timeout_seconds=captcha_timeout,
        headed=headed,
    )

    _safe_emit_hrefs(page, on_hrefs)

    if pause_after_load:
        print("[!] Пауза: залогиньтесь / примите cookies / пройдите капчу в окне браузера.")
        print("[!] Затем нажмите Enter в этом терминале, чтобы продолжить сбор…")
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
        _safe_emit_hrefs(page, on_hrefs)

    if reveal_tabs:
        reveal_hidden_panels(page, store=store, humanize=motion)
        _safe_emit_hrefs(page, on_hrefs)

    if settle_ms > 0:
        print(f"[*] Даю странице догрузиться {settle_ms} ms …")
        page.wait_for_timeout(settle_ms)
        grab_title()
        _safe_emit_hrefs(page, on_hrefs)

    if scroll:
        for i in range(1, max(1, scroll_passes) + 1):
            print(f"[*] Скролл, проход {i}/{scroll_passes} …")
            _, limited = adaptive_scroll(
                page, capture, store,
                idle_rounds=idle_rounds,
                max_scrolls=max_scrolls,
                max_seconds=max_seconds,
                max_images=max_images,
                reveal_carousels=reveal_tabs,
                on_hrefs=on_hrefs,
                humanize=motion,
                confirm_extend=confirm_extend,
            )
            # слайдеры часто ниже первого экрана и оживают только после скролла
            if reveal_tabs:
                advance_carousels(page, store, humanize=motion)
            click_load_more(page, store, on_hrefs=on_hrefs, humanize=motion)
            wait_until_quiet(page, capture, quiet_ms=quiet_ms)
            _safe_emit_hrefs(page, on_hrefs)
            if limited:
                break
    else:
        if reveal_tabs:
            advance_carousels(page, store)
        click_load_more(page, store, on_hrefs=on_hrefs, humanize=motion)
        _safe_emit_hrefs(page, on_hrefs)

    if wait_ms > 0:
        print(f"[*] Пауза {wait_ms} ms …")
        page.wait_for_timeout(wait_ms)
    wait_until_quiet(page, capture, quiet_ms=quiet_ms)
    _safe_emit_hrefs(page, on_hrefs)
    print(f"[*] После загрузки страницы собрано: {len(store.saved)}")
    activity_log(
        "page_done",
        page.url,
        f"saved={len(store.saved)} requested={url}",
        level="ok",
    )

    dom_meta = collect_dom_image_meta(page)
    if dom_meta:
        updated = store.apply_dom_meta(dom_meta)
        print(f"[*] Подписей (alt/title/caption) записано в БД: {updated}")

    print("[*] Ищу максимальные варианты (srcset / без resize-параметров) …")
    try:
        raw_candidates = collect_largest_srcset_urls(page)
    except Exception as e:  # noqa: BLE001 — DOM уже разобран, картинки собраны
        report("srcset", url, f"{type(e).__name__}: {e}")
        raw_candidates = []
    candidates = [u for u in upgrade_candidates(raw_candidates) if u not in capture.seen_urls]
    if len(candidates) > MAX_HIRES_CANDIDATES:
        print(f"[*] Кандидатов {len(candidates)}, беру первые {MAX_HIRES_CANDIDATES}")
        candidates = candidates[:MAX_HIRES_CANDIDATES]
    print(f"[*] Кандидатов на догрузку: {len(candidates)}")
    extra = fetch_hires_candidates(page, candidates, store, url)
    print(f"[*] Догружено крупных версий: {extra}")
    if extra:
        activity_log("hires", url, f"extra={extra} candidates={len(candidates)}")
    wait_until_quiet(page, capture, quiet_ms=quiet_ms)
    _safe_emit_hrefs(page, on_hrefs)
    return page


def collect_site_links(page) -> list[str]:
    """Сырые href со страницы (относительные тоже). Фильтр — в crawl.is_followable."""
    try:
        raw = page.evaluate(
            """() => {
              const out = [];
              for (const a of document.querySelectorAll('a[href]')) {
                const href = a.getAttribute('href');
                if (href) out.push(href);
              }
              return out;
            }"""
        )
        return list(raw or [])
    except Exception:  # noqa: BLE001
        return []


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
) -> Iterator:
    """Один браузер на весь обход: следующая ссылка — новая вкладка, старая закрывается."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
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
                    "chromium_sandbox": True,
                    "ignore_default_args": ["--enable-automation"],
                }
                if channel and channel != "chromium":
                    context_kwargs["channel"] = channel
                context = p.chromium.launch_persistent_context(user_data_dir, **context_kwargs)
                close_context = True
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
                launch_kwargs["chromium_sandbox"] = True
                launch_kwargs["ignore_default_args"] = ["--enable-automation"]
            browser = p.chromium.launch(**launch_kwargs)
            close_browser = True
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


def capture_page_images(
    url: str,
    store: ImageStore,
    *,
    headed: bool = True,
    scroll: bool = True,
    scroll_passes: int = 2,
    settle_ms: int = 5000,
    wait_ms: int = 3000,
    quiet_ms: int = 2500,
    timeout_ms: int = 45000,
    slow_mo: int = 0,
    device_scale_factor: float = 2.0,
    channel: str = "chromium",
    user_data_dir: str = "",
    profile_directory: str = "Default",
    cdp_url: str = "",
    pause_after_load: bool = False,
    idle_rounds: int = 3,
    max_scrolls: int = 300,
    max_seconds: int = 600,
    max_images: int = 0,
    reveal_tabs: bool = True,
    captcha_assist: bool = True,
    captcha_timeout: Optional[int] = 300,
    humanize: bool = True,
    on_hrefs: Optional[Callable[[Sequence[str]], None]] = None,
) -> NetworkImageCapture:
    capture = NetworkImageCapture(store, page_url=url)
    run_kwargs = dict(
        scroll=scroll,
        scroll_passes=scroll_passes,
        settle_ms=settle_ms,
        wait_ms=wait_ms,
        quiet_ms=quiet_ms,
        timeout_ms=timeout_ms,
        pause_after_load=pause_after_load,
        idle_rounds=idle_rounds,
        max_scrolls=max_scrolls,
        max_seconds=max_seconds,
        max_images=max_images,
        reveal_tabs=reveal_tabs,
        captcha_assist=captcha_assist,
        captcha_timeout=captcha_timeout,
        headed=headed,
        humanize=humanize,
        on_hrefs=on_hrefs,
    )
    with browser_session(
        headed=headed,
        slow_mo=slow_mo,
        device_scale_factor=device_scale_factor,
        channel=channel,
        user_data_dir=user_data_dir,
        profile_directory=profile_directory,
        cdp_url=cdp_url,
    ) as page:
        _run_capture_on_page(page, url, store, capture, **run_kwargs)
    return capture
