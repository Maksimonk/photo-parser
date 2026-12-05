"""Признаки капчи / anti-bot challenge на странице."""

from __future__ import annotations

import os
from typing import Optional, Sequence

from .. import config

# CSS: виджеты, которые почти наверняка капча, а не статья со словом «captcha».
DEFAULT_SELECTORS: tuple[str, ...] = (
    "iframe[src*='recaptcha']",
    "iframe[src*='hcaptcha']",
    "iframe[src*='challenges.cloudflare.com']",
    "iframe[src*='turnstile']",
    "iframe[src*='smartcaptcha.yandex']",
    "iframe[src*='captcha']",
    ".g-recaptcha",
    "#g-recaptcha",
    ".h-captcha",
    ".cf-turnstile",
    "#cf-challenge-running",
    "#challenge-form",
    "#challenge-stage",
    ".smart-captcha",
    "[data-sitekey]",
    # антибот-заглушки коммерческих защит (живая проверка: Bloomberg — PerimeterX, HTTP 403)
    "#px-captcha",
    "#px-captcha-wrapper",
    "iframe[src*='captcha-delivery.com']",
    "#sec-if-cpt-container",
    "#distilIdentificationBlock",
    "iframe[src*='arkoselabs']",
)

TITLE_MARKERS: tuple[str, ...] = (
    "are you a robot",
    "robot or human",
    "pardon our interruption",
    "access to this page has been denied",
    "just a moment",
    "attention required",
    "checking your browser",
    "verify you are human",
    "access denied",
    "please verify",
    "complete the captcha",
    "enter the captcha",
    "проверка браузера",
    "подозрительный трафик",
)

# Тело страницы: только сильные формулировки, иначе ловим статьи про капчу.
BODY_MARKERS: tuple[str, ...] = (
    "подтвердите, что вы не робот",
    "confirm you are not a robot",
    "verify you are human",
    "checking if the site connection is secure",
    "выполните проверку",
    "unusual traffic",
    "подозрительная активность",
    "press & hold",
    "press and hold to confirm",
    "please confirm you are a human",
    # PerimeterX по-русски (wspa.com, 05.12.2026): «Прежде чем мы продолжим… Нажмите и удерживайте»
    "нажмите и удерживайте",
    "прежде чем мы продолжим",
)


# Селекторы страницы-заглушки антибота: сама страница и есть «капча».
STRONG_SELECTORS: tuple[str, ...] = (
    "iframe[src*='challenges.cloudflare.com']",
    "#cf-challenge-running",
    "#challenge-form",
    "#challenge-stage",
    "#px-captcha",
    "#px-captcha-wrapper",
    "iframe[src*='captcha-delivery.com']",
    "#sec-if-cpt-container",
    "#distilIdentificationBlock",
)
# порог «на странице почти ничего нет, кроме капчи»
THIN_TEXT_CHARS = 500
THIN_MAX_LARGE_IMAGES = 1
# challenge-окно reCAPTCHA/hCaptcha поверх страницы — крупный видимый iframe
BIG_WIDGET_PX = 250


def extra_selectors(path: Optional[str] = None) -> list[str]:
    """Дополнительные CSS из data/captcha/selectors.txt, если файл есть."""
    path = path or os.path.join(config.captcha_dir(), "selectors.txt")
    if not os.path.isfile(path):
        return []
    out: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            out.append(stripped)
    return out


def captcha_reason(
    *,
    url: str = "",
    title: str = "",
    text: str = "",
    iframe_srcs: Sequence[str] = (),
    selector_hits: Sequence[str] = (),
) -> Optional[str]:
    """Почему страница похожа на капчу, или None."""
    if selector_hits:
        return f"селектор {selector_hits[0]}"
    blob = " ".join(iframe_srcs).lower()
    for marker in ("recaptcha", "hcaptcha", "turnstile", "challenges.cloudflare", "smartcaptcha",
                   "captcha-delivery", "arkoselabs", "funcaptcha"):
        if marker in blob:
            return f"iframe {marker}"
    low_title = (title or "").lower()
    for marker in TITLE_MARKERS:
        if marker in low_title:
            return f"заголовок: {title.strip()[:80]}"
    low_url = (url or "").lower()
    if "/cdn-cgi/challenge" in low_url:
        return f"url {url[:120]}"
    path = low_url.split("?", 1)[0]
    if path.rstrip("/").endswith("/captcha") or "/captcha/" in path or path.endswith("captcha.php"):
        return f"url {url[:120]}"
    low_text = (text or "").lower()
    for marker in BODY_MARKERS:
        if marker in low_text:
            return f"текст: {marker}"
    return None


_CAPTCHA_IFRAME_MARKERS = ("recaptcha", "hcaptcha", "turnstile", "challenges.cloudflare", "smartcaptcha",
                           "captcha-delivery", "arkoselabs", "funcaptcha", "captcha")


def is_thin_page(visible_text_len: Optional[int], large_images: Optional[int]) -> bool:
    """На странице почти ничего нет, кроме капчи: мало текста и не больше одной крупной картинки."""
    return (visible_text_len is not None and visible_text_len < THIN_TEXT_CHARS
            and (large_images or 0) <= THIN_MAX_LARGE_IMAGES)


def has_captcha_element(iframe_srcs: Sequence[str] = (), selector_hits: Sequence[str] = ()) -> bool:
    """Элемент капчи на странице: селектор виджета или iframe капчи."""
    if selector_hits:
        return True
    blob = " ".join(iframe_srcs).lower()
    return any(marker in blob for marker in _CAPTCHA_IFRAME_MARKERS)


def is_strong_signal(*, url: str = "", title: str = "", text: str = "",
                     iframe_srcs: Sequence[str] = (), selector_hits: Sequence[str] = (),
                     visible_text_len: Optional[int] = None,
                     large_images: Optional[int] = None) -> bool:
    """Признак страницы-заглушки антибота, а не виджета внутри обычной страницы.

    Фразы в заголовке и тексте («подозрительная активность», «access denied», «please verify»)
    бывают и в обычной статье: они считаются, только если страница «тонкая» или на ней есть
    элемент капчи (селектор / iframe). Объём страницы неизвестен (``visible_text_len=None``) —
    как раньше, фраза считается.
    """
    if any(hit in STRONG_SELECTORS for hit in selector_hits):
        return True
    if any("challenges.cloudflare" in (src or "").lower() for src in iframe_srcs):
        return True
    low_url = (url or "").lower()
    path = low_url.split("?", 1)[0]
    if "/cdn-cgi/challenge" in low_url or path.rstrip("/").endswith("/captcha") \
            or "/captcha/" in path or path.endswith("captcha.php"):
        return True
    words_count = (visible_text_len is None or is_thin_page(visible_text_len, large_images)
                   or has_captcha_element(iframe_srcs, selector_hits))
    if not words_count:
        return False
    low_title = (title or "").lower()
    if any(marker in low_title for marker in TITLE_MARKERS):
        return True
    low_text = (text or "").lower()
    return any(marker in low_text for marker in BODY_MARKERS)


def captcha_verdict(
    *,
    url: str = "",
    title: str = "",
    text: str = "",
    iframe_srcs: Sequence[str] = (),
    selector_hits: Sequence[str] = (),
    visible_text_len: Optional[int] = None,
    large_images: Optional[int] = None,
    widget_boxes: Sequence[Sequence[float]] = (),
    auth_form: bool = False,
) -> tuple[Optional[str], bool]:
    """``(причина, блокирует ли)``.

    Блокирует: страница-заглушка (Cloudflare «Just a moment», challenge-форма,
    URL /captcha, «подтвердите, что вы не робот») или виджет капчи на почти
    пустой странице / крупное challenge-окно поверх контента. Не блокирует:
    невидимый reCAPTCHA v3 (бейдж), чекбокс в форме обратной связи, data-sitekey
    у логина — контент страницы доступен, ждать человека или откладывать не нужно.
    """
    reason = captcha_reason(
        url=url, title=title, text=text, iframe_srcs=iframe_srcs, selector_hits=selector_hits
    )
    if reason is None:
        return None, False
    if is_strong_signal(url=url, title=title, text=text,
                        iframe_srcs=iframe_srcs, selector_hits=selector_hits,
                        visible_text_len=visible_text_len, large_images=large_images):
        return reason, True
    if auth_form:
        # капча в форме входа / регистрации (declarator.org/accounts/login): страница сама по себе
        # «тонкая», но это не заглушка — ждать человека не нужно
        return reason, False
    thin = is_thin_page(visible_text_len, large_images)
    big = any(len(box) >= 2 and box[0] >= BIG_WIDGET_PX and box[1] >= BIG_WIDGET_PX
              for box in widget_boxes)
    return reason, bool(thin or big)


_PROBE_JS = """
(selectors) => {
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    const s = getComputedStyle(el);
    return r.width > 2 && r.height > 2 && s.visibility !== 'hidden' && s.display !== 'none'
      && Number(s.opacity) > 0.05 && r.bottom > 0 && r.right > 0
      && r.top < window.innerHeight * 3 && r.left < window.innerWidth;
  };
  const hits = [];
  for (const sel of selectors) {
    try {
      const el = document.querySelector(sel);
      if (el && !el.closest('.grecaptcha-badge')) hits.push(sel);
    } catch (e) {}
  }
  // капча внутри формы входа / регистрации / сброса пароля — часть формы, а не заглушка антибота
  let authForm = false;
  for (const el of document.querySelectorAll("iframe[src*='captcha'], .g-recaptcha, .h-captcha, [data-sitekey]")) {
    const form = el.closest('form');
    if (form && form.querySelector("input[type=password], input[type=email], input[name*=mail i], input[name*=login i]")) {
      authForm = true; break;
    }
  }
  const iframes = [];
  const boxes = [];
  for (const el of document.querySelectorAll("iframe[src]")) {
    const src = el.getAttribute("src") || "";
    iframes.push(src);
    if (/recaptcha|hcaptcha|turnstile|captcha/i.test(src) && visible(el)) {
      const r = el.getBoundingClientRect();
      boxes.push([r.width, r.height]);
    }
  }
  let large = 0;
  for (const img of document.images) {
    const r = img.getBoundingClientRect();
    if (r.width >= 200 && r.height >= 150 && visible(img)) large += 1;
    if (large > 5) break;
  }
  const body = (document.body && document.body.innerText) ? document.body.innerText : "";
  return {
    url: location.href,
    title: document.title || "",
    text: body.slice(0, 4000),
    visible_text_len: body.replace(/\\s+/g, ' ').trim().length,
    large_images: large,
    widget_boxes: boxes.slice(0, 10),
    iframe_srcs: iframes.slice(0, 30),
    selector_hits: hits.slice(0, 10),
    auth_form: authForm,
  };
}
"""


# --- «сайт не пускает с этого IP» (гео/юридический запрет) -----------------------------------------
# Не капча: проходить нечего, ждать человека бессмысленно — с этого IP сайт закрыт (451 «по закону»,
# GDPR для не-ЕС, «Access Restricted {RM:102}», Akamai/Cloudflare «Access denied» без виджета капчи).
# Раньше такие страницы шли в карантин капчи и автопродолжение возвращало их по кругу (сервер, 05.12.2026).
ACCESS_BLOCK_LABEL = "запрещено подключение с IP сервера"
ACCESS_TITLE_MARKERS: tuple[str, ...] = (
    "access restricted",
    "access denied",
    "unavailable for legal reasons",
    "451",
    "not available in your country",
    "not available in your region",
    "доступ ограничен",
    "доступ запрещён",
    "доступ запрещен",
)
ACCESS_BODY_MARKERS: tuple[str, ...] = (
    "unavailable for legal reasons",
    "not available in your country",
    "not available in your region",
    "not available in your location",
    "unable to allow access",
    "unable to provide access",
    "from the european economic area",
    "visitors from the eea",
    "{rm:",
    "you don't have permission to access",
    "your ip address has been blocked",
    # Cloudflare без проверки (WAF, сервер 05.12.2026: «Attention Required!» ×19): «Sorry, you have been blocked»
    "sorry, you have been blocked",
    "you are unable to access",
    "access from your country",
    "access from your location",
    "недоступен в вашей стране",
    "недоступен в вашем регионе",
    "доступ из вашей страны",
    "доступ с вашего ip",
)
# страница-запрет — короткая; длинная статья со словами «access denied» — не запрет
ACCESS_BLOCK_MAX_TEXT = 3000


def access_block_reason(
    *,
    status: Optional[int] = None,
    title: str = "",
    text: str = "",
    visible_text_len: Optional[int] = None,
    iframe_srcs: Sequence[str] = (),
    selector_hits: Sequence[str] = (),
) -> Optional[str]:
    """Почему страница — запрет доступа с этого IP (не капча), или None.

    Есть элемент капчи — это капча (её можно пройти руками), не запрет. 451 — запрет всегда.
    Иначе — фраза в заголовке или тексте короткой страницы.
    """
    if has_captcha_element(iframe_srcs, selector_hits):
        return None
    if status == 451:
        return "HTTP 451"
    if visible_text_len is not None and visible_text_len > ACCESS_BLOCK_MAX_TEXT:
        return None
    low_title = (title or "").lower()
    for marker in ACCESS_TITLE_MARKERS:
        if marker == "451" and not (status and status >= 400):
            continue  # «451» в заголовке страницы с 200 — просто число
        if marker in low_title:
            return f"заголовок: {title.strip()[:80]}" + (f" (HTTP {status})" if status and status >= 400 else "")
    low_text = (text or "").lower()
    for marker in ACCESS_BODY_MARKERS:
        if marker in low_text:
            return f"текст: {marker}" + (f" (HTTP {status})" if status and status >= 400 else "")
    return None


def page_access_block(page, status: Optional[int] = None) -> Optional[str]:
    """Живая страница: причина «не пускает с этого IP» или None (не смогли проверить — None)."""
    selectors = list(DEFAULT_SELECTORS) + extra_selectors()
    try:
        snapshot = page.evaluate(_PROBE_JS, selectors)
    except Exception:  # noqa: BLE001
        return "HTTP 451" if status == 451 else None
    if not isinstance(snapshot, dict):
        return "HTTP 451" if status == 451 else None
    return access_block_reason(
        status=status,
        title=snapshot.get("title") or "",
        text=snapshot.get("text") or "",
        visible_text_len=snapshot.get("visible_text_len"),
        iframe_srcs=snapshot.get("iframe_srcs") or (),
        selector_hits=snapshot.get("selector_hits") or (),
    )


def page_captcha_verdict(page) -> tuple[Optional[str], bool]:
    """Живая страница: ``(причина, блокирует)``; ``(None, False)`` — капчи не видно."""
    selectors = list(DEFAULT_SELECTORS) + extra_selectors()
    try:
        snapshot = page.evaluate(_PROBE_JS, selectors)
    except Exception:  # noqa: BLE001 — вкладка закрыта / ещё нет DOM
        return None, False
    if not isinstance(snapshot, dict):
        return None, False
    return captcha_verdict(
        url=snapshot.get("url") or "",
        title=snapshot.get("title") or "",
        text=snapshot.get("text") or "",
        iframe_srcs=snapshot.get("iframe_srcs") or (),
        selector_hits=snapshot.get("selector_hits") or (),
        visible_text_len=snapshot.get("visible_text_len"),
        large_images=snapshot.get("large_images"),
        widget_boxes=snapshot.get("widget_boxes") or (),
        auth_form=bool(snapshot.get("auth_form")),
    )


def is_strong_signal_on_page(page) -> bool:
    """Страница-заглушка антибота (а не виджет в форме) — для длины паузы домена."""
    selectors = list(DEFAULT_SELECTORS) + extra_selectors()
    try:
        snapshot = page.evaluate(_PROBE_JS, selectors)
    except Exception:  # noqa: BLE001
        return True  # не смогли проверить — считаем серьёзным, пауза длиннее (вежливее)
    if not isinstance(snapshot, dict):
        return True
    return is_strong_signal(
        url=snapshot.get("url") or "",
        title=snapshot.get("title") or "",
        text=snapshot.get("text") or "",
        iframe_srcs=snapshot.get("iframe_srcs") or (),
        selector_hits=snapshot.get("selector_hits") or (),
        visible_text_len=snapshot.get("visible_text_len"),
        large_images=snapshot.get("large_images"),
    )


def page_captcha_reason(page) -> Optional[str]:
    """Причина, только если капча действительно закрывает страницу; иначе None.

    Виджет внутри обычной страницы (reCAPTCHA v3, форма) не повод ждать человека
    или откладывать страницу — раньше это давало +300 с на каждой странице.
    """
    reason, blocking = page_captcha_verdict(page)
    return reason if blocking else None
