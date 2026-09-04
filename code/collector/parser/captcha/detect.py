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
)

TITLE_MARKERS: tuple[str, ...] = (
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
)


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
    for marker in ("recaptcha", "hcaptcha", "turnstile", "challenges.cloudflare", "smartcaptcha"):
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


_PROBE_JS = """
(selectors) => {
  const hits = [];
  for (const sel of selectors) {
    try {
      if (document.querySelector(sel)) hits.push(sel);
    } catch (e) {}
  }
  const iframes = [];
  for (const el of document.querySelectorAll("iframe[src]")) {
    iframes.push(el.getAttribute("src") || "");
  }
  const body = (document.body && document.body.innerText) ? document.body.innerText : "";
  return {
    url: location.href,
    title: document.title || "",
    text: body.slice(0, 4000),
    iframe_srcs: iframes.slice(0, 30),
    selector_hits: hits.slice(0, 10),
  };
}
"""


def page_captcha_reason(page) -> Optional[str]:
    """Живая страница Playwright: None, если капчи не видно."""
    selectors = list(DEFAULT_SELECTORS) + extra_selectors()
    try:
        snapshot = page.evaluate(_PROBE_JS, selectors)
    except Exception:  # noqa: BLE001 — вкладка закрыта / ещё нет DOM
        return None
    if not isinstance(snapshot, dict):
        return None
    return captcha_reason(
        url=snapshot.get("url") or "",
        title=snapshot.get("title") or "",
        text=snapshot.get("text") or "",
        iframe_srcs=snapshot.get("iframe_srcs") or (),
        selector_hits=snapshot.get("selector_hits") or (),
    )
