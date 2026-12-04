"""Что листать: окно или внутреннюю область прокрутки.

На части сайтов окно не прокручивается вовсе (высота документа = экран), а лента
живёт во внутреннем блоке с ``overflow: auto`` (галерея ICPC: ``div.body`` высотой
260 тыс. px). ``window.scrollBy`` там ничего не делает — новые фото не подгружаются.

Главная область выбирается заново на каждом шаге (страница могла перестроиться; выбор
держится до 1 с, пока не изменилась высота документа):
кандидаты — окно и видимые блоки с прокруткой по вертикали не меньше полэкрана;
побеждает наибольшая видимая площадь × запас прокрутки (запас ограничен 20 экранами,
чтобы бесконечный узкий список не перебивал основную ленту). Колесо мыши крутит то,
что под указателем, — поэтому указатель ставится внутрь выбранной области.
"""

from __future__ import annotations

from typing import Any, Optional

SCROLLER_JS = r"""() => {
  if (window.__ppScroller) return true;
  const docEl = () => document.scrollingElement || document.documentElement;
  const visibleArea = (r) => {
    const w = Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0));
    const h = Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0));
    return w * h;
  };
  const scrollsY = (el) => {
    const cs = getComputedStyle(el);
    return /(auto|scroll|overlay)/.test(cs.overflowY) && cs.visibility !== 'hidden' && cs.display !== 'none';
  };
  // выбор области — обход всех узлов (5–24 мс); держим его ~1 с, пока высота документа та же
  let cache = null;
  const pick = () => {
    const now = Date.now();
    const docH = docEl().scrollHeight;
    if (cache && now - cache.at < 1000 && cache.docH === docH && (!cache.el || cache.el.isConnected)) {
      return cache.el;
    }
    const el = pickFresh();
    cache = {el, at: now, docH};
    return el;
  };
  const pickFresh = () => {
    const vh = innerHeight || 800, cap = vh * 20;
    const de = docEl();
    let best = null;
    const docRange = Math.max(0, de.scrollHeight - vh);
    if (docRange >= vh * 0.5) best = {el: null, score: innerWidth * vh * Math.min(docRange, cap)};
    for (const el of document.querySelectorAll('body *')) {
      if (el.clientHeight < 120 || el.scrollHeight - el.clientHeight < vh * 0.5) continue;
      if (!scrollsY(el)) continue;
      const area = visibleArea(el.getBoundingClientRect());
      if (area < innerWidth * vh * 0.15) continue;  // мелкие боковые списки — не лента
      const score = area * Math.min(el.scrollHeight - el.clientHeight, cap);
      if (!best || score > best.score) best = {el, score};
    }
    return best ? best.el : null;
  };
  const describe = (el) => {
    if (!el) return 'window';
    const cls = (el.className && el.className.toString().trim().split(/\s+/)[0]) || '';
    return el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (cls ? '.' + cls : '');
  };
  window.__ppScroller = {
    current: () => pick(),
    step: (dy) => {
      const el = pick();
      if (el) el.scrollBy(0, dy); else window.scrollBy(0, dy);
      return describe(el);
    },
    metrics: () => {
      const el = pick();
      if (!el) {
        const de = docEl();
        const height = Math.max(document.body ? document.body.scrollHeight : 0, de.scrollHeight);
        return {target: 'window', height, top: window.scrollY, client: innerHeight,
                atBottom: innerHeight + window.scrollY >= height - 100};
      }
      return {target: describe(el), height: el.scrollHeight, top: el.scrollTop, client: el.clientHeight,
              atBottom: el.scrollTop + el.clientHeight >= el.scrollHeight - 100};
    },
    rect: () => {
      const el = pick();
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return [Math.max(0, r.left), Math.max(0, r.top), Math.min(innerWidth, r.right), Math.min(innerHeight, r.bottom)];
    },
    reset: () => { const el = pick(); if (el) el.scrollTo(0, 0); window.scrollTo(0, 0); cache = null; },
  };
  return true;
}"""


def _ensure(page) -> bool:
    try:
        return bool(page.evaluate(SCROLLER_JS))
    except Exception:  # noqa: BLE001 — страница в переходе: вызывающий справится сам
        return False


def step(page, dy: float) -> Optional[str]:
    """Прокрутить главную область на ``dy`` px; вернуть, что прокручено (``window`` / селектор)."""
    if not _ensure(page):
        try:
            page.evaluate("dy => window.scrollBy(0, dy)", dy)
        except Exception:  # noqa: BLE001
            pass
        return None
    try:
        return str(page.evaluate("dy => window.__ppScroller.step(dy)", dy))
    except Exception:  # noqa: BLE001
        return None


def metrics(page) -> dict[str, Any]:
    """Высота, позиция и «дно» главной области прокрутки."""
    if _ensure(page):
        try:
            data = page.evaluate("() => window.__ppScroller.metrics()")
            if isinstance(data, dict):
                return data
        except Exception:  # noqa: BLE001
            pass
    return {"target": "window", "height": 0, "top": 0, "client": 0, "atBottom": False}


def rect(page) -> Optional[tuple[int, int, int, int]]:
    """Видимая часть внутренней области (x0, y0, x1, y1) или ``None`` — листается окно."""
    if not _ensure(page):
        return None
    try:
        box = page.evaluate("() => window.__ppScroller.rect()")
    except Exception:  # noqa: BLE001
        return None
    if not box:
        return None
    x0, y0, x1, y1 = (int(v) for v in box)
    return (x0, y0, x1, y1) if x1 - x0 > 40 and y1 - y0 > 40 else None


def reset(page) -> None:
    """Наверх: и внутреннюю область, и окно."""
    if _ensure(page):
        try:
            page.evaluate("() => window.__ppScroller.reset()")
            return
        except Exception:  # noqa: BLE001
            pass
    try:
        page.evaluate("window.scrollTo(0, 0)")
    except Exception:  # noqa: BLE001
        pass
