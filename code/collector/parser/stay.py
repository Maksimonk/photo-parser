"""Не уходить со страницы: «помогающие» клики не должны открывать другие страницы.

Слайдеры, «Показать ещё», точки каруселей, вкладки — клики по элементам страницы.
Иногда такой элемент — ссылка (карточка статьи, баннер), и браузер уходил на другую
страницу или сайт, хотя глубина 0: картинки чужой страницы попадали в сбор
(iphones.ru: главная → статья посреди прокрутки).

Две линии защиты:

1. **Перехватчик в странице** (после загрузки): клик по ссылке на другой документ,
   отправка формы и ``window.open`` не выполняются, адрес уходит в найденные ссылки
   (обход откроет его сам, если глубина позволяет). Скрипты самого сайта (подгрузка
   ленты, слайдер) работают как обычно — блокируется только переход.
2. **Страховка:** если документ всё же сменился (переход скриптом сайта, редирект),
   перехват картинок ставится на паузу (чужие картинки не засчитываются), прокрутка
   останавливается, браузер возвращается на исходную страницу. После
   ``MAX_RETURNS`` возвратов «помогающие» клики на этой странице выключаются.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from .activity import log as activity_log

MAX_RETURNS = 2

STAY_JS = r"""() => {
  if (window.__ppStay) return true;
  window.__ppStay = true;
  window.__ppBlocked = window.__ppBlocked || [];
  const base = (u) => { try { const x = new URL(u, location.href); x.hash = ''; return x.href; } catch (e) { return null; } };
  const here = () => base(location.href);
  const remember = (u) => { if (u && window.__ppBlocked.length < 500) window.__ppBlocked.push(u); };
  window.addEventListener('click', (e) => {
    const a = e.target && e.target.closest ? e.target.closest('a[href], area[href]') : null;
    if (!a) return;
    const raw = (a.getAttribute('href') || '').trim();
    if (!raw || raw.startsWith('#') || /^javascript:/i.test(raw)) return;
    const dest = base(a.href);
    if (!dest || dest === here()) return;
    e.preventDefault();  // переход — нет; обработчики сайта (подгрузка) — да
    remember(dest);
  }, true);
  window.addEventListener('submit', (e) => { e.preventDefault(); remember(base((e.target && e.target.action) || '')); }, true);
  window.open = function (u) { remember(base(u || '')); return null; };
  return true;
}"""


def _doc_key(url: str) -> str:
    return (url or "").split("#", 1)[0].rstrip("/")


class StayOnPage:
    """Держать браузер на ``start_url`` всё время сбора страницы."""

    def __init__(self, page, start_url: str, *, capture=None,
                 on_hrefs: Optional[Callable[[Sequence[str]], None]] = None,
                 log: Callable[[str], None] = print):
        self.page = page
        self.start_url = start_url
        self.capture = capture
        self.on_hrefs = on_hrefs
        self.log = log
        self.left: Optional[str] = None  # куда ушёл документ (до возврата)
        self.returns = 0
        self.blocked = 0

    # --- установка ------------------------------------------------------------------

    def install(self) -> None:
        self.start_url = self.page.url or self.start_url
        self._arm()
        try:
            # раньше всего — сам запрос перехода главной вкладки (до картинок новой страницы);
            # смена адреса через history API запроса не делает и сюда не попадает
            self.page.on("request", self._on_request)
            self.page.on("domcontentloaded", self._on_new_document)
        except Exception:  # noqa: BLE001
            pass

    def _arm(self) -> None:
        try:
            self.page.evaluate(STAY_JS)
        except Exception:  # noqa: BLE001 — страница в процессе перехода; проверка позже
            pass

    def _on_request(self, request) -> None:
        try:
            if not request.is_navigation_request() or request.frame != self.page.main_frame:
                return
            url = request.url
        except Exception:  # noqa: BLE001
            return
        if _doc_key(url) != _doc_key(self.start_url):
            self.left = url
            if self.capture is not None:
                self.capture.paused = True

    def _on_new_document(self, _page=None) -> None:
        # новый документ в главной вкладке: если это не исходная страница — мы ушли
        try:
            url = self.page.url
        except Exception:  # noqa: BLE001
            return
        if _doc_key(url) != _doc_key(self.start_url):
            self.left = url
            if self.capture is not None:
                self.capture.paused = True  # картинки чужой страницы не засчитываем

    # --- проверки -------------------------------------------------------------------

    @property
    def interactions_allowed(self) -> bool:
        return self.returns < MAX_RETURNS

    def should_stop(self) -> bool:
        """Для цикла прокрутки: документ сменился — прекратить сразу."""
        return self.left is not None

    def check(self) -> bool:
        """Собрать заблокированные ссылки; если ушли — вернуться. True — был возврат."""
        self._harvest()
        if self.left is None:
            try:
                same_doc = bool(self.page.evaluate("() => !!window.__ppStay"))
            except Exception:  # noqa: BLE001
                same_doc = False
            if same_doc:
                if self.capture is not None and getattr(self.capture, "paused", False):
                    self.capture.paused = False  # переход не состоялся — снова собираем
                return False
            if _doc_key(self.page.url) == _doc_key(self.start_url):
                self._arm()  # та же страница перезагрузилась — просто переустановить
                return False
            self.left = self.page.url
        return self._go_back()

    def _harvest(self) -> None:
        try:
            urls = self.page.evaluate("() => (window.__ppBlocked || []).splice(0)") or []
        except Exception:  # noqa: BLE001
            return
        urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))]
        if not urls:
            return
        self.blocked += len(urls)
        activity_log("navigation_blocked", self.start_url, f"{len(urls)}: {urls[0]}", level="info")
        if self.on_hrefs is not None:
            try:
                self.on_hrefs(urls)
            except Exception:  # noqa: BLE001
                pass

    def _go_back(self) -> bool:
        left = self.left or ""
        self.returns += 1
        self.log(f"[!] Страница сама ушла на {left} — возвращаюсь на {self.start_url} "
                 "(эту страницу не собираю; ссылка сохранена для обхода)")
        activity_log("navigation_returned", self.start_url, f"to={left}", level="warn")
        if self.on_hrefs is not None and left.startswith(("http://", "https://")):
            try:
                self.on_hrefs([left])
            except Exception:  # noqa: BLE001
                pass
        try:
            self.page.goto(self.start_url, wait_until="domcontentloaded", timeout=60000)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[!] Вернуться не удалось: {type(exc).__name__}: {exc}")
        self.left = None
        if self.capture is not None:
            self.capture.paused = False
        self._arm()
        if not self.interactions_allowed:
            self.log("[*] На этой странице больше не нажимаю слайдеры и «Показать ещё» — только прокрутка")
        return True
