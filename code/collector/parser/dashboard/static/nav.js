/* Общая навигация всех страниц дашборда: разделы + что идёт сейчас (сбор, анализ, задачи, годные лица).
   Подключается одной строкой: <script src="/static/nav.js" defer></script>. Данные — GET /api/control/status.
   Страница «Управление» сама опрашивает сводку и отдаёт её сюда (window.ppAppBar.update). */
(function () {
  "use strict";
  if (window.ppAppBar) return;
  const PAGES = [
    ["/", "Обзор сбора", "Сбор: очередь, прогоны, картинки, журнал, терминал, ошибки"],
    ["/review", "Разметка", "Найденные лица, разметка, дубли, база фото"],
    ["/db", "Базы данных", "Таблицы обеих баз с описаниями колонок, выгрузка CSV"],
    ["/control", "Управление", "Запуск задач кнопками, журналы задач, настройки"],
  ];
  const css = `
#pp-appbar{display:flex;align-items:center;gap:2px 4px;flex-wrap:wrap;padding:0 12px;min-height:32px;
  background:#1f2328;color:#d8dee4;font:12px/1.3 system-ui,"Segoe UI",Tahoma,sans-serif;user-select:none;
  position:sticky;top:0;z-index:9}
html{scroll-padding-top:var(--pp-appbar-h,0px)}
#pp-appbar a{color:#d8dee4;text-decoration:none;padding:8px 9px;border-radius:0;display:inline-block}
#pp-appbar a:hover{background:#2d333b;color:#fff}
#pp-appbar a.pp-on{color:#fff;font-weight:600;box-shadow:inset 0 -2px 0 #fff}
#pp-appbar .pp-brand{font-weight:700;color:#fff;margin-right:6px;padding-left:0}
#pp-appbar .pp-chips{margin-left:auto;display:flex;gap:6px;flex-wrap:wrap;align-items:center;padding:4px 0}
#pp-appbar .pp-chip{padding:2px 8px;border-radius:10px;background:#2d333b;color:#c9d1d9;white-space:nowrap}
#pp-appbar a.pp-chip{padding:2px 8px}
#pp-appbar .pp-chip b{color:#fff;font-weight:600}
#pp-appbar .pp-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#6e7681;margin-right:5px;vertical-align:1px}
#pp-appbar .pp-live .pp-dot{background:#3fb950;animation:pp-pulse 1.6s ease-in-out infinite}
#pp-appbar .pp-warn .pp-dot{background:#d29922}
#pp-appbar button.pp-update{font:inherit;color:#d8dee4;background:none;border:0;padding:8px 9px;cursor:pointer}
#pp-appbar button.pp-update:hover{background:#2d333b;color:#fff}
#pp-appbar button.pp-update:disabled{cursor:default;opacity:.8}
#pp-appbar .pp-upd-msg{padding:0 6px;color:#e3b341;max-width:420px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
@keyframes pp-pulse{50%{opacity:.35}}
@media (prefers-reduced-motion: reduce){#pp-appbar .pp-live .pp-dot{animation:none}}`;

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (text != null) node.textContent = text;
    return node;
  }

  function mount() {
    const style = el("style");
    style.textContent = css;
    document.head.appendChild(style);
    const bar = el("div", { id: "pp-appbar", role: "navigation", "aria-label": "Разделы" });
    bar.appendChild(el("a", { class: "pp-brand", href: "/", title: "photo-parser" }, "photo-parser"));
    const here = location.pathname.replace(/\.html$/, "").replace(/\/index$/, "/") || "/";
    for (const [href, label, title] of PAGES) {
      const a = el("a", { href, title }, label);
      if (here === href) a.classList.add("pp-on");
      bar.appendChild(a);
    }
    // «Обновить» (D-100): мягко остановить всё (начатые страницы доделываются, новые не берутся), затем шаги update
    const upd = el("button", { class: "pp-update", id: "pp-update", type: "button",
      title: "Обновить программу: мягко остановить сбор, бесконечный парсинг, анализ и задачи, затем шаги update " +
        "(копия баз → git pull → библиотеки → миграции → модели → самопроверка)" }, "Обновить");
    upd.addEventListener("click", startUpdate);
    bar.appendChild(upd);
    bar.appendChild(el("span", { class: "pp-upd-msg", id: "pp-upd-msg" }));
    const chips = el("span", { class: "pp-chips", id: "pp-chips" });
    bar.appendChild(chips);
    document.body.insertBefore(bar, document.body.firstChild);
    // панель закреплена сверху (не уезжает при прокрутке): её высота — в --pp-appbar-h, чтобы прилипающие
    // заголовки таблиц и журнал вставали под ней; окна и карточки (z-index ≥ 10) — поверх панели
    const fit = () => document.documentElement.style.setProperty("--pp-appbar-h", bar.offsetHeight + "px");
    fit();
    if (window.ResizeObserver) new ResizeObserver(fit).observe(bar);
    else window.addEventListener("resize", fit);
  }

  function chip(text, strong, cls, href, title) {
    const node = el(href ? "a" : "span", Object.assign({ class: "pp-chip " + (cls || "") }, href ? { href } : {},
      title ? { title } : {}));
    node.appendChild(el("i", { class: "pp-dot" }));
    node.appendChild(document.createTextNode(text));
    if (strong != null) {
      node.appendChild(document.createTextNode(" "));
      node.appendChild(el("b", {}, strong));
    }
    return node;
  }

  function update(s) {
    const box = document.getElementById("pp-chips");
    if (!box || !s) return;
    box.textContent = "";
    const c = s.collector || {};
    const what = c.purpose === "watch" ? "автосбор" : "сбор";
    box.appendChild(c.running
      ? chip(c.stop_requested ? `${what}: останавливается` : `${what} идёт`, null, "pp-live", "/control#tab=now",
        `pid ${c.pid || "?"}${c.since ? ", с " + c.since : ""}`)
      : chip("сбор не идёт", null, "", "/control#tab=tasks&open=collect", "Запустить сбор — «Управление»"));
    const a = s.analysis || {};
    const bg = a.background || {}, fg = a.foreground || {};
    let pending = 0;
    for (const st of Object.values(a.jobs || {})) pending += (st.pending || 0) + (st.in_progress || 0);
    if (bg.running || fg.running) {
      box.appendChild(chip(bg.running ? "анализ в фоне" : "анализ идёт", pending ? `· ждут ${pending}` : null,
        "pp-live", "/control#tab=now", "Журнал анализа — «Управление» → «Сейчас»"));
    } else if (pending) {
      box.appendChild(chip("ждут анализа", String(pending), "pp-warn", "/control#tab=tasks&open=analyze"));
    }
    const tasks = (s.tasks || []).filter((t) => t.running);
    if (tasks.length) {
      box.appendChild(chip("задачи", String(tasks.length), "pp-live", "/control#tab=tasks",
        tasks.map((t) => t.title).join(", ")));
    }
    if (a.faces_kept != null) {
      box.appendChild(chip("годных лиц", Number(a.faces_kept).toLocaleString("ru-RU"), "", "/review#tab=found",
        "Годные лица в анфас — «Лица»"));
    }
    if (a.review_open_faces) {
      box.appendChild(chip("ждут разметки", String(a.review_open_faces), "pp-warn", "/review#tab=label"));
    }
  }

  // --- обновление программы ---
  let updTimer = null;
  function showUpdate(u) {
    const btn = document.getElementById("pp-update"), msg = document.getElementById("pp-upd-msg");
    if (!btn || !msg || !u) return;
    const phase = u.phase || "idle";
    btn.disabled = phase === "stopping" || phase === "upgrading";
    const waiting = (u.waiting || []).join(", ");
    msg.title = "";
    if (phase === "stopping") msg.textContent = waiting ? `обновление: жду остановки — ${waiting}` : "обновление: останавливаю…";
    else if (phase === "upgrading") msg.textContent = "обновление идёт — журнал в «Управлении»";
    else if (phase === "done") msg.textContent = "обновлено — дашборд перезапустится на новый код; сбор запустите снова";
    else if (phase === "failed") { msg.textContent = `обновление не прошло: ${u.error || "см. журнал задачи"}`; msg.title = msg.textContent; }
    else msg.textContent = "";
    clearTimeout(updTimer);
    if (phase === "stopping" || phase === "upgrading") updTimer = setTimeout(pollUpdate, 3000);
  }
  async function pollUpdate() {
    try {
      const r = await fetch("/api/control/update", { cache: "no-store" });
      if (r.ok) showUpdate(await r.json());
      else updTimer = setTimeout(pollUpdate, 5000);
    } catch (_e) { updTimer = setTimeout(pollUpdate, 5000); } // дашборд перезапускается
  }
  async function startUpdate() {
    if (!confirm("Обновить программу?\n\nСначала всё мягко остановится: сбор доделает начатые страницы и не возьмёт " +
      "новые ссылки, бесконечный парсинг, анализ и задачи завершатся с сохранением сделанного. Затем — шаги update: " +
      "копия баз → git pull → библиотеки → миграции → модели → самопроверка. Сбор после обновления запустите снова.")) return;
    try {
      const r = await fetch("/api/control/update", { method: "POST", cache: "no-store",
        headers: { "Content-Type": "application/json", "X-Photo-Parser": "1" }, body: JSON.stringify({ confirm: true }) });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { showUpdate({ phase: "failed", error: data.error || `HTTP ${r.status}` }); return; }
      showUpdate(data);
    } catch (e) { showUpdate({ phase: "failed", error: String(e) }); }
  }

  let timer = null;
  async function poll() {
    try {
      const r = await fetch("/api/control/status", { cache: "no-store" });
      if (r.ok) update(await r.json());
    } catch (_e) { /* сервер перезапускается — следующий раз */ }
    timer = setTimeout(poll, document.hidden ? 30000 : 8000);
  }

  window.ppAppBar = {
    update,
    // «Управление» опрашивает сводку чаще само и отдаёт её сюда — второй опрос не нужен
    external() { if (timer) { clearTimeout(timer); timer = null; } window.ppAppBar.polling = false; },
    polling: true,
  };

  function start() {
    mount();
    pollUpdate();
    if (!window.PP_CONTROL_PAGE) poll();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
