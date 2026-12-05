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
#pp-appbar .pp-bad .pp-dot{background:#f85149}
#pp-appbar .pp-bad{color:#ffb4ae}
#pp-appbar button.pp-chip{font:inherit;border:0;cursor:pointer}
#pp-appbar button.pp-chip:hover{background:#373e47;color:#fff}
#pp-health-pop{position:fixed;z-index:30;right:12px;max-width:min(560px,calc(100vw - 24px));max-height:70vh;overflow:auto;
  background:#fff;color:#1f2328;border:1px solid #d0d7de;border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,.2);
  font:13px/1.4 system-ui,"Segoe UI",Tahoma,sans-serif;padding:10px 12px}
#pp-health-pop table{border-collapse:collapse;width:100%}
#pp-health-pop td{padding:4px 6px;border-top:1px solid #eaeef2;vertical-align:top;overflow-wrap:anywhere}
#pp-health-pop .l-ok{color:#1a7f37}#pp-health-pop .l-warn{color:#9a6700}#pp-health-pop .l-fail{color:#cf222e;font-weight:600}
#pp-health-pop .pp-x{float:right;border:0;background:none;font-size:16px;cursor:pointer;color:#57606a}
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
    const chips = el("span", { class: "pp-chips" });
    chips.appendChild(el("span", { id: "pp-conn", style: "display:contents" }));
    chips.appendChild(el("span", { id: "pp-chips", style: "display:contents" }));
    chips.appendChild(el("span", { id: "pp-health", style: "display:contents" }));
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
    connOk();
    const c0 = s.collector || {};
    markTitle(c0.running ? "● " : "");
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
      const later = a.faces_pending ? `; ещё ${Number(a.faces_pending).toLocaleString("ru-RU")} — ждут анализа поворота, `
        + "в «Лицах» появятся после него" : "";
      box.appendChild(chip("годных лиц", Number(a.faces_kept).toLocaleString("ru-RU"), "", "/review#tab=found",
        "Годные лица в анфас — ровно столько в «Лицах»" + later));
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
    else if (phase === "done") {
      msg.textContent = "обновлено — дашборд перезапускается на новый код, страница обновится сама; сбор запустите снова";
      waitRestart();
    }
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
  // дашборд после обновления перезапускается сам: другой pid (или ответ после паузы) — новая версия, перезагрузить
  let restartWait = null;
  function waitRestart() {
    if (restartWait) return;
    restartWait = { pid: lastHealth && lastHealth.pid, down: false, until: Date.now() + 10 * 60 * 1000 };
    const tick = async () => {
      if (Date.now() > restartWait.until) {
        document.getElementById("pp-upd-msg").textContent = "обновлено — если страница не обновилась, перезапустите программу";
        return;
      }
      try {
        const r = await fetch("/api/health", { cache: "no-store" });
        const h = r.ok ? await r.json() : null;
        if (h && (restartWait.down || (restartWait.pid && h.pid && h.pid !== restartWait.pid))) { location.reload(); return; }
        if (!restartWait.pid && h) restartWait.pid = h.pid;
      } catch (_e) { restartWait.down = true; }
      setTimeout(tick, 2000);
    };
    tick();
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

  // --- связь с дашбордом и заголовок вкладки ---
  const baseTitle = document.title;
  let titleMark = "", fails = 0;
  function markTitle(mark) {
    titleMark = mark;
    const want = (fails >= 2 ? "⚠ " : titleMark) + baseTitle;
    if (document.title !== want) document.title = want;
  }
  function connOk() {
    if (fails >= 2) { const box = document.getElementById("pp-conn"); if (box) box.textContent = ""; }
    fails = 0;
    markTitle(titleMark);
  }
  function connFail() {
    fails += 1;
    if (fails !== 2) return;
    const box = document.getElementById("pp-conn");
    if (box) {
      box.textContent = "";
      box.appendChild(chip("нет связи с дашбордом", null, "pp-bad", null,
        "Сервер дашборда не отвечает: программа остановлена или перезапускается. Страница повторит запрос сама."));
    }
    markTitle(titleMark);
  }

  let timer = null;
  async function poll() {
    clearTimeout(timer);
    try {
      const r = await fetch("/api/control/status", { cache: "no-store" });
      if (r.ok) update(await r.json());
      else connOk();  // сервер ответил (пусть и ошибкой) — связь есть
    } catch (_e) { connFail(); }  // сервер не отвечает или перезапускается — следующий раз
    clearTimeout(timer);
    if (!document.hidden) timer = setTimeout(poll, 8000);
  }

  // --- самопроверка (GET /api/health → {ok, checks: [{name, ok, level, detail}], at}) ---
  const LEVEL = { ok: "в порядке", warn: "внимание", fail: "сбой" };
  let lastHealth = null, healthTimer = null;
  function healthLevel(c) { return c.level || (c.ok === false ? "fail" : "ok"); }
  function interruptedUpgrade(h) {
    const u = h.upgrade;
    if (u && (u.interrupted || u.phase === "interrupted" || u.ok === false)) return u.detail || u.error || u.message || "";
    const c = (h.checks || []).find((x) => /upgrade|update/.test(x.name) && healthLevel(x) !== "ok");
    return c ? (c.detail || "") : null;
  }
  function renderHealth(h) {
    lastHealth = h;
    const box = document.getElementById("pp-health");
    if (!box) return;
    box.textContent = "";
    const checks = Array.isArray(h.checks) ? h.checks : null;
    if (checks) {
      const bad = checks.filter((c) => healthLevel(c) === "fail"), warn = checks.filter((c) => healthLevel(c) === "warn");
      const node = bad.length ? chip("проверка: сбой", String(bad.length), "pp-bad")
        : warn.length ? chip("проверка: внимание", String(warn.length), "pp-warn")
          : chip("проверка: в порядке", null, "");
      const btn = el("button", { class: node.className, type: "button", title: "Самопроверка программы — подробности" });
      while (node.firstChild) btn.appendChild(node.firstChild);
      btn.addEventListener("click", (e) => { e.stopPropagation(); toggleHealthPop(); });
      box.appendChild(btn);
    }
    const broken = interruptedUpgrade(h);
    const msg = document.getElementById("pp-upd-msg");
    if (broken != null && msg && !restartWait && !/обновление идёт|жду остановки|останавливаю/.test(msg.textContent)) {
      msg.textContent = "обновление прервано" + (broken ? `: ${broken}` : "") + " — запустите «Обновить» ещё раз";
      msg.title = msg.textContent;
    } else if (broken == null && msg && msg.textContent.startsWith("обновление прервано")) {
      msg.textContent = ""; msg.title = "";
    }
    const pop = document.getElementById("pp-health-pop");
    if (pop) fillHealthPop(pop);
  }
  function fillHealthPop(pop) {
    const h = lastHealth || {};
    pop.textContent = "";
    const x = el("button", { class: "pp-x", type: "button", title: "Закрыть", "aria-label": "Закрыть" }, "×");
    x.addEventListener("click", () => pop.remove());
    pop.appendChild(x);
    pop.appendChild(el("b", {}, "Самопроверка"));
    if (h.at) pop.appendChild(el("span", { style: "color:#57606a;margin-left:8px" }, String(h.at)));
    const t = el("table");
    for (const c of h.checks || []) {
      const lv = healthLevel(c);
      const tr = el("tr");
      tr.appendChild(el("td", { class: "l-" + lv, style: "white-space:nowrap" }, LEVEL[lv] || lv));
      tr.appendChild(el("td", { style: "white-space:nowrap" }, c.title || c.name));
      tr.appendChild(el("td", {}, c.detail == null ? "" : String(c.detail)));
      t.appendChild(tr);
    }
    pop.appendChild(t);
    const more = el("a", { href: "#", style: "display:inline-block;margin-top:8px" }, "Полная проверка (дольше)");
    more.addEventListener("click", (e) => { e.preventDefault(); pollHealth(true); });
    pop.appendChild(more);
  }
  function toggleHealthPop() {
    let pop = document.getElementById("pp-health-pop");
    if (pop) { pop.remove(); return; }
    pop = el("div", { id: "pp-health-pop", role: "dialog", "aria-label": "Самопроверка" });
    const bar = document.getElementById("pp-appbar");
    pop.style.top = (bar ? bar.getBoundingClientRect().bottom + 4 : 40) + "px";
    fillHealthPop(pop);
    document.body.appendChild(pop);
  }
  document.addEventListener("click", (e) => {
    const pop = document.getElementById("pp-health-pop");
    if (pop && !pop.contains(e.target)) pop.remove();
  });
  document.addEventListener("keydown", (e) => {
    const pop = document.getElementById("pp-health-pop");
    if (pop && e.key === "Escape") pop.remove();
  });
  async function pollHealth(deep) {
    clearTimeout(healthTimer);
    try {
      const r = await fetch("/api/health" + (deep === true ? "?deep=1" : ""), { cache: "no-store" });
      if (r.ok) { renderHealth(await r.json()); connOk(); } else connOk();
    } catch (_e) { connFail(); }
    clearTimeout(healthTimer);
    if (!document.hidden) healthTimer = setTimeout(pollHealth, 30000);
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
    pollHealth();
    if (!window.PP_CONTROL_PAGE) poll();
    // скрытая вкладка не опрашивает сервер; вернулись — сразу свежие данные
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) return;
      pollHealth();
      if (window.ppAppBar.polling && !window.PP_CONTROL_PAGE) poll();
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
