/* «Управление»: задачи кнопками (белый список сервера), живой журнал, история, настройки формой.
   Сервер: dashboard/control_api.py. Запись — POST JSON с заголовком X-Photo-Parser: 1. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => (n == null ? "—" : Number(n).toLocaleString("ru-RU"));
  const STATUS = { starting: "запускается", running: "идёт", stopping: "останавливается", done: "готово",
    warn: "готово с предупреждениями", failed: "ошибка", stopped: "остановлено", interrupted: "прервано: процесс исчез",
    killed: "прервано" };

  async function api(path, body) {
    const opt = body === undefined ? { cache: "no-store" } : { method: "POST", cache: "no-store",
      headers: { "Content-Type": "application/json", "X-Photo-Parser": "1" }, body: JSON.stringify(body) };
    const r = await fetch(path, opt);
    let data;
    try { data = await r.json(); } catch (_e) { data = { error: `HTTP ${r.status}` }; }
    if (!r.ok) { const e = new Error(data.error || `HTTP ${r.status}`); e.status = r.status; throw e; }
    return data;
  }

  function when(ts) {
    if (!ts) return "—";
    const d = new Date(ts * 1000), now = new Date();
    const hm = d.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    return d.toDateString() === now.toDateString() ? hm : `${d.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" })} ${hm}`;
  }
  function dur(sec) {
    if (sec == null || !isFinite(sec)) return "—";
    sec = Math.max(0, Math.round(sec));
    if (sec < 60) return `${sec} с`;
    if (sec < 3600) return `${Math.floor(sec / 60)} мин ${sec % 60} с`;
    return `${Math.floor(sec / 3600)} ч ${Math.floor((sec % 3600) / 60)} мин`;
  }
  function taskSeconds(t) {
    if (t.seconds != null) return t.seconds;
    if (t.finished_at && t.started_at) return t.finished_at - t.started_at;
    if (t.started_at) return Date.now() / 1000 - t.started_at;
    return null;
  }

  // --- вкладки (#tab=…&open=…&task=…) ---------------------------------------------------
  const state = { tab: "now", catalog: null, status: null, tasks: [], view: null, settings: null };

  function parseHash() {
    const out = {};
    for (const part of location.hash.replace(/^#/, "").split("&")) {
      const [k, v] = part.split("=");
      if (k) out[decodeURIComponent(k)] = decodeURIComponent(v || "");
    }
    return out;
  }
  function setTab(tab, extra) {
    if (!$(tab)) tab = "now";
    state.tab = tab;
    for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active", b.dataset.tab === tab);
    for (const s of document.querySelectorAll("main .panel")) s.classList.toggle("active", s.id === tab);
    $("layout").classList.toggle("full", ["asettings", "csettings", "criteria", "quarantine", "external", "categories"].includes(tab));
    const hash = `#tab=${tab}` + Object.entries(extra || {}).map(([k, v]) => `&${k}=${encodeURIComponent(v)}`).join("");
    if (location.hash !== hash) history.replaceState(null, "", hash);
    if ((tab === "asettings" || tab === "csettings") && !state.settings) loadSettings();
    if (tab === "history") loadTasks();
    if (tab === "tasks") loadExports();  // после выгрузки список архивов — новый
    if (tab === "categories") { loadCategories(); loadEmptyPatterns(); }
    if (tab === "quarantine") loadQuarantine();
    if (tab === "now" && typeof loadCollect === "function") loadCollect();
    if (tab === "criteria") loadCriteria();
    if (tab === "external") loadExternal();
  }
  $("tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tab]");
    if (b) setTab(b.dataset.tab);
  });

  // --- внешние базы ссылок (D-089) -------------------------------------------------------
  const exState = { data: null };
  const EX_FIELDS = {
    jsonl: [["path", "Файл"], ["field", "Поле (путь через точку: url, data.link); пусто — любое"]],
    csv: [["path", "Файл"], ["column", "Столбец (имя, буква или номер); пусто — любой"], ["delimiter", "Разделитель (пусто — сам; \\t — табуляция)"],
      ["encoding", "Кодировка (пусто — сама: UTF-8 / Windows-1251)"], ["header_row", "Строка шапки (1)"]],
    xlsx: [["path", "Файл"], ["sheet", "Лист (имя или номер; пусто — все)"], ["column", "Столбец (имя, буква или номер); пусто — любой"], ["header_row", "Строка шапки (1)"]],
    sqlite: [["path", "Файл базы"], ["table", "Таблица"], ["column", "Столбец"], ["where", "Условие (WHERE …), необязательно"], ["query", "или свой запрос SELECT (первый столбец)"]],
    postgres: [["dsn", "Строка подключения (postgresql://user@host:5432/db) — или поля ниже"], ["host", "Хост"], ["port", "Порт"], ["database", "База"], ["user", "Пользователь"],
      ["password", "Пароль (хранится в файле настроек, права 600)"], ["password_env", "или пароль из переменной .env (имя)"], ["table", "Таблица (схема.таблица)"], ["column", "Столбец"],
      ["where", "Условие (WHERE …), необязательно"], ["query", "или свой запрос SELECT (первый столбец)"], ["refresh_minutes", "Обновлять раз в, мин (60)"]],
  };
  EX_FIELDS.xls = EX_FIELDS.xlsx; EX_FIELDS.ods = EX_FIELDS.xlsx;
  EX_FIELDS.mysql = EX_FIELDS.postgres.map(([k, t]) => [k, k === "dsn" ? "Строка подключения (mysql://user@host:3306/db) — или поля ниже" : t]);
  const FILE_KINDS = ["jsonl", "csv", "xlsx", "xls", "ods", "sqlite"];
  function exCard(src) {
    const kinds = exState.data.kinds.map((k) => `<option value="${k.id}" ${k.id === src.kind ? "selected" : ""}>${esc(k.label)}</option>`).join("");
    const fields = (EX_FIELDS[src.kind] || []).map(([k, t]) => {
      const val = k === "password" ? (src._typed_password || "") : (src[k] == null ? "" : src[k]);
      const ph = k === "password" && src.has_password ? "сохранён — пусто: оставить" : "";
      const input = k === "query" || k === "where"
        ? `<textarea rows="2" data-x="${k}" style="width:100%" spellcheck="false">${esc(val)}</textarea>`
        : `<input type="${k === "password" ? "password" : "text"}" data-x="${k}" value="${esc(val)}" placeholder="${esc(ph)}" style="width:100%">`;
      return `<label class="small" style="display:block;margin:4px 0">${esc(t)}${input}</label>`
        + (k === "path" ? `<label class="small"><input type="file" data-xup style="font-size:12px"> загрузить файл с компьютера (в ${esc(exState.data.upload_dir)})</label>` : "");
    }).join("");
    const st = src.synced_at ? `прочитано ${new Date(src.synced_at * 1000).toLocaleString("ru-RU")}: ссылок ${fmt(src.urls)}, доменов ${fmt(src.domains)}${src.seconds != null ? ` за ${src.seconds} с` : ""}`
      : "ещё не прочитан";
    return `<div class="card" data-src="${esc(src.id || "")}">
      <div class="actions" style="justify-content:space-between;flex-wrap:wrap;gap:6px">
        <input type="text" data-x="name" value="${esc(src.name || "")}" placeholder="Название" style="font-weight:600;min-width:220px">
        <select data-x="kind">${kinds}</select>
        <select data-x="match"><option value="auto" ${src.match === "auto" ? "selected" : ""}>сравнение: авто</option>
          <option value="url" ${src.match === "url" ? "selected" : ""}>только точные страницы</option>
          <option value="domain" ${src.match === "domain" ? "selected" : ""}>домены целиком</option></select>
        <label class="small"><input type="checkbox" data-x="enabled" ${src.enabled !== false ? "checked" : ""}> включён</label></div>
      ${fields}
      <div class="small ${src.error ? "err" : "muted"}">${esc(src.error ? "ошибка: " + src.error : st)}</div>
      <div class="small" data-xinfo></div>
      <div class="actions small"><button class="btn" data-xgo="check">Проверить</button>
        <button class="btn" data-xgo="sync" ${src.id ? "" : "disabled"} title="Перечитать сейчас (после «Сохранить»)">Обновить сейчас</button>
        <button class="btn" data-xgo="del">Удалить</button></div></div>`;
  }
  function exRead(card) {
    const src = { id: card.dataset.src || undefined };
    for (const el of card.querySelectorAll("[data-x]")) src[el.dataset.x] = el.type === "checkbox" ? el.checked : el.value.trim();
    return src;
  }
  function renderExternal(d) {
    exState.data = d;
    $("exPath").textContent = d.path || "";
    $("exList").innerHTML = d.sources.length ? d.sources.map(exCard).join("")
      : '<div class="card muted">внешних баз нет — «Добавить источник»</div>';
    $("exSave").disabled = true;
  }
  async function loadExternal() {
    try { renderExternal(await api("/api/control/external")); }
    catch (e) { $("exList").innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
  }
  const exDirty = () => { $("exSave").disabled = false; $("exMsg").textContent = "есть несохранённые правки"; };
  const exAll = () => [...document.querySelectorAll("#exList [data-src]")].map(exRead);
  $("exList").addEventListener("input", exDirty);
  $("exList").addEventListener("change", async (e) => {
    exDirty();
    const card = e.target.closest("[data-src]");
    if (e.target.dataset.x === "kind" && card) {  // другой тип — другие поля
      // сведения сервера (пароль сохранён, когда прочитан, ошибка) — по id карточки, а не по месту в списке:
      // после удаления карточки чужие сведения соседке не достаются; введённый пароль остаётся в поле
      const byId = Object.fromEntries((exState.data.sources || []).filter((x) => x.id).map((x) => [x.id, x]));
      const cur = exAll();
      renderExternal({ ...exState.data, sources: cur.map((x) => ({ ...(x.id ? byId[x.id] || {} : {}), ...x, _typed_password: x.password || "" })) });
      exDirty();
    }
    if (e.target.matches("[data-xup]") && e.target.files[0]) {
      const file = e.target.files[0];
      $("exMsg").textContent = `загружаю ${file.name}…`;
      try {
        const data = await new Promise((ok, bad) => { const r = new FileReader(); r.onload = () => ok(String(r.result).split(",")[1]); r.onerror = bad; r.readAsDataURL(file); });
        const res = await api("/api/control/external/upload", { name: file.name, data });
        card.querySelector('[data-x="path"]').value = res.path;
        $("exMsg").textContent = `загружено: ${res.path} — «Сохранить»`;
      } catch (err) { $("exMsg").textContent = err.message; }
    }
  });
  $("exList").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-xgo]");
    const card = e.target.closest("[data-src]");
    if (!b || !card) return;
    const info = card.querySelector("[data-xinfo]");
    if (b.dataset.xgo === "del") {
      if (confirm("Убрать источник? Его ссылки перестанут мешать сбору после «Сохранить».")) { card.remove(); exDirty(); }
      return;
    }
    if (b.dataset.xgo === "sync") {
      info.textContent = "читаю…";
      try { const r = await api("/api/control/external/sync", { id: card.dataset.src }); renderExternal(r); $("exMsg").textContent = "обновлено"; }
      catch (err) { info.textContent = err.message; }
      return;
    }
    info.textContent = "проверяю…";
    try {
      const r = await api("/api/control/external/check", { source: exRead(card) });
      const parts = [];
      if (r.error) parts.push(`<span class="err">${esc(r.error)}</span>`);
      if (r.sheets) parts.push("листы: " + r.sheets.map((s) => `<b>${esc(s.name)}</b> (${fmt(s.rows)} строк; шапка: ${esc(s.header.join(", ") || "—")})`).join("; "));
      if (r.tables) parts.push("таблицы: " + r.tables.map((t) => `<b>${esc(t.name)}</b> (${esc(t.columns.join(", "))})`).join("; "));
      if (r.first_value !== undefined) parts.push(`первая запись: <code>${esc(JSON.stringify(r.first_value).slice(0, 300))}</code>`);
      if (r.found !== undefined) parts.push(`найдено ссылок и доменов: <b>${fmt(r.found)}</b>` + (r.sample && r.sample.length ? `: ${esc(r.sample.join(", "))}` : ""));
      info.innerHTML = parts.join("<br>");
    } catch (err) { info.textContent = err.message; }
  });
  $("exAdd").addEventListener("click", () => {
    const cur = exAll();
    cur.push({ name: `База ${cur.length + 1}`, kind: "xlsx", match: "auto", enabled: true });
    renderExternal({ ...(exState.data || { kinds: [] }), sources: cur });
    exDirty();
  });
  $("exSave").addEventListener("click", async () => {
    $("exSave").disabled = true; $("exMsg").textContent = "сохраняю и читаю изменившиеся…";
    try {
      const r = await api("/api/control/external", { sources: exAll() });
      renderExternal(r);
      const bad = (r.synced || []).filter((x) => x.error);
      $("exMsg").textContent = "сохранено" + ((r.synced || []).length ? `; прочитано источников: ${r.synced.length}` : "") + (bad.length ? `; с ошибкой: ${bad.length}` : "");
    } catch (err) { $("exMsg").textContent = err.message; $("exSave").disabled = false; }
  });
  $("exSyncAll").addEventListener("click", async () => {
    $("exMsg").textContent = "читаю все…";
    try { const r = await api("/api/control/external/sync", {}); renderExternal(r); $("exMsg").textContent = `обновлено источников: ${(r.synced || []).length}`; }
    catch (err) { $("exMsg").textContent = err.message; }
  });

  // --- критерии годных и удаления из базы (D-088) ----------------------------------------
  const crit = { data: null };
  const crNum = (v) => (v == null ? "" : String(v));
  function crCell(part, f, vals) {
    const n = (k) => `data-p="${part}" data-k="${k}"`;
    if (f.kind === "range") {
      return `<input type="number" step="${f.step || 1}" ${n(f.key + "_min")} value="${esc(crNum(vals[f.key + "_min"]))}" placeholder="от" style="width:72px">
        – <input type="number" step="${f.step || 1}" ${n(f.key + "_max")} value="${esc(crNum(vals[f.key + "_max"]))}" placeholder="до" style="width:72px">`;
    }
    if (f.kind === "flag") {
      const v = vals[f.key] || "";
      return `<select ${n(f.key)}><option value="">любое</option><option value="yes" ${v === "yes" ? "selected" : ""}>да</option>
        <option value="no" ${v === "no" ? "selected" : ""}>нет</option></select>`;
    }
    if (f.kind === "domains") {
      return `<textarea rows="2" ${n("domains_include")} placeholder="только эти сайты" style="width:180px">${esc((vals.domains_include || []).join("\n"))}</textarea>
        <textarea rows="2" ${n("domains_exclude")} placeholder="кроме этих" style="width:180px">${esc((vals.domains_exclude || []).join("\n"))}</textarea>`;
    }
    const chosen = vals.attrs || {};
    return crit.data.attrs.map((a) => {
      const on = chosen[a.name] || [];
      return `<details><summary>${esc(a.label)}${on.length ? `: <b>${on.length}</b>` : ""}</summary>`
        + Object.entries(a.values || {}).map(([v, t]) => `<label style="display:inline-block;margin-right:8px">
          <input type="checkbox" data-p="${part}" data-attr="${esc(a.name)}" value="${esc(v)}" ${on.includes(v) ? "checked" : ""}> ${esc(t)}</label>`).join("")
        + "</details>";
    }).join("");
  }
  function renderCriteria(d) {
    crit.data = d;
    $("crPath").textContent = d.path || "";
    let group = "";
    $("crTable").innerHTML = `<thead><tr><th>Параметр</th><th>Годные: в пределах</th><th>Удаление из базы: если всё совпало</th></tr></thead><tbody>`
      + d.fields.map((f) => {
        const head = f.group !== group ? `<tr><th colspan="3" style="text-align:left;padding-top:8px">${esc(group = f.group)}</th></tr>` : "";
        return head + `<tr><td title="${esc(f.help || "")}">${esc(f.label)}${f.unit ? `, <span class="muted">${esc(f.unit)}</span>` : ""}</td>
          <td>${crCell("good", f, d.good.values)}</td><td>${crCell("drop", f, d.drop.values)}</td></tr>`;
      }).join("") + "</tbody>";
    $("crGoodOn").checked = !!d.good.enabled; $("crDropOn").checked = !!d.drop.enabled; $("crDropAuto").checked = !!d.drop.auto;
    const st = d.stats;
    $("crStats").innerHTML = st ? `Сейчас: лиц ${fmt(st.faces)}, годных ${d.good.enabled ? "по критериям" : "по правилам анализа"} — <b>${fmt(st.good)}</b>`
      + (d.drop.enabled ? ` · под удаление: лиц ${fmt(st.drop_faces)}, снимков <b>${fmt(st.drop_photos)}</b>` : "")
      + (st.fresh ? "" : ' · <span class="muted">вердикты обновятся после «Сохранить» или следующего анализа</span>')
      : '<span class="muted">анализ ещё не запускался</span>';
    $("crDrop").disabled = !(d.drop.enabled && st && st.drop_photos);
    $("crSave").disabled = true;
  }
  function readCriteria() {
    const out = { good: { enabled: $("crGoodOn").checked, values: {} }, drop: { enabled: $("crDropOn").checked, auto: $("crDropAuto").checked, values: {} } };
    for (const el of document.querySelectorAll("#crTable [data-p]")) {
      const vals = out[el.dataset.p].values;
      if (el.dataset.attr) {
        if (el.checked) ((vals.attrs = vals.attrs || {})[el.dataset.attr] = vals.attrs[el.dataset.attr] || []).push(el.value);
      } else if (el.value !== "") vals[el.dataset.k] = el.tagName === "TEXTAREA" ? el.value.split("\n") : el.value;
    }
    return out;
  }
  async function loadCriteria() {
    try { renderCriteria(await api("/api/control/criteria")); }
    catch (e) { $("crTable").innerHTML = `<tr><td class="err">${esc(e.message)}</td></tr>`; }
  }
  const crDirty = () => { $("crSave").disabled = false; $("crMsg").textContent = "есть несохранённые правки"; };
  $("crTable").addEventListener("input", crDirty);
  $("crTable").addEventListener("change", crDirty);
  for (const id of ["crGoodOn", "crDropOn", "crDropAuto"]) $(id).addEventListener("change", crDirty);
  $("crSave").addEventListener("click", async () => {
    $("crSave").disabled = true; $("crMsg").textContent = "сохраняю и пересчитываю…";
    try {
      const r = await api("/api/control/criteria", readCriteria());
      renderCriteria(r);
      $("crMsg").textContent = r.recomputed ? `сохранено; пересчитано лиц: ${fmt(r.recomputed.faces)} за ${r.recomputed.seconds} с` : "сохранено";
    } catch (e) { $("crMsg").textContent = e.message; $("crSave").disabled = false; }
  });
  $("crDefaults").addEventListener("click", async () => {
    if (!confirm("Вернуть: годные — по правилам анализа (пороги из «Настроек анализа»), удаление из базы — выключено и пусто?")) return;
    try { renderCriteria(await api("/api/control/criteria", { reset: true })); $("crMsg").textContent = "годные — как правила анализа, удаление выключено"; }
    catch (e) { $("crMsg").textContent = e.message; }
  });
  $("crDrop").addEventListener("click", async () => {
    const n = crit.data && crit.data.stats ? crit.data.stats.drop_photos : 0;
    if (!confirm(`Убрать ${n} снимков в карантин collector/deleted/ по критериям удаления? Вернуть можно: python -m scraper restore-deleted`)) return;
    try {
      const r = await api("/api/control/criteria/drop", {});
      renderCriteria(r);
      $("crMsg").textContent = `в карантин: снимков ${fmt(r.dropped.photos)}, файлов ${fmt(r.dropped.files)}`;
    } catch (e) { $("crMsg").textContent = e.message; }
  });

  // --- карантин доменов после капчи (D-086) ----------------------------------------------
  function left(sec) {
    if (!sec) return "истёк — продолжится в течение минуты";
    const m = Math.ceil(sec / 60);
    return m >= 60 ? `ещё ${Math.floor(m / 60)} ч ${m % 60} мин` : `ещё ${m} мин`;
  }
  async function loadQuarantine() {
    let d;
    try { d = await api("/api/control/quarantine"); }
    catch (e) { $("qList").innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    $("qMinutes").textContent = d.minutes; $("qWait").textContent = d.wait_seconds;
    $("qAuto").textContent = !d.auto ? "только по кнопке (автопродолжение выключено в настройках)"
      : d.auto_held ? "на паузе: сбор остановили — продолжит сам после следующего запуска сбора" : "сам";
    $("qBadge").textContent = d.domains.length ? ` ${d.domains.length}` : "";
    $("qList").innerHTML = d.domains.length ? `<table><thead><tr><th>Домен</th><th>Карантин</th><th>Где остановились</th>
        <th>Страниц с капчей</th><th>Осталось ссылок</th><th>Разобрано</th><th>Капч всего</th><th></th></tr></thead><tbody>`
      + d.domains.map((q) => `<tr><td><b>${esc(q.domain)}</b></td>
        <td>${q.busy ? "собирается сейчас" : esc(left(q.left_seconds))}</td>
        <td>${q.stopped_url ? `<a href="${esc(q.stopped_url)}" target="_blank" rel="noopener">${esc(q.stopped_url.slice(0, 70))}</a>` : '<span class="muted">—</span>'}</td>
        <td>${fmt(q.captcha_pages)}</td><td>${fmt(q.left_pages)}</td><td>${fmt(q.parsed_pages)}</td><td>${fmt(q.captcha_hits)}</td>
        <td><button class="btn" data-qgo="${esc(q.domain)}" ${q.busy ? "disabled" : ""}
          title="Снять карантин и продолжить сбор этого домена с места остановки в новом браузере">Продолжить сейчас</button></td></tr>`).join("")
      + "</tbody></table>"
      : "в карантине никого — капчи не было или все домены уже продолжены";
    const ip = d.ip_blocked || [];
    $("ipList").innerHTML = ip.length ? `<table><thead><tr><th>Домен</th><th>Снова попробую</th><th>Ответ сайта</th>
        <th>Ждут ссылок</th><th>Разобрано</th><th></th></tr></thead><tbody>`
      + ip.map((r) => `<tr><td><b>${esc(r.domain)}</b></td><td>${r.left_seconds ? esc(left(r.left_seconds)) : "при следующем сборе"}</td>
        <td>${esc((r.note || "").replace(/^запрещено подключение с IP сервера: /, ""))}</td>
        <td>${fmt(r.left_pages)}</td><td>${fmt(r.parsed_pages)}</td>
        <td><button class="btn" data-ipretry="${esc(r.domain)}" title="Снять метку: ссылки сайта — снова в очередь">Попробовать снова</button></td></tr>`).join("")
      + "</tbody></table>"
      : "таких сайтов нет";
  }
  $("ipList").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-ipretry]");
    if (!b) return;
    b.disabled = true;
    try {
      const r = await api("/api/control/quarantine/ip-retry", { domain: b.dataset.ipretry });
      $("ipMsg").textContent = `${r.domain}: снова в очереди ссылок — ${r.reopened}`;
      loadQuarantine();
    } catch (err) { $("ipMsg").textContent = err.message; b.disabled = false; }
  });
  $("qList").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-qgo]");
    if (!b) return;
    b.disabled = true;
    try {
      const r = await api("/api/control/quarantine/resume", { domain: b.dataset.qgo, wait_captcha: $("qAttended").checked });
      $("qMsg").textContent = `${r.domain}: сбор продолжен (с ${r.start_urls} стр.) — задача в «Сейчас»`;
      refreshStatus(true);
      loadQuarantine();
    } catch (err) { $("qMsg").textContent = err.message; b.disabled = false; }
  });
  setInterval(() => { if (state.tab === "quarantine" && !document.hidden) loadQuarantine(); }, 30000);

  // --- категории сайтов (D-099) ----------------------------------------------------------
  const cat = { data: null, filter: "", q: "", timer: null };
  const catName = (code) => { const c = ((cat.data && cat.data.categories) || []).find((x) => x.code === code); return c ? c.name : ""; };
  function catOptions(withNone, selected) {
    const cats = (cat.data && cat.data.categories) || [];
    return (withNone ? `<option value="">${esc(withNone)}</option>` : "")
      + cats.map((c) => `<option value="${c.code}" ${c.code === selected ? "selected" : ""}>${c.code}. ${esc(c.name)}</option>`).join("");
  }
  function renderCategories(d) {
    cat.data = d;
    $("catChips").innerHTML = d.categories.map((c) => `<button class="btn" data-cchip="${c.code}" title="${esc(c.description)}">
        ${c.code}. ${esc(c.name)} <span class="muted">· сайтов ${fmt(c.stats.domains)} · фото ${fmt(c.stats.images)}</span></button>`).join("");
    const f = $("catFilter");
    f.innerHTML = `<option value="">все сайты (${fmt(d.total)})</option><option value="none">без категории (${fmt(d.unlabelled)})</option>`
      + `<option value="doubt">сомнительные — модель не уверена (${fmt(d.doubtful)})</option>`
      + d.categories.map((c) => `<option value="${c.code}">${c.code}. ${esc(c.name)} (${fmt(c.stats.domains)})</option>`).join("");
    f.value = cat.filter;
    if (!$("catBulk").options.length) {
      $("catBulk").innerHTML = catOptions("— снять ручную категорию —");
      $("catLinesDefault").innerHTML = catOptions("— пропустить строку —");
    }
    const src = d.sources || {};
    $("catInfo").textContent = `показано ${fmt(d.shown)} из ${fmt(d.matched)} · меток ссылок ${fmt(d.link_labels)}`;
    $("catBody").innerHTML = d.sites.map((s) => {
      const conf = s.confidence == null ? "" : `${Math.round(s.confidence * 100)}%`;
      const doubt = s.source === "model" && s.confidence != null && s.confidence < (d.doubt_below || 0.6);
      const hint = s.category == null && s.suggest ? `подсказка: ${s.suggest}. ${esc(catName(s.suggest))}` : "";
      return `<tr data-cdom="${esc(s.domain)}"><td><input type="checkbox" data-cpick></td><td data-cdomain="${esc(s.domain)}" title="Пустые шаблоны адресов этого сайта — ниже">${esc(s.domain)}</td>
        <td>${fmt(s.images)}</td><td>${fmt(s.pages)}</td>
        <td><select data-cset style="width:auto;min-width:220px">${catOptions("—", s.category)}</select></td>
        <td>${s.source ? esc(src[s.source] || s.source) : '<span class="muted">—</span>'}</td>
        <td class="${doubt ? "err" : ""}">${conf}</td><td class="small muted">${esc(s.reason || hint)}</td></tr>`;
    }).join("") || '<tr><td colspan="8" class="muted">сайтов нет</td></tr>';
    $("catAll").checked = false;
    $("catBulkGo").disabled = true;
  }
  const catSeq = PP.latest();  // поиск с задержкой: ответ на прежний текст не затирает новый
  async function loadCategories() {
    const qs = new URLSearchParams({ category: cat.filter, q: cat.q });
    const seq = catSeq.next();
    try {
      const d = await api(`/api/control/categories?${qs}`);
      if (catSeq.current(seq)) renderCategories(d);
    } catch (e) { if (catSeq.current(seq)) $("catBody").innerHTML = `<tr><td colspan="8" class="err">${esc(e.message)}</td></tr>`; }
  }
  async function catSet(domains, category, msg) {
    try {
      const r = await api("/api/control/categories/set", { domains, category: category || null });
      $("catMsg").textContent = msg || `изменено: ${fmt(r.changed)}`;
      loadCategories();
    } catch (e) { $("catMsg").textContent = e.message; }
  }
  const catPicked = () => [...document.querySelectorAll("#catBody [data-cpick]:checked")].map((x) => x.closest("tr").dataset.cdom);
  $("catFilter").addEventListener("change", (e) => { cat.filter = e.target.value; loadCategories(); });
  $("catQ").addEventListener("input", (e) => { cat.q = e.target.value; clearTimeout(cat.timer); cat.timer = setTimeout(loadCategories, 300); });
  $("catChips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-cchip]");
    if (b) { cat.filter = b.dataset.cchip; loadCategories(); }
  });
  $("catBody").addEventListener("change", (e) => {
    const tr = e.target.closest("tr[data-cdom]");
    if (!tr) return;
    if (e.target.matches("[data-cset]")) {
      const v = e.target.value;
      catSet([tr.dataset.cdom], v, v ? `${tr.dataset.cdom}: ${v}. ${catName(Number(v))}` : `${tr.dataset.cdom}: категория снята`);
    }
    if (e.target.matches("[data-cpick]")) $("catBulkGo").disabled = !catPicked().length;
  });
  $("catAll").addEventListener("change", (e) => {
    document.querySelectorAll("#catBody [data-cpick]").forEach((x) => { x.checked = e.target.checked; });
    $("catBulkGo").disabled = !catPicked().length;
  });
  $("catBulkGo").addEventListener("click", () => {
    const picked = catPicked();
    const v = $("catBulk").value;
    if (picked.length && confirm(`${v ? `Категория «${v}. ${catName(Number(v))}»` : "Снять категорию"} — сайтов: ${picked.length}?`)) catSet(picked, v);
  });
  function fillTask(kindId, field, text, extra) {
    openTask(kindId);
    const ta = $(`f-${kindId}-${field}`);
    if (ta) { ta.value = text; ta.dataset.edited = "1"; ta.dispatchEvent(new Event("input", { bubbles: true })); ta.focus(); }
    for (const [k, v] of Object.entries(extra || {})) {
      const el = $(`f-${kindId}-${k}`);
      if (el) { el.value = v; el.dispatchEvent(new Event("change", { bubbles: true })); }
    }
  }
  function catShown() {
    return ((cat.data && cat.data.sites) || []).map((s) => (s.category ? `https://${s.domain}/ #${s.category}` : `https://${s.domain}/`));
  }
  $("catModel").addEventListener("click", () => openTask("categorize"));
  $("catCollect").addEventListener("click", () => {
    const lines = catShown();
    if (!lines.length) { $("catMsg").textContent = "сайтов нет"; return; }
    fillTask("collect", "urls", lines.join("\n"));
  });
  // сайты фильтра — ДОБАВИТЬ к списку бесконечного парсинга (как «Бесконечный парсинг» на главной);
  // раньше форма задачи заполнялась только ими, и запуск заменял весь прежний список
  $("catMonitor").addEventListener("click", async () => {
    const lines = catShown();
    if (!lines.length) { $("catMsg").textContent = "сайтов нет"; return; }
    if (!confirm(`Добавить сайтов: ${lines.length} в бесконечный парсинг? Прежний список остаётся; идущий парсинг подхватит их на ходу.`)) return;
    try {
      const r = await api("/api/control/quick-links", { mode: "forever", lines: lines.join("\n") });
      $("catMsg").textContent = `в бесконечном парсинге сайтов: ${fmt(r.total)} (добавлено ${fmt(r.added)})`
        + (r.started ? " — парсинг запущен" : " — идущий подхватит на ходу");
      refreshStatus(true);
    } catch (e) { $("catMsg").textContent = e.message; }
  });
  $("catLinesGo").addEventListener("click", async () => {
    try {
      const r = await api("/api/control/categories/add", { lines: $("catLines").value, category: $("catLinesDefault").value || null });
      $("catLinesMsg").textContent = `записано меток: ${fmt(r.labelled)}` + (r.without_category ? ` · без категории пропущено: ${fmt(r.without_category)}` : "");
      loadCategories();
    } catch (e) { $("catLinesMsg").textContent = e.message; }
  });

  // --- служебные задачи (F15), карантин файлов, пустые шаблоны адресов ---------------------------------
  // Задачи берутся из каталога сервера: нет такой задачи (старый сервер) — нет и кнопки.
  const TOOLS = [
    [["restore_deleted"], "Вернуть фото из карантина", "Снимки из collector/deleted/ — обратно в базу (python -m scraper restore-deleted)"],
    [["dedup_photos"], "Убрать дубли фото", "Одинаковые снимки — в карантин, остаётся лучшая копия (python -m scraper dedup photos)"],
    [["redetect", "analyze_redetect"], "Повторный поиск лиц", "Заново найти лица на уже разобранных снимках новыми детекторами; ручная разметка сохраняется"],
    [["bg_report"], "PDF-отчёт по фону", "До / после белого фона на годных лицах → export/background-report-….pdf"],
    [["export_best"], "Лучшие кадры людей", "export/best/ + manifest — по лучшему кадру на человека"],
  ];
  const PURGE_IDS = ["quarantine_purge", "purge_quarantine"];
  const findKind = (ids) => (state.catalog ? state.catalog.kinds.find((k) => ids.includes(k.id)) : null);
  function renderTools() {
    const btns = TOOLS.map(([ids, label, help]) => {
      const k = findKind(ids);
      return k ? `<button class="btn" data-open="${esc(k.id)}" title="${esc(help)}">${esc(label)}</button>` : "";
    }).filter(Boolean);
    $("toolsBtns").innerHTML = btns.join(" ");
    $("toolsCard").hidden = !btns.length;
    $("qfPurge").hidden = !findKind(PURGE_IDS);
  }

  // объём карантина — из /api/overview (quarantine: {files, bytes, oldest, older_than: {"30": {files, bytes}}})
  async function quarantineSummary() {
    const ov = await api("/api/overview");
    return ov.quarantine || ov.quarantine_files || null;
  }
  async function refreshQuarantineFiles() {
    let q;
    try { q = await quarantineSummary(); } catch (e) { $("qfLine").innerHTML = `<span class="err">${esc(e.message)}</span>`; return; }
    if (!q) { $("qfCard").hidden = true; return; }  // сервер ещё не считает объём карантина
    $("qfCard").hidden = false;
    const old = (q.older_than && q.older_than["30"]) || null;
    $("qfLine").innerHTML = `Всего: <b>${fmt(q.files)}</b> файлов, <b>${esc(PP.bytes(q.bytes))}</b>`
      + (q.oldest ? ` · самый старый — ${esc(new Date(q.oldest).toLocaleDateString("ru-RU"))}` : "")
      + (old ? ` · старше 30 дней: <b>${fmt(old.files)}</b> файлов, <b>${esc(PP.bytes(old.bytes))}</b>` : "");
  }
  $("qfRefresh").addEventListener("click", refreshQuarantineFiles);
  $("qfPurge").addEventListener("click", async () => {
    const kind = findKind(PURGE_IDS);
    if (!kind) return;
    $("qfPurge").disabled = true;
    try {
      const q = await quarantineSummary();
      const old = q && q.older_than && q.older_than["30"];
      if (!old || !old.files) { alert("В карантине нет файлов старше 30 дней — удалять нечего."); return; }
      if (!confirm(`Удалить с диска файлы карантина старше 30 дней: ${fmt(old.files)} файлов, ${PP.bytes(old.bytes)}?\n\n`
        + "Это необратимо: удалённые файлы вернуть будет нельзя (restore-deleted их уже не найдёт). "
        + "Файлы моложе 30 дней остаются.")) return;
      const params = {};
      for (const p of kind.params) {
        if (/older|days|age/.test(p.name)) {
          if (p.kind === "choice") { const c = (p.choices || []).find(([v]) => /^30\D?$/.test(v) || v === "30d"); if (c) params[p.name] = c[0]; }
          else if (p.kind === "text") params[p.name] = "30d";
          else params[p.name] = 30;
        } else if (p.kind === "flag" && /^(yes|confirm|apply)$/.test(p.name)) params[p.name] = true;
      }
      if (kind.confirm) {
        const word = prompt(`Введите «${kind.confirm}», чтобы удалить файлы безвозвратно.`);
        if (word == null) return;
        params._confirm = word.trim().toLowerCase();
      }
      const t = await api("/api/control/tasks", { kind: kind.id, params });
      showTask(t.id, t);
      refreshStatus(true);
    } catch (e) { alert(e.message); }
    finally { $("qfPurge").disabled = false; }
  });

  // пустые шаблоны адресов (F2): GET /api/control/empty-patterns[?domain=…] → {items: [{domain, pattern, pages, photos, deferred}]}
  const epSeq = PP.latest();
  async function loadEmptyPatterns() {
    const domain = $("epDomain").value.trim().toLowerCase();
    const seq = epSeq.next();
    let d;
    try { d = await api("/api/control/empty-patterns" + (domain ? `?domain=${encodeURIComponent(domain)}` : "")); }
    catch (e) {
      if (!epSeq.current(seq)) return;
      if (e.status === 404 || e.status === 501) { $("epCard").hidden = true; return; }  // старый сервер — без списка
      $("epCard").hidden = false;
      $("epList").innerHTML = `<span class="err">${esc(e.message)}</span>`;
      return;
    }
    if (!epSeq.current(seq)) return;
    $("epCard").hidden = false;
    const items = d.items || [];
    $("epList").innerHTML = items.length ? `<table><thead><tr><th>Домен</th><th>Шаблон адреса</th><th>Страниц</th><th>Фото</th><th>Очередь</th></tr></thead><tbody>`
      + items.map((x) => `<tr><td>${esc(x.domain || domain)}</td><td class="mono">${esc(x.pattern)}</td><td>${fmt(x.pages)}</td>`
        + `<td>${fmt(x.photos)}</td><td>${x.deferred ? "в конце очереди" : '<span class="muted">—</span>'}</td></tr>`).join("") + "</tbody></table>"
      : `<span class="muted">${domain ? `у ${esc(domain)} пустых шаблонов нет` : "пустых шаблонов нет"}</span>`;
  }
  $("epGo").addEventListener("click", loadEmptyPatterns);
  $("epDomain").addEventListener("keydown", (e) => { if (e.key === "Enter") loadEmptyPatterns(); });
  $("catBody").addEventListener("click", (e) => {
    const td = e.target.closest("td[data-cdomain]");
    if (!td || $("epCard").hidden) return;
    $("epDomain").value = td.dataset.cdomain;
    loadEmptyPatterns();
    $("epCard").scrollIntoView({ block: "nearest", behavior: "smooth" });
  });

  // --- программа как служба на сервере (без окна): другие подсказки про капчу ----------------------------
  let serviceMode = false;
  async function detectService() {
    try { serviceMode = Boolean((await api("/api/health")).service); } catch (_e) { return; }
    if (!serviceMode) return;
    $("logCaptcha").textContent = "Сбор ждёт капчу, но программа работает службой на сервере — окна нет. Страница с капчей "
      + "отложится, домен уйдёт в «Карантин (капча)» и продолжится позже сам.";
    const note = document.querySelector("#taskGroups .note[data-collect-note]");
    if (note) note.textContent = SERVICE_COLLECT_NOTE;
  }
  const SERVICE_COLLECT_NOTE = "Программа работает службой на сервере: браузер сбора — без окна. Если сайт покажет капчу или "
    + "попросит войти, страница отложится, а домен уйдёт в «Карантин (капча)» и продолжится позже — сам или кнопкой там.";

  // --- сводка «Сейчас» --------------------------------------------------------------------
  function jobsPending(a) {
    let pending = 0, failed = 0;
    for (const st of Object.values((a && a.jobs) || {})) { pending += (st.pending || 0) + (st.in_progress || 0); failed += st.failed || 0; }
    return { pending, failed };
  }

  function renderStatus(s) {
    state.status = s;
    if (window.ppAppBar) window.ppAppBar.update(s);
    const c = s.collector || {}, a = s.analysis || {}, q = s.queue || {}, links = s.links || {};
    const bg = a.background || {}, fg = a.foreground || {};
    const jp = jobsPending(a);
    const ours = (s.tasks || []).filter((t) => t.running);
    $("runBadge").textContent = ours.length ? String(ours.length) : "";
    const stats = [];
    stats.push({ l: "Сбор", n: c.running ? (c.purpose === "watch" ? "автосбор" : "идёт") : "не идёт",
      s: c.running ? `pid ${c.pid || "?"}${c.since ? ", с " + c.since : ""}${c.stop_requested ? " · останавливается" : ""}`
        : `страниц разобрано ${fmt(links.parsed)}`, cls: c.running ? "live" : "" });
    const qs = q.error ? "база занята" : `можно сейчас${q.whole_site ? " (весь сайт)" : ""}; всего ждут ${fmt(q.waiting)}`
      + (q.other_sites_waiting ? `, из них на других сайтах ${fmt(q.other_sites_waiting)}` : "");
    stats.push({ l: "Очередь", n: fmt(q.due_now), s: qs,
      cls: !c.running && q.due_now ? "warn" : "" });
    stats.push({ l: "Анализ лиц", n: bg.running ? "в фоне" : fg.running ? "идёт" : "не идёт",
      s: jp.pending ? `заданий ждут: ${fmt(jp.pending)}` : a.db ? a.db : "новых заданий нет",
      cls: bg.running || fg.running ? "live" : jp.pending ? "warn" : "" });
    stats.push({ l: "Годных лиц", n: fmt(a.faces_kept), href: "/review#tab=found",
      s: `всего лиц ${fmt(a.faces)}, людей ${fmt(a.persons)}` + (a.faces_pending ? `; ещё ${fmt(a.faces_pending)} ждут анализа поворота` : "") });
    stats.push({ l: "Ждут разметки", n: fmt(a.review_open_faces), s: `ручных меток ${fmt(a.manual_labels)}`, href: "/review#tab=label",
      cls: a.review_open_faces ? "warn" : "" });
    if (s.disk_free_mb != null) stats.push({ l: "Свободно на диске", n: `${fmt(Math.round(s.disk_free_mb / 1024))} ГБ`, s: "" ,
      cls: s.disk_free_mb < 2048 ? "warn" : "" });
    $("stats").innerHTML = stats.map((x) => `<div class="stat ${x.cls || ""}">${x.href ? `<a href="${x.href}" style="color:inherit;text-decoration:none">` : ""}`
      + `<div class="l">${esc(x.l)}</div><div class="n">${esc(x.n)}</div><div class="s">${esc(x.s)}</div>${x.href ? "</a>" : ""}</div>`).join("");
    renderNext(s, jp);
    renderProcs(s, ours);
    const p = s.paths || {};
    $("paths").innerHTML = [["Данные", p.data], ["Папки фото", p.photos], ["Выгрузки", p.export], ["Очередь (queue.txt)", p.queue_file],
      ["Журналы задач", p.tasks]].filter((x) => x[1]).map(([k, v]) => `${esc(k)}: <code>${esc(v)}</code>`).join("<br>");
  }

  function renderNext(s, jp) {
    const c = s.collector || {}, a = s.analysis || {}, q = s.queue || {}, links = s.links || {}, m = s.models || {};
    const out = [];
    const open = (kind, text) => `<button class="link" data-open="${kind}">${esc(text)}</button>`;
    if (!s.db_exists || !links.total) {
      out.push(["Начните со сбора: вставьте ссылки или домены — или загрузите .txt / .xlsx со списком.", open("collect", "Собрать по ссылкам"), "шаг 1"]);
    }
    if (c.running) {
      out.push([`Идёт ${c.purpose === "watch" ? "автосбор" : "сбор"}. ` + (serviceMode
        ? "Браузер — на сервере без окна: домены с капчей уходят в «Карантин (капча)»."
        : "Окно браузера — на этом компьютере: если сайт покажет капчу, пройдите её там, сбор ждёт."),
        open("stop_collector", "Остановить сбор"), "сейчас"]);
    } else if (q.due_now) {
      out.push([`В очереди ${fmt(q.due_now)} страниц можно разобрать сейчас.`, open("queue", "Разобрать очередь"), "сбор"]);
    }
    if (!c.running && !q.whole_site && q.own_sites_due > q.due_now) {
      out.push([`Страниц ваших сайтов можно разобрать сейчас целиком: ${fmt(q.own_sites_due)}. Возьмёт «Разобрать очередь» с галкой `
        + `«Весь сайт»; ссылки на другие сайты (${fmt(q.other_sites_waiting || 0)}) при этом ждут.`, open("queue", "Разобрать очередь"), "сбор"]);
    }
    if (q.queue_file_not_imported) {
      out.push([`В queue.txt ${fmt(q.queue_file_not_imported)} новых ссылок — «Разобрать очередь» подхватит их сама.`, open("queue", "Разобрать очередь"), "сбор"]);
    }
    if (m.installed === false) {
      out.push(["Анализ лиц не установлен — обновление поставит библиотеки и модели.", open("upgrade", "Обновить программу"), "установка"]);
    } else if (m.missing && m.missing.length) {
      out.push([`Не хватает весов моделей: ${m.missing.length} (${m.missing.slice(0, 4).join(", ")}${m.missing.length > 4 ? "…" : ""}).`,
        open("models_download", "Скачать веса"), "модели"]);
    }
    const bg = a.background || {}, fg = a.foreground || {};
    if (bg.running || fg.running) {
      out.push([`Анализ лиц идёт${bg.running ? " в фоне" : ""}${jp.pending ? `: ждут ${fmt(jp.pending)} заданий` : ""}. Новые лица появляются в «Лица» по ходу.`,
        `<button class="link" data-ext="analysis">Журнал анализа</button>`, "сейчас"]);
    } else if (jp.pending) {
      out.push([`Ждут анализа ${fmt(jp.pending)} заданий.`, open("analyze", "Анализ лиц — разово"), "анализ"]);
    }
    if (jp.failed) out.push([`Заданий анализа с ошибкой: ${fmt(jp.failed)} — подробности в «Обзор сбора» → «Ошибки».`, `<a href="/#tab=errors">Ошибки</a>`, "внимание"]);
    if (a.faces_kept) {
      out.push([`Готово годных лиц: ${fmt(a.faces_kept)}. Посмотреть и отобрать — «Лица»; выгрузить — zip.`,
        `<a href="/review#tab=found">Лица</a> · ${open("export_zip", "Выгрузить zip")}`, "результат"]);
    }
    if (a.review_open_faces) {
      out.push([`Модели спорят по ${fmt(a.review_open_faces)} лицам — ответы улучшат ансамбль.`, `<a href="/review#tab=label">Разметить</a>`, "разметка"]);
    }
    if (!out.length) out.push(["Всё спокойно: ничего не идёт и не ждёт.", open("collect", "Собрать ещё"), "ok"]);
    $("next").innerHTML = out.map(([text, act, tag]) => `<li><span class="tag ${tag === "результат" || tag === "ok" ? "ok" : tag === "внимание" || tag === "модели" ? "warn" : ""}">${esc(tag)}</span>`
      + `<span class="what">${esc(text)}</span><span>${act}</span></li>`).join("");
  }

  function renderProcs(s, ours) {
    const c = s.collector || {}, a = s.analysis || {};
    const rows = [];
    for (const t of ours) {
      if (t.conflict === "collector") continue;  // сбор и автопродолжения — в карточке «Сбор» (D-124)
      rows.push(`<div class="proc"><span class="st ${t.status}">${esc(STATUS[t.status] || t.status)}</span><span class="what"><b>${esc(t.title)}</b>`
        + ` <span class="muted small">с ${when(t.started_at)}, ${dur(taskSeconds(t))}</span></span>`
        + `<button class="btn" data-view="${t.id}">Журнал</button>`
        + (t.conflict === "collector" && t.status === "running" ? ` <button class="btn" data-open="tune" title="Вкладки, лимиты, пауза, сайты — без перезапуска">Параметры на ходу</button>` : "")
        + `</div>`);
    }
    const oursCollector = ours.some((t) => t.conflict === "collector");
    if (false && c.running && !oursCollector) {  // сбор не отсюда — тоже в карточке «Сбор»
      rows.push(`<div class="proc"><span class="st running">идёт</span><span class="what"><b>${c.purpose === "watch" ? "Автосбор" : "Сбор"}</b>`
        + ` <span class="muted small">запущен не отсюда (меню / терминал), pid ${esc(c.pid || "?")}${c.since ? ", с " + esc(c.since) : ""}</span></span>`
        + `<button class="btn" data-ext="console">Терминал</button> <button class="btn" data-open="tune" title="Вкладки, лимиты, пауза, сайты — без перезапуска">Параметры на ходу</button> <button class="btn danger" data-open="stop_collector">Остановить</button></div>`);
    }
    const bg = a.background || {}, fg = a.foreground || {};
    if (bg.running) {
      rows.push(`<div class="proc"><span class="st running">идёт</span><span class="what"><b>Анализ лиц в фоне</b>`
        + ` <span class="muted small">pid ${esc(bg.pid || "?")}${bg.since ? ", с " + esc(bg.since) : ""}; запускается сбором сам и сам заканчивает</span></span>`
        + `<button class="btn" data-ext="analysis">Журнал</button> <button class="btn danger" data-bgstop="1">Остановить</button></div>`);
    } else if (fg.running && !ours.some((t) => t.conflict === "analysis")) {
      rows.push(`<div class="proc"><span class="st running">идёт</span><span class="what"><b>Анализ лиц</b>`
        + ` <span class="muted small">запущен не отсюда, pid ${esc(fg.pid || "?")}</span></span></div>`);
    }
    $("procs").innerHTML = rows.length ? rows.join("") : `<span class="muted">Ничего не идёт.</span>`;
    // бейдж «идёт» в карточках задач
    for (const node of document.querySelectorAll("details.task")) {
      const run = ours.find((t) => t.kind === node.dataset.kind);
      const badge = node.querySelector(".run");
      if (badge) badge.hidden = !run;
    }
  }

  document.addEventListener("click", async (e) => {
    const openBtn = e.target.closest("[data-open]");
    if (openBtn) { e.preventDefault(); openTask(openBtn.dataset.open); return; }
    const view = e.target.closest("[data-view]");
    if (view) { e.preventDefault(); showTask(view.dataset.view); return; }
    const ext = e.target.closest("[data-ext]");
    if (ext) { e.preventDefault(); showExternal(ext.dataset.ext); return; }
    const bgstop = e.target.closest("[data-bgstop]");
    if (bgstop) {
      e.preventDefault();
      if (!confirm("Остановить фоновый анализ? Сделанное сохранено; продолжится при следующем сборе или задачей «Анализ лиц».")) return;
      try { await api("/api/control/background/stop", {}); } catch (err) { alert(err.message); }
      refreshStatus(true);
    }
  });

  // --- карточка «Сбор» (D-124): что идёт, параметры на ходу, автопродолжение, «Остановить всё», события --------
  const UNLIMITED_DEPTH = 1000000;
  const col = { data: null, formBuilt: false, timer: null, loading: false };

  function logStamp(at) {  // «05.12.2026 08:19:46 UTC» → местное время
    const m = /^(\d\d)\.(\d\d)\.(\d{4}) (\d\d):(\d\d):(\d\d)/.exec(at || "");
    if (!m) return esc(at || "");
    return when(Date.UTC(+m[3], +m[2] - 1, +m[1], +m[4], +m[5], +m[6]) / 1000);
  }

  function buildColForm(specs) {
    const parts = [];
    for (const sp of specs) {
      if (sp.key === "paused") continue;  // пауза — кнопкой в заголовке
      const id = `colv_${sp.key}`;
      let input;
      if (sp.kind === "bool") {
        input = `<select id="${id}" data-key="${sp.key}"><option value="">как при запуске</option><option value="on">да</option><option value="off">нет</option></select>`;
      } else if (sp.kind === "choice") {
        input = `<select id="${id}" data-key="${sp.key}"><option value="">как при запуске</option>`
          + sp.choices.map((c) => `<option value="${esc(c)}">${esc({ ignore: "пропускать", frames: "кадры с лицами" }[c] || c)}</option>`).join("") + `</select>`;
      } else {
        input = `<input id="${id}" data-key="${sp.key}" inputmode="decimal" placeholder="как при запуске">`;
      }
      if (sp.key === "depth") {
        input += ` <label style="flex-direction:row;gap:4px"><input type="checkbox" id="colWhole"> весь сайт</label>`;
      }
      parts.push(`<label title="${esc(sp.help || "")}"><span>${esc(sp.label)} <span class="set" id="${id}_now"></span></span>${input}</label>`);
    }
    $("colForm").innerHTML = parts.join("");
    $("colWhole").addEventListener("change", () => { $("colv_depth").disabled = $("colWhole").checked; });
    col.formBuilt = true;
  }

  function showVal(key, v) {
    if (v === true) return "да";
    if (v === false) return "нет";
    if (key === "depth" && v >= UNLIMITED_DEPTH) return "весь сайт";
    if (key === "time_limit") return v ? dur(v) : "без лимита";
    if (key === "max_images" && !v) return "без предела";
    return String(v);
  }

  // вкладки сбора (D-126): сколько работает, почему не больше, график за 10 минут, процессор по группам
  function sparkline(series) {
    const W = 260, H = 44, rows = [["allowed", "var(--muted, #999)", "разрешено"], ["busy", "var(--accent, #2a7)", "грузят страницу"],
      ["pages_per_min", "#c80", "страниц в минуту"]];
    const n = Math.max(0, ...rows.map(([k]) => (series[k] || []).length));
    if (n < 2) return "";
    const tabsMax = Math.max(1, ...["allowed", "alive", "busy"].flatMap((k) => (series[k] || []).filter((v) => v != null)));
    const out = rows.map(([key, color]) => {
      const vals = series[key] || [];
      const top = key === "pages_per_min" ? Math.max(1, ...vals.filter((v) => v != null)) : tabsMax;
      const pts = vals.map((v, i) => v == null ? null : `${(i * (W - 2) / (n - 1) + 1).toFixed(1)},${(H - 2 - (v / top) * (H - 4)).toFixed(1)}`)
        .filter(Boolean).join(" ");
      return pts ? `<polyline fill="none" stroke="${color}" stroke-width="1.5"${key === "pages_per_min" ? ' stroke-dasharray="3 2"' : ""} points="${pts}"/>` : "";
    }).join("");
    const legend = rows.map(([, color, title]) => `<span style="color:${color}">—</span> ${title}`).join(" · ");
    return `<div class="spark"><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="вкладки за 10 минут">${out}</svg>`
      + `<div class="muted small">${legend}</div></div>`;
  }

  function tabsMetrics(m) {
    const parts = [`<div>${esc(m.summary)}</div>`, `<div><b>Почему не больше:</b> ${esc(m.why)}</div>`];
    const cores = (m.cores || []).filter((c) => c.value != null).map((c) => `${esc(c.title)} ${fmt(c.value)}`).join(", ");
    const mach = [m.cpu != null ? `процессор машины ${Math.round(m.cpu * 100)} %` : "",
      cores ? `ядер: ${cores}` : "", m.mem_available_mb != null ? `свободно памяти ${fmt(Math.round(m.mem_available_mb / 1024))} ГБ` : "",
      m.psi_cpu != null ? `ожидание процессора ${Math.round(m.psi_cpu * 100)} %` : ""].filter(Boolean).join(" · ");
    if (mach) parts.push(`<div class="muted">${mach}</div>`);
    const hosts = Object.entries(m.hosts || {});
    if (hosts.length > 1 || (hosts.length && hosts[0][1].tabs)) {
      parts.push(`<div class="muted">Браузеры: ` + hosts.map(([n, h]) => `№${esc(n)} — вкладок ${fmt(h.tabs)}, главный процесс ${fmt(h.main_cpu)} ядра, `
        + `драйверы ${fmt(h.drivers_cpu)}, ${fmt(h.rss_mb)} МБ`).join("; ")
        + (m.browsers_note ? `. ${esc(m.browsers_note)}` : "") + `</div>`);
    }
    parts.push(sparkline(m.series || {}));
    return `<div class="tabs-metrics">${parts.join("")}</div>`;
  }

  function renderCollect(d) {
    col.data = d;
    if (!col.formBuilt && d.specs) buildColForm(d.specs);
    const running = d.running;
    const live = (d.collects[0] || {}).values || {};
    const paused = d.collects.some((c) => (c.values || {}).paused);
    $("colState").className = "st small " + (running ? "running" : "stopped");
    $("colState").textContent = running ? (paused ? "на паузе" : "идёт") : "не идёт";
    $("colBtns").innerHTML = running
      ? `<button class="btn" id="colPause">${paused ? "Продолжить" : "Пауза"}</button>
         <button class="btn danger" id="colStop" title="Сбор и автопродолжения после капчи: текущие страницы дособираются">Остановить всё</button>
         <button class="btn danger" id="colStopNow" title="Сразу: текущие страницы вернутся в очередь">Сразу</button>`
      : `<button class="btn primary" data-open="queue">Разобрать очередь</button> <button class="btn" data-open="collect">Собрать по ссылкам</button>`;
    // что идёт
    const q = (state.status && state.status.queue) || {};
    const lines = [];
    for (const c of d.collects) {
      lines.push(`<div><b>Сбор${d.collects.length > 1 ? " №" + c.number : ""}</b> — ${esc(c.purpose || "сбор")}`
        + (c.started_at ? `, с ${when(c.started_at)} (${dur(Date.now() / 1000 - c.started_at)})` : "")
        + (c.tabs_allowed ? ` · вкладок сейчас: <b>${fmt(c.tabs_allowed)}</b>${c.values && c.values.tabs ? " из " + fmt(c.values.tabs) : ""}` : "")
        + (c.changed ? ` · <span class="muted">изменено на ходу: ${esc(c.changed)}</span>` : "") + `</div>`);
      if (c.metrics) lines.push(tabsMetrics(c.metrics));
    }
    for (const t of d.tasks) {
      lines.push(`<div>«${esc(t.title)}» — ${esc(STATUS[t.status] || t.status)} <button class="link" data-view="${esc(t.id)}">журнал</button></div>`);
    }
    if (running) {
      lines.push(`<div>Скорость за ${d.speed.window_min} мин: <b>${fmt(d.speed.pages_per_min)}</b> стр/мин, <b>${fmt(d.speed.photos_per_min)}</b> фото/мин</div>`);
    }
    lines.push(`<div>Очередь: можно разобрать сейчас <b>${fmt(q.due_now)}</b>, всего ждут ${fmt(q.waiting)}</div>`);
    if (d.active.length) {
      lines.push(`<div>Открыто сейчас:</div><ol class="active-pages">` + d.active.map((a) =>
        `<li><b>${esc(a.domain || "")}</b> — <a href="${esc(a.url)}" target="_blank" rel="noopener">${esc(a.url.slice(0, 90))}</a>`
        + (a.seconds != null ? ` <span class="muted">${dur(a.seconds)}</span>` : "") + `</li>`).join("") + `</ol>`);
    }
    $("colNow").className = "small";
    $("colNow").innerHTML = lines.join("");
    // автопродолжение — одной строкой
    const a = d.auto_resume;
    let auto = "Автопродолжение после капчи: ";
    if (!a.enabled) auto += "выключено в настройках";
    else if (a.held) auto += `<b>на паузе</b> (${esc(a.held.reason || "сбор остановили")}) <button class="btn" id="colAutoGo">Разрешить</button>`;
    else {
      auto += a.running.length ? `продолжаю ${a.running.length === 1 ? "" : a.running.length + " сбора: "}`
        + a.running.map((r) => `${esc(r.sites)} <button class="link" data-view="${esc(r.id)}">журнал</button>`).join("; ") : "сейчас никого";
      auto += ` <button class="btn" id="colAutoHold" title="Не запускать новые сборы после карантина, пока не разрешите">Пауза</button>`;
    }
    if (a.waiting.length) auto += ` · ждут места: ${a.waiting.length} (${esc(a.waiting.slice(0, 5).join(", "))}${a.waiting.length > 5 ? " …" : ""})`;
    auto += ` · <button class="link" data-tab-go="quarantine">карантин</button>`;
    $("colAuto").innerHTML = auto;
    // параметры
    $("colTune").hidden = !running;
    for (const sp of d.specs || []) {
      const now = $(`colv_${sp.key}_now`);
      if (now) now.textContent = sp.key in live ? `сейчас: ${showVal(sp.key, live[sp.key])}` : "";
    }
    $("colWhich").innerHTML = d.collects.length > 1
      ? `К какому сбору: <select id="colCollect"><option value="all">ко всем</option>`
        + d.collects.map((c) => `<option value="${c.number}">№${c.number} — ${esc(c.purpose || "")}</option>`).join("") + `</select>`
      : "";
    $("colPaused").innerHTML = d.paused_sites.length ? "на паузе: " + d.paused_sites.map((x) =>
      `${esc(x)} <button class="link" data-unpause="${esc(x)}">снять</button>`).join(", ") : "";
    // события
    $("colEventList").innerHTML = d.events.length ? d.events.map((e) =>
      `<li class="${esc(e.level)}"><span class="muted">${logStamp(e.at)}</span> <span class="ic">${esc(e.icon)}</span>`
      + `<b>${esc(e.title)}</b> ${esc(e.where)}${e.detail ? ` <span class="muted">— ${esc(e.detail.slice(0, 160))}</span>` : ""}</li>`).join("")
      : `<li class="muted">событий нет</li>`;
  }

  async function loadCollect() {
    clearTimeout(col.timer); col.timer = null;
    if (col.loading) return;
    col.loading = true;
    try { renderCollect(await api("/api/control/collect")); }
    catch (e) { $("colNow").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
    finally { col.loading = false; }
    clearTimeout(col.timer); col.timer = null;
    if (!document.hidden && state.tab === "now") col.timer = setTimeout(loadCollect, 4000);
  }

  async function colTune(body, okText) {
    const which = $("colCollect") ? $("colCollect").value : "all";
    try {
      const r = await api("/api/control/collect/tune", { collect: which, ...body });
      const said = r.applied.map((x) => x.changes.join("; ")).join(" | ");
      $("colMsg").textContent = okText || (said ? `применено: ${said}` : "готово");
      $("colMsg").className = "small";
      loadCollect();
      return true;
    } catch (err) { $("colMsg").textContent = err.message; $("colMsg").className = "small err"; return false; }
  }

  $("collectCard").addEventListener("click", async (e) => {
    const t = e.target;
    if (t.id === "colPause") {
      const paused = col.data && col.data.collects.some((c) => (c.values || {}).paused);
      await colTune({ values: { paused: paused ? "off" : "on" } }, paused ? "пауза снята" : "сбор на паузе: вкладки доделывают страницу и ждут");
    } else if (t.id === "colStop" || t.id === "colStopNow") {
      const now = t.id === "colStopNow";
      if (!confirm(now ? "Остановить сбор сразу? Текущие страницы вернутся в очередь; автопродолжение после капчи встанет на паузу."
        : "Остановить сбор и автопродолжения? Текущие страницы дособираются.")) return;
      try {
        const r = await api("/api/control/collect/stop-all", { now });
        $("colMsg").textContent = r.problems.length ? r.problems.join("; ") : "останавливаю… (в событиях появится «прогон прерван»)";
      } catch (err) { alert(err.message); }
      refreshStatus(true); loadCollect();
    } else if (t.id === "colAutoHold" || t.id === "colAutoGo") {
      try { await api("/api/control/collect/auto", { hold: t.id === "colAutoHold" }); } catch (err) { alert(err.message); }
      loadCollect();
    } else if (t.id === "colApply") {
      const values = {};
      for (const el of document.querySelectorAll("#colForm [data-key]")) {
        if (el.disabled) continue;
        const v = (el.value || "").trim();
        if (v !== "") values[el.dataset.key] = v;
      }
      if ($("colWhole").checked) values.depth = String(UNLIMITED_DEPTH);
      if (!Object.keys(values).length) { $("colMsg").textContent = "ничего не изменено"; return; }
      if (await colTune({ values })) {
        for (const el of document.querySelectorAll("#colForm [data-key]")) el.value = "";
        $("colWhole").checked = false; $("colv_depth").disabled = false;
      }
    } else if (t.id === "colReset") {
      if (confirm("Вернуть все параметры сбора к тем, с которыми он начинался?")) await colTune({ reset: true }, "всё как при запуске");
    } else if (t.id === "colPauseBtn") {
      const sites = $("colPauseSites").value.trim();
      if (!sites) return;
      if (await colTune({ pause_domains: sites }, `на паузе: ${sites}`)) $("colPauseSites").value = "";
    } else if (t.dataset.unpause) {
      await colTune({ resume_domains: t.dataset.unpause }, `пауза снята: ${t.dataset.unpause}`);
    } else if (t.dataset.tabGo) {
      e.preventDefault(); setTab(t.dataset.tabGo);
    }
  });

  let statusTimer = null;
  async function refreshStatus(fresh) {
    clearTimeout(statusTimer);
    try { renderStatus(await api("/api/control/status" + (fresh ? "?fresh=1" : ""))); } catch (_e) { /* следующий раз */ }
    if (state.tab === "now" && !col.loading && !col.timer) loadCollect();
    clearTimeout(statusTimer);
    if (!document.hidden) statusTimer = setTimeout(refreshStatus, 3000);
  }

  // --- полнота расчёта (D-069) ----------------------------------------------------------------
  const STAGE_RU = { all: "полный проход", video: "разбор видео", prefilter: "регистрация", detect: "поиск лиц",
    pose: "поворот головы", attributes: "признаки", quality: "качество", embed: "векторы лиц", cluster: "персоны",
    best: "лучший кадр" };
  function renderCompleteness(c) {
    const r = c.report;
    const head = [];
    head.push(c.last_check ? `Последняя проверка: <b>${when(c.last_check)}</b>` + (r ? ` (${r.seconds} с)` : "") : "Проверки ещё не было");
    if (!c.enabled) head.push("регламент выключен (PHOTO_PARSER_COMPLETENESS=0)");
    else if (c.minutes > 0) head.push(`следующая — ${c.next_check ? when(c.next_check) : "скоро"} (раз в ${c.minutes} мин)`);
    else head.push("регламентная проверка выключена (0 мин)");
    if (c.mode === "manual") head.push("режим анализа manual — только показ");
    if (c.action) head.push(`итог: ${esc(c.action)}`);
    if (c.launch_running && c.launch) head.push(`идёт досчёт (pid ${esc(c.launch.pid)}) — <button class="link" data-ext="analysis">журнал анализа</button>`);
    $("cmpHead").innerHTML = head.join(" · ");
    if (!r) { $("cmpBody").innerHTML = `<tr><td colspan="4" class="muted">нет данных</td></tr>`; $("cmpUnable").innerHTML = ""; return; }
    const stuck = c.stuck || {};
    const row = (i) => {
      const s = stuck[i.key];
      const note = [i.detail ? esc(i.detail) : "", s ? `<span class="err">отложено до ${when(s.retry_at)}: ${esc(s.reason)}</span>` : ""].filter(Boolean).join("<br>");
      return `<tr><td>${esc(i.title)}</td><td class="${i.count ? (s ? "err" : "") : "okc"}"><b>${fmt(i.count)}</b> ${esc(i.unit)}</td>`
        + `<td class="muted">${esc(STAGE_RU[i.stage] || i.stage)}</td><td class="small">${note}</td></tr>`;
    };
    const todo = r.items.filter((i) => i.kind === "todo");
    const bad = todo.filter((i) => i.count), ok = todo.filter((i) => !i.count);
    $("cmpBody").innerHTML = bad.map(row).join("")
      + (ok.length ? `<tr><td colspan="4" class="okc small"><details><summary>Посчитано полностью: ${ok.length} пунктов${bad.length ? "" : " — всё"}</summary>`
        + `${ok.map((i) => esc(i.title)).join("; ")}</details></td></tr>` : "")
      + (r.errors.length ? `<tr><td colspan="4" class="err small">Проверка не удалась: ${r.errors.map(esc).join("; ")}</td></tr>` : "");
    const unable = r.items.filter((i) => i.kind === "unable" && i.count);
    $("cmpUnable").innerHTML = unable.length ? `<h3>Не удаётся посчитать</h3><table><tbody>${unable.map((i) =>
      `<tr><td>${esc(i.title)}</td><td class="err"><b>${fmt(i.count)}</b> ${esc(i.unit)}</td><td class="small">${esc(i.detail)}`
      + `${i.retry_due ? ` — повтор при следующей проверке: ${fmt(i.retry_due)}` : ""}</td></tr>`).join("")}</tbody></table>` : "";
  }
  let cmpTimer = null;
  async function refreshCompleteness() {
    clearTimeout(cmpTimer);
    try { renderCompleteness(await api("/api/control/completeness")); } catch (e) { $("cmpHead").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
    clearTimeout(cmpTimer);
    if (!document.hidden) cmpTimer = setTimeout(refreshCompleteness, 15000);
  }
  for (const [id, force] of [["cmpCheck", false], ["cmpForce", true]]) {
    $(id).addEventListener("click", async () => {
      if (force && !confirm("Запустить фоновый анализ по недосчитанному сейчас (и в режиме manual, и по отложенному)?")) return;
      $(id).disabled = true;
      try { renderCompleteness(await api("/api/control/completeness/check", { force })); refreshStatus(true); }
      catch (e) { alert(e.message); }
      finally { $(id).disabled = false; }
    });
  }

  // --- окружение и новая версия кода (D-077) ---------------------------------------------------
  function renderEnv(v) {
    const line = $("envLine");
    let html, cls = "";
    if (v.state === "running") {
      html = `Окружение: <b>обновляется</b>${v.step ? ` — ${esc(v.step)}` : ""}${v.stale.length ? ` (${esc(v.stale.join(", "))})` : ""}`
        + (v.started_at ? `, с ${when(v.started_at)}` : "") + " — работа не ждёт";
      cls = "";
    } else if (v.state === "ok") {
      html = `Окружение: <b class="okc">в порядке</b>` + (v.last_ok_at ? ` (синхронизировано ${when(v.last_ok_at)})` : "")
        + (v.status === "warn" && v.message ? ` · <span class="err">${esc(v.message)}</span>` : "");
    } else if (v.state === "error") {
      html = `Окружение: <b class="err">ошибка</b>: ${esc(v.error || v.reason)}` + (v.retry_at ? ` · сам повторю после ${when(v.retry_at)}` : "");
      cls = "err";
    } else if (v.state === "needed") {
      html = `Окружение: отстало от кода (${esc(v.stale.join(", "))}) — запустится само в ближайшую проверку`;
    } else {
      html = `Окружение: синхронизация ${esc(v.reason || "выключена")}`;
      cls = "muted";
    }
    line.innerHTML = html;
    line.className = cls;
    $("envRetry").hidden = !(v.state === "error" || v.state === "needed");
    const r = v.restart, box = $("envRestart");
    if (r && r.pending) {
      box.hidden = false;
      box.innerHTML = r.mode === "auto"
        ? (r.waiting
          ? `<span class="warnc">Доступна ${esc(r.pending)}: перезапуск после того, как закончится — ${esc(String(r.waiting).replace(/^идёт /, ""))}. Сбор и анализ не прерываются.</span>`
          : `<span class="warnc">Доступна ${esc(r.pending)}: перезапускаю дашборд (страница обновится сама через несколько секунд)…</span>`)
        : `<span class="warnc">Доступна ${esc(r.pending)}: ${esc(r.process)} держит старую версию — перезапустите его, когда удобно.</span>`;
    } else {
      box.hidden = true;
    }
    // процесс дашборда стартовал заново (exec — тот же pid, но новое время старта) — страница новым кодом
    const born = r ? `${r.pid}:${r.started_at}` : null;
    if (born && envBorn && envBorn !== born) location.reload();
    if (born) envBorn = born;
  }
  let envTimer = null, envBorn = null;
  async function refreshEnv() {
    clearTimeout(envTimer);
    try { renderEnv(await api("/api/control/env")); } catch (_e) { /* дашборд перезапускается — следующий раз */ }
    clearTimeout(envTimer);
    if (!document.hidden) envTimer = setTimeout(refreshEnv, 10000);
  }
  $("envRetry").addEventListener("click", async () => {
    $("envRetry").disabled = true;
    try { renderEnv(await api("/api/control/env/sync", {})); } catch (e) { alert(e.message); }
    finally { $("envRetry").disabled = false; }
  });

  // --- задачи ------------------------------------------------------------------------------
  function fieldHtml(kind, p) {
    const id = `f-${kind.id}-${p.name}`;
    const help = p.help ? `<small>${esc(p.help)}</small>` : "";
    if (p.kind === "flag") {
      return `<label class="field check"><input type="checkbox" id="${id}" data-p="${p.name}" ${p.default ? "checked" : ""} ${p.locked ? "disabled" : ""}>`
        + `<div><span>${esc(p.label)}</span>${help}</div></label>`;
    }
    if (p.kind === "int" || p.kind === "float") {
      const lim = [p.min != null ? `min="${p.min}"` : "", p.max != null ? `max="${p.max}"` : ""].join(" ");
      return `<label class="field"><span>${esc(p.label)}</span><input type="number" id="${id}" data-p="${p.name}" ${lim}`
        + ` step="${p.kind === "int" ? 1 : "any"}" placeholder="${p.placeholder ? esc(p.placeholder) : p.default != null ? esc(p.default) : kind.group === "collect" ? "как в настройках" : "по умолчанию"}">${help}</label>`;
    }
    if (p.kind === "choice") {
      const opts = p.choices.map(([v, l]) => `<option value="${esc(v)}" ${v === (p.default || "") ? "selected" : ""}>${esc(l)}</option>`).join("");
      return `<label class="field"><span>${esc(p.label)}</span><select id="${id}" data-p="${p.name}">${opts}</select>${help}</label>`;
    }
    if (p.kind === "multi") {
      const boxes = p.choices.map(([v, l]) => `<label><input type="checkbox" data-m="${p.name}" value="${esc(v)}" ${(p.default || []).includes(v) ? "checked" : ""}>${esc(l)}</label>`).join("");
      return `<div class="field wide"><span>${esc(p.label)}</span><div class="multi">${boxes || '<span class="muted small">список пуст (анализ не установлен?)</span>'}</div>${help}</div>`;
    }
    if (p.kind === "text") {
      return `<label class="field"><span>${esc(p.label)}</span><input type="text" id="${id}" data-p="${p.name}" placeholder="${esc(p.placeholder || "")}"`
        + ` autocomplete="off" spellcheck="false">${help}</label>`;
    }
    if (p.kind === "lines") {
      return `<div class="field wide"><span>${esc(p.label)}</span>`
        + `<textarea id="${id}" data-p="${p.name}" rows="6" spellcheck="false" placeholder="https://site.ru 15 60">${esc(p.default || "")}</textarea>${help}</div>`;
    }
    if (p.kind === "urls") {
      return `<div class="field wide"><span>${esc(p.label)}</span>`
        + `<textarea id="${id}" data-p="${p.name}" rows="6" spellcheck="false" placeholder="https://example.com/page\nexample.org"></textarea>`
        + `<div class="actions small"><label class="btn">Загрузить .txt / .csv / .xlsx<input type="file" hidden accept=".txt,.csv,.xlsx,.xlsm,text/plain" data-upload="${id}"></label>`
        + `<button type="button" class="btn" data-domains="${id}" title="Домены, которые уже спарсены, — для повторного сбора">Взять домены из Excel/domains.xlsx</button>`
        + `<span class="urlinfo" id="${id}-info"></span></div>${help}</div>`;
    }
    return "";
  }

  function readParams(kind, root) {
    const out = {};
    for (const p of kind.params) {
      if (p.kind === "multi") {
        out[p.name] = [...root.querySelectorAll(`[data-m="${p.name}"]:checked`)].map((x) => x.value);
        continue;
      }
      const input = root.querySelector(`[data-p="${p.name}"]`);
      if (!input) continue;
      if (p.kind === "flag") out[p.name] = input.checked;
      else if (p.kind === "int" || p.kind === "float") out[p.name] = input.value === "" ? null : Number(input.value);
      else out[p.name] = input.value;
    }
    return out;
  }

  function renderCatalog(cat) {
    state.catalog = cat;
    const html = [];
    for (const [gid, gname] of cat.groups) {
      const kinds = cat.kinds.filter((k) => k.group === gid);
      if (!kinds.length) continue;
      html.push(`<div class="group"><h2>${esc(gname)}</h2>`);
      if (gid === "collect") {
        html.push(`<p class="note" data-collect-note>${serviceMode ? esc(SERVICE_COLLECT_NOTE)
          : "Окно браузера сбора открывается на компьютере, где запущена программа (адрес этой страницы — 127.0.0.1). "
          + "Если сайт покажет капчу или попросит войти — сделайте это в том окне: с галочкой «Я у этого компьютера» сбор ждёт вас; "
          + "без неё страница с капчей откладывается и вернётся позже."}</p>`);
      }
      for (const k of kinds) {
        html.push(`<details class="task" data-kind="${k.id}" id="task-${k.id}"><summary><span class="t">${esc(k.title)}</span>`
          + `<span class="run" hidden>идёт</span><span class="c" title="${esc(k.command)}">${esc(k.command)}</span></summary><div class="tbody">`
          + `<p>${esc(k.help)}</p>${k.params.length ? `<div class="fields">${k.params.map((p) => fieldHtml(k, p)).join("")}</div>` : ""}`
          + (k.id === "upgrade" ? `<p class="note">Проще — кнопка «Обновить» в верхней панели: она сама мягко остановит сбор и анализ. `
            + `Эта задача — для ручного запуска: остановите сбор и анализ сами. Обновление делает копию баз; дашборд затем перейдёт `
            + `на новый код сам (строка «Окружение» в «Сейчас»), если нет — перезапустите программу.</p>`
            : k.confirm ? `<p class="note">Действие необратимо — перед запуском попросит ввести слово «${esc(k.confirm)}».</p>` : "")
          + `<div class="actions"><button class="btn primary" data-start="${k.id}">Запустить</button>`
          + (k.long ? `<span class="small muted">идёт долго — журнал справа, страницу можно закрыть</span>` : "")
          + `<span class="small err" data-err="${k.id}"></span></div></div></details>`);
      }
      if (gid === "export") html.push(`<div class="card archives" id="archives" style="margin-top:8px"><span class="muted">архивы…</span></div>`);
      html.push(`</div>`);
    }
    $("taskGroups").innerHTML = html.join("");
    const h = parseHash();
    if (h.open) openTask(h.open, false);
    loadExports();
    renderTools();
  }

  function openTask(kindId, switchTab = true) {
    if (switchTab !== false) setTab("tasks", { open: kindId });
    const node = $(`task-${kindId}`);
    if (!node) return;
    node.open = true;
    node.scrollIntoView({ block: "start", behavior: "smooth" });
    refreshLinesDefaults(kindId);
  }
  // поле «адрес [минут] [минут]» (бесконечный парсинг) берёт текущий список с сервера: сайты, добавленные
  // после загрузки страницы (с главной, из «Категорий»), не затрутся при сохранении формы.
  // Поле, которое вы уже правили, не трогается.
  async function refreshLinesDefaults(kindId) {
    const kind = state.catalog && state.catalog.kinds.find((k) => k.id === kindId);
    if (!kind || !kind.params.some((p) => p.kind === "lines")) return;
    let fresh;
    try { fresh = await api("/api/control/catalog"); } catch (_e) { return; }
    const fk = (fresh.kinds || []).find((k) => k.id === kindId);
    for (const p of (fk && fk.params) || []) {
      const ta = $(`f-${kindId}-${p.name}`);
      if (p.kind === "lines" && ta && !ta.dataset.edited) ta.value = p.default || "";
    }
  }

  $("taskGroups").addEventListener("click", async (e) => {
    const start = e.target.closest("[data-start]");
    if (start) { e.preventDefault(); startTask(start.dataset.start, start); return; }
    const dom = e.target.closest("[data-domains]");
    if (dom) {
      e.preventDefault();
      try {
        const ex = await api("/api/control/exports");
        const list = (ex.domains && ex.domains.list) || [];
        if (!list.length) { $(`${dom.dataset.domains}-info`).textContent = "в Excel/domains.xlsx пока пусто"; return; }
        const ta = $(dom.dataset.domains);
        ta.value = (ta.value.trim() ? ta.value.trim() + "\n" : "") + list.join("\n");
        $(`${dom.dataset.domains}-info`).textContent = `добавлено доменов: ${list.length}`;
      } catch (err) { $(`${dom.dataset.domains}-info`).textContent = err.message; }
    }
  });
  $("taskGroups").addEventListener("input", (e) => {
    if (e.isTrusted && e.target.matches("textarea[data-p]")) e.target.dataset.edited = "1";
  });
  $("taskGroups").addEventListener("change", async (e) => {
    const up = e.target.closest("[data-upload]");
    if (!up || !up.files.length) return;
    const file = up.files[0], info = $(`${up.dataset.upload}-info`);
    info.textContent = `читаю ${file.name}…`;
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      let bin = "";
      for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
      const res = await api("/api/control/parse-list", { name: file.name, data: btoa(bin) });
      const ta = $(up.dataset.upload);
      ta.value = (ta.value.trim() ? ta.value.trim() + "\n" : "") + res.urls.join("\n");
      info.textContent = `${file.name}: ссылок ${res.count}` + (res.skipped_count ? `, пропущено строк ${res.skipped_count} (не ссылки)` : "");
    } catch (err) { info.textContent = `${file.name}: ${err.message}`; }
    up.value = "";
  });

  async function startTask(kindId, button) {
    const kind = state.catalog.kinds.find((k) => k.id === kindId);
    const root = $(`task-${kindId}`);
    const err = root.querySelector(`[data-err="${kindId}"]`);
    err.textContent = "";
    if (kind.params.some((p) => p.kind === "lines")) await refreshLinesDefaults(kindId);
    const params = readParams(kind, root);
    if (kind.confirm) {
      const word = prompt(`${kind.title}: это git pull + установка библиотек + миграции баз (с копией). Введите «${kind.confirm}», чтобы начать.`);
      if (word == null) return;
      params._confirm = word.trim().toLowerCase();
    }
    // больше 8 браузеров или вкладок — окно с уточнением (D-082): «да» ставит галку и запускает
    const many = Math.max(Number(params.browsers) || 0, Number(params.workers) || 0);
    if ("confirm_many" in params && many > 8 && !params.confirm_many) {
      if (!confirm(`Больше 8 браузеров или вкладок (${many}) может вызвать зависания: каждой вкладке нужны память и `
        + `процессор, сайты чаще отвечают капчей. Запустить всё равно?`)) return;
      params.confirm_many = true;
      const box = root.querySelector('[data-p="confirm_many"]');
      if (box) box.checked = true;
    }
    button.disabled = true;
    try {
      const t = await api("/api/control/tasks", { kind: kindId, params });
      if (t.skipped_urls && t.skipped_urls.length) err.textContent = `пропущено (не ссылки): ${t.skipped_urls.slice(0, 3).join(", ")}${t.skipped_urls.length > 3 ? "…" : ""}`;
      showTask(t.id, t);
      refreshStatus(true);
    } catch (e2) {
      err.textContent = e2.message;
    } finally {
      button.disabled = false;
    }
  }

  async function loadExports() {
    const box = $("archives");
    if (!box) return;
    try {
      const ex = await api("/api/control/exports");
      const items = ex.items || [];
      const d = ex.domains || {};
      box.innerHTML = `<h2>Готовые архивы</h2>`
        + (items.length ? `<ul class="archives" style="margin:0;padding-left:18px">${items.slice(0, 12).map((x) => `<li><a href="${esc(x.download)}">${esc(x.name)}</a>`
          + ` <span class="muted small">${(x.bytes / 1048576).toFixed(1)} МБ · ${esc(x.at)}</span></li>`).join("")}</ul>`
          : `<div class="empty">Архивов пока нет. Выгрузить: задача выше или «Выгрузить найденное» в <a href="/review#tab=found">«Лица»</a> — архивы обоих способов появятся здесь.</div>`)
        + `<p class="small muted" style="margin:8px 0 0">Каталог: <code>${esc(ex.dir || "—")}</code>${ex.best_dir ? ` · лучшие кадры: <code>${esc(ex.best_dir)}</code>` : ""}<br>`
        + `Учёт доменов: ${d.exists ? `<a href="/api/control/domains.xlsx">Excel/domains.xlsx</a> — доменов ${fmt(d.count)}` : "Excel/domains.xlsx ещё нет (появится после первого сбора)"}</p>`;
    } catch (e) { box.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  }

  // --- журнал: задача или внешний процесс ------------------------------------------------
  // gen — номер показа журнала: опрос прежнего показа (тот же журнал, щёлкнутый ещё раз) сам прекращается
  const logView = { kind: null, id: null, which: null, offset: 0, pending: "", timer: null, lines: 0, task: null, stick: true, gen: 0 };
  const LOG_MAX_LINES = 6000;

  function resetLog(title) {
    clearTimeout(logView.timer);
    logView.gen++;
    Object.assign(logView, { offset: 0, pending: "", lines: 0, task: null, stick: true, captcha: false });
    $("log").textContent = "";
    $("logTitle").textContent = title;
    $("logStatus").hidden = true;
    $("logTime").textContent = "";
    $("logCmd").textContent = "";
    $("logActions").innerHTML = "";
    $("logCaptcha").hidden = true;
    renderLogSources();
  }

  function cr(line) {
    if (line.indexOf("\r") < 0) return line;
    const parts = line.split("\r").filter((x) => x !== "");
    return parts.length ? parts[parts.length - 1] : "";
  }
  function lineClass(line) {
    if (/^\s*\[!\]|Traceback|Error|ошибк/i.test(line)) return "b";
    if (/^\s*\[\+\]/.test(line)) return "o";
    if (/Похоже на капчу|\[!\] Капча|Пройдите её/.test(line)) return "w";
    if (/^──/.test(line)) return "s";
    return "";
  }
  function feed(text) {
    const pre = $("log");
    const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    logView.pending += text;
    const parts = logView.pending.split("\n");
    logView.pending = parts.pop();
    let partial = pre.querySelector("span.partial");
    if (partial) partial.remove();
    const frag = document.createDocumentFragment();
    for (const raw of parts) {
      const line = cr(raw);
      const span = document.createElement("span");
      const cls = lineClass(line);
      if (cls) span.className = cls;
      span.textContent = line + "\n";
      frag.appendChild(span);
      logView.lines++;
    }
    pre.appendChild(frag);
    if (logView.pending) {
      partial = document.createElement("span");
      partial.className = "partial";
      partial.textContent = cr(logView.pending);
      pre.appendChild(partial);
    }
    while (logView.lines > LOG_MAX_LINES && pre.firstChild) { pre.firstChild.remove(); logView.lines--; }
    if (atBottom || logView.stick) { pre.scrollTop = pre.scrollHeight; logView.stick = false; }
    return parts;
  }

  function renderLogSources() {
    const s = state.status || {};
    const a = s.analysis || {};
    const btn = (key, label, on) => `<button data-${key} class="${on ? "on" : ""}">${esc(label)}</button>`;
    const parts = [];
    // над терминалом — только идущие задачи; законченные и прерванные — в «Журнале задач»
    const recent = (s.tasks || []).filter((t) => t.running !== false);
    if (logView.kind === "task" && logView.task && !recent.some((t) => t.id === logView.id)) recent.unshift(logView.task);
    for (const t of recent) parts.push(btn(`view="${t.id}"`, t.title, logView.kind === "task" && logView.id === t.id));
    parts.push(btn('ext="analysis"', "анализ в фоне (analysis.log)" + ((a.background || {}).running ? " ●" : ""), logView.kind === "ext" && logView.which === "analysis"));
    parts.push(btn('ext="console"', "терминал сбора (console.log)", logView.kind === "ext" && logView.which === "console"));
    $("logSrc").innerHTML = parts.join("");
  }

  // --- ввод в задачу (D-083): щелчок по терминалу — клавиши уходят в stdin идущей задачи --------
  const termInput = { on: false, buf: "" };
  function termInputShow() {
    const box = $("logInput");
    const live = logView.kind === "task" && logView.task && logView.task.running;
    box.hidden = !(termInput.on && live);
    $("logInputText").textContent = termInput.buf;
  }
  async function termSend(text) {
    if (!(logView.kind === "task" && logView.id)) return;
    try { await api(`/api/control/tasks/${logView.id}/input`, { text }); }
    catch (e) { termInput.on = false; termInputShow(); alert(e.message); }
  }
  $("log").addEventListener("click", () => {
    if (!(logView.kind === "task" && logView.task && logView.task.running)) return;
    termInput.on = true; $("log").focus(); termInputShow();
  });
  $("log").addEventListener("blur", () => { termInput.on = false; termInputShow(); });
  $("log").addEventListener("keydown", (e) => {
    if (!termInput.on || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "Escape") { termInput.on = false; termInputShow(); return; }
    if (e.key === "Enter") { e.preventDefault(); const line = termInput.buf + "\n"; termInput.buf = ""; termInputShow(); termSend(line); return; }
    if (e.key === "Backspace") { e.preventDefault(); termInput.buf = termInput.buf.slice(0, -1); termInputShow(); return; }
    if (e.key.length === 1) { e.preventDefault(); termInput.buf += e.key; termInputShow(); }
  });

  function renderTaskHead(t) {
    logView.task = t;
    $("logTitle").textContent = t.title || t.kind;
    const st = $("logStatus");
    st.hidden = false;
    st.className = `st ${t.status}`;
    st.textContent = (STATUS[t.status] || t.status) + (t.exit_code != null && !t.running ? ` · код ${t.exit_code}` : "");
    $("logTime").textContent = `начата ${when(t.started_at)} · ${dur(taskSeconds(t))}`;
    $("logCmd").textContent = (t.display || []).join("\n") + (t.urls_count ? `\nссылок: ${t.urls_count}` : "");
    const act = [];
    if (t.running) {
      if (t.soft_stop) {
        act.push(`<button class="btn" data-stop="soft" title="Как python -m scraper stop: дособирает текущую страницу">Остановить после страницы</button>`);
        act.push(`<button class="btn" data-stop="now" title="SIGTERM: текущая страница вернётся в очередь">Остановить сразу</button>`);
      } else if (t.stoppable) {
        act.push(`<button class="btn" data-stop="soft" title="SIGTERM: сделанное сохранено, следующий запуск продолжит">Остановить</button>`);
      }
      act.push(`<button class="btn danger" data-stop="kill" title="SIGKILL всем процессам задачи — только если «Остановить» не помогает">Прервать</button>`);
    } else if (t.status === "done" && (t.kind === "analyze" || t.kind === "follow")) {
      act.push(`<a class="btn" href="/review#tab=found">Смотреть «Лица»</a>`);
    } else if (t.status === "done" && t.kind === "export_zip") {
      act.push(`<button class="btn" data-open="export_zip">Готовые архивы</button>`);
    } else if (t.kind === "upgrade" && (t.status === "done" || t.status === "warn")) {
      act.push(`<span class="small okc">Обновлено. Дашборд перейдёт на новый код сам (строка «Окружение» в «Сейчас»); `
        + `если этого не случилось — перезапустите программу.</span>`);
    }
    const kind = !t.running && state.catalog && state.catalog.kinds.find((k) => k.id === t.kind);
    if (kind) {
      if (!kind.confirm) act.push(`<button class="btn" data-retry="run" title="Запустить ещё раз с теми же параметрами">Повторить</button>`);
      if (kind.params.length) act.push(`<button class="btn" data-retry="form" title="Открыть форму задачи с этими параметрами — поправить и запустить">Изменить и запустить…</button>`);
    }
    $("logActions").innerHTML = act.join(" ");
  }

  // форма задачи — значениями прошлого запуска (что не записано в задаче — как по умолчанию)
  function fillParams(kindId, params) {
    const kind = state.catalog.kinds.find((k) => k.id === kindId);
    const root = $(`task-${kindId}`);
    if (!kind || !root) return;
    openTask(kindId);
    for (const p of kind.params) {
      const v = params[p.name];
      if (p.kind === "multi") {
        const on = new Set(Array.isArray(v) ? v : []);
        root.querySelectorAll(`[data-m="${p.name}"]`).forEach((x) => { x.checked = on.has(x.value); });
        continue;
      }
      const input = root.querySelector(`[data-p="${p.name}"]`);
      if (!input || input.disabled) continue;
      if (p.kind === "flag") input.checked = Boolean(v);
      else if (p.kind === "urls") continue;  // ссылки задача не хранит — вставьте заново
      else { input.value = v == null ? "" : Array.isArray(v) ? v.join("\n") : String(v); if (p.kind === "lines") input.dataset.edited = "1"; }
    }
  }
  async function retryTask(mode) {
    const t = logView.task;
    if (!t || !state.catalog) return;
    const kind = state.catalog.kinds.find((k) => k.id === t.kind);
    const hasUrls = kind && kind.params.some((p) => p.kind === "urls");
    if (mode === "form") {
      fillParams(t.kind, t.params || {});
      const err = $(`task-${t.kind}`) && $(`task-${t.kind}`).querySelector(`[data-err="${t.kind}"]`);
      if (err) err.textContent = hasUrls ? "параметры прошлого запуска; ссылки вставьте заново" : "параметры прошлого запуска — проверьте и «Запустить»";
      return;
    }
    if (!confirm(`Запустить снова «${t.title}» с теми же параметрами?`)) return;
    try {
      let nt;
      try { nt = await api(`/api/control/tasks/${t.id}/retry`, {}); }
      catch (e) {
        if (e.status !== 404 && e.status !== 405) throw e;
        // сервер без повтора: ссылки задача не хранит — тогда форма; остальное — те же параметры
        if (hasUrls) { retryTask("form"); return; }
        nt = await api("/api/control/tasks", { kind: t.kind, params: t.params || {} });
      }
      showTask(nt.id, nt);
      refreshStatus(true);
    } catch (e) { alert(e.message); }
  }

  $("logActions").addEventListener("click", async (e) => {
    const rb = e.target.closest("[data-retry]");
    if (rb) { retryTask(rb.dataset.retry); return; }
    const b = e.target.closest("[data-stop]");
    if (!b || !logView.task) return;
    const mode = b.dataset.stop;
    if (mode === "kill" && !confirm("Прервать задачу сразу (SIGKILL)? Сбор вернёт страницы в очередь при следующем запуске; анализ продолжит с места. Обновление прерывать опасно.")) return;
    b.disabled = true;
    try { renderTaskHead(await api(`/api/control/tasks/${logView.task.id}/stop`, { mode })); } catch (err) { alert(err.message); }
    b.disabled = false;
  });

  async function pollTask(gen) {
    if (logView.kind !== "task" || logView.gen !== gen) return;
    const id = logView.id;
    let more = false;
    try {
      const res = await api(`/api/control/tasks/${id}/log?offset=${logView.offset}`);
      if (logView.gen !== gen) return;
      logView.offset = res.offset;
      more = res.more;
      const lines = feed(res.text || "");
      renderTaskHead(res.task);
      // «Похоже на капчу…» — сбор ждёт человека; «пройдена» / «таймаут» / «всё ещё видна» — уже нет
      for (const line of lines) {
        if (/Похоже на капчу|\[!\] Капча:/.test(line)) logView.captcha = true;
        if (/Капча, похоже, пройдена|Таймаут ожидания капчи|Enter — продолжаю|Капча всё ещё видна/.test(line)) logView.captcha = false;
      }
      $("logCaptcha").hidden = !(res.task.running && logView.captcha);
      if (!res.task.running && !more) { renderLogSources(); loadTasks(); loadExports(); return; }
    } catch (_e) { /* сервер перезапускается */ }
    if (logView.gen === gen) logView.timer = setTimeout(() => pollTask(gen), more ? 50 : 1000);
  }

  function showTask(id, first) {
    if (state.tab === "asettings" || state.tab === "csettings") setTab("tasks");
    resetLog(first ? first.title : "Задача");
    logView.kind = "task";
    logView.id = id;
    if (first) renderTaskHead(first);
    const extra = { task: id };
    const h = parseHash();
    if (h.open) extra.open = h.open;
    history.replaceState(null, "", `#tab=${state.tab}` + Object.entries(extra).map(([k, v]) => `&${k}=${encodeURIComponent(v)}`).join(""));
    renderLogSources();
    for (const tr of document.querySelectorAll("#histBody tr")) tr.classList.toggle("sel", tr.dataset.view === id);
    pollTask(logView.gen);
    if (matchMedia("(max-width: 1000px)").matches) $("logPane").scrollIntoView({ behavior: "smooth" });
  }

  async function pollExternal(gen) {
    if (logView.kind !== "ext" || logView.gen !== gen) return;
    const which = logView.which;
    try {
      const res = await api(`/api/control/external-log?which=${which}` + (logView.offset ? `&offset=${logView.offset}` : ""));
      if (logView.gen !== gen) return;
      if (!res.exists) $("log").textContent = "Журнала пока нет.";
      if (res.offset < logView.offset) { $("log").textContent = ""; }
      logView.offset = res.offset;
      feed(res.text || "");
      logView.timer = setTimeout(() => pollExternal(gen), res.more ? 50 : 2000);
    } catch (_e) { if (logView.gen === gen) logView.timer = setTimeout(() => pollExternal(gen), 4000); }
  }

  function showExternal(which) {
    if (state.tab === "asettings" || state.tab === "csettings") setTab("now");
    resetLog(which === "analysis" ? "Анализ лиц в фоне — analysis.log"
      : which === "env" ? "Синхронизация окружения — env_sync.log" : "Терминал сбора — console.log");
    logView.kind = "ext";
    logView.which = which;
    $("logCmd").textContent = which === "analysis"
      ? "Этот анализ запускает сам сбор (python -m scraper analyze --follow); последние 64 КБ журнала и дальше по ходу."
      : which === "env"
        ? "Библиотеки профиля, Chromium и веса моделей под текущий код (python -m scraper env sync) — само при запуске и после git pull."
        : "Вывод сбора и команд, запущенных из меню или терминала (последние 64 КБ).";
    renderLogSources();
    pollExternal(logView.gen);
  }
  $("logSrc").addEventListener("click", (e) => {
    const v = e.target.closest("[data-view]");
    if (v) { showTask(v.dataset.view); return; }
    const x = e.target.closest("[data-ext]");
    if (x) showExternal(x.dataset.ext);
  });

  // --- история -----------------------------------------------------------------------------
  async function loadTasks() {
    try {
      const res = await api("/api/control/tasks");
      state.tasks = res.items || [];
      $("histDir").innerHTML = `журналы: <code>${esc(res.dir)}</code>`;
      renderHistory();
    } catch (e) { $("histBody").innerHTML = `<tr><td colspan="5" class="err">${esc(e.message)}</td></tr>`; }
  }
  function renderHistory() {
    const sel = $("histKind");
    const kinds = [...new Map(state.tasks.map((t) => [t.kind, t.title])).entries()];
    const keep = sel.value;
    sel.innerHTML = `<option value="">все задачи (${state.tasks.length})</option>`
      + kinds.map(([k, title]) => `<option value="${esc(k)}">${esc(title)} (${state.tasks.filter((t) => t.kind === k).length})</option>`).join("");
    sel.value = kinds.some(([k]) => k === keep) ? keep : "";
    const shown = sel.value ? state.tasks.filter((t) => t.kind === sel.value) : state.tasks;
    {
      $("histBody").innerHTML = shown.length ? shown.map((t) => `<tr data-view="${t.id}" class="${logView.id === t.id ? "sel" : ""}">`
        + `<td>${when(t.started_at)}</td><td><b>${esc(t.title)}</b><div class="muted small mono">${esc((t.display || [])[0] || "")}</div></td>`
        + `<td><span class="st ${t.status}">${esc(STATUS[t.status] || t.status)}</span></td><td>${dur(taskSeconds(t))}</td>`
        + `<td>${t.exit_code == null ? "—" : esc(t.exit_code)}</td></tr>`).join("")
        : `<tr><td colspan="5" class="muted">${state.tasks.length ? "Таких задач в журнале нет." : "Задач ещё не было — вкладка «Задачи»."}</td></tr>`;
    }
  }
  $("histKind").addEventListener("change", renderHistory);

  // --- настройки ---------------------------------------------------------------------------
  async function loadSettings() {
    try {
      state.settings = await api("/api/control/settings");
      renderAnalysisSettings();
      renderCollectorSettings();
    } catch (e) {
      $("aForm").innerHTML = $("cForm").innerHTML = `<div class="card err">${esc(e.message)}</div>`;
    }
  }

  function showValue(v) {
    if (v === true) return "да";
    if (v === false) return "нет";
    if (v == null || v === "") return "не задано";
    return String(v);
  }

  function groupBy(fields) {
    const out = new Map();
    for (const f of fields) { if (!out.has(f.group)) out.set(f.group, []); out.get(f.group).push(f); }
    return out;
  }

  function inputFor(f, value, prefix, tri) {
    const id = `${prefix}-${f.key}`;
    if (f.kind === "bool" && !tri) return `<label><input type="checkbox" id="${id}" ${value ? "checked" : ""}> да</label>`;
    if (f.kind === "bool") {
      const v = value === true ? "true" : value === false ? "false" : "";
      return `<select id="${id}"><option value="" ${v === "" ? "selected" : ""}>не задано</option><option value="true" ${v === "true" ? "selected" : ""}>да (true)</option>`
        + `<option value="false" ${v === "false" ? "selected" : ""}>нет (false)</option></select>`;
    }
    if (f.kind === "choice" || (f.choices && f.choices.length)) {
      return `<select id="${id}">${tri ? `<option value="" ${value == null ? "selected" : ""}>не задано</option>` : ""}`
        + f.choices.map(([v, l]) => `<option value="${esc(v)}" ${String(value) === v ? "selected" : ""}>${esc(l)}</option>`).join("") + `</select>`;
    }
    if (f.kind === "secret") {
      return `<input type="password" id="${id}" value="" autocomplete="off" placeholder="${f.is_set ? "задан — пусто: оставить как есть" : "не задан"}">`;
    }
    if (f.kind === "int" || f.kind === "float" || f.kind === "optfloat") {
      const lim = [f.min != null ? `min="${f.min}"` : "", f.max != null ? `max="${f.max}"` : ""].join(" ");
      return `<input type="number" id="${id}" ${lim} step="${f.kind === "int" ? 1 : f.step || "any"}" value="${value == null ? "" : esc(value)}"`
        + ` placeholder="${tri || f.kind === "optfloat" ? "не задано" : ""}">`;
    }
    return `<input type="text" id="${id}" value="${value == null ? "" : esc(value)}" placeholder="не задано" spellcheck="false">`;
  }

  function readInput(f, prefix, tri) {
    const node = $(`${prefix}-${f.key}`);
    if (!node) return undefined;
    if (f.kind === "bool" && !tri) return node.checked;
    if (f.kind === "secret") return node.value === "" ? undefined : node.value;  // пусто — не менять
    if (f.kind === "bool") return node.value === "" ? null : node.value === "true";
    if (node.tagName === "SELECT") return node.value === "" ? null : node.value;
    if (f.kind === "int" || f.kind === "float" || f.kind === "optfloat") return node.value === "" ? null : Number(node.value);
    return node.value === "" ? null : node.value;
  }

  // анализ
  function renderAnalysisSettings() {
    const a = state.settings.analysis;
    $("aPath").textContent = a.path;
    $("aBackups").textContent = state.settings.backups;
    $("aWarn").hidden = !(a.warnings && a.warnings.length);
    $("aWarn").textContent = (a.warnings || []).join("; ");
    const html = [];
    for (const [group, fields] of groupBy(a.fields)) {
      html.push(`<div class="card sgroup"><h2>${esc(group)}</h2>`);
      for (const f of fields) {
        html.push(`<div class="srow" data-akey="${f.key}"><div class="k">${esc(f.label)}${f.in_file ? '<span class="set" title="Задано в файле">задано</span>' : ""}`
          + `<code>${esc(f.key)}</code></div><div>${inputFor(f, f.value, "a", false)}`
          + `<div class="d">по умолчанию: ${esc(showValue(f.default))}${f.in_file ? ` · <button class="link" data-areset="${f.key}">вернуть умолчание</button>` : ""}</div></div>`
          + `<div class="h">${esc(f.help || "")}</div></div>`);
      }
      html.push(`</div>`);
    }
    if (a.other_keys && a.other_keys.length) {
      html.push(`<div class="card small muted">Ещё в файле (здесь не меняются, тонкая настройка — ANALYSIS.md): <code>${esc(a.other_keys.join(", "))}</code></div>`);
    }
    $("aForm").innerHTML = html.join("");
    state.aReset = new Set();
    markAnalysis();
  }
  function analysisChanges() {
    const set = {};
    for (const f of state.settings.analysis.fields) {
      if (state.aReset.has(f.key)) continue;
      let v = readInput(f, "a", false);
      if (v === undefined) continue;
      if (f.kind === "text" && v == null) v = "";
      const same = f.kind === "int" || f.kind === "float" || f.kind === "optfloat" ? (v == null ? f.value == null : f.value != null && Math.abs(v - f.value) < 1e-9) : v === f.value;
      if (!same) set[f.key] = v;
    }
    return { set, reset: [...state.aReset] };
  }
  function markAnalysis() {
    const ch = analysisChanges();
    for (const row of document.querySelectorAll("[data-akey]")) {
      row.classList.toggle("changed", row.dataset.akey in ch.set || state.aReset.has(row.dataset.akey));
    }
    const n = Object.keys(ch.set).length + ch.reset.length;
    $("aSave").disabled = $("aUndo").disabled = !n;
    $("aSave").textContent = n ? `Сохранить (${n})` : "Сохранить";
  }
  $("aForm").addEventListener("input", markAnalysis);
  $("aForm").addEventListener("change", markAnalysis);
  $("aForm").addEventListener("click", (e) => {
    const r = e.target.closest("[data-areset]");
    if (!r) return;
    state.aReset.add(r.dataset.areset);
    r.replaceWith(document.createTextNode("вернётся к умолчанию после «Сохранить»"));
    markAnalysis();
  });
  $("aUndo").addEventListener("click", () => { renderAnalysisSettings(); $("aMsg").textContent = ""; });
  $("aSave").addEventListener("click", async () => {
    const ch = analysisChanges();
    $("aSave").disabled = true;
    try {
      const res = await api("/api/control/settings/analysis", ch);
      state.settings = res.settings;
      renderAnalysisSettings();
      $("aMsg").innerHTML = res.saved ? `<span class="okc">Сохранено.</span> ${res.backup ? `Прежний файл: <code>${esc(res.backup)}</code>` : ""}` : "Без изменений.";
    } catch (e) { $("aMsg").innerHTML = `<span class="err">${esc(e.message)}</span>`; markAnalysis(); }
  });

  // сбор
  const BL = [["domains", "Запрещённые домены", "по одному на строку; поддомены тоже (youtube.com → music.youtube.com)"],
    ["urls", "Запрещённые ссылки", "по одной на строку"], ["patterns", "Запрещённые шаблоны (regexp)", "одно регулярное выражение на строку; ищется в URL и домене"]];
  function renderCollectorSettings() {
    const c = state.settings.collector;
    $("cPath").textContent = c.path;
    $("cErr").hidden = !c.error;
    $("cErr").textContent = c.error ? `Файл не читается (${c.error}) — показаны пустые значения; «Сохранить» перепишет его.` : "";
    const html = [];
    for (const [group, fields] of groupBy(c.fields)) {
      html.push(`<div class="card sgroup"><h2>${esc(group)}</h2>`);
      for (const f of fields) {
        html.push(`<div class="srow" data-ckey="${f.key}"><div class="k"><code style="color:var(--ink);font-size:12px">${esc(f.key)}</code>`
          + `${f.value != null ? '<span class="set">задано</span>' : ""}</div><div>${inputFor(f, f.value, "c", true)}`
          + `<div class="d">по умолчанию: ${esc(f.default)}</div></div><div class="h">${esc(f.help || "")}</div></div>`);
      }
      html.push(`</div>`);
    }
    const b = c.blocklist;
    html.push(`<div class="card sgroup"><h2>Списки запретов</h2><p class="small muted" style="margin:0 0 6px">Каталог <code>${esc(b.path)}</code>; `
      + `разрешить запрещённое — allow_blocked_* выше. Перед записью — копия в settings_backups.</p><div class="fields">`
      + BL.map(([k, l, h]) => `<label class="field"><span>${esc(l)}</span><textarea rows="6" id="bl-${k}" spellcheck="false">${esc((b[k] || []).join("\n"))}</textarea><small>${esc(h)}</small></label>`).join("")
      + `</div></div>`);
    $("cForm").innerHTML = html.join("");
    markCollector();
  }
  function collectorChanges() {
    const c = state.settings.collector, set = {}, reset = [];
    for (const f of c.fields) {
      const v = readInput(f, "c", true);
      if (v === undefined) continue;
      const cur = f.value;
      const same = v == null ? cur == null : (typeof v === "number" ? cur != null && Math.abs(v - cur) < 1e-9 : String(v) === String(cur));
      if (same) continue;
      if (v == null) reset.push(f.key); else set[f.key] = typeof v === "boolean" ? v : String(v);
    }
    const blocklist = {};
    for (const [k] of BL) {
      const node = $(`bl-${k}`);
      if (node && node.value.trim() !== (c.blocklist[k] || []).join("\n").trim()) blocklist[k] = node.value;
    }
    const body = { set, reset };
    if (Object.keys(blocklist).length) body.blocklist = blocklist;
    return body;
  }
  function markCollector() {
    const ch = collectorChanges();
    for (const row of document.querySelectorAll("[data-ckey]")) {
      row.classList.toggle("changed", row.dataset.ckey in ch.set || ch.reset.includes(row.dataset.ckey));
    }
    const n = Object.keys(ch.set).length + ch.reset.length + Object.keys(ch.blocklist || {}).length;
    $("cSave").disabled = $("cUndo").disabled = !n;
    $("cSave").textContent = n ? `Сохранить (${n})` : "Сохранить";
  }
  $("cForm").addEventListener("input", markCollector);
  $("cForm").addEventListener("change", markCollector);
  $("cUndo").addEventListener("click", () => { renderCollectorSettings(); $("cMsg").textContent = ""; });
  $("cSave").addEventListener("click", async () => {
    $("cSave").disabled = true;
    try {
      const res = await api("/api/control/settings/collector", collectorChanges());
      state.settings = res.settings;
      renderCollectorSettings();
      renderAnalysisSettings();
      $("cMsg").innerHTML = res.saved ? `<span class="okc">Сохранено.</span> ${res.backup ? `Прежний файл: <code>${esc(res.backup)}</code>` : ""}` : "Без изменений.";
    } catch (e) { $("cMsg").innerHTML = `<span class="err">${esc(e.message)}</span>`; markCollector(); }
  });
  window.addEventListener("beforeunload", (e) => {
    if (!state.settings) return;
    const a = analysisChanges(), c = collectorChanges();
    if (Object.keys(a.set).length + a.reset.length + Object.keys(c.set).length + c.reset.length + Object.keys(c.blocklist || {}).length) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  // --- старт -------------------------------------------------------------------------------
  async function init() {
    if (window.ppAppBar) window.ppAppBar.external();
    const h = parseHash();
    setTab(h.tab || "now", h.open ? { open: h.open } : undefined);
    refreshStatus(true);
    refreshCompleteness();
    refreshEnv();
    await detectService();
    try { renderCatalog(await api("/api/control/catalog")); } catch (e) { $("taskGroups").innerHTML = `<div class="card err">${esc(e.message)}</div>`; }
    await refreshQuarantineFiles();
    if (h.box === "quarantine" && !$("qfCard").hidden) $("qfCard").scrollIntoView({ block: "start" });
    await loadTasks();
    const pick = h.task && state.tasks.find((t) => t.id === h.task) || state.tasks.find((t) => t.running);
    if (pick) showTask(pick.id, pick);
    else renderLogSources();
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) return;
      refreshStatus(true); refreshCompleteness(); refreshEnv();
    });
    // ссылки вида /control#tab=…&open=… на этой же странице (шапка, «Что дальше»)
    window.addEventListener("hashchange", () => {
      const x = parseHash();
      setTab(x.tab || "now", x.open ? { open: x.open } : undefined);
      if (x.open) openTask(x.open, false);
      if (x.task && x.task !== logView.id) showTask(x.task);
    });
  }
  init();
})();
