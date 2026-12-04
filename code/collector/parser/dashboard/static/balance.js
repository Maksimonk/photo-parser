// «Баланс датасета» — вкладка «Разметки» (D-058): распределение лиц по полу, возрасту, этнической
// группе и тону кожи, перекрёстные таблицы, сайты; сколько лиц не хватает до равномерного.
// Отдельный файл функции: в review.html — только кнопка вкладки, <section id="balance"> и тег script.
"use strict";
(() => {
  const root = document.getElementById("balance");
  if (!root) return;
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const pct = (x) => (100 * x).toFixed(x > 0 && x < 0.1 ? 1 : 0) + "%";
  // категориальные цвета — в постоянном порядке значений признака (не по рангу)
  const SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
  const UNKNOWN_COLOR = "#c8c8c8";
  const S = {scope: "good", unit: "faces", exclude: {}, siteDim: "ethnic_group", siteSort: "total", doc: null, loading: false};

  function readHash() { return Object.fromEntries(new URLSearchParams(location.hash.slice(1))); }
  function writeHash(patch) {
    const st = {...readHash(), ...patch};
    Object.keys(st).forEach((k) => (st[k] === "" || st[k] == null) && delete st[k]);
    history.replaceState(null, "", "#" + new URLSearchParams(st).toString());
  }
  function excludeParam() {
    return Object.entries(S.exclude).flatMap(([d, vs]) => [...vs].map((v) => `${d}:${v}`)).join(",");
  }
  function query() {
    return new URLSearchParams({scope: S.scope, unit: S.unit, exclude: excludeParam()}).toString();
  }

  root.innerHTML = `
    <div class="bal-note" id="balNote"></div>
    <div class="bar">
      <label>Какие лица <select id="balScope"><option value="good">годные</option><option value="all">все (кроме ложных)</option></select></label>
      <label title="«Люди» — один человек считается один раз, как бы много его фото ни было">Считать <select id="balUnit"><option value="faces">лица</option><option value="persons">людей</option></select></label>
      <span class="hint">Снимите галочку «в цели» у группы, которая датасету не нужна (например, дети), — она не войдёт в расчёт равномерности.</span>
      <a class="btn" id="balCsv" style="margin-left:auto;text-decoration:none;color:inherit" href="#" title="Все таблицы этой вкладки — CSV (UTF-8, «;»), открывается в Excel">Таблица CSV</a>
    </div>
    <div class="progress" id="balTotal" style="margin:6px 0 10px"></div>
    <div class="bal-dims" id="balDims"></div>
    <h3 style="margin:14px 0 6px">Перекрёстные таблицы</h3>
    <div class="hint" style="margin-bottom:6px">Клетка — сколько лиц с обоими признаками.</div>
    <div class="bal-cross" id="balCross"></div>
    <h3 style="margin:14px 0 6px">По сайтам — куда направить сбор</h3>
    <div class="bar">
      <label>Показать <select id="balSiteDim"></select></label>
      <label>Порядок <select id="balSiteSort"><option value="total">больше всего лиц</option><option value="helps">больше всего лиц недопредставленных групп</option></select></label>
      <span class="hint">«В недостающие» — сколько лиц сайта попадает в группы, где лиц меньше средней (по выбранному признаку).</span>
    </div>
    <div class="bal-card bal-sites" id="balSites"></div>
    <div class="bal-tip" id="balTip"></div>`;
  const $ = (s) => root.querySelector(s);

  // всплывающая подсказка у меток (наведение)
  const tip = $("#balTip");
  root.addEventListener("mousemove", (e) => {
    const el = e.target.closest("[data-tip]");
    if (!el) { tip.style.display = "none"; return; }
    tip.textContent = el.dataset.tip; tip.style.display = "block";
    tip.style.left = Math.min(window.innerWidth - 330, e.clientX + 12) + "px"; tip.style.top = (e.clientY + 14) + "px";
  });
  root.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  // пометки «мало / маловато» владелец убрал (2026-11-11): что добирать, он решает по своим задачам
  function levelBadge() { return ""; }
  function unitWord() { return S.unit === "persons" ? "людей" : "лиц"; }

  function renderDim(d) {
    const max = Math.max(1, ...d.values.map((v) => v.count));
    const inTarget = d.values.filter((v) => v.in_target);
    const mean = inTarget.length ? inTarget.reduce((s, v) => s + v.count, 0) / inTarget.length : 0;
    const rows = d.values.map((v) => {
      const w = 100 * v.count / max;
      const t = v.in_target ? 100 * mean / max : null;
      const title = `${v.label}: ${v.count} ${unitWord()} (${pct(v.share)} определённых)` +
        (v.in_target ? `; равномерно — ${pct(d.target_share)}; не хватает ${v.missing}` : "; не в цели");
      return `<tr class="${v.in_target ? "" : "off"}">
        <td><label title="учитывать группу в расчёте равномерности"><input type="checkbox" data-dim="${esc(d.name)}" data-val="${esc(v.value)}" ${v.in_target ? "checked" : ""}></label></td>
        <td>${esc(v.label)} ${levelBadge(v.level)}</td>
        <td class="barcell" data-tip="${esc(title)}"><div class="bar-track"><div class="bar-fill" style="width:${w}%"></div>${t !== null ? `<div class="bar-target" style="left:${t}%"></div>` : ""}</div></td>
        <td class="num">${v.count}</td><td class="num">${pct(v.share)}</td>
        <td class="num">${v.in_target && v.missing ? "+" + v.missing : ""}</td></tr>`;
    }).join("");
    return `<div class="bal-card"><h3>${esc(d.label)}</h3>
      <div class="sub">определено ${d.known}, не определено ${d.unknown} · не хватает до равномерного: <b>${d.missing_total}</b> ${unitWord()}</div>
      <table class="bal"><tr><th>в цели</th><th>группа</th><th></th><th class="num">${unitWord()}</th><th class="num">доля</th><th class="num" title="сколько добавить, чтобы группа сравнялась с самой большой">не хватает</th></tr>${rows}</table></div>`;
  }

  function renderCross(c) {
    const head = c.col_values.map((v) => `<th class="num">${esc(v.label)}</th>`).join("");
    const rows = c.table.map((r) => `<tr><td>${esc(r.label)}</td>${r.cells.map((cell) => {
      const t = `${r.label} × ${c.col_values.find((v) => v.value === cell.value).label}: ${cell.count} ${unitWord()}; не хватает ${cell.missing}` +
        "";
      return `<td class="num" data-tip="${esc(t)}">${cell.count}</td>`;
    }).join("")}<td class="num">${r.cells.reduce((s, x) => s + x.missing, 0) || ""}</td></tr>`).join("");
    return `<div class="bal-card"><h3>${esc(c.row_label)} × ${esc(c.col_label)}</h3>
      <div class="sub">в таблице ${c.total} ${unitWord()}; не хватает до равномерного: <b>${c.missing_total}</b></div>
      <table class="bal"><tr><th></th>${head}<th class="num">не хватает</th></tr>${rows}</table></div>`;
  }

  function renderSites() {
    const doc = S.doc; const dim = doc.dims.find((d) => d.name === S.siteDim) || doc.dims[0];
    const color = Object.fromEntries(dim.values.map((v, i) => [v.value, SERIES[i % SERIES.length]]));
    const sites = [...doc.sites].sort((a, b) => S.siteSort === "helps"
      ? (b.helps[dim.name] - a.helps[dim.name]) || (b.total - a.total) : (b.total - a.total));
    const legend = dim.values.map((v) => `<span><i style="background:${color[v.value]}"></i>${esc(v.label)}${v.level ? " " + levelBadge(v.level) : ""}</span>`).join("")
      + `<span><i style="background:${UNKNOWN_COLOR}"></i>не определено</span>`;
    const head = dim.values.map((v) => `<th class="num">${esc(v.label)}</th>`).join("");
    const rows = sites.map((s) => {
      const counts = s.dims[dim.name] || {};
      const segs = [...dim.values.map((v) => [v.label, counts[v.value] || 0, color[v.value]]), ["не определено", counts.unknown || 0, UNKNOWN_COLOR]]
        .filter(([, n]) => n > 0)
        .map(([label, n, col]) => `<span style="flex:${n};background:${col}" data-tip="${esc(`${s.domain}: ${label} — ${n} из ${s.total}`)}"></span>`).join("");
      const link = s.domain && s.domain !== "(неизвестно)"
        ? `<a href="/review#tab=found&fDomain=${encodeURIComponent(s.domain)}" target="_blank" title="лица этого сайта во вкладке «Лица»">${esc(s.domain)}</a>` : esc(s.domain);
      return `<tr><td>${link}</td><td class="num">${s.total}</td><td><div class="mini">${segs}</div></td>
        ${dim.values.map((v) => `<td class="num">${counts[v.value] || ""}</td>`).join("")}
        <td class="num">${counts.unknown || ""}</td><td class="num"><b>${s.helps[dim.name] || ""}</b></td></tr>`;
    }).join("");
    $("#balSites").innerHTML = `<div class="legend" style="margin-bottom:6px">${legend}</div>
      <table class="bal"><tr><th>сайт</th><th class="num">${unitWord()}</th><th>состав</th>${head}<th class="num">не опр.</th><th class="num" title="лиц сайта в группах, где лиц меньше средней">в недостающие</th></tr>${rows || `<tr><td colspan="9" class="hint">нет лиц</td></tr>`}</table>`;
  }

  function render() {
    const doc = S.doc;
    $("#balNote").innerHTML = "<b>Это оценки моделей по внешности на фото, а не сведения о людях.</b> " + esc(doc.note.replace(/^[^;]*; /, ""));
    $("#balTotal").textContent = `${doc.scope === "good" ? "Годных" : "Всех"} ${unitWord()}: ${doc.total}`;
    $("#balDims").innerHTML = doc.dims.map(renderDim).join("");
    $("#balCross").innerHTML = doc.cross.map(renderCross).join("");
    const sel = $("#balSiteDim");
    if (!sel.options.length) sel.innerHTML = doc.dims.map((d) => `<option value="${esc(d.name)}">${esc(d.label)}</option>`).join("");
    sel.value = S.siteDim;
    renderSites();
    $("#balCsv").href = "/api/balance.csv?" + query();
  }

  // изменение во время загрузки не теряется: после ответа — ещё одна загрузка с последним состоянием
  async function load() {
    if (S.loading) { S.again = true; return; }
    S.loading = true; S.again = false;
    try {
      const r = await fetch("/api/balance?" + query(), {cache: "no-store"});
      const doc = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
      if (!r.ok) throw new Error(doc.error || r.status);
      if (S.again) return;  // ответ на прежние галки — сразу перезапрос (finally)
      if (doc.empty) { $("#balDims").innerHTML = `<div class="empty">${esc(doc.message)}</div>`; return; }
      S.doc = doc; render();
    } catch (e) {
      $("#balDims").innerHTML = `<div class="empty">Ошибка загрузки баланса: ${esc(e.message)}</div>`;
    } finally {
      S.loading = false;
      if (S.again) load();
    }
  }

  function saveState() {
    writeHash({balScope: S.scope === "good" ? "" : S.scope, balUnit: S.unit === "faces" ? "" : S.unit,
               balEx: excludeParam(), balSite: S.siteDim === "ethnic_group" ? "" : S.siteDim});
  }
  const st = readHash();
  if (st.balScope === "all") S.scope = "all";
  if (st.balUnit === "persons") S.unit = "persons";
  if (st.balSite) S.siteDim = st.balSite;
  (st.balEx || "").split(",").filter((x) => x.includes(":")).forEach((x) => {
    const [d, v] = x.split(":", 2); (S.exclude[d] = S.exclude[d] || new Set()).add(v);
  });
  $("#balScope").value = S.scope; $("#balUnit").value = S.unit;
  $("#balScope").addEventListener("change", (e) => { S.scope = e.target.value; saveState(); load(); });
  $("#balUnit").addEventListener("change", (e) => { S.unit = e.target.value; saveState(); load(); });
  $("#balSiteDim").addEventListener("change", (e) => { S.siteDim = e.target.value; saveState(); renderSites(); });
  $("#balSiteSort").addEventListener("change", (e) => { S.siteSort = e.target.value; renderSites(); });
  root.addEventListener("change", (e) => {
    const box = e.target.closest("input[data-dim]");
    if (!box) return;
    const set = (S.exclude[box.dataset.dim] = S.exclude[box.dataset.dim] || new Set());
    if (box.checked) set.delete(box.dataset.val); else set.add(box.dataset.val);
    saveState(); load();
  });

  // загрузка — когда вкладка открыта (кнопка вкладки или состояние из адреса)
  let loaded = false;
  const onShow = () => { if (root.classList.contains("active") && !loaded) { loaded = true; load(); } };
  new MutationObserver(onShow).observe(root, {attributes: true, attributeFilter: ["class"]});
  onShow();
})();
