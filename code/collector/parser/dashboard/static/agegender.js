"use strict";
// «Разбор возраста и пола» в карточке лица (кнопка рядом с «Разбор поворота», то же переключение)
// и отчёт исследования в «Для разработчика». Данные — /api/agegender/* (agegender_api.py).
// Пользуется общими функциями review.html: $, esc, fmt, getJSON, post, vru, toast, POSE (приближение).

let FACE_AG = false;  // карточка лица: разбор возраста и пола на месте признаков, до закрытия окна
const AG = {data: null, token: null, off: {}, mirror: false, hot: null};
const AG_COLORS = {mivolo: "#e11d48", fairface: "#2563eb", genderage: "#16a34a", clip_b16: "#9333ea", clip_b32: "#d97706"};
const AG_NAMES = {mivolo: "MiVOLO", fairface: "FairFace", genderage: "genderage", clip_b16: "CLIP B16", clip_b32: "CLIP B32"};
// «21 год», «23 года», «26 лет» — возраст словами для плиток и карточки
function yearsRu(age) {
  const n = Math.round(age), d = n % 10, h = n % 100;
  return `${n} ${d === 1 && h !== 11 ? "год" : d >= 2 && d <= 4 && (h < 12 || h > 14) ? "года" : "лет"}`;
}
const agColor = (n) => AG_COLORS[n] || "#334155";
const agName = (n) => AG_NAMES[n] || n;
const agGroup = (g) => g ? (g === "65+" ? "65+ лет" : g.replace("-", "–") + " лет") : "—";

function agButton() {
  return `<button class="btn ${FACE_AG ? "primary" : ""}" id="faceAg" title="${FACE_AG ? "Вернуть признаки лица"
    : "Как модели оценили возраст и пол: ответ каждой прямо и в отражении, что она видела, какое правило дало итог, точность на открытых наборах"}">${FACE_AG ? "Признаки" : "Разбор возраста и пола"}</button>`;
}
function agBar() {
  if (!FACE_AG) return "";
  return `<label title="Пунктир — кусок снимка, который модель видела в зеркальном отражении (в осях исходного фото)"><input type="checkbox" id="agMirror" ${AG.mirror ? "checked" : ""}> кроп по отражению</label>
    <label title="Снимок приближен к лицу; снять — весь снимок"><input type="checkbox" id="agZoom" ${POSE.zoomOn !== false ? "checked" : ""}> крупно</label>
    <span class="hint">рамки — кусок снимка, который видела каждая модель; наведите на строку — останется только она</span>`;
}
// подключение к карточке лица (openFace): кнопки и перерисовка
function agBind(faceId, d, img, wrap, draw) {
  $("#faceAg").addEventListener("click", () => { FACE_AG = !FACE_AG; if (FACE_AG) FACE_POSE = false; openFace(faceId); });
  if (!FACE_AG) return;
  $("#agMirror").addEventListener("change", (e) => { AG.mirror = e.target.checked; draw(); });
  $("#agZoom").addEventListener("change", (e) => { POSE.zoomOn = e.target.checked; draw(); });
  cardAgeGender(d, img, wrap, draw);
}

function cardAgeGender(d, img, wrap, draw) {
  const panel = $("#agPanel");
  const token = AG.token = `ag${d.face_id}${Date.now()}`;
  AG.data = null; AG.hot = null;
  const paint = () => { if (AG.token !== token) return; panel.innerHTML = agPanel(); draw(); };
  panel.innerHTML = `<div class="hint">Разбор возраста и пола лица №${d.face_id}: загружаю…</div>`;
  (async () => {
    // карточку могли сменить (←/→), пока шёл ответ: данные прежнего лица не должны лечь в новую
    let first;
    try { first = await getJSON(`/api/agegender/face/${d.face_id}`); }
    catch (e) { if (AG.token === token) panel.innerHTML = `<div class="bad">${esc(e.message)}</div>`; return; }
    if (AG.token !== token) return;
    AG.data = first;
    paint();
    try {
      const full = await getJSON(`/api/agegender/face/${d.face_id}?live=1`);
      if (AG.token !== token) return;
      AG.data = full;
    } catch (e) { if (AG.token !== token) return; if (AG.data) AG.data.live_error = e.message; }
    paint();
  })();
  panel.addEventListener("change", async (e) => {
    const cb = e.target.closest("input[data-agm]");
    if (cb) { AG.off[cb.dataset.agm] = !cb.checked; panel.innerHTML = agPanel(); draw(); return; }
    const lab = e.target.closest("[data-aglabel]");
    if (!lab) return;
    try {
      await post("label", {face_id: d.face_id, attribute: lab.dataset.aglabel, value: lab.value || null});
      undoStack.push({face_id: d.face_id, attribute: lab.dataset.aglabel});
      toast("Сохранено — ваша метка сильнее модели"); summarySoon(); openFace(d.face_id);
    } catch (err) { toast(err.message, true); }
  });
  const focus = (name) => { AG.hot = name; const svg = wrap.querySelector(".ag-svg"); if (!svg) return;
    svg.classList.toggle("focus", name != null);
    svg.querySelectorAll(".pe").forEach((g) => g.classList.toggle("hot", g.dataset.est === name)); };
  panel.addEventListener("mouseover", (e) => { const tr = e.target.closest("tr[data-agrow]"); focus(tr ? tr.dataset.agrow : null); });
  panel.addEventListener("mouseleave", () => focus(null));
}

const agVisible = (name) => !(name in AG.off) ? true : !AG.off[name];
function drawAgeGender(img, wrap) {
  wrap.querySelectorAll(".ag-svg").forEach((n) => n.remove());
  const f = AG.data;
  if (!f || !img.naturalWidth) return;
  const W = img.naturalWidth, H = img.naturalHeight, k = (img.clientWidth || W) / W * (POSE.zoom || 1);
  const [bx, by, bw, bh] = f.box;
  const sw = Math.max(1.5 / k, bh / 90), fs = Math.max(11 / k, bh / 9);
  const label = (x, y, text, c) => `<text x="${x}" y="${y}" fill="#fff" stroke="${c}" stroke-width="${fs / 5}" paint-order="stroke" font-size="${fs}" font-weight="700">${esc(text)}</text>`;
  let body = `<g class="pe" data-est="__face"><rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="none" stroke="#facc15" stroke-width="${sw * 1.4}"/></g>`;
  const models = (f.live && f.live.models) || {};
  Object.entries(models).forEach(([name, m]) => {
    if (!m.seen || !agVisible(name)) return;
    const c = agColor(name), pts = (p) => p.map((q) => q.join(",")).join(" ");
    let g = `<polygon points="${pts(m.seen)}" fill="none" stroke="${c}" stroke-width="${sw}"/>`;
    if (AG.mirror && m.seen_mirrored) g += `<polygon points="${pts(m.seen_mirrored)}" fill="none" stroke="${c}" stroke-width="${sw}" stroke-dasharray="${sw * 4},${sw * 3}"/>`;
    // подпись — внутри рамки у верхнего левого угла; одинаковые рамки (CLIP B16/B32) — строками ниже
    const tl = m.seen.reduce((a, p) => (p[0] + p[1] < a[0] + a[1] ? p : a), m.seen[0]);
    g += label(tl[0] + sw * 3, tl[1] + fs * (1 + 1.1 * (name === "clip_b32")), agName(name), c);
    body += `<g class="pe" data-est="${esc(name)}">${g}</g>`;
  });
  wrap.insertAdjacentHTML("beforeend", `<svg class="pose-svg ag-svg ${AG.hot ? "focus" : ""}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${body}</svg>`);
  if (AG.hot) wrap.querySelectorAll(".ag-svg .pe").forEach((g) => g.classList.toggle("hot", g.dataset.est === AG.hot));
}

function agGender(male) {
  if (male == null) return '<span class="muted">—</span>';
  const g = male >= 0.5 ? "male" : "female", p = male >= 0.5 ? male : 1 - male;
  return `${esc(vru("gender", g))} <span class="hint">${Math.round(p * 100)} %</span>`;
}
const agAge = (a) => a && a.age != null ? `<b>${a.age.toFixed(1)}</b> <span class="hint">${esc(agGroup(a.group))}</span>` : '<span class="muted">—</span>';
const agSrc = (s) => s === "manual" ? '<span class="pending">ваша метка</span>' : s === "manual_age" ? '<span class="pending">по вашему возрасту</span>' : s === "model" ? '<span class="muted">модели</span>' : "";

function agPanel() {
  const f = AG.data;
  if (!f) return "";
  const eff = f.effective, rule = f.rule, live = f.live, fin = live ? live.final : null;
  const members = new Set([...(rule.age_members || []), ...(rule.gender_members || [])]);
  const stored = Object.fromEntries((f.models || []).map((m) => [m.name, m]));
  const names = [...new Set([...(live ? Object.keys(live.models) : []), ...Object.keys(stored)])];
  const wait = '<span class="muted">…</span>';
  const rows = names.map((name) => {
    const lv = live && live.models[name], st = stored[name], on = agVisible(name);
    const role = members.has(name) ? `<b>в правиле</b>${live && fin && Object.keys(fin).length ? ' <b class="ok">← дала итог</b>' : ""}` : '<span class="muted">для сравнения</span>';
    if (lv && lv.error) return `<tr data-agrow="${esc(name)}"><td></td><td><b>${esc(agName(name))}</b></td><td>${role}</td><td colspan="6" class="bad">ошибка: ${esc(lv.error)}</td></tr>`;
    return `<tr class="${on ? "" : "off"}" data-agrow="${esc(name)}"><td><label><input type="checkbox" data-agm="${esc(name)}" ${on ? "checked" : ""}><span class="swatch" style="background:${agColor(name)}"></span></label></td>
      <td><b>${esc(agName(name))}</b><br><span class="hint">${esc((lv || st || {}).title || "")}</span></td><td>${role}</td>
      <td class="num">${lv ? agGender(lv.direct.male) : wait}</td><td class="num">${lv ? agGender(lv.mirrored.male) : wait}</td>
      <td class="num">${lv ? agAge(lv.direct) : wait}</td><td class="num">${lv ? agAge(lv.mirrored) : wait}</td>
      <td class="num">${st ? `${agGender(st.male)}<br>${agAge(st)}` : '<span class="muted">нет в базе</span>'}</td></tr>`;
  }).join("");
  const acc = f.accuracy;
  const accText = acc ? `<div class="sum"><b>Точность на открытых наборах:</b> ${esc(acc.text)}.
      <span class="hint">В целом: возраст ±${fmt(acc.overall.utk_age_mae, 1)} года (UTKFace), в интервале FairFace ${fmt((acc.overall.fairface_age_inside || 0) * 100, 0)} %;
      пол ${fmt((acc.overall.utk_gender || 0) * 100, 1)} % UTKFace, ${fmt((acc.overall.fairface_gender || 0) * 100, 1)} % FairFace, ${fmt((acc.overall.celeba_gender || 0) * 100, 1)} % CelebA. Это средняя ошибка на чужих лицах, не гарантия для этого.</span></div>` : "";
  const spread = live && live.spread ? [live.spread.age != null ? `модели расходятся по возрасту на ${live.spread.age} лет` : "",
    live.spread.gender_split ? '<span class="bad">модели спорят о поле</span>' : ""].filter(Boolean).join(" · ") : "";
  const man = f.manual || {};
  const genderSel = `<select data-aglabel="gender"><option value="">— как у моделей</option>${["male", "female", "unable_to_identify"].map((v) =>
    `<option value="${v}" ${(man.gender || {}).value === v ? "selected" : ""}>${esc(v === "unable_to_identify" ? "не определить" : vru("gender", v))}</option>`).join("")}</select>`;
  const ageInp = `<input type="text" inputmode="decimal" data-aglabel="age_estimate" value="${esc((man.age_estimate || {}).value ?? "")}" placeholder="лет или пусто" style="width:90px">`;
  const liveLine = live && fin ? `Живой пересчёт по правилу: ${agGender(fin.gender ? (fin.gender === "male" ? fin.gender_conf : 1 - fin.gender_conf) : null)} · возраст ${fin.age != null ? `<b>${fin.age.toFixed(1)}</b> (${esc(agGroup(fin.group))})` : "—"}` : "";
  const waitLive = f.live_error ? `<div class="bad">Живой разбор не удался: ${esc(f.live_error)}</div>`
    : !live ? '<div class="hint">Ответы моделей прямо и в отражении — считаю (модели прогоняются заново; первый раз до ~20 с)…</div>' : "";
  return `<div class="posecard"><b>Лицо №${f.face_id}</b> — итог: пол <b>${esc(eff.gender ? vru("gender", eff.gender) : "—")}</b> ${agSrc(eff.gender_source)}${f.ensemble.gender_conf != null && eff.gender_source === "model" ? ` <span class="hint">уверенность ${Math.round(f.ensemble.gender_conf * 100)} %</span>` : ""}
      · возраст <b>${eff.age != null ? yearsRu(eff.age) : "—"}</b> ${agSrc(eff.age_source)} · группа <b>${esc(agGroup(eff.age_group))}</b> ${agSrc(eff.age_group_source)}
    <div class="sum">Правило: ${esc(rule.text)}. <b>${esc(rule.source_text)}</b>.</div>
    ${liveLine ? `<div class="sum">${liveLine}${spread ? " · " + spread : ""}</div>` : ""}
    ${accText}
    <div class="sum">Ваша метка (сильнее модели; возраст задаёт и группу): пол ${genderSel} возраст ${ageInp}</div>${waitLive}
    <table class="posetab"><tr><th></th><th>модель — что видела</th><th>роль</th><th>пол прямо</th><th>пол по отражению</th><th>возраст прямо</th><th>по отражению</th><th>в базе (анализ)</th></tr>${rows}</table>
    ${live && live.skipped && Object.keys(live.skipped).length ? `<div class="hint">Не загружены: ${Object.entries(live.skipped).map(([n, w]) => `${esc(n)} — ${esc(w)}`).join("; ")}</div>` : ""}</div>`;
}

// ---- «Для разработчика»: отчёт исследования возраста и пола (configs/age_gender_selected.yaml) ----
async function agReport(box) {
  let t;
  try { t = await getJSON("/api/agegender/report"); } catch (e) { return; }
  const card = document.createElement("div");
  card.className = "card"; card.style.display = "block";
  if (!t.present) { card.innerHTML = "<b>Возраст и пол: исследование</b><br><span class=\"muted\">правила нет — python -m scraper agegender select</span>"; box.appendChild(card); return; }
  const mark = (b) => b === true ? ' <span class="ok">✓</span>' : b === false ? ' <span class="bad">✗</span>' : "";
  const ds = t.datasets.map((d) => `<div style="margin-top:8px"><b>${esc(d.title)}</b> <span class="hint">${d.faces} лиц</span>
    <div class="ftablewrap"><table><tr><th></th><th>было</th><th>стало</th>${d.single_names.map((n) => `<th class="hint">${esc(n)}</th>`).join("")}</tr>
    ${d.rows.map((r) => `<tr><td>${esc(r.label)}</td><td>${esc(r.was)}</td><td><b>${esc(r.now)}</b>${mark(r.better)}</td>${r.single.map((v) => `<td class="hint">${esc(v)}</td>`).join("")}</tr>`).join("")}</table></div></div>`).join("");
  const bands = t.bands.map((b) => `<div style="margin-top:8px"><b>По возрасту — ${esc(b.title)}</b>
    <div class="ftablewrap"><table><tr><th>лет</th><th>лиц</th><th>ошибка возраста: было</th><th>стало</th><th>сдвиг (+ старит)</th><th>пол: было</th><th>стало</th>${b.single_names.map((n) => `<th class="hint">${esc(n)}, ош.</th>`).join("")}</tr>
    ${b.rows.map((r) => `<tr><td>${esc(r.band)}</td><td>${r.n ?? "—"}</td><td>${esc(r.age_was)}</td><td><b>${esc(r.age_now)}</b></td><td>${esc(r.bias_now)}</td><td>${esc(r.gender_was)}</td><td><b>${esc(r.gender_now)}</b></td>${r.single_age.map((v) => `<td class="hint">${esc(v)}</td>`).join("")}</tr>`).join("")}</table></div></div>`).join("");
  card.innerHTML = `<b>Возраст и пол: исследование на открытых наборах</b> <span class="hint">(то же — python -m scraper agegender report)</span><br>
    ${esc(t.rule.text)}. <span class="hint">Замер ${esc(t.created || "")}. «Было» — прежнее сведение (молчание «не определить» — ошибка), «стало» — выбранное правило, справа — каждая модель отдельно.</span>${ds}${bands}`;
  box.appendChild(card);
}
