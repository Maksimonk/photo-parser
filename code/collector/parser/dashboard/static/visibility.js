"use strict";
// Видимость лица по зонам (D-075) в «Разметке»: строка-таблица в карточке лица, «Показать зоны» на
// снимке, фильтр «Видимость лица не ниже … %» в «Ещё фильтры» и колонка таблицы «Лица».
// Подключается к review.html одной строкой; там — только вызовы visCard / visCardWire / visParams /
// visHead / visCell. Левый / правый — с точки зрения человека на фото.
(() => {
  const ZONES = [["face_oval", "овал лица"], ["left_eye", "левый глаз"], ["right_eye", "правый глаз"], ["mouth", "рот"],
    ["left_nostril", "левая ноздря"], ["right_nostril", "правая ноздря"], ["left_ear", "левое ухо"], ["right_ear", "правое ухо"]];
  const ZONE_RU = Object.fromEntries(ZONES);
  const OCC_RU = {hair: "волосы", headwear: "головной убор", glasses: "тёмные очки", object: "предмет / фон",
    skin: "что-то цвета кожи (рука?)"};
  const NULL_RU = {pose_hidden: "не видна по ракурсу", out_of_frame: "за краем фото", too_small: "лицо мелкое",
    no_mesh: "точки лица не найдены", other_face: "точки — у соседа", no_zones: "—"};
  const OK = 90, BAD = 50;  // как visibility.OK_PCT / BAD_PCT
  const pct = (v) => `${Math.round(v)} %`;

  // --- карточка лица ---------------------------------------------------------------------------
  // значение зоны: ваша метка, иначе ансамбль; причина «нет числа» и «чем закрыто» — из ответа модели
  function stored(d) {
    const attrs = d.attributes || {}, out = {};
    let any = false;
    for (const key of ["total", "key_min", ...ZONES.map(([z]) => z)]) {
      const a = attrs["vis_" + key];
      if (!a) continue;
      const m = (a.models || []).find((x) => x.model === "face_zones") || (a.models || [])[0] || {};
      const manual = a.manual != null && a.manual !== "unable_to_identify" ? Number(a.manual) : null;
      const value = manual ?? (a.ensemble && a.ensemble.value_num != null ? a.ensemble.value_num : m.value_num ?? null);
      out[key] = {visible: value, null_reason: m.null_reason || null, occluders: m.scores || {}, manual: manual != null};
      any = true;
    }
    return any ? out : null;
  }
  function state(z) {
    if (!z) return '<span class="muted">—</span>';
    if (z.visible == null) return `<span class="muted">${esc(NULL_RU[z.null_reason] || z.null_reason || "—")}</span>`;
    const occ = Object.entries(z.occluders || {}).filter(([k, v]) => OCC_RU[k] && v >= 0.05).sort((a, b) => b[1] - a[1]);
    const by = occ.length ? `: ${occ.slice(0, 2).map(([k]) => OCC_RU[k]).join(", ")}` : "";
    const closed = z.occluders && z.occluders.eye_closed ? " (глаз закрыт веками)" : "";
    if (z.visible >= OK) return `видна${closed}`;
    return z.visible >= BAD ? `<span class="warn">частично закрыта${esc(by)}</span>` : `<b class="bad">закрыта${esc(by)}</b>`;
  }
  function table(v, live) {
    const rows = ZONES.map(([k, ru]) => {
      const z = v[k];
      return `<tr><td>${esc(ru)}</td><td class="num">${z && z.visible != null ? pct(z.visible) : "—"}${z && z.manual ? " (вы)" : ""}</td><td>${state(z)}</td></tr>`;
    }).join("");
    const total = v.total && v.total.visible != null ? v.total.visible : v.total;
    const key = v.key_min && v.key_min.visible != null ? v.key_min.visible : v.key_min;
    const worst = ZONES.filter(([k]) => !k.endsWith("_ear") && v[k] && v[k].visible != null)
      .sort((a, b) => v[a[0]].visible - v[b[0]].visible)[0];
    const head = typeof total === "number"
      ? `итог <b${total < OK ? ' class="bad"' : ""}>${pct(total)}</b>` + (typeof key === "number" && worst
        ? ` · самая закрытая главная зона — ${esc(worst[1])} <b${key < BAD ? ' class="bad"' : ""}>${pct(key)}</b>` : "")
      : '<span class="muted">не посчитана</span>';
    return `<div class="hint">${head}${live ? " · посчитано сейчас" : ""}</div>
      <table class="vistable"><tr><th>зона (как у человека на фото)</th><th>видно</th><th>состояние</th></tr>${rows}</table>`;
  }

  window.visCard = (d) => {
    const v = stored(d);
    const btn = `<button class="btn" id="visShow" title="Посчитать сейчас и показать зоны на снимке: зелёный — видна, оранжевый — частично, красный — закрыта (красная заливка — чем), серый пунктир — не видна по ракурсу">Показать зоны</button>`;
    const note = v ? "" : '<span class="hint">анализ ещё не посчитал (или лицо отбраковано до признаков) — «Показать зоны» посчитает сейчас</span>';
    return `<details class="more" id="visBox" ${v && v.key_min && v.key_min.visible != null && v.key_min.visible < OK ? "open" : ""}>
      <summary>Видимость лица по зонам${v && v.total && v.total.visible != null ? `: ${pct(v.total.visible)}` : ""}</summary>
      <div id="visTable">${v ? table(v, false) : ""}</div><div class="actions">${btn} ${note}</div><div id="visImg"></div></details>`;
  };

  window.visCardWire = (d) => {
    const b = document.getElementById("visShow");
    if (!b) return;
    b.addEventListener("click", async () => {
      b.disabled = true;
      const box = document.getElementById("visImg");
      box.innerHTML = '<span class="hint">считаю зоны…</span>';
      try {
        const r = await getJSON("/api/review/zones/" + d.face_id);
        if (document.getElementById("visImg") !== box) return;
        if (r.error) { box.innerHTML = `<span class="bad">${esc(r.error)}</span>`; return; }
        box.innerHTML = r.image ? `<img src="${r.image}" alt="зоны лица" style="max-width:100%;border-radius:6px">` : "";
        if (!stored(d)) {
          const v = {...r.zones, total: r.total, key_min: r.key_min};
          document.getElementById("visTable").innerHTML = table(v, true);
        }
      } catch (e) { box.innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
      finally { b.disabled = false; }
    });
  };

  // --- «Лица»: фильтр в «Ещё фильтры» и колонка таблицы ----------------------------------------
  const more = document.querySelector("#fMoreBox > div");
  if (more) {
    more.insertAdjacentHTML("beforeend",
      `<label title="Видимость по зонам (точки лица + разбор): итог — взвешенное среднее зон; «самая закрытая главная зона» — минимум из овала, глаз, рта и ноздрей. Не посчитано или не видно по ракурсу — не проходит">Видимость лица не ниже
         <input type="number" id="fVisMin" min="0" max="100" step="5" placeholder="%" style="width:56px"> %
         <select id="fVisZone"><option value="total">итог</option><option value="key_min">самой закрытой главной зоны</option>
         ${ZONES.map(([z, ru]) => `<option value="${z}">${esc(ru)}</option>`).join("")}</select></label>`);
    // ссылка с фильтрами «Лиц» главнее запомненного в браузере (как в strict.js); первая загрузка «Лиц»
    // идёт после сводки и уже с этими значениями — отдельный запуск не нужен
    const fromLink = window.foundLinkHasFilters ? foundLinkHasFilters() : false;
    const [linkMin, linkZone] = ((window.readState ? readState() : {}).fVis || "").split(":");
    const want = {fVisMin: fromLink ? linkMin || "" : lsGet("vis:fVisMin"), fVisZone: fromLink ? linkZone || "" : lsGet("vis:fVisZone")};
    for (const id of ["fVisMin", "fVisZone"]) {
      const el = document.getElementById(id);
      if (want[id]) el.value = want[id];
      el.addEventListener("change", () => { lsSet("vis:" + id, el.value); loadFound(true); });
    }
    if (want.fVisMin) {
      const box = document.getElementById("fMoreBox");
      if (box) box.open = true;
    }
  }
  window.visParams = () => {
    const min = document.getElementById("fVisMin"), zone = document.getElementById("fVisZone");
    if (!min || min.value === "") return {};
    return {vis_min: min.value, vis_zone: zone ? zone.value : "total"};
  };
  window.visHead = () => ["видимость лица, %"];
  window.visCell = (it) => {
    if (it.vis_total == null) return '<td class="num"><span class="muted">—</span></td>';
    const worst = it.vis_worst && it.vis_key_min != null && it.vis_key_min < OK
      ? ` <span class="muted" title="самая закрытая главная зона">${esc(ZONE_RU[it.vis_worst] || it.vis_worst)} ${pct(it.vis_key_min)}</span>` : "";
    return `<td class="num"><b${it.vis_total < OK ? ' class="bad"' : ""}>${Math.round(it.vis_total)}</b>${worst}</td>`;
  };
})();
