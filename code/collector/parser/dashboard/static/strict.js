"use strict";
// Строгий отбор (D-057) в «Разметке»: размер лица, «как на документ», «живое лицо» и ручное решение
// по отсеянному — «всё же годное» / «подтвердить отказ». Подключается к review.html одной строкой;
// там — только вызовы strictParams / strictSize / strictButtons / strictClick / strictCard / strictCardWire.
(() => {
  const NOT_OVERRIDABLE = ["duplicate", "source_deleted", "manual_removed"];
  const SEL_RU = {accept: "вы вернули в годные", reject: "вы подтвердили отказ"};
  const minSize = () => (F && F.data && F.data.settings && F.data.settings.min_face_height_px) || 0;

  // --- фильтры «Найдено»: высота лица и ручная проверка ---------------------------------------
  const bar = document.querySelector("#found .bar");
  if (bar) {
    bar.insertAdjacentHTML("beforeend",
      `<label title="Высота лица на исходном фото: от линии роста волос до низа подбородка, вдоль лица (наклон головы учтён; по точкам лица MediaPipe, без точек — по рамке)">Высота лица
         <select id="fSize"><option value="">любая</option><option value="200">от 200 px</option><option value="300">от 300 px</option>
         <option value="400">от 400 px</option><option value="600">от 600 px</option><option value="800">от 800 px</option></select></label>
       <label id="fReviewBox" title="Отсеянные фильтрами можно вернуть вручную («всё же годное») или подтвердить отказ">Проверка
         <select id="fReview"><option value="">все</option><option value="unreviewed">вы ещё не смотрели</option>
         <option value="accept">вы вернули в годные</option><option value="reject">вы подтвердили отказ</option></select></label>`);
    const keep = (id) => {
      const el = document.getElementById(id);
      const saved = lsGet("strict:" + id);
      if (saved) el.value = saved;
      el.addEventListener("change", () => { lsSet("strict:" + id, el.value); loadFound(true); });
    };
    keep("fSize"); keep("fReview");
    if (lsGet("strict:fSize") || lsGet("strict:fReview")) setTimeout(() => loadFound(true), 0);
  }
  const hint = document.getElementById("fHint");
  if (hint) hint.insertAdjacentHTML("beforeend", " Отсеянное — «Отклонённые»: причина, «всё же годное» / «подтвердить отказ».");

  window.strictParams = () => {
    const p = {};
    const size = document.getElementById("fSize"), review = document.getElementById("fReview");
    if (size && size.value) p.min_size = size.value;
    if (review && review.value) p.review = review.value;
    return p;
  };

  // текст (плитка экранирует его сама): высота лица (линия волос — подбородок, D-078); мельче порога — с пометкой
  window.strictSize = (it) => {
    const h = it.size_px != null ? it.size_px : it.h;
    if (h == null) return "";
    const small = minSize() && h < minSize();
    return `высота лица ${Math.round(h)} px${small ? ` < ${minSize()}` : ""}`;
  };

  window.strictButtons = (it) => {
    if (it.dup_hidden || it.user_dropped) return "";
    const sel = it.selection;
    if (sel) return `<span class="hint">${esc(SEL_RU[sel] || sel)}</span><button class="btn" data-sel="none" title="Снять ваше решение — пусть решают фильтры">снять</button>`;
    if (it.status === "good") return `<button class="btn" data-sel="reject" title="Не годится (фильтры пропустили): убрать из годных навсегда">не годно</button>`;
    if (NOT_OVERRIDABLE.includes(it.reject_reason)) return "";
    return `<button class="btn" data-sel="accept" title="Фильтр ошибся: лицо годное — вернуть (анализ это не перетрёт)">всё же годное</button>`
      + `<button class="btn" data-sel="reject" title="Согласен с отказом: больше не показывать среди непроверенных">подтвердить отказ</button>`;
  };

  async function choose(id, value) {
    const r = await post("selection", {face_id: id, value: value === "none" ? null : value});
    toast(value === "accept" ? "Лицо возвращено в годные (ручное решение)" : value === "reject" ? "Отказ подтверждён"
      : `Решение снято${r.reject_reason ? ": " + (rejectRu(r.reject_reason) || r.reject_reason) : ""}`);
    summarySoon();
    return r;
  }

  window.strictClick = async (e, id) => {
    const btn = e.target.closest("button[data-sel]");
    if (!btn) return false;
    try { await choose(id, btn.dataset.sel); loadFound(true); } catch (err) { toast(err.message, true); }
    return true;
  };

  // --- карточка лица ---------------------------------------------------------------------------
  window.strictCard = (d) => {
    const f = d.found;
    if (!f) return "";
    const parts = [];
    if (f.size_px != null) {
      const small = f.min_face_height_px && f.size_px < f.min_face_height_px;
      const how = f.size_src === "box" ? "по рамке лица: точки не нашлись" : "от линии волос до подбородка";
      parts.push(`высота лица <b${small ? ' class="bad"' : ""}>${Math.round(f.size_px)} px</b> <span class="muted">(${how})</span>` +
        (f.min_face_height_px ? ` <span class="muted">нужно от ${f.min_face_height_px}</span>` : ""));
    }
    const pp = f.passport;
    if (pp && pp.assessed) {
      const hard = pp.hard.map((v) => esc(v.text)), warn = pp.warnings.map((v) => esc(v.text));
      parts.push(hard.length ? `как на документ: <b class="bad">нет</b> — ${hard.join("; ")}` : "как на документ: <b>да</b>");
      if (warn.length) parts.push(`<span class="muted">замечания: ${warn.join("; ")}</span>`);
    }
    if (f.not_live != null) parts.push(`не живое лицо (рисунок, статуя, маска…): <b${f.not_live >= 0.6 ? ' class="bad"' : ""}>${Math.round(f.not_live * 100)} %</b>`);
    const sel = f.selection;
    const can = !NOT_OVERRIDABLE.includes(f.reject_reason) && !d.excluded;  // скрытое дублем решается в «Дублях»
    const btns = sel ? `<span class="hint">${esc(SEL_RU[sel] || sel)}</span> <button class="btn" data-sel="none">снять решение</button>`
      : f.status === "good" ? '<button class="btn" data-sel="reject">не годно</button>'
      : can ? '<button class="btn" data-sel="accept">всё же годное</button> <button class="btn" data-sel="reject">подтвердить отказ</button>' : "";
    return `<div id="strictBox"><b>Строгий отбор</b> · ${parts.join(" · ")}${btns ? `<div class="actions" id="strictBtns">${btns}</div>` : ""}</div>`;
  };

  window.strictCardWire = (d, reload) => {
    document.querySelectorAll("#strictBtns button[data-sel]").forEach((b) => b.addEventListener("click", async () => {
      try { await choose(d.face_id, b.dataset.sel); reload(); if (activeTab === "found") loadFound(true); }
      catch (err) { toast(err.message, true); }
    }));
  };
})();
