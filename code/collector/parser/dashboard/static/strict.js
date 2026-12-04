"use strict";
// Строгий отбор (D-057) в «Разметке»: размер лица, «как на документ», «живое лицо» и ручное решение
// по отсеянному — «всё же годное» / «подтвердить отказ». Подключается к review.html одной строкой;
// там — только вызовы strictParams / strictSize / strictButtons / strictClick / strictCard / strictCardWire.
(() => {
  const NOT_OVERRIDABLE = ["duplicate", "source_deleted", "manual_removed"];
  const SEL_RU = {accept: "вы вернули в годные", reject: "вы подтвердили отказ"};
  const minSize = () => (F && F.data && F.data.settings && F.data.settings.min_face_height_px) || 0;
  const minFrame = () => (F && F.data && F.data.settings && F.data.settings.min_face_frame_px) || 0;
  const minSharp = () => (F && F.data && F.data.settings && F.data.settings.min_sharp_height_px) || 0;

  // --- фильтры «Лица»: высота лица и ручная проверка ---------------------------------------
  const bar = document.querySelector("#found .bar");
  if (bar) {
    bar.insertAdjacentHTML("beforeend",
      `<label title="Высота всей рамки с лицом на исходном фото — кадра, который уходит в папку лиц и в выгрузку (общая рамка детекторов с запасом, 3:4). По ней отбор по размеру (настройка «Высота кадра лица»)">Высота кадра
         <select id="fFrame"><option value="">любая</option><option value="300">от 300 px</option><option value="400">от 400 px</option>
         <option value="600">от 600 px</option><option value="800">от 800 px</option><option value="1000">от 1000 px</option></select></label>
       <label title="Высота лица на исходном фото: от линии роста волос до низа подбородка, вдоль лица (наклон головы учтён; по точкам лица MediaPipe, без точек — по рамке)">Высота лица
         <select id="fSize"><option value="">любая</option><option value="200">от 200 px</option><option value="300">от 300 px</option>
         <option value="400">от 400 px</option><option value="600">от 600 px</option><option value="800">от 800 px</option></select></label>
       <label title="Резкость лица (D-095): до какой высоты лицо можно уменьшить, чтобы оно стало резким. Размытие меряется в пикселях самого фото: крупное, но не в фокусе лицо 800 px с размытием 8 px — это ≈ 200 px">Резкость
         <select id="fSharp"><option value="">любая</option><option value="250">от 250 px</option><option value="300">от 300 px</option>
         <option value="350">от 350 px</option><option value="400">от 400 px</option><option value="600">от 600 px</option></select></label>
       <label id="fReviewBox" title="Отсеянные фильтрами можно вернуть вручную («всё же годное») или подтвердить отказ">Проверка
         <select id="fReview"><option value="">все</option><option value="unreviewed">вы ещё не смотрели</option>
         <option value="accept">вы вернули в годные</option><option value="reject">вы подтвердили отказ</option></select></label>`);
    // ссылка с фильтрами «Лиц» (из «Баланса», сохранённая) главнее запомненного в браузере: открывается ровно
    // то, что в ссылке. Значения ставятся сразу — первая загрузка «Лиц» (после сводки) уже идёт с ними.
    const fromLink = window.foundLinkHasFilters ? foundLinkHasFilters() : false;
    const st = window.readState ? readState() : {};
    const keep = (id) => {
      const el = document.getElementById(id);
      const saved = fromLink ? (st[id] || "") : lsGet("strict:" + id);
      if (saved && [...el.options].some((o) => o.value === saved)) el.value = saved;
      el.addEventListener("change", () => { lsSet("strict:" + id, el.value); loadFound(true); });
    };
    keep("fFrame"); keep("fSize"); keep("fSharp"); keep("fReview");
  }
  const hint = document.getElementById("fHint");
  if (hint) hint.insertAdjacentHTML("beforeend", " Отсеянное — «Отклонённые»: причина, «всё же годное» / «подтвердить отказ».");

  window.strictParams = () => {
    const p = {};
    const size = document.getElementById("fSize"), review = document.getElementById("fReview");
    const frame = document.getElementById("fFrame");
    if (frame && frame.value) p.min_frame = frame.value;
    if (size && size.value) p.min_size = size.value;
    const sharp = document.getElementById("fSharp");
    if (sharp && sharp.value) p.min_sharp = sharp.value;
    if (review && review.value) p.review = review.value;
    return p;
  };

  // текст (плитка экранирует его сама): кадр лица (D-084) и высота лица (линия волос — подбородок, D-078);
  // мельче порога — с пометкой
  window.strictSize = (it) => {
    const parts = [];
    if (it.frame_px != null) parts.push(`кадр ${Math.round(it.frame_px)} px${minFrame() && it.frame_px < minFrame() ? ` < ${minFrame()}` : ""}`);
    const h = it.size_px != null ? it.size_px : it.h;
    if (h != null) parts.push(`лицо ${Math.round(h)} px${minSize() && h < minSize() ? ` < ${minSize()}` : ""}`);
    if (it.sharp_px != null) parts.push(`резкость ${Math.round(it.sharp_px)} px${minSharp() && it.sharp_px < minSharp() ? ` < ${minSharp()}` : ""}`);
    return parts.join(", ");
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
    if (f.frame_px != null) {
      const small = f.min_face_frame_px && f.frame_px < f.min_face_frame_px;
      parts.push(`высота кадра лица <b${small ? ' class="bad"' : ""}>${Math.round(f.frame_px)} px</b> <span class="muted">(вся рамка с лицом, как в выгрузке)</span>` +
        (f.min_face_frame_px ? ` <span class="muted">нужно от ${f.min_face_frame_px}</span>` : ""));
    }
    if (f.size_px != null) {
      const small = f.min_face_height_px && f.size_px < f.min_face_height_px;
      const how = f.size_src === "box" ? "по рамке лица: точки не нашлись" : "от линии волос до подбородка";
      parts.push(`высота лица <b${small ? ' class="bad"' : ""}>${Math.round(f.size_px)} px</b> <span class="muted">(${how})</span>` +
        (f.min_face_height_px ? ` <span class="muted">нужно от ${f.min_face_height_px}</span>` : ""));
    }
    if (f.sharp_px != null) {
      const soft = f.min_sharp_height_px && f.sharp_px < f.min_sharp_height_px;
      parts.push(`резкость <b${soft ? ' class="bad"' : ""}>${Math.round(f.sharp_px)} px</b> <span class="muted">(резкое как лицо такой высоты; размытие ${Number(f.blur_px).toFixed(1)} px на фото)</span>` +
        (f.min_sharp_height_px ? ` <span class="muted">нужно от ${f.min_sharp_height_px}</span>` : ""));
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
