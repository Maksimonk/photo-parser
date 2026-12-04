/* Общие помощники страниц дашборда (window.PP): экранирование, запросы с понятной ошибкой, защита от
   устаревших ответов, статусы по-русски, состояние в адресе, опрос только видимой вкладки.
   Подключается раньше скриптов страницы: <script src="/static/common.js"></script>.
   Чистые функции (без DOM) проверяются тестом через JavaScriptCore (tests/test_dashboard_frontend.py). */
(function (root) {
  "use strict";
  const PP = root.PP || {};

  PP.esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // --- запросы: ответ не JSON (502, пустое тело, обрыв) — понятная ошибка, а не «Unexpected token» ---
  PP.readJSON = async (resp) => {
    try { return await resp.json(); } catch (_e) { return { error: `HTTP ${resp.status}` }; }
  };
  // ошибка запроса: что именно не ответило и почему (status 0 — сервер не ответил вовсе)
  PP.requestError = (url, status, message) => {
    const e = new Error(status ? `${message || "HTTP " + status}` : "сервер не отвечает");
    e.status = status || 0;
    e.url = url;
    return e;
  };
  PP.fetchJSON = async (url, opts) => {
    let resp;
    try { resp = await fetch(url, Object.assign({ cache: "no-store" }, opts || {})); }
    catch (err) {
      if (err && err.name === "AbortError") throw err;
      throw PP.requestError(url, 0);
    }
    const data = await PP.readJSON(resp);
    if (!resp.ok) throw PP.requestError(url, resp.status, (data && data.error) || `HTTP ${resp.status}`);
    return data;
  };
  // короткое имя запроса для сообщения: «/api/runs»
  PP.shortUrl = (url) => String(url || "").split("?")[0];

  // --- устаревшие ответы: каждый новый запрос получает номер; ответ на прежний не применяется ---
  PP.latest = () => {
    let n = 0;
    return { next: () => ++n, current: (x) => x === n, get value() { return n; } };
  };

  // --- статусы по-русски (те же слова, что в обзоре главной) ---
  PP.STATUS_RU = {
    image: { downloaded: "скачано", duplicate: "дубль", pending: "в очереди", downloading: "качается",
      deleted: "удалено", failed: "ошибка скачивания", skipped: "не картинка", null: "в очереди", "": "в очереди" },
    link: { parsed: "разобрано", parsing: "разбирается", pending: "в очереди", failed: "ошибка — будет повтор",
      captcha: "капча — повтор позже", dead: "попытки исчерпаны", gone: "страницы нет", robots: "запрет robots.txt",
      blocked: "в списке запретов", popup_closed: "всплывающая вкладка", null: "в очереди", "": "в очереди" },
    run: { running: "идёт", finished: "завершён", interrupted: "прерван", failed: "с ошибкой" },
    task: { starting: "запускается", running: "идёт", stopping: "останавливается", done: "готово",
      warn: "готово с предупреждениями", failed: "ошибка", stopped: "остановлено", interrupted: "прервано: процесс исчез",
      killed: "прервано" },
    level: { ok: "ок", info: "сведения", warn: "внимание", warning: "внимание", error: "ошибка", fail: "сбой" },
  };
  PP.statusRu = (kind, value) => {
    const key = value == null ? "null" : String(value);
    const dict = PP.STATUS_RU[kind] || {};
    return Object.prototype.hasOwnProperty.call(dict, key) ? dict[key] : key;
  };

  // --- фильтр столбца на главной: какие значения отмечены → спецификация для сервера ---
  // Сервер показывает не больше 400 разных значений (capped). Тогда снятие галки — «исключить это»
  // (out), а не «оставить только отмеченные из первых 400» (in): иначе пропадают все строки за пределами
  // списка. Явный выбор нескольких из многих (снята «все», отмечено немного) — по-прежнему in.
  // values — все показанные сервером значения; visible — видимые в окне (поиск); checked — отмеченные из видимых.
  PP.facetSpec = ({ values, visible, checked, prev, searching, capped }) => {
    prev = prev || {};
    const chk = new Set(checked);
    if (!capped && !prev.out) {
      if (searching) {
        const next = new Set(prev.in ? prev.in : values);
        visible.forEach((v) => (chk.has(v) ? next.add(v) : next.delete(v)));
        return next.size !== values.length ? { in: [...next] } : {};
      }
      return checked.length !== values.length ? { in: checked.slice() } : {};
    }
    if (prev.in) {  // уже выбран явный список — меняем его
      const next = new Set(prev.in);
      visible.forEach((v) => (chk.has(v) ? next.add(v) : next.delete(v)));
      return { in: [...next] };
    }
    const unchecked = visible.filter((v) => !chk.has(v));
    if (!searching && !prev.out && checked.length && checked.length < unchecked.length) return { in: checked.slice() };
    const out = new Set(prev.out || []);
    visible.forEach((v) => (chk.has(v) ? out.delete(v) : out.add(v)));
    return out.size ? { out: [...out] } : {};
  };
  // отмечена ли галка значения при открытии окна
  PP.facetChecked = (spec, item) => {
    spec = spec || {};
    if (spec.in) return spec.in.includes(item);
    if (spec.out) return !spec.out.includes(item);
    return true;
  };
  PP.FACET_CAP = 400;

  // --- даты «дд.мм.гггг [чч:мм[:сс]]» — для фильтров «больше / меньше» ---
  // В базе сбора время — строкой «дд.мм.гггг чч:мм:сс UTC»: сравнивать её как текст нельзя (01.12 < 19.11).
  // Возвращает {epoch, iso, stamp} или null; end — верхняя граница: только дата → конец дня.
  PP.parseDay = (text, end) => {
    const m = /^\s*(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?(?:\s*UTC)?\s*$/.exec(String(text || ""));
    if (!m) return null;
    const dateOnly = m[4] == null;
    const h = dateOnly ? (end ? 23 : 0) : +m[4], mi = dateOnly ? (end ? 59 : 0) : +m[5];
    const s = m[6] != null ? +m[6] : (dateOnly && end ? 59 : 0);
    const ms = Date.UTC(+m[3], +m[2] - 1, +m[1], h, mi, s);
    if (!Number.isFinite(ms)) return null;
    const p = (n) => String(n).padStart(2, "0");
    return { epoch: ms / 1000, iso: `${m[3]}-${p(+m[2])}-${p(+m[1])} ${p(h)}:${p(mi)}:${p(s)}`,
      stamp: `${p(+m[1])}.${p(+m[2])}.${m[3]} ${p(h)}:${p(mi)}:${p(s)} UTC` };
  };

  // --- состояние в адресе (#k=v&…) без URLSearchParams (его нет в старых движках и в тестах) ---
  PP.parseHash = (hash) => {
    const out = {};
    for (const part of String(hash || "").replace(/^#/, "").split("&")) {
      if (!part) continue;
      const i = part.indexOf("=");
      const k = decodeURIComponent((i < 0 ? part : part.slice(0, i)).replace(/\+/g, " "));
      if (k) out[k] = decodeURIComponent((i < 0 ? "" : part.slice(i + 1)).replace(/\+/g, " "));
    }
    return out;
  };
  PP.buildHash = (state) => "#" + Object.entries(state)
    .filter(([, v]) => v !== "" && v != null)
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join("&");

  // --- опрос: только пока вкладка браузера видна; при возвращении — сразу ---
  // fn — async; period — мс или функция → мс. Возвращает {kick(): опросить сейчас, stop()}.
  PP.poll = (fn, period) => {
    let timer = null, busy = false, stopped = false;
    const visible = () => !root.document || root.document.visibilityState !== "hidden";
    const plan = () => {
      clearTimeout(timer);
      if (stopped || !visible()) return;
      timer = setTimeout(run, typeof period === "function" ? period() : period);
    };
    async function run() {
      if (busy || stopped) return;
      if (!visible()) { clearTimeout(timer); return; }
      busy = true;
      try { await fn(); } catch (_e) { /* ошибку показывает сама fn */ } finally { busy = false; plan(); }
    }
    if (root.document) root.document.addEventListener("visibilitychange", () => { if (visible()) run(); else clearTimeout(timer); });
    return { kick: () => { clearTimeout(timer); run(); }, stop: () => { stopped = true; clearTimeout(timer); } };
  };

  // --- размер в байтах словами ---
  PP.bytes = (b) => {
    if (b == null || !Number.isFinite(Number(b))) return "—";
    const u = ["Б", "КБ", "МБ", "ГБ", "ТБ"]; let i = 0; let v = Number(b);
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (i ? v.toFixed(v < 10 ? 1 : 0) : String(v)) + " " + u[i];
  };

  root.PP = PP;
})(typeof window !== "undefined" ? window : globalThis);
