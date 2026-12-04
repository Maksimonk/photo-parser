"""Интерфейс дашборда (static/*): синтаксис всех скриптов и логика общих помощников (common.js).

Скрипты страниц проверяются движком JavaScript, если он есть на машине: JavaScriptCore (macOS, jsc) или
node. Нет движка (Linux-сервер без node) — проверки синтаксиса и логики пропускаются; строковые проверки
разметки идут всегда.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

import pytest

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "collector", "parser", "dashboard",
                      "static")
_JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"


def _engine() -> tuple[str, str] | None:
    if os.path.exists(_JSC):
        return "jsc", _JSC
    found = shutil.which("jsc")
    if found:
        return "jsc", found
    node = shutil.which("node")
    return ("node", node) if node else None


ENGINE = _engine()
needs_js = pytest.mark.skipif(ENGINE is None, reason="нет движка JavaScript (jsc / node)")


def _read(name: str) -> str:
    with open(os.path.join(STATIC, name), encoding="utf-8") as fh:
        return fh.read()


def _run_js(code: str, tmp_path) -> str:
    """Выполнить код (common.js уже подключён) и вернуть напечатанное."""
    path = tmp_path / "case.js"
    prelude = "" if ENGINE[0] == "jsc" else "const print = (...a) => console.log(...a);\n"
    path.write_text(prelude + _read("common.js") + "\n" + code, encoding="utf-8")
    res = subprocess.run([ENGINE[1], str(path)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "Exception" not in res.stdout + res.stderr, res.stdout + res.stderr
    return res.stdout.strip()


def _js_json(expr: str, tmp_path):
    return json.loads(_run_js(f"print(JSON.stringify({expr}));", tmp_path).splitlines()[-1])


def _inline_scripts(html: str) -> list[str]:
    return re.findall(r"<script>(.*?)</script>", html, re.S)


@needs_js
def test_all_dashboard_scripts_parse(tmp_path):
    """Ни один скрипт и ни один встроенный <script> страниц не ломается синтаксически."""
    sources: list[tuple[str, str]] = []
    for name in sorted(os.listdir(STATIC)):
        if name.endswith(".js"):
            sources.append((name, _read(name)))
        elif name.endswith(".html"):
            for i, body in enumerate(_inline_scripts(_read(name))):
                sources.append((f"{name}#{i}", body))
    assert len(sources) >= 10
    bad = []
    for label, body in sources:
        path = tmp_path / (re.sub(r"\W", "_", label) + ".js")
        path.write_text(body, encoding="utf-8")
        if ENGINE[0] == "jsc":
            res = subprocess.run([ENGINE[1], "-e", f"print(checkSyntax({json.dumps(str(path))}))"],
                                 capture_output=True, text=True, timeout=60)
        else:
            res = subprocess.run([ENGINE[1], "--check", str(path)], capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or "Exception" in res.stdout + res.stderr:
            bad.append(f"{label}: {res.stdout}{res.stderr}")
    assert not bad, "\n".join(bad)


def test_common_js_loaded_before_page_scripts():
    """common.js подключён на всех страницах раньше их собственных скриптов."""
    for page, own in (("index.html", "<script>\n    const PREVIEW_ROWS"), ("review.html", '<script>\n"use strict"'),
                      ("db.html", '<script>\n"use strict"'), ("control.html", '<script src="/static/control.js"')):
        html = _read(page)
        assert "/static/common.js" in html, page
        assert html.index("/static/common.js") < html.index(own), page


# --- фильтр столбца на главной: 400 значений -------------------------------------------------------

@needs_js
def test_facet_filter_unchecking_one_of_capped_list_excludes_only_it(tmp_path):
    """Снятие одной галки в списке, урезанном до 400 значений, — «кроме этого», а не «только первые 399»."""
    spec = _js_json("""(() => {
      const values = Array.from({length: 400}, (_, i) => "d" + i + ".ru");
      const checked = values.filter((v) => v !== "d7.ru");
      return PP.facetSpec({values, visible: values, checked, prev: {}, searching: false, capped: true});
    })()""", tmp_path)
    assert spec == {"out": ["d7.ru"]}


@needs_js
def test_facet_filter_small_list_and_explicit_choice(tmp_path):
    got = _js_json("""(() => {
      const values = ["a", "b", "c"];
      const many = Array.from({length: 400}, (_, i) => "v" + i);
      return {
        small: PP.facetSpec({values, visible: values, checked: ["a", "c"], prev: {}, searching: false, capped: false}),
        all: PP.facetSpec({values, visible: values, checked: values, prev: {}, searching: false, capped: false}),
        pick: PP.facetSpec({values: many, visible: many, checked: ["v1", "v2"], prev: {}, searching: false, capped: true}),
        search: PP.facetSpec({values: many, visible: ["v5"], checked: [], prev: {out: ["v1"]}, searching: true, capped: true}),
        back: PP.facetSpec({values: many, visible: ["v1"], checked: ["v1"], prev: {out: ["v1"]}, searching: true, capped: true}),
        checked: [PP.facetChecked({out: ["x"]}, "x"), PP.facetChecked({out: ["x"]}, "y"), PP.facetChecked({in: ["x"]}, "y")],
      };
    })()""", tmp_path)
    assert got["small"] == {"in": ["a", "c"]}
    assert got["all"] == {}
    assert got["pick"] == {"in": ["v1", "v2"]}
    assert sorted(got["search"]["out"]) == ["v1", "v5"]
    assert got["back"] == {}
    assert got["checked"] == [False, True, False]


def test_filters_out_excludes_values_beyond_facet_cap():
    """Сервер понимает «кроме» (out): исключается только снятое, строки за пределами 400 остаются."""
    from parser.dashboard import filters

    rows = [{"domain": f"d{i}.ru"} for i in range(1000)]
    spec = filters.parse_filters(json.dumps({"domain": {"out": ["d7.ru"]}}))
    assert spec == {"domain": {"out": ["d7.ru"]}}
    assert len(filters.apply_filters(rows, spec)) == 999


# --- даты на странице «Базы» -----------------------------------------------------------------------

@needs_js
def test_parse_day_bounds(tmp_path):
    got = _js_json("""[PP.parseDay("01.12.2026"), PP.parseDay("01.12.2026", true), PP.parseDay("5.1.2026 7:05"),
      PP.parseDay("19.11.2026 12:00:00 UTC"), PP.parseDay("вчера")]""", tmp_path)
    assert got[0]["iso"] == "2026-12-01 00:00:00" and got[0]["stamp"] == "01.12.2026 00:00:00 UTC"
    assert got[1]["iso"] == "2026-12-01 23:59:59"
    assert got[2]["iso"] == "2026-01-05 07:05:00"
    assert got[3]["epoch"] == 1795089600
    assert got[4] is None


# --- состояние в адресе, статусы, номера запросов ---------------------------------------------------

@needs_js
def test_hash_state_and_status_words(tmp_path):
    got = _js_json("""(() => {
      const st = PP.parseHash("#tab=found&fDomain=x.ru&fAttrs=gender%3Amale&empty=");
      return {st, back: PP.buildHash({tab: "errors", page: "", q: "а б"}),
        ru: [PP.statusRu("image", "downloaded"), PP.statusRu("image", null), PP.statusRu("link", "robots"),
             PP.statusRu("run", "finished"), PP.statusRu("task", "warn"), PP.statusRu("link", "новое")]};
    })()""", tmp_path)
    assert got["st"] == {"tab": "found", "fDomain": "x.ru", "fAttrs": "gender:male", "empty": ""}
    assert got["back"] == "#tab=errors&q=%D0%B0%20%D0%B1"
    assert got["ru"] == ["скачано", "в очереди", "запрет robots.txt", "завершён", "готово с предупреждениями", "новое"]


@needs_js
def test_latest_counter_rejects_stale_answers(tmp_path):
    got = _js_json("""(() => { const s = PP.latest(); const a = s.next(); const b = s.next();
      return [s.current(a), s.current(b)]; })()""", tmp_path)
    assert got == [False, True]


# --- «Разметка» ---------------------------------------------------------------------------------------

def test_found_first_load_waits_for_summary_and_link_filters_win():
    """Запомненный фильтр не запускает «Лица» раньше сводки и не стирает фильтры из ссылки (из «Баланса»)."""
    for name in ("strict.js", "visibility.js"):
        js = _read(name)
        assert "setTimeout(() => loadFound" not in js, name  # раньше: запуск до сводки → ошибка, пустая сетка
        assert "foundLinkHasFilters" in js, name
    html = _read("review.html")
    body = html[html.index("async function loadFound(reset) {"):]
    assert body.splitlines()[1].strip().startswith("if (!SUMMARY) return;")
    assert "fFrame: p.min_frame" in html and "fVis: p.vis_min" in html  # фильтры строгого отбора — в адресе


def test_quick_check_confirms_only_the_shown_set():
    """«Подтвердить всё на странице» — только показанные лица; устаревший ответ не подменяет страницу."""
    html = _read("review.html")
    load = html[html.index("async function loadFaces(reset) {"):html.index("function tileHTML(")]
    assert "V_SEQ.next()" in load and "if (!V_SEQ.current(seq)) return;" in load
    assert "V.prefetched.url === url" in load  # заранее загруженная страница — по адресу запроса
    confirm = html[html.index('$("#vConfirmPage")'):html.index('$("#vNext")')]
    assert "V_SEQ.current(shown)" in confirm and "if (V.loading)" in confirm
    assert 'addEventListener("unhandledrejection"' in html


def test_balance_keeps_changes_made_during_loading():
    js = _read("balance.js")
    assert "S.again = true" in js and "if (S.again) load();" in js


def test_db_page_dates_and_stale_tables():
    """«Базы»: дата в фильтре — граница времени (конец дня для «до»), «= дата» по строке-штампу — весь день;
    строки прежней таблицы не попадают под заголовок новой."""
    html = _read("db.html")
    assert "PP.parseDay" in html and 'c.unit === "stamp"' in html and 'UPPER = new Set(["lt", "le"])' in html
    assert "SHOW_SEQ.current(seq)" in html and "ROWS_SEQ.current(seq)" in html


# --- «Управление» -----------------------------------------------------------------------------------

def _control_fn(js: str, head: str) -> str:
    start = js.index(head)
    end = js.find("\n  }\n", start)
    return js[start:end]


def test_control_log_does_not_duplicate_on_second_click():
    """Повторный клик по задаче: прежний цикл опроса журнала останавливается (номер поколения)."""
    js = _read("control.js")
    assert "logView.gen" in js
    poll = _control_fn(js, "async function pollTask(gen)")
    assert "logView.gen === gen" in poll or "logView.gen !== gen" in poll


def test_control_categories_forever_merges_not_overwrites():
    """«Категории → Бесконечный парсинг» добавляет к списку автосбора на сервере, а не подменяет форму."""
    js = _read("control.js")
    assert 'mode: "forever"' in js and "/api/control/quick-links" in js


def test_control_retry_and_history_filter():
    js = _read("control.js")
    assert "/retry" in js and 'data-retry="run"' in js and 'data-retry="form"' in js
    assert 'id="histKind"' in _read("control.html")


def test_control_new_backend_features_hide_when_missing():
    """Служебные задачи — только те, что есть в каталоге; пустые шаблоны — скрыты при 404/501; карантин —
    очистка только старше 30 дней, с объёмом и предупреждением о необратимости."""
    js = _read("control.js")
    assert 'e.status === 404 || e.status === 501' in js and '$("epCard").hidden = true' in js
    assert "findKind(PURGE_IDS)" in js and "старше 30 дней" in js and "необратимо" in js
    assert 'older_than["30"]' in js


def test_control_polls_only_visible_tab():
    js = _read("control.js")
    for timer, fn in (("statusTimer", "refreshStatus"), ("cmpTimer", "refreshCompleteness"), ("envTimer", "refreshEnv")):
        assert f"if (!document.hidden) {timer} = setTimeout({fn}" in js
    assert "document.hidden ? 15000" not in js and "document.hidden ? 60000" not in js
    css = _read("control.html")
    assert "@media (max-width: 760px)" in css and "overflow-x:auto" in css.replace(" ", "")


# --- общая панель (nav.js) -------------------------------------------------------------------------

def test_nav_health_indicator_connection_and_hidden_tab():
    """Самопроверка — по /api/health (нет checks — нет значка); два сбоя подряд — «нет связи»; скрытая вкладка
    не опрашивает; после обновления страница ждёт перезапуска дашборда (другой pid) и обновляется сама."""
    js = _read("nav.js")
    assert '"/api/health"' in js and "Array.isArray(h.checks)" in js
    assert "fails !== 2" in js and "нет связи с дашбордом" in js
    assert "document.hidden ? 30000" not in js and "if (!document.hidden) timer = setTimeout(poll" in js
    assert "waitRestart()" in js and "location.reload()" in js and "обновление прервано" in js


def test_found_mass_actions_and_go_to_number():
    """«Лица»: отметить несколько плиток (Shift — подряд) → одно действие только к подходящим; Z отменяет всю
    пачку; лицо или фото — по номеру (и #face=N в адресе)."""
    html = _read("review.html")
    assert 'id="fMass"' in html and "data-pick" in html and "function pickFace(id, on, range)" in html
    assert "undoStack.push({multi: undo})" in html and "if (last.multi)" in html
    for sel in ("button[data-drop]", 'button[data-pose="slight_turn"]', 'button[data-pose="frontal"]',
                'button[data-sel="accept"]', 'button[data-sel="reject"]'):
        assert sel in html, sel
    assert 'id="goNum"' in html and "goFace(+st.face)" in html
    assert 'querySelectorAll("nav button[data-tab]")' in html  # кнопка «Открыть» в строке разделов — не вкладка


def test_review_drawing_works_with_touch_and_dialogs_are_marked():
    """Рамку лица рисуют и пальцем (pointer-события); окна — role=dialog, сообщения слышны экранному диктору."""
    html = _read("review.html")
    assert 'addEventListener("pointerdown"' in html and 'addEventListener("pointerup"' in html
    assert 'addEventListener("mousedown"' not in html
    assert "touch-action: none" in html
    assert 'id="modalBox" role="dialog" aria-modal="true"' in html and 'id="toast" role="status" aria-live="polite"' in html


def test_agegender_panel_ignores_answer_for_previous_face():
    js = _read("agegender.js")
    body = js[js.index("function cardAgeGender("):js.index('panel.addEventListener("change"')]
    first = body.index("await getJSON(`/api/agegender/face/${d.face_id}`)")
    assert body.index("if (AG.token !== token) return;", first) < body.index("AG.data = first;")
