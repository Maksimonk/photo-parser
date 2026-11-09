"""Отчёт исследования возраста и пола — из ``configs/age_gender_selected.yaml`` (аналог ``pose report``).

Одни и те же таблицы — в дашборде («Для разработчика» → «Возраст и пол: исследование») и в
``python -m scraper agegender report``: было (прежнее сведение моделей) → стало (выбранное
правило) по каждому отложенному набору, по возрастным полосам UTKFace и CACD, и каждая модель
отдельно. Ничего не пересчитывает: только читает записанный замер.
"""

from __future__ import annotations

from typing import Any, Optional

SINGLE = (("mivolo/p", "MiVOLO"), ("fairface/p", "FairFace"), ("genderage/p", "genderage"),
          ("clip_b16/p", "CLIP B16"), ("clip_b32/p", "CLIP B32"))
DATASETS = {
    "utkface": "UTKFace (отложенная часть: точный возраст 0–116, пол)",
    "fairface": "FairFace (половина валидации, которую выбор не видел: возраст интервалами, пол)",
    "cacd": "CACD (знаменитости 14–20 лет: граница «подросток / взрослый»)",
    "celeba": "CelebA test (пол; genderage на нём обучен — его цифра завышена)",
}
# (раздел, ключ, подпись, формат, лучше — меньше?)
METRICS = (
    ("age", "mae", "возраст: средняя ошибка, лет", "{:.2f}", True),
    ("age", "median_ae", "возраст: медиана ошибки, лет", "{:.2f}", True),
    ("age", "cs5", "возраст: ошибка ≤ 5 лет, доля", "pct", False),
    ("age", "bias", "возраст: сдвиг (+ старит), лет", "{:+.2f}", None),
    ("age", "inside", "возраст в интервале набора, доля", "pct", False),
    ("age", "mae_to_bin", "возраст: ошибка до интервала, лет", "{:.2f}", True),
    ("age", "minor_adult_balanced", "до 18 / 18+: точность (сбаланс.)", "pct", False),
    ("gender", "balanced_accuracy", "пол: точность (сбалансированная)", "pct", False),
    ("gender", "answered", "пол: доля лиц с ответом", "pct", False),
)


def _fmt(v: Any, how: str) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.1f} %" if how == "pct" else how.format(float(v))


def tables(doc: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Структура отчёта для дашборда: правило, наборы (было/стало/модели), полосы возраста."""
    if not doc:
        return {"present": False}
    from .agegender_explain import _rule_info

    test = doc.get("test") or {}
    out: dict[str, Any] = {"present": True, "rule": _rule_info(doc), "created": doc.get("created"),
                           "detector": doc.get("detector"), "datasets": [], "bands": []}
    for ds, title in DATASETS.items():
        res = test.get(ds)
        if not res:
            continue
        rows = []
        for sec, key, label, how, lower in METRICS:
            was = ((res.get("сейчас") or {}).get(sec) or {}).get(key)
            now = ((res.get("выбрано") or {}).get(sec) or {}).get(key)
            if was is None and now is None:
                continue
            better = None
            if lower is not None and was is not None and now is not None and was != now:
                better = (now < was) if lower else (now > was)
            rows.append({"label": label, "was": _fmt(was, how), "now": _fmt(now, how), "better": better,
                         "single": [_fmt(((res.get(k) or {}).get(sec) or {}).get(key), how) for k, _ in SINGLE]})
        out["datasets"].append({"key": ds, "title": title, "faces": res.get("faces"), "rows": rows,
                                "single_names": [n for _, n in SINGLE]})
    for ds in ("utkface", "cacd"):
        res = test.get(ds) or {}
        was_a = ((res.get("сейчас") or {}).get("age") or {}).get("bands") or {}
        now_a = ((res.get("выбрано") or {}).get("age") or {}).get("bands") or {}
        was_g = ((res.get("сейчас") or {}).get("gender") or {}).get("bands") or {}
        now_g = ((res.get("выбрано") or {}).get("gender") or {}).get("bands") or {}
        rows = []
        for band in now_a or was_a:
            a0, a1, g0, g1 = (was_a.get(band) or {}), (now_a.get(band) or {}), (was_g.get(band) or {}), (now_g.get(band) or {})
            rows.append({"band": band.replace("66-120", "66+").replace("-", "–"), "n": a1.get("n") or a0.get("n"),
                         "age_was": _fmt(a0.get("mae"), "{:.2f}"), "age_now": _fmt(a1.get("mae"), "{:.2f}"),
                         "bias_now": _fmt(a1.get("bias"), "{:+.2f}"),
                         "gender_was": _fmt(g0.get("accuracy"), "pct"), "gender_now": _fmt(g1.get("accuracy"), "pct"),
                         "single_age": [_fmt((((res.get(k) or {}).get("age") or {}).get("bands") or {}).get(band, {}).get("mae"),
                                             "{:.2f}") for k, _ in SINGLE]})
        if rows:
            out["bands"].append({"key": ds, "title": DATASETS[ds], "rows": rows, "single_names": [n for _, n in SINGLE]})
    return out


def text(doc: Optional[dict[str, Any]]) -> str:
    """Тот же отчёт — текстом для терминала."""
    t = tables(doc)
    if not t.get("present"):
        return "[*] правила возраста и пола нет: python -m scraper agegender select"
    names = t["datasets"][0]["single_names"] if t["datasets"] else []
    lines = ["Возраст и пол — исследование на открытых наборах (configs/age_gender_selected.yaml)",
             f"Правило: {t['rule']['text']}", f"Замер: {t.get('created') or '—'}", ""]

    def row(cells: list[str], widths: list[int]) -> str:
        return "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths, strict=True)))

    for ds in t["datasets"]:
        lines.append(f"== {ds['title']} — {ds['faces']} лиц")
        head = ["", "было", "стало", *names]
        body = [[r["label"], r["was"], r["now"] + (" ✓" if r["better"] else " ✗" if r["better"] is False else ""),
                 *r["single"]] for r in ds["rows"]]
        widths = [max(len(x[i]) for x in [head, *body]) for i in range(len(head))]
        lines += [row(head, widths), *[row(b, widths) for b in body], ""]
    for bd in t["bands"]:
        lines.append(f"== по возрасту — {bd['title']}")
        head = ["лет", "лиц", "ошибка было", "стало", "сдвиг", "пол было", "стало", *[f"{n} ош." for n in bd["single_names"]]]
        body = [[r["band"], str(r["n"] or "—"), r["age_was"], r["age_now"], r["bias_now"], r["gender_was"],
                 r["gender_now"], *r["single_age"]] for r in bd["rows"]]
        widths = [max(len(x[i]) for x in [head, *body]) for i in range(len(head))]
        lines += [row(head, widths), *[row(b, widths) for b in body], ""]
    lines.append("«было» — прежнее сведение моделей (молчание «не определить» считается ошибкой); "
                 "«стало» — выбранное правило; модели — каждая отдельно, прямой ответ.")
    return "\n".join(lines)
