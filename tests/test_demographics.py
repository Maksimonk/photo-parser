"""Этническая группа и тон кожи для баланса датасета (D-058): сведение, грубые группы, замер, вкладка «Баланс»."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pytest

from parser.analysis import balance, demographics
from parser.analysis import demographics_bench as bench
from parser.analysis import multimodel as mm
from parser.analysis import skintone_bench as sb
from parser.analysis.config import AnalysisConfig
from parser.analysis.ensemble import EnsembleResult, ModelVote
from parser.analysis.taxonomy import ATTRIBUTES, SENSITIVE_ATTRIBUTES, UNABLE, EnsembleRules
from parser.analysis.zoo import appearance
from parser.analysis.zoo.attributes import _C
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database


def vote(model, scores):
    return ModelVote(model, "v", Prediction.categorical("ethnicity", scores))


def test_new_attributes_are_sensitive_and_never_critical():
    for name in ("ethnic_group", "skin_group"):
        assert name in SENSITIVE_ATTRIBUTES and not ATTRIBUTES[name].critical
    assert set(ATTRIBUTES["ethnic_group"].values) == set(demographics.GROUPS)
    assert set(demographics.COARSE) == set(ATTRIBUTES["ethnicity"].values)


def test_coarse_sums_east_and_southeast_asia():
    g = demographics.coarse({"east_asian": 0.3, "southeast_asian": 0.3, "white": 0.4})
    assert g["asian"] == pytest.approx(0.6) and max(g, key=g.get) == "asian"


def test_combine_mean_log_prob_of_rule_members_only():
    votes = [vote("fairface", {"white": 0.9, "latino_hispanic": 0.1}),
             vote("clip_b16", {"white": 0.2, "latino_hispanic": 0.8}),
             vote("eth_arcface", {"white": 0.6, "latino_hispanic": 0.4}),
             vote("other", {"black": 1.0})]
    rule = {"members": ["fairface", "arcface"]}  # имя замера → модель анализа eth_arcface
    p = demographics.combine_ethnicity(votes, rule)
    expect = np.exp((np.log(0.9) + np.log(0.6)) / 2), np.exp((np.log(0.1) + np.log(0.4)) / 2)
    assert p["white"] == pytest.approx(expect[0] / sum(expect), rel=1e-4)
    assert p["black"] < 1e-6  # не участник правила
    # без правила — среднее вероятностей всех ответивших
    assert demographics.combine_ethnicity(votes, None)["black"] == pytest.approx(0.25)
    assert demographics.combine_ethnicity([ModelVote("x", "v", Prediction("ethnicity", null_reason="too_small"))],
                                          None) is None


def test_skin_group_scores_and_bounds():
    s = demographics.skin_group_scores(60.0, 30.0, 0.0)
    assert max(s, key=s.get) == "light" and sum(s.values()) == pytest.approx(1.0)
    assert max(demographics.skin_group_scores(-30.0, 30.0, 0.0).items(), key=lambda kv: kv[1])[0] == "dark"
    assert max(demographics.skin_group_scores(15.0, 30.0, 0.0).items(), key=lambda kv: kv[1])[0] == "medium"
    assert demographics.skin_group_scores(30.0, 30.0, 0.0)["light"] == pytest.approx(0.5, abs=0.02)


def test_apply_adds_group_and_skin(monkeypatch):
    monkeypatch.setattr(demographics, "selection", lambda: None)
    results = {"ethnicity": EnsembleResult("ethnicity", value="white", confidence=0.4),
               "skin_ita": EnsembleResult("skin_ita", value_num=-40.0, n_models=2)}
    votes = {"ethnicity": [vote("fairface", {"east_asian": 0.4, "southeast_asian": 0.35, "white": 0.25})]}
    demographics.apply(results, votes)
    assert results["ethnic_group"].value == "asian" and results["ethnic_group"].confidence == pytest.approx(0.75)
    assert results["ethnicity"].value == "white"  # без правила итог 7 классов — как у ансамбля
    assert results["skin_group"].value == "dark"
    # нет ответа ITA — группа «не определить»
    results = {"skin_ita": EnsembleResult("skin_ita")}
    demographics.apply(results, {})
    assert results["skin_group"].value == UNABLE and "ethnic_group" not in results


def test_selection_rule_and_heads(tmp_path, monkeypatch):
    head = demographics.Head("clip_b16", np.zeros(4), np.ones(4), np.eye(7, 4), np.zeros(7), 0.1)
    head.save(str(tmp_path / "ethnicity_heads" / "clip_b16.npz"))
    back = demographics.Head.load(str(tmp_path / "ethnicity_heads" / "clip_b16.npz"))
    x = np.array([[1.0, 0, 0, 0]])
    assert np.allclose(back.log_proba(x), head.log_proba(x)) and np.exp(back.log_proba(x)).sum() == pytest.approx(1.0)
    doc = {"ethnicity": {"members": ["fairface", "clip_b16"], "heads": {"clip_b16": "ethnicity_heads/clip_b16.npz"}},
           "skin": {"method": "none/skin/25-75", "light_above": 20.0, "dark_below": -10.0, "monk_shift": 30.0}}
    path = tmp_path / "demographics_selected.yaml"
    import yaml

    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_DEMOGRAPHICS", str(path))
    assert demographics.selection()["ethnicity"]["members"] == ["fairface", "clip_b16"]
    assert demographics.tag().startswith("dm") and demographics.skin_bounds() == (20.0, -10.0)
    assert demographics.head_for("clip_b16") is not None and demographics.head_for("arcface") is None
    assert demographics.skin_method_tag() == "none/skin/25-75"
    # ручная метка по Монку → грубая группа: светлые эталоны — «светлая», тёмные — «тёмная»
    assert demographics.monk_group(1) == "light" and demographics.monk_group(10) == "dark"
    # с правилом итог 7 классов подменяется сведением участников
    results = {"ethnicity": EnsembleResult("ethnicity", value="black", confidence=0.9)}
    demographics.apply(results, {"ethnicity": [vote("fairface", {"white": 0.9, "black": 0.1}),
                                               vote("clip_b16", {"white": 0.7, "black": 0.3})]})
    assert results["ethnicity"].value == "white" and results["ethnic_group"].value == "white"


# --- тон кожи ------------------------------------------------------------------------------------

def _face(tone=(120, 150, 200), size=128):
    """Кроп «лица»: фон, кожа, два белых глаза, рот; разбор 512×512 — по тем же областям."""
    crop = np.full((size, size, 3), (90, 90, 90), np.uint8)
    seg = np.zeros((512, 512), np.uint8)
    cv2.ellipse(crop, (size // 2, size // 2), (size // 3, size // 2 - 8), 0, 0, 360, tone, -1)
    cv2.ellipse(seg, (256, 256), (512 // 3, 248), 0, 0, 360, _C["skin"], -1)
    for x in (0.38, 0.62):
        cv2.circle(crop, (int(x * size), int(0.42 * size)), size // 18, (235, 235, 235), -1)
        cv2.circle(seg, (int(x * 512), int(0.42 * 512)), 512 // 18, _C["l_eye"], -1)
    cv2.rectangle(seg, (220, 360), (292, 380), _C["u_lip"], -1)
    return crop, seg


def test_skin_measure_variants():
    crop, seg = _face()
    reg = appearance.skin_regions(crop, seg, _C)
    assert reg["eroded"].sum() < reg["skin"].sum() and reg["upper"].sum() < reg["eroded"].sum()
    assert np.allclose(appearance.wb_gains("none", crop, reg, crop), 1.0)
    # экспозиция по белкам: тёмный снимок того же лица «осветляется» к тому же уровню
    dark = (crop * 0.6).astype(np.uint8)
    lab_a, _ = appearance.skin_lab(crop, reg["skin"], appearance.wb_gains("sclera_exp", crop, reg, crop))
    lab_b, _ = appearance.skin_lab(dark, reg["skin"], appearance.wb_gains("sclera_exp", dark, reg, dark))
    raw_b, _ = appearance.skin_lab(dark, reg["skin"], np.ones(3))
    assert abs(lab_a[0] - lab_b[0]) < abs(lab_a[0] - raw_b[0])
    # мало кожи — причина, а не число
    assert appearance.skin_lab(crop, np.zeros(crop.shape[:2], bool), np.ones(3)) == (None, "too_small")
    m = appearance.SkinMethod.parse("sclera_exp/upper/25-75")
    assert m.tag == "sclera_exp/upper/25-75" and m.trim == (25, 75)
    with pytest.raises(ValueError):
        appearance.SkinMethod.parse("x/skin/10-90")
    # ITA эталонов Монка убывают от светлого к тёмному; шкала по ITA — у ближайшего эталона
    assert all(a > b for a, b in zip(appearance.MONK_ITA, appearance.MONK_ITA[1:], strict=False))
    s = appearance.monk_from_ita(appearance.MONK_ITA[2])
    assert max(s, key=s.get) == "3"


def test_skin_tone_by_selected_method():
    crop, seg = _face(tone=(140, 170, 215))
    frame = np.full((200, 200, 3), 150, np.uint8)
    frame[:30, :] = 230  # светлые места кадра (окно, небо) — уровень экспозиции
    method = appearance.SkinMethod.parse("frame_exp/eroded/25-75")
    preds = {p.attribute: p for p in appearance.skin_tone_by_method(crop, seg, _C, frame, method, 14.0)}
    assert preds["skin_ita"].value_num is not None and preds["skin_tone"].scores
    # та же кожа на кадре вдвое темнее — экспозиция выравнивается, ITA почти тот же
    dark = {p.attribute: p for p in appearance.skin_tone_by_method((crop * 0.6).astype(np.uint8), seg, _C,
                                                                   (frame * 0.6).astype(np.uint8), method, 14.0)}
    assert abs(dark["skin_ita"].value_num - preds["skin_ita"].value_num) < 5
    gray = np.repeat(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
    assert appearance.skin_tone_by_method(gray, seg, _C, frame, method)[0].null_reason == "no_color"


def test_icc_and_bounds():
    rng = np.random.default_rng(0)
    people = {f"p{i}": list(10.0 * i + rng.normal(0, 1.0, 5)) for i in range(8)}
    good = sb.icc(people)
    noisy = sb.icc({k: list(rng.normal(0, 10.0, 5)) for k in people})
    assert good["icc"] > 0.95 and noisy["icc"] < 0.5 and good["within_sd"] < 2
    assert sb.group_agreement(people, 45.0, 15.0) > 0.9
    got = {str(i): {"orig": {"m": [50.0 + i, 0.0, 10.0]}} for i in range(-30, 31)}
    light, dark = sb.bounds(got, "m")
    assert light > dark


def test_perturbations_keep_the_frame():
    img = np.full((20, 20, 3), 100, np.uint8)
    assert sb.perturb(img, "dark").mean() == pytest.approx(60, abs=1)
    assert sb.perturb(img, "warm")[..., 2].mean() > img[..., 2].mean()


# --- замер этнической группы --------------------------------------------------------------------

def test_metrics_coarse_and_restricted():
    truth = ["white", "east_asian", "southeast_asian", "black"]
    p = np.full((4, 7), 1e-3)
    for i, c in enumerate(["white", "southeast_asian", "east_asian", "indian"]):
        p[i, bench.ETHNICITY.index(c)] = 1.0
    m = bench.metrics(truth, p / p.sum(axis=1, keepdims=True))
    assert m["acc7"] == 0.25 and m["acc"] == 0.75  # азиатов перепутали внутри группы — это не ошибка группы
    assert m["confusion"]["black"] == {"indian": 1}
    u = bench.metrics(["white", "asian", "indian"], p[:3] / p[:3].sum(axis=1, keepdims=True),
                      coarse_only=bench.UTK_GROUPS)
    assert u["acc"] == pytest.approx(2 / 3, abs=1e-3) and "acc7" not in u


def test_search_prefers_simplest_within_tie():
    rng = np.random.default_rng(1)
    n = 300
    truth = rng.integers(0, 7, n)
    logits = rng.normal(0, 1, (n, 2, 7))
    logits[np.arange(n), :, truth] += 3.0
    items = [bench.Item("fairface", f"s{i}", lambda: b"", bench.ETHNICITY[t], "guard") for i, t in enumerate(truth)]
    emb = rng.normal(0, 1, (n, 2, 512)).astype(np.float32)
    feats = bench.Features({f"s{i}": i for i in range(n)},
                           {"fairface": logits.astype(np.float32), "arcface": emb, "found": np.ones(n)})
    noise = demographics.Head("arcface", np.zeros(512), np.ones(512), np.zeros((7, 512)), np.zeros(7))
    cands, chosen = bench.search(items, feats, {"arcface": noise})
    assert chosen["members"] == ["fairface"]  # голова без сведений ничего не добавляет
    assert all(set(c["variants"].values()) == {"p"} for c in cands)


def test_head_training_recovers_signal():
    rng = np.random.default_rng(2)
    n = 700
    y = [bench.ETHNICITY[i % 7] for i in range(n)]
    centers = rng.normal(0, 1, (7, 16))
    X = np.stack([centers[bench.ETHNICITY.index(c)] + rng.normal(0, 0.3, 16) for c in y])
    head = bench.fit_head("clip_b16", X, y, 1.0)
    acc = np.mean(np.array(bench.ETHNICITY)[head.log_proba(X).argmax(axis=1)] == np.array(y))
    assert acc > 0.95


# --- баланс датасета -----------------------------------------------------------------------------

def test_distribution_missing_to_uniform():
    rows = [{"gender": g, "age_group": "unknown", "ethnic_group": e, "skin_group": "light", "domain": d,
             "face_id": i, "person_id": None}
            for i, (g, e, d) in enumerate([("male", "white", "a.ru")] * 6 + [("female", "black", "b.com")] * 2
                                          + [("female", "unknown", "b.com")])]
    d = balance.distribution(rows, "gender")
    by = {v["value"]: v for v in d["values"]}
    assert by["male"]["missing"] == 0 and by["female"]["missing"] == 3 and d["missing_total"] == 3
    assert by["female"]["level"] == "warn"  # 3 < 0.8 × 4.5
    e = balance.distribution(rows, "ethnic_group")
    eb = {v["value"]: v for v in e["values"]}
    assert e["unknown"] == 1 and eb["asian"]["missing"] == 6 and eb["asian"]["level"] == "low"
    # исключённая из цели группа не считается недостающей
    e2 = balance.distribution(rows, "ethnic_group", exclude=["asian", "indian", "middle_eastern", "latino_hispanic"])
    assert e2["missing_total"] == 4 and e2["target_share"] == 0.5
    c = balance.cross(rows, "gender", "ethnic_group", {"ethnic_group": ["asian", "indian", "middle_eastern",
                                                                        "latino_hispanic"]})
    assert c["total"] == 8 and c["missing_total"] == 6 * 4 - 8
    sites = balance.by_site(rows, {})
    assert sites[0]["domain"] == "a.ru" and sites[1]["helps"]["gender"] == 3
    assert balance.parse_exclude("age_group:0-12,gender:x,foo:bar,age_group:13-17") == {"age_group": ["0-12", "13-17"]}


def test_units_persons_take_the_common_value():
    rows = [{"face_id": 1, "person_id": 7, "domain": "a", "gender": "male", "age_group": "unknown",
             "ethnic_group": "white", "skin_group": "unknown"},
            {"face_id": 2, "person_id": 7, "domain": "a", "gender": "male", "age_group": "26-35",
             "ethnic_group": "white", "skin_group": "light"},
            {"face_id": 3, "person_id": 7, "domain": "b", "gender": "female", "age_group": "26-35",
             "ethnic_group": "white", "skin_group": "light"},
            {"face_id": 4, "person_id": None, "domain": "b", "gender": "female", "age_group": "unknown",
             "ethnic_group": "unknown", "skin_group": "unknown"}]
    u = balance.units(rows, "persons")
    assert len(u) == 2 and u[0]["gender"] == "male" and u[0]["age_group"] == "26-35" and u[0]["domain"] == "a"
    with pytest.raises(ValueError):
        balance.units(rows, "x")


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    now = time.time()
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, status) VALUES ('s', 'done')")
        for fid, reason in ((1, None), (2, None), (3, "low_confidence"), (4, "too_small")):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, det_score, reject_reason, created_at) "
                       "VALUES (?, 's', 0, 0, 90, 90, 0.9, ?, ?)", (fid, reason, float(fid)))
            db.execute("INSERT INTO face_pose_decision (face_id, filter_version, used, fallback, cone, decision, "
                       "computed_at) VALUES (?, 'v', 'ens', 0, 3.0, 'keep', ?)", (fid, now))
    preds = {1: ({"male": 0.95}, {"east_asian": 0.5, "southeast_asian": 0.4, "white": 0.1}, 50.0),
             2: ({"female": 0.95}, {"black": 0.9, "white": 0.1}, -40.0),
             4: ({"female": 0.9}, {"white": 0.9, "black": 0.1}, 30.0)}
    for fid, (g, e, ita) in preds.items():
        with db.transaction():
            mm.store_predictions(db, fid, "m", "v1", [
                Prediction.categorical("gender", g), Prediction.categorical("ethnicity", e),
                Prediction.numeric("skin_ita", ita, 0.6)], now)
            mm.recompute_ensemble(db, fid, EnsembleRules(), now)
    yield db
    db.close()


def test_report_counts_good_faces_and_manual_labels_win(adb):
    cfg = AnalysisConfig()
    doc = balance.report(adb, cfg)
    assert doc["total"] == 2 and "оценки моделей" in doc["note"]
    eth = {v["value"]: v["count"] for v in doc["dims"][2]["values"]}
    assert eth["asian"] == 1 and eth["black"] == 1
    allf = balance.report(adb, cfg, scope="all")
    assert allf["total"] == 3  # ложное лицо (low_confidence) не считается и во «всех»
    # ручная метка 7 классов переводится в крупную группу и главнее модели
    with adb.transaction():
        adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                    "VALUES (1, 'ethnicity', 'indian', 't', ?)", (time.time(),))
    rows = {r["face_id"]: r for r in balance.face_rows(adb, cfg)}
    assert rows[1]["ethnic_group"] == "indian" and rows[2]["skin_group"] in ("dark", "medium")
    text = b"".join(balance.table_csv(balance.report(adb, cfg))).decode("utf-8")
    assert text.startswith("﻿") and "Этническая группа" in text and "не хватает" in text
    json.dumps(doc)  # отчёт уходит в JSON без особых типов


def test_balance_api_routes(adb, tmp_path):
    from types import SimpleNamespace

    from parser.dashboard import balance_api

    ctx = SimpleNamespace(analysis_path=str(tmp_path / "analysis.sqlite"), db_path=str(tmp_path / "none.sqlite"))
    assert balance_api.handle_get("/api/other", {}, ctx) is None
    status, doc = balance_api.handle_get("/api/balance", {"unit": ["persons"], "exclude": ["age_group:0-12"]}, ctx)
    assert status == 200 and doc["unit"] == "persons" and doc["exclude"] == {"age_group": ["0-12"]}
    assert balance_api.handle_get("/api/balance", {"scope": ["bad"]}, ctx)[0] == 400
    assert b"".join(balance_api.csv_chunks({}, ctx)).startswith("﻿".encode())
    empty = SimpleNamespace(analysis_path=str(tmp_path / "nope.sqlite"), db_path="")
    assert balance_api.handle_get("/api/balance", {}, empty)[1]["empty"]


def test_http_static_files_and_balance_routes(dataset):
    import socket
    import urllib.error
    import urllib.request

    from parser.dashboard import start_dashboard, stop_dashboard

    initialize_analysis_database().close()
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
    except OSError:
        pytest.skip("нельзя открыть локальный порт (песочница)")
    port = sock.getsockname()[1]
    sock.close()
    handle = start_dashboard(port=port)
    try:
        deadline = time.time() + 3
        while True:
            try:
                urllib.request.urlopen(f"{handle.url}api/health", timeout=1).read()
                break
            except (urllib.error.URLError, OSError):
                if time.time() > deadline:
                    raise
                time.sleep(0.05)
        page = urllib.request.urlopen(f"{handle.url}review", timeout=2).read().decode("utf-8")
        assert 'data-tab="balance"' in page and "/static/balance.js" in page and 'id="balance"' in page
        with urllib.request.urlopen(f"{handle.url}static/balance.js", timeout=2) as resp:
            assert "javascript" in resp.headers["Content-Type"] and b"/api/balance" in resp.read()
        assert b"#balance" in urllib.request.urlopen(f"{handle.url}static/balance.css", timeout=2).read()
        for bad in ("static/..%2Freview.html", "static/review.html", "static/.hidden.js"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(f"{handle.url}{bad}", timeout=2)
        doc = json.loads(urllib.request.urlopen(f"{handle.url}api/balance?unit=persons", timeout=5).read())
        assert doc["total"] == 0 and [d["name"] for d in doc["dims"]] == list(balance.DIMS)
        with urllib.request.urlopen(f"{handle.url}api/balance.csv", timeout=5) as resp:
            assert "attachment" in resp.headers["Content-Disposition"]
            assert resp.read().decode("utf-8-sig").startswith("Баланс датасета")
    finally:
        stop_dashboard(handle)
