"""Дообучение на ручной разметке (analysis/probes.py): зонды поверх признаков лица.

Признаки — поддельные (без загрузки CLIP): тесты кладут векторы в кэш
face_clip_embeddings сами или считают их «экстрактором» по средней яркости кропа.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from parser.analysis import multimodel as mm
from parser.analysis import probe_features as pf
from parser.analysis import probes
from parser.analysis.taxonomy import EnsembleRules
from parser.analysis.zoo.base import Prediction
from parser.analysis_db import initialize_analysis_database

FAKE_VERSION = "fake-clip-v1"
DIM = 16


class FakeExtractor:
    """«CLIP»: вектор из средних цветов кропа; считает вызовы."""

    name = "clip_b16"
    version = FAKE_VERSION

    def __init__(self, fail_after: int | None = None):
        self.calls = 0
        self.encoded = 0
        self.fail_after = fail_after

    def encode(self, crops):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("обрыв")
        self.encoded += len(crops)
        out = []
        for c in crops:
            v = np.zeros(DIM, np.float32)
            v[:3] = c.reshape(-1, 3).mean(axis=0) / 255.0
            v[3] = 0.1
            out.append(v / np.linalg.norm(v))
        return np.asarray(out)


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    yield db
    db.close()


def _faces(db, n, *, sha="s", start=1):
    with db.transaction():
        db.execute("INSERT OR IGNORE INTO analysis_images (sha256, status, path) VALUES (?, 'done', ?)",
                   (sha, f"collector/{sha}.png"))
        for face_id in range(start, start + n):
            db.execute("INSERT INTO faces (face_id, sha256, x, y, w, h, created_at) VALUES (?, ?, 10, 10, 40, 40, 0)",
                       (face_id, sha))


def _weak_model(db, face_id, truth, *, right_every=2):
    """Модель ансамбля права через раз — ансамблю есть куда расти."""
    wrong = "closed" if truth == "open" else "open"
    value = truth if face_id % right_every == 0 else wrong
    other = "closed" if value == "open" else "open"
    mm.store_predictions(db, face_id, "weak", "v1", [Prediction.categorical("eyes", {value: .8, other: .2})], 0)
    mm.recompute_ensemble(db, face_id, EnsembleRules(), 0)


def _label(db, face_id, attribute, value):
    db.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) VALUES (?, ?, ?, 'me', 1)",
               (face_id, attribute, value))


def _feature(rng, cls_index, sep=3.0):
    v = rng.normal(0, 1, DIM)
    v[cls_index] += sep
    return v


def _seed_eyes(db, n=40, *, separable=True, extra=10, seed=0, version=FAKE_VERSION):
    """n размеченных лиц (eyes) + extra без меток; признаки в кэше."""
    rng = np.random.default_rng(seed)
    _faces(db, n + extra)
    with db.transaction():
        for face_id in range(1, n + extra + 1):
            truth = "open" if face_id % 2 else "closed"
            _weak_model(db, face_id, truth)
            if separable:
                vec = _feature(rng, 0 if truth == "open" else 1)
            else:
                vec = rng.normal(0, 1, DIM)
            pf.store(db, face_id, "clip_b16", version, vec, 0)
            if face_id <= n:
                label = truth if separable else rng.choice(["open", "closed"])
                _label(db, face_id, "eyes", label)


def _train(db, **kw):
    kw.setdefault("log", lambda _m: None)
    return probes.train(db, extractor=FakeExtractor(), **kw)


def test_separable_labels_deploy_probe_and_write_predictions(adb):
    _seed_eyes(adb, n=40, extra=10)
    report = _train(adb)
    (res,) = [r for r in report.results if r.attribute == "eyes"]
    assert res.status == "deployed", res.reason
    probe = res.metrics["probe"]
    base = res.metrics["baseline"]
    assert probe["balanced_accuracy"] >= 0.9 and base["balanced_accuracy"] < 0.7
    assert probe["validation"] == "stratified-person-5-fold"  # по людям (каждое лицо — свой человек)
    row = adb.query_one("SELECT * FROM probe_models WHERE attribute = 'eyes'")
    assert row["deployed"] == 1 and row["model_name"] == probes.PROBE_MODEL and row["label_watermark"] == 40
    # ответы на всех годных лицах, в т.ч. без меток
    preds = adb.query_all("SELECT face_id, value, raw_scores_json FROM face_attribute_predictions "
                          "WHERE model_name = ? AND attribute = 'eyes'", (probes.PROBE_MODEL,))
    assert len(preds) == 50
    # на обучающих лицах — ответ кросс-проверки, а не «выученный»
    oof = json.loads(row["metrics_json"])["oof"]
    scores = json.loads(next(p for p in preds if p["face_id"] == 3)["raw_scores_json"])
    assert scores["open"] == pytest.approx(oof["3"]["open"], abs=1e-4)
    # ансамбль пересчитан: зонд среди моделей и перевешивает слабую модель
    ens = adb.query_one("SELECT value, contributing_models_json FROM face_attribute_ensemble "
                        "WHERE face_id = 45 AND attribute = 'eyes'")
    assert probes.PROBE_MODEL in ens["contributing_models_json"]
    run = adb.query_one("SELECT * FROM probe_runs")
    assert run["status"] == "done" and run["label_watermark"] == 40
    # повтор без новых меток — та же версия, без переобучения
    again = _train(adb)
    assert [r.status for r in again.results if r.attribute == "eyes"] == ["unchanged"]
    assert adb.query_one("SELECT COUNT(*) AS n FROM probe_models")["n"] == 1


def test_random_labels_are_not_deployed(adb):
    _seed_eyes(adb, n=60, separable=False)
    report = _train(adb)
    (res,) = [r for r in report.results if r.attribute == "eyes"]
    assert res.status == "trained"
    assert "точность" in res.reason or "ансамбл" in res.reason
    row = adb.query_one("SELECT deployed, metrics_json FROM probe_models WHERE attribute = 'eyes'")
    assert row["deployed"] == 0 and json.loads(row["metrics_json"])["probe"]["n"] == 60
    assert adb.query_one("SELECT COUNT(*) AS n FROM face_attribute_predictions WHERE model_name = ?",
                         (probes.PROBE_MODEL,))["n"] == 0


def test_failed_retraining_withdraws_previous_probe(adb):
    _seed_eyes(adb, n=40, extra=0)
    assert _train(adb).results[0].status == "deployed"
    assert adb.query_one("SELECT COUNT(*) AS n FROM face_attribute_predictions WHERE model_name = ?",
                         (probes.PROBE_MODEL,))["n"] == 40
    # человек переразметил всё наугад: новая проверка не в пользу зонда — прежний снят
    rng = np.random.default_rng(5)
    from parser.analysis.history import append_current

    with adb.transaction():
        for face_id in range(1, 41):
            # прежняя метка закрывается до вставки новой: текущая на ключ одна (D-067)
            append_current(adb, "manual_labels", {"face_id": face_id, "attribute": "eyes"},
                           {"value": str(rng.choice(["open", "closed"])), "reviewer": "me", "created_at": 1})
    report = _train(adb)
    assert report.results[0].status == "trained"
    assert adb.query_one("SELECT COUNT(*) AS n FROM probe_models WHERE deployed = 1")["n"] == 0
    assert adb.query_one("SELECT COUNT(*) AS n FROM probe_models")["n"] == 2  # старая версия хранится
    assert adb.query_one("SELECT COUNT(*) AS n FROM face_attribute_predictions WHERE model_name = ?",
                         (probes.PROBE_MODEL,))["n"] == 0
    ens = adb.query_one("SELECT contributing_models_json FROM face_attribute_ensemble WHERE face_id = 1 "
                        "AND attribute = 'eyes'")
    assert probes.PROBE_MODEL not in ens["contributing_models_json"]


def test_plan_rules_min_counts_rare_classes_removed_labels():
    labels = {i: "none" for i in range(30)} | {100 + i: "beard" for i in range(4)}
    plan = probes.plan_attribute("facial_hair", labels)
    assert not plan.eligible and "beard 4" in plan.reason
    # редкие виды головных уборов сливаются в «другое»
    labels = ({i: "none" for i in range(20)} | {100 + i: "hat" for i in range(5)}
              | {200 + i: "helmet" for i in range(4)})
    plan = probes.plan_attribute("headwear", labels)
    assert plan.eligible and plan.classes == ["none", "other"]
    assert plan.labels[100] == "other" and plan.raw_counts == {"hat": 5, "helmet": 4, "none": 20}
    assert probes.plan_attribute("no_such_attr", {1: "x"}).reason == "атрибута нет в таксономии"
    assert not probes.plan_attribute("age_estimate", {i: str(20 + i) for i in range(10)}).eligible


def test_current_labels_skip_removed_unable_and_rejected(adb):
    _faces(adb, 4)
    with adb.transaction():
        adb.execute("UPDATE faces SET reject_reason = 'too_small' WHERE face_id = 4")
        _label(adb, 1, "eyes", "open")
        _label(adb, 2, "eyes", None)  # снята
        _label(adb, 3, "eyes", "unable_to_identify")
        _label(adb, 4, "eyes", "closed")
    assert probes.current_labels(adb) == {"eyes": {1: "open"}}


def test_numeric_attribute_uses_ridge(adb):
    rng = np.random.default_rng(1)
    n = 40
    _faces(adb, n)
    with adb.transaction():
        for face_id in range(1, n + 1):
            age = float(rng.uniform(18, 70))
            mm.store_predictions(adb, face_id, "noisy", "v1",
                                 [Prediction.numeric("age_estimate", age + rng.normal(0, 15), 0.7)], 0)
            # возраст — угол на окружности: вектор и после L2-нормировки кэша несёт возраст
            vec = rng.normal(0, 0.01, DIM)
            theta = age / 110.0 * np.pi / 2
            vec[0], vec[1] = np.cos(theta), np.sin(theta)
            pf.store(adb, face_id, "clip_b16", FAKE_VERSION, vec, 0)
            _label(adb, face_id, "age_estimate", str(round(age)))
    report = _train(adb)
    (res,) = report.results
    assert res.status == "deployed", res.reason
    assert res.metrics["probe"]["mae"] < res.metrics["baseline"]["mae"]
    row = adb.query_one("SELECT value_num, confidence FROM face_attribute_predictions WHERE model_name = ? "
                        "AND face_id = 1", (probes.PROBE_MODEL,))
    assert 0 <= row["value_num"] <= 110 and 0 < row["confidence"] <= 1


def test_auto_trigger_threshold_and_interval(adb, tmp_path, monkeypatch):
    clock = [1_000_000.0]
    settings = probes._settings(SimpleNamespace(probe_auto_min_new_labels=30,
                                                probe_auto_min_interval_minutes=60.0))
    _seed_eyes(adb, n=20, extra=0)
    due, why = probes.auto_due(adb, settings, clock[0])
    assert not due and "20 < 30" in why
    _faces(adb, 20, sha="t", start=21)
    with adb.transaction():
        rng = np.random.default_rng(2)
        for face_id in range(21, 41):
            truth = "open" if face_id % 2 else "closed"
            _weak_model(adb, face_id, truth)
            pf.store(adb, face_id, "clip_b16", FAKE_VERSION, _feature(rng, 0 if truth == "open" else 1), 0)
            _label(adb, face_id, "eyes", truth)
    assert probes.auto_due(adb, settings, clock[0])[0]
    report = probes.auto_train_if_due(adb, SimpleNamespace(probe_auto_min_new_labels=30), extractor=FakeExtractor(),
                                      analysis_path=str(tmp_path / "a.sqlite"), now=lambda: clock[0],
                                      log=lambda _m: None)
    assert report is not None and report.status == "done"
    assert adb.query_one("SELECT source FROM probe_runs")["source"] == "auto"
    # водораздел сдвинулся: новых меток нет
    assert probes.new_labels_since(adb, probes.last_done_watermark(adb)) == 0
    # 30 новых меток, но прошло 10 минут из 60 — ждём
    _faces(adb, 30, sha="u", start=41)
    with adb.transaction():
        for face_id in range(41, 71):
            _label(adb, face_id, "eyes", "open")
    clock[0] += 600
    due, why = probes.auto_due(adb, settings, clock[0])
    assert not due and "недавно" in why
    clock[0] += 3600
    assert probes.auto_due(adb, settings, clock[0])[0]
    # настройка в analysis_settings.json без поля в конфиге (другой разработчик его добавит)
    path = tmp_path / "analysis_settings.json"
    path.write_text(json.dumps({"probe_auto_min_new_labels": 100, "probe_auto": True}), encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(path))
    assert probes._settings(SimpleNamespace())["probe_auto_min_new_labels"] == 100
    assert not probes.auto_due(adb, probes._settings(), clock[0])[0]
    path.write_text(json.dumps({"probe_auto": False}), encoding="utf-8")
    assert "выключено" in probes.auto_due(adb, probes._settings(), clock[0])[1]


def test_auto_trigger_skips_when_another_training_runs(adb, tmp_path):
    _seed_eyes(adb, n=40)
    lock = probes.acquire_lock(str(tmp_path / "a.sqlite"))
    try:
        assert probes.auto_train_if_due(adb, extractor=FakeExtractor(), analysis_path=str(tmp_path / "a.sqlite"),
                                        log=lambda _m: None) is None
    finally:
        lock.release()
    assert adb.query_one("SELECT COUNT(*) AS n FROM probe_runs")["n"] == 0


def _write_images(root, shas):
    os.makedirs(os.path.join(root, "collector"), exist_ok=True)
    for k, sha in enumerate(shas):
        Image.new("RGB", (64, 64), (20 * k % 255, 100, 200)).save(os.path.join(root, "collector", f"{sha}.png"))


def test_feature_cache_is_resumable(adb, tmp_path):
    root = str(tmp_path / "data")
    shas = [f"img{k}" for k in range(6)]
    _write_images(root, shas)
    face_id = 1
    for sha in shas:
        _faces(adb, 2, sha=sha, start=face_id)
        face_id += 2
    with adb.transaction():
        adb.execute("UPDATE faces SET w = 4, h = 4 WHERE face_id = 12")  # слишком мелкое — без признаков
    ids = list(range(1, 13))
    broken = FakeExtractor(fail_after=2)
    with pytest.raises(RuntimeError):
        pf.ensure(adb, ids, extractor=broken, data_dir=root, batch=2, log=lambda _m: None)
    stored = adb.query_one("SELECT COUNT(*) AS n FROM face_clip_embeddings")["n"]
    assert stored == 4  # две порции записаны до обрыва
    fresh = FakeExtractor()
    feats, complete = pf.ensure(adb, ids, extractor=fresh, data_dir=root, batch=2, log=lambda _m: None)
    assert complete and fresh.encoded == 7  # 12 − 4 из кэша − 1 мелкое
    assert feats[12] is None and all(feats[i] is not None for i in range(1, 12))
    again = FakeExtractor()
    pf.ensure(adb, ids, extractor=lambda: again, data_dir=root, version=FAKE_VERSION, log=lambda _m: None)
    assert again.calls == 0  # всё из кэша, модель даже не создавалась бы
    # float16 в базе, L2-норма сохраняется
    vec = pf.cached(adb, [1], FAKE_VERSION)[1]
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-2
    # срок вышел — посчитано не всё, но и не ошибка
    with adb.transaction():
        adb.execute("DELETE FROM face_clip_embeddings")
    _, complete = pf.ensure(adb, ids, extractor=FakeExtractor(), data_dir=root, batch=2,
                            deadline=time.monotonic() - 1, log=lambda _m: None)
    assert not complete


def test_predict_for_faces_writes_and_recomputes(adb, monkeypatch):
    _seed_eyes(adb, n=40, extra=0)
    assert _train(adb).results[0].status == "deployed"
    # новое лицо пришло из этапа атрибутов: кадр уже декодирован
    _faces(adb, 1, sha="new", start=100)
    with adb.transaction():
        _weak_model(adb, 100, "open")
    bgr = np.zeros((80, 80, 3), np.uint8)
    bgr[..., 2] = 255
    asked = []
    real = probes.recompute
    monkeypatch.setattr(probes, "recompute", lambda db, ids, now=None: asked.append(sorted(ids)) or real(db, ids, now))
    n = probes.predict_for_faces(adb, [100], extractor=FakeExtractor(), images={"new": bgr}, log=lambda _m: None)
    assert n == 1 and asked == [[100]]
    row = adb.query_one("SELECT model_version FROM face_attribute_predictions WHERE face_id = 100 AND model_name = ?",
                        (probes.PROBE_MODEL,))
    assert row["model_version"] == adb.query_one("SELECT version FROM probe_models WHERE deployed = 1")["version"]
    ens = adb.query_one("SELECT contributing_models_json FROM face_attribute_ensemble WHERE face_id = 100")
    assert probes.PROBE_MODEL in ens["contributing_models_json"]
    # без внедрённых зондов — ничего (и модель признаков не нужна)
    with adb.transaction():
        adb.execute("UPDATE probe_models SET deployed = 0")
    assert probes.predict_for_faces(adb, [100], extractor=None, log=lambda _m: None) == 0


def test_train_cli_table_and_dry_run(tmp_path, monkeypatch, capsys):
    from parser.analysis import cli

    path = str(tmp_path / "database" / "analysis.sqlite")
    os.makedirs(os.path.dirname(path))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_DB", path)
    db = initialize_analysis_database(path)
    # без явного экстрактора train ждёт признаки настоящей версии CLIP — их и кладём
    _seed_eyes(db, n=40, version=pf.feature_version())
    with db.transaction():
        for face_id in range(1, 6):
            _label(db, face_id, "glasses", "none")
    db.close()
    fake = FakeExtractor()
    fake.version = pf.feature_version()
    monkeypatch.setattr(pf, "default_extractor", lambda log=print: fake)
    lines: list[str] = []
    args = argparse.Namespace(attribute=None, force=False, dry_run=True, min_new=0, db=None)
    assert cli.cmd_train(args, out=lines.append) == 0
    text = "\n".join(lines)
    assert "атрибут" in text and "будет обучен" in text and "--dry-run" in text
    assert "glasses" in text and "классов с ≥ 8 метками: 0" in text
    db = initialize_analysis_database(path)
    assert db.query_one("SELECT COUNT(*) AS n FROM probe_runs")["n"] == 0
    db.close()
    lines.clear()
    args.dry_run = False
    assert cli.cmd_train(args, out=lines.append) == 0
    text = "\n".join(lines)
    assert "лучше ансамбля" in text and "внедрено 1" in text
    lines.clear()
    args.min_new = 10
    assert cli.cmd_train(args, out=lines.append) == 0
    assert "новых меток 0 < 10" in "\n".join(lines)
    # подкоманда зарегистрирована и в общем CLI
    parser = cli.build_parser()
    ns = parser.parse_args(["train", "--attribute", "eyes", "--attribute", "gender", "--dry-run", "--min-new", "5"])
    assert ns.attribute == ["eyes", "gender"] and ns.dry_run and ns.min_new == 5 and ns.func is cli.cmd_train


def test_follow_loop_trains_when_idle(tmp_path, monkeypatch):
    from parser.analysis import cli

    calls = []
    monkeypatch.setattr(probes, "auto_train_if_due", lambda db, cfg, **kw: calls.append(kw["analysis_path"]))
    path = str(tmp_path / "a.sqlite")
    cli._probes_when_idle({"stages": {"detect": {"done": 3}}}, path, lambda _m: None)
    assert calls == []  # анализ ещё работает — не мешаем
    cli._probes_when_idle({"stages": {"detect": {"done": 0}}}, path, lambda _m: None)
    assert calls == [path]


SNAPSHOT = ("/private/tmp/claude-501/-Users-maksim-Code-photo-parser--claude-worktrees-scraper-hardening-"
            "face-analysis-611625/9eb0981d-5018-480e-ad0e-2399d36cf027/scratchpad/audit_db/analysis.sqlite")


@pytest.mark.skipif(not os.path.isfile(SNAPSHOT), reason="нет копии живой базы")
def test_migration_012_on_snapshot_copy(tmp_path):
    copy = str(tmp_path / "analysis.sqlite")
    shutil.copyfile(SNAPSHOT, copy)
    db = initialize_analysis_database(copy)
    try:
        versions = [r["version"] for r in db.query_all("SELECT version FROM schema_migrations ORDER BY version")]
        assert versions[-1] == 12
        tables = {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"face_clip_embeddings", "probe_models", "probe_runs"} <= tables
        assert db.query_one("SELECT COUNT(*) AS n FROM manual_labels")["n"] == 68
        report = probes.train(db, dry_run=True)
        assert report.status == "dry-run" and all(r.status == "skipped" for r in report.results)
    finally:
        db.close()


def _clip_cached() -> bool:
    root = os.environ.get("PHOTO_PARSER_CACHE_DIR") or ""
    return os.path.isdir(os.path.join(root, "huggingface", "hub", "models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K"))


@pytest.mark.skipif(not _clip_cached(), reason="веса CLIP-B16 не скачаны")
def test_real_clip_features_slow():
    pytest.importorskip("open_clip")
    extractor = pf.ClipFaceFeatures()
    crop = np.full((96, 96, 3), 128, np.uint8)
    out = extractor.encode([crop, crop[::-1]])
    assert out.shape == (2, 512) and np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-3)
    assert extractor.version.startswith("ViT-B-16/laion2b_s34b_b88k/")
