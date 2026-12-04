"""Проверка полноты расчёта (D-069): после полного прохода — 0 по всем пунктам; правка модели,
настройки или кода — ненулевой нужный пункт; регламент запускает досчёт и не зацикливается."""

from __future__ import annotations

import dataclasses
import json
import os
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

import pose_fakes  # noqa: E402
from analysis_fakes import (  # noqa: E402
    FakeClock,
    FakeDetector,
    FakeEmbedder,
    FakeFace,
    FakeWorld,
    photo_like,
    png_bytes,
    store_image,
)
from parser import config as base_config  # noqa: E402
from parser.analysis import completeness as cm  # noqa: E402
from parser.analysis import completeness_schedule as sched  # noqa: E402
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis.config import AnalysisConfig, photos_dir  # noqa: E402
from parser.analysis.jobs import JobQueue  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.pose import backends  # noqa: E402
from parser.analysis.pose.cone import ConeRules  # noqa: E402
from parser.analysis.pose.runtime import PoseFilter  # noqa: E402
from parser.analysis.zoo import registry as zoo  # noqa: E402
from parser.analysis.zoo.base import Prediction  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import ImageRepository, initialize_database  # noqa: E402

BOX = (0.35, 0.25, 0.30, 0.40)
LEFT, RIGHT = (0.05, 0.25, 0.25, 0.40), (0.62, 0.25, 0.25, 0.40)


class FakeAttr:
    name = "fake_attr"
    attributes = ("gender",)

    def __init__(self, version: str = "1"):
        self.version = version

    def predict(self, ctx):
        return [Prediction.categorical("gender", {"male": 0.8, "female": 0.2})]


class SecondEmbedder(FakeEmbedder):
    name = "fake-emb2"


def _filter(cone: float = 15.0) -> PoseFilter:
    return PoseFilter(choice_backend="fake_score", ensemble=None, rules=ConeRules(cone, 15, 2.0), conventions={},
                      fallback=[], use_fallback=False, uncertain="reject", log=lambda _m: None)


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    backends.register("fake_score", "pose_fakes", "FakeByScore", "heuristic")
    pose_fakes.BY_SCORE.clear()
    db = initialize_database()
    world = FakeWorld()
    models = {"detect": {"fake": FakeDetector(world)}, "embed": {"fake-emb": FakeEmbedder(world)},
              "attributes": {"fake_attr": FakeAttr()}}
    # зоопарк — поддельный: проход идёт как настоящий (папки фото, запись версий моделей)
    monkeypatch.setattr(zoo, "select", lambda profile, task=None, enable=(), disable=(): [
        n for t, ms in models.items() if task in (None, t) for n in ms])
    monkeypatch.setattr(zoo, "load", lambda names, **_kw: zoo.Loaded(
        {n: m for ms in models.values() for n, m in ms.items() if n in set(names)}, {}))
    repo = ImageRepository(db)
    # снимок с двумя людьми (соседи закрываются перед моделями: версия «+iso»), человек на двух снимках,
    # снимок без лица
    for i, (size, faces) in enumerate((((320, 240), [FakeFace(BOX, 0, score=0.95)]),
                                       ((330, 250), [FakeFace(BOX, 0, score=0.94)]),
                                       ((340, 260), [FakeFace(LEFT, 1, score=0.93), FakeFace(RIGHT, 2, score=0.92)]),
                                       ((350, 270), []))):
        world.add(size, faces)
        store_image(repo, f"p{i}", png_bytes(photo_like(size[0], size[1], i + 1)))
    pose_fakes.BY_SCORE.update({0.95: (2.0, 1.0, 0.0, 0.9), 0.94: (3.0, 0.0, 0.0, 0.9),
                                0.93: (1.0, 0.0, 0.0, 0.9), 0.92: (40.0, 0.0, 0.0, 0.9)})
    yield SimpleNamespace(db=db, world=world, models=models, clock=FakeClock(), flt=_filter())
    db.close()
    backends.BACKENDS.pop("fake_score", None)


def run(env, cfg=None, flt=None, **kw):
    return run_analysis(cfg or AnalysisConfig(), now=env.clock, log=lambda _m: None, pose_filter=flt or env.flt, **kw)


def check(env, cfg=None, flt=None) -> cm.Report:
    db = cm.open_readonly(base_config.analysis_db_path())
    try:
        return cm.audit(db, cfg or AnalysisConfig(), collector_path=base_config.db_path(), photos_dir=photos_dir(),
                        pose_filter=flt or env.flt, now=env.clock())
    finally:
        db.close()


def nonzero(report: cm.Report) -> dict[str, int]:
    return {i.key: i.count for i in report.items if i.count}


def query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(r) for r in adb.query_all(sql, params)]
    finally:
        adb.close()


def test_before_analysis_everything_is_missing_and_after_a_full_pass_nothing(env):
    before = check(env)
    assert nonzero(before) == {"sync": 4, "changed": 1}  # базы анализа ещё пусты: фото сбора не в анализе
    summary = run(env)
    report = check(env)
    assert report.complete, nonzero(report)
    keys = {i.key for i in report.items}
    # каждый пункт на месте (с нулём), в том числе по модели и папкам фото
    assert {"sync", "jobs:attributes", "pose", "attributes:fake_attr", "ensemble", "embed:fake-emb", "persons",
            "pairs", "best", "groups", "folders", "changed", "alpha"} <= keys
    assert summary["folders"]["faces"] == 4
    # повторный проход ничего не делает, проверка — по-прежнему ноль
    again = run(env)
    assert all(st["claimed"] == 0 for st in again["stages"].values())
    assert check(env).complete


def test_new_model_version_is_seen_and_recomputed(env, monkeypatch):
    run(env)
    env.models["attributes"]["fake_attr"].version = "2"  # правка модели в коде: версия ответа сменилась
    monkeypatch.setattr(cm, "code_digest", lambda: "edited")
    report = check(env)
    changed = report.get("changed")
    assert changed.count == 1 and "код анализа" in changed.detail and changed.stage == cm.ALL
    run(env)  # полный проход загрузил модели новой версии и сам нашёл, что пересчитать
    assert check(env).complete
    fresh = {r["face_id"]: r["model_version"] for r in query(
        "SELECT face_id, model_version FROM face_attribute_predictions WHERE model_name = 'fake_attr' "
        "AND model_version LIKE '2%'")}
    # у каждого годного лица — ответ второй версии; у лиц с соседом — «+iso»
    good = {r["face_id"] for r in query("SELECT face_id FROM faces WHERE reject_reason IS NULL")}
    assert good and good <= set(fresh) and "2+iso1" in fresh.values() and "2" in fresh.values()
    # версия, записанная проходом, сверяется по каждому лицу: ответов «3» нет ни у одного
    adb = initialize_analysis_database()
    with adb.transaction():
        cm.write_manifest(adb, {"attributes": {"fake_attr": "3"}}, env.clock())
    adb.close()
    item = check(env).get("attributes:fake_attr")
    assert item.count == 3 and item.stage == "attributes" and "лиц 3" in item.detail  # годные лица


def test_settings_change_marks_pose_crops_and_changed(env):
    run(env)
    cfg = dataclasses.replace(AnalysisConfig(), pose_max_cone=10.0, face_crop_expand=0.2)
    flt = _filter(cone=10.0)
    report = check(env, cfg, flt)
    got = nonzero(report)
    # порог позы: модели не перезапускаются (F13), решения — по сохранённым ответам
    assert "pose" not in got and got["pose_rules"] >= 3
    assert got["folders"] == 4 and got["changed"] == 1  # 4 кропа прежних параметров
    assert "pose_max_cone" in report.get("changed").detail and "face_crop_expand" in report.get("changed").detail
    assert cm.earliest_stage(report.todo) == cm.ALL
    run(env, cfg, flt)
    assert check(env, cfg, flt).complete


def test_new_embedder_and_identity_model_switch(env):
    run(env)
    env.models["embed"]["fake-emb2"] = SecondEmbedder(env.world)
    cfg = dataclasses.replace(AnalysisConfig(), enable_models=["fake-emb2"])  # модель добавили в профиль
    assert nonzero(check(env, cfg)) == {"changed": 1}
    run(env, cfg)
    report = check(env, cfg)
    assert report.complete, nonzero(report)
    counts = {r["model_name"]: r["n"] for r in query(
        "SELECT model_name, COUNT(*) AS n FROM face_embeddings GROUP BY 1")}
    assert counts["fake-emb2"] == counts["fake-emb"] == 4  # векторы новой модели досчитаны на старых лицах
    # личность — другой моделью (D-064): персоны пересобираются
    cfg2 = dataclasses.replace(cfg, cluster_embedder="fake-emb2")
    report = check(env, cfg2)
    assert report.get("persons").count >= 1 and report.get("persons").stage == "cluster"
    run(env, cfg2)
    assert check(env, cfg2).complete


def test_selectors_match_the_pipeline(env):
    """Стёртые результаты видны проверкой и досчитываются проходом с нужного этапа."""
    run(env)
    adb = initialize_analysis_database()
    with adb.transaction():
        adb.execute("DELETE FROM face_pose_decision WHERE face_id = (SELECT MIN(face_id) FROM faces)")
        adb.execute("DELETE FROM face_embeddings WHERE face_id = (SELECT MAX(face_id) FROM faces)")
        adb.execute("UPDATE face_attribute_ensemble SET rule_version = 'old'")
        adb.execute("DELETE FROM face_pair_progress")
        adb.execute("UPDATE persons SET best_face_id = NULL")
        adb.execute("DELETE FROM face_dup_groups")
    adb.close()
    got = nonzero(check(env))
    assert got["pose"] == 1 and got["embed:fake-emb"] == 1 and got["ensemble"] == 4
    assert got["pairs"] == 3 and got["best"] >= 1 and got["groups"] >= 1
    report = check(env)
    assert cm.earliest_stage(report.todo) == "pose"
    assert cm.stages_from("pose") == ["pose", "attributes", "quality", "embed", "cluster", "best"]
    run(env, stages=cm.stages_from("pose"))
    assert check(env).complete


def test_exhausted_jobs_are_unable_and_retried_once_after_hours(env):
    run(env)
    adb = initialize_analysis_database()
    with adb.transaction():
        adb.execute("UPDATE analysis_jobs SET status = 'failed', next_retry_at = NULL, attempts = 5, "
                    "last_error = 'DecodeError: битый файл', updated_at = ? WHERE stage = 'quality' "
                    "AND sha256 = (SELECT MIN(sha256) FROM analysis_jobs WHERE stage = 'quality')",
                    (env.clock() - 7 * 3600,))
    adb.close()
    report = check(env)
    item = report.get("failed:quality")
    assert item.kind == "unable" and item.count == 1 and item.retry_due == 1 and "битый файл" in item.detail
    assert not report.todo  # сам проход их не берёт — только повтор по сроку
    adb = initialize_analysis_database()
    queue = JobQueue(adb, now=env.clock, max_attempts=5)
    assert queue.retry_exhausted(env.clock() - 6 * 3600) == 1
    row = adb.query_one("SELECT status, attempts, next_retry_at FROM analysis_jobs WHERE stage = 'quality' "
                        "AND status = 'failed'")
    assert row["attempts"] == 4 and row["next_retry_at"] == env.clock()  # ровно одна попытка
    assert queue.retry_exhausted(env.clock() - 6 * 3600) == 0
    adb.close()
    run(env)
    assert check(env).complete


# --- регламент ------------------------------------------------------------------------------------


@pytest.fixture
def scheduled(env, monkeypatch):
    calls = []

    def starter(*, mode, log, extra_args):
        calls.append(list(extra_args))
        return 999_999  # такого процесса нет: проход «уже кончился»

    monkeypatch.setattr(sched, "busy", lambda: None)
    monkeypatch.setattr("parser.analysis_background.configured_mode", lambda: "background")
    kw = dict(starter=starter, cfg=AnalysisConfig(), audit_kwargs={"pose_filter": env.flt})
    return SimpleNamespace(calls=calls, kw=kw)


def test_schedule_launches_only_what_is_missing_and_stops_on_stuck_items(env, scheduled, monkeypatch):
    run(env)
    t = env.clock() + 100  # после записанного прохода
    # всё посчитано — ничего не запускается
    state = sched.check(now=t, **scheduled.kw)
    assert state["report"]["complete"] and scheduled.calls == [] and state["action"] == "всё посчитано"
    adb = initialize_analysis_database()
    with adb.transaction():
        adb.execute("DELETE FROM face_pair_progress")
    adb.close()
    state = sched.check(now=t + 1000, **scheduled.kw)
    assert scheduled.calls == [["--only", "cluster,best"]]  # только этапы, которые досчитают пункт
    assert state["launch"]["items"] == {"pairs": 4} and "запущен" in state["action"]
    log = open(os.path.join(base_config.database_dir(), "analysis.log"), encoding="utf-8").read()
    assert "[полнота]" in log and "запуск досчёта" in log and "pairs 4" in log
    # «проход» кончился, а пункт не ушёл в ноль — не удаётся: не перезапускать до срока
    state = sched.check(now=t + 2000, **scheduled.kw)
    assert set(state["stuck"]) == {"pairs"} and "проход анализа не завершился" in state["stuck"]["pairs"]["reason"]
    assert len(scheduled.calls) == 1
    state = sched.check(now=t + 3000, **scheduled.kw)
    assert len(scheduled.calls) == 1 and "отложено" in state["action"]
    # прошёл срок (completeness_retry_hours) — ещё одна попытка
    sched.check(now=t + 2000 + 6 * 3600 + 1, **scheduled.kw)
    assert len(scheduled.calls) == 2
    # кнопка «Досчитать сейчас» — сразу, даже по отложенному
    sched.check(now=t + 2000 + 6 * 3600 + 2, **scheduled.kw)  # подвести итог второго запуска
    assert len(scheduled.calls) == 2
    sched.check(now=t + 2000 + 6 * 3600 + 3, force=True, **scheduled.kw)
    assert len(scheduled.calls) == 3
    # проход досчитал — отложенное снимается
    run(env, stages=["cluster", "best"])
    state = sched.check(now=t + 2000 + 6 * 3600 + 4, **scheduled.kw)
    assert state["report"]["complete"] and not state["stuck"]


def test_schedule_waits_for_running_analysis_and_respects_manual_mode(env, scheduled, monkeypatch):
    run(env)
    monkeypatch.setattr(cm, "code_digest", lambda: "edited")
    monkeypatch.setattr(sched, "busy", lambda: "идёт сбор — он сам запускает анализ")
    state = sched.check(now=1000.0, **scheduled.kw)
    assert scheduled.calls == [] and "проверю в следующий раз" in state["action"]
    monkeypatch.setattr(sched, "busy", lambda: None)
    monkeypatch.setattr("parser.analysis_background.configured_mode", lambda: "manual")
    state = sched.check(now=1100.0, **scheduled.kw)
    assert scheduled.calls == [] and "manual" in state["action"]
    sched.check(now=1200.0, launch=False, **scheduled.kw)
    assert scheduled.calls == []
    state = sched.check(now=1300.0, force=True, **scheduled.kw)  # «Досчитать сейчас» — решение человека
    assert scheduled.calls == [[]]  # сверка — полный проход, без --only


def test_follow_runs_only_requested_stages_first(monkeypatch, dataset):
    from parser.analysis import cli

    seen = []

    def fake_run(**kw):
        seen.append((kw["stages"], kw.get("retry_failed_hours")))
        return {"persons": 0, "jobs": {}, "stages": {}}

    monkeypatch.setattr(cli, "_background_priority", lambda: None)
    monkeypatch.setattr(cli, "_probes_when_idle", lambda *a, **k: None)
    args = cli.build_parser().parse_args(["analyze", "--follow", "--only", "cluster,best",
                                          "--retry-failed-hours", "6"])
    assert cli._follow(args, fake_run, RuntimeError, None, None, lambda _m: None,
                       first=cli.analysis_stages(args)) == 0
    assert seen == [(("cluster", "best"), 6.0)]  # сбор не идёт — один проход и выход


def test_cli_check_exit_code_and_json(env, capsys, monkeypatch):
    from parser.analysis import cli

    monkeypatch.setattr(PoseFilter, "from_config", classmethod(lambda cls, cfg, **kw: env.flt))
    args = cli.build_parser().parse_args(["analysis", "check"])
    assert args.func(args) == 1  # анализа ещё не было
    run(env)
    capsys.readouterr()
    assert args.func(args) == 0
    assert "всё посчитано" in capsys.readouterr().out
    args = cli.build_parser().parse_args(["analysis", "check", "--json"])
    assert args.func(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["complete"] and any(i["key"] == "pairs" for i in data["items"])


def test_dashboard_api_shows_and_checks(env, monkeypatch):
    from parser.dashboard import control_api

    run(env)
    monkeypatch.setattr(sched, "busy", lambda: None)
    status, data = control_api.handle_get("/api/control/completeness", {}, None)
    assert status == 200 and data["minutes"] == 30 and data.get("report") is None
    monkeypatch.setattr(sched, "check", lambda **kw: {"called": kw})
    status, data = control_api.handle_post("/api/control/completeness/check", {"force": True},
                                           {"X-Photo-Parser": "1"}, None)
    assert status == 200 and "minutes" in data
    fields = {f["key"]: f for f in control_api.settings_view()["analysis"]["fields"]}
    assert fields["completeness_check_minutes"]["value"] == 30 and fields["completeness_check_minutes"]["min"] == 0


def test_audit_is_read_only(env):
    run(env)
    path = base_config.analysis_db_path()
    before = open(path, "rb").read()
    check(env)
    assert open(path, "rb").read() == before


def test_finished_child_is_not_taken_for_alive():
    """Досчёт — дочерний процесс дашборда: после выхода он зомби, kill(0) его видит — waitpid забирает."""
    import subprocess
    import sys
    import time

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    deadline = time.monotonic() + 20
    while sched._pid_alive(proc.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not sched._pid_alive(proc.pid)
