"""Конвейер анализа целиком на временном датасете с поддельными детектором/эмбеддером."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import time
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from PIL import Image, ImageFilter  # noqa: E402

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
from parser import config  # noqa: E402
from parser.analysis import detectors as detectors_module  # noqa: E402
from parser.analysis.config import AnalysisConfig, lock_path  # noqa: E402
from parser.analysis.export import export_best  # noqa: E402
from parser.analysis.lock import AnalysisLockedError, analysis_lock  # noqa: E402
from parser.analysis.pipeline import run_analysis  # noqa: E402
from parser.analysis.source import open_collector_readonly  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import Database, ImageRepository, apply_migrations, initialize_database  # noqa: E402

TABLES = (
    "analysis_images",
    "faces",
    "face_quality",
    "persons",
    "face_person",
    "analysis_jobs",
)

GOOD_BOX = (0.35, 0.25, 0.30, 0.40)


@pytest.fixture
def env(dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO_PARSER_MODELS_DIR", str(tmp_path / "no-models"))
    monkeypatch.setenv("PHOTO_PARSER_EXPORT_DIR", str(tmp_path / "export"))
    monkeypatch.setenv("PHOTO_PARSER_ANALYSIS_SETTINGS", str(tmp_path / "no-settings.json"))
    # каскады Хаара есть не во всех сборках OpenCV — тесты от них не зависят
    monkeypatch.setattr(detectors_module.HaarDetector, "available", classmethod(lambda cls: False))
    db = initialize_database()
    world = FakeWorld()
    yield SimpleNamespace(
        db=db,
        repo=ImageRepository(db),
        world=world,
        clock=FakeClock(),
        tmp=tmp_path,
        detector=FakeDetector(world),
        embedder=FakeEmbedder(world),
    )
    db.close()


def add_photo(env, name, size, seed, faces, *, blur=0.0):
    image = photo_like(size[0], size[1], seed)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    env.world.add(size, faces)
    return store_image(env.repo, name, png_bytes(image))


def run(env, cfg=None, **kwargs):
    params = dict(
        detector=env.detector,
        embedder=env.embedder,
        now=env.clock,
        log=lambda _msg: None,
    )
    params.update(kwargs)
    return run_analysis(cfg or AnalysisConfig(), **params)


def snapshot() -> dict[str, list[tuple]]:
    adb = initialize_analysis_database()
    try:
        return {
            table: [tuple(row) for row in adb.query_all(f"SELECT * FROM {table} ORDER BY 1")]
            for table in TABLES
        }
    finally:
        adb.close()


def query(sql, params=()):
    adb = initialize_analysis_database()
    try:
        return [dict(row) for row in adb.query_all(sql, params)]
    finally:
        adb.close()


def image_state(sha):
    [row] = query("SELECT * FROM analysis_images WHERE sha256 = ?", (sha,))
    return row


def faces_of(sha):
    return query(
        "SELECT f.*, fp.person_id, fp.is_best, fp.duplicate_of_person, q.total "
        "FROM faces f LEFT JOIN face_person fp USING (face_id) "
        "LEFT JOIN face_quality q USING (face_id) WHERE f.sha256 = ? ORDER BY f.x",
        (sha,),
    )


@pytest.fixture
def scene(env):
    """Набор картинок со всеми исходами: персоны, лучший кадр, причины отбраковки."""
    s = SimpleNamespace()
    s.a1 = add_photo(env, "a1", (320, 240), 1, [FakeFace(GOOD_BOX, 0)])
    s.a2 = add_photo(env, "a2", (400, 300), 2, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    s.a3 = add_photo(env, "a3", (360, 270), 3, [FakeFace(GOOD_BOX, 0)], blur=6)
    s.b1 = add_photo(
        env,
        "b1",
        (330, 250),
        4,
        [FakeFace((0.1, 0.3, 0.3, 0.4), 1), FakeFace((0.6, 0.3, 0.3, 0.4), 2)],
    )
    s.b2 = add_photo(env, "b2", (350, 260), 5, [FakeFace(GOOD_BOX, 1)])
    s.small = add_photo(env, "small", (340, 256), 6, [FakeFace((0.45, 0.45, 0.08, 0.1), 3)])
    s.unsure = add_photo(env, "unsure", (310, 230), 7, [FakeFace(GOOD_BOX, 4, score=0.5)])
    s.empty = add_photo(env, "empty", (300, 220), 8, [])
    s.tiny = store_image(env.repo, "tiny", png_bytes(photo_like(50, 40, 9)))
    s.missing = store_image(env.repo, "missing", b"gone", write_file=False)
    s.broken = store_image(env.repo, "broken", b"definitely not an image")
    # та же картинка a1, но меньше — почти-дубликат
    small_a1 = photo_like(320, 240, 1).resize((200, 150), Image.Resampling.LANCZOS)
    env.world.add((200, 150), [FakeFace(GOOD_BOX, 0)])
    s.dup = store_image(env.repo, "dup", png_bytes(small_a1))
    return s


def test_full_pipeline_outcomes(env, scene):
    summary = run(env)
    assert summary["sync"]["units"] == 12
    assert summary["detector"] == "fake" and summary["embedder"] == "fake-emb"

    # причины отбраковки картинок целиком
    assert image_state(scene.empty.sha256)["reject_reason"] == "no_face"
    assert image_state(scene.empty.sha256)["status"] == "rejected"
    assert image_state(scene.tiny.sha256)["reject_reason"] == "too_small"
    assert image_state(scene.missing.sha256)["reject_reason"] == "missing_file"
    assert image_state(scene.broken.sha256)["reject_reason"] == "decode_error"
    dup = image_state(scene.dup.sha256)
    # почти-дубль склеен с лучшей копией после прохода (D-076)
    assert dup["reject_reason"] == "merged" and dup["near_dup_of"] == scene.a1.sha256
    assert faces_of(scene.dup.sha256) == []  # дубликат лица не ищем
    for stored in (scene.a1, scene.a2, scene.b1, scene.small):
        state = image_state(stored.sha256)
        assert state["status"] == "done" and state["reject_reason"] is None
        assert state["detector"] == "fake" and state["decoded"] == 1
        assert state["phash"] and len(state["phash"]) == 16

    # причины отбраковки лиц
    [small_face] = faces_of(scene.small.sha256)
    assert small_face["reject_reason"] == "too_small" and small_face["person_id"] is None
    [unsure_face] = faces_of(scene.unsure.sha256)
    assert unsure_face["reject_reason"] == "low_confidence" and unsure_face["person_id"] is None
    [blurry_face] = faces_of(scene.a3.sha256)
    assert blurry_face["reject_reason"] == "blurry"

    # персоны: 0 — a1/a2/a3 (размытое лицо участвует), 1 — b1 слева + b2, 2 — b1 справа
    [a1], [a2] = faces_of(scene.a1.sha256), faces_of(scene.a2.sha256)
    left, right = faces_of(scene.b1.sha256)
    [b2] = faces_of(scene.b2.sha256)
    assert a1["person_id"] == a2["person_id"] == blurry_face["person_id"]
    assert left["person_id"] == b2["person_id"]
    assert right["person_id"] not in (left["person_id"], a1["person_id"])
    assert summary["persons"] == 3

    # лучший кадр: у личности 0 — крупное резкое лицо a2
    assert a2["is_best"] == 1 and a2["duplicate_of_person"] == 0
    assert a1["is_best"] == 0 and a1["duplicate_of_person"] == 1
    assert blurry_face["is_best"] == 0
    persons = {p["person_id"]: p for p in query("SELECT * FROM persons")}
    assert persons[a2["person_id"]]["best_face_id"] == a2["face_id"]
    assert persons[a2["person_id"]]["n_faces"] == 3
    assert all(p["best_fallback"] == 0 for p in persons.values())
    for person in persons.values():
        best = query(
            "SELECT COUNT(*) AS n FROM face_person WHERE person_id = ? AND is_best = 1",
            (person["person_id"],),
        )
        assert best[0]["n"] == 1

    # качество посчитано и веса сохранены
    quality = query("SELECT * FROM face_quality WHERE face_id = ?", (a2["face_id"],))[0]
    assert 0 < quality["total"] <= 1
    assert json.loads(quality["weights_json"])["pose"] == pytest.approx(0.25)

    # сводка по картинке для дашборда — представление (D-067)
    legacy = {r["image_id"]: r for r in query("SELECT * FROM v_image_summary")}
    assert legacy[scene.a1.image_id]["has_face"] == 1
    assert legacy[scene.a1.image_id]["face_count"] == 1
    assert legacy[scene.a1.image_id]["quality_score"] is not None
    assert legacy[scene.empty.image_id]["has_face"] == 0
    assert legacy[scene.unsure.image_id]["has_face"] == 0
    assert legacy[scene.unsure.image_id]["face_count"] == 1
    assert scene.missing.image_id not in legacy

    # задания: всё завершено, ничего не висит
    jobs = query("SELECT stage, status, COUNT(*) AS n FROM analysis_jobs GROUP BY 1, 2")
    assert {j["status"] for j in jobs} == {"done"}


def test_second_run_changes_nothing(env, scene):
    run(env)
    before = snapshot()
    env.clock.advance(3600)
    summary = run(env)
    assert all(stats["claimed"] == 0 for stats in summary["stages"].values())
    assert summary["best"]["changed"] == 0
    assert snapshot() == before


def test_export_writes_best_shots_and_manifest(env, scene):
    run(env)
    out = env.tmp / "export"
    stale = out / "best" / "999.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    result = export_best(out_dir=str(out), log=lambda _m: None)
    assert result["exported"] == 3 and result["skipped"] == []
    best_dir = out / "best"
    assert not stale.exists()  # каталог подменён целиком
    assert not [p for p in os.listdir(out) if p.startswith(".best")]
    with open(best_dir / "manifest.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    manifest = json.loads((best_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == len(manifest) == 3
    by_sha = {row["sha256"]: row for row in manifest}
    entry = by_sha[scene.a2.sha256]
    assert entry["image_id"] == scene.a2.image_id
    assert entry["source_url"] == "https://cdn.example.com/a2.png"
    assert entry["page_url"] == "https://example.com/gallery/a2"
    assert entry["source_path"] == scene.a2.path
    assert entry["n_faces"] == 3
    for key in ("pose_score", "sharpness", "resolution_score", "exposure_score", "total", "x", "w"):
        assert entry[key] is not None
    full = Image.open(best_dir / entry["file"])
    face = Image.open(best_dir / entry["face_file"])
    assert full.size == (400, 300) and full.format == "JPEG" and full.mode == "RGB"
    assert face.width < full.width and face.height <= full.height
    assert {f"{r['person_id']}.jpg" for r in rows} | {f"{r['person_id']}_face.jpg" for r in rows} | {
        "manifest.csv",
        "manifest.json",
    } == set(os.listdir(best_dir))


def test_limit_processes_only_n_jobs_per_stage(env, scene):
    summary = run(env, stages=("prefilter",), limit=2)
    assert summary["stages"]["prefilter"]["claimed"] == 2
    assert summary["sync"]["new_jobs"] == 12
    assert set(summary["stages"]) == {"prefilter"}
    pending = query("SELECT COUNT(*) AS n FROM analysis_jobs WHERE stage = 'prefilter' AND status = 'pending'")
    assert pending[0]["n"] == 10


def test_resume_after_crash_inside_detection(env):
    shas = [
        add_photo(env, f"p{i}", (300 + 10 * i, 240), 20 + i, [FakeFace(GOOD_BOX, i)]).sha256
        for i in range(3)
    ]

    def die_on_second(call: int) -> None:
        if call == 2:
            raise KeyboardInterrupt  # «kill» посреди этапа: исключение не перехватывается

    with pytest.raises(KeyboardInterrupt):
        run(env, detector=FakeDetector(env.world, hook=die_on_second))
    jobs = {
        r["sha256"]: r
        for r in query("SELECT * FROM analysis_jobs WHERE stage = 'detect'")
    }
    assert jobs[shas[0]]["status"] == "done"
    assert jobs[shas[1]]["status"] == "in_progress"  # взято в аренду и брошено
    assert len(faces_of(shas[0])) == 1
    assert faces_of(shas[1]) == []  # полузаписанных лиц нет

    # тот же запуск ещё раз: замок свободен, брошенные аренды подхвачены сразу
    summary = run(env)
    assert summary["stages"]["detect"]["done"] == 2
    for sha in shas:
        assert len(faces_of(sha)) == 1
    assert summary["persons"] == 3
    assert {r["status"] for r in query("SELECT status FROM analysis_jobs")} == {"done"}


WORKER = """
import sys, time
sys.path.insert(0, {collector!r})
sys.path.insert(0, {tests!r})
from analysis_fakes import FakeDetector, FakeEmbedder, FakeFace, FakeWorld
from parser.analysis.config import AnalysisConfig
from parser.analysis.pipeline import run_analysis

world = FakeWorld()
for size in {sizes!r}:
    world.add(tuple(size), [FakeFace({box!r}, 0)])
run_analysis(
    AnalysisConfig(batch_size=2),
    detector=FakeDetector(world, hook=lambda call: time.sleep(0.25)),
    embedder=FakeEmbedder(world),
)
"""


def test_sigkill_mid_run_then_same_command_finishes(env, tmp_path):
    import signal
    import subprocess
    import sys
    import time

    sizes = [(300 + 10 * i, 240) for i in range(6)]
    shas = [
        add_photo(env, f"k{i}", size, 80 + i, [FakeFace(GOOD_BOX, 0)]).sha256
        for i, size in enumerate(sizes)
    ]
    here = os.path.dirname(os.path.abspath(__file__))
    script = tmp_path / "worker.py"
    script.write_text(
        WORKER.format(
            collector=os.path.join(os.path.dirname(here), "code", "collector"),
            tests=here,
            sizes=sizes,
            box=GOOD_BOX,
        ),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    analysis_path = config.analysis_db_path()
    deadline = time.time() + 60
    done = 0
    try:
        while time.time() < deadline and proc.poll() is None:
            if os.path.exists(analysis_path):
                conn = sqlite3.connect(f"file:{analysis_path}?mode=ro", uri=True, timeout=5)
                try:
                    done = conn.execute(
                        "SELECT COUNT(*) FROM analysis_jobs WHERE stage = 'detect' AND status = 'done'"
                    ).fetchone()[0]
                except sqlite3.Error:
                    done = 0
                finally:
                    conn.close()
                if done >= 1:
                    break
            time.sleep(0.05)
    finally:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    assert 1 <= done < len(shas), "воркер не успел начать или уже всё сделал"

    # та же команда ещё раз (в этом процессе — с тем же «миром»)
    summary = run(env)
    for sha in shas:
        assert len(faces_of(sha)) == 1
    assert summary["persons"] == 1
    assert {r["status"] for r in query("SELECT status FROM analysis_jobs")} == {"done"}
    assert query("SELECT COUNT(*) AS n FROM face_person")[0]["n"] == len(shas)


def test_expired_lease_of_dead_process_is_reclaimed_without_lock(env):
    sha = add_photo(env, "lease", (320, 240), 30, [FakeFace(GOOD_BOX, 0)]).sha256
    run(env, stages=("prefilter",))
    adb = initialize_analysis_database()
    try:
        adb.execute(
            "UPDATE analysis_jobs SET status = 'in_progress', lease_owner = 'dead:1', "
            "lease_expires_at = ?, attempts = 1 WHERE sha256 = ? AND stage = 'detect'",
            (env.clock() + 100, sha),
        )
    finally:
        adb.close()
    # без замка (use_lock=False) осиротевшие аренды не сбрасываются: ждём истечения
    summary = run(env, stages=("detect",), use_lock=False)
    assert summary["stages"]["detect"]["claimed"] == 0
    env.clock.advance(101)
    summary = run(env, stages=("detect",), use_lock=False)
    assert summary["stages"]["detect"]["done"] == 1
    [job] = query("SELECT * FROM analysis_jobs WHERE sha256 = ? AND stage = 'detect'", (sha,))
    assert job["attempts"] == 2 and job["status"] == "done"


def test_failure_inside_transaction_rolls_back_and_retries(env, monkeypatch):
    from parser.analysis.jobs import JobQueue
    from parser.analysis.pipeline import STAGE_POSE

    sha = add_photo(env, "flaky", (320, 240), 31, [FakeFace(GOOD_BOX, 0)]).sha256
    original = JobQueue.enqueue
    calls = {"n": 0}

    def flaky(self, sha256, stage):
        # задание позы ставит этап detect — в той же транзакции, что и вставка лиц
        if stage == STAGE_POSE:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("диск отвалился")
        return original(self, sha256, stage)

    monkeypatch.setattr(JobQueue, "enqueue", flaky)
    summary = run(env)
    assert summary["stages"]["detect"]["failed"] == 1
    assert faces_of(sha) == []  # INSERT лиц откатился вместе с ошибкой
    [job] = query("SELECT * FROM analysis_jobs WHERE sha256 = ? AND stage = 'detect'", (sha,))
    assert job["status"] == "failed" and "диск отвалился" in job["last_error"]
    assert job["next_retry_at"] > env.clock()
    # до срока повтора задание не берётся
    assert run(env)["stages"]["detect"]["claimed"] == 0
    env.clock.advance(job["next_retry_at"] - env.clock() + 1)
    summary = run(env)
    assert summary["stages"]["detect"]["done"] == 1
    assert len(faces_of(sha)) == 1
    assert summary["persons"] == 1


def test_bigger_near_duplicate_becomes_canonical(env):
    base = photo_like(400, 300, 40)
    small = base.resize((200, 150), Image.Resampling.LANCZOS)
    env.world.add((200, 150), [FakeFace(GOOD_BOX, 0)])
    env.world.add((400, 300), [FakeFace(GOOD_BOX, 0)])
    first = store_image(env.repo, "small-first", png_bytes(small))
    run(env)
    [small_face] = faces_of(first.sha256)
    assert small_face["person_id"] is not None

    second = store_image(env.repo, "big-later", png_bytes(base))
    summary = run(env)
    assert summary["stages"]["prefilter"]["rejected"] == {"duplicate": 1}
    old = image_state(first.sha256)
    # меньшая копия — почти-дубль, а после прохода склеена с крупной (D-076)
    assert old["status"] == "rejected" and old["reject_reason"] == "merged"
    assert old["near_dup_of"] == second.sha256
    assert image_state(second.sha256)["status"] == "done"
    [small_face] = faces_of(first.sha256)
    assert small_face["reject_reason"] == "duplicate" and small_face["person_id"] is None
    [big_face] = faces_of(second.sha256)
    assert big_face["person_id"] is not None and big_face["is_best"] == 1
    live = query("SELECT * FROM persons WHERE n_faces > 0")
    assert len(live) == 1 and live[0]["best_face_id"] == big_face["face_id"]
    # ничего не удалено: строки лица дубликата и его качество на месте
    assert query("SELECT COUNT(*) AS n FROM face_quality WHERE face_id = ?", (small_face["face_id"],))[0]["n"] == 1


def test_without_embedder_jobs_are_skipped_then_resumed(env):
    for i in range(2):
        add_photo(env, f"e{i}", (320 + 10 * i, 240), 50 + i, [FakeFace(GOOD_BOX, 0)])
    summary = run(env, embedder=None)
    assert summary["embedder"] is None
    assert summary["stages"]["embed"]["skipped"] == 2
    assert "sface" in summary["stages"]["embed"]["note"]
    assert summary["persons"] == 0
    skipped = query("SELECT last_error FROM analysis_jobs WHERE stage = 'embed'")
    assert all(r["last_error"].startswith("no_model:") for r in skipped)

    summary = run(env)  # эмбеддер появился
    assert summary["stages"]["embed"]["done"] == 2
    assert summary["persons"] == 1


def test_without_detector_jobs_wait(env):
    add_photo(env, "w", (320, 240), 60, [FakeFace(GOOD_BOX, 0)])
    summary = run(env, detector=None)
    assert summary["detector"] is None
    assert "models download yunet" in summary["stages"]["detect"]["note"]
    [job] = query("SELECT * FROM analysis_jobs WHERE stage = 'detect'")
    assert job["status"] == "pending" and job["attempts"] == 0
    summary = run(env)
    assert summary["stages"]["detect"]["done"] == 1


def test_recluster_keeps_result(env, scene):
    run(env)
    persons_before = sorted(
        (r["person_id"], r["best_face_id"]) for r in query("SELECT * FROM persons WHERE n_faces > 0")
    )
    summary = run(env, recluster=True)
    assert summary["recluster"]["persons"] == 3
    persons_after = sorted(
        (r["person_id"], r["best_face_id"]) for r in query("SELECT * FROM persons WHERE n_faces > 0")
    )
    assert persons_after == persons_before


def test_collector_is_read_only_and_never_migrated(env, tmp_path, future_schema):
    path = str(tmp_path / "old-collector.sqlite")
    old = Database(path)
    try:
        apply_migrations(old, upto=future_schema[0])  # код знает на одну больше
        image = photo_like(320, 240, 70)
        env.world.add((320, 240), [FakeFace(GOOD_BOX, 0)])
        stored = store_image(ImageRepository(old), "old", png_bytes(image))
    finally:
        old.close()
    summary = run(env, collector_db=path)
    assert summary["sync"]["units"] == 1
    assert faces_of(stored.sha256)
    check = sqlite3.connect(path)
    try:
        version = check.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
    finally:
        check.close()
    assert version == future_schema[0]
    conn = open_collector_readonly(path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM images")
    finally:
        conn.close()


def test_missing_collector_is_reported_not_fatal(env, tmp_path):
    summary = run(env, collector_db=str(tmp_path / "nope.sqlite"))
    assert "нет базы коллектора" in summary["sync"]["error"]
    assert not os.path.exists(tmp_path / "nope.sqlite")


def test_lock_prevents_second_instance(env):
    with analysis_lock(lock_path(config.analysis_db_path())):
        with pytest.raises(AnalysisLockedError):
            run(env)


# --- ревью: синхронизация с коллектором ------------------------------------------


def _move_file(env, stored, new_name):
    """Коллектор переложил те же байты по новому пути (раскладка по содержимому)."""
    old_abs = os.path.join(config.data_dir(), stored.path)
    new_abs = os.path.join(config.raw_all_dir(), "ab", "cd", new_name)
    os.makedirs(os.path.dirname(new_abs), exist_ok=True)
    os.replace(old_abs, new_abs)
    rel = config.relative_to_dataset(new_abs)
    env.db.execute("UPDATE images SET path = ? WHERE image_id = ?", (rel, stored.image_id))
    return rel


def test_moved_file_path_is_refreshed_after_prefilter(env):
    a = add_photo(env, "mv", (320, 240), 11, [FakeFace(GOOD_BOX, 0)])
    run(env, stages=("prefilter",))
    rel = _move_file(env, a, f"{a.sha256}.png")
    run(env)  # detect/quality/... читают уже новый путь
    state = image_state(a.sha256)
    assert state["path"] == rel and state["status"] != "rejected"
    assert faces_of(a.sha256)


def test_missing_file_revives_when_file_returns(env):
    body = png_bytes(photo_like(320, 240, 12))
    env.world.add((320, 240), [FakeFace(GOOD_BOX, 0)])
    lost = store_image(env.repo, "lost", body, write_file=False)
    run(env)
    assert image_state(lost.sha256)["reject_reason"] == "missing_file"
    with open(os.path.join(config.data_dir(), lost.path), "wb") as fh:
        fh.write(body)
    summary = run(env)
    assert summary["sync"]["revived"] == 1
    state = image_state(lost.sha256)
    assert state["reject_reason"] is None and faces_of(lost.sha256)


def test_deleted_source_leaves_persons(env):
    a = add_photo(env, "keep", (320, 240), 13, [FakeFace(GOOD_BOX, 0)])
    b = add_photo(env, "drop", (400, 300), 14, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    run(env)
    person = faces_of(b.sha256)[0]["person_id"]
    assert person is not None
    env.db.execute("UPDATE images SET download_status = 'deleted' WHERE image_id = ?", (b.image_id,))
    summary = run(env)
    assert summary["sync"]["source_deleted"] == 1
    [face] = faces_of(b.sha256)
    assert face["reject_reason"] == "source_deleted" and face["person_id"] is None
    [row] = query("SELECT best_face_id FROM persons WHERE n_faces > 0")
    assert row["best_face_id"] == faces_of(a.sha256)[0]["face_id"]


def test_missing_data_dir_fails_fast(env, tmp_path):
    from parser.analysis.pipeline import DataDirMissing

    add_photo(env, "x", (320, 240), 15, [FakeFace(GOOD_BOX, 0)])
    with pytest.raises(DataDirMissing):
        run(env, data_dir=str(tmp_path / "nowhere"))
    assert not query("SELECT * FROM analysis_images WHERE reject_reason = 'missing_file'")


def test_canonical_lost_promotes_its_near_duplicate(env):
    big = photo_like(400, 300, 16)
    env.world.add((400, 300), [FakeFace(GOOD_BOX, 0)])
    env.world.add((200, 150), [FakeFace(GOOD_BOX, 0)])
    canon = store_image(env.repo, "canon", png_bytes(big))
    copy = store_image(env.repo, "copy", png_bytes(big.resize((200, 150), Image.Resampling.LANCZOS)))
    run(env, stages=("prefilter",))
    assert image_state(copy.sha256)["near_dup_of"] == canon.sha256
    os.remove(os.path.join(config.data_dir(), canon.path))
    env.db.execute("UPDATE images SET download_status = 'deleted' WHERE image_id = ?", (canon.image_id,))
    run(env)
    state = image_state(copy.sha256)
    assert state["near_dup_of"] is None and state["reject_reason"] is None
    assert faces_of(copy.sha256)


def test_phash_linked_copy_with_own_file_is_a_work_unit(env):
    a = add_photo(env, "own", (320, 240), 17, [FakeFace(GOOD_BOX, 0)])
    env.db.execute("UPDATE images SET download_status = 'duplicate' WHERE image_id = ?", (a.image_id,))
    run(env)
    assert faces_of(a.sha256)


# --- ревью: выгрузка ---------------------------------------------------------------


def _two_shots_one_person(env):
    a = add_photo(env, "best", (400, 300), 21, [FakeFace((0.3, 0.2, 0.4, 0.55), 0)])
    b = add_photo(env, "second", (320, 240), 22, [FakeFace(GOOD_BOX, 0)], blur=4)
    run(env)
    return a, b


def test_export_falls_back_when_best_source_missing(env):
    a, b = _two_shots_one_person(env)
    out = env.tmp / "exp"
    first = export_best(out_dir=str(out), log=lambda m: None)
    assert first["exported"] == 1
    os.remove(os.path.join(config.data_dir(), a.path))
    second = export_best(out_dir=str(out), log=lambda m: None)
    assert second["exported"] == 1 and not second["skipped"]
    [row] = json.loads((out / "best" / "manifest.json").read_text(encoding="utf-8"))
    assert row["sha256"] == b.sha256 and row["export_fallback"] == 1


def test_export_keeps_previous_files_when_no_source_loads(env):
    a, b = _two_shots_one_person(env)
    out = env.tmp / "exp2"
    export_best(out_dir=str(out), log=lambda m: None)
    [person_file] = [p for p in os.listdir(out / "best") if p.endswith(".jpg") and "_face" not in p]
    for s in (a, b):
        os.remove(os.path.join(config.data_dir(), s.path))
    result = export_best(out_dir=str(out), log=lambda m: None)
    assert result["skipped"]
    assert (out / "best" / person_file).is_file()  # прошлая выгрузка не потеряна


def test_export_cleans_leftovers_of_killed_export(env):
    _two_shots_one_person(env)
    out = env.tmp / "exp3"
    os.makedirs(out / ".best.tmp-1-dead")
    os.makedirs(out / "best.old-1-dead")
    old = time.time() - 7200
    os.utime(out / ".best.tmp-1-dead", (old, old))
    export_best(out_dir=str(out), log=lambda m: None)
    assert sorted(os.listdir(out)) == [".export.lock", "best"]
