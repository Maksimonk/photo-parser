"""Дубли без человека (D-076): полные дубли фото склеиваются сами (лучшая копия остаётся, худшие — в
карантин), лучший кадр человека — по повороту, пикселям, размытости и перекрытию, разный пол — разные люди."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from parser.analysis import cluster as C  # noqa: E402
from parser.analysis import face_groups, face_score, identity_guard, photo_base, photo_dups  # noqa: E402
from parser.analysis.decode import dhash_image  # noqa: E402
from parser.analysis.embedders import to_blob  # noqa: E402
from parser.analysis_db import initialize_analysis_database  # noqa: E402
from parser.db import initialize_database  # noqa: E402


def scene(seed: int = 1, w: int = 800, h: int = 600, person_x: int = 300) -> Image.Image:
    """«Снимок»: плавный цветной фон с деталями и тёмная фигура (человек) в точке ``person_x``."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(h // 8, w // 8, 3)).astype(np.float32)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    img += cv2.GaussianBlur(rng.normal(size=(h, w, 3)).astype(np.float32), (0, 0), 2.0) * 0.6
    img = (img - img.min()) / (img.max() - img.min()) * 200 + 25
    cv2.ellipse(img, (person_x, h // 2), (30, 70), 0, 0, 360, (30, 25, 20), -1)
    cv2.circle(img, (person_x, h // 2 - 90), 20, (190, 150, 130), -1)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


@pytest.fixture
def world(tmp_path):
    data = tmp_path / "data"
    (data / "collector" / "raw_all").mkdir(parents=True)
    cdb_path = str(tmp_path / "database.sqlite")
    initialize_database(cdb_path).close()
    adb = initialize_analysis_database(str(tmp_path / "analysis.sqlite"))
    yield {"data": data, "cdb": cdb_path, "adb": adb, "n": [0]}
    adb.close()


def add_photo(w, im: Image.Image, fmt: str, *, page: str, url: str, status: str = "done") -> str:
    """Положить снимок в сбор и в анализ (как после prefilter): вернуть sha."""
    import hashlib
    import io

    buf = io.BytesIO()
    im.save(buf, format=fmt.upper(), quality=90)
    body = buf.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    rel = f"collector/raw_all/{sha[:2]}/{sha}.{fmt}"
    (w["data"] / rel).parent.mkdir(parents=True, exist_ok=True)
    (w["data"] / rel).write_bytes(body)
    w["n"][0] += 1
    con = sqlite3.connect(w["cdb"])
    con.execute("INSERT INTO images (image_id, source_url, source_url_key, page_url, domain, path, format, file_size, "
                "width, height, sha256, download_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'a.ru', ?, ?, ?, ?, ?, ?, 'downloaded', 'x', 'x')",
                (w["n"][0], url, url, page, rel, fmt, len(body), im.width, im.height, sha))
    con.commit()
    con.close()
    w["adb"].execute("INSERT INTO analysis_images (sha256, image_id, path, width, height, decoded, phash, status) "
                     "VALUES (?, ?, ?, ?, ?, 1, ?, ?)", (sha, w["n"][0], rel, im.width, im.height, dhash_image(im), status))
    return sha


def add_face(adb, sha: str, box, *, vector=None) -> int:
    fid = int(adb.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, created_at) "
                          "VALUES (?, 1, ?, ?, ?, ?, 0.9, 0)", (sha, *box)).lastrowid)
    if vector is not None:
        adb.execute("INSERT INTO face_embeddings (face_id, model_name, model_version, dim, vector, computed_at) "
                    "VALUES (?, 'arcface', 'v1', ?, ?, 0)", (fid, int(vector.size), to_blob(vector)))
    return fid


def run(w, **kw):
    return photo_dups.run(w["adb"], w["cdb"], data_dir=str(w["data"]), now=lambda: 1_800_000_000.0,
                          quarantine_root=str(w["data"] / "collector" / "deleted"),
                          collector_locked=lambda: False, **kw)


def test_two_sizes_of_one_shot_are_merged_into_the_larger(world):
    w, adb = world, world["adb"]
    big = scene()
    best = add_photo(w, big, "png", page="https://a.ru/news", url="https://a.ru/p/DSC1.jpg?rs=fit:1800")
    small = add_photo(w, big.resize((400, 300), Image.LANCZOS), "jpeg", page="https://a.ru/old",
                      url="https://a.ru/p/DSC1.jpg?rs=fit:400")
    face_big = add_face(adb, best, (260, 50, 80, 100))
    face_small = add_face(adb, small, (130, 25, 40, 50))
    # человек отметил лицо на худшей копии — метка переедет на лицо лучшей
    adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) "
                "VALUES (?, 'glasses', 'none', 'me', 1)", (face_small,))
    before = adb.query_all("SELECT * FROM manual_labels")
    res = run(w)
    assert res.merged == 1 and res.files == 1 and res.labels_moved == 1
    a = adb.query_one("SELECT status, reject_reason, near_dup_of FROM analysis_images WHERE sha256 = ?", (small,))
    assert (a["status"], a["reject_reason"], a["near_dup_of"]) == ("rejected", "merged", best)
    moved = adb.query_one("SELECT * FROM manual_labels WHERE face_id = ? AND superseded_by IS NULL", (face_big,))
    assert moved["value"] == "none" and moved["reviewer"] == "me" and "D-076" in moved["note"]
    # ручные строки только дописываются: прежние на месте без изменений
    after = {r["id"]: dict(r) for r in adb.query_all("SELECT * FROM manual_labels")}
    assert all(after[r["id"]] == dict(r) for r in before)
    # файл худшей — в карантине со списком; строка сбора — deleted + ссылка на лучшую; страница — у лучшей
    q = res.quarantine
    manifest = json.load(open(os.path.join(q, "manifest.json"), encoding="utf-8"))
    path = manifest["groups"][0]["files"][0]["path"]
    assert os.path.isfile(os.path.join(q, path)) and not (w["data"] / path).exists()
    con = sqlite3.connect(w["cdb"])
    row = con.execute("SELECT download_status, duplicate_of, json_extract(metadata_json, '$.merged.into_sha') "
                      "FROM images WHERE sha256 = ?", (small,)).fetchone()
    assert row == ("deleted", 1, best)
    pages = {r[0] for r in con.execute("SELECT page_url FROM image_occurrences WHERE image_id = 1")}
    assert "https://a.ru/old" in pages
    con.close()
    # «База фото»: одна строка, «склеено 1»; окно фото знает адреса и файл в карантине
    rows = photo_base.rows(adb, w["cdb"])["items"]
    assert [(r["image_id"], r["merged"]) for r in rows] == [(1, 1)]
    copies = photo_dups.photo_copies(adb, w["cdb"], best)
    assert copies["merges"][0]["images"][0]["source_url"].endswith("rs=fit:400")
    # повторный проход ничего не меняет
    assert run(w).merged == 0


def test_two_frames_of_one_photoshoot_are_not_merged(world):
    w = world
    a = add_photo(w, scene(person_x=300), "png", page="https://a.ru/1", url="https://a.ru/1.png")
    b = add_photo(w, scene(person_x=330), "png", page="https://a.ru/1", url="https://a.ru/2.png")
    ha, hb = (int(w["adb"].query_one("SELECT phash FROM analysis_images WHERE sha256 = ?", (s,))["phash"], 16)
              for s in (a, b))
    assert (ha ^ hb).bit_count() <= 10  # по хэшу — кандидаты
    res = run(w)
    assert res.merged == 0
    v = photo_dups.cached_verdict(w["adb"], a, b)
    assert v is not None and v.kind is None and v.metrics["residual"] > photo_dups.Settings().same_max


def test_colour_only_difference_is_not_a_duplicate():
    """Флаги Франции и Румынии: dHash по яркости одинаков, по цвету — разные снимки."""
    def flag(colors):
        img = np.zeros((300, 450, 3), np.uint8)
        for i, c in enumerate(colors):
            img[:, i * 150:(i + 1) * 150] = c
        return Image.fromarray(img)

    fr, ro = flag([(0, 85, 164), (255, 255, 255), (239, 65, 53)]), flag([(0, 43, 127), (252, 209, 22), (206, 17, 38)])
    assert (int(dhash_image(fr), 16) ^ int(dhash_image(ro), 16)).bit_count() <= 6
    assert photo_dups.compare(photo_dups.prepare(fr), photo_dups.prepare(ro)).kind is None
    same = photo_dups.compare(photo_dups.prepare(fr), photo_dups.prepare(fr.resize((150, 100), Image.LANCZOS)))
    assert same.kind == "same"


def test_crop_is_merged_into_the_full_shot_only_when_it_has_no_more_detail():
    full = scene(seed=3)
    crop = full.crop((200, 100, 600, 500))  # тот же снимок, подрезка 1:1
    v = photo_dups.compare(photo_dups.prepare(full), photo_dups.prepare(crop))
    assert v.kind == "crop" and v.container == "a"
    zoom = full.crop((200, 100, 400, 300)).resize((600, 600), Image.LANCZOS)  # фрагмент крупнее оригинала
    assert photo_dups.compare(photo_dups.prepare(full), photo_dups.prepare(zoom)).kind is None


def test_manual_work_that_cannot_be_moved_keeps_the_copy(world):
    w, adb = world, world["adb"]
    big = scene(seed=5)
    best = add_photo(w, big, "png", page="https://a.ru/n", url="https://a.ru/x.png")
    small = add_photo(w, big.resize((400, 300), Image.LANCZOS), "jpeg", page="https://a.ru/n", url="https://a.ru/x.jpg")
    lone = add_face(adb, small, (10, 10, 30, 30))  # на лучшей копии такого лица нет
    adb.execute("INSERT INTO manual_labels (face_id, attribute, value, reviewer, created_at) VALUES (?, 'eyes', 'open', 'me', 1)",
                (lone,))
    res = run(w)
    assert res.merged == 0 and "нет пары" in res.skipped[0]["reason"]
    assert adb.query_one("SELECT status FROM photo_merges WHERE merged_sha = ?", (small,))["status"] == "skipped"
    assert (w["data"] / adb.query_one("SELECT path FROM analysis_images WHERE sha256 = ?", (small,))["path"]).exists()
    del best


def test_collector_busy_postpones_the_merge(world):
    w = world
    big = scene(seed=7)
    add_photo(w, big, "png", page="https://a.ru/n", url="https://a.ru/y.png")
    add_photo(w, big.resize((400, 300), Image.LANCZOS), "jpeg", page="https://a.ru/n", url="https://a.ru/y.jpg")
    res = photo_dups.run(w["adb"], w["cdb"], data_dir=str(w["data"]), now=lambda: 1.0,
                         quarantine_root=str(w["data"] / "q"), collector_locked=lambda: True)
    assert res.collector_busy and res.merged == 0 and not (w["data"] / "q").exists()
    assert run(w).merged == 1  # сбор закончился — в следующий проход


def test_prefilter_match_needs_the_pixels_to_agree(world):
    """Этап prefilter: совпадение dHash без согласия пикселей — не почти-дубль."""
    from parser.analysis.dedup import NearDupIndex

    w = world
    first = scene(seed=9)
    sha = add_photo(w, first, "png", page="https://a.ru/n", url="https://a.ru/z.png")
    index = NearDupIndex(10)
    index.add(sha, dhash_image(first), first.width * first.height)
    other = scene(seed=9, person_x=330)
    matches = index.query(dhash_image(other))
    assert matches
    kept = photo_dups.verified_matches(w["adb"], "new", other, matches, data_dir=str(w["data"]),
                                       area=other.width * other.height, now=lambda: 1.0)
    assert kept == []
    resized = first.resize((400, 300), Image.LANCZOS)
    assert photo_dups.verified_matches(w["adb"], "new2", resized, index.query(dhash_image(resized)),
                                       data_dir=str(w["data"]), area=400 * 300, now=lambda: 1.0)


# --- лучший кадр человека ---------------------------------------------------------------------------


def test_best_shot_prefers_small_turn_more_pixels_sharp_and_visible():
    frontal = C.Member(1, 0.5, None, 40.0, face_quality=45.0, cone=4.0, roll=0.0, face_h=220.0, sharpness=90.0,
                       visibility=1.0)
    turned = C.Member(2, 0.5, None, 40.0, face_quality=50.0, cone=30.0, roll=0.0, face_h=220.0, sharpness=90.0,
                      visibility=1.0)
    tiny = C.Member(3, 0.5, None, 12.0, face_quality=50.0, cone=4.0, roll=0.0, face_h=60.0, sharpness=90.0,
                    visibility=1.0)
    blurry = C.Member(4, 0.5, None, 40.0, face_quality=45.0, cone=4.0, roll=0.0, face_h=220.0, sharpness=8.0,
                      visibility=1.0)
    covered = C.Member(5, 0.5, None, 40.0, face_quality=45.0, cone=4.0, roll=0.0, face_h=220.0, sharpness=90.0,
                       visibility=0.4)
    for other in (turned, tiny, blurry, covered):
        assert C.select_best([other, frontal]) == (1, False)
    score, parts = C.best_score(frontal)
    assert set(parts) == set(face_score.WEIGHTS) and abs(sum(face_score.WEIGHTS.values()) - 1) < 1e-9
    explained = face_score.explain(frontal.shot())
    assert abs(sum(p["points"] for p in explained) - score) < 0.01 and explained[0]["raw"] == "4°"


def test_visibility_takes_zone_visibility_when_present():
    assert face_score.visibility_value({"visible_pct": 80.0}) == (0.8, "visible_pct")
    assert face_score.visibility_value({"occlusion_pct": 30.0}) == (0.7, "occlusion_pct")
    # признак видимости по зонам (ветка D-075) — подхватывается сам
    v, src = face_score.visibility_value({"visible_pct": 80.0, "zone_visibility_overall": 55.0})
    assert (v, src) == (0.55, "zone_visibility_overall")
    assert face_score.visibility_value({}, 0.6) == (0.6, "occlusion_score")


def _person_face(adb, sha, vec, *, gender, agree=1.0, cone=5.0, h=200.0):
    adb.execute("INSERT OR IGNORE INTO analysis_images (sha256, image_id, path, status) VALUES (?, 1, 'x', 'done')",
                (sha,))
    fid = add_face(adb, sha, (0, 0, 10, h), vector=vec)
    adb.execute("INSERT INTO face_quality (face_id, total, inter_eye_px, sharpness) VALUES (?, 0.5, 50, 80)", (fid,))
    adb.execute("INSERT INTO face_pose_decision (face_id, filter_version, cone, roll, decision, computed_at) "
                "VALUES (?, 'v', ?, 0, 'keep', 0)", (fid, cone))
    adb.execute("INSERT INTO face_attribute_ensemble (face_id, attribute, value, confidence, agreement_score, n_models, "
                "computed_at) VALUES (?, 'gender', ?, 0.99, ?, 5, 0)", (fid, gender, agree))
    return fid


def test_confident_opposite_gender_splits_a_person_and_face_dups_section(world):
    adb = world["adb"]
    rng = np.random.default_rng(0)
    a = rng.normal(size=32).astype(np.float32)
    a /= np.linalg.norm(a)
    near = lambda: (a + rng.normal(scale=0.08, size=32)).astype(np.float32)  # noqa: E731
    man1 = _person_face(adb, "m1", near(), gender="male", cone=3)
    man2 = _person_face(adb, "m2", near(), gender="male", cone=20)
    woman = _person_face(adb, "w1", near(), gender="female")
    unsure = _person_face(adb, "u1", near(), gender="female", agree=0.7)
    C.recluster_all(adb, 0.30, max_faces=100, now=1.0)
    assert len({r["person_id"] for r in adb.query_all("SELECT person_id FROM face_person")}) == 1
    assert identity_guard.split_by_gender(adb, 2.0) == {"persons": 1, "faces": 1}
    persons = {int(r["face_id"]): int(r["person_id"]) for r in adb.query_all("SELECT * FROM face_person")}
    assert persons[woman] != persons[man1] and persons[unsure] == persons[man1] == persons[man2]
    assert identity_guard.split_by_gender(adb, 3.0)["persons"] == 0  # повтор ничего не меняет
    C.update_best_shots(adb, 4.0)
    face_groups.rebuild(adb, now=5.0, one_per_person=True)
    data = face_groups.people_groups(adb)
    g = data["items"][0]
    best = [f for f in g["faces"] if f["is_best"]][0]
    assert best["face_id"] == man1 and best["reason"] == "лучший кадр"
    others = [f for f in g["faces"] if not f["is_best"]]
    assert all(f["hidden"] and f["auto"] and f["reason"].startswith("тот же человек, сходство") for f in others)
    assert data["counts"]["groups"] == 1 and data["counts"]["hidden"] == 2
    # «сделать лучшим» — ручной выбор сильнее балла; прежний лучший скрывается
    face_groups.make_best(adb, g["group_key"], man2, reviewer="me", now=6.0, auto_remove=False, one_per_person=True)
    hidden = {int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM excluded_faces")}
    assert man2 not in hidden and man1 in hidden
    # «это другой человек»
    g = face_groups.people_groups(adb)["items"][0]
    face_groups.not_same_person(adb, g["group_key"], [unsure], reviewer="me", now=7.0, auto_remove=False,
                                one_per_person=True)
    assert unsure not in {int(r["face_id"]) for r in adb.query_all("SELECT face_id FROM excluded_faces")}


def test_migration_025_from_022(tmp_path):
    from parser.analysis_db import ANALYSIS_MIGRATIONS
    from parser.db.connection import Database
    from parser.db.migrations import apply_migrations, current_version

    path = str(tmp_path / "analysis.sqlite")
    db = Database(path)
    apply_migrations(db, migrations=ANALYSIS_MIGRATIONS, upto=22)
    db.execute("INSERT INTO analysis_images (sha256, image_id, status) VALUES ('s', 1, 'done')")
    assert current_version(db) == 22 and db.query_one(
        "SELECT 1 AS x FROM sqlite_master WHERE name = 'photo_merges'") is None
    apply_migrations(db, migrations=ANALYSIS_MIGRATIONS)
    assert current_version(db) >= 25  # дальше — новые миграции (026: высота лица, D-078)
    assert {r["name"] for r in db.query_all("SELECT name FROM sqlite_master WHERE type = 'table'")} >= {
        "photo_merges", "photo_pair_checks"}
    assert any(n.endswith(".bak") and "pre-025" in n for n in os.listdir(tmp_path / "backups"))
    assert db.query_one("SELECT COUNT(*) AS n FROM analysis_images")["n"] == 1
    db.close()
