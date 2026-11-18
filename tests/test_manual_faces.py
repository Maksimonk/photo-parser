"""Лицо, которое модели не нашли: человек обводит рамку и ставит теги."""

from __future__ import annotations

import pytest

from parser.analysis import review
from parser.analysis_db import initialize_analysis_database


@pytest.fixture
def adb(tmp_path):
    db = initialize_analysis_database(str(tmp_path / "a.sqlite"))
    with db.transaction():
        db.execute("INSERT INTO analysis_images (sha256, image_id, path, width, height, status, reject_reason) "
                   "VALUES ('s1', 1, 'x.jpg', 800, 600, 'rejected', 'no_face')")
        db.execute("INSERT INTO analysis_images (sha256, image_id, path, width, height, status) "
                   "VALUES ('s2', 2, 'y.jpg', 800, 600, 'done')")
        db.execute("INSERT INTO faces (sha256, image_id, x, y, w, h, det_score, created_at) "
                   "VALUES ('s2', 2, 10, 10, 50, 60, 0.9, 0)")
        db.execute("INSERT INTO analysis_images (sha256, image_id, path, status, reject_reason) "
                   "VALUES ('s3', 3, 'z.jpg', 'rejected', 'too_small')")
    yield db
    db.close()


def test_photo_list_filters(adb):
    data = review.list_images(adb)
    assert [i["image_id"] for i in data["items"]] == [2, 1]  # новые сверху; мелкая картинка — не фото
    assert data["counts"]["no_face"] == 1 and data["counts"]["with_faces"] == 1
    assert [i["image_id"] for i in review.list_images(adb, kind="no_face")["items"]] == [1]


def test_add_manual_face_with_tags(adb):
    out = review.add_manual_face(adb, "s1", {"x": 100, "y": 50, "w": 120, "h": 150}, reviewer="me", now=5.0,
                                 labels={"gender": "female", "age_estimate": "30", "glasses": ""})
    face = adb.query_one("SELECT * FROM faces WHERE face_id = ?", (out["face_id"],))
    assert face["detector"] == "manual" and face["reject_reason"] is None
    img = adb.query_one("SELECT status, reject_reason FROM analysis_images WHERE sha256 = 's1'")
    assert img["status"] == "done" and img["reject_reason"] is None  # «без лиц» → обычная картинка
    labels = {r["attribute"]: r["value"] for r in adb.query_all("SELECT attribute, value FROM manual_labels")}
    assert labels == {"gender": "female", "age_estimate": "30"}  # пустое «не знаю» не пишется
    jobs = {r["stage"]: r["status"] for r in adb.query_all("SELECT stage, status FROM analysis_jobs WHERE sha256 = 's1'")}
    assert jobs == {"attributes": "pending", "quality": "pending", "embed": "pending"}
    detail = review.image_detail(adb, "s1")
    assert len(detail["faces"]) == 1 and detail["faces"][0]["manual"]
    assert review.list_images(adb, kind="manual")["counts"]["manual"] == 1


def test_bad_boxes_and_removal(adb):
    with pytest.raises(ValueError, match="маленькая"):
        review.add_manual_face(adb, "s1", {"x": 0, "y": 0, "w": 3, "h": 3}, reviewer="me", now=1.0)
    with pytest.raises(ValueError, match="вне картинки"):
        review.add_manual_face(adb, "s1", {"x": 900, "y": 10, "w": 50, "h": 50}, reviewer="me", now=1.0)
    with pytest.raises(ValueError):
        review.add_manual_face(adb, "s1", {"x": 1, "y": 1, "w": 50, "h": 50}, reviewer="me", now=1.0,
                               labels={"race": "x"})
    with pytest.raises(ValueError, match="только лицо, добавленное вручную"):
        review.remove_manual_face(adb, 1, reviewer="me", now=1.0)
    face_id = review.add_manual_face(adb, "s2", {"x": 300, "y": 100, "w": 80, "h": 90}, reviewer="me",
                                     now=2.0)["face_id"]
    review.remove_manual_face(adb, face_id, reviewer="me", now=3.0)
    assert adb.query_one("SELECT reject_reason FROM faces WHERE face_id = ?", (face_id,))["reject_reason"] == "manual_removed"
    assert len(review.image_detail(adb, "s2")["faces"]) == 1  # осталось найденное моделью


def test_russian_labels_in_summary():
    from parser.analysis.taxonomy import ATTRIBUTE_LABELS, ATTRIBUTES, value_labels

    assert value_labels("facial_hair")["stubble"] == "щетина"
    assert value_labels("glasses")["unable_to_identify"] == "не определить"
    for name, spec in ATTRIBUTES.items():
        if spec.kind == "categorical":
            assert name in ATTRIBUTE_LABELS
            assert all(v in value_labels(name) for v in spec.allowed()), name


def test_manual_box_over_found_face_is_refused_but_false_face_is_not(adb):
    # s2: модель нашла лицо 10,10,50×60 — рамка поверх него не второе лицо
    with pytest.raises(ValueError, match="уже есть лицо №1"):
        review.add_manual_face(adb, "s2", {"x": 8, "y": 6, "w": 55, "h": 66}, reviewer="me", now=1.0)
    # рядом, не поверх — можно
    review.add_manual_face(adb, "s2", {"x": 120, "y": 10, "w": 50, "h": 60}, reviewer="me", now=2.0)
    # ложное срабатывание на том же месте не мешает: там лица «нет»
    with adb.transaction():
        adb.execute("UPDATE faces SET reject_reason = 'not_face' WHERE face_id = 1")
    out = review.add_manual_face(adb, "s2", {"x": 8, "y": 6, "w": 55, "h": 66}, reviewer="me", now=3.0)
    assert out["face_id"] > 1
