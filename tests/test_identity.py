"""Порог «тот же человек» по парам LFW: разбор pairs.txt, подбор порога, чтение выбора."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from parser.analysis import identity  # noqa: E402


def test_load_pairs_follows_lfw_view2_layout(tmp_path):
    (tmp_path / "pairs.txt").write_text(
        "2\t2\nAnn\t1\t2\nBob\t3\t4\nAnn\t1\tBob\t3\nCid\t1\tDan\t2\n"
        "Eve\t1\t2\nFay\t1\t3\nEve\t1\tFay\t2\nGus\t1\tHal\t1\n", encoding="utf-8")
    pairs = identity.load_pairs(str(tmp_path))
    assert [(p.same, p.fold) for p in pairs] == [(True, 0), (True, 0), (False, 0), (False, 0),
                                                 (True, 1), (True, 1), (False, 1), (False, 1)]
    assert pairs[0].a.endswith("lfw/Ann/Ann_0001.jpg") and pairs[2].b.endswith("lfw/Bob/Bob_0003.jpg")


def test_calibrate_finds_the_separating_threshold():
    rng = np.random.default_rng(3)
    pairs, vectors = [], {}
    for fold in range(10):
        for k in range(40):
            base = rng.normal(size=16)
            same = k < 20
            other = base + rng.normal(scale=0.3, size=16) if same else rng.normal(size=16)
            a, b = f"{fold}-{k}-a", f"{fold}-{k}-b"
            vectors[a] = base / np.linalg.norm(base)
            vectors[b] = other / np.linalg.norm(other)
            pairs.append(identity.Pair(a, b, same, fold))
    pairs.append(identity.Pair("missing", "x", True, 0))  # без эмбеддинга — в счёт не идёт
    res = identity.calibrate(pairs, vectors)
    assert res["accuracy_cv"] > 0.95 and res["missing"] == 1 and res["pairs"] == 400
    assert 0.2 < res["threshold"] < 0.9 and res["threshold_far1"] >= res["threshold"] - 0.3


def test_thresholds_read_the_selection_and_fall_back(tmp_path):
    path = str(tmp_path / "identity_thresholds.yaml")
    assert identity.thresholds(path) == identity.DEFAULT_THRESHOLDS
    identity.write_selection({"version": 1, "models": {"sface": {"threshold": 0.41}, "newnet": {"threshold": 0.5}}},
                             path)
    got = identity.thresholds(path)
    assert got["sface"] == 0.41 and got["newnet"] == 0.5 and got["arcface"] == identity.DEFAULT_THRESHOLDS["arcface"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("models: [oops")  # битый файл — прежние значения, анализ не падает
    assert identity.thresholds(path) == identity.DEFAULT_THRESHOLDS
