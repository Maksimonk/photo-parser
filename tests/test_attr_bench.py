"""Веса моделей признаков по открытым наборам: метрики, веса, чтение наборов, слой весов в ансамбле."""

from __future__ import annotations

import io
import json

import pytest

np = pytest.importorskip("numpy")

from parser.analysis import attr_bench  # noqa: E402
from parser.analysis.taxonomy import EnsembleRules, public_weights  # noqa: E402


def test_balanced_accuracy_does_not_reward_never_yes():
    """Шапка у 10 % лиц: модель «никогда нет» верна в 90 %, но сбалансированно — 0.5."""
    truth = [True] * 20 + [False] * 180
    never = [(t, "none") for t in truth]
    good = [(t, "hat" if t else "none") for t in truth]
    assert attr_bench._score(never, "headwear")["balanced_accuracy"] == 0.5
    assert attr_bench._score(good, "headwear")["balanced_accuracy"] == 1.0
    assert attr_bench._score(never[:30], "headwear") is None  # мало лиц — без метрики
    w = attr_bench.weights_from({"headwear": {"never": attr_bench._score(never, "headwear"),
                                              "good": attr_bench._score(good, "headwear")}})
    assert w["headwear"] == {"never": 0.05, "good": 2.0}


def test_age_is_scored_against_the_interval():
    assert attr_bench._distance(25, (20, 29)) == 0 and attr_bench._distance(29.5, (20, 29)) == 0
    assert attr_bench._distance(15, (20, 29)) == 5 and attr_bench._distance(35, (20, 29)) == pytest.approx(5.001)
    pairs = [((20, 29), 25.0)] * 30 + [((20, 29), 40.0)] * 30
    m = attr_bench._score(pairs, "age_estimate")
    assert m["inside"] == 0.5 and m["mae_to_bin"] == pytest.approx(5.0, abs=0.01)  # (0 + 10) / 2
    groups = [((20, 29), "18-25")] * 50 + [((20, 29), "51-65")] * 10
    assert attr_bench._score(groups, "age_group")["accuracy"] == pytest.approx(50 / 60, abs=1e-3)


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 50), (120, 90, 60)).save(buf, "PNG")
    return buf.getvalue()


def test_celeba_and_fairface_rows_become_items(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    flags = {k: False for k in ("Male", "Eyeglasses", "Wearing_Hat", "No_Beard", "Mustache", "Goatee",
                                "5_o_Clock_Shadow", "Heavy_Makeup", "Mouth_Slightly_Open", "Smiling", "Blurry")}
    rows = [{**flags, "Male": True, "No_Beard": True, "Smiling": True, "image": {"bytes": _png(), "path": "a.jpg"}},
            {**flags, "No_Beard": False, "Wearing_Hat": True, "image": {"bytes": _png(), "path": "b.jpg"}}]
    for name in ("valid.parquet", "test.parquet"):
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / name)
    items = list(attr_bench.celeba_items(str(tmp_path), limit=1))
    assert [(i.split, i.sid) for i in items] == [("calibration", "celeba:a.jpg"), ("test", "celeba:a.jpg")]
    assert items[0].truth["gender"] == "male" and items[0].truth["expression"] and not items[0].truth["facial_hair"]
    second = list(attr_bench.celeba_items(str(tmp_path), limit=2))[1]
    assert second.truth["facial_hair"] and second.truth["headwear"] and second.truth["gender"] == "female"
    meta = {"info": {"features": {"age": {"names": list(attr_bench.AGE_BINS)}, "gender": {"names": ["Male", "Female"]}}}}
    table = pa.Table.from_pylist([{"image": {"bytes": _png(), "path": f"{i}.jpg"}, "age": 3, "gender": 1, "race": 2}
                                  for i in range(8)])
    table = table.replace_schema_metadata({b"huggingface": json.dumps(meta).encode()})
    pq.write_table(table, tmp_path / "validation.parquet")
    ff = list(attr_bench.fairface_items(str(tmp_path), limit=100))
    assert len(ff) == 8 and {i.split for i in ff} <= {"calibration", "test"}
    assert ff[0].truth == {"gender": "female", "age": (20, 29)}  # этничность не читается


def test_public_weights_layer_and_rule_version(tmp_path, monkeypatch):
    path = tmp_path / "attribute_weights.yaml"
    assert public_weights(str(path)) == ("", {})
    attr_bench.write_selection({"version": 1, "weights": {"glasses": {"clip_b32": 0.2, "parsing_r18": 1.8}}},
                               str(path))
    tag, weights = public_weights(str(path))
    assert tag.startswith("pw") and weights["glasses"]["clip_b32"] == 0.2
    import parser.analysis.taxonomy as taxonomy

    monkeypatch.setattr(taxonomy, "public_weights", lambda path=None: (tag, weights))
    rules = EnsembleRules()
    assert rules.weight("glasses", "clip_b32") == 0.2  # открытые наборы — поверх значений по умолчанию
    assert EnsembleRules(attribute_weights={"glasses": {"clip_b32": 1.5}}).weight("glasses", "clip_b32") == 1.5
    assert EnsembleRules(use_public_weights=False).weight("glasses", "clip_b32") == 1.0
    assert "use_public_weights" not in rules.to_dict()  # в базу не сохраняется — читается из файла

    from parser.analysis import multimodel

    class _DB:
        def query_one(self, *_a):
            return {"rules_json": json.dumps({**EnsembleRules().to_dict(), "version": "auto-1+v3+pwdeadbeef"})}

    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(tmp_path / "нет.yaml"))  # без правила возраста и пола
    monkeypatch.setenv("PHOTO_PARSER_DEMOGRAPHICS", str(tmp_path / "нет-dm.yaml"))  # и этнической группы (D-058)
    version = multimodel.load_rules(_DB()).version
    assert version.endswith(f"+{tag}") and "pwdeadbeef" not in version  # прежняя метка весов заменена
    # правило возраста и пола (agegender select) — своя метка в версии: сменилось — ансамбль пересчитается
    rule = tmp_path / "ag.yaml"
    rule.write_text("age: {members: [mivolo], variants: {mivolo: p}, mode: mean, weights: {mivolo: 1}}\n"
                    "gender: {members: [mivolo], variants: {mivolo: p}, weights: {mivolo: 1}}\n", encoding="utf-8")
    monkeypatch.setenv("PHOTO_PARSER_AGE_GENDER", str(rule))
    version = multimodel.load_rules(_DB()).version
    assert version.split("+")[-2] == tag and version.split("+")[-1].startswith("ag")


def test_blur_threshold_is_chosen_on_calibration_and_checked_on_test():
    items, sharp = [], {}
    rng = np.random.default_rng(0)
    for split in ("calibration", "test"):
        for i in range(200):
            blurry = i < 40
            sid = f"{split}-{i}"
            items.append(attr_bench.Item("celeba", sid, b"", {"blurry": blurry}, split))
            sharp[sid] = float(rng.uniform(1, 9) if blurry else rng.uniform(15, 80))
    res = attr_bench.blur_threshold(items, sharp, current=5.0)
    assert 9 <= res["selected"]["threshold"] <= 15.1
    assert res["selected"]["test_balanced_accuracy"] == 1.0 > res["current"]["test_balanced_accuracy"]
    assert res["labelled_blurry"] == {"calibration": 40, "test": 40}
    assert attr_bench.blur_threshold(items[:5], sharp, current=5.0) is None  # мало размытых — без вывода


def test_coarse_votes_get_no_weight_of_their_own():
    """«Не нейтрально» — не «не улыбка»: грубый голос не штрафуется весом по сравнению с улыбкой."""
    bench = attr_bench.Bench([attr_bench.Item("celeba", f"s{i}", b"", {"expression": i % 2 == 0}) for i in range(80)],
                             current={"coarse": "coarse@1", "fine": "fine@1"})
    for i, it in enumerate(bench.items):
        bench.answers[it.sid] = {"coarse@1": [{"attribute": "expression", "value": "~neutral", "value_num": None}],
                                 "fine@1": [{"attribute": "expression", "value": "smile" if i % 2 == 0 else "neutral",
                                             "value_num": None}]}
    metrics = attr_bench.model_metrics(bench, "calibration")
    assert set(metrics["expression"]) == {"fine"} and metrics["expression"]["fine"]["balanced_accuracy"] == 1.0
