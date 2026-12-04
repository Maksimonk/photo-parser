"""Кросс-проверка зондов по людям: лица одного человека не бывают и в обучении, и в проверке.

Без групп зонд «узнаёт» человека по эмбеддингу и угадывает его метку — точность завышена."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from parser.analysis import probes  # noqa: E402


def _people(n_people=40, per_person=5, dim=16, seed=0):
    """Признаки описывают только человека (у каждого — свой вектор), метка — случайна по людям."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (n_people, dim)) * 3
    labels = ["a" if i % 2 else "b" for i in range(n_people)]
    rng.shuffle(labels)
    X, y, groups = [], [], []
    for p in range(n_people):
        for _ in range(per_person):
            X.append(centers[p] + rng.normal(0, 0.1, dim))
            y.append(labels[p])
            groups.append(f"p{p}")
    return np.asarray(X), y, groups


def _accuracy(cv, y):
    pred = [cv["classes"][int(i)] for i in np.argmax(cv["proba"], axis=1)]
    return float(np.mean([a == b for a, b in zip(pred, y, strict=True)]))


def test_group_folds_never_split_a_person():
    X, y, groups = _people()
    for kind in ("categorical", "numeric"):
        target = y if kind == "categorical" else [float(i % 7) for i in range(len(y))]
        for train, test in probes.folds(target, kind, groups=groups):
            assert not {groups[i] for i in train} & {groups[i] for i in test}
    # мало людей — «по одному человеку»
    small = probes.folds(y[:50], "categorical", groups=groups[:50])
    assert len(small) == 10 and all(len(test) == 5 for _, test in small)


def test_person_leak_inflates_accuracy_without_groups():
    X, y, groups = _people()
    leaky = probes.cross_validate("categorical", X, y)
    honest = probes.cross_validate("categorical", X, y, groups=groups)
    assert _accuracy(leaky, y) > 0.8  # узнал человека, а не признак
    assert _accuracy(honest, y) < min(0.7, _accuracy(leaky, y) - 0.15)  # по людям — около случайного
    assert honest["validation"] == "stratified-person-5-fold"


def test_class_held_by_one_person_does_not_crash():
    X, y, groups = _people(n_people=12, per_person=4)
    y = ["c" if g == "p0" else v for v, g in zip(y, groups, strict=True)]
    cv = probes.cross_validate("categorical", X, y, groups=groups)
    assert cv["validation"] == "leave-one-person-out" and np.isfinite(cv["proba"]).all()
