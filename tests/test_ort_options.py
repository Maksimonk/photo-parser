"""Ревью 4.12 п. 9: потоки ONNX Runtime ограничены, в фоне — без spinning (анализ не отнимает процессор у сбора)."""

from __future__ import annotations

import pytest

ort = pytest.importorskip("onnxruntime")

from parser.analysis import models  # noqa: E402


def test_threads_from_env_and_no_spinning_in_background(monkeypatch):
    monkeypatch.delenv("PHOTO_PARSER_ORT_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("PHOTO_PARSER_ORT_BACKGROUND", raising=False)
    assert models.ort_threads() == 0
    assert models.ort_options().intra_op_num_threads == 0  # как решит ORT
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert models.ort_threads() == 4
    monkeypatch.setenv("PHOTO_PARSER_ORT_THREADS", "2")
    monkeypatch.setenv("PHOTO_PARSER_ORT_BACKGROUND", "1")
    opts = models.ort_options()
    assert opts.intra_op_num_threads == 2 and opts.inter_op_num_threads == 1
    assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_background_priority_sets_ort_env(monkeypatch):
    import os

    from parser.analysis import cli as acli

    for var in ("PHOTO_PARSER_ORT_THREADS", "PHOTO_PARSER_ORT_BACKGROUND", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(os, "nice", lambda _n: 0)
    acli._background_priority()
    half = str(max(1, (os.cpu_count() or 2) // 2))
    assert os.environ["PHOTO_PARSER_ORT_THREADS"] == half and os.environ["PHOTO_PARSER_ORT_BACKGROUND"] == "1"
