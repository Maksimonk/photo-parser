"""Подсказка про виртуальное окружение вместо ModuleNotFoundError."""

from __future__ import annotations

import os
import sys

import depcheck


def _venv(root, name, *, complete):
    os.makedirs(os.path.join(root, name, "bin"))
    open(os.path.join(root, name, "bin", "activate"), "w").close()
    site = os.path.join(root, name, "lib", "python3.14", "site-packages")
    os.makedirs(site)
    if complete:
        for module in depcheck.REQUIRED:
            os.makedirs(os.path.join(site, module))


def test_hint_points_to_the_complete_project_venv(tmp_path, monkeypatch):
    root = str(tmp_path)
    _venv(root, ".venv", complete=False)
    _venv(root, "photo_parser", complete=True)
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)  # «системный» python, venv не активен
    text = depcheck.hint(["playwright"], root)
    assert "source photo_parser/bin/activate" in text and "playwright" in text


def test_hint_inside_a_venv_says_install(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(sys, "prefix", "/some/venv")
    assert "pip install -r requirements.txt" in depcheck.hint(["httpx"], str(tmp_path))


def test_all_dependencies_present_in_test_env():
    assert depcheck.missing_modules() == []
