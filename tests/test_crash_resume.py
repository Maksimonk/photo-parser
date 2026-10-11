"""Crash-test как pytest: SIGKILL всей группы процессов посреди сбора → тот же итог.

Долгий (минуты) — помечен ``slow``; полный отчёт: ``python scripts/crash_test.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [pytest.mark.slow, pytest.mark.browser]


def test_sigkill_and_resume_gives_same_result(site, chromium, tmp_path):
    report = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "crash_test.py"), "--kills", "3",
         "--seed", "7", "--workdir", str(tmp_path / "work"), "--report", str(report)],
        cwd=ROOT, capture_output=True, text=True, timeout=1800,
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert proc.returncode == 0, data["problems"]
    assert data["ok"] and not data["problems"]
    assert data["summary"]["unique_files"] > 50
