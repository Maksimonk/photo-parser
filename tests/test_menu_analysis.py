"""Пункт меню «Анализ лиц» вызывает те же команды, что и CLI."""

from __future__ import annotations

from parser import menu


def test_menu_lists_analysis_and_runs_full_pipeline(monkeypatch, capsys):
    calls = []
    import parser.analysis.cli as acli

    monkeypatch.setattr(acli, "cmd_analyze", lambda ns, **k: calls.append(("analyze", ns.download_models)) or 0)
    monkeypatch.setattr(acli, "cmd_export", lambda ns, **k: calls.append(("export",)) or 0)
    answers = iter(["1"])
    monkeypatch.setattr(menu, "_ask", lambda prompt, default="": next(answers))
    menu.run_analysis_menu()
    assert calls == [("analyze", True), ("export",)]
    assert "Анализ лиц" in capsys.readouterr().out


def test_menu_background_analysis_and_photo_folders(monkeypatch, capsys):
    import parser.analysis.cli as acli
    from parser import analysis_background

    started = []
    monkeypatch.setattr(analysis_background, "start_background_analysis",
                        lambda **kw: started.append(kw) or 123)
    answers = iter(["2"])
    monkeypatch.setattr(menu, "_ask", lambda prompt, default="": next(answers))
    menu.run_analysis_menu()
    assert started == [{"mode": "background"}]

    seen = []
    monkeypatch.setattr(acli, "cmd_photos", lambda ns, **k: seen.append(ns) or 0)
    answers = iter(["6", "id", "0,5"])
    monkeypatch.setattr(menu, "_ask", lambda prompt, default="": next(answers))
    menu.run_analysis_menu()
    ns = seen[0]
    assert ns.mode == "id" and ns.face_height == 0.5 and ns.save


def test_menu_upgrade_runs_separate_process(monkeypatch):
    import subprocess

    calls = []
    monkeypatch.setattr(subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)

    class Session:
        closed = opened = 0

        def close_db(self):
            Session.closed += 1

        def open_db(self):
            Session.opened += 1

    assert menu.run_upgrade_from_menu(Session()) is True
    assert calls[0][1].endswith("main.py") and calls[0][2] == "--upgrade" and Session.closed == 1
