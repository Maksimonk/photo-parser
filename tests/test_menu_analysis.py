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
