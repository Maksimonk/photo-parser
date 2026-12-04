"""Координатор сбора: дочерние процессы без терминала, коды выхода, stop --now, Ctrl+C → 4."""

from __future__ import annotations

import argparse
import subprocess

from parser import cli
from parser.console import LINE_PREFIX_ENV
from parser.outcomes import SECOND_SIGNAL_GAP_SECONDS, SIGNALS_FROM_PARENT_ENV


def test_child_options_with_terminal(monkeypatch):
    monkeypatch.setattr(cli, "_has_tty", lambda: True)
    monkeypatch.setenv("PHOTO_PARSER_STDIN_PIPE", "1")
    monkeypatch.delenv(LINE_PREFIX_ENV, raising=False)
    options = cli.child_process_options("вкл 3")
    assert options["stdin"] is subprocess.DEVNULL
    env = options["env"]
    assert env[SIGNALS_FROM_PARENT_ENV] == "1"
    assert env[LINE_PREFIX_ENV] == "[вкл 3] "
    assert "PHOTO_PARSER_STDIN_PIPE" not in env


def test_child_options_without_terminal_keep_dashboard_pipe(monkeypatch):
    monkeypatch.setattr(cli, "_has_tty", lambda: False)
    monkeypatch.setenv("PHOTO_PARSER_STDIN_PIPE", "1")
    monkeypatch.setenv(LINE_PREFIX_ENV, "[бр 2] ")
    options = cli.child_process_options("вкл 1")
    assert "stdin" not in options  # труба задачи дашборда (Enter при капче) наследуется
    assert options["env"]["PHOTO_PARSER_STDIN_PIPE"] == "1"
    assert options["env"][LINE_PREFIX_ENV] == "[бр 2 · вкл 1] "


def test_exit_code_of_killed_child_is_error():
    assert cli._exit_code(-9) == 1
    assert cli._exit_code(None) == 1
    assert cli._exit_code(0) == 0
    assert cli._exit_code(4) == 4


def test_stop_now_second_signal_after_repeat_window(monkeypatch):
    from parser import locks, watch

    sent: list[tuple[int, int, float]] = []
    clock = [0.0]
    monkeypatch.setattr(locks, "collecting_holders", lambda: [{"pid": 999999, "path": "/x.lock"}])
    monkeypatch.setattr(locks, "is_locked", lambda path: False)
    monkeypatch.setattr(watch, "request_stop", lambda now=False: None)
    monkeypatch.setattr(watch, "clear_stop", lambda: None)
    monkeypatch.setattr(cli.os, "kill", lambda pid, sig: sent.append((pid, sig, clock[0])))
    monkeypatch.setattr(cli.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(cli, "activity_log", lambda *a, **k: None)
    assert cli.cmd_stop(argparse.Namespace(now=True, wait=0)) == 0
    assert len(sent) == 2
    assert sent[1][2] - sent[0][2] > SECOND_SIGNAL_GAP_SECONDS


def test_ctrl_c_returns_stopped_code(monkeypatch, capsys):
    def boom(ns):
        raise KeyboardInterrupt

    parser = cli.build_parser()
    real = parser.parse_known_args

    def parse(argv=None):
        ns, extra = real(argv)
        ns.func = boom
        return ns, extra

    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setattr(parser, "parse_known_args", parse)
    assert cli.main(["status"]) == 4
    assert "Traceback" not in capsys.readouterr().out


def test_tune_skips_browsers_parent(dataset, capsys):
    from parser import config, live_tune
    from parser.locks import acquire_collector

    parent = acquire_collector("browsers x2")
    child = acquire_collector("coordinator x4")
    try:
        assert cli.main(["tune", "tabs=3", "--collect", "1"]) == 1
        assert "родитель --browsers" in capsys.readouterr().out
        assert live_tune.read_values(live_tune.live_path(config.collector_lock_path())) == {}
        assert cli.main(["tune", "tabs=3"]) == 0  # все: пишется только дочернему сбору
        out = capsys.readouterr().out
        assert "Сбор 2" in out and "Сбор 1 " not in out
    finally:
        child.release()
        parent.release()
