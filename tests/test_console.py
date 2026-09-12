"""Копия терминала в console.log."""

from __future__ import annotations

from parser import config
from parser.console import ansi_to_html, append, line_kind, read_tail, strip_ansi


def test_append_and_tail(dataset):
    append("[*] страница 0/1: https://example.com/\n")
    append("[+] сохранено картинок: 1\n")
    append("[!] page_open: https://x: TimeoutError: t\n")
    lines = read_tail(10)
    assert lines[-3] == "[*] страница 0/1: https://example.com/"
    assert line_kind(lines[-3]) == "info"
    assert line_kind(lines[-2]) == "ok"
    assert line_kind(lines[-1]) == "error"
    assert config.console_log_path().endswith("console.log")


def test_ansi_becomes_html_not_escape_codes():
    raw = "scroll                  None                       \033[32mtrue\033[0m      boolean"
    assert "true" in strip_ansi(raw)
    assert "\033" not in strip_ansi(raw)
    html = ansi_to_html(raw)
    assert "\033" not in html
    assert '[32m' not in html
    assert '<span class="ansi-green">true</span>' in html
    assert line_kind("\033[32m[+] ok\033[0m") == "ok"
