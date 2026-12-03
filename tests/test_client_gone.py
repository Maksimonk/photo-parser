"""Клиент сам оборвал соединение — сервер молчит; настоящая ошибка обработчика — трассировка остаётся."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code", "bgremove"))

from parser.dashboard import server as dashboard  # noqa: E402


def _servers():
    out = [dashboard._DashboardServer]
    try:
        from bgremove import server as bg
    except ImportError:  # нет numpy — сервис не проверяем
        return out
    return out + [bg._Server]


@pytest.mark.parametrize("cls", _servers())
@pytest.mark.parametrize("exc", [ConnectionResetError(54, "Connection reset by peer"), BrokenPipeError(32, "x"),
                                 ConnectionAbortedError(53, "x")])
def test_client_disconnect_is_silent(cls, exc, capsys):
    srv = cls.__new__(cls)  # без сокета: проверяем только handle_error
    try:
        raise exc
    except OSError:
        srv.handle_error(None, ("127.0.0.1", 50000))
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("cls", _servers())
def test_real_errors_still_reported(cls, capsys):
    srv = cls.__new__(cls)
    try:
        raise ValueError("bug")
    except ValueError:
        srv.handle_error(None, ("127.0.0.1", 50000))
    assert "ValueError: bug" in capsys.readouterr().err
