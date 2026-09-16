"""Профиль Chrome по умолчанию и закрытие окна входа."""

from __future__ import annotations

from parser.browser import (
    AUTH_CLOSE_SELECTORS,
    is_auth_close_label,
    is_auth_skip_label,
    looks_like_auth_dialog,
    parser_profile_dir,
    resolve_launch_profile,
    system_chrome_user_data_dir,
)
from parser.settings import RunSettings, apply_assignment


def test_default_profile_is_parser_chrome():
    path, channel = resolve_launch_profile(user_data_dir=None)
    assert path == parser_profile_dir()
    assert channel == "chrome"


def test_empty_and_auto_are_parser_profile():
    for raw in ("", "AUTO", "auto"):
        path, channel = resolve_launch_profile(user_data_dir=raw, channel="chromium")
        assert path == parser_profile_dir()
        assert channel == "chrome"


def test_no_user_data_dir_is_ephemeral():
    path, channel = resolve_launch_profile(
        user_data_dir="", no_user_data_dir=True, channel="chromium"
    )
    assert path == ""
    assert channel == "chromium"


def test_off_setting_is_ephemeral():
    path, channel = resolve_launch_profile(user_data_dir="off", channel="chrome")
    assert path == ""
    assert channel == "chrome"


def test_system_profile_uses_real_chrome():
    path, channel = resolve_launch_profile(
        user_data_dir=None, system_profile=True, channel="chromium"
    )
    assert path == system_chrome_user_data_dir()
    assert channel == "chrome"


def test_explicit_path_keeps_channel():
    path, channel = resolve_launch_profile(
        user_data_dir="~/custom-profile", channel="chromium"
    )
    assert path.endswith("custom-profile")
    assert channel == "chromium"


def test_settings_user_data_dir_auto_and_off():
    settings = RunSettings()
    apply_assignment(settings, "user_data_dir=AUTO")
    assert settings.user_data_dir == ""
    apply_assignment(settings, "user_data_dir=off")
    assert settings.user_data_dir == "off"


def test_instagram_login_dialog_is_auth_and_photo_viewer_is_not():
    assert looks_like_auth_dialog(
        "Log in to Instagram\nUsername\nPassword\nSign up"
    )
    assert looks_like_auth_dialog("Войдите в Instagram, чтобы увидеть больше")
    assert not looks_like_auth_dialog("Следующий слайд · комментарии")
    assert is_auth_close_label("Close")
    assert is_auth_close_label("Закрыть")
    assert not is_auth_close_label("Close account")
    assert is_auth_skip_label("Not now")
    assert is_auth_skip_label("Не сейчас")
    assert not is_auth_skip_label("Войти")
    assert not is_auth_skip_label("Log in")
    assert any("aria-label=\"Close\"" in sel for sel in AUTH_CLOSE_SELECTORS)
