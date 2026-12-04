"""Ложная капча (п.17): фразы в обычной статье не блокируют страницу; заглушка — блокирует.
Ожидание капчи слушает просьбу остановиться."""

from __future__ import annotations

from parser import stopflag
from parser.captcha.detect import captcha_verdict, is_strong_signal

ARTICLE = ("Банк предупредил клиентов: если вы заметили подозрительная активность в приложении, "
           "позвоните в поддержку. " * 60)


def test_article_with_phrase_is_not_blocking():
    reason, blocking = captcha_verdict(
        url="https://news.example.ru/2026/12/04/bank", title="Банк меняет правила входа",
        text=ARTICLE, visible_text_len=5000, large_images=4,
    )
    assert reason and "подозрительная активность" in reason
    assert blocking is False


def test_article_with_access_denied_title_is_not_blocking():
    _, blocking = captcha_verdict(title="Access denied: история одного взлома", text=ARTICLE,
                                  visible_text_len=5000, large_images=3)
    assert blocking is False


def test_thin_page_with_phrase_blocks():
    reason, blocking = captcha_verdict(title="Проверка", text="Мы заметили подозрительная активность. "
                                       "Подтвердите, что вы не робот", visible_text_len=80, large_images=0)
    assert reason and blocking


def test_phrase_with_captcha_widget_blocks_even_on_long_page():
    assert is_strong_signal(text=ARTICLE, iframe_srcs=["https://smartcaptcha.yandexcloud.net/checkbox"],
                            visible_text_len=5000, large_images=4)


def test_cloudflare_challenge_still_blocks():
    _, blocking = captcha_verdict(title="Just a moment...", text="Checking your browser",
                                  visible_text_len=40, large_images=0)
    assert blocking
    _, blocking = captcha_verdict(url="https://site.example/cdn-cgi/challenge-platform/x", title="",
                                  visible_text_len=4000, large_images=5)
    assert blocking


def test_unknown_page_size_keeps_old_rule():
    assert is_strong_signal(text="подозрительная активность")


def test_captcha_wait_returns_on_stop(monkeypatch):
    from parser.captcha import assist

    monkeypatch.setattr(assist, "page_captcha_reason", lambda page: "селектор .g-recaptcha")
    stopflag.request()
    try:
        assert assist.wait_for_captcha_clear(object(), timeout_seconds=300) == "stop"
    finally:
        stopflag.reset()
