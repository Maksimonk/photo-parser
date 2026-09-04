"""Детектор капчи без браузера."""

from __future__ import annotations

import os

from parser.captcha.detect import captcha_reason, extra_selectors


def test_recaptcha_iframe_is_detected():
    reason = captcha_reason(iframe_srcs=["https://www.google.com/recaptcha/api2/anchor"])
    assert reason and "recaptcha" in reason


def test_cloudflare_title_is_detected():
    reason = captcha_reason(title="Just a moment...")
    assert reason and "заголовок" in reason


def test_normal_article_is_not_captcha():
    assert captcha_reason(
        url="https://example.com/blog/about-captcha-history",
        title="История слова captcha в UX",
        text="В статье разбираем, зачем сайтам капча и как её не бесить пользователей.",
    ) is None


def test_robot_phrase_in_body_is_detected():
    reason = captcha_reason(text="Пожалуйста, подтвердите, что вы не робот")
    assert reason and "робот" in reason


def test_selector_hit_wins():
    reason = captcha_reason(selector_hits=[".g-recaptcha"], title="Home")
    assert reason and ".g-recaptcha" in reason


def test_extra_selectors_file(dataset):
    folder = os.path.join(str(dataset), "captcha")
    os.makedirs(folder)
    path = os.path.join(folder, "selectors.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# комментарий\n\n.my-bot-wall\n")
    assert extra_selectors(path) == [".my-bot-wall"]
