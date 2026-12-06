"""Окна согласия (D-073): правила на 20+ языках, CMP, shadow DOM, iframe, задержка; LLM-слой.

Страницы — локальный сайт-фикстура (``tests/fixtures/site/consent``), без внешней сети.
Модель в обычных тестах подменена фейком; настоящая Qwen3-0.6B — в одном медленном тесте
(``slow``, пропуск без весов/библиотек).
"""

from __future__ import annotations

import os

import pytest

from parser import consent, consent_llm
from parser.consent import (
    allowed_llm_buttons,
    is_cookie_accept_label,
    llm_label_allowed,
    overlay_block_reason,
)

# --- надписи и проверки кода (без браузера) -------------------------------------------


@pytest.mark.parametrize("label", [
    "Соглашаюсь", "Принять все", "Accept all", "ACCEPT ALL COOKIES", "I agree", "OK", "Got it!",
    "接受全部", "全部接受", "我同意", "允許所有", "すべて同意する", "모두 동의", "सभी स्वीकार करें",
    "Aceptar todo", "Tout accepter", "J’accepte", "Alle akzeptieren", "Zustimmen und weiter",
    "قبول الكل", "সব গ্রহণ করুন", "سب قبول کریں", "Aceitar todos", "Accetta tutti",
    "Tümünü kabul et", "Akceptuj wszystkie", "Прийняти всі", "Chấp nhận tất cả", "Terima semua",
    "  «Принять все»  ", "Accept all →",
])
def test_accept_labels_many_languages(label):
    assert is_cookie_accept_label(label)


@pytest.mark.parametrize("label", [
    "Только необходимые", "Reject all", "Настройки", "Manage options", "拒绝", "Nur notwendige",
    "Book now", "OK, buy it", "Принять участие в конкурсе", "Continue without accepting",
    "Weiter mit Zustimmung", "Хорошо, продолжить", "",
])
def test_not_accept_labels(label):
    assert not is_cookie_accept_label(label)


@pytest.mark.parametrize("label,ok", [
    ("Хорошо, продолжить", True), ("Weiter mit Zustimmung", True), ("Continue to site", True),
    ("好的，继续", True), ("Настройки", False), ("Только необходимые", False), ("Reject all", False),
    ("Weiter ohne Zustimmung", False), ("Войти", False), ("Подписаться", False), ("Купить", False),
    ("Delete", False), ("Privacy policy", False), ("Закрыть", False), ("×", False),
    ("Да, мне есть 18", False), ("拒绝", False), ("了解更多", False), ("Sign up", False),
])
def test_llm_label_filter(label, ok):
    assert llm_label_allowed(label) is ok


def _overlay(text, labels, **inputs):
    return {"text": text, "inputs": inputs,
            "buttons": [{"i": i + 1, "label": x, "nav": False, "form": False} for i, x in enumerate(labels)]}


def test_overlay_guards_are_code_not_model():
    cookie = "Мы используем файлы cookie и ваши данные."
    assert overlay_block_reason(_overlay(cookie, ["OK"])) is None
    assert overlay_block_reason(_overlay(cookie, ["OK"], password=True)) == "input:password"
    assert overlay_block_reason(_overlay(cookie, ["OK"], email=True)) == "input:email"
    assert overlay_block_reason(_overlay(cookie, ["OK"], tel=True)) == "input:tel"
    assert overlay_block_reason(_overlay(cookie, ["OK"], card=True)) == "input:card"
    assert overlay_block_reason(_overlay("Вам исполнилось 18 лет? cookie", ["Да"])) == "age_gate"
    assert overlay_block_reason(_overlay("Войдите в аккаунт. cookie", ["OK"])) == "auth_or_payment"
    assert overlay_block_reason(_overlay("Подпишитесь на рассылку, cookie", ["OK"])) == "auth_or_payment"
    assert overlay_block_reason(_overlay("Скачайте наше приложение", ["OK"])) == "not_consent"
    ov = _overlay(cookie, ["Настройки", "Хорошо, продолжить", "Отклонить"])
    ov["buttons"].append({"i": 4, "label": "Ок", "nav": True, "form": False})  # ссылка на другую страницу
    assert [b["label"] for b in allowed_llm_buttons(ov)] == ["Хорошо, продолжить"]


@pytest.mark.parametrize("answer,want", [
    ("Хорошо, продолжить", 1), ("- Хорошо, продолжить", 1), ("«хорошо, продолжить»", 1),
    ("Ok, продолжить", 2), ("none", None), ("Купить", None), ("2", 1), ("Хоро", 1), ("", None),
])
def test_parse_answer_strict(answer, want):
    assert consent_llm.parse_answer(answer, ["Узнать", "Хорошо, продолжить", "Ок, продолжить"]) == want


def test_setting_registered_with_russian_help():
    from parser.settings import SPECS_BY_KEY, RunSettings

    spec = SPECS_BY_KEY["consent_llm"]
    assert spec.kind == "bool" and "согласи" in spec.help and spec.default == "true"
    assert RunSettings().consent_llm is None


def test_setting_switches_llm(tmp_path, monkeypatch):
    from parser.settings import RunSettings, save_settings

    path = tmp_path / "settings.json"
    monkeypatch.setenv("PHOTO_PARSER_SETTINGS", str(path))
    monkeypatch.delenv("PHOTO_PARSER_CONSENT_LLM", raising=False)
    assert consent_llm.enabled() is True  # нет файла — включено
    save_settings(RunSettings(consent_llm=False), str(path))
    os.utime(path, (1, 1))
    assert consent_llm.enabled() is False
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    assert consent_llm.enabled() is True


def test_consent_llm_weights_pinned_in_registry():
    from parser.analysis import models
    from parser.doctor import profile_weights

    for name in models.CONSENT_LLM_NAMES:
        spec = models.get_spec(name)
        assert len(spec.sha256) == 64 and spec.size > 0 and models.CONSENT_LLM_REVISION in spec.url
        assert spec.license.startswith("Apache-2.0")
    assert {w["name"] for w in profile_weights("balanced")[1]} >= set(models.CONSENT_LLM_NAMES)
    assert not {w["name"] for w in profile_weights("fast")[1]} & set(models.CONSENT_LLM_NAMES)


# --- настоящий Chromium против локальных страниц ----------------------------------------

@pytest.fixture(scope="module")
def page(site, chromium):
    from e2e_support import use_local_browsers
    from parser.browser import browser_session

    use_local_browsers()
    with browser_session(headed=False, channel="chromium", user_data_dir="") as pg:
        yield pg


@pytest.fixture(autouse=True)
def _fresh_memory():
    consent.reset_memory()
    consent_llm.set_chooser(None)
    yield
    consent_llm.set_chooser(None)


def _open(page, site, path):
    page.goto(site.url(path), wait_until="load")


def _data(page, key):
    return page.evaluate(f"() => document.body.dataset['{key}'] || ''")


@pytest.mark.browser
def test_funding_choices_delayed_banner_is_accepted(page, site):
    """Окно как на скриншоте владельца: появляется через 1,5 с; «Соглашаюсь», а не «Настройки»."""
    _open(page, site, "/consent/fc_delayed.html")
    assert page.locator(".fc-consent-root").count() == 0  # окна ещё нет
    label = consent.accept_consent(page)  # признаки CMP (googlefc) → ждёт до 4 с
    assert label == "Соглашаюсь"
    assert _data(page, "consent") == "accepted"
    # тот же документ повторно не трогаем
    assert consent.accept_consent(page, wait_ms=0) is None


@pytest.mark.browser
def test_funding_choices_found_by_scroll_loop_recheck(page, site):
    """Сразу после загрузки окна нет (проверка без ожидания), позже его ловит повторная попытка."""
    from parser.browser import try_accept_cookies

    _open(page, site, "/consent/fc_delayed.html")
    assert try_accept_cookies(page, wait_ms=0) is None
    page.wait_for_timeout(1800)
    assert try_accept_cookies(page, wait_ms=0) == "Соглашаюсь"


@pytest.mark.browser
def test_usercentrics_and_nested_shadow_dom(page, site):
    _open(page, site, "/consent/uc_shadow.html")
    assert consent.accept_consent(page, wait_ms=0) == "Alle akzeptieren"
    assert _data(page, "uc") == "accepted"
    # второй баннер — надпись внутри вложенных shadow root, без известного CMP
    page.evaluate("() => { window.__photoParserConsent = ''; }")
    assert consent.accept_consent(page, wait_ms=0) == "Accept all"
    assert _data(page, "custom") == "accepted"


@pytest.mark.browser
@pytest.mark.parametrize("variant,label", [("sp", "Accept"), ("text", "I Agree")])
def test_sourcepoint_like_cross_origin_iframe(page, site, variant, label):
    _open(page, site, f"/consent/sp_parent.html?v={variant}")
    page.wait_for_timeout(300)
    assert consent.accept_consent(page, wait_ms=2000) == label
    page.wait_for_timeout(200)
    assert _data(page, "sp") == "accept"


@pytest.mark.browser
@pytest.mark.parametrize("lang", [
    "en", "ru", "zh", "zh_tw", "ja", "ko", "ar", "hi", "bn", "ur", "es", "pt", "fr", "de", "it",
    "tr", "pl", "uk", "vi", "id",
])
def test_banner_languages(page, site, lang):
    _open(page, site, f"/consent/lang.html?lang={lang}")
    assert consent.accept_consent(page, wait_ms=0)
    assert _data(page, "result") == "accepted"  # не «отказ» / «только необходимые»


@pytest.mark.browser
@pytest.mark.parametrize("kind", ["age", "login", "subscribe"])
def test_negative_windows_never_clicked_even_with_llm(page, site, kind, monkeypatch):
    calls = []

    def chooser(text, labels):
        calls.append(labels)
        return 0  # «модель» жмёт что угодно — код не должен дать

    consent_llm.set_chooser(chooser)
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    _open(page, site, f"/consent/negative.html?kind={kind}")
    assert consent.accept_consent(page, wait_ms=0) is None
    assert _data(page, "clicked") == ""
    assert calls == []  # до модели дело не дошло


@pytest.mark.browser
def test_age_gate_fixture_still_untouched(page, site):
    from parser.browser import dismiss_modals

    _open(page, site, "/age_gate.html")
    assert consent.accept_consent(page, wait_ms=0) is None
    assert dismiss_modals(page).get("age")
    assert page.locator("#gate").count() == 1


@pytest.mark.browser
def test_llm_layer_with_fake_model_once_per_domain(page, site, monkeypatch):
    from parser import config

    calls = []

    def chooser(text, labels):
        calls.append(list(labels))
        return labels.index("Хорошо, продолжить") if "Хорошо, продолжить" in labels else None

    consent_llm.set_chooser(chooser)
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    _open(page, site, "/consent/llm.html?lang=ru")
    assert consent.accept_consent(page, wait_ms=0) == "Хорошо, продолжить"
    assert _data(page, "clicked") == "Хорошо, продолжить"
    # модели показаны только разрешённые кнопки окна («Настройки» отброшены кодом)
    assert calls == [["Хорошо, продолжить"]]
    # тот же сайт, то же окно — решение из кэша, модель второй раз не зовётся
    _open(page, site, "/consent/llm.html?lang=ru")
    assert consent.accept_consent(page, wait_ms=0) == "Хорошо, продолжить"
    assert len(calls) == 1
    with open(config.activity_log_path(), encoding="utf-8") as fh:
        log = fh.read()
    assert "consent_llm_choice" in log and "consent_llm_click" in log


@pytest.mark.browser
def test_llm_disabled_by_setting_only_rules(page, site, monkeypatch):
    consent_llm.set_chooser(lambda text, labels: 0)
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "0")
    _open(page, site, "/consent/llm.html?lang=ru")
    assert consent.accept_consent(page, wait_ms=0) is None
    assert _data(page, "clicked") == ""


@pytest.mark.browser
def test_llm_unavailable_is_one_log_line_not_error(page, site, monkeypatch, capsys):
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    monkeypatch.setattr(consent_llm, "runtime_problem", lambda: "нет библиотеки transformers (тест)")
    _open(page, site, "/consent/llm.html?lang=ru")
    assert consent.accept_consent(page, wait_ms=0) is None
    assert consent.accept_consent(page, wait_ms=0) is None
    out = capsys.readouterr().out
    assert out.count("LLM недоступна") == 1


@pytest.mark.slow
@pytest.mark.browser
@pytest.mark.parametrize("lang,label", [("ru", "Хорошо, продолжить"), ("de", "Weiter mit Zustimmung")])
def test_real_model_picks_nonstandard_consent_button(page, site, monkeypatch, lang, label):
    """Настоящая Qwen3-0.6B: правила эту надпись не знают, модель выбирает верную кнопку."""
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    if consent_llm.runtime_problem():
        pytest.skip(f"нет модели: {consent_llm.runtime_problem()}")
    import time

    _open(page, site, f"/consent/llm.html?lang={lang}")
    assert not is_cookie_accept_label(label)
    chooser = consent_llm.get_chooser()
    assert chooser is not None
    started = time.monotonic()
    got = consent.accept_consent(page, wait_ms=0)
    took = time.monotonic() - started
    assert got == label
    assert _data(page, "clicked") == label
    assert took < 5.0


@pytest.mark.slow
def test_real_model_choice_among_allowed_buttons(monkeypatch):
    """Настоящая модель: выбирает среди нескольких разрешённых кнопок и умеет ответить «none»."""
    monkeypatch.setenv("PHOTO_PARSER_CONSENT_LLM", "1")
    if consent_llm.runtime_problem():
        pytest.skip(f"нет модели: {consent_llm.runtime_problem()}")
    chooser = consent_llm.get_chooser()
    text = ("Здравствуйте! Этот сайт запрашивает у вас согласие на использование ваших данных "
            "(файлы cookie, персонализированная реклама).")
    assert chooser(text, ["Открыть карту", "Хорошо, продолжить"]) == 1
    assert chooser("Wir verwenden Cookies.", ["Weiter mit Zustimmung"]) == 0
    assert chooser("We use cookies.", ["Cookie list"]) is None


def test_idle_model_is_released():
    consent_llm._state["chooser"] = object()
    consent_llm._state["used"] = 100.0
    assert not consent_llm.release_if_idle(now=100.0 + consent_llm.IDLE_UNLOAD_SECONDS - 1)
    assert consent_llm.release_if_idle(now=100.0 + consent_llm.IDLE_UNLOAD_SECONDS + 1)
    assert consent_llm._state["chooser"] is None


@pytest.mark.browser
def test_site_sees_notifications_denied_and_shows_no_push_prompt(page, site):
    """D-134 (kurier.de, 06.12.2026): уведомления для сайта «запрещены» — сервис рассылок окно не показывает."""
    _open(page, site, "/push_prompt.html")
    page.wait_for_timeout(300)
    assert _data(page, "permission") == "denied" and _data(page, "query") == "denied"
    assert _data(page, "skipped") == "1" and page.locator(".cleverpush-confirm").count() == 0
    assert page.evaluate("() => Notification.requestPermission()") == "denied"


@pytest.mark.browser
def test_push_prompt_shown_anyway_is_declined_not_allowed(page, site):
    from parser.browser import dismiss_modals

    _open(page, site, "/push_prompt.html?always=1")
    page.wait_for_selector(".cleverpush-confirm")
    found = dismiss_modals(page)
    assert found.get("push") and found.get("closed") == "NEIN"
    assert _data(page, "clicked") == "deny" and page.locator(".cleverpush-confirm").count() == 0
