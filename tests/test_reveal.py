"""Вкладки: кликаем переключатели контента, не CTA."""

from parser.browser import REVEAL_TAB_SELECTOR, skip_reveal_label


def test_selector_matches_ideal_clinic_tabs():
    assert '[role="tab"]' in REVEAL_TAB_SELECTOR
    assert "button.service-tab" in REVEAL_TAB_SELECTOR
    assert "button[data-tab]" in REVEAL_TAB_SELECTOR


def test_skip_cta_but_keep_service_tabs():
    assert not skip_reveal_label("Инъекционная косметология")
    assert not skip_reveal_label("Аппаратная косметология")
    assert not skip_reveal_label("Дермато-хирургия")
    assert skip_reveal_label("Записаться на процедуру")
    assert skip_reveal_label("Accept cookies")
    assert skip_reveal_label("Войти")


def test_carousel_next_not_prev():
    from parser.browser import is_carousel_next_control

    assert not is_carousel_next_control(
        "Назад", "carousel-arrow carousel-arrow--left", ""
    )
    assert is_carousel_next_control(
        "", "carousel-arrow carousel-arrow--right", ""
    )
    assert not is_carousel_next_control(
        "Previous review", "reviews-slider-arrow", "revPrev"
    )
    assert is_carousel_next_control(
        "Next review", "reviews-slider-arrow", "revNext"
    )


def test_load_more_matches_iphones_button():
    from parser.browser import is_load_more_control, load_more_stays_on_page

    assert is_load_more_control("Показать еще", "postlist__show-more-btn")
    assert is_load_more_control("Показать ещё", "")
    assert is_load_more_control("Load more", "")
    assert is_load_more_control("", "", slug="more")
    assert not is_load_more_control("Записаться", "postlist__show-more-btn")
    assert not is_load_more_control("Войти", "")
    assert not is_load_more_control("Новости", "header__menu-a")
    assert load_more_stays_on_page("#", "https://iphones.ru/")
    assert load_more_stays_on_page("https://iphones.ru/?page=2", "https://iphones.ru/")
    assert not load_more_stays_on_page(
        "/iNotes/category/news", "https://www.iphones.ru/"
    )
