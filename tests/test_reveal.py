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


def test_instagram_hashed_chevron_is_next():
    from parser.browser import (
        instagram_highlight_id,
        is_carousel_next_control,
        is_instagram_host,
        is_instagram_next_class,
        is_instagram_post_path,
        is_instagram_stories_path,
        is_social_album_path,
        is_social_host,
        is_stories_path,
        is_story_open_label,
        should_advance_media_viewer,
        story_highlight_id,
    )

    assert is_instagram_next_class(" _9zm2")
    assert is_instagram_next_class("_9zm2")
    assert not is_instagram_next_class("_9zm0")
    assert is_carousel_next_control("", "_9zm2", "")
    assert not is_carousel_next_control("", "_9zm0", "")
    assert is_instagram_host("https://www.instagram.com/miley/p/CO1fBB6J7l7/")
    assert is_instagram_post_path("https://www.instagram.com/miley/p/CO1fBB6J7l7/")
    assert is_instagram_post_path("https://www.instagram.com/reel/AbC/")
    assert not is_instagram_post_path("https://www.instagram.com/miley/")
    highlight = "https://www.instagram.com/stories/highlights/17930999009588070/"
    assert is_instagram_stories_path(highlight)
    assert is_stories_path(highlight)
    assert instagram_highlight_id(highlight) == "17930999009588070"
    assert story_highlight_id(highlight) == "17930999009588070"
    assert is_instagram_stories_path("https://www.instagram.com/stories/djharps/")
    assert not is_instagram_stories_path("https://www.instagram.com/djharps/")
    assert is_story_open_label("Просмотреть профиль")
    assert is_story_open_label("View profile")
    assert is_story_open_label("View story")
    assert is_story_open_label("Смотреть историю")
    assert is_story_open_label("Открыть историю")
    assert not is_story_open_label("Log in")
    assert not is_story_open_label("Войти")
    assert not is_story_open_label("Close")
    assert is_social_host("https://www.facebook.com/stories/1/")
    assert is_social_host("https://vk.com/story123_456")
    assert is_stories_path("https://www.facebook.com/stories/123/")
    assert is_stories_path("https://vk.com/story123_456")
    assert is_stories_path("https://www.threads.net/stories/foo/")
    assert story_highlight_id("https://www.facebook.com/stories/123/") == "123"
    assert is_social_album_path("https://www.facebook.com/photo.php?fbid=1")
    assert is_social_album_path("https://vk.com/photo-1_2")
    assert not is_stories_path("https://clinica-ideal.ru/stories-of-patients")
    assert not should_advance_media_viewer("https://clinica-ideal.ru/")
    assert not is_social_host("https://notinstagram.com/")


def test_advance_instagram_slides_clicks_until_chevron_gone():
    from parser.browser import advance_instagram_slides

    class FakeBtn:
        def __init__(self, clicks):
            self.clicks = clicks

        def is_visible(self):
            return True

        def click(self, timeout=0, force=False):
            self.clicks.append("click")

    class FakeLoc:
        def __init__(self, clicks):
            self._btn = FakeBtn(clicks)

        def count(self):
            return 1

        @property
        def first(self):
            return self._btn

    class FakePage:
        url = "https://www.instagram.com/miley/p/CO1fBB6J7l7/"

        def __init__(self):
            self.clicks = []
            self.marks = 0

        def evaluate(self, script):
            if "data-parser-ig-next" in script:
                self.marks += 1
                return 1 if self.marks <= 3 else 0
            return None

        def locator(self, sel):
            assert "ig-next" in sel
            return FakeLoc(self.clicks)

        def wait_for_timeout(self, ms):
            return None

    page = FakePage()
    assert advance_instagram_slides(page, pause_ms=0) == 3
    assert page.clicks == ["click", "click", "click"]


def test_advance_instagram_highlight_clicks_view_profile_then_next():
    from parser.browser import advance_instagram_slides

    class FakeBtn:
        def __init__(self, clicks):
            self.clicks = clicks

        def is_visible(self):
            return True

        def click(self, timeout=0, force=False):
            self.clicks.append("click")

    class FakeLoc:
        def __init__(self, clicks):
            self._btn = FakeBtn(clicks)

        def count(self):
            return 1

        @property
        def first(self):
            return self._btn

    class FakePage:
        url = "https://www.instagram.com/stories/highlights/17930999009588070/"

        def __init__(self):
            self.clicks = []
            self.marks = 0
            self.opened = []

        def evaluate(self, script, *args):
            if "data-parser-ig-story-viewer" in script:
                return bool(self.opened)
            if "data-parser-ig-story-open" in script:
                if self.opened:
                    return None
                self.opened.append("Просмотреть профиль")
                return "Просмотреть профиль"
            if "data-parser-ig-next" in script:
                self.marks += 1
                return 1 if self.marks <= 4 else 0
            if "data-parser-ig-story-media" in script:
                return f"media-{self.marks}"
            return None

        def locator(self, sel):
            assert "ig-next" in sel
            return FakeLoc(self.clicks)

        def wait_for_timeout(self, ms):
            return None

    page = FakePage()
    assert advance_instagram_slides(page, pause_ms=0) == 4
    assert page.opened == ["Просмотреть профиль"]
    assert page.clicks == ["click", "click", "click", "click"]


def test_advance_instagram_stories_uses_arrow_when_no_chevron():
    from parser.browser import advance_instagram_slides

    class Keyboard:
        def __init__(self, page):
            self.page = page

        def press(self, key):
            self.page.keys.append(key)
            self.page.idx += 1

    class FakePage:
        url = "https://www.instagram.com/stories/highlights/17930999009588070/"

        def __init__(self):
            self.keys = []
            self.idx = 0
            self.media = ["a", "b", "c", "c"]
            self.keyboard = Keyboard(self)

        def evaluate(self, script, *args):
            if "data-parser-ig-story-viewer" in script:
                return True
            if "data-parser-ig-story-open" in script:
                return None
            if "data-parser-ig-next" in script:
                return 0
            if "data-parser-ig-story-media" in script:
                return self.media[min(self.idx, len(self.media) - 1)]
            return None

        def wait_for_timeout(self, ms):
            return None

    page = FakePage()
    assert advance_instagram_slides(page, pause_ms=0) == 4
    assert page.keys == ["ArrowRight"] * 4


def test_advance_social_slides_on_facebook_stories():
    from parser.browser import advance_social_slides

    class FakeBtn:
        def __init__(self, clicks):
            self.clicks = clicks

        def is_visible(self):
            return True

        def click(self, timeout=0, force=False):
            self.clicks.append("click")

    class FakeLoc:
        def __init__(self, clicks):
            self._btn = FakeBtn(clicks)

        def count(self):
            return 1

        @property
        def first(self):
            return self._btn

    class FakePage:
        url = "https://www.facebook.com/stories/highlights/555/"

        def __init__(self):
            self.clicks = []
            self.marks = 0
            self.opened = []

        def evaluate(self, script, *args):
            if "data-parser-story-viewer" in script:
                return bool(self.opened)
            if "data-parser-story-open" in script:
                if self.opened:
                    return None
                self.opened.append("View story")
                return "View story"
            if "data-parser-ig-next" in script or "data-parser-slide-next" in script:
                self.marks += 1
                return 1 if self.marks <= 2 else 0
            if "data-parser-story-media" in script:
                return f"media-{self.marks}"
            return None

        def locator(self, sel):
            assert "slide-next" in sel or "ig-next" in sel
            return FakeLoc(self.clicks)

        def wait_for_timeout(self, ms):
            return None

    page = FakePage()
    assert advance_social_slides(page, pause_ms=0) == 2
    assert page.opened == ["View story"]
    assert page.clicks == ["click", "click"]


def test_advance_instagram_slides_skips_other_sites():
    from parser.browser import advance_instagram_slides

    class Page:
        url = "https://clinica-ideal.ru/"

        def evaluate(self, script):
            raise AssertionError("should not search Instagram chevrons")

    assert advance_instagram_slides(Page()) == 0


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
