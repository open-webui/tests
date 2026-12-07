"""Journey: chat direction and full UI layout direction change layout and persist.

Interface settings offer Auto, LTR and RTL as one button that cycles through them. In RTL the
user's message moves from the right edge to the left one, the reply's text moves toward the
avatar's new side and the composer reads right to left; cycling on to Auto puts everything back.
The choice is saved with the account, so a reload keeps it and another account is unaffected.

For right-to-left UI languages (such as Hebrew), Preferences > Theme and Language also offers
Layout direction (Auto, Right to left, Left to right), which sets the document direction, flips
the sidebar and main chat between the left and right edges of the viewport and persists across
reloads. Auto follows the UI language.

Discriminates: passes on dev 176d31d1d; in a frontend copy, dropping the direction from the user
message row turns the user message test red, dropping it from the reply row turns the reply test
red, dropping it from the composer turns the composer test red, and the settings modal opening on
Auto whatever was saved turns the reload test red.

Every chat-direction test runs in the main chat and in a side chat (`utils/chat_surface.py`).
The layout-direction test runs on a page of its own because it flips the whole app frame.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from harness import upstream as reply
from utils.chat_surface import ChatSurface, main_chat
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, send
from utils.user_menu import open_settings
from utils.user_settings import PREFERENCES_TAB

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def chat_page(chat_for, make_user, upstream):
    chat = chat_for(make_user())
    upstream.queue(reply.text("plain english answer"))
    send(chat, "hello there")
    expect_reply(chat, "plain english answer")
    return chat


def _open_direction_button(page: Page) -> Locator:
    open_settings(page)
    page.get_by_role("tab", name=PREFERENCES_TAB).click()
    return page.get_by_role("button", name="Chat direction")


def _choose(chat: ChatSurface, mode: str) -> None:
    page = chat.page
    button = _open_direction_button(page)
    for _ in range(3):
        if re.search(mode, button.inner_text()):
            break
        button.click()
    expect(button).to_contain_text(mode)
    page.get_by_role("dialog").get_by_role("button", name="Back", exact=True).click()
    expect(page.get_by_role("dialog")).to_be_hidden()


def _composer(chat: ChatSurface) -> Locator:
    # the editor inside follows its text, so the box around it carries the setting; the main
    # chat's box is #message-input-container, a side tab's has an id of its own
    return chat.panel.locator("[data-composer-id]")


def _left_edge(locator: Locator) -> float:
    return locator.evaluate("element => element.getBoundingClientRect().left")


def _left_edge_once_left_of(locator: Locator, limit: float) -> float:
    """The left edge once it has moved left of `limit`, or where it stayed.

    The page applies a new direction only once the server has saved it, after the dialog closed.
    """
    try:
        locator.page.wait_for_function(
            "([element, limit]) => element.getBoundingClientRect().left < limit",
            arg=[locator.element_handle(), limit],
        )
    except PlaywrightTimeoutError:
        pass  # the caller's assertion reports where it stayed
    return _left_edge(locator)


def _message_text(chat: ChatSurface, role: str) -> Locator:
    return conversation(chat).locator(f".chat-{role}").locator("p").first


def test_rtl_moves_the_users_message_from_the_right_edge_to_the_left(chat_page):
    message = _message_text(chat_page, "user")
    right_side = _left_edge(message)

    _choose(chat_page, "RTL")

    assert _left_edge_once_left_of(message, right_side / 2) < right_side / 2, (
        "the message stayed on the right"
    )


def test_rtl_moves_the_replys_text_toward_the_avatars_new_side(chat_page):
    text = last_reply(chat_page).locator("p").first
    avatar_on_left = _left_edge(text)

    _choose(chat_page, "RTL")

    assert _left_edge_once_left_of(text, avatar_on_left) < avatar_on_left, (
        "the reply did not shift with the avatar"
    )


def test_rtl_makes_the_composer_read_right_to_left_and_auto_restores_it(chat_page):
    expect(_composer(chat_page)).to_have_css("direction", "ltr")

    _choose(chat_page, "RTL")
    expect(_composer(chat_page)).to_have_css("direction", "rtl")

    _choose(chat_page, "Auto")
    expect(_composer(chat_page)).to_have_css("direction", "ltr")


def test_the_choice_survives_a_reload_and_is_the_accounts_own(chat_page, make_user, chat_for):
    _choose(chat_page, "RTL")
    expect(_composer(chat_page)).to_have_css("direction", "rtl")

    chat_page = chat_page.reload()
    expect(_composer(chat_page)).to_have_css("direction", "rtl")
    expect(_open_direction_button(chat_page.page)).to_contain_text("RTL")

    other = chat_for(make_user())
    expect(chat_input(other)).to_be_visible()
    expect(_composer(other)).to_have_css("direction", "ltr")
    expect(_open_direction_button(other.page)).to_contain_text("Auto")


HEBREW_SIDEBAR = "היסטוריית צ'אטים"
ENGLISH_SIDEBAR = "Chat history"


def _language_select(page: Page) -> Locator:
    # found by its option value since the row label changes with the selected language
    return (
        page.get_by_role("dialog")
        .locator("select")
        .filter(has=page.locator("option[value='en-US']"))
    )


def _layout_direction_select(page: Page) -> Locator:
    return (
        page.get_by_role("dialog").locator("select").filter(has=page.locator("option[value='rtl']"))
    )


def _close_settings_dialog(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_be_hidden()


def _expect_sidebar_on_side(page: Page, landmark: str, side: str) -> None:
    sidebar = page.get_by_role("navigation", name=landmark, exact=True)
    # <main> uses display: contents, so the chat panel carries the main area's box
    chat_area = main_chat(page).panel
    expect(sidebar).to_be_visible()
    expect(chat_area).to_be_visible()
    sidebar_box = sidebar.bounding_box()
    chat_box = chat_area.bounding_box()
    assert sidebar_box and chat_box, "the sidebar or main chat area has no visible box"
    if side == "right":
        assert sidebar_box["x"] > chat_box["x"], (
            f"expected sidebar on right of chat, got sidebar={sidebar_box} chat={chat_box}"
        )
        assert chat_box["x"] + chat_box["width"] <= sidebar_box["x"] + 2, (
            f"chat area overlaps right sidebar: sidebar={sidebar_box} chat={chat_box}"
        )
    else:
        assert sidebar_box["x"] < chat_box["x"], (
            f"expected sidebar on left of chat, got sidebar={sidebar_box} chat={chat_box}"
        )
        assert sidebar_box["x"] + sidebar_box["width"] <= chat_box["x"] + 2, (
            f"left sidebar overlaps chat area: sidebar={sidebar_box} chat={chat_box}"
        )


def test_layout_direction_flips_the_app_frame_for_an_rtl_language_and_persists(page_for, make_user):
    page = page_for(make_user())
    html = page.locator("html")
    expect(html).to_have_attribute("dir", "ltr")
    _expect_sidebar_on_side(page, ENGLISH_SIDEBAR, "left")

    page.goto("/?settings=general")
    expect(_language_select(page)).to_be_visible()
    expect(_layout_direction_select(page)).to_have_count(0)

    _language_select(page).select_option("he-IL")
    expect(html).to_have_attribute("lang", "he-IL")
    expect(html).to_have_attribute("dir", "rtl")
    expect(_layout_direction_select(page)).to_be_visible()
    expect(_layout_direction_select(page)).to_have_value("")
    _close_settings_dialog(page)
    _expect_sidebar_on_side(page, HEBREW_SIDEBAR, "right")

    page.goto("/?settings=general")
    _layout_direction_select(page).select_option("ltr")
    expect(html).to_have_attribute("dir", "ltr")
    _close_settings_dialog(page)
    _expect_sidebar_on_side(page, HEBREW_SIDEBAR, "left")

    page.reload()
    expect(chat_input(page)).to_be_visible()
    expect(html).to_have_attribute("lang", "he-IL")
    expect(html).to_have_attribute("dir", "ltr")
    _expect_sidebar_on_side(page, HEBREW_SIDEBAR, "left")

    page.goto("/?settings=general")
    expect(_layout_direction_select(page)).to_have_value("ltr")
    _layout_direction_select(page).select_option("rtl")
    expect(html).to_have_attribute("dir", "rtl")
    _close_settings_dialog(page)
    _expect_sidebar_on_side(page, HEBREW_SIDEBAR, "right")

    page.reload()
    expect(chat_input(page)).to_be_visible()
    expect(html).to_have_attribute("dir", "rtl")
    _expect_sidebar_on_side(page, HEBREW_SIDEBAR, "right")

    page.goto("/?settings=general")
    expect(_layout_direction_select(page)).to_have_value("rtl")
    _layout_direction_select(page).select_option("")
    expect(html).to_have_attribute("dir", "rtl")
    _language_select(page).select_option("en-US")
    expect(html).to_have_attribute("lang", "en-US")
    expect(html).to_have_attribute("dir", "ltr")
    expect(_layout_direction_select(page)).to_have_count(0)
    _close_settings_dialog(page)
    _expect_sidebar_on_side(page, ENGLISH_SIDEBAR, "left")
