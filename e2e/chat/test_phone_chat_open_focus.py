"""Regression: on a phone, opening a chat put the cursor in the message box and raised the keyboard.

Issue open-webui/open-webui#34059. Opening a chat from the sidebar drawer or by its link, and
switching to another chat, focused the message box. A focused text field is what raises a phone's
on-screen keyboard, which then covered the conversation the person came to read. On a phone-sized
screen an opened chat now leaves the message box alone until it is tapped. Since dev 1588ce1bf a
new chat on a phone does too, also one started from the sidebar or with the top bar's New Chat
button inside an opened chat; until then it put the cursor in the box.

Since 4882d17583 (#36635) the keyboard also goes away once a message is sent, in a chat and in a
channel, and when the drawer opens; the New Folder dialog leaves its name field alone until it is
tapped, while Search still puts the cursor in its box.

Discriminates: the opening test is red on the dev c15f28649 build (the message box holds the focus
after the chat opens) and passes on the build of the fix. The new chat checks are red on the dev
6a67b5b01 build (a new chat focuses the message box) and pass on the dev de68d0ce4 build. The sent
message, channel and New Folder checks pass on the dev 929085ab4 build and are red on that build
with the phone checks of 4882d17583 undone (the box keeps the focus after a send, and the dialog
focuses the name). The drawer test passes there too: the chat behind the open drawer turns inert,
which takes the focus from the box as well.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import slow_machine
from harness import upstream as reply
from harness.channel_quotes import enable_channels, group_channel
from harness.chat import ask
from utils.chat_ui import chat_input, expect_reply
from utils.phone import PHONE, expect_on_screen, send_by_tapping, swipe, tap_on_screen
from utils.search_dialog import search_box, search_dialog

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

KEYBOARD_UP = "the message box took the focus, which raises the keyboard (#34059)"
KEYBOARD_STAYS_UP = "the keyboard stays up over the page (#36635)"

# the tag and name of the focused element when a keyboard would come up for it, else null
FOCUSED_TEXT_FIELD = """() => {
    const element = document.activeElement;
    if (!element) return null;
    const typesText = element.isContentEditable || ['INPUT', 'TEXTAREA'].includes(element.tagName);
    const name = element.id || element.getAttribute('placeholder') || '';
    return typesText ? `${element.tagName} ${name}` : null;
}"""


def saved_chat(account, upstream, answer: str) -> tuple[str, str]:
    """A chat of the account with one answered question, as its id and its title."""
    title = f"Kestrel {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text(answer, match=reply.answering(title)))
    with account.client() as client:
        turn, _ = ask(client, f"{title}: how do they hunt?")
        renamed = client.post(f"/api/v1/chats/{turn.chat_id}", json={"chat": {"title": title}})
        assert renamed.status_code == 200, f"renaming the chat failed: {renamed.text}"
    return turn.chat_id, title


def on_a_phone(page_for, account, path: str = "/") -> Page:
    page = page_for(account, path=path, **PHONE)
    expect_on_screen(chat_input(page))
    return page


def open_from_the_drawer(page: Page, title: str) -> None:
    tap_on_screen(page.get_by_role("button", name="Open Sidebar").last)
    chats = page.get_by_role("navigation", name="Chat history")
    tap_on_screen(chats.get_by_role("link", name=title))


def focused_text_field_once_settled(page: Page) -> str | None:
    # the focus an opening chat sets lands shortly after the chat shows
    page.wait_for_timeout(slow_machine.scaled(1) * 1000)
    return page.evaluate(FOCUSED_TEXT_FIELD)


def ask_by_tapping(page: Page, upstream, question: str, answer: str) -> None:
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send_by_tapping(page, question)
    expect_reply(page, answer)


def test_opening_a_chat_on_a_phone_leaves_the_message_box_unfocused(page_for, make_user, upstream):
    account = make_user()
    first_id, first_title = saved_chat(account, upstream, "They hover in the wind.")
    second_id, second_title = saved_chat(account, upstream, "They dive from a perch.")
    page = on_a_phone(page_for, account)
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a new chat, focus on {focused}: {KEYBOARD_UP}"

    open_from_the_drawer(page, first_title)
    expect(page).to_have_url(re.compile(first_id))
    expect_reply(page, "They hover in the wind.")
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"opened from the sidebar, focus on {focused}: {KEYBOARD_UP}"

    open_from_the_drawer(page, second_title)
    expect(page).to_have_url(re.compile(second_id))
    expect_reply(page, "They dive from a perch.")
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"switched to another chat, focus on {focused}: {KEYBOARD_UP}"

    by_link = on_a_phone(page_for, account, path=f"/c/{first_id}")
    expect_reply(by_link, "They hover in the wind.")
    focused = focused_text_field_once_settled(by_link)
    assert focused is None, f"opened by its link, focus on {focused}: {KEYBOARD_UP}"

    tap_on_screen(chat_input(by_link))
    expect(chat_input(by_link)).to_be_focused()


def test_a_new_chat_on_a_phone_leaves_the_message_box_unfocused(page_for, make_user, upstream):
    page = on_a_phone(page_for, make_user())

    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a new chat, focus on {focused}: {KEYBOARD_UP}"

    ask_by_tapping(page, upstream, f"first {uuid.uuid4().hex[:6]}", "The first answer.")
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a message sent, focus on {focused}: {KEYBOARD_STAYS_UP}"
    ask_by_tapping(page, upstream, f"second {uuid.uuid4().hex[:6]}", "The second answer.")
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a second message sent, focus on {focused}: {KEYBOARD_STAYS_UP}"

    tap_on_screen(page.get_by_role("button", name="Open Sidebar").last)
    chats = page.get_by_role("navigation", name="Chat history")
    # the logo link is named New Chat too; this is the labelled entry under it
    tap_on_screen(chats.get_by_role("link", name="New Chat").filter(has_text="New Chat"))
    expect(page.get_by_text("The second answer.")).to_have_count(0)
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a new chat from the sidebar, focus on {focused}: {KEYBOARD_UP}"


def test_a_new_chat_from_the_top_bar_leaves_the_message_box_unfocused(
    page_for, make_user, upstream
):
    account = make_user()
    chat_id, _ = saved_chat(account, upstream, "They hover in the wind.")
    page = on_a_phone(page_for, account, path=f"/c/{chat_id}")
    expect_reply(page, "They hover in the wind.")

    tap_on_screen(page.get_by_role("button", name="New Chat", exact=True))
    expect(page.get_by_text("They hover in the wind.")).to_have_count(0)
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a new chat from the top bar, focus on {focused}: {KEYBOARD_UP}"


def drawer(page: Page) -> Locator:
    return page.get_by_role("navigation", name="Chat history")


def test_opening_the_drawer_puts_the_keyboard_away(page_for, make_user):
    page = on_a_phone(page_for, make_user())
    open_sidebar = page.get_by_role("button", name="Open Sidebar").last
    new_chat = drawer(page).get_by_role("link", name="New Chat").filter(has_text="New Chat")

    tap_on_screen(chat_input(page))
    expect(chat_input(page)).to_be_focused()
    tap_on_screen(open_sidebar)
    expect_on_screen(new_chat)
    focused = focused_text_field_once_settled(page)
    assert focused is None, (
        f"the drawer opened by its button, focus on {focused}: {KEYBOARD_STAYS_UP}"
    )

    tap_on_screen(drawer(page).get_by_role("button", name="Close Sidebar"))
    tap_on_screen(chat_input(page))
    expect(chat_input(page)).to_be_focused()
    swipe(page, (40, 200), (330, 200))
    expect_on_screen(new_chat)
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"the drawer opened by a swipe, focus on {focused}: {KEYBOARD_STAYS_UP}"


def test_the_new_folder_dialog_raises_no_keyboard_and_search_still_does(page_for, make_user):
    page = on_a_phone(page_for, make_user())
    tap_on_screen(page.get_by_role("button", name="Open Sidebar").last)
    folders = drawer(page).get_by_role("button", name="Folders", exact=True)
    expect_on_screen(folders)
    if folders.get_attribute("aria-expanded") == "false":
        folders.tap()
    expect(folders).to_have_attribute("aria-expanded", "true")

    tap_on_screen(drawer(page).get_by_role("button", name="New Folder", exact=True))
    creating = page.get_by_role("dialog", name="Create Folder")
    name = creating.get_by_placeholder("Enter folder name")
    expect_on_screen(name)
    focused = focused_text_field_once_settled(page)
    assert focused is None, (
        f"the New Folder dialog put the focus on {focused}, raising the keyboard"
    )
    tap_on_screen(name)
    expect(name).to_be_focused()
    tap_on_screen(creating.get_by_role("button", name="Close"))
    expect(creating).to_be_hidden()

    tap_on_screen(drawer(page).get_by_role("button", name="Search", exact=True).first)
    expect(
        search_box(search_dialog(page)), "Search no longer puts the cursor in its box"
    ).to_be_focused()


def test_sending_in_a_channel_on_a_phone_puts_the_keyboard_away(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    enable_channels(admin)
    member = make_user()
    channel_id = group_channel(make_user(), member)
    page = page_for(member, path=f"/channels/{channel_id}", **PHONE)
    # on a phone the chat's box behind the channel's tab still counts as visible
    box = page.locator("[id^='channel-input-'][id$='-main']")
    expect_on_screen(box)

    tap_on_screen(box)
    expect(box).to_be_focused()
    page.keyboard.type("on my way, ten minutes")
    tap_on_screen(page.get_by_role("button", name="Send message"))
    expect_on_screen(
        page.locator("[id^='message-']").filter(has_text="on my way, ten minutes").first
    )
    focused = focused_text_field_once_settled(page)
    assert focused is None, f"a channel message sent, focus on {focused}: {KEYBOARD_STAYS_UP}"
