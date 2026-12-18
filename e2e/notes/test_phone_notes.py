"""Journey: writing a note on a phone, from the drawer to the stored note and back to the list.

On a 390 by 844 touch screen Notes opens from the sidebar drawer's Library (its Notes entry
before 8a0ea3d55), and New Note opens a new note whose title field, editor and header buttons lie
on the screen without scrolling sideways. A title and text typed there are stored, the note is
listed on the Notes page and opens again from it with its text. The note's menu fits the screen,
and so do its Download choices. Since da850248d Notes and the note open as a page tab in the
phone's Tabs drawer, over the chat, and are found there.

Discriminates: passes on the ebc6add67 build apart from the Download choices test (red, see below).
In a backend copy whose live note edits are never written to the note the writing test goes red; in
a frontend build whose phone layout is 480 pixels wide (wider than the screen, so controls on the
right fall off it) the menu test goes red too.

The Download choices test is red on dev ebc6add67: on a screen this narrow the choices open beside
the menu, past the left edge of the screen, with their names cut off
(open-webui/open-webui#32015, fixed by f7727e24b).

The writing test was red on dev 2547992b8: the sidebar button inside the note's page tab opened the
sidebar behind the Tabs drawer, so a phone user could not get back to Notes from an open note
(open-webui/open-webui#34243). Upstream closed it by dropping that button: the note's page tab now
has none, and a person shuts the drawer with Hide tabs and opens the sidebar from the chat. The
test goes that way; it passes on the dev c82ceaf1f build.

Since dev 71dae0210 one tap on New Note makes the note, with no menu in between; all three tests
pass on the dev 40dfd56cc build.

A right swipe over the note's text shuts the Tabs drawer, unless the text is being typed in, where
a sideways drag belongs to the text (bfa48651e7, #36609). The swipe test passes on the dev 929085ab4
build and is red on that build with every swipe that starts on editable text ignored, as before the
fix (the note stays open).

The quick typing test is red on the dev 49a364ecf build: a tap on a new note's text area shows the
cursor and the keyboard before the note's live document has loaded, and the editor drops every key
typed until it has, so on a slow connection the note loses the first letters
(open-webui/open-webui#36646). The test opens the page with its live connection 0.4 s late each
way and types the moment the cursor shows. It keeps only "and a torch" or "t and a torch" there,
and passes on that build with the fix patched in by hand.
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import slow_machine
from harness.actors import Actor
from utils.chat_ui import chat_input
from utils.notes_page import create_note
from utils.phone import (
    PHONE,
    SCREEN,
    drawer_page,
    expect_on_screen,
    expect_reachable,
    swipe,
    tap_on_screen,
)
from utils.slow_socket import SLOW_SOCKET

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

# a person's typing pace; keystrokes a few milliseconds apart can overtake each other's saves
TYPING_DELAY_MS = 100


@pytest.fixture
def author(make_user) -> Actor:
    return make_user()


@pytest.fixture
def phone(page_for, author) -> Page:
    page = page_for(author, **PHONE)
    expect_on_screen(chat_input(page))
    return page


def open_notes(page: Page) -> None:
    tap_on_screen(page.get_by_role("button", name="Open Sidebar").last)
    sidebar = page.get_by_role("navigation", name="Chat history")
    # since 8a0ea3d55 the sidebar's Library holds Notes and opens on it
    tap_on_screen(sidebar.get_by_role("link", name="Library", exact=True))
    expect(page).to_have_url(re.compile(r"/library/notes$"))


def new_note(page: Page) -> str:
    open_notes(page)
    return create_note(page, header=drawer_page(page), press=tap_on_screen)


def editor(page: Page) -> Locator:
    return drawer_page(page).get_by_label("Write something...")


def stored_note(author: Actor, note_id: str) -> dict:
    with author.client() as client:
        return client.get(f"/api/v1/notes/{note_id}").json()


def wait_until_stored(author: Actor, note_id: str, text: str) -> dict:
    deadline = time.monotonic() + 15
    note = stored_note(author, note_id)
    while text not in str(note["data"]["content"].get("md")) and time.monotonic() < deadline:
        time.sleep(0.2)
        note = stored_note(author, note_id)
    assert text in str(note["data"]["content"].get("md")), note["data"]
    return note


def expect_no_sideways_scroll(page: Page) -> None:
    scroll_width = page.evaluate("document.documentElement.scrollWidth")
    assert scroll_width <= SCREEN["width"], f"the page scrolls sideways ({scroll_width}px wide)"


def open_note_menu(page: Page) -> Locator:
    tap_on_screen(drawer_page(page).get_by_role("button", name="Note Menu"))
    return page.get_by_role("menu")


def test_a_note_written_on_a_phone_is_stored_and_listed(phone, author):
    title = f"Packing list {uuid.uuid4().hex[:6]}"
    note_id = new_note(phone)
    title_field = drawer_page(phone).get_by_placeholder("Title")
    expect_on_screen(title_field)
    expect_on_screen(editor(phone))
    expect_no_sideways_scroll(phone)

    title_field.fill(title)
    tap_on_screen(editor(phone))
    phone.keyboard.type("Rain jacket and a torch", delay=TYPING_DELAY_MS)
    note = wait_until_stored(author, note_id, "Rain jacket and a torch")
    assert note["title"] == title, note["title"]

    # the note fills the Tabs drawer, which is shut to reach the sidebar again
    tap_on_screen(phone.get_by_role("dialog", name="Tabs").get_by_role("button", name="Hide tabs"))
    expect(phone.get_by_role("dialog", name="Tabs")).to_be_hidden()
    open_notes(phone)
    listed = drawer_page(phone).get_by_text(title).first
    expect_reachable(listed)
    listed.tap()
    expect(phone).to_have_url(re.compile(note_id))
    expect_on_screen(editor(phone).get_by_text("Rain jacket and a torch"))


@pytest.mark.regression
def test_a_new_note_on_a_phone_keeps_what_is_typed_as_soon_as_its_cursor_shows(page_for, author):
    text = "Rain jacket and a torch"
    phone = page_for(author, init_script=SLOW_SOCKET, **PHONE)
    expect_on_screen(chat_input(phone))
    note_id = new_note(phone)
    tap_on_screen(editor(phone))
    expect(editor(phone)).to_be_focused()
    phone.keyboard.type(text, delay=TYPING_DELAY_MS)
    note = wait_until_stored(author, note_id, "torch")

    stored = note["data"]["content"]["md"]
    assert stored.strip() == text, (
        f"the new note kept {stored!r} of {text!r}, typed the moment its cursor showed "
        "(open-webui/open-webui#36646)"
    )


def test_a_right_swipe_over_the_text_shuts_the_note_unless_it_is_being_typed(phone):
    new_note(phone)
    tap_on_screen(editor(phone))
    phone.keyboard.type("Rain jacket and a torch")
    words = editor(phone).get_by_text("Rain jacket and a torch")
    expect_on_screen(words)
    tabs = phone.get_by_role("dialog", name="Tabs")
    box = words.bounding_box()
    middle = box["y"] + box["height"] / 2

    # while the cursor is in the text a sideways drag belongs to the text
    swipe(phone, (60, middle), (370, middle))
    phone.wait_for_timeout(slow_machine.scaled(1) * 1000)
    expect(tabs, "a drag in the text being typed shut the note").to_be_visible()
    expect(editor(phone)).to_be_focused()

    # the person puts the keyboard away and swipes the note aside
    phone.evaluate("() => document.activeElement?.blur()")
    swipe(phone, (60, middle), (370, middle))
    expect(tabs, "a right swipe over the note's text left the note open (#36609)").to_be_hidden()
    expect_on_screen(chat_input(phone))


def test_the_note_menu_fits_the_screen(phone):
    new_note(phone)
    tap_on_screen(editor(phone))
    phone.keyboard.type("Something to keep")

    menu = open_note_menu(phone)
    for entry in ("Download", "Share", "Delete"):
        expect_on_screen(menu.get_by_role("menuitem", name=entry).first)


def test_the_download_choices_of_the_note_menu_fit_the_screen(phone):
    new_note(phone)
    tap_on_screen(editor(phone))
    phone.keyboard.type("Something to keep")
    download = open_note_menu(phone).get_by_role("menuitem", name="Download")
    expect_on_screen(download)

    # the click of a tap, without the emulated pointer leaving the trigger afterwards
    download.dispatch_event("click")

    choices = phone.get_by_role("menu").last.get_by_role("menuitem")
    expect(choices.first).to_be_visible()
    for index in range(choices.count()):
        expect_on_screen(
            choices.nth(index),
            "the Download choices open past the edge of the screen (open-webui/open-webui#32015)",
        )
