"""The chat of an open note: its message box, found the way a person sees it.

Since dev da850248d a note opens as a tab next to the chat tab, whose own message box stays in
the page unseen, so the note chat's box is found by its name among the boxes that show. Since dev
f80331e08 the box floats at the bottom of every open note, with no Chat button to open it, under
an Expand button that grows the conversation above it; sending a message expands it too.
Since dev 6db63cddb the note records audio from the box's + menu (More), where Capture opens
Record and Capture Audio; in a note the recording goes into the note.
Since dev 4799c6ccc the Expand button is named by the chat title it shows, then Expand.
Since dev 2730fe125 the box folds to a Chat pill at the bottom of the note until hovered or
focused.
"""

from __future__ import annotations

import re
import time

from playwright.sync_api import Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from utils.chat_ui import REPLY_TIMEOUT_MS


def note_chat_pill(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("button", name="Chat", exact=True)


def open_note_chat(page: Page) -> Locator:
    """Unfold the open note's chat from its pill if folded, and return its message box."""
    box = note_chat_input(page)
    pill = note_chat_pill(page)
    expect(pill.or_(box)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    hovered = False
    if pill.is_visible():
        hovered = True
        # Hovering while the note's chat is still loading can leave the pointer above the
        # shorter wrapper once the pill unmounts, refolding it; re-hover until the box shows.
        deadline = time.monotonic() + REPLY_TIMEOUT_MS / 1000
        while not box.is_visible() and time.monotonic() < deadline:
            try:
                if pill.is_visible():
                    pill.hover(timeout=500)
                box.wait_for(state="visible", timeout=500)
            except PlaywrightTimeoutError:
                pass
    expect(box).to_be_visible(timeout=1_000 if hovered else REPLY_TIMEOUT_MS)
    box.focus()
    return box


def expand_note_chat(page: Page) -> Locator:
    """Grow the note chat with its Expand button, which shows its suggested prompts; its box."""
    box = open_note_chat(page)
    expand = note_chat_expand(page)
    expect(expand).to_have_attribute("aria-expanded", "false")
    expand.click()
    expect(
        page.get_by_role("main").get_by_role("button", name="Collapse", exact=True)
    ).to_be_visible()
    return box


def note_chat_expand(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("button", name=re.compile(r"\bExpand$"))


def note_chat_input(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("textbox", name="Send a Message", exact=True)


def open_capture_menu(page: Page) -> Locator:
    """Open Capture in the note chat's + menu; the menu listing Record and Capture Audio."""
    open_note_chat(page)
    message_box = page.get_by_role("textbox", name="Send a Message", exact=True)
    composer = page.get_by_role("main").locator("form").filter(has=message_box)
    composer.get_by_role("button", name="More", exact=True).click()
    menu = page.get_by_role("menu")
    menu.get_by_role("menuitem", name="Capture", exact=True).click()
    expect(menu.get_by_role("menuitem", name="Record", exact=True)).to_be_visible()
    return menu


def send_in_note_chat(page: Page, text: str) -> None:
    box = note_chat_input(page)
    expect(box).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    box.click()
    page.keyboard.type(text)
    page.keyboard.press("Enter")
