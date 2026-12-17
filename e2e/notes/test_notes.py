"""Journey: a note is created, written in, still there after a reload, and deleted.

A fresh account creates a note from the Notes page, gives it a title and types into the editor.
The editor sends what is typed over the note's live document and the server stores it half a
second later, so the test waits for the stored note before reloading. The reloaded editor shows
the title and the text, and its Back button returns to the notes list (the Library's
/library/notes since 8a0ea3d55), where a note deleted from the list is gone after a reload too.

The writing test is red with Redis (`OWUI_TEST_REDIS=1`) on dev 0f5a58f5f: the server handles the
editor's live updates concurrently, so an update that arrives early can cancel the save of a later
one and store its older text last, and the note keeps missing the last characters typed
(open-webui/open-webui#31585, fix PR #31596 open).

A new note shows its cursor before its live document has loaded, and the editor drops every key
typed until it has. On a slow connection that is the first letters of whatever a person types at
once (open-webui/open-webui#36646). The quick typing test opens the page with its live connection
0.4 s late each way and types the moment the cursor shows.

Discriminates: passes on dev ac00d40e3; in a backend copy, with the live document's save handler
not writing the note the wait for the stored text times out, and with
`DELETE /api/v1/notes/{id}/delete` answering true without deleting the note stays in the list.
The Back button step passes on dev 035630ec0 and fails in its build patched by hand so that
Back goes home. The quick typing test fails on the dev 49a364ecf build, where the note keeps only
"and rye bread" or "lk and rye bread" (#36646), and passes on that build with the fix patched in
by hand.
"""

from __future__ import annotations

import re
import time

import pytest
from playwright.sync_api import Page, expect

from utils.notes_page import create_note, note_row, open_row_menu
from utils.slow_socket import SLOW_SOCKET

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TITLE = "Grocery list"
TEXT = "buy oat milk and rye bread"
# a person's typing pace
TYPING_DELAY_MS = 100


def _wait_until_stored(author, note_id: str, text: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    stored = ""
    with author.client() as client:
        while time.monotonic() < deadline:
            note = client.get(f"/api/v1/notes/{note_id}").json()
            stored = str((note.get("data") or {}).get("content"))
            if text in stored:
                return
            time.sleep(0.2)
    raise AssertionError(f"the note never stored {text!r}; it holds {stored}")


def _note_card(page: Page, title: str):
    return note_row(page, title)


def test_a_written_note_survives_a_reload_and_a_deleted_one_is_gone(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = create_note(page)

    editor_page = page.get_by_role("main")
    editor_page.get_by_role("textbox", name="Title").fill(TITLE)
    editor_page.get_by_label("Write something...").click()
    page.keyboard.type(TEXT)
    _wait_until_stored(author, note_id, TEXT)

    page.reload()
    expect(editor_page.get_by_role("textbox", name="Title")).to_have_value(TITLE)
    expect(editor_page.get_by_label("Write something...")).to_have_text(TEXT)

    # the notes list is the Library's since 8a0ea3d55, and the note's Back button leads there
    page.get_by_role("main").get_by_role("button", name="Back", exact=True).click()
    expect(page).to_have_url(re.compile(r"^[a-z]+://[^/]+/library/notes$"))
    # wait for the Notes tab to hide the Home tab's Activity list before matching a row
    expect(
        page.get_by_role("main").get_by_role("button", name="New Note", exact=True)
    ).to_be_visible()
    card = _note_card(page, TITLE)
    open_row_menu(page, card).get_by_role("menuitem", name="Delete").click()
    page.get_by_role("dialog", name="Delete note?").get_by_role("button", name="Confirm").click()
    expect(card).to_have_count(0)

    page.reload()
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()
    expect(card).to_have_count(0)


@pytest.mark.regression
def test_a_new_note_keeps_what_is_typed_as_soon_as_its_cursor_shows(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes", init_script=SLOW_SOCKET)
    note_id = create_note(page)
    expect(page.get_by_role("main").get_by_label("Write something...")).to_be_focused()
    page.keyboard.type(TEXT, delay=TYPING_DELAY_MS)
    _wait_until_stored(author, note_id, "bread")

    with author.client() as client:
        stored = client.get(f"/api/v1/notes/{note_id}").json()["data"]["content"]["md"]
    assert stored.strip() == TEXT, (
        f"the new note kept {stored!r} of {TEXT!r}, typed the moment its cursor showed "
        "(open-webui/open-webui#36646)"
    )
