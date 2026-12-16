"""Journey: the Notes page, where a user imports notes, switches layouts and filters the list.

Import txt/md in the Actions menu (in the New Note menu before dev 71dae0210) makes one note per
file, titled after the file name and holding its text, and a Markdown file dropped onto the list
does the same; any other kind of file is refused. The list switches between List and Grid in
Display options, and the choice survives a reload; a note opens from either layout. The All,
Created by you and Shared with you filters, with Write or Read Only under Access in the same Filter
menu, keep the notes the account owns or was given at that level, and the choice survives a reload
too. The Title column sorts the list both ways, holding Shift turns every note's menu into a delete
button that deletes at once, and Create a new note in the global search opens a note holding what
was typed there, once the confirm dialog it shows is accepted (since 0ffd86967).

Discriminates: passes on dev 176d31d1d; in a frontend copy, each test fails when its behaviour
is cut: the import storing notes without their text (both import tests), the file type check
dropped, the grid card showing no text, the grid title and the list row opening the Notes page,
the list asked for with no view option or access level, the Title column not sorting, the Shift
delete button asking for a confirmation and the search action dropping the typed text (the last
checked again on dev 22102e4a2).

A note unpinned with the X on its entry in the sidebar's Pinned section (the sidebar's Notes
section before dev e33dd03db) still offered Unpin in its menu on the Notes page, in either layout,
until a reload: the list kept the pinned state it was loaded with (open-webui/open-webui#32707,
issue #32706, fix 6a7205e96). The pinning test fails in the pre-fix build of the 0.12.4 changes,
which has that commit reverted.

Holding Shift did nothing once a button on the page had been clicked, for example after switching
to Grid, since the keyboard-focus check added in #33676 also matched a mouse-clicked button the
moment Shift was pressed (open-webui/open-webui#33714). The Grid case of the Shift delete test
fails on dev 623257af7. A keyboard user who Tabbed onto a note's menu still keeps it while holding
Shift (#33676), on dev 623257af7 and with the fix.

Create a new note in the global search, chosen on the Notes page, left the page on a Loading
spinner and never showed the confirm dialog, since pages opened as tabs read their address only
when they first appear (open-webui/open-webui#34241, fix PR open-webui/open-webui#34242, branch
fix/page-to-page-navigation). The search test fails on dev 2547992b8 and passes with 7d43b9863.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from harness import slow_machine
from harness.access import grant
from harness.actors import Actor
from utils.notes_page import (
    choose,
    expect_chosen,
    note_row,
    note_rows,
    open_header_menu,
)
from utils.search_dialog import open_actions, open_search_from_sidebar, search

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

NOTE_URL = re.compile(r"/notes/[0-9a-f-]+$")

DROP_FILE = """([selector, name, type, text]) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([text], name, { type }));
    const target = document.querySelector(selector);
    target.dispatchEvent(new DragEvent('dragover', { dataTransfer: transfer, bubbles: true }));
    target.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer, bubbles: true }));
}"""


def _unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:6]}"


def _create_note(owner: Actor, title: str, markdown: str, grants: list[dict] | None = None) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": title,
                "data": {"content": {"md": markdown}},
                "access_grants": grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _stored_notes(owner: Actor) -> dict[str, str]:
    """`{title: markdown}` of the notes the account owns."""
    with owner.client() as client:
        listed = client.get("/api/v1/notes/")
        listed.raise_for_status()
        stored = {}
        for note in listed.json():
            fetched = client.get(f"/api/v1/notes/{note['id']}")
            fetched.raise_for_status()
            full = fetched.json()
            stored[full["title"]] = full["data"]["content"]["md"]
    return stored


def _list_row(page: Page, title: str) -> Locator:
    return note_row(page, title)


def _grid_title(page: Page, title: str) -> Locator:
    return page.get_by_role("tabpanel").get_by_role("link", name=title, exact=True)


def _open_notes_page(page_for, actor: Actor, title: str) -> Page:
    page = page_for(actor, path="/notes")
    expect(page.get_by_role("tabpanel").get_by_text(title).first).to_be_visible()
    return page


# ---------------------------------------------------------------- import


def test_importing_txt_and_md_files_makes_a_note_of_each(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()

    menu = open_header_menu(page, "Actions")
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Import txt/md").click()
    chooser.value.set_files(
        [
            {"name": "Packing.txt", "mimeType": "text/plain", "buffer": b"tent and stove"},
            {"name": "Route.md", "mimeType": "text/markdown", "buffer": b"# Day one\n\n- ridge"},
        ]
    )

    expect(page.get_by_text("Imported notes successfully")).to_be_visible()
    expect(_list_row(page, "Packing")).to_have_count(1)
    expect(_list_row(page, "Route")).to_have_count(1)
    assert _stored_notes(author) == {"Packing": "tent and stove", "Route": "# Day one\n\n- ridge"}

    _list_row(page, "Route").click()
    editor = page.get_by_role("main").get_by_label("Write something...")
    expect(editor.get_by_role("heading", name="Day one")).to_be_visible()
    expect(editor.get_by_role("listitem")).to_contain_text("ridge")


def test_a_markdown_file_dropped_on_the_list_becomes_a_note(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()

    page.evaluate(DROP_FILE, ["#notes-container", "Recipes.md", "text/markdown", "leek soup"])

    expect(_list_row(page, "Recipes")).to_have_count(1)
    assert _stored_notes(author) == {"Recipes": "leek soup"}


def test_a_file_that_is_not_text_is_refused(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()

    page.evaluate(DROP_FILE, ["#notes-container", "Scan.pdf", "application/pdf", "%PDF-1.4"])

    expect(page.get_by_text("Only txt and md files are allowed")).to_be_visible()
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()
    assert _stored_notes(author) == {}


# ---------------------------------------------------------------- layouts


def test_the_grid_layout_shows_the_notes_text_and_stays_after_a_reload(page_for, make_user):
    author = make_user()
    title = _unique("Birdwatch")
    _create_note(author, title, "two herons by the weir")
    page = _open_notes_page(page_for, author, title)
    notes = page.get_by_role("tabpanel")
    expect(notes.get_by_text("two herons by the weir")).to_have_count(0)

    choose(page, "Display options", "Grid")

    expect(_grid_title(page, title)).to_be_visible()
    expect(notes.get_by_text("two herons by the weir")).to_be_visible()
    page.reload()
    expect(notes.get_by_text("two herons by the weir")).to_be_visible()

    choose(page, "Display options", "List")

    expect(_list_row(page, title)).to_have_count(1)
    expect(notes.get_by_text("two herons by the weir")).to_have_count(0)


@pytest.mark.parametrize("layout", ["List", "Grid"])
def test_a_note_opens_from_the_list_in_either_layout(page_for, make_user, layout):
    author = make_user()
    title = _unique("Allotment")
    note_id = _create_note(author, title, "sow the broad beans")
    page = _open_notes_page(page_for, author, title)
    if layout == "Grid":
        choose(page, "Display options", "Grid")
        _grid_title(page, title).click()
    else:
        _list_row(page, title).click()

    expect(page).to_have_url(f"/notes/{note_id}")
    editor_page = page.get_by_role("main")
    expect(editor_page.get_by_role("textbox", name="Title")).to_have_value(title)
    expect(editor_page.get_by_label("Write something...")).to_have_text("sow the broad beans")


# ---------------------------------------------------------------- filters


@pytest.fixture
def shared_notes(make_user) -> tuple[Actor, dict[str, str]]:
    """An account with a note of its own, one shared with it to edit and one to read."""
    viewer, writer_owner, reader_owner = make_user(), make_user(), make_user()
    titles = {
        "own": _unique("My own"),
        "write": _unique("Shared to edit"),
        "read": _unique("Shared to read"),
    }
    _create_note(viewer, titles["own"], "mine")
    edit_grants = [grant("user", viewer.id, "read"), grant("user", viewer.id, "write")]
    _create_note(writer_owner, titles["write"], "ours", edit_grants)
    _create_note(reader_owner, titles["read"], "theirs", [grant("user", viewer.id, "read")])
    return viewer, titles


def _expect_listed(page: Page, titles: dict[str, str], *listed: str) -> None:
    for kind, title in titles.items():
        expect(_list_row(page, title)).to_have_count(1 if kind in listed else 0)


def test_all_lists_own_and_editable_notes_and_read_only_the_rest(page_for, shared_notes):
    viewer, titles = shared_notes
    page = _open_notes_page(page_for, viewer, titles["own"])

    _expect_listed(page, titles, "own", "write")
    choose(page, "Filter", "Read Only")
    _expect_listed(page, titles, "read")


def test_created_by_you_keeps_only_the_accounts_own_notes(page_for, shared_notes):
    viewer, titles = shared_notes
    page = _open_notes_page(page_for, viewer, titles["own"])

    choose(page, "Filter", "Created by you")

    _expect_listed(page, titles, "own")
    filters = open_header_menu(page, "Filter")
    expect(filters.get_by_role("menuitem", name=re.compile(r"^Show\b"))).to_contain_text(
        "Created by you"
    )
    expect(filters.get_by_role("menuitem", name=re.compile(r"^Access\b"))).to_have_count(0)


def test_shared_with_you_splits_notes_by_access_and_survives_a_reload(page_for, shared_notes):
    viewer, titles = shared_notes
    page = _open_notes_page(page_for, viewer, titles["own"])

    choose(page, "Filter", "Shared with you")
    _expect_listed(page, titles, "write")
    choose(page, "Filter", "Read Only")
    _expect_listed(page, titles, "read")

    page.reload()
    expect_chosen(page, "Filter", "Shared with you")
    _expect_listed(page, titles, "write")


# ---------------------------------------------------------------- sorting and quick delete


def test_the_title_column_sorts_the_list_both_ways(page_for, make_user):
    author = make_user()
    tag = uuid.uuid4().hex[:6]
    for fruit in ("Mango", "Zucchini", "Apple"):
        _create_note(author, f"{fruit} {tag}", fruit.lower())
    page = _open_notes_page(page_for, author, f"Apple {tag}")
    notes = page.get_by_role("tabpanel")
    rows = note_rows(page)
    newest_first = [f"Apple {tag}", f"Zucchini {tag}", f"Mango {tag}"]
    expect(rows).to_have_text([re.compile(title) for title in newest_first])

    notes.get_by_role("button", name="Title", exact=True).click()
    ascending = [f"Apple {tag}", f"Mango {tag}", f"Zucchini {tag}"]
    expect(rows).to_have_text([re.compile(title) for title in ascending])

    notes.get_by_role("button", name="Title", exact=True).click()
    expect(rows).to_have_text([re.compile(title) for title in reversed(ascending)])


@pytest.mark.parametrize("layout", ["List", "Grid"])
def test_holding_shift_deletes_a_note_at_once(page_for, make_user, layout):
    author = make_user()
    doomed, kept = _unique("Old draft"), _unique("Keeper")
    _create_note(author, kept, "keep this")
    # the newest note is listed first
    _create_note(author, doomed, "scrap this")
    page = _open_notes_page(page_for, author, doomed)
    if layout == "Grid":
        choose(page, "Display options", "Grid")
    notes = page.get_by_role("tabpanel")
    expect(notes.get_by_label("More")).to_have_count(2)

    page.keyboard.down("Shift")
    expect(notes.get_by_label("More")).to_have_count(0)
    notes.get_by_role("button", name="Delete").first.click()
    page.keyboard.up("Shift")

    expect(notes.get_by_text(doomed)).to_have_count(0)
    expect(notes.get_by_label("More")).to_have_count(1)
    assert list(_stored_notes(author)) == [kept]


def test_holding_shift_keeps_the_menu_a_keyboard_user_tabbed_onto(page_for, make_user):
    author = make_user()
    title = _unique("Tabbed")
    _create_note(author, title, "keep this")
    page = _open_notes_page(page_for, author, title)
    notes = page.get_by_role("tabpanel")
    menu = notes.get_by_label("More")
    expect(menu).to_have_count(1)

    for _ in range(40):
        if menu.evaluate("(button) => button === document.activeElement"):
            break
        page.keyboard.press("Tab")
    expect(menu).to_be_focused()
    page.keyboard.down("Shift")
    # the swap shows at once on Shift, so a short pause proves it stayed away
    page.wait_for_timeout(500)
    expect(menu).to_have_count(1)
    page.keyboard.up("Shift")

    # a mouse click on another button leaves no keyboard focus, so Shift swaps again
    notes.get_by_role("button", name="Title", exact=True).click()
    page.keyboard.down("Shift")
    expect(menu).to_have_count(0)
    expect(notes.get_by_role("button", name="Delete")).to_have_count(1)
    page.keyboard.up("Shift")


# ---------------------------------------------------------------- pinning


def _click_hover_button(target: Locator, button: Locator) -> None:
    """Hover `target` to reveal `button` and click it, re-hovering if the row shifts."""
    # a sidebar or collapsible transition can move the row from under the mouse, hiding the button
    for _ in range(3):
        target.hover()
        try:
            button.click(timeout=slow_machine.scaled(3_000))
            return
        except PlaywrightTimeoutError:
            continue
    target.hover()
    button.click()


def _pinned_note_entry(page: Page, title: str) -> Locator:
    """The note's entry in the sidebar's Pinned section, opening the sidebar if needed."""
    open_sidebar = page.get_by_role("button", name="Open Sidebar", exact=True)
    if open_sidebar.is_visible():
        open_sidebar.click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    section = sidebar.get_by_role("button", name="Pinned", exact=True)
    expect(section).to_be_visible()
    if section.get_attribute("aria-expanded") != "true":
        section.click()
    expect(section).to_have_attribute("aria-expanded", "true")
    return sidebar.locator("#sidebar-pinned-content").get_by_role("listitem").filter(has_text=title)


def _only_notes_menu(page: Page, title: str) -> Locator:
    """Open the menu of the one note the account has, in either layout."""
    notes = page.get_by_role("tabpanel")
    button = notes.get_by_label("More")
    expect(button).to_have_count(1)
    # the list shows the button only while the pointer is on the note
    _click_hover_button(notes.get_by_role("link", name=title), button)
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Delete")).to_be_visible()
    return menu


@pytest.mark.regression
@pytest.mark.parametrize("layout", ["List", "Grid"])
def test_a_note_unpinned_from_the_sidebar_offers_pin_again_in_the_list(page_for, make_user, layout):
    # open-webui/open-webui#32707 (issue #32706), fix 6a7205e96
    author = make_user()
    title = _unique("Moorings")
    note_id = _create_note(author, title, "berth four")
    with author.client() as client:
        pinned = client.post(f"/api/v1/notes/{note_id}/pin")
    assert pinned.status_code == 200, pinned.text
    page = _open_notes_page(page_for, author, title)
    if layout == "Grid":
        choose(page, "Display options", "Grid")
    menu = _only_notes_menu(page, title)
    expect(menu.get_by_role("menuitem", name="Unpin")).to_be_visible()
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)

    entry = _pinned_note_entry(page, title)
    _click_hover_button(entry, entry.get_by_role("button", name="Unpin"))
    expect(entry).to_have_count(0)
    with author.client() as client:
        remaining = client.get("/api/v1/notes/pinned")
        remaining.raise_for_status()
        assert remaining.json() == []

    menu = _only_notes_menu(page, title)
    expect(
        menu.get_by_role("menuitem", name="Pin to Sidebar"),
        "the list's menu still offers Unpin for a note unpinned from the sidebar (#32706)",
    ).to_be_visible()
    expect(menu.get_by_role("menuitem", name="Unpin")).to_have_count(0)


# ---------------------------------------------------------------- global search


def test_create_a_new_note_in_the_search_opens_a_note_with_the_typed_text(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    expect(page.get_by_role("main").get_by_text("No Notes")).to_be_visible()

    dialog = open_search_from_sidebar(page)
    search(dialog, "call the plumber")
    open_actions(dialog).get_by_role("button", name="Create a new note").click()
    confirm = page.get_by_role("dialog", name="Create a new note")
    expect(confirm).to_contain_text("call the plumber")
    confirm.get_by_role("button", name="Confirm").click()

    expect(page).to_have_url(NOTE_URL)
    editor = page.get_by_role("main").get_by_label("Write something...")
    expect(editor).to_have_text("call the plumber")
    stored = _stored_notes(author)
    assert list(stored.values()) == ["call the plumber"], stored
