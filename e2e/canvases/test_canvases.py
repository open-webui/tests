"""Journey: drawing on a new canvas, a reader opening a shared one, and the canvas list.

With Canvas on, New canvas opens an empty canvas in a tab; a sticky note placed on it is saved and
is still there when the canvas is opened again. A reader opening a canvas shared with them sees
what is on it, with no drawing tools. The list at Library > Canvases sorts by title both ways,
narrows to "Shared with you" with a chip that clears the filter, offers More only on rows the
account owns, and opens a clicked canvas in a tab beside the list. The canvas page's "Read only"
label is only shown when a canvas opens outside a tab, which the desktop never does, so the reader
is checked by the missing tools instead. Twin of integration/canvases/test_canvases.py.

Known bugs (dev bff833f38, build 035630ec0):
- Over plain HTTP from another machine nothing can be placed on a canvas: picking a tool and
  clicking the board adds nothing, because new elements get their ids from a browser API that only
  exists on HTTPS or localhost (since 4095e2172):
  `test_a_note_on_a_new_canvas_is_still_there_when_the_canvas_is_opened_again`.
- A reader opening a shared canvas that nobody else has open sees an empty board: the page loads
  the saved drawing through a live edit, which the server refuses from a reader
  (`test_a_reader_sees_what_is_on_a_shared_canvas_without_the_drawing_tools`, since 4095e2172).

Discriminates: the note test passes in a secure browser context; letting the server take a
reader's first load of the canvas in a backend copy turns the reader test green. The list test
passes on build 035630ec0, before the list's Grid layout of 30bbeafd0.
"""

from __future__ import annotations

import time
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness.access import grant
from harness.actors import Actor
from harness.canvases import (
    CANVASES,
    LiveCanvas,
    create_canvas,
    node_texts,
    switch_canvas,
    wait_until_stored,
)
from harness.socket_client import connected
from utils.filter_menu import choose_filter

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def canvas_on(admin, preserve):
    preserve("admin_config")
    switch_canvas(admin, True)


def _only_canvas_id(owner: Actor, timeout: float = 15.0) -> str:
    """The id of the one canvas a fresh account made, once the server has it."""
    deadline = time.monotonic() + timeout
    while True:
        with owner.client() as client:
            listed = client.get(f"{CANVASES}/search")
        assert listed.status_code == 200, listed.text
        items = listed.json()["items"]
        if items or time.monotonic() > deadline:
            break
        time.sleep(0.2)
    assert len(items) == 1, f"New canvas made {len(items)} canvases: {items}"
    return items[0]["id"]


def _place_sticky_note(page: Page, text: str) -> None:
    """Pick Sticky note in the toolbar, click the middle of the board and write `text` on it."""
    sticky = page.get_by_role("button", name="Sticky note")
    sticky.click()
    expect(sticky).to_have_attribute("aria-pressed", "true")
    board = page.locator(".svelte-flow").bounding_box()
    page.mouse.click(board["x"] + board["width"] / 2, board["y"] + board["height"] / 2)
    note = page.locator(".svelte-flow__node textarea")
    expect(note).to_be_focused()
    page.keyboard.type(text)
    page.keyboard.press("Enter")


def test_a_note_on_a_new_canvas_is_still_there_when_the_canvas_is_opened_again(
    page_for, make_user, canvas_on
):
    """open-webui/open-webui#36389: over plain HTTP the Sticky note tool placed nothing."""
    owner = make_user()
    text = f"Ship it {uuid.uuid4().hex[:6]}"
    page = page_for(owner, path="/canvases")

    page.get_by_role("button", name="New canvas").click()
    expect(page.get_by_role("button", name="Sticky note")).to_be_visible()
    canvas_id = _only_canvas_id(owner)
    _place_sticky_note(page, text)
    expect(page.get_by_text(text, exact=True)).to_be_visible()
    stored = wait_until_stored(owner, canvas_id, lambda elements: text in node_texts(elements))
    assert text in node_texts(stored), f"the canvas was saved without the note: {stored}"

    page.goto(f"/canvases/{canvas_id}")
    expect(page.get_by_text(text, exact=True)).to_be_visible()


def test_a_reader_sees_what_is_on_a_shared_canvas_without_the_drawing_tools(
    page_for, make_user, canvas_on
):
    """open-webui/open-webui#36390: the reader saw an empty canvas."""
    owner, reader = make_user(), make_user()
    text = f"Read me {uuid.uuid4().hex[:6]}"
    canvas = create_canvas(owner)
    with connected(owner) as tab:
        owners_page = LiveCanvas(tab, canvas["id"])
        owners_page.open()
        owners_page.put(
            "nodes", "note", {"type": "text", "shape": "sticky", "text": text, "x": 0, "y": 0}
        )
        wait_until_stored(owner, canvas["id"], lambda elements: text in node_texts(elements))
    with owner.client() as client:
        shared = client.post(
            f"{CANVASES}/{canvas['id']}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
    assert shared.status_code == 200, shared.text

    page = page_for(reader, path=f"/canvases/{canvas['id']}")

    expect(page.get_by_role("button", name="Zoom in")).to_be_visible()
    expect(page.get_by_text(text, exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Select")).to_have_count(0)
    expect(page.get_by_role("button", name="Sticky note")).to_have_count(0)


def _rows(page: Page):
    return page.get_by_role("main").get_by_role("listitem")


def _row(page: Page, title: str):
    return _rows(page).filter(has=page.get_by_role("link", name=title, exact=True))


def _share_for_reading(owner: Actor, canvas_id: str, reader: Actor) -> None:
    with owner.client() as client:
        shared = client.post(
            f"{CANVASES}/{canvas_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
    assert shared.status_code == 200, shared.text


def test_the_canvas_list_filters_sorts_and_opens_a_canvas_in_a_tab_beside_it(
    page_for, make_user, canvas_on
):
    me, other = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    titles = {name: f"{name} {tag}" for name in ("Alpha", "Bravo", "Charlie")}
    create_canvas(me, titles["Charlie"])
    create_canvas(me, titles["Alpha"])
    shared = create_canvas(other, titles["Bravo"])
    _share_for_reading(other, shared["id"], me)
    page = page_for(me, path="/library/canvases")
    list_area = page.get_by_role("main")
    expect(_rows(page)).to_have_count(3)

    page.get_by_role("button", name="Title", exact=True).click()
    expect(_rows(page).get_by_role("link")).to_have_text(
        [titles["Alpha"], titles["Bravo"], titles["Charlie"]]
    )
    page.get_by_role("button", name="Title", exact=True).click()
    expect(_rows(page).get_by_role("link")).to_have_text(
        [titles["Charlie"], titles["Bravo"], titles["Alpha"]]
    )

    choose_filter(list_area, "Show", "Shared with you")
    expect(_rows(page).get_by_role("link")).to_have_text([titles["Bravo"]])
    expect(list_area.get_by_text("Shared with you", exact=True)).to_be_visible()
    list_area.get_by_role("button", name="Remove filter").click()
    expect(_rows(page)).to_have_count(3)

    _row(page, titles["Alpha"]).hover()
    expect(_row(page, titles["Alpha"]).get_by_role("button", name="More")).to_be_visible()
    _row(page, titles["Bravo"]).hover()
    expect(_row(page, titles["Bravo"]).get_by_role("button", name="More")).to_have_count(0)

    _row(page, titles["Bravo"]).get_by_role("link", name=titles["Bravo"], exact=True).click()
    tab = page.get_by_role("tab", name=titles["Bravo"])
    expect(tab).to_have_attribute("aria-selected", "true")
    expect(
        page.get_by_role("tabpanel", name=titles["Bravo"]).get_by_role("button", name="Zoom in")
    ).to_be_visible()
    list_tab = page.get_by_role("tab", name="Canvas", exact=True)
    list_tab.click()
    expect(list_tab).to_have_attribute("aria-selected", "true")
    expect(_rows(page)).to_have_count(3)
