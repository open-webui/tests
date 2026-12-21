"""Journey: canvas drawing, comments, images, shared viewers, the New tab menu and the canvas list.

With Canvas on, New canvas opens an empty canvas in a tab; a sticky note placed on it is saved and
is still there when the canvas is opened again. A reader opening a canvas shared with them sees
what is on it, with navigation tools (Select, Hand, Zoom) but no drawing or editing tools, and
cannot edit, move or delete nodes. With Comments on, placing a positioned comment drops a pin on
the board whose thread a shared reader can open, reply to and see again after a reload. Uploading an
image onto a canvas via the File tool renders the image for both the owner and a shared read-only
viewer instead of a broken image. The chat view's New tab menu offers New Canvas only while Canvas
is on, and clicking it creates and opens an Untitled canvas tab. The list at Library > Canvases
sorts by title both ways, narrows to "Shared with you" with a chip that clears the filter, offers
Delete in the row menu only on rows the account owns while Pin to Sidebar stays available on shared
rows, and opens a clicked canvas in a tab beside the list. The canvas page's "Read only" label is
only shown when a canvas opens outside a tab, which the desktop never does, so the reader is
checked by the missing editing tools and read-only behaviour instead. Twin of
integration/canvases/test_canvases.py.

Discriminates: passes on dev 324f48b25. In backend copies of dev 5168c0b61: dropping `position` in
`create_comment` turns the positioned-comment test red (no pin appears on the canvas); removing the
`canvas_id` file-access check in `has_access_to_file` turns the shared-image test red (the reader
sees "Not available" instead of the image); reporting `enable_canvas: False` in `/api/config` turns
the New tab menu test red (New Canvas never appears).
"""

from __future__ import annotations

import io
import re
import time
import uuid

import pytest
from PIL import Image
from playwright.sync_api import Locator, Page, expect

from harness.access import grant
from harness.actors import Actor
from harness.canvases import (
    CANVASES,
    LiveCanvas,
    create_canvas,
    node_texts,
    stored_elements,
    switch_canvas,
    wait_until_stored,
)
from harness.comments import thread as comment_thread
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

    expect(page.get_by_role("button", name="Zoom in", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Select", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Hand", exact=True)).to_be_visible()
    note = page.get_by_text(text, exact=True)
    expect(note).to_be_visible()
    for tool in (
        "Text",
        "Sticky note",
        "Shapes",
        "Pens",
        "File",
        "Artifact",
        "Color",
        "Pen width",
        "Dashed",
        "Undo",
        "Redo",
    ):
        expect(
            page.get_by_role("button", name=tool, exact=True),
            f"shared read-only canvas offered {tool}",
        ).to_have_count(0)

    note.dblclick()
    expect(
        page.locator(".svelte-flow__node textarea"),
        "shared read-only viewer could open a sticky note for editing",
    ).to_have_count(0)

    note.click()
    page.keyboard.press("Delete")
    page.keyboard.press("Backspace")
    expect(note, "shared read-only viewer deleted the sticky note").to_be_visible()

    before_box = note.bounding_box()
    assert before_box is not None, "the shared sticky note has no bounding box"
    center_x = before_box["x"] + before_box["width"] / 2
    center_y = before_box["y"] + before_box["height"] / 2
    page.mouse.move(center_x, center_y)
    page.mouse.down()
    page.mouse.move(center_x + 120, center_y + 80, steps=5)
    page.mouse.up()
    after_box = note.bounding_box()
    assert after_box is not None and (
        abs(after_box["x"] - before_box["x"]) < 2 and abs(after_box["y"] - before_box["y"]) < 2
    ), f"shared read-only viewer moved the sticky note from {before_box} to {after_box}"

    stored = stored_elements(owner, canvas["id"])
    assert text in node_texts(stored), (
        f"shared read-only actions changed the stored canvas: {stored}"
    )
    assert (stored["nodes"]["note"]["x"], stored["nodes"]["note"]["y"]) == (0, 0), (
        f"shared read-only drag moved the stored note: {stored['nodes']['note']}"
    )


def _rows(page: Page):
    return page.get_by_role("main").get_by_role("listitem")


def _row(page: Page, title: str):
    return _rows(page).filter(has=page.get_by_role("link", name=title, exact=True))


def _open_row_menu(page: Page, title: str) -> Locator:
    row = _row(page, title)
    more = row.get_by_role("button", name="More", exact=True)
    row.hover()
    expect(more).to_be_visible()
    more.click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Pin to Sidebar", exact=True)).to_be_visible()
    return menu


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

    owned_menu = _open_row_menu(page, titles["Alpha"])
    expect(
        owned_menu.get_by_role("menuitem", name="Delete", exact=True),
        "owned canvas row menu did not offer Delete",
    ).to_be_visible()
    page.keyboard.press("Escape")
    expect(owned_menu).to_have_count(0)

    shared_menu = _open_row_menu(page, titles["Bravo"])
    expect(
        shared_menu.get_by_role("menuitem", name="Delete", exact=True),
        "shared read-only canvas row menu offered Delete",
    ).to_have_count(0)
    page.keyboard.press("Escape")
    expect(shared_menu).to_have_count(0)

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


def _submit_comment(page: Page, box: Locator, text: str, path_fragment: str) -> None:
    """Type `text` into a canvas comment composer and wait for the server to store it."""
    box.click()
    expect(box).to_be_focused()
    box.press_sequentially(text)
    with page.expect_response(
        lambda response: path_fragment in response.url and response.request.method == "POST"
    ) as saving:
        box.press("Enter")
    assert saving.value.ok, f"saving the canvas comment answered {saving.value.status}"


def test_a_positioned_canvas_comment_can_be_viewed_and_replied_to(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    switch_canvas(admin, True, ENABLE_COMMENTS=True)
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    comment_text = f"Check this branch {tag}."
    reply_text = f"Looks clear now {tag}."
    canvas = create_canvas(owner, f"Review board {tag}")
    _share_for_reading(owner, canvas["id"], reader)

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    comment_tool = owner_page.get_by_role("button", name="Comment", exact=True)
    expect(comment_tool).to_be_visible()
    comment_tool.click()
    expect(comment_tool).to_have_attribute("aria-pressed", "true")

    board = owner_page.locator(".svelte-flow").bounding_box()
    assert board is not None, "the canvas board did not render"
    owner_page.mouse.click(board["x"] + board["width"] / 2, board["y"] + board["height"] / 2)
    owner_dialog = owner_page.get_by_role("dialog", name="Comments", exact=True)
    expect(owner_dialog).to_be_visible()
    _submit_comment(
        owner_page,
        owner_dialog.locator('[contenteditable="true"]'),
        comment_text,
        "/api/v1/comments",
    )
    expect(owner_dialog).to_be_hidden()

    pin_label = f"Comment: {owner.name}"
    expect(owner_page.get_by_role("button", name=pin_label, exact=True)).to_be_visible()
    listed = comment_thread(owner, "canvas", canvas["id"])
    assert listed.status_code == 200, listed.text
    items = listed.json()["items"]
    assert len(items) == 1 and items[0]["content"] == comment_text, (
        f"the positioned comment was stored as {items!r}"
    )
    position = (items[0].get("meta") or {}).get("position")
    assert isinstance(position, dict) and {"x", "y"} <= set(position), (
        f"the canvas comment lost its position: {items[0]!r}"
    )

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    expect(reader_page.get_by_role("button", name="Zoom in")).to_be_visible()
    reader_pin = reader_page.get_by_role("button", name=pin_label, exact=True)
    expect(reader_pin, "the shared reader did not see the positioned comment pin").to_be_visible()
    reader_pin.click()
    expect(reader_pin).to_have_attribute("aria-expanded", "true")
    reader_dialog = reader_page.get_by_role("dialog", name="Comments", exact=True)
    expect(reader_dialog).to_be_visible()
    expect(reader_dialog.get_by_text(comment_text, exact=True)).to_be_visible()

    _submit_comment(
        reader_page,
        reader_dialog.locator('[contenteditable="true"]'),
        reply_text,
        f"/api/v1/comments/{items[0]['id']}/replies",
    )
    expect(
        reader_dialog.get_by_text(reply_text, exact=True),
        "the reply did not appear in the canvas comment thread",
    ).to_be_visible()

    reader_page.reload()
    reader_pin = reader_page.get_by_role("button", name=pin_label, exact=True)
    expect(reader_pin).to_be_visible()
    reader_pin.click()
    reader_dialog = reader_page.get_by_role("dialog", name="Comments", exact=True)
    expect(reader_dialog.get_by_text(comment_text, exact=True)).to_be_visible()
    expect(
        reader_dialog.get_by_text(reply_text, exact=True),
        "the reply was lost after reloading the canvas",
    ).to_be_visible()


def _sample_png(width: int = 160, height: int = 120) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (36, 124, 188)).save(buffer, format="PNG")
    return buffer.getvalue()


def _expect_rendered_image(page: Page, filename: str, width: int, height: int) -> None:
    board = page.locator(".svelte-flow__node")
    expect(board.get_by_text("Not available", exact=True)).to_have_count(0)
    image = board.get_by_role("img", name=filename, exact=True)
    expect(image, f"the uploaded canvas image {filename} is not visible").to_be_visible()
    expect(image, f"the canvas image {filename} did not finish loading").to_have_js_property(
        "complete", True
    )
    expect(image, f"the canvas image {filename} rendered broken").to_have_js_property(
        "naturalWidth", width
    )
    expect(image, f"the canvas image {filename} rendered with wrong height").to_have_js_property(
        "naturalHeight", height
    )


def test_an_uploaded_canvas_image_renders_for_a_shared_reader(page_for, make_user, canvas_on):
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    filename = f"diagram-{tag}.png"
    canvas = create_canvas(owner, f"Sketch {tag}")
    _share_for_reading(owner, canvas["id"], reader)

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    file_button = owner_page.get_by_role("button", name="File", exact=True)
    expect(file_button).to_be_visible()
    with owner_page.expect_file_chooser() as chooser:
        file_button.click()
    chooser.value.set_files(
        {"name": filename, "mimeType": "image/png", "buffer": _sample_png(160, 120)}
    )
    _expect_rendered_image(owner_page, filename, 160, 120)

    stored = wait_until_stored(
        owner,
        canvas["id"],
        lambda elements: any(
            node.get("type") == "file" and node.get("label") == filename
            for node in elements["nodes"].values()
        ),
    )
    file_nodes = [
        node
        for node in stored["nodes"].values()
        if node.get("type") == "file" and node.get("label") == filename
    ]
    assert len(file_nodes) == 1 and file_nodes[0].get("file"), (
        f"the uploaded image node was not saved on the canvas: {stored}"
    )

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    expect(reader_page.get_by_role("button", name="Zoom in")).to_be_visible()
    expect(reader_page.get_by_role("button", name="File", exact=True)).to_have_count(0)
    _expect_rendered_image(reader_page, filename, 160, 120)


def test_new_canvas_in_the_tabs_menu_opens_a_saved_canvas_when_enabled(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    owner = make_user()

    switch_canvas(admin, False)
    page = page_for(owner)
    page.get_by_role("button", name="New tab", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name=re.compile(r"^New Chat\b"))).to_be_visible()
    expect(menu.get_by_role("menuitem", name=re.compile(r"^New Canvas\b"))).to_have_count(0)
    page.keyboard.press("Escape")

    switch_canvas(admin, True)
    page.reload()
    page.get_by_role("button", name="New tab", exact=True).click()
    menu = page.get_by_role("menu")
    new_canvas = menu.get_by_role("menuitem", name=re.compile(r"^New Canvas\b"))
    expect(new_canvas, "New Canvas is missing from the New tab menu with Canvas on").to_be_visible()
    new_canvas.click()

    tab = page.get_by_role("tab", name="Untitled canvas", exact=True)
    expect(tab, "clicking New Canvas did not open an Untitled canvas tab").to_have_attribute(
        "aria-selected", "true"
    )
    panel = page.get_by_role("tabpanel", name="Untitled canvas", exact=True)
    expect(panel.get_by_role("button", name="Sticky note")).to_be_visible()
    expect(panel.get_by_role("button", name="Zoom in")).to_be_visible()
    assert _only_canvas_id(owner), "New Canvas from the New tab menu did not create a canvas"
