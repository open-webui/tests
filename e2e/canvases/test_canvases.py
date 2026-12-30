"""Journey: canvas drawing, comments, files, live HTML, artifacts, linked files and the canvas list.

With Canvas on, New canvas opens an empty canvas in a tab; a sticky note placed on it is saved and
is still there when the canvas is opened again. A reader opening a canvas shared with them sees
what is on it, with navigation tools (Select, Hand, Zoom) but no drawing or editing tools, and
cannot edit, move or delete nodes. With Comments on, placing a positioned comment drops a pin on
the board whose thread a shared reader can open, reply to and see again after a reload. Uploading an
image onto a canvas via the File tool renders the image for both the owner and a shared read-only
viewer instead of a broken image. A live HTML node placed on a canvas renders its sandboxed HTML
content and inline scripts on the board for both the owner and a shared reader. With Artifacts on,
placing an artifact via the Artifact toolbar picker renders the live artifact on the board, updates
live when the artifact changes and switches to "Not available" for a shared viewer whose access is
removed. Uploading a Markdown file via the File tool renders its preview on the board, edits inline
with autosave and keeps the edit across a reload and for a shared reader. Placing a file from a
connected machine via the File menu shows the machine path tooltip ("Linked to <path>") only to its
owner while a shared viewer sees "Linked to a machine", and updates the canvas live when the file
changes on the machine. The chat view's New tab menu offers New Canvas only while Canvas is on, and
clicking it creates and opens an Untitled canvas tab. The list at Library > Canvases sorts by title
both ways, narrows to "Shared with you" with a chip that clears the filter, offers Delete in the
row menu only on rows the account owns while Pin to Sidebar stays available on shared rows, and
opens a clicked canvas in a tab beside the list. The canvas page's "Read only" label is only shown
when a canvas opens outside a tab, which the desktop never does, so the reader is checked by the
missing editing tools and read-only behaviour instead. Twin of
integration/canvases/test_canvases.py.

Discriminates: passes on dev 324f48b25. In backend copies of dev 5168c0b61: dropping `position` in
`create_comment` turns the positioned-comment test red (no pin appears on the canvas); removing the
`canvas_id` file-access check in `has_access_to_file` turns the shared-image test red (the reader
sees "Not available" instead of the image); reporting `enable_canvas: False` in `/api/config` turns
the New tab menu test red (New Canvas never appears). For the new canvas node tests on dev
324f48b25: live HTML pins `CanvasPage` sandboxed iframe rendering and script execution for owner
and shared reader; artifact ref pins the Artifact picker, `ArtifactFrame` rendering, live
`artifact:updated` refresh and `artifact:access:updated` revocation handling; Markdown preview pins
`CanvasFilePreview` rendering, inline `MarkdownFileEditor` autosave and reload persistence; machine
file link pins the `File` machine picker, `CanvasFileLink` owner-only path tooltip privacy and
`FileLinks` live change sync. Importing a JSON Canvas referencing files stored elsewhere on the
site (636d05a4cd, #37341) prompts with "Import files?", aborts on Cancel and copies the file onto
the canvas on Confirm; passes on dev 6d6b9a4720.
"""

from __future__ import annotations

import io
import json
import re
import time
import uuid

import pytest
from PIL import Image
from playwright.sync_api import FrameLocator, Locator, Page, expect

from harness.access import grant
from harness.actors import Actor
from harness.artifacts import create_artifact, share_artifact, update_artifact
from harness.backends import wait_until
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
from harness.listener import json_answer
from harness.socket_client import connected
from harness.terminal_files import HOME, MODIFIED, serving_files
from harness.terminal_server import TERMINAL_SERVERS_CONFIG, SessionEnded
from harness.tool_calls import run_tool
from utils.file_views import connect_for
from utils.filter_menu import choose_filter
from utils.tooltips import wake_tooltips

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


def _canvas_tool(actor: Actor, upstream, **arguments) -> dict:
    with actor.client() as client:
        return json.loads(run_tool(client, upstream, "manage_canvas", arguments))


def _expect_live_html_node(page: Page, title: str, heading: str, script_text: str) -> None:
    node = page.locator(".svelte-flow__node")
    expect(node.get_by_text(title, exact=True)).to_be_visible()
    iframe = node.locator(f'iframe[title="{title}"]')
    expect(iframe, f"the live HTML node {title} did not render an iframe").to_be_visible()
    expect(iframe, "the live HTML iframe lost its sandbox attribute").to_have_attribute(
        "sandbox", "allow-scripts"
    )
    frame = iframe.content_frame
    expect(
        frame.get_by_role("heading", name=heading, exact=True),
        f"the live HTML node {title} did not render its heading",
    ).to_be_visible()
    expect(
        frame.get_by_text(script_text, exact=True),
        f"the live HTML node {title} did not run its inline script",
    ).to_be_visible()
    expect(node.get_by_role("status")).to_have_count(0)


def test_a_live_html_node_renders_sandboxed_content_for_owner_and_shared_reader(
    page_for, make_user, upstream, canvas_on
):
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    title = f"Status Card {tag}"
    heading = f"Harbour Status {tag}"
    script_text = f"Live ready {tag}"
    html = (
        f"<!doctype html><html><body><h1>{heading}</h1>"
        f'<p id="live">Pending</p>'
        f"<script>document.getElementById('live').textContent = '{script_text}';</script>"
        "</body></html>"
    )
    canvas = create_canvas(owner, f"Live board {tag}")
    _share_for_reading(owner, canvas["id"], reader)

    added = _canvas_tool(
        owner,
        upstream,
        method="update",
        id=canvas["id"],
        operations=[
            {
                "action": "add_node",
                "node": {"id": "card", "type": "html", "label": title, "html": html},
            }
        ],
    )
    assert added.get("status") == "success", f"could not place live HTML node: {added}"
    stored = stored_elements(owner, canvas["id"])
    assert stored["nodes"]["card"].get("type") == "html", f"HTML node not stored: {stored}"

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    _expect_live_html_node(owner_page, title, heading, script_text)

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    expect(reader_page.get_by_role("button", name="Zoom in")).to_be_visible()
    expect(reader_page.get_by_role("button", name="File", exact=True)).to_have_count(0)
    _expect_live_html_node(reader_page, title, heading, script_text)


def _canvas_artifact_frame(page: Page, title: str) -> FrameLocator:
    node = page.locator(".svelte-flow__node")
    return node.frame_locator(f'iframe[title="{title}"]').frame_locator(f'iframe[title="{title}"]')


def test_an_artifact_on_a_canvas_updates_live_and_hides_when_access_is_removed(
    page_for, make_user, admin, preserve
):
    preserve("admin_config", "permissions")
    switch_canvas(admin, True, ENABLE_ARTIFACTS=True)
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions")
        assert permissions.status_code == 200, permissions.text
        updated = permissions.json()
        updated.setdefault("sharing", {})["artifacts"] = True
        saved = client.post("/api/v1/users/default/permissions", json=updated)
    assert saved.status_code == 200, saved.text

    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    title = f"Signal Board {tag}"
    v1_heading = f"Signal One {tag}"
    v2_heading = f"Signal Two {tag}"
    artifact = create_artifact(
        owner,
        title,
        {"index.html": f"<!doctype html><html><body><h1>{v1_heading}</h1></body></html>"},
    )
    artifact_id = artifact["id"]
    share_artifact(owner, artifact_id, [grant("user", reader.id, "read")])

    canvas = create_canvas(owner, f"Artifact board {tag}")
    _share_for_reading(owner, canvas["id"], reader)

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    owner_page.get_by_role("button", name="Artifact", exact=True).click()
    search = owner_page.get_by_placeholder("Search artifacts")
    expect(search).to_be_visible()
    search.fill(tag)
    choice = owner_page.get_by_role("menuitem", name=title, exact=True)
    expect(choice, f"artifact {title} did not appear in the canvas Artifact picker").to_be_visible()
    choice.click()

    owner_link = owner_page.locator(".svelte-flow__node").get_by_role(
        "link", name=title, exact=True
    )
    expect(owner_link).to_be_visible()
    expect(owner_link).to_have_attribute("href", f"/artifacts/{artifact_id}")
    expect(
        _canvas_artifact_frame(owner_page, title).get_by_role(
            "heading", name=v1_heading, exact=True
        )
    ).to_be_visible()

    stored = wait_until_stored(
        owner,
        canvas["id"],
        lambda elements: any(
            node.get("type") == "ref"
            and (node.get("ref") or {}).get("type") == "artifact"
            and (node.get("ref") or {}).get("id") == artifact_id
            for node in elements["nodes"].values()
        ),
    )
    assert any(
        (node.get("ref") or {}).get("id") == artifact_id for node in stored["nodes"].values()
    ), f"artifact ref node was not saved on the canvas: {stored}"

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    expect(
        _canvas_artifact_frame(reader_page, title).get_by_role(
            "heading", name=v1_heading, exact=True
        ),
        "shared reader did not see the live artifact on the canvas",
    ).to_be_visible()

    update_artifact(
        owner,
        artifact_id,
        artifact["version_id"],
        {"index.html": f"<!doctype html><html><body><h1>{v2_heading}</h1></body></html>"},
    )
    for label, page in (("owner", owner_page), ("reader", reader_page)):
        frame = _canvas_artifact_frame(page, title)
        expect(
            frame.get_by_role("heading", name=v2_heading, exact=True),
            f"{label}'s open canvas did not update live when the artifact changed",
        ).to_be_visible()
        expect(frame.get_by_role("heading", name=v1_heading, exact=True)).to_have_count(0)

    share_artifact(owner, artifact_id, [])
    reader_node = reader_page.locator(".svelte-flow__node")
    expect(
        reader_node.get_by_text("Not available", exact=True),
        "reader's open canvas did not mark the artifact unavailable after access was removed",
    ).to_be_visible()
    expect(reader_node.locator(f'iframe[title="{title}"]')).to_have_count(0)

    reader_page.reload()
    reloaded_node = reader_page.locator(".svelte-flow__node")
    expect(
        reloaded_node.get_by_text("Not available", exact=True),
        "revoked reader did not see Not available after reloading the canvas",
    ).to_be_visible()
    expect(reloaded_node.locator(f'iframe[title="{title}"]')).to_have_count(0)
    expect(
        _canvas_artifact_frame(owner_page, title).get_by_role(
            "heading", name=v2_heading, exact=True
        )
    ).to_be_visible()


def test_a_markdown_file_on_a_canvas_previews_edits_inline_and_persists_across_reload(
    page_for, make_user, canvas_on
):
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    filename = f"field-log-{tag}.md"
    heading = f"Field Log {tag}"
    initial_line = f"Initial line {tag}."
    edited_line = f"Autosaved edit {tag}"
    canvas = create_canvas(owner, f"Notes board {tag}")
    _share_for_reading(owner, canvas["id"], reader)

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    file_button = owner_page.get_by_role("button", name="File", exact=True)
    expect(file_button).to_be_visible()
    with owner_page.expect_file_chooser() as chooser:
        file_button.click()
    chooser.value.set_files(
        {
            "name": filename,
            "mimeType": "text/markdown",
            "buffer": f"# {heading}\n\n{initial_line}\n".encode(),
        }
    )

    node = owner_page.locator(".svelte-flow__node")
    expect(node.get_by_text(filename, exact=True)).to_be_visible()
    expect(node.get_by_role("heading", name=heading, exact=True)).to_be_visible()
    expect(node.get_by_text(initial_line, exact=True)).to_be_visible()
    expect(node.get_by_text("No preview available", exact=True)).to_have_count(0)
    expect(node.get_by_text("Not available", exact=True)).to_have_count(0)

    stored = wait_until_stored(
        owner,
        canvas["id"],
        lambda elements: any(
            item.get("type") == "file" and item.get("name") == filename
            for item in elements["nodes"].values()
        ),
    )
    node_id, file_node = next(
        (item_id, item)
        for item_id, item in stored["nodes"].items()
        if item.get("type") == "file" and item.get("name") == filename
    )
    initial_file_id = file_node["file"]

    # First click selects the live node so its inline Markdown editor becomes interactive.
    node.click()
    editor = node.locator('[contenteditable="true"]')
    expect(editor, "selecting the Markdown canvas node did not open inline editing").to_be_visible()
    expect(node.get_by_role("button", name="Edit", exact=True)).to_be_visible()
    editor.click()
    expect(editor).to_be_focused()
    # Let ProseMirror's 20ms focus timer finish before moving the caret.
    owner_page.evaluate("() => new Promise((resolve) => setTimeout(resolve, 25))")
    owner_page.keyboard.press("Control+End")
    # Wait for the frame that delivers selectionchange to ProseMirror before Enter.
    owner_page.evaluate(
        "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )
    owner_page.keyboard.press("Enter")
    owner_page.keyboard.insert_text(edited_line)
    expect(editor.get_by_text(edited_line, exact=True)).to_be_visible()

    updated = wait_until_stored(
        owner,
        canvas["id"],
        lambda elements: elements["nodes"].get(node_id, {}).get("file") != initial_file_id,
    )
    assert updated["nodes"][node_id]["file"] != initial_file_id, (
        "inline edit of the Markdown canvas file did not autosave"
    )

    owner_page.reload()
    reloaded = owner_page.locator(".svelte-flow__node")
    expect(reloaded.get_by_role("heading", name=heading, exact=True)).to_be_visible()
    expect(
        reloaded.get_by_text(edited_line, exact=True),
        "autosaved inline Markdown edit was lost after reload",
    ).to_be_visible()

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    reader_node = reader_page.locator(".svelte-flow__node")
    expect(reader_node.get_by_role("heading", name=heading, exact=True)).to_be_visible()
    expect(reader_node.get_by_text(edited_line, exact=True)).to_be_visible()
    expect(
        reader_node.get_by_role("button", name="Edit", exact=True),
        "shared read-only viewer was offered Edit on the Markdown canvas file",
    ).to_have_count(0)


def _hover_link_tooltip(page: Page, filename: str, expected: str) -> str:
    """Hover the machine-link icon beside `filename` and return the tooltip text shown."""
    header = page.locator(".svelte-flow__node").get_by_text(filename, exact=True)
    expect(header).to_be_visible()
    icon_wrapper = header.locator("div").first
    wake_tooltips(icon_wrapper)
    icon_wrapper.hover()
    tooltip = page.get_by_role("tooltip")
    expect(tooltip, f"no machine-link tooltip appeared for {filename}").to_be_visible()
    expect(tooltip).to_have_text(expected)
    text = tooltip.inner_text()
    page.mouse.move(0, 0)
    expect(tooltip).to_have_count(0)
    return text


def test_a_machine_linked_file_hides_its_path_from_viewers_and_syncs_changes(
    page_for, make_user, admin, preserve, canvas_on
):
    preserve(TERMINAL_SERVERS_CONFIG)
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    filename = f"brief-{tag}.txt"
    machine_name = f"Fieldbox {tag}"
    v1_text = f"Machine version one {tag}"
    v2_text = f"Machine version two {tag}"
    full_path = f"{HOME}/{filename}"

    with serving_files() as terminal:
        modified = {filename: MODIFIED}
        terminal.files[filename] = f"{v1_text}\n".encode()
        terminal.route(
            "GET", "/api/config", json_answer({"features": {"terminal": True, "events": True}})
        )

        def dynamic_listing(_request):
            entries = [
                {
                    "name": name,
                    "type": "file",
                    "size": len(content),
                    "modified": modified.get(name, MODIFIED),
                }
                for name, content in terminal.files.items()
            ]
            return json_answer({"dir": HOME, "entries": entries, "writable": True})

        terminal.route("GET", "/files/list", dynamic_listing)
        watching = []

        def watch(session) -> None:
            session.authenticated()
            session.receive()
            session.send(json.dumps({"type": "fs:ready", "path": HOME}))
            watching.append(session)

        terminal.script_sessions(watch, "/events")

        connect_for(admin, owner, terminal, name=machine_name)
        canvas = create_canvas(owner, f"Linked board {tag}")
        _share_for_reading(owner, canvas["id"], reader)

        owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
        owner_page.get_by_role("button", name="File", exact=True).click()
        file_menu = owner_page.get_by_role("menu")
        machine_choice = file_menu.get_by_role("menuitem", name=machine_name, exact=True)
        expect(
            machine_choice, f"connected machine {machine_name} missing from canvas File menu"
        ).to_be_visible()
        machine_choice.click()

        picker = owner_page.get_by_role("dialog", name=machine_name, exact=True)
        expect(picker).to_be_visible()
        file_entry = picker.get_by_text(filename, exact=True)
        expect(file_entry).to_be_visible()
        file_entry.click()
        expect(picker).to_be_hidden()

        owner_node = owner_page.locator(".svelte-flow__node")
        expect(owner_node.get_by_text(filename, exact=True)).to_be_visible()
        expect(owner_node).to_contain_text(v1_text)

        stored = wait_until_stored(
            owner,
            canvas["id"],
            lambda elements: any(
                item.get("type") == "file" and (item.get("source") or {}).get("path") == full_path
                for item in elements["nodes"].values()
            ),
        )
        node_id, linked_node = next(
            (item_id, item)
            for item_id, item in stored["nodes"].items()
            if (item.get("source") or {}).get("path") == full_path
        )
        initial_file_id = linked_node["file"]

        _hover_link_tooltip(owner_page, filename, f"Linked to {full_path}")

        reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
        reader_node = reader_page.locator(".svelte-flow__node")
        expect(reader_node.get_by_text(filename, exact=True)).to_be_visible()
        expect(reader_node).to_contain_text(v1_text)
        reader_tooltip = _hover_link_tooltip(reader_page, filename, "Linked to a machine")
        assert HOME not in reader_tooltip and filename not in reader_tooltip, (
            f"shared viewer's machine-link tooltip leaked the path: {reader_tooltip!r}"
        )

        assert wait_until(lambda: bool(watching), 10), (
            "owner's canvas never subscribed to live file events on the linked machine"
        )
        terminal.files[filename] = f"{v2_text}\n".encode()
        modified[filename] = MODIFIED + 60
        for session in list(watching):
            try:
                session.send(json.dumps({"type": "fs:change", "path": full_path}))
            except SessionEnded:
                pass

        synced = wait_until_stored(
            owner,
            canvas["id"],
            lambda elements: elements["nodes"].get(node_id, {}).get("file") != initial_file_id,
        )
        assert synced["nodes"][node_id]["file"] != initial_file_id, (
            "changing the linked file on the machine did not sync a new version to the canvas"
        )
        expect(
            owner_node,
            "owner's open canvas did not display the synced machine file update",
        ).to_contain_text(v2_text)
        expect(
            reader_node,
            "shared viewer's open canvas did not display the synced machine file update",
        ).to_contain_text(v2_text)


def _trigger_json_canvas_import(
    page: Page, canvas_title: str, filename: str, payload: dict
) -> None:
    """Open the canvas tab's More menu, pick Import JSON Canvas and feed `payload`."""
    expect(page.get_by_role("tab", name=canvas_title)).to_have_attribute("aria-selected", "true")
    more = page.get_by_role("main").get_by_role("button", name="More", exact=True)
    expect(more).to_be_visible()
    more.click()
    menu = page.get_by_role("menu")
    import_item = menu.get_by_role("menuitem", name="Import JSON Canvas", exact=True)
    expect(import_item).to_be_visible()
    with page.expect_file_chooser() as chooser:
        import_item.click()
    chooser.value.set_files(
        {
            "name": filename,
            "mimeType": "application/json",
            "buffer": json.dumps(payload).encode(),
        }
    )


def test_importing_a_canvas_with_site_files_asks_before_copying_them(
    page_for, make_user, canvas_on
):
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    site_filename = f"site-brief-{tag}.txt"
    site_content = f"Stored elsewhere on this site {tag}"
    imported_note = f"Imported note {tag}"
    plain_note = f"Plain note {tag}"

    with owner.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": (site_filename, site_content.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, uploaded.text
    site_file_id = uploaded.json()["id"]

    canvas_title = f"Import board {tag}"
    canvas = create_canvas(owner, canvas_title)
    _share_for_reading(owner, canvas["id"], reader)

    site_canvas_payload = {
        "nodes": [
            {
                "id": "note1",
                "type": "text",
                "text": imported_note,
                "x": 0,
                "y": 0,
                "width": 200,
                "height": 100,
            },
            {
                "id": "file1",
                "type": "file",
                "file": f"/api/v1/files/{site_file_id}/content",
                "name": site_filename,
                "x": 260,
                "y": 0,
                "width": 360,
                "height": 240,
            },
        ],
        "edges": [],
    }

    owner_page = page_for(owner, path=f"/canvases/{canvas['id']}")
    expect(owner_page.get_by_role("button", name="Sticky note")).to_be_visible()

    _trigger_json_canvas_import(owner_page, canvas_title, f"site-{tag}.canvas", site_canvas_payload)
    confirm = owner_page.get_by_role("dialog", name="Import files?", exact=True)
    expect(
        confirm, "importing a canvas referencing a site file did not ask for confirmation"
    ).to_be_visible()
    file_link = confirm.get_by_role("link", name=site_filename, exact=True)
    expect(file_link).to_be_visible()
    expect(file_link).to_have_attribute(
        "href", re.compile(rf"/api/v1/files/{site_file_id}/content$")
    )

    confirm.get_by_role("button", name="Cancel", exact=True).click()
    expect(confirm).to_be_hidden()
    expect(owner_page.locator(".svelte-flow__node")).to_have_count(0)
    expect(owner_page.get_by_text(imported_note, exact=True)).to_have_count(0)
    assert stored_elements(owner, canvas["id"])["nodes"] == {}, (
        "cancelling the site-file import confirmation still imported nodes"
    )

    _trigger_json_canvas_import(owner_page, canvas_title, f"site-{tag}.canvas", site_canvas_payload)
    confirm = owner_page.get_by_role("dialog", name="Import files?", exact=True)
    expect(confirm).to_be_visible()
    confirm.get_by_role("button", name="Import", exact=True).click()
    expect(confirm).to_be_hidden()

    expect(owner_page.locator(".svelte-flow__node")).to_have_count(2)
    expect(owner_page.get_by_text(imported_note, exact=True)).to_be_visible()
    expect(owner_page.locator(".svelte-flow__node").filter(has_text=site_content)).to_be_visible()

    stored = wait_until_stored(
        owner,
        canvas["id"],
        lambda elements: (
            any(
                node.get("type") == "file" and node.get("name") == site_filename
                for node in elements["nodes"].values()
            )
            and imported_note in node_texts(elements)
        ),
    )
    copied_node = next(
        node
        for node in stored["nodes"].values()
        if node.get("type") == "file" and node.get("name") == site_filename
    )
    assert copied_node.get("file") and copied_node["file"] != site_file_id, (
        f"confirmed import did not save its own copy of the site file: {copied_node}"
    )

    reader_page = page_for(reader, path=f"/canvases/{canvas['id']}")
    expect(reader_page.get_by_text(imported_note, exact=True)).to_be_visible()
    expect(reader_page.locator(".svelte-flow__node").filter(has_text=site_content)).to_be_visible()

    plain_payload = {
        "nodes": [
            {
                "id": "plain1",
                "type": "text",
                "text": plain_note,
                "x": 0,
                "y": 300,
                "width": 200,
                "height": 100,
            }
        ],
        "edges": [],
    }
    _trigger_json_canvas_import(owner_page, canvas_title, f"plain-{tag}.canvas", plain_payload)
    expect(owner_page.get_by_text(plain_note, exact=True)).to_be_visible()
    expect(owner_page.get_by_role("dialog", name="Import files?", exact=True)).to_have_count(0)
