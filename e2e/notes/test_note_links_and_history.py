"""Journey: linking notes with `[[` and putting back an older version of a page, in the editor.

Since dev 71dae0210 typing `[[` in a note opens a picker of the notes the account may open;
picking one puts a link showing the note's title into the text. Clicking the link opens that
note, and its Links panel (a tab of the panel the Toggle pages button opens) lists the linking
note under Backlinks, with the text around the link. Version history in the Note Menu lists the
open page's versions, shows the one picked and puts it back with Restore; the editor then shows
the restored text and the replaced text becomes a version of its own. A reader may look through
the versions but gets no Restore button. Graph view in the Notes Actions menu draws linked notes
(kept visible when Orphans are hidden), highlights matches from Search pages, and opens a clicked
note. Note properties added from the Note Menu or the Properties panel can be edited, changed in
type, kept across reloads and removed. Integration twins: integration/notes/test_note_links.py,
integration/notes/test_note_history.py and integration/notes/test_note_properties.py.

Discriminates: journey. Passes on dev 5168c0b61. In backend copies of dev 5168c0b61: the update no
longer indexing the note's links turns the link test red (the Backlinks list stays empty); the
restore leaving the page as it is turns the history test red (the editor keeps the newer text);
returning empty links from `/notes/graph` turns the Graph view test red (hiding Orphans leaves "No
links yet"); ignoring property updates in `merge_note_meta` turns the Note properties test red
(values vanish after reload).
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import grant
from harness.actors import Actor
from utils.filter_menu import choose_filter
from utils.note_menu import open_note_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

RESTORE = re.compile(r"/api/v1/notes/[^/]+/history/[^/]+/restore$")


def _create_note(owner: Actor, title: str, text: str, grants: list[dict] | None = None) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": title,
                "data": {"content": {"md": text}},
                "access_grants": grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _editor(page: Page) -> Locator:
    # a note opened from a link stays beside the linking one, whose editor is hidden
    return page.get_by_role("main").get_by_role("textbox", name="Write something...")


def _backlinks(owner: Actor, note_id: str) -> list[tuple[str, str]]:
    with owner.client() as client:
        found = client.get(f"/api/v1/notes/{note_id}/backlinks", params={"page_id": "main"})
    assert found.status_code == 200, found.text
    return [(row["note_id"], row["context"] or "") for row in found.json()]


def _wait_for_backlink(owner: Actor, note_id: str, source_id: str, text: str) -> None:
    """Until the server holds the link with the text typed after it."""
    deadline = time.monotonic() + 15
    while not any(
        linker == source_id and text in context for linker, context in _backlinks(owner, note_id)
    ):
        assert time.monotonic() < deadline, (
            f"the typed link never reached the server: {_backlinks(owner, note_id)}"
        )
        time.sleep(0.2)


def test_a_link_made_with_double_brackets_shows_in_the_linked_notes_backlinks(page_for, make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    target_title = f"Ferry timetable {tag}"
    target_id = _create_note(owner, target_title, "Departures at nine.")
    source_title = f"Island trip {tag}"
    source_id = _create_note(owner, source_title, "")
    page = page_for(owner, path=f"/notes/{source_id}")
    editor = _editor(page)
    expect(editor).to_have_attribute("contenteditable", "true")

    editor.click()
    page.keyboard.type("Check the [[Ferry timetable")
    page.locator("#suggestions-container").get_by_role("button", name=target_title).click()
    link = editor.get_by_role("link", name=target_title, exact=True)
    expect(link).to_be_visible()
    page.keyboard.type("before Friday.")
    _wait_for_backlink(owner, target_id, source_id, "before Friday.")

    link.click()
    expect(_editor(page)).to_contain_text("Departures at nine.")
    page.get_by_role("main").get_by_role("button", name="Toggle pages").click()
    links_tab = page.get_by_role("main").get_by_role("tab", name="Links", exact=True)
    links_tab.click()
    expect(links_tab).to_have_attribute("aria-selected", "true")
    # anchored, so the source note's tab close button does not match
    backlink = page.get_by_role("main").get_by_role(
        "button", name=re.compile(rf"^{re.escape(source_title)}")
    )
    expect(backlink, "the linking note is not listed under Backlinks").to_be_visible()
    expect(backlink).to_contain_text("Check the")
    expect(backlink).to_contain_text("before Friday.")


def _as_typed(text: str) -> dict:
    """A page's content as the editor stores it after `text` was typed."""
    paragraph = {"type": "paragraph", "content": [{"type": "text", "text": text}]}
    return {"json": {"type": "doc", "content": [paragraph]}, "html": f"<p>{text}</p>", "md": text}


def _replace(owner: Actor, note_id: str, content: dict) -> None:
    with owner.client() as client:
        replaced = client.post(
            f"/api/v1/notes/{note_id}/update", json={"data": {"content": content}}
        )
    assert replaced.status_code == 200, replaced.text


def _open_version_history(page: Page) -> Locator:
    open_note_menu(page).get_by_role("menuitem", name="Version history").click()
    history = page.get_by_role("dialog", name="Version history")
    expect(history).to_be_visible()
    return history


def _versions(history: Locator) -> Locator:
    return history.get_by_role("list", name="Versions").get_by_role("button")


def test_version_history_puts_an_older_version_back(page_for, make_user):
    owner, reader = make_user(), make_user()
    note_id = _create_note(
        owner, f"Speech {uuid.uuid4().hex[:6]}", "", [grant("user", reader.id, "read")]
    )
    _replace(owner, note_id, _as_typed("First draft."))
    _replace(owner, note_id, _as_typed("Second draft."))
    page = page_for(owner, path=f"/notes/{note_id}")
    expect(_editor(page)).to_have_text("Second draft.")

    history = _open_version_history(page)
    expect(_versions(history)).to_have_count(1)
    expect(history, "the picked version's text is not shown").to_contain_text("First draft.")
    with page.expect_response(lambda response: bool(RESTORE.search(response.url))) as restored:
        history.get_by_role("button", name="Restore", exact=True).click()
    assert restored.value.ok, f"restoring the version: HTTP {restored.value.status}"

    expect(history).to_be_hidden()
    expect(_editor(page), "the editor does not show the restored text").to_have_text("First draft.")
    history = _open_version_history(page)
    expect(_versions(history)).to_have_count(2)
    expect(history, "the replaced text is not offered as a version").to_contain_text(
        "Second draft."
    )

    reader_page = page_for(reader, path=f"/notes/{note_id}")
    expect(_editor(reader_page)).to_have_text("First draft.")
    reader_history = _open_version_history(reader_page)
    expect(_versions(reader_history)).to_have_count(2)
    expect(reader_history).to_contain_text("Second draft.")
    expect(reader_history.get_by_role("button", name="Restore", exact=True)).to_have_count(0)


def test_version_history_shows_the_text_of_a_version_the_model_wrote(page_for, make_user):
    """Red on dev, reported as open-webui/open-webui#36385."""
    owner = make_user()
    note_id = _create_note(owner, f"Summary {uuid.uuid4().hex[:6]}", "The model's first summary.")
    _replace(owner, note_id, {"json": None, "html": "", "md": "The model's second summary."})
    page = page_for(owner, path=f"/notes/{note_id}")
    expect(_editor(page)).to_have_text("The model's second summary.")

    history = _open_version_history(page)
    expect(_versions(history)).to_have_count(1)

    expect(history, "the version written as Markdown shows no text").to_contain_text(
        "The model's first summary."
    )


BRIGHTEST_DOT = """canvas => {
    const ctx = canvas.getContext('2d');
    const { width, height } = canvas;
    if (!ctx || !width || !height) return null;
    const data = ctx.getImageData(0, 0, width, height).data;
    const ratio = width / canvas.getBoundingClientRect().width || 1;
    const step = Math.max(2, Math.round(4 * ratio));
    const radius = Math.max(2, Math.round(6 * ratio));
    let bestScore = 0;
    let best = null;
    for (let y = radius; y < height - radius; y += step) {
        for (let x = radius; x < width - radius; x += step) {
            let score = 0;
            for (let dy = -radius; dy <= radius; dy += 2) {
                for (let dx = -radius; dx <= radius; dx += 2) {
                    score += data[((y + dy) * width + (x + dx)) * 4 + 3];
                }
            }
            if (score > bestScore) {
                bestScore = score;
                best = { x: x / ratio, y: y / ratio, score };
            }
        }
    }
    return best;
}"""


def test_the_note_graph_shows_linked_notes_and_opens_a_clicked_note(page_for, make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    target_title = f"Lighthouse log {tag}"
    target_body = f"Foghorn tested at dusk {tag}."
    target_id = _create_note(owner, target_title, target_body)
    source_title = f"Coastal chart {tag}"
    _create_note(owner, source_title, f"See [the log](/notes/{target_id}) before sailing.")
    orphan_title = f"Unlinked memo {tag}"
    _create_note(owner, orphan_title, "Standalone memo.")

    page = page_for(owner, path="/notes")
    main = page.get_by_role("main")
    expect(main.get_by_role("link", name=source_title, exact=True)).to_be_visible()
    expect(main.get_by_role("link", name=target_title, exact=True)).to_be_visible()

    main.get_by_role("button", name="Actions", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name="Graph view", exact=True).click()
    dialog = page.get_by_role("dialog", name="Graph view", exact=True)
    expect(dialog).to_be_visible()
    canvas = dialog.get_by_role("img", name="Graph view", exact=True)
    expect(canvas).to_be_visible()
    expect(dialog.get_by_text("No links yet", exact=True)).to_have_count(0)

    # hide orphans so only linked notes remain; missing graph links would leave the graph empty
    choose_filter(dialog, "Show", "Orphans")
    expect(dialog.get_by_text("No links yet", exact=True)).to_have_count(0)

    dialog.get_by_role("textbox", name="Search pages", exact=True).fill(target_title)
    # Clear search appears on the same reactive flush that redraws the canvas for `search`
    expect(dialog.get_by_role("button", name="Clear search", exact=True)).to_be_visible()
    box = canvas.bounding_box()
    assert box is not None, "the graph canvas had no size"
    hit = canvas.evaluate(BRIGHTEST_DOT)
    assert hit is not None and hit["score"] > 0, "the graph canvas drew no visible node"
    click_x = box["x"] + hit["x"]
    click_y = box["y"] + hit["y"]
    page.mouse.move(click_x, click_y)
    expect(canvas, "hovering the highlighted graph node did not show a pointer cursor").to_have_css(
        "cursor", "pointer"
    )
    page.mouse.click(click_x, click_y)

    expect(dialog, "clicking a node in Graph view did not close the modal").to_be_hidden()
    expect(_editor(page), "clicking the linked note in Graph view did not open it").to_contain_text(
        target_body
    )
    expect(page.get_by_role("tab", name=target_title, exact=True)).to_have_attribute(
        "aria-selected", "true"
    )


def _save_note_update(page: Page, note_id: str, action) -> None:
    with page.expect_response(
        lambda response: (
            f"/api/v1/notes/{note_id}/update" in response.url and response.request.method == "POST"
        )
    ) as saved:
        action()
    assert saved.value.ok, f"saving the note property answered {saved.value.status}"


def test_note_properties_can_be_added_edited_persisted_and_removed(page_for, make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    body = f"Harbour watch schedule {tag}."
    note_id = _create_note(owner, f"Watch {tag}", body)
    page = page_for(owner, path=f"/notes/{note_id}")
    expect(_editor(page)).to_contain_text(body)

    main = page.get_by_role("main")
    props = main.get_by_role("group", name="Properties", exact=True)
    expect(props).to_have_count(0)

    open_note_menu(page).get_by_role("menuitem", name="Add property", exact=True).click()
    expect(props).to_be_visible()
    name_input = props.get_by_role("combobox", name="Property name", exact=True)
    expect(name_input).to_be_focused()
    name_input.fill("Status")
    _save_note_update(page, note_id, lambda: name_input.press("Enter"))

    status_input = props.get_by_role("textbox", name="Status", exact=True)
    expect(status_input).to_have_value("")
    status_input.fill("Draft")
    _save_note_update(page, note_id, lambda: status_input.press("Enter"))
    status_input.fill("Ready")
    _save_note_update(page, note_id, lambda: status_input.press("Enter"))

    props.get_by_role("button", name="Add property", exact=True).click()
    name_input = props.get_by_role("combobox", name="Property name", exact=True)
    expect(name_input).to_be_focused()
    name_input.fill("Priority")
    _save_note_update(page, note_id, lambda: name_input.press("Enter"))

    props.get_by_role("button", name="Type of Priority", exact=True).click()
    type_trigger = page.get_by_role("menu").get_by_role("menuitem", name=re.compile(r"^Type\b"))
    type_trigger.click()
    expect(type_trigger).to_have_attribute("aria-expanded", "true")
    _save_note_update(
        page,
        note_id,
        lambda: page.get_by_role("menuitemradio", name="Number", exact=True).click(),
    )
    page.keyboard.press("Escape")
    expect(page.get_by_role("menuitemradio")).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)

    priority_input = props.get_by_role("spinbutton", name="Priority", exact=True)
    expect(priority_input).to_be_visible()
    priority_input.fill("2")
    _save_note_update(page, note_id, lambda: priority_input.press("Enter"))

    page.reload()
    expect(_editor(page)).to_contain_text(body)
    props = main.get_by_role("group", name="Properties", exact=True)
    expect(props.get_by_role("textbox", name="Status", exact=True)).to_have_value("Ready")
    expect(props.get_by_role("spinbutton", name="Priority", exact=True)).to_have_value("2")

    props.get_by_role("button", name="Type of Status", exact=True).click()
    _save_note_update(
        page,
        note_id,
        lambda: page.get_by_role("menu").get_by_role("menuitem", name="Remove", exact=True).click(),
    )
    expect(props.get_by_role("textbox", name="Status", exact=True)).to_have_count(0)
    expect(props.get_by_role("spinbutton", name="Priority", exact=True)).to_have_value("2")

    props.get_by_role("button", name="Type of Priority", exact=True).click()
    _save_note_update(
        page,
        note_id,
        lambda: page.get_by_role("menu").get_by_role("menuitem", name="Remove", exact=True).click(),
    )
    expect(props).to_have_count(0)

    page.reload()
    expect(_editor(page)).to_contain_text(body)
    expect(main.get_by_role("group", name="Properties", exact=True)).to_have_count(0)
