"""Journey: linking notes with `[[` and putting back an older version of a page, in the editor.

Since dev 71dae0210 typing `[[` in a note opens a picker of the notes the account may open;
picking one puts a link showing the note's title into the text. Clicking the link opens that
note, and its Links panel (a tab of the panel the Toggle pages button opens) lists the linking
note under Backlinks, with the text around the link. Version history in the Note Menu lists the
open page's versions, shows the one picked and puts it back with Restore; the editor then shows
the restored text and the replaced text becomes a version of its own. A reader may look through
the versions but gets no Restore button. Integration twins: integration/notes/test_note_links.py
and integration/notes/test_note_history.py.

A version of a page as the model's note tool or an API client created it, which holds its text
as Markdown alone, shows an empty preview in Version history on dev 55b4ea435, so the test of a
version the model wrote is red: the preview is set to the version's editor content, which such a
version lacks altogether, in place of its Markdown. Never built since 71dae0210, reported as
open-webui/open-webui#36385.

Discriminates: journey. In backend copies of dev 55b4ea435: the update no longer indexing the
note's links turns the link test red (the Backlinks list stays empty), and the restore leaving
the page as it is turns the history test red (the editor keeps the newer text).
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import grant
from harness.actors import Actor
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
