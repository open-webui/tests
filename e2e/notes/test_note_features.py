"""Journey: what a note offers beyond writing in it, and what a shared note looks like to others.

Asking the chat beside a note to enhance it runs the model with the note's id in its context;
the model reads the note and rewrites it through its note tools (since dev b34885efc the edit is
refused for a note not read in the same turn) and the new text shows in the open editor and is
stored. A note shared read-only opens for the reader marked Read-Only Access with an editor
that takes no typing, a note shared for writing through a group takes the writer's typing, and
an account it was never shared with is sent away from it. A note downloads as plain text and as
Markdown with its title as the file name, the search on the Notes page keeps only the notes
whose title matches, and a note attached to a chat from the composer reaches the model. The
composer's note picker keeps a note shared read-only in its list when a name is typed into its
search (open-webui/open-webui#30968, issue #30967).

The writer test is red with Redis (`OWUI_TEST_REDIS=1`) on dev 0f5a58f5f: the server handles the
editor's live updates concurrently, so an update that arrives early can cancel the save of a later
one and store its older text last, and the note keeps missing the last characters typed
(open-webui/open-webui#31585, fix PR #31596 open).

The reader also sees the note's word and character counts; they read zero for a reader, since
they were only counted on a local edit (open-webui/open-webui#32711, fix 252338964). The reader
test fails in the pre-fix build of the 0.12.4 changes, which has that commit reverted.

Discriminates: passes on dev 176d31d1d; in a frontend copy, each test fails when its behaviour
is cut: the note editor ignoring the model's edit event, the editor staying editable for a reader,
the editor not leaving a note it cannot load, the downloads writing the HTML, the Notes page
search sending no query and the composer's note picker attaching nothing. In the a5bc78300
build with #30968 reverted, the shared note is gone from the picker once a name is typed. In a
backend copy, `GET /api/v1/notes/{id}` ignoring write grants turns the writer test red.

A note whose Markdown holds a footnote reference such as `[^1]` failed to open and showed nothing
(open-webui/open-webui#33986); since 8296c5d08 (PR #33987) it opens with the marker kept in its
text. The footnote test passes on the dev 485103cde build and fails on a build of it with
8296c5d08 reverted.

Since dev da850248d a note opens as a tab beside the chat tab, so the enhance test opens the
note's chat through the shared helper and reads the answer in that chat. It passes five runs in
a row on dev c15f28649 and fails in a copy of that build whose note editor ignores the model's
edit.

Since cbc3ea7fa the Note Menu includes a Markdown switch that edits the page's raw Markdown in a
textarea (read-only for a reader), hides the rich-text Undo/Redo header buttons while active,
renders formatted rich text when switched off and persists across reloads. The Markdown source
mode test and the read-only Markdown assertions pass on dev d740c114f (build a5f6748ce) and fail
in a copy of that build where the source textarea drops input updates or leaves read-only notes
editable.

Since dev c15ac6f1b the composer's Attachments menu consolidates Notes (with Canvas, and Artifacts
since dd35e9cfe) under Attach from Library with a Search Library input. The two composer note
picker tests are retargeted for that menu entry and placeholder and pass on dev 5168c0b61.
"""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from utils.cached_chat import this_turns_tool_results
from utils.chat_ui import chat_input, expect_reply, open_add_context, send
from utils.menus import late_menu_entry
from utils.note_chat import expand_note_chat
from utils.note_menu import open_note_menu
from utils.notes_page import note_row, open_row_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ENHANCE_PROMPT = "Enhance this note and update it."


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


def _stored_markdown(owner: Actor, note_id: str) -> str:
    with owner.client() as client:
        note = client.get(f"/api/v1/notes/{note_id}").json()
    return str(((note.get("data") or {}).get("content") or {}).get("md"))


def _wait_until_stored(owner: Actor, note_id: str, text: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    stored = _stored_markdown(owner, note_id)
    while text not in stored and time.monotonic() < deadline:
        time.sleep(0.2)
        stored = _stored_markdown(owner, note_id)
    assert text in stored, f"the note never stored {text!r}; it holds {stored!r}"


def _note_editor(page: Page) -> Locator:
    return page.get_by_role("main").get_by_label("Write something...")


def _markdown_source(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("textbox", name="Markdown", exact=True)


def _set_markdown_mode(page: Page, on: bool) -> None:
    menu = open_note_menu(page)
    switch = menu.get_by_role("switch", name="Markdown", exact=True)
    expect(switch).to_be_visible()
    if (switch.get_attribute("aria-checked") == "true") != on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false")
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)


def _open_note(page: Page, text: str) -> Locator:
    editor = _note_editor(page)
    expect(editor).to_contain_text(text)
    return editor


def _note_card(page: Page, title: str) -> Locator:
    return note_row(page, title)


# ---------------------------------------------------------------- the note's chat


def test_asking_the_note_chat_to_enhance_rewrites_the_open_note(page_for, make_user, upstream):
    author = make_user()
    note_id = _create_note(author, _unique("Draft"), "meeting tuesday bring slides")
    enhanced = "Meeting on Tuesday. Bring the slides."
    upstream.queue(
        reply.tool_call(
            "manage_note",
            {"method": "view", "note_id": note_id},
            call_id="call_view",
            match=reply.answering(ENHANCE_PROMPT),
        ),
        reply.tool_call(
            "manage_note",
            {"method": "update", "note_id": note_id, "content": enhanced},
            call_id="call_edit",
            match=reply.answering(ENHANCE_PROMPT),
        ),
        reply.text("The note is tidied up.", match=reply.answering(ENHANCE_PROMPT)),
    )
    page = page_for(author, path=f"/notes/{note_id}")
    editor = _note_editor(page)
    expect(editor).to_contain_text("meeting tuesday bring slides")

    expand_note_chat(page)
    page.get_by_role("button", name=ENHANCE_PROMPT).click()

    expect_reply(page, "The note is tidied up.")
    expect(editor).to_have_text(enhanced)
    assert _stored_markdown(author, note_id) == enhanced
    first_request = upstream.chat_requests()[0]
    system = " ".join(
        str(message.get("content"))
        for message in first_request["messages"]
        if message["role"] == "system"
    )
    assert f"Current note id: {note_id}" in system


def test_a_note_with_a_footnote_reference_opens_with_its_text(page_for, make_user):
    # open-webui/open-webui#33986: the note failed to open and showed nothing (fix PR #33987)
    author = make_user()
    markdown = "Tide tables are posted daily.[^1] Ask at the office.\n\n[^1]: Harbour office"
    note_id = _create_note(author, _unique("Tides"), markdown)
    page = page_for(author, path=f"/notes/{note_id}")

    editor = _open_note(page, "Tide tables are posted daily.")

    expect(editor, "the footnote marker was dropped").to_contain_text("daily.1 Ask at the office.")


# ---------------------------------------------------------------- Markdown source mode


def test_editing_a_note_in_markdown_source_mode_renders_and_persists(page_for, make_user):
    author = make_user()
    initial = "# Draft\n\nold **text**"
    note_id = _create_note(author, _unique("Source"), initial)
    page = page_for(author, path=f"/notes/{note_id}")
    main = page.get_by_role("main")

    editor = _open_note(page, "Draft")
    expect(editor.locator("h1")).to_have_text("Draft")
    expect(editor.locator("strong")).to_have_text("text")
    expect(_markdown_source(page)).to_have_count(0)
    expect(main.get_by_role("button", name="Undo", exact=True)).to_be_visible()

    _set_markdown_mode(page, on=True)
    source = _markdown_source(page)
    expect(source).to_be_visible()
    expect(editor).to_be_hidden()
    expect(main.get_by_role("button", name="Undo", exact=True)).to_have_count(0)
    expect(source).to_have_value(initial)

    edited = "# Trip Plan\n\nBring **water** and *snacks*.\n\n- Map\n- Compass"
    source.fill(edited)

    _set_markdown_mode(page, on=False)
    expect(source).to_have_count(0)
    expect(editor).to_be_visible()
    expect(main.get_by_role("button", name="Undo", exact=True)).to_be_visible()
    expect(editor.locator("h1"), "the Markdown heading did not render").to_have_text("Trip Plan")
    expect(editor.locator("strong"), "the Markdown bold text did not render").to_have_text("water")
    expect(editor.locator("em"), "the Markdown emphasis did not render").to_have_text("snacks")
    expect(editor.locator("ul li p"), "the Markdown list did not render").to_have_text(
        ["Map", "Compass"]
    )

    _wait_until_stored(author, note_id, "Compass")
    stored = _stored_markdown(author, note_id)
    assert "# Trip Plan" in stored, stored
    assert "**water**" in stored, stored
    assert "_snacks_" in stored or "*snacks*" in stored, stored
    assert "Map" in stored and "Compass" in stored, stored

    page.reload()
    editor = _open_note(page, "Trip Plan")
    expect(_markdown_source(page)).to_have_count(0)
    expect(editor.locator("h1")).to_have_text("Trip Plan")
    expect(editor.locator("strong")).to_have_text("water")
    expect(editor.locator("em")).to_have_text("snacks")
    expect(editor.locator("ul li p")).to_have_text(["Map", "Compass"])

    _set_markdown_mode(page, on=True)
    source = _markdown_source(page)
    expect(source).to_be_visible()
    expect(source).to_have_value(
        re.compile(r"# Trip Plan[\s\S]*\*\*water\*\*[\s\S]*[_*]snacks[_*][\s\S]*Map[\s\S]*Compass")
    )
    reloaded_source = source.input_value()

    source.fill(f"{reloaded_source}\n- Lantern")
    _wait_until_stored(author, note_id, "Lantern")

    page.reload()
    editor = _open_note(page, "Trip Plan")
    expect(_markdown_source(page)).to_have_count(0)
    expect(editor.locator("ul li p")).to_have_text(["Map", "Compass", "Lantern"])
    assert "Lantern" in _stored_markdown(author, note_id)


# ---------------------------------------------------------------- shared notes


def test_a_reader_sees_the_note_read_only(page_for, make_user):
    owner, reader = make_user(), make_user()
    text = "the reader may only look"
    note_id = _create_note(owner, _unique("Shared"), text, [grant("user", reader.id, "read")])
    page = page_for(reader, path=f"/notes/{note_id}")

    editor = _open_note(page, text)

    main = page.get_by_role("main")
    expect(main.get_by_text("Read-Only Access")).to_be_visible()
    expect(editor).to_have_attribute("contenteditable", "false")
    # open-webui/open-webui#32711: a reader saw 0 words and 0 characters
    expect(main.get_by_text("5 words"), "the reader's word count is wrong (#32711)").to_be_visible()
    expect(
        main.get_by_text("24 characters"), "the reader's character count is wrong"
    ).to_be_visible()
    editor.click()
    page.keyboard.type(" and nothing more")
    expect(editor).to_have_text(text)
    _set_markdown_mode(page, on=True)
    source = _markdown_source(page)
    expect(source).to_be_visible()
    expect(source).to_have_value(text)
    expect(source).not_to_be_editable()
    source.click()
    page.keyboard.type(" and nothing more")
    expect(source).to_have_value(text)
    assert _stored_markdown(owner, note_id) == text


def test_a_writer_in_a_shared_group_edits_the_note(page_for, make_user, admin):
    owner, writer = make_user(), make_user()
    group_id = make_group(admin, [writer])
    grants = [grant("group", group_id, "read"), grant("group", group_id, "write")]
    text = "packing list"
    note_id = _create_note(owner, _unique("Shared"), text, grants)
    page = page_for(writer, path=f"/notes/{note_id}")

    editor = _open_note(page, text)
    expect(page.get_by_role("main").get_by_text("Read-Only Access")).to_have_count(0)
    editor.click()
    page.keyboard.press("End")
    page.keyboard.type(" with sunscreen")

    _wait_until_stored(owner, note_id, "packing list with sunscreen")


def test_an_account_the_note_was_not_shared_with_is_sent_away(page_for, make_user):
    owner, stranger = make_user(), make_user()
    note_id = _create_note(owner, _unique("Private"), "for my eyes only")
    page = page_for(stranger, path=f"/notes/{note_id}")

    expect(page).to_have_url("/")
    expect(chat_input(page)).to_be_visible()
    expect(page.get_by_text("for my eyes only")).to_have_count(0)


# ---------------------------------------------------------------- download


@pytest.mark.parametrize(
    "format_name, extension",
    [("Plain text (.txt)", "txt"), ("Plain text (.md)", "md")],
    ids=["txt", "md"],
)
def test_a_note_downloads_as_its_markdown(page_for, make_user, format_name, extension):
    author = make_user()
    title = _unique("Recipe")
    markdown = "# Soup\n\n- leeks\n- **potatoes**"
    _create_note(author, title, markdown)
    page = page_for(author, path="/notes")

    open_row_menu(page, _note_card(page, title)).get_by_role("menuitem", name="Download").hover()
    with page.expect_download() as download_info:
        page.get_by_role("menuitem", name=format_name).click()

    download = download_info.value
    assert download.suggested_filename == f"{title}.{extension}"
    assert Path(download.path()).read_text() == markdown


# ---------------------------------------------------------------- search


def test_the_notes_search_keeps_only_matching_notes(page_for, make_user):
    author = make_user()
    heron, otter = _unique("Heron sightings"), _unique("Otter tracks")
    _create_note(author, heron, "by the reed bed")
    _create_note(author, otter, "on the muddy bank")
    page = page_for(author, path="/notes")
    expect(_note_card(page, heron)).to_have_count(1)
    expect(_note_card(page, otter)).to_have_count(1)

    page.get_by_placeholder("Search Notes").fill("heron")

    expect(_note_card(page, otter)).to_have_count(0)
    expect(_note_card(page, heron)).to_have_count(1)


# ---------------------------------------------------------------- a note as chat context


def _open_note_picker(page: Page) -> Locator:
    menu = open_add_context(page)
    # since c15ac6f1b the composer attaches notes, canvases and artifacts via Attach from Library
    menu.get_by_role("menuitem", name="Attach from Library").click()
    expect(menu.get_by_placeholder("Search Library")).to_be_visible()
    return menu


def test_a_note_attached_in_the_composer_reaches_the_model(page_for, make_user, upstream):
    author = make_user()
    title = _unique("Allergies")
    note_text = "Sam is allergic to hazelnuts"
    note_id = _create_note(author, title, note_text)
    question = f"what should I avoid baking? {uuid.uuid4().hex[:6]}"
    answering = reply.answering(question)
    # File Context is off with native function calling, so the model opens the note with its tools
    upstream.queue(
        reply.tool_call("manage_note", {"method": "view", "note_id": note_id}, match=answering),
        reply.text("Skip the hazelnuts.", match=answering),
    )
    page = page_for(author)

    picker = _open_note_picker(page)
    late_menu_entry(picker, title).click()
    send(page, question)

    expect_reply(page, "Skip the hazelnuts.")
    asked, answered = [body for body in upstream.chat_requests() if answering(body)]
    question_sent = str(reply.conversation(asked)[-1]["content"])
    assert f'type="note" id="{note_id}"' in question_sent, question_sent
    opened = this_turns_tool_results(answered)
    assert note_text in str(opened), f"the note never reached the model: {opened}"


@pytest.mark.regression
def test_the_composer_note_picker_finds_a_note_shared_read_only_by_name(page_for, make_user):
    author, reader = make_user(), make_user()
    shared = _unique("Shared tide table")
    own = _unique("Own tide table")
    other = _unique("Unrelated recipe")
    _create_note(author, shared, "high at noon", [grant("user", reader.id, "read")])
    _create_note(reader, own, "low at dusk")
    _create_note(reader, other, "soup")
    picker = _open_note_picker(page_for(reader))
    expect(late_menu_entry(picker, shared)).to_be_visible()

    picker.get_by_placeholder("Search Library").fill("tide table")

    expect(late_menu_entry(picker, other)).to_have_count(0)
    expect(late_menu_entry(picker, own)).to_be_visible()
    expect(
        late_menu_entry(picker, shared),
        "the read-only shared note vanished from the picker once a search was typed"
        " (open-webui/open-webui#30967)",
    ).to_be_visible()
