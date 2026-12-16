"""Journey: a note is formatted, titled and measured in its editor.

A fresh account opens a new note and types into it. Selecting text raises a toolbar over it:
its bold, italic, underline and strikethrough buttons mark the selection, and the headings of its
Heading menu (since c82ceaf1f) and its bullet, ordered, task and code block buttons turn the line
into that block; each shows in the
editor at once, is stored with the note and is still there after a reload. Every mark takes its
own line of one note, and every block its own line of another. The Formatting switch in the
note's menu decides whether typed Markdown such as "## Heading" or "**bold**" becomes
formatting or stays as typed characters. Clicking the sparkles button beside the focused title
asks the model for a title, which fills the field and is stored. Under the title the note shows
when it was created ("Today at" and the time) and a word and character count that follows the
typing. The undo and redo buttons in the header take back and bring back what was typed.

The two typed-markdown tests and the Generate title test are red with Redis (`OWUI_TEST_REDIS=1`) on
dev 0f5a58f5f: the server handles the editor's live updates concurrently, so an update that arrives
early can cancel the save of a later one and store its older text last, and the note keeps missing
the last characters typed (open-webui/open-webui#31585, fix PR #31596 open).

Discriminates: passes on dev 176d31d1d; in a frontend copy, each test fails when its behaviour
is cut: each toolbar button toggling another mark or block, the Formatting switch inverted, the
generated title dropped, the word count stuck at zero, the created label losing its "Today at"
and the undo button doing nothing. The note has no saved indicator and no edited-time label in
this build, so neither is tested.

Since 2416b1fc0 scrolling the note hides the toolbar, which otherwise floated where the selection
had been, until the selection changes. The scroll test passes on dev e8c0ad85e and fails in a
frontend copy with 2416b1fc0's editor change reverted.

A title generated from the keyboard leaves the focus in the title field (Tim's 75f8ae558), which
passes on dev e8c0ad85e and fails on that build without the focus return. Closing the note chat
gave the focus back to its Chat button in the same commit. Since f80331e08 the chat is a box under
an Expand button, fixed in e70428af2 (#34799) so expanding focuses the message box and collapsing
returns focus to Expand, and since 2730fe125 the box unfolds from a Chat pill first.

Since dev 71dae0210 every stored block carries an id of its own (`data-id`) for links to it, so the
Formatting switch test compares the stored HTML without those ids.
"""

from __future__ import annotations

import re
import time
from datetime import datetime

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import Actor
from utils.note_chat import note_chat_expand, note_chat_input, open_note_chat
from utils.note_menu import open_note_menu
from utils.notes_page import create_note
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TITLE_PROMPT = "Generate a concise title summarizing the content"
BLOCK_ID = re.compile(r' data-id="[0-9a-f-]+"')


def _new_note(page: Page) -> str:
    return create_note(page)


def _editor(page: Page) -> Locator:
    return page.get_by_role("main").get_by_label("Write something...")


def _stored_note(author: Actor, note_id: str) -> dict:
    with author.client() as client:
        return client.get(f"/api/v1/notes/{note_id}").json()


def _stored_content(author: Actor, note_id: str, field: str) -> str | None:
    stored = _stored_note(author, note_id)["data"]["content"].get(field)
    # since 71dae0210 every block carries an id of its own, for links to it
    return BLOCK_ID.sub("", stored) if stored else stored


def _wait_until_stored(author: Actor, note_id: str, field: str, expected: str) -> None:
    deadline = time.monotonic() + 15
    stored = _stored_content(author, note_id, field)
    while stored != expected and time.monotonic() < deadline:
        time.sleep(0.2)
        stored = _stored_content(author, note_id, field)
    assert stored == expected, f"the note stored {field} {stored!r} instead of {expected!r}"


def _type_and_select_line(page: Page, text: str) -> None:
    _editor(page).click()
    page.keyboard.type(text)
    page.keyboard.press("Shift+Home")


def _toolbar_button(page: Page, tooltip: str) -> Locator:
    toolbar = page.locator("#bubble-menu")
    expect(toolbar).to_be_visible()
    return tooltip_button(toolbar, tooltip)


# ---------------------------------------------------------------- the formatting toolbar


MARKS = [
    ("Bold", "strong", "bold words"),
    ("Italic", "em", "italic words"),
    ("Underline", "u", "underline words"),
    ("Strikethrough", "s", "strikethrough words"),
]
MARKS_MD = "**bold words**\n_italic words_\n<u>underline words</u>\n~~strikethrough words~~"
BLOCKS = [
    ("Heading 1", "h1"),
    ("Heading 2", "h2"),
    ("Heading 3", "h3"),
    ("Bullet List", "ul:not([data-type]) li p"),
    ("Ordered List", "ol li p"),
    ("Task List", "ul[data-type=taskList] li p"),
    ("Code Block", "pre > code"),
]
BLOCKS_MD = (
    "# heading one\n\n## heading two\n\n### heading three\n\n*   bullet item\n    \n\n"
    "1.  ordered item\n    \n\n- [ ] task item\n\n```\ncode line\n```"
)
BLOCK_LINES = [
    "heading one",
    "heading two",
    "heading three",
    "bullet item",
    "ordered item",
    "task item",
    "code line",
]


def _turn_into(page: Page, block: str) -> None:
    """Picks a block from the toolbar; the headings sit in its Heading menu since c82ceaf1f."""
    if not block.startswith("Heading "):
        _toolbar_button(page, block).click()
        return
    _toolbar_button(page, "Heading").click()
    page.locator("#bubble-menu").get_by_role("menuitemradio", name=block, exact=True).click()


def _type_lines(page: Page, lines: list[str]) -> None:
    _editor(page).click()
    for number, line in enumerate(lines):
        if number:
            page.keyboard.press("Enter")
        page.keyboard.type(line)


def _select_line(page: Page, line: str) -> None:
    _editor(page).get_by_text(line, exact=True).click()
    page.keyboard.press("End")
    page.keyboard.press("Shift+Home")


def test_the_toolbar_marks_selected_text(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _type_lines(page, [text for _, _, text in MARKS])

    for tooltip, tag, text in MARKS:
        _select_line(page, text)
        _toolbar_button(page, tooltip).click()
        expect(_editor(page).locator(tag), f"{tooltip} did not mark the line").to_have_text(text)

    _wait_until_stored(author, note_id, "md", MARKS_MD)
    html = _stored_note(author, note_id)["data"]["content"]["html"]
    for _, tag, text in MARKS:
        assert f"<{tag}>{text}</{tag}>" in html, html
    page.reload()
    for _, tag, text in MARKS:
        expect(_editor(page).locator(tag)).to_have_text(text)


def test_the_toolbar_turns_a_line_into_a_block(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _type_lines(page, BLOCK_LINES)

    for (name, block), line in zip(BLOCKS, BLOCK_LINES):
        _select_line(page, line)
        _turn_into(page, name)
        expect(_editor(page).locator(block), f"{name} did not turn the line").to_have_text(line)

    _wait_until_stored(author, note_id, "md", BLOCKS_MD)
    page.reload()
    for (_, block), line in zip(BLOCKS, BLOCK_LINES):
        expect(_editor(page).locator(block)).to_have_text(line)


def test_scrolling_the_note_hides_the_toolbar_until_the_selection_changes(page_for, make_user):
    page = page_for(make_user(), path="/notes")
    _new_note(page)
    _editor(page).click()
    for number in range(60):
        page.keyboard.type(f"line {number}")
        page.keyboard.press("Enter")
    page.keyboard.type("the last line")
    page.keyboard.press("Shift+Home")
    toolbar = page.locator("#bubble-menu")
    expect(toolbar).to_be_visible()

    _editor(page).get_by_text("the last line", exact=True).hover()
    page.mouse.wheel(0, -1500)

    expect(_editor(page).get_by_text("the last line", exact=True)).not_to_be_in_viewport()
    expect(toolbar).to_be_hidden()
    _editor(page).get_by_text("line 2", exact=True).click()
    page.keyboard.press("End")
    page.keyboard.press("Shift+Home")
    expect(toolbar).to_be_visible()


# ---------------------------------------------------------------- the Formatting switch


def _set_formatting(page: Page, on: bool) -> None:
    menu = open_note_menu(page)
    switch = menu.get_by_role("switch", name="Formatting")
    if (switch.get_attribute("aria-checked") == "true") != on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false")
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)


def test_typed_markdown_becomes_formatting_while_the_switch_is_on(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _set_formatting(page, on=True)

    _editor(page).click()
    page.keyboard.type("## Heading")
    page.keyboard.press("Enter")
    page.keyboard.type("some **bold**")

    expect(_editor(page).locator("h2")).to_have_text("Heading")
    expect(_editor(page).locator("strong")).to_have_text("bold")
    _wait_until_stored(author, note_id, "md", "## Heading\n\nsome **bold**")


def test_typed_markdown_stays_as_typed_while_the_switch_is_off(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _set_formatting(page, on=False)

    _editor(page).click()
    page.keyboard.type("## Heading")
    page.keyboard.press("Enter")
    page.keyboard.type("some **bold**")

    expect(_editor(page)).to_have_text("## Headingsome **bold**")
    expect(_editor(page).locator("h2, strong")).to_have_count(0)
    _wait_until_stored(author, note_id, "html", "<p>## Heading</p><p>some **bold**</p>")


# ---------------------------------------------------------------- the title and what sits under it


def test_the_generate_button_asks_the_model_for_a_title(page_for, make_user, upstream):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _editor(page).click()
    page.keyboard.type("buy oat milk and rye bread")
    _wait_until_stored(author, note_id, "md", "buy oat milk and rye bread")
    upstream.queue(reply.text('{"title": "Weekly Shopping"}', match=reply.answering(TITLE_PROMPT)))

    title = page.get_by_role("main").get_by_role("textbox", name="Title")
    title.click()
    tooltip_button(page.get_by_role("main"), "Generate").click()

    expect(title).to_have_value("Weekly Shopping")
    deadline = time.monotonic() + 15
    while _stored_note(author, note_id)["title"] != "Weekly Shopping":
        assert time.monotonic() < deadline, "the generated title was never stored"
        time.sleep(0.2)
    [request] = [body for body in upstream.chat_requests() if reply.answering(TITLE_PROMPT)(body)]
    assert "buy oat milk and rye bread" in str(request["messages"][-1]["content"])
    page.reload()
    expect(title).to_have_value("Weekly Shopping")


def test_a_title_generated_from_the_keyboard_leaves_the_focus_in_the_title_field(
    page_for, make_user, upstream
):
    # the field was disabled while the title was generated, so the focus fell to the page
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)
    _editor(page).click()
    page.keyboard.type("plan the garden beds")
    _wait_until_stored(author, note_id, "md", "plan the garden beds")
    upstream.queue(reply.text('{"title": "Garden Beds"}', match=reply.answering(TITLE_PROMPT)))
    title = page.get_by_role("main").get_by_role("textbox", name="Title")
    title.focus()
    generate = page.get_by_role("main").get_by_role("button", name="Generate", exact=True)
    expect(generate).to_be_visible()
    page.keyboard.press("Tab")
    expect(generate).to_be_focused()

    page.keyboard.press("Enter")

    expect(title).to_have_value("Garden Beds")
    expect(title, "the focus left the title field while the title was generated").to_be_focused()


def test_collapsing_the_note_chat_gives_the_focus_back_to_its_expand_button(page_for, make_user):
    # open-webui/open-webui#34798: the focus falls to the page as the buttons disappear
    page = page_for(make_user(), path="/notes")
    _new_note(page)
    open_note_chat(page)
    main = page.get_by_role("main")
    expand = note_chat_expand(page)
    expect(expand).to_have_attribute("aria-expanded", "false")
    expand.focus()
    page.keyboard.press("Enter")
    collapse = main.get_by_role("button", name="Collapse", exact=True)
    expect(collapse).to_be_visible()
    expect(
        note_chat_input(page), "expanding the note chat left the focus on the page"
    ).to_be_focused()

    collapse.focus()
    page.keyboard.press("Enter")

    expect(collapse).to_have_count(0)
    expect(expand, "collapsing the note chat left the focus on the page").to_be_focused()


def test_the_word_and_character_count_follows_the_typing(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    _new_note(page)
    main = page.get_by_role("main")
    expect(main.get_by_text("0 words")).to_be_visible()
    expect(main.get_by_text("0 characters")).to_be_visible()

    _editor(page).click()
    page.keyboard.type("one two three")
    expect(main.get_by_text("3 words")).to_be_visible()
    expect(main.get_by_text("13 characters")).to_be_visible()

    page.keyboard.type(" four")
    expect(main.get_by_text("4 words")).to_be_visible()
    expect(main.get_by_text("18 characters")).to_be_visible()


def test_a_note_made_today_shows_when_it_was_created(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    note_id = _new_note(page)

    created_at = _stored_note(author, note_id)["created_at"]
    made = datetime.fromtimestamp(created_at / 1e9)
    expected = f"Today at {made.strftime('%I:%M %p').lstrip('0')}"
    expect(page.get_by_role("main").get_by_text(expected, exact=True)).to_be_visible()


# ---------------------------------------------------------------- undo and redo


def test_undo_takes_back_the_typing_and_redo_brings_it_back(page_for, make_user):
    author = make_user()
    page = page_for(author, path="/notes")
    _new_note(page)
    main = page.get_by_role("main")
    # the undo and redo buttons have neither a name nor a tooltip, only their arrows
    undo = main.locator('button:has(path[d^="M9 15 3 9"])')
    redo = main.locator('button:has(path[d^="m15 15 6-6"])')
    expect(redo).to_be_disabled()

    _editor(page).click()
    page.keyboard.type("typed by mistake")
    expect(_editor(page)).to_have_text("typed by mistake")
    expect(undo).to_be_enabled()
    undo.click()

    expect(_editor(page)).not_to_contain_text("typed by mistake")
    expect(redo).to_be_enabled()
    redo.click()

    expect(_editor(page)).to_have_text("typed by mistake")
