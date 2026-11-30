"""Journey: the admin's function editor saves code, refuses code that does not parse, and imports.

Source with a syntax error is refused when a new function is saved: the editor shows where the
code fails to parse and an error, stays open and nothing is stored. The same mistake made while
editing an existing pipe shows where it fails to parse and the Python error, keeps the stored
code and leaves the pipe on, still answering with its old code. Code edited and saved without a
mistake answers the next chat. Import from URL fetches a function's source into
the editor, named after its file, and once saved and switched on it answers a chat.
Since 2a01914ff (#35240) hooks must be written with async def: an edit that writes the pipe
with a plain def is refused with an error naming it, and the stored code and switch stay as
they were. The Filter and Event starter code each save as they are.

`test_edited_code_answers_the_next_chat` failed on dev 76ad6f97c in CI with the reply left blank
although the server answered it, and passed 3 of 3 locally: since de73bb830 the reply in a new chat
sometimes stays blank until a reload although the server saved it whole
(open-webui/open-webui#32091).

Discriminates: passes on dev ebc6add67. One backend copy whose function create and update store
source that failed to load, whose update keeps the old source and running module and whose link
import answers a placeholder pipe turned each test red on its own edit, as did one whose refused
update switches the function off.
The link import test was retargeted for d54aa9836, which renamed the menu entry to Import
from URL: it passes on dev 76ad6f97c (3 of 3) and fails in a backend copy of it whose link import
answers a placeholder.
The plain def test passes on dev affe67b7d and fails in a backend copy of it whose async check
lets every method through (the edit is saved, no error shows). The starter test is the nearby
layer: it passes on dev affe67b7d.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.listener import text_answer
from harness.plugins import installed_function
from utils.chat_ui import expect_reply, send
from utils.workspace_list import item_row

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def clock_pipe(answer: str) -> str:
    return f"""class Pipe:
    async def pipe(self, body: dict) -> str:
        return "{answer}"
"""


MISSING_COLON = """class Pipe:
    async def pipe(self, body: dict) -> str
        return "never"
"""

PLAIN_DEF_PIPE = """class Pipe:
    def pipe(self, body: dict) -> str:
        return "High tide at ten."
"""

PARSE_ERROR = re.compile(r"Cannot parse.*2:\d+")
SAVE_ERROR = re.compile(r"\(<string>, line 2\)")


@pytest.fixture
def editor_admin(make_user):
    """A fresh admin; the functions it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for function in client.get("/api/v1/functions/").json():
            if function["user_id"] == account.id:
                client.delete(f"/api/v1/functions/id/{function['id']}/delete")


def replace_code(page: Page, source: str) -> None:
    page.get_by_role("main").locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(source)


def confirm(page: Page) -> None:
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()


def ask_pipe(page: Page, pipe_id: str, question: str, answer: str) -> None:
    page.goto(f"/?models={pipe_id}")
    send(page, question)
    expect_reply(page, answer)


def pipe_card(page: Page, pipe_id: str) -> Locator:
    page.goto("/admin/functions")
    page.get_by_placeholder("Search Functions").fill(pipe_id)
    card = item_row(page, pipe_id)
    expect(card).to_be_visible()
    return card


def test_new_code_that_does_not_parse_is_refused_with_the_error_shown(page_for, editor_admin):
    name = f"Tide clock {uuid.uuid4().hex[:6]}"
    page = page_for(editor_admin, path="/admin/functions/create")
    editor = page.get_by_role("main")
    editor.get_by_role("textbox", name="Function Name").fill(name)
    editor.get_by_role("textbox", name="Function Description").fill("tells the tide")
    replace_code(page, MISSING_COLON)
    editor.get_by_role("button", name="Save & Create").click()
    confirm(page)

    expect(page.get_by_text(PARSE_ERROR)).to_be_visible()
    expect(page.get_by_text("Error creating function")).to_be_visible()
    expect(page).to_have_url(re.compile(r"/admin/functions/create$"))
    with editor_admin.client() as client:
        stored = [function["name"] for function in client.get("/api/v1/functions/").json()]
    assert name not in stored


def open_editor(page: Page, function_id: str) -> None:
    page.goto(f"/admin/functions/edit?id={function_id}")
    expect(page.get_by_role("main").locator(".cm-content")).to_contain_text("class Pipe")


def test_an_edit_that_does_not_parse_is_refused_and_the_pipe_keeps_its_old_code(
    page_for, admin, editor_admin
):
    with installed_function(admin, clock_pipe("High tide at nine.")) as pipe_id:
        page = page_for(editor_admin)
        open_editor(page, pipe_id)
        replace_code(page, MISSING_COLON)
        page.get_by_role("main").get_by_role("button", name="Save", exact=True).click()

        expect(page.get_by_text(PARSE_ERROR)).to_be_visible()
        expect(page.get_by_text(SAVE_ERROR)).to_be_visible()
        expect(pipe_card(page, pipe_id).get_by_role("switch")).to_be_checked()
        ask_pipe(page, pipe_id, "when is high tide?", "High tide at nine.")


def test_edited_code_answers_the_next_chat(page_for, admin, editor_admin):
    with installed_function(admin, clock_pipe("High tide at nine.")) as pipe_id:
        page = page_for(editor_admin)
        ask_pipe(page, pipe_id, "when is high tide?", "High tide at nine.")

        open_editor(page, pipe_id)
        replace_code(page, clock_pipe("High tide at ten."))
        page.get_by_role("main").get_by_role("button", name="Save", exact=True).click()
        expect(page.get_by_text("Function updated successfully")).to_be_visible()

        ask_pipe(page, pipe_id, "when is high tide today?", "High tide at ten.")


def test_a_function_imported_from_a_link_is_saved_and_answers(page_for, editor_admin, listener):
    file_name = f"tide_clock_{uuid.uuid4().hex[:6]}"
    source = clock_pipe("Low tide at three.")
    listener.route("GET", f"/functions/{file_name}.py", text_answer(source, "text/x-python"))
    page = page_for(editor_admin, path="/admin/functions")
    page.get_by_label("Open create menu").click()
    page.get_by_role("menuitem", name="Import from URL").click()
    importing = page.get_by_role("dialog")
    importing.get_by_placeholder("Enter the URL to import").fill(
        f"{listener.base_url}/functions/{file_name}.py"
    )
    importing.get_by_role("button", name="Import").click()

    expect(page).to_have_url(re.compile(r"/admin/functions/create$"))
    editor = page.get_by_role("main")
    expect(editor.get_by_role("textbox", name="Function Name")).to_have_value(file_name)
    editor.get_by_role("textbox", name="Function Description").fill("tells the tide")
    editor.get_by_role("button", name="Save & Create").click()
    confirm(page)
    expect(page).to_have_url(re.compile(r"/admin/functions$"))

    switch = pipe_card(page, file_name).get_by_role("switch")
    # the switch flips before the server has stored it
    with page.expect_response(lambda response: response.url.endswith("/toggle")) as toggled:
        switch.click()
    assert toggled.value.ok, toggled.value.text()
    expect(switch).to_be_checked()
    ask_pipe(page, file_name, "when is low tide?", "Low tide at three.")


def test_the_filter_and_event_starters_save_as_they_are(page_for, editor_admin):
    for starter, kind in (("Filter", "filter"), ("Event", "event")):
        name = f"Harbour {kind} {uuid.uuid4().hex[:6]}"
        page = page_for(editor_admin, path="/admin/functions/create")
        editor = page.get_by_role("main")
        editor.get_by_label("Function starter").select_option(starter)
        expect(editor.locator(".cm-content")).to_contain_text(f"class {starter}")
        editor.get_by_role("textbox", name="Function Name").fill(name)
        editor.get_by_role("textbox", name="Function Description").fill("the starter code")
        editor.get_by_role("button", name="Save & Create").click()
        confirm(page)
        expect(page).to_have_url(re.compile(r"/admin/functions$"))

        with editor_admin.client() as client:
            stored = {
                function["name"]: function for function in client.get("/api/v1/functions/").json()
            }
        assert name in stored, f"the {starter} starter was not saved: {sorted(stored)}"
        assert stored[name]["type"] == kind, stored[name]


def test_an_edit_with_a_plain_def_hook_is_refused_by_name_and_the_pipe_keeps_its_code(
    page_for, admin, editor_admin
):
    old_source = clock_pipe("High tide at nine.")
    with installed_function(admin, old_source) as pipe_id:
        page = page_for(editor_admin)
        open_editor(page, pipe_id)
        replace_code(page, PLAIN_DEF_PIPE)
        page.get_by_role("main").get_by_role("button", name="Save", exact=True).click()

        expect(page.get_by_text(re.compile(r"async def\W+pipe$"))).to_be_visible()
        with editor_admin.client() as client:
            stored = client.get(f"/api/v1/functions/id/{pipe_id}").json()
        assert stored["content"] == old_source, stored["content"]
        expect(pipe_card(page, pipe_id).get_by_role("switch")).to_be_checked()
