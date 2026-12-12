"""Journey: the admin's function editor saves code, refuses code that does not parse, and imports.

The editor opens inside Functions in the Settings dialog, from its Create button, its Import from
URL entry or a function's row in the list. Source with a syntax error is refused when a new
function is saved: the editor shows where the code fails to parse and an error, stays open and
nothing is stored. The same mistake made while editing an existing pipe shows where it fails to
parse and the Python error, keeps the stored code and leaves the pipe on, still answering with its
old code. Code edited and saved without a mistake answers the next chat. Import from URL fetches a
function's source into the editor, named after its file, and once saved and switched on it answers
a chat. Since 2a01914ff (#35240) hooks run only as async def, and since 6a9c33768 a hook written
with a plain def is saved as async def and answers; a plain def hook that cannot become async (a
generator using yield from) is refused with an error naming it, and the stored code and switch stay
as they were. The Filter and Event starter code each save as they are.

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
The module was retargeted for ca16f2c57 and 6a9c33768, which moved the editor into the Settings
dialog and made a plain def hook save as async def: it passes on dev 22fbeabe5 (3 of 3). The plain
def test fails in a backend copy of 22fbeabe5 that no longer rewrites plain def hooks (the first
save is refused) and in one whose async check lets every method through (the yield from edit is
saved). The starter test is the nearby layer: it passes on dev 22fbeabe5.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.listener import text_answer
from harness.plugins import installed_function
from utils.admin_areas import FUNCTIONS, admin_tab, function_row, functions, open_functions
from utils.chat_ui import expect_reply, send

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

# an async def cannot hold yield from, so this hook stays plain def
YIELD_FROM_PIPE = """class Pipe:
    def pipe(self, body: dict):
        yield from ["High tide ", "at eleven."]
"""

PARSE_ERROR = re.compile(r"at line 2, column \d+")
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


def new_function_editor(page: Page) -> Locator:
    """The editor of a new function, opened from the Create button of Functions."""
    settings = functions(page)
    settings.get_by_role("button", name="Create", exact=True).click()
    expect(settings.get_by_role("button", name="Save & Create")).to_be_visible()
    return settings


def replace_code(editor: Locator, source: str) -> None:
    editor.get_by_role("textbox", name="Code Editor").click()
    editor.page.keyboard.press("ControlOrMeta+A")
    editor.page.keyboard.insert_text(source)


def confirm(page: Page) -> None:
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()


def ask_pipe(page: Page, pipe_id: str, question: str, answer: str) -> None:
    page.goto(f"/?models={pipe_id}")
    send(page, question)
    expect_reply(page, answer)


def find_pipe_row(page: Page, name: str) -> Locator:
    """The row of the function `name` in the Functions tab already open in `page`."""
    settings = functions(page)
    settings.get_by_role("textbox", name="Search Functions").fill(name)
    row = function_row(settings, name)
    expect(row).to_be_visible()
    return row


def pipe_row(page: Page, name: str) -> Locator:
    """The row of the function `name` in a freshly loaded Functions list, searched by its name."""
    open_functions(page)
    return find_pipe_row(page, name)


def open_listed_editor(page: Page, function_id: str) -> Locator:
    """The editor of an existing function, opened from its row in the open Functions tab."""
    find_pipe_row(page, function_id).get_by_role("button", name=function_id, exact=True).click()
    editor = admin_tab(page, "Functions")
    expect(editor.get_by_role("textbox", name="Code Editor")).to_contain_text("class Pipe")
    return editor


def open_editor(page: Page, function_id: str) -> Locator:
    """The editor of an existing function, opened after loading Functions."""
    open_functions(page)
    return open_listed_editor(page, function_id)


def save_edit(editor: Locator) -> None:
    editor.get_by_role("button", name="Save", exact=True).click()


def stored_source(account, function_id: str) -> str:
    with account.client() as client:
        response = client.get(f"/api/v1/functions/id/{function_id}")
    assert response.status_code == 200, response.text
    return response.json()["content"]


def test_new_code_that_does_not_parse_is_refused_with_the_error_shown(page_for, editor_admin):
    name = f"Tide clock {uuid.uuid4().hex[:6]}"
    page = page_for(editor_admin, path=FUNCTIONS)
    editor = new_function_editor(page)
    editor.get_by_role("textbox", name="Function Name").fill(name)
    editor.get_by_role("textbox", name="Function Description").fill("tells the tide")
    replace_code(editor, MISSING_COLON)
    editor.get_by_role("button", name="Save & Create").click()
    confirm(page)

    expect(page.get_by_text(PARSE_ERROR)).to_be_visible()
    expect(page.get_by_text("Error creating function")).to_be_visible()
    expect(editor.get_by_role("button", name="Save & Create")).to_be_visible()
    expect(editor.get_by_role("textbox", name="Function Name")).to_have_value(name)
    with editor_admin.client() as client:
        stored = [function["name"] for function in client.get("/api/v1/functions/").json()]
    assert name not in stored


def test_an_edit_that_does_not_parse_is_refused_and_the_pipe_keeps_its_old_code(
    page_for, admin, editor_admin
):
    with installed_function(admin, clock_pipe("High tide at nine.")) as pipe_id:
        page = page_for(editor_admin, path=FUNCTIONS)
        editor = open_listed_editor(page, pipe_id)
        replace_code(editor, MISSING_COLON)
        save_edit(editor)

        expect(page.get_by_text(PARSE_ERROR)).to_be_visible()
        expect(page.get_by_text(SAVE_ERROR)).to_be_visible()
        expect(pipe_row(page, pipe_id).get_by_role("switch")).to_be_checked()
        ask_pipe(page, pipe_id, "when is high tide?", "High tide at nine.")


def test_edited_code_answers_the_next_chat(page_for, admin, editor_admin):
    with installed_function(admin, clock_pipe("High tide at nine.")) as pipe_id:
        page = page_for(editor_admin, path=f"/?models={pipe_id}")
        send(page, "when is high tide?")
        expect_reply(page, "High tide at nine.")

        editor = open_editor(page, pipe_id)
        replace_code(editor, clock_pipe("High tide at ten."))
        save_edit(editor)
        expect(page.get_by_text("Function updated successfully")).to_be_visible()

        ask_pipe(page, pipe_id, "when is high tide today?", "High tide at ten.")


def test_a_function_imported_from_a_link_is_saved_and_answers(page_for, editor_admin, listener):
    file_name = f"tide_clock_{uuid.uuid4().hex[:6]}"
    source = clock_pipe("Low tide at three.")
    listener.route("GET", f"/functions/{file_name}.py", text_answer(source, "text/x-python"))
    page = page_for(editor_admin, path=FUNCTIONS)
    settings = functions(page)
    settings.get_by_role("button", name="Open create menu").click()
    page.get_by_role("menuitem", name="Import from URL").click()
    importing = page.get_by_role("dialog", name="Import")
    importing.get_by_placeholder("Enter the URL to import").fill(
        f"{listener.base_url}/functions/{file_name}.py"
    )
    importing.get_by_role("button", name="Import").click()

    expect(settings.get_by_role("textbox", name="Function Name")).to_have_value(file_name)
    settings.get_by_role("textbox", name="Function Description").fill("tells the tide")
    settings.get_by_role("button", name="Save & Create").click()
    confirm(page)
    expect(page.get_by_text("Function created successfully")).to_be_visible()
    expect(function_row(functions(page), file_name)).to_be_visible()

    switch = pipe_row(page, file_name).get_by_role("switch")
    # the switch flips before the server has stored it
    with page.expect_response(lambda response: response.url.endswith("/toggle")) as toggled:
        switch.click()
    assert toggled.value.ok, toggled.value.text()
    expect(switch).to_be_checked()
    ask_pipe(page, file_name, "when is low tide?", "Low tide at three.")


def test_the_filter_and_event_starters_save_as_they_are(page_for, editor_admin):
    for starter, kind in (("Filter", "filter"), ("Event", "event")):
        name = f"Harbour {kind} {uuid.uuid4().hex[:6]}"
        page = page_for(editor_admin, path=FUNCTIONS)
        editor = new_function_editor(page)
        editor.get_by_label("Function starter").select_option(starter)
        expect(editor.get_by_role("textbox", name="Code Editor")).to_contain_text(
            f"class {starter}"
        )
        editor.get_by_role("textbox", name="Function Name").fill(name)
        editor.get_by_role("textbox", name="Function Description").fill("the starter code")
        editor.get_by_role("button", name="Save & Create").click()
        confirm(page)
        expect(page.get_by_text("Function created successfully")).to_be_visible()
        expect(function_row(functions(page), name)).to_be_visible()

        with editor_admin.client() as client:
            stored = {
                function["name"]: function for function in client.get("/api/v1/functions/").json()
            }
        assert name in stored, f"the {starter} starter was not saved: {sorted(stored)}"
        assert stored[name]["type"] == kind, stored[name]


def test_a_plain_def_hook_is_saved_as_async_def_and_one_that_cannot_be_is_refused_by_name(
    page_for, admin, editor_admin
):
    with installed_function(admin, clock_pipe("High tide at nine.")) as pipe_id:
        page = page_for(editor_admin, path=FUNCTIONS)
        editor = open_listed_editor(page, pipe_id)
        replace_code(editor, PLAIN_DEF_PIPE)
        save_edit(editor)

        expect(page.get_by_text("Function updated successfully")).to_be_visible()
        saved_source = stored_source(editor_admin, pipe_id)
        assert "async def pipe(" in saved_source, saved_source
        assert "High tide at ten." in saved_source, saved_source
        ask_pipe(page, pipe_id, "when is high tide?", "High tide at ten.")

        editor = open_editor(page, pipe_id)
        replace_code(editor, YIELD_FROM_PIPE)
        save_edit(editor)

        expect(page.get_by_text(re.compile(r"async def\W+pipe$"))).to_be_visible()
        assert stored_source(editor_admin, pipe_id) == saved_source
        expect(pipe_row(page, pipe_id).get_by_role("switch")).to_be_checked()
        ask_pipe(page, pipe_id, "when is high tide now?", "High tide at ten.")
