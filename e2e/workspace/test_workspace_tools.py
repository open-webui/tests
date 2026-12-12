"""Journey: a Python tool written in the workspace editor, or imported from a link, is used.

A fresh admin writes a tool in the workspace's Tools editor, turns it on for a chat under
Integrations, and asks a question the scripted model answers by calling the tool (native
function calling, the default). The tool runs on the server, the model is sent its result, and
the reply shows the call; opening it shows what the tool returned. Import from URL fetches a
tool's source from a URL into the editor, named after its file, and saving it stores that source.
Source that does not parse is refused: the editor shows where it fails, stays open and stores
nothing. Since 2a01914ff (#35240) tool methods run only as async def, and since 6a9c33768 a
method written with a plain def is saved as async def and answers a chat; a plain def method that
cannot become async (a generator using yield from) is refused with an error naming that method
only. The starter code saves as it is. Leaving the editor with unsaved edits asks before
discarding them, keeping the draft on cancel and leaving the stored tool untouched on confirm;
saving clears the dirty state so leaving afterward does not prompt.

Discriminates: passes on dev ac00d40e3; in a backend copy, with `/api/v1/tools/create` storing
the editor's source without its `specs` the model is never offered the tool. On dev 30f3f6a8f,
with the link import answering a placeholder in place of the fetched source, the import test
fails. In a backend copy whose tool create stores source that failed to load, the syntax error
test fails.
The link import test was retargeted for d54aa9836, which renamed the menu entry to Import
from URL: it passes on dev 76ad6f97c (3 of 3) and fails in a backend copy of it whose link import
answers a placeholder.
The plain def test was retargeted for 6a9c33768, which saves a plain def method as async def: it
passes on dev 22fbeabe5 (5 of 5) and fails on dev ecc7ebf69 just before it (the tool with a plain
def method is refused) and in a backend copy of 22fbeabe5 whose async check lets every method
through (the yield from tool is saved, no error shows).
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness import upstream as reply
from harness.listener import text_answer
from utils.cached_chat import turn_on_tool
from utils.chat_ui import conversation, expect_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

LOCKER_TOOL = """class Tools:
    async def lookup_locker(self, number: int) -> str:
        \"\"\"Look up who holds a locker.

        :param number: the locker number
        \"\"\"
        return f"Locker {number} belongs to Ada, code {number * 111}."
"""


@pytest.fixture
def toolsmith(make_user):
    """A fresh admin; the tools it made are deleted afterwards."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for tool in client.get("/api/v1/tools/").json():
            if tool["user_id"] == account.id:
                client.delete(f"/api/v1/tools/id/{tool['id']}/delete")


def test_a_tool_from_the_editor_is_called_and_its_result_shows(page_for, toolsmith, upstream):
    name = f"Lockers {uuid.uuid4().hex[:6]}"
    page = page_for(toolsmith, path="/workspace/tools/create")
    editor = page.get_by_role("main")
    editor.get_by_role("textbox", name="Tool Name").fill(name)
    editor.get_by_role("textbox", name="Tool Description").fill("who holds which locker")
    editor.locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(LOCKER_TOOL)
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))

    question = "who holds locker 7?"
    upstream.queue(
        reply.tool_call("lookup_locker", {"number": 7}, match=reply.answering(question)),
        reply.text("Ada holds locker 7.", match=reply.answering(question)),
    )
    page.goto("/")
    turn_on_tool(page, name)
    send(page, question)
    expect_reply(page, "Ada holds locker 7.")

    offered = next(filter(reply.answering(question), upstream.chat_requests()))
    assert "lookup_locker" in [tool["function"]["name"] for tool in offered.get("tools", [])]
    tool_results = [
        entry["content"]
        for entry in reply.conversation(upstream.chat_requests()[-1])
        if entry["role"] == "tool"
    ]
    assert tool_results == ["Locker 7 belongs to Ada, code 777."], tool_results

    conversation(page).get_by_text("View Result from lookup_locker").click()
    expect(conversation(page).get_by_text("Locker 7 belongs to Ada, code 777.")).to_be_visible()


def test_a_tool_imported_from_a_link_opens_in_the_editor_and_saves_its_source(
    page_for, toolsmith, listener
):
    listener.route("GET", "/tools/locker_desk.py", text_answer(LOCKER_TOOL, "text/x-python"))
    page = page_for(toolsmith, path="/workspace/tools")
    page.get_by_label("Open create menu").click()
    page.get_by_role("menuitem", name="Import from URL").click()
    importing = page.get_by_role("dialog")
    importing.get_by_placeholder("Enter the URL to import").fill(
        f"{listener.base_url}/tools/locker_desk.py"
    )
    importing.get_by_role("button", name="Import").click()

    expect(page).to_have_url(re.compile(r"/workspace/tools/create$"))
    editor = page.get_by_role("main")
    expect(editor.get_by_role("textbox", name="Tool Name")).to_have_value("locker_desk")
    editor.get_by_role("textbox", name="Tool Description").fill("who holds which locker")
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))

    with toolsmith.client() as client:
        stored = client.get("/api/v1/tools/id/locker_desk").json()
    assert "async def lookup_locker(self, number: int) -> str:" in stored["content"]
    assert [spec["name"] for spec in stored["specs"]] == ["lookup_locker"]


MISSING_COLON = """class Tools:
    async def lookup_locker(self, number: int) -> str
        return "never"
"""


def test_a_tool_that_does_not_parse_is_refused_with_the_error_shown(page_for, toolsmith):
    name = f"Lockers {uuid.uuid4().hex[:6]}"
    page = page_for(toolsmith, path="/workspace/tools/create")
    editor = page.get_by_role("main")
    editor.get_by_role("textbox", name="Tool Name").fill(name)
    editor.get_by_role("textbox", name="Tool Description").fill("who holds which locker")
    editor.locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(MISSING_COLON)
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()

    expect(page.get_by_text(re.compile(r"at line 2, column \d+"))).to_be_visible()
    expect(page.get_by_text("Error creating tool")).to_be_visible()
    expect(page).to_have_url(re.compile(r"/workspace/tools/create$"))
    with toolsmith.client() as client:
        stored = [tool["name"] for tool in client.get("/api/v1/tools/").json()]
    assert name not in stored


HALF_ASYNC_TOOL = """class Tools:
    async def ring_bell(self) -> str:
        return "ding"

    def lookup_locker(self, number: int) -> str:
        return f"Locker {number} belongs to Ada."
"""

# an async def cannot hold yield from, so this method stays plain def
YIELD_FROM_TOOL = """class Tools:
    async def ring_bell(self) -> str:
        return "ding"

    def list_lockers(self):
        yield from ["7", "8"]
"""


def write_new_tool(page: Page, name: str, source: str) -> None:
    editor = page.get_by_role("main")
    editor.locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(source)
    save_new_tool(page, name)


def save_new_tool(page: Page, name: str) -> None:
    editor = page.get_by_role("main")
    editor.get_by_role("textbox", name="Tool Name").fill(name)
    editor.get_by_role("textbox", name="Tool Description").fill("who holds which locker")
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()


def test_a_plain_def_method_is_saved_as_async_def_and_one_that_cannot_be_is_refused_by_name(
    page_for, toolsmith, upstream
):
    refused_name = f"Lockers {uuid.uuid4().hex[:6]}"
    page = page_for(toolsmith, path="/workspace/tools/create")
    write_new_tool(page, refused_name, YIELD_FROM_TOOL)

    error = page.get_by_text(re.compile(r"async def\W+list_lockers$"))
    expect(error).to_be_visible()
    assert "ring_bell" not in error.inner_text(), "the async method was named as plain def"
    expect(page).to_have_url(re.compile(r"/workspace/tools/create$"))

    saved_name = f"Lockers {uuid.uuid4().hex[:6]}"
    page.goto("/workspace/tools/create")
    write_new_tool(page, saved_name, HALF_ASYNC_TOOL)
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))

    with toolsmith.client() as client:
        stored = {tool["name"]: tool for tool in client.get("/api/v1/tools/").json()}
        assert saved_name in stored, (
            f"the tool with a plain def method was not saved: {sorted(stored)}"
        )
        saved = client.get(f"/api/v1/tools/id/{stored[saved_name]['id']}").json()
    source = saved["content"]
    assert "async def lookup_locker(self, number: int) -> str:" in source, source
    assert source.count("async def ring_bell(") == 1, source
    assert sorted(spec["name"] for spec in saved["specs"]) == ["lookup_locker", "ring_bell"]

    question = "who holds locker 7?"
    upstream.queue(
        reply.tool_call("lookup_locker", {"number": 7}, match=reply.answering(question)),
        reply.text("Ada holds locker 7.", match=reply.answering(question)),
    )
    page.goto("/")
    turn_on_tool(page, saved_name)
    send(page, question)
    expect_reply(page, "Ada holds locker 7.")
    tool_results = [
        entry["content"]
        for entry in reply.conversation(upstream.chat_requests()[-1])
        if entry["role"] == "tool"
    ]
    assert tool_results == ["Locker 7 belongs to Ada."], tool_results

    starter_name = f"Starter {uuid.uuid4().hex[:6]}"
    page.goto("/workspace/tools/create")
    expect(page.get_by_role("main").locator(".cm-content")).to_contain_text("class Tools")
    save_new_tool(page, starter_name)
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))

    with toolsmith.client() as client:
        stored = {tool["name"]: tool for tool in client.get("/api/v1/tools/").json()}
    assert refused_name not in stored, (
        "a tool with a plain def method that cannot be async was saved"
    )
    assert starter_name in stored, f"the starter tool was not saved: {sorted(stored)}"


# Saving a tool formats Python with Pyodide in the browser, which can take several seconds on CI.
SAVE_TIMEOUT_MS = 30_000


def test_leaving_the_tool_editor_with_unsaved_edits_asks_first_and_saving_clears_it(
    page_for, toolsmith
):
    tool_id = f"guard_{uuid.uuid4().hex[:8]}"
    with toolsmith.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": f"Locker guard {tool_id}",
                "content": LOCKER_TOOL,
                "meta": {"description": "who holds which locker"},
            },
        )
    assert created.status_code == 200, created.text

    page = page_for(toolsmith, path=f"/workspace/tools/edit?id={tool_id}")
    editor = page.get_by_role("main")
    code = editor.locator(".cm-content")
    expect(code).to_contain_text("lookup_locker")

    unsaved_source = LOCKER_TOOL.replace("belongs to Ada", "unsaved draft")
    code.click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(unsaved_source)
    expect(code).to_contain_text("unsaved draft")

    asked: list[str] = []

    def answer(accept: bool):
        def handle(dialog):
            asked.append(dialog.message)
            dialog.accept() if accept else dialog.dismiss()

        return handle

    page.once("dialog", answer(False))
    editor.get_by_role("button", name="Back", exact=True).click()
    assert asked == ["Discard unsaved changes?"]
    expect(page).to_have_url(re.compile(rf"/workspace/tools/edit\?id={tool_id}$"))
    expect(code).to_contain_text("unsaved draft")

    page.once("dialog", answer(True))
    editor.get_by_role("button", name="Back", exact=True).click()
    assert asked == ["Discard unsaved changes?"] * 2
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))
    with toolsmith.client() as client:
        stored = client.get(f"/api/v1/tools/id/{tool_id}").json()
    assert "belongs to Ada" in stored["content"], stored["content"]
    assert "unsaved draft" not in stored["content"], stored["content"]

    page.goto(f"/workspace/tools/edit?id={tool_id}")
    expect(code).to_contain_text("belongs to Ada")
    saved_source = LOCKER_TOOL.replace("belongs to Ada", "saved to server")
    code.click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(saved_source)
    save_button = editor.get_by_role("button", name="Save", exact=True)
    expect(save_button).to_be_enabled()
    save_button.click()
    expect(page.get_by_text("Tool updated successfully")).to_be_visible(timeout=SAVE_TIMEOUT_MS)
    expect(save_button).to_be_disabled()

    after_save_prompts: list[str] = []

    def unexpected_prompt(dialog):
        after_save_prompts.append(dialog.message)
        dialog.accept()

    page.on("dialog", unexpected_prompt)
    try:
        editor.get_by_role("button", name="Back", exact=True).click()
        expect(page).to_have_url(re.compile(r"/workspace/tools$"))
    finally:
        page.remove_listener("dialog", unexpected_prompt)

    assert after_save_prompts == [], (
        f"navigating away after saving still prompted: {after_save_prompts}"
    )
    with toolsmith.client() as client:
        stored = client.get(f"/api/v1/tools/id/{tool_id}").json()
    assert "saved to server" in stored["content"], stored["content"]
