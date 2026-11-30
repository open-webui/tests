"""Journey: a Python tool written in the workspace editor, or imported from a link, is used.

A fresh admin writes a tool in the workspace's Tools editor, turns it on for a chat under
Integrations, and asks a question the scripted model answers by calling the tool (native
function calling, the default). The tool runs on the server, the model is sent its result, and
the reply shows the call; opening it shows what the tool returned. Import from URL fetches a
tool's source from a URL into the editor, named after its file, and saving it stores that source.
Source that does not parse is refused: the editor shows where it fails, stays open and stores
nothing. Since 2a01914ff (#35240) tool methods must be written with async def: a tool with one
plain def method is refused with an error naming that method only, and the starter code saves
as it is.

Discriminates: passes on dev ac00d40e3; in a backend copy, with `/api/v1/tools/create` storing
the editor's source without its `specs` the model is never offered the tool. On dev 30f3f6a8f,
with the link import answering a placeholder in place of the fetched source, the import test
fails. In a backend copy whose tool create stores source that failed to load, the syntax error
test fails.
The link import test was retargeted for d54aa9836, which renamed the menu entry to Import
from URL: it passes on dev 76ad6f97c (3 of 3) and fails in a backend copy of it whose link import
answers a placeholder.
The plain def test passes on dev affe67b7d and fails in a backend copy of it whose async check
lets every method through (the tool is saved, no error shows).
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

    expect(page.get_by_text(re.compile(r"Cannot parse.*2:\d+"))).to_be_visible()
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


def save_new_tool(page: Page, name: str) -> None:
    editor = page.get_by_role("main")
    editor.get_by_role("textbox", name="Tool Name").fill(name)
    editor.get_by_role("textbox", name="Tool Description").fill("who holds which locker")
    editor.get_by_role("button", name="Save & Create").click()
    page.get_by_role("dialog", name="Confirm your action").get_by_role(
        "button", name="Confirm"
    ).click()


def test_a_plain_def_method_is_refused_by_name_and_the_starter_tool_saves(page_for, toolsmith):
    refused_name = f"Lockers {uuid.uuid4().hex[:6]}"
    page = page_for(toolsmith, path="/workspace/tools/create")
    page.get_by_role("main").locator(".cm-content").click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(HALF_ASYNC_TOOL)
    save_new_tool(page, refused_name)

    error = page.get_by_text(re.compile(r"async def\W+lookup_locker$"))
    expect(error).to_be_visible()
    assert "ring_bell" not in error.inner_text(), "the async method was named as plain def"
    expect(page).to_have_url(re.compile(r"/workspace/tools/create$"))

    starter_name = f"Starter {uuid.uuid4().hex[:6]}"
    page.goto("/workspace/tools/create")
    expect(page.get_by_role("main").locator(".cm-content")).to_contain_text("class Tools")
    save_new_tool(page, starter_name)
    expect(page).to_have_url(re.compile(r"/workspace/tools$"))

    with toolsmith.client() as client:
        stored = {tool["name"]: tool for tool in client.get("/api/v1/tools/").json()}
    assert refused_name not in stored, "a tool with a plain def method was saved"
    assert starter_name in stored, f"the starter tool was not saved: {sorted(stored)}"
