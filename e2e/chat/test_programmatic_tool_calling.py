"""Journey: programmatic tool calling in the admin settings and in a chat.

Admin Settings > Features (Interface until dev 3572930d3) shows Programmatic Tool Calling (dev
076f6fb33) as a switch with an
Experimental badge, off by default, and only while it is on a Program Timeout (seconds) field,
30 by default. Both survive a save and a reload, and the form refuses a timeout under one second.
In a chat the model's `run_program` call shows as "Running program" while the program runs and
"Ran program" once it is done, its details hold the program and what it printed, and the answer
follows; all of it is still there after a reload. A program that fails shows as "Failed to run
program" with its error in the details. What reaches the model, errors, access and the timeout
are in integration/tools/test_programmatic_tool_calling.py.

Discriminates (dev 076f6fb33): a frontend build without the `run_program` labels fails both chat
tests (the call reads "Ran run_program"); one whose timeout field shows whatever the switch says
fails the settings test.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.python_tools import python_tool
from utils.admin_settings import save
from utils.cached_chat import turn_on_tool
from utils.chat_ui import expect_reply, last_reply, send, tool_step

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
SWITCH = re.compile(r"^Programmatic Tool Calling\s+Experimental$")
TIMEOUT_FIELD = "Program Timeout (seconds)"

GATE_TOOLS = '''
import asyncio
import os


class Tools:
    async def wait_for_gate(self, gate: str) -> str:
        """Wait until the harbour gate opens.

        :param gate: Name of the gate
        """
        for _ in range(600):
            if os.path.exists(GATE):
                return "open"
            await asyncio.sleep(0.1)
        return "still closed"
'''

GATED_PROGRAM = """import asyncio
gate = await call_tool("wait_for_gate", {"gate": "harbour"})
times = await asyncio.gather(
    call_tool("get_current_timestamp", {}),
    call_tool("get_current_timestamp", {}),
)
print("gate", gate, "and checked the time", len(times), "times")
"""
PRINTED = "gate open and checked the time 2 times"


@pytest.fixture
def chat_settings(admin, preserve):
    """`chat_settings(**changes)` updates the admin chat settings for the rest of the test."""
    preserve(CHAT_CONFIG)

    def change(**changes) -> None:
        with admin.client() as client:
            current = client.get(CHAT_CONFIG[0]).json()
            saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
        assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"

    return change


@pytest.fixture
def programs(chat_settings):
    chat_settings(
        ENABLE_PROGRAMMATIC_TOOL_CALLING=True,
        PROGRAMMATIC_TOOL_CALLING_TIMEOUT=30,
        ENABLE_TOOL_SEARCH=False,
        ENABLE_TOOL_PERMISSIONS=False,
    )


def stored_settings(admin) -> dict:
    with admin.client() as client:
        return client.get(CHAT_CONFIG[0]).json()


def open_feature_settings(page_for, admin) -> Locator:
    page = page_for(admin, path="/admin/settings/features")
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("switch", name=SWITCH)).to_be_visible()
    return settings


def program_step(page: Page, label: str) -> Locator:
    return tool_step(last_reply(page), label, "run_program")


def test_an_admin_switches_programs_on_with_a_timeout_and_it_is_kept(
    page_for, admin, chat_settings
):
    chat_settings(ENABLE_PROGRAMMATIC_TOOL_CALLING=False, PROGRAMMATIC_TOOL_CALLING_TIMEOUT=30)
    settings = open_feature_settings(page_for, admin)
    switch = settings.get_by_role("switch", name=SWITCH)
    expect(switch).to_have_attribute("aria-checked", "false")
    expect(settings.get_by_label(TIMEOUT_FIELD)).to_have_count(0)

    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    timeout = settings.get_by_label(TIMEOUT_FIELD)
    expect(timeout).to_have_value("30")
    timeout.fill("5")
    save(settings)
    assert (
        stored_settings(admin)["ENABLE_PROGRAMMATIC_TOOL_CALLING"],
        stored_settings(admin)["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"],
    ) == (True, 5)

    reopened = open_feature_settings(page_for, admin)
    expect(reopened.get_by_role("switch", name=SWITCH)).to_have_attribute("aria-checked", "true")
    expect(reopened.get_by_label(TIMEOUT_FIELD)).to_have_value("5")

    zero = reopened.get_by_label(TIMEOUT_FIELD)
    zero.fill("0")
    reopened.get_by_role("button", name="Save", exact=True).click()
    refusal = zero.evaluate("field => field.validationMessage")
    assert refusal, "the form took a timeout of 0 seconds without a word"
    stored = stored_settings(admin)["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"]
    assert stored == 5, f"a timeout of 0 seconds was saved as {stored}"

    after_zero = open_feature_settings(page_for, admin)
    after_zero.get_by_role("switch", name=SWITCH).click()
    expect(after_zero.get_by_label(TIMEOUT_FIELD)).to_have_count(0)
    save(after_zero)
    assert stored_settings(admin)["ENABLE_PROGRAMMATIC_TOOL_CALLING"] is False

    switched_off = open_feature_settings(page_for, admin)
    expect(switched_off.get_by_role("switch", name=SWITCH)).to_have_attribute(
        "aria-checked", "false"
    )
    expect(switched_off.get_by_label(TIMEOUT_FIELD)).to_have_count(0)


def test_a_program_shows_running_then_ran_with_its_code_and_output_after_a_reload(
    programs, page_for, admin, make_user, upstream, tmp_path: Path
):
    gate = tmp_path / "gate-open"
    question = f"is the harbour gate open? {uuid.uuid4().hex[:6]}"
    answering = reply.answering(question)
    upstream.queue(
        reply.tool_call("run_program", {"code": GATED_PROGRAM}, match=answering),
        reply.text("The gate is open.", match=answering),
    )
    account = make_user()
    source = GATE_TOOLS.replace("GATE", repr(str(gate)))
    with python_tool(admin, source, name="Harbour gate"):
        page = page_for(account)
        turn_on_tool(page, "Harbour gate")
        send(page, question)

        expect(program_step(page, "Running program")).to_be_visible()
        gate.touch()
        expect(program_step(page, "Ran program")).to_be_visible()
        expect_reply(page, "The gate is open.")

        program_step(page, "Ran program").click()
        expect(last_reply(page)).to_contain_text('call_tool("wait_for_gate"')
        expect(last_reply(page)).to_contain_text(PRINTED)

        reloaded = page_for(account, path=re.sub(r"^https?://[^/]+", "", page.url))
        expect_reply(reloaded, "The gate is open.")
        program_step(reloaded, "Ran program").click()
        expect(last_reply(reloaded)).to_contain_text('call_tool("wait_for_gate"')
        expect(last_reply(reloaded)).to_contain_text(PRINTED)


def test_a_failing_program_shows_failed_with_its_error(programs, page_for, make_user, upstream):
    question = f"divide the catch {uuid.uuid4().hex[:6]}"
    answering = reply.answering(question)
    upstream.queue(
        reply.tool_call("run_program", {"code": "print(12 / 0)"}, match=answering),
        reply.text("The program failed.", match=answering),
    )
    page = page_for(make_user())
    send(page, question)

    expect_reply(page, "The program failed.")
    failed = program_step(page, "Failed to run program")
    expect(failed).to_be_visible()
    failed.click()
    expect(last_reply(page)).to_contain_text("ZeroDivisionError")
