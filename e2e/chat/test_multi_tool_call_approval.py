"""Regression: with tool approval on, only the first of several calls in a turn could be allowed.

Fix `35dda256f` (open-webui/open-webui#31315, issue open-webui/open-webui#29293): when the model
called two tools in one turn, only the first got Allow and Deny buttons; the second stayed on
"Executing..." for good, never ran, and the reply never finished. Every call now gets its own
approval in turn. Browser twin of integration/chat/test_multi_tool_call_approval.py. Runs in the
main chat and in a side chat (`utils/chat_surface.py`).

Regression (open-webui/open-webui#36632): steps that fold into one row (two calls in a turn, or the
model's thinking and its call) show Allow and Deny on that row while a call waits. Enter or Space
on them only opened or closed the row, and the call kept waiting, while a click answered it. Reached
with the keyboard from the message box, Enter and Space on Allow and Deny answer the call as a
click does and leave the row closed. This test runs in the main chat only, as a side chat shows the
same row.

Discriminates: passes on dev efe63bd34; with 35dda256f reverted in a backend copy (on the clean
build) the test fails: after the first Allow the second call is never put up for approval. The
#36632 test fails on the dev ee4b7d5e0 build (Enter on Allow opens the row and allows nothing)
and passes with fix 65b451a36e applied to that build.
"""

from __future__ import annotations

import time
import uuid

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from utils.chat_surface import MAIN_CHAT, ChatSurface
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    conversation,
    expect_reply,
    send,
    set_tool_approval_mode,
)

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
APPROVAL_WAIT = 20.0
REJECTED = "Error: tool call rejected by user."


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        client.post(
            CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True}
        ).raise_for_status()


def _call_statuses(client) -> dict:
    """Every call's status in the account's latest reply; none until the server has stored the
    chat, which comes a moment after the page sent a new chat's first message."""
    chats = client.get("/api/v1/chats/").json()
    if not chats:
        return {}
    history = client.get(f"/api/v1/chats/{chats[0]['id']}").json()["chat"]["history"]
    output = history["messages"][history["currentId"]].get("output") or []
    return {
        item.get("call_id"): item.get("status")
        for item in output
        if item.get("type") == "function_call"
    }


def _wait_for_call(account, call_id: str, status: str) -> dict:
    """Wait for the server to store `call_id` of the account's latest reply as `status`; returns
    every call's status as last read."""
    deadline = time.monotonic() + APPROVAL_WAIT
    statuses: dict = {}
    with account.client() as client:
        while time.monotonic() < deadline:
            statuses = _call_statuses(client)
            if statuses.get(call_id) == status:
                break
            time.sleep(0.2)
    return statuses


def _wait_until_second_call_is_asked(account) -> None:
    """Wait for the server to put the second call up for approval, so the next Allow is its."""
    statuses = _wait_for_call(account, "call_2", "pending")
    if statuses.get("call_2") != "pending":
        raise AssertionError(
            f"after the first Allow the second call never asked for approval: {statuses} (#29293)"
        )


def test_both_calls_of_a_turn_are_allowed_one_after_the_other(
    tool_approval_on, chat_for, make_user, upstream
):
    question = f"what time is it twice? {uuid.uuid4().hex[:6]}"
    calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": "get_current_timestamp", "arguments": "{}"},
        }
        for call_id in ("call_1", "call_2")
    ]
    upstream.queue(
        reply.Reply(tool_calls=calls, match=reply.answering(question)),
        reply.text("Checked the clock twice.", match=reply.answering(question)),
    )
    account = make_user()
    chat = chat_for(account)
    set_tool_approval_mode(chat, "Ask for approval")

    send(chat, question)
    allow = conversation(chat).get_by_role("button", name="Allow", exact=True)
    expect(allow).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
    allow.click()
    _wait_until_second_call_is_asked(account)
    expect(allow).to_be_enabled()
    allow.click()

    expect_reply(chat, "Checked the clock twice.")
    tool_results = [
        entry.get("tool_call_id")
        for entry in reply.conversation(upstream.chat_requests()[-1])
        if entry["role"] == "tool"
    ]
    assert tool_results == ["call_1", "call_2"]


def _time_call(call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "get_current_timestamp", "arguments": "{}"},
    }


def _tool_results(upstream, question: str) -> dict:
    """What the model was told each call returned, in the last request answering `question`."""
    final = [body for body in upstream.chat_requests() if reply.answering(question)(body)][-1]
    return {
        entry.get("tool_call_id"): str(entry["content"])
        for entry in reply.conversation(final)
        if entry["role"] == "tool"
    }


def _press_on(chat: ChatSurface, name: str, key: str) -> None:
    """From the message box, Shift+Tab to the waiting call's `name` button and press `key`."""
    button = conversation(chat).get_by_role("button", name=name, exact=True)
    expect(button).to_have_count(1)
    expect(chat_input(chat)).to_be_focused()
    for _ in range(40):
        if button.evaluate("(element) => element === document.activeElement"):
            break
        chat.page.keyboard.press("Shift+Tab")
    expect(button, f"Shift+Tab from the message box never reached {name}").to_be_focused()
    chat.page.keyboard.press(key)


def _expect_call(account, call_id: str, status: str, failure: str) -> None:
    statuses = _wait_for_call(account, call_id, status)
    assert statuses.get(call_id) == status, f"{failure}: {statuses}"


def _think_then_check_the_time(chat: ChatSurface, upstream, call_id: str, answer: str) -> str:
    """Send a question the model thinks about before its one call; returns the question."""
    question = f"think, then check the time {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.Reply(
            reasoning="The clock will tell.",
            tool_calls=[_time_call(call_id)],
            match=reply.answering(question),
        ),
        reply.text(answer, match=reply.answering(question)),
    )
    send(chat, question)
    return question


@pytest.mark.chat_surfaces(MAIN_CHAT)
def test_enter_and_space_on_a_grouped_rows_allow_and_deny_answer_the_call(
    tool_approval_on, chat_for, make_user, upstream
):
    """open-webui/open-webui#36632: Enter or Space on Allow or Deny in the row that groups a
    reply's steps only opened or closed the row, so a keyboard user could not answer the call."""
    account = make_user()
    chat = chat_for(account)
    set_tool_approval_mode(chat, "Ask for approval")

    twice = f"what time is it twice? {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.Reply(
            tool_calls=[_time_call("call_1"), _time_call("call_2")], match=reply.answering(twice)
        ),
        reply.text("Checked the clock twice.", match=reply.answering(twice)),
    )
    send(chat, twice)
    _expect_call(account, "call_1", "pending", "the first call never asked for approval")
    row = (
        conversation(chat)
        .get_by_role("button")
        .filter(has=chat.page.get_by_role("button", name="Allow", exact=True))
    )
    expect(row).to_have_attribute("aria-expanded", "false")

    _press_on(chat, "Allow", "Enter")
    _expect_call(
        account,
        "call_1",
        "completed",
        "Enter on Allow in the row of two calls did not allow the first call "
        "(open-webui/open-webui#36632)",
    )
    _expect_call(account, "call_2", "pending", "the second call never asked for approval")
    expect(row, "Enter on Allow opened the row, which a click leaves closed").to_have_attribute(
        "aria-expanded", "false"
    )
    # the answered button leaves the focus on the page; Focus Chat Input brings it back
    chat.page.keyboard.press("Shift+Escape")
    _press_on(chat, "Deny", " ")
    _expect_call(
        account,
        "call_2",
        "rejected",
        "Space on Deny in the row of two calls did not deny the second call "
        "(open-webui/open-webui#36632)",
    )
    expect_reply(chat, "Checked the clock twice.")
    results = _tool_results(upstream, twice)
    assert results["call_1"] != REJECTED, f"the model was told the allowed call failed: {results}"
    assert results["call_2"] == REJECTED, f"the model was not told of the denial: {results}"

    # a model that thinks before a single call shows its thinking and the call in one row too
    allowed = _think_then_check_the_time(chat, upstream, "call_3", "Thought, then checked.")
    _expect_call(account, "call_3", "pending", "the call after thinking never asked for approval")
    _press_on(chat, "Allow", " ")
    _expect_call(
        account,
        "call_3",
        "completed",
        "Space on Allow in the row of thinking and a call did not allow the call "
        "(open-webui/open-webui#36632)",
    )
    expect_reply(chat, "Thought, then checked.")
    assert _tool_results(upstream, allowed)["call_3"] != REJECTED

    denied = _think_then_check_the_time(chat, upstream, "call_4", "Thought, then was refused.")
    _expect_call(account, "call_4", "pending", "the call after thinking never asked for approval")
    _press_on(chat, "Deny", "Enter")
    _expect_call(
        account,
        "call_4",
        "rejected",
        "Enter on Deny in the row of thinking and a call did not deny the call "
        "(open-webui/open-webui#36632)",
    )
    expect_reply(chat, "Thought, then was refused.")
    assert _tool_results(upstream, denied)["call_4"] == REJECTED
