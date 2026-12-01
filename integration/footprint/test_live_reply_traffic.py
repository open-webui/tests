"""Regression: a running reply resent the whole reply so far to tabs and to Redis, step after step.

While a reply streams, a tab should receive only what is new, so what a tab receives grows with
the reply's size and not with its size times its length. Four cases broke that, each pinned to its
issue and fix PR:

- open-webui#35445 (fix PR #35471): every other tab showing the chat (a second tab of the same
  person, a reload, another viewer) got the whole reply about seven times a second, and with
  `WEBSOCKET_MANAGER=redis` those copies were also published to Redis with no other tab open.
- open-webui#35448, Continue (fix PR #35472): after Continue on an agent reply, the person's own
  tab got the whole reply again at every step of every tool call.
- open-webui#35448, think tags (fix PR #35473): with a model that writes its reasoning in
  `<think>` tags and calls tools, the own tab got the whole reply at each think block.
- open-webui#35450 (PR #35472 fixes part of it): with Tool Permissions on Ask, every approval
  resent the whole reply to the own tab several times.

Each test drives a reply of many small steps on top of a large reply and measures, over the
events a tab (or Redis) gets for that reply, how many bytes arrive per byte of the finished reply.
Sending only what is new costs about one byte per byte plus a little framing; a whole copy per
step costs one more reply per step. A second tab of the same person gets the person's own updates
and the chat's, so it may get twice what the sending tab gets.

Discriminates: every test fails on upstream dev f28453104. The second tab test (8.7 times the
reply on dev) and the Redis test (8.8 times) pass on PR #35471's 01bf88df2, the Continue test
(20.7 times) on PR #35472's 45bf2d3a6 and the think tag test (11.5 times) on PR #35473's
7c839b5fa. The approval test (27.7 times) stays red on 45bf2d3a6 (16.5 times): the server still
sends the tab the whole reply several times per approval, as that PR says itself, so it stays
red until the rest of #35450 is fixed.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Iterator

import pytest

from harness import backends
from harness import upstream as reply
from harness.actors import create_user
from harness.chat import ChatTurn, ask, send_message, wait_for_reply
from harness.python_tools import python_tool
from harness.redis_monitor import recording
from harness.socket_client import SocketSession, connected

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
# what a tab may receive per byte of the finished reply: the reply once, framing and a spare copy
ALLOWED_RATIO = 3.0
WAIT = 60.0

TOOL_RESULT_BYTES = 12_000
BULKY_TOOL = f'''
class Tools:
    async def fetch_report(self, part: int) -> str:
        """Fetch one part of the quarterly report.

        :param part: The part to fetch
        """
        return f"part {{part}}: " + "figures " * {TOOL_RESULT_BYTES // 8}
'''


def _tagged(prompt: str) -> str:
    return f"{prompt} ({uuid.uuid4().hex[:8]})"


def _long_text(pieces: int, size: int = 1_000) -> list[str]:
    return [f"[{index}] " + "lorem ipsum " * (size // 12) for index in range(pieces)]


def _received(tab: SocketSession, chat_id: str, message_id: str) -> list[dict]:
    """Every event the tab got about this reply, whole, as the server sent it."""
    return [
        entry
        for entry in list(tab.events)
        if entry.get("chat_id") == chat_id and entry.get("message_id") == message_id
    ]


def _size(entries: list[dict]) -> int:
    return sum(len(json.dumps(entry)) for entry in entries)


def _reply_size(message: dict) -> int:
    return len(json.dumps(message.get("output") or [])) + len(message.get("content") or "")


def _wait_until_idle(tab: SocketSession, chat_id: str) -> None:
    """The server marks the chat idle after the reply's last event."""
    tab.wait_for(chat_id, "chat:active", timeout=WAIT, active=False)


def _report_part_call(part: int) -> reply.Reply:
    return reply.tool_call("fetch_report", {"part": part}, call_id=f"call_{part}")


@pytest.fixture
def bulky_tool(admin) -> Iterator[str]:
    with python_tool(admin, BULKY_TOOL, name="Quarterly report") as tool_id:
        yield tool_id


def _start_chat(client, upstream, prompt: str) -> ChatTurn:
    upstream.queue(reply.text("Ready.", match=reply.answering(prompt)))
    turn, message = ask(client, prompt)
    assert message["content"] == "Ready.", message
    return turn


# --- other tabs and Redis (#35445) ----------------------------------------------------------


def test_a_second_tab_receives_a_long_reply_about_once(make_user, upstream):
    person = make_user()
    with person.client() as client:
        first = _start_chat(client, upstream, _tagged("hello"))
        prompt = _tagged("write a long essay")
        upstream.queue(reply.text(_long_text(200), chunk_delay=0.02, match=reply.answering(prompt)))
        with connected(person) as sending, connected(person) as other:
            joined = other.call("events:chat", {"chat_id": first.chat_id, "data": {"type": "join"}})
            assert joined is not False, f"the second tab could not open the chat: {joined}"
            turn = send_message(
                client,
                prompt,
                chat_id=first.chat_id,
                parent_id=first.assistant_message_id,
                session_id=sending.sid,
            )
            message = wait_for_reply(client, turn, timeout=WAIT)
            _wait_until_idle(sending, turn.chat_id)
            _wait_until_idle(other, turn.chat_id)
            sent = _size(_received(sending, turn.chat_id, turn.assistant_message_id))
            got = _size(_received(other, turn.chat_id, turn.assistant_message_id))

    reply_size = _reply_size(message)
    assert reply_size > 150_000, f"the reply came out shorter than scripted: {reply_size} bytes"
    assert sent <= ALLOWED_RATIO * reply_size, (
        f"the sending tab got {sent} bytes for a {reply_size} byte reply"
    )
    # the other tab gets the person's own updates and the chat's, so two streams of new text
    assert got <= 2 * ALLOWED_RATIO * reply_size, (
        f"a second tab showing the chat got {got} bytes for a {reply_size} byte reply, "
        f"{got / reply_size:.1f} times its size, while the sending tab got {sent} (#35445)"
    )


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    with backends.redis_server() as url:
        yield url


@pytest.mark.slow
def test_a_reply_nobody_else_watches_is_published_to_redis_about_once(instance_with, redis_url):
    on_redis = instance_with({"REDIS_URL": redis_url, "WEBSOCKET_MANAGER": "redis"})
    person = create_user(on_redis)
    with person.client() as client:
        prompt = _tagged("write a long essay")
        on_redis.upstream.queue(
            reply.text(_long_text(200), chunk_delay=0.02, match=reply.answering(prompt))
        )
        with connected(person) as sending, recording(redis_url) as redis:
            turn = send_message(client, prompt, session_id=sending.sid)
            message = wait_for_reply(client, turn, timeout=WAIT)
            _wait_until_idle(sending, turn.chat_id)
            published = sum(
                len(args[1]) for args in redis.sent("PUBLISH") if turn.chat_id in args[1]
            )

    reply_size = _reply_size(message)
    assert reply_size > 150_000, f"the reply came out shorter than scripted: {reply_size} bytes"
    assert published > 0, "nothing about the reply went through Redis, so the check is void"
    assert published <= ALLOWED_RATIO * reply_size, (
        f"a reply with only its own tab open published {published} bytes to Redis for a "
        f"{reply_size} byte reply, {published / reply_size:.1f} times its size (#35445)"
    )


# --- the person's own tab (#35448, #35450) --------------------------------------------------


def test_continuing_an_agent_reply_sends_the_tab_only_what_is_new(make_user, upstream, bulky_tool):
    person = make_user()
    prompt = _tagged("summarise the quarterly report")
    upstream.queue(reply.text(_long_text(100, 2_000), match=reply.answering(prompt)))
    with person.client() as client:
        turn, first = ask(client, prompt, tool_ids=[bulky_tool])
        parts = 8
        upstream.queue(
            *[
                reply.Reply(
                    content=[f" Checking part {part}."],
                    tool_calls=_report_part_call(part).tool_calls,
                    match=reply.answering(prompt),
                )
                for part in range(1, parts + 1)
            ],
            reply.text(" All parts agree.", match=reply.answering(prompt)),
        )
        with connected(person) as tab:
            _continue(client, turn, first, session_id=tab.sid, tool_ids=[bulky_tool])
            message = _wait_for_more(client, turn, first)
            _wait_until_idle(tab, turn.chat_id)
            got = _size(_received(tab, turn.chat_id, turn.assistant_message_id))

    calls = [item for item in message["output"] if item.get("type") == "function_call_output"]
    assert len(calls) == parts, f"the continued reply ran {len(calls)} of {parts} tool calls"
    reply_size = _reply_size(message)
    assert got <= ALLOWED_RATIO * reply_size, (
        f"after Continue the tab got {got} bytes for a {reply_size} byte reply, "
        f"{got / reply_size:.1f} times its size, over {parts} tool calls (#35448)"
    )


def _continue(client, turn: ChatTurn, message: dict, **extra) -> None:
    """Press Continue on the reply, as the web client sends it."""
    chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
    user_message = chat["history"]["messages"][turn.user_message_id]
    payload = {
        "model": reply.MOCK_MODEL_ID,
        "messages": [
            {"role": "user", "content": user_message["content"]},
            {"role": "assistant", "content": message["content"]},
        ],
        "stream": True,
        "chat_id": turn.chat_id,
        "id": turn.assistant_message_id,
        "assistant_message_id": turn.assistant_message_id,
        "parent_id": user_message["parentId"],
        "user_message": user_message,
        "background_tasks": {},
        **extra,
    }
    accepted = client.post("/api/chat/completions", json=payload)
    assert accepted.status_code == 200, accepted.text


def _wait_for_more(client, turn: ChatTurn, before: dict) -> dict:
    """The stored reply once a continuation has grown it and finished."""
    deadline = time.monotonic() + WAIT
    message: dict = {}
    while time.monotonic() < deadline:
        chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
        message = chat["history"]["messages"][turn.assistant_message_id]
        if message.get("done") and len(message.get("output") or []) > len(before["output"]):
            return message
        time.sleep(0.1)
    raise AssertionError(f"the continued reply never finished; last stored state: {message}")


def test_think_tags_around_tool_calls_send_the_tab_only_what_is_new(
    make_user, upstream, bulky_tool
):
    person = make_user()
    prompt = _tagged("check the quarterly report")
    parts = 8
    upstream.queue(
        *[
            reply.Reply(
                content=[
                    "<think>",
                    f"Part {part} is next, ",
                    "so fetch it.",
                    "</think>",
                    f"Fetching part {part}.",
                ],
                tool_calls=_report_part_call(part).tool_calls,
                match=reply.answering(prompt),
            )
            for part in range(1, parts + 1)
        ],
        reply.text(
            ["<think>", "All read.", "</think>", "All parts agree."], match=reply.answering(prompt)
        ),
    )
    with person.client() as client, connected(person) as tab:
        turn = send_message(client, prompt, session_id=tab.sid, tool_ids=[bulky_tool])
        message = wait_for_reply(client, turn, timeout=WAIT)
        _wait_until_idle(tab, turn.chat_id)
        got = _size(_received(tab, turn.chat_id, turn.assistant_message_id))

    kinds = [item.get("type") for item in message["output"]]
    assert kinds.count("function_call_output") == parts, f"the reply ran {kinds}"
    assert kinds.count("reasoning") >= parts, f"the think blocks were not taken apart: {kinds}"
    reply_size = _reply_size(message)
    assert got <= ALLOWED_RATIO * reply_size, (
        f"with think tags the tab got {got} bytes for a {reply_size} byte reply, "
        f"{got / reply_size:.1f} times its size, over {parts} tool calls (#35448)"
    )


@pytest.fixture
def ask_for_approval(admin, preserve):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, saved.text


def test_each_approval_sends_the_tab_only_what_is_new(
    ask_for_approval, make_user, upstream, bulky_tool
):
    person = make_user()
    prompt = _tagged("go through the quarterly report")
    parts = 8
    upstream.queue(
        reply.Reply(
            content=_long_text(60, 2_000),
            tool_calls=_report_part_call(1).tool_calls,
            match=reply.answering(prompt),
        ),
        *[_approved_step(part, prompt) for part in range(2, parts + 1)],
        reply.text(" All parts agree.", match=reply.answering(prompt)),
    )
    with person.client() as client, connected(person) as tab:
        turn = send_message(
            client,
            prompt,
            session_id=tab.sid,
            tool_ids=[bulky_tool],
            params={"tool_approval_mode": "ask"},
        )
        for part in range(1, parts + 1):
            _wait_until_pending(client, turn, f"call_{part}")
            allowed = client.post(
                f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
                json={"call_id": f"call_{part}", "action": "approve"},
            )
            assert allowed.status_code == 200, allowed.text
        message = wait_for_reply(client, turn, timeout=WAIT)
        _wait_until_idle(tab, turn.chat_id)
        got = _size(_received(tab, turn.chat_id, turn.assistant_message_id))

    calls = [item for item in message["output"] if item.get("type") == "function_call_output"]
    assert len(calls) == parts, f"the reply ran {len(calls)} of {parts} approved calls"
    reply_size = _reply_size(message)
    assert got <= ALLOWED_RATIO * reply_size, (
        f"over {parts} approvals the tab got {got} bytes for a {reply_size} byte reply, "
        f"{got / reply_size:.1f} times its size (#35450)"
    )


def _approved_step(part: int, prompt: str) -> reply.Reply:
    return reply.Reply(
        content=[f" Checking part {part}."],
        tool_calls=_report_part_call(part).tool_calls,
        match=reply.answering(prompt),
    )


def _wait_until_pending(client, turn: ChatTurn, call_id: str) -> None:
    deadline = time.monotonic() + WAIT
    seen: dict = {}
    while time.monotonic() < deadline:
        chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
        output = chat["history"]["messages"][turn.assistant_message_id].get("output") or []
        seen = {
            item.get("call_id"): item.get("status")
            for item in output
            if item.get("type") == "function_call"
        }
        if seen.get(call_id) == "pending":
            return
        time.sleep(0.1)
    raise AssertionError(f"{call_id} never waited for approval; the calls stood at {seen}")
