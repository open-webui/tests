"""Regression: with Redis, the copy of a running reply was written again in full at every tool step.

open-webui/open-webui#35446, fix PR #35485. With Redis, Open WebUI keeps a copy of each running
reply so a page opened or reloaded mid-reply shows the reply so far. New text is appended to that
copy, but at every tool call starting and finishing, every tool result and every think block the
whole copy was written again: about five full rewrites per tool call, so a 2 MB agent reply wrote
over 200 MB into Redis. An operator expects the writes to stay in proportion to the reply: each
step adds what is new.

One instance runs on a real Redis; `harness.redis_monitor` records every command it sends. A
workspace tool returns a large result, and the scripted model writes a few sentences and calls
it, round after round: from a Chat Completions connection, with reasoning before each call, and
from a Responses API connection. The bytes written to the reply's copy (full writes plus appends)
are compared with the size of the finished reply. A page opened mid-reply must still see every
tool result and the text so far, read from that copy.

Discriminates: passes on PR #35485 (75e033d04), fails on dev f28453104 (with twelve tool calls
the copy takes thirty to fifty-five times the reply's size in writes, where the fix takes two).
The mid-reply test passes on both.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Iterator

import pytest

from harness import backends
from harness import responses_provider as responses_api
from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import send_message, wait_for_reply
from harness.instance import LaunchedInstance
from harness.listener import listening
from harness.python_tools import python_tool
from harness.redis_monitor import RedisRecorder, recording
from harness.tool_calls import without_hidden_calls
from harness.upstream import MOCK_MODEL_ID

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

LIVE_COPY_KEY = "open-webui:tasks:response_streams:"
TOOL_ROUNDS = 12
RESULT_SIZE = 20_000
# appends carry an event wrapper per piece of text; a full rewrite per step costs a reply per step
MAX_WRITES_PER_REPLY_BYTE = 6
ANSWER = ["first-piece ", "of the answer, ", "then the rest ", "last-piece"]

READING_TOOL = f'''
class Tools:
    async def read_page(self, page: int) -> str:
        """Read one page of the archive."""
        line = f"page {{page}}: the archive keeps every record of the year in order. "
        return (line * ({RESULT_SIZE} // len(line) + 1))[:{RESULT_SIZE}]
'''


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    with backends.redis_server() as url:
        yield url


@pytest.fixture(scope="module")
def live_instance(instance_with, redis_url) -> LaunchedInstance:
    return instance_with({"REDIS_URL": redis_url, "WEBSOCKET_MANAGER": "redis"})


@pytest.fixture(scope="module")
def monitor(redis_url) -> Iterator[RedisRecorder]:
    with recording(redis_url) as recorder:
        yield recorder


@pytest.fixture(scope="module")
def responses_provider(live_instance) -> Iterator[responses_api.ResponsesProvider]:
    with listening() as service, admin_of(live_instance).client() as client:
        yield responses_api.connect_responses(client, service)


@pytest.fixture(scope="module")
def reading_tool(live_instance) -> Iterator[str]:
    with python_tool(admin_of(live_instance), READING_TOOL) as tool_id:
        yield tool_id


def _step_text(page: int) -> list[str]:
    return [f"Step {page}: ", "I will read ", f"page {page} ", "of the archive next. "]


def _queue_completions_rounds(
    upstream, prompt: str, rounds: int, reasoning: bool = False, **answer_options
) -> None:
    """`rounds` steps of a few sentences then a call to read the next page, then an answer."""
    answering = reply.answering(prompt)
    steps = [
        reply.tool_call(
            "read_page",
            {"page": page},
            call_id=f"call_{page}",
            content=_step_text(page),
            reasoning=f"Page {page} should hold the next records." if reasoning else None,
            match=answering,
        )
        for page in range(rounds)
    ]
    upstream.queue(*steps, reply.text(ANSWER, match=answering, **answer_options))


def _queue_responses_rounds(provider: responses_api.ResponsesProvider, rounds: int) -> None:
    steps = [
        responses_api.events_stream(
            *responses_api.message(*_step_text(page), item_id=f"msg_{page}"),
            *responses_api.function_call(
                "read_page", {"page": page}, call_id=f"call_{page}", index=1
            ),
            responses_api.completed(response_id=f"resp_{page}"),
        )
        for page in range(rounds)
    ]
    answer = responses_api.events_stream(
        *responses_api.message(*ANSWER, item_id="msg_answer"),
        responses_api.completed(response_id="resp_answer"),
    )
    provider.answer(*steps, answer)


def _bytes_written_to_live_copy(monitor: RedisRecorder) -> tuple[int, int]:
    """Bytes of full writes and of appends sent to any reply's live copy so far."""
    full = sum(len(args[1]) for args in monitor.sent("SET") if args[0].startswith(LIVE_COPY_KEY))
    # EVAL script numkeys key expected-size delta ttl
    appended = sum(
        len(args[4])
        for args in monitor.sent("EVAL")
        if len(args) > 4 and args[2].startswith(LIVE_COPY_KEY)
    )
    return full, appended


@pytest.mark.parametrize("provider", ["chat completions", "reasoning", "responses api"])
def test_the_live_copy_of_an_agent_reply_takes_writes_in_proportion_to_the_reply(
    provider, live_instance, monitor, responses_provider, reading_tool
):
    prompt = f"read the archive page by page ({provider})"
    live_instance.upstream.reset()
    model = MOCK_MODEL_ID
    if provider == "responses api":
        model = responses_api.RESPONSES_MODEL
        _queue_responses_rounds(responses_provider, TOOL_ROUNDS)
    else:
        _queue_completions_rounds(
            live_instance.upstream, prompt, TOOL_ROUNDS, reasoning=provider == "reasoning"
        )
    monitor.clear()
    # the connection's models are open to the admin; a plain account would need a grant per model
    with admin_of(live_instance).client() as client:
        turn = send_message(client, prompt, model=model, tool_ids=[reading_tool])
        message = wait_for_reply(client, turn, timeout=120)

    output = without_hidden_calls(message["output"])
    results = [item for item in output if item["type"] == "function_call_output"]
    assert len(results) == TOOL_ROUNDS, f"expected {TOOL_ROUNDS} tool results, got {len(results)}"
    assert "last-piece" in message["content"], f"the reply did not finish: {message['content']!r}"
    reply_size = len(json.dumps(message["output"]))
    full, appended = _bytes_written_to_live_copy(monitor)
    assert full + appended, "the instance wrote no live copy to Redis; the check proves nothing"
    assert full + appended <= MAX_WRITES_PER_REPLY_BYTE * reply_size, (
        f"a {reply_size / 1e3:.0f} KB reply with {TOOL_ROUNDS} tool calls wrote "
        f"{(full + appended) / 1e6:.1f} MB to its live copy in Redis ({full / 1e6:.1f} MB in "
        f"full rewrites, {appended / 1e6:.2f} MB appended), "
        f"{(full + appended) / reply_size:.0f} times the reply"
    )


def test_a_chat_opened_mid_reply_shows_every_tool_result_and_the_text_so_far(
    live_instance, reading_tool
):
    prompt = "read three pages and answer"
    rounds = 3
    live_instance.upstream.reset()
    held = threading.Event()
    # the answer stops after its first piece until the test has read the chat
    _queue_completions_rounds(
        live_instance.upstream, prompt, rounds, reasoning=True, hold=held, hold_after=2
    )
    try:
        with create_user(live_instance).client() as client:
            turn = send_message(client, prompt, tool_ids=[reading_tool])
            opened = _wait_for_answer_mid_reply(client, turn.chat_id, turn.assistant_message_id)
            held.set()
            finished = wait_for_reply(client, turn, timeout=60)
    finally:
        held.set()

    assert not opened.get("done"), "the reply had already finished; nothing was read mid-reply"
    shown = without_hidden_calls(opened["output"])
    results = [item for item in shown if item["type"] == "function_call_output"]
    assert len(results) == rounds, (
        f"a chat opened mid-reply showed {len(results)} of the {rounds} tool results so far"
    )
    for page, result in enumerate(results):
        assert f"page {page}:" in json.dumps(result), f"tool result {page} was shown wrong"
    assert "Step 2: I will read page 2" in json.dumps(shown), (
        "a chat opened mid-reply lost the text written before the last tool call"
    )
    assert opened["content"].rstrip().endswith("first-piece"), (
        f"a chat opened mid-reply did not end with the text so far: {opened['content'][-200:]!r}"
    )
    assert "last-piece" in finished["content"]


def _wait_for_answer_mid_reply(client, chat_id: str, message_id: str, timeout: float = 60) -> dict:
    """The running reply as a page opening the chat reads it, once the answer has started."""
    deadline = time.monotonic() + timeout
    message: dict = {}
    while time.monotonic() < deadline:
        opened = client.get(f"/api/v1/chats/{chat_id}")
        assert opened.status_code == 200, opened.text
        message = opened.json()["chat"]["history"]["messages"].get(message_id, {})
        if "first-piece" in (message.get("content") or "") or message.get("done"):
            return message
        time.sleep(0.1)
    raise AssertionError(f"the answer never started; last state read: {message}")
