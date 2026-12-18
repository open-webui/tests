"""Regression: a failed reply was stored unfinished and replayed to the provider as an empty turn.

dbb17a572: when the provider answered with an error, the chat entrypoint stored the error on the
assistant message without `done`, so a reload showed a reply that never finished, and it
also cancelled the task queue. The next turn then rebuilt the conversation from the database
and sent the errored reply along as an assistant message with empty content. The fix stores the
error with `done: True` and leaves an errored reply without content out of the replayed history.

Twin of unit/chat/test_stream_error_close.py.

Discriminates: passes on bbfa876af; with dbb17a572's backend half reverted, the stored error has
no `done` and the second turn's provider request carries `{"role": "assistant", "content": ""}`.

open-webui/open-webui#34814: Continue Response on a reply whose provider dropped mid-stream kept the
old error on the stored message, so the recovered answer showed the failure under it after every
reload. Continuing now clears it, and a continuation that fails again stores its own error.

Discriminates (#34814): the continue test fails on dev c1f3b6fd1 (the stored message keeps the drop
error next to the continued answer) and passes with the fix.

open-webui/open-webui#36094: a reply the provider ended with the `error` finish reason was stored
finished with no error, or never finished when it was not streamed. An error the provider sent
alongside part of a streamed reply was dropped, and a tool call the provider ended that way still
ran. Fix PR open-webui/open-webui#36095 stores the provider's error, or a default one when it sent
only the status, keeps the text that arrived before it and does not run the call.

Discriminates (#36094): every #36094 test fails on dev 2730fe125 (no error is stored, the
non-streamed reply never finishes, the tool call runs and the provider is asked again) and passes
with the fix.
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness import raw_provider
from harness import upstream as reply
from harness.chat import NO_BACKGROUND_TASKS, ChatTurn, ask, send_message
from harness.inflight import wait_until_no_reply_runs
from harness.raw_provider import RAW_MODEL_ID, chunk, sse
from harness.second_provider import OPENAI_CONFIG
from harness.tool_calls import without_hidden_calls

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]


def _stored_chat(client: httpx.Client, chat_id: str) -> dict:
    fetched = client.get(f"/api/v1/chats/{chat_id}")
    assert fetched.status_code == 200, fetched.text
    return fetched.json()["chat"]


def wait_for_stored_error(client: httpx.Client, turn: ChatTurn, timeout: float = 30.0) -> dict:
    """The assistant message once its error is stored, without waiting on `done`."""
    deadline = time.monotonic() + timeout
    message: dict = {}
    while time.monotonic() < deadline:
        chat = _stored_chat(client, turn.chat_id)
        message = chat["history"]["messages"].get(turn.assistant_message_id, {})
        if message.get("error"):
            return message
        time.sleep(0.1)
    raise AssertionError(f"no error was stored on the reply; last stored state: {message}")


def wait_for_stored(client: httpx.Client, turn: ChatTurn, settled, timeout: float = 30.0) -> dict:
    """The assistant message once `settled` accepts it; a continued reply is stored done already."""
    deadline = time.monotonic() + timeout
    message: dict = {}
    while time.monotonic() < deadline:
        chat = _stored_chat(client, turn.chat_id)
        message = chat["history"]["messages"].get(turn.assistant_message_id, {})
        if settled(message):
            return message
        time.sleep(0.1)
    raise AssertionError(f"the reply never settled; last stored state: {message}")


def continue_reply(client: httpx.Client, turn: ChatTurn, prompt: str, partial: str) -> None:
    """Press Continue Response on the reply, as the web client sends it."""
    chat = _stored_chat(client, turn.chat_id)
    user_message = chat["history"]["messages"][turn.user_message_id]
    accepted = client.post(
        "/api/chat/completions",
        json={
            "model": reply.MOCK_MODEL_ID,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": partial},
            ],
            "stream": True,
            "chat_id": turn.chat_id,
            "id": turn.assistant_message_id,
            "assistant_message_id": turn.assistant_message_id,
            "parent_id": user_message["parentId"],
            "user_message": user_message,
            "session_id": "harness-continue",
            "background_tasks": NO_BACKGROUND_TASKS,
        },
    )
    assert accepted.status_code == 200, accepted.text


def replayed_roles_and_contents(request: dict) -> list[tuple[str, str]]:
    return [(entry["role"], entry.get("content")) for entry in reply.conversation(request)]


@pytest.fixture
def client(make_user):
    with make_user().client() as client:
        yield client


def test_a_failed_reply_is_stored_finished_with_its_error(client, upstream):
    prompt = f"hello? {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.error(500, "the provider is down", match=reply.answering(prompt)))
    failed = wait_for_stored_error(client, send_message(client, prompt))

    assert "the provider is down" in failed["error"]["content"]
    assert failed.get("done") is True, (
        f"the failed reply was stored without done, so a reload shows it still running: {failed}"
    )


def test_the_next_turn_does_not_replay_the_empty_failed_reply(client, upstream):
    tag = uuid.uuid4().hex[:8]
    first_prompt, second_prompt = f"hello? {tag}", f"hello again {tag}"
    upstream.queue(
        reply.error(500, "the provider is down", match=reply.answering(first_prompt)),
        reply.text("back again", match=reply.answering(second_prompt)),
    )
    failed_turn = send_message(client, first_prompt)
    wait_for_stored_error(client, failed_turn)

    _, answer = ask(
        client,
        second_prompt,
        chat_id=failed_turn.chat_id,
        parent_id=failed_turn.assistant_message_id,
    )

    assert answer["content"] == "back again"
    [second_request] = [
        body for body in upstream.chat_requests() if reply.answering(second_prompt)(body)
    ]
    assert replayed_roles_and_contents(second_request) == [
        ("user", first_prompt),
        ("user", second_prompt),
    ], "the failed reply was replayed to the provider as an empty assistant turn"


def test_an_answered_turn_is_still_replayed(client, upstream):
    tag = uuid.uuid4().hex[:8]
    first_prompt, second_prompt = f"first question {tag}", f"second question {tag}"
    upstream.queue(
        reply.text("first answer", match=reply.answering(first_prompt)),
        reply.text("second answer", match=reply.answering(second_prompt)),
    )
    first_turn, _ = ask(client, first_prompt)

    ask(
        client,
        second_prompt,
        chat_id=first_turn.chat_id,
        parent_id=first_turn.assistant_message_id,
    )

    [second_request] = [
        body for body in upstream.chat_requests() if reply.answering(second_prompt)(body)
    ]
    assert replayed_roles_and_contents(second_request) == [
        ("user", first_prompt),
        ("assistant", "first answer"),
        ("user", second_prompt),
    ]


def test_continuing_a_dropped_reply_clears_its_error(client, upstream):
    prompt = f"tell a tale {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.text(["Once ", "upon ", "a time"], hang_up_after=1, match=answering),
        reply.text([" there ", "was ", "a fox."], match=answering),
    )
    dropped_turn = send_message(client, prompt)
    dropped = wait_for_stored_error(client, dropped_turn)

    continue_reply(client, dropped_turn, prompt, dropped["content"])
    continued = wait_for_stored(
        client, dropped_turn, lambda message: message.get("content", "").endswith("a fox.")
    )

    assert not continued.get("error"), (
        f"the continued answer still shows the failed attempt's error: {continued['error']}"
    )


def test_a_continuation_that_fails_again_stores_its_own_error(client, upstream):
    prompt = f"tell another tale {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.text(["Once ", "upon ", "a time"], hang_up_after=1, match=answering),
        reply.error(500, "the provider is down again", match=answering),
    )
    dropped_turn = send_message(client, prompt)
    dropped = wait_for_stored_error(client, dropped_turn)

    continue_reply(client, dropped_turn, prompt, dropped["content"])
    failed_again = wait_for_stored(
        client,
        dropped_turn,
        lambda message: "down again" in (message.get("error") or {}).get("content", ""),
    )

    assert failed_again.get("done") is True


# --- open-webui/open-webui#36094: a reply the provider ends with an error status --------------

PARTIAL_TEXT = "The first half of the answer"


@pytest.fixture
def raw(admin, preserve, listener) -> raw_provider.RawProvider:
    preserve(OPENAI_CONFIG)
    return raw_provider.connect(admin, listener)


def _ask_raw(admin, raw, prompt: str, **options) -> dict:
    """The stored reply once its run has ended: a provider error marks it done before its text."""
    with admin.client() as client:
        turn, _ = ask(client, prompt, model=RAW_MODEL_ID, **options)
        wait_until_no_reply_runs(client, turn.chat_id)
        return _stored_chat(client, turn.chat_id)["history"]["messages"][turn.assistant_message_id]


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "non-streamed"])
def test_a_reply_ending_with_an_error_status_shows_an_error(client, upstream, stream):
    prompt = f"say nothing {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("", finish_reason="error", match=reply.answering(prompt)))

    _, failed = ask(client, prompt, stream=stream)

    assert failed.get("error"), f"the failed reply shows no error: {failed}"


def test_a_provider_error_sent_with_part_of_a_streamed_reply_is_shown(admin, raw):
    error = {"code": 502, "message": "the provider overloaded"}
    raw.stream(
        sse(
            chunk({"role": "assistant", "content": PARTIAL_TEXT}),
            chunk({"content": ""}, "error", error=error),
        )
    )

    failed = _ask_raw(admin, raw, f"tell me everything {uuid.uuid4().hex[:8]}")

    assert "the provider overloaded" in str(failed.get("error")), (
        f"the provider's error was dropped: {failed}"
    )
    assert failed["content"] == PARTIAL_TEXT


def test_a_non_streamed_reply_keeps_its_text_next_to_the_provider_error(admin, raw):
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": PARTIAL_TEXT},
        "finish_reason": "error",
        "error": {"code": 502, "message": "the provider overloaded"},
    }
    raw.complete({"object": "chat.completion", "model": RAW_MODEL_ID, "choices": [choice]})

    failed = _ask_raw(admin, raw, f"tell me everything {uuid.uuid4().hex[:8]}", stream=False)

    assert "the provider overloaded" in str(failed.get("error")), (
        f"the provider's error was dropped: {failed}"
    )
    assert failed["content"] == PARTIAL_TEXT, f"the text before the error was lost: {failed}"


def test_a_tool_call_the_provider_ends_with_an_error_status_is_not_run(client, upstream):
    prompt = f"what time is it? {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, finish_reason="error", match=answering)
    )

    _, failed = ask(client, prompt)

    results = [
        item["output"][0]["text"]
        for item in without_hidden_calls(failed["output"])
        if item["type"] == "function_call_output"
    ]
    assert not any("current_timestamp" in result for result in results), (
        f"the tool call ran: {results}"
    )
    asked = [request for request in upstream.chat_requests() if answering(request)]
    assert len(asked) == 1, f"the provider was asked again after its error: {len(asked)} requests"
    assert failed.get("error"), f"the failed reply shows no error: {failed}"
