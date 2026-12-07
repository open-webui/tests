"""Regression: one busy chat with many due timers held back every other timer on the instance.

Issue open-webui/open-webui#35655. The timers of a chat that is still replying wait and are
checked again every second, and only 10 timers are picked up per check. They kept the earliest
due time, so 10 or more of them took every slot on every check and a timer in another user's idle
chat never fired until that reply ended. A timer in an idle chat fires on time, whatever other
chats are doing.

User A sets 10 timers and asks for a long answer that is held back, so the chat is busy when the
timers come due. User B sets one timer due a second later. B's timer must fire while A's reply is
still running.

Discriminates: red on dev 4f5773ed8 (B's timer waits for A's reply), green with the fix.
"""

from __future__ import annotations

import threading
import time
import uuid

import pytest

from harness import upstream as reply
from harness.chat import ask, send_message, wait_for_reply
from harness.upstream import MOCK_MODEL_ID, Reply

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
TIMERS_OF_A = 10
A_PROMPT = "Timer of the busy chat."
B_PROMPT = "The idle chat's timer fired."
LONG_QUESTION = "Write me a very long essay."
# B's timer is due 12s after it is set and polled every second
FIRE_WAIT = 25.0


@pytest.fixture
def timers_enabled(preserve, admin):
    preserve(SUBAGENTS)
    with admin.client() as client:
        current = client.get(SUBAGENTS[0])
        assert current.status_code == 200, current.text
        client.post(
            SUBAGENTS[1], json={**current.json(), "ENABLE_SUBAGENTS": True}
        ).raise_for_status()


def _timer_call(prompt: str, at: str, call_id: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "timer", "arguments": f'{{"prompt": "{prompt}", "at": "{at}"}}'},
    }


def _fired(client, chat_id: str, prompt: str) -> bool:
    stored = client.get(f"/api/v1/chats/{chat_id}")
    assert stored.status_code == 200, stored.text
    messages = stored.json()["chat"]["history"]["messages"]
    for message in messages.values():
        if message.get("role") == "user" and message.get("content") == prompt:
            children = message.get("childrenIds") or []
            return bool(children) and bool(messages.get(children[0], {}).get("done"))
    return False


def _cancel_timers(client, chat_id: str) -> None:
    children = client.get(f"/api/v1/chats/{chat_id}/children")
    assert children.status_code == 200, children.text
    for child in children.json():
        if child.get("type") == "timer":
            deleted = client.delete(f"/api/v1/chats/{child['id']}")
            assert deleted.status_code == 200, deleted.text


def test_a_timer_in_an_idle_chat_fires_while_another_chat_has_ten_due_timers(
    timers_enabled, make_user, upstream
):
    tag = uuid.uuid4().hex[:8]
    release = threading.Event()
    user_a, user_b = make_user(), make_user()
    a_setup, b_setup = f"remind me ten times {tag}", f"remind me once {tag}"
    a_prompt, b_prompt = f"{A_PROMPT} {tag}", f"{B_PROMPT} {tag}"
    long_question = f"{LONG_QUESTION} {tag}"
    calls = [_timer_call(a_prompt, "10s", f"call_{number}") for number in range(TIMERS_OF_A)]
    upstream.queue(
        Reply(tool_calls=calls, match=reply.answering(a_setup)),
        reply.text("Timers set.", match=reply.answering(a_setup)),
    )
    with user_a.client() as client_a, user_b.client() as client_b:
        turn_a, message = ask(client_a, a_setup, model=MOCK_MODEL_ID)
        assert message["content"].endswith("Timers set."), message

        upstream.queue(
            reply.tool_call(
                "timer", {"prompt": b_prompt, "at": "11s"}, match=reply.answering(b_setup)
            ),
            reply.text("Timer set.", match=reply.answering(b_setup)),
        )
        chat_b = ask(client_b, b_setup, model=MOCK_MODEL_ID)[0].chat_id

        upstream.queue(
            reply.text("A very long essay.", hold=release, match=reply.answering(long_question)),
            reply.text("Fired.", match=reply.answering(b_prompt)),
        )
        busy_turn = send_message(
            client_a, long_question, chat_id=turn_a.chat_id, parent_id=turn_a.assistant_message_id
        )
        try:
            deadline = time.monotonic() + FIRE_WAIT
            fired = False
            while time.monotonic() < deadline and not fired:
                fired = _fired(client_b, chat_b, b_prompt)
                if not fired:
                    time.sleep(0.5)
            stored = client_a.get(f"/api/v1/chats/{busy_turn.chat_id}")
            assert stored.status_code == 200, stored.text
            still_replying = not stored.json()["chat"]["history"]["messages"][
                busy_turn.assistant_message_id
            ].get("done")
        finally:
            # drop A's pending timers before releasing its chat so none fires into later tests
            _cancel_timers(client_a, turn_a.chat_id)
            release.set()
            wait_for_reply(client_a, busy_turn)

    assert still_replying, "the busy chat's reply ended early, so the check proves nothing"
    assert fired, (
        f"a timer in an idle chat did not fire within {FIRE_WAIT:.0f}s while another chat with "
        f"{TIMERS_OF_A} due timers was still replying (#35655)"
    )
