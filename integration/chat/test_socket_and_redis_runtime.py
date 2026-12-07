"""Chats that are never saved are not offered the to-do tools, and a reply reloads mid-stream.

0.11.0 `d484a2a`, `d2936c8`, `b45c020` and `71c4da8` (issue #27432): call sites open-coded
`startswith(('local:', 'channel:'))` and never learned the `temporary:` prefix the web client
now gives temporary chats. `get_builtin_tools` therefore offered `create_tasks` and
`update_task` to a temporary chat, whose task state has no chats row to live on. Dev 0d8eac0eb
renamed them to the to-do tools `create_todos` and `update_todo`, and dev 222785d71 merged them
into `write_todos`. `utils/chat_id.is_saved_chat_id` is now the single answer, and only a saved
chat gets it; a model answering in a channel does not either.

0.11.0 `aadab2f`: `create_task` minted its own task id, while the reply streamed its progress
under the id `chat_completion` had stamped into the turn. A chat opened while its reply was
still streaming looks its running tasks up by the registered id, so it found no progress and
showed an empty reply until the end. `create_task` now registers the caller's id.

Twin of unit/chat/test_socket_and_redis_runtime.py.

Discriminates: passes on dev a5f6748ce; with the to-do gate keyed on the `local:` and `channel:`
prefixes again, the `temporary:` chat is offered `write_todos`; with `create_task`
ignoring the id it is handed, or `chat_completion` not handing it over, the reloaded chat shows no
progress while the reply streams.
"""

from __future__ import annotations

import time
import uuid

import pytest

from harness import channel_chat
from harness import upstream as reply
from harness.chat import send_message, wait_for_reply
from harness.inflight import start_slow_reply
from harness.socket_client import connected
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

TODO_TOOLS = {"write_todos"}


def _offered_tools(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def _provider_request_for(upstream, prompt: str, timeout: float = 30.0) -> dict:
    """Wait until the provider receives the request answering `prompt`."""
    answering = reply.answering(prompt)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if matching := [body for body in upstream.chat_requests() if answering(body)]:
            return matching[0]
        time.sleep(0.1)
    raise AssertionError(f"the chat never reached the provider for {prompt!r}")


@pytest.mark.parametrize("prefix", ["temporary:", "local:"])
def test_a_temporary_chat_is_not_offered_the_todo_tools(make_user, upstream, prefix):
    person = make_user()
    prompt = f"plan my week {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("ok", match=reply.answering(prompt)))
    with connected(person) as tab, person.client() as client:
        chat_id = tab.temporary_chat_id(prefix)
        send_message(client, prompt, chat_id=chat_id, session_id=tab.sid)
        offered = _offered_tools(_provider_request_for(upstream, prompt))
        tab.wait_for(chat_id, "chat:completion", done=True)

    assert offered, "no builtin tools were offered at all; the check below would prove nothing"
    assert not offered & TODO_TOOLS, (
        f"a {prefix} chat was offered {sorted(offered & TODO_TOOLS)}, which have no chats "
        "row to store their state on (#27432)"
    )


def test_a_saved_chat_is_offered_the_todo_tools(make_user, upstream):
    prompt = f"plan my week {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("ok", match=reply.answering(prompt)))
    with make_user().client() as client:
        wait_for_reply(client, send_message(client, prompt))

    offered = _offered_tools(_provider_request_for(upstream, prompt))
    assert TODO_TOOLS <= offered, (
        f"a saved chat was not offered {sorted(TODO_TOOLS - offered)}, so the model cannot keep "
        "a to-do list"
    )


def test_a_channel_turn_is_not_offered_the_todo_tools(admin, upstream, preserve):
    preserve("admin_config")
    prompt = f"plan my week {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("ok", match=reply.answering(prompt)))
    with admin.client() as client:
        channel_chat.enable_channels(client)
        channel_id, _ = channel_chat.mention(client, MOCK_MODEL_ID, prompt)
        channel_chat.model_reply(client, channel_id)

    offered = _offered_tools(_provider_request_for(upstream, prompt))
    assert offered, "no builtin tools were offered at all; the check below would prove nothing"
    assert not offered & TODO_TOOLS, f"a channel turn was offered {sorted(offered & TODO_TOOLS)}"


def test_a_chat_opened_while_its_reply_streams_shows_the_reply_so_far(make_user, upstream):
    with make_user().client() as client:
        turn = start_slow_reply(client, upstream, chunk_delay=0.2)
        seen_mid_stream = ""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            fetched = client.get(f"/api/v1/chats/{turn.chat_id}")
            assert fetched.status_code == 200, fetched.text
            message = fetched.json()["chat"]["history"]["messages"][turn.assistant_message_id]
            if message.get("done"):
                break
            seen_mid_stream = message.get("content") or seen_mid_stream
            time.sleep(0.2)
        wait_for_reply(client, turn)

    assert seen_mid_stream.startswith("part-0"), (
        "a chat opened while its reply streamed showed none of the reply so far"
    )
