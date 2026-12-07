"""Regression: a timer that was being started when the server crashed never fired.

Issue open-webui/open-webui#35654. The docs promise that timers survive restarts and arrive late
rather than never. A due timer was marked as started in the database before it ran. A server
that died in that moment left it started forever: it never fired, left the chat's pending list
and could no longer be cancelled. While its chat is still replying a due timer is started and put
back every second, so a crash during a long reply is very likely to hit one.

The model sets 10 timers and the chat is asked for a long answer that is held back, so the timers
come due while it replies. The server is killed (SIGKILL) at a moment one of the timers is marked
started, then started again. All 10 timers must fire.

Red on dev 4f5773ed8 (the timer marked started never fires), green with the fix.
"""

from __future__ import annotations

import os
import signal
import threading
import time

import pytest
import sqlalchemy
from sqlalchemy.exc import OperationalError

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.backends import on_postgres
from harness.chat import ask, send_message
from harness.upstream import MOCK_MODEL_ID, Reply

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = "/api/v1/configs/subagents"
TIMER_COUNT = 10
TIMER_PROMPT = "The tea has steeped."
LONG_QUESTION = "Write me a very long essay."
# the late timers fire after a restart, each in its own reply
FIRE_WAIT = 150.0


@pytest.fixture(scope="module")
def own_instance(instance_with):
    launched = instance_with({"TIMER_POLL_INTERVAL": "1", "REDIS_TASK_TTL": "60"})
    with admin_of(launched).client() as client:
        current = client.get(SUBAGENTS).json()
        client.post(SUBAGENTS, json={**current, "ENABLE_SUBAGENTS": True}).raise_for_status()
    return launched


def _timer_call(call_id: str) -> dict:
    arguments = f'{{"prompt": "{TIMER_PROMPT}", "at": "10s"}}'
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "timer", "arguments": arguments},
    }


def _started_timers(engine, statement) -> int:
    with engine.connect() as connection:
        return connection.execute(statement).scalar_one()


def _fired(client, chat_id: str) -> int:
    messages = client.get(f"/api/v1/chats/{chat_id}").json()["chat"]["history"]["messages"]
    prompts = [
        message
        for message in messages.values()
        if message.get("role") == "user" and message.get("content") == TIMER_PROMPT
    ]
    answered = [
        prompt
        for prompt in prompts
        if any(messages.get(child, {}).get("done") for child in prompt.get("childrenIds") or [])
    ]
    return len(answered)


def _kill_while_a_timer_is_started(instance) -> bool:
    if on_postgres(instance):
        query = (
            "SELECT count(*) FROM chat WHERE meta->>'type' = 'timer'"
            " AND meta->>'status' = 'running'"
        )
        engine = sqlalchemy.create_engine(instance.database_url)
    else:
        query = (
            "SELECT count(*) FROM chat WHERE json_extract(meta, '$.type') = 'timer'"
            " AND json_extract(meta, '$.status') = 'running'"
        )
        engine = sqlalchemy.create_engine(instance.database_url, connect_args={"timeout": 1})
    statement = sqlalchemy.text(query)
    deadline = time.monotonic() + 40
    try:
        while time.monotonic() < deadline:
            try:
                started = _started_timers(engine, statement)
            except OperationalError:
                continue
            if started:
                os.kill(instance.pid, signal.SIGKILL)
                return True
            time.sleep(0.003)
    finally:
        engine.dispose()
    return False


def test_timers_still_fire_after_the_server_crashed_while_starting_one(own_instance):
    release = threading.Event()
    instance = own_instance
    account = create_user(instance)
    instance.upstream.queue(
        Reply(tool_calls=[_timer_call(f"call_{number}") for number in range(TIMER_COUNT)]),
        reply.text("Timers set."),
    )
    with account.client() as client:
        turn, message = ask(client, "remind me ten times", model=MOCK_MODEL_ID)
        assert message["content"].endswith("Timers set."), message
        instance.upstream.queue(
            reply.text("A very long essay.", hold=release, match=reply.answering(LONG_QUESTION)),
        )
        send_message(
            client, LONG_QUESTION, chat_id=turn.chat_id, parent_id=turn.assistant_message_id
        )
        try:
            killed = _kill_while_a_timer_is_started(instance)
        finally:
            release.set()
    assert killed, "no timer was ever marked as started, so the crash could not be placed"

    instance.start()
    instance.upstream.reset()
    instance.upstream.queue(reply.text("Pour it now.", match=reply.answering(TIMER_PROMPT)))
    fired = 0
    deadline = time.monotonic() + FIRE_WAIT
    with account.client() as client:
        while time.monotonic() < deadline and fired < TIMER_COUNT:
            time.sleep(1)
            fired = _fired(client, turn.chat_id)

    assert fired == TIMER_COUNT, (
        f"only {fired} of {TIMER_COUNT} timers fired after the server crashed and came back; "
        "a timer that was being started stayed stuck and never fired (#35654)"
    )
