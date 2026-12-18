"""Regression: a timer that failed before the model answered left a blank, unfinished reply.

Fix `b0650d04b` (open-webui/open-webui#31483, issue open-webui/open-webui#31481): when a timer
fired, it wrote its prompt and an empty assistant reply into the chat and then ran the
completion. If the completion failed before the model started, for example because the chat's
model had been deleted, only the timer's own state recorded the error; the reply stayed empty
and unfinished, which the chat shows as a reply still loading. The reply now carries the error
and is marked done.

The model sets a real timer through the `timer` tool (behind ENABLE_SUBAGENTS). The chat runs on
a preset that is deleted before the timer fires.

Also pins the older `f5a5a434b` (#27785, issue #27783), which caught the completion's error in
the scheduler at all. Twin of unit/models/test_automations_and_calendar.py.

`test_a_timer_on_a_working_model_still_gets_its_answer` is red on dev 62f70a844: since de73bb830 a
chat request whose reply message is already stored in the chat, the way automations, sub-agents and
timers prepare their reply, is refused with 409 and the reply is never written
(open-webui/open-webui#32066, fixed by 641c82df1).

Discriminates: passes on dev efe63bd34; with b0650d04b reverted in a backend copy the narrow test
fails (the timer's reply stays empty and not done). On dev ef67cc3fa, with the try/except around
the timer's completion removed, the error escapes the scheduler task and the narrow test fails
the same way. The nearby test passes on both.

`test_a_timer_run_has_no_client_address_for_the_ip_placeholders`: a fired timer filled the client
IP header placeholders (#33833) with 127.0.0.1, the address of the request timers build for
themselves (issue open-webui/open-webui#33882). Red on dev 1fc5b8f6d (sends 127.0.0.1), green with
fix 2ea13e650 (branch fix/user-ip-empty-for-automations).

`test_timers_waiting_on_a_busy_long_chat_leave_the_server_idle`: a timer due while its chat is
still answering goes back to waiting and is tried again every second, and each try read the whole
chat before checking whether it was busy. Five timers waiting on a busy 50 MB chat kept the server
busy for most of every second (open-webui/open-webui#35645). The turn that sets the timers is held
open, so they never come due on an idle chat. Discriminates: red on dev f1bcf9369 (7.5 CPU seconds
in the 10 s window); on dev 20e289351 green, and red with fix 2b300b8bf1 undone in a backend copy
(4.9 to 5.5 CPU seconds); the timers still fire once each after the reply ends on both.

`test_a_timer_turn_keeps_the_chats_own_controls`: a turn started by a timer dropped the chat's
Chat Controls (open-webui/open-webui#35667). The chat's temperature and max tokens never reached
the provider, and the chat's own compaction threshold gave way to the global one, so a long
unattended timer loop never compacted at the chat's limit. Red on dev f1bcf9369 (the timer turns
send neither value and nothing is compacted), green with the fix of #35667.
"""

from __future__ import annotations

import json
import threading
import time
import uuid

import pytest

from harness import upstream as reply
from harness.chat import ask, send_message, wait_for_reply
from harness.second_provider import OPENAI_CONFIG
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
TIMER_PROMPT = "The tea has steeped."
SECOND_TIMER_PROMPT = "Check the tea once more."
# what the web client sends for a chat whose Controls set these
CHAT_CONTROLS = {"temperature": 0.33, "max_tokens": 777, "compact_token_threshold": 50}
SUMMARY = "SUMMARY OF THE EARLIER TURNS"
# due after three seconds and polled every second
FIRE_WAIT = 30.0


@pytest.fixture
def timers_enabled(preserve, admin):
    preserve(SUBAGENTS)
    with admin.client() as client:
        current = client.get(SUBAGENTS[0])
        current.raise_for_status()
        client.post(
            SUBAGENTS[1], json={**current.json(), "ENABLE_SUBAGENTS": True}
        ).raise_for_status()


def _create_preset(client) -> str:
    model_id = f"timer-{uuid.uuid4().hex[:8]}"
    created = client.post(
        "/api/v1/models/create",
        json={
            "id": model_id,
            "base_model_id": MOCK_MODEL_ID,
            "name": "Timer model",
            "meta": {},
            "params": {},
        },
    )
    assert created.status_code == 200, created.text
    client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    return model_id


def _set_timer(client, upstream, model: str, **options) -> str:
    prompt = "tell me when the tea is ready"
    arguments = {"prompt": TIMER_PROMPT, "at": "3s"}
    upstream.queue(
        reply.tool_call("timer", arguments, match=reply.answering(prompt)),
        reply.text("Timer set.", match=reply.answering(prompt)),
    )
    turn, message = ask(client, prompt, model=model, **options)
    assert message["content"].endswith("Timer set."), message
    return turn.chat_id


def _timer_reply(client, chat_id: str, prompt: str = TIMER_PROMPT) -> dict:
    """The reply to the timer's prompt once it is done or has an error, else as the wait ends."""
    deadline = time.monotonic() + FIRE_WAIT
    reply_message: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/chats/{chat_id}")
        response.raise_for_status()
        messages = response.json()["chat"]["history"]["messages"]
        prompts = [
            message
            for message in messages.values()
            if message.get("role") == "user" and message.get("content") == prompt
        ]
        if prompts and prompts[0].get("childrenIds"):
            reply_message = messages.get(prompts[0]["childrenIds"][0], {})
            if reply_message.get("done") or reply_message.get("error"):
                return reply_message
        time.sleep(0.5)
    assert reply_message, "the timer never fired"
    return reply_message


def test_a_timer_whose_model_was_deleted_shows_the_error(timers_enabled, make_user, upstream):
    owner = make_user(role="admin")
    with owner.client() as client:
        model_id = _create_preset(client)
        chat_id = _set_timer(client, upstream, model_id)
        deleted = client.post("/api/v1/models/model/delete", json={"id": model_id})
        assert deleted.status_code == 200, deleted.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()

        timer_reply = _timer_reply(client, chat_id)

    assert timer_reply.get("done") is True and timer_reply.get("error"), (
        "the timer failed before the model answered and left an empty, unfinished reply that "
        f"looks stuck: {timer_reply} (#31481)"
    )
    assert timer_reply["error"].get("content")


def test_a_timer_on_a_working_model_still_gets_its_answer(timers_enabled, make_user, upstream):
    owner = make_user(role="admin")
    upstream.queue(reply.text("Pour it now.", match=reply.answering(TIMER_PROMPT)))
    with owner.client() as client:
        chat_id = _set_timer(client, upstream, MOCK_MODEL_ID)
        timer_reply = _timer_reply(client, chat_id)

    assert timer_reply.get("error") is None, timer_reply
    assert timer_reply["content"] == "Pour it now."


def _sent_ip(entry) -> str:
    """What the provider received for the X-Real-IP header, empty when it was not sent."""
    return {name.lower(): value for name, value in entry.headers.items()}.get("x-real-ip", "")


def test_a_timer_run_has_no_client_address_for_the_ip_placeholders(
    timers_enabled, admin, preserve, make_user, upstream
):
    preserve(OPENAI_CONFIG)
    with admin.client() as client:
        config_resp = client.get(OPENAI_CONFIG[0])
        config_resp.raise_for_status()
        config = config_resp.json()
        connection = config["OPENAI_API_CONFIGS"].get("0", {})
        config["OPENAI_API_CONFIGS"] = {
            "0": {**connection, "headers": {"X-Real-IP": "{{USER_IP}}"}}
        }
        client.post(OPENAI_CONFIG[1], json=config).raise_for_status()
    upstream.queue(reply.text("Pour it now.", match=reply.answering(TIMER_PROMPT)))
    owner = make_user(role="admin")
    with owner.client() as client:
        chat_id = _set_timer(client, upstream, MOCK_MODEL_ID)
        timer_reply = _timer_reply(client, chat_id)
    assert timer_reply["content"] == "Pour it now.", timer_reply

    requests = [entry for entry in upstream.requests_to("/chat/completions") if entry.body]
    fired = [_sent_ip(entry) for entry in requests if reply.answering(TIMER_PROMPT)(entry.body)]
    chatted = [
        _sent_ip(entry) for entry in requests if not reply.answering(TIMER_PROMPT)(entry.body)
    ]
    assert chatted and all(chatted), (
        f"the chat that set the timer sent no client address: {chatted}"
    )
    # a timer fires with no client, so no address may stand in for one (#33882)
    assert fired == [""], f"a timer run sent {{{{USER_IP}}}} as {fired}"


BUSY_WINDOW = 10.0


def _wait_until_asked(upstream, prompt: str, times: int = 1, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while sum(map(reply.answering(prompt), upstream.chat_requests())) < times:
        if time.monotonic() > deadline:
            raise AssertionError(f"the provider never received request {times} for {prompt!r}")
        time.sleep(0.05)


def _waiting_timers(client, chat_id: str) -> list[dict]:
    children = client.get(f"/api/v1/chats/{chat_id}/children")
    assert children.status_code == 200, children.text
    return [child for child in children.json() if child["type"] == "timer"]


def test_timers_waiting_on_a_busy_long_chat_leave_the_server_idle(
    timers_enabled, instance, make_user, fat_chat, upstream
):
    owner = make_user(role="admin")
    fat = fat_chat(owner, "fat-50mb")
    tag = uuid.uuid4().hex[:8]
    prompts = [f"check on job {index} {tag}" for index in range(5)]
    calls = [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": "timer", "arguments": json.dumps({"prompt": prompt, "at": "3s"})},
        }
        for index, prompt in enumerate(prompts)
    ]
    setter = f"set the checks, then write the long report {tag}"
    released = threading.Event()
    # the turn that sets the timers answers until released, so they come due on a busy chat
    upstream.queue(
        reply.Reply(tool_calls=calls, match=reply.answering(setter)),
        reply.text("The report.", hold=released, match=reply.answering(setter)),
    )
    for prompt in prompts:
        upstream.queue(reply.text(f"done: {prompt}", match=reply.answering(prompt)))

    try:
        with owner.client() as client:
            busy_turn = send_message(
                client, setter, chat_id=fat.chat_id, parent_id=fat.manifest["last_reply"]
            )
            # the second request comes once the timer calls have run
            _wait_until_asked(upstream, setter, times=2)
            timers = _waiting_timers(client, fat.chat_id)
            assert len(timers) == len(prompts), f"the model set {len(timers)} timers: {timers}"
            due_at = max(timer["due_at"] for timer in timers)
            while time.time() < due_at + 1:
                time.sleep(0.2)

            cpu_before = instance.cpu_seconds()
            # the timers are due and the chat is busy: the server should only wait
            time.sleep(BUSY_WINDOW)
            busy_cpu = instance.cpu_seconds() - cpu_before
            fired_while_busy = [
                prompt
                for prompt in prompts
                if any(map(reply.answering(prompt), upstream.chat_requests()))
            ]

            released.set()
            message = wait_for_reply(client, busy_turn)
            assert message["content"].endswith("The report."), message
            answers = _timer_answers(client, fat.chat_id, prompts)
    finally:
        released.set()

    assert busy_cpu < 0.1 * BUSY_WINDOW, (
        f"five timers waiting on a busy long chat kept the server busy for {busy_cpu:.1f} CPU "
        f"seconds in {BUSY_WINDOW:.0f} s; each retry reads the whole chat (#35645)"
    )
    assert fired_while_busy == [], f"timers fired while the chat was answering: {fired_while_busy}"
    for prompt in prompts:
        asked = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
        assert len(asked) == 1, (
            f"the timer {prompt!r} fired {len(asked)} times once the chat was free"
        )
        assert answers[prompt] == [f"done: {prompt}"], (
            f"the timer {prompt!r} left the replies {answers[prompt]}"
        )


def _timer_answers(client, chat_id: str, prompts: list[str]) -> dict[str, list[str]]:
    """The finished replies to each timer prompt, once every prompt has one or the wait ends."""
    deadline = time.monotonic() + FIRE_WAIT
    answers: dict[str, list[str]] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/chats/{chat_id}")
        response.raise_for_status()
        messages = response.json()["chat"]["history"]["messages"]
        answers = {
            prompt: [
                messages.get(child_id, {}).get("content")
                for message in messages.values()
                if message.get("role") == "user" and message.get("content") == prompt
                for child_id in message.get("childrenIds") or []
                if messages.get(child_id, {}).get("done")
            ]
            for prompt in prompts
        }
        if all(answers.values()):
            return answers
        time.sleep(0.5)
    return answers


def _is_chat_request(body: dict) -> bool:
    return bool(body.get("stream"))


def _is_summary_request(body: dict) -> bool:
    return not body.get("stream")


def _answering_in_chat(prompt: str):
    """A chat request answering `prompt`; a summary request replays the same messages."""
    answering = reply.answering(prompt)
    return lambda body: _is_chat_request(body) and answering(body)


def test_a_timer_turn_keeps_the_chats_own_controls(
    timers_enabled, admin, preserve, make_user, upstream
):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current_resp = client.get(CHAT_CONFIG[0])
        current_resp.raise_for_status()
        updated = client.post(
            CHAT_CONFIG[1],
            json={
                **current_resp.json(),
                "ENABLE_CONTEXT_COMPACTION": True,
                "CONTEXT_COMPACTION_TOKEN_THRESHOLD": 100000,
                "CONTEXT_COMPACTION_TOKEN_CAP": 100000,
            },
        )
        assert updated.status_code == 200, updated.text
    # the first timer sets a second one, so the second timer turn has an earlier turn to compact
    second_timer = {"prompt": SECOND_TIMER_PROMPT, "at": "3s"}
    upstream.queue(
        reply.text(SUMMARY, match=_is_summary_request),
        reply.tool_call("timer", second_timer, match=_answering_in_chat(TIMER_PROMPT)),
        reply.text("Checking again soon.", match=_answering_in_chat(TIMER_PROMPT)),
        reply.text("Pour it now.", match=_answering_in_chat(SECOND_TIMER_PROMPT)),
    )
    owner = make_user(role="admin")
    with owner.client() as client:
        chat_id = _set_timer(client, upstream, MOCK_MODEL_ID, params=CHAT_CONTROLS)
        timer_reply = _timer_reply(client, chat_id, SECOND_TIMER_PROMPT)
        chat_resp = client.get(f"/api/v1/chats/{chat_id}")
        chat_resp.raise_for_status()
        messages = chat_resp.json()["chat"]["history"]["messages"]
    assert timer_reply["content"] == "Pour it now.", timer_reply

    chat_requests = [body for body in upstream.chat_requests() if _is_chat_request(body)]
    timer_turns = [
        body
        for body in chat_requests
        if reply.answering(TIMER_PROMPT)(body) or reply.answering(SECOND_TIMER_PROMPT)(body)
    ]
    user_turns = [body for body in chat_requests if body not in timer_turns]
    assert user_turns and timer_turns, f"requests: {chat_requests}"
    sent = [
        {name: body.get(name) for name in ("temperature", "max_tokens")}
        for body in [*user_turns, *timer_turns]
    ]
    expected = {"temperature": 0.33, "max_tokens": 777}
    assert all(values == expected for values in sent), (
        f"the chat sets {expected} in its Controls, but its turns sent {sent}, the user's "
        f"turns first and then the {len(timer_turns)} timer turns (#35667)"
    )
    summaries = [body for body in upstream.chat_requests() if _is_summary_request(body)]
    compacted = [message for message in messages.values() if message.get("contextSummary")]
    assert summaries and compacted, (
        "the timer turns grew past the chat's own compaction threshold of "
        f"{CHAT_CONTROLS['compact_token_threshold']} tokens and were never compacted, only the "
        "global threshold applied (#35667)"
    )
