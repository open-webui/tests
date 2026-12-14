"""Journey: a reply still running when its account is deactivated stops there, with no follow-ups.

Since dd42f4e91 (#33801) the work Open WebUI does after a reply (follow-up suggestions, title and
tags) runs only while the account that sent the message is still active. Since e4a0054f7 an admin
who sets an account to pending or archives it (`b6dc17f4d`) also stops the replies that account
still has running, as a pending or archived account has no access left. So the reply ends where
it was, the provider's answer never lands in the chat and the task model is never asked for that
account's follow-ups. An account that stays active gets the same held reply in full, with its
follow-ups.

The account is deactivated once the provider holds its request, and the held answer is released
only after the stored reply shows the stop, so the stop cannot lose a race against the answer.

The same dd42f4e91 skips channel replies to a model mention for a deactivated account; that check
runs right after the post is answered, with no step a test can hold, so it has no test here.

Discriminates: passes on dev 40dfd56cc; fails on 378c08e8d, the commit before e4a0054f7, for both
pending and archived (the reply keeps running after the deactivation and is never finished while
the provider holds the answer). The active account's case passes on both.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from harness import upstream as reply
from harness.chat import ChatTurn, send_message, wait_for_reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PROMPT = "Which river runs through Graz?"
ANSWER = "The Mur runs through Graz."
# the JSON key the default follow-up prompt asks for
FOLLOW_UP_TASK = '"follow_ups"'
FOLLOW_UPS = ["How long is the Mur?", "Can you raft on it?"]
TASKS_CONFIG = ("/api/v1/system_model/config", "/api/v1/system_model/config/update")
# a follow-up request or a late answer goes out right after the reply ends
QUIET_PERIOD = 3.0
ARRIVAL_TIMEOUT = 30.0
STOP_TIMEOUT = 15.0


@pytest.fixture
def follow_ups_on(admin, preserve):
    preserve(TASKS_CONFIG)
    with admin.client() as client:
        current = client.get(TASKS_CONFIG[0]).json()
        saved = client.post(TASKS_CONFIG[1], json={**current, "ENABLE_FOLLOW_UP_GENERATION": True})
    assert saved.status_code == 200, saved.text


def _follow_up_requests(upstream, question: str) -> list[dict]:
    return [
        body
        for body in upstream.chat_requests()
        if reply.answering(FOLLOW_UP_TASK)(body) and question in str(body)
    ]


def _set_pending(admin, account) -> None:
    with admin.client() as client:
        updated = client.post(f"/api/v1/users/{account.id}/update", json={"role": "pending"})
    assert updated.status_code == 200, updated.text


def _archive(admin, account) -> None:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == 200 and archived.json()["archived_at"], archived.text


DEACTIVATE = {"pending": _set_pending, "archived": _archive}


def _start_held_reply(account, upstream, question: str, release: threading.Event) -> ChatTurn:
    """Send `question` with follow-ups on and return once the provider holds its answer."""
    upstream.queue(
        reply.text(
            json.dumps({"follow_ups": FOLLOW_UPS}),
            match=lambda body: reply.answering(FOLLOW_UP_TASK)(body) and question in str(body),
        ),
        reply.text(ANSWER, hold=release, match=reply.answering(question)),
    )
    with account.client() as client:
        turn = send_message(client, question, background_tasks={"follow_up_generation": True})
    deadline = time.monotonic() + ARRIVAL_TIMEOUT
    while not any(reply.answering(question)(body) for body in upstream.chat_requests()):
        assert time.monotonic() < deadline, f"the provider never received {question!r}"
        time.sleep(0.05)
    return turn


def _stored_reply(client, turn: ChatTurn) -> dict:
    stored = client.get(f"/api/v1/chats/{turn.chat_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()["chat"]["history"]["messages"].get(turn.assistant_message_id, {})


def _wait_until_finished(client, turn: ChatTurn, how: str) -> None:
    deadline = time.monotonic() + STOP_TIMEOUT
    while not (message := _stored_reply(client, turn)).get("done"):
        assert time.monotonic() < deadline, (
            f"the reply kept running after its account was deactivated ({how}): {message}"
        )
        time.sleep(0.1)


@pytest.mark.parametrize("how", ["pending", "archived"])
def test_an_account_deactivated_during_its_reply_has_it_stopped_with_no_follow_ups(
    how, admin, make_user, upstream, follow_ups_on
):
    account = make_user()
    question = f"{PROMPT} ({how}-{account.id[:8]})"
    release = threading.Event()

    try:
        turn = _start_held_reply(account, upstream, question, release)
        DEACTIVATE[how](admin, account)
        with admin.client() as client:
            # the provider still holds the answer, so only the stop can finish the reply
            _wait_until_finished(client, turn, how)
    finally:
        release.set()
    time.sleep(QUIET_PERIOD)  # a late answer or the follow-up request would have arrived by now

    with admin.client() as client:
        stored = _stored_reply(client, turn)
    assert stored.get("done"), f"the stopped reply is no longer marked finished: {stored}"
    assert ANSWER not in str(stored), (
        f"the answer reached the chat of an account deactivated ({how}) during its reply: {stored}"
    )
    asked = _follow_up_requests(upstream, question)
    assert asked == [], (
        f"the task model was asked {len(asked)} time(s) for the follow-ups of an account "
        f"deactivated ({how}) during its reply"
    )


def test_an_active_account_still_gets_its_reply_and_follow_ups(make_user, upstream, follow_ups_on):
    account = make_user()
    question = f"{PROMPT} ({account.id[:8]})"
    release = threading.Event()

    try:
        turn = _start_held_reply(account, upstream, question, release)
    finally:
        release.set()
    with account.client() as client:
        stored = wait_for_reply(client, turn)
        assert ANSWER in str(stored), f"the reply itself was not stored: {stored}"
        deadline = time.monotonic() + ARRIVAL_TIMEOUT
        while not (message := _stored_reply(client, turn)).get("followUps"):
            if time.monotonic() > deadline:
                break
            time.sleep(0.2)

    assert len(_follow_up_requests(upstream, question)) == 1
    assert message.get("followUps") == FOLLOW_UPS, f"no follow-ups were stored: {message}"
