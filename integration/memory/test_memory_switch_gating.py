"""The Memories switch and the memories permission gate every memory surface of a chat.

Two 0.11.4 fixes:

* `702da1e47` (PR #30228, issue #30227): with Memories switched off in the admin settings, a chat
  still folded stored memories into the system prompt (only the narrower system-context switch
  was checked) and still offered the eight memory tools (no global switch was checked).
* `e8c26f839` (PR #30309): the background memory review drafted new memories after a turn even
  with Memories switched off or the account barred from them, spending a task-model call on
  writes the memories router then refuses.

Issue #34262 (open, fix on branch `fix-memory-review-temporary-chats`, 5679110c9): the background
review also read temporary chats and saved memories from them, so a temporary chat left memories
behind that later chats were given.

Issue #36273 (open, fix PR #36274, 184276d14): a background review already running when an admin
archived the user still saved its changes to that user's memories.

Fix `6574f5ee2d` (PR #36940) wired `ENABLE_MEMORY_BACKGROUND_REVIEW` and
`MEMORIES_REVIEW_INTERVAL_TURNS` into `/api/v1/auths/admin/config`, so admins can toggle
background review and change its interval live without restarting. The switch-gating tests still
share a dedicated instance booted with review enabled every turn, and the live-toggle test runs on
the default instance where background review starts off.

Twin of unit/memory/test_memory_switch_gating.py.

Discriminates: passes on dev 329d62a727; dropping the switch from the prompt-context check or
from the memory-tool gate fails the switched-off test, and reverting `e8c26f839` (the review reads
neither switch nor permission) fails the switched-off and barred tests. The temporary-chat test
passes on 5679110c9 and fails on dev 0411edb27 (the temporary chat's fact is stored as a memory).
The archived-user test passes on 184276d14 (#36274) and fails on dev 812bb3864 (the review
running when the admin archived the user still saves its fact); its turn that ends after the
archive already gets no review on dev. Reverting `6574f5ee2d` fails the live admin-config test
(both fields are missing from admin config and toggling review on has no effect).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

import pytest

from harness import upstream as reply
from harness.actors import Actor, admin_of, create_user, sign_in
from harness.chat import ask, send_message
from harness.socket_client import connected

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

REVIEW_EVERY_TURN = {
    "ENABLE_MEMORY_BACKGROUND_REVIEW": "true",
    "MEMORIES_REVIEW_INTERVAL_TURNS": "1",
}
REVIEWER_PROMPT = "private memory reviewer"
REVIEW_WAIT = 5.0
STORED_MEMORY = "prefers green tea over coffee"
MEMORY_TOOLS = {
    "search_memories",
    "list_memory_paths",
    "read_memory_path",
    "list_memories",
    "update_memory",
    "add_memory",
    "replace_memory_content",
    "delete_memory",
}
ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"


@pytest.fixture
def review_instance(instance_with, preserve):
    launched = instance_with(REVIEW_EVERY_TURN)
    preserve("admin_config", "permissions", on=launched)
    return launched


def _set_admin_config(instance, **changes) -> None:
    with admin_of(instance).client() as client:
        current = client.get(ADMIN_CONFIG).json()
        client.post(ADMIN_CONFIG, json={**current, **changes}).raise_for_status()


def _permit_memories(instance, permitted: bool) -> None:
    with admin_of(instance).client() as client:
        current = client.get(DEFAULT_PERMISSIONS).json()
        features = {**current["features"], "memories": permitted}
        client.post(DEFAULT_PERMISSIONS, json={**current, "features": features}).raise_for_status()


@dataclass
class MemorySurfaces:
    prompt_context: bool
    tools: bool
    review: bool


def _chat_with_memory(instance, account) -> MemorySurfaces:
    """One memory-enabled turn; which memory surfaces the provider saw."""
    with account.client() as client:
        ask(client, "what do you remember about me?", features={"memory": True})
    chat = next(request for request in instance.upstream.chat_requests() if request.get("stream"))
    deadline = time.monotonic() + REVIEW_WAIT
    reviewed = False
    while not reviewed and time.monotonic() < deadline:
        reviewed = REVIEWER_PROMPT in str(instance.upstream.chat_requests())
        time.sleep(0.2)
    offered = {tool["function"]["name"] for tool in chat.get("tools") or []}
    return MemorySurfaces(
        prompt_context=STORED_MEMORY in str(chat["messages"]),
        tools=bool(offered & MEMORY_TOOLS),
        review=reviewed,
    )


def _user_with_a_memory(instance):
    account = create_user(instance)
    with account.client() as client:
        added = client.post("/api/v1/memories/add", json={"content": STORED_MEMORY, "type": "user"})
    assert added.status_code == 200, added.text
    return account


def test_switched_off_memories_reach_no_memory_surface(review_instance):
    account = _user_with_a_memory(review_instance)
    _set_admin_config(review_instance, ENABLE_MEMORIES=False)
    review_instance.upstream.reset()

    surfaces = _chat_with_memory(review_instance, account)

    assert surfaces == MemorySurfaces(prompt_context=False, tools=False, review=False), (
        "with Memories switched off a chat still used them (#30227, PR #30309)"
    )


def test_a_user_barred_from_memories_reaches_no_memory_surface(review_instance):
    account = _user_with_a_memory(review_instance)
    _permit_memories(review_instance, False)
    review_instance.upstream.reset()

    surfaces = _chat_with_memory(review_instance, account)

    assert surfaces == MemorySurfaces(prompt_context=False, tools=False, review=False), (
        "an account barred from memories still had them used in its chat (PR #30309)"
    )


def test_a_permitted_user_gets_every_memory_surface(review_instance):
    account = _user_with_a_memory(review_instance)
    review_instance.upstream.reset()

    assert _chat_with_memory(review_instance, account) == MemorySurfaces(True, True, True)


def test_the_system_context_switch_only_withholds_the_prompt_context(review_instance):
    account = _user_with_a_memory(review_instance)
    _set_admin_config(review_instance, ENABLE_MEMORY_SYSTEM_CONTEXT=False)
    review_instance.upstream.reset()

    assert _chat_with_memory(review_instance, account) == MemorySurfaces(False, True, True)


def test_an_admin_is_reviewed_even_when_the_default_permission_is_off(review_instance):
    _permit_memories(review_instance, False)
    review_instance.upstream.reset()

    surfaces = _chat_with_memory(review_instance, admin_of(review_instance))

    assert surfaces.tools and surfaces.review


TEMPORARY_PROMPT = "remember that I keep a tortoise named Ada"
SAVED_PROMPT = "remember that I play the cello"


def _reviews(prompt: str) -> Callable[[dict], bool]:
    """A `match` for the memory review of the chat that asked `prompt`."""

    def reviews_prompt(body: dict) -> bool:
        return REVIEWER_PROMPT in str(body.get("messages")) and prompt in str(body.get("messages"))

    return reviews_prompt


def _reviewer_adds(prompt: str, fact: str, **options) -> reply.Reply:
    """The review of the chat that asked `prompt` saves `fact`."""
    operations = {"operations": [{"action": "add", "type": "user", "path": "", "content": fact}]}
    return reply.text(json.dumps(operations), match=_reviews(prompt), **options)


def _memory_contents(client) -> list[str]:
    listed = client.get("/api/v1/memories/")
    assert listed.status_code == 200, listed.text
    return [memory["content"] for memory in listed.json()]


def test_a_temporary_chat_leaves_no_memory_behind(review_instance):
    account = create_user(review_instance)
    review_instance.upstream.reset()
    review_instance.upstream.queue(
        _reviewer_adds(TEMPORARY_PROMPT, "keeps a tortoise named Ada"),
        _reviewer_adds(SAVED_PROMPT, "plays the cello"),
    )

    with connected(account) as socket, account.client() as client:
        chat_id = socket.temporary_chat_id()
        send_message(
            client,
            TEMPORARY_PROMPT,
            chat_id=chat_id,
            session_id=socket.sid,
            features={"memory": True},
        )
        socket.wait_for(chat_id, "chat:completion", done=True)
        # a saved chat afterwards shows the review runs and its memory lands
        ask(client, SAVED_PROMPT, features={"memory": True})
        deadline = time.monotonic() + REVIEW_WAIT
        while "plays the cello" not in _memory_contents(client) and time.monotonic() < deadline:
            time.sleep(0.2)
        memories = _memory_contents(client)

    reviews = [
        str(body["messages"])
        for body in review_instance.upstream.chat_requests()
        if REVIEWER_PROMPT in str(body["messages"])
    ]
    assert "plays the cello" in memories, f"the saved chat's review stored nothing: {memories}"
    assert "keeps a tortoise named Ada" not in memories, (
        f"a temporary chat left a memory behind: {memories}"
    )
    assert not any(TEMPORARY_PROMPT in review for review in reviews), (
        "the memory review read a temporary chat"
    )


REVIEWED_PROMPT = "remember that I grow tomatoes on the balcony"
STREAMING_PROMPT = "remember that I run on Sunday mornings"
RESTORED_PROMPT = "remember that I read crime novels"
# how long a review left alone takes to show at the provider or to save its changes
REVIEW_SETTLE = 3.0


def _archive(instance, account: Actor) -> None:
    with admin_of(instance).client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == 200, archived.text
    assert archived.json()["archived_at"] is not None, archived.json()


def _restore(instance, account: Actor) -> Actor:
    """The restored account, signed in again since archiving ended its sessions."""
    with admin_of(instance).client() as client:
        restored = client.post(f"/api/v1/users/{account.id}/restore")
    assert restored.status_code == 200, restored.text
    assert restored.json()["archived_at"] is None, restored.json()
    return replace(account, token=sign_in(instance, account.email, account.password))


def _wait_for_request(instance, accepts: Callable[[dict], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(accepts(body) for body in instance.upstream.chat_requests()):
            return True
        time.sleep(0.1)
    return False


def _chat_reply_to(prompt: str) -> Callable[[dict], bool]:
    answers = reply.answering(prompt)
    return lambda body: answers(body) and REVIEWER_PROMPT not in str(body.get("messages"))


def test_archiving_a_user_keeps_the_memory_review_from_changing_their_memories(review_instance):
    """Regression test for #36273, fixed by #36274."""
    account = _user_with_a_memory(review_instance)
    review_running, reply_streaming = threading.Event(), threading.Event()
    review_instance.upstream.reset()
    review_instance.upstream.queue(
        _reviewer_adds(REVIEWED_PROMPT, "grows tomatoes on the balcony", hold=review_running),
        reply.text("noted", hold=reply_streaming, match=_chat_reply_to(STREAMING_PROMPT)),
        _reviewer_adds(STREAMING_PROMPT, "runs on Sunday mornings"),
        _reviewer_adds(RESTORED_PROMPT, "reads crime novels"),
    )

    # the admin archives the user while the review of their last turn waits on the model
    with account.client() as client:
        send_message(client, REVIEWED_PROMPT, features={"memory": True})
    assert _wait_for_request(review_instance, _reviews(REVIEWED_PROMPT), REVIEW_WAIT), (
        "the memory review of a permitted user's turn never started"
    )
    _archive(review_instance, account)
    review_running.set()
    time.sleep(REVIEW_SETTLE)  # the released review gets its chance to save
    account = _restore(review_instance, account)

    # the admin archives the user while the reply to their message is still on its way
    with account.client() as client:
        send_message(client, STREAMING_PROMPT, features={"memory": True})
    assert _wait_for_request(review_instance, _chat_reply_to(STREAMING_PROMPT), REVIEW_WAIT)
    _archive(review_instance, account)
    reply_streaming.set()
    reviewed_while_archived = _wait_for_request(
        review_instance, _reviews(STREAMING_PROMPT), REVIEW_SETTLE
    )
    account = _restore(review_instance, account)

    # once restored, the user's turns are reviewed again
    with account.client() as client:
        send_message(client, RESTORED_PROMPT, features={"memory": True})
        deadline = time.monotonic() + REVIEW_WAIT
        while "reads crime novels" not in _memory_contents(client) and time.monotonic() < deadline:
            time.sleep(0.2)
        memories = _memory_contents(client)

    assert "reads crime novels" in memories, (
        f"the restored user's turn was not reviewed into a memory: {memories}"
    )
    assert not reviewed_while_archived, (
        "a turn that finished after the admin archived the user still got a memory review (#36273)"
    )
    assert sorted(memories) == sorted([STORED_MEMORY, "reads crime novels"]), (
        f"a memory review changed the memories of a user while they were archived (#36273): "
        f"{memories}"
    )


def test_background_memory_review_and_interval_take_effect_live_from_admin_config(
    instance, admin, make_user, preserve
):
    """Regression test for #36940 (6574f5ee2d): toggle review and turn interval live."""
    preserve("admin_config")
    account = make_user()

    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        assert current["ENABLE_MEMORY_BACKGROUND_REVIEW"] is False, current
        saved = client.post(
            ADMIN_CONFIG,
            json={
                **current,
                "ENABLE_MEMORIES": True,
                "ENABLE_MEMORY_BACKGROUND_REVIEW": True,
                "MEMORIES_REVIEW_INTERVAL_TURNS": 2,
            },
        )
        assert saved.status_code == 200, saved.text
        stored = client.get(ADMIN_CONFIG).json()
        assert stored["ENABLE_MEMORY_BACKGROUND_REVIEW"] is True, stored
        assert stored["MEMORIES_REVIEW_INTERVAL_TURNS"] == 2, stored

        # omitting both fields leaves them untouched
        kept = client.post(
            ADMIN_CONFIG,
            json={
                k: v
                for k, v in stored.items()
                if k not in ("ENABLE_MEMORY_BACKGROUND_REVIEW", "MEMORIES_REVIEW_INTERVAL_TURNS")
            },
        )
        assert kept.status_code == 200, kept.text
        after_omit = client.get(ADMIN_CONFIG).json()
        assert after_omit["ENABLE_MEMORY_BACKGROUND_REVIEW"] is True, after_omit
        assert after_omit["MEMORIES_REVIEW_INTERVAL_TURNS"] == 2, after_omit

    first_prompt = "remember that I collect old maps"
    second_prompt = "remember that I brew espresso at dawn"
    off_prompt = "remember that I sail on Saturdays"
    instance.upstream.reset()
    instance.upstream.queue(
        reply.text("noted first", match=_chat_reply_to(first_prompt)),
        reply.text("noted second", match=_chat_reply_to(second_prompt)),
        reply.text("noted off", match=_chat_reply_to(off_prompt)),
    )

    with account.client() as client:
        first_turn, _ = ask(client, first_prompt, features={"memory": True})
        assert not _wait_for_request(instance, _reviews(first_prompt), REVIEW_SETTLE), (
            "background review ran on turn 1 with MEMORIES_REVIEW_INTERVAL_TURNS=2"
        )
        ask(
            client,
            second_prompt,
            chat_id=first_turn.chat_id,
            parent_id=first_turn.assistant_message_id,
            history=[
                {"role": "user", "content": first_prompt},
                {"role": "assistant", "content": "noted first"},
            ],
            features={"memory": True},
        )
        assert _wait_for_request(instance, _reviews(second_prompt), REVIEW_WAIT), (
            "background review did not run on turn 2 after enabling it live via admin config"
        )

    _set_admin_config(
        instance,
        ENABLE_MEMORY_BACKGROUND_REVIEW=False,
        MEMORIES_REVIEW_INTERVAL_TURNS=1,
    )
    with account.client() as client:
        ask(client, off_prompt, features={"memory": True})
    assert not _wait_for_request(instance, _reviews(off_prompt), REVIEW_SETTLE), (
        "background review still ran after disabling ENABLE_MEMORY_BACKGROUND_REVIEW live"
    )
