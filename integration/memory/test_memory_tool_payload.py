"""Memories written from a chat record their model and reply, and replies carry no stored meta.

0.11.4 `e9a0164690`: `/memories/update` stamped a new memory's meta with the chat metadata's
`model`, which on the chat path is the whole resolved model entry (name, info, params, access
control), and both that route and `/memories/path` returned every memory with its stored
`meta`. The memory tools hand those replies to the model. The fix records `model['id']` and
serializes memory rows without `meta`.

Issue #36503 (fixed by dd676a9df8, #36504): since 5b32954a7d a memory the model or the
background memory review saved during a chat recorded no model and no message, as both read
the request's metadata, which the chat no longer fills in for each reply. They now get the
reply's own metadata. A replace that left out the path also cleared the memory's path until
5180e81407, which keeps it and clears it only for an empty path.

The model reading a stored memory back through `list_memories` is also checked here (moved from
the browser memories tests, whose page showed nothing more than the tool result).

Twin of unit/memory/test_memory_tool_payload.py.

Discriminates: passes on dev bbfa876af; reverting `e9a0164690` fails the three narrow tests (the
stored meta holds the whole model entry and both replies carry `meta`). The `list_memories` test
fails in a backend copy whose tool lists nothing. The model-id, replace and background review
tests pass on dev d1afcc925 and fail on dd676a9df8^ (no model and no message recorded); the
replace test fails on 5180e81407^ (the replace drops the path). Recording no message id in
`apply_memory_updates` on dev turns those three red.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Callable

import pytest

from harness import upstream as reply
from harness.actors import create_user
from harness.chat import ChatTurn, ask
from harness.upstream import MOCK_MODEL_ID, conversation

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

PREFERENCE = {"action": "add", "content": "prefers tea over coffee", "path": "work/preferences"}
REVIEW_EVERY_TURN = {
    "ENABLE_MEMORY_BACKGROUND_REVIEW": "true",
    "MEMORIES_REVIEW_INTERVAL_TURNS": "1",
}
REVIEWER_PROMPT = "private memory reviewer"
REVIEW_WAIT = 10.0


@pytest.fixture
def account(make_user):
    return make_user()


def _stored_memories(client) -> list[dict]:
    listed = client.get("/api/v1/memories/")
    assert listed.status_code == 200, listed.text
    return listed.json()


def _memories_at(client, path: str) -> list[dict]:
    listed = client.post("/api/v1/memories/path", json={"path": path})
    assert listed.status_code == 200, listed.text
    return listed.json()["memories"]


def _model_updates_memory(client, upstream, prompt: str, operations: list[dict]) -> ChatTurn:
    """One chat turn in which the model calls `update_memory` with `operations`."""
    tagged = f"{prompt} ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(tagged)
    upstream.queue(
        reply.tool_call("update_memory", {"operations": operations}, match=answering),
        reply.text("noted", match=answering),
    )
    turn, _ = ask(client, tagged, features={"memory": True})
    tool_results = [
        entry["content"]
        for body in upstream.chat_requests()
        if answering(body)
        for entry in conversation(body)
        if entry["role"] == "tool"
    ]
    assert tool_results, f"update_memory never ran for {tagged!r}"
    assert '"error"' not in tool_results[-1], f"update_memory failed: {tool_results[-1]}"
    return turn


def test_a_memory_written_by_the_model_records_its_model_id_and_the_message_that_saved_it(
    account, upstream
):
    upstream.queue(
        reply.tool_call("update_memory", {"operations": [PREFERENCE]}), reply.text("noted")
    )
    with account.client() as client:
        turn, _ = ask(client, "remember that I prefer tea", features={"memory": True})
        [memory] = _stored_memories(client)

    assert memory["meta"]["model"] == MOCK_MODEL_ID, (
        f"the memory stored the whole model entry instead of its id: {memory['meta']['model']!r}"
    )
    assert memory["meta"]["created_by"] == "tool"
    assert memory["meta"]["chat_id"] == turn.chat_id
    assert memory["meta"]["message_id"] == turn.assistant_message_id, (
        f"the memory does not name the reply that saved it (#36503): {memory['meta']}"
    )

    tool_result = next(
        entry for entry in conversation(upstream.chat_requests()[-1]) if entry["role"] == "tool"
    )
    [written] = json.loads(tool_result["content"])
    assert "meta" not in written["memory"], "the tool reply handed the model the stored meta"


def test_the_update_route_returns_memories_without_their_meta(account):
    with account.client() as client:
        updated = client.post("/api/v1/memories/update", json={"operations": [PREFERENCE]})
    assert updated.status_code == 200, updated.text

    [result] = updated.json()
    assert result["status"] == "created"
    assert "meta" not in result["memory"], "the update reply carried the memory's stored meta"
    assert result["memory"]["content"] == "prefers tea over coffee"
    assert result["memory"]["path"] == "work/preferences"


def test_the_path_listing_returns_memories_without_their_meta(account):
    with account.client() as client:
        client.post("/api/v1/memories/update", json={"operations": [PREFERENCE]})
        listed = client.post("/api/v1/memories/path", json={"path": "work/preferences"})
    assert listed.status_code == 200, listed.text

    [memory] = listed.json()["memories"]
    assert "meta" not in memory, "the path listing carried the memory's stored meta"
    assert memory["content"] == "prefers tea over coffee"


def test_a_replace_by_the_model_keeps_the_path_it_leaves_out_and_an_empty_path_clears_it(
    account, upstream
):
    with account.client() as client:
        _model_updates_memory(client, upstream, "remember that I prefer tea", [PREFERENCE])
        [saved] = _stored_memories(client)
        assert saved["path"] == "work/preferences", (
            f"the memory was saved without its path: {saved}"
        )

        reworded = "prefers green tea over coffee"
        rewording_turn = _model_updates_memory(
            client,
            upstream,
            "actually I prefer green tea",
            [{"action": "replace", "id": saved["id"], "content": reworded}],
        )
        [kept] = _stored_memories(client)
        under_path_after_rewording = _memories_at(client, "work/preferences")

        _model_updates_memory(
            client,
            upstream,
            "that preference is not about work",
            [{"action": "replace", "id": saved["id"], "content": "prefers green tea", "path": ""}],
        )
        [cleared] = _stored_memories(client)
        under_path_after_clearing = _memories_at(client, "work/preferences")

    assert kept["content"] == reworded, f"the replace did not change the memory: {kept}"
    assert kept["path"] == "work/preferences", (
        f"a replace that left out the path dropped the memory's path: {kept['path']!r}"
    )
    assert [memory["id"] for memory in under_path_after_rewording] == [saved["id"]], (
        f"the reworded memory is no longer listed under its path: {under_path_after_rewording}"
    )
    assert (kept["meta"]["chat_id"], kept["meta"]["message_id"]) == (
        rewording_turn.chat_id,
        rewording_turn.assistant_message_id,
    ), f"the replaced memory does not name the reply that changed it: {kept['meta']}"

    assert cleared["content"] == "prefers green tea"
    assert not cleared["path"], f"an empty path did not clear the path: {cleared['path']!r}"
    assert under_path_after_clearing == [], (
        f"a memory whose path was cleared is still listed under it: {under_path_after_clearing}"
    )


@pytest.mark.parametrize("source", [None, "background_review"])
def test_a_memory_written_outside_a_chat_keeps_its_source_and_no_model(account, source):
    form = {"operations": [PREFERENCE], **({"source": source} if source else {})}
    with account.client() as client:
        client.post("/api/v1/memories/update", json=form).raise_for_status()
        [memory] = _stored_memories(client)

    assert memory["meta"]["created_by"] == (source or "tool")
    assert memory["meta"]["model"] is None


def _reviews(prompt: str) -> Callable[[dict], bool]:
    """A `match` for the background memory review of the chat that asked `prompt`."""
    return lambda body: (
        REVIEWER_PROMPT in str(body.get("messages")) and prompt in str(body.get("messages"))
    )


def _chat_reply_to(prompt: str) -> Callable[[dict], bool]:
    answers = reply.answering(prompt)
    return lambda body: answers(body) and REVIEWER_PROMPT not in str(body.get("messages"))


@pytest.mark.slow
def test_a_memory_the_background_review_saves_names_the_reply_it_reviewed(instance_with):
    reviewing = instance_with(REVIEW_EVERY_TURN)
    account = create_user(reviewing)
    prompt = f"I moved to Lisbon last month ({uuid.uuid4().hex[:8]})"
    fact = f"lives in Lisbon ({uuid.uuid4().hex[:8]})"
    review = {"operations": [{"action": "add", "type": "user", "path": "", "content": fact}]}
    reviewing.upstream.queue(
        reply.text("noted", match=_chat_reply_to(prompt)),
        reply.text(json.dumps(review), match=_reviews(prompt)),
    )

    with account.client() as client:
        turn, _ = ask(client, prompt, features={"memory": True})
        deadline = time.monotonic() + REVIEW_WAIT
        saved = []
        while not saved and time.monotonic() < deadline:
            saved = [memory for memory in _stored_memories(client) if memory["content"] == fact]
            time.sleep(0.2)

    assert saved, "the background review of the turn saved no memory"
    origin = {
        key: saved[0]["meta"].get(key) for key in ("created_by", "chat_id", "message_id", "model")
    }
    assert origin == {
        "created_by": "background_review",
        "chat_id": turn.chat_id,
        "message_id": turn.assistant_message_id,
        "model": MOCK_MODEL_ID,
    }, f"the reviewed memory does not name its chat, reply and model (#36503): {origin}"


def test_the_model_reads_a_memory_through_its_list_memories_tool(account, upstream):
    stored = "I keep bees on the roof."
    with account.client() as client:
        client.post(
            "/api/v1/memories/add", json={"content": stored, "type": "user"}
        ).raise_for_status()
        upstream.queue(reply.tool_call("list_memories", {}), reply.text("Your notes say bees."))
        ask(client, "check your notes: what is on my roof?", features={"memory": True})

    tool_results = [
        entry for entry in conversation(upstream.chat_requests()[-1]) if entry["role"] == "tool"
    ]
    assert tool_results, "the memory tool's result never reached the model"
    assert stored in str(tool_results[0]["content"]), "the memory tool did not return the memory"
