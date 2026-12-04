"""Journey: compacting a chat on demand, the way the chat menu's compact action does.

`POST /api/v1/chats/{id}/compact` asks a model for a summary of the current branch up to its
last message, stores it on that message and answers how much was dropped along with the
context usage the next turn will be judged by. The next turn then sends the provider the system
prompt with the summary and only what follows the checkpoint. Automatic compaction during a
turn is covered in test_context_compaction.py, which never calls this endpoint.

Discriminates: in a backend copy, storing the summary on the first message of the branch in
place of the current one fails the checkpoint, next-turn and previous-summary tests, and
walking every message of the chat in place of the current branch fails the branch test.

The cap test pins fix 275e0f40e (PR open-webui/open-webui#33726): with no task model settings
the summary request was capped at 1000 tokens, which a reasoning model could spend thinking and
leave the summary empty or cut off. It passes on dev e8c0ad85e and fails on a backend copy with
275e0f40e reverted (the request carries `max_tokens: 1000`); the task model settings test passes
on both.

The failed-reply test pins open-webui/open-webui#34434: compacting a chat whose last reply had
failed stored the summary on that empty reply, which the next turn does not send, so the next
turn resent the whole chat. It fails on dev fcff23152 (the next turn carries every earlier
message and no summary) and passes with fix f1f7bec4b.

The replaced-usage test pins stale context usage after compacting on demand: the summary goes
on the last reply, whose reported usage still counted the whole chat, so the context usage kept
the size from before the compaction and, once later replies reported no usage, a turn compacted
the short chat again. It fails on dev f1bcf9369 (120,500 tokens after the compaction and a
second summary request) and passes with the fix that leaves that reply's usage out of the count.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.chat import ask
from harness.chat_history import seed_chat
from harness.upstream import MOCK_MODEL_ID, conversation

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
SYSTEM_PROMPT = "You are a careful travel agent."
SUMMARY = "SUMMARY OF THE WHOLE TRIP"


def is_summary_request(body: dict) -> bool:
    return not body.get("stream")


def summary_prompts(upstream) -> list[str]:
    return [
        body["messages"][0]["content"]
        for body in upstream.chat_requests()
        if is_summary_request(body)
    ]


def turns(count: int) -> list[dict]:
    messages = []
    for number in range(1, count + 1):
        messages.append({"role": "user", "content": f"question {number}"})
        messages.append({"role": "assistant", "content": f"answer {number}"})
    return [{**message, "id": str(uuid.uuid4())} for message in messages]


def switch_compaction_on(admin, threshold: int) -> None:
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        updated = client.post(
            CHAT_CONFIG[1],
            json={
                **current,
                "ENABLE_CONTEXT_COMPACTION": True,
                "CONTEXT_COMPACTION_TOKEN_THRESHOLD": threshold,
                "CONTEXT_COMPACTION_TOKEN_CAP": threshold,
            },
        )
    assert updated.status_code == 200, updated.text


@pytest.fixture
def compaction_on(admin, preserve):
    """Compaction switched on with a threshold no turn in these tests reaches by itself."""
    preserve(CHAT_CONFIG)
    switch_compaction_on(admin, 1_000_000)


def compact(client: httpx.Client, chat_id: str, **form) -> dict:
    answered = client.post(f"/api/v1/chats/{chat_id}/compact", json=form or None)
    assert answered.status_code == 200, answered.text
    return answered.json()


def stored_messages(client: httpx.Client, chat_id: str) -> dict:
    return client.get(f"/api/v1/chats/{chat_id}").json()["chat"]["history"]["messages"]


def test_compacting_stores_the_summary_on_the_current_message(make_user, upstream, compaction_on):
    history = turns(3)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request))
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, history)
        before = client.get(f"/api/v1/chats/{chat_id}").json()["context_usage"]
        result = compact(client, chat_id)
        stored = stored_messages(client, chat_id)

    assert result["compacted"] is True
    assert (result["dropped_messages"], result["kept_messages"]) == (5, 1)
    assert result["summary_chars"] == len(SUMMARY)
    assert result["context_usage"]["tokens"] < before["tokens"]
    assert stored[last_id]["contextSummary"] == SUMMARY
    assert [message_id for message_id, entry in stored.items() if entry.get("contextSummary")] == [
        last_id
    ]
    [prompt] = summary_prompts(upstream)
    compacted_part = prompt.split("### Messages Being Compacted:")[1]
    compacted_part, recent_part = compacted_part.split("### Recent Messages Kept In Context:")
    assert "question 1" in compacted_part and "answer 2" in compacted_part
    assert "answer 3" in recent_part and "question 1" not in recent_part


def test_the_next_turn_sends_the_summary_and_what_follows_it(make_user, upstream, compaction_on):
    upstream.queue(reply.text(SUMMARY, match=is_summary_request), reply.text("answer 4"))
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(3))
        compact(client, chat_id)
        ask(
            client,
            "question 4",
            chat_id=chat_id,
            parent_id=last_id,
            history=[{"role": "system", "content": SYSTEM_PROMPT}],
        )

    sent = conversation([body for body in upstream.chat_requests() if body.get("stream")][-1])
    assert sent[0]["role"] == "system"
    assert sent[0]["content"].startswith(SYSTEM_PROMPT)
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"]
    assert [message["content"] for message in sent[1:]] == ["answer 3", "question 4"]


@pytest.mark.regression
def test_compacting_after_a_failed_reply_shrinks_the_next_turn(make_user, upstream, compaction_on):
    """open-webui/open-webui#34434: the summary went on the failed reply, which the next turn
    leaves out, so the next turn resent the whole chat without it."""
    upstream.queue(
        reply.error(400, "maximum context length exceeded", match=reply.answering("question 3")),
        reply.text(SUMMARY, match=is_summary_request),
        reply.text("answer 4", match=reply.answering("question 4")),
    )
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(2))
        turn, failed = ask(client, "question 3", chat_id=chat_id, parent_id=last_id)
        assert failed.get("error"), f"control: the reply did not fail: {failed}"
        result = compact(client, chat_id)
        ask(client, "question 4", chat_id=chat_id, parent_id=turn.assistant_message_id)

    assert result["compacted"] is True
    sent = conversation([body for body in upstream.chat_requests() if body.get("stream")][-1])
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"], (
        f"the next turn has no summary: {sent[0]}"
    )
    assert [message["content"] for message in sent[1:]] == ["question 3", "question 4"]


@pytest.mark.regression
def test_compacting_drops_the_usage_of_the_history_it_replaced(
    make_user, admin, upstream, compaction_on
):
    """The summary went on a reply whose usage still counted the whole chat, so the context
    usage kept the size from before the compaction and, with replies that report no usage,
    a later turn compacted the short chat again."""
    switch_compaction_on(admin, 100_000)
    history = turns(3)
    history[-1]["usage"] = {"prompt_tokens": 120_000, "completion_tokens": 500}
    upstream.queue(
        reply.text(SUMMARY, match=is_summary_request),
        reply.text("answer 4", match=reply.answering("question 4")),
        reply.text("answer 5", match=reply.answering("question 5")),
    )
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, history)
        before = client.get(f"/api/v1/chats/{chat_id}").json()["context_usage"]
        result = compact(client, chat_id)
        after = client.get(f"/api/v1/chats/{chat_id}").json()["context_usage"]
        turn, _ = ask(client, "question 4", chat_id=chat_id, parent_id=last_id)
        ask(client, "question 5", chat_id=chat_id, parent_id=turn.assistant_message_id)

    assert before["tokens"] == 120_500, f"control: the reported usage was not counted: {before}"
    assert result["compacted"] is True
    assert result["context_usage"]["tokens"] < 100, (
        f"the compact answer still counts the replaced history: {result['context_usage']}"
    )
    assert after["tokens"] < 100, f"the reopened chat still counts the replaced history: {after}"
    assert len(summary_prompts(upstream)) == 1, "a later turn compacted the short chat again"
    sent = conversation([body for body in upstream.chat_requests() if body.get("stream")][-1])
    assert f"[CONVERSATION SUMMARY]\n{SUMMARY}" in sent[0]["content"]
    assert [message["content"] for message in sent[1:]] == [
        "answer 3",
        "question 4",
        "answer 4",
        "question 5",
    ]


def test_a_second_compaction_builds_on_the_previous_summary(make_user, upstream, compaction_on):
    upstream.queue(
        reply.text(SUMMARY, match=is_summary_request),
        reply.text("answer 4"),
        reply.text("SECOND SUMMARY", match=is_summary_request),
    )
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, turns(3))
        compact(client, chat_id)
        again_at_once = compact(client, chat_id)
        turn, _ = ask(client, "question 4", chat_id=chat_id, parent_id=last_id)
        result = compact(client, chat_id)
        stored = stored_messages(client, chat_id)

    assert again_at_once["compacted"] is False
    assert again_at_once["reason"] == "too_short"
    assert result["compacted"] is True
    assert stored[turn.assistant_message_id]["contextSummary"] == "SECOND SUMMARY"
    second_prompt = summary_prompts(upstream)[-1]
    assert f"### Previous Summary:\n{SUMMARY}" in second_prompt


def test_only_the_current_branch_is_summarized(make_user, upstream, compaction_on):
    history = turns(2)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request))
    with make_user().client() as client:
        chat_id, last_id = seed_chat(client, history)
        # a sibling answer to question 2, left behind when the user went back to the first one
        chat = client.get(f"/api/v1/chats/{chat_id}").json()["chat"]
        messages = chat["history"]["messages"]
        sibling_id = str(uuid.uuid4())
        messages[sibling_id] = {
            **messages[last_id],
            "id": sibling_id,
            "content": "an abandoned answer",
        }
        messages[history[2]["id"]]["childrenIds"].append(sibling_id)
        updated = client.post(f"/api/v1/chats/{chat_id}", json={"chat": chat})
        assert updated.status_code == 200, updated.text
        result = compact(client, chat_id)

    assert result["compacted"] is True
    [prompt] = summary_prompts(upstream)
    assert "answer 2" in prompt
    assert "an abandoned answer" not in prompt


def test_the_model_can_be_chosen_and_must_exist(make_user, upstream, compaction_on):
    upstream.queue(reply.text(SUMMARY, match=is_summary_request))
    with make_user().client() as client:
        chat_id, _ = seed_chat(client, turns(2))
        result = compact(client, chat_id, model=MOCK_MODEL_ID)
        chat_id_without_model, _ = seed_chat(client, turns(2), model="")
        refused = client.post(f"/api/v1/chats/{chat_id_without_model}/compact", json={})

    assert result["compacted"] is True
    assert [body["model"] for body in upstream.chat_requests()] == [MOCK_MODEL_ID]
    assert refused.status_code == 400, refused.text


def summary_requests(upstream) -> list[dict]:
    return [body for body in upstream.chat_requests() if is_summary_request(body)]


def test_the_summary_is_not_capped_at_1000_tokens(make_user, upstream, compaction_on):
    # a reasoning model spent the 1000 tokens thinking and left the summary empty (#33726)
    upstream.queue(reply.text(SUMMARY, match=is_summary_request))
    with make_user().client() as client:
        chat_id, _ = seed_chat(client, turns(3))
        compact(client, chat_id)

    [sent] = summary_requests(upstream)
    caps = {key: sent[key] for key in ("max_tokens", "max_completion_tokens") if key in sent}
    assert caps == {}, f"the summary request is capped with no cap set anywhere: {caps}"


def test_the_task_model_settings_still_reach_the_summary(
    make_user, upstream, compaction_on, preserve
):
    preserve("tasks")
    with make_user(role="admin").client() as admin_client:
        current = admin_client.get("/api/v1/system_model/config").json()
        saved = admin_client.post(
            "/api/v1/system_model/config/update",
            json={**current, "SYSTEM_MODEL_PARAMS": {"max_tokens": 4321}},
        )
        assert saved.status_code == 200, saved.text
    upstream.queue(reply.text(SUMMARY, match=is_summary_request))
    with make_user().client() as client:
        chat_id, _ = seed_chat(client, turns(3))
        compact(client, chat_id)

    [sent] = summary_requests(upstream)
    assert sent.get("max_tokens") == 4321, f"the admin's task model settings were dropped: {sent}"


def test_nothing_is_compacted_while_compaction_is_off(make_user, upstream):
    with make_user().client() as client:
        chat_id, _ = seed_chat(client, turns(3))
        result = compact(client, chat_id)

    assert result == {"ok": True, "compacted": False, "reason": "disabled", "context_usage": None}
    assert upstream.chat_requests() == []


def test_a_single_message_is_too_short_to_compact(make_user, upstream, compaction_on):
    with make_user().client() as client:
        chat_id, _ = seed_chat(client, turns(1)[:1])
        result = compact(client, chat_id)

    assert (result["compacted"], result["reason"]) == (False, "too_short")
    assert upstream.chat_requests() == []


def test_another_users_chat_cannot_be_compacted(make_user, upstream, compaction_on):
    with make_user().client() as owner:
        chat_id, _ = seed_chat(owner, turns(3))
    with make_user().client() as stranger:
        refused = stranger.post(f"/api/v1/chats/{chat_id}/compact", json={})

    assert refused.status_code == 401, refused.text
    assert upstream.chat_requests() == []
