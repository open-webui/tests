"""Journey: fast single-message and pair appends through `POST /api/v1/chats/{id}/messages`.

The chat page appends a newly created prompt-and-reply pair without resending or reading back the
whole conversation. Each appended message links into `history.messages` under its `parentId`, adds
itself to its parent's `childrenIds`, advances `history.currentId`, receives the caller as its
author, and persists across `GET /api/v1/chats/{id}`. Already-stored message ids are left
untouched. Only the chat's owner may append; unauthenticated callers, strangers, admins and shared
chat members (clone-only or continue mode) are refused without altering the stored chat, and
missing, deleted or malformed requests fail cleanly.

Discriminates: passes on dev c4588285f; each mutation below, made in a backend copy of
`routers/chats.py`, turns its test red. Skipping the `Chats.is_chat_owner` check fails the ACL
test; dropping the `mid not in stored` filter or skipping `set_message_authors` fails the
history-linking and attribution test.
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness.access import grant
from harness.chat_history import seed_chat
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _read_chat(client: httpx.Client, chat_id: str) -> dict:
    response = client.get(f"/api/v1/chats/{chat_id}")
    assert response.status_code == 200, f"reading chat {chat_id} failed: {response.text}"
    return response.json()["chat"]


def _share_chat(owner, chat_id: str, member, share_mode: str | None) -> str:
    with owner.client() as client:
        shared = client.post(f"/api/v1/chats/{chat_id}/share", json={"share_mode": None})
        assert shared.status_code == 200, shared.text
        updated = client.post(
            f"/api/v1/chats/shared/{chat_id}/access/update",
            json={
                "access_grants": [grant("user", member.id, "read")],
                "share_mode": share_mode,
            },
        )
        assert updated.status_code == 200, updated.text
    return shared.json()["share_id"]


def _pair_payload(parent_id: str, tag: str, *, spoof_user_id: str = "") -> tuple[str, str, dict]:
    user_id, reply_id = f"u-{tag}", f"a-{tag}"
    now = int(time.time())
    user_message = {
        "id": user_id,
        "parentId": parent_id,
        "childrenIds": [reply_id],
        "role": "user",
        "content": f"appended question {tag}",
        "models": [MOCK_MODEL_ID],
        "timestamp": now,
    }
    assistant_message = {
        "id": reply_id,
        "parentId": user_id,
        "childrenIds": [],
        "role": "assistant",
        "content": f"appended answer {tag}",
        "done": True,
        "model": MOCK_MODEL_ID,
        "timestamp": now,
    }
    if spoof_user_id:
        user_message["user_id"] = spoof_user_id
        user_message["user"] = {"id": spoof_user_id, "name": "Spoofed"}
        assistant_message["user_id"] = spoof_user_id
    return user_id, reply_id, {user_id: user_message, reply_id: assistant_message}


def test_appending_messages_links_history_persists_and_attributes_author(make_user, fat_chat):
    owner, other = make_user(), make_user()
    tag = uuid.uuid4().hex[:8]
    with owner.client() as client:
        chat_id, initial_reply_id = seed_chat(
            client,
            [
                {"id": f"q0-{tag}", "role": "user", "content": f"initial prompt {tag}"},
                {"id": f"a0-{tag}", "role": "assistant", "content": f"initial reply {tag}"},
            ],
        )

        # Append a prompt-and-reply pair with spoofed authorship and verify full tree wiring.
        user_id, reply_id, pair = _pair_payload(
            initial_reply_id, f"p1-{tag}", spoof_user_id=other.id
        )
        appended = client.post(f"/api/v1/chats/{chat_id}/messages", json={"messages": pair})
        assert appended.status_code == 200, appended.text
        assert appended.json() is True, f"unexpected append response: {appended.text}"

        stored = _read_chat(client, chat_id)
        history = stored["history"]
        messages = history["messages"]
        assert history["currentId"] == reply_id, (
            f"currentId did not advance to the appended reply: {history['currentId']}"
        )
        assert user_id in messages[initial_reply_id]["childrenIds"], (
            f"parent childrenIds missing appended user message: {messages[initial_reply_id]}"
        )
        assert messages[user_id]["parentId"] == initial_reply_id
        assert messages[user_id]["childrenIds"] == [reply_id]
        assert messages[user_id]["content"] == f"appended question p1-{tag}"
        assert messages[user_id]["user_id"] == owner.id, (
            f"spoofed user_id was not replaced by owner: {messages[user_id]}"
        )
        assert messages[user_id]["user"] == {"id": owner.id, "name": owner.name}, (
            f"spoofed user object was not replaced by owner: {messages[user_id]}"
        )
        assert messages[reply_id]["parentId"] == user_id
        assert messages[reply_id]["childrenIds"] == []
        assert messages[reply_id]["content"] == f"appended answer p1-{tag}"
        assert messages[reply_id]["user_id"] == owner.id
        assert messages[f"q0-{tag}"]["content"] == f"initial prompt {tag}"

        # Append a sibling branch under the same parent and confirm both branches stay linked.
        branch_id = f"branch-{tag}"
        branched = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={
                "messages": {
                    branch_id: {
                        "id": branch_id,
                        "parentId": initial_reply_id,
                        "childrenIds": [],
                        "role": "user",
                        "content": f"alternate branch {tag}",
                        "timestamp": int(time.time()),
                    }
                }
            },
        )
        assert branched.status_code == 200 and branched.json() is True, branched.text

        after_branch = _read_chat(client, chat_id)["history"]
        assert after_branch["currentId"] == branch_id
        assert set(after_branch["messages"][initial_reply_id]["childrenIds"]) == {
            user_id,
            branch_id,
        }, f"branch append dropped an existing child: {after_branch['messages'][initial_reply_id]}"

        # Already-stored ids are left untouched even when mixed with a brand-new message.
        follow_id = f"follow-{tag}"
        mixed = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={
                "messages": {
                    user_id: {
                        "id": user_id,
                        "parentId": initial_reply_id,
                        "role": "user",
                        "content": "tampered content that must be ignored",
                    },
                    follow_id: {
                        "id": follow_id,
                        "parentId": branch_id,
                        "childrenIds": [],
                        "role": "assistant",
                        "content": f"branch reply {tag}",
                        "done": True,
                        "model": MOCK_MODEL_ID,
                        "timestamp": int(time.time()),
                    },
                }
            },
        )
        assert mixed.status_code == 200 and mixed.json() is True, mixed.text

        after_mixed = _read_chat(client, chat_id)["history"]
        assert after_mixed["messages"][user_id]["content"] == f"appended question p1-{tag}", (
            "an existing stored message was overwritten by POST /messages"
        )
        assert after_mixed["currentId"] == follow_id
        assert follow_id in after_mixed["messages"][branch_id]["childrenIds"]

        # Duplicate-only and empty payloads succeed as no-ops without altering history.
        duplicate_only = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={"messages": {follow_id: {"id": follow_id, "content": "ignored again"}}},
        )
        empty = client.post(f"/api/v1/chats/{chat_id}/messages", json={"messages": {}})
        assert duplicate_only.status_code == 200 and duplicate_only.json() is True
        assert empty.status_code == 200 and empty.json() is True
        after_noops = _read_chat(client, chat_id)["history"]
        assert after_noops["messages"][follow_id]["content"] == f"branch reply {tag}"
        assert after_noops["currentId"] == follow_id

        # Appending to a long stored chat preserves existing messages and links cleanly.
        fat = fat_chat(owner, "fat-1mb")
        fat_parent = fat.manifest["last_reply"]
        before_fat = _read_chat(client, fat.chat_id)["history"]
        fat_count = len(before_fat["messages"])
        fat_user_id, fat_reply_id, fat_pair = _pair_payload(fat_parent, f"fat-{tag}")
        fat_appended = client.post(
            f"/api/v1/chats/{fat.chat_id}/messages", json={"messages": fat_pair}
        )
        assert fat_appended.status_code == 200 and fat_appended.json() is True, fat_appended.text
        after_fat = _read_chat(client, fat.chat_id)["history"]
        assert len(after_fat["messages"]) == fat_count + 2, (
            f"fat chat message count was {len(after_fat['messages'])}, expected {fat_count + 2}"
        )
        assert after_fat["currentId"] == fat_reply_id
        assert fat_user_id in after_fat["messages"][fat_parent]["childrenIds"]
        assert after_fat["messages"][fat_reply_id]["parentId"] == fat_user_id


def test_appending_messages_enforces_owner_acl_and_rejects_invalid_requests(
    instance, admin, make_user
):
    owner, stranger, reader, continue_member = (
        make_user(),
        make_user(),
        make_user(),
        make_user(),
    )
    tag = uuid.uuid4().hex[:8]
    with owner.client() as owner_client:
        chat_id, parent_id = seed_chat(
            owner_client,
            [
                {"id": f"q-{tag}", "role": "user", "content": f"hello {tag}"},
                {"id": f"a-{tag}", "role": "assistant", "content": f"world {tag}"},
            ],
        )
        continue_chat_id, continue_parent_id = seed_chat(
            owner_client,
            [
                {"id": f"cq-{tag}", "role": "user", "content": f"shared hello {tag}"},
                {"id": f"ca-{tag}", "role": "assistant", "content": f"shared world {tag}"},
            ],
        )
    _share_chat(owner, chat_id, reader, share_mode=None)
    _share_chat(owner, continue_chat_id, continue_member, share_mode="continue")

    def attempt(
        actor_client: httpx.Client, target_chat: str, target_parent: str, label: str
    ) -> None:
        injected_id = f"inj-{label}-{tag}"
        response = actor_client.post(
            f"/api/v1/chats/{target_chat}/messages",
            json={
                "messages": {
                    injected_id: {
                        "id": injected_id,
                        "parentId": target_parent,
                        "childrenIds": [],
                        "role": "user",
                        "content": f"unauthorized {label}",
                    }
                }
            },
        )
        assert response.status_code in (401, 403, 404), (
            f"{label} was allowed to append to chat {target_chat}: "
            f"HTTP {response.status_code} {response.text}"
        )
        with owner.client() as check_client:
            stored = _read_chat(check_client, target_chat)["history"]
        assert injected_id not in stored["messages"], (
            f"{label}'s message persisted despite rejection"
        )
        assert stored["currentId"] == target_parent, f"{label} moved currentId despite rejection"

    with httpx.Client(base_url=instance.base_url, timeout=15.0) as anon_client:
        attempt(anon_client, chat_id, parent_id, "anonymous")
    for label, actor, target_chat, target_parent in (
        ("stranger", stranger, chat_id, parent_id),
        ("admin", admin, chat_id, parent_id),
        ("clone-reader", reader, chat_id, parent_id),
        ("continue-member", continue_member, continue_chat_id, continue_parent_id),
    ):
        with actor.client() as actor_client:
            attempt(actor_client, target_chat, target_parent, label)

    with owner.client() as owner_client:
        missing_id = f"missing-{uuid.uuid4()}"
        missing = owner_client.post(
            f"/api/v1/chats/{missing_id}/messages",
            json={"messages": {"m1": {"id": "m1", "role": "user", "content": "orphan"}}},
        )
        assert missing.status_code in (401, 404), (
            f"missing chat accepted append: HTTP {missing.status_code} {missing.text}"
        )

        # Deleted chat must also refuse appends cleanly.
        doomed_id, _ = seed_chat(
            owner_client, [{"id": f"dq-{tag}", "role": "user", "content": "bye"}]
        )
        deleted = owner_client.delete(f"/api/v1/chats/{doomed_id}")
        assert deleted.status_code == 200, deleted.text
        after_delete = owner_client.post(
            f"/api/v1/chats/{doomed_id}/messages",
            json={"messages": {"m2": {"id": "m2", "role": "user", "content": "after delete"}}},
        )
        assert after_delete.status_code in (401, 404), (
            f"deleted chat accepted append: HTTP {after_delete.status_code} {after_delete.text}"
        )

        # Malformed payloads fail validation without touching the chat.
        for bad_body in ({}, {"messages": ["not-a-dict"]}, {"messages": "not-a-dict"}):
            invalid = owner_client.post(f"/api/v1/chats/{chat_id}/messages", json=bad_body)
            assert invalid.status_code == 422, (
                f"invalid body {bad_body!r} returned HTTP {invalid.status_code}: {invalid.text}"
            )
        final_history = _read_chat(owner_client, chat_id)["history"]
        assert final_history["currentId"] == parent_id
