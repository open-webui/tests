"""Journey: Home dashboard waiting-chats and automation-result endpoints.

`GET /api/v1/activity/waiting` returns the caller's own active, non-internal chats currently paused
for tool approval (`question: false`) or an `ask_user` prompt (`question: true`), newest first,
with `limit` (1 to 50) and a `more` flag when more waiting chats exist. Completed and in-flight
streaming chats stay out; resolving an approval or answering a question clears the entry; archived
chats drop out until unarchived; internal subagent chats and other users' chats (including chats in
shared folders and across admin accounts) never appear.

`GET /api/v1/automations/{id}/result` returns the latest run status, chat id, epoch-second
timestamp and assistant reply text for an automation, for its owner alone. Before any run it returns
null run fields; after a run it returns the model's reply (ignoring later manual turns in an ongoing
chat) and after a failed run it returns `status: "error"` with `content: null`. The server records
the run before emitting `automation:result` over Socket.IO (for both success and error), so loading
`/result` on receipt sees the new run immediately. Strangers, direct-grant readers and writers,
shared-folder readers and writers, and admins all receive 404 on someone else's automation, while
missing automations return 404 and callers without `features.automations` or with automations
disabled receive 403.

Discriminates: journey, no fix. All four tests pass on dev 73cc89edb. In a backend copy of
73cc89edb: forcing `question=False` and `more=False` in `get_waiting_chats` turns the waiting
list order/question/pagination test red (`[False, False, False]` instead of `[False, True, False]`);
dropping the `user_id`, `archived` and `internal` predicates turns the exclusions test red
(archived, internal subagent and teammate chats leak into the owner's list); dropping the
`ChatMessage.created_at <= run.created_at // 1_000_000_000` cutoff in `get_automation_result` turns
the lifecycle test red (a later manual reply overwrites the automation result); dropping the
`automation.user_id != user.id` check turns the access-control test red (`folder_reader` gets 200
with the owner's reply).
"""

from __future__ import annotations

import threading
import time
import uuid

import httpx
import pytest

from harness import automations, socket_client
from harness import upstream as reply
from harness.access import grant
from harness.actors import Actor
from harness.chat import ChatTurn, ask, send_message, wait_for_reply
from harness.subagents import delegated, report_of

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

WAITING = "/api/v1/activity/waiting"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
SUBAGENTS_CONFIG = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
PERMISSIONS = "/api/v1/users/default/permissions"

# Far-future start so the scheduler never triggers an automation on its own.
FUTURE_SCHEDULE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"
WAIT_TIMEOUT = 30.0


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _ok(response: httpx.Response):
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _set_admin_config(admin: Actor, **changes) -> None:
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        saved = _ok(client.post(ADMIN_CONFIG, json={**current, **changes}))
    for key, value in changes.items():
        assert saved[key] == value, f"admin setting {key} did not save: {saved}"


def _set_chat_config(admin: Actor, **changes) -> None:
    with admin.client() as client:
        current = _ok(client.get(CHAT_CONFIG[0]))
        saved = _ok(client.post(CHAT_CONFIG[1], json={**current, **changes}))
    for key, value in changes.items():
        assert saved[key] == value, f"chat setting {key} did not save: {saved}"


def _set_subagents_enabled(admin: Actor, enabled: bool) -> None:
    with admin.client() as client:
        current = _ok(client.get(SUBAGENTS_CONFIG[0]))
        saved = _ok(client.post(SUBAGENTS_CONFIG[1], json={**current, "ENABLE_SUBAGENTS": enabled}))
    assert saved["ENABLE_SUBAGENTS"] is enabled, saved


def _set_default_permissions(admin: Actor, **sections: dict) -> None:
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        for section, values in sections.items():
            permissions.setdefault(section, {}).update(values)
        _ok(client.post(PERMISSIONS, json=permissions))


def _waiting(account: Actor, **params) -> dict:
    with account.client() as client:
        return _ok(client.get(WAITING, params=params))


def _ask_user_question() -> dict:
    return {
        "id": "q1",
        "question": "Which harbour should we check?",
        "options": [
            {"label": "North", "description": "Outer breakwater"},
            {"label": "South", "description": "Inner basin"},
        ],
    }


def _wait_until_pending(
    client: httpx.Client, chat_id: str, message_id: str, call_id: str = "call_1"
) -> dict:
    deadline = time.monotonic() + WAIT_TIMEOUT
    seen: list[dict] = []
    while time.monotonic() < deadline:
        stored = _ok(client.get(f"/api/v1/chats/{chat_id}"))
        message = stored["chat"]["history"]["messages"].get(message_id, {})
        seen = message.get("output") or []
        for entry in seen:
            if (
                entry.get("type") == "function_call"
                and entry.get("call_id") == call_id
                and entry.get("status") == "pending"
            ):
                return entry
        time.sleep(0.1)
    raise AssertionError(
        f"tool call {call_id} in chat {chat_id} never paused for approval; output={seen}"
    )


def _resolve(
    client: httpx.Client,
    chat_id: str,
    message_id: str,
    action: str,
    *,
    call_id: str = "call_1",
    answers: dict | None = None,
) -> None:
    body: dict = {"call_id": call_id, "action": action}
    if answers is not None:
        body["answers"] = answers
    _ok(client.post(f"/api/v1/chats/{chat_id}/messages/{message_id}/resolve", json=body))


def _safe_resolve_and_finish(actor: Actor, turn: ChatTurn, call_id: str = "call_1") -> None:
    with actor.client() as client:
        resp = client.get(f"/api/v1/chats/{turn.chat_id}")
        if resp.status_code != 200:
            return
        msg = resp.json()["chat"]["history"]["messages"].get(turn.assistant_message_id, {})
        if msg.get("done") is True:
            return
        pending = [
            entry
            for entry in msg.get("output") or []
            if entry.get("type") == "function_call" and entry.get("status") == "pending"
        ]
        for entry in pending:
            cid = entry.get("call_id") or call_id
            client.post(
                f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
                json={"call_id": cid, "action": "reject"},
            )
        if pending:
            wait_for_reply(client, turn)


# ------------------------------------------------------------------ GET /api/v1/activity/waiting


def test_waiting_chats_distinguish_approvals_and_questions_order_newest_first_paginate_and_clear(
    admin, preserve, make_user, upstream
):
    preserve(CHAT_CONFIG)
    _set_chat_config(admin, ENABLE_TOOL_PERMISSIONS=True)
    account = make_user()
    tag = _tag()

    # Empty state for a fresh user.
    assert _waiting(account) == {"items": [], "more": False}

    # A completed chat does not appear in waiting.
    q_done = f"Completed ping {tag}"
    upstream.queue(reply.text("Pong.", match=reply.answering(q_done)))
    with account.client() as client:
        ask(client, q_done)
    assert _waiting(account) == {"items": [], "more": False}

    # An actively streaming chat (done=False, no pending approval) does not appear in waiting.
    release_stream = threading.Event()
    q_stream = f"Streaming ping {tag}"
    upstream.queue(
        reply.text(
            ["First chunk ", "second chunk."],
            hold=release_stream,
            hold_after=1,
            match=reply.answering(q_stream),
        )
    )
    try:
        with account.client() as client:
            stream_turn = send_message(client, q_stream)
            deadline = time.monotonic() + WAIT_TIMEOUT
            while time.monotonic() < deadline:
                if any(reply.answering(q_stream)(req) for req in upstream.chat_requests()):
                    break
                time.sleep(0.05)
            else:
                raise AssertionError("streaming request never reached upstream")
            assert _waiting(account) == {"items": [], "more": False}, (
                "an actively streaming chat without a pending approval showed as waiting"
            )
    finally:
        release_stream.set()
    with account.client() as client:
        wait_for_reply(client, stream_turn)

    q_approve = f"Check pier clock {tag}"
    q_question = f"Pick a harbour {tag}"
    q_reject = f"Check lighthouse clock {tag}"
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q_approve)),
        reply.text("Pier clock checked.", match=reply.answering(q_approve)),
        reply.tool_call(
            "ask_user", {"questions": [_ask_user_question()]}, match=reply.answering(q_question)
        ),
        reply.text("North harbour selected.", match=reply.answering(q_question)),
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q_reject)),
        reply.text("Skipped lighthouse check.", match=reply.answering(q_reject)),
    )

    turns: list[ChatTurn] = []
    try:
        with account.client() as client:
            turn_approve = send_message(client, q_approve, params={"tool_approval_mode": "ask"})
            turns.append(turn_approve)
            _wait_until_pending(client, turn_approve.chat_id, turn_approve.assistant_message_id)
            title_approve = f"Pier clock {tag}"
            _ok(
                client.post(
                    f"/api/v1/chats/{turn_approve.chat_id}",
                    json={"chat": {"title": title_approve}},
                )
            )
            # Advance to the next whole Unix second so updated_at order is strictly deterministic.
            time.sleep(1.1)

            turn_question = send_message(client, q_question, params={"tool_approval_mode": "ask"})
            turns.append(turn_question)
            _wait_until_pending(client, turn_question.chat_id, turn_question.assistant_message_id)
            title_question = f"Harbour choice {tag}"
            _ok(
                client.post(
                    f"/api/v1/chats/{turn_question.chat_id}",
                    json={"chat": {"title": title_question}},
                )
            )
            time.sleep(1.1)

            turn_reject = send_message(client, q_reject, params={"tool_approval_mode": "ask"})
            turns.append(turn_reject)
            _wait_until_pending(client, turn_reject.chat_id, turn_reject.assistant_message_id)
            title_reject = f"Lighthouse clock {tag}"
            _ok(
                client.post(
                    f"/api/v1/chats/{turn_reject.chat_id}",
                    json={"chat": {"title": title_reject}},
                )
            )

        # Default limit (5) returns all three newest first with accurate question flags and titles.
        full = _waiting(account)
        items = full["items"]
        assert full["more"] is False, f"3 waiting chats with default limit=5 set more=True: {full}"
        assert [entry["id"] for entry in items] == [
            turn_reject.chat_id,
            turn_question.chat_id,
            turn_approve.chat_id,
        ], f"waiting chats were not returned newest first: {items}"
        assert [entry["title"] for entry in items] == [
            title_reject,
            title_question,
            title_approve,
        ], f"waiting chat titles did not match stored chats: {items}"
        assert [entry["question"] for entry in items] == [False, True, False], (
            f"approval vs ask_user question flags were wrong: {items}"
        )
        assert items[0]["updated_at"] > items[1]["updated_at"] > items[2]["updated_at"], items
        for entry in items:
            assert set(entry.keys()) == {"id", "title", "updated_at", "question"}, entry

        # Pagination: limit caps items and flips `more` when additional waiting chats exist.
        one = _waiting(account, limit=1)
        assert [entry["id"] for entry in one["items"]] == [turn_reject.chat_id]
        assert one["more"] is True, f"limit=1 with 3 waiting chats should set more=True: {one}"

        two = _waiting(account, limit=2)
        assert [entry["id"] for entry in two["items"]] == [
            turn_reject.chat_id,
            turn_question.chat_id,
        ]
        assert two["more"] is True, f"limit=2 with 3 waiting chats should set more=True: {two}"

        exact = _waiting(account, limit=3)
        assert [entry["id"] for entry in exact["items"]] == [
            turn_reject.chat_id,
            turn_question.chat_id,
            turn_approve.chat_id,
        ]
        assert exact["more"] is False, (
            f"limit=3 with 3 waiting chats should set more=False: {exact}"
        )

        assert len(_waiting(account, limit=50)["items"]) == 3
        with account.client() as client:
            assert client.get(WAITING, params={"limit": 0}).status_code == 422
            assert client.get(WAITING, params={"limit": 51}).status_code == 422

        # Approving the first clears it while keeping the other two.
        with account.client() as client:
            _resolve(client, turn_approve.chat_id, turn_approve.assistant_message_id, "approve")
            wait_for_reply(client, turn_approve)
        after_approve = _waiting(account)
        assert [entry["id"] for entry in after_approve["items"]] == [
            turn_reject.chat_id,
            turn_question.chat_id,
        ], f"approved chat stayed in waiting list: {after_approve}"

        # Answering the ask_user question clears it while keeping the remaining approval.
        with account.client() as client:
            _resolve(
                client,
                turn_question.chat_id,
                turn_question.assistant_message_id,
                "answer",
                answers={"q1": ["North"]},
            )
            wait_for_reply(client, turn_question)
        after_answer = _waiting(account)
        assert [entry["id"] for entry in after_answer["items"]] == [turn_reject.chat_id], (
            f"answered ask_user chat stayed in waiting list: {after_answer}"
        )

        # Rejecting the last approval empties the waiting list.
        with account.client() as client:
            _resolve(client, turn_reject.chat_id, turn_reject.assistant_message_id, "reject")
            wait_for_reply(client, turn_reject)
        assert _waiting(account) == {"items": [], "more": False}
    finally:
        for turn in turns:
            _safe_resolve_and_finish(account, turn)


def test_waiting_chats_exclude_other_users_archived_and_internal_subagent_chats(
    admin, preserve, make_user, upstream
):
    preserve("admin_config", "permissions", CHAT_CONFIG, SUBAGENTS_CONFIG)
    _set_admin_config(admin, ENABLE_FOLDERS=True)
    _set_default_permissions(admin, sharing={"folders": True})
    _set_chat_config(admin, ENABLE_TOOL_PERMISSIONS=True)
    _set_subagents_enabled(admin, True)

    tag = _tag()
    owner = make_user(name=f"Owner {tag}")
    teammate = make_user(name=f"Teammate {tag}")
    stranger = make_user(name=f"Stranger {tag}")

    # Unauthenticated callers are rejected.
    with httpx.Client(base_url=owner.base_url, timeout=30.0) as anon:
        unauth = anon.get(WAITING)
    assert unauth.status_code in (401, 403), (
        f"unauthenticated request to {WAITING} was not refused: {unauth.status_code} {unauth.text}"
    )

    # Shared folder where teammate has read + write access.
    with owner.client() as client:
        folder_id = _ok(client.post("/api/v1/folders/", json={"name": f"Shared {tag}"}))["id"]
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={
                    "access_grants": [
                        grant("user", teammate.id, "read"),
                        grant("user", teammate.id, "write"),
                    ]
                },
            )
        )

    q_owner_active = f"Owner active approval {tag}"
    q_owner_archived = f"Owner archived approval {tag}"
    q_teammate = f"Teammate approval {tag}"
    q_lead = f"Delegate subagent check {tag}"
    subtask = f"Subagent approval check {tag}"

    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q_owner_active)),
        reply.text("Active done.", match=reply.answering(q_owner_active)),
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q_owner_archived)),
        reply.text("Archived done.", match=reply.answering(q_owner_archived)),
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q_teammate)),
        reply.text("Teammate done.", match=reply.answering(q_teammate)),
        reply.tool_call(
            "delegate_task",
            {"task": subtask},
            call_id="call_delegate",
            match=reply.answering(q_lead),
        ),
        reply.text("Delegated to subagent.", match=reply.answering(q_lead)),
        reply.tool_call(
            "get_current_timestamp",
            {},
            call_id="call_sub",
            match=delegated(subtask),
        ),
        reply.text("Subagent finished.", match=delegated(subtask)),
        reply.text("Lead received report.", match=report_of(subtask)),
    )

    owner_turns: list[ChatTurn] = []
    teammate_turns: list[ChatTurn] = []
    subagent_chat_id: str | None = None
    subagent_msg_id: str | None = None
    try:
        with owner.client() as client:
            active_turn = send_message(
                client,
                q_owner_active,
                folder_id=folder_id,
                params={"tool_approval_mode": "ask"},
            )
            owner_turns.append(active_turn)
            _wait_until_pending(client, active_turn.chat_id, active_turn.assistant_message_id)

            archived_turn = send_message(
                client, q_owner_archived, params={"tool_approval_mode": "ask"}
            )
            owner_turns.append(archived_turn)
            _wait_until_pending(client, archived_turn.chat_id, archived_turn.assistant_message_id)
            _ok(client.post(f"/api/v1/chats/{archived_turn.chat_id}/archive"))

            # Spawn an internal subagent chat that itself pauses for tool approval.
            lead_turn = send_message(client, q_lead, params={"tool_approval_mode": "ask"})
            owner_turns.append(lead_turn)
            # In Ask mode, delegate_task may pause for approval first; approve if pending.
            deadline = time.monotonic() + WAIT_TIMEOUT
            while time.monotonic() < deadline:
                stored_lead = _ok(client.get(f"/api/v1/chats/{lead_turn.chat_id}"))
                lead_msg = stored_lead["chat"]["history"]["messages"].get(
                    lead_turn.assistant_message_id, {}
                )
                if any(
                    entry.get("call_id") == "call_delegate" and entry.get("status") == "pending"
                    for entry in lead_msg.get("output") or []
                ):
                    _resolve(
                        client,
                        lead_turn.chat_id,
                        lead_turn.assistant_message_id,
                        "approve",
                        call_id="call_delegate",
                    )
                    break
                if lead_msg.get("done") is True:
                    break
                time.sleep(0.1)
            wait_for_reply(client, lead_turn)

            # Confirm the internal subagent chat actually reached a waiting state.
            deadline = time.monotonic() + WAIT_TIMEOUT
            while time.monotonic() < deadline:
                children = _ok(client.get(f"/api/v1/chats/{lead_turn.chat_id}/children"))
                waiting_children = [
                    child
                    for child in children
                    if child.get("type") == "subagent" and child.get("status") == "waiting"
                ]
                if waiting_children:
                    subagent_chat_id = waiting_children[0]["id"]
                    child_chat = _ok(client.get(f"/api/v1/chats/{subagent_chat_id}"))
                    subagent_msg_id = child_chat["chat"]["history"]["currentId"]
                    _wait_until_pending(client, subagent_chat_id, subagent_msg_id, "call_sub")
                    break
                time.sleep(0.15)
            assert subagent_chat_id is not None, (
                "internal subagent chat never paused for tool approval"
            )

        with teammate.client() as client:
            teammate_turn = send_message(client, q_teammate, params={"tool_approval_mode": "ask"})
            teammate_turns.append(teammate_turn)
            _wait_until_pending(client, teammate_turn.chat_id, teammate_turn.assistant_message_id)

        # Owner sees only their own active non-archived, non-internal waiting chat.
        owner_ids = [entry["id"] for entry in _waiting(owner, limit=50)["items"]]
        assert owner_ids == [active_turn.chat_id], (
            f"owner waiting list should contain only active_turn ({active_turn.chat_id}), "
            f"excluding archived ({archived_turn.chat_id}), internal subagent "
            f"({subagent_chat_id}) and teammate ({teammate_turn.chat_id}); got {owner_ids}"
        )

        # Teammate sees only their own waiting chat, never owner's shared-folder waiting chat.
        teammate_ids = [entry["id"] for entry in _waiting(teammate, limit=50)["items"]]
        assert teammate_ids == [teammate_turn.chat_id], (
            f"teammate saw another user's waiting chat: {teammate_ids}"
        )

        # Stranger sees nothing.
        assert _waiting(stranger) == {"items": [], "more": False}

        # Admin sees none of the other users' waiting chats.
        admin_ids = {entry["id"] for entry in _waiting(admin, limit=50)["items"]}
        leaked_to_admin = admin_ids & {
            active_turn.chat_id,
            archived_turn.chat_id,
            subagent_chat_id,
            teammate_turn.chat_id,
        }
        assert not leaked_to_admin, f"admin saw other users' waiting chats: {leaked_to_admin}"

        # Unarchiving owner's waiting chat restores it to owner's waiting list.
        with owner.client() as client:
            _ok(client.post(f"/api/v1/chats/{archived_turn.chat_id}/archive"))
        restored_ids = {entry["id"] for entry in _waiting(owner, limit=50)["items"]}
        assert restored_ids == {active_turn.chat_id, archived_turn.chat_id}, (
            f"unarchived waiting chat did not reappear: {restored_ids}"
        )
    finally:
        if subagent_chat_id and subagent_msg_id:
            with owner.client() as client:
                client.post(
                    f"/api/v1/chats/{subagent_chat_id}/messages/{subagent_msg_id}/resolve",
                    json={"call_id": "call_sub", "action": "reject"},
                )
        for turn in owner_turns:
            _safe_resolve_and_finish(owner, turn)
        for turn in teammate_turns:
            _safe_resolve_and_finish(teammate, turn)


# ------------------------------------------------------------ GET /api/v1/automations/{id}/result


def _create_automation(
    actor: Actor,
    prompt: str,
    *,
    name: str,
    folder_id: str | None = None,
    target: dict | None = None,
) -> dict:
    with actor.client() as client:
        return automations.create(
            client,
            automations.form(
                prompt,
                name=name,
                folder_id=folder_id,
                rrule=FUTURE_SCHEDULE,
                target=target,
            ),
        )


def _wait_for_run_count(actor: Actor, automation_id: str, expected_count: int) -> list[dict]:
    deadline = time.monotonic() + WAIT_TIMEOUT
    while time.monotonic() < deadline:
        with actor.client() as client:
            runs = _ok(client.get(f"/api/v1/automations/{automation_id}/runs"))
        if len(runs) >= expected_count and runs[0]["status"] in ("success", "error"):
            return runs
        time.sleep(0.15)
    raise AssertionError(
        f"automation {automation_id} did not reach {expected_count} finished run(s)"
    )


def test_automation_result_lifecycle_empty_success_ongoing_chat_error_deleted_chat_and_socket_order(
    admin, preserve, make_user, upstream
):
    preserve("admin_config", "permissions")
    _set_admin_config(admin, ENABLE_AUTOMATIONS=True)
    _set_default_permissions(admin, features={"automations": True})

    tag = _tag()
    owner = make_user(name=f"Auto owner {tag}")
    stranger = make_user(name=f"Auto observer {tag}")
    created_ids: list[str] = []

    try:
        # Missing automation returns 404.
        with owner.client() as client:
            missing = client.get(f"/api/v1/automations/missing-{tag}/result")
        assert missing.status_code == 404, (
            f"missing automation result returned {missing.status_code}: {missing.text}"
        )

        # Fresh automation with no runs returns null run fields.
        prompt_new = f"Compile harbour digest {tag}"
        auto_name = f"Harbour digest {tag}"
        auto = _create_automation(owner, prompt_new, name=auto_name)
        created_ids.append(auto["id"])

        with owner.client() as client:
            empty_result = _ok(client.get(f"/api/v1/automations/{auto['id']}/result"))
        assert empty_result == {
            "name": auto_name,
            "status": None,
            "chat_id": None,
            "created_at": None,
            "content": None,
        }, f"unrun automation returned unexpected result: {empty_result}"

        # Listen on owner and stranger sockets for automation:result.
        owner_events: list[dict] = []
        stranger_events: list[dict] = []
        event_arrived = threading.Event()

        def _on_owner_result(payload: dict) -> None:
            owner_events.append(payload)
            event_arrived.set()

        with (
            socket_client.connected(owner) as owner_sock,
            socket_client.connected(stranger) as stranger_sock,
        ):
            owner_sock.client.on("automation:result", _on_owner_result)
            stranger_sock.client.on("automation:result", stranger_events.append)

            # Run 1: success; reading /result immediately on socket event must already see run 1.
            reply_one = f"Morning harbour clear {tag}."
            upstream.queue(reply.text(reply_one, match=reply.answering(prompt_new)))
            with owner.client() as client:
                _ok(client.post(f"/api/v1/automations/{auto['id']}/run"))
            assert event_arrived.wait(WAIT_TIMEOUT), (
                "owner socket never received automation:result for run 1"
            )
            with owner.client() as client:
                res1 = _ok(client.get(f"/api/v1/automations/{auto['id']}/result"))
                runs1 = _ok(client.get(f"/api/v1/automations/{auto['id']}/runs"))
                chat1 = client.get(f"/api/v1/chats/{res1['chat_id']}")

            assert owner_events[-1]["automation_id"] == auto["id"], owner_events
            assert owner_events[-1]["status"] == "success", owner_events
            assert res1["name"] == auto_name
            assert res1["status"] == "success", res1
            assert res1["chat_id"] == runs1[0]["chat_id"], (res1, runs1[0])
            assert res1["created_at"] == runs1[0]["created_at"] // 1_000_000_000, (res1, runs1[0])
            assert res1["content"] == reply_one, f"run 1 reply content mismatch: {res1}"
            assert chat1.status_code == 200, chat1.text

            # Rename and run 2: /result updates to the latest run's chat, timestamp, reply and name.
            renamed = f"Afternoon digest {tag}"
            with owner.client() as client:
                _ok(
                    client.post(
                        f"/api/v1/automations/{auto['id']}/update",
                        json={"name": renamed, "is_active": True, "data": auto["data"]},
                    )
                )
            event_arrived.clear()
            reply_two = f"Afternoon tide rising {tag}."
            upstream.queue(reply.text(reply_two, match=reply.answering(prompt_new)))
            with owner.client() as client:
                _ok(client.post(f"/api/v1/automations/{auto['id']}/run"))
            assert event_arrived.wait(WAIT_TIMEOUT), (
                "owner socket never received automation:result for run 2"
            )
            with owner.client() as client:
                res2 = _ok(client.get(f"/api/v1/automations/{auto['id']}/result"))
                runs2 = _ok(client.get(f"/api/v1/automations/{auto['id']}/runs"))

            assert res2["name"] == renamed, res2
            assert res2["status"] == "success", res2
            assert res2["chat_id"] == runs2[0]["chat_id"] and res2["chat_id"] != res1["chat_id"], (
                res2,
                res1,
            )
            assert res2["created_at"] == runs2[0]["created_at"] // 1_000_000_000, (res2, runs2[0])
            assert res2["content"] == reply_two, f"run 2 reply content mismatch: {res2}"

            # Deleting the run's chat degrades cleanly: 200 with content=None.
            with owner.client() as client:
                _ok(client.delete(f"/api/v1/chats/{res2['chat_id']}"))
                after_delete = _ok(client.get(f"/api/v1/automations/{auto['id']}/result"))
            assert after_delete["status"] == "success", after_delete
            assert after_delete["content"] is None, (
                f"deleted run chat still returned content: {after_delete}"
            )

            # Run 3: provider failure emits automation:result with status=error and clears content.
            event_arrived.clear()
            upstream.queue(reply.error(500, "provider offline", match=reply.answering(prompt_new)))
            with owner.client() as client:
                _ok(client.post(f"/api/v1/automations/{auto['id']}/run"))
            assert event_arrived.wait(WAIT_TIMEOUT), (
                "owner socket never received automation:result for failed run"
            )
            with owner.client() as client:
                res3 = _ok(client.get(f"/api/v1/automations/{auto['id']}/result"))
                runs3 = _ok(client.get(f"/api/v1/automations/{auto['id']}/runs"))

            assert owner_events[-1]["automation_id"] == auto["id"], owner_events
            assert owner_events[-1]["status"] == "error", owner_events
            assert res3["status"] == "error", res3
            assert res3["content"] is None, f"failed run should return content=None: {res3}"
            assert res3["created_at"] == runs3[0]["created_at"] // 1_000_000_000, (res3, runs3[0])
            assert stranger_events == [], (
                f"non-owner received automation:result socket events: {stranger_events}"
            )

        # Ongoing-chat automation: returns latest run's reply and ignores later manual chat turns.
        prompt_ongoing = f"Log ongoing status {tag}"
        auto_ongoing = _create_automation(
            owner,
            prompt_ongoing,
            name=f"Ongoing log {tag}",
            target={"type": "chat", "new_chat": False},
        )
        created_ids.append(auto_ongoing["id"])

        ongoing_reply_1 = f"Ongoing report one {tag}."
        upstream.queue(reply.text(ongoing_reply_1, match=reply.answering(prompt_ongoing)))
        with owner.client() as client:
            _ok(client.post(f"/api/v1/automations/{auto_ongoing['id']}/run"))
        runs_o1 = _wait_for_run_count(owner, auto_ongoing["id"], 1)
        assert runs_o1[0]["status"] == "success", runs_o1
        with owner.client() as client:
            res_o1 = _ok(client.get(f"/api/v1/automations/{auto_ongoing['id']}/result"))
        assert res_o1["content"] == ongoing_reply_1, res_o1

        # Advance to the next Unix second because ChatMessage.created_at has 1-second resolution.
        time.sleep(1.1)
        ongoing_reply_2 = f"Ongoing report two {tag}."
        upstream.queue(reply.text(ongoing_reply_2, match=reply.answering(prompt_ongoing)))
        with owner.client() as client:
            _ok(client.post(f"/api/v1/automations/{auto_ongoing['id']}/run"))
        runs_o2 = _wait_for_run_count(owner, auto_ongoing["id"], 2)
        assert runs_o2[0]["status"] == "success", runs_o2
        assert runs_o2[0]["chat_id"] == runs_o1[0]["chat_id"], (runs_o2[0], runs_o1[0])
        with owner.client() as client:
            res_o2 = _ok(client.get(f"/api/v1/automations/{auto_ongoing['id']}/result"))
        assert res_o2["content"] == ongoing_reply_2, res_o2

        # A manual follow-up chat turn in that same chat after the run must not overwrite /result.
        time.sleep(1.1)
        manual_prompt = f"Manual question after run {tag}"
        manual_reply = f"Manual conversation reply {tag}."
        upstream.queue(reply.text(manual_reply, match=reply.answering(manual_prompt)))
        with owner.client() as client:
            stored_chat = _ok(client.get(f"/api/v1/chats/{res_o2['chat_id']}"))
            parent_id = stored_chat["chat"]["history"]["currentId"]
            ask(
                client,
                manual_prompt,
                chat_id=res_o2["chat_id"],
                parent_id=parent_id,
                history=[
                    {"role": "user", "content": prompt_ongoing},
                    {"role": "assistant", "content": ongoing_reply_2},
                ],
            )
            res_after_manual = _ok(client.get(f"/api/v1/automations/{auto_ongoing['id']}/result"))
        assert res_after_manual["content"] == ongoing_reply_2, (
            f"later manual chat reply overwrote automation result: {res_after_manual}"
        )
    finally:
        with owner.client() as client:
            for automation_id in created_ids:
                client.delete(f"/api/v1/automations/{automation_id}/delete")


def test_automation_result_is_owner_only_and_enforces_permissions(
    admin, preserve, make_user, upstream
):
    preserve("admin_config", "permissions")
    _set_admin_config(admin, ENABLE_AUTOMATIONS=True, ENABLE_FOLDERS=True)
    _set_default_permissions(
        admin,
        features={"automations": True},
        sharing={"automations": True, "folders": True},
    )

    tag = _tag()
    owner = make_user(name=f"Owner {tag}")
    folder_reader = make_user(name=f"Folder reader {tag}")
    folder_writer = make_user(name=f"Folder writer {tag}")
    direct_reader = make_user(name=f"Direct reader {tag}")
    direct_writer = make_user(name=f"Direct writer {tag}")
    stranger = make_user(name=f"Stranger {tag}")

    owner_auto_id: str | None = None
    admin_auto_id: str | None = None
    try:
        # Shared folder with read-only and read+write members.
        with owner.client() as client:
            folder_id = _ok(client.post("/api/v1/folders/", json={"name": f"Shared {tag}"}))["id"]
            _ok(
                client.post(
                    f"/api/v1/folders/{folder_id}/access/update",
                    json={
                        "access_grants": [
                            grant("user", folder_reader.id, "read"),
                            grant("user", folder_writer.id, "read"),
                            grant("user", folder_writer.id, "write"),
                        ]
                    },
                )
            )

        secret_reply = f"Owner private summary token-{tag}."
        owner_prompt = f"Prepare private summary {tag}"
        owner_auto = _create_automation(
            owner, owner_prompt, name=f"Private brief {tag}", folder_id=folder_id
        )
        owner_auto_id = owner_auto["id"]

        # Direct read and write grants on the automation itself.
        with owner.client() as client:
            _ok(
                client.post(
                    f"/api/v1/automations/{owner_auto_id}/access/update",
                    json={
                        "access_grants": [
                            grant("user", direct_reader.id, "read"),
                            grant("user", direct_writer.id, "read"),
                            grant("user", direct_writer.id, "write"),
                        ]
                    },
                )
            )

        upstream.queue(reply.text(secret_reply, match=reply.answering(owner_prompt)))
        with owner.client() as client:
            _ok(client.post(f"/api/v1/automations/{owner_auto_id}/run"))
        runs = _wait_for_run_count(owner, owner_auto_id, 1)
        assert runs[0]["status"] == "success", runs[0]

        # Confirm grants are active: collaborators and admin can read /runs (200), stranger cannot.
        for label, actor in (
            ("folder_reader", folder_reader),
            ("folder_writer", folder_writer),
            ("direct_reader", direct_reader),
            ("direct_writer", direct_writer),
            ("admin", admin),
        ):
            with actor.client() as client:
                runs_resp = client.get(f"/api/v1/automations/{owner_auto_id}/runs")
            assert runs_resp.status_code == 200, (
                f"{label} should have access to /runs to prove sharing is active: "
                f"{runs_resp.status_code} {runs_resp.text}"
            )

        # Owner reads /result cleanly.
        with owner.client() as client:
            owner_res = _ok(client.get(f"/api/v1/automations/{owner_auto_id}/result"))
        assert owner_res["content"] == secret_reply, owner_res

        # Everyone else (folder/direct readers and writers, stranger, admin) gets 404.
        for label, actor in (
            ("folder_reader", folder_reader),
            ("folder_writer", folder_writer),
            ("direct_reader", direct_reader),
            ("direct_writer", direct_writer),
            ("stranger", stranger),
            ("admin", admin),
        ):
            with actor.client() as client:
                refused = client.get(f"/api/v1/automations/{owner_auto_id}/result")
            assert refused.status_code == 404, (
                f"{label} was not refused with 404 on owner's /result: "
                f"{refused.status_code} {refused.text}"
            )
            assert f"token-{tag}" not in refused.text, (
                f"{label} response leaked owner's automation reply: {refused.text}"
            )

        # Unauthenticated caller is rejected without leaking content.
        with httpx.Client(base_url=owner.base_url, timeout=30.0) as anon:
            unauth = anon.get(f"/api/v1/automations/{owner_auto_id}/result")
        assert unauth.status_code in (401, 403), (
            f"unauthenticated request to /result was not refused: "
            f"{unauth.status_code} {unauth.text}"
        )
        assert f"token-{tag}" not in unauth.text

        # Nearby: admin CAN read /result for an automation admin owns.
        admin_prompt = f"Admin own briefing {tag}"
        admin_reply = f"Admin briefing ready {tag}."
        admin_auto = _create_automation(admin, admin_prompt, name=f"Admin brief {tag}")
        admin_auto_id = admin_auto["id"]
        upstream.queue(reply.text(admin_reply, match=reply.answering(admin_prompt)))
        with admin.client() as client:
            _ok(client.post(f"/api/v1/automations/{admin_auto_id}/run"))
        admin_runs = _wait_for_run_count(admin, admin_auto_id, 1)
        assert admin_runs[0]["status"] == "success", admin_runs[0]
        with admin.client() as client:
            admin_own_res = _ok(client.get(f"/api/v1/automations/{admin_auto_id}/result"))
        assert admin_own_res["content"] == admin_reply, admin_own_res

        # Revoking features.automations blocks owner with 403 while admin still reads admin's own.
        _set_default_permissions(admin, features={"automations": False})
        with owner.client() as client:
            owner_forbidden = client.get(f"/api/v1/automations/{owner_auto_id}/result")
        assert owner_forbidden.status_code == 403, (
            f"owner without features.automations got {owner_forbidden.status_code}: "
            f"{owner_forbidden.text}"
        )
        assert f"token-{tag}" not in owner_forbidden.text
        with admin.client() as client:
            assert client.get(f"/api/v1/automations/{admin_auto_id}/result").status_code == 200

        # Disabling ENABLE_AUTOMATIONS globally blocks even admin with 403.
        _set_admin_config(admin, ENABLE_AUTOMATIONS=False)
        with admin.client() as client:
            global_off = client.get(f"/api/v1/automations/{admin_auto_id}/result")
        assert global_off.status_code == 403, (
            f"admin with ENABLE_AUTOMATIONS=False got {global_off.status_code}: {global_off.text}"
        )
    finally:
        _set_admin_config(admin, ENABLE_AUTOMATIONS=True)
        _set_default_permissions(admin, features={"automations": True})
        if owner_auto_id:
            with owner.client() as client:
                client.delete(f"/api/v1/automations/{owner_auto_id}/delete")
        if admin_auto_id:
            with admin.client() as client:
                client.delete(f"/api/v1/automations/{admin_auto_id}/delete")
