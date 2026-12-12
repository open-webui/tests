"""Journey: the activity feed aggregates reachable events, filters, groups and enforces access.

`GET /api/v1/activity/` gathers recent activity across chats, notes, folder tasks, channels,
calendar events, automations, teams, comments and workspace items that the caller can open.
Query parameters narrow by kind (`show`), actor category (`actor=people|agents`) and count
(`limit`, 1 to 50). The default view orders newest first and collapses consecutive identical
actions by the same actor on the same object into one row with `count`. `sort=last_activity`
shows one row per object with its latest state and reports `unread` on the caller's own chats.
Chats waiting on tool approval in Ask mode appear ahead of normal items as `chat.waiting` (with
`more_waiting` when capped by `limit`) and clear once approved or denied. Private resources stay
out of other accounts' and admins' feeds (`admin_access=False`), and archived and internal
subagent chats stay excluded.

Known open bugs on dev c4588285f:
- `open-webui#35809`: workspace edits (`model.saved`, `tool.saved`, `prompt.saved`, `skill.saved`,
  `knowledge.created`) leak into `/api/v1/activity/` for regular users without Workspace access or
  write access on models and tools (`test_unreachable_workspace_items_stay_out_of_activity_feed`).
- `sort=last_activity` ranks `ChatMessage` rows by `(updated_at, created_at)` with no tie-breaker
  preferring the assistant message, so same-second turns pick the user message (`model_id=None`):
  `chat.waiting` loses its model actor (`id=None, name=None`) and fast completed replies report
  `chat.wrote` instead of `chat.replied`
  (`test_pending_tool_approval_under_last_activity_names_the_waiting_model`).
- `Teams.add_members` never populates `TeamMember.invited_by` or `TeamMember.invited_at`, so
  `team.added` never fires and `show=teams` is always empty
  (`test_adding_a_team_member_surfaces_in_activity_feed_and_teams_filter`).

Discriminates: journey, no fix. On dev c4588285f the four passing tests pass (5x consecutive and
2x parallel) and the three bug tests above stay red. In a backend copy of dev c4588285f: ignoring
`show`/`actor` in `shown` turns the aggregation and filter test red; disabling consecutive grouping
and forcing `unread=False` turns the grouping and `last_activity` test red; returning
`feed + waiting` with `more_waiting=False` turns the pending-approval test red; passing
`admin_access=True` turns the private-resources ACL test red. On dev `44c01de6f`, restoring
`user.role == 'admin'` in the `user_id` chat drop (`b6dc17f4d` reverted) turns the admin-activity
test red (another admin's chat is omitted even with `ENABLE_ADMIN_CHAT_ACCESS` on), and removing
the `not ENABLE_ADMIN_CHAT_ACCESS` guard turns the restricted-admin activity test red (chats leak
when `ENABLE_ADMIN_CHAT_ACCESS` is off).
"""

from __future__ import annotations

import datetime as dt
import json
import textwrap
import time
import uuid

import httpx
import pytest

from harness import automations, teams
from harness import calendar_api as cal
from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor, admin_of, create_user
from harness.backends import read_rows
from harness.channel_quotes import group_channel, post_message
from harness.chat import ChatTurn, ask, send_message, wait_for_reply
from harness.subagents import delegated, wait_for_report
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ACTIVITY = "/api/v1/activity/"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
SUBAGENTS_CONFIG = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
PERMISSIONS = "/api/v1/users/default/permissions"
# shares one boot with test_admin_shared_chat_access and test_chat_access_matrix
RESTRICTED_ADMIN_ENV = {"ENABLE_ADMIN_CHAT_ACCESS": "false", "BYPASS_ADMIN_ACCESS_CONTROL": "false"}

# Far-future schedule so the scheduler never triggers the automation on its own.
FUTURE_SCHEDULE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"
RUN_WAIT = 30.0
APPROVAL_WAIT = 20.0

ALL_WORKSPACE_PERMISSIONS = {
    "workspace": {
        "models": True,
        "knowledge": True,
        "prompts": True,
        "tools": True,
        "skills": True,
    }
}

ECHO_TOOL_SOURCE = textwrap.dedent(
    '''\
    class Tools:
        async def echo(self, text: str) -> str:
            """Return the text unchanged.

            :param text: text to echo
            """
            return text
    '''
)


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _activity(account: Actor, **params) -> dict:
    with account.client() as client:
        return _ok(client.get(ACTIVITY, params=params))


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


def _enable_all_features(admin: Actor, preserve) -> None:
    preserve("admin_config", "permissions")
    _set_admin_config(
        admin,
        ENABLE_CHANNELS=True,
        ENABLE_NOTES=True,
        ENABLE_FOLDERS=True,
        ENABLE_TASKS=True,
        ENABLE_CALENDAR=True,
        ENABLE_TEAMS=True,
        ENABLE_AUTOMATIONS=True,
    )
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        for feature in ("notes", "channels", "calendar", "automations"):
            permissions.setdefault("features", {})[feature] = True
        _ok(client.post(PERMISSIONS, json=permissions))


def _create_folder(actor: Actor, name: str) -> str:
    with actor.client() as client:
        return _ok(client.post("/api/v1/folders/", json={"name": name}))["id"]


def _create_note(actor: Actor, title: str, text: str = "entry") -> str:
    with actor.client() as client:
        return _ok(
            client.post(
                "/api/v1/notes/create",
                json={"title": title, "data": {"content": {"md": text}}},
            )
        )["id"]


def _create_task(actor: Actor, folder_id: str, title: str) -> dict:
    with actor.client() as client:
        return _ok(
            client.post("/api/v1/tasks/create", json={"folder_id": folder_id, "title": title})
        )


def _create_calendar_event(actor: Actor, title: str) -> dict:
    start = dt.datetime.now(dt.timezone.utc).replace(
        minute=0, second=0, microsecond=0
    ) + dt.timedelta(days=7)
    with actor.client() as client:
        calendar_id = cal.default_calendar_id(client)
        created = cal.create_event(
            client,
            calendar_id,
            title=title,
            start_at=cal.to_ns(start),
            end_at=cal.to_ns(start + dt.timedelta(hours=1)),
            **cal.NO_REMINDER,
        )
    return _ok(created)


def _create_webhook(actor: Actor, channel_id: str, name: str) -> dict:
    with actor.client() as client:
        return _ok(
            client.post(f"/api/v1/channels/{channel_id}/webhooks/create", json={"name": name})
        )


def _post_webhook(actor: Actor, webhook: dict, content: str) -> dict:
    url = f"{actor.base_url}/api/v1/channels/webhooks/{webhook['id']}/{webhook['token']}"
    return _ok(httpx.post(url, json={"content": content}, timeout=60.0))


def _pin_message(actor: Actor, channel_id: str, message_id: str) -> None:
    with actor.client() as client:
        _ok(
            client.post(
                f"/api/v1/channels/{channel_id}/messages/{message_id}/pin",
                json={"is_pinned": True},
            )
        )


def _run_automation_now(actor: Actor, automation: dict, upstream) -> dict:
    prompt = automations.action_of(automation)["prompt"]
    upstream.queue(reply.text("Summary ready.", match=reply.answering(prompt)))
    with actor.client() as client:
        _ok(client.post(f"/api/v1/automations/{automation['id']}/run"))
        deadline = time.monotonic() + RUN_WAIT
        while time.monotonic() < deadline:
            runs = _ok(client.get(f"/api/v1/automations/{automation['id']}/runs"))
            if runs and runs[0]["status"] in ("success", "error"):
                assert runs[0]["status"] == "success", runs[0]
                return runs[0]
            time.sleep(0.2)
    raise AssertionError(f"automation run did not finish within {RUN_WAIT}s")


def _wait_until_pending(client: httpx.Client, turn: ChatTurn, call_id: str = "call_1") -> None:
    deadline = time.monotonic() + APPROVAL_WAIT
    seen: list[dict] = []
    while time.monotonic() < deadline:
        stored = _ok(client.get(f"/api/v1/chats/{turn.chat_id}"))
        message = stored["chat"]["history"]["messages"].get(turn.assistant_message_id, {})
        seen = message.get("output") or []
        if any(
            entry.get("type") == "function_call"
            and entry.get("call_id") == call_id
            and entry.get("status") == "pending"
            for entry in seen
        ):
            return
        time.sleep(0.15)
    raise AssertionError(f"tool call {call_id} never paused for approval; output={seen}")


def _resolve_approval(
    client: httpx.Client, turn: ChatTurn, action: str, call_id: str = "call_1"
) -> None:
    _ok(
        client.post(
            f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
            json={"call_id": call_id, "action": action},
        )
    )


def _find(items: list[dict], event_type: str, object_id: str) -> dict:
    matches = [
        entry
        for entry in items
        if entry["type"] == event_type and entry["object"]["id"] == object_id
    ]
    assert matches, f"expected {event_type} for {object_id} in activity feed; got {items}"
    return matches[0]


# ----------------------------------------------------------- multi-resource aggregation & filters


def test_feed_aggregates_multi_resource_activity_and_filters_by_show_actor_and_limit(
    admin, preserve, make_user, upstream
):
    _enable_all_features(admin, preserve)
    tag = _tag()
    owner = make_user(name=f"Owner {tag}")
    teammate = make_user(name=f"Teammate {tag}")
    make_group(
        admin,
        [owner],
        {
            **ALL_WORKSPACE_PERMISSIONS,
            "features": {"teams": True, "automations": True},
            "sharing": {"folders": True},
        },
    )

    automation_id = None
    prompt_id = None
    try:
        # 1. Chat reply inside a folder (verifies object + target folder).
        folder_name = f"Harbour {tag}"
        folder_id = _create_folder(owner, folder_name)
        chat_question = f"Report the tide {tag}"
        upstream.queue(reply.text("High tide at noon.", match=reply.answering(chat_question)))
        with owner.client() as client:
            chat_turn, _ = ask(client, chat_question, folder_id=folder_id)

        # 2. Note.
        note_title = f"Deck log {tag}"
        note_id = _create_note(owner, note_title, f"notes {tag}")

        # 3. Folder task (created by owner, updated by owner).
        task_title = f"Check ropes {tag}"
        task = _create_task(owner, folder_id, task_title)

        # 4. Channel: invite teammate, webhook post and pinned message (human post stays quiet).
        channel_id = group_channel(owner)
        with owner.client() as client:
            _ok(
                client.post(
                    f"/api/v1/channels/{channel_id}/update/members/add",
                    json={"user_ids": [teammate.id]},
                )
            )
        webhook_name = f"Deploy bot {tag}"
        webhook = _create_webhook(owner, channel_id, webhook_name)
        webhook_msg = _post_webhook(owner, webhook, f"Release built {tag}")
        human_msg_id = post_message(owner, channel_id, f"All hands {tag}")
        _pin_message(owner, channel_id, human_msg_id)

        # 5. Calendar event.
        event_title = f"Crew sync {tag}"
        event = _create_calendar_event(owner, event_title)

        # 6. Automation run.
        automation_name = f"Morning brief {tag}"
        with owner.client() as client:
            automation = automations.create(
                client,
                automations.form(
                    f"Summarise status {tag}", name=automation_name, rrule=FUTURE_SCHEDULE
                ),
            )
        automation_id = automation["id"]
        run = _run_automation_now(owner, automation, upstream)

        # 7. Workspace prompt saved by owner.
        prompt_name = f"Briefing template {tag}"
        with owner.client() as client:
            prompt = _ok(
                client.post(
                    "/api/v1/prompts/create",
                    json={
                        "command": f"brief-{tag}",
                        "name": prompt_name,
                        "content": "Summarise the shift.",
                    },
                )
            )
        prompt_id = prompt["id"]

        # Full feed aggregation check.
        full = _activity(owner, limit=50)
        items = full["items"]
        assert full["more_waiting"] is False

        chat_item = _find(items, "chat.replied", chat_turn.chat_id)
        assert chat_item["actor"]["type"] == "model"
        assert chat_item["actor"]["id"] == MOCK_MODEL_ID
        assert chat_item["actor"]["name"]
        assert chat_item["object"]["type"] == "chat"
        assert chat_item["target"] == {"type": "folder", "id": folder_id, "title": folder_name}
        assert chat_item["data"]["message_id"] == chat_turn.assistant_message_id

        note_item = _find(items, "note.created", note_id)
        assert note_item["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert note_item["object"] == {"type": "note", "id": note_id, "title": note_title}
        assert note_item["target"] is None

        task_item = _find(items, "task.created", task["id"])
        assert task_item["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert task_item["object"] == {
            "type": "task",
            "id": task["id"],
            "title": task_title,
            "number": task["number"],
        }
        assert task_item["target"] is None

        posted_item = _find(items, "channel.posted", channel_id)
        assert posted_item["actor"] == {
            "type": "webhook",
            "id": webhook["id"],
            "name": webhook_name,
        }
        assert posted_item["object"]["type"] == "channel"
        assert posted_item["data"]["message_id"] == webhook_msg["message_id"]
        # Regular human channel messages stay out of channel.posted.
        assert not [
            entry
            for entry in items
            if entry["type"] == "channel.posted" and entry["data"].get("message_id") == human_msg_id
        ], "human channel posts should not emit channel.posted activity"

        pinned_item = _find(items, "channel.pinned", channel_id)
        assert pinned_item["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert pinned_item["data"]["message_id"] == human_msg_id

        added_items = [
            entry
            for entry in items
            if entry["type"] == "channel.added" and entry["object"]["id"] == channel_id
        ]
        assert any(
            entry["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
            and entry["data"].get("member")
            == {"type": "user", "id": teammate.id, "name": teammate.name}
            for entry in added_items
        ), f"expected channel.added for teammate in {added_items}"

        event_item = _find(items, "calendar.scheduled", event["id"])
        assert event_item["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert event_item["object"] == {
            "type": "calendar_event",
            "id": event["id"],
            "title": event_title,
        }

        auto_item = _find(items, "automation.ran", automation_id)
        assert auto_item["actor"] == {
            "type": "automation",
            "id": automation_id,
            "name": automation_name,
        }
        assert auto_item["object"] == {
            "type": "automation",
            "id": automation_id,
            "title": automation_name,
        }
        assert auto_item["data"]["run_id"] == run["id"]
        # Automation runs do not duplicate as chat.replied rows.
        run_chat_id = run.get("chat_id")
        if run_chat_id:
            assert not [
                entry
                for entry in items
                if entry["type"] == "chat.replied" and entry["object"]["id"] == run_chat_id
            ], "an automation run's own chat should not duplicate as chat.replied"

        prompt_item = _find(items, "prompt.saved", prompt_id)
        assert prompt_item["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert prompt_item["object"] == {"type": "prompt", "id": prompt_id, "title": prompt_name}

        # Filter by show= for each active resource group (show=teams has its own test below).
        expected_by_show = {
            "chats": ({"chat"}, ("chat.replied", chat_turn.chat_id)),
            "notes": ({"note"}, ("note.created", note_id)),
            "tasks": ({"task"}, ("task.created", task["id"])),
            "channels": ({"channel"}, ("channel.posted", channel_id)),
            "calendar": ({"calendar"}, ("calendar.scheduled", event["id"])),
            "automations": ({"automation"}, ("automation.ran", automation_id)),
            "workspace": ({"model", "prompt", "tool", "skill"}, ("prompt.saved", prompt_id)),
        }
        for show_value, (prefixes, (expected_type, expected_id)) in expected_by_show.items():
            filtered = _activity(owner, show=show_value, limit=50)["items"]
            assert filtered, f"show={show_value} returned no items"
            assert {entry["type"].split(".")[0] for entry in filtered} <= prefixes, (
                f"show={show_value} leaked other item types: {filtered}"
            )
            _find(filtered, expected_type, expected_id)

        # Filter by actor=people vs actor=agents.
        people_items = _activity(owner, actor="people", limit=50)["items"]
        assert people_items, "actor=people returned no items"
        assert all(entry["actor"]["type"] == "user" for entry in people_items), (
            f"actor=people included non-user actors: {people_items}"
        )
        _find(people_items, "note.created", note_id)
        _find(people_items, "task.created", task["id"])
        _find(people_items, "calendar.scheduled", event["id"])
        _find(people_items, "prompt.saved", prompt_id)

        agent_items = _activity(owner, actor="agents", limit=50)["items"]
        assert agent_items, "actor=agents returned no items"
        assert all(entry["actor"]["type"] != "user" for entry in agent_items), (
            f"actor=agents included human actors: {agent_items}"
        )
        _find(agent_items, "chat.replied", chat_turn.chat_id)
        _find(agent_items, "automation.ran", automation_id)
        _find(agent_items, "channel.posted", channel_id)

        # Limit caps and bounds validation.
        assert len(_activity(owner, limit=2)["items"]) == 2
        assert len(_activity(owner, limit=1)["items"]) == 1
        with owner.client() as client:
            assert client.get(ACTIVITY, params={"limit": 0}).status_code == 422
            assert client.get(ACTIVITY, params={"limit": 51}).status_code == 422
    finally:
        with owner.client() as client:
            if automation_id:
                client.delete(f"/api/v1/automations/{automation_id}/delete")
            if prompt_id:
                client.delete(f"/api/v1/prompts/id/{prompt_id}/delete")


def test_adding_a_team_member_surfaces_in_activity_feed_and_teams_filter(
    admin, preserve, make_user
):
    """open-webui/open-webui#35823 (red on dev c4588285f)."""
    preserve("admin_config")
    teams.enable_teams(admin, True)
    tag = _tag()
    owner = teams.team_creator(admin, make_user)
    member = make_user(name=f"Member {tag}")
    team_name = f"Dock crew {tag}"
    team = teams.create_team(owner, name=team_name)
    teams.add_members(owner, team["id"], member)

    for viewer in (owner, member):
        filtered = _activity(viewer, show="teams", limit=20)["items"]
        entry = _find(filtered, "team.added", team["id"])
        assert entry["actor"] == {"type": "user", "id": owner.id, "name": owner.name}
        assert entry["object"] == {"type": "team", "id": team["id"], "title": team_name}
        assert entry["data"]["member"] == {"type": "user", "id": member.id, "name": member.name}


# ----------------------------------------------------------- grouping, deduplication & unread


def test_consecutive_actions_group_and_last_activity_deduplicates_with_unread(
    admin, preserve, make_user, upstream
):
    preserve("admin_config")
    _set_admin_config(admin, ENABLE_FOLDERS=True, ENABLE_TASKS=True)
    account = make_user()
    tag = _tag()

    # Three consecutive replies in one chat with no other activity in between.
    with account.client() as client:
        q1 = f"First turn {tag}"
        upstream.queue(reply.text("Answer one.", match=reply.answering(q1)))
        turn1, msg1 = ask(client, q1)

        q2 = f"Second turn {tag}"
        upstream.queue(reply.text("Answer two.", match=reply.answering(q2)))
        history = [
            {"role": "user", "content": q1},
            {"role": "assistant", "content": msg1["content"]},
        ]
        turn2, msg2 = ask(
            client, q2, chat_id=turn1.chat_id, parent_id=turn1.assistant_message_id, history=history
        )

        q3 = f"Third turn {tag}"
        # Keep the final reply in the next second so this test isolates grouping and unread
        # from the same-second tie bug pinned in its own test below.
        upstream.queue(reply.text("Answer three.", delay=1.1, match=reply.answering(q3)))
        history += [
            {"role": "user", "content": q2},
            {"role": "assistant", "content": msg2["content"]},
        ]
        turn3, _ = ask(
            client, q3, chat_id=turn1.chat_id, parent_id=turn2.assistant_message_id, history=history
        )

    # Default view collapses the consecutive run of three replies into one grouped entry.
    default_chat_items = [
        entry
        for entry in _activity(account, show="chats", limit=20)["items"]
        if entry["object"]["id"] == turn1.chat_id
    ]
    assert len(default_chat_items) == 1, (
        f"consecutive replies in one chat should collapse into one row: {default_chat_items}"
    )
    assert default_chat_items[0]["type"] == "chat.replied"
    assert default_chat_items[0]["count"] == 3, (
        f"three consecutive replies should report count=3: {default_chat_items[0]}"
    )

    # Create and edit a task twice to verify last_activity deduplicates per non-chat object too.
    folder_id = _create_folder(account, f"Sprint {tag}")
    task = _create_task(account, folder_id, f"Patch hull {tag}")
    with account.client() as client:
        _ok(client.post(f"/api/v1/tasks/id/{task['id']}/update", json={"priority": "high"}))
        _ok(
            client.post(
                f"/api/v1/tasks/id/{task['id']}/update", json={"title": f"Patch hull fast {tag}"}
            )
        )

    last_tasks = [
        entry
        for entry in _activity(account, show="tasks", sort="last_activity", limit=20)["items"]
        if entry["object"]["id"] == task["id"]
    ]
    assert len(last_tasks) == 1, f"sort=last_activity should show one row per task: {last_tasks}"
    assert last_tasks[0]["count"] == 1

    # sort=last_activity shows one row per chat and tracks unread transitions accurately.
    with account.client() as client:
        _ok(client.post(f"/api/v1/chats/{turn1.chat_id}/unread"))

    unread_rows = [
        entry
        for entry in _activity(account, show="chats", sort="last_activity", limit=20)["items"]
        if entry["object"]["id"] == turn1.chat_id
    ]
    assert len(unread_rows) == 1, f"sort=last_activity duplicated chat: {unread_rows}"
    assert unread_rows[0]["count"] == 1
    assert unread_rows[0]["type"] == "chat.replied"
    assert unread_rows[0]["data"]["message_id"] == turn3.assistant_message_id
    assert unread_rows[0]["data"]["unread"] is True, (
        f"a chat marked unread should report unread=True: {unread_rows[0]}"
    )

    with account.client() as client:
        _ok(client.post("/api/v1/chats/read"))

    read_row = _find(
        _activity(account, show="chats", sort="last_activity", limit=20)["items"],
        "chat.replied",
        turn1.chat_id,
    )
    assert read_row["data"]["unread"] is False, (
        f"a chat marked read should report unread=False: {read_row}"
    )

    with account.client() as client:
        _ok(client.post(f"/api/v1/chats/{turn1.chat_id}/unread"))

    unread_again = _find(
        _activity(account, show="chats", sort="last_activity", limit=20)["items"],
        "chat.replied",
        turn1.chat_id,
    )
    assert unread_again["data"]["unread"] is True


# ----------------------------------------------------------- pending tool approval (Ask mode)


def test_pending_tool_approval_surfaces_ahead_of_normal_items_and_clears_when_resolved(
    admin, preserve, make_user, upstream
):
    preserve("admin_config", CHAT_CONFIG)
    _set_admin_config(admin, ENABLE_NOTES=True)
    _set_chat_config(admin, ENABLE_TOOL_PERMISSIONS=True)
    account = make_user()
    tag = _tag()

    q1 = f"What time is it on pier one? {tag}"
    q2 = f"What time is it on pier two? {tag}"
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q1)),
        reply.text("Approved time.", match=reply.answering(q1)),
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(q2)),
        reply.text("Understood, skipped.", match=reply.answering(q2)),
    )

    with account.client() as client:
        turn1 = send_message(client, q1, params={"tool_approval_mode": "ask"})
        _wait_until_pending(client, turn1)

    # Create a newer note after the chat paused; chat.waiting must still come first.
    newer_note_id = _create_note(account, f"Newer note {tag}", "created after pause")

    feed = _activity(account, limit=10)
    assert feed["items"], "activity feed should list the waiting chat and note"
    assert feed["items"][0]["type"] == "chat.waiting", (
        f"chat.waiting should lead ahead of newer normal items: {feed['items']}"
    )
    assert feed["items"][0]["object"]["id"] == turn1.chat_id
    assert feed["items"][0]["actor"]["type"] == "model"
    assert feed["items"][0]["actor"]["id"] == MOCK_MODEL_ID
    assert feed["items"][0]["actor"]["name"]
    assert feed["items"][0]["data"]["message_id"] == turn1.assistant_message_id
    assert feed["more_waiting"] is False
    _find(feed["items"], "note.created", newer_note_id)

    # Filters respect chat.waiting too.
    assert [
        entry["object"]["id"]
        for entry in _activity(account, show="chats", limit=10)["items"]
        if entry["type"] == "chat.waiting"
    ] == [turn1.chat_id]
    assert not [
        entry
        for entry in _activity(account, show="notes", limit=10)["items"]
        if entry["type"] == "chat.waiting"
    ]
    assert not [
        entry
        for entry in _activity(account, actor="people", limit=10)["items"]
        if entry["type"] == "chat.waiting"
    ]
    assert [
        entry["object"]["id"]
        for entry in _activity(account, actor="agents", limit=10)["items"]
        if entry["type"] == "chat.waiting"
    ] == [turn1.chat_id]

    # A second waiting chat triggers more_waiting when limit=1.
    with account.client() as client:
        turn2 = send_message(client, q2, params={"tool_approval_mode": "ask"})
        _wait_until_pending(client, turn2)

    capped = _activity(account, limit=1)
    assert [entry["type"] for entry in capped["items"] if entry["type"] == "chat.waiting"] == [
        "chat.waiting"
    ]
    assert capped["more_waiting"] is True, (
        f"two waiting chats with limit=1 should set more_waiting: {capped}"
    )

    # Approving the first clears its chat.waiting entry and records chat.replied.
    with account.client() as client:
        _resolve_approval(client, turn1, "approve")
        wait_for_reply(client, turn1)

    after_approve = _activity(account, limit=10)
    waiting_ids = {
        entry["object"]["id"] for entry in after_approve["items"] if entry["type"] == "chat.waiting"
    }
    assert turn1.chat_id not in waiting_ids, (
        f"approved chat still shows as chat.waiting: {after_approve}"
    )
    assert turn2.chat_id in waiting_ids
    _find(after_approve["items"], "chat.replied", turn1.chat_id)

    # Denying the second clears its chat.waiting entry as well.
    with account.client() as client:
        _resolve_approval(client, turn2, "reject")
        wait_for_reply(client, turn2)

    after_deny = _activity(account, limit=10)
    assert not [entry for entry in after_deny["items"] if entry["type"] == "chat.waiting"], (
        f"denied chat still shows as chat.waiting: {after_deny}"
    )
    assert after_deny["more_waiting"] is False


def _wait_for_fresh_second() -> None:
    """Wait until early in a Unix second so a fast turn stays within one integer second."""
    while time.time() % 1.0 > 0.25:
        time.sleep(0.02)


def test_pending_tool_approval_under_last_activity_names_the_waiting_model(
    admin, preserve, make_user, upstream
):
    """open-webui/open-webui#35822 (red on dev c4588285f)."""
    preserve(CHAT_CONFIG)
    _set_chat_config(admin, ENABLE_TOOL_PERMISSIONS=True)
    account = make_user()
    tag = _tag()
    ask_question = f"Check the clock in Ask mode {tag}"
    fast_question = f"Quick ping {tag}"
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(ask_question)),
        reply.text("Clock checked.", match=reply.answering(ask_question)),
        reply.text("Pong.", match=reply.answering(fast_question)),
    )

    with account.client() as client:
        _wait_for_fresh_second()
        fast_turn, _ = ask(client, fast_question)

        _wait_for_fresh_second()
        waiting_turn = send_message(client, ask_question, params={"tool_approval_mode": "ask"})
        _wait_until_pending(client, waiting_turn)
        try:
            feed = _activity(account, sort="last_activity", limit=10)
            waiting = _find(feed["items"], "chat.waiting", waiting_turn.chat_id)
            fast_entries = [
                entry for entry in feed["items"] if entry["object"]["id"] == fast_turn.chat_id
            ]
            assert fast_entries, f"completed chat missing from sort=last_activity: {feed['items']}"
            problems = []
            if (
                waiting["actor"]["type"] != "model"
                or waiting["actor"]["id"] != MOCK_MODEL_ID
                or not waiting["actor"]["name"]
            ):
                problems.append(
                    f"chat.waiting lost the waiting model actor under sort=last_activity: "
                    f"{waiting['actor']}"
                )
            if (
                fast_entries[0]["type"] != "chat.replied"
                or fast_entries[0]["actor"]["id"] != MOCK_MODEL_ID
            ):
                problems.append(
                    f"fast replied chat misreported under sort=last_activity: {fast_entries[0]}"
                )
            assert not problems, "; ".join(problems)
        finally:
            _resolve_approval(client, waiting_turn, "reject")
            wait_for_reply(client, waiting_turn)


# ----------------------------------------------------------- strict ACL & exclusions


def test_private_resources_and_hidden_chats_stay_out_of_activity_feed(
    instance, admin, preserve, make_user, upstream
):
    _enable_all_features(admin, preserve)
    preserve(SUBAGENTS_CONFIG)
    with admin.client() as client:
        current_sub = _ok(client.get(SUBAGENTS_CONFIG[0]))
        _ok(client.post(SUBAGENTS_CONFIG[1], json={**current_sub, "ENABLE_SUBAGENTS": True}))

    tag = _tag()
    owner = make_user(name=f"Private owner {tag}")
    ally = make_user(name=f"Private ally {tag}")
    stranger = make_user(name=f"Stranger {tag}")
    make_group(admin, [owner], {"features": {"teams": True, "automations": True}})

    automation_id = None
    try:
        # Owner's private resources.
        q_private = f"Private question {tag}"
        q_archived = f"Archived question {tag}"
        q_lead = f"Delegate a lookup {tag}"
        subtask = f"Subagent task {tag}"
        upstream.queue(
            reply.text("Private reply.", match=reply.answering(q_private)),
            reply.text("Archived reply.", match=reply.answering(q_archived)),
            reply.tool_call("delegate_task", {"task": subtask}, match=reply.answering(q_lead)),
            reply.text("Delegation started.", match=reply.answering(q_lead)),
            reply.text("Subagent result.", match=delegated(subtask)),
            reply.text("Final summary.", match=reply.answering(subtask)),
        )

        private_folder_id = _create_folder(owner, f"Secret folder {tag}")
        with owner.client() as client:
            private_turn, _ = ask(client, q_private, folder_id=private_folder_id)
            archived_turn, _ = ask(client, q_archived)
            _ok(client.post(f"/api/v1/chats/{archived_turn.chat_id}/archive"))

            # Trigger an internal subagent chat and wait for it to finish.
            lead_turn, _ = ask(client, q_lead)
        wait_for_report(upstream, subtask)
        with owner.client() as client:
            wait_for_reply(client, lead_turn)

        private_note_id = _create_note(owner, f"Secret note {tag}", "eyes only")
        private_task = _create_task(owner, private_folder_id, f"Secret task {tag}")
        private_event = _create_calendar_event(owner, f"Secret meeting {tag}")
        private_channel_id = group_channel(owner, ally)
        private_hook = _create_webhook(owner, private_channel_id, f"Secret hook {tag}")
        _post_webhook(owner, private_hook, "secret ping")
        private_team = teams.create_team(owner, name=f"Secret team {tag}")
        teams.add_members(owner, private_team["id"], ally)

        with owner.client() as client:
            automation = automations.create(
                client,
                automations.form(
                    f"Secret routine {tag}", name=f"Secret auto {tag}", rrule=FUTURE_SCHEDULE
                ),
            )
        automation_id = automation["id"]
        auto_run = _run_automation_now(owner, automation, upstream)

        # Confirm an internal subagent chat actually exists in storage so its exclusion is real.
        stored_chats = read_rows(
            instance, "SELECT id, meta FROM chat WHERE user_id = :uid", {"uid": owner.id}
        )
        internal_chat_ids = set()
        for row in stored_chats:
            raw_meta = row["meta"]
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else (raw_meta or {})
            if meta.get("internal") is True:
                internal_chat_ids.add(row["id"])
        assert internal_chat_ids, f"expected an internal subagent chat row, found: {stored_chats}"

        # Stranger and admin each have an own item so absence checks cannot pass vacuously.
        stranger_note_id = _create_note(stranger, f"Stranger note {tag}")
        admin_note_id = _create_note(admin, f"Admin note {tag}")

        private_ids = {
            private_turn.chat_id,
            archived_turn.chat_id,
            lead_turn.chat_id,
            *internal_chat_ids,
            private_note_id,
            private_task["id"],
            private_folder_id,
            private_event["id"],
            private_channel_id,
            private_team["id"],
            automation_id,
        }
        if auto_run.get("chat_id"):
            private_ids.add(auto_run["chat_id"])

        for sort_params in ({}, {"sort": "last_activity"}):
            stranger_items = _activity(stranger, limit=50, **sort_params)["items"]
            _find(stranger_items, "note.created", stranger_note_id)
            leaked_to_stranger = [
                entry
                for entry in stranger_items
                if entry["object"]["id"] in private_ids
                or (entry["target"] and entry["target"]["id"] in private_ids)
            ]
            assert not leaked_to_stranger, (
                f"stranger saw owner's private activity ({sort_params}): {leaked_to_stranger}"
            )

            admin_items = _activity(admin, limit=50, **sort_params)["items"]
            _find(admin_items, "note.created", admin_note_id)
            leaked_to_admin = [
                entry
                for entry in admin_items
                if entry["object"]["id"] in private_ids
                or (entry["target"] and entry["target"]["id"] in private_ids)
            ]
            assert not leaked_to_admin, (
                f"admin saw another user's private activity ({sort_params}): {leaked_to_admin}"
            )

            owner_chat_items = _activity(owner, show="chats", limit=50, **sort_params)["items"]
            owner_chat_ids = {entry["object"]["id"] for entry in owner_chat_items}
            assert private_turn.chat_id in owner_chat_ids, (
                f"owner's active chat missing ({sort_params}): {owner_chat_items}"
            )
            assert lead_turn.chat_id in owner_chat_ids, (
                f"owner's lead chat missing ({sort_params}): {owner_chat_items}"
            )
            assert archived_turn.chat_id not in owner_chat_ids, (
                f"archived chat appeared in activity feed ({sort_params}): {owner_chat_items}"
            )
            assert not (owner_chat_ids & internal_chat_ids), (
                f"internal subagent chat appeared in activity feed ({sort_params}): "
                f"{owner_chat_items}"
            )
    finally:
        with owner.client() as client:
            if automation_id:
                client.delete(f"/api/v1/automations/{automation_id}/delete")


# -------------------------------------------------- workspace reachability (open-webui#35809)


@pytest.mark.regression
def test_unreachable_workspace_items_stay_out_of_activity_feed(admin, preserve, make_user):
    """open-webui#35809: regular users without Workspace access or edit rights must not see
    unreachable workspace edits in `/api/v1/activity/`.
    """
    preserve("admin_config", "permissions")
    _set_admin_config(admin, ENABLE_NOTES=True)
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        permissions.setdefault("features", {})["notes"] = True
        for key in ("models", "knowledge", "prompts", "tools", "skills"):
            permissions.setdefault("workspace", {})[key] = False
        _ok(client.post(PERMISSIONS, json=permissions))

    tag = _tag()
    no_workspace = make_user(name=f"No workspace {tag}")
    readonly_workspace = make_user(name=f"Readonly workspace {tag}")
    writer_workspace = make_user(name=f"Writer workspace {tag}")
    make_group(admin, [readonly_workspace], ALL_WORKSPACE_PERMISSIONS)
    make_group(admin, [writer_workspace], ALL_WORKSPACE_PERMISSIONS)

    # Each user owns a note so absence checks prove their feed actually loaded.
    no_ws_note = _create_note(no_workspace, f"Plain note {tag}")
    ro_ws_note = _create_note(readonly_workspace, f"Readonly note {tag}")
    rw_ws_note = _create_note(writer_workspace, f"Writer note {tag}")

    public_read_plus_writer = [
        grant("user", "*", "read"),
        grant("user", writer_workspace.id, "read"),
        grant("user", writer_workspace.id, "write"),
    ]

    model_id = f"pub-model-{tag}"
    tool_id = f"pub_tool_{tag}"
    prompt_id = None
    skill_id = f"pub-skill-{tag}"
    knowledge_id = None

    try:
        with admin.client() as client:
            # Public model edited by admin.
            _ok(
                client.post(
                    "/api/v1/models/create",
                    json={
                        "id": model_id,
                        "base_model_id": MOCK_MODEL_ID,
                        "name": f"Public model {tag}",
                        "meta": {"description": "public preset"},
                        "params": {},
                        "access_grants": public_read_plus_writer,
                    },
                )
            )
            _ok(
                client.post(
                    "/api/v1/models/model/update",
                    json={
                        "id": model_id,
                        "base_model_id": MOCK_MODEL_ID,
                        "name": f"Public model {tag}",
                        "meta": {"description": "updated preset"},
                        "params": {},
                        "commit_message": "tweak description",
                    },
                )
            )

            # Public tool edited by admin.
            _ok(
                client.post(
                    "/api/v1/tools/create",
                    json={
                        "id": tool_id,
                        "name": f"Public tool {tag}",
                        "content": ECHO_TOOL_SOURCE,
                        "meta": {"description": "public tool"},
                        "access_grants": public_read_plus_writer,
                    },
                )
            )
            _ok(
                client.post(
                    f"/api/v1/tools/id/{tool_id}/update",
                    json={
                        "id": tool_id,
                        "name": f"Public tool {tag}",
                        "content": ECHO_TOOL_SOURCE + "\n# updated\n",
                        "meta": {"description": "updated tool"},
                    },
                )
            )

            # Public prompt edited by admin.
            prompt = _ok(
                client.post(
                    "/api/v1/prompts/create",
                    json={
                        "command": f"pub-prompt-{tag}",
                        "name": f"Public prompt {tag}",
                        "content": "Initial prompt text.",
                        "access_grants": public_read_plus_writer,
                    },
                )
            )
            prompt_id = prompt["id"]
            _ok(
                client.post(
                    f"/api/v1/prompts/id/{prompt_id}/update",
                    json={
                        "command": f"pub-prompt-{tag}",
                        "name": f"Public prompt {tag}",
                        "content": "Updated prompt text.",
                        "commit_message": "update prompt",
                    },
                )
            )

            # Public skill edited by admin.
            _ok(
                client.post(
                    "/api/v1/skills/create",
                    json={
                        "id": skill_id,
                        "name": f"Public skill {tag}",
                        "content": "Initial skill instructions.",
                        "access_grants": public_read_plus_writer,
                    },
                )
            )
            _ok(
                client.post(
                    f"/api/v1/skills/id/{skill_id}/update",
                    json={
                        "id": skill_id,
                        "name": f"Public skill {tag}",
                        "content": "Updated skill instructions.",
                        "commit_message": "update skill",
                    },
                )
            )

            # Public knowledge base created by admin.
            knowledge = _ok(
                client.post(
                    "/api/v1/knowledge/create",
                    json={
                        "name": f"Public KB {tag}",
                        "description": "shared handbook",
                        "access_grants": public_read_plus_writer,
                    },
                )
            )
            knowledge_id = knowledge["id"]

        all_workspace_ids = {model_id, tool_id, prompt_id, skill_id, knowledge_id}

        # User with Workspace permissions and write access DOES see all five.
        writer_items = _activity(writer_workspace, limit=50)["items"]
        _find(writer_items, "note.created", rw_ws_note)
        _find(writer_items, "model.saved", model_id)
        _find(writer_items, "tool.saved", tool_id)
        _find(writer_items, "prompt.saved", prompt_id)
        _find(writer_items, "skill.saved", skill_id)
        _find(writer_items, "knowledge.created", knowledge_id)

        # User with NO Workspace access must see none of the five (open-webui#35809).
        no_ws_items = _activity(no_workspace, limit=50)["items"]
        _find(no_ws_items, "note.created", no_ws_note)
        leaked_no_ws = [
            (entry["type"], entry["object"]["id"])
            for entry in no_ws_items
            if entry["object"]["id"] in all_workspace_ids
        ]

        # User with Workspace permissions but read-only access on model/tool cannot open their
        # edit pages and must not see model.saved or tool.saved (open-webui#35809).
        ro_ws_items = _activity(readonly_workspace, limit=50)["items"]
        _find(ro_ws_items, "note.created", ro_ws_note)
        leaked_ro = [
            (entry["type"], entry["object"]["id"])
            for entry in ro_ws_items
            if entry["object"]["id"] in {model_id, tool_id}
        ]

        leaks = []
        if leaked_no_ws:
            leaks.append(f"user without Workspace access saw {leaked_no_ws}")
        if leaked_ro:
            leaks.append(f"read-only Workspace user saw edit-only items {leaked_ro}")
        assert not leaks, f"open-webui#35809: {'; '.join(leaks)}"
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})
            client.delete(f"/api/v1/tools/id/{tool_id}/delete")
            if prompt_id:
                client.delete(f"/api/v1/prompts/id/{prompt_id}/delete")
            client.delete(f"/api/v1/skills/id/{skill_id}/delete")
            if knowledge_id:
                client.delete(f"/api/v1/knowledge/{knowledge_id}/delete")


# -------------------------------------------------- admin user_id inspection (b6dc17f4d)


def _enable_notes(admin: Actor, preserve, *, on=None) -> None:
    preserve("admin_config", "permissions", on=on)
    _set_admin_config(admin, ENABLE_NOTES=True)
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        permissions.setdefault("features", {})["notes"] = True
        _ok(client.post(PERMISSIONS, json=permissions))


def _ask_once(actor: Actor, upstream, question: str) -> str:
    upstream.queue(reply.text("Noted.", match=reply.answering(question)))
    with actor.client() as client:
        turn, _ = ask(client, question)
    return turn.chat_id


def test_admin_user_id_activity_covers_archived_users_and_other_admins_and_rejects_bad_callers(
    admin, preserve, make_user, upstream
):
    _enable_notes(admin, preserve)
    tag = _tag()
    archived_user = make_user(name=f"Archived {tag}")
    other_admin = make_user(role="admin", name=f"Other admin {tag}")
    regular_user = make_user(name=f"Regular {tag}")

    archived_note = _create_note(archived_user, f"Archived note {tag}")
    archived_chat = _ask_once(archived_user, upstream, f"Archived question {tag}")
    other_admin_note = _create_note(other_admin, f"Admin note {tag}")
    other_admin_chat = _ask_once(other_admin, upstream, f"Admin question {tag}")

    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{archived_user.id}/archive")
        assert archived.status_code == 200 and archived.json()["archived_at"], archived.text

        missing = client.get(ACTIVITY, params={"user_id": f"nonexistent-{tag}"})
        assert missing.status_code == 404, (
            f"unknown user_id should return 404, got {missing.status_code}: {missing.text}"
        )

    with regular_user.client() as client:
        refused_other = client.get(ACTIVITY, params={"user_id": other_admin.id})
        refused_self = client.get(ACTIVITY, params={"user_id": regular_user.id})
    assert refused_other.status_code == 401, (
        f"non-admin inspecting another user's activity got {refused_other.status_code}"
    )
    assert refused_self.status_code == 401, (
        f"non-admin passing user_id got {refused_self.status_code}"
    )

    archived_items = _activity(admin, user_id=archived_user.id, limit=50)["items"]
    _find(archived_items, "note.created", archived_note)
    _find(archived_items, "chat.replied", archived_chat)
    assert not [
        entry
        for entry in archived_items
        if entry["object"]["id"] in {other_admin_note, other_admin_chat}
    ], f"archived user's feed leaked another account's items: {archived_items}"

    other_admin_items = _activity(admin, user_id=other_admin.id, limit=50)["items"]
    _find(other_admin_items, "note.created", other_admin_note)
    _find(other_admin_items, "chat.replied", other_admin_chat)
    assert not [
        entry
        for entry in other_admin_items
        if entry["object"]["id"] in {archived_note, archived_chat}
    ], f"other admin's feed leaked another account's items: {other_admin_items}"


@pytest.mark.slow
def test_admin_user_id_activity_omits_chats_when_admin_chat_access_is_off(instance_with, preserve):
    launched = instance_with(RESTRICTED_ADMIN_ENV)
    main_admin = admin_of(launched)
    _enable_notes(main_admin, preserve, on=launched)
    tag = _tag()

    other_admin = create_user(launched, role="admin", name=f"Other admin {tag}")
    archived_user = create_user(launched, name=f"Archived {tag}")

    other_admin_note = _create_note(other_admin, f"Restricted admin note {tag}")
    other_admin_chat = _ask_once(other_admin, launched.upstream, f"Restricted admin chat {tag}")
    archived_note = _create_note(archived_user, f"Restricted archived note {tag}")
    archived_chat = _ask_once(archived_user, launched.upstream, f"Restricted archived chat {tag}")

    with main_admin.client() as client:
        archived = client.post(f"/api/v1/users/{archived_user.id}/archive")
        assert archived.status_code == 200 and archived.json()["archived_at"], archived.text

    for target, note_id, chat_id in (
        (other_admin, other_admin_note, other_admin_chat),
        (archived_user, archived_note, archived_chat),
    ):
        items = _activity(main_admin, user_id=target.id, limit=50)["items"]
        _find(items, "note.created", note_id)
        leaked_chats = [
            entry
            for entry in items
            if entry["object"]["id"] == chat_id or entry["type"].startswith("chat.")
        ]
        assert leaked_chats == [], (
            f"admin activity for {target.role} leaked chats with ENABLE_ADMIN_CHAT_ACCESS off: "
            f"{leaked_chats}"
        )
