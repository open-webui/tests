"""Journey: data written by earlier releases survives starting the checkout on it.

Each data set under `upgrade_data/` was made by booting a release (the last patch of v0.9,
v0.10, v0.11 and v0.13) and filling it through its own API: four accounts, a group with a
permission of its own, a chat with a regenerated reply, a tool call and an attached file, a chat
the server streamed itself, one it answered from a knowledge base with its citation, one of
bob's with a rated reply that kept its usage and follow-ups and a reply the provider failed,
folders, a shared chat, a note, a knowledge base with a file, a model preset, prompts, a tool, a
filter function with valves, memories, a channel with a thread and a reaction, feedback and settings
changed from their defaults, a default model among them, and skills, one of them owned by a
fifth account deleted since (`test_skill_history_upgrade.py` reads those). Its manifest records
what was made and for whom. The checkout boots on a copy of it (`harness.upgraded_release`),
running every migration since that release, and each account signs in with its old password
and finds its data intact, while access grants still apply to the right accounts. A second
tool and filter were saved with plain def methods. Since dev 6a9c33768 Open WebUI writes those
as async def when it loads or saves them, so after the upgrade the tool still runs in a chat and
keeps its readers, the filter stays on and global through a chat with its valves, and both save
as they are. With the load-time rewrite removed in a copy of 6a9c33768, both tests fail (each is
switched off on first load). The preset's switch for the
model's own checklist is unticked under its old name `tasks` before the boot, as every one of
these releases saved it; since dev 0d8eac0eb the checklist is called to-dos and `tasks`
switches the folder Tasks tools, so the upgrade has to carry the unticked switch over to
`todos`, along with `models.default_metadata`, `ui.visibility` and any checklist already saved in
`chat.tasks`. Before the boot each release also holds custom `task.*` settings (model ids, params,
templates and toggles) that 0.14.0 renames to `system_model.*`, and pre-0.14.0 calendar events
(due with explicit and default reminders, future, muted, cancelled and already alerted) whose
`alert_at` migration `8c91f49f5dfb` backfills so due reminders still reach the inbox. Upgraded
memories come through with `folder_id=None` in their owner's account list and keep global recall.
Since dev 928f9853c3 a folder's memories belong to the folder, so a new memory saved in an
upgraded folder is listed by that folder with who added it, stays out of the account list and
global recall, and an outsider cannot list it; new 0.14.0 folder tasks and teams tables work
immediately on upgraded data;
and restarting the server a second time on an upgraded v0.13.4 database is idempotent on SQLite
and Postgres. The Postgres
data sets restore a `pg_dump` into an embedded server first. `scripts/seed_upgrade_data.py`
regenerates the data sets; the browser twin, `e2e/migrations/test_upgrade_from_release.py`,
opens the same data in the app.

Discriminates: passes on dev c4588285f across all eight release sets (226 tests); with the copy
step of `3ff2c63645b8` (config reshape) skipping the `ui.` keys in a copy of it, both v0.9.6 sets
fail the settings test (default user role back to `pending`); with `b0018471bbbe` no longer adding
`user.variables`, the v0.9.6 and v0.10.2 sets fail to boot (`no such column`) while the v0.11.4
sets still pass. Every old group is top-level after the upgrade and can then be nested under a new
group, whose grants its members inherit; with `b8e4f0a3c752` not adding the `parent_group_id`
column in a copy of it, the two group tests error at setup on every set (the admin cannot sign
in). With `b7e4c2a9d1f3` (tasks to todos) leaving model meta alone in a copy of it, the to-do
test fails on every set (the switch still reads `tasks`, the preset is offered the to-do tools).
In a scratch copy of dev c4588285f on `v0.13.4-sqlite`: skipping `Config.rename_prefix('task.model',
...)` and `('task', ...)` in `config.py` turns
`test_legacy_task_settings_migrate_to_system_model_config` red (`SYSTEM_MODEL` reads `''`);
skipping the `alert_at` backfill in `8c91f49f5dfb` turns
`test_calendar_events_keep_their_alerts_and_calendar_operations_work` red (due events never alert);
skipping the `models.default_metadata` and `ui.visibility` renames in `b7e4c2a9d1f3` turns
`test_chat_todos_and_todo_config_switches_survive_upgrade` red (`builtinTools` stays `{'tasks':
True}`); passing `folder_id=None` in `routers/memories.py:add_memory` turns
`test_memories_are_kept_for_their_owner` red (`folder_id` stays `None`); dropping `invited_by` from
`96798982c779` or `task_history` from `d8f2a6c41e7b` turns
`test_new_tasks_and_teams_tables_work_on_upgraded_data` red (HTTP 500). On 9f5ea9029d, just before
the folder memory rework, both memory checks fail on `v0.13.4-sqlite` (the folder lists the
account memories too and names nobody as who added its memory).
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from typing import Iterator

import httpx
import pytest
import sqlalchemy

from harness import upstream as reply
from harness.access import grant
from harness.caldav_server import vcalendar, vevent
from harness.calendar_api import (
    HOUR_NS,
    MINUTE_NS,
    NO_REMINDER,
    create_event,
    events_between,
    update_event,
)
from harness.chat import ask
from harness.knowledge_bases import knowledge_base
from harness.prepared_data import ReleaseData, release_data, run_sql, serving
from harness.upgraded_release import DATA_SETS, Upgraded, data_set_params, upgraded_release
from harness.upstream import MOCK_MODEL_ID, conversation

pytestmark = [
    pytest.mark.journey,
    pytest.mark.slow,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.backend_invariant,
]


TODO_TOOLS = {"write_todos"}
LEGACY_CALENDAR_ID = "legacy-cal-alice"
ALERT_WAIT_SECONDS = 25.0

# Pre-0.14.0 task.* config values migrated to system_model.* at startup.
# Title, tags and follow-up toggles stay False so background calls do not consume chat replies.
LEGACY_TASK_CONFIG = {
    "task.model.default": "legacy-local-system-model",
    "task.model.external": "legacy-external-system-model",
    "task.model.params": {"temperature": 0.25, "max_tokens": 256},
    "task.title.prompt_template": "Summarize in three words: {{prompt}}",
    "task.tags.prompt_template": "Return JSON tags for: {{prompt}}",
    "task.follow_up.prompt_template": "Suggest two follow-ups for: {{prompt}}",
    "task.image.prompt_template": "Describe an image for: {{prompt}}",
    "task.query.prompt_template": "Write search queries for: {{prompt}}",
    "task.query.search.enable": False,
    "task.query.retrieval.enable": False,
    "task.autocomplete.enable": True,
    "task.autocomplete.input_max_length": 250,
    "task.autocomplete.prompt_template": "Complete the sentence: {{prompt}}",
    "task.voice.prompt.enable": False,
    "task.voice.prompt_template": "Answer aloud in one sentence.",
    "task.tools.prompt_template": "Choose a tool carefully.",
}

EXPECTED_SYSTEM_MODEL_CONFIG = {
    "SYSTEM_MODEL": LEGACY_TASK_CONFIG["task.model.default"],
    "SYSTEM_MODEL_EXTERNAL": LEGACY_TASK_CONFIG["task.model.external"],
    "SYSTEM_MODEL_PARAMS": LEGACY_TASK_CONFIG["task.model.params"],
    "TITLE_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.title.prompt_template"],
    "TAGS_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.tags.prompt_template"],
    "FOLLOW_UP_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.follow_up.prompt_template"],
    "IMAGE_PROMPT_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.image.prompt_template"],
    "QUERY_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.query.prompt_template"],
    "ENABLE_SEARCH_QUERY_GENERATION": LEGACY_TASK_CONFIG["task.query.search.enable"],
    "ENABLE_RETRIEVAL_QUERY_GENERATION": LEGACY_TASK_CONFIG["task.query.retrieval.enable"],
    "ENABLE_AUTOCOMPLETE_GENERATION": LEGACY_TASK_CONFIG["task.autocomplete.enable"],
    "AUTOCOMPLETE_GENERATION_INPUT_MAX_LENGTH": LEGACY_TASK_CONFIG[
        "task.autocomplete.input_max_length"
    ],
    "AUTOCOMPLETE_GENERATION_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG[
        "task.autocomplete.prompt_template"
    ],
    "ENABLE_VOICE_MODE_PROMPT": LEGACY_TASK_CONFIG["task.voice.prompt.enable"],
    "VOICE_MODE_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.voice.prompt_template"],
    "TOOLS_FUNCTION_CALLING_PROMPT_TEMPLATE": LEGACY_TASK_CONFIG["task.tools.prompt_template"],
}

LEGACY_CHAT_TODOS = [
    {"id": "todo-1", "content": "Confirm train times", "status": "in_progress"},
    {"id": "todo-2", "content": "Pack umbrella", "status": "completed"},
]


def _set_nested(mapping: dict, dotted: str, value) -> None:
    target = mapping
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = target.get(part)
        if not isinstance(node, dict):
            node = {}
            target[part] = node
        target = node
    target[parts[-1]] = value


def _untick_the_checklist(release: ReleaseData) -> None:
    """Untick the preset's checklist switch under `tasks`, the name releases saved it as."""
    model_id = release.manifest["model"]["id"]
    engine = sqlalchemy.create_engine(release.database_url)
    try:
        with engine.connect() as connection:
            meta = connection.execute(
                sqlalchemy.text("SELECT meta FROM model WHERE id = :id"), {"id": model_id}
            ).scalar_one()
    finally:
        engine.dispose()
    meta = {**json.loads(meta or "{}"), "builtinTools": {"tasks": False}}
    run_sql(
        release.database_url,
        "UPDATE model SET meta = :meta WHERE id = :id",
        {"id": model_id, "meta": json.dumps(meta)},
    )


def _seed_legacy_config_rows(release: ReleaseData) -> None:
    """Write pre-0.14.0 `task.*`, `models.default_metadata` and `ui.visibility` config state."""
    engine = sqlalchemy.create_engine(release.database_url)
    try:
        columns = {column["name"] for column in sqlalchemy.inspect(engine).get_columns("config")}
        if {"key", "value"} <= columns:
            config_table = sqlalchemy.table(
                "config",
                sqlalchemy.column("key", sqlalchemy.Text()),
                sqlalchemy.column("value", sqlalchemy.JSON()),
                sqlalchemy.column("updated_at", sqlalchemy.BigInteger()),
            )
            now = int(time.time())
            entries = {
                **LEGACY_TASK_CONFIG,
                "models.default_metadata": {"builtinTools": {"tasks": True}},
                "ui.visibility": {"model_editor.tools.tasks": False},
            }
            with engine.begin() as connection:
                existing = {
                    row[0] for row in connection.execute(sqlalchemy.select(config_table.c.key))
                }
                for key, value in entries.items():
                    if key in existing:
                        connection.execute(
                            sqlalchemy.update(config_table)
                            .where(config_table.c.key == key)
                            .values(value=value, updated_at=now)
                        )
                    else:
                        connection.execute(
                            sqlalchemy.insert(config_table).values(
                                key=key, value=value, updated_at=now
                            )
                        )
            release.manifest["legacy_has_ui_visibility"] = True
            return

        # v0.9.6 stores config in a single JSON blob row that migration 3ff2c63645b8 reshapes.
        old_config = sqlalchemy.table(
            "config",
            sqlalchemy.column("id", sqlalchemy.Integer()),
            sqlalchemy.column("data", sqlalchemy.JSON()),
        )
        with engine.begin() as connection:
            row = connection.execute(
                sqlalchemy.select(old_config.c.id, old_config.c.data)
                .order_by(old_config.c.id.desc())
                .limit(1)
            ).first()
            blob = json.loads(row.data) if isinstance(row.data, str) else dict(row.data or {})
            for dotted, value in LEGACY_TASK_CONFIG.items():
                _set_nested(blob, dotted, value)
            _set_nested(blob, "models.default_metadata", {"builtinTools": {"tasks": True}})
            connection.execute(
                sqlalchemy.update(old_config).where(old_config.c.id == row.id).values(data=blob)
            )
        release.manifest["legacy_has_ui_visibility"] = False
    finally:
        engine.dispose()


def _seed_legacy_chat_tasks(release: ReleaseData) -> None:
    """Write a pre-0.14.0 checklist into `chat.tasks`, renamed to `chat.todos` on upgrade."""
    chat_id = release.manifest["chats"]["branched"]["id"]
    chat_table = sqlalchemy.table(
        "chat",
        sqlalchemy.column("id", sqlalchemy.Text()),
        sqlalchemy.column("tasks", sqlalchemy.JSON()),
    )
    engine = sqlalchemy.create_engine(release.database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                sqlalchemy.update(chat_table)
                .where(chat_table.c.id == chat_id)
                .values(tasks=LEGACY_CHAT_TODOS)
            )
    finally:
        engine.dispose()


def _seed_legacy_calendar(release: ReleaseData) -> None:
    """Insert a pre-0.14.0 calendar and events (without `alert_at`) for Alice."""
    alice_id = release.manifest["accounts"]["alice"]["id"]
    now_ns = time.time_ns()
    due_explicit_start = now_ns + 5 * MINUTE_NS
    due_default_start = now_ns + 4 * MINUTE_NS
    future_start = now_ns + 3 * HOUR_NS
    muted_start = now_ns + 5 * MINUTE_NS
    cancelled_start = now_ns + 5 * MINUTE_NS
    already_alerted_start = now_ns + 5 * MINUTE_NS

    calendar_table = sqlalchemy.table(
        "calendar",
        sqlalchemy.column("id", sqlalchemy.Text()),
        sqlalchemy.column("user_id", sqlalchemy.Text()),
        sqlalchemy.column("name", sqlalchemy.Text()),
        sqlalchemy.column("color", sqlalchemy.Text()),
        sqlalchemy.column("is_default", sqlalchemy.Boolean()),
        sqlalchemy.column("data", sqlalchemy.JSON()),
        sqlalchemy.column("meta", sqlalchemy.JSON()),
        sqlalchemy.column("created_at", sqlalchemy.BigInteger()),
        sqlalchemy.column("updated_at", sqlalchemy.BigInteger()),
    )
    event_table = sqlalchemy.table(
        "calendar_event",
        sqlalchemy.column("id", sqlalchemy.Text()),
        sqlalchemy.column("calendar_id", sqlalchemy.Text()),
        sqlalchemy.column("user_id", sqlalchemy.Text()),
        sqlalchemy.column("title", sqlalchemy.Text()),
        sqlalchemy.column("description", sqlalchemy.Text()),
        sqlalchemy.column("start_at", sqlalchemy.BigInteger()),
        sqlalchemy.column("end_at", sqlalchemy.BigInteger()),
        sqlalchemy.column("all_day", sqlalchemy.Boolean()),
        sqlalchemy.column("rrule", sqlalchemy.Text()),
        sqlalchemy.column("color", sqlalchemy.Text()),
        sqlalchemy.column("location", sqlalchemy.Text()),
        sqlalchemy.column("data", sqlalchemy.JSON()),
        sqlalchemy.column("meta", sqlalchemy.JSON()),
        sqlalchemy.column("is_cancelled", sqlalchemy.Boolean()),
        sqlalchemy.column("created_at", sqlalchemy.BigInteger()),
        sqlalchemy.column("updated_at", sqlalchemy.BigInteger()),
    )
    events = [
        {
            "id": "legacy-evt-due-explicit",
            "title": "Train departure",
            "start_at": due_explicit_start,
            "end_at": due_explicit_start + HOUR_NS,
            "meta": {"alert_minutes": 10},
            "is_cancelled": False,
        },
        {
            "id": "legacy-evt-due-default",
            "title": "Ticket check",
            "start_at": due_default_start,
            "end_at": due_default_start + HOUR_NS,
            "meta": {},
            "is_cancelled": False,
        },
        {
            "id": "legacy-evt-future",
            "title": "Hotel check-in",
            "start_at": future_start,
            "end_at": future_start + HOUR_NS,
            "meta": {"alert_minutes": 15},
            "is_cancelled": False,
        },
        {
            "id": "legacy-evt-muted",
            "title": "Quiet lunch",
            "start_at": muted_start,
            "end_at": muted_start + HOUR_NS,
            "meta": {"alert_minutes": -1},
            "is_cancelled": False,
        },
        {
            "id": "legacy-evt-cancelled",
            "title": "Cancelled transfer",
            "start_at": cancelled_start,
            "end_at": cancelled_start + HOUR_NS,
            "meta": {"alert_minutes": 10},
            "is_cancelled": True,
        },
        {
            "id": "legacy-evt-already-alerted",
            "title": "Already reminded",
            "start_at": already_alerted_start,
            "end_at": already_alerted_start + HOUR_NS,
            "meta": {"alert_minutes": 10, "alerted_at": already_alerted_start},
            "is_cancelled": False,
        },
    ]

    engine = sqlalchemy.create_engine(release.database_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                sqlalchemy.insert(calendar_table).values(
                    id=LEGACY_CALENDAR_ID,
                    user_id=alice_id,
                    name="Personal",
                    color="#3b82f6",
                    is_default=True,
                    data={},
                    meta={},
                    created_at=now_ns,
                    updated_at=now_ns,
                )
            )
            connection.execute(
                sqlalchemy.insert(event_table),
                [
                    {
                        **event,
                        "calendar_id": LEGACY_CALENDAR_ID,
                        "user_id": alice_id,
                        "description": "",
                        "all_day": False,
                        "rrule": None,
                        "color": None,
                        "location": "",
                        "data": {},
                        "created_at": now_ns,
                        "updated_at": now_ns,
                    }
                    for event in events
                ],
            )
    finally:
        engine.dispose()

    release.manifest["legacy_calendar"] = {
        "id": LEGACY_CALENDAR_ID,
        "now_ns": now_ns,
        "events": {event["id"]: event for event in events},
    }


def _prepare_pre_upgrade_data(release: ReleaseData) -> None:
    _untick_the_checklist(release)
    _seed_legacy_config_rows(release)
    _seed_legacy_chat_tasks(release)
    _seed_legacy_calendar(release)


@pytest.fixture(scope="module", params=data_set_params())
def upgraded(request, tmp_path_factory) -> Iterator[Upgraded]:
    name = request.param
    with upgraded_release(
        name,
        tmp_path_factory.mktemp(name),
        settings={"SCHEDULER_POLL_INTERVAL": "1"},
        prepare=_prepare_pre_upgrade_data,
    ) as release:
        yield release


def _refused(response: httpx.Response) -> bool:
    return response.status_code in (401, 403, 404)


def test_every_account_signs_in_with_its_old_password(upgraded):
    for who, account in upgraded.manifest["accounts"].items():
        signed_in = upgraded.sign_in(who)
        assert signed_in.status_code == 200, f"{who} cannot sign in: {signed_in.text}"
        session = signed_in.json()
        assert (session["id"], session["role"]) == (account["id"], account["role"])
        assert (session["name"], session["email"]) == (account["name"], account["email"])


def test_changed_settings_are_kept(upgraded):
    expected = upgraded.manifest["settings"]
    config = upgraded.get("admin", "/api/v1/auths/admin/config").json()
    for key, value in expected["admin"].items():
        assert config.get(key) == value, f"admin setting {key} is {config.get(key)!r}"

    permissions = upgraded.get("admin", "/api/v1/users/default/permissions").json()
    for dotted, value in expected["permissions"].items():
        section, key = dotted.split(".")
        assert permissions[section][key] == value, f"default permission {dotted} changed"

    banners = upgraded.get("alice", "/api/v1/configs/banners").json()
    assert [{key: banner.get(key) for key in expected["banner"]} for banner in banners] == [
        expected["banner"]
    ]

    alice_settings = upgraded.get("alice", "/api/v1/users/user/settings").json()
    assert alice_settings["ui"] == expected["alice_ui"]


def test_the_group_keeps_its_members(upgraded):
    group = upgraded.manifest["group"]
    with upgraded.client("admin") as client:
        members = client.post(f"/api/v1/groups/id/{group['id']}/users")
    assert members.status_code == 200, members.text
    accounts = upgraded.manifest["accounts"]
    assert {member["id"] for member in members.json()} == {
        accounts[who]["id"] for who in group["members"]
    }


def test_the_old_group_is_top_level_and_lists_as_a_direct_membership(upgraded):
    group = upgraded.manifest["group"]
    with upgraded.client("admin") as client:
        stored = client.get(f"/api/v1/groups/id/{group['id']}")
    assert stored.status_code == 200, stored.text
    assert stored.json()["parent_group_id"] is None
    assert stored.json()["member_count"] == len(group["members"])
    for who in group["members"]:
        with upgraded.client(who) as client:
            marked = client.get("/api/v1/users/groups", params={"include_inherited": "true"}).json()
        assert [(entry["id"], entry["membership_type"]) for entry in marked] == [
            (group["id"], "direct")
        ]


def test_the_old_group_can_be_nested_and_its_members_inherit_from_the_new_parent(upgraded):
    group, handbook = upgraded.manifest["group"], upgraded.manifest["knowledge"]
    accounts = upgraded.manifest["accounts"]
    with upgraded.client("admin") as admin:
        parent = admin.post(
            "/api/v1/groups/create", json={"name": "Institute", "description": "the new parent"}
        )
        assert parent.status_code == 200, parent.text
        parent_id = parent.json()["id"]
        admin.post(
            f"/api/v1/groups/id/{parent_id}/users/add", json={"user_ids": [accounts["carol"]["id"]]}
        ).raise_for_status()
        shared_with_parent = [grant("group", parent_id, "read")]
        with knowledge_base(admin, "Institute notes", shared_with_parent) as notes_id:
            nested = admin.post(
                f"/api/v1/groups/id/{group['id']}/update",
                json={"name": group["name"], "description": "", "parent_group_id": parent_id},
            )
            assert nested.status_code == 200, nested.text
            assert nested.json()["parent_group_id"] == parent_id

            for who in group["members"]:
                opened = upgraded.get(who, f"/api/v1/knowledge/{notes_id}")
                assert opened.status_code == 200, f"{who} does not inherit from the parent group"
                kept = upgraded.get(who, f"/api/v1/knowledge/{handbook['id']}")
                assert kept.status_code == 200, f"{who} lost the grant the old group held"
            assert upgraded.get("carol", f"/api/v1/knowledge/{notes_id}").status_code == 200
            assert _refused(upgraded.get("carol", f"/api/v1/knowledge/{handbook['id']}")), (
                "the parent's member reads what only the subgroup holds"
            )
            members = admin.get(
                f"/api/v1/groups/id/{parent_id}/members", params={"membership": "inherited"}
            ).json()
            assert {item["id"] for item in members["items"]} == {
                accounts[who]["id"] for who in group["members"]
            }

        assert admin.delete(f"/api/v1/groups/id/{parent_id}/delete").json() is True
        lifted = admin.get(f"/api/v1/groups/id/{group['id']}").json()
        assert lifted["parent_group_id"] is None


def _messages(chat: dict) -> dict:
    return {
        message_id: {
            "parent": message.get("parentId"),
            "children": message.get("childrenIds", []),
            "role": message["role"],
            "content": message["content"],
        }
        for message_id, message in chat["chat"]["history"]["messages"].items()
    }


@pytest.mark.parametrize("which", ["branched", "live", "cited", "archived"])
def test_each_chat_opens_with_every_message_and_branch(upgraded, which):
    expected = upgraded.manifest["chats"][which]
    opened = upgraded.get("alice", f"/api/v1/chats/{expected['id']}")
    assert opened.status_code == 200, opened.text
    chat = opened.json()
    assert chat["title"] == expected["title"]
    if "messages" in expected:
        assert _messages(chat) == expected["messages"]
        assert chat["chat"]["history"]["currentId"] == expected["current_id"], (
            "the chat no longer opens on the message the user was last on"
        )


def test_chats_keep_their_folder_pin_tag_and_archive(upgraded):
    chats = upgraded.manifest["chats"]
    folders = upgraded.manifest["folders"]
    branched_id = chats["branched"]["id"]

    listed = upgraded.get("alice", "/api/v1/folders/").json()
    by_id = {folder["id"]: folder for folder in listed}
    assert by_id[folders["parent"]["id"]]["name"] == folders["parent"]["name"]
    assert by_id[folders["child"]["id"]]["name"] == folders["child"]["name"]
    assert by_id[folders["child"]["id"]]["parent_id"] == folders["parent"]["id"]

    opened = upgraded.get("alice", f"/api/v1/chats/{branched_id}").json()
    assert opened["folder_id"] == folders["child"]["id"]
    pinned = upgraded.get("alice", "/api/v1/chats/pinned").json()
    assert branched_id in {chat["id"] for chat in pinned}
    tags = upgraded.get("alice", f"/api/v1/chats/{branched_id}/tags").json()
    assert "travel" in {tag["name"] for tag in tags}
    archived = upgraded.get("alice", "/api/v1/chats/archived").json()
    assert chats["archived"]["id"] in {chat["id"] for chat in archived}

    listed_chats = upgraded.get("alice", "/api/v1/chats/list").json()
    assert chats["live"]["id"] in {chat["id"] for chat in listed_chats}


def test_the_file_attached_to_a_chat_still_downloads(upgraded):
    attached = upgraded.manifest["chat_file"]
    content = upgraded.get("alice", f"/api/v1/files/{attached['id']}/content")
    assert content.status_code == 200, content.text
    assert content.text == attached["text"]
    assert _refused(upgraded.get("carol", f"/api/v1/files/{attached['id']}/content"))


def test_the_shared_chat_opens_only_for_the_account_it_was_shared_with(upgraded):
    branched = upgraded.manifest["chats"]["branched"]
    shared = upgraded.get("bob", f"/api/v1/chats/share/{branched['share_id']}")
    assert shared.status_code == 200, shared.text
    assert shared.json()["title"] == branched["title"]
    assert _refused(upgraded.get("carol", f"/api/v1/chats/share/{branched['share_id']}"))


def test_the_note_keeps_its_text_and_its_writer(upgraded):
    note = upgraded.manifest["note"]
    for who in ("alice", "bob"):
        opened = upgraded.get(who, f"/api/v1/notes/{note['id']}")
        assert opened.status_code == 200, f"{who}: {opened.text}"
        body = opened.json()
        assert body["title"] == note["title"]
        assert body["data"]["content"]["md"] == note["md"]
    assert upgraded.get("bob", f"/api/v1/notes/{note['id']}").json()["write_access"] is True
    assert _refused(upgraded.get("carol", f"/api/v1/notes/{note['id']}"))


def test_the_knowledge_base_keeps_its_file_and_answers_searches(upgraded):
    knowledge = upgraded.manifest["knowledge"]
    for who in knowledge["readers"]:
        opened = upgraded.get(who, f"/api/v1/knowledge/{knowledge['id']}")
        assert opened.status_code == 200, f"{who}: {opened.text}"
        assert opened.json()["name"] == knowledge["name"]
        files = upgraded.get(who, f"/api/v1/knowledge/{knowledge['id']}/files").json()
        assert knowledge["file_id"] in {item["id"] for item in files["items"]}
    assert _refused(upgraded.get("carol", f"/api/v1/knowledge/{knowledge['id']}"))

    with upgraded.client("bob") as client:
        found = client.post(
            "/api/v1/retrieval/query/collection",
            json={"collection_names": [knowledge["id"]], "query": "Where is the key?", "k": 4},
        )
    assert found.status_code == 200, found.text
    documents = [text for batch in found.json()["documents"] for text in batch]
    assert knowledge["text"] in documents


def _prompt_commands(upgraded: Upgraded, who: str) -> dict[str, dict]:
    listed = upgraded.get(who, "/api/v1/prompts/list").json()
    return {prompt["command"].lstrip("/"): prompt for prompt in listed["items"]}


def test_prompts_keep_their_content_and_readers(upgraded):
    for command, prompt in upgraded.manifest["prompts"].items():
        visible_to = {prompt["owner"], *prompt["readers"]}
        for who in ("alice", "bob", "carol"):
            listed = _prompt_commands(upgraded, who)
            if who in visible_to:
                assert command in listed, f"{who} lost the prompt {command}"
                opened = upgraded.get(who, f"/api/v1/prompts/id/{listed[command]['id']}")
                assert opened.status_code == 200, opened.text
                assert opened.json()["content"] == prompt["content"]
                assert opened.json()["name"] == prompt["name"]
            else:
                assert command not in listed, f"{who} can now see the prompt {command}"


def test_the_tool_still_loads_for_its_readers_only(upgraded):
    tool = upgraded.manifest["tool"]
    source = upgraded.get("admin", f"/api/v1/tools/id/{tool['id']}")
    assert source.status_code == 200, source.text
    assert "def get_weather" in source.json()["content"]
    spec = upgraded.get("admin", f"/api/v1/tools/id/{tool['id']}/valves/spec")
    assert spec.status_code == 200, f"the tool no longer loads: {spec.text}"
    assert "units" in spec.json()["properties"]
    for who in tool["readers"]:
        listed = upgraded.get(who, "/api/v1/tools/").json()
        assert tool["id"] in {item["id"] for item in listed}, f"{who} lost the tool"
    assert tool["id"] not in {item["id"] for item in upgraded.get("carol", "/api/v1/tools/").json()}


def test_the_function_stays_active_global_and_keeps_its_valves(upgraded):
    function = upgraded.manifest["function"]
    stored = upgraded.get("admin", f"/api/v1/functions/id/{function['id']}").json()
    assert (stored["name"], stored["is_active"], stored["is_global"]) == (
        function["name"],
        True,
        True,
    )
    valves = upgraded.get("admin", f"/api/v1/functions/id/{function['id']}/valves").json()
    assert valves == function["valves"]
    spec = upgraded.get("admin", f"/api/v1/functions/id/{function['id']}/valves/spec")
    assert spec.status_code == 200, f"the function no longer loads: {spec.text}"
    assert "suffix" in spec.json()["properties"]


def _saved_unchanged(upgraded: Upgraded, kind: str, plugin: dict) -> dict:
    """The admin opens the plugin and saves its code as it is; returns the stored row."""
    path = f"/api/v1/{kind}/id/{plugin['id']}"
    stored = upgraded.get("admin", path)
    assert stored.status_code == 200, stored.text
    stored = stored.json()
    assert f"    def {plugin['method']}(" in stored["content"], (
        f"the stored {kind} has no plain def {plugin['method']}"
    )
    form = {key: stored[key] for key in ("id", "name", "content", "meta")}
    with upgraded.client("admin") as client:
        updated = client.post(f"{path}/update", json=form)
    assert updated.status_code == 200, (
        f"saving the plain def {kind} as it is failed: {updated.text}"
    )
    return upgraded.get("admin", path).json()


def _ask_as_the_admin(upgraded: Upgraded, question: str, **options) -> dict:
    """The admin asks the provider's model once the model list has the repointed connection."""
    with upgraded.client("admin") as client:
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        _, answer = ask(client, question, **options)
    return answer


def test_the_plain_def_tool_still_runs_keeps_its_readers_and_saves_as_it_is(upgraded):
    tool = upgraded.manifest["plain_tool"]
    path = f"/api/v1/tools/id/{tool['id']}"
    question = "What is the weather in Graz?"
    upgraded.provider.queue(
        reply.tool_call(tool["method"], {"city": "Graz"}, match=reply.answering(question)),
        reply.text("Pack sunglasses for Graz.", match=reply.answering(question)),
    )
    answer = _ask_as_the_admin(upgraded, question, tool_ids=[tool["id"]])
    asked = [body for body in upgraded.provider.chat_requests() if reply.answering(question)(body)]
    assert asked, f"the chat with the plain def tool never reached the model: {answer.get('error')}"
    results = [entry["content"] for entry in conversation(asked[-1]) if entry["role"] == "tool"]
    assert any("Sunny in Graz" in str(result) for result in results), (
        f"the plain def tool did not run: {results}"
    )

    assert upgraded.get("admin", path).json()["is_active"] is True, (
        "the plain def tool was switched off when it loaded"
    )
    spec = upgraded.get("admin", f"{path}/valves/spec")
    assert spec.status_code == 200, f"the plain def tool does not load: {spec.text}"
    assert "units" in spec.json()["properties"]
    for who in tool["readers"]:
        listed = upgraded.get(who, "/api/v1/tools/").json()
        assert tool["id"] in {item["id"] for item in listed}, f"{who} lost the tool"
    assert tool["id"] not in {item["id"] for item in upgraded.get("carol", "/api/v1/tools/").json()}

    saved = _saved_unchanged(upgraded, "tools", tool)
    assert saved["is_active"] is True, "saving the plain def tool switched it off"


def test_the_plain_def_function_stays_on_global_and_keeps_its_valves(upgraded):
    function = upgraded.manifest["plain_function"]
    path = f"/api/v1/functions/id/{function['id']}"
    question = "Say hello to the plain filter"
    upgraded.provider.queue(reply.text("Hello back.", match=reply.answering(question)))
    answer = _ask_as_the_admin(upgraded, question)
    assert not answer.get("error"), f"the chat through the plain def filter failed: {answer}"

    stored = upgraded.get("admin", path).json()
    switches = (stored["is_active"], stored["is_global"])
    assert switches == (True, True), (
        f"the plain def filter is not on and global after a chat, (on, global) = {switches}"
    )
    assert upgraded.get("admin", f"{path}/valves").json() == function["valves"]
    spec = upgraded.get("admin", f"{path}/valves/spec")
    assert spec.status_code == 200, f"the plain def function does not load: {spec.text}"
    assert "suffix" in spec.json()["properties"]

    saved = _saved_unchanged(upgraded, "functions", function)
    assert (saved["is_active"], saved["is_global"]) == (True, True), (
        "saving the plain def function switched it off or made it local"
    )


def test_the_model_preset_keeps_its_prompt_and_its_reader(upgraded):
    model = upgraded.manifest["model"]
    for who in ("admin", *model["readers"]):
        opened = upgraded.get(who, "/api/v1/models/model", params={"id": model["id"]})
        assert opened.status_code == 200, f"{who}: {opened.text}"
        assert opened.json()["name"] == model["name"]
    # readers without write access are shown the preset without its parameters
    stored = upgraded.get("admin", "/api/v1/models/model", params={"id": model["id"]}).json()
    assert stored["params"]["system"] == model["system"]
    for who in ("alice", "carol"):
        opened = upgraded.get(who, "/api/v1/models/model", params={"id": model["id"]})
        assert _refused(opened), f"{who} can now open the preset shared with bob only"


def _offered_tools(upgraded: Upgraded, model_id: str, question: str) -> set[str]:
    upgraded.provider.queue(reply.text("Noted.", match=reply.answering(question)))
    with upgraded.client("admin") as client:
        ask(client, question, model=model_id)
    request = next(
        body for body in upgraded.provider.chat_requests() if reply.answering(question)(body)
    )
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def test_the_presets_unticked_checklist_still_withholds_the_todo_tools(upgraded):
    model_id = upgraded.manifest["model"]["id"]
    stored = upgraded.get("admin", "/api/v1/models/model", params={"id": model_id}).json()
    switches = stored["meta"].get("builtinTools")
    # a `tasks` left over would now switch off the folder Tasks tools instead
    assert switches == {"todos": False}, f"the preset's built-in tool switches read {switches}"

    on_the_base_model = _offered_tools(upgraded, MOCK_MODEL_ID, "a checklist for the move?")
    on_the_preset = _offered_tools(upgraded, model_id, "a checklist for the handbook?")
    assert TODO_TOOLS <= on_the_base_model, f"not offered by default: {sorted(on_the_base_model)}"
    assert not TODO_TOOLS & on_the_preset, f"offered once unticked: {sorted(on_the_preset)}"


def test_memories_are_kept_for_their_owner(upgraded):
    memories = upgraded.manifest["memories"]
    owner_id = upgraded.manifest["accounts"][memories["owner"]]["id"]
    listed = upgraded.get(memories["owner"], "/api/v1/memories/").json()
    assert sorted(memory["content"] for memory in listed) == sorted(memories["contents"])
    assert all(memory["folder_id"] is None for memory in listed), (
        f"upgraded memories did not keep folder_id=None: {listed}"
    )
    assert upgraded.get("carol", "/api/v1/memories/").json() == []

    folder_id = upgraded.manifest["folders"]["parent"]["id"]
    folder_note = f"Folder-scoped travel budget note {uuid.uuid4().hex[:8]}"
    with upgraded.client(memories["owner"]) as client:
        recalled = client.post("/api/v1/memories/search", json={"query": "peanuts"})
        assert recalled.status_code == 200, recalled.text
        assert any("peanuts" in item["content"] for item in recalled.json()), (
            f"upgraded global memory was not recalled by global search: {recalled.json()}"
        )

        created = client.post(
            "/api/v1/memories/add",
            json={"content": folder_note, "type": "user", "folder_id": folder_id},
        )
        assert created.status_code == 200, (
            f"creating a folder-scoped memory after upgrade failed: {created.text}"
        )
        created_memory = created.json()
        try:
            assert created_memory["folder_id"] == folder_id, created_memory
            in_folder = client.get("/api/v1/memories/", params={"folder_id": folder_id})
            assert in_folder.status_code == 200, in_folder.text
            by_id = {item["id"]: item for item in in_folder.json()}
            assert created_memory["id"] in by_id, f"the folder does not list its memory: {by_id}"
            added_by = by_id[created_memory["id"]].get("user") or {}
            assert added_by.get("id") == owner_id, f"the folder names {added_by} as who added it"
            folder_contents = [item["content"] for item in by_id.values()]
            assert folder_contents == [folder_note], (
                f"the folder lists upgraded account memories: {folder_contents}"
            )

            # Settings > Personalization lists only account memories since 0.14.1.
            account = client.get("/api/v1/memories/").json()
            assert sorted(item["content"] for item in account) == sorted(memories["contents"]), (
                f"the account list changed once a folder memory was added: {account}"
            )
            outsider = upgraded.get("carol", "/api/v1/memories/", params={"folder_id": folder_id})
            assert _refused(outsider), f"an outsider reads the folder's memories: {outsider.text}"

            global_search = client.post("/api/v1/memories/search", json={"query": folder_note})
            assert global_search.status_code == 200, global_search.text
            assert not any(item["id"] == created_memory["id"] for item in global_search.json()), (
                "folder-scoped memory leaked into global memory search"
            )
        finally:
            client.delete(f"/api/v1/memories/{created_memory['id']}").raise_for_status()


def test_legacy_task_settings_migrate_to_system_model_config(upgraded):
    current = upgraded.get("admin", "/api/v1/system_model/config")
    assert current.status_code == 200, current.text
    config = current.json()
    for field, expected in EXPECTED_SYSTEM_MODEL_CONFIG.items():
        assert config.get(field) == expected, (
            f"system_model setting {field} is {config.get(field)!r}, expected {expected!r}"
        )

    app_config = upgraded.get("alice", "/api/config")
    assert app_config.status_code == 200, app_config.text
    assert app_config.json()["features"]["enable_autocomplete_generation"] is True

    exported = upgraded.get("admin", "/api/v1/configs/export")
    assert exported.status_code == 200, exported.text
    exported_keys = set(exported.json())
    leftover_task_keys = sorted(key for key in exported_keys if key.startswith("task."))
    assert not leftover_task_keys, f"legacy task.* config keys remained: {leftover_task_keys}"
    misprefixed = sorted(key for key in exported_keys if key.startswith("system_model.model."))
    assert not misprefixed, f"task.model.* was mis-renamed under system_model.model: {misprefixed}"

    updated_template = f"Updated title template {uuid.uuid4().hex[:6]}: {{{{prompt}}}}"
    with upgraded.client("admin") as client:
        try:
            saved = client.post(
                "/api/v1/system_model/config/update",
                json={**config, "TITLE_GENERATION_PROMPT_TEMPLATE": updated_template},
            )
            assert saved.status_code == 200, saved.text
            reread = client.get("/api/v1/system_model/config").json()
            assert reread["TITLE_GENERATION_PROMPT_TEMPLATE"] == updated_template
        finally:
            client.post("/api/v1/system_model/config/update", json=config).raise_for_status()


def test_chat_todos_and_todo_config_switches_survive_upgrade(upgraded):
    branched_id = upgraded.manifest["chats"]["branched"]["id"]
    opened = upgraded.get("alice", f"/api/v1/chats/{branched_id}")
    assert opened.status_code == 200, opened.text
    assert opened.json()["todos"] == LEGACY_CHAT_TODOS, (
        f"the upgraded chat lost its pre-0.14.0 checklist under todos: {opened.json().get('todos')}"
    )

    models_config = upgraded.get("admin", "/api/v1/configs/models")
    assert models_config.status_code == 200, models_config.text
    builtin_tools = (models_config.json().get("DEFAULT_MODEL_METADATA") or {}).get("builtinTools")
    assert builtin_tools == {"todos": True}, (
        f"models.default_metadata did not rename builtinTools.tasks to todos: {builtin_tools}"
    )

    if upgraded.manifest.get("legacy_has_ui_visibility"):
        app_config = upgraded.get("admin", "/api/config")
        assert app_config.status_code == 200, app_config.text
        visibility = (app_config.json().get("ui") or {}).get("visibility") or {}
        assert visibility.get("model_editor.tools.todos") is False, (
            f"ui.visibility did not rename model_editor.tools.tasks to todos: {visibility}"
        )
        assert "model_editor.tools.tasks" not in visibility, visibility


def _inbox_calendar_alerts(client: httpx.Client) -> list[dict]:
    inbox = client.get("/api/v1/notifications/inbox", params={"limit": 50})
    assert inbox.status_code == 200, inbox.text
    return [
        item
        for item in inbox.json()["items"]
        if item.get("event_type") == "calendar.alert_triggered"
    ]


def _wait_for_calendar_alerts(client: httpx.Client, expected_ids: set[str]) -> list[dict]:
    deadline = time.monotonic() + ALERT_WAIT_SECONDS
    while True:
        alerts = _inbox_calendar_alerts(client)
        fired_ids = {item["object_id"] for item in alerts}
        if expected_ids <= fired_ids:
            return alerts
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"upgraded calendar events {sorted(expected_ids - fired_ids)} never alerted; "
                f"inbox had {sorted(fired_ids)}"
            )
        time.sleep(0.3)


def test_calendar_events_keep_their_alerts_and_calendar_operations_work(upgraded):
    seeded = upgraded.manifest["legacy_calendar"]
    cal_id = seeded["id"]
    now_ns = seeded["now_ns"]
    expected_due = {"legacy-evt-due-explicit", "legacy-evt-due-default"}
    expected_silent = {
        "legacy-evt-future",
        "legacy-evt-muted",
        "legacy-evt-cancelled",
        "legacy-evt-already-alerted",
    }

    with upgraded.client("alice") as client:
        calendars = client.get("/api/v1/calendars/")
        assert calendars.status_code == 200, calendars.text
        assert cal_id in {cal["id"] for cal in calendars.json()}, (
            f"alice lost her upgraded calendar: {calendars.json()}"
        )

        listed = events_between(client, now_ns - HOUR_NS, now_ns + 6 * HOUR_NS)
        by_id = {event["id"]: event for event in listed}
        for event_id in (
            "legacy-evt-due-explicit",
            "legacy-evt-due-default",
            "legacy-evt-future",
            "legacy-evt-muted",
            "legacy-evt-already-alerted",
        ):
            assert event_id in by_id, f"upgraded calendar event {event_id} missing from listing"
            assert by_id[event_id]["title"] == seeded["events"][event_id]["title"]
        assert "legacy-evt-cancelled" not in by_id

        alerts = _wait_for_calendar_alerts(client, expected_due)
        fired_ids = {item["object_id"] for item in alerts}
        assert not expected_silent & fired_ids, (
            f"events that should not alert fired reminders: {sorted(expected_silent & fired_ids)}"
        )

        for event_id in expected_due:
            event = client.get(f"/api/v1/calendars/events/{event_id}")
            assert event.status_code == 200, event.text
            assert event.json()["meta"]["alerted_at"] == seeded["events"][event_id]["start_at"]

        updated = update_event(
            client,
            "legacy-evt-future",
            title="Hotel check-in confirmed",
            meta={"alert_minutes": 30},
        )
        assert updated.status_code == 200, updated.text
        assert updated.json()["title"] == "Hotel check-in confirmed"
        assert updated.json()["meta"]["alert_minutes"] == 30

        new_start = now_ns + 4 * HOUR_NS
        created = create_event(
            client,
            cal_id,
            title="Dinner reservation",
            start_at=new_start,
            end_at=new_start + HOUR_NS,
            meta=NO_REMINDER,
        )
        assert created.status_code == 200, created.text
        created_id = created.json()["id"]

        ics = vcalendar(
            [
                vevent(
                    f"imported-{uuid.uuid4().hex[:8]}@example.com",
                    "Imported ferry crossing",
                    "20300610T100000Z",
                    "20300610T110000Z",
                    alarm_minutes=15,
                )
            ]
        )
        imported = client.post(
            f"/api/v1/calendars/{cal_id}/import",
            files={"file": ("trip.ics", ics, "text/calendar")},
        )
        assert imported.status_code == 200, f"ics import failed after upgrade: {imported.text}"
        assert imported.json()["count"] == 1, imported.json()

        imported_events = [
            event
            for event in events_between(
                client,
                1907300000 * 1_000_000_000,
                1907500000 * 1_000_000_000,
            )
            if event["title"] == "Imported ferry crossing"
        ]
        try:
            assert len(imported_events) == 1, f"imported event not listed: {imported_events}"
            assert imported_events[0]["meta"]["alert_minutes"] == 15
            listed_after = events_between(client, now_ns - HOUR_NS, now_ns + 6 * HOUR_NS)
            assert created_id in {event["id"] for event in listed_after}
        finally:
            client.delete(f"/api/v1/calendars/events/{created_id}/delete").raise_for_status()
            for event in imported_events:
                client.delete(f"/api/v1/calendars/events/{event['id']}/delete").raise_for_status()


@contextlib.contextmanager
def _enable_tasks_and_teams(admin_client: httpx.Client) -> Iterator[None]:
    original = admin_client.get("/api/v1/auths/admin/config")
    assert original.status_code == 200, original.text
    before = original.json()
    enabled = admin_client.post(
        "/api/v1/auths/admin/config",
        json={**before, "ENABLE_TASKS": True, "ENABLE_TEAMS": True},
    )
    assert enabled.status_code == 200, enabled.text
    try:
        yield
    finally:
        admin_client.post("/api/v1/auths/admin/config", json=before).raise_for_status()


def test_new_tasks_and_teams_tables_work_on_upgraded_data(upgraded):
    folder_id = upgraded.manifest["folders"]["parent"]["id"]
    child_folder_id = upgraded.manifest["folders"]["child"]["id"]
    accounts = upgraded.manifest["accounts"]
    created_chat_id = None
    created_task_ids: list[str] = []
    created_team_ids: list[str] = []

    with (
        upgraded.client("admin") as admin,
        upgraded.client("alice") as alice,
        _enable_tasks_and_teams(admin),
    ):
        try:
            first_task = alice.post(
                "/api/v1/tasks/create",
                json={"folder_id": folder_id, "title": "Book rail pass"},
            )
            assert first_task.status_code == 200, first_task.text
            first = first_task.json()
            created_task_ids.append(first["id"])

            second_task = alice.post(
                "/api/v1/tasks/create",
                json={"folder_id": folder_id, "title": "Check luggage weight"},
            )
            assert second_task.status_code == 200, second_task.text
            second = second_task.json()
            created_task_ids.append(second["id"])
            assert (first["number"], second["number"]) == (1, 2), (
                f"upgraded folder task_counter did not start at 0: "
                f"got {(first['number'], second['number'])}"
            )

            updated = alice.post(
                f"/api/v1/tasks/id/{first['id']}/update",
                json={"folder_id": child_folder_id, "priority": "high"},
            )
            assert updated.status_code == 200, updated.text
            assert updated.json()["folder_id"] == child_folder_id
            assert updated.json()["priority"] == "high"
            history = alice.get(f"/api/v1/tasks/id/{first['id']}/history")
            assert history.status_code == 200, history.text
            changed_fields = {entry["field"] for entry in history.json()}
            assert "folder_id" in changed_fields, (
                f"task_history did not record folder move on upgraded DB: {history.json()}"
            )

            linked_chat = alice.post(
                "/api/v1/chats/new",
                json={
                    "chat": {"title": "Rail pass chat", "messages": []},
                    "folder_id": child_folder_id,
                    "task_id": first["id"],
                },
            )
            assert linked_chat.status_code == 200, linked_chat.text
            created_chat_id = linked_chat.json()["id"]
            assert alice.get(f"/api/v1/chats/{created_chat_id}").json()["task_id"] == first["id"]
            task_chats = alice.get(f"/api/v1/tasks/id/{first['id']}/chats")
            assert task_chats.status_code == 200, task_chats.text
            assert created_chat_id in {chat["id"] for chat in task_chats.json()}

            identifier = "UPG" + uuid.uuid4().hex[:5].upper()
            parent_team = admin.post(
                "/api/v1/teams/create",
                json={"name": "Operations", "identifier": identifier, "is_private": False},
            )
            assert parent_team.status_code == 200, parent_team.text
            parent_id = parent_team.json()["id"]
            created_team_ids.append(parent_id)

            child_team = admin.post(
                "/api/v1/teams/create",
                json={"name": "Dispatch", "parent_id": parent_id, "is_private": True},
            )
            assert child_team.status_code == 200, child_team.text
            child_id = child_team.json()["id"]
            created_team_ids.append(child_id)

            added = admin.post(
                f"/api/v1/teams/id/{child_id}/members/add",
                json={"user_ids": [accounts["alice"]["id"], accounts["bob"]["id"]]},
            )
            assert added.status_code == 200, added.text

            members = admin.get(f"/api/v1/teams/id/{child_id}/members")
            assert members.status_code == 200, members.text
            member_ids = {item["id"] for item in members.json()["items"]}
            assert {accounts["alice"]["id"], accounts["bob"]["id"]} <= member_ids

            alice_teams = alice.get("/api/v1/teams/")
            assert alice_teams.status_code == 200, alice_teams.text
            assert {parent_id, child_id} <= {team["id"] for team in alice_teams.json()}

            # Exercises TeamMember.invited_by and TeamMember.invited_at on the upgraded schema.
            activity = alice.get("/api/v1/activity/", params={"show": "teams"})
            assert activity.status_code == 200, activity.text
        finally:
            if created_chat_id:
                alice.delete(f"/api/v1/chats/{created_chat_id}")
            for task_id in reversed(created_task_ids):
                alice.delete(f"/api/v1/tasks/id/{task_id}/delete")
            for team_id in reversed(created_team_ids):
                admin.delete(f"/api/v1/teams/id/{team_id}/delete")


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("v0.13.4-sqlite", id="v0.13.4-sqlite"),
        pytest.param(
            "v0.13.4-postgres", id="v0.13.4-postgres", marks=pytest.mark.requires_postgres
        ),
    ],
)
def test_restarting_an_upgraded_database_is_idempotent(name, tmp_path_factory):
    root = tmp_path_factory.mktemp(f"restart-{name}")
    with contextlib.ExitStack() as stack:
        release = stack.enter_context(release_data(DATA_SETS / f"{name}.tar.gz", root))
        _prepare_pre_upgrade_data(release)
        provider, shutdown = reply.serve()
        stack.callback(shutdown)
        boot_settings = {
            "WEBUI_AUTH": "true",
            "RAG_EMBEDDING_ENGINE": "openai",
            "RAG_OPENAI_API_BASE_URL": provider.base_url,
            "RAG_OPENAI_API_KEY": "sk-mock",
            "SCHEDULER_POLL_INTERVAL": "1",
            **release.settings,
        }
        accounts = release.manifest["accounts"]
        folder_id = release.manifest["folders"]["parent"]["id"]
        child_folder_id = release.manifest["folders"]["child"]["id"]
        branched_id = release.manifest["chats"]["branched"]["id"]
        cal_seeded = release.manifest["legacy_calendar"]
        folder_note = f"Persisted folder note {uuid.uuid4().hex[:8]}"

        def sign_in_client(backend, who: str) -> httpx.Client:
            account = accounts[who]
            signed_in = httpx.post(
                f"{backend.base_url}/api/v1/auths/signin",
                json={"email": account["email"], "password": account["password"]},
                timeout=60.0,
            )
            assert signed_in.status_code == 200, f"{who} cannot sign in: {signed_in.text}"
            return backend.client(signed_in.json()["token"])

        with serving(release.data_dir, boot_settings) as first_boot:
            with (
                sign_in_client(first_boot, "admin") as admin,
                sign_in_client(first_boot, "alice") as alice,
            ):
                current_embed = admin.get("/api/v1/retrieval/embedding").json()
                admin.post(
                    "/api/v1/retrieval/embedding/update",
                    json={
                        **current_embed,
                        "RAG_EMBEDDING_ENGINE": "openai",
                        "openai_config": {"url": provider.base_url, "key": "sk-mock"},
                    },
                ).raise_for_status()
                admin_cfg = admin.get("/api/v1/auths/admin/config").json()
                admin.post(
                    "/api/v1/auths/admin/config",
                    json={**admin_cfg, "ENABLE_TASKS": True, "ENABLE_TEAMS": True},
                ).raise_for_status()

                _wait_for_calendar_alerts(
                    alice, {"legacy-evt-due-explicit", "legacy-evt-due-default"}
                )
                alerts_before_restart = _inbox_calendar_alerts(alice)

                memory = alice.post(
                    "/api/v1/memories/add",
                    json={"content": folder_note, "type": "user", "folder_id": folder_id},
                )
                assert memory.status_code == 200, memory.text
                memory_id = memory.json()["id"]

                task = alice.post(
                    "/api/v1/tasks/create",
                    json={"folder_id": folder_id, "title": "Verify second boot"},
                )
                assert task.status_code == 200, task.text
                task_id = task.json()["id"]
                alice.post(
                    f"/api/v1/tasks/id/{task_id}/update",
                    json={"folder_id": child_folder_id, "priority": "medium"},
                ).raise_for_status()

                team = admin.post(
                    "/api/v1/teams/create",
                    json={"name": "Restart Crew", "is_private": False},
                )
                assert team.status_code == 200, team.text
                team_id = team.json()["id"]
                admin.post(
                    f"/api/v1/teams/id/{team_id}/members/add",
                    json={"user_ids": [accounts["alice"]["id"]]},
                ).raise_for_status()

                new_start = cal_seeded["now_ns"] + 5 * HOUR_NS
                new_event = create_event(
                    alice,
                    cal_seeded["id"],
                    title="Post-upgrade meetup",
                    start_at=new_start,
                    end_at=new_start + HOUR_NS,
                    meta=NO_REMINDER,
                )
                assert new_event.status_code == 200, new_event.text
                new_event_id = new_event.json()["id"]

        # Second boot on the exact same upgraded database must succeed idempotently.
        with serving(release.data_dir, boot_settings) as second_boot:
            with (
                sign_in_client(second_boot, "admin") as admin,
                sign_in_client(second_boot, "alice") as alice,
            ):
                sys_cfg = admin.get("/api/v1/system_model/config")
                assert sys_cfg.status_code == 200, sys_cfg.text
                for field, expected in EXPECTED_SYSTEM_MODEL_CONFIG.items():
                    assert sys_cfg.json().get(field) == expected, field
                exported = admin.get("/api/v1/configs/export").json()
                assert not [key for key in exported if key.startswith("task.")]

                assert alice.get(f"/api/v1/chats/{branched_id}").json()["todos"] == (
                    LEGACY_CHAT_TODOS
                )

                in_folder = alice.get("/api/v1/memories/", params={"folder_id": folder_id})
                assert in_folder.status_code == 200, in_folder.text
                assert [(item["id"], item["folder_id"]) for item in in_folder.json()] == [
                    (memory_id, folder_id)
                ], f"the folder's memories after the second boot: {in_folder.json()}"
                account = alice.get("/api/v1/memories/").json()
                assert sorted((item["content"], item["folder_id"]) for item in account) == sorted(
                    (content, None) for content in release.manifest["memories"]["contents"]
                ), f"alice's account memories after the second boot: {account}"

                # Wait one poll interval to confirm already-alerted events do not re-alert.
                time.sleep(2.5)
                alerts_after_restart = _inbox_calendar_alerts(alice)
                assert len(alerts_after_restart) == len(alerts_before_restart), (
                    "second boot re-fired alerts for already-alerted calendar events"
                )
                listed_events = events_between(
                    alice, cal_seeded["now_ns"] - HOUR_NS, cal_seeded["now_ns"] + 7 * HOUR_NS
                )
                assert {new_event_id, "legacy-evt-future"} <= {
                    event["id"] for event in listed_events
                }

                reread_task = alice.get(f"/api/v1/tasks/id/{task_id}")
                assert reread_task.status_code == 200, reread_task.text
                assert reread_task.json()["priority"] == "medium"
                assert alice.get(f"/api/v1/tasks/id/{task_id}/history").json()

                alice_teams = alice.get("/api/v1/teams/")
                assert alice_teams.status_code == 200, alice_teams.text
                assert team_id in {item["id"] for item in alice_teams.json()}


def test_the_channel_keeps_its_thread_and_reaction(upgraded):
    channel = upgraded.manifest["channel"]
    for who in channel["readers"]:
        listed = upgraded.get(who, "/api/v1/channels/").json()
        assert channel["id"] in {item["id"] for item in listed}, f"{who} lost the channel"
    assert _refused(upgraded.get("carol", f"/api/v1/channels/{channel['id']}"))

    messages = upgraded.get("bob", f"/api/v1/channels/{channel['id']}/messages").json()
    top = {message["id"]: message for message in messages}
    assert top[channel["message"]["id"]]["content"] == channel["message"]["content"]
    reactions = {reaction["name"] for reaction in top[channel["message"]["id"]]["reactions"]}
    assert channel["reaction"] in reactions

    thread_path = f"/api/v1/channels/{channel['id']}/messages/{channel['message']['id']}/thread"
    thread = upgraded.get("alice", thread_path).json()
    assert channel["reply"]["content"] in {message["content"] for message in thread}


def test_feedback_is_kept(upgraded):
    feedback = upgraded.manifest["feedback"]
    stored = upgraded.get("alice", f"/api/v1/evaluations/feedback/{feedback['id']}")
    assert stored.status_code == 200, stored.text
    data = stored.json()["data"]
    assert (data["rating"], data["reason"]) == (feedback["rating"], feedback["reason"])
