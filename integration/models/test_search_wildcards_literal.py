"""Regression: `_`, `%` and `\\` typed into a search acted as SQL wildcards (#36603).

Most searches matched the query with LIKE as it was typed, so `_` stood for any one character and
`%` for any run of them. `_` alone listed every chat, user and model, `file_name` also found
"fileXname" and `100%` also found "Budget 1000 items". On PostgreSQL `\\` escaped the next
character, so `\\` alone found nothing and `C:\\Users` missed "C:\\Users path". The search window
already took them literally. The fix escapes the query in every other search.

The Reference Chats picker, a folder's chat search and the `search_chats` tool also find a chat
that holds every word of the query, so they are checked with the wildcards alone, plus the
documented rule that an exact phrase ranks first.

Discriminates: passes with the #36603 fix on dev 041c1ba07, fails on dev 041c1ba07 (every search
lists the look-alike items, and on PostgreSQL misses the backslash ones).
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Callable

import pytest

from harness import automations as auto
from harness.access import make_group
from harness.actors import Actor
from harness.artifacts import create_artifact
from harness.calendar_api import create_event, default_calendar_id
from harness.canvases import create_canvas
from harness.knowledge_bases import add_text_file
from harness.teams import add_members, create_team
from harness.tool_calls import run_tool
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

SAMPLES = [
    "file_name notes",
    "fileXname notes",
    "Budget 100% done",
    "Budget 1000 items",
    "C:\\Users path",
    "Plain Alpha",
]
WILDCARDS = ["_", "%", "\\"]
LITERAL_QUERIES = [*WILDCARDS, "file_name", "100%", "C:\\Users"]
PLAIN_QUERIES = ["alpha", "PLAIN"]
FEATURES = [
    "ENABLE_ARTIFACTS",
    "ENABLE_AUTOMATIONS",
    "ENABLE_CALENDAR",
    "ENABLE_CANVAS",
    "ENABLE_CHANNELS",
    "ENABLE_FOLDERS",
    "ENABLE_NOTES",
    "ENABLE_TASKS",
    "ENABLE_TEAMS",
]
# Sent for the lists that page, so the items a test just made come first.
NEWEST_FIRST = {"order_by": "created_at", "direction": "desc"}

Finder = Callable[[str], set[str]]


def holding(query: str) -> set[str]:
    return {sample for sample in SAMPLES if query.lower() in sample.lower()}


def tag() -> str:
    return uuid.uuid4().hex[:8]


def get(actor: Actor, path: str, **params):
    with actor.client() as client:
        response = client.get(path, params=params)
    assert response.status_code == 200, f"GET {path} failed: {response.text}"
    return response.json()


def post(actor: Actor, path: str, body: dict) -> dict:
    with actor.client() as client:
        response = client.post(path, json=body)
    assert response.status_code == 200, f"POST {path} failed: {response.text}"
    return response.json()


def listing(
    actor: Actor,
    names: dict[str, str],
    path: str,
    items: str | None = "items",
    id_key: str = "id",
    query_param: str = "query",
    **params,
) -> Finder:
    """The samples `path` listed for a query; items other tests made are left out."""

    def find(query: str) -> set[str]:
        listed = get(actor, path, **{query_param: query}, **params)
        rows = listed[items] if items else listed
        return {names[row[id_key]] for row in rows if row[id_key] in names}

    return find


def tool_listing(ctx, names: dict[str, str], tool: str, id_key: str, **arguments) -> Finder:
    """What the model got back when it called `tool` with the query."""

    def find(query: str) -> set[str]:
        with ctx.owner.client() as client:
            rows = json.loads(run_tool(client, ctx.upstream, tool, {"query": query, **arguments}))
        return {names[row[id_key]] for row in rows if row[id_key] in names}

    return find


def new_chat(actor: Actor, title: str, content: str = "hello there") -> str:
    message_id = str(uuid.uuid4())
    message = {
        "id": message_id,
        "parentId": None,
        "childrenIds": [],
        "role": "user",
        "content": content,
    }
    chat = {
        "title": title,
        "models": [MOCK_MODEL_ID],
        "messages": [message],
        "history": {"messages": {message_id: message}, "currentId": message_id},
    }
    return post(actor, "/api/v1/chats/new", {"chat": chat})["id"]


# Each search makes one item per sample and returns its finder.


def admin_users(ctx) -> Finder:
    names = {ctx.make_user(name=sample).id: sample for sample in SAMPLES}
    return listing(ctx.owner, names, "/api/v1/users/", items="users", **NEWEST_FIRST)


def group_members(ctx) -> Finder:
    members = [ctx.make_user(name=sample) for sample in SAMPLES]
    group_id = make_group(ctx.owner, members)
    names = {member.id: member.name for member in members}
    return listing(ctx.owner, names, f"/api/v1/groups/id/{group_id}/members")


def team_members(ctx) -> Finder:
    members = [ctx.make_user(name=sample) for sample in SAMPLES]
    team_id = create_team(ctx.owner)["id"]
    add_members(ctx.owner, team_id, *members)
    names = {member.id: member.name for member in members}
    return listing(ctx.owner, names, f"/api/v1/teams/id/{team_id}/members")


def workspace_models(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {
            "id": f"wildcard-{tag()}",
            "base_model_id": MOCK_MODEL_ID,
            "name": sample,
            "meta": {},
            "params": {},
            "access_grants": [],
        }
        names[post(ctx.owner, "/api/v1/models/create", form)["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/models/list", **NEWEST_FIRST)


def knowledge_bases(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {"name": sample, "description": ""}
        names[post(ctx.owner, "/api/v1/knowledge/create", form)["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/knowledge/search")


def files_in_a_knowledge_base(owner: Actor) -> tuple[str, dict[str, str]]:
    form = {"name": f"Files {tag()}", "description": ""}
    knowledge_id = post(owner, "/api/v1/knowledge/create", form)["id"]
    names = {}
    with owner.client() as client:
        for sample in SAMPLES:
            # A name starting "C:\" is cut to its last part on upload. Duplicate content is refused.
            file_id = add_text_file(client, knowledge_id, f"doc {sample}.txt", f"{sample} {tag()}")
            names[file_id] = sample
    return knowledge_id, names


def knowledge_files(ctx) -> Finder:
    _, names = files_in_a_knowledge_base(ctx.owner)
    return listing(ctx.owner, names, "/api/v1/knowledge/search/files")


def one_knowledge_bases_files(ctx) -> Finder:
    knowledge_id, names = files_in_a_knowledge_base(ctx.owner)
    return listing(ctx.owner, names, f"/api/v1/knowledge/{knowledge_id}/files")


def skills(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {"id": f"wildcard-{tag()}", "name": sample, "description": "", "content": "x"}
        names[post(ctx.owner, "/api/v1/skills/create", form)["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/skills/list")


def prompts(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {"command": f"w{tag()}", "name": sample, "content": "x"}
        names[post(ctx.owner, "/api/v1/prompts/create", form)["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/prompts/list")


def feedback(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        data = {"rating": 1, "model_id": MOCK_MODEL_ID, "comment": sample}
        names[
            post(ctx.owner, "/api/v1/evaluations/feedback", {"type": "rating", "data": data})["id"]
        ] = sample
    return listing(ctx.owner, names, "/api/v1/evaluations/feedbacks/list")


def notes(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {"title": sample, "data": {"content": {"md": "x"}}}
        names[post(ctx.owner, "/api/v1/notes/create", form)["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/notes/search")


def note_properties(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        form = {
            "title": f"Stage {tag()}",
            "data": {"content": {"md": "x"}},
            "meta": {"properties": {"stage": {"type": "text", "value": sample}}},
        }
        names[post(ctx.owner, "/api/v1/notes/create", form)["id"]] = sample
    by_property = listing(ctx.owner, names, "/api/v1/notes/search")
    return lambda query: by_property(f"[stage:{query}]")


def calendar_events(ctx) -> Finder:
    names = {}
    with ctx.owner.client() as client:
        calendar_id = default_calendar_id(client)
        for sample in SAMPLES:
            created = create_event(
                client, calendar_id, title=sample, start_at=1_900_000_000 * 10**9
            )
            assert created.status_code == 200, created.text
            names[created.json()["id"]] = sample
    return listing(ctx.owner, names, "/api/v1/calendars/events/search")


def tasks(ctx) -> Finder:
    folder_id = post(ctx.owner, "/api/v1/folders/", {"name": f"Tasks {tag()}"})["id"]
    names = {}
    for sample in SAMPLES:
        form = {"folder_id": folder_id, "title": sample}
        names[post(ctx.owner, "/api/v1/tasks/create", form)["id"]] = sample
    return listing(
        ctx.owner, names, "/api/v1/tasks/", items="tasks", query_param="search", folder_id=folder_id
    )


def canvases(ctx) -> Finder:
    names = {create_canvas(ctx.owner, title=sample)["id"]: sample for sample in SAMPLES}
    return listing(ctx.owner, names, "/api/v1/canvases/search")


def artifacts(ctx) -> Finder:
    names = {create_artifact(ctx.owner, title=sample)["id"]: sample for sample in SAMPLES}
    return listing(ctx.owner, names, "/api/v1/artifacts/search")


def automations(ctx) -> Finder:
    with ctx.owner.client() as client:
        names = {
            auto.create(client, auto.form("x", name=sample, is_active=False))["id"]: sample
            for sample in SAMPLES
        }
    return listing(ctx.owner, names, "/api/v1/automations/list")


def archived_chats(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        chat_id = new_chat(ctx.owner, sample)
        post(ctx.owner, f"/api/v1/chats/{chat_id}/archive", {})
        names[chat_id] = sample
    return listing(ctx.owner, names, "/api/v1/chats/archived", items=None)


def shared_chats(ctx) -> Finder:
    names = {}
    for sample in SAMPLES:
        chat_id = new_chat(ctx.owner, sample)
        post(ctx.owner, f"/api/v1/chats/{chat_id}/share", {})
        names[chat_id] = sample
    return listing(ctx.owner, names, "/api/v1/chats/shared", items=None, id_key="chat_id")


def a_users_chats(ctx) -> Finder:
    names = {new_chat(ctx.owner, sample): sample for sample in SAMPLES}
    return listing(ctx.owner, names, f"/api/v1/chats/list/user/{ctx.owner.id}", items=None)


def channel_messages(ctx) -> Finder:
    channel_id = post(ctx.owner, "/api/v1/channels/create", {"name": f"wildcards-{tag()}"})["id"]
    names = {}
    for sample in SAMPLES:
        posted = post(
            ctx.owner, f"/api/v1/channels/{channel_id}/messages/post", {"content": sample}
        )
        names[posted["id"]] = sample
    return tool_listing(ctx, names, "search_channel_messages", "message_id")


def folder_chats(ctx) -> Finder:
    folder_id = post(ctx.owner, "/api/v1/folders/", {"name": f"Chats {tag()}"})["id"]
    names = {}
    for sample in SAMPLES:
        chat_id = new_chat(ctx.owner, sample)
        post(ctx.owner, f"/api/v1/chats/{chat_id}/folder", {"folder_id": folder_id})
        names[chat_id] = sample
    return listing(
        ctx.owner,
        names,
        f"/api/v1/folders/{folder_id}/shared/chats",
        items="chats",
        query_param="search",
        workspace="true",
    )


def search_chats_tool(ctx) -> Finder:
    names = {new_chat(ctx.owner, f"chat {tag()}", sample): sample for sample in SAMPLES}
    return tool_listing(ctx, names, "search_chats", "id", count=20)


@pytest.fixture
def search_context(admin, preserve, make_user, upstream):
    """A fresh admin with every searchable feature switched on."""
    preserve("admin_config")
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        switched = {**config, **dict.fromkeys(FEATURES, True)}
        saved = client.post("/api/v1/auths/admin/config", json=switched)
    assert saved.status_code == 200, saved.text
    return SimpleNamespace(owner=make_user("admin"), make_user=make_user, upstream=upstream)


def mismatches(find: Finder, queries: list[str]) -> list[str]:
    wrong = []
    for query in queries:
        found, expected = find(query), holding(query)
        if found != expected:
            wrong.append(f"{query!r} listed {sorted(found)}, expected {sorted(expected)}")
    return wrong


# ---------------------------------------------------------------- narrow


def test_the_reference_chats_picker_takes_wildcards_literally(make_user):
    owner = make_user()
    titles = {new_chat(owner, sample): sample for sample in SAMPLES}
    messages = {new_chat(owner, f"chat {tag()}", sample): sample for sample in SAMPLES}

    def picked(query: str) -> list[str]:
        return [chat["id"] for chat in get(owner, "/api/v1/chats/search", text=query)]

    for query in WILDCARDS:
        found = picked(query)
        by_title = {titles[chat_id] for chat_id in found if chat_id in titles}
        by_message = {messages[chat_id] for chat_id in found if chat_id in messages}
        assert by_title == holding(query), f"{query!r} matched these titles: {sorted(by_title)}"
        assert by_message == holding(query), (
            f"{query!r} matched these messages: {sorted(by_message)}"
        )

    # An exact phrase ranks first, then a chat holding every word of the query.
    ranked = [titles[chat_id] for chat_id in picked("file_name") if chat_id in titles]
    assert ranked == ["file_name notes", "fileXname notes"], f"'file_name' ranked {ranked}"
    plain = [titles[chat_id] for chat_id in picked("PLAIN alpha") if chat_id in titles]
    assert plain == ["Plain Alpha"], f"'PLAIN alpha' found {plain}"


# ---------------------------------------------------------------- broad


@pytest.mark.parametrize(
    ("seed", "queries"),
    [
        pytest.param(admin_users, LITERAL_QUERIES, id="admin-users"),
        pytest.param(group_members, LITERAL_QUERIES, id="group-members"),
        pytest.param(team_members, LITERAL_QUERIES, id="team-members"),
        pytest.param(workspace_models, LITERAL_QUERIES, id="workspace-models"),
        pytest.param(knowledge_bases, LITERAL_QUERIES, id="knowledge"),
        pytest.param(knowledge_files, LITERAL_QUERIES, id="knowledge-files"),
        pytest.param(one_knowledge_bases_files, LITERAL_QUERIES, id="knowledge-base-files"),
        pytest.param(skills, LITERAL_QUERIES, id="skills"),
        pytest.param(prompts, LITERAL_QUERIES, id="prompts"),
        pytest.param(feedback, LITERAL_QUERIES, id="feedback"),
        pytest.param(notes, LITERAL_QUERIES, id="notes"),
        pytest.param(note_properties, LITERAL_QUERIES, id="note-properties"),
        pytest.param(calendar_events, LITERAL_QUERIES, id="calendar"),
        pytest.param(tasks, LITERAL_QUERIES, id="tasks"),
        pytest.param(canvases, LITERAL_QUERIES, id="canvases"),
        pytest.param(artifacts, LITERAL_QUERIES, id="artifacts"),
        # A bare '_' also matches the stored settings the search reads (model_id).
        pytest.param(automations, LITERAL_QUERIES[1:], id="automations"),
        pytest.param(archived_chats, LITERAL_QUERIES, id="archived-chats"),
        pytest.param(shared_chats, LITERAL_QUERIES, id="shared-chats"),
        pytest.param(a_users_chats, LITERAL_QUERIES, id="admin-user-chats"),
        pytest.param(channel_messages, LITERAL_QUERIES, id="channel-messages-tool"),
        # These also find a chat holding every word of the query, so only the wildcards alone.
        pytest.param(folder_chats, WILDCARDS, id="folder-chats"),
        pytest.param(search_chats_tool, WILDCARDS, id="search-chats-tool"),
    ],
)
def test_a_search_takes_wildcards_literally(search_context, seed, queries):
    find = seed(search_context)

    wrong = mismatches(find, queries)
    plain_wrong = mismatches(find, PLAIN_QUERIES)

    assert not wrong, "the search took _, % or \\ as a wildcard: " + "; ".join(wrong)
    assert not plain_wrong, "a plain word search went wrong: " + "; ".join(plain_wrong)
