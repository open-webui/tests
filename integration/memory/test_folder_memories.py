"""Journey: folder memories shared with the folder and Folder only isolation.

Open WebUI 0.14.0 adds project memories scoped to a folder, and 0.14.1 (928f9853c, #36471) makes
them belong to the folder. A memory created with a `folder_id` (through the API or by the model's
memory tools inside a folder chat) is listed with that folder together with who added it, while
Settings > Personalization lists only the person's own account memories, which stay private.
Everyone who can open a shared folder sees its memories and gets them in their chats there, only
those who can edit the folder may add, change or delete them, and a stranger without folder access
can neither list nor attach one. The model's listing, its search and the recalled context name who
added each folder memory. Clear memory in Settings > Personalization deletes only the person's
account memories: what they added to a folder stays with the folder, for its chats too.

In default mode a chat inside a folder recalls both the user's account memories (`[User Memory]`)
and that folder's memories (`[Folder Memory]`) while leaving out every other folder's memories. A
chat outside any folder never recalls folder-scoped memories. When a folder is set to Folder only
(`data.memory == "folder"`), chats in that folder recall and query only that folder's memories and
keep `search_chats` and `view_chat` within that folder, while chats outside that folder cannot
search or view past chats inside it. Deleting a folder removes its and its subfolders' memories,
whoever added them, while leaving account memories and other folders untouched; an admin, who may
change any folder memory, finds none of them left.

Discriminates: on dev c4588285f seven tests pass and
`test_shared_folder_only_isolates_collaborators_past_chats_outside_the_folder` fails because
`get_chat_search_condition` filters `Folder.user_id == user.id`, letting a collaborator's chat in a
shared Folder only folder leak into global `search_chats` and `view_chat` (removing that owner
filter in a backend copy turns all eight green). On dev ee4b7d5e0, in a backend copy: listing
`Memories.get_memories_by_user_id` in `routers/memories.py:get_memories` turned the lifecycle,
shared-folder and folder-deletion tests red; passing `folder_id=None` to `apply_memory_operations`
in `apply_memory_updates` turned the lifecycle test red; limiting the folder condition in
`Memories.get_chat_memories` to the user's own memories and dropping the write check in
`add_memory` each turned the shared-folder test red; letting only the author change a folder
memory in `get_writable_memory` turned the shared-folder and folder-deletion tests red; and
skipping `Memories.delete_memories_by_folder_ids` in `routers/folders.py:delete_folder_by_id`
turned only the folder-deletion test red. All three fail on 928f9853c^, before the change. On dev
c4588285f, dropping the folder condition in `Memories.get_chat_memories` turned the
default-folder, outside-folders and Folder only memory tests red; ignoring `folder_only` there
turned only the Folder only memory test red while default-folder and outside-folders stayed green;
and returning `None` from `get_chat_search_condition` turned the past-chat isolation tests red.
The Clear memory test passes on dev d1afcc925 and fails on 928f9853c^ (Clear memory deletes the
folder memories the person added) and in a dev backend copy whose Clear memory drops the person's
whole memory vector collection (the folder's Context memory is no longer recalled). Dropping
`added_by` from the `search_memories` tool turns the shared-folder test red.
The `/api/v1/memories/query` Folder only checks (fix 47763d8010, #37224) pass on dev 6d6b9a4720
and fail on 47763d8010^ (querying a Folder only folder returns personal memories, including when
the folder has no folder memories of its own).
"""

from __future__ import annotations

import json
import uuid

import pytest

from harness import upstream as reply
from harness.actors import Actor
from harness.chat import ask
from harness.tool_calls import run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _create_folder(
    actor: Actor,
    name: str | None = None,
    *,
    parent_id: str | None = None,
    data: dict | None = None,
) -> str:
    payload: dict = {"name": name or f"folder-{uuid.uuid4().hex[:8]}"}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    if data is not None:
        payload["data"] = data
    with actor.client() as client:
        created = client.post("/api/v1/folders/", json=payload)
    assert created.status_code == 200, f"creating folder failed: {created.text}"
    return created.json()["id"]


def _set_folder_memory_mode(actor: Actor, folder_id: str, mode: str | None) -> None:
    with actor.client() as client:
        updated = client.post(
            f"/api/v1/folders/{folder_id}/update",
            json={"data": {"memory": mode}},
        )
    assert updated.status_code == 200, f"updating folder memory mode failed: {updated.text}"


def _share_folder(
    owner: Actor,
    folder_id: str,
    *,
    writers: tuple[Actor, ...] = (),
    readers: tuple[Actor, ...] = (),
) -> None:
    grants = [
        {"principal_type": "user", "principal_id": member.id, "permission": "read"}
        for member in (*writers, *readers)
    ]
    grants += [
        {"principal_type": "user", "principal_id": member.id, "permission": "write"}
        for member in writers
    ]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={"access_grants": grants},
        )
    assert shared.status_code == 200, f"sharing folder failed: {shared.text}"


def _add_memory(
    actor: Actor,
    content: str,
    *,
    memory_type: str = "user",
    path: str | None = None,
    folder_id: str | None = None,
) -> dict:
    payload: dict = {"content": content, "type": memory_type}
    if path is not None:
        payload["path"] = path
    if folder_id is not None:
        payload["folder_id"] = folder_id
    with actor.client() as client:
        added = client.post("/api/v1/memories/add", json=payload)
    assert added.status_code == 200, f"adding memory failed: {added.text}"
    return added.json()


def _list_memories(actor: Actor, folder_id: str | None = None) -> list[dict]:
    """The account memories Settings > Personalization lists, or with `folder_id` the folder's."""
    params = {"folder_id": folder_id} if folder_id is not None else None
    with actor.client() as client:
        listed = client.get("/api/v1/memories/", params=params)
    assert listed.status_code == 200, f"listing memories failed: {listed.text}"
    return listed.json()


def _authors(memories: list[dict]) -> dict[str, str | None]:
    """Each memory's content and the name of who added it, as a folder's memory list shows them."""
    return {mem["content"]: (mem.get("user") or {}).get("name") for mem in memories}


def _attributed(recalled: str, content: str, author: Actor) -> bool:
    return any(content in line and author.name in line for line in recalled.splitlines())


def _still_stored(admin: Actor, memory: dict) -> bool:
    """An admin may change any folder memory, so one a deleted folder left behind still answers."""
    with admin.client() as client:
        probe = client.post(
            f"/api/v1/memories/{memory['id']}/update", json={"content": memory["content"]}
        )
    assert probe.status_code in (200, 404), f"probing memory {memory['id']} failed: {probe.text}"
    return probe.status_code == 200


def _chat_request_for(
    actor: Actor,
    upstream,
    prompt: str,
    *,
    folder_id: str | None = None,
    features: dict | None = None,
) -> tuple[str, dict]:
    """Send one chat turn and return `(chat_id, first provider request body)`."""
    tagged = f"{prompt} ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(tagged)
    upstream.queue(reply.text("noted", match=answering))
    extra: dict = {}
    if folder_id is not None:
        extra["folder_id"] = folder_id
    if features is not None:
        extra["features"] = features
    with actor.client() as client:
        turn, _ = ask(client, tagged, **extra)
    requests = [body for body in upstream.chat_requests() if answering(body)]
    assert requests, f"provider never saw {tagged!r}"
    return turn.chat_id, requests[0]


def _recalled_context(provider_body: dict) -> str:
    """The recalled memory text handed to the model (preloaded recall tool or prompt)."""
    recalled = "\n".join(reply.context_results(provider_body, "recall_memories"))
    if recalled:
        return recalled
    return "\n".join(str(msg.get("content") or "") for msg in provider_body.get("messages") or [])


def _call_tool_in_chat(
    actor: Actor,
    upstream,
    tool_name: str,
    arguments: dict,
    *,
    folder_id: str | None = None,
    features: dict | None = None,
):
    extra: dict = {}
    if folder_id is not None:
        extra["folder_id"] = folder_id
    if features is not None:
        extra["features"] = features
    with actor.client() as client:
        raw = run_tool(client, upstream, tool_name, arguments, **extra)
    return json.loads(raw)


def test_folder_memory_lifecycle_and_model_writes_scope_to_the_chat_folder(make_user, upstream):
    account = make_user()
    folder_id = _create_folder(account, "alpha-project")

    global_mem = _add_memory(account, "prefers concise answers")
    folder_mem = _add_memory(
        account,
        "uses postgres 16 for alpha",
        path="project/database",
        folder_id=folder_id,
    )
    assert global_mem["folder_id"] is None
    assert folder_mem["folder_id"] == folder_id

    account_listed = _list_memories(account)
    assert [mem["id"] for mem in account_listed] == [global_mem["id"]], (
        f"Settings > Personalization did not list exactly the account memory: {account_listed}"
    )
    folder_listed = {mem["id"]: mem for mem in _list_memories(account, folder_id)}
    assert list(folder_listed) == [folder_mem["id"]], (
        f"the folder did not list exactly its own memory: {folder_listed}"
    )
    assert folder_listed[folder_mem["id"]]["folder_id"] == folder_id
    assert folder_listed[folder_mem["id"]]["path"] == "project/database"
    assert _authors(list(folder_listed.values())) == {"uses postgres 16 for alpha": account.name}, (
        f"the folder's memory list did not show who added the memory: {folder_listed}"
    )

    with account.client() as client:
        updated = client.post(
            f"/api/v1/memories/{folder_mem['id']}/update",
            json={"content": "uses postgres 17 for alpha"},
        )
    assert updated.status_code == 200, updated.text
    assert updated.json()["content"] == "uses postgres 17 for alpha"
    assert updated.json()["folder_id"] == folder_id

    # Model writes inside a folder chat must scope new memories to that folder.
    folder_write = _call_tool_in_chat(
        account,
        upstream,
        "update_memory",
        {
            "operations": [
                {
                    "action": "add",
                    "content": "alpha runs pytest with uv",
                    "type": "user",
                    "path": "project/tests",
                },
                {
                    "action": "add",
                    "content": "alpha deploys on fridays",
                    "type": "context",
                    "path": "project/deploy",
                },
            ]
        },
        folder_id=folder_id,
        features={"memory": True},
    )
    assert [op["status"] for op in folder_write] == ["created", "created"], (
        f"update_memory inside a folder chat failed: {folder_write}"
    )
    global_write = _call_tool_in_chat(
        account,
        upstream,
        "update_memory",
        {
            "operations": [
                {
                    "action": "add",
                    "content": "global note from outside folder",
                    "type": "user",
                }
            ]
        },
        features={"memory": True},
    )
    assert [op["status"] for op in global_write] == ["created"], (
        f"update_memory outside a folder failed: {global_write}"
    )

    in_folder = {mem["content"]: mem["folder_id"] for mem in _list_memories(account, folder_id)}
    assert in_folder == {
        "uses postgres 17 for alpha": folder_id,
        "alpha runs pytest with uv": folder_id,
        "alpha deploys on fridays": folder_id,
    }, f"update_memory inside a folder chat did not save to the folder: {in_folder}"
    in_account = {mem["content"]: mem["folder_id"] for mem in _list_memories(account)}
    assert in_account == {
        "prefers concise answers": None,
        "global note from outside folder": None,
    }, f"update_memory outside a folder did not save exactly an account memory: {in_account}"

    with account.client() as client:
        deleted = client.delete(f"/api/v1/memories/{folder_mem['id']}")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json() is True
    assert folder_mem["id"] not in {mem["id"] for mem in _list_memories(account, folder_id)}

    _, provider_body = _chat_request_for(
        account,
        upstream,
        "what database does alpha use?",
        folder_id=folder_id,
        features={"memory": True},
    )
    recalled = _recalled_context(provider_body)
    assert "uses postgres 17 for alpha" not in recalled, (
        f"deleted folder memory was still recalled: {recalled}"
    )
    assert "alpha runs pytest with uv" in recalled


def test_shared_folder_memories_reach_every_member_while_account_memories_stay_private(
    make_user, upstream
):
    owner, writer, reader, stranger = make_user(), make_user(), make_user(), make_user()
    folder_id = _create_folder(owner, "shared-project")
    _share_folder(owner, folder_id, writers=(writer,), readers=(reader,))

    with stranger.client() as client:
        refused_stranger = client.post(
            "/api/v1/memories/add",
            json={"content": "stranger injection", "type": "user", "folder_id": folder_id},
        )
        refused_missing = client.post(
            "/api/v1/memories/add",
            json={"content": "ghost folder", "type": "user", "folder_id": str(uuid.uuid4())},
        )
        refused_listing = client.get("/api/v1/memories/", params={"folder_id": folder_id})
    assert refused_stranger.status_code == 403, (
        f"stranger without folder access could add a folder memory: {refused_stranger.status_code}"
    )
    assert refused_missing.status_code == 404, (
        f"unknown folder_id did not answer 404: {refused_missing.status_code}"
    )
    assert refused_listing.status_code == 403, (
        f"stranger without folder access could list the folder's memories: {refused_listing.text}"
    )
    with reader.client() as client:
        refused_reader = client.post(
            "/api/v1/memories/add",
            json={"content": "reader addition", "type": "user", "folder_id": folder_id},
        )
    assert refused_reader.status_code == 403, (
        f"a member who can only open the folder could add a folder memory: {refused_reader.text}"
    )
    assert _list_memories(stranger) == [] and _list_memories(reader) == []

    owner_private = "owner private preference for shared project"
    writer_private = "writer private preference for shared project"
    owner_note = "owner convention for shared project"
    writer_note = "writer convention for shared project"
    owner_private_mem = _add_memory(owner, owner_private)
    writer_private_mem = _add_memory(writer, writer_private)
    owner_mem = _add_memory(owner, owner_note, folder_id=folder_id)
    writer_mem = _add_memory(writer, writer_note, folder_id=folder_id)

    # Settings > Personalization lists only each person's own account memories.
    assert [mem["content"] for mem in _list_memories(owner)] == [owner_private]
    assert [mem["content"] for mem in _list_memories(writer)] == [writer_private]
    assert _list_memories(reader) == []

    # Everyone who can open the folder sees all its memories and who added each one.
    for member in (owner, writer, reader):
        shown = _authors(_list_memories(member, folder_id))
        assert shown == {owner_note: owner.name, writer_note: writer.name}, (
            f"a folder member did not see every folder memory with who added it: {shown}"
        )

    # Nobody changes another person's account memory, and a reader changes no folder memory.
    for actor, target_id in (
        (writer, owner_private_mem["id"]),
        (owner, writer_private_mem["id"]),
        (reader, owner_mem["id"]),
        (reader, writer_mem["id"]),
    ):
        with actor.client() as client:
            edit = client.post(f"/api/v1/memories/{target_id}/update", json={"content": "tampered"})
            remove = client.delete(f"/api/v1/memories/{target_id}")
        assert edit.status_code == 404, f"memory update was not refused: {edit.text}"
        assert remove.status_code == 200 and remove.json() is False, (
            f"memory delete was not refused: {remove.text}"
        )
    assert [mem["content"] for mem in _list_memories(owner)] == [owner_private]
    assert [mem["content"] for mem in _list_memories(writer)] == [writer_private]
    assert set(_authors(_list_memories(reader, folder_id))) == {owner_note, writer_note}

    # Each member's chat in the folder recalls every folder memory with who added it, and only
    # their own account memories.
    for member, own_private, other_private in (
        (writer, writer_private, owner_private),
        (owner, owner_private, writer_private),
    ):
        _, body = _chat_request_for(
            member,
            upstream,
            "what are our project conventions?",
            folder_id=folder_id,
            features={"memory": True},
        )
        recalled = _recalled_context(body)
        assert "[Folder Memory]" in recalled, f"no folder memories recalled: {recalled}"
        assert _attributed(recalled, owner_note, owner) and _attributed(
            recalled, writer_note, writer
        ), f"a member's chat did not recall every folder memory with who added it: {recalled}"
        assert "[User Memory]" in recalled and own_private in recalled, (
            f"a member's chat missed their own account memory: {recalled}"
        )
        assert other_private not in str(body), (
            f"another member's account memory leaked into the chat: {recalled}"
        )

    writer_listed = _call_tool_in_chat(
        writer,
        upstream,
        "list_memories",
        {},
        folder_id=folder_id,
        features={"memory": True},
    )
    listed_contents = {entry["content"] for entry in writer_listed}
    assert listed_contents == {writer_private, owner_note, writer_note}, (
        f"list_memories in the shared folder saw wrong entries: {writer_listed}"
    )
    for entry in writer_listed:
        author = {owner_note: owner, writer_note: writer}.get(entry["content"])
        assert author is None or author.name in json.dumps(entry), (
            f"list_memories did not say who added a folder memory: {entry}"
        )
    writer_found = _call_tool_in_chat(
        writer,
        upstream,
        "search_memories",
        {"query": "project"},
        folder_id=folder_id,
        features={"memory": True},
    )
    assert {entry["content"] for entry in writer_found} == {
        writer_private,
        owner_note,
        writer_note,
    }, f"search_memories in the shared folder found wrong entries: {writer_found}"
    for entry in writer_found:
        author = {owner_note: owner, writer_note: writer}.get(entry["content"])
        assert author is None or author.name in json.dumps(entry), (
            f"search_memories did not say who added a folder memory: {entry}"
        )

    # Anyone who can edit the folder changes or deletes any of its memories.
    revised_note = "owner convention for shared project, revised by the writer"
    with writer.client() as client:
        edited = client.post(
            f"/api/v1/memories/{owner_mem['id']}/update", json={"content": revised_note}
        )
    assert edited.status_code == 200, (
        f"a folder editor could not change a folder memory someone else added: {edited.text}"
    )
    with owner.client() as client:
        removed = client.delete(f"/api/v1/memories/{writer_mem['id']}")
    assert removed.status_code == 200 and removed.json() is True, (
        f"the folder owner could not delete a folder memory a member added: {removed.text}"
    )
    shown = _authors(_list_memories(reader, folder_id))
    assert shown == {revised_note: owner.name}, (
        f"folder members did not see the edit and the deletion: {shown}"
    )


def _clear_memory(actor: Actor) -> None:
    """Settings > Personalization > Clear memory."""
    with actor.client() as client:
        cleared = client.delete("/api/v1/memories/delete/user")
    assert cleared.status_code == 200 and cleared.json() is True, (
        f"Clear memory failed: {cleared.text}"
    )


def test_clear_memory_keeps_what_each_person_added_to_a_shared_folder(make_user, upstream):
    owner, writer = make_user(), make_user()
    folder_id = _create_folder(owner, "cleared-project")
    _share_folder(owner, folder_id, writers=(writer,))

    owner_private = "owner prefers short meetings"
    writer_private = "writer prefers long walks"
    owner_fact = "the project ships its builds from a monorepo"
    writer_fact = "the project reviews every change in pairs"
    # A Context memory without a path reaches a chat only through the search by meaning.
    writer_context = "the staging cluster sits in the north datacenter"
    _add_memory(owner, owner_private)
    _add_memory(writer, writer_private)
    _add_memory(owner, owner_fact, folder_id=folder_id)
    _add_memory(writer, writer_fact, folder_id=folder_id)
    _add_memory(writer, writer_context, memory_type="context", folder_id=folder_id)
    folder_memories = {
        owner_fact: owner.name,
        writer_fact: writer.name,
        writer_context: writer.name,
    }

    def folder_chat_recall(member: Actor) -> tuple[str, dict]:
        _, body = _chat_request_for(
            member,
            upstream,
            "where does our staging run?",
            folder_id=folder_id,
            features={"memory": True},
        )
        return _recalled_context(body), body

    _clear_memory(writer)
    recalled, body = folder_chat_recall(writer)
    for content in (writer_fact, writer_context):
        assert content in recalled, (
            f"Clear memory took {content!r} out of the folder's chats: {recalled}"
        )
    assert writer_private not in str(body), f"a cleared account memory was recalled: {recalled}"
    assert _list_memories(writer) == [], "Clear memory left account memories behind"
    assert [mem["content"] for mem in _list_memories(owner)] == [owner_private], (
        "one person's Clear memory touched another person's account memories"
    )

    _clear_memory(owner)
    assert _list_memories(owner) == [], "Clear memory left account memories behind"
    for member in (owner, writer):
        shown = _authors(_list_memories(member, folder_id))
        assert shown == folder_memories, (
            f"Clear memory took memories out of the shared folder: {shown}"
        )
    recalled, body = folder_chat_recall(owner)
    for content, author in (
        (owner_fact, owner),
        (writer_fact, writer),
        (writer_context, writer),
    ):
        assert _attributed(recalled, content, author), (
            f"after Clear memory a folder chat lost {content!r} or who added it: {recalled}"
        )
    for cleared in (owner_private, writer_private):
        assert cleared not in str(body), f"a cleared account memory was recalled: {recalled}"

    _, outside_body = _chat_request_for(
        writer, upstream, "what do you remember about me?", features={"memory": True}
    )
    for content in (writer_private, owner_fact, writer_fact, writer_context):
        assert content not in str(outside_body), (
            f"a chat outside the folder recalled {content!r} after Clear memory"
        )


def test_default_folder_chat_recalls_account_and_folder_memories_but_not_other_folders(
    make_user, upstream
):
    account = make_user()
    folder_a = _create_folder(account, "project-alpha")
    folder_b = _create_folder(account, "project-beta")

    global_user = "account preference uses metric units"
    global_ctx = "account architecture note about gateways"
    alpha_user = "alpha uses ruff for linting"
    alpha_ctx = "alpha architecture note about billing"
    beta_user = "beta uses black for formatting"
    beta_ctx = "beta architecture note about shipping"

    _add_memory(account, global_user, memory_type="user")
    _add_memory(account, global_ctx, memory_type="context", path="architecture/global")
    _add_memory(account, alpha_user, memory_type="user", folder_id=folder_a)
    _add_memory(
        account, alpha_ctx, memory_type="context", path="architecture/alpha", folder_id=folder_a
    )
    _add_memory(account, beta_user, memory_type="user", folder_id=folder_b)
    _add_memory(
        account, beta_ctx, memory_type="context", path="architecture/beta", folder_id=folder_b
    )

    _, provider_body = _chat_request_for(
        account,
        upstream,
        "check our architecture notes and preferences",
        folder_id=folder_a,
        features={"memory": True},
    )
    recalled = _recalled_context(provider_body)
    assert "[User Memory]" in recalled and global_user in recalled, (
        f"default folder chat missed account memory: {recalled}"
    )
    assert "[Folder Memory]" in recalled and alpha_user in recalled, (
        f"default folder chat missed Folder Memory section: {recalled}"
    )
    assert global_ctx in recalled and alpha_ctx in recalled, (
        f"default folder chat missed context memories: {recalled}"
    )
    assert beta_user not in str(provider_body) and beta_ctx not in str(provider_body), (
        f"folder B memory leaked into folder A chat: {recalled}"
    )

    listed = _call_tool_in_chat(
        account,
        upstream,
        "list_memories",
        {},
        folder_id=folder_a,
        features={"memory": True},
    )
    listed_contents = {entry["content"] for entry in listed}
    assert listed_contents == {global_user, global_ctx, alpha_user, alpha_ctx}, (
        f"list_memories in default folder A returned unexpected rows: {listed_contents}"
    )

    searched = _call_tool_in_chat(
        account,
        upstream,
        "search_memories",
        {"query": "architecture"},
        folder_id=folder_a,
        features={"memory": True},
    )
    assert {entry["content"] for entry in searched} == {global_ctx, alpha_ctx}, (
        f"search_memories in default folder A leaked folder B: {searched}"
    )

    read_path = _call_tool_in_chat(
        account,
        upstream,
        "read_memory_path",
        {"path": "architecture"},
        folder_id=folder_a,
        features={"memory": True},
    )
    assert {entry["content"] for entry in read_path["memories"]} == {global_ctx, alpha_ctx}, (
        f"read_memory_path in default folder A leaked folder B: {read_path}"
    )


def test_chat_outside_folders_never_recalls_folder_memories(make_user, upstream):
    account = make_user()
    folder_a = _create_folder(account, "isolated-project")

    global_user = "global preference likes dark mode"
    folder_user = "project secret token prefix is proj_x"
    folder_ctx = "project handbook notes for deployment"

    _add_memory(account, global_user, memory_type="user")
    _add_memory(account, folder_user, memory_type="user", folder_id=folder_a)
    _add_memory(
        account, folder_ctx, memory_type="context", path="handbook/deploy", folder_id=folder_a
    )

    _, provider_body = _chat_request_for(
        account,
        upstream,
        "check my handbook notes and preferences",
        features={"memory": True},
    )
    recalled = _recalled_context(provider_body)
    assert "[User Memory]" in recalled and global_user in recalled
    assert "[Folder Memory]" not in recalled, (
        f"chat outside folders got a Folder Memory section: {recalled}"
    )
    assert folder_user not in str(provider_body) and folder_ctx not in str(provider_body), (
        f"folder memory leaked into a chat outside folders: {recalled}"
    )

    listed = _call_tool_in_chat(
        account,
        upstream,
        "list_memories",
        {},
        features={"memory": True},
    )
    assert [entry["content"] for entry in listed] == [global_user], (
        f"list_memories outside folders included folder memories: {listed}"
    )


def test_folder_only_mode_isolates_memory_recall_and_memory_tools_to_the_folder(
    make_user, upstream
):
    account = make_user()
    folder_only = _create_folder(account, "client-vault", data={"memory": "folder"})
    other_folder = _create_folder(account, "other-client")

    global_user = "account preference speaks german at home"
    global_ctx = "account spec note about global logging"
    vault_user = "vault project uses strict audit mode"
    vault_ctx = "vault spec note about key rotation"
    other_user = "other project uses relaxed mode"
    other_ctx = "other spec note about caching"

    global_user_mem = _add_memory(account, global_user, memory_type="user")
    global_ctx_mem = _add_memory(account, global_ctx, memory_type="context", path="specs/global")
    vault_user_mem = _add_memory(account, vault_user, memory_type="user", folder_id=folder_only)
    vault_ctx_mem = _add_memory(
        account, vault_ctx, memory_type="context", path="specs/vault", folder_id=folder_only
    )
    other_user_mem = _add_memory(account, other_user, memory_type="user", folder_id=other_folder)
    other_ctx_mem = _add_memory(
        account, other_ctx, memory_type="context", path="specs/other", folder_id=other_folder
    )
    global_ids = {global_user_mem["id"], global_ctx_mem["id"]}
    vault_ids = {vault_user_mem["id"], vault_ctx_mem["id"]}
    other_ids = {other_user_mem["id"], other_ctx_mem["id"]}

    _, provider_body = _chat_request_for(
        account,
        upstream,
        "review our specs and audit rules",
        folder_id=folder_only,
        features={"memory": True},
    )
    recalled = _recalled_context(provider_body)
    assert "[Folder Memory]" in recalled and vault_user in recalled, (
        f"Folder only chat missed its own Folder Memory: {recalled}"
    )
    assert vault_ctx in recalled, f"Folder only chat missed its own context memory: {recalled}"
    assert "[User Memory]" not in recalled, (
        f"Folder only chat still included [User Memory]: {recalled}"
    )
    for forbidden in (global_user, global_ctx, other_user, other_ctx):
        assert forbidden not in str(provider_body), (
            f"Folder only chat leaked {forbidden!r}: {recalled}"
        )

    listed = _call_tool_in_chat(
        account,
        upstream,
        "list_memories",
        {},
        folder_id=folder_only,
        features={"memory": True},
    )
    assert {entry["content"] for entry in listed} == {vault_user, vault_ctx}, (
        f"list_memories in Folder only chat saw outside memories: {listed}"
    )

    searched = _call_tool_in_chat(
        account,
        upstream,
        "search_memories",
        {"query": "spec"},
        folder_id=folder_only,
        features={"memory": True},
    )
    assert {entry["content"] for entry in searched} == {vault_ctx}, (
        f"search_memories in Folder only chat leaked outside memories: {searched}"
    )

    paths = _call_tool_in_chat(
        account,
        upstream,
        "list_memory_paths",
        {},
        folder_id=folder_only,
        features={"memory": True},
    )
    assert [group["path"] for group in paths["paths"] if group["path"]] == ["specs/vault"], (
        f"list_memory_paths in Folder only chat leaked outside paths: {paths}"
    )

    # /api/v1/memories/query for a Folder only folder returns only its memories, and 404 when empty.
    empty_folder_only = _create_folder(account, "empty-vault", data={"memory": "folder"})
    with account.client() as client:
        queried_vault = client.post(
            "/api/v1/memories/query",
            json={"content": "german logging spec", "k": 10, "folder_id": folder_only},
        )
        queried_empty = client.post(
            "/api/v1/memories/query",
            json={"content": "german", "k": 5, "folder_id": empty_folder_only},
        )
    assert queried_vault.status_code == 200, queried_vault.text
    queried_vault_ids = set((queried_vault.json().get("ids") or [[]])[0])
    assert queried_vault_ids and queried_vault_ids <= vault_ids, (
        f"/memories/query on a Folder only folder leaked outside memories (#37224): "
        f"{queried_vault.json()}"
    )
    assert queried_empty.status_code == 404, (
        f"/memories/query on an empty Folder only folder returned {queried_empty.status_code} "
        f"instead of 404 (#37224): {queried_empty.text}"
    )

    # Follow-up turn on a saved Folder only chat without `folder_id` in the payload still resolves
    # the folder from the saved chat and keeps account memories out.
    follow_prompt = f"check stored memories again ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(follow_prompt)
    upstream.queue(
        reply.tool_call("list_memories", {}, match=answering),
        reply.text("done", match=answering),
    )
    with account.client() as client:
        turn, _ = ask(
            client,
            f"start isolated thread ({uuid.uuid4().hex[:8]})",
            folder_id=folder_only,
            features={"memory": True},
        )
        ask(
            client,
            follow_prompt,
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
            features={"memory": True},
        )
    follow_requests = [body for body in upstream.chat_requests() if answering(body)]
    assert follow_requests, "provider never saw follow-up turn"
    follow_tool_results = [
        entry["content"] for entry in follow_requests[-1]["messages"] if entry["role"] == "tool"
    ]
    assert follow_tool_results, "list_memories never ran on the follow-up turn"
    follow_listed = json.loads(follow_tool_results[-1])
    assert {entry["content"] for entry in follow_listed} == {vault_user, vault_ctx}, (
        f"follow-up turn on saved Folder only chat leaked outside memories: {follow_listed}"
    )

    # Switching back to Default restores account memories alongside folder memories.
    _set_folder_memory_mode(account, folder_only, None)
    _set_folder_memory_mode(account, empty_folder_only, None)
    with account.client() as client:
        restored_query = client.post(
            "/api/v1/memories/query",
            json={"content": "german logging spec", "k": 10, "folder_id": folder_only},
        )
        empty_default_query = client.post(
            "/api/v1/memories/query",
            json={"content": "german", "k": 5, "folder_id": empty_folder_only},
        )
    assert restored_query.status_code == 200, restored_query.text
    restored_ids = set((restored_query.json().get("ids") or [[]])[0])
    assert restored_ids & global_ids, (
        f"/memories/query after switching back to Default missed account memories: "
        f"{restored_query.json()}"
    )
    assert not (restored_ids & other_ids), (
        f"/memories/query after switching back to Default leaked another folder: "
        f"{restored_query.json()}"
    )
    assert empty_default_query.status_code == 200, empty_default_query.text
    empty_default_ids = set((empty_default_query.json().get("ids") or [[]])[0])
    assert empty_default_ids & global_ids, (
        f"/memories/query on an empty Default folder missed account memories: "
        f"{empty_default_query.json()}"
    )
    _, restored_body = _chat_request_for(
        account,
        upstream,
        "review our specs and audit rules again",
        folder_id=folder_only,
        features={"memory": True},
    )
    restored_recall = _recalled_context(restored_body)
    assert "[User Memory]" in restored_recall and global_user in restored_recall, (
        f"switching folder back to Default did not restore account memories: {restored_recall}"
    )
    assert "[Folder Memory]" in restored_recall and vault_user in restored_recall


def test_folder_only_mode_isolates_past_chat_search_and_view_in_both_directions(
    make_user, upstream
):
    account = make_user()
    isolated_a = _create_folder(account, "isolated-a", data={"memory": "folder"})
    isolated_b = _create_folder(account, "isolated-b", data={"memory": "folder"})
    default_folder = _create_folder(account, "default-work")

    needle = f"cobalt-{uuid.uuid4().hex[:8]}"
    global_chat_id, _ = _chat_request_for(account, upstream, f"global discussion on {needle}")
    default_chat_id, _ = _chat_request_for(
        account, upstream, f"default folder discussion on {needle}", folder_id=default_folder
    )
    isolated_a_chat_id, _ = _chat_request_for(
        account, upstream, f"isolated A discussion on {needle}", folder_id=isolated_a
    )
    isolated_b_chat_id, _ = _chat_request_for(
        account, upstream, f"isolated B discussion on {needle}", folder_id=isolated_b
    )

    # Inside Folder only A: only A's past chats are searchable or viewable.
    found_in_a = _call_tool_in_chat(
        account, upstream, "search_chats", {"query": needle}, folder_id=isolated_a
    )
    assert [chat["id"] for chat in found_in_a] == [isolated_a_chat_id], (
        f"search_chats inside Folder only A saw outside chats: {found_in_a}"
    )

    viewed_own_a = _call_tool_in_chat(
        account, upstream, "view_chat", {"chat_id": isolated_a_chat_id}, folder_id=isolated_a
    )
    assert viewed_own_a.get("id") == isolated_a_chat_id, (
        f"view_chat inside Folder only A could not read its own folder's chat: {viewed_own_a}"
    )
    for blocked_id in (global_chat_id, default_chat_id, isolated_b_chat_id):
        refused = _call_tool_in_chat(
            account, upstream, "view_chat", {"chat_id": blocked_id}, folder_id=isolated_a
        )
        assert refused == {"error": "Chat not found or access denied"}, (
            f"view_chat inside Folder only A read outside chat {blocked_id}: {refused}"
        )

    # Outside folders (global chat): sees global + default folder chats, never Folder only chats.
    found_global = _call_tool_in_chat(account, upstream, "search_chats", {"query": needle})
    assert {chat["id"] for chat in found_global} == {global_chat_id, default_chat_id}, (
        f"global search_chats leaked a Folder only chat: {found_global}"
    )
    for blocked_id in (isolated_a_chat_id, isolated_b_chat_id):
        refused = _call_tool_in_chat(account, upstream, "view_chat", {"chat_id": blocked_id})
        assert refused == {"error": "Chat not found or access denied"}, (
            f"global view_chat read Folder only chat {blocked_id}: {refused}"
        )

    # Inside a Default folder: sees global + default folder chats, never Folder only chats.
    found_in_default = _call_tool_in_chat(
        account, upstream, "search_chats", {"query": needle}, folder_id=default_folder
    )
    assert {chat["id"] for chat in found_in_default} == {global_chat_id, default_chat_id}, (
        f"default folder search_chats leaked a Folder only chat: {found_in_default}"
    )
    refused_from_default = _call_tool_in_chat(
        account, upstream, "view_chat", {"chat_id": isolated_a_chat_id}, folder_id=default_folder
    )
    assert refused_from_default == {"error": "Chat not found or access denied"}, (
        f"default folder view_chat read Folder only chat: {refused_from_default}"
    )


def test_shared_folder_only_isolates_collaborators_past_chats_outside_the_folder(
    make_user, upstream
):
    """open-webui/open-webui#35818 (red on dev c4588285f)."""
    owner, collaborator = make_user(), make_user()
    shared_isolated = _create_folder(owner, "shared-vault", data={"memory": "folder"})
    _share_folder(owner, shared_isolated, writers=(collaborator,))

    needle = f"beryl-{uuid.uuid4().hex[:8]}"
    global_chat_id, _ = _chat_request_for(collaborator, upstream, f"global note on {needle}")
    shared_chat_id, _ = _chat_request_for(
        collaborator,
        upstream,
        f"shared vault note on {needle}",
        folder_id=shared_isolated,
    )

    # Inside the shared Folder only folder: collaborator only sees chats in that folder.
    found_inside = _call_tool_in_chat(
        collaborator, upstream, "search_chats", {"query": needle}, folder_id=shared_isolated
    )
    assert [chat["id"] for chat in found_inside] == [shared_chat_id], (
        f"search_chats inside shared Folder only folder saw outside chats: {found_inside}"
    )

    # Outside the shared Folder only folder: collaborator's global search and view must not leak it.
    found_outside = _call_tool_in_chat(collaborator, upstream, "search_chats", {"query": needle})
    viewed_outside = _call_tool_in_chat(
        collaborator, upstream, "view_chat", {"chat_id": shared_chat_id}
    )
    assert [chat["id"] for chat in found_outside] == [global_chat_id], (
        f"global search_chats leaked a chat from a shared Folder only folder: {found_outside}; "
        f"view_chat returned: {viewed_outside}"
    )
    assert viewed_outside == {"error": "Chat not found or access denied"}, (
        f"global view_chat read a chat from a shared Folder only folder: {viewed_outside}"
    )


def test_deleting_a_folder_removes_folder_memories_while_keeping_account_memories(
    admin, make_user, upstream
):
    owner, collaborator = make_user(), make_user()
    parent_folder = _create_folder(owner, "parent-project")
    child_folder = _create_folder(owner, "child-project", parent_id=parent_folder)
    other_folder = _create_folder(owner, "other-project")
    _share_folder(owner, parent_folder, writers=(collaborator,))

    owner_global = "owner account memory survives folder deletion"
    owner_parent = "parent folder memory removed on delete"
    owner_child = "child folder memory removed on parent delete"
    owner_other = "unrelated folder memory survives"
    collab_global = "collaborator account memory survives"
    collab_parent = "collaborator memory in deleted shared folder"

    _add_memory(owner, owner_global)
    removed_with_parent = [
        _add_memory(owner, owner_parent, folder_id=parent_folder),
        _add_memory(owner, owner_child, folder_id=child_folder),
        _add_memory(collaborator, collab_parent, folder_id=parent_folder),
    ]
    other_mem = _add_memory(owner, owner_other, folder_id=other_folder)
    _add_memory(collaborator, collab_global)
    assert set(_authors(_list_memories(owner, parent_folder))) == {owner_parent, collab_parent}
    assert set(_authors(_list_memories(owner, child_folder))) == {owner_child}

    with owner.client() as client:
        deleted = client.delete(f"/api/v1/folders/{parent_folder}")
    assert deleted.status_code == 200, deleted.text

    left_behind = [mem["content"] for mem in removed_with_parent if _still_stored(admin, mem)]
    assert left_behind == [], (
        f"deleting a folder left its and its subfolder's memories stored: {left_behind}"
    )
    assert _still_stored(admin, other_mem), "an admin could not reach another folder's memory"
    assert [mem["content"] for mem in _list_memories(owner, other_folder)] == [owner_other], (
        "deleting a folder touched another folder's memories"
    )
    assert [mem["content"] for mem in _list_memories(owner)] == [owner_global]
    assert [mem["content"] for mem in _list_memories(collaborator)] == [collab_global], (
        "deleting a shared folder touched the collaborator's account memories"
    )

    _, provider_body = _chat_request_for(
        owner,
        upstream,
        "what do you remember?",
        folder_id=other_folder,
        features={"memory": True},
    )
    recalled = _recalled_context(provider_body)
    assert owner_global in recalled and owner_other in recalled
    for removed in (owner_parent, owner_child, collab_parent):
        assert removed not in str(provider_body), (
            f"a deleted folder's memory was recalled: {removed}"
        )

    # Deleting with delete_contents=false still cleans up folder-scoped memories.
    with owner.client() as client:
        deleted_keep_chats = client.delete(
            f"/api/v1/folders/{other_folder}", params={"delete_contents": "false"}
        )
    assert deleted_keep_chats.status_code == 200, deleted_keep_chats.text
    assert not _still_stored(admin, other_mem), (
        "deleting a folder with delete_contents=false left its folder memories behind"
    )
    assert [mem["content"] for mem in _list_memories(owner)] == [owner_global]
