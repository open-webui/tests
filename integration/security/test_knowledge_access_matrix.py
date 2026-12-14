"""Journey: who may find, read, change, share, fill, empty and delete a shared knowledge base.

An owner allowed to create knowledge bases shares one with a reader (read) and a writer (read
and write), directly or through a group. A stranger is refused every route and finds nothing in
the listing or the search; the reader opens the base and its files and changes nothing; the
writer and the admin may do all of it. After a refused write the owner still sees the same
name, grants and files. A public grant from an account without `sharing.public_knowledge` is
dropped, and an account without `workspace.knowledge` cannot create a base at all. Sharing a
knowledge base, a folder or a note with an archived user drops that new grant and keeps the rest
(issue #36272, fixed by e4a0054f7): an archived user who already had a grant keeps it, a change
to it is saved, the archived account cannot use it, and a restored account gets nothing it was
offered while archived.

Discriminates: in a backend copy, dropping the owner-or-write check from the knowledge update
handler turns the `/update` rows red (the stranger and the reader get 200 and the name
changes), asking for `write` instead of `read` in the get handler turns the `GET /{id}` rows and
the kept public grant red (the reader and the public get 401), and skipping
`filter_allowed_access_grants` on create whenever grants are sent turns the dropped public grant
red (it is stored). The archived-user sharing test passes on dev 40dfd56cc and fails on 378c08e8d,
the commit before e4a0054f7 (a new grant for an archived user is stored).
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import ROLES, Shareable, attempts, cast, cast_pool, grant
from harness.actors import Actor, sign_in
from harness.knowledge_bases import knowledge_base

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

KNOWLEDGE = Shareable(
    create_path="/api/v1/knowledge/create",
    create_body=lambda: {"name": f"shared {uuid.uuid4().hex[:8]}", "description": "kept"},
    access_path="/api/v1/knowledge/{id}/access/update",
)
EVERYONE_READS = grant("user", "*", "read")

OK = 200
READ = {"owner", "reader", "writer", "admin"}
WRITE = {"owner", "writer", "admin"}


def _upload(actor: Actor, text: str) -> str:
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (f"{uuid.uuid4().hex[:8]}.txt", text.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def _with_owner_file(owner: Actor, knowledge_id: str) -> dict:
    file_id = _upload(owner, "The owner's filed document.")
    with owner.client() as client:
        added = client.post(f"/api/v1/knowledge/{knowledge_id}/file/add", json={"file_id": file_id})
    assert added.status_code == 200, added.text
    return {"file_id": file_id}


def _own_new_file(actor: Actor, fields: dict) -> dict:
    return {"file_id": _upload(actor, "A document of the sender's own.")}


def _owner_view(client: httpx.Client, fields: dict) -> dict | None:
    knowledge = client.get(f"/api/v1/knowledge/{fields['id']}")
    if knowledge.status_code != 200:
        return None
    files = client.get(f"/api/v1/knowledge/{fields['id']}/files")
    assert files.status_code == 200, files.text
    body = knowledge.json()
    return {
        "name": body["name"],
        "description": body["description"],
        "grants": sorted(
            (entry["principal_id"], entry["permission"]) for entry in body["access_grants"]
        ),
        "files": sorted(entry["id"] for entry in files.json()["items"]),
    }


# method, path, body, setup, the route's refusal code, who gets through
MATRIX = [
    ("GET", "/api/v1/knowledge/{id}", None, None, 401, READ),
    ("GET", "/api/v1/knowledge/{id}/files", None, None, 400, READ),
    (
        "POST",
        "/api/v1/knowledge/{id}/update",
        {"name": "renamed", "description": "changed"},
        None,
        400,
        WRITE,
    ),
    ("POST", "/api/v1/knowledge/{id}/access/update", {"access_grants": []}, None, 400, WRITE),
    ("POST", "/api/v1/knowledge/{id}/file/add", _own_new_file, None, 400, WRITE),
    (
        "POST",
        "/api/v1/knowledge/{id}/file/remove",
        lambda actor, fields: {"file_id": fields["file_id"]},
        _with_owner_file,
        400,
        WRITE,
    ),
    ("POST", "/api/v1/knowledge/{id}/reset", None, _with_owner_file, 400, WRITE),
    ("DELETE", "/api/v1/knowledge/{id}/delete", None, _with_owner_file, 400, WRITE),
]


def _set_permissions(admin: Actor, **sections: dict) -> None:
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        for section, flags in sections.items():
            permissions[section].update(flags)
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text


@pytest.fixture
def knowledge_allowed(admin, preserve):
    preserve("permissions")
    _set_permissions(admin, workspace={"knowledge": True}, sharing={"public_knowledge": False})


@pytest.fixture(scope="module")
def role_cast(instance, admin):
    return cast_pool(KNOWLEDGE, instance, admin)


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize(
    "method, path, body, setup, refused, allowed",
    MATRIX,
    ids=[f"{row[0]} {row[1].removeprefix('/api/v1/knowledge/')}" for row in MATRIX],
)
def test_each_account_gets_what_its_grant_allows(
    method, path, body, setup, refused, allowed, via, knowledge_allowed, role_cast
):
    accounts = role_cast(via)

    answered = attempts(accounts, method, path, body, setup=setup, look=_owner_view)

    assert {role: attempt.status for role, attempt in answered.items()} == {
        role: OK if role in allowed else refused for role in ROLES
    }, f"{method} {path} shared via {via}"
    for role, attempt in answered.items():
        if attempt.status != OK:
            assert attempt.after == attempt.before, f"a refused {role} changed the knowledge base"


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize("listing", ["list", "search"])
def test_the_listing_shows_own_and_granted_bases_only(
    listing, via, knowledge_allowed, admin, make_user
):
    accounts = cast(KNOWLEDGE, admin, make_user, via=via)
    name = f"findable {uuid.uuid4().hex[:8]}"
    with accounts.owner.client() as client:
        created = client.post(
            KNOWLEDGE.create_path,
            json={"name": name, "description": "", "access_grants": accounts.grants},
        )
    assert created.status_code == 200, created.text
    knowledge_id = created.json()["id"]

    seen = {}
    for role in ROLES:
        with accounts.actor(role).client() as client:
            if listing == "list":
                listed = client.get("/api/v1/knowledge/")
            else:
                listed = client.get("/api/v1/knowledge/search", params={"query": name})
        assert listed.status_code == 200, listed.text
        entry = next((item for item in listed.json()["items"] if item["id"] == knowledge_id), None)
        seen[role] = entry and entry["write_access"]

    assert seen == {"owner": True, "stranger": None, "reader": False, "writer": True, "admin": True}


def test_a_public_grant_without_the_permission_is_dropped(knowledge_allowed, make_user):
    owner, stranger = make_user(), make_user()
    with owner.client() as client:
        created = client.post(
            KNOWLEDGE.create_path,
            json={"name": "public?", "description": "", "access_grants": [EVERYONE_READS]},
        )
        assert created.status_code == 200, created.text
        knowledge_id = created.json()["id"]
        reshared = client.post(
            f"/api/v1/knowledge/{knowledge_id}/access/update",
            json={"access_grants": [EVERYONE_READS]},
        )
    # creating still drops the grant silently; the access route refuses it outright
    assert reshared.status_code == 403, reshared.text

    assert created.json()["access_grants"] == []
    with stranger.client() as client:
        assert client.get(f"/api/v1/knowledge/{knowledge_id}").status_code == 401
        listed = client.get("/api/v1/knowledge/").json()["items"]
    assert knowledge_id not in [item["id"] for item in listed]


def test_a_public_grant_with_the_permission_is_kept(knowledge_allowed, admin, make_user):
    _set_permissions(admin, sharing={"public_knowledge": True})
    owner, stranger = make_user(), make_user()
    # every account would see it, so it goes when the test ends
    with (
        owner.client() as client,
        knowledge_base(client, "public", [EVERYONE_READS]) as knowledge_id,
        stranger.client() as stranger_client,
    ):
        opened = stranger_client.get(f"/api/v1/knowledge/{knowledge_id}")

    assert opened.status_code == 200, opened.text
    assert opened.json()["write_access"] is False


def test_creating_needs_the_workspace_knowledge_permission(admin, preserve, make_user):
    preserve("permissions")
    _set_permissions(admin, workspace={"knowledge": False})
    account = make_user()

    with account.client() as client:
        refused = client.post(KNOWLEDGE.create_path, json=KNOWLEDGE.create_body())
        listed = client.get("/api/v1/knowledge/")

    assert refused.status_code == 401, refused.text
    assert [item for item in listed.json()["items"] if item["user_id"] == account.id] == []
    with make_user(role="admin").client() as client:
        assert client.post(KNOWLEDGE.create_path, json=KNOWLEDGE.create_body()).status_code == 200


def _archive_user(admin: Actor, account: Actor) -> None:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == 200, archived.text
    assert archived.json()["archived_at"] is not None, archived.text


def _grant_tuples(grants: list[dict]) -> list[tuple[str, str, str]]:
    return sorted(
        (entry["principal_type"], entry["principal_id"], entry["permission"]) for entry in grants
    )


def _saved(client: httpx.Client, path: str, body: dict) -> dict:
    saved = client.post(path, json=body)
    assert saved.status_code == 200, f"saving {path} with its grants failed: {saved.text}"
    return saved.json()


def _stored_grants(client: httpx.Client, path: str) -> list[tuple[str, str, str]]:
    stored = client.get(path)
    assert stored.status_code == 200, stored.text
    return _grant_tuples(stored.json()["access_grants"])


def _restored_client(instance, admin: Actor, account: Actor) -> httpx.Client:
    with admin.client() as client:
        restored = client.post(f"/api/v1/users/{account.id}/restore")
    assert restored.status_code == 200, restored.text
    return instance.client(sign_in(instance, account.email, account.password))


def test_sharing_drops_new_grants_for_archived_users_and_keeps_existing_ones(
    knowledge_allowed, instance, admin, make_user
):
    owner = make_user()
    active_peer = make_user()
    archived_existing = make_user()
    archived_outsider = make_user()

    with owner.client() as client:
        created = client.post(
            KNOWLEDGE.create_path,
            json={
                **KNOWLEDGE.create_body(),
                "access_grants": [grant("user", archived_existing.id, "read")],
            },
        )
    assert created.status_code == 200, created.text
    knowledge_path = f"/api/v1/knowledge/{created.json()['id']}"
    access_path = KNOWLEDGE.access_path.format(id=created.json()["id"])
    _archive_user(admin, archived_existing)
    _archive_user(admin, archived_outsider)
    only_the_peer = [("user", active_peer.id, "read")]
    shared_with_both = [
        grant("user", archived_outsider.id, "read"),
        grant("user", active_peer.id, "read"),
    ]

    with owner.client() as client:
        created_for_outsider = _saved(
            client,
            KNOWLEDGE.create_path,
            {**KNOWLEDGE.create_body(), "access_grants": shared_with_both},
        )
        outsider_knowledge_path = f"/api/v1/knowledge/{created_for_outsider['id']}"
        assert _grant_tuples(created_for_outsider["access_grants"]) == only_the_peer, (
            f"creating a knowledge base shared with an archived user did not drop that grant "
            f"(#36272): {created_for_outsider['access_grants']}"
        )
        assert _stored_grants(client, outsider_knowledge_path) == only_the_peer

        added = _saved(
            client,
            access_path,
            {
                "access_grants": [
                    grant("user", archived_existing.id, "read"),
                    grant("user", archived_outsider.id, "read"),
                ]
            },
        )
        kept = [("user", archived_existing.id, "read")]
        assert _grant_tuples(added["access_grants"]) == kept, (
            f"sharing with an archived user stored a new grant or lost the one already there "
            f"(#36272): {added['access_grants']}"
        )
        assert _stored_grants(client, knowledge_path) == kept

        # the share dialog still lists an archived user who had a grant, so a change to it is saved
        upgraded = _saved(
            client,
            access_path,
            {
                "access_grants": [
                    grant("user", archived_existing.id, "read"),
                    grant("user", archived_existing.id, "write"),
                ]
            },
        )
        read_and_write = sorted(
            [("user", archived_existing.id, "read"), ("user", archived_existing.id, "write")]
        )
        assert _grant_tuples(upgraded["access_grants"]) == read_and_write, (
            f"changing an archived user's existing grant was not saved: {upgraded['access_grants']}"
        )
        assert _stored_grants(client, knowledge_path) == read_and_write

    with archived_existing.client() as client:
        opened = client.get(knowledge_path)
        renamed = client.post(
            f"{knowledge_path}/update", json={"name": "renamed", "description": "changed"}
        )
    assert (opened.status_code, renamed.status_code) == (401, 401), (
        f"an archived user used its grant: open {opened.status_code}, rename {renamed.status_code}"
    )

    with owner.client() as client:
        updated = _saved(
            client,
            access_path,
            {
                "access_grants": [
                    grant("user", archived_existing.id, "read"),
                    grant("user", active_peer.id, "read"),
                    grant("user", active_peer.id, "write"),
                ]
            },
        )
        assert _grant_tuples(updated["access_grants"]) == sorted(
            [
                ("user", archived_existing.id, "read"),
                ("user", active_peer.id, "read"),
                ("user", active_peer.id, "write"),
            ]
        ), f"updating another user while keeping an archived user's grant: {updated}"

        removed = _saved(
            client, access_path, {"access_grants": [grant("user", active_peer.id, "read")]}
        )
        assert _grant_tuples(removed["access_grants"]) == only_the_peer, (
            f"removing an archived user's grant: {removed['access_grants']}"
        )
        assert _stored_grants(client, knowledge_path) == only_the_peer

    # Broad check: sibling shareable resources drop new grants for archived users the same way.
    with admin.client() as client:
        folder = client.post("/api/v1/folders/", json={"name": f"folder {uuid.uuid4().hex[:8]}"})
        assert folder.status_code == 200, folder.text
        folder_path = f"/api/v1/folders/{folder.json()['id']}"
        folder_share = _saved(
            client, f"{folder_path}/access/update", {"access_grants": shared_with_both}
        )
        assert _grant_tuples(folder_share["access_grants"]) == only_the_peer, (
            f"sharing a folder with an archived user did not drop that grant (#36272): "
            f"{folder_share['access_grants']}"
        )
        assert _stored_grants(client, folder_path) == only_the_peer

        note = _saved(
            client,
            "/api/v1/notes/create",
            {
                "title": f"note {uuid.uuid4().hex[:8]}",
                "data": {"content": {"md": "hello"}},
                "access_grants": shared_with_both,
            },
        )
        note_path = f"/api/v1/notes/{note['id']}"
        assert _grant_tuples(note["access_grants"]) == only_the_peer, (
            f"creating a note shared with an archived user did not drop that grant (#36272): "
            f"{note['access_grants']}"
        )
        assert _stored_grants(client, note_path) == only_the_peer

    shared_paths = (knowledge_path, outsider_knowledge_path, note_path)
    with active_peer.client() as client:
        peer_reached = {path: client.get(path).status_code for path in shared_paths}
    assert peer_reached == dict.fromkeys(shared_paths, 200), peer_reached

    # a dropped grant must not come back when the account is restored
    with _restored_client(instance, admin, archived_outsider) as client:
        outsider_reached = {path: client.get(path).status_code for path in shared_paths}
        listed = client.get("/api/v1/knowledge/")
    assert outsider_reached == {
        knowledge_path: 401,
        outsider_knowledge_path: 401,
        note_path: 403,
    }, (
        f"a restored user reached what was shared with it while archived (#36272): "
        f"{outsider_reached}"
    )
    assert listed.status_code == 200, listed.text
    listed_paths = {f"/api/v1/knowledge/{item['id']}" for item in listed.json()["items"]}
    assert listed_paths.isdisjoint(shared_paths), listed_paths
