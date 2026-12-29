"""Journey: who may read, edit, share, restore and delete a shared library artifact.

With Artifacts on, the owner shares an artifact with a reader (read) and a writer (read and write),
directly or through a group, the way the share dialog does. A stranger is refused everything; the
reader may open the artifact, read its state and history, request a view token, fetch its preview
and call a declared tool they may use, but cannot update files, change state, restore or delete
history versions, share or delete the artifact; the writer may also edit files, update state and
manage versions, but only the owner and an admin delete it. Every refused change leaves the owner's
artifact, state and history untouched. Opening the artifact tells each account whether it may edit,
and search lists it only to accounts with read access. Sharing a folder grants read or write access
to artifacts inside it and in subfolders, and creating an artifact in a folder requires write
access to that folder. Sharing takes `sharing.artifacts` and public sharing takes
`sharing.public_artifacts`, while regular user access requires `features.artifacts`. An admin lists
everyone's artifacts and owners only while `BYPASS_ADMIN_ACCESS_CONTROL` is on.

Discriminates: passes on dev cbfec02ec0 (32 of 32). In a backend copy, checking `'read'` instead of
`permission` in `get_artifact_with_access` and dropping the owner check on `delete_artifact_by_id`
turned all write, preview-upload, share and delete matrix rows red (user and group); dropping the
folder branch in `has_artifact_access` turned folder-inherited access red; mapping `'artifact'` to
`(None, None, None)` in `_SHARING_PERMISSION_KEYS` turned the sharing and public-sharing gate test
red; dropping `BYPASS_ADMIN_ACCESS_CONTROL` from `get_list_filter` turned the restricted-admin
listing test red.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import Shareable, attempts, cast_pool, create_shared, grant, make_group, reads
from harness.actors import Actor, admin_of, create_user
from harness.artifacts import (
    ARTIFACTS,
    DEFAULT_HTML,
    create_artifact,
    put_op,
    switch_artifacts,
    tiny_png,
)
from harness.python_tools import python_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
EVERYONE_READS = grant("user", "*", "read")
ARTIFACT_SHARING = {"sharing": {"artifacts": True}}
FOLDER_SHARING = {"sharing": {"folders": True}}

# shares one boot with test_canvases, test_admin_shared_chat_access and test_tool_source_exposure
RESTRICTED_ADMIN_ENV = {"ENABLE_ADMIN_CHAT_ACCESS": "false", "BYPASS_ADMIN_ACCESS_CONTROL": "false"}

PING_TOOL_SOURCE = '''class Tools:
    async def ping(self) -> str:
        """Return pong."""
        return "pong"
'''

ARTIFACT = Shareable(
    create_path=f"{ARTIFACTS}/create",
    create_body=lambda: {
        "title": f"shared {uuid.uuid4().hex[:8]}",
        "operations": [put_op("index.html", DEFAULT_HTML)],
    },
    access_path=f"{ARTIFACTS}/{{id}}/access/update",
    owner_permissions=ARTIFACT_SHARING,
)
OWNERS_ARTIFACT = reads(
    f"{ARTIFACTS}/{{id}}", f"{ARTIFACTS}/{{id}}/state", f"{ARTIFACTS}/{{id}}/history"
)

REFUSED, ALLOWED = 403, 200
READ = {"owner": ALLOWED, "stranger": REFUSED, "reader": ALLOWED, "writer": ALLOWED}
WRITE = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED, "writer": ALLOWED}
# whether a writer may share as well is left open: the page offers Share to the owner only
SHARE = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED}
OWNER_ONLY = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED, "writer": REFUSED}


def _ok(response: httpx.Response):
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _setup_version(owner: Actor, artifact_id: str) -> dict:
    with owner.client() as client:
        current = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))
    return {"version_id": current["version_id"]}


def _setup_two_versions(owner: Actor, artifact_id: str) -> dict:
    with owner.client() as client:
        v1 = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["version_id"]
        v2 = _ok(
            client.post(
                f"{ARTIFACTS}/{artifact_id}/update",
                json={"expected_version_id": v1, "title": f"v2 {uuid.uuid4().hex[:8]}"},
            )
        )["version_id"]
    return {"v1": v1, "v2": v2}


def _setup_preview(owner: Actor, artifact_id: str) -> dict:
    with owner.client() as client:
        v1 = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["version_id"]
        saved = client.post(
            f"{ARTIFACTS}/{artifact_id}/preview",
            data={"version_id": v1},
            files={"file": ("preview.png", tiny_png(), "image/png")},
        )
    assert saved.status_code == 200 and saved.json() is True, saved.text
    return {}


@pytest.fixture(scope="module")
def shared_tool(admin):
    with python_tool(admin, PING_TOOL_SOURCE, name="Artifact matrix ping") as tool_id:
        yield tool_id


@pytest.fixture(scope="module")
def role_cast(instance, admin):
    return cast_pool(ARTIFACT, instance, admin)


@pytest.fixture(autouse=True)
def artifacts_on(admin, preserve):
    preserve("admin_config")
    switch_artifacts(admin, True, ENABLE_FOLDERS=True)


# method, path, body_or_fn, setup_fn, expected
MATRIX = [
    ("GET", f"{ARTIFACTS}/{{id}}", None, None, READ),
    ("GET", f"{ARTIFACTS}/{{id}}/state", None, None, READ),
    (
        "POST",
        f"{ARTIFACTS}/{{id}}/view",
        lambda actor, _fields: {"origin": actor.base_url},
        None,
        READ,
    ),
    ("GET", f"{ARTIFACTS}/{{id}}/preview", None, _setup_preview, READ),
    ("GET", f"{ARTIFACTS}/{{id}}/history", None, None, READ),
    ("GET", f"{ARTIFACTS}/{{id}}/history/{{version_id}}", None, _setup_version, READ),
    (
        "POST",
        f"{ARTIFACTS}/{{id}}/update",
        lambda _actor, fields: {"expected_version_id": fields["version_id"], "title": "renamed"},
        _setup_version,
        WRITE,
    ),
    ("POST", f"{ARTIFACTS}/{{id}}/state/update", {"changes": {"k": "v"}}, None, WRITE),
    (
        "POST",
        f"{ARTIFACTS}/{{id}}/update/version",
        lambda _actor, fields: {"version_id": fields["v1"], "expected_version_id": fields["v2"]},
        _setup_two_versions,
        WRITE,
    ),
    ("DELETE", f"{ARTIFACTS}/{{id}}/history/{{v1}}", None, _setup_two_versions, WRITE),
    ("POST", f"{ARTIFACTS}/{{id}}/access/update", {"access_grants": []}, None, SHARE),
    ("DELETE", f"{ARTIFACTS}/{{id}}/delete", None, None, OWNER_ONLY),
]


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize(
    "method, path, body, setup, expected",
    MATRIX,
    ids=[f"{row[0]} {row[1]}" for row in MATRIX],
)
def test_each_account_gets_what_its_grant_allows(
    method, path, body, setup, expected, via, role_cast
):
    accounts = role_cast(via)

    answered = attempts(accounts, method, path, body, setup=setup, look=OWNERS_ARTIFACT)

    statuses = {
        role: attempt.status
        for role, attempt in answered.items()
        if role in expected or role == "admin"
    }
    assert statuses == {**expected, "admin": ALLOWED}, f"{method} {path} shared via {via}"
    for role, attempt in answered.items():
        if attempt.status != ALLOWED:
            assert attempt.after == attempt.before, f"a refused {role} changed the owner's artifact"


def _approve_artifact_tools(actor: Actor, artifact_id: str, version_id: str) -> None:
    with actor.client() as client:
        current = _ok(client.get("/api/v1/users/user/settings", params={"raw": True})) or {}
        existing = (current.get("ui") or {}).get("artifactTools")
        approvals = existing if isinstance(existing, dict) else {}
        _ok(
            client.post(
                "/api/v1/users/user/settings/update",
                json={"ui": {"artifactTools": {**approvals, artifact_id: version_id}}},
            )
        )


@pytest.mark.parametrize("via", ["user", "group"])
def test_call_and_preview_upload_follow_read_and_write_grants(via, role_cast, shared_tool):
    accounts = role_cast(via)

    # Calling a tool requires both read access and per-version approval in user settings
    unapproved_statuses, call_statuses = {}, {}
    for role in ("owner", "stranger", "reader", "writer", "admin"):
        artifact_id = create_shared(accounts)
        with accounts.owner.client() as client:
            v1 = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["version_id"]
            v2 = _ok(
                client.post(
                    f"{ARTIFACTS}/{artifact_id}/update",
                    json={"expected_version_id": v1, "tools": [f"{shared_tool}.ping"]},
                )
            )["version_id"]
        actor = accounts.actor(role)
        with actor.client() as client:
            before_approval = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{shared_tool}.ping", "arguments": {}},
            )
        unapproved_statuses[role] = before_approval.status_code

        _approve_artifact_tools(actor, artifact_id, v2)
        with actor.client() as client:
            after_approval = client.post(
                f"{ARTIFACTS}/{artifact_id}/call",
                json={"name": f"{shared_tool}.ping", "arguments": {}},
            )
        call_statuses[role] = after_approval.status_code
        if after_approval.status_code == ALLOWED:
            assert after_approval.json() == {"result": "pong"}

    assert unapproved_statuses == {
        "owner": 409,
        "stranger": REFUSED,
        "reader": 409,
        "writer": 409,
        "admin": 409,
    }, f"unapproved POST {ARTIFACTS}/{{id}}/call shared via {via}: {unapproved_statuses}"
    assert call_statuses == {**READ, "admin": ALLOWED}, (
        f"approved POST {ARTIFACTS}/{{id}}/call shared via {via}: {call_statuses}"
    )

    # Preview upload is multipart form data and requires write access
    preview_statuses = {}
    for role in ("owner", "stranger", "reader", "writer", "admin"):
        artifact_id = create_shared(accounts)
        with accounts.owner.client() as client:
            v1 = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))["version_id"]
        with accounts.actor(role).client() as client:
            resp = client.post(
                f"{ARTIFACTS}/{artifact_id}/preview",
                data={"version_id": v1},
                files={"file": ("preview.png", tiny_png(), "image/png")},
            )
        preview_statuses[role] = resp.status_code
    assert preview_statuses == {**WRITE, "admin": ALLOWED}, (
        f"POST {ARTIFACTS}/{{id}}/preview shared via {via}: {preview_statuses}"
    )


@pytest.mark.parametrize("via", ["user", "group"])
def test_each_account_is_told_whether_it_may_edit_and_sees_the_artifact_listed(via, role_cast):
    accounts = role_cast(via)
    artifact_id = create_shared(accounts)

    told, listed = {}, {}
    for role in ("owner", "reader", "writer", "stranger"):
        with accounts.actor(role).client() as client:
            opened = client.get(f"{ARTIFACTS}/{artifact_id}")
            found = client.get(f"{ARTIFACTS}/search")
        assert found.status_code == 200, found.text
        told[role] = opened.json().get("write_access") if opened.status_code == 200 else None
        listed[role] = artifact_id in [item["id"] for item in found.json()["items"]]

    assert told == {"owner": True, "reader": False, "writer": True, "stranger": None}, (
        f"opening the artifact tells the accounts they may edit: {told}"
    )
    assert listed == {"owner": True, "reader": True, "writer": True, "stranger": False}, (
        f"the artifact list shows the shared artifact to: {listed}"
    )


def _folder(owner: Actor, name: str, parent_id: str | None = None) -> str:
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json={"name": name, "parent_id": parent_id}))[
            "id"
        ]


def test_folder_inherited_access_and_folder_write_gate_on_create(admin, make_user):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], FOLDER_SHARING)
    tag = uuid.uuid4().hex[:8]
    folder_id = _folder(owner, f"Project {tag}")
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={
                    "access_grants": [
                        grant("user", reader.id, "read"),
                        grant("user", writer.id, "read"),
                        grant("user", writer.id, "write"),
                    ]
                },
            )
        )
    direct = create_artifact(owner, f"Direct {tag}", folder_id=folder_id)
    nested = create_artifact(owner, f"Nested {tag}", folder_id=_folder(owner, "Sub", folder_id))
    assert direct["folder_id"] == folder_id and direct["access_grants"] == []

    for actor, may_edit in ((reader, False), (writer, True)):
        for shown in (direct, nested):
            with actor.client() as client:
                opened = client.get(f"{ARTIFACTS}/{shown['id']}")
                state = client.get(f"{ARTIFACTS}/{shown['id']}/state")
                history = client.get(f"{ARTIFACTS}/{shown['id']}/history")
                view = client.post(
                    f"{ARTIFACTS}/{shown['id']}/view", json={"origin": actor.base_url}
                )
            assert opened.status_code == ALLOWED, f"folder member cannot open {shown['title']}"
            assert opened.json()["write_access"] is may_edit
            assert state.status_code == ALLOWED
            assert history.status_code == ALLOWED
            assert view.status_code == ALLOWED
        with actor.client() as client:
            listed = _ok(client.get(f"{ARTIFACTS}/search", params={"query": tag}))
        assert {item["id"] for item in listed["items"]} == {direct["id"], nested["id"]}

    with stranger.client() as client:
        assert client.get(f"{ARTIFACTS}/{direct['id']}").status_code == REFUSED
        assert _ok(client.get(f"{ARTIFACTS}/search", params={"query": tag}))["items"] == []

    with reader.client() as client:
        assert (
            client.post(
                f"{ARTIFACTS}/{direct['id']}/update",
                json={"expected_version_id": direct["version_id"], "title": "no"},
            ).status_code
            == REFUSED
        )
        assert (
            client.post(
                f"{ARTIFACTS}/{direct['id']}/state/update", json={"changes": {"a": 1}}
            ).status_code
            == REFUSED
        )
    with writer.client() as client:
        updated = _ok(
            client.post(
                f"{ARTIFACTS}/{direct['id']}/update",
                json={"expected_version_id": direct["version_id"], "title": f"Updated {tag}"},
            )
        )
        assert updated["title"] == f"Updated {tag}"
        _ok(client.post(f"{ARTIFACTS}/{direct['id']}/state/update", json={"changes": {"ok": True}}))
        assert client.delete(f"{ARTIFACTS}/{direct['id']}/delete").status_code == REFUSED, (
            "a folder writer deleted the owner's artifact"
        )

    for outsider in (reader, stranger):
        with outsider.client() as client:
            refused = client.post(
                f"{ARTIFACTS}/create",
                json={
                    "title": f"Sneaked {tag}",
                    "operations": [put_op("index.html", DEFAULT_HTML)],
                    "folder_id": folder_id,
                },
            )
        assert refused.status_code in (403, 404), (
            f"an artifact was created in a folder without write access: {refused.text}"
        )

    added = create_artifact(writer, f"WriterAdded {tag}", folder_id=folder_id)
    with owner.client() as client:
        assert client.get(f"{ARTIFACTS}/{added['id']}").status_code == ALLOWED
    with reader.client() as client:
        assert client.get(f"{ARTIFACTS}/{added['id']}").status_code == ALLOWED


def _set_default_permissions(admin: Actor, **sections) -> None:
    with admin.client() as client:
        permissions = _ok(client.get(DEFAULT_PERMISSIONS))
        for section, updates in sections.items():
            permissions[section] = {**permissions[section], **updates}
        _ok(client.post(DEFAULT_PERMISSIONS, json=permissions))


def _opens(actor: Actor, artifact_id: str) -> bool:
    with actor.client() as client:
        resp = client.get(f"{ARTIFACTS}/{artifact_id}")
    assert resp.status_code in (ALLOWED, REFUSED), resp.text
    return resp.status_code == ALLOWED


def test_sharing_and_public_sharing_permissions_gate_artifact_shares(admin, make_user, preserve):
    preserve("permissions")
    _set_default_permissions(admin, sharing={"artifacts": False, "public_artifacts": False})

    owner, reader, stranger = make_user(), make_user(), make_user()
    artifact = create_artifact(owner)
    artifact_id = artifact["id"]

    # Without sharing.artifacts: access/update is refused and reader gains no access
    with owner.client() as client:
        refused_share = client.post(
            f"{ARTIFACTS}/{artifact_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
    assert refused_share.status_code == REFUSED, (
        f"a user without sharing.artifacts shared an artifact: {refused_share.status_code}"
    )
    assert not _opens(reader, artifact_id)

    # With sharing.artifacts but without sharing.public_artifacts: direct works, public is refused
    make_group(admin, [owner], {"sharing": {"artifacts": True, "public_artifacts": False}})
    with owner.client() as client:
        shared = client.post(
            f"{ARTIFACTS}/{artifact_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )
        refused_public = client.post(
            f"{ARTIFACTS}/{artifact_id}/access/update",
            json={"access_grants": [EVERYONE_READS]},
        )
    assert shared.status_code == ALLOWED, shared.text
    assert _opens(reader, artifact_id)
    assert refused_public.status_code == REFUSED, (
        f"a user without sharing.public_artifacts made an artifact public: "
        f"{refused_public.status_code}"
    )
    assert not _opens(stranger, artifact_id)

    # With sharing.public_artifacts: making an artifact public works for everyone
    make_group(admin, [owner], {"sharing": {"artifacts": True, "public_artifacts": True}})
    try:
        with owner.client() as client:
            published = client.post(
                f"{ARTIFACTS}/{artifact_id}/access/update",
                json={"access_grants": [EVERYONE_READS]},
            )
        assert published.status_code == ALLOWED, published.text
        assert _opens(stranger, artifact_id)
    finally:
        # remove public artifact so no later test sees it in listings
        with owner.client() as client:
            client.delete(f"{ARTIFACTS}/{artifact_id}/delete")

    # Admin shares both directly and publicly even with user sharing permissions off
    admins_artifact = create_artifact(admin)
    try:
        with admin.client() as client:
            by_admin = client.post(
                f"{ARTIFACTS}/{admins_artifact['id']}/access/update",
                json={"access_grants": [EVERYONE_READS]},
            )
        assert by_admin.status_code == ALLOWED, by_admin.text
        assert _opens(stranger, admins_artifact["id"])
    finally:
        with admin.client() as client:
            client.delete(f"{ARTIFACTS}/{admins_artifact['id']}/delete")


def test_features_artifacts_permission_gates_regular_users_not_admins(admin, make_user, preserve):
    preserve("permissions")
    _set_default_permissions(admin, features={"artifacts": False})
    user = make_user()

    with user.client() as client:
        refused = client.get(f"{ARTIFACTS}/search")
    assert refused.status_code == REFUSED, (
        f"user without features.artifacts reached artifacts search: {refused.status_code}"
    )
    with admin.client() as client:
        assert client.get(f"{ARTIFACTS}/search").status_code == ALLOWED

    make_group(admin, [user], {"features": {"artifacts": True}})
    with user.client() as client:
        assert client.get(f"{ARTIFACTS}/search").status_code == ALLOWED


@pytest.mark.slow
def test_admin_list_and_owners_respect_bypass_admin_access_control(
    admin, make_user, instance_with, preserve
):
    owner = make_user()
    tag = uuid.uuid4().hex[:8]
    private = create_artifact(owner, f"Private {tag}")
    with admin.client() as client:
        found = [
            item["id"]
            for item in _ok(client.get(f"{ARTIFACTS}/search", params={"query": tag}))["items"]
        ]
        owners = [entry["id"] for entry in _ok(client.get(f"{ARTIFACTS}/owners"))]
    assert found == [private["id"]], "by default an admin's list omits a user's artifact"
    assert owner.id in owners, "by default an admin's owner filter omits a user"

    restricted = instance_with(RESTRICTED_ADMIN_ENV)
    preserve("admin_config", on=restricted)
    restricted_admin = admin_of(restricted)
    switch_artifacts(restricted_admin, True)
    sharing, keeping = create_user(restricted), create_user(restricted)
    make_group(restricted_admin, [sharing], ARTIFACT_SHARING)

    shared = create_artifact(sharing, f"Shared {tag}")
    with sharing.client() as client:
        _ok(
            client.post(
                f"{ARTIFACTS}/{shared['id']}/access/update",
                json={"access_grants": [grant("user", restricted_admin.id, "read")]},
            )
        )
    kept = create_artifact(keeping, f"Private {tag}")

    with restricted_admin.client() as client:
        restricted_found = [
            item["id"]
            for item in _ok(client.get(f"{ARTIFACTS}/search", params={"query": tag}))["items"]
        ]
        restricted_owners = [entry["id"] for entry in _ok(client.get(f"{ARTIFACTS}/owners"))]
        direct_get = client.get(f"{ARTIFACTS}/{kept['id']}")

    assert restricted_found == [shared["id"]], (
        f"with BYPASS_ADMIN_ACCESS_CONTROL off admin listed private artifacts: {restricted_found}"
    )
    assert keeping.id not in restricted_owners, (
        "with BYPASS_ADMIN_ACCESS_CONTROL off admin's owner filter leaked a non-sharing user"
    )
    assert direct_get.status_code == ALLOWED, (
        "an admin could no longer open a known artifact by id with BYPASS_ADMIN_ACCESS_CONTROL off"
    )
