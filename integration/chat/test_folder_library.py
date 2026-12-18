"""Journey: unified folder library and filing canvases and artifacts into folders.

Since 5cf25346c a folder's library (`GET /api/v1/folders/{id}/library`) lists its notes, canvases
and artifacts together, most recently updated first, scoped to that folder alone, respecting each
feature switch and user permission. Canvases and artifacts file into owned or writable shared
folders and move back out to `folder_id: null` (`POST /api/v1/canvases/{id}/folder`, `POST
/api/v1/artifacts/{id}/folder`), inheriting the folder's read and write access while filed there
and losing it when moved out or when the share is revoked. Moving or creating into a read-only,
unshared or missing folder is refused, and only an item's owner (or the shared folder's owner
within the same shared subtree) may move it. Deleting a folder either deletes the owner's notes,
canvases and artifacts across the folder and its subfolders (`delete_contents=true`) or keeps them
with `folder_id: null` (`delete_contents=false`), while another member's filed items are always
detached rather than deleted and revoked folder grants stop granting access. A note, canvas or
artifact the model makes in a saved chat of a folder goes in that folder, where the folder's
readers open it; with `folder` false (b5d3dfb55c), in a temporary chat started in the folder
(3867af15ea) or in a chat outside any folder it stays private.

Discriminates: journey, no fix. All 8 pass on dev 73cc89edb8 (5 consecutive runs and 2 parallel
runs). In backend copies of it: sorting `get_folder_library` oldest first turns the listing and
isolation test red; skipping the `canvas.enable` gate in `get_folder_library` turns the feature
flag and permission test red; answering `write_access=True` for every item turns the shared folder
library and access inheritance tests red; skipping `has_folder_write_access` on canvas and artifact
folder moves turns the invalid targets test red; dropping canvas and artifact delete and detach
steps from `delete_folder_by_id` turns both folder delete cases red; making canvas and artifact
folder moves a no-op turns the owned move, shared filing and group filing tests red. The
folder chat test passes on dev d1afcc925, fails on 3867af15ea's parent (the temporary chat's note
is filed in the folder) and on b5d3dfb55c's parent (`folder` is refused as an unknown argument),
and in a backend copy of d1afcc925 whose `_chat_folder_id` answers None (nothing goes in the
folder).
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from harness.artifacts import (
    ARTIFACTS,
    create_artifact,
    put_op,
    switch_artifacts,
    update_artifact,
)
from harness.canvases import CANVASES, create_canvas
from harness.chat import ask, send_message
from harness.socket_client import connected

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
PERMISSIONS = "/api/v1/users/default/permissions"
OWNER_SHARING = {"sharing": {"folders": True, "canvas": True, "artifacts": True}}
REFUSED = (401, 403, 404)


def _ok(response: httpx.Response):
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _tag() -> str:
    return uuid.uuid4().hex[:8]


@pytest.fixture
def library_on(admin, preserve):
    preserve("admin_config")
    switch_artifacts(admin, True, ENABLE_CANVAS=True, ENABLE_NOTES=True, ENABLE_FOLDERS=True)


@pytest.fixture
def crew(admin, make_user):
    """Owner with sharing rights, a reader, a writer and a stranger."""
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], OWNER_SHARING)
    return owner, reader, writer, stranger


def _set_admin_config(admin: Actor, **updates) -> None:
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        _ok(client.post(ADMIN_CONFIG, json={**current, **updates}))


def _set_feature_permission(admin: Actor, feature: str, allowed: bool) -> None:
    with admin.client() as client:
        permissions = _ok(client.get(PERMISSIONS))
        permissions["features"] = {**permissions["features"], feature: allowed}
        _ok(client.post(PERMISSIONS, json=permissions))


def _folder(owner: Actor, name: str = "", parent_id: str | None = None) -> str:
    with owner.client() as client:
        return _ok(
            client.post(
                "/api/v1/folders/",
                json={"name": name or f"Project {_tag()}", "parent_id": parent_id},
            )
        )["id"]


def _share_folder(owner: Actor, folder_id: str, grants: list[dict]) -> None:
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
            )
        )


def _shared_folder(owner: Actor, reader: Actor, writer: Actor) -> str:
    folder_id = _folder(owner)
    _share_folder(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
        ],
    )
    return folder_id


def _note(author: Actor, title: str, folder_id: str | None = None, text: str = "") -> str:
    body = {"title": title, "data": {"content": {"md": text or title}}, "access_grants": []}
    if folder_id is not None:
        body["folder_id"] = folder_id
    with author.client() as client:
        return _ok(client.post("/api/v1/notes/create", json=body))["id"]


def _library(actor: Actor, folder_id: str, **params) -> dict:
    with actor.client() as client:
        return _ok(client.get(f"/api/v1/folders/{folder_id}/library", params=params))


def _move_canvas(actor: Actor, canvas_id: str, folder_id: str | None) -> httpx.Response:
    with actor.client() as client:
        return client.post(f"{CANVASES}/{canvas_id}/folder", json={"folder_id": folder_id})


def _move_artifact(actor: Actor, artifact_id: str, folder_id: str | None) -> httpx.Response:
    with actor.client() as client:
        return client.post(f"{ARTIFACTS}/{artifact_id}/folder", json={"folder_id": folder_id})


def _canvas_folder(actor: Actor, canvas_id: str) -> str | None:
    with actor.client() as client:
        return _ok(client.get(f"{CANVASES}/{canvas_id}")).get("folder_id")


def _artifact_folder(actor: Actor, artifact_id: str) -> str | None:
    with actor.client() as client:
        return _ok(client.get(f"{ARTIFACTS}/{artifact_id}")).get("folder_id")


def _search_ids(actor: Actor, base: str, **params) -> set[str]:
    with actor.client() as client:
        return {entry["id"] for entry in _ok(client.get(f"{base}/search", params=params))["items"]}


def _view_path(actor: Actor, artifact_id: str) -> str:
    with actor.client() as client:
        return _ok(client.post(f"{ARTIFACTS}/{artifact_id}/view", json={"origin": actor.base_url}))[
            "path"
        ]


def _view_status(base_url: str, path: str) -> int:
    with httpx.Client(base_url=base_url, timeout=15.0) as anon:
        return anon.get(path).status_code


def test_folder_library_lists_notes_canvases_and_artifacts_newest_first_and_isolates_folders(
    library_on, make_user
):
    owner = make_user()
    tag = _tag()
    match_word = f"beacon{tag}"
    folder_id = _folder(owner, f"Main {tag}")
    subfolder_id = _folder(owner, f"Nested {tag}", parent_id=folder_id)
    sibling_id = _folder(owner, f"Sibling {tag}")
    new_parent_id = _folder(owner, f"Destination {tag}")

    # Create items in strict order: note, then canvas, then artifact.
    note_id = _note(owner, f"Note {match_word}", folder_id)
    canvas = create_canvas(owner, f"Canvas {tag}", folder_id=folder_id)
    artifact = create_artifact(owner, f"Artifact {match_word}", folder_id=folder_id)

    # Loose, subfolder and sibling items must not bleed into the main folder's library.
    _note(owner, f"Loose note {match_word}")
    create_canvas(owner, f"Loose canvas {match_word}")
    create_artifact(owner, f"Loose artifact {match_word}")

    sub_note = _note(owner, f"Sub note {tag}", subfolder_id)
    sub_canvas = create_canvas(owner, f"Sub canvas {tag}", folder_id=subfolder_id)
    sub_artifact = create_artifact(owner, f"Sub artifact {tag}", folder_id=subfolder_id)

    sib_note = _note(owner, f"Sib note {tag}", sibling_id)
    sib_canvas = create_canvas(owner, f"Sib canvas {tag}", folder_id=sibling_id)
    sib_artifact = create_artifact(owner, f"Sib artifact {tag}", folder_id=sibling_id)

    listed = _library(owner, folder_id)
    assert listed["total"] == 3, f"the folder library total reads {listed['total']} instead of 3"
    assert [(item["type"], item["id"]) for item in listed["items"]] == [
        ("artifact", artifact["id"]),
        ("canvas", canvas["id"]),
        ("note", note_id),
    ], f"the folder library order or membership is wrong: {listed['items']}"
    for item in listed["items"]:
        assert item["folder_id"] == folder_id
        assert item["write_access"] is True
        assert item["user_id"] == owner.id
        assert item["user"] is not None and item["user"]["id"] == owner.id

    sub_listed = _library(owner, subfolder_id)
    assert sub_listed["total"] == 3
    assert {(item["type"], item["id"]) for item in sub_listed["items"]} == {
        ("note", sub_note),
        ("canvas", sub_canvas["id"]),
        ("artifact", sub_artifact["id"]),
    }

    sib_listed = _library(owner, sibling_id)
    assert sib_listed["total"] == 3
    assert {(item["type"], item["id"]) for item in sib_listed["items"]} == {
        ("note", sib_note),
        ("canvas", sib_canvas["id"]),
        ("artifact", sib_artifact["id"]),
    }

    # Updating each older item brings it to the top of the unified library.
    with owner.client() as client:
        _ok(client.post(f"/api/v1/notes/{note_id}/update", json={"title": f"Note {match_word} v2"}))
    assert [(item["type"], item["id"]) for item in _library(owner, folder_id)["items"]] == [
        ("note", note_id),
        ("artifact", artifact["id"]),
        ("canvas", canvas["id"]),
    ], "editing the note did not move it to the top of the folder library"

    with owner.client() as client:
        _ok(client.post(f"{CANVASES}/{canvas['id']}/update", json={"title": f"Canvas {tag} v2"}))
    assert [(item["type"], item["id"]) for item in _library(owner, folder_id)["items"]] == [
        ("canvas", canvas["id"]),
        ("note", note_id),
        ("artifact", artifact["id"]),
    ], "renaming the canvas did not move it to the top of the folder library"

    update_artifact(
        owner,
        artifact["id"],
        artifact["version_id"],
        title=f"Artifact {match_word} v2",
    )
    assert [(item["type"], item["id"]) for item in _library(owner, folder_id)["items"]] == [
        ("artifact", artifact["id"]),
        ("canvas", canvas["id"]),
        ("note", note_id),
    ], "updating the artifact did not move it to the top of the folder library"

    # Query filters across types; limit caps items while keeping total accurate.
    filtered = _library(owner, folder_id, query=match_word)
    assert filtered["total"] == 2, f"filtered library total reads {filtered['total']} instead of 2"
    assert [(item["type"], item["id"]) for item in filtered["items"]] == [
        ("artifact", artifact["id"]),
        ("note", note_id),
    ]

    capped = _library(owner, folder_id, limit=2)
    assert capped["total"] == 3, f"limited library total reads {capped['total']} instead of 3"
    assert [(item["type"], item["id"]) for item in capped["items"]] == [
        ("artifact", artifact["id"]),
        ("canvas", canvas["id"]),
    ]

    empty = _library(owner, folder_id, query=f"nomatch-{tag}")
    assert empty == {"items": [], "total": 0}

    # Moving the folder keeps all of its library items intact.
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/update/parent", json={"parent_id": new_parent_id}
            )
        )
        missing = client.get(f"/api/v1/folders/missing-{tag}/library")
        bad_limit = client.get(f"/api/v1/folders/{folder_id}/library", params={"limit": 0})
    assert _library(owner, folder_id)["total"] == 3
    assert missing.status_code == 404, f"a missing folder returned {missing.status_code}"
    assert bad_limit.status_code == 422, f"limit=0 returned {bad_limit.status_code}"


def test_folder_library_respects_feature_flags_and_user_permissions(
    library_on, admin, make_user, preserve
):
    preserve("permissions")
    owner = make_user()
    tag = _tag()
    folder_id = _folder(owner, f"Flags {tag}")
    _note(owner, f"Flag note {tag}", folder_id)
    canvas = create_canvas(owner, f"Flag canvas {tag}", folder_id=folder_id)
    artifact = create_artifact(owner, f"Flag artifact {tag}", folder_id=folder_id)

    def types_for(actor: Actor) -> tuple[set[str], int]:
        listed = _library(actor, folder_id)
        return {item["type"] for item in listed["items"]}, listed["total"]

    assert types_for(owner) == ({"note", "canvas", "artifact"}, 3)

    # Admin feature switches omit the disabled kind and block moving that kind.
    _set_admin_config(admin, ENABLE_CANVAS=False)
    assert types_for(owner) == ({"note", "artifact"}, 2), (
        "canvases still appeared in the library with Canvas switched off"
    )
    assert _move_canvas(owner, canvas["id"], None).status_code == 403
    _set_admin_config(admin, ENABLE_CANVAS=True)

    _set_admin_config(admin, ENABLE_ARTIFACTS=False)
    assert types_for(owner) == ({"note", "canvas"}, 2), (
        "artifacts still appeared in the library with Artifacts switched off"
    )
    assert _move_artifact(owner, artifact["id"], None).status_code == 403
    _set_admin_config(admin, ENABLE_ARTIFACTS=True)

    _set_admin_config(admin, ENABLE_NOTES=False)
    assert types_for(owner) == ({"canvas", "artifact"}, 2), (
        "notes still appeared in the library with Notes switched off"
    )

    _set_admin_config(admin, ENABLE_NOTES=False, ENABLE_CANVAS=False, ENABLE_ARTIFACTS=False)
    assert types_for(owner) == (set(), 0), (
        "items appeared in the library with Notes, Canvas and Artifacts all switched off"
    )
    _set_admin_config(admin, ENABLE_NOTES=True, ENABLE_CANVAS=True, ENABLE_ARTIFACTS=True)

    # Per-feature user permissions hide that kind for regular users while admins keep seeing it.
    for feature, omitted in (
        ("notes", "note"),
        ("canvas", "canvas"),
        ("artifacts", "artifact"),
    ):
        _set_feature_permission(admin, feature, False)
        expected = {"note", "canvas", "artifact"} - {omitted}
        assert types_for(owner) == (expected, 2), (
            f"library did not omit {omitted} when features.{feature} was revoked"
        )
        assert types_for(admin) == ({"note", "canvas", "artifact"}, 3), (
            f"admin lost {omitted} when user permission features.{feature} was revoked"
        )
        _set_feature_permission(admin, feature, True)

    _set_admin_config(admin, ENABLE_FOLDERS=False)
    with owner.client() as client:
        disabled = client.get(f"/api/v1/folders/{folder_id}/library")
    assert disabled.status_code == 403, (
        f"folder library answered {disabled.status_code} with Folders switched off"
    )


def test_shared_folder_library_and_subfolder_inheritance_enforce_access(
    library_on, admin, make_user, crew
):
    owner, reader, writer, stranger = crew
    group_reader, group_writer = make_user(), make_user()
    reader_group = make_group(admin, [group_reader])
    writer_group = make_group(admin, [group_writer])
    tag = _tag()
    folder_id = _folder(owner)
    _share_folder(
        owner,
        folder_id,
        [
            grant("user", reader.id, "read"),
            grant("user", writer.id, "read"),
            grant("user", writer.id, "write"),
            grant("group", reader_group, "read"),
            grant("group", writer_group, "read"),
            grant("group", writer_group, "write"),
        ],
    )
    subfolder_id = _folder(owner, f"Sub {tag}", parent_id=folder_id)

    owner_note = _note(owner, f"Owner note {tag}", folder_id)
    owner_canvas = create_canvas(owner, f"Owner canvas {tag}", folder_id=folder_id)
    owner_artifact = create_artifact(owner, f"Owner artifact {tag}", folder_id=folder_id)
    direct_write_canvas = create_canvas(
        owner,
        f"Direct write canvas {tag}",
        folder_id=folder_id,
        access_grants=[grant("user", reader.id, "read"), grant("user", reader.id, "write")],
    )
    sub_owner_canvas = create_canvas(owner, f"Sub owner canvas {tag}", folder_id=subfolder_id)
    sub_owner_artifact = create_artifact(owner, f"Sub owner artifact {tag}", folder_id=subfolder_id)

    writer_canvas = create_canvas(writer, f"Writer canvas {tag}", folder_id=folder_id)
    writer_artifact = create_artifact(writer, f"Writer artifact {tag}", folder_id=folder_id)
    sub_writer_canvas = create_canvas(writer, f"Sub writer canvas {tag}", folder_id=subfolder_id)
    sub_writer_artifact = create_artifact(
        writer, f"Sub writer artifact {tag}", folder_id=subfolder_id
    )

    top_ids = {
        ("note", owner_note),
        ("canvas", owner_canvas["id"]),
        ("artifact", owner_artifact["id"]),
        ("canvas", direct_write_canvas["id"]),
        ("canvas", writer_canvas["id"]),
        ("artifact", writer_artifact["id"]),
    }
    sub_ids = {
        ("canvas", sub_owner_canvas["id"]),
        ("artifact", sub_owner_artifact["id"]),
        ("canvas", sub_writer_canvas["id"]),
        ("artifact", sub_writer_artifact["id"]),
    }

    # Reader sees all top and subfolder items, read-only except for the direct write grant.
    reader_top = _library(reader, folder_id)
    assert reader_top["total"] == len(top_ids)
    assert {(item["type"], item["id"]) for item in reader_top["items"]} == top_ids
    by_id = {item["id"]: item for item in reader_top["items"]}
    assert by_id[direct_write_canvas["id"]]["write_access"] is True
    for item_id, item in by_id.items():
        if item_id != direct_write_canvas["id"]:
            assert item["write_access"] is False, (
                f"read-only member was shown write_access=True on {item['type']} {item['title']}"
            )

    reader_sub = _library(reader, subfolder_id)
    assert reader_sub["total"] == len(sub_ids)
    assert {(item["type"], item["id"]) for item in reader_sub["items"]} == sub_ids
    assert all(item["write_access"] is False for item in reader_sub["items"])

    with reader.client() as client:
        for canvas_id in (
            owner_canvas["id"],
            writer_canvas["id"],
            sub_owner_canvas["id"],
            sub_writer_canvas["id"],
        ):
            opened = _ok(client.get(f"{CANVASES}/{canvas_id}"))
            assert opened["write_access"] is False
        for artifact_id in (
            owner_artifact["id"],
            writer_artifact["id"],
            sub_owner_artifact["id"],
            sub_writer_artifact["id"],
        ):
            opened = _ok(client.get(f"{ARTIFACTS}/{artifact_id}"))
            assert opened["write_access"] is False

        assert (
            client.post(
                f"{CANVASES}/{owner_canvas['id']}/update", json={"title": "Hijacked"}
            ).status_code
            == 403
        )
        assert client.delete(f"{CANVASES}/{owner_canvas['id']}/delete").status_code == 403
        assert (
            client.post(
                f"{ARTIFACTS}/{owner_artifact['id']}/update",
                json={"expected_version_id": owner_artifact["version_id"], "title": "Hijacked"},
            ).status_code
            == 403
        )
        assert client.delete(f"{ARTIFACTS}/{owner_artifact['id']}/delete").status_code == 403

    # Writer sees write_access=True on everything and can edit the owner's items.
    writer_top = _library(writer, folder_id)
    assert {(item["type"], item["id"]) for item in writer_top["items"]} == top_ids
    assert all(item["write_access"] is True for item in writer_top["items"])

    with writer.client() as client:
        assert _ok(client.get(f"{CANVASES}/{owner_canvas['id']}"))["write_access"] is True
        assert _ok(client.get(f"{ARTIFACTS}/{owner_artifact['id']}"))["write_access"] is True
        _ok(
            client.post(
                f"{CANVASES}/{owner_canvas['id']}/update",
                json={"title": f"Owner canvas edited {tag}"},
            )
        )
    update_artifact(
        writer,
        owner_artifact["id"],
        owner_artifact["version_id"],
        title=f"Owner artifact edited {tag}",
    )

    # Owner sees and can open the writer's items in both the folder and subfolder.
    owner_top = _library(owner, folder_id)
    assert {(item["type"], item["id"]) for item in owner_top["items"]} == top_ids
    assert all(item["write_access"] is True for item in owner_top["items"])
    with owner.client() as client:
        _ok(client.get(f"{CANVASES}/{writer_canvas['id']}"))
        _ok(client.get(f"{ARTIFACTS}/{writer_artifact['id']}"))
        _ok(client.get(f"{CANVASES}/{sub_writer_canvas['id']}"))
        _ok(client.get(f"{ARTIFACTS}/{sub_writer_artifact['id']}"))

    # Group-granted reader and writer inherit the same folder library and filing rights.
    group_reader_lib = _library(group_reader, folder_id)
    assert {(item["type"], item["id"]) for item in group_reader_lib["items"]} == top_ids
    assert all(item["write_access"] is False for item in group_reader_lib["items"])
    group_canvas = create_canvas(group_writer, f"Group writer canvas {tag}")
    moved_group = _ok(_move_canvas(group_writer, group_canvas["id"], folder_id))
    assert moved_group["folder_id"] == folder_id, (
        f"group writer could not file a canvas into the shared folder: {moved_group['folder_id']}"
    )
    with group_reader.client() as client:
        _ok(client.get(f"{CANVASES}/{group_canvas['id']}"))
    _ok(_move_canvas(group_writer, group_canvas["id"], None))

    # Stranger cannot list the folder or subfolder libraries or open any item inside them.
    with stranger.client() as client:
        assert client.get(f"/api/v1/folders/{folder_id}/library").status_code in REFUSED
        assert client.get(f"/api/v1/folders/{subfolder_id}/library").status_code in REFUSED
        assert client.get(f"{CANVASES}/{owner_canvas['id']}").status_code in REFUSED
        assert client.get(f"{ARTIFACTS}/{owner_artifact['id']}").status_code in REFUSED
        assert client.get(f"{CANVASES}/{writer_canvas['id']}").status_code in REFUSED
        assert client.get(f"{ARTIFACTS}/{writer_artifact['id']}").status_code in REFUSED

    # Revoking the folder share cuts off folder-inherited library and item access immediately.
    _share_folder(owner, folder_id, [])
    for former in (reader, writer):
        with former.client() as client:
            assert client.get(f"/api/v1/folders/{folder_id}/library").status_code in REFUSED
            assert client.get(f"/api/v1/folders/{subfolder_id}/library").status_code in REFUSED
            assert client.get(f"{CANVASES}/{owner_canvas['id']}").status_code in REFUSED
            assert client.get(f"{ARTIFACTS}/{owner_artifact['id']}").status_code in REFUSED
            assert client.get(f"{CANVASES}/{sub_owner_canvas['id']}").status_code in REFUSED
            assert client.get(f"{ARTIFACTS}/{sub_owner_artifact['id']}").status_code in REFUSED

    # The direct grant on direct_write_canvas still holds after the folder share is removed.
    with reader.client() as client:
        assert _ok(client.get(f"{CANVASES}/{direct_write_canvas['id']}"))["write_access"] is True


def test_moving_canvases_and_artifacts_between_owned_folders_and_out(library_on, make_user):
    owner = make_user()
    tag = _tag()
    folder_a = _folder(owner, f"Folder A {tag}")
    folder_b = _folder(owner, f"Folder B {tag}")

    canvas = create_canvas(owner, f"Mover canvas {tag}")
    artifact = create_artifact(owner, f"Mover artifact {tag}")
    assert canvas["folder_id"] is None
    assert artifact["folder_id"] is None
    assert _library(owner, folder_a)["items"] == []
    assert _library(owner, folder_b)["items"] == []

    # File both into folder A.
    moved_c = _ok(_move_canvas(owner, canvas["id"], folder_a))
    moved_a = _ok(_move_artifact(owner, artifact["id"], folder_a))
    assert moved_c["folder_id"] == folder_a, (
        f"moving canvas into folder A returned folder_id={moved_c['folder_id']}"
    )
    assert moved_a["folder_id"] == folder_a, (
        f"moving artifact into folder A returned folder_id={moved_a['folder_id']}"
    )
    assert _canvas_folder(owner, canvas["id"]) == folder_a
    assert _artifact_folder(owner, artifact["id"]) == folder_a

    lib_a = _library(owner, folder_a)
    assert lib_a["total"] == 2
    assert {(item["type"], item["id"]) for item in lib_a["items"]} == {
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    }
    assert _library(owner, folder_b)["items"] == []
    assert canvas["id"] in _search_ids(owner, CANVASES, folder_id=folder_a)
    assert artifact["id"] in _search_ids(owner, ARTIFACTS, folder_id=folder_a)

    # Move both from folder A to folder B.
    assert _ok(_move_canvas(owner, canvas["id"], folder_b))["folder_id"] == folder_b
    assert _ok(_move_artifact(owner, artifact["id"], folder_b))["folder_id"] == folder_b
    assert _library(owner, folder_a)["items"] == []
    lib_b = _library(owner, folder_b)
    assert lib_b["total"] == 2
    assert {(item["type"], item["id"]) for item in lib_b["items"]} == {
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    }

    # Move both back out to folder_id=None: they leave the folder but stay in Canvases/Artifacts.
    assert _ok(_move_canvas(owner, canvas["id"], None))["folder_id"] is None
    assert _ok(_move_artifact(owner, artifact["id"], None))["folder_id"] is None
    assert _canvas_folder(owner, canvas["id"]) is None
    assert _artifact_folder(owner, artifact["id"]) is None
    assert _library(owner, folder_b)["items"] == []
    assert canvas["id"] in _search_ids(owner, CANVASES, folder_id="none")
    assert artifact["id"] in _search_ids(owner, ARTIFACTS, folder_id="none")


def test_filing_canvases_and_artifacts_into_shared_folder_grants_and_revokes_access(
    library_on, crew
):
    owner, reader, writer, _ = crew
    tag = _tag()
    shared_folder = _shared_folder(owner, reader, writer)
    shared_subfolder = _folder(owner, f"Shared sub {tag}", parent_id=shared_folder)
    private_folder = _folder(owner, f"Private {tag}")

    # Owner moves private items into the shared folder: reader and writer inherit access.
    owner_canvas = create_canvas(owner, f"Owner loose canvas {tag}")
    owner_artifact = create_artifact(owner, f"Owner loose artifact {tag}")
    for member in (reader, writer):
        with member.client() as client:
            assert client.get(f"{CANVASES}/{owner_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{owner_artifact['id']}").status_code == 403

    moved_shared_c = _ok(_move_canvas(owner, owner_canvas["id"], shared_folder))
    moved_shared_a = _ok(_move_artifact(owner, owner_artifact["id"], shared_folder))
    assert moved_shared_c["folder_id"] == shared_folder, (
        f"filing canvas into shared folder returned folder_id={moved_shared_c['folder_id']}"
    )
    assert moved_shared_a["folder_id"] == shared_folder, (
        f"filing artifact into shared folder returned folder_id={moved_shared_a['folder_id']}"
    )

    for member, expected_write in ((reader, False), (writer, True)):
        lib = _library(member, shared_folder)
        assert {(item["type"], item["id"]) for item in lib["items"]} == {
            ("canvas", owner_canvas["id"]),
            ("artifact", owner_artifact["id"]),
        }
        assert all(item["write_access"] is expected_write for item in lib["items"]), (
            f"expected write_access={expected_write} in shared folder library, got {lib['items']}"
        )
        with member.client() as client:
            assert _ok(client.get(f"{CANVASES}/{owner_canvas['id']}"))["write_access"] is (
                expected_write
            )
            assert _ok(client.get(f"{ARTIFACTS}/{owner_artifact['id']}"))["write_access"] is (
                expected_write
            )

    # Moving them back out revokes the inherited access immediately, including issued view links.
    reader_view = _view_path(reader, owner_artifact["id"])
    assert _view_status(reader.base_url, reader_view) == 200
    _ok(_move_canvas(owner, owner_canvas["id"], None))
    _ok(_move_artifact(owner, owner_artifact["id"], None))
    assert _view_status(reader.base_url, reader_view) == 404, (
        "reader's artifact view link kept serving after the artifact left the shared folder"
    )
    for member in (reader, writer):
        assert _library(member, shared_folder)["items"] == []
        with member.client() as client:
            assert client.get(f"{CANVASES}/{owner_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{owner_artifact['id']}").status_code == 403

    # Writer files their own loose items into the shared folder: owner and reader inherit access.
    writer_canvas = create_canvas(writer, f"Writer loose canvas {tag}")
    writer_artifact = create_artifact(writer, f"Writer loose artifact {tag}")
    for other in (owner, reader):
        with other.client() as client:
            assert client.get(f"{CANVASES}/{writer_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{writer_artifact['id']}").status_code == 403

    assert (
        _ok(_move_canvas(writer, writer_canvas["id"], shared_folder))["folder_id"] == shared_folder
    )
    assert (
        _ok(_move_artifact(writer, writer_artifact["id"], shared_folder))["folder_id"]
        == shared_folder
    )
    for other in (owner, reader):
        assert {(item["type"], item["id"]) for item in _library(other, shared_folder)["items"]} == {
            ("canvas", writer_canvas["id"]),
            ("artifact", writer_artifact["id"]),
        }
        with other.client() as client:
            _ok(client.get(f"{CANVASES}/{writer_canvas['id']}"))
            _ok(client.get(f"{ARTIFACTS}/{writer_artifact['id']}"))

    # Folder owner may reorganize a member's items inside the same shared subtree, but not outside.
    assert (
        _ok(_move_canvas(owner, writer_canvas["id"], shared_subfolder))["folder_id"]
        == shared_subfolder
    )
    assert (
        _ok(_move_artifact(owner, writer_artifact["id"], shared_subfolder))["folder_id"]
        == shared_subfolder
    )
    assert _library(owner, shared_folder)["items"] == []
    assert {(item["type"], item["id"]) for item in _library(owner, shared_subfolder)["items"]} == {
        ("canvas", writer_canvas["id"]),
        ("artifact", writer_artifact["id"]),
    }

    for forbidden_target in (None, private_folder):
        assert _move_canvas(owner, writer_canvas["id"], forbidden_target).status_code == 403, (
            f"folder owner moved member's canvas to {forbidden_target}"
        )
        assert _move_artifact(owner, writer_artifact["id"], forbidden_target).status_code == 403, (
            f"folder owner moved member's artifact to {forbidden_target}"
        )
    assert _canvas_folder(writer, writer_canvas["id"]) == shared_subfolder
    assert _artifact_folder(writer, writer_artifact["id"]) == shared_subfolder

    # Writer moves their own items back out; owner and reader lose access.
    _ok(_move_canvas(writer, writer_canvas["id"], None))
    _ok(_move_artifact(writer, writer_artifact["id"], None))
    for other in (owner, reader):
        with other.client() as client:
            assert client.get(f"{CANVASES}/{writer_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{writer_artifact['id']}").status_code == 403


ITEM_BASES = {"note": "/api/v1/notes", "canvas": CANVASES, "artifact": ARTIFACTS}


def _creation(kind: str, title: str) -> tuple[str, dict]:
    """The tool and arguments the model uses to make a `kind` titled `title`."""
    if kind == "note":
        return "manage_note", {"method": "create", "title": title, "content": "Moorings."}
    if kind == "canvas":
        return "manage_canvas", {"method": "create", "title": title}
    page = put_op("index.html", "<!doctype html><p>Moorings</p>")
    return "manage_artifact", {"method": "create", "title": title, "operations": [page]}


def _tool_result(upstream, answering) -> dict:
    [*_, final] = [request for request in upstream.chat_requests() if answering(request)]
    results = [entry["content"] for entry in reply.conversation(final) if entry["role"] == "tool"]
    assert results, f"the model's tool call never ran: {final['messages']}"
    try:
        return json.loads(results[-1])
    except ValueError:
        return {"error": results[-1]}


def _made_in_chat(
    actor: Actor, upstream, kind: str, *, socket=None, extra: dict | None = None, **chat
) -> str:
    """Has the model make a `kind` in a chat of `actor` (temporary with `socket`); its id.

    `extra` goes into the model's tool call, `chat` into the chat request.
    """
    tool, arguments = _creation(kind, f"Harbour {kind} {_tag()}")
    prompt = f"make a {kind} ({_tag()})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call(tool, {**arguments, **(extra or {})}, match=answering),
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        if socket is None:
            ask(client, prompt, **chat)
        else:
            chat_id = socket.temporary_chat_id()
            send_message(client, prompt, chat_id=chat_id, session_id=socket.sid, **chat)
            socket.wait_for(chat_id, "chat:completion", done=True)
    created = _tool_result(upstream, answering)
    assert created.get("status") == "success", f"the model could not make the {kind}: {created}"
    return created["id"]


def _folder_of(actor: Actor, kind: str, item_id: str) -> str | None:
    with actor.client() as client:
        return _ok(client.get(f"{ITEM_BASES[kind]}/{item_id}")).get("folder_id")


def _opens(actor: Actor, kind: str, item_id: str) -> bool:
    with actor.client() as client:
        return client.get(f"{ITEM_BASES[kind]}/{item_id}").status_code == 200


def _assert_private(owner: Actor, reader: Actor, made: dict[str, str], where: str) -> None:
    for kind, item_id in made.items():
        filed_in = _folder_of(owner, kind, item_id)
        assert filed_in is None, f"a {kind} made in {where} was filed in folder {filed_in}"
        assert not _opens(reader, kind, item_id), (
            f"the folder's reader can open a {kind} made in {where}"
        )


def test_items_the_assistant_makes_in_a_folder_chat_go_in_the_folder_unless_kept_out(
    library_on, crew, upstream
):
    owner, reader, writer, _ = crew
    folder_id = _shared_folder(owner, reader, writer)

    in_folder = {
        kind: _made_in_chat(owner, upstream, kind, folder_id=folder_id) for kind in ITEM_BASES
    }
    for kind, item_id in in_folder.items():
        filed_in = _folder_of(owner, kind, item_id)
        assert filed_in == folder_id, (
            f"a {kind} made in the folder's chat was filed in {filed_in}, not the folder"
        )
        assert _opens(reader, kind, item_id), f"the folder's reader cannot open its {kind}"
    listed = {(item["type"], item["id"]) for item in _library(reader, folder_id)["items"]}
    assert listed == set(in_folder.items()), (
        f"the reader's folder library does not show what the folder's chat made: {listed}"
    )

    with connected(owner) as socket:
        temporary = {
            kind: _made_in_chat(owner, upstream, kind, socket=socket, folder_id=folder_id)
            for kind in ITEM_BASES
        }
    _assert_private(owner, reader, temporary, "a temporary chat in the folder")

    kept_out = {
        kind: _made_in_chat(owner, upstream, kind, folder_id=folder_id, extra={"folder": False})
        for kind in ITEM_BASES
    }
    _assert_private(owner, reader, kept_out, "the folder's chat asked to keep it out")

    outside = {kind: _made_in_chat(owner, upstream, kind) for kind in ITEM_BASES}
    _assert_private(owner, reader, outside, "a chat outside any folder")

    assert {item["id"] for item in _library(reader, folder_id)["items"]} == set(
        in_folder.values()
    ), "items kept private showed in the folder library"


def test_filing_canvases_and_artifacts_refuses_invalid_targets_and_unauthorized_movers(
    library_on, crew
):
    owner, reader, writer, stranger = crew
    tag = _tag()
    shared_folder = _shared_folder(owner, reader, writer)
    private_folder = _folder(owner, f"Private {tag}")
    reader_folder = _folder(reader, f"Reader own {tag}")
    writer_folder = _folder(writer, f"Writer own {tag}")

    shared_canvas = create_canvas(owner, f"Shared canvas {tag}", folder_id=shared_folder)
    shared_artifact = create_artifact(owner, f"Shared artifact {tag}", folder_id=shared_folder)
    private_canvas = create_canvas(owner, f"Private canvas {tag}", folder_id=private_folder)
    private_artifact = create_artifact(owner, f"Private artifact {tag}", folder_id=private_folder)

    # Filing or creating into a read-only, unshared or nonexistent folder is refused.
    for label, actor, target in (
        ("read-only folder", reader, shared_folder),
        ("unshared folder", stranger, private_folder),
        ("nonexistent folder", owner, f"missing-{tag}"),
    ):
        own_canvas = create_canvas(actor, f"Own canvas {label} {tag}")
        own_artifact = create_artifact(actor, f"Own artifact {label} {tag}")

        move_c = _move_canvas(actor, own_canvas["id"], target)
        move_a = _move_artifact(actor, own_artifact["id"], target)
        assert move_c.status_code in REFUSED, (
            f"moving a canvas into a {label} answered {move_c.status_code}: {move_c.text}"
        )
        assert move_a.status_code in REFUSED, (
            f"moving an artifact into a {label} answered {move_a.status_code}: {move_a.text}"
        )
        assert _canvas_folder(actor, own_canvas["id"]) is None
        assert _artifact_folder(actor, own_artifact["id"]) is None

        with actor.client() as client:
            create_c = client.post(
                f"{CANVASES}/create",
                json={"title": f"Blocked canvas {tag}", "folder_id": target},
            )
            create_a = client.post(
                f"{ARTIFACTS}/create",
                json={
                    "title": f"Blocked artifact {tag}",
                    "operations": [{"op": "put", "path": "index.html", "content": "<p>x</p>"}],
                    "folder_id": target,
                },
            )
        assert create_c.status_code in REFUSED, (
            f"creating a canvas in a {label} answered {create_c.status_code}: {create_c.text}"
        )
        assert create_a.status_code in REFUSED, (
            f"creating an artifact in a {label} answered {create_a.status_code}: {create_a.text}"
        )

    # Non-owners cannot move the owner's items out of a folder or into their own folder.
    for label, actor, canvas_id, artifact_id, targets in (
        ("reader", reader, shared_canvas["id"], shared_artifact["id"], (None, reader_folder)),
        ("writer", writer, shared_canvas["id"], shared_artifact["id"], (None, writer_folder)),
        ("stranger", stranger, private_canvas["id"], private_artifact["id"], (None,)),
    ):
        for target in targets:
            move_c = _move_canvas(actor, canvas_id, target)
            move_a = _move_artifact(actor, artifact_id, target)
            assert move_c.status_code in REFUSED, (
                f"a {label} moved the owner's canvas to {target}: {move_c.status_code}"
            )
            assert move_a.status_code in REFUSED, (
                f"a {label} moved the owner's artifact to {target}: {move_a.status_code}"
            )

    assert _canvas_folder(owner, shared_canvas["id"]) == shared_folder
    assert _artifact_folder(owner, shared_artifact["id"]) == shared_folder
    assert _canvas_folder(owner, private_canvas["id"]) == private_folder
    assert _artifact_folder(owner, private_artifact["id"]) == private_folder
    assert {(item["type"], item["id"]) for item in _library(owner, shared_folder)["items"]} == {
        ("canvas", shared_canvas["id"]),
        ("artifact", shared_artifact["id"]),
    }
    assert {(item["type"], item["id"]) for item in _library(owner, private_folder)["items"]} == {
        ("canvas", private_canvas["id"]),
        ("artifact", private_artifact["id"]),
    }

    # Moving a nonexistent canvas or artifact returns 404.
    assert _move_canvas(owner, f"missing-canvas-{tag}", private_folder).status_code == 404
    assert _move_artifact(owner, f"missing-artifact-{tag}", private_folder).status_code == 404


@pytest.mark.parametrize("delete_contents", [False, True], ids=["keep contents", "delete contents"])
def test_deleting_a_folder_cascades_or_detaches_canvases_and_artifacts(
    library_on, crew, delete_contents
):
    owner, reader, writer, _ = crew
    tag = _tag()
    folder_id = _shared_folder(owner, reader, writer)
    subfolder_id = _folder(owner, f"Nested {tag}", parent_id=folder_id)

    top_note = _note(owner, f"Top note {tag}", folder_id)
    top_canvas = create_canvas(owner, f"Top canvas {tag}", folder_id=folder_id)
    top_artifact = create_artifact(owner, f"Top artifact {tag}", folder_id=folder_id)
    sub_canvas = create_canvas(owner, f"Sub canvas {tag}", folder_id=subfolder_id)
    sub_artifact = create_artifact(owner, f"Sub artifact {tag}", folder_id=subfolder_id)

    member_canvas = create_canvas(writer, f"Member canvas {tag}", folder_id=folder_id)
    member_artifact = create_artifact(writer, f"Member artifact {tag}", folder_id=folder_id)

    # Confirm shared visibility and artifact view links before deletion.
    owner_view = _view_path(owner, top_artifact["id"])
    reader_view = _view_path(reader, top_artifact["id"])
    assert _view_status(owner.base_url, owner_view) == 200
    assert _view_status(reader.base_url, reader_view) == 200
    with reader.client() as client:
        _ok(client.get(f"{CANVASES}/{top_canvas['id']}"))
        _ok(client.get(f"{ARTIFACTS}/{top_artifact['id']}"))
    with owner.client() as client:
        _ok(client.get(f"{CANVASES}/{member_canvas['id']}"))
        _ok(client.get(f"{ARTIFACTS}/{member_artifact['id']}"))

    with owner.client() as client:
        _ok(
            client.delete(
                f"/api/v1/folders/{folder_id}",
                params={"delete_contents": delete_contents},
            )
        )
        assert client.get(f"/api/v1/folders/{folder_id}/library").status_code == 404
        assert client.get(f"/api/v1/folders/{subfolder_id}/library").status_code == 404

        for path, kind in (
            (f"/api/v1/notes/{top_note}", "note"),
            (f"{CANVASES}/{top_canvas['id']}", "top canvas"),
            (f"{ARTIFACTS}/{top_artifact['id']}", "top artifact"),
            (f"{CANVASES}/{sub_canvas['id']}", "subfolder canvas"),
            (f"{ARTIFACTS}/{sub_artifact['id']}", "subfolder artifact"),
        ):
            stored = client.get(path)
            if delete_contents:
                assert stored.status_code == 404, (
                    f"owner's {kind} survived folder deletion with delete_contents=true: "
                    f"{stored.status_code} {stored.text}"
                )
            else:
                assert stored.status_code == 200, (
                    f"owner's {kind} vanished with delete_contents=false: "
                    f"{stored.status_code} {stored.text}"
                )
                assert stored.json()["folder_id"] is None, (
                    f"kept {kind} still points to the deleted folder: {stored.json()['folder_id']}"
                )

    if delete_contents:
        assert _view_status(owner.base_url, owner_view) == 404, (
            "deleted artifact view link still served after folder delete with contents"
        )
        assert _view_status(reader.base_url, reader_view) == 404
    else:
        assert _view_status(owner.base_url, owner_view) == 200, (
            "kept artifact view link stopped serving after folder delete without contents"
        )
        assert _view_status(reader.base_url, reader_view) == 404, (
            "former reader's view link still served after the shared folder was deleted"
        )

    if not delete_contents:
        owner_canvases = _search_ids(owner, CANVASES, folder_id="none")
        owner_artifacts = _search_ids(owner, ARTIFACTS, folder_id="none")
        assert {top_canvas["id"], sub_canvas["id"]}.issubset(owner_canvases)
        assert {top_artifact["id"], sub_artifact["id"]}.issubset(owner_artifacts)

        # Former reader loses folder-inherited access once the shared folder is gone.
        with reader.client() as client:
            assert client.get(f"{CANVASES}/{top_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{top_artifact['id']}").status_code == 403
            assert client.get(f"{CANVASES}/{sub_canvas['id']}").status_code == 403
            assert client.get(f"{ARTIFACTS}/{sub_artifact['id']}").status_code == 403

    # Another user's items filed in the shared folder are always detached, never deleted.
    with writer.client() as client:
        kept_canvas = _ok(client.get(f"{CANVASES}/{member_canvas['id']}"))
        kept_artifact = _ok(client.get(f"{ARTIFACTS}/{member_artifact['id']}"))
    assert kept_canvas["folder_id"] is None, (
        f"member's canvas still points to deleted folder: {kept_canvas['folder_id']}"
    )
    assert kept_artifact["folder_id"] is None, (
        f"member's artifact still points to deleted folder: {kept_artifact['folder_id']}"
    )
    with owner.client() as client:
        assert client.get(f"{CANVASES}/{member_canvas['id']}").status_code == 403
        assert client.get(f"{ARTIFACTS}/{member_artifact['id']}").status_code == 403
