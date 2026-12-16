"""Journey: unified resource pinning across folders, notes, canvases and artifacts.

`/api/v1/pins/` stores each account's pinned folders, notes, canvases and artifacts in one
oldest-first list, keeping pinned chats on the chat endpoints. Pinning rejects unauthenticated
callers, unknown resource types (422) and missing targets (404), is idempotent without duplicating
entries or changing `created_at`, reflects live title and folder icon updates and stays in sync
with `/api/v1/notes/{id}`, `/api/v1/notes/pinned`, `/api/v1/notes/{id}/pin` and `/api/v1/search`.
Pins belong to the pinning account alone: strangers are refused with 403 and cannot remove another
account's pin, direct and group read grants let a recipient pin until revoked and folder shares
extend to subfolders and items inside the folder until moved out or revoked. Unpinning needs no
current read access so a revoked or feature-disabled pin can always be removed. Deleting a pinned
resource, deleting a folder tree (with or without its contents) or deleting an account removes its
pins without breaking `GET /api/v1/pins/`. Turning off a feature or revoking its user permission
hides that type from `GET /api/v1/pins/` and blocks new pins while leaving other types intact.
Fix 03c66b8dbf (open-webui/open-webui#36495) includes other users' private folders, notes,
canvases and artifacts pinned by an admin in `GET /api/v1/pins/` and `GET /api/v1/notes/pinned`
while keeping them isolated from the owner and hidden from non-admins whose access was revoked.

Discriminates: passes on dev 73cc89edb8 (5 of 5). In a backend copy, each of these turned its test
red: reversing the `created_at` sort in `Pins.get_pins` (listing returned newest first); skipping
the per-resource read checks in `pin_resource` (nonexistent targets and stranger pins answered 200
instead of 404/403); dropping `accessible_folder_ids` from the folder query in `Pins.get_pins`
(revoked folder and subfolder pins stayed visible); skipping canvas and artifact cleanup in
`delete_folder_by_id` when `delete_contents=True` (deleted folder's child pins remained); and
skipping `check_resource_enabled` in `get_pins` (pins of disabled features stayed visible). The
admin private-pins regression test passes on 03c66b8dbf (open-webui/open-webui#36495) and fails on
dev 73cc89edb8 (`GET /api/v1/pins/` and `GET /api/v1/notes/pinned` omit private items pinned by an
admin).
"""

from __future__ import annotations

import copy
import uuid

import httpx
import pytest

from harness.access import grant, make_group
from harness.actors import Actor
from harness.artifacts import ARTIFACTS, create_artifact
from harness.canvases import CANVASES, create_canvas

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PINS = "/api/v1/pins"
FOLDERS = "/api/v1/folders"
NOTES = "/api/v1/notes"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"

SHARING_PERMISSIONS = {
    "sharing": {
        "folders": True,
        "notes": True,
        "canvas": True,
        "artifacts": True,
    }
}


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _ok(response: httpx.Response):
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _set_features(admin: Actor, **flags: bool) -> dict:
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        updated = _ok(client.post(ADMIN_CONFIG, json={**current, **flags}))
    for key, expected in flags.items():
        assert updated[key] is expected, f"setting {key}={expected} did not take: {updated}"
    return updated


def _set_feature_permission(admin: Actor, feature: str, allowed: bool) -> None:
    with admin.client() as client:
        current = copy.deepcopy(_ok(client.get(DEFAULT_PERMISSIONS)))
        current.setdefault("features", {})[feature] = allowed
        saved = _ok(client.post(DEFAULT_PERMISSIONS, json=current))
    assert saved["features"][feature] is allowed, (
        f"setting features.{feature}={allowed} did not take: {saved}"
    )


@pytest.fixture
def all_pinnable_features_on(admin, preserve):
    preserve("admin_config")
    _set_features(
        admin,
        ENABLE_FOLDERS=True,
        ENABLE_NOTES=True,
        ENABLE_CANVAS=True,
        ENABLE_ARTIFACTS=True,
    )


def _create_folder(
    owner: Actor,
    name: str | None = None,
    *,
    parent_id: str | None = None,
    meta: dict | None = None,
) -> dict:
    body: dict = {"name": name or f"Folder {_tag()}"}
    if parent_id is not None:
        body["parent_id"] = parent_id
    if meta is not None:
        body["meta"] = meta
    with owner.client() as client:
        return _ok(client.post(f"{FOLDERS}/", json=body))


def _create_note(owner: Actor, title: str | None = None, *, folder_id: str | None = None) -> dict:
    body: dict = {
        "title": title or f"Note {_tag()}",
        "data": {"content": {"md": f"body {_tag()}"}},
    }
    if folder_id is not None:
        body["folder_id"] = folder_id
    with owner.client() as client:
        return _ok(client.post(f"{NOTES}/create", json=body))


def _share_resource(owner: Actor, resource_type: str, resource_id: str, *grants: dict) -> None:
    path = {
        "folder": f"{FOLDERS}/{resource_id}/access/update",
        "note": f"{NOTES}/{resource_id}/access/update",
        "canvas": f"{CANVASES}/{resource_id}/access/update",
        "artifact": f"{ARTIFACTS}/{resource_id}/access/update",
    }[resource_type]
    with owner.client() as client:
        _ok(client.post(path, json={"access_grants": list(grants)}))


def _pin(actor: Actor, resource_type: str, resource_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.post(
            f"{PINS}/",
            json={"resource_type": resource_type, "resource_id": resource_id},
        )


def _unpin(actor: Actor, resource_type: str, resource_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.delete(f"{PINS}/{resource_type}/{resource_id}")


def _list_pins(actor: Actor) -> list[dict]:
    with actor.client() as client:
        return _ok(client.get(f"{PINS}/"))


def _list_pinned_notes(actor: Actor) -> list[dict]:
    with actor.client() as client:
        return _ok(client.get(f"{NOTES}/pinned"))


def _pin_keys(pins: list[dict]) -> list[tuple[str, str]]:
    return [(pin["resource_type"], pin["resource_id"]) for pin in pins]


def test_pinning_lists_all_resource_types_in_order_is_idempotent_and_rejects_bad_targets(
    instance, make_user, all_pinnable_features_on
):
    owner = make_user()
    tag = _tag()

    with httpx.Client(base_url=instance.base_url, timeout=30.0) as anon:
        for method, path, body in (
            ("GET", f"{PINS}/", None),
            ("POST", f"{PINS}/", {"resource_type": "note", "resource_id": "missing"}),
            ("DELETE", f"{PINS}/note/missing", None),
        ):
            refused = anon.request(method, path, json=body)
            assert refused.status_code in (401, 403), (
                f"unauthenticated {method} {path} should be refused, got {refused.status_code}"
            )

    bad_post = _pin(owner, "chat", f"chat-{tag}")
    assert bad_post.status_code == 422, (
        f"unsupported resource_type on POST should return 422, got {bad_post.status_code}: "
        f"{bad_post.text}"
    )
    bad_delete = _unpin(owner, "chat", f"chat-{tag}")
    assert bad_delete.status_code == 422, (
        f"unsupported resource_type on DELETE should return 422, got {bad_delete.status_code}: "
        f"{bad_delete.text}"
    )

    for resource_type in ("folder", "note", "canvas", "artifact"):
        missing = _pin(owner, resource_type, f"missing-{resource_type}-{tag}")
        assert missing.status_code == 404, (
            f"pinning nonexistent {resource_type} should return 404, got {missing.status_code}: "
            f"{missing.text}"
        )

    icon_folder = _create_folder(owner, name=f"Project {tag}", meta={"icon": "📁"})
    plain_folder = _create_folder(owner, name=f"Archive {tag}")
    note = _create_note(owner, title=f"Specs {tag}")
    canvas = create_canvas(owner, title=f"Board {tag}")
    artifact = create_artifact(owner, title=f"Widget {tag}")

    ordered = [
        ("folder", icon_folder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
        ("folder", plain_folder["id"]),
    ]
    for resource_type, resource_id in ordered:
        assert _ok(_pin(owner, resource_type, resource_id)) is True

    initial = _list_pins(owner)
    assert _pin_keys(initial) == ordered, (
        f"GET /api/v1/pins/ should return pinned items oldest first, got {initial}"
    )
    by_key = {(pin["resource_type"], pin["resource_id"]): pin for pin in initial}
    assert by_key[("folder", icon_folder["id"])]["title"] == f"Project {tag}"
    assert by_key[("folder", icon_folder["id"])]["icon"] == "📁"
    assert by_key[("folder", plain_folder["id"])]["title"] == f"Archive {tag}"
    assert by_key[("folder", plain_folder["id"])]["icon"] is None
    assert by_key[("note", note["id"])]["title"] == f"Specs {tag}"
    assert by_key[("note", note["id"])]["icon"] is None
    assert by_key[("canvas", canvas["id"])]["title"] == f"Board {tag}"
    assert by_key[("artifact", artifact["id"])]["title"] == f"Widget {tag}"
    assert all(isinstance(pin["created_at"], int) and pin["created_at"] > 0 for pin in initial)

    # Re-pinning the first item keeps its position and original timestamp without duplicating it.
    first_created_at = initial[0]["created_at"]
    assert _ok(_pin(owner, "folder", icon_folder["id"])) is True
    after_repin = _list_pins(owner)
    assert _pin_keys(after_repin) == ordered, (
        f"re-pinning changed list order or created duplicates: {after_repin}"
    )
    assert after_repin[0]["created_at"] == first_created_at, (
        "re-pinning overwrote the original created_at timestamp"
    )

    # Live title and icon changes show up on the next pin list read.
    with owner.client() as client:
        _ok(
            client.post(
                f"{FOLDERS}/{icon_folder['id']}/update",
                json={"name": f"Renamed Project {tag}", "meta": {"icon": "🚀"}},
            )
        )
        _ok(client.post(f"{NOTES}/{note['id']}/update", json={"title": f"Renamed Specs {tag}"}))
        _ok(
            client.post(f"{CANVASES}/{canvas['id']}/update", json={"title": f"Renamed Board {tag}"})
        )
        _ok(
            client.post(
                f"{ARTIFACTS}/{artifact['id']}/update",
                json={
                    "expected_version_id": artifact["version_id"],
                    "title": f"Renamed Widget {tag}",
                },
            )
        )

    renamed = {(pin["resource_type"], pin["resource_id"]): pin for pin in _list_pins(owner)}
    assert renamed[("folder", icon_folder["id"])]["title"] == f"Renamed Project {tag}"
    assert renamed[("folder", icon_folder["id"])]["icon"] == "🚀"
    assert renamed[("note", note["id"])]["title"] == f"Renamed Specs {tag}"
    assert renamed[("canvas", canvas["id"])]["title"] == f"Renamed Board {tag}"
    assert renamed[("artifact", artifact["id"])]["title"] == f"Renamed Widget {tag}"

    # Note pins stay in sync with /notes/{id}, /notes/pinned, /notes/{id}/pin and /search.
    with owner.client() as client:
        note_detail = _ok(client.get(f"{NOTES}/{note['id']}"))
        assert note_detail["is_pinned"] is True, (
            f"note pinned via /api/v1/pins/ did not report is_pinned=True: {note_detail}"
        )
        pinned_notes = _ok(client.get(f"{NOTES}/pinned"))
        assert [item["id"] for item in pinned_notes] == [note["id"]], (
            f"/api/v1/notes/pinned missed note pinned via /api/v1/pins/: {pinned_notes}"
        )
        search_hits = _ok(client.get("/api/v1/search", params={"q": tag, "kind": "note"}))["items"]
        matched_note = [item for item in search_hits if item["id"] == f"note:{note['id']}"]
        assert len(matched_note) == 1 and matched_note[0]["pinned"] is True, (
            f"/api/v1/search did not mark the pinned note as pinned: {search_hits}"
        )

    assert _ok(_unpin(owner, "note", note["id"])) is True
    assert ("note", note["id"]) not in _pin_keys(_list_pins(owner))
    with owner.client() as client:
        assert _ok(client.get(f"{NOTES}/{note['id']}"))["is_pinned"] is False
        assert _ok(client.get(f"{NOTES}/pinned")) == []
        toggled_on = _ok(client.post(f"{NOTES}/{note['id']}/pin"))
        assert toggled_on["is_pinned"] is True
    assert ("note", note["id"]) in _pin_keys(_list_pins(owner)), (
        "pinning a note through /api/v1/notes/{id}/pin did not appear in /api/v1/pins/"
    )
    with owner.client() as client:
        toggled_off = _ok(client.post(f"{NOTES}/{note['id']}/pin"))
        assert toggled_off["is_pinned"] is False
    assert ("note", note["id"]) not in _pin_keys(_list_pins(owner))

    # Unpin remaining resources and verify unpinning an unpinned item is idempotent.
    for resource_type, resource_id in ordered:
        assert _ok(_unpin(owner, resource_type, resource_id)) is True
    assert _list_pins(owner) == [], "unpinned items still appeared in GET /api/v1/pins/"
    assert _ok(_unpin(owner, "folder", icon_folder["id"])) is True


def test_pins_stay_isolated_per_user_and_follow_direct_and_revoked_grants(
    admin, make_user, all_pinnable_features_on
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    make_group(admin, [owner], permissions=SHARING_PERMISSIONS)
    reader_group = make_group(admin, [reader])

    folder = _create_folder(owner)
    note = _create_note(owner)
    canvas = create_canvas(owner)
    artifact = create_artifact(owner)
    resources = [
        ("folder", folder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    ]

    for resource_type, resource_id in resources:
        assert _ok(_pin(owner, resource_type, resource_id)) is True

    # Strangers cannot pin private resources and cannot remove the owner's pins.
    for resource_type, resource_id in resources:
        refused = _pin(stranger, resource_type, resource_id)
        assert refused.status_code == 403, (
            f"stranger pinning private {resource_type} should get 403, got {refused.status_code}: "
            f"{refused.text}"
        )
        assert _ok(_unpin(stranger, resource_type, resource_id)) is True

    assert _list_pins(stranger) == []
    assert set(_pin_keys(_list_pins(owner))) == set(resources), (
        "stranger's DELETE removed the owner's pins"
    )

    # Share directly (folder, note) and via group (canvas, artifact).
    _share_resource(owner, "folder", folder["id"], grant("user", reader.id, "read"))
    _share_resource(owner, "note", note["id"], grant("user", reader.id, "read"))
    _share_resource(owner, "canvas", canvas["id"], grant("group", reader_group, "read"))
    _share_resource(owner, "artifact", artifact["id"], grant("group", reader_group, "read"))

    assert _list_pins(reader) == [], "owner's pins leaked into reader's pin list after sharing"

    for resource_type, resource_id in resources:
        assert _ok(_pin(reader, resource_type, resource_id)) is True
    assert _pin_keys(_list_pins(reader)) == resources, (
        "reader did not see all four shared resources after pinning them"
    )

    # Revoking access hides every revoked resource from reader's list and blocks re-pinning.
    for resource_type, resource_id in resources:
        _share_resource(owner, resource_type, resource_id)

    assert _list_pins(reader) == [], (
        "revoked resources remained visible in reader's GET /api/v1/pins/"
    )
    assert set(_pin_keys(_list_pins(owner))) == set(resources), (
        "revoking reader's access affected the owner's pins"
    )
    for resource_type, resource_id in resources:
        blocked = _pin(reader, resource_type, resource_id)
        assert blocked.status_code == 403, (
            f"revoked reader pinning {resource_type} should get 403, got {blocked.status_code}: "
            f"{blocked.text}"
        )

    # Removing a pin works even without current access, so re-granting only restores unremoved pins.
    assert _ok(_unpin(reader, "note", note["id"])) is True
    _share_resource(owner, "note", note["id"], grant("user", reader.id, "read"))
    _share_resource(owner, "canvas", canvas["id"], grant("group", reader_group, "read"))

    restored = _pin_keys(_list_pins(reader))
    assert restored == [("canvas", canvas["id"])], (
        f"expected only the unremoved canvas pin to return after re-grant, got {restored}"
    )


def test_folder_share_allows_pinning_nested_resources_until_moved_or_revoked(
    admin, make_user, all_pinnable_features_on
):
    owner, reader = make_user(), make_user()
    make_group(admin, [owner], permissions=SHARING_PERMISSIONS)
    reader_group = make_group(admin, [reader])

    parent = _create_folder(owner, name=f"Workspace {_tag()}")
    subfolder = _create_folder(owner, name=f"Subfolder {_tag()}", parent_id=parent["id"])
    note = _create_note(owner, folder_id=subfolder["id"])
    canvas = create_canvas(owner, folder_id=subfolder["id"])
    artifact = create_artifact(owner, folder_id=parent["id"])

    nested = [
        ("folder", parent["id"]),
        ("folder", subfolder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    ]

    _share_resource(owner, "folder", parent["id"], grant("group", reader_group, "read"))

    for resource_type, resource_id in nested:
        assert _ok(_pin(owner, resource_type, resource_id)) is True
        assert _ok(_pin(reader, resource_type, resource_id)) is True

    assert _pin_keys(_list_pins(reader)) == nested, (
        "reader could not list all pins inherited through the shared folder"
    )

    # Moving the note out of the shared folder removes reader's inherited visibility right away.
    with owner.client() as client:
        _ok(client.post(f"{NOTES}/{note['id']}/folder", json={"folder_id": None}))

    expected_after_move = [item for item in nested if item != ("note", note["id"])]
    assert _pin_keys(_list_pins(reader)) == expected_after_move, (
        "note moved out of shared folder stayed in reader's pins"
    )
    assert _pin_keys(_list_pins(owner)) == nested, (
        "moving the note out of the folder dropped the owner's pin"
    )

    # Revoking the parent folder grant hides the folder, subfolder and remaining children at once.
    _share_resource(owner, "folder", parent["id"])
    assert _list_pins(reader) == [], (
        "revoking the parent folder grant left inherited pins visible to the reader"
    )
    assert _pin_keys(_list_pins(owner)) == nested


def test_deleting_a_pinned_resource_or_folder_tree_removes_its_pins(
    admin, make_user, all_pinnable_features_on
):
    owner, reader = make_user(), make_user()
    make_group(admin, [owner], permissions=SHARING_PERMISSIONS)

    keeper = _create_note(owner, title=f"Keeper {_tag()}")
    assert _ok(_pin(owner, "note", keeper["id"])) is True

    # Standalone deletions clean up both the owner's and the reader's pins.
    folder = _create_folder(owner)
    note = _create_note(owner)
    canvas = create_canvas(owner)
    artifact = create_artifact(owner)
    standalone = [
        ("folder", folder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    ]
    for resource_type, resource_id in standalone:
        _share_resource(owner, resource_type, resource_id, grant("user", reader.id, "read"))
        assert _ok(_pin(owner, resource_type, resource_id)) is True
        assert _ok(_pin(reader, resource_type, resource_id)) is True

    with owner.client() as client:
        _ok(client.delete(f"{NOTES}/{note['id']}/delete"))
        _ok(client.delete(f"{CANVASES}/{canvas['id']}/delete"))
        _ok(client.delete(f"{ARTIFACTS}/{artifact['id']}/delete"))
        _ok(client.delete(f"{FOLDERS}/{folder['id']}", params={"delete_contents": True}))

    assert _pin_keys(_list_pins(owner)) == [("note", keeper["id"])], (
        "deleted standalone resources lingered in owner's pins or broke GET /api/v1/pins/"
    )
    assert _list_pins(reader) == [], (
        "deleted standalone resources lingered in reader's pins or broke GET /api/v1/pins/"
    )

    # Deleting a folder tree with delete_contents=True clears folder, subfolder and child pins.
    tree_del = _create_folder(owner, name=f"DeleteTree {_tag()}")
    sub_del = _create_folder(owner, name=f"DeleteSub {_tag()}", parent_id=tree_del["id"])
    note_del = _create_note(owner, folder_id=sub_del["id"])
    canvas_del = create_canvas(owner, folder_id=sub_del["id"])
    artifact_del = create_artifact(owner, folder_id=tree_del["id"])
    for resource_type, resource_id in (
        ("folder", tree_del["id"]),
        ("folder", sub_del["id"]),
        ("note", note_del["id"]),
        ("canvas", canvas_del["id"]),
        ("artifact", artifact_del["id"]),
    ):
        assert _ok(_pin(owner, resource_type, resource_id)) is True

    with owner.client() as client:
        _ok(client.delete(f"{FOLDERS}/{tree_del['id']}", params={"delete_contents": True}))

    assert _pin_keys(_list_pins(owner)) == [("note", keeper["id"])], (
        "deleting a folder tree with contents left stale pins behind"
    )

    # Deleting a folder tree with delete_contents=False clears folder pins but keeps child pins.
    tree_keep = _create_folder(owner, name=f"KeepTree {_tag()}")
    sub_keep = _create_folder(owner, name=f"KeepSub {_tag()}", parent_id=tree_keep["id"])
    note_keep = _create_note(owner, folder_id=sub_keep["id"])
    canvas_keep = create_canvas(owner, folder_id=sub_keep["id"])
    artifact_keep = create_artifact(owner, folder_id=tree_keep["id"])
    for resource_type, resource_id in (
        ("folder", tree_keep["id"]),
        ("folder", sub_keep["id"]),
        ("note", note_keep["id"]),
        ("canvas", canvas_keep["id"]),
        ("artifact", artifact_keep["id"]),
    ):
        assert _ok(_pin(owner, resource_type, resource_id)) is True

    with owner.client() as client:
        _ok(client.delete(f"{FOLDERS}/{tree_keep['id']}", params={"delete_contents": False}))

    assert _pin_keys(_list_pins(owner)) == [
        ("note", keeper["id"]),
        ("note", note_keep["id"]),
        ("canvas", canvas_keep["id"]),
        ("artifact", artifact_keep["id"]),
    ], "deleting a folder without contents should drop folder pins and keep moved-out child pins"

    # Deleting a user with pins succeeds and leaves the owner's pin on the shared resource intact.
    ephemeral = make_user()
    _share_resource(owner, "note", keeper["id"], grant("user", ephemeral.id, "read"))
    assert _ok(_pin(ephemeral, "note", keeper["id"])) is True
    with admin.client() as client:
        _ok(client.delete(f"/api/v1/users/{ephemeral.id}"))
    assert ("note", keeper["id"]) in _pin_keys(_list_pins(owner))


def test_disabled_features_and_revoked_permissions_hide_and_block_pins_of_that_type(
    admin, make_user, preserve, all_pinnable_features_on
):
    preserve("permissions")
    member = make_user()

    folder = _create_folder(member)
    note = _create_note(member)
    canvas = create_canvas(member)
    artifact = create_artifact(member)
    all_four = [
        ("folder", folder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    ]
    for resource_type, resource_id in all_four:
        assert _ok(_pin(member, resource_type, resource_id)) is True

    admin_note = _create_note(admin)
    assert _ok(_pin(admin, "note", admin_note["id"])) is True

    # Global feature toggles hide only the disabled type and reject new pins for it.
    feature_switches = (
        ("folder", folder["id"], "ENABLE_FOLDERS"),
        ("note", note["id"], "ENABLE_NOTES"),
        ("canvas", canvas["id"], "ENABLE_CANVAS"),
        ("artifact", artifact["id"], "ENABLE_ARTIFACTS"),
    )
    for resource_type, resource_id, flag in feature_switches:
        _set_features(admin, **{flag: False})
        visible = _pin_keys(_list_pins(member))
        expected = [item for item in all_four if item[0] != resource_type]
        assert visible == expected, (
            f"with {flag}=False, GET /api/v1/pins/ should hide {resource_type} and keep the rest, "
            f"got {visible}"
        )
        blocked = _pin(member, resource_type, resource_id)
        assert blocked.status_code == 403, (
            f"pinning {resource_type} with {flag}=False should return 403, "
            f"got {blocked.status_code}: {blocked.text}"
        )
        if resource_type == "artifact":
            # Unpinning stays allowed even while the feature is switched off.
            assert _ok(_unpin(member, "artifact", artifact["id"])) is True
        _set_features(admin, **{flag: True})

    # Re-enabling brings back the unremoved pins; the artifact unpinned while off stays gone.
    assert _pin_keys(_list_pins(member)) == all_four[:-1], (
        "re-enabling features did not restore saved pins or restored an artifact unpinned while off"
    )
    assert _ok(_pin(member, "artifact", artifact["id"])) is True

    # Per-user feature permissions hide and block that type for regular users, not admins.
    permission_keys = (
        ("folder", folder["id"], "folders"),
        ("note", note["id"], "notes"),
        ("canvas", canvas["id"], "canvas"),
        ("artifact", artifact["id"], "artifacts"),
    )
    for resource_type, resource_id, perm_key in permission_keys:
        _set_feature_permission(admin, perm_key, False)
        visible = _pin_keys(_list_pins(member))
        expected = [item for item in all_four if item[0] != resource_type]
        assert visible == expected, (
            f"with features.{perm_key}=False, GET /api/v1/pins/ should hide {resource_type}, "
            f"got {visible}"
        )
        blocked = _pin(member, resource_type, resource_id)
        assert blocked.status_code in (401, 403), (
            f"pinning {resource_type} with features.{perm_key}=False should be refused, "
            f"got {blocked.status_code}: {blocked.text}"
        )
        if resource_type == "note":
            assert ("note", admin_note["id"]) in _pin_keys(_list_pins(admin)), (
                "revoking user features.notes permission hid the admin's own pinned note"
            )
        _set_feature_permission(admin, perm_key, True)

    assert _pin_keys(_list_pins(member)) == all_four


@pytest.mark.regression
def test_admin_sees_and_unpins_other_users_private_pinned_resources(
    admin, make_user, all_pinnable_features_on
):
    """open-webui/open-webui#36495: admins must see other users' private items they pinned."""
    owner = make_user()
    admin_user = make_user(role="admin")
    revoked_user = make_user()
    stranger = make_user()
    make_group(admin, [owner], permissions=SHARING_PERMISSIONS)
    tag = _tag()

    folder = _create_folder(owner, name=f"Private Folder {tag}", meta={"icon": "🔒"})
    note = _create_note(owner, title=f"Private Note {tag}")
    canvas = create_canvas(owner, title=f"Private Canvas {tag}")
    artifact = create_artifact(owner, title=f"Private Artifact {tag}")
    resources = [
        ("folder", folder["id"]),
        ("note", note["id"]),
        ("canvas", canvas["id"]),
        ("artifact", artifact["id"]),
    ]

    for resource_type, resource_id in resources:
        assert _ok(_pin(admin_user, resource_type, resource_id)) is True

    admin_pins = _list_pins(admin_user)
    assert _pin_keys(admin_pins) == resources, (
        "admin did not see all four pinned private resources in GET /api/v1/pins/ "
        f"(open-webui/open-webui#36495): {admin_pins}"
    )
    by_key = {(pin["resource_type"], pin["resource_id"]): pin for pin in admin_pins}
    assert by_key[("folder", folder["id"])]["title"] == f"Private Folder {tag}"
    assert by_key[("folder", folder["id"])]["icon"] == "🔒"
    assert by_key[("note", note["id"])]["title"] == f"Private Note {tag}"
    assert by_key[("canvas", canvas["id"])]["title"] == f"Private Canvas {tag}"
    assert by_key[("artifact", artifact["id"])]["title"] == f"Private Artifact {tag}"

    admin_pinned_notes = _list_pinned_notes(admin_user)
    assert [item["id"] for item in admin_pinned_notes] == [note["id"]], (
        "admin did not see pinned private note in GET /api/v1/notes/pinned "
        f"(open-webui/open-webui#36495): {admin_pinned_notes}"
    )
    with admin_user.client() as client:
        assert _ok(client.get(f"{NOTES}/{note['id']}"))["is_pinned"] is True, (
            "admin's GET /api/v1/notes/{id} did not report is_pinned=True for pinned private note"
        )

    # Admin's pins never leak to the item owner or to another regular user without access.
    assert _list_pins(owner) == [], (
        "admin's pins appeared in the resource owner's GET /api/v1/pins/"
    )
    assert _list_pinned_notes(owner) == [], (
        "admin's pinned note appeared in the resource owner's GET /api/v1/notes/pinned"
    )
    with owner.client() as client:
        assert _ok(client.get(f"{NOTES}/{note['id']}"))["is_pinned"] is False, (
            "admin pinning the note marked is_pinned=True for the note owner"
        )

    for resource_type, resource_id in resources:
        refused = _pin(stranger, resource_type, resource_id)
        assert refused.status_code == 403, (
            f"stranger pinning private {resource_type} should get 403, got {refused.status_code}: "
            f"{refused.text}"
        )
    assert _list_pins(stranger) == []
    assert _list_pinned_notes(stranger) == []

    # A regular user who had access, pinned all four and lost access sees none of those pin rows.
    for resource_type, resource_id in resources:
        _share_resource(owner, resource_type, resource_id, grant("user", revoked_user.id, "read"))
        assert _ok(_pin(revoked_user, resource_type, resource_id)) is True
    assert _pin_keys(_list_pins(revoked_user)) == resources
    assert [item["id"] for item in _list_pinned_notes(revoked_user)] == [note["id"]]

    for resource_type, resource_id in resources:
        _share_resource(owner, resource_type, resource_id)

    assert _list_pins(revoked_user) == [], (
        "revoked non-admin still saw orphaned pin rows in GET /api/v1/pins/"
    )
    assert _list_pinned_notes(revoked_user) == [], (
        "revoked non-admin still saw orphaned pinned note in GET /api/v1/notes/pinned"
    )
    assert _pin_keys(_list_pins(admin_user)) == resources, (
        "revoking another user's grants dropped the admin's pinned private resources"
    )

    # Unpinning removes all four items from both /pins/ and /notes/pinned.
    for resource_type, resource_id in resources:
        assert _ok(_unpin(admin_user, resource_type, resource_id)) is True

    assert _list_pins(admin_user) == [], (
        "unpinned private resources still appeared in admin's GET /api/v1/pins/"
    )
    assert _list_pinned_notes(admin_user) == [], (
        "unpinned private note still appeared in admin's GET /api/v1/notes/pinned"
    )
    with admin_user.client() as client:
        assert _ok(client.get(f"{NOTES}/{note['id']}"))["is_pinned"] is False

    # Pinning and unpinning via /notes/{id}/pin stays in sync for private notes too.
    with admin_user.client() as client:
        toggled_on = _ok(client.post(f"{NOTES}/{note['id']}/pin"))
        assert toggled_on["is_pinned"] is True
    assert _pin_keys(_list_pins(admin_user)) == [("note", note["id"])]
    assert [item["id"] for item in _list_pinned_notes(admin_user)] == [note["id"]]
    with admin_user.client() as client:
        toggled_off = _ok(client.post(f"{NOTES}/{note['id']}/pin"))
        assert toggled_off["is_pinned"] is False
    assert _list_pins(admin_user) == []
    assert _list_pinned_notes(admin_user) == []
