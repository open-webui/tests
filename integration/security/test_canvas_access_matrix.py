"""Journey: who may open, rename, share and delete a shared canvas.

With Canvas on, the owner shares a canvas with a reader (read) and a writer (read and write),
directly or through a group, the way the share dialog does. A stranger is refused everything; the
reader may open the canvas and its refs but not rename, share or delete it; the writer may also
rename it, but only the owner and an admin delete it. Every refused change leaves the owner's
canvas as it was. Opening the canvas tells each account whether it may edit, which the canvas page
shows as Read only, and the list shows a shared canvas to the reader and writer and never to a
stranger. Sharing takes the Canvas sharing permission (`USER_PERMISSIONS_CANVAS_ALLOW_SHARING`,
off by default since 3e890e2f1). Without it a user's share is refused and nobody gains access.
Once the admin grants it, the same share goes through. An admin shares either way. A file uploaded
with `meta.data.canvas_id` (6f49c12d5) is readable by anyone who can read the canvas, never
writable, renameable or deletable by canvas grantees, refused to strangers, and lost once canvas
read access is revoked.

Discriminates: dropping the owner check on delete in a backend copy turns the writer's delete
rows red; the owner's and the admin's delete answered 500 from 4095e2172 until 45c424904. In a
backend copy that checks the Notes sharing permission for canvases again, as before 3e890e2f1,
the refused share goes through and the permission test turns red. In one that checks a
permission nobody holds, the share after the grant is refused and it turns red too. On dev
5168c0b61, dropping the `access_type == 'read'` check from the canvas branch of
`has_access_to_file` turns the canvas file test red (a canvas reader overwrites the owner's file).
"""

from __future__ import annotations

import base64
import json
import uuid

import httpx
import pytest

from harness.access import Shareable, attempts, cast_pool, create_shared, grant, make_group, reads
from harness.actors import Actor
from harness.canvases import CANVASES, create_canvas, switch_canvas

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CANVAS = Shareable(
    create_path=f"{CANVASES}/create",
    create_body=lambda: {"title": f"shared {uuid.uuid4().hex[:8]}"},
    access_path=f"{CANVASES}/{{id}}/access/update",
)
OWNERS_CANVAS = reads(f"{CANVASES}/{{id}}")
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"

REFUSED, ALLOWED = 403, 200
READ = {"owner": ALLOWED, "stranger": REFUSED, "reader": ALLOWED, "writer": ALLOWED}
WRITE = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED, "writer": ALLOWED}
# whether a writer may share as well is left open: the page offers Share to the owner only
SHARE = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED}
OWNER_ONLY = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED, "writer": REFUSED}

# method, path, body, what each account gets
MATRIX = [
    ("GET", f"{CANVASES}/{{id}}", None, READ),
    ("GET", f"{CANVASES}/{{id}}/refs", None, READ),
    ("POST", f"{CANVASES}/{{id}}/update", {"title": "renamed"}, WRITE),
    ("POST", f"{CANVASES}/{{id}}/access/update", {"access_grants": []}, SHARE),
    ("DELETE", f"{CANVASES}/{{id}}/delete", None, OWNER_ONLY),
]


@pytest.fixture(scope="module")
def role_cast(instance, admin):
    return cast_pool(CANVAS, instance, admin)


@pytest.fixture(autouse=True)
def canvas_on(admin, preserve):
    preserve("admin_config")
    switch_canvas(admin, True)


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize(
    "method, path, body, expected", MATRIX, ids=[f"{row[0]} {row[1]}" for row in MATRIX]
)
def test_each_account_gets_what_its_grant_allows(method, path, body, expected, via, role_cast):
    accounts = role_cast(via)

    answered = attempts(accounts, method, path, body, look=OWNERS_CANVAS)

    statuses = {
        role: attempt.status
        for role, attempt in answered.items()
        if role in expected or role == "admin"
    }
    assert statuses == {**expected, "admin": ALLOWED}, f"{method} {path} shared via {via}"
    for role, attempt in answered.items():
        if attempt.status != ALLOWED:
            assert attempt.after == attempt.before, f"a refused {role} changed the owner's canvas"


@pytest.mark.parametrize("via", ["user", "group"])
def test_each_account_is_told_whether_it_may_edit_and_sees_the_canvas_listed(via, role_cast):
    accounts = role_cast(via)
    canvas_id = create_shared(accounts)

    told, listed = {}, {}
    for role in ("owner", "reader", "writer", "stranger"):
        with accounts.actor(role).client() as client:
            opened = client.get(f"{CANVASES}/{canvas_id}")
            found = client.get(f"{CANVASES}/search")
        assert found.status_code == 200, found.text
        told[role] = opened.json().get("write_access") if opened.status_code == 200 else None
        listed[role] = canvas_id in [canvas["id"] for canvas in found.json()["items"]]

    assert told == {"owner": True, "reader": False, "writer": True, "stranger": None}, (
        f"opening the canvas tells the accounts they may edit: {told}"
    )
    assert listed == {"owner": True, "reader": True, "writer": True, "stranger": False}, (
        f"the canvas list shows the shared canvas to: {listed}"
    )


def _share_for_reading(owner: Actor, canvas_id: str, reader: Actor) -> httpx.Response:
    with owner.client() as client:
        return client.post(
            f"{CANVASES}/{canvas_id}/access/update",
            json={"access_grants": [grant("user", reader.id, "read")]},
        )


def _opens(actor: Actor, canvas_id: str) -> bool:
    with actor.client() as client:
        opened = client.get(f"{CANVASES}/{canvas_id}")
    assert opened.status_code in (ALLOWED, REFUSED), opened.text
    return opened.status_code == ALLOWED


def test_a_user_shares_a_canvas_only_once_the_admin_grants_canvas_sharing(
    admin, make_user, preserve
):
    preserve("permissions")
    with admin.client() as client:
        current = client.get(DEFAULT_PERMISSIONS)
        assert current.status_code == 200, current.text
        permissions = current.json()
        permissions["sharing"]["canvas"] = False
        saved = client.post(DEFAULT_PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text
    owner, reader = make_user(), make_user()
    canvas = create_canvas(owner)

    refused = _share_for_reading(owner, canvas["id"], reader)
    assert refused.status_code == REFUSED, (
        f"a user without Canvas sharing shared a canvas: {refused.status_code} {refused.text}"
    )
    assert not _opens(reader, canvas["id"]), "a refused share still let the reader open the canvas"

    make_group(admin, [owner], {"sharing": {"canvas": True}})
    shared = _share_for_reading(owner, canvas["id"], reader)
    assert shared.status_code == ALLOWED, (
        f"the admin granted Canvas sharing and the share was still refused: {shared.text}"
    )
    assert _opens(reader, canvas["id"]), "the reader cannot open the canvas shared with them"

    admins_canvas = create_canvas(admin)
    by_admin = _share_for_reading(admin, admins_canvas["id"], reader)
    assert by_admin.status_code == ALLOWED, (
        f"with Canvas sharing off for users an admin was refused sharing too: {by_admin.text}"
    )
    assert _opens(reader, admins_canvas["id"]), "the reader cannot open the admin's shared canvas"


# minimal valid 1x1 PNG, as uploaded onto a canvas image node
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
)


def test_a_file_uploaded_to_a_canvas_is_read_only_for_canvas_readers_and_lost_on_revoke(
    admin, make_user
):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], {"sharing": {"canvas": True}})
    canvas = create_canvas(owner, f"Images {uuid.uuid4().hex[:8]}")
    canvas_id = canvas["id"]

    with owner.client() as client:
        shared = client.post(
            f"{CANVASES}/{canvas_id}/access/update",
            json={
                "access_grants": [
                    grant("user", reader.id, "read"),
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                ]
            },
        )
        assert shared.status_code == ALLOWED, shared.text
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "false"},
            data={"metadata": json.dumps({"canvas_id": canvas_id})},
            files={"file": ("diagram.png", PNG_1X1, "image/png")},
        )
    assert uploaded.status_code == ALLOWED, uploaded.text
    file_info = uploaded.json()
    file_id = file_info["id"]
    assert ((file_info.get("meta") or {}).get("data") or {}).get("canvas_id") == canvas_id, (
        f"the uploaded file did not record canvas_id in meta.data: {file_info}"
    )

    for actor, role in ((owner, "owner"), (reader, "reader"), (writer, "writer")):
        with actor.client() as client:
            fetched = client.get(f"/api/v1/files/{file_id}/content")
            meta = client.get(f"/api/v1/files/{file_id}")
        assert fetched.status_code == ALLOWED and fetched.content == PNG_1X1, (
            f"the canvas {role} could not read the canvas file: {fetched.status_code}"
        )
        assert meta.status_code == ALLOWED, (
            f"the canvas {role} could not read file info: {meta.text}"
        )

    for actor, role in ((reader, "reader"), (writer, "writer"), (stranger, "stranger")):
        with actor.client() as client:
            update = client.post(
                f"/api/v1/files/{file_id}/data/content/update", json={"content": "tampered"}
            )
            rename = client.post(f"/api/v1/files/{file_id}/rename", json={"filename": "stolen.png"})
            delete = client.delete(f"/api/v1/files/{file_id}")
        assert update.status_code in (403, 404), (
            f"a canvas {role} overwrote the owner's file: {update.status_code} {update.text}"
        )
        assert rename.status_code in (403, 404), (
            f"a canvas {role} renamed the owner's file: {rename.status_code} {rename.text}"
        )
        assert delete.status_code in (403, 404), (
            f"a canvas {role} deleted the owner's file: {delete.status_code} {delete.text}"
        )

    with stranger.client() as client:
        stranger_content = client.get(f"/api/v1/files/{file_id}/content")
        stranger_meta = client.get(f"/api/v1/files/{file_id}")
    assert stranger_content.status_code in (403, 404), (
        f"a stranger downloaded a private canvas file: {stranger_content.status_code}"
    )
    assert stranger_meta.status_code in (403, 404), (
        f"a stranger read metadata of a private canvas file: {stranger_meta.status_code}"
    )

    with owner.client() as client:
        revoked = client.post(f"{CANVASES}/{canvas_id}/access/update", json={"access_grants": []})
    assert revoked.status_code == ALLOWED, revoked.text

    for actor, role in ((reader, "revoked reader"), (writer, "revoked writer")):
        with actor.client() as client:
            after_content = client.get(f"/api/v1/files/{file_id}/content")
            after_meta = client.get(f"/api/v1/files/{file_id}")
        assert after_content.status_code in (403, 404), (
            f"a {role} still downloaded the canvas file after revoke: {after_content.status_code}"
        )
        assert after_meta.status_code in (403, 404), (
            f"a {role} still read metadata after revoke: {after_meta.status_code}"
        )

    with owner.client() as client:
        still_intact = client.get(f"/api/v1/files/{file_id}/content")
        still_named = client.get(f"/api/v1/files/{file_id}")
        cleaned = client.delete(f"/api/v1/files/{file_id}")
    assert still_intact.status_code == ALLOWED and still_intact.content == PNG_1X1
    assert still_named.json()["filename"] == "diagram.png"
    assert cleaned.status_code == ALLOWED, cleaned.text
