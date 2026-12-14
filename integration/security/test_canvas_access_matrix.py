"""Journey: who may open, rename, share and delete a shared canvas.

With Canvas on, the owner shares a canvas with a reader (read) and a writer (read and write),
directly or through a group, the way the share dialog does. A stranger is refused everything; the
reader may open the canvas and its refs but not rename, share or delete it; the writer may also
rename it, but only the owner and an admin delete it. Every refused change leaves the owner's
canvas as it was. Opening the canvas tells each account whether it may edit, which the canvas page
shows as Read only, and the list shows a shared canvas to the reader and writer and never to a
stranger. Sharing takes the Canvas sharing permission (`USER_PERMISSIONS_CANVAS_ALLOW_SHARING`,
off by default since 3e890e2f1). Without it a user's share is refused and nobody gains access.
Once the admin grants it, the same share goes through. An admin shares either way.

Discriminates: dropping the owner check on delete in a backend copy turns the writer's delete
rows red; the owner's and the admin's delete answered 500 from 4095e2172 until 45c424904. In a
backend copy that checks the Notes sharing permission for canvases again, as before 3e890e2f1,
the refused share goes through and the permission test turns red. In one that checks a
permission nobody holds, the share after the grant is refused and it turns red too.
"""

from __future__ import annotations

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
