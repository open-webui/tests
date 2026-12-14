"""Journey: who may open, rename, share and delete a shared canvas.

With Canvas on, the owner shares a canvas with a reader (read) and a writer (read and write),
directly or through a group, the way the share dialog does. A stranger is refused everything; the
reader may open the canvas and its refs but not rename, share or delete it; the writer may also
rename it, but only the owner and an admin delete it. Every refused change leaves the owner's
canvas as it was. Opening the canvas tells each account whether it may edit, which the canvas page
shows as Read only, and the list shows a shared canvas to the reader and writer and never to a
stranger.

Discriminates: dropping the owner check on delete in a backend copy turns the writer's delete
rows red; the owner's and the admin's delete answered 500 from 4095e2172 until 45c424904.
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import Shareable, attempts, cast_pool, create_shared, reads
from harness.canvases import CANVASES, switch_canvas

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CANVAS = Shareable(
    create_path=f"{CANVASES}/create",
    create_body=lambda: {"title": f"shared {uuid.uuid4().hex[:8]}"},
    access_path=f"{CANVASES}/{{id}}/access/update",
)
OWNERS_CANVAS = reads(f"{CANVASES}/{{id}}")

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
