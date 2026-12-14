"""Journey: who may read, change, share, pin and delete a shared note.

The owner shares a note with a reader (read) and a writer (read and write), directly or through
a group, the way the share dialog does. A stranger is refused everything; the reader may open
and pin the note but not change its text or pages, share or delete it; the writer and the admin
may do all of it. Every refused write leaves the owner's note as it was.

Discriminates: in a backend copy, dropping the owner-or-write check from the note update
handler turns the `/update` and `/pages/update` rows red (the stranger and the reader get 200),
and asking for
`read` instead of `write` in the delete handler turns the `/delete` rows red (the reader gets
200).

Since dev 71dae0210 a note also answers with its backlinks and a page's versions to anyone who
may open it, and only someone who may edit it restores a version. In a backend copy of dev
55b4ea435, the restore without the write check turns the restore rows red (the reader gets 200),
and the backlinks read without the read check turn that row red (the stranger gets 200).
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import Shareable, attempts, cast_pool, reads
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

NOTE = Shareable(
    create_path="/api/v1/notes/create",
    create_body=lambda: {"title": f"shared {uuid.uuid4().hex[:8]}", "data": {"content": {}}},
    access_path="/api/v1/notes/{id}/access/update",
)
OWNERS_NOTE = reads("/api/v1/notes/{id}")

REFUSED, ALLOWED = 403, 200
READ = {"owner": ALLOWED, "stranger": REFUSED, "reader": ALLOWED, "writer": ALLOWED}
WRITE = {"owner": ALLOWED, "stranger": REFUSED, "reader": REFUSED, "writer": ALLOWED}
RENAME_PAGE = {"action": "rename", "page_id": "main", "title": "renamed page", "revision": 0}

# method, path, body, what each account gets
MATRIX = [
    ("GET", "/api/v1/notes/{id}", None, READ),
    ("POST", "/api/v1/notes/{id}/pin", None, READ),
    ("POST", "/api/v1/notes/{id}/update", {"title": "renamed"}, WRITE),
    ("POST", "/api/v1/notes/{id}/pages/update", RENAME_PAGE, WRITE),
    ("POST", "/api/v1/notes/{id}/access/update", {"access_grants": []}, WRITE),
    ("DELETE", "/api/v1/notes/{id}/delete", None, WRITE),
    ("GET", "/api/v1/notes/{id}/backlinks?page_id=main", None, READ),
    ("GET", "/api/v1/notes/{id}/history?page_id=main", None, READ),
]
# routes on one version of the note's first page
VERSION_MATRIX = [
    ("GET", "/api/v1/notes/{id}/history/{history_id}", READ),
    ("POST", "/api/v1/notes/{id}/history/{history_id}/restore", WRITE),
]


@pytest.fixture(scope="module")
def role_cast(instance, admin):
    return cast_pool(NOTE, instance, admin)


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize(
    "method, path, body, expected", MATRIX, ids=[f"{row[0]} {row[1]}" for row in MATRIX]
)
def test_each_account_gets_what_its_grant_allows(method, path, body, expected, via, role_cast):
    accounts = role_cast(via)

    answered = attempts(accounts, method, path, body, look=OWNERS_NOTE)

    assert {role: attempt.status for role, attempt in answered.items()} == {
        **expected,
        "admin": ALLOWED,
    }, f"{method} {path} shared via {via}"
    for role, attempt in answered.items():
        if attempt.status != ALLOWED:
            assert attempt.after == attempt.before, f"a refused {role} changed the owner's note"


def _with_a_version(owner: Actor, note_id: str) -> dict:
    """Replace the first page twice, so its first text is kept as a version."""
    with owner.client() as client:
        for text in ("first text", "second text"):
            written = client.post(
                f"/api/v1/notes/{note_id}/update", json={"data": {"content": {"md": text}}}
            )
            assert written.status_code == 200, written.text
        versions = client.get(f"/api/v1/notes/{note_id}/history", params={"page_id": "main"})
    assert versions.status_code == 200, versions.text
    assert versions.json(), "replacing the page kept no version"
    return {"history_id": versions.json()[0]["id"]}


@pytest.mark.parametrize("via", ["user", "group"])
@pytest.mark.parametrize(
    "method, path, expected", VERSION_MATRIX, ids=[f"{row[0]} {row[1]}" for row in VERSION_MATRIX]
)
def test_each_account_gets_what_its_grant_allows_on_a_version(
    method, path, expected, via, role_cast
):
    accounts = role_cast(via)

    answered = attempts(accounts, method, path, setup=_with_a_version, look=OWNERS_NOTE)

    assert {role: attempt.status for role, attempt in answered.items()} == {
        **expected,
        "admin": ALLOWED,
    }, f"{method} {path} shared via {via}"
    for role, attempt in answered.items():
        if attempt.status != ALLOWED:
            assert attempt.after == attempt.before, f"a refused {role} changed the owner's note"
