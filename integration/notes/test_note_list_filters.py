"""Journey: which notes the Notes page lists under each filter, seen through the API.

The page asks `GET /api/v1/notes/search` for its list, with `view_option` for All (none),
Created by you (`created`) and Shared with you (`shared`), and `permission` for Write (none) or
Read Only (`read_only`). An account sees its own notes and the ones it may edit under Write, the
ones it may only read under Read Only, and never a note nobody shared with it; a grant to a
group it is in counts like one to the account. Twin of the filter tests in
e2e/notes/test_notes_page.py.

Discriminates: passes on dev 176d31d1d; in a backend copy, the search ignoring `view_option`
together with the read-only filter listing every readable note turns every row but All with Write
red, and the list defaulting to read in place of write access turns that row, the shared one and
the total red.

The search finds a note by words in its text, and the list shows the words around the match next
to the title (v0.13.5, docs: features/notes). The case with the match deep in the text fails on
dev 1c7d79a6e: the answer holds only the first 1000 characters of the page, so the list has no
excerpt to show (open-webui/open-webui#35556); never built since the excerpt arrived in c3747e844.

The Filter menu's Owner choices come from `GET /api/v1/notes/owners` with the list's access
filter (since dev ee5217819): the account itself first, then everyone whose notes the list can
show, never an account that shared nothing with it; picking owners sends `owner_ids`, and the list
keeps only their notes. Since dev 71dae0210 the search also takes Obsidian's operators:
`folder:"name"` for the notes in a folder and `[property:value]` (or `[property]` for any value)
for a note property of any type, next to the words searched for. In backend copies of dev
55b4ea435, the owner list ignoring the access filter turns the owner test red, the search ignoring
`owner_ids` turns it red too, and the search dropping the operators instead of applying them turns
the operator test red.

On SQLite, the default database, `[reviewed:true]` and `[reviewed:false]` find no note with that
checkbox property on dev 55b4ea435, since SQLite hands a stored true or false back as 1 or 0, so
the checkbox test is red there; it passes on Postgres. Never built since 71dae0210, reported as
open-webui/open-webui#36384.
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import grant, make_group
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _create_note(owner: Actor, title: str, grants: list[dict] | None = None) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": title,
                "data": {"content": {"md": title}},
                "access_grants": grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


@pytest.fixture
def notes_around(make_user, admin) -> tuple[Actor, dict[str, str]]:
    """An account with its own note, notes shared with it to edit and to read, and a stranger's."""
    viewer, other = make_user(), make_user()
    group_id = make_group(admin, [viewer])
    tag = uuid.uuid4().hex[:6]
    to_edit = [grant("user", viewer.id, "read"), grant("user", viewer.id, "write")]
    group_edit = [grant("group", group_id, "read"), grant("group", group_id, "write")]
    ids = {
        "own": _create_note(viewer, f"own {tag}"),
        "edit": _create_note(other, f"edit {tag}", to_edit),
        "group edit": _create_note(other, f"group edit {tag}", group_edit),
        "read": _create_note(other, f"read {tag}", [grant("user", viewer.id, "read")]),
        "group read": _create_note(other, f"group read {tag}", [grant("group", group_id, "read")]),
        "private": _create_note(other, f"private {tag}"),
    }
    return viewer, ids


def _listed(viewer: Actor, ids: dict[str, str], **params: str) -> set[str]:
    with viewer.client() as client:
        found = client.get("/api/v1/notes/search", params=params)
    assert found.status_code == 200, found.text
    names = {note_id: name for name, note_id in ids.items()}
    return {names[item["id"]] for item in found.json()["items"] if item["id"] in names}


@pytest.mark.parametrize(
    "params, expected",
    [
        ({}, {"own", "edit", "group edit"}),
        ({"permission": "read_only"}, {"read", "group read"}),
        ({"view_option": "created"}, {"own"}),
        ({"view_option": "shared"}, {"edit", "group edit"}),
        ({"view_option": "shared", "permission": "read_only"}, {"read", "group read"}),
    ],
    ids=["all-write", "all-read-only", "created", "shared-write", "shared-read-only"],
)
def test_each_filter_lists_the_notes_it_names(notes_around, params, expected):
    viewer, ids = notes_around

    assert _listed(viewer, ids, **params) == expected


def test_the_total_counts_what_the_filter_keeps(notes_around):
    viewer, ids = notes_around

    with viewer.client() as client:
        shared = client.get("/api/v1/notes/search", params={"view_option": "shared"}).json()

    assert shared["total"] == len(shared["items"]) == 2


@pytest.mark.parametrize("filler", [0, 3000], ids=["near the start", "deep in the text"])
def test_the_search_finds_a_note_by_its_text_and_answers_with_the_words_around_it(
    make_user, filler
):
    owner = make_user()
    phrase = f"kingfisher {uuid.uuid4().hex[:8]} nests"
    padding = "The river runs past the old mill. " * (filler // 34)
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": "River walk", "data": {"content": {"md": f"{padding}A {phrase} here."}}},
        )
        assert created.status_code == 200, created.text
        other = client.post(
            "/api/v1/notes/create",
            json={"title": "Shopping", "data": {"content": {"md": "bread and milk"}}},
        )
        assert other.status_code == 200, other.text
        found = client.get("/api/v1/notes/search", params={"query": phrase})
    assert found.status_code == 200, found.text

    items = found.json()["items"]
    assert [item["id"] for item in items] == [created.json()["id"]], (
        f"searching a phrase from the note's text did not list exactly that note: {items}"
    )
    shown = items[0]["data"]["content"]["md"]
    assert phrase in shown, (
        f"the search answer leaves out the text around the match, so no excerpt can show: "
        f"{shown[-200:]!r}"
    )


def _owner_ids(viewer: Actor, **params: str) -> list[str]:
    with viewer.client() as client:
        owners = client.get("/api/v1/notes/owners", params=params)
    assert owners.status_code == 200, owners.text
    return [owner["id"] for owner in owners.json()]


def test_the_owner_filter_offers_the_owners_of_the_listed_notes_you_first(make_user):
    tag = uuid.uuid4().hex[:6]
    viewer = make_user(name=f"Zoe {tag}")
    editor_owner, reader_owner = make_user(name=f"Amy {tag}"), make_user(name=f"Bob {tag}")
    stranger = make_user(name=f"Ann {tag}")
    to_edit = [grant("user", viewer.id, "read"), grant("user", viewer.id, "write")]
    ids = {
        "own": _create_note(viewer, f"own {tag}"),
        "edit": _create_note(editor_owner, f"edit {tag}", to_edit),
        "read": _create_note(reader_owner, f"read {tag}", [grant("user", viewer.id, "read")]),
        "private": _create_note(stranger, f"private {tag}"),
    }
    cast = {viewer.id, editor_owner.id, reader_owner.id, stranger.id}

    offered = _owner_ids(viewer)
    offered_read_only = _owner_ids(viewer, permission="read_only")

    assert offered[:1] == [viewer.id], (
        f"the owner filter does not offer the account first: {offered}"
    )
    assert [owner for owner in offered if owner in cast] == [viewer.id, editor_owner.id], (
        f"the owner filter does not offer exactly the owners of the listed notes: {offered}"
    )
    assert [owner for owner in offered_read_only if owner in cast] == [reader_owner.id], (
        f"under Read Only the owner filter offers other owners: {offered_read_only}"
    )
    assert _listed(viewer, ids, owner_ids=[editor_owner.id]) == {"edit"}
    assert _listed(viewer, ids, owner_ids=[viewer.id, editor_owner.id]) == {"own", "edit"}
    assert _listed(viewer, ids, owner_ids=[reader_owner.id], permission="read_only") == {"read"}
    with viewer.client() as client:
        unshared = client.get("/api/v1/notes/search", params={"owner_ids": [stranger.id]})
    assert unshared.status_code == 200, unshared.text
    assert unshared.json()["items"] == [], (
        f"picking an owner who shared nothing listed their notes: {unshared.json()['items']}"
    )


def test_the_search_narrows_by_folder_and_property_operators(make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    folder_name = f"Road trip {tag}"
    with owner.client() as client:
        folder = client.post("/api/v1/folders/", json={"name": folder_name})
        assert folder.status_code == 200, folder.text
        filed = client.post(
            "/api/v1/notes/create",
            json={
                "title": f"Fuel stops {tag}",
                "data": {"content": {"md": "fuel stops on the way"}},
                "folder_id": folder.json()["id"],
            },
        )
        assert filed.status_code == 200, filed.text
    ids = {
        "filed": filed.json()["id"],
        "loose": _create_note(owner, f"fuel prices {tag}"),
        "done": _create_note(owner, f"Done task {tag}"),
        "open": _create_note(owner, f"Open task {tag}"),
    }
    properties = {
        "done": {
            "status": {"type": "text", "value": "done"},
            "priority": {"type": "number", "value": 2},
            "labels": {"type": "list", "value": ["web", "api"]},
        },
        "open": {
            "status": {"type": "text", "value": "in progress"},
            "priority": {"type": "number", "value": 3},
            "labels": {"type": "list", "value": ["mobile"]},
        },
    }
    with owner.client() as client:
        for name, fields in properties.items():
            stored = client.post(
                f"/api/v1/notes/{ids[name]}/update", json={"meta": {"properties": fields}}
            )
            assert stored.status_code == 200, stored.text

    found = {
        query: _listed(owner, ids, query=query)
        for query in (
            f'folder:"{folder_name}"',
            f'fuel folder:"{folder_name}"',
            f'prices folder:"{folder_name}"',
            "[status:done]",
            "[status]",
            f"[status:done] {tag}",
            "[status:done] fuel",
            "[priority:2]",
            "[labels:web]",
        )
    }

    assert found == {
        f'folder:"{folder_name}"': {"filed"},
        f'fuel folder:"{folder_name}"': {"filed"},
        f'prices folder:"{folder_name}"': set(),
        "[status:done]": {"done"},
        "[status]": {"done", "open"},
        f"[status:done] {tag}": {"done"},
        "[status:done] fuel": set(),
        "[priority:2]": {"done"},
        "[labels:web]": {"done"},
    }, f"a search operator listed the wrong notes: {found}"


def test_the_property_search_finds_a_checkbox_by_true_or_false(make_user):
    """Red on SQLite on dev, reported as open-webui/open-webui#36384."""
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    ids = {
        "checked": _create_note(owner, f"Checked {tag}"),
        "clear": _create_note(owner, f"Clear {tag}"),
    }
    with owner.client() as client:
        for name, value in (("checked", True), ("clear", False)):
            stored = client.post(
                f"/api/v1/notes/{ids[name]}/update",
                json={"meta": {"properties": {"reviewed": {"type": "checkbox", "value": value}}}},
            )
            assert stored.status_code == 200, stored.text

    found = {
        query: _listed(owner, ids, query=query) for query in ("[reviewed:true]", "[reviewed:false]")
    }

    assert found == {"[reviewed:true]": {"checked"}, "[reviewed:false]": {"clear"}}, (
        f"searching a checkbox property by true or false listed the wrong notes: {found}"
    )
