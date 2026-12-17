"""Journey: filtering the Library lists (Notes, Canvases and Artifacts) by folder.

Since dev 9194be3309 and 5a079eeb05, the Notes, Canvases and Artifacts search endpoints
(`GET /api/v1/notes/search`, `GET /api/v1/canvases/search` and `GET /api/v1/artifacts/search`)
plus the Notes tag filter (`GET /api/v1/notes/tags`) accept `folder_id`. Passing a folder id
lists only accessible items directly in that folder (not its subfolders). Passing `folder_id=none`
lists only accessible items in no folder the caller can open: unfiled items and items shared from
another user's private folder, while excluding items inside the caller's own folders or inside
folders shared with the caller directly, via a parent folder or via a group. Moving an item into,
between or back out of folders, deleting its folder without deleting contents or revoking a folder
share while keeping item access updates `folder_id=none`, `folder_id=<id>` and `notes/tags`
immediately. Items other tests on the shared instance shared with everyone rightly show in every
account's unfiltered and unfiled lists, so the checks leave them out.

Discriminates: passes on dev 73cc89edb8 (10 of 10, 5 consecutive runs plus 2 parallel runs) and on
dev 2e94d3c1fc, also after other tests left public notes, canvases and artifacts. In
backend copies of it: treating `folder_id=none` as literal equality (pre-9194be3309/5a079eeb05)
turns all 10 tests red; dropping `folder_id` from the notes, canvases and artifacts search routers
turns all 10 tests red; restricting `folder_id=none` to `IS NULL` alone turns the note-tag test
and all three multi-user tests red (4 of 10); and ignoring `folder_id` in `Notes.get_tag_counts`
turns the note-tag test red.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable

import httpx
import pytest

from harness.access import grant, make_group
from harness.actors import Actor
from harness.artifacts import ARTIFACTS, DEFAULT_HTML, put_op
from harness.canvases import CANVASES

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
SHARING_ALL = {
    "sharing": {
        "folders": True,
        "notes": True,
        "canvas": True,
        "artifacts": True,
    },
    "features": {
        "notes": True,
        "folders": True,
        "canvas": True,
        "artifacts": True,
    },
}


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _tag() -> str:
    return uuid.uuid4().hex[:8]


def _read_write(principal_type: str, principal_id: str) -> list[dict]:
    return [
        grant(principal_type, principal_id, "read"),
        grant(principal_type, principal_id, "write"),
    ]


def _create_folder(owner: Actor, name: str = "", parent_id: str | None = None) -> str:
    body: dict = {"name": name or f"Folder {_tag()}"}
    if parent_id is not None:
        body["parent_id"] = parent_id
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json=body))["id"]


def _share_folder(owner: Actor, folder_id: str, grants: list[dict]) -> None:
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={"access_grants": grants},
            )
        )


def _create_note(
    owner: Actor,
    title: str,
    folder_id: str | None = None,
    grants: list[dict] | None = None,
) -> str:
    body: dict = {
        "title": title,
        "data": {"content": {"md": title}},
        "access_grants": grants or [],
    }
    if folder_id is not None:
        body["folder_id"] = folder_id
    with owner.client() as client:
        return _ok(client.post("/api/v1/notes/create", json=body))["id"]


def _create_canvas(
    owner: Actor,
    title: str,
    folder_id: str | None = None,
    grants: list[dict] | None = None,
) -> str:
    body: dict = {"title": title, "access_grants": grants or []}
    if folder_id is not None:
        body["folder_id"] = folder_id
    with owner.client() as client:
        return _ok(client.post(f"{CANVASES}/create", json=body))["id"]


def _create_artifact(
    owner: Actor,
    title: str,
    folder_id: str | None = None,
    grants: list[dict] | None = None,
) -> str:
    body: dict = {
        "title": title,
        "operations": [put_op("index.html", DEFAULT_HTML)],
        "access_grants": grants or [],
    }
    if folder_id is not None:
        body["folder_id"] = folder_id
    with owner.client() as client:
        return _ok(client.post(f"{ARTIFACTS}/create", json=body))["id"]


@dataclass(frozen=True)
class Kind:
    name: str
    singular: str
    create: Callable[[Actor, str, str | None, list[dict] | None], str]
    search_path: str
    move_path: str
    share_path: str


NOTES = Kind(
    "notes",
    "note",
    _create_note,
    "/api/v1/notes/search",
    "/api/v1/notes/{id}/folder",
    "/api/v1/notes/{id}/access/update",
)
CANVASES_KIND = Kind(
    "canvases",
    "canvas",
    _create_canvas,
    f"{CANVASES}/search",
    f"{CANVASES}/{{id}}/folder",
    f"{CANVASES}/{{id}}/access/update",
)
ARTIFACTS_KIND = Kind(
    "artifacts",
    "artifact",
    _create_artifact,
    f"{ARTIFACTS}/search",
    f"{ARTIFACTS}/{{id}}/folder",
    f"{ARTIFACTS}/{{id}}/access/update",
)

ALL_KINDS = [NOTES, CANVASES_KIND, ARTIFACTS_KIND]


def _kind_ids() -> list[str]:
    return [kind.name for kind in ALL_KINDS]


@pytest.fixture
def library_on(admin, preserve):
    """Enable Notes, Canvases, Artifacts and Folders for the test and restore afterwards."""
    preserve("admin_config")
    with admin.client() as client:
        current = _ok(client.get(ADMIN_CONFIG))
        saved = _ok(
            client.post(
                ADMIN_CONFIG,
                json={
                    **current,
                    "ENABLE_NOTES": True,
                    "ENABLE_CANVAS": True,
                    "ENABLE_ARTIFACTS": True,
                    "ENABLE_FOLDERS": True,
                },
            )
        )
    assert saved["ENABLE_CANVAS"] is True
    assert saved["ENABLE_ARTIFACTS"] is True
    assert saved["ENABLE_FOLDERS"] is True


def _search(actor: Actor, kind: Kind, **params) -> tuple[list[dict], int]:
    """Every row on every page of the search under `params`, and the server's total."""
    rows: list[dict] = []
    with actor.client() as client:
        for page in range(1, 40):
            body = _ok(client.get(kind.search_path, params={**params, "page": page}))
            rows += body["items"]
            if not body["items"] or len(rows) >= body["total"]:
                break
    return rows, body["total"]


def _shared_with_everyone(row: dict) -> bool:
    return any(entry["principal_id"] == "*" for entry in row["access_grants"])


def _labels(actor: Actor, kind: Kind, items: dict[str, str], **params) -> tuple[set[str], int]:
    """Return matched item labels from `items` and the total, leaving out other tests' public items.

    An item another test shared with everyone belongs in every account's unfiltered and unfiled
    lists; any other row from outside `items` fails the test.
    """
    rows, total = _search(actor, kind, **params)
    by_id = {item_id: label for label, item_id in items.items()}
    outside = [row for row in rows if row["id"] not in by_id]
    public_may_show = params.get("folder_id") in (None, "", "none")
    stray = [
        row["title"] for row in outside if not (public_may_show and _shared_with_everyone(row))
    ]
    assert not stray, f"{kind.name} search under {params} listed items outside the test: {stray}"
    matched = {by_id[row["id"]] for row in rows if row["id"] in by_id}
    return matched, total - len(outside)


def _move(actor: Actor, kind: Kind, item_id: str, folder_id: str | None) -> None:
    with actor.client() as client:
        _ok(client.post(kind.move_path.format(id=item_id), json={"folder_id": folder_id}))


def _share_item(actor: Actor, kind: Kind, item_id: str, grants: list[dict]) -> None:
    with actor.client() as client:
        _ok(
            client.post(
                kind.share_path.format(id=item_id),
                json={"access_grants": grants},
            )
        )


def _add_note_tag(actor: Actor, note_id: str, name: str) -> list[dict]:
    with actor.client() as client:
        return _ok(client.post(f"/api/v1/notes/{note_id}/tags", json={"name": name}))


def _note_tag_counts(actor: Actor, **params) -> dict[str, int]:
    with actor.client() as client:
        rows = _ok(client.get("/api/v1/notes/tags", params=params))
    return {row["name"]: row["count"] for row in rows}


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_kind_ids())
def test_folder_filter_separates_unfiled_and_filed_items(library_on, make_user, kind):
    owner = make_user()
    tag = _tag()
    alpha = f"alpha{tag}"
    folder_a = _create_folder(owner, f"Folder A {tag}")
    subfolder_a1 = _create_folder(owner, f"Subfolder A1 {tag}", parent_id=folder_a)
    folder_b = _create_folder(owner, f"Folder B {tag}")
    empty_folder = _create_folder(owner, f"Empty {tag}")

    items = {
        "unfiled_alpha": kind.create(owner, f"Unfiled {alpha}"),
        "unfiled_other": kind.create(owner, f"Unfiled beta {tag}"),
        "in_a": kind.create(owner, f"Filed A {alpha}", folder_a),
        "in_sub_a1": kind.create(owner, f"Filed Sub {tag}", subfolder_a1),
        "in_b": kind.create(owner, f"Filed B {tag}", folder_b),
    }

    cases = [
        ("unfiltered", {}, set(items), 5),
        ("empty folder_id", {"folder_id": ""}, set(items), 5),
        ("folder_id=none", {"folder_id": "none"}, {"unfiled_alpha", "unfiled_other"}, 2),
        ("folder A", {"folder_id": folder_a}, {"in_a"}, 1),
        ("subfolder A1", {"folder_id": subfolder_a1}, {"in_sub_a1"}, 1),
        ("folder B", {"folder_id": folder_b}, {"in_b"}, 1),
        ("empty folder", {"folder_id": empty_folder}, set(), 0),
        ("unknown folder", {"folder_id": f"missing-{tag}"}, set(), 0),
        ("query + folder_id=none", {"query": alpha, "folder_id": "none"}, {"unfiled_alpha"}, 1),
        ("query + folder A", {"query": alpha, "folder_id": folder_a}, {"in_a"}, 1),
        ("query + folder B", {"query": alpha, "folder_id": folder_b}, set(), 0),
    ]
    for label, params, expected, expected_total in cases:
        got, total = _labels(owner, kind, items, **params)
        assert got == expected, (
            f"{kind.name} search under {label} returned {sorted(got)}, expected {sorted(expected)}"
        )
        assert total == expected_total, (
            f"{kind.name} total under {label} was {total}, expected {expected_total}"
        )


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_kind_ids())
def test_moving_an_item_into_between_and_out_of_folders_updates_filters_immediately(
    library_on, make_user, kind
):
    owner = make_user()
    tag = _tag()
    folder_a = _create_folder(owner, f"Folder A {tag}")
    folder_b = _create_folder(owner, f"Folder B {tag}")

    items = {
        "anchor": kind.create(owner, f"Anchor {tag}"),
        "wanderer": kind.create(owner, f"Wanderer {tag}"),
    }

    assert _labels(owner, kind, items, folder_id="none") == ({"anchor", "wanderer"}, 2)
    assert _labels(owner, kind, items, folder_id=folder_a) == (set(), 0)

    _move(owner, kind, items["wanderer"], folder_a)
    assert _labels(owner, kind, items, folder_id="none") == ({"anchor"}, 1), (
        f"moving a {kind.singular} into a folder left it in folder_id=none"
    )
    assert _labels(owner, kind, items, folder_id=folder_a) == ({"wanderer"}, 1)
    assert _labels(owner, kind, items) == ({"anchor", "wanderer"}, 2)

    _move(owner, kind, items["wanderer"], folder_b)
    assert _labels(owner, kind, items, folder_id=folder_a) == (set(), 0)
    assert _labels(owner, kind, items, folder_id=folder_b) == ({"wanderer"}, 1)
    assert _labels(owner, kind, items, folder_id="none") == ({"anchor"}, 1)

    _move(owner, kind, items["wanderer"], None)
    assert _labels(owner, kind, items, folder_id="none") == ({"anchor", "wanderer"}, 2), (
        f"moving a {kind.singular} back out of a folder did not restore it to folder_id=none"
    )
    assert _labels(owner, kind, items, folder_id=folder_b) == (set(), 0)

    # Deleting a folder with delete_contents=False unfiles its items back into folder_id=none.
    _move(owner, kind, items["wanderer"], folder_a)
    assert _labels(owner, kind, items, folder_id="none") == ({"anchor"}, 1)
    with owner.client() as client:
        _ok(client.delete(f"/api/v1/folders/{folder_a}", params={"delete_contents": False}))
    assert _labels(owner, kind, items, folder_id="none") == ({"anchor", "wanderer"}, 2), (
        f"deleting a folder with delete_contents=False did not return its {kind.name} to unfiled"
    )


def test_note_tags_filter_by_folder_and_update_with_folder_moves_and_sharing(
    library_on, admin, make_user
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    make_group(admin, [owner, reader, stranger], SHARING_ALL)
    tag = _tag()

    folder_a = _create_folder(owner, f"Folder A {tag}")
    subfolder_a1 = _create_folder(owner, f"Subfolder A1 {tag}", parent_id=folder_a)
    folder_b = _create_folder(owner, f"Folder B {tag}")
    empty_folder = _create_folder(owner, f"Empty {tag}")
    shared_ro_folder = _create_folder(owner, f"Shared RO {tag}")
    _share_folder(owner, shared_ro_folder, [grant("user", reader.id, "read")])
    stranger_folder = _create_folder(stranger, f"Stranger Folder {tag}")

    t_unfiled = f"unfiled-{tag}"
    t_common = f"common-{tag}"
    t_folder_a = f"foldera-{tag}"
    t_sub = f"sub-{tag}"
    t_folder_b = f"folderb-{tag}"
    t_ro_unfiled = f"rounfiled-{tag}"
    t_ro_in_shared = f"roshared-{tag}"
    t_ro_in_private = f"roprivate-{tag}"
    t_stranger_unfiled = f"strangerunfiled-{tag}"
    t_stranger_filed = f"strangerfiled-{tag}"

    unfiled_note = _create_note(owner, f"Unfiled {tag}")
    untagged_unfiled = _create_note(owner, f"Untagged unfiled {tag}")
    untagged_in_a = _create_note(owner, f"Untagged A {tag}", folder_a)
    folder_a_note = _create_note(owner, f"Folder A note {tag}", folder_a)
    sub_note = _create_note(owner, f"Sub note {tag}", subfolder_a1)
    folder_b_note = _create_note(owner, f"Folder B note {tag}", folder_b)
    ro_unfiled_note = _create_note(
        owner, f"RO unfiled {tag}", grants=[grant("user", reader.id, "read")]
    )
    ro_shared_note = _create_note(owner, f"RO shared folder {tag}", shared_ro_folder)
    ro_private_note = _create_note(
        owner, f"RO private folder {tag}", folder_a, grants=[grant("user", reader.id, "read")]
    )
    stranger_unfiled = _create_note(stranger, f"Stranger unfiled {tag}")
    stranger_filed = _create_note(stranger, f"Stranger filed {tag}", stranger_folder)

    common_added = _add_note_tag(owner, unfiled_note, t_common)
    t_common_id = next(row["id"] for row in common_added if row["name"] == t_common)
    _add_note_tag(owner, unfiled_note, t_unfiled)
    _add_note_tag(owner, folder_a_note, t_common)
    _add_note_tag(owner, folder_a_note, t_folder_a)
    _add_note_tag(owner, sub_note, t_sub)
    _add_note_tag(owner, folder_b_note, t_folder_b)
    _add_note_tag(owner, ro_unfiled_note, t_ro_unfiled)
    _add_note_tag(owner, ro_shared_note, t_ro_in_shared)
    _add_note_tag(owner, ro_private_note, t_ro_in_private)
    _add_note_tag(stranger, stranger_unfiled, t_stranger_unfiled)
    _add_note_tag(stranger, stranger_filed, t_stranger_filed)

    assert _note_tag_counts(owner) == {
        t_unfiled: 1,
        t_common: 2,
        t_folder_a: 1,
        t_sub: 1,
        t_folder_b: 1,
        t_ro_unfiled: 1,
        t_ro_in_shared: 1,
        t_ro_in_private: 1,
    }
    assert _note_tag_counts(owner, folder_id="none") == {
        t_unfiled: 1,
        t_common: 1,
        t_ro_unfiled: 1,
    }, "notes/tags?folder_id=none leaked tags from filed notes or kept filed counts"
    assert _note_tag_counts(owner, folder_id=folder_a) == {
        t_common: 1,
        t_folder_a: 1,
        t_ro_in_private: 1,
    }
    assert _note_tag_counts(owner, folder_id=subfolder_a1) == {t_sub: 1}
    assert _note_tag_counts(owner, folder_id=folder_b) == {t_folder_b: 1}
    assert _note_tag_counts(owner, folder_id=empty_folder) == {}

    tagged_notes = {
        "unfiled": unfiled_note,
        "untagged_unfiled": untagged_unfiled,
        "in_a": folder_a_note,
        "untagged_in_a": untagged_in_a,
    }
    assert _labels(owner, NOTES, tagged_notes, folder_id="none", tag_ids=[t_common_id]) == (
        {"unfiled"},
        1,
    )
    assert _labels(owner, NOTES, tagged_notes, folder_id=folder_a, tag_ids=[t_common_id]) == (
        {"in_a"},
        1,
    )
    assert _labels(owner, NOTES, tagged_notes, folder_id="none", tag_ids=["none"]) == (
        {"untagged_unfiled"},
        1,
    )
    assert _labels(owner, NOTES, tagged_notes, folder_id=folder_a, tag_ids=["none"]) == (
        {"untagged_in_a"},
        1,
    )

    ro_notes = {
        "ro_unfiled": ro_unfiled_note,
        "ro_shared": ro_shared_note,
        "ro_private": ro_private_note,
    }
    assert _labels(reader, NOTES, ro_notes, permission="read_only", folder_id="none") == (
        {"ro_unfiled", "ro_private"},
        2,
    )
    assert _labels(reader, NOTES, ro_notes, permission="read_only", folder_id=shared_ro_folder) == (
        {"ro_shared"},
        1,
    )
    # Notes other tests shared with everyone bring their own tags into this list.
    reader_unfiled_tags = _note_tag_counts(reader, permission="read_only", folder_id="none")
    assert {name: count for name, count in reader_unfiled_tags.items() if name.endswith(tag)} == {
        t_ro_unfiled: 1,
        t_ro_in_private: 1,
    }
    assert _note_tag_counts(reader, permission="read_only", folder_id=shared_ro_folder) == {
        t_ro_in_shared: 1
    }

    assert _note_tag_counts(stranger, folder_id="none") == {t_stranger_unfiled: 1}
    assert _note_tag_counts(stranger, folder_id=folder_a) == {}

    _move(owner, NOTES, folder_b_note, None)
    assert _note_tag_counts(owner, folder_id="none") == {
        t_unfiled: 1,
        t_common: 1,
        t_ro_unfiled: 1,
        t_folder_b: 1,
    }
    assert _note_tag_counts(owner, folder_id=folder_b) == {}

    _move(owner, NOTES, folder_b_note, folder_a)
    assert t_folder_b not in _note_tag_counts(owner, folder_id="none")
    assert _note_tag_counts(owner, folder_id=folder_a) == {
        t_common: 1,
        t_folder_a: 1,
        t_ro_in_private: 1,
        t_folder_b: 1,
    }


@pytest.mark.parametrize("kind", ALL_KINDS, ids=_kind_ids())
def test_multi_user_folder_filtering_respects_sharing_and_isolation(
    library_on, admin, make_user, kind
):
    owner = make_user()
    member = make_user()
    zero_folder_member = make_user()
    stranger = make_user()
    make_group(admin, [owner, member, zero_folder_member, stranger], SHARING_ALL)
    team = make_group(admin, [member])
    tag = _tag()

    private_folder = _create_folder(owner, f"Private {tag}")
    shared_folder = _create_folder(owner, f"Shared {tag}")
    shared_subfolder = _create_folder(owner, f"Shared Sub {tag}", parent_id=shared_folder)
    group_folder = _create_folder(owner, f"Group Shared {tag}")
    member_folder = _create_folder(member, f"Member Own {tag}")

    _share_folder(owner, shared_folder, _read_write("user", member.id))
    _share_folder(owner, group_folder, _read_write("group", team))

    items = {
        "owner_private_unfiled": kind.create(owner, f"Owner Private Unfiled {tag}"),
        "owner_private_filed": kind.create(owner, f"Owner Private Filed {tag}", private_folder),
        "shared_unfiled": kind.create(
            owner, f"Shared Unfiled {tag}", grants=_read_write("user", member.id)
        ),
        "shared_from_private_folder": kind.create(
            owner,
            f"Shared From Private {tag}",
            private_folder,
            grants=_read_write("user", member.id) + _read_write("user", zero_folder_member.id),
        ),
        "in_shared_folder": kind.create(owner, f"In Shared {tag}", shared_folder),
        "member_in_shared_folder": kind.create(member, f"Member In Shared {tag}", shared_folder),
        "in_shared_subfolder": kind.create(owner, f"In Shared Sub {tag}", shared_subfolder),
        "in_group_folder": kind.create(owner, f"In Group {tag}", group_folder),
        "member_own_unfiled": kind.create(member, f"Member Unfiled {tag}"),
        "member_own_filed": kind.create(member, f"Member Filed {tag}", member_folder),
    }

    assert _labels(owner, kind, items, folder_id="none") == (
        {"owner_private_unfiled", "shared_unfiled"},
        2,
    )
    assert _labels(owner, kind, items, folder_id=private_folder) == (
        {"owner_private_filed", "shared_from_private_folder"},
        2,
    )
    assert _labels(owner, kind, items, folder_id=shared_folder) == (
        {"in_shared_folder", "member_in_shared_folder"},
        2,
    )
    assert _labels(owner, kind, items, folder_id=shared_subfolder) == ({"in_shared_subfolder"}, 1)

    member_unfiled_expected = {
        "member_own_unfiled",
        "shared_unfiled",
        "shared_from_private_folder",
    }
    assert _labels(member, kind, items, folder_id="none") == (member_unfiled_expected, 3), (
        f"member's {kind.name} folder_id=none returned wrong items"
    )
    assert _labels(member, kind, items, folder_id="none", view_option="created") == (
        {"member_own_unfiled"},
        1,
    )
    assert _labels(member, kind, items, folder_id="none", view_option="shared") == (
        {"shared_unfiled", "shared_from_private_folder"},
        2,
    )
    assert _labels(member, kind, items, folder_id="none", owner_ids=[owner.id]) == (
        {"shared_unfiled", "shared_from_private_folder"},
        2,
    )
    assert _labels(member, kind, items, folder_id="none", owner_ids=[member.id]) == (
        {"member_own_unfiled"},
        1,
    )
    assert _labels(member, kind, items, folder_id=shared_folder) == (
        {"in_shared_folder", "member_in_shared_folder"},
        2,
    )
    assert _labels(member, kind, items, folder_id=shared_subfolder) == ({"in_shared_subfolder"}, 1)
    assert _labels(member, kind, items, folder_id=group_folder) == ({"in_group_folder"}, 1)
    assert _labels(member, kind, items, folder_id=member_folder) == ({"member_own_filed"}, 1)

    member_private_probe, _ = _labels(member, kind, items, folder_id=private_folder)
    assert "owner_private_filed" not in member_private_probe, (
        f"member saw owner's private filed {kind.singular} via folder_id"
    )

    # Exercises `not_in([])` when the caller has no accessible folders at all.
    assert _labels(zero_folder_member, kind, items, folder_id="none") == (
        {"shared_from_private_folder"},
        1,
    )

    assert _labels(stranger, kind, items, folder_id="none") == (set(), 0)
    assert _labels(stranger, kind, items, folder_id=private_folder) == (set(), 0)
    assert _labels(stranger, kind, items, folder_id=shared_folder) == (set(), 0)

    # Revoking the folder share surfaces items kept via ownership or direct grant in folder_id=none.
    _share_item(owner, kind, items["in_shared_folder"], _read_write("user", member.id))
    assert _labels(member, kind, items, folder_id="none") == (member_unfiled_expected, 3)

    _share_folder(owner, shared_folder, [])
    assert _labels(member, kind, items, folder_id="none") == (
        member_unfiled_expected | {"in_shared_folder", "member_in_shared_folder"},
        5,
    ), (
        f"revoking folder share while retaining {kind.singular} access did not surface items "
        "in member's folder_id=none"
    )
    member_all_after, _ = _labels(member, kind, items)
    assert "in_shared_subfolder" not in member_all_after, (
        f"revoking parent folder share left subfolder {kind.singular} visible to member"
    )
