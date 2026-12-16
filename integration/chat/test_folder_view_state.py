"""Journey: each person's layout of a folder is saved on the server, for them alone.

Since 1fbb42be9 (v0.13.5, migration d2f86c0b41ae) a folder keeps the tabs, panes and splits each
person left open in it, and the section its page showed, with `POST /api/v1/folders/{id}/view`,
read back with `GET`. Unlike a chat's view (integration/chat/test_chat_view_state.py) a save names
the revision it builds on: a save over a revision another window already replaced is refused with
409 and answers the current layout, so two windows never silently overwrite each other. A layout
is private: the owner, a member of the shared folder and an admin each read back only their own,
and a person who saved none reads `null` at revision 0. A person who cannot open the folder is
refused with 403, as on the folder's other routes, and an unknown folder gets 404. A layout that
does not add up, or a body that is not a layout, is refused with 422 and one over 1 MB with 413,
also chunked; a refused save leaves the saved layout as it was. Deleting the folder removes every
person's layout of it and of its subfolders, and deleting an account removes that account's
layouts. Since 5cf25346cc a folder's notes live under the `library` section; a layout saved with
the former `notes` section is taken and read back as `library`.

Discriminates: journey, no fix. On dev 1c7d79a6e the account deletion test is red: deleting an
account keeps its layouts stored (open-webui/open-webui#35555). The others pass. In backend
copies of 1c7d79a6e: the store reading any viewer's row fails the privacy test, the save ignoring
the revision fails the stale save test, `valid_references` returning at once fails the 422 test,
the size cap raised to 8 MB fails the 413 test, and the folder deletion keeping the rows fails the
folder deletion test.
"""

from __future__ import annotations

import copy
import json
import uuid

import pytest

from harness.access import grant
from harness.backends import read_rows
from integration.chat.test_chat_view_state import BAD_VIEWS, LIMIT, _view

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _folder(owner, *members, parent_id: str | None = None) -> str:
    with owner.client() as client:
        body = {"name": f"Harbour {uuid.uuid4().hex[:8]}"}
        if parent_id:
            body["parent_id"] = parent_id
        created = client.post("/api/v1/folders/", json=body)
        assert created.status_code == 200, created.text
        folder_id = created.json()["id"]
        if members:
            shared = client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={"access_grants": [grant("user", member.id, "read") for member in members]},
            )
            assert shared.status_code == 200, shared.text
    return folder_id


def _laid_out(label: str = "Chat", ratio: float = 0.35, section: str = "chats") -> dict:
    return {**_view(label, ratio), "folderPage": {"section": section, "directory": None}}


def _save(actor, folder_id: str, state: dict, revision: int):
    with actor.client() as client:
        return client.post(
            f"/api/v1/folders/{folder_id}/view", json={"state": state, "revision": revision}
        )


def _saved(actor, folder_id: str, state: dict, revision: int) -> int:
    response = _save(actor, folder_id, state, revision)
    assert response.status_code == 200, f"saving the layout failed: {response.text}"
    return response.json()["revision"]


def _read(actor, folder_id: str):
    with actor.client() as client:
        return client.get(f"/api/v1/folders/{folder_id}/view")


def _read_back(actor, folder_id: str) -> dict:
    response = _read(actor, folder_id)
    assert response.status_code == 200, f"reading the layout failed: {response.text}"
    return response.json()


def _rows(instance, user_id: str) -> set[str]:
    rows = read_rows(
        instance,
        "SELECT folder_id FROM folder_view_state WHERE user_id = :user_id",
        {"user_id": user_id},
    )
    return {row["folder_id"] for row in rows}


def test_each_member_reads_back_only_the_layout_they_saved(admin, make_user):
    owner, member, silent = make_user(), make_user(), make_user()
    folder_id = _folder(owner, member, silent)

    assert _read_back(owner, folder_id) == {"state": None, "revision": 0}, (
        "a folder nobody arranged has a saved layout"
    )
    owners_layout = _laid_out("Owner's plan", section="files")
    members_layout = _laid_out("Member's copy", ratio=0.7)
    assert _saved(owner, folder_id, owners_layout, 0) == 1
    assert _read_back(member, folder_id)["state"] is None, "the member got the owner's layout"
    assert _saved(member, folder_id, members_layout, 0) == 1

    assert _read_back(owner, folder_id) == {"state": owners_layout, "revision": 1}
    assert _read_back(member, folder_id) == {"state": members_layout, "revision": 1}
    assert _read_back(silent, folder_id)["state"] is None, "a member who saved nothing got one"
    assert _read_back(admin, folder_id)["state"] is None, "the admin got someone else's layout"

    # saving on top of the last revision replaces the person's own layout and nobody else's
    moved = _laid_out("Owner's plan", ratio=0.5, section="library")
    assert _saved(owner, folder_id, moved, 1) == 2
    assert _read_back(owner, folder_id) == {"state": moved, "revision": 2}
    assert _read_back(member, folder_id) == {"state": members_layout, "revision": 1}

    # a client from before Notes moved into Library still saves, read back as library
    legacy = _laid_out("Owner's plan", ratio=0.4, section="notes")
    assert _saved(owner, folder_id, legacy, 2) == 3
    assert _read_back(owner, folder_id) == {
        "state": _laid_out("Owner's plan", ratio=0.4, section="library"),
        "revision": 3,
    }, "a layout saved with the former notes section did not come back as library"


def test_a_save_from_a_window_that_missed_the_last_one_is_refused_with_409(make_user):
    owner = make_user()
    folder_id = _folder(owner)
    assert _saved(owner, folder_id, _laid_out("first window"), 0) == 1
    assert _saved(owner, folder_id, _laid_out("first window again"), 1) == 2

    for stale in (0, 1):
        refused = _save(owner, folder_id, _laid_out("second window"), stale)
        assert refused.status_code == 409, (
            f"a save over revision {stale} after revision 2 got {refused.status_code}"
        )
        assert refused.json() == {"state": _laid_out("first window again"), "revision": 2}, (
            f"the refused window was not handed the current layout: {refused.text}"
        )
    assert _read_back(owner, folder_id) == {"state": _laid_out("first window again"), "revision": 2}


def test_a_person_who_cannot_open_the_folder_is_refused(make_user):
    owner, stranger = make_user(), make_user()
    folder_id = _folder(owner)
    _saved(owner, folder_id, _laid_out(), 0)

    read = _read(stranger, folder_id)
    write = _save(stranger, folder_id, _laid_out("taken over"), 1)
    unknown = str(uuid.uuid4())
    assert (read.status_code, write.status_code) == (403, 403), (
        f"a stranger reading and saving a folder's layout got {read.status_code} and "
        f"{write.status_code}, unlike the folder's other routes"
    )
    assert "state" not in read.json(), f"the refusal handed the stranger the layout: {read.text}"
    assert _read(owner, unknown).status_code == 404, "an unknown folder has a layout"
    assert _save(owner, unknown, _laid_out(), 0).status_code == 404, "an unknown folder took one"
    assert _read_back(owner, folder_id) == {"state": _laid_out(), "revision": 1}, (
        "a stranger's save changed the owner's layout"
    )


def test_a_layout_that_does_not_add_up_or_is_not_a_layout_is_refused_with_422(make_user):
    owner = make_user()
    folder_id = _folder(owner)
    _saved(owner, folder_id, _laid_out(), 0)

    taken = {}
    for problem, spoil in BAD_VIEWS.items():
        taken[problem] = _save(owner, folder_id, spoil(copy.deepcopy(_laid_out("broken"))), 1)
    taken["an unknown folder page section"] = _save(
        owner, folder_id, _laid_out("broken", section="calendar"), 1
    )
    with owner.client() as client:
        for name, body in (
            ("not json", b"not json"),
            ("no revision", json.dumps({"state": _laid_out("broken")}).encode()),
            ("an extra field", json.dumps({"state": _laid_out(), "revision": 1, "x": 1}).encode()),
        ):
            taken[name] = client.post(
                f"/api/v1/folders/{folder_id}/view",
                content=body,
                headers={"Content-Type": "application/json"},
            )

    accepted = {problem: answer.status_code for problem, answer in taken.items()}
    assert accepted == dict.fromkeys(taken, 422), f"a broken layout was not refused: {accepted}"
    assert _read_back(owner, folder_id) == {"state": _laid_out(), "revision": 1}, (
        "a refused layout replaced the saved one"
    )


def test_a_layout_over_one_megabyte_is_refused_with_413(make_user):
    owner = make_user()
    folder_id = _folder(owner)
    near_limit = _laid_out("x" * (LIMIT - 4096))
    assert len(json.dumps({"state": near_limit, "revision": 0})) < LIMIT
    _saved(owner, folder_id, near_limit, 0)

    too_big = json.dumps({"state": _laid_out("y" * LIMIT), "revision": 1}).encode()
    with owner.client() as client:
        refused = client.post(
            f"/api/v1/folders/{folder_id}/view",
            content=too_big,
            headers={"Content-Type": "application/json"},
        )
        # no Content-Length: the cap has to hold while the body streams in
        chunked = client.post(
            f"/api/v1/folders/{folder_id}/view",
            content=(too_big[start : start + 65536] for start in range(0, len(too_big), 65536)),
            headers={"Content-Type": "application/json"},
        )
    assert refused.status_code == 413, f"a layout over 1 MB got {refused.status_code}"
    assert chunked.status_code == 413, f"a chunked layout over 1 MB got {chunked.status_code}"
    assert _read_back(owner, folder_id) == {"state": near_limit, "revision": 1}, (
        "a refused layout replaced the saved one"
    )


def test_deleting_a_folder_removes_every_members_layout_of_it(instance, make_user):
    owner, member = make_user(), make_user()
    deleted = _folder(owner, member)
    inner = _folder(owner, parent_id=deleted)
    kept = _folder(owner, member)
    for folder_id in (deleted, inner, kept):
        for person in (owner, member):
            _saved(person, folder_id, _laid_out(), 0)
    assert _rows(instance, member.id) == {deleted, inner, kept}

    with owner.client() as client:
        removed = client.delete(f"/api/v1/folders/{deleted}")
    assert removed.status_code == 200, removed.text
    for person, who in ((owner, "the owner's"), (member, "the member's")):
        assert _rows(instance, person.id) == {kept}, (
            f"deleting the folder left {who} layouts of it or its subfolder behind"
        )


def test_deleting_an_account_removes_its_layouts(instance, admin, make_user):
    owner, member = make_user(), make_user()
    folder_id = _folder(owner, member)
    _saved(owner, folder_id, _laid_out("owner"), 0)
    _saved(member, folder_id, _laid_out("member"), 0)

    with admin.client() as client:
        deleted = client.delete(f"/api/v1/users/{member.id}")
    assert deleted.status_code == 200, deleted.text
    assert _rows(instance, member.id) == set(), "the deleted member's layouts are still stored"
    assert _read_back(owner, folder_id) == {"state": _laid_out("owner"), "revision": 1}, (
        "deleting the member touched the owner's layout"
    )

    with admin.client() as client:
        deleted = client.delete(f"/api/v1/users/{owner.id}")
    assert deleted.status_code == 200, deleted.text
    assert _rows(instance, owner.id) == set(), "the deleted owner's layouts are still stored"
