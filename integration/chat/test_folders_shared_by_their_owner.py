"""Regression: a folder its owner had shared never came back marked as shared for the owner.

Commit ce18eca34 lists folders shared by the user next to those shared with them: the owner
finds a folder they shared, and its sub-folders, under their own name and with write access,
however little the grant gives the others, which is what lets the owner's sidebar mark the folder
as shared. A folder the owner keeps to themselves, or stops sharing, carries no owner name, and a
member the folder is shared with still gets only what the grant gives. Since 9839ed372e (0.14.1)
the folder list returns own and shared folders together, with the owner name set only on shared
folders and write access in place of the permission. The owner's folders are shared with the
member directly, as a grant to a group the owner is in would list them for the owner anyway.

Discriminates: passes on dev ee4b7d5e0. In a backend copy with ce18eca34 reverted (the shared
folder ids leave out folders the user shared) the first four tests go red: the owner's shared
folder and its sub-folder carry no owner name.
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import make_group

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

FOLDER_SHARING = {"sharing": {"folders": True}}


@pytest.fixture
def crew(make_user, admin):
    """An owner and a member in one group allowed to share folders, and that group's id."""
    owner, member = make_user(), make_user()
    return owner, member, make_group(admin, [owner, member], FOLDER_SHARING)


def create_folder(owner, parent_id: str | None = None) -> str:
    form = {"name": f"Harbour {uuid.uuid4().hex[:6]}"}
    if parent_id:
        form["parent_id"] = parent_id
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json=form)
    assert created.status_code == 200, created.text
    return created.json()["id"]


def share(owner, folder_id: str, grants: list[dict]) -> None:
    with owner.client() as client:
        updated = client.post(
            f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
        )
    assert updated.status_code == 200, updated.text


def user_grant(user_id: str) -> list[dict]:
    return [{"principal_type": "user", "principal_id": user_id, "permission": "read"}]


def group_grant(group_id: str, permission: str = "read") -> list[dict]:
    return [{"principal_type": "group", "principal_id": group_id, "permission": permission}]


def folder_list(actor) -> dict[str, dict]:
    with actor.client() as client:
        listed = client.get("/api/v1/folders/")
    assert listed.status_code == 200, listed.text
    return {folder["id"]: folder for folder in listed.json()}


def test_the_owner_finds_a_folder_they_shared_under_their_name_with_write_access(crew):
    owner, member, _ = crew
    folder_id = create_folder(owner)
    share(owner, folder_id, user_grant(member.id))

    listed = folder_list(owner)

    assert folder_id in listed, "the owner's shared folder is missing from their folders"
    shared = listed[folder_id]
    assert shared["user_id"] == owner.id
    assert shared["owner_name"] == owner.name, f"not marked as shared: {shared}"
    assert shared["write_access"] is True, f"the owner cannot write their own folder: {shared}"


def test_the_owner_finds_the_sub_folders_of_a_folder_they_shared(crew):
    owner, member, _ = crew
    folder_id = create_folder(owner)
    child_id = create_folder(owner, parent_id=folder_id)
    share(owner, folder_id, user_grant(member.id))

    listed = folder_list(owner)

    assert child_id in listed, "the sub-folder of the owner's shared folder is missing"
    child = listed[child_id]
    assert child["parent_id"] == folder_id
    assert child["owner_name"] == owner.name, f"the sub-folder is not marked as shared: {child}"
    assert child["write_access"] is True, f"the owner cannot write their sub-folder: {child}"


def test_a_folder_the_owner_keeps_to_themselves_is_not_shared(crew):
    owner, member, _ = crew
    kept = create_folder(owner)
    shared = create_folder(owner)
    share(owner, shared, user_grant(member.id))

    owner_folders, member_folders = folder_list(owner), folder_list(member)

    assert owner_folders[shared]["owner_name"] == owner.name, "the shared folder is not marked"
    assert shared in member_folders, "the member does not see the shared folder"
    assert kept in owner_folders, "the owner lost their own private folder"
    assert owner_folders[kept]["owner_name"] is None, f"marked as shared: {owner_folders[kept]}"
    assert kept not in member_folders, "the member sees a folder nobody shared with them"


def test_a_folder_the_owner_stops_sharing_is_no_longer_shared(crew):
    owner, member, _ = crew
    folder_id = create_folder(owner)
    share(owner, folder_id, user_grant(member.id))
    assert folder_list(owner)[folder_id]["owner_name"] == owner.name, "the folder is not marked"
    assert folder_id in folder_list(member), "the member does not see the shared folder"

    share(owner, folder_id, [])

    unshared = folder_list(owner)[folder_id]
    assert unshared["owner_name"] is None, f"still marked as shared: {unshared}"
    assert folder_id not in folder_list(member), "the member still sees the unshared folder"


def test_a_member_still_gets_only_what_the_grant_gives(crew):
    owner, member, group_id = crew
    folder_id = create_folder(owner)
    child_id = create_folder(owner, parent_id=folder_id)
    share(owner, folder_id, group_grant(group_id))
    writable_id = create_folder(owner)
    share(owner, writable_id, group_grant(group_id, "write"))

    listed = folder_list(member)

    assert folder_id in listed and child_id in listed, f"shared folders missing: {list(listed)}"
    assert listed[folder_id]["user_id"] == owner.id
    assert listed[folder_id]["owner_name"] == owner.name
    assert listed[folder_id]["write_access"] is False, "a read grant lets the member write"
    assert listed[child_id]["write_access"] is False, "a read grant lets the member write inside"
    assert listed[writable_id]["write_access"] is True, (
        "a write grant does not let the member write"
    )
