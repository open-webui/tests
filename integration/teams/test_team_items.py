"""Journey: what is shared with a team reaches exactly its members and fills its Overview.

An owner shares a folder (as the team page's New Folder does: read and write, chats members can
continue), a knowledge base and a model with the team. Every member then opens them, finds the
folder among their shared folders, the base in their knowledge list and the model among the models
to chat with, and sees all three on the team's Overview; a stranger gets none, and their lists
stay without them. Pins keep the owners' order
and show only what is still shared with the team; members pin only once the owners allow it.
Leaving the team or being removed takes the access away and rejoining gives it back. Deleting
the team withdraws its shares while the items stay with their owner. Sharing with a team follows
the "Teams" sharing permission like sharing with users and groups follows theirs.

Discriminates: passes on dev ee4b7d5e0; in a backend copy, `team_principal` matching every team
turns the stranger and leaving tests red (they still read the base), the folder list leaving out
shared folders turns the reach test red (the member misses the folder), the pin filter in
`get_team_items` keeping unshared pins turns the pin test red (the Overview fails), and
`delete_team_by_id` keeping the team's access grants turns the delete test red (the grant is still
listed on the base).
"""

from __future__ import annotations

import uuid

import pytest

from harness.access import grant
from harness.actors import Actor
from harness.teams import (
    TEAMS,
    add_members,
    create_team,
    enable_teams,
    items,
    team_creator,
    update_body,
)
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OK = 200
REFUSED = {401, 403, 404}
SHARER = {
    "workspace": {"knowledge": True, "models": True},
    "sharing": {"knowledge": True, "folders": True, "models": True},
}


@pytest.fixture
def teams_on(admin, preserve) -> None:
    preserve("admin_config")
    enable_teams(admin)


def _team_grants(team_id: str) -> list[dict]:
    return [grant("team", team_id, "read"), grant("team", team_id, "write")]


def _shared_folder(owner: Actor, team_id: str) -> dict:
    """A folder shared with the team the way the team page's New Folder shares it."""
    with owner.client() as client:
        created = client.post(
            "/api/v1/folders/", json={"name": f"Team folder {uuid.uuid4().hex[:8]}"}
        )
        assert created.status_code == OK, created.text
        folder = created.json()
        shared = client.post(
            f"/api/v1/folders/{folder['id']}/access/update",
            json={"access_grants": _team_grants(team_id), "share_mode": "continue"},
        )
    assert shared.status_code == OK, f"sharing the folder with the team failed: {shared.text}"
    return folder


def _knowledge(owner: Actor, grants: list[dict]) -> dict:
    with owner.client() as client:
        created = client.post(
            "/api/v1/knowledge/create",
            json={
                "name": f"Team notes {uuid.uuid4().hex[:8]}",
                "description": "",
                "access_grants": grants,
            },
        )
    assert created.status_code == OK, created.text
    return created.json()


def _model(owner: Actor, team_id: str) -> dict:
    """A preset on the scripted model, shared with the team for reading."""
    preset = {
        "id": f"team-preset-{uuid.uuid4().hex[:8]}",
        "base_model_id": MOCK_MODEL_ID,
        "name": f"Team preset {uuid.uuid4().hex[:8]}",
        "meta": {"description": "shared with a team"},
        "params": {},
    }
    with owner.client() as client:
        created = client.post("/api/v1/models/create", json=preset)
        assert created.status_code == OK, created.text
        shared = client.post(
            "/api/v1/models/model/access/update",
            json={"id": preset["id"], "access_grants": [grant("team", team_id, "read")]},
        )
    assert shared.status_code == OK, f"sharing the model with the team failed: {shared.text}"
    return preset


def _chat_model_ids(actor: Actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/models")
    assert listed.status_code == OK, listed.text
    return {entry["id"] for entry in listed.json()["data"]}


def _share_knowledge(owner: Actor, knowledge_id: str, grants: list[dict]) -> None:
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/knowledge/{knowledge_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == OK, shared.text


def _reads_knowledge(actor: Actor, knowledge_id: str) -> int:
    with actor.client() as client:
        return client.get(f"/api/v1/knowledge/{knowledge_id}").status_code


def _listed_knowledge_ids(actor: Actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/knowledge/")
    assert listed.status_code == OK, listed.text
    return {entry["id"] for entry in listed.json()["items"]}


def _shared_folder_ids(actor: Actor) -> set[str]:
    """Folders others shared with the actor, as the sidebar tells them apart from their own."""
    with actor.client() as client:
        listed = client.get("/api/v1/folders/")
    assert listed.status_code == OK, listed.text
    return {entry["id"] for entry in listed.json() if entry["user_id"] != actor.id}


def _reads_folder(actor: Actor, folder_id: str) -> int:
    with actor.client() as client:
        return client.get(f"/api/v1/folders/{folder_id}").status_code


def _names(listed: list[dict]) -> list[str]:
    return [entry["name"] for entry in listed]


def _pin(actor: Actor, made: dict, pins: list[dict]) -> int:
    with actor.client() as client:
        return client.post(
            f"{TEAMS}/id/{made['id']}/update", json=update_body(made, data={"pinned": pins})
        ).status_code


def _remove(actor: Actor, team_id: str, member: Actor) -> None:
    with actor.client() as client:
        removed = client.post(
            f"{TEAMS}/id/{team_id}/members/remove", json={"user_ids": [member.id]}
        )
    assert removed.status_code == OK, removed.text


def test_what_is_shared_with_a_team_reaches_its_members_and_no_one_else(admin, make_user, teams_on):
    owner = team_creator(admin, make_user, **SHARER)
    member, stranger = make_user(), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    folder = _shared_folder(owner, made["id"])
    knowledge = _knowledge(owner, [grant("team", made["id"], "read")])
    model = _model(owner, made["id"])

    for actor in (owner, member):
        shown = items(actor, made["id"])
        assert _names(shown["folder"]) == [folder["name"]], shown
        assert _names(shown["knowledge"]) == [knowledge["name"]], shown
        assert _names(shown["model"]) == [model["name"]], shown
        assert shown["pinned"] == [] and shown["team"] == [], shown

    assert _reads_knowledge(member, knowledge["id"]) == OK, "a member cannot open the team's base"
    assert knowledge["id"] in _listed_knowledge_ids(member)
    assert _reads_folder(member, folder["id"]) == OK, "a member cannot open the team's folder"
    assert folder["id"] in _shared_folder_ids(member)
    assert model["id"] in _chat_model_ids(member), "the team's model is missing from the picker"
    assert model["id"] not in _chat_model_ids(stranger), "a stranger can chat with the team's model"

    assert _reads_knowledge(stranger, knowledge["id"]) in REFUSED, (
        "a stranger opened the team's base"
    )
    assert knowledge["id"] not in _listed_knowledge_ids(stranger)
    assert _reads_folder(stranger, folder["id"]) in REFUSED, "a stranger opened the team's folder"
    assert folder["id"] not in _shared_folder_ids(stranger)
    with stranger.client() as client:
        overview = client.get(f"{TEAMS}/id/{made['id']}/items")
    assert overview.status_code in REFUSED, f"a stranger read the Overview: {overview.text}"


def test_pins_keep_the_owners_order_and_only_what_is_still_shared(admin, make_user, teams_on):
    owner = team_creator(admin, make_user, **SHARER)
    member = make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    folder = _shared_folder(owner, made["id"])
    knowledge = _knowledge(owner, [grant("team", made["id"], "read")])
    private = _knowledge(owner, [])

    pins = [
        {"type": "knowledge", "id": knowledge["id"]},
        {"type": "folder", "id": folder["id"]},
        {"type": "knowledge", "id": private["id"]},
    ]
    assert _pin(owner, made, pins) == OK
    for actor in (owner, member):
        pinned = items(actor, made["id"])["pinned"]
        assert [(pin["type"], pin["name"]) for pin in pinned] == [
            ("knowledge", knowledge["name"]),
            ("folder", folder["name"]),
        ], f"pins in the wrong order or with an item not shared with the team: {pinned}"

    assert _pin(member, made, pins[1:2]) in REFUSED, "a member changed the pins"
    assert len(items(owner, made["id"])["pinned"]) == 2

    _share_knowledge(owner, knowledge["id"], [])
    after_unshare = items(member, made["id"])
    assert _names(after_unshare["pinned"]) == [folder["name"]], after_unshare["pinned"]
    assert after_unshare["knowledge"] == [], "an unshared base stays on the Overview"

    with owner.client() as client:
        opened = client.post(
            f"{TEAMS}/id/{made['id']}/update",
            json=update_body(made, permissions={"manage_pins": "member"}),
        )
    assert opened.status_code == OK, opened.text
    assert _pin(member, made, []) == OK
    assert items(owner, made["id"])["pinned"] == []


def test_leaving_or_removal_takes_the_access_away_and_rejoining_gives_it_back(
    admin, make_user, teams_on
):
    owner = team_creator(admin, make_user, **SHARER)
    leaver, removed = make_user(), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], leaver, removed)
    knowledge = _knowledge(owner, [grant("team", made["id"], "read")])
    folder = _shared_folder(owner, made["id"])
    for actor in (leaver, removed):
        assert _reads_knowledge(actor, knowledge["id"]) == OK

    _remove(leaver, made["id"], leaver)
    _remove(owner, made["id"], removed)
    for actor in (leaver, removed):
        assert _reads_knowledge(actor, knowledge["id"]) in REFUSED, "access outlived the membership"
        assert knowledge["id"] not in _listed_knowledge_ids(actor)
        assert folder["id"] not in _shared_folder_ids(actor)
        with actor.client() as client:
            assert client.get(f"{TEAMS}/id/{made['id']}/items").status_code in REFUSED

    add_members(owner, made["id"], removed)
    assert _reads_knowledge(removed, knowledge["id"]) == OK, "rejoining did not restore access"
    assert _reads_folder(removed, folder["id"]) == OK


def test_deleting_a_team_withdraws_its_shares_and_the_items_stay(admin, make_user, teams_on):
    owner = team_creator(admin, make_user, **SHARER)
    member = make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    knowledge = _knowledge(owner, [grant("team", made["id"], "read")])
    folder = _shared_folder(owner, made["id"])

    with owner.client() as client:
        deleted = client.delete(f"{TEAMS}/id/{made['id']}/delete")
        kept = client.get(f"/api/v1/knowledge/{knowledge['id']}")
        kept_folder = client.get(f"/api/v1/folders/{folder['id']}")
    assert deleted.status_code == OK, deleted.text
    assert kept.status_code == OK, "deleting the team deleted the owner's base"
    assert kept_folder.status_code == OK, "deleting the team deleted the owner's folder"
    left = [entry for entry in kept.json()["access_grants"] if entry["principal_id"] == made["id"]]
    assert left == [], f"the deleted team is still on the base's share list: {left}"
    assert _reads_knowledge(member, knowledge["id"]) in REFUSED
    assert _reads_folder(member, folder["id"]) in REFUSED


def test_sharing_with_a_team_follows_the_teams_sharing_permission(
    admin, make_user, preserve, teams_on
):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["access_grants"]["allow_teams"] = False
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == OK, saved.text

    owner = team_creator(admin, make_user, **SHARER)
    member = make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    knowledge = _knowledge(owner, [])
    with owner.client() as client:
        refused = client.post(
            f"/api/v1/knowledge/{knowledge['id']}/access/update",
            json={"access_grants": [grant("team", made["id"], "read")]},
        )
        allowed = client.post(
            f"/api/v1/knowledge/{knowledge['id']}/access/update",
            json={"access_grants": [grant("user", member.id, "read")]},
        )
    assert refused.status_code == 403, (
        f"a team share went through without the permission: {refused.text}"
    )
    assert allowed.status_code == OK, f"sharing with a user failed alongside: {allowed.text}"
    assert items(owner, made["id"])["knowledge"] == []
