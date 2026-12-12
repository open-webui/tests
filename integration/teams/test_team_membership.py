"""Journey: who can find, join, run, archive and delete a team, and how sub-teams hang together.

Teams are off by default: while the admin has them off, every team route answers 404 and the
config tells the page so, and the teams made before come back unchanged once switched on. Only
an admin or a user granted the Teams permission creates a team, and its creator owns it. A
private team does not exist for a stranger, not in a list, not by id; a public one can be found,
read and joined, and shows what is shared with it only after the join. Members change only what
the owners opened to them, and a top-level team always keeps an owner. Archiving makes a team
read-only and moves it to the archived list until it is restored; deleting it removes it for
everyone. A sub-team's members are in its parent, the parent's owners own it, it is archived
before and restored after its parent and moves up when the parent is deleted. An admin runs any
team without being in it, and an account that is deleted leaves its teams. Archived users are
skipped when adding team members, cannot be promoted to team owner and do not count as an active
owner keeping a top-level team owned (issue #36241, PR #36259, commit 83bda3305). Archived
members are excluded from `member_count`, carry `archived_at` in the member list and sort after
active members (issue #36271, PR #36281, commit e471dc38b).

Discriminates: passes on dev 22fbeabe5; in a backend copy, `check_teams_enabled` passing always
turns the switch test red (200 while off), `require_team` letting anyone through turns the private
and public visitor tests red (200 for the stranger, items before the join), `check_owner_remains`
returning at once turns the last owner test red (the sole owner leaves), and `update_team_by_id`
skipping
`TeamMembershipError` for a parent below the team turns the sub-team test red (a cycle is saved).
The archived-membership tests pass with 83bda3305 (#36259) and e471dc38b (#36281) and fail on dev
812bb3864 (archived users are added and promoted, the last active owner can leave while an
archived owner remains, `member_count` counts archived members and `archived_at` is omitted).
"""

from __future__ import annotations

import uuid

import pytest

from harness.actors import Actor
from harness.teams import (
    TEAMS,
    add_members,
    create_team,
    enable_teams,
    member_roles,
    my_team_ids,
    set_role,
    team,
    team_creator,
    unique_name,
    update_body,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OK, BAD_REQUEST, NOT_FOUND = 200, 400, 404
# A refusal may hide the team (404) or name the missing right (401, 403); never a 200.
REFUSED = {401, 403, 404}


@pytest.fixture
def teams_on(admin, preserve) -> None:
    preserve("admin_config")
    enable_teams(admin)


def _identifier() -> str:
    return "T" + uuid.uuid4().hex[:7].upper()


def _post(actor: Actor, path: str, body: dict | None = None) -> int:
    with actor.client() as client:
        return client.post(f"{TEAMS}{path}", json=body or {}).status_code


def _features(actor: Actor) -> dict:
    with actor.client() as client:
        config = client.get("/api/config")
    assert config.status_code == 200, config.text
    return config.json()["features"]


def _all_team_ids(admin: Actor) -> dict[str, dict]:
    with admin.client() as client:
        listed = client.get(f"{TEAMS}/all")
    assert listed.status_code == 200, listed.text
    return {entry["id"]: entry for entry in listed.json()}


def _joinable_ids(actor: Actor) -> list[str]:
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/joinable")
    assert listed.status_code == 200, listed.text
    return [entry["id"] for entry in listed.json()]


# The routes about one team; a stranger's info lookup only resolves a name shown in a share list.
TEAM_ROUTES = (
    "get",
    "members",
    "items",
    "update",
    "add",
    "role",
    "join",
    "archive",
    "restore",
    "delete",
)


def _route_statuses(actor: Actor, team_id: str) -> dict[str, int]:
    """Every team route the pages call, each answered for `actor` on `team_id`."""
    body = {"name": "renamed", "description": ""}
    users = {"user_ids": [actor.id]}
    with actor.client() as client:
        return {
            "list": client.get(f"{TEAMS}/").status_code,
            "all": client.get(f"{TEAMS}/all").status_code,
            "joinable": client.get(f"{TEAMS}/joinable").status_code,
            "create": client.post(f"{TEAMS}/create", json={"name": unique_name()}).status_code,
            "get": client.get(f"{TEAMS}/id/{team_id}").status_code,
            "info": client.get(f"{TEAMS}/id/{team_id}/info").status_code,
            "members": client.get(f"{TEAMS}/id/{team_id}/members").status_code,
            "items": client.get(f"{TEAMS}/id/{team_id}/items").status_code,
            "update": client.post(f"{TEAMS}/id/{team_id}/update", json=body).status_code,
            "add": client.post(f"{TEAMS}/id/{team_id}/members/add", json=users).status_code,
            "role": client.post(
                f"{TEAMS}/id/{team_id}/members/role", json={**users, "role": "owner"}
            ).status_code,
            "join": client.post(f"{TEAMS}/id/{team_id}/join").status_code,
            "archive": client.post(f"{TEAMS}/id/{team_id}/archive").status_code,
            "restore": client.post(f"{TEAMS}/id/{team_id}/restore").status_code,
            "delete": client.delete(f"{TEAMS}/id/{team_id}/delete").status_code,
        }


def test_teams_switched_off_answer_404_everywhere_and_come_back_unchanged(
    admin, make_user, preserve
):
    preserve("admin_config")
    enable_teams(admin)
    owner = team_creator(admin, make_user)
    made = create_team(owner, description="kept while off")

    enable_teams(admin, False)
    assert _features(owner)["enable_teams"] is False, "the page is told Teams are on while off"
    for actor in (owner, admin):
        answered = _route_statuses(actor, made["id"])
        served = {route: status for route, status in answered.items() if status != NOT_FOUND}
        assert not served, f"with Teams off, {actor.role} still got answers: {served}"

    enable_teams(admin)
    assert _features(owner)["enable_teams"] is True, "the page is told Teams are off while on"
    back = team(owner, made["id"])
    assert back.status_code == OK, back.text
    assert (back.json()["name"], back.json()["description"]) == (made["name"], "kept while off")
    assert back.json()["role"] == "owner"
    assert my_team_ids(owner) == [made["id"]], "switching Teams off and on lost the owner's team"


def test_only_admins_and_users_granted_teams_create_one_and_the_creator_owns_it(
    admin, make_user, teams_on
):
    plain = make_user()
    attempt = unique_name()
    with plain.client() as client:
        refused = client.post(f"{TEAMS}/create", json={"name": attempt})
    assert refused.status_code in REFUSED, (
        f"a user without the Teams permission made a team: {refused.text}"
    )
    assert attempt not in {entry["name"] for entry in _all_team_ids(admin).values()}

    creator = team_creator(admin, make_user)
    name = unique_name()
    made = create_team(creator, name=f"  {name}  ", identifier=_identifier().lower())
    assert made["name"] == name, f"the name was not trimmed: {made['name']!r}"
    assert made["identifier"] == made["identifier"].upper(), made["identifier"]
    assert (made["role"], made["member_count"], made["is_private"]) == ("owner", 1, True), made
    assert my_team_ids(creator) == [made["id"]]
    assert member_roles(creator, made["id"]) == {creator.id: "owner"}
    assert made["id"] in _all_team_ids(admin)

    admins_team = create_team(admin)
    assert admins_team["role"] == "owner", admins_team

    with creator.client() as client:
        blank = client.post(f"{TEAMS}/create", json={"name": "   "})
        taken = client.post(
            f"{TEAMS}/create", json={"name": unique_name(), "identifier": made["identifier"]}
        )
        malformed = client.post(
            f"{TEAMS}/create", json={"name": unique_name(), "identifier": "1AB"}
        )
    assert blank.status_code in (BAD_REQUEST, 422), f"a blank name was accepted: {blank.text}"
    assert taken.status_code == BAD_REQUEST, (
        f"a second team took {made['identifier']}: {taken.text}"
    )
    assert made["identifier"] in taken.json()["detail"], taken.text
    assert malformed.status_code == BAD_REQUEST, f"identifier 1AB was accepted: {malformed.text}"
    assert my_team_ids(creator) == [made["id"]], "a refused create still made a team"


def test_a_private_team_does_not_exist_for_a_stranger_and_opens_for_its_members(
    admin, make_user, teams_on
):
    owner, member, stranger = team_creator(admin, make_user), make_user(), make_user()
    made = create_team(owner, description="private plans")
    add_members(owner, made["id"], member)

    assert made["id"] not in my_team_ids(stranger)
    assert made["id"] not in _joinable_ids(stranger), "a private team is offered to join"
    answered = _route_statuses(stranger, made["id"])
    assert answered["all"] in REFUSED, "a user read the admin's list of all teams"
    by_team = {route: answered[route] for route in TEAM_ROUTES}
    leaked = {route: status for route, status in by_team.items() if status != NOT_FOUND}
    assert not leaked, f"a stranger reached a private team: {leaked}"
    kept = team(owner, made["id"]).json()
    assert (kept["name"], kept["archived_at"]) == (made["name"], None), kept
    assert member_roles(owner, made["id"]) == {owner.id: "owner", member.id: "member"}

    seen = team(member, made["id"])
    assert seen.status_code == OK, seen.text
    assert (seen.json()["role"], seen.json()["member_count"]) == ("member", 2), seen.json()
    assert my_team_ids(member) == [made["id"]]
    with member.client() as client:
        assert client.get(f"{TEAMS}/id/{made['id']}/items").status_code == OK

    outside_admin = make_user(role="admin")
    as_admin = team(outside_admin, made["id"])
    assert as_admin.status_code == OK, as_admin.text
    assert as_admin.json()["role"] is None, "an admin outside the team is listed as a member"
    assert made["id"] not in my_team_ids(outside_admin), (
        "the admin's own list shows a team they are not in"
    )


def test_a_public_team_is_found_and_joined_and_shows_its_items_only_after_the_join(
    admin, make_user, teams_on
):
    owner, visitor = team_creator(admin, make_user), make_user()
    made = create_team(owner, is_private=False, description="open to all")
    assert made["is_private"] is False

    assert made["id"] in _joinable_ids(visitor), "a public team is not offered to join"
    seen = team(visitor, made["id"])
    assert seen.status_code == OK, seen.text
    assert (seen.json()["role"], seen.json()["description"]) == (None, "open to all")
    assert member_roles(visitor, made["id"]) == {owner.id: "owner"}
    with visitor.client() as client:
        before = client.get(f"{TEAMS}/id/{made['id']}/items")
        renamed = client.post(f"{TEAMS}/id/{made['id']}/update", json=update_body(made, name="x"))
        joined = client.post(f"{TEAMS}/id/{made['id']}/join")
        after = client.get(f"{TEAMS}/id/{made['id']}/items")
    assert before.status_code == NOT_FOUND, f"a visitor read the shared items: {before.text}"
    assert renamed.status_code in REFUSED, f"a visitor renamed the team: {renamed.text}"
    assert joined.status_code == OK, joined.text
    assert (joined.json()["role"], joined.json()["member_count"]) == ("member", 2), joined.json()
    assert after.status_code == OK, after.text
    assert my_team_ids(visitor) == [made["id"]]
    assert made["id"] not in _joinable_ids(visitor), "a joined team is still offered to join"
    assert member_roles(owner, made["id"]) == {owner.id: "owner", visitor.id: "member"}

    archived = create_team(owner, is_private=False)
    assert _post(owner, f"/id/{archived['id']}/archive") == OK
    latecomer = make_user()
    assert archived["id"] not in _joinable_ids(latecomer), "an archived team is offered to join"
    assert _post(latecomer, f"/id/{archived['id']}/join") in REFUSED | {BAD_REQUEST}
    assert latecomer.id not in member_roles(owner, archived["id"])


def test_members_change_only_what_the_owners_opened_to_them(admin, make_user, teams_on):
    owner, member, newcomer = team_creator(admin, make_user), make_user(), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    path = f"/id/{made['id']}"

    refused = {
        "rename": _post(member, f"{path}/update", update_body(made, name="taken over")),
        "make public": _post(member, f"{path}/update", update_body(made, is_private=False)),
        "pin": _post(member, f"{path}/update", update_body(made, data={"pinned": []})),
        "add": _post(member, f"{path}/members/add", {"user_ids": [newcomer.id]}),
        "promote": _post(
            member, f"{path}/members/role", {"user_ids": [member.id], "role": "owner"}
        ),
        "remove owner": _post(member, f"{path}/members/remove", {"user_ids": [owner.id]}),
        "archive": _post(member, f"{path}/archive"),
    }
    allowed = {action: status for action, status in refused.items() if status not in REFUSED}
    assert not allowed, f"a member did what only owners may: {allowed}"
    kept = team(owner, made["id"]).json()
    assert (kept["name"], kept["is_private"], kept["archived_at"]) == (made["name"], True, None)
    assert member_roles(owner, made["id"]) == {owner.id: "owner", member.id: "member"}

    opened = {"manage_team": "member", "manage_members": "member"}
    assert _post(owner, f"{path}/update", update_body(made, permissions=opened)) == OK
    renamed = unique_name("Renamed")
    assert _post(member, f"{path}/update", update_body(made, name=renamed)) == OK
    assert team(owner, made["id"]).json()["name"] == renamed
    assert (
        _post(member, f"{path}/update", update_body(made, name=renamed, is_private=False))
        in REFUSED
    )
    owners_only = {"manage_members": "owner"}
    assert (
        _post(member, f"{path}/update", update_body(made, name=renamed, permissions=owners_only))
        in REFUSED
    )
    assert team(owner, made["id"]).json()["is_private"] is True

    assert _post(member, f"{path}/members/add", {"user_ids": [newcomer.id]}) == OK
    assert newcomer.id in member_roles(owner, made["id"])
    assert _post(member, f"{path}/members/remove", {"user_ids": [newcomer.id]}) == OK
    assert newcomer.id not in member_roles(owner, made["id"])
    assert _post(member, f"{path}/members/remove", {"user_ids": [owner.id]}) in REFUSED
    assert member_roles(owner, made["id"])[owner.id] == "owner", "a member removed an owner"

    promoted = set_role(owner, made["id"], "owner", member)
    assert member_roles(owner, made["id"])[member.id] == "owner", promoted
    assert team(member, made["id"]).json()["role"] == "owner"


def test_a_top_level_team_always_keeps_an_owner(admin, make_user, teams_on):
    owner, member = team_creator(admin, make_user), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    path = f"/id/{made['id']}"

    with owner.client() as client:
        leaving = client.post(f"{TEAMS}{path}/members/remove", json={"user_ids": [owner.id]})
        demoting = client.post(
            f"{TEAMS}{path}/members/role", json={"user_ids": [owner.id], "role": "member"}
        )
    with admin.client() as client:
        removing = client.post(f"{TEAMS}{path}/members/remove", json={"user_ids": [owner.id]})
    for action, answer in (
        ("leaving", leaving),
        ("demoting", demoting),
        ("admin removal", removing),
    ):
        assert answer.status_code == BAD_REQUEST, f"{action} of the last owner: {answer.text}"
        assert "owner" in answer.json()["detail"].lower(), answer.text
    assert member_roles(owner, made["id"]) == {owner.id: "owner", member.id: "member"}

    set_role(owner, made["id"], "owner", member)
    assert _post(owner, f"{path}/members/remove", {"user_ids": [owner.id]}) == OK
    assert made["id"] not in my_team_ids(owner), "the owner who left still lists the team"
    assert team(owner, made["id"]).status_code == NOT_FOUND, (
        "a private team stays open after leaving"
    )
    assert member_roles(member, made["id"]) == {member.id: "owner"}


def test_an_archived_team_is_read_only_until_an_owner_restores_it(admin, make_user, teams_on):
    owner, member, newcomer = team_creator(admin, make_user), make_user(), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    path = f"/id/{made['id']}"

    assert _post(member, f"{path}/archive") in REFUSED
    assert team(owner, made["id"]).json()["archived_at"] is None, "a member archived the team"
    assert _post(owner, f"{path}/archive") == OK
    for actor in (owner, member):
        assert made["id"] not in my_team_ids(actor), "an archived team stays in the active list"
        assert my_team_ids(actor, archived=True) == [made["id"]]
        assert team(actor, made["id"]).status_code == OK
    assert _all_team_ids(admin)[made["id"]]["archived_at"], "the admin list misses the archive"

    frozen = {
        "rename": _post(owner, f"{path}/update", update_body(made, name="while archived")),
        "add": _post(owner, f"{path}/members/add", {"user_ids": [newcomer.id]}),
        "role": _post(owner, f"{path}/members/role", {"user_ids": [member.id], "role": "owner"}),
    }
    changed = {action: status for action, status in frozen.items() if status != BAD_REQUEST}
    assert not changed, f"an archived team took changes: {changed}"
    assert team(owner, made["id"]).json()["name"] == made["name"]
    assert member_roles(owner, made["id"]) == {owner.id: "owner", member.id: "member"}
    assert _post(member, f"{path}/restore") in REFUSED, "a member restored the team"

    assert _post(owner, f"{path}/restore") == OK
    assert made["id"] in my_team_ids(member)
    assert my_team_ids(member, archived=True) == []
    assert _post(owner, f"{path}/update", update_body(made, name=unique_name())) == OK


def test_deleting_a_team_removes_it_for_its_members_and_the_admin(admin, make_user, teams_on):
    owner, member = team_creator(admin, make_user), make_user()
    made = create_team(owner)
    add_members(owner, made["id"], member)
    with member.client() as client:
        refused = client.delete(f"{TEAMS}/id/{made['id']}/delete")
    assert refused.status_code in REFUSED, f"a member deleted the team: {refused.text}"
    assert team(owner, made["id"]).status_code == OK

    with owner.client() as client:
        deleted = client.delete(f"{TEAMS}/id/{made['id']}/delete")
    assert deleted.status_code == OK and deleted.json() is True, deleted.text
    for actor in (owner, member, admin):
        assert team(actor, made["id"]).status_code == NOT_FOUND
        assert made["id"] not in my_team_ids(actor)
    assert made["id"] not in _all_team_ids(admin)


def test_an_admin_runs_a_team_they_are_not_in(admin, make_user, teams_on):
    owner, newcomer, outside_admin = (
        team_creator(admin, make_user),
        make_user(),
        make_user(role="admin"),
    )
    made = create_team(owner)
    path = f"/id/{made['id']}"
    renamed = unique_name("Admin named")

    assert _post(outside_admin, f"{path}/update", update_body(made, name=renamed)) == OK
    assert _post(outside_admin, f"{path}/members/add", {"user_ids": [newcomer.id]}) == OK
    set_role(outside_admin, made["id"], "owner", newcomer)
    assert _post(outside_admin, f"{path}/archive") == OK
    assert _post(outside_admin, f"{path}/restore") == OK
    assert team(owner, made["id"]).json()["name"] == renamed
    assert member_roles(owner, made["id"]) == {owner.id: "owner", newcomer.id: "owner"}
    assert outside_admin.id not in member_roles(owner, made["id"]), (
        "the admin was added as a member"
    )
    with outside_admin.client() as client:
        deleted = client.delete(f"{TEAMS}{path}/delete")
    assert deleted.status_code == OK, deleted.text
    assert team(owner, made["id"]).status_code == NOT_FOUND


def test_a_sub_team_lives_inside_its_parent_and_follows_its_owners(admin, make_user, teams_on):
    owner, member, joiner, later_owner = (
        team_creator(admin, make_user),
        make_user(),
        make_user(),
        make_user(),
    )
    parent = create_team(owner, name=unique_name("Parent"))
    add_members(owner, parent["id"], member, later_owner)
    child = create_team(owner, name=unique_name("Child"), parent_id=parent["id"], is_private=False)
    assert (child["parent_id"], child["role"]) == (parent["id"], "owner"), child

    with member.client() as client:
        nested = client.post(
            f"{TEAMS}/create", json={"name": unique_name(), "parent_id": parent["id"]}
        )
    assert nested.status_code in REFUSED, (
        f"a plain member nested a team under the parent: {nested.text}"
    )

    add_members(owner, child["id"], joiner)
    assert member_roles(owner, parent["id"]).get(joiner.id) == "member", (
        "joining a sub-team did not also join its parent"
    )
    from_parent = {entry["id"] for entry in _items_teams(owner, parent["id"])}
    assert from_parent == {child["id"]}, "the parent's overview misses its sub-team"

    set_role(owner, parent["id"], "owner", later_owner)
    assert team(later_owner, child["id"]).json()["role"] == "owner", (
        "an owner of the parent is not an owner of its sub-team"
    )

    stranger = make_user()
    assert child["id"] not in _joinable_ids(stranger), "a sub-team of a private team is offered"
    assert team(stranger, child["id"]).status_code == NOT_FOUND

    assert (
        _post(owner, f"/id/{parent['id']}/update", update_body(parent, parent_id=child["id"]))
        == BAD_REQUEST
    )
    assert team(owner, parent["id"]).json()["parent_id"] is None, (
        "a team was moved under its own sub-team"
    )

    assert _post(owner, f"/id/{parent['id']}/members/remove", {"user_ids": [joiner.id]}) == OK
    assert joiner.id not in member_roles(owner, child["id"]), "leaving the parent kept the sub-team"

    assert _post(owner, f"/id/{parent['id']}/archive") == BAD_REQUEST, (
        "a parent was archived over an active sub-team"
    )
    assert _post(owner, f"/id/{child['id']}/archive") == OK
    assert _post(owner, f"/id/{parent['id']}/archive") == OK
    assert _post(owner, f"/id/{child['id']}/restore") == BAD_REQUEST, (
        "a sub-team was restored inside an archived parent"
    )
    assert _post(owner, f"/id/{parent['id']}/restore") == OK
    assert _post(owner, f"/id/{child['id']}/restore") == OK

    with owner.client() as client:
        deleted = client.delete(f"{TEAMS}/id/{parent['id']}/delete")
    assert deleted.status_code == OK, deleted.text
    moved = team(owner, child["id"])
    assert moved.status_code == OK, "deleting the parent deleted its sub-team"
    assert (moved.json()["parent_id"], moved.json()["role"]) == (None, "owner"), moved.json()
    assert member_roles(owner, child["id"])[owner.id] == "owner"


def _items_teams(actor: Actor, team_id: str) -> list[dict]:
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/id/{team_id}/items")
    assert listed.status_code == OK, listed.text
    return listed.json()["team"]


def test_a_deleted_account_leaves_its_teams_and_the_user_list_counts_them(
    admin, make_user, teams_on
):
    owner, member = team_creator(admin, make_user), make_user()
    first, second = create_team(owner), create_team(owner)
    add_members(owner, first["id"], member)
    add_members(owner, second["id"], member)

    with admin.client() as client:
        listed = client.get("/api/v1/users/", params={"query": member.email})
    assert listed.status_code == OK, listed.text
    (row,) = [entry for entry in listed.json()["users"] if entry["id"] == member.id]
    assert sorted(row["team_ids"]) == sorted([first["id"], second["id"]]), row

    with admin.client() as client:
        deleted = client.delete(f"/api/v1/users/{member.id}")
    assert deleted.status_code == OK, deleted.text
    for made in (first, second):
        assert member_roles(owner, made["id"]) == {owner.id: "owner"}
        assert team(owner, made["id"]).json()["member_count"] == 1


def _archive_user(admin: Actor, account: Actor) -> int:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{account.id}/archive")
    assert archived.status_code == OK, archived.text
    archived_at = archived.json()["archived_at"]
    assert archived_at is not None, archived.text
    return archived_at


def _member_rows(actor: Actor, team_id: str) -> list[dict]:
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/id/{team_id}/members")
    assert listed.status_code == OK, listed.text
    return listed.json()["items"]


def test_archived_users_cannot_join_be_promoted_or_cover_the_sole_active_owner(
    admin, make_user, teams_on
):
    owner = team_creator(admin, make_user)
    archived_owner = make_user()
    archived_member = make_user()
    archived_outsider = make_user()
    active_newcomer = make_user()
    made = create_team(owner)
    path = f"/id/{made['id']}"

    add_members(owner, made["id"], archived_owner, archived_member)
    set_role(owner, made["id"], "owner", archived_owner)
    _archive_user(admin, archived_owner)
    _archive_user(admin, archived_member)
    _archive_user(admin, archived_outsider)

    add_members(owner, made["id"], archived_outsider, active_newcomer)
    roles = member_roles(owner, made["id"])
    assert archived_outsider.id not in roles, (
        f"an archived user was added to the team (#36241): {roles}"
    )
    assert roles == {
        owner.id: "owner",
        archived_owner.id: "owner",
        archived_member.id: "member",
        active_newcomer.id: "member",
    }

    with owner.client() as client:
        promoting = client.post(
            f"{TEAMS}{path}/members/role",
            json={"user_ids": [archived_member.id], "role": "owner"},
        )
        leaving = client.post(f"{TEAMS}{path}/members/remove", json={"user_ids": [owner.id]})
        demoting = client.post(
            f"{TEAMS}{path}/members/role", json={"user_ids": [owner.id], "role": "member"}
        )
    with admin.client() as client:
        removing = client.post(f"{TEAMS}{path}/members/remove", json={"user_ids": [owner.id]})

    assert promoting.status_code == BAD_REQUEST, (
        f"an archived member was promoted to team owner (#36241): {promoting.text}"
    )
    for action, answer in (
        ("leaving", leaving),
        ("demoting", demoting),
        ("admin removal", removing),
    ):
        assert answer.status_code == BAD_REQUEST, (
            f"sole active owner allowed {action} while only an archived owner remained (#36241): "
            f"{answer.text}"
        )
        assert "owner" in answer.json()["detail"].lower(), answer.text
    assert member_roles(owner, made["id"])[owner.id] == "owner"

    set_role(owner, made["id"], "owner", active_newcomer)
    assert _post(owner, f"{path}/members/remove", {"user_ids": [owner.id]}) == OK
    assert owner.id not in member_roles(active_newcomer, made["id"])


def test_archived_team_members_are_excluded_from_member_count_and_marked_archived(
    admin, make_user, teams_on
):
    owner = team_creator(admin, make_user)
    tag = uuid.uuid4().hex[:6]
    # Name the archived owner alphabetically first so sorting after active members is proven.
    archived_owner = make_user(name=f"Aaron Archived {tag}")
    active_member = make_user(name=f"Zara Active {tag}")
    made = create_team(owner)
    add_members(owner, made["id"], archived_owner, active_member)
    set_role(owner, made["id"], "owner", archived_owner)
    assert team(owner, made["id"]).json()["member_count"] == 3

    archived_at = _archive_user(admin, archived_owner)

    detail = team(owner, made["id"]).json()
    assert detail["member_count"] == 2, (
        f"team member_count still includes archived members (#36271): {detail['member_count']}"
    )
    with owner.client() as client:
        listed_teams = client.get(f"{TEAMS}/")
    assert listed_teams.status_code == OK, listed_teams.text
    (summary,) = [entry for entry in listed_teams.json() if entry["id"] == made["id"]]
    assert summary["member_count"] == 2, (
        f"team list member_count still includes archived members (#36271): {summary}"
    )

    rows = _member_rows(owner, made["id"])
    assert [row["id"] for row in rows] == [owner.id, active_member.id, archived_owner.id], (
        f"active members are not listed before archived members (#36271): {rows}"
    )
    by_id = {row["id"]: row for row in rows}
    assert by_id[archived_owner.id].get("archived_at") == archived_at, (
        f"archived team member is missing archived_at (#36271): {by_id[archived_owner.id]}"
    )
    assert by_id[owner.id].get("archived_at") is None
    assert by_id[active_member.id].get("archived_at") is None
