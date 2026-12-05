"""Teams, set up over the API the way the sidebar and a team's page set them up.

`enable_teams` switches the Teams feature on or off (call `preserve("admin_config")` first).
`team_creator` is a fresh account allowed to create teams through a group of its own, as an
admin grants it under Groups > Permissions. `create_team`, `add_members`, `set_role`, `team`,
`member_ids` and `items` call the routes a team's page calls and check every answer.
"""

from __future__ import annotations

import uuid
from typing import Callable

import httpx

from harness.access import make_group
from harness.actors import Actor

ADMIN_CONFIG = "/api/v1/auths/admin/config"
TEAMS = "/api/v1/teams"
CAN_CREATE_TEAMS = {"features": {"teams": True}}


def enable_teams(admin: Actor, enabled: bool = True) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), "ENABLE_TEAMS": enabled})
    assert saved.status_code == 200, f"switching Teams to {enabled} failed: {saved.text}"
    assert saved.json()["ENABLE_TEAMS"] is enabled, saved.json()


def team_creator(admin: Actor, make_user: Callable[..., Actor], **extra_permissions) -> Actor:
    """A fresh user whose group lets them create teams, plus any further permission sections."""
    creator = make_user()
    make_group(admin, [creator], {**CAN_CREATE_TEAMS, **extra_permissions})
    return creator


def unique_name(label: str = "Team") -> str:
    return f"{label} {uuid.uuid4().hex[:8]}"


def create_team(actor: Actor, name: str | None = None, **fields) -> dict:
    with actor.client() as client:
        created = client.post(f"{TEAMS}/create", json={"name": name or unique_name(), **fields})
    assert created.status_code == 200, f"{actor.email} creating a team failed: {created.text}"
    return created.json()


def add_members(actor: Actor, team_id: str, *members: Actor) -> dict:
    with actor.client() as client:
        added = client.post(
            f"{TEAMS}/id/{team_id}/members/add",
            json={"user_ids": [member.id for member in members]},
        )
    assert added.status_code == 200, f"adding members failed: {added.text}"
    return added.json()


def set_role(actor: Actor, team_id: str, role: str, *members: Actor) -> dict:
    with actor.client() as client:
        changed = client.post(
            f"{TEAMS}/id/{team_id}/members/role",
            json={"user_ids": [member.id for member in members], "role": role},
        )
    assert changed.status_code == 200, f"making members {role} failed: {changed.text}"
    return changed.json()


def update_body(team: dict, **changes) -> dict:
    """The body the Edit Team dialog sends: the team's current fields with `changes` on top."""
    return {"name": team["name"], "description": team.get("description") or "", **changes}


def team(actor: Actor, team_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(f"{TEAMS}/id/{team_id}")


def my_team_ids(actor: Actor, archived: bool = False) -> list[str]:
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/", params={"archived": archived})
    assert listed.status_code == 200, listed.text
    return [entry["id"] for entry in listed.json()]


def member_roles(actor: Actor, team_id: str) -> dict[str, str]:
    """`{user id: team role}` from the team's Members tab."""
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/id/{team_id}/members")
    assert listed.status_code == 200, listed.text
    return {entry["id"]: entry["role"] for entry in listed.json()["items"]}


def items(actor: Actor, team_id: str) -> dict:
    with actor.client() as client:
        listed = client.get(f"{TEAMS}/id/{team_id}/items")
    assert listed.status_code == 200, listed.text
    return listed.json()
