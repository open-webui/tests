"""Regression: SCIM Group responses ignored `excludedAttributes=members`, #36554.

Issue open-webui/open-webui#36554, fix PR open-webui/open-webui#36560. Microsoft Entra ID queries
`/api/v1/scim/v2/Groups` and `/api/v1/scim/v2/Groups/{id}` with `excludedAttributes=members`
(RFC 7644 section 3.4.2.5 and section 3.9). When a SCIM server returns `members` anyway, Entra ID
sends subsequent membership updates as `{"op": "replace", "path": "members", "value": [<one>]}`,
dropping every other member and stripping their group-shared access.

Discriminates: fails on upstream/dev ee4b7d5e05 (every `/Groups` route still includes `members`
when `excludedAttributes` lists `members`, and the Entra sync flow drops earlier members and their
group-shared knowledge access); passes on fix branch a2fac371e6.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import grant
from harness.scim import PATCH_SCHEMA, SCIM_ENV, provision, scim_client

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

GROUP_SCHEMA = "urn:ietf:params:scim:schemas:core:2.0:Group"


@pytest.fixture(scope="module")
def scim_instance(instance_with):
    return instance_with(SCIM_ENV)


@pytest.fixture(scope="module")
def directory(scim_instance):
    with scim_client(scim_instance) as client:
        yield client


def _members(*people: dict) -> list[dict]:
    return [{"value": person["id"]} for person in people]


def _create_group(directory: httpx.Client, *people: dict, params: dict | None = None) -> dict:
    created = directory.post(
        "/Groups",
        params=params,
        json={
            "schemas": [GROUP_SCHEMA],
            "displayName": f"entra-team-{uuid.uuid4().hex[:8]}",
            "members": _members(*people),
        },
    )
    assert created.status_code == 201, created.text
    return created.json()


def _sign_in_scim_person(scim_instance, person: dict) -> str:
    password = f"pw-{uuid.uuid4().hex[:10]}"
    with scim_instance.client() as admin:
        saved = admin.post(f"/api/v1/users/{person['id']}/update", json={"password": password})
        assert saved.status_code == 200, saved.text
    signed_in = httpx.post(
        f"{scim_instance.base_url}/api/v1/auths/signin",
        json={"email": person["userName"], "password": password},
        timeout=60.0,
    )
    assert signed_in.status_code == 200, signed_in.text
    return signed_in.json()["token"]


@pytest.mark.parametrize(
    "excluded_param",
    ["members", "MEMBERS", "Members", "externalId, members"],
)
def test_fetching_a_group_with_members_excluded_omits_members(directory, excluded_param):
    alice, bob = provision(directory), provision(directory)
    group = _create_group(directory, alice, bob)

    fetched = directory.get(f"/Groups/{group['id']}", params={"excludedAttributes": excluded_param})

    assert fetched.status_code == 200, fetched.text
    body = fetched.json()
    assert "members" not in body, body
    assert body["id"] == group["id"]
    assert body["displayName"] == group["displayName"]
    assert body["schemas"] == [GROUP_SCHEMA]
    assert body["meta"]["resourceType"] == "Group"


def test_listing_groups_with_members_excluded_omits_members(directory):
    alice, bob = provision(directory), provision(directory)
    populated = _create_group(directory, alice, bob)
    empty = _create_group(directory)

    filtered = directory.get(
        "/Groups",
        params={
            "excludedAttributes": "members",
            "filter": f'displayName eq "{populated["displayName"]}"',
        },
    )
    assert filtered.status_code == 200, filtered.text
    filtered_body = filtered.json()
    assert filtered_body["totalResults"] == 1
    assert "members" not in filtered_body["Resources"][0], filtered_body

    unfiltered = directory.get("/Groups", params={"excludedAttributes": "members", "count": 100})
    assert unfiltered.status_code == 200, unfiltered.text
    by_id = {entry["id"]: entry for entry in unfiltered.json()["Resources"]}
    assert populated["id"] in by_id and empty["id"] in by_id
    assert all("members" not in entry for entry in by_id.values()), by_id


def test_non_excluded_group_reads_still_return_members_and_empty_lists(directory):
    alice = provision(directory)
    populated = _create_group(directory, alice)
    empty = _create_group(directory)

    read_populated = directory.get(
        f"/Groups/{populated['id']}", params={"excludedAttributes": "externalId"}
    )
    assert read_populated.status_code == 200, read_populated.text
    assert [member["value"] for member in read_populated.json()["members"]] == [alice["id"]]

    read_empty = directory.get(f"/Groups/{empty['id']}")
    assert read_empty.status_code == 200, read_empty.text
    assert read_empty.json()["members"] == []


def test_write_routes_honour_excluded_attributes_while_persisting_members(scim_instance, directory):
    alice, bob, carol = provision(directory), provision(directory), provision(directory)
    created = _create_group(directory, alice, params={"excludedAttributes": "members"})
    assert "members" not in created

    patched = directory.patch(
        f"/Groups/{created['id']}",
        params={"excludedAttributes": "members"},
        json={
            "schemas": [PATCH_SCHEMA],
            "Operations": [{"op": "add", "path": "members", "value": _members(bob)}],
        },
    )
    assert patched.status_code == 200, patched.text
    assert "members" not in patched.json()

    with scim_instance.client() as admin:
        exported = admin.get(f"/api/v1/groups/id/{created['id']}/export").json()
    assert set(exported["user_ids"]) == {alice["id"], bob["id"]}

    replaced = directory.put(
        f"/Groups/{created['id']}",
        params={"excludedAttributes": "members"},
        json={
            "schemas": [GROUP_SCHEMA],
            "displayName": created["displayName"],
            "members": _members(alice, carol),
        },
    )
    assert replaced.status_code == 200, replaced.text
    assert "members" not in replaced.json()

    full = directory.get(f"/Groups/{created['id']}").json()
    assert {member["value"] for member in full["members"]} == {alice["id"], carol["id"]}


def test_entra_sync_cycle_preserves_existing_members_and_group_shared_access(
    scim_instance, directory
):
    alice, bob, carol = provision(directory), provision(directory), provision(directory)
    group = _create_group(directory, alice, bob)

    # Admin shares a private knowledge base exclusively with this SCIM group.
    with scim_instance.client() as admin:
        kb = admin.post(
            "/api/v1/knowledge/create",
            json={
                "name": f"eng-kb-{uuid.uuid4().hex[:8]}",
                "description": "shared with SCIM group",
                "access_grants": [grant("group", group["id"], "read")],
            },
        )
        assert kb.status_code == 200, kb.text
        kb_id = kb.json()["id"]

    alice_token = _sign_in_scim_person(scim_instance, alice)
    bob_token = _sign_in_scim_person(scim_instance, bob)
    carol_token = _sign_in_scim_person(scim_instance, carol)

    with scim_instance.client(alice_token) as alice_client:
        assert alice_client.get(f"/api/v1/knowledge/{kb_id}").status_code == 200
    with scim_instance.client(carol_token) as carol_client:
        assert carol_client.get(f"/api/v1/knowledge/{kb_id}").status_code != 200

    # Entra checks the group with excludedAttributes=members and overwrites members when returned.
    lookup = directory.get(f"/Groups/{group['id']}", params={"excludedAttributes": "members"})
    assert lookup.status_code == 200, lookup.text
    op = "replace" if "members" in lookup.json() else "add"
    sync_patch = directory.patch(
        f"/Groups/{group['id']}",
        json={
            "schemas": [PATCH_SCHEMA],
            "Operations": [{"op": op, "path": "members", "value": _members(carol)}],
        },
    )
    assert sync_patch.status_code == 200, sync_patch.text

    with scim_instance.client() as admin:
        exported = admin.get(f"/api/v1/groups/id/{group['id']}/export").json()
    assert set(exported["user_ids"]) == {alice["id"], bob["id"], carol["id"]}

    for token in (alice_token, bob_token, carol_token):
        with scim_instance.client(token) as member_client:
            read_kb = member_client.get(f"/api/v1/knowledge/{kb_id}")
            assert read_kb.status_code == 200, read_kb.text
