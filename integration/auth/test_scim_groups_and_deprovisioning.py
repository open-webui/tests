"""Journey: a directory syncing groups over SCIM and archiving or removing its people.

SCIM answers only the configured bearer token: no header, another token, or an Open WebUI
session of a user or even an admin is refused before anything is read or written. A group the
directory creates shows in the admin panel with its members; PATCH adds and removes members, PUT
replaces the name and the whole member list and DELETE removes the group, each mirrored in
`/api/v1/groups`. Deleting a provisioned person removes the account and its group memberships,
and the same address can be provisioned again. Since b6dc17f4d and f5909e2cf, SCIM `active: false`
archives regular accounts (`role == 'user'`, `archived_by == 'scim'`) and revokes their sessions
without touching admins, `active: true` restores them (leaving pre-archive tokens dead) and
promotes legacy `pending` accounts back to `user`. Follow-up c81bc6b51 (#36242 / PR #36258) checks
the final `active` state after applying all PATCH operations so a PATCH that toggles `active: true`
then `active: false` on a `pending` account keeps it `pending` rather than promoting it to `user`.

Discriminates: fails with the `hmac.compare_digest` token check in `get_scim_auth` removed (a
wrong token and any Open WebUI session read and write the directory). On dev 44c01de6f, a scratch
backend copy that leaves `archived_by` unset in `set_archived`, drops the `user.role == 'admin'`
guard in `set_scim_active` and drops the legacy `pending` promotion on `active: true` in PUT and
PATCH turns all six SCIM archive tests red while the existing fifteen stay green. On dev 812bb3864
(before c81bc6b51), the multi-operation pending PATCH test fails (toggling `active` true then false
promotes the pending account to `user`) and passes with c81bc6b51 applied. With 80e087ccf3 undone
(#36691), blank, whitespace, null or numeric group names, plain-text member entries and unquoted or
multi-value filters are accepted or return 500 instead of 400, an unquoted member removal leaves an
earlier PATCH addition applied, renamed group names keep surrounding whitespace and an empty-quotes
user search returns an unmatched account.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.actors import create_user
from harness.scim import PATCH_SCHEMA, SCIM_ENV, USER_SCHEMA, provision, scim_client

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

GROUP_SCHEMA = "urn:ietf:params:scim:schemas:core:2.0:Group"


@pytest.fixture(scope="module")
def scim_instance(instance_with):
    return instance_with(SCIM_ENV)


@pytest.fixture(scope="module")
def directory(scim_instance):
    with scim_client(scim_instance) as client:
        yield client


def members(*resources: dict) -> list[dict]:
    return [{"value": resource["id"]} for resource in resources]


def create_group(directory, *people: dict) -> dict:
    created = directory.post(
        "/Groups",
        json={
            "schemas": [GROUP_SCHEMA],
            "displayName": f"directory-team-{uuid.uuid4().hex[:8]}",
            "members": members(*people),
        },
    )
    assert created.status_code == 201, created.text
    return created.json()


def patch_group(directory, group_id: str, *operations: dict) -> httpx.Response:
    return directory.patch(
        f"/Groups/{group_id}", json={"schemas": [PATCH_SCHEMA], "Operations": list(operations)}
    )


def admin_panel_group(scim_instance, group_id: str) -> tuple[str, set[str]] | None:
    """The group's name and member ids as the admin panel sees them, or None when it is gone."""
    with scim_instance.client() as admin:
        listed = {group["id"]: group for group in admin.get("/api/v1/groups/").json()}
        if group_id not in listed:
            return None
        exported = admin.get(f"/api/v1/groups/id/{group_id}/export").json()
    return listed[group_id]["name"], set(exported["user_ids"])


def headers_for(scim_instance, credential: str) -> dict[str, str]:
    if credential == "none":
        return {}
    if credential == "basic-scheme":
        return {"Authorization": "Basic c2NpbTpzY2lt"}
    if credential == "wrong-token":
        token = "scim-test-token-wrong"
    elif credential == "admin-session":
        token = scim_instance.admin_token
    else:
        token = create_user(scim_instance).token
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- who may speak SCIM


@pytest.mark.parametrize(
    "credential", ["none", "wrong-token", "basic-scheme", "user-session", "admin-session"]
)
def test_only_the_scim_token_is_accepted(scim_instance, credential):
    base_url = f"{scim_instance.base_url}/api/v1/scim/v2"
    headers = headers_for(scim_instance, credential)
    group_name = f"refused-{uuid.uuid4().hex[:8]}"

    with httpx.Client(base_url=base_url, headers=headers, timeout=60.0) as client:
        listed = client.get("/Users")
        created = client.post(
            "/Groups", json={"schemas": [GROUP_SCHEMA], "displayName": group_name}
        )
        provisioned = client.post(
            "/Users",
            json={
                "schemas": [USER_SCHEMA],
                "userName": f"{group_name}@example.com",
                "displayName": "Refused Person",
                "active": True,
            },
        )

    assert (listed.status_code, created.status_code, provisioned.status_code) == (401, 401, 401)
    with scim_instance.client() as admin:
        names = [group["name"] for group in admin.get("/api/v1/groups/").json()]
        accounts = admin.get("/api/v1/users/", params={"query": group_name}).json()["users"]
    assert group_name not in names
    assert accounts == []


# ---------------------------------------------------------------- the group lifecycle


def test_a_created_group_shows_in_the_admin_panel_with_its_members(scim_instance, directory):
    alice, bob = provision(directory), provision(directory)

    group = create_group(directory, alice, bob)

    assert {member["value"] for member in group["members"]} == {alice["id"], bob["id"]}
    assert admin_panel_group(scim_instance, group["id"]) == (
        group["displayName"],
        {alice["id"], bob["id"]},
    )


def test_patch_adds_and_removes_members(scim_instance, directory):
    alice, bob = provision(directory), provision(directory)
    group = create_group(directory, alice)

    added = patch_group(
        directory, group["id"], {"op": "add", "path": "members", "value": members(bob)}
    )
    assert added.status_code == 200, added.text
    assert admin_panel_group(scim_instance, group["id"])[1] == {alice["id"], bob["id"]}

    removed = patch_group(
        directory, group["id"], {"op": "remove", "path": f'members[value eq "{alice["id"]}"]'}
    )
    assert removed.status_code == 200, removed.text
    assert admin_panel_group(scim_instance, group["id"])[1] == {bob["id"]}


def test_one_patch_adds_many_members_and_applies_its_operations_in_order(scim_instance, directory):
    alice = provision(directory)
    newcomers = [provision(directory) for _ in range(5)]
    bob, carol = newcomers[0], newcomers[1]
    group = create_group(directory, alice)

    # Alice is already in, Bob is listed twice, Carol is added and then removed again.
    patched = patch_group(
        directory,
        group["id"],
        {"op": "add", "path": "members", "value": members(alice, *newcomers, bob)},
        {"op": "remove", "path": f'members[value eq "{carol["id"]}"]'},
        {"op": "add", "path": "members", "value": members(alice)},
    )

    assert patched.status_code == 200, patched.text
    expected = {alice["id"]} | {person["id"] for person in newcomers} - {carol["id"]}
    answered = [member["value"] for member in patched.json()["members"]]
    assert sorted(answered) == sorted(expected), "each member is listed once"
    assert admin_panel_group(scim_instance, group["id"])[1] == expected
    read_back = directory.get(f"/Groups/{group['id']}").json()["members"]
    assert sorted(member["value"] for member in read_back) == sorted(expected)


def test_a_patch_adding_an_unknown_member_changes_nothing(scim_instance, directory):
    alice, bob = provision(directory), provision(directory)
    group = create_group(directory, alice)

    refused = patch_group(
        directory,
        group["id"],
        {"op": "add", "path": "members", "value": members(bob) + [{"value": str(uuid.uuid4())}]},
    )

    assert refused.status_code == 400, refused.text
    assert admin_panel_group(scim_instance, group["id"])[1] == {alice["id"]}


def test_patch_replaces_the_name_and_the_member_list(scim_instance, directory):
    alice, bob = provision(directory), provision(directory)
    group = create_group(directory, alice)
    new_name = f"{group['displayName']}-patched"

    replaced = patch_group(
        directory,
        group["id"],
        {"op": "replace", "path": "displayName", "value": new_name},
        {"op": "replace", "path": "members", "value": members(bob)},
    )

    assert replaced.status_code == 200, replaced.text
    assert admin_panel_group(scim_instance, group["id"]) == (new_name, {bob["id"]})


def test_put_replaces_the_name_and_the_whole_member_list(scim_instance, directory):
    alice, bob, carol = provision(directory), provision(directory), provision(directory)
    group = create_group(directory, alice, bob)
    new_name = f"{group['displayName']}-renamed"

    replaced = directory.put(
        f"/Groups/{group['id']}",
        json={"schemas": [GROUP_SCHEMA], "displayName": new_name, "members": members(carol)},
    )

    assert replaced.status_code == 200, replaced.text
    assert admin_panel_group(scim_instance, group["id"]) == (new_name, {carol["id"]})
    assert directory.get(f"/Groups/{group['id']}").json()["displayName"] == new_name


def test_delete_removes_the_group(scim_instance, directory):
    alice = provision(directory)
    group = create_group(directory, alice)

    deleted = directory.delete(f"/Groups/{group['id']}")

    assert deleted.status_code == 204, deleted.text
    assert admin_panel_group(scim_instance, group["id"]) is None
    assert directory.get(f"/Groups/{group['id']}").status_code == 404
    with scim_instance.client() as admin:
        assert admin.get(f"/api/v1/users/{alice['id']}").json()["groups"] == []


# ---------------------------------------------------------------- removing a provisioned person


def test_deleting_a_provisioned_person_removes_the_account_and_its_memberships(
    scim_instance, directory
):
    alice, bob = provision(directory), provision(directory)
    group = create_group(directory, alice, bob)

    deleted = directory.delete(f"/Users/{alice['id']}")

    assert deleted.status_code == 204, deleted.text
    assert directory.get(f"/Users/{alice['id']}").status_code == 404
    with scim_instance.client() as admin:
        assert admin.get(f"/api/v1/users/{alice['id']}").status_code == 400
    assert admin_panel_group(scim_instance, group["id"])[1] == {bob["id"]}
    group_members = directory.get(f"/Groups/{group['id']}").json()["members"]
    assert [member["value"] for member in group_members] == [bob["id"]]


def test_a_deleted_address_can_be_provisioned_again(directory):
    person = provision(directory)
    assert directory.delete(f"/Users/{person['id']}").status_code == 204

    again = directory.post(
        "/Users",
        json={
            "schemas": [USER_SCHEMA],
            "userName": person["userName"],
            "externalId": f"{person['externalId']}-again",
            "displayName": "Returning Person",
            "emails": [{"value": person["userName"], "primary": True}],
            "active": True,
        },
    )

    assert again.status_code == 201, again.text
    assert again.json()["id"] != person["id"]


def test_deleting_someone_unknown_is_a_404(directory):
    assert directory.delete(f"/Users/{uuid.uuid4()}").status_code == 404


# ---------------------------------------------------------------- archiving and restoring over SCIM


def _admin_user(scim_instance, user_id: str) -> dict:
    with scim_instance.client() as admin:
        fetched = admin.get(f"/api/v1/users/{user_id}")
    assert fetched.status_code == 200, fetched.text
    return fetched.json()


def _admin_update_user(scim_instance, user_id: str, **changes) -> None:
    with scim_instance.client() as admin:
        saved = admin.post(f"/api/v1/users/{user_id}/update", json=changes)
    assert saved.status_code == 200, saved.text


def _sign_in_raw(scim_instance, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{scim_instance.base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )


def _scim_set_active(directory, person: dict, method: str, active: bool) -> httpx.Response:
    if method == "patch":
        return directory.patch(
            f"/Users/{person['id']}",
            json={
                "schemas": [PATCH_SCHEMA],
                "Operations": [{"op": "replace", "path": "active", "value": active}],
            },
        )
    return directory.put(
        f"/Users/{person['id']}",
        json={
            "schemas": [USER_SCHEMA],
            "userName": person["userName"],
            "externalId": person["externalId"],
            "displayName": person["displayName"],
            "emails": [{"value": person["userName"], "primary": True}],
            "active": active,
        },
    )


def test_provisioning_an_inactive_person_archives_them_as_a_user(scim_instance, directory):
    suffix = uuid.uuid4().hex[:8]
    email = f"inactive-{suffix}@example.com"
    created = directory.post(
        "/Users",
        json={
            "schemas": [USER_SCHEMA],
            "userName": email,
            "externalId": f"ext-inactive-{suffix}",
            "displayName": "Inactive Person",
            "emails": [{"value": email, "primary": True}],
            "active": False,
        },
    )

    assert created.status_code == 201, created.text
    person = created.json()
    assert person["active"] is False, person
    assert directory.get(f"/Users/{person['id']}").json()["active"] is False

    stored = _admin_user(scim_instance, person["id"])
    assert stored["role"] == "user", stored
    assert isinstance(stored["archived_at"], int) and stored["archived_at"] > 0, stored
    assert stored["archived_by"] == "scim", stored

    password = "scim-password-123"
    _admin_update_user(scim_instance, person["id"], password=password)
    signin = _sign_in_raw(scim_instance, email, password)
    assert signin.status_code == 403, (
        f"inactive SCIM user could still sign in: HTTP {signin.status_code} {signin.text}"
    )


@pytest.mark.parametrize("method", ["patch", "put"])
def test_deactivating_and_reactivating_over_scim_archives_and_restores(
    scim_instance, directory, method
):
    person = provision(directory)
    password = "scim-password-123"
    _admin_update_user(scim_instance, person["id"], password=password)
    initial_signin = _sign_in_raw(scim_instance, person["userName"], password)
    assert initial_signin.status_code == 200, initial_signin.text
    old_token = initial_signin.json()["token"]
    with scim_instance.client(old_token) as client:
        assert client.get("/api/v1/auths/").status_code == 200

    deactivated = _scim_set_active(directory, person, method, active=False)
    assert deactivated.status_code == 200, deactivated.text
    assert deactivated.json()["active"] is False, deactivated.json()
    assert directory.get(f"/Users/{person['id']}").json()["active"] is False

    stored = _admin_user(scim_instance, person["id"])
    assert stored["role"] == "user", stored
    assert isinstance(stored["archived_at"], int) and stored["archived_at"] > 0, stored
    assert stored["archived_by"] == "scim", stored

    with scim_instance.client(old_token) as client:
        revoked_status = client.get("/api/v1/auths/").status_code
    assert revoked_status == 401, (
        f"SCIM {method.upper()} active=false left existing JWT alive: HTTP {revoked_status}"
    )
    assert _sign_in_raw(scim_instance, person["userName"], password).status_code == 403

    reactivated = _scim_set_active(directory, person, method, active=True)
    assert reactivated.status_code == 200, reactivated.text
    assert reactivated.json()["active"] is True, reactivated.json()
    assert directory.get(f"/Users/{person['id']}").json()["active"] is True

    restored = _admin_user(scim_instance, person["id"])
    assert restored["role"] == "user", restored
    assert restored["archived_at"] is None, restored
    assert restored["archived_by"] is None, restored

    with scim_instance.client(old_token) as client:
        old_after_restore = client.get("/api/v1/auths/").status_code
    assert old_after_restore == 401, (
        f"pre-archive JWT came back after SCIM restore: HTTP {old_after_restore}"
    )

    fresh_signin = _sign_in_raw(scim_instance, person["userName"], password)
    assert fresh_signin.status_code == 200, fresh_signin.text
    with scim_instance.client(fresh_signin.json()["token"]) as client:
        assert client.get("/api/v1/auths/").status_code == 200


def test_scim_deactivation_never_archives_an_admin(scim_instance, directory):
    person = provision(directory)
    password = "scim-admin-password-123"
    _admin_update_user(scim_instance, person["id"], role="admin", password=password)
    signin = _sign_in_raw(scim_instance, person["userName"], password)
    assert signin.status_code == 200, signin.text
    token = signin.json()["token"]

    for method in ("patch", "put"):
        answered = _scim_set_active(directory, person, method, active=False)
        assert answered.status_code == 200, answered.text
        assert answered.json()["active"] is True, answered.json()
        stored = _admin_user(scim_instance, person["id"])
        assert stored["role"] == "admin", stored
        assert stored["archived_at"] is None and stored["archived_by"] is None, stored
        with scim_instance.client(token) as client:
            assert client.get("/api/v1/auths/").status_code == 200


@pytest.mark.parametrize("method", ["patch", "put"])
def test_scim_reactivation_promotes_a_legacy_pending_account_to_user(
    scim_instance, directory, method
):
    person = provision(directory)
    password = "scim-pending-password-123"
    _admin_update_user(scim_instance, person["id"], role="pending", password=password)
    signin = _sign_in_raw(scim_instance, person["userName"], password)
    assert signin.status_code == 200, signin.text
    token = signin.json()["token"]
    assert directory.get(f"/Users/{person['id']}").json()["active"] is False
    with scim_instance.client(token) as client:
        assert client.get("/api/v1/chats/").status_code == 401

    reactivated = _scim_set_active(directory, person, method, active=True)
    assert reactivated.status_code == 200, reactivated.text
    assert reactivated.json()["active"] is True, reactivated.json()

    stored = _admin_user(scim_instance, person["id"])
    assert stored["role"] == "user", stored
    assert stored["archived_at"] is None and stored["archived_by"] is None, stored
    with scim_instance.client(token) as client:
        assert client.get("/api/v1/chats/").status_code == 200


def test_a_scim_patch_ending_inactive_keeps_a_pending_account_pending(scim_instance, directory):
    person = provision(directory)
    password = "scim-pending-toggle-123"
    _admin_update_user(scim_instance, person["id"], role="pending", password=password)

    toggled_off = directory.patch(
        f"/Users/{person['id']}",
        json={
            "schemas": [PATCH_SCHEMA],
            "Operations": [
                {"op": "replace", "path": "active", "value": True},
                {"op": "replace", "path": "active", "value": False},
            ],
        },
    )
    assert toggled_off.status_code == 200, toggled_off.text
    assert toggled_off.json()["active"] is False, toggled_off.json()

    stored = _admin_user(scim_instance, person["id"])
    assert stored["role"] == "pending", (
        f"SCIM PATCH ending inactive promoted a pending user to {stored['role']!r} (#36242)"
    )
    assert isinstance(stored["archived_at"], int) and stored["archived_at"] > 0, stored
    assert stored["archived_by"] == "scim", stored
    assert _sign_in_raw(scim_instance, person["userName"], password).status_code == 403

    with scim_instance.client() as admin:
        restored = admin.post(f"/api/v1/users/{person['id']}/restore")
    assert restored.status_code == 200, restored.text
    assert restored.json()["role"] == "pending", restored.json()
    after_restore = _sign_in_raw(scim_instance, person["userName"], password)
    assert after_restore.status_code == 200, after_restore.text
    with scim_instance.client(after_restore.json()["token"]) as client:
        assert client.get("/api/v1/chats/").status_code == 401

    toggled_on = directory.patch(
        f"/Users/{person['id']}",
        json={
            "schemas": [PATCH_SCHEMA],
            "Operations": [
                {"op": "replace", "path": "active", "value": False},
                {"op": "replace", "path": "active", "value": True},
            ],
        },
    )
    assert toggled_on.status_code == 200, toggled_on.text
    assert toggled_on.json()["active"] is True, toggled_on.json()
    promoted = _admin_user(scim_instance, person["id"])
    assert promoted["role"] == "user", promoted
    assert promoted["archived_at"] is None and promoted["archived_by"] is None, promoted


SCIM_ERROR_SCHEMA = "urn:ietf:params:scim:api:messages:2.0:Error"


def _assert_scim_400(response: httpx.Response, label: str, scim_type: str | None = None) -> None:
    assert response.status_code == 400, (
        f"{label} returned HTTP {response.status_code} instead of 400: {response.text}"
    )
    body = response.json()
    assert SCIM_ERROR_SCHEMA in (body.get("schemas") or []), (
        f"{label} did not return a SCIM error body: {body}"
    )
    if scim_type is not None:
        assert body.get("scimType") == scim_type, (
            f"{label} returned scimType {body.get('scimType')!r} instead of {scim_type!r}: {body}"
        )


def test_scim_rejects_invalid_group_names_and_members_and_trims_renames(scim_instance, directory):
    """open-webui/open-webui#36691: invalid group names, plain-text members and removals."""
    alice, bob = provision(directory), provision(directory)
    group = create_group(directory, alice)
    group_id = group["id"]
    original_name = group["displayName"]

    for bad_name in ("", "   "):
        created = directory.post(
            "/Groups", json={"schemas": [GROUP_SCHEMA], "displayName": bad_name}
        )
        _assert_scim_400(created, f"POST /Groups with displayName={bad_name!r}", "invalidValue")

    for bad_name in ("", "   ", None):
        replaced = directory.put(
            f"/Groups/{group_id}",
            json={"schemas": [GROUP_SCHEMA], "displayName": bad_name, "members": members(alice)},
        )
        _assert_scim_400(replaced, f"PUT /Groups with displayName={bad_name!r}", "invalidValue")
        assert admin_panel_group(scim_instance, group_id) == (original_name, {alice["id"]})

    for bad_name in ("", "   ", None, 123):
        patched = patch_group(
            directory, group_id, {"op": "replace", "path": "displayName", "value": bad_name}
        )
        _assert_scim_400(patched, f"PATCH /Groups with displayName={bad_name!r}", "invalidValue")
        assert admin_panel_group(scim_instance, group_id) == (original_name, {alice["id"]})

    for op in ("add", "replace"):
        plain_member = patch_group(
            directory, group_id, {"op": op, "path": "members", "value": [bob["id"]]}
        )
        _assert_scim_400(plain_member, f"PATCH /Groups {op} plain-text member", "invalidValue")
        assert admin_panel_group(scim_instance, group_id) == (original_name, {alice["id"]})

    for bad_path in (f"members[value eq {alice['id']}]", 'members[value eq ""]'):
        atomic = patch_group(
            directory,
            group_id,
            {"op": "add", "path": "members", "value": members(bob)},
            {"op": "remove", "path": bad_path},
        )
        _assert_scim_400(atomic, f"PATCH /Groups remove {bad_path!r}", "invalidPath")
        assert admin_panel_group(scim_instance, group_id) == (original_name, {alice["id"]}), (
            f"failed removal ({bad_path!r}) still applied an earlier member addition"
        )

    trimmed = f"trimmed-team-{uuid.uuid4().hex[:8]}"
    renamed = patch_group(
        directory, group_id, {"op": "replace", "path": "displayName", "value": f"  {trimmed}  "}
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["displayName"] == trimmed
    assert admin_panel_group(scim_instance, group_id) == (trimmed, {alice["id"]})
    found = directory.get("/Groups", params={"filter": f'displayName eq "{trimmed}"'})
    assert found.status_code == 200, found.text
    assert [item["id"] for item in found.json()["Resources"]] == [group_id]

    omitted_name = directory.put(
        f"/Groups/{group_id}", json={"schemas": [GROUP_SCHEMA], "members": members(bob)}
    )
    assert omitted_name.status_code == 200, omitted_name.text
    assert admin_panel_group(scim_instance, group_id) == (trimmed, {bob["id"]})


def test_scim_filters_reject_malformed_values_and_empty_user_search_returns_nothing(directory):
    """open-webui/open-webui#36691: unquoted, multi-value and empty-quotes SCIM filters."""
    alice = provision(directory)
    group = create_group(directory, alice)

    malformed = [
        ("/Users", f"userName eq {alice['userName']}"),
        ("/Users", f"externalId eq {alice['externalId']}"),
        ("/Groups", f"displayName eq {group['displayName']}"),
        ("/Users", f'userName eq "{alice["userName"]}" or userName eq "other@example.com"'),
        ("/Users", f'externalId eq "{alice["externalId"]}" or externalId eq "other"'),
        ("/Groups", f'displayName eq "{group["displayName"]}" or displayName eq "other"'),
    ]
    for path, expression in malformed:
        answered = directory.get(path, params={"filter": expression})
        _assert_scim_400(answered, f"GET {path}?filter={expression}", "invalidFilter")

    for expression in ('userName eq ""', 'externalId eq ""'):
        empty = directory.get("/Users", params={"filter": expression})
        assert empty.status_code == 200, f"GET /Users?filter={expression} failed: {empty.text}"
        payload = empty.json()
        assert payload["totalResults"] == 0 and payload["Resources"] == [], (
            f"empty-quotes user filter {expression!r} returned accounts: {payload}"
        )

    by_email = directory.get("/Users", params={"filter": f'userName eq "{alice["userName"]}"'})
    assert by_email.status_code == 200 and [u["id"] for u in by_email.json()["Resources"]] == [
        alice["id"]
    ]
    by_ext = directory.get("/Users", params={"filter": f'externalId eq "{alice["externalId"]}"'})
    assert by_ext.status_code == 200 and [u["id"] for u in by_ext.json()["Resources"]] == [
        alice["id"]
    ]
