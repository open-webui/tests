"""Journey: what admins may and may not do to accounts in the admin panel.

The primary admin, the first account on the instance, cannot demote themselves, and no admin can
delete or archive themselves or the primary admin, so an instance always keeps an admin. An email
change onto an address another account already holds is refused, even when that account is
archived. Deleting an account ends its sessions and takes its chats with it, which a later read
shows. Since #34223 (44d2dd3d5) it also takes the account off the access list of everything shared
with it, where it used to stay as a row showing only its id, while the others on the list stay.
Since b6dc17f4d and f5909e2cf, archiving an account instead locks it out (revoking existing JWTs
and API keys, refusing password sign-in and holding its email address) and removes it from active
user lists, user search and the seat count, while preserving its chats and shared resources for
collaborators and admins until restored or permanently deleted.

Discriminates: each refusal is asserted as a 403 with the stored account unchanged, so a route
that lets the primary admin demote themselves or an admin delete or archive themselves or the
primary admin turns its test red. The access list test passes on dev 485103cde and fails with
44d2dd3d5 reverted (the deleted account's grants are still listed). The archive tests pass on dev
44c01de6f; in a scratch backend copy, leaving `archived_by` unset in `set_archived`, dropping the
`session_stamp` rotation in `set_archived` and removing the `archived_at.is_(None)` filter from
`get_num_users` turn all three archive tests red while the existing nine stay green.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"


def update(actor, user_id: str, **changes):
    with actor.client() as client:
        return client.post(f"/api/v1/users/{user_id}/update", json=changes)


def delete(actor, user_id: str):
    with actor.client() as client:
        return client.delete(f"/api/v1/users/{user_id}")


def archive(actor, user_id: str):
    with actor.client() as client:
        return client.post(f"/api/v1/users/{user_id}/archive")


def restore(actor, user_id: str):
    with actor.client() as client:
        return client.post(f"/api/v1/users/{user_id}/restore")


def sign_in_raw(instance, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{instance.base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )


def stored_user(admin, user_id: str) -> dict:
    with admin.client() as client:
        fetched = client.get(f"/api/v1/users/{user_id}")
    assert fetched.status_code == 200, fetched.text
    return fetched.json()


def test_the_primary_admin_cannot_demote_themselves(admin):
    refused = update(admin, admin.id, role="user")

    assert refused.status_code == 403, refused.text
    assert stored_user(admin, admin.id)["role"] == "admin"


def test_an_admin_cannot_delete_themselves(admin, make_user):
    other_admin = make_user(role="admin")

    assert delete(other_admin, other_admin.id).status_code == 403
    assert delete(admin, admin.id).status_code == 403
    assert stored_user(admin, other_admin.id)["role"] == "admin"


def test_another_admin_still_manages_regular_accounts(admin, make_user):
    other_admin, account = make_user(role="admin"), make_user()

    promoted = update(other_admin, account.id, role="admin", name="Promoted")

    assert promoted.status_code == 200, promoted.text
    stored = stored_user(admin, account.id)
    assert (stored["role"], stored["name"]) == ("admin", "Promoted")


@pytest.mark.parametrize("spelling", [str, str.upper], ids=["same-case", "upper-case"])
def test_an_email_change_onto_a_taken_address_is_refused(admin, make_user, spelling):
    account, holder = make_user(), make_user()

    refused = update(admin, account.id, email=spelling(holder.email))

    assert refused.status_code == 400, refused.text
    assert stored_user(admin, account.id)["email"] == account.email


def test_an_email_change_onto_a_free_address_lands(admin, make_user):
    account = make_user()
    new_email = f"moved-{uuid.uuid4().hex[:8]}@example.com"

    changed = update(admin, account.id, email=new_email.upper())

    assert changed.status_code == 200, changed.text
    assert stored_user(admin, account.id)["email"] == new_email


def test_deleting_an_account_ends_its_sessions_and_takes_its_chats(admin, make_user):
    account = make_user()
    with account.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": {"title": "to be deleted"}})
    assert created.status_code == 200, created.text
    chat_id = created.json()["id"]
    with admin.client() as client:
        assert client.get(f"/api/v1/chats/{chat_id}").status_code == 200

    assert delete(admin, account.id).json() is True

    with admin.client() as client:
        assert client.get(f"/api/v1/users/{account.id}").status_code == 400
        assert client.get(f"/api/v1/chats/{chat_id}").status_code == 401
        assert client.get(f"/api/v1/chats/list/user/{account.id}").json() == []
    with account.client() as client:
        assert client.get("/api/v1/auths/").status_code == 401


def _user_grants(owner, kind: str, resource_id: str) -> set[tuple[str, str]]:
    path = (
        f"/api/v1/notes/{resource_id}"
        if kind == "note"
        else f"/api/v1/models/model?id={resource_id}"
    )
    with owner.client() as client:
        fetched = client.get(path)
    assert fetched.status_code == 200, fetched.text
    return {
        (grant["principal_id"], grant["permission"])
        for grant in fetched.json().get("access_grants") or []
        if grant["principal_type"] == "user"
    }


def _shared_note(owner, grants: list[dict]) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": f"rota {uuid.uuid4().hex[:8]}", "data": {"content": {"md": ""}}},
        )
        assert created.status_code == 200, created.text
        note_id = created.json()["id"]
        shared = client.post(
            f"/api/v1/notes/{note_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text
    return note_id


def _shared_model(owner, grants: list[dict]) -> str:
    model_id = f"rota-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "name": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "meta": {},
        "params": {},
        "access_grants": grants,
    }
    with owner.client() as client:
        created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text
    return model_id


@pytest.mark.parametrize("kind", ["note", "model"])
def test_deleting_an_account_takes_it_off_the_access_lists_it_was_on(admin, make_user, kind):
    """#34223: the deleted account stayed on each access list as a row showing only its id."""
    owner, leaving, staying = make_user(role="admin"), make_user(), make_user()
    grants = [
        {"principal_type": "user", "principal_id": account.id, "permission": permission}
        for account in (leaving, staying)
        for permission in ("read", "write")
    ]
    share = _shared_note if kind == "note" else _shared_model
    resource_id = share(owner, grants)
    before = _user_grants(owner, kind, resource_id)
    assert {grant_holder for grant_holder, _ in before} == {leaving.id, staying.id}, before

    assert delete(admin, leaving.id).json() is True

    after = _user_grants(owner, kind, resource_id)
    assert after == {(staying.id, "read"), (staying.id, "write")}, (
        f"the {kind}'s access list still names the deleted account: {after}"
    )


def _save_admin_config(admin, **changes) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def _allow_api_keys_for_users(admin, allowed: bool) -> None:
    with admin.client() as client:
        permissions = client.get(DEFAULT_PERMISSIONS).json()
        permissions["features"]["api_keys"] = allowed
        saved = client.post(DEFAULT_PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text


def test_archiving_and_restoring_accounts_respects_boundaries(admin, make_user):
    account, other_admin, non_admin = make_user(), make_user(role="admin"), make_user()

    archived = archive(admin, account.id)
    assert archived.status_code == 200, archived.text
    body = archived.json()
    assert isinstance(body["archived_at"], int) and body["archived_at"] > 0, body
    assert body["archived_by"] == admin.id, body
    assert body["role"] == "user", body
    stored = stored_user(admin, account.id)
    assert stored["archived_at"] == body["archived_at"], stored
    assert stored["archived_by"] == admin.id, stored

    restored = restore(admin, account.id)
    assert restored.status_code == 200, restored.text
    restored_body = restored.json()
    assert restored_body["archived_at"] is None, restored_body
    assert restored_body["archived_by"] is None, restored_body
    assert restored_body["role"] == "user", restored_body
    stored = stored_user(admin, account.id)
    assert stored["archived_at"] is None and stored["archived_by"] is None, stored

    # Self and primary admin cannot be archived or restored.
    for actor, target_id in (
        (admin, admin.id),
        (other_admin, other_admin.id),
        (other_admin, admin.id),
    ):
        assert archive(actor, target_id).status_code == 403
        assert restore(actor, target_id).status_code == 403
        assert stored_user(admin, target_id)["archived_at"] is None

    archived_admin = archive(admin, other_admin.id)
    assert archived_admin.status_code == 200, archived_admin.text
    assert archived_admin.json()["archived_by"] == admin.id
    assert archived_admin.json()["role"] == "admin"
    restored_admin = restore(admin, other_admin.id)
    assert restored_admin.status_code == 200, restored_admin.text
    assert restored_admin.json()["archived_at"] is None
    assert restored_admin.json()["archived_by"] is None
    assert restored_admin.json()["role"] == "admin"

    # Non-admins are refused and unknown accounts return 404.
    assert archive(non_admin, account.id).status_code == 401
    assert restore(non_admin, account.id).status_code == 401
    assert stored_user(admin, account.id)["archived_at"] is None

    missing_id = str(uuid.uuid4())
    assert archive(admin, missing_id).status_code == 404
    assert restore(admin, missing_id).status_code == 404


def test_archiving_revokes_credentials_and_holds_the_email(instance, admin, make_user, preserve):
    preserve("admin_config", "permissions")
    _save_admin_config(
        admin,
        ENABLE_SIGNUP=True,
        ENABLE_API_KEYS=True,
        ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=False,
    )
    _allow_api_keys_for_users(admin, True)

    account, bystander = make_user(), make_user()
    with account.client() as client:
        key_resp = client.post("/api/v1/auths/api_key")
        assert key_resp.status_code == 200, key_resp.text
        api_key = key_resp.json()["api_key"]
        assert client.get("/api/v1/auths/").status_code == 200
    with instance.client(api_key) as client:
        assert client.get("/api/v1/users/user/status").status_code == 200

    assert archive(admin, account.id).status_code == 200

    with account.client() as client:
        jwt_status = client.get("/api/v1/auths/").status_code
    assert jwt_status == 401, f"archived user's existing JWT still answered {jwt_status}"

    with instance.client(api_key) as client:
        key_status = client.get("/api/v1/users/user/status").status_code
    assert key_status == 401, f"archived user's API key still answered {key_status}"

    signin_archived = sign_in_raw(instance, account.email, account.password)
    assert signin_archived.status_code == 403, (
        f"archived user sign-in answered {signin_archived.status_code}: {signin_archived.text}"
    )

    signup_reuse = httpx.post(
        f"{instance.base_url}/api/v1/auths/signup",
        json={"name": "Reuser", "email": account.email, "password": "signup-password-1"},
        timeout=60.0,
    )
    assert signup_reuse.status_code == 400, (
        f"signup reused archived email: HTTP {signup_reuse.status_code} {signup_reuse.text}"
    )

    with admin.client() as client:
        add_reuse = client.post(
            "/api/v1/auths/add",
            json={
                "name": "Reuser",
                "email": account.email,
                "password": "userpassword123",
                "role": "user",
            },
        )
    assert add_reuse.status_code == 400, (
        f"admin add reused archived email: HTTP {add_reuse.status_code} {add_reuse.text}"
    )

    update_reuse = update(admin, bystander.id, email=account.email)
    assert update_reuse.status_code == 400, (
        f"email update reused archived email: HTTP {update_reuse.status_code} {update_reuse.text}"
    )
    assert stored_user(admin, bystander.id)["email"] == bystander.email

    assert restore(admin, account.id).status_code == 200

    # session_stamp rotated on archive, so pre-archive JWTs stay dead after restore.
    with account.client() as client:
        old_jwt_after_restore = client.get("/api/v1/auths/").status_code
    assert old_jwt_after_restore == 401, (
        f"pre-archive JWT came back to life after restore: HTTP {old_jwt_after_restore}"
    )

    signin_restored = sign_in_raw(instance, account.email, account.password)
    assert signin_restored.status_code == 200, signin_restored.text
    fresh_token = signin_restored.json()["token"]
    with instance.client(fresh_token) as client:
        assert client.get("/api/v1/auths/").status_code == 200


def test_archived_accounts_leave_active_lists_and_seat_counts_but_keep_their_data(admin, make_user):
    tag = uuid.uuid4().hex[:8]
    active = make_user(name=f"Active {tag}")
    leaving = make_user(name=f"Leaving {tag}")
    collaborator = make_user(name=f"Collab {tag}")

    with leaving.client() as client:
        created_chat = client.post("/api/v1/chats/new", json={"chat": {"title": f"kept {tag}"}})
        assert created_chat.status_code == 200, created_chat.text
        chat_id = created_chat.json()["id"]
        shared_chat = client.post(f"/api/v1/chats/{chat_id}/share")
        assert shared_chat.status_code == 200, shared_chat.text
        share_id = shared_chat.json()["share_id"]
        granted_chat = client.post(
            f"/api/v1/chats/shared/{chat_id}/access/update",
            json={
                "access_grants": [
                    {
                        "principal_type": "user",
                        "principal_id": collaborator.id,
                        "permission": "read",
                    }
                ]
            },
        )
        assert granted_chat.status_code == 200, granted_chat.text
    note_id = _shared_note(
        leaving,
        [{"principal_type": "user", "principal_id": collaborator.id, "permission": "read"}],
    )

    with admin.client() as client:
        seats_before = client.get("/api/config").json()["user_count"]
    with collaborator.client() as client:
        search_before = {
            entry["id"]
            for entry in client.get("/api/v1/users/search", params={"query": tag}).json()["users"]
        }
        assert client.get(f"/api/v1/chats/share/{share_id}").status_code == 200
        assert client.get(f"/api/v1/notes/{note_id}").status_code == 200
    assert leaving.id in search_before, search_before

    assert archive(admin, leaving.id).status_code == 200

    with admin.client() as client:
        active_list = client.get("/api/v1/users/", params={"query": tag, "archived": "false"})
        archived_list = client.get("/api/v1/users/", params={"query": tag, "archived": "true"})
        all_list = client.get("/api/v1/users/", params={"query": tag})
        seats_while_archived = client.get("/api/config").json()["user_count"]
    assert active_list.status_code == 200, active_list.text
    assert archived_list.status_code == 200, archived_list.text
    assert all_list.status_code == 200, all_list.text
    assert {entry["id"] for entry in active_list.json()["users"]} == {active.id, collaborator.id}
    assert {entry["id"] for entry in archived_list.json()["users"]} == {leaving.id}
    assert {entry["id"] for entry in all_list.json()["users"]} == {
        active.id,
        collaborator.id,
        leaving.id,
    }
    assert seats_while_archived == seats_before - 1, (
        f"archived user still counted as a seat: before={seats_before}, now={seats_while_archived}"
    )

    with collaborator.client() as client:
        search_archived = {
            entry["id"]
            for entry in client.get("/api/v1/users/search", params={"query": tag}).json()["users"]
        }
        read_shared_chat = client.get(f"/api/v1/chats/share/{share_id}")
        read_shared_note = client.get(f"/api/v1/notes/{note_id}")
    assert search_archived == {active.id, collaborator.id}, (
        f"user search still returned archived account: {search_archived}"
    )
    assert read_shared_chat.status_code == 200, (
        f"collaborator lost shared chat of archived user: HTTP {read_shared_chat.status_code}"
    )
    assert read_shared_note.status_code == 200, (
        f"collaborator lost shared note of archived user: HTTP {read_shared_note.status_code}"
    )

    # Admin can still list, open and delete an archived user's chats.
    with admin.client() as client:
        listed_chats = client.get(f"/api/v1/chats/list/user/{leaving.id}")
        assert listed_chats.status_code == 200, listed_chats.text
        assert [chat["id"] for chat in listed_chats.json()] == [chat_id]
        opened = client.get(f"/api/v1/chats/{chat_id}")
        assert opened.status_code == 200, opened.text
        removed = client.delete(f"/api/v1/chats/{chat_id}")
        assert removed.status_code == 200, removed.text
        assert client.get(f"/api/v1/chats/list/user/{leaving.id}").json() == []

    # Restoring brings the user back to search and the seat count.
    assert restore(admin, leaving.id).status_code == 200
    with collaborator.client() as client:
        search_restored = {
            entry["id"]
            for entry in client.get("/api/v1/users/search", params={"query": tag}).json()["users"]
        }
    assert search_restored == {active.id, collaborator.id, leaving.id}, search_restored
    with admin.client() as client:
        seats_restored = client.get("/api/config").json()["user_count"]
    assert seats_restored == seats_before, (
        f"restored user did not return to seat count: expected {seats_before}, got {seats_restored}"
    )

    # An archived user can still be permanently deleted.
    assert archive(admin, leaving.id).status_code == 200
    assert delete(admin, leaving.id).json() is True
    with admin.client() as client:
        assert client.get(f"/api/v1/users/{leaving.id}").status_code == 400
