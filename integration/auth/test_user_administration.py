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
collaborators and admins until restored or permanently deleted. Follow-up fixes 43a61cc3c (#36244,
PR #36264), 20b062381 (#36242 / #36244, PR #36267), 92ff989e0 (#36244, PR #36247) and 9df82f4bd
(#36244, PR #36260) apply the `archived` filter alongside `group_id` on `/api/v1/users/`, make
repeat archive and restore requests idempotent without overwriting `archived_at` or `archived_by`,
report accurate `archived` flags in admin, archived and tag chat lists, and mark archived users
offline immediately in status endpoints and `/api/usage` totals. Fix 100cd20ce1
(open-webui/open-webui#36487) trims leading and trailing spaces from emails on sign-in, sign-up,
admin user creation and admin user updates, and validates email format on user updates while
rejecting internal whitespace and malformed domain dots. Since dev 4de45d77d2 creating an API key
needs the account's own recent sign-in, so the archive test signs the account in before it makes
its key and checks that archiving ends that session as well as the one the admin got for it.

Discriminates: each refusal is asserted as a 403 with the stored account unchanged, so a route
that lets the primary admin demote themselves or an admin delete or archive themselves or the
primary admin turns its test red. The access list test passes on dev 485103cde and fails with
44d2dd3d5 reverted (the deleted account's grants are still listed). The archive tests pass on dev
44c01de6f; in a scratch backend copy, leaving `archived_by` unset in `set_archived`, dropping the
`session_stamp` rotation in `set_archived` and removing the `archived_at.is_(None)` filter from
`get_num_users` turn all three archive tests red while the existing nine stay green. Reverting
43a61cc3c turns the group+archived filter check red (`group_id` ignores `archived`), reverting
20b062381 turns the repeat-archive idempotency check red (a second admin overwrites `archived_by`),
and on dev 812bb3864 the chat list `archived` flag check and immediate-offline status/usage check
fail and pass with 92ff989e0 and 9df82f4bd applied. The email trimming and validation test passes
on 100cd20ce1 (open-webui/open-webui#36487) and fails on unmodified dev 73cc89edb8 (padded emails
are saved with surrounding spaces, break clean sign-in and duplicate checks, and internal spaces
or malformed domains are accepted on signup, add and update). On dev 0ef83a734, dropping the
session revocation in `set_archived` turns the credentials test red (the admin-created session
answers again after the restore).
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import make_group
from harness.actors import admin_of, create_user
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


def own_account_status(instance, token: str) -> int:
    with instance.client(token) as client:
        return client.get("/api/v1/auths/").status_code


def sign_up_raw(instance, name: str, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{instance.base_url}/api/v1/auths/signup",
        json={"name": name, "email": email, "password": password},
        timeout=60.0,
    )


def add_user_raw(admin, name: str, email: str, password: str, role: str = "user") -> httpx.Response:
    with admin.client() as client:
        return client.post(
            "/api/v1/auths/add",
            json={"name": name, "email": email, "password": password, "role": role},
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

    # Repeating archive as another admin is a no-op and preserves the original archive record.
    repeated_archive = archive(other_admin, account.id)
    assert repeated_archive.status_code == 200, repeated_archive.text
    repeat_body = repeated_archive.json()
    assert repeat_body["archived_at"] == body["archived_at"], (
        f"repeat archive overwrote archived_at: before={body['archived_at']}, after={repeat_body}"
    )
    assert repeat_body["archived_by"] == admin.id, (
        f"repeat archive overwrote archived_by: "
        f"expected {admin.id}, got {repeat_body['archived_by']}"
    )
    assert repeat_body["updated_at"] == body["updated_at"], repeat_body
    stored_after_repeat = stored_user(admin, account.id)
    assert stored_after_repeat["archived_at"] == body["archived_at"]
    assert stored_after_repeat["archived_by"] == admin.id

    restored = restore(admin, account.id)
    assert restored.status_code == 200, restored.text
    restored_body = restored.json()
    assert restored_body["archived_at"] is None, restored_body
    assert restored_body["archived_by"] is None, restored_body
    assert restored_body["role"] == "user", restored_body
    stored = stored_user(admin, account.id)
    assert stored["archived_at"] is None and stored["archived_by"] is None, stored

    # Repeating restore on an already active account stays a no-op.
    repeated_restore = restore(other_admin, account.id)
    assert repeated_restore.status_code == 200, repeated_restore.text
    repeat_restored = repeated_restore.json()
    assert repeat_restored["archived_at"] is None and repeat_restored["archived_by"] is None
    assert repeat_restored["updated_at"] == restored_body["updated_at"], repeat_restored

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
    # a new key needs the account's own recent sign-in, which the admin's session for it is not
    own_sign_in = sign_in_raw(instance, account.email, account.password)
    assert own_sign_in.status_code == 200, own_sign_in.text
    sessions = {"admin-created": account.token, "signed-in": own_sign_in.json()["token"]}
    with instance.client(sessions["signed-in"]) as client:
        key_resp = client.post("/api/v1/auths/api_key")
        assert key_resp.status_code == 200, key_resp.text
        api_key = key_resp.json()["api_key"]
    for kind, token in sessions.items():
        assert own_account_status(instance, token) == 200, f"{kind} session refused before archive"
    with instance.client(api_key) as client:
        assert client.get("/api/v1/users/user/status").status_code == 200

    assert archive(admin, account.id).status_code == 200

    for kind, token in sessions.items():
        jwt_status = own_account_status(instance, token)
        assert jwt_status == 401, f"archived user's {kind} session still answered {jwt_status}"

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

    # archiving ended the sessions, so a restore does not bring them back
    for kind, token in sessions.items():
        old_jwt_after_restore = own_account_status(instance, token)
        assert old_jwt_after_restore == 401, (
            f"pre-archive {kind} session came back to life after restore: "
            f"HTTP {old_jwt_after_restore}"
        )

    signin_restored = sign_in_raw(instance, account.email, account.password)
    assert signin_restored.status_code == 200, signin_restored.text
    fresh_token = signin_restored.json()["token"]
    with instance.client(fresh_token) as client:
        assert client.get("/api/v1/auths/").status_code == 200


@pytest.mark.slow
def test_archived_accounts_leave_active_lists_and_seat_counts_but_keep_their_data(instance_with):
    # /api/usage counts accounts active in the last 3 minutes; earlier tests' can age out mid-test
    own = instance_with({})
    admin = admin_of(own)
    tag = uuid.uuid4().hex[:8]
    active = create_user(own, name=f"Active {tag}")
    leaving = create_user(own, name=f"Leaving {tag}")
    collaborator = create_user(own, name=f"Collab {tag}")
    group_id = make_group(admin, [active, leaving])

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
        usage_before = client.get("/api/usage").json()["user_count"]
        assert client.get(f"/api/v1/users/{leaving.id}/active").json() == {"active": True}
        info_before = client.get(f"/api/v1/users/{leaving.id}/info").json()
        assert info_before["is_active"] is True and info_before.get("archived_at") is None
    with collaborator.client() as client:
        search_before = {
            entry["id"]
            for entry in client.get("/api/v1/users/search", params={"query": tag}).json()["users"]
        }
        assert client.get(f"/api/v1/chats/share/{share_id}").status_code == 200
        assert client.get(f"/api/v1/notes/{note_id}").status_code == 200
    assert leaving.id in search_before, search_before

    archived_resp = archive(admin, leaving.id)
    assert archived_resp.status_code == 200, archived_resp.text
    archived_at = archived_resp.json()["archived_at"]

    with admin.client() as client:
        active_list = client.get("/api/v1/users/", params={"query": tag, "archived": "false"})
        archived_list = client.get("/api/v1/users/", params={"query": tag, "archived": "true"})
        all_list = client.get("/api/v1/users/", params={"query": tag})
        group_active = client.get(
            "/api/v1/users/", params={"group_id": group_id, "archived": "false"}
        )
        group_archived = client.get(
            "/api/v1/users/", params={"group_id": group_id, "archived": "true"}
        )
        group_all = client.get("/api/v1/users/", params={"group_id": group_id})
        seats_while_archived = client.get("/api/config").json()["user_count"]
        usage_while_archived = client.get("/api/usage").json()["user_count"]
        active_status = client.get(f"/api/v1/users/{leaving.id}/active").json()
        info_archived = client.get(f"/api/v1/users/{leaving.id}/info").json()
        admin_user_archived = client.get(f"/api/v1/users/{leaving.id}").json()
    assert active_list.status_code == 200, active_list.text
    assert archived_list.status_code == 200, archived_list.text
    assert all_list.status_code == 200, all_list.text
    assert group_active.status_code == 200, group_active.text
    assert group_archived.status_code == 200, group_archived.text
    assert group_all.status_code == 200, group_all.text
    assert {entry["id"] for entry in active_list.json()["users"]} == {active.id, collaborator.id}
    assert {entry["id"] for entry in archived_list.json()["users"]} == {leaving.id}
    assert {entry["id"] for entry in all_list.json()["users"]} == {
        active.id,
        collaborator.id,
        leaving.id,
    }
    assert {entry["id"] for entry in group_active.json()["users"]} == {active.id}, (
        f"group_id + archived=false did not exclude archived member: {group_active.json()}"
    )
    assert {entry["id"] for entry in group_archived.json()["users"]} == {leaving.id}, (
        f"group_id + archived=true did not isolate archived member: {group_archived.json()}"
    )
    assert {entry["id"] for entry in group_all.json()["users"]} == {active.id, leaving.id}
    assert seats_while_archived == seats_before - 1, (
        f"archived user still counted as a seat: before={seats_before}, now={seats_while_archived}"
    )
    assert active_status == {"active": False}, (
        f"archived user still reported online: {active_status}"
    )
    assert info_archived["is_active"] is False, (
        f"/users/{{id}}/info still reported archived user active: {info_archived}"
    )
    assert info_archived["archived_at"] == archived_at, info_archived
    assert admin_user_archived["is_active"] is False, (
        f"/users/{{id}} still reported archived user active: {admin_user_archived}"
    )
    assert usage_while_archived == usage_before - 1, (
        f"archived user still counted in /api/usage: "
        f"before={usage_before}, now={usage_while_archived}"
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

    # Restoring brings the user back to search, online status, usage totals and the seat count.
    assert restore(admin, leaving.id).status_code == 200
    with collaborator.client() as client:
        search_restored = {
            entry["id"]
            for entry in client.get("/api/v1/users/search", params={"query": tag}).json()["users"]
        }
    assert search_restored == {active.id, collaborator.id, leaving.id}, search_restored
    with admin.client() as client:
        seats_restored = client.get("/api/config").json()["user_count"]
        usage_restored = client.get("/api/usage").json()["user_count"]
        info_restored = client.get(f"/api/v1/users/{leaving.id}/info").json()
    assert seats_restored == seats_before, (
        f"restored user did not return to seat count: expected {seats_before}, got {seats_restored}"
    )
    assert usage_restored == usage_before, (
        f"restored user did not return to /api/usage: expected {usage_before}, got {usage_restored}"
    )
    assert info_restored["is_active"] is True and info_restored["archived_at"] is None

    # An archived user can still be permanently deleted.
    assert archive(admin, leaving.id).status_code == 200
    assert delete(admin, leaving.id).json() is True
    with admin.client() as client:
        assert client.get(f"/api/v1/users/{leaving.id}").status_code == 400


def test_chat_lists_report_actual_archived_flag_for_archived_chats(admin, make_user):
    tag = f"tag-{uuid.uuid4().hex[:8]}"
    account = make_user()

    with account.client() as client:
        active_resp = client.post("/api/v1/chats/new", json={"chat": {"title": f"active {tag}"}})
        archived_resp = client.post(
            "/api/v1/chats/new", json={"chat": {"title": f"archived {tag}"}}
        )
        assert active_resp.status_code == 200, active_resp.text
        assert archived_resp.status_code == 200, archived_resp.text
        active_chat_id = active_resp.json()["id"]
        archived_chat_id = archived_resp.json()["id"]

        for cid in (active_chat_id, archived_chat_id):
            tagged = client.post(f"/api/v1/chats/{cid}/tags", json={"name": tag})
            assert tagged.status_code == 200, tagged.text

        toggled = client.post(f"/api/v1/chats/{archived_chat_id}/archive")
        assert toggled.status_code == 200, toggled.text
        assert toggled.json()["archived"] is True

        own_archived = client.get("/api/v1/chats/archived")
        assert own_archived.status_code == 200, own_archived.text
        own_archived_flags = {c["id"]: c["archived"] for c in own_archived.json()}
        assert own_archived_flags == {archived_chat_id: True}, (
            f"/chats/archived misreported archived flag: {own_archived.json()}"
        )

        by_tag = client.post("/api/v1/chats/tags", json={"name": tag})
        assert by_tag.status_code == 200, by_tag.text
        by_tag_flags = {c["id"]: c["archived"] for c in by_tag.json()}
        assert by_tag_flags == {active_chat_id: False, archived_chat_id: True}, (
            f"/chats/tags misreported archived flags: {by_tag_flags}"
        )

    with admin.client() as client:
        admin_list = client.get(f"/api/v1/chats/list/user/{account.id}")
    assert admin_list.status_code == 200, admin_list.text
    admin_flags = {c["id"]: c["archived"] for c in admin_list.json()}
    assert admin_flags == {active_chat_id: False, archived_chat_id: True}, (
        f"/chats/list/user misreported archived flags: {admin_flags}"
    )


@pytest.mark.regression
def test_emails_are_trimmed_and_validated_on_add_update_signup_and_signin(
    instance, admin, make_user, preserve
):
    """open-webui/open-webui#36487: surrounding spaces broke sign-in and duplicate checks."""
    preserve("admin_config")
    _save_admin_config(admin, ENABLE_SIGNUP=True)
    tag = uuid.uuid4().hex[:8]
    password = "userpassword123"

    # Add User trims surrounding spaces and accepts sign-in with or without padding.
    gina_email = f"gina-{tag}@example.com"
    added_gina = add_user_raw(admin, "Gina", f" {gina_email} ", password)
    assert added_gina.status_code == 200, added_gina.text
    gina_body = added_gina.json()
    assert gina_body["email"] == gina_email, (
        f"add user did not trim email (open-webui/open-webui#36487): {gina_body['email']!r}"
    )
    assert stored_user(admin, gina_body["id"])["email"] == gina_email

    for candidate in (gina_email, f" {gina_email} "):
        signed_in = sign_in_raw(instance, candidate, password)
        assert signed_in.status_code == 200, (
            f"sign-in with {candidate!r} failed after padded add "
            f"(open-webui/open-webui#36487): HTTP {signed_in.status_code} {signed_in.text}"
        )
        assert signed_in.json()["email"] == gina_email

    # Duplicate check matches after a padded email was added.
    erin_email = f"erin-{tag}@example.com"
    added_erin = add_user_raw(admin, "Erin", f"{erin_email} ", password)
    assert added_erin.status_code == 200, added_erin.text
    assert added_erin.json()["email"] == erin_email

    for duplicate in (erin_email, f" {erin_email} "):
        dup_resp = add_user_raw(admin, "Erin Duplicate", duplicate, password)
        assert dup_resp.status_code == 400, (
            f"duplicate add for {duplicate!r} was not refused "
            f"(open-webui/open-webui#36487): HTTP {dup_resp.status_code} {dup_resp.text}"
        )
        assert "already registered" in dup_resp.json()["detail"].lower(), dup_resp.text

    # Add User rejects internal spaces and malformed domains.
    invalid_addresses = (
        f"gi na-{tag}@example.com",
        f"user-{tag}@example..com",
        f"a b-{tag}@localhost",
        f"user-{tag}@.example.com",
        f"user-{tag}@example.com.",
    )
    for bad_email in invalid_addresses:
        bad_add = add_user_raw(admin, "Bad Add", bad_email, password)
        assert bad_add.status_code == 400, (
            f"add user accepted invalid email {bad_email!r} "
            f"(open-webui/open-webui#36487): HTTP {bad_add.status_code} {bad_add.text}"
        )
        assert "email format" in bad_add.json()["detail"].lower(), bad_add.text

    # Edit User trims surrounding spaces and keeps sign-in working on the trimmed address.
    account = make_user()
    bob_email = f"bob-{tag}@example.com"
    updated_bob = update(admin, account.id, email=f" {bob_email} ")
    assert updated_bob.status_code == 200, updated_bob.text
    assert updated_bob.json()["email"] == bob_email, (
        f"user update did not trim email (open-webui/open-webui#36487): "
        f"{updated_bob.json()['email']!r}"
    )
    assert stored_user(admin, account.id)["email"] == bob_email
    assert sign_in_raw(instance, bob_email, account.password).status_code == 200
    assert sign_in_raw(instance, f" {bob_email} ", account.password).status_code == 200

    # Edit User rejects invalid formats and padded duplicates without changing email.
    for bad_email in (f"not-an-email-{tag}", *invalid_addresses):
        bad_update = update(admin, account.id, email=bad_email)
        assert bad_update.status_code == 400, (
            f"user update accepted invalid email {bad_email!r} "
            f"(open-webui/open-webui#36487): HTTP {bad_update.status_code} {bad_update.text}"
        )
        assert "email format" in bad_update.json()["detail"].lower(), bad_update.text
    assert stored_user(admin, account.id)["email"] == bob_email

    padded_taken = update(admin, account.id, email=f" {gina_email} ")
    assert padded_taken.status_code == 400, (
        f"user update accepted padded taken email (open-webui/open-webui#36487): "
        f"HTTP {padded_taken.status_code} {padded_taken.text}"
    )
    assert "already registered" in padded_taken.json()["detail"].lower(), padded_taken.text
    assert stored_user(admin, account.id)["email"] == bob_email

    # Nearby: editing name and role without changing email still works cleanly.
    renamed = update(admin, account.id, name=f"Bob Renamed {tag}", role="admin")
    assert renamed.status_code == 200, renamed.text
    stored_after_rename = stored_user(admin, account.id)
    assert stored_after_rename["name"] == f"Bob Renamed {tag}"
    assert stored_after_rename["role"] == "admin"
    assert stored_after_rename["email"] == bob_email

    # Sign Up trims surrounding spaces, blocks duplicates and rejects invalid formats.
    carol_email = f"carol-{tag}@example.com"
    signed_up_carol = sign_up_raw(instance, "Carol", f" {carol_email} ", password)
    assert signed_up_carol.status_code == 200, signed_up_carol.text
    carol_body = signed_up_carol.json()
    assert carol_body["email"] == carol_email, (
        f"signup did not trim email (open-webui/open-webui#36487): {carol_body['email']!r}"
    )
    assert stored_user(admin, carol_body["id"])["email"] == carol_email
    assert sign_in_raw(instance, carol_email, password).status_code == 200
    assert sign_in_raw(instance, f" {carol_email} ", password).status_code == 200

    for duplicate in (carol_email, f" {carol_email} "):
        dup_signup = sign_up_raw(instance, "Carol Duplicate", duplicate, password)
        assert dup_signup.status_code == 400, (
            f"duplicate signup for {duplicate!r} was not refused "
            f"(open-webui/open-webui#36487): HTTP {dup_signup.status_code} {dup_signup.text}"
        )
        assert "already registered" in dup_signup.json()["detail"].lower(), dup_signup.text

    for bad_email in invalid_addresses:
        bad_signup = sign_up_raw(instance, "Bad Signup", bad_email, password)
        assert bad_signup.status_code == 400, (
            f"signup accepted invalid email {bad_email!r} "
            f"(open-webui/open-webui#36487): HTTP {bad_signup.status_code} {bad_signup.text}"
        )
        assert "email format" in bad_signup.json()["detail"].lower(), bad_signup.text
        with admin.client() as client:
            listed = client.get("/api/v1/users/", params={"query": bad_email}).json()["users"]
        assert listed == [], f"rejected signup still created account for {bad_email!r}: {listed}"

    # Nearby: @localhost with surrounding spaces works on sign-up and sign-in.
    eve_email = f"eve-{tag}@localhost"
    signed_up_eve = sign_up_raw(instance, "Eve", f"  {eve_email}  ", password)
    assert signed_up_eve.status_code == 200, (
        f"signup for padded @localhost failed (open-webui/open-webui#36487): "
        f"HTTP {signed_up_eve.status_code} {signed_up_eve.text}"
    )
    eve_body = signed_up_eve.json()
    assert eve_body["email"] == eve_email, eve_body
    assert stored_user(admin, eve_body["id"])["email"] == eve_email
    assert sign_in_raw(instance, eve_email, password).status_code == 200
    assert sign_in_raw(instance, f"  {eve_email}  ", password).status_code == 200
