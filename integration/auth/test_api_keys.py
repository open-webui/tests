"""Journey: personal API keys, from generation to the switches that take them away.

With API keys switched on and the `features.api_keys` permission granted, an account generates a
key (returned in full once), reads back only its masked hint (`sk-…<last4>`) and signs requests
with the key as itself; the database stores only the SHA-256 hex digest (which is refused as a
Bearer or `x-api-key` credential). Generating again replaces the key and deleting it ends it.
Switching API keys off, or withdrawing the permission, refuses generation and stops existing keys
working, though an admin keeps the permission regardless. With endpoint restrictions on, a key only
reaches the paths on the allowed list, while a session token of the same account goes everywhere as
before. An entry covers the paths under it by whole segments only, a key restricted to the routes a
chat client needs still runs that client and nothing else, and a key sent in the `x-api-key` header
(for a proxy that keeps `Authorization` for itself) acts as its owner under the same restrictions.
A key acts on the account's status route: since 24e30d1cb the session route `/api/v1/auths/`
answers a signed-in session only.

Since 360d81dfe and fdaa240d4 (v0.12.5) an admin rotates or deletes an account's key from the
Edit User dialog. A rotation hands back a new working key once, uncached, stores only its SHA-256
digest with its hint and ends the old one; it is refused while API keys are off, the account lacks
the permission (admins exempt) or the account is archived (9097db95d, #36244 / PR #36252), and
stores nothing then. Deleting works even with API keys off or while the account is archived.
Only the first admin manages the first admin's key, and an unknown account is not found.

Since dev 4de45d77d2 generating or rotating a key needs a sign-in or an identity check from the
last five minutes (v0.14.2 changelog, "Identity confirmation"). The session an admin gets on adding
an account is no sign-in of that account, so it neither generates that account a key nor rotates
another account's key. An API key generates no key either, and once the account signs in itself,
it gets its key. A script confirms its identity by signing in again, which `confirmed_post` does
when an action is refused for that, so the shared admin's sign-in may be of any age.

A script that opens an artifact page gets a link that needs no sign-in. The links made with a key
end once the key stops working: replaced, deleted, API keys switched off or the permission
withdrawn. Links from the new key or the owner's own sign-in go on.

Discriminates: fails with the endpoint-restriction check in `get_current_user_by_api_key`
removed (the key reaches a path outside the allowed list); matching an entry as a plain string
prefix fails the segment test, and dropping the custom header from the ASGI middleware fails the
`x-api-key` test. In a backend copy on dev 05e115366, dropping the `no-store` header, the
first-user guard, the switch and permission gate on rotation or the unknown-user check each turns
its admin test red, as does gating the admin delete on the API keys switch. On dev d1de80a59,
storing the plaintext key in `update_user_api_key_by_id` or returning the raw key from
`GET /api/v1/auths/api_key` turns the generation and rotation tests red. The archived-account
rotation test fails on dev 812bb3864 (rotating an archived user's key returns HTTP 200 and issues a
new key) and passes with 9097db95d applied. The recent sign-in test fails on dev 50f17fcdf9,
before 4de45d77d2 (the admin's session for a new account generates it a key), and in a backend
copy of dev 675336f448 dropping the sign-in check from the admin rotation alone turns it red.
On dev 185c2d10b, where a link made with a key lasts an hour whatever happens to the key, all five
page link cases fail (HTTP 200).
"""

from __future__ import annotations

import hashlib
import json
import uuid

import httpx
import openai
import pytest

from harness import upstream as reply
from harness.actors import confirmed_post, generate_api_key, needs_identity_check, sign_in
from harness.artifacts import ARTIFACTS, create_artifact, switch_artifacts
from harness.backends import read_rows
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
OWN_ACCOUNT = "/api/v1/users/user/status"


def save_admin_config(admin, **changes) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def allow_api_keys_for_users(admin, allowed: bool) -> None:
    with admin.client() as client:
        permissions = client.get(DEFAULT_PERMISSIONS).json()
        permissions["features"]["api_keys"] = allowed
        saved = client.post(DEFAULT_PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text


def status_with_key(instance, api_key: str, path: str = OWN_ACCOUNT) -> int:
    with instance.client(api_key) as client:
        return client.get(path).status_code


def assert_generation_refused(account) -> None:
    # with its identity confirmed, only the switch or the permission can refuse the account
    refused = confirmed_post(account, "/api/v1/auths/api_key")
    assert refused.status_code == 403 and not needs_identity_check(refused), (
        f"{account.email} was not refused a key for the switch or permission: {refused.text}"
    )


def admin_added_by(admin) -> dict:
    """A new admin account and the session the admin gets on adding it, before it signs in."""
    suffix = uuid.uuid4().hex[:16]
    account = {"email": f"added-{suffix}@example.com", "password": "userpassword123"}
    with admin.client() as client:
        added = client.post(
            "/api/v1/auths/add", json={**account, "name": f"Added {suffix}", "role": "admin"}
        )
    assert added.status_code == 200 and added.json().get("token"), added.text
    return {**account, "session": added.json()["token"]}


@pytest.fixture
def api_keys_on(admin, preserve):
    preserve("admin_config", "permissions")
    save_admin_config(admin, ENABLE_API_KEYS=True, ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=False)
    allow_api_keys_for_users(admin, True)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _hint(api_key: str) -> str:
    return f"{api_key[:3]}…{api_key[-4:]}"


def _stored_api_key_row(instance, user_id: str) -> dict:
    rows = read_rows(
        instance,
        "SELECT key, data FROM api_key WHERE user_id = :user_id",
        {"user_id": user_id},
    )
    assert len(rows) == 1, f"expected one api_key row for {user_id}, got {rows}"
    data = rows[0]["data"]
    return {
        "key": rows[0]["key"],
        "data": json.loads(data) if isinstance(data, str) else data,
    }


def test_a_key_is_generated_read_back_and_acts_as_its_owner(instance, make_user, api_keys_on):
    account = make_user()

    api_key = generate_api_key(account)
    digest = _sha256(api_key)
    expected_hint = _hint(api_key)
    stored = _stored_api_key_row(instance, account.id)

    with account.client() as client:
        read_back = client.get("/api/v1/auths/api_key")
    with instance.client(api_key) as client:
        session = client.get(OWN_ACCOUNT)

    assert api_key.startswith("sk-")
    assert stored["key"] == digest and stored["key"] != api_key, (
        f"api_key.key did not store sha256 digest: {stored['key']!r}"
    )
    assert stored["data"] == {"hint": expected_hint}
    assert status_with_key(instance, digest) == 401
    assert read_back.status_code == 200, read_back.text
    assert read_back.json()["api_key"] == expected_hint
    assert session.status_code == 200, session.text
    assert session.json()["id"] == account.id


def test_only_a_recent_sign_in_generates_or_replaces_a_key(instance, admin, make_user, api_keys_on):
    account = make_user()
    account_key = generate_api_key(account)
    added = admin_added_by(admin)

    with instance.client(added["session"]) as client:
        generated = client.post("/api/v1/auths/api_key")
        rotated = client.post(f"/api/v1/users/{account.id}/api_key/rotate")
        stored = client.get("/api/v1/auths/api_key")
    with instance.client(account_key) as client:
        generated_by_a_key = client.post("/api/v1/auths/api_key")
    with instance.client(sign_in(instance, added["email"], added["password"])) as client:
        generated_after_signing_in = client.post("/api/v1/auths/api_key")

    assert needs_identity_check(generated), (
        f"the admin's session for a new account generated it a key: HTTP {generated.status_code} "
        f"{generated.text}"
    )
    assert needs_identity_check(rotated), (
        f"the admin's session for a new account rotated a key: HTTP {rotated.status_code} "
        f"{rotated.text}"
    )
    assert stored.status_code == 404, "a refused generation stored a key"
    assert generated_by_a_key.status_code == 403, (
        f"an API key generated a key: HTTP {generated_by_a_key.status_code}"
    )
    assert status_with_key(instance, account_key) == 200, "a refused rotation ended the key"
    assert generated_after_signing_in.status_code == 200, (
        f"the account was refused a key right after signing in: {generated_after_signing_in.text}"
    )


def test_a_deleted_key_stops_working(instance, make_user, api_keys_on):
    account = make_user()
    api_key = generate_api_key(account)

    with account.client() as client:
        deleted = client.delete("/api/v1/auths/api_key")
        read_back = client.get("/api/v1/auths/api_key")

    assert deleted.status_code == 200 and deleted.json() is True
    assert read_back.status_code == 404
    assert status_with_key(instance, api_key) == 401


def test_generating_again_replaces_the_old_key(instance, make_user, api_keys_on):
    account = make_user()
    old_key = generate_api_key(account)

    new_key = generate_api_key(account)

    assert new_key != old_key
    assert status_with_key(instance, new_key) == 200
    assert status_with_key(instance, old_key) == 401


def test_api_keys_switched_off_refuse_generation_and_existing_keys(
    instance, admin, make_user, api_keys_on
):
    account = make_user()
    api_key = generate_api_key(account)

    save_admin_config(admin, ENABLE_API_KEYS=False)

    assert_generation_refused(account)
    assert_generation_refused(admin)
    assert status_with_key(instance, api_key) == 403


def test_without_the_permission_a_user_gets_no_key_and_an_admin_still_does(
    instance, admin, make_user, api_keys_on
):
    account, other_admin = make_user(), make_user(role="admin")
    api_key = generate_api_key(account)

    allow_api_keys_for_users(admin, False)

    assert_generation_refused(account)
    assert status_with_key(instance, api_key) == 403
    assert status_with_key(instance, generate_api_key(other_admin)) == 200


def test_a_restricted_key_reaches_only_the_allowed_paths(instance, admin, make_user, api_keys_on):
    account = make_user()
    api_key = generate_api_key(account)

    save_admin_config(
        admin,
        ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=True,
        API_KEYS_ALLOWED_ENDPOINTS="/api/v1/chats, /api/models",
    )

    assert status_with_key(instance, api_key, "/api/v1/chats/") == 200
    assert status_with_key(instance, api_key, "/api/models") == 200
    assert status_with_key(instance, api_key, OWN_ACCOUNT) == 403
    assert status_with_key(instance, api_key, "/api/v1/users/user/settings") == 403
    with account.client() as client:
        assert client.get(OWN_ACCOUNT).status_code == 200
        assert client.get("/api/v1/users/user/settings").status_code == 200


def test_an_allowed_entry_covers_whole_path_segments_only(instance, admin, make_user, api_keys_on):
    api_key = generate_api_key(make_user())

    save_admin_config(
        admin,
        ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=True,
        API_KEYS_ALLOWED_ENDPOINTS="/api/v1/chat, /api/v1/users/user",
    )

    assert status_with_key(instance, api_key, OWN_ACCOUNT) == 200
    assert status_with_key(instance, api_key, "/api/v1/chats/") == 403


def test_a_key_restricted_to_the_chat_routes_runs_a_client_and_nothing_more(
    instance, admin, make_user, api_keys_on, upstream
):
    api_key = generate_api_key(make_user())
    prompt = f"are you there? {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("still answering", match=reply.answering(prompt)))
    save_admin_config(
        admin,
        ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=True,
        API_KEYS_ALLOWED_ENDPOINTS="/api/models, /api/chat/completions",
    )
    client = openai.OpenAI(api_key=api_key, base_url=f"{instance.base_url}/api", max_retries=0)

    listed = [model.id for model in client.models.list().data]
    completion = client.chat.completions.create(
        model=MOCK_MODEL_ID, messages=[{"role": "user", "content": prompt}]
    )
    with instance.client(api_key) as raw:
        upload = raw.post("/api/v1/files/", files={"file": ("a.txt", b"text", "text/plain")})

    assert MOCK_MODEL_ID in listed
    assert completion.choices[0].message.content == "still answering"
    assert upload.status_code == 403, upload.text


def test_a_key_in_the_x_api_key_header_acts_as_its_owner_under_the_restrictions(
    instance, admin, make_user, api_keys_on
):
    account = make_user()
    api_key = generate_api_key(account)

    with httpx.Client(
        base_url=instance.base_url, headers={"x-api-key": api_key}, timeout=30.0
    ) as client:
        own_account = client.get(OWN_ACCOUNT)
        save_admin_config(
            admin,
            ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=True,
            API_KEYS_ALLOWED_ENDPOINTS="/api/models",
        )
        allowed = client.get("/api/models")
        outside = client.get(OWN_ACCOUNT)

    assert own_account.status_code == 200, own_account.text
    assert own_account.json()["id"] == account.id
    assert allowed.status_code == 200, allowed.text
    assert outside.status_code == 403, outside.text


def rotate_for(admin, account_id: str) -> httpx.Response:
    return confirmed_post(admin, f"/api/v1/users/{account_id}/api_key/rotate")


def delete_for(admin, account_id: str) -> httpx.Response:
    with admin.client() as client:
        return client.delete(f"/api/v1/users/{account_id}/api_key")


def own_key_status(account) -> int:
    with account.client() as client:
        return client.get("/api/v1/auths/api_key").status_code


def test_an_admin_rotates_an_accounts_key_and_only_the_new_one_works(
    instance, admin, make_user, api_keys_on
):
    account = make_user()
    old_key = generate_api_key(account)

    rotated = rotate_for(admin, account.id)

    assert rotated.status_code == 200, rotated.text
    assert rotated.headers.get("cache-control") == "no-store", rotated.headers
    new_key = rotated.json()["api_key"]
    assert new_key.startswith("sk-") and new_key != old_key
    new_digest = _sha256(new_key)
    expected_hint = _hint(new_key)
    stored = _stored_api_key_row(instance, account.id)
    assert stored["key"] == new_digest and stored["key"] != new_key, (
        f"rotated api_key.key did not store sha256 digest: {stored['key']!r}"
    )
    assert stored["data"] == {"hint": expected_hint}
    assert status_with_key(instance, new_digest) == 401
    with instance.client(new_key) as client:
        session = client.get(OWN_ACCOUNT)
    assert session.status_code == 200, session.text
    assert session.json()["id"] == account.id
    assert status_with_key(instance, old_key) == 401
    with account.client() as client:
        assert client.get("/api/v1/auths/api_key").json()["api_key"] == expected_hint
    with admin.client() as client:
        listed = client.get(f"/api/v1/users/{account.id}")
    assert listed.status_code == 200, listed.text
    assert new_key not in listed.text, "the account's record shows the admin its key"


def test_an_admin_deletes_an_accounts_key_even_with_api_keys_switched_off(
    instance, admin, make_user, api_keys_on
):
    account = make_user()
    api_key = generate_api_key(account)
    save_admin_config(admin, ENABLE_API_KEYS=False)

    deleted = delete_for(admin, account.id)

    assert deleted.status_code == 200 and deleted.json() is True, deleted.text
    # with keys back on, a key that survived would answer 200 again
    save_admin_config(admin, ENABLE_API_KEYS=True)
    assert own_key_status(account) == 404
    assert status_with_key(instance, api_key) == 401


def test_an_admin_cannot_rotate_a_key_the_account_could_not_generate(
    instance, admin, make_user, api_keys_on
):
    account, other_admin = make_user(), make_user(role="admin")

    allow_api_keys_for_users(admin, False)
    refused_without_permission = rotate_for(admin, account.id)
    allowed_for_an_admin = rotate_for(admin, other_admin.id)
    save_admin_config(admin, ENABLE_API_KEYS=False)
    refused_while_off = rotate_for(admin, other_admin.id)
    # the account reads its own key only with keys on and the permission granted
    save_admin_config(admin, ENABLE_API_KEYS=True)
    allow_api_keys_for_users(admin, True)

    assert refused_without_permission.status_code == 403, refused_without_permission.text
    assert "api_key" not in refused_without_permission.json()
    assert own_key_status(account) == 404, "a refused rotation still stored a key"
    assert allowed_for_an_admin.status_code == 200, allowed_for_an_admin.text
    assert refused_while_off.status_code == 403, refused_while_off.text
    allowed_key = allowed_for_an_admin.json()["api_key"]
    with other_admin.client() as client:
        stored = client.get("/api/v1/auths/api_key").json()["api_key"]
    assert stored == _hint(allowed_key), "a refused rotation replaced the key"
    assert status_with_key(instance, allowed_key) == 200, "a refused rotation replaced the key"


def test_only_the_first_admin_manages_the_first_admins_key(instance, admin, make_user, api_keys_on):
    other_admin = make_user(role="admin")

    own_rotation = rotate_for(admin, admin.id)
    assert own_rotation.status_code == 200, own_rotation.text
    rotated_by_another = rotate_for(other_admin, admin.id)
    deleted_by_another = delete_for(other_admin, admin.id)
    first_admin_key_status = status_with_key(instance, own_rotation.json()["api_key"])
    own_deletion = delete_for(admin, admin.id)

    assert rotated_by_another.status_code == 403, rotated_by_another.text
    assert "api_key" not in rotated_by_another.json()
    assert deleted_by_another.status_code == 403, deleted_by_another.text
    assert first_admin_key_status == 200, "another admin replaced or revoked the first admin's key"
    assert own_deletion.status_code == 200 and own_deletion.json() is True, own_deletion.text
    assert own_key_status(admin) == 404


def test_rotating_or_deleting_the_key_of_an_unknown_account_is_not_found(admin, api_keys_on):
    unknown = f"no-such-user-{uuid.uuid4().hex}"

    assert rotate_for(admin, unknown).status_code == 404
    assert delete_for(admin, unknown).status_code == 404


def test_an_admin_cannot_rotate_an_archived_accounts_key_but_can_delete_it(
    instance, admin, make_user, api_keys_on
):
    account = make_user()
    other_admin = make_user(role="admin")
    old_key = generate_api_key(account)
    assert status_with_key(instance, old_key) == 200

    with admin.client() as client:
        for target in (account, other_admin):
            archived = client.post(f"/api/v1/users/{target.id}/archive")
            assert archived.status_code == 200, archived.text

    refused_user = rotate_for(admin, account.id)
    refused_admin = rotate_for(admin, other_admin.id)
    assert refused_user.status_code == 403, (
        f"rotating an archived user's key answered {refused_user.status_code}: {refused_user.text}"
    )
    assert "api_key" not in refused_user.json()
    assert refused_admin.status_code == 403, (
        f"rotating an archived admin's key answered {refused_admin.status_code}: "
        f"{refused_admin.text}"
    )
    assert "api_key" not in refused_admin.json()
    assert (
        read_rows(
            instance,
            "SELECT key FROM api_key WHERE user_id = :user_id",
            {"user_id": other_admin.id},
        )
        == []
    ), "refused rotation for an archived account still stored an api_key row"

    # Deleting an archived account's key still works and keeps the old key revoked after restore.
    deleted = delete_for(admin, account.id)
    assert deleted.status_code == 200 and deleted.json() is True, deleted.text

    with admin.client() as client:
        for target in (account, other_admin):
            restored = client.post(f"/api/v1/users/{target.id}/restore")
            assert restored.status_code == 200, restored.text

    fresh_user_token = sign_in(instance, account.email, account.password)
    fresh_admin_token = sign_in(instance, other_admin.email, other_admin.password)
    with instance.client(fresh_user_token) as client:
        assert client.get("/api/v1/auths/api_key").status_code == 404
    with instance.client(fresh_admin_token) as client:
        assert client.get("/api/v1/auths/api_key").status_code == 404
    assert status_with_key(instance, old_key) == 401

    # Once restored, rotation works again.
    rotated = rotate_for(admin, account.id)
    assert rotated.status_code == 200, rotated.text
    assert status_with_key(instance, rotated.json()["api_key"]) == 200


@pytest.mark.parametrize(
    "ending",
    ["replaced", "deleted", "deleted by an admin", "switched off", "left without permission"],
)
def test_a_page_link_made_with_a_key_ends_with_that_key(
    instance, admin, make_user, api_keys_on, ending
):
    switch_artifacts(admin, True)
    owner = make_user()
    page = create_artifact(owner)

    def page_link(token: str) -> str:
        with instance.client(token) as client:
            opened = client.post(
                f"{ARTIFACTS}/{page['id']}/view", json={"origin": instance.base_url}
            )
        assert opened.status_code == 200, opened.text
        return opened.json()["path"]

    def status(link: str) -> int:
        return httpx.get(f"{instance.base_url}{link}", timeout=60.0).status_code

    from_key, from_sign_in = page_link(generate_api_key(owner)), page_link(owner.token)
    assert (status(from_key), status(from_sign_in)) == (200, 200)

    if ending == "replaced":
        new_key = generate_api_key(owner)
        assert status(page_link(new_key)) == 200
    elif ending == "switched off":
        save_admin_config(admin, ENABLE_API_KEYS=False)
    elif ending == "left without permission":
        allow_api_keys_for_users(admin, False)
    else:
        if ending == "deleted by an admin":
            deleted = delete_for(admin, owner.id)
        else:
            with owner.client() as client:
                deleted = client.delete("/api/v1/auths/api_key")
        assert deleted.status_code == 200 and deleted.json() is True, deleted.text

    assert status(from_key) == 401, f"the link still opens the page after its key was {ending}"
    assert status(from_sign_in) == 200, "the link from the owner's own sign-in ended too"
