"""Regression: a user disabled directly in the database signed in again after the upgrade.

Up to v0.14.0 a user whose `auth.active` is false cannot sign in. No release sets it from the app,
so an operator sets it in the database. Dev b6dc17f4d keeps users out by archiving them instead
and dropped `auth.active` without archiving those users, so they signed in again and their API
keys worked (open-webui/open-webui#36240, fix PR #36246). A v0.13.4 data set gets bob disabled
this way and an API key for bob and for alice before the checkout boots on it. After the upgrade
bob cannot sign in, his key is refused and the admin finds him among the archived users. Once the
admin unarchives him he signs in and his key works again. Alice signs in and uses her key
throughout. The downgrade side is in `test_downgrade_to_release.py`.

Discriminates: passes on the fix (PR #36246) on SQLite and Postgres, fails on dev 2730fe125 on
both (bob signs in after the upgrade).
"""

from __future__ import annotations

import pytest

from harness.prepared_data import ReleaseData, run_sql
from harness.upgraded_release import Upgraded, upgraded_release
from integration.auth.test_api_keys import (
    allow_api_keys_for_users,
    save_admin_config,
    status_with_key,
)

pytestmark = [
    pytest.mark.regression,
    pytest.mark.slow,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.backend_invariant,
]

API_KEYS = {
    "alice": "sk-0123456789abcdef0123456789ab5555",
    "bob": "sk-fedcba9876543210fedcba9876546666",
}
REFUSED = (400, 401, 403)


def _disable_bob_and_give_keys(release: ReleaseData) -> None:
    accounts = release.manifest["accounts"]
    run_sql(
        release.database_url,
        "UPDATE auth SET active = :active WHERE id = :id",
        {"active": False, "id": accounts["bob"]["id"]},
    )
    run_sql(
        release.database_url,
        "INSERT INTO api_key (id, user_id, key, created_at, updated_at)"
        " VALUES (:id, :user_id, :key, 0, 0)",
        [
            {"id": f"key_{who}", "user_id": accounts[who]["id"], "key": key}
            for who, key in API_KEYS.items()
        ],
    )


def _listed(upgraded: Upgraded, email: str, archived: bool) -> bool:
    with upgraded.client("admin") as client:
        found = client.get("/api/v1/users/", params={"query": email, "archived": archived})
    assert found.status_code == 200, f"the admin cannot list users: {found.text}"
    return email in {user["email"] for user in found.json()["users"]}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("v0.13.4-sqlite", id="v0.13.4-sqlite"),
        pytest.param(
            "v0.13.4-postgres", marks=pytest.mark.requires_postgres, id="v0.13.4-postgres"
        ),
    ],
)
def test_a_user_disabled_in_the_database_stays_out_until_an_admin_restores_them(name, tmp_path):
    with upgraded_release(name, tmp_path, prepare=_disable_bob_and_give_keys) as upgraded:
        admin = upgraded.actor("admin")
        save_admin_config(admin, ENABLE_API_KEYS=True, ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=False)
        allow_api_keys_for_users(admin, True)
        bob = upgraded.manifest["accounts"]["bob"]

        alice_signed_in = upgraded.sign_in("alice")
        assert alice_signed_in.status_code == 200, f"alice cannot sign in: {alice_signed_in.text}"
        alice_key = status_with_key(upgraded.backend, API_KEYS["alice"])
        assert alice_key == 200, f"alice's API key answers {alice_key} after the upgrade"

        signed_in = upgraded.sign_in("bob")
        assert signed_in.status_code in REFUSED, (
            f"bob, disabled before the upgrade, signs in after it ({signed_in.status_code})"
        )
        bob_key = status_with_key(upgraded.backend, API_KEYS["bob"])
        assert bob_key in REFUSED, f"bob's API key answers {bob_key} after the upgrade"
        assert _listed(upgraded, bob["email"], archived=True), (
            "the admin does not find bob among the archived users"
        )
        assert not _listed(upgraded, bob["email"], archived=False), (
            "bob is listed among the active users"
        )

        with upgraded.client("admin") as client:
            restored = client.post(f"/api/v1/users/{bob['id']}/restore")
        assert restored.status_code == 200, f"the admin cannot restore bob: {restored.text}"
        signed_in = upgraded.sign_in("bob")
        assert signed_in.status_code == 200, f"bob cannot sign in once restored: {signed_in.text}"
        bob_key = status_with_key(upgraded.backend, API_KEYS["bob"])
        assert bob_key == 200, f"bob's API key answers {bob_key} once he is restored"
