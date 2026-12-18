"""Journey: who may sign up, and the role a new account starts with.

The first account on an instance becomes its admin and switches self-service sign-up off. With
sign-up switched back on, a later account gets the default user role, `pending` unless the admin
changed it, and a pending account can see its own session but is refused on every user route
until an admin lets it in; with the default role `admin` a sign-up is an admin straight away. An
address without a dot in its domain is refused and creates nothing, except one at `localhost`.
With sign-up off the form is refused and no account appears, while an admin can still add
accounts of any role from the admin panel. Since ad06ae09e (#36276 / PR #36280), archived accounts
still count toward existing accounts, so a password sign-up, LDAP sign-in or OAuth sign-in when
only archived accounts exist, or an OAuth sign-in by the sole active non-admin alongside archived
accounts, never assigns the `admin` role as if the instance were empty. An admin set up from
`WEBUI_ADMIN_EMAIL` with spaces or a line break around the address is stored under the plain
address and signs in with it, is the only account and leaves sign-up closed (1e96c53d2, #36487).

Discriminates: fails with the `ui.enable_signup` check in the signup route removed (a sign-up
with sign-up off is answered 200 and the account exists). On dev ebc6add67, a backend copy whose
admin settings refuse the default role `admin` turns the admin role test red, one whose address
check accepts a domain without a dot turns the undotted test red and one whose address check
refuses `localhost` turns the localhost test red. On dev 812bb3864 (before ad06ae09e), the
archived-user bootstrap tests for password sign-up, LDAP sign-in, new OAuth sign-in and returning
sole-active OAuth sign-in all fail (each promotes the account to `admin`) and pass with ad06ae09e
applied. The env admin test passes on dev 929085ab4 and fails on 1e96c53d2^ (the plain address is
refused, as the stored one keeps the spaces).
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness.actors import create_user
from harness.backends import write_rows
from harness.instance import ADMIN_EMAIL, ADMIN_PASSWORD
from harness.ldap_server import LDAP_CONFIG, save_ldap_settings, serve_directory
from harness.oidc_provider import session_user, shared_provider, sso_env
from harness.oidc_provider import sign_in as sso_sign_in

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"


def save_admin_config(admin, **changes) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def sign_up(instance, email: str | None = None) -> httpx.Response:
    """Fill in the sign-up form, without a session."""
    email = email or f"signup-{uuid.uuid4().hex[:8]}@example.com"
    return httpx.post(
        f"{instance.base_url}/api/v1/auths/signup",
        json={"name": "New Person", "email": email, "password": "signup-password-1"},
        timeout=60.0,
    )


def sign_in(instance, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{instance.base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )


def user_route_status(instance, token: str) -> int:
    with instance.client(token) as client:
        return client.get("/api/v1/chats/").status_code


@pytest.fixture
def signup_open(admin, preserve):
    preserve("admin_config")
    save_admin_config(admin, ENABLE_SIGNUP=True)


def test_the_first_account_is_the_admin_and_sign_up_starts_closed(instance, admin):
    signed_in = sign_in(instance, ADMIN_EMAIL, ADMIN_PASSWORD)

    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["role"] == "admin"
    with admin.client() as client:
        assert client.get(ADMIN_CONFIG).json()["ENABLE_SIGNUP"] is False
    assert sign_up(instance).status_code == 403


def test_a_later_sign_up_is_pending_and_refused_on_user_routes(instance, signup_open):
    signed_up = sign_up(instance)

    assert signed_up.status_code == 200, signed_up.text
    session = signed_up.json()
    assert session["role"] == "pending"
    with instance.client(session["token"]) as client:
        assert client.get("/api/v1/auths/").json()["role"] == "pending"
    assert user_route_status(instance, session["token"]) == 401


def test_a_pending_account_gets_in_once_an_admin_approves_it(instance, admin, signup_open):
    session = sign_up(instance).json()

    with admin.client() as client:
        approved = client.post(f"/api/v1/users/{session['id']}/update", json={"role": "user"})

    assert approved.status_code == 200, approved.text
    assert user_route_status(instance, session["token"]) == 200


def test_a_sign_up_gets_the_default_role_the_admin_chose(instance, admin, signup_open):
    save_admin_config(admin, DEFAULT_USER_ROLE="user")

    signed_up = sign_up(instance)

    assert signed_up.status_code == 200, signed_up.text
    assert signed_up.json()["role"] == "user"
    assert user_route_status(instance, signed_up.json()["token"]) == 200


def test_sign_up_switched_off_is_refused_and_creates_no_account(instance, admin, preserve):
    preserve("admin_config")
    save_admin_config(admin, ENABLE_SIGNUP=False)
    email = f"refused-{uuid.uuid4().hex[:8]}@example.com"

    refused = sign_up(instance, email)

    assert refused.status_code == 403, refused.text
    assert sign_in(instance, email, "signup-password-1").status_code == 400
    with admin.client() as client:
        listed = client.get("/api/v1/users/", params={"query": email}).json()["users"]
    assert listed == []


@pytest.mark.parametrize("role", ["pending", "user", "admin"])
def test_the_admin_adds_accounts_with_sign_up_switched_off(instance, admin, preserve, role):
    preserve("admin_config")
    save_admin_config(admin, ENABLE_SIGNUP=False)

    added = create_user(instance, role=role)

    assert sign_in(instance, added.email, added.password).json()["role"] == role
    expected = 401 if role == "pending" else 200
    assert user_route_status(instance, added.token) == expected


def test_an_email_already_taken_cannot_sign_up_again(instance, make_user, signup_open):
    existing = make_user()

    assert sign_up(instance, existing.email.upper()).status_code == 400


def test_a_sign_up_with_the_admin_default_role_is_an_admin(instance, admin, signup_open):
    save_admin_config(admin, DEFAULT_USER_ROLE="admin")

    signed_up = sign_up(instance)

    assert signed_up.status_code == 200, signed_up.text
    assert signed_up.json()["role"] == "admin"
    with instance.client(signed_up.json()["token"]) as client:
        assert client.get("/api/v1/users/").status_code == 200


def test_an_address_without_a_dot_in_its_domain_is_refused(instance, admin, signup_open):
    email = f"undotted-{uuid.uuid4().hex[:8]}@harbour"

    refused = sign_up(instance, email)

    assert refused.status_code == 400, refused.text
    assert "email format" in refused.json()["detail"]
    with admin.client() as client:
        assert client.get("/api/v1/users/", params={"query": email}).json()["users"] == []


def test_an_address_at_localhost_signs_up(instance, signup_open):
    signed_up = sign_up(instance, f"harbour-{uuid.uuid4().hex[:8]}@localhost")

    assert signed_up.status_code == 200, signed_up.text


@pytest.fixture(scope="module")
def idp():
    return shared_provider()


@pytest.fixture(scope="module")
def archived_bootstrap(instance_with, idp):
    """A dedicated instance with OIDC and open sign-up for archived-account bootstrap checks."""
    fresh = instance_with({**sso_env(idp), "DEFAULT_USER_ROLE": "pending"})
    with fresh.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(
            ADMIN_CONFIG,
            json={**current.json(), "ENABLE_SIGNUP": True, "DEFAULT_USER_ROLE": "pending"},
        )
        assert saved.status_code == 200, saved.text
    return fresh


def _set_all_users_archived(fresh, archived: bool) -> None:
    if archived:
        write_rows(
            fresh,
            'UPDATE "user" SET archived_at = :archived_at, archived_by = :archived_by '
            "WHERE archived_at IS NULL",
            [{"archived_at": int(time.time()), "archived_by": "test"}],
        )
    else:
        write_rows(
            fresh,
            'UPDATE "user" SET archived_at = NULL, archived_by = NULL WHERE email = :email',
            [{"email": ADMIN_EMAIL}],
        )


@pytest.fixture
def only_archived_users(archived_bootstrap):
    """Leave every account on the dedicated instance archived for the duration of the test."""
    _set_all_users_archived(archived_bootstrap, archived=True)
    try:
        yield archived_bootstrap
    finally:
        _set_all_users_archived(archived_bootstrap, archived=False)
        with archived_bootstrap.client() as client:
            current = client.get(ADMIN_CONFIG)
            if current.status_code == 200:
                client.post(
                    ADMIN_CONFIG,
                    json={**current.json(), "ENABLE_SIGNUP": True, "DEFAULT_USER_ROLE": "pending"},
                )


@pytest.mark.slow
def test_password_signup_when_only_archived_users_exist_is_not_admin(only_archived_users):
    first = sign_up(only_archived_users)
    assert first.status_code == 200, first.text
    session = first.json()
    assert session["role"] == "pending", (
        f"password sign-up with archived accounts became {session['role']!r} (#36276)"
    )
    assert user_route_status(only_archived_users, session["token"]) == 401

    second = sign_up(only_archived_users)
    assert second.status_code == 200, (
        f"sign-up closed as if the first account had bootstrapped an empty instance: "
        f"HTTP {second.status_code} {second.text}"
    )
    assert second.json()["role"] == "pending", second.json()


@pytest.mark.slow
def test_ldap_sign_in_when_only_archived_users_exist_is_not_admin(archived_bootstrap, preserve):
    preserve(LDAP_CONFIG, on=archived_bootstrap)
    username = f"ldap-archived-{uuid.uuid4().hex[:8]}"
    with serve_directory() as directory:
        with archived_bootstrap.client() as client:
            save_ldap_settings(client, directory)
        directory.add_person(username, "directory-pass-1", cn="Archived Check")
        _set_all_users_archived(archived_bootstrap, archived=True)
        try:
            signed_in = httpx.post(
                f"{archived_bootstrap.base_url}/api/v1/auths/ldap",
                json={"user": username, "password": "directory-pass-1"},
                timeout=60.0,
            )
        finally:
            _set_all_users_archived(archived_bootstrap, archived=False)

    assert signed_in.status_code == 200, signed_in.text
    session = signed_in.json()
    assert session["role"] == "pending", (
        f"LDAP sign-in with only archived accounts became {session['role']!r} (#36276)"
    )
    assert user_route_status(archived_bootstrap, session["token"]) == 401


@pytest.mark.slow
def test_oauth_sign_in_when_only_archived_users_exist_is_not_admin(only_archived_users, idp):
    idp.sign_in_as()
    result = sso_sign_in(only_archived_users)

    assert result.token, f"OAuth sign-in failed: {result.error}"
    account = session_user(only_archived_users, result.token)
    assert account["role"] == "pending", (
        f"OAuth sign-in with only archived accounts became {account['role']!r} (#36276)"
    )
    assert user_route_status(only_archived_users, result.token) == 401


@pytest.mark.slow
def test_sole_active_oauth_user_alongside_archived_users_stays_non_admin(archived_bootstrap, idp):
    person = idp.sign_in_as()
    first = sso_sign_in(archived_bootstrap)
    assert first.token, f"initial OAuth sign-in failed: {first.error}"
    account = session_user(archived_bootstrap, first.token)
    with archived_bootstrap.client() as client:
        approved = client.post(f"/api/v1/users/{account['id']}/update", json={"role": "user"})
    assert approved.status_code == 200, approved.text

    # Archive every other account so this user is the sole active user alongside archived ones.
    write_rows(
        archived_bootstrap,
        'UPDATE "user" SET archived_at = :archived_at, archived_by = :archived_by '
        "WHERE id != :keep_id AND archived_at IS NULL",
        [{"archived_at": int(time.time()), "archived_by": "test", "keep_id": account["id"]}],
    )
    try:
        idp.sign_in_as(**person)
        returned = sso_sign_in(archived_bootstrap)
    finally:
        _set_all_users_archived(archived_bootstrap, archived=False)

    assert returned.token, f"returning OAuth sign-in failed: {returned.error}"
    after = session_user(archived_bootstrap, returned.token)
    assert after["role"] == "user", (
        f"sole active OAuth user alongside archived accounts became {after['role']!r} (#36276)"
    )
    with archived_bootstrap.client(returned.token) as client:
        assert client.get("/api/v1/users/").status_code == 401


@pytest.mark.slow
def test_the_admin_from_a_padded_env_address_signs_in_with_the_plain_one(instance_with):
    plain = f"env-admin-{uuid.uuid4().hex[:8]}@example.com"
    password = "env-admin-password-1"
    # as a value pasted into a compose file or read from a secret file
    booted = instance_with({"WEBUI_ADMIN_EMAIL": f"  {plain} \n", "WEBUI_ADMIN_PASSWORD": password})

    signed_in = sign_in(booted, plain, password)

    assert signed_in.status_code == 200, (
        f"the admin set up from WEBUI_ADMIN_EMAIL cannot sign in with the plain address: "
        f"HTTP {signed_in.status_code} {signed_in.text}"
    )
    session = signed_in.json()
    assert session["role"] == "admin", session
    with booted.client(session["token"]) as client:
        own = client.get("/api/v1/auths/")
        listed = client.get("/api/v1/users/")
    assert own.status_code == 200, own.text
    assert own.json()["email"] == plain, f"the stored address is {own.json()['email']!r}"
    assert listed.status_code == 200, listed.text
    accounts = [(account["email"], account["role"]) for account in listed.json()["users"]]
    assert accounts == [(plain, "admin")], f"the instance holds {accounts}"
    refused = sign_up(booted, plain)
    assert refused.status_code == 403, (
        f"sign-up stayed open after the env admin was set up: {refused.status_code} {refused.text}"
    )
