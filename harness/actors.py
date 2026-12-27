"""Accounts on a launched instance, each with its own token and client."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import httpx

from harness.instance import (
    ADMIN_EMAIL,
    ADMIN_PASSWORD,
    LaunchedInstance,
    RenewedToken,
    _wait_past_second,
    password_sign_in,
)


@dataclass
class Actor:
    id: str
    name: str
    email: str
    password: str
    role: str
    token: str = RenewedToken()
    base_url: str

    def sign_in_again(self) -> str | None:
        # an account that signed in by SSO has no password to sign in with
        if not (self.password and self.base_url):
            return None
        return password_sign_in(self.base_url, self.email, self.password)

    def confirm_identity(self) -> None:
        """Sign in again, which is how a script proves who it is for an action that asks."""
        token = self.sign_in_again()
        assert token, f"{self.email} could not sign in again to confirm who it is"
        self.token = token

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=120.0,
        )


def admin_of(instance: LaunchedInstance) -> Actor:
    with instance.client() as client:
        session = client.get("/api/v1/auths/")
        session.raise_for_status()
    profile = session.json()
    return Actor(
        id=profile["id"],
        name=profile["name"],
        email=ADMIN_EMAIL,
        password=ADMIN_PASSWORD,
        role="admin",
        token=instance.admin_token,
        base_url=instance.base_url,
    )


def create_user(
    instance: LaunchedInstance,
    role: str = "user",
    name: str | None = None,
    email: str | None = None,
    password: str = "userpassword123",
    signed_in: bool = False,
) -> Actor:
    """A new account added by the admin, the way the admin panel adds one.

    When `signed_in` is true, the person then signs in once with their password, which counts
    toward the email's sign-in limit and sets a recent sign-in time.
    """
    if (
        role == "admin"
        and instance.admin_created_second is not None
        and int(time.time()) <= instance.admin_created_second
    ):
        _wait_past_second(instance.admin_created_second)
    suffix = uuid.uuid4().hex[:16]
    name = name or f"User {suffix}"
    email = email or f"user-{suffix}@example.com"
    with instance.client() as client:
        added = client.post(
            "/api/v1/auths/add",
            json={"name": name, "email": email, "password": password, "role": role},
        )
    if added.status_code != 200:
        raise AssertionError(f"adding {email} failed: HTTP {added.status_code} {added.text}")
    body = added.json()
    # the person signs in, so steps that ask for a recent sign-in (a new API key) accept it
    token = password_sign_in(instance.base_url, email, password) if signed_in else None
    return Actor(
        id=body["id"],
        name=name,
        email=email,
        password=password,
        role=role,
        token=token or body["token"],
        base_url=instance.base_url,
    )


def needs_identity_check(answer: httpx.Response) -> bool:
    """Open WebUI refused the action until the account confirms who it is."""
    return answer.status_code == 403 and answer.json().get("detail") == "reauthentication_required"


def confirmed_post(account: Actor, path: str, **request) -> httpx.Response:
    """POST an action that asks for a recent sign-in, as the web UI sends it.

    Since dev 4de45d77d2 creating or replacing an API key needs a sign-in or an identity check
    from the last five minutes. As the web UI does, a request refused for that is sent once more
    after the account confirms who it is, which for a script means signing in again.
    """
    with account.client() as client:
        answer = client.post(path, **request)
    if not needs_identity_check(answer):
        return answer
    account.confirm_identity()
    with account.client() as client:
        return client.post(path, **request)


def generate_api_key(account: Actor) -> str:
    """A new API key for the account, which Open WebUI shows in full only this once."""
    generated = confirmed_post(account, "/api/v1/auths/api_key")
    assert generated.status_code == 200, f"{account.email} got no API key: {generated.text}"
    return generated.json()["api_key"]


def sign_in(instance: LaunchedInstance, email: str, password: str) -> str:
    """A fresh session token, the way the sign-in form gets one."""
    response = httpx.post(
        f"{instance.base_url}/api/v1/auths/signin",
        json={"email": email, "password": password},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()["token"]


def lock_out(admin_client: httpx.Client, account: Actor, how: str) -> None:
    """Archive the account (`how="archived"`) or set it back to pending, as the admin panel does."""
    if how == "archived":
        locked = admin_client.post(f"/api/v1/users/{account.id}/archive")
        assert locked.status_code == 200 and locked.json()["archived_at"], locked.text
    else:
        locked = admin_client.post(f"/api/v1/users/{account.id}/update", json={"role": "pending"})
        assert locked.status_code == 200 and locked.json()["role"] == "pending", locked.text


def give_access_back(admin_client: httpx.Client, account: Actor, how: str) -> None:
    """Undo `lock_out`: restore the archived account or make the pending one a user again."""
    if how == "archived":
        restored = admin_client.post(f"/api/v1/users/{account.id}/restore")
        assert restored.status_code == 200 and not restored.json()["archived_at"], restored.text
    else:
        restored = admin_client.post(f"/api/v1/users/{account.id}/update", json={"role": "user"})
        assert restored.status_code == 200 and restored.json()["role"] == "user", restored.text
