"""Regression: single sign-on stayed off until a restart when its secret could not be read.

open-webui/open-webui#37391. The OAuth client secret can be a reference to a secret manager. When
the secret manager did not hand it out while the server started, the sign-in button was missing
until the next restart, and a person who was still signed in lost their stored SSO session, so
tools that use it got no token until they signed in again. The button now stays, a sign-in ends
on the sign-in page with an error while the secret cannot be read, and both sign-ins and stored
sessions work again once it can, without a restart.

Discriminates: both tests are red on dev da0363513c (no sign-in button after the start, and no token
for the tool server once the secret can be read again) until the fix (branch
fix/sso-secret-recovery) merges. They pass on the fix branch.
"""

from __future__ import annotations

import base64
import time
import urllib.parse

import httpx
import pytest

from harness.listener import json_answer
from harness.oidc_provider import (
    CLIENT_SECRET,
    ProviderRequest,
    oauth_settings,
    session_user,
    shared_provider,
    sign_in,
    sso_env,
)
from harness.secrets_manager import aws_arn, secrets_manager_env, serve_secrets_manager

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

SECRET_ARN = aws_arn("owui-sso-client-secret")
EXPIRING_SOON = 60  # inside the five minutes before expiry in which Open WebUI refreshes
RECOVERY_SECONDS = 60  # a failed read is tried again after 15 seconds
TOOL_SPEC = {"openapi": "3.0.0", "info": {"title": "SSO tools", "version": "1"}, "paths": {}}


@pytest.fixture(scope="module")
def secrets_manager():
    with serve_secrets_manager() as fake:
        yield fake


@pytest.fixture
def idp():
    return shared_provider()


@pytest.fixture
def sso(instance_with, secrets_manager, idp):
    secrets_manager.put(SECRET_ARN, CLIENT_SECRET)
    settings = {**sso_env(idp), "OAUTH_CLIENT_SECRET": SECRET_ARN}
    instance = instance_with({**settings, **secrets_manager_env(secrets_manager)})
    yield instance
    secrets_manager.put(SECRET_ARN, CLIENT_SECRET)
    instance.restart()


def restart_without_the_secret(sso, secrets_manager) -> None:
    secrets_manager.fail(SECRET_ARN, 400, "AccessDeniedException", "not authorized")
    sso.restart()


def sent_client_secret(request: ProviderRequest) -> str | None:
    """The client secret Open WebUI sent to the token endpoint, in the form or as basic auth."""
    if "client_secret" in request.form:
        return request.form["client_secret"]
    scheme, _, encoded = request.headers.get("Authorization", "").partition(" ")
    if scheme != "Basic":
        return None
    return urllib.parse.unquote(base64.b64decode(encoded).decode().partition(":")[2])


def forwarded_token(browser, tool_server) -> str | None:
    """Verify a `system_oauth` tool server; returns the bearer token it was sent, if any."""
    before = len(tool_server.requests_to("/openapi.json"))
    browser.post(
        "/api/v1/configs/tool_servers/verify",
        json={
            "url": tool_server.base_url,
            "path": "openapi.json",
            "type": "openapi",
            "auth_type": "system_oauth",
            "key": "",
            "config": {},
        },
    )
    fetches = tool_server.requests_to("/openapi.json")[before:]
    authorization = fetches[-1].headers.get("Authorization") if fetches else None
    return authorization.removeprefix("Bearer ") if authorization else None


def until_recovered(attempt):
    """Repeat `attempt` until it returns something, as a person trying again does."""
    deadline = time.monotonic() + RECOVERY_SECONDS
    while True:
        outcome = attempt()
        if outcome or time.monotonic() > deadline:
            return outcome
        time.sleep(2)


def test_sign_in_works_once_the_client_secret_can_be_read_again(sso, secrets_manager, idp):
    restart_without_the_secret(sso, secrets_manager)

    page = httpx.get(f"{sso.base_url}/api/config", timeout=30.0)
    assert page.status_code == 200, page.text
    assert "oidc" in page.json()["oauth"]["providers"], (
        "the sign-in button is gone because the client secret could not be read at startup"
    )
    refused = sign_in(sso)
    assert refused.token is None, "a sign-in worked without the client secret"
    assert refused.error, "the failed sign-in showed no error on the sign-in page"
    assert SECRET_ARN not in refused.error, f"the error names the secret: {refused.error}"
    assert idp.requests_to("/token") == [], "the provider was asked for a token without the secret"

    secrets_manager.put(SECRET_ARN, CLIENT_SECRET)
    person = idp.sign_in_as()
    token = until_recovered(lambda: sign_in(sso).token)

    assert token, "sign-in stayed broken after the client secret could be read again"
    assert session_user(sso, token)["email"] == person["email"]
    assert sent_client_secret(idp.requests_to("/token")[-1]) == CLIENT_SECRET


def test_a_signed_in_person_keeps_their_sso_session_while_the_secret_cannot_be_read(
    sso, secrets_manager, idp, listener
):
    listener.route("GET", "/openapi.json", json_answer(TOOL_SPEC))
    idp.token_lifetime = EXPIRING_SOON
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        signed_in = sign_in(sso)
    assert signed_in.token, f"the sign-in failed: {signed_in.error}"
    stored_refresh_token = idp.issued[-1]["refresh_token"]

    restart_without_the_secret(sso, secrets_manager)
    assert forwarded_token(signed_in.browser, listener) is None, (
        "a token was forwarded although it could not be refreshed"
    )

    secrets_manager.put(SECRET_ARN, CLIENT_SECRET)
    forwarded = until_recovered(lambda: forwarded_token(signed_in.browser, listener))

    assert forwarded, "the person has to sign in again before their tools get a token"
    assert forwarded == idp.issued[-1]["access_token"]
    refresh = idp.requests_to("/token")[-1]
    assert refresh.form["refresh_token"] == stored_refresh_token
    assert sent_client_secret(refresh) == CLIENT_SECRET
