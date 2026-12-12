"""Regression: the OAuth sign-in lifecycle, from the switch that turns it off to the MCP flows.

- `ENABLE_OAUTH` (#26988, commit 71f8b6d5b): the admin panel's OAuth switch has to gate the
  sign-in itself, not just the button: while it is off `/oauth/{provider}/login` and the
  callback answer 404 and `/api/config` lists no providers.
- Key rotation (#27310, issue #26407, commit 4f823774a): the callback evicts the cached JWKS
  when the ID token fails its signature check, but caught authlib's `BadSignatureError` while
  authlib 1.7 raises joserfc's. After the provider rotated its key under the same `kid`, every
  sign-in failed against the stale keys until a restart.
- MCP OAuth authorize (#26654, issue #26647, commit 3fff80ad2): a client registered against an
  authorization server whose metadata has no authorize endpoint made authlib raise
  `RuntimeError('Missing "authorize_url" value')`, which escaped as a 500. It became a 400 that
  says to re-register the server; since a0e606bfa metadata without an authorize endpoint is
  passed over for the MCP default endpoints on the server's origin, so the person is sent to
  its `/authorize`.
- MCP OAuth callback (c2107e5bb): the callback bound the new connection to whoever returned
  with the code instead of the account that started the flow. The initiator is now stamped into
  the state, and a different signed-in account returning to the callback gets nothing.
- Provider tokens without an expiry (#26802, issue #26141, commit 98656b7): a provider that sent
  neither `expires_in` nor a refresh token got a fabricated one-hour lifetime, after which the
  stored SSO session was dead with no way to renew it. Such a token is now kept as non-expiring;
  with a refresh token the hour still applies.
- Deleted sessions in the log (#34580): pruning old sessions at `OAUTH_MAX_SESSIONS_PER_USER`,
  a back-channel logout and an MCP reconnect deleted stored sessions with nothing at warning
  level, so a person losing their provider token left no trace. Each now logs a warning naming
  the account and the session.
- Archiving deletes stored OAuth sessions (#36242, PR #36277, commit 47e6d24f9): archiving an
  account used to leave its stored SSO and MCP OAuth sessions in place so they could be reused
  after a restore. Archiving now deletes all stored OAuth sessions for that account without
  affecting other accounts.

Twin of unit/security/test_oauth_session_lifecycle.py (and of the client-callback test in
unit/security/test_oauth_identity.py). The profile picture fetch is in
test_oauth_picture_fetch.py, the sign-up race in test_first_sign_in_race.py and the seeding of
OAuth settings in integration/auth/test_oauth_settings_from_env.py.

Discriminates: passes on dev 93fc3fcb7; in a copy with the matching fix reverted, login and
callback redirect to the provider while OAuth is off, the sign-in after a key rotation keeps
failing, the callback files the connection under the account that returned to it and the token
without an expiry is stored as expiring in an hour. The MCP authorize answers 400 on dev
de73bb830^, before a0e606bfa. The deletion warnings are missing on dev e1d272252, before the
fix for #34580. The archive-deletion test fails on dev 812bb3864 (stored SSO and MCP OAuth
sessions survive archiving and restore) and passes with 47e6d24f9 applied.
"""

from __future__ import annotations

import secrets
import time
import urllib.parse

import httpx
import pytest

from harness.listener import json_answer
from harness.oidc_provider import (
    browser_for,
    oauth_settings,
    session_user,
    shared_provider,
    sign_in,
    sso_env,
)

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

TOOL_SERVERS = ("/api/v1/configs/tool_servers", "/api/v1/configs/tool_servers")


@pytest.fixture
def idp():
    return shared_provider()


@pytest.fixture
def sso(instance_with, idp):
    return instance_with(sso_env(idp))


@pytest.fixture
def capped_sso(instance_with, idp):
    """An SSO instance that keeps at most two sessions per person."""
    return instance_with({**sso_env(idp), "OAUTH_MAX_SESSIONS_PER_USER": "2"})


def error_of(response: httpx.Response) -> str | None:
    """The `error` a redirect hands the page it sends the browser to."""
    query = urllib.parse.urlsplit(response.headers["location"]).query
    return dict(urllib.parse.parse_qsl(query)).get("error")


# ── the ENABLE_OAUTH switch ────────────────────────────────────────────────


def test_with_oauth_turned_off_sign_in_never_reaches_the_provider(sso, idp):
    """Narrow: login and both callback paths answer 404 and the provider hears nothing."""
    idp.sign_in_as()
    with oauth_settings(sso, ENABLE_OAUTH=False), browser_for(sso) as browser:
        answers = [
            browser.get("/oauth/oidc/login"),
            browser.get("/oauth/oidc/callback", params={"code": "c", "state": "s"}),
            browser.get("/oauth/oidc/login/callback", params={"code": "c", "state": "s"}),
        ]
        providers = browser.get("/api/config").json()["oauth"]["providers"]
    assert [answer.status_code for answer in answers] == [404, 404, 404]
    assert idp.requests == [], "sign-in reached the provider while OAuth was off"
    assert providers == {}, "the sign-in page still offers the provider"


def test_with_oauth_on_sign_in_goes_to_the_provider_and_unknown_ones_404(sso, idp):
    """Nearby: the switch on redirects to the provider; an unconfigured provider still 404s."""
    with browser_for(sso) as browser:
        login = browser.get("/oauth/oidc/login")
        unknown = browser.get("/oauth/not-configured/login")
        providers = browser.get("/api/config").json()["oauth"]["providers"]
    assert providers == {"oidc": "SSO"}
    assert login.status_code == 302
    assert login.headers["location"].startswith(f"{idp.base_url}/authorize")
    assert unknown.status_code == 404


# ── signing key rotation (#27310) ──────────────────────────────────────────


def test_sign_in_recovers_after_the_provider_rotates_its_key(sso, idp):
    """Narrow: a rotation under the same `kid` drops the stale keys, so signing in works again."""
    idp.sign_in_as()
    assert sign_in(sso).token, "the sign-in before the rotation failed"
    idp.rotate_key()

    attempts = [sign_in(sso) for _ in range(2)]

    assert attempts[-1].token, f"still failing after the rotation: {attempts[-1].error}"


def test_a_failed_code_exchange_is_not_retried_and_keeps_the_keys(sso, idp):
    """Nearby: an ordinary token error fails once, and the cached keys stay cached."""
    idp.sign_in_as()
    assert sign_in(sso).token
    key_fetches = len(idp.requests_to("/jwks"))

    with browser_for(sso) as browser:
        start = browser.get("/oauth/oidc/login")
        approved = browser.get(start.headers["location"])
        callback = browser.get(approved.headers["location"].replace("code=", "code=spoiled-"))

    assert error_of(callback)
    assert len(idp.requests_to("/token")) == 2, "a failed code exchange was retried"
    assert sign_in(sso).token
    assert len(idp.requests_to("/jwks")) == key_fetches, "a token error evicted the keys"


# ── provider tokens without an expiry (#26802) ────────────────────────────

YEAR = 365 * 86400
HOUR = 3600


def stored_session(sso, idp) -> dict:
    """Sign a fresh person in; returns the SSO session the admin sees stored for them."""
    idp.sign_in_as()
    result = sign_in(sso)
    assert result.token, f"the sign-in failed: {result.error}"
    account_id = session_user(sso, result.token)["id"]
    with sso.client() as admin:
        sessions = admin.get(f"/api/v1/users/{account_id}/oauth/sessions")
    assert sessions.status_code == 200, sessions.text
    (session,) = sessions.json()
    return session


def test_a_token_that_cannot_be_refreshed_is_not_given_an_invented_expiry(sso, idp):
    """Narrow: no expiry and no refresh token means non-expiring, not dead in an hour."""
    idp.sends_expiry = False
    idp.sends_refresh_token = False

    session = stored_session(sso, idp)

    assert session["expires_at"] > time.time() + YEAR, (
        f"the session expires at {session['expires_at']}, an hour it invented, although nothing "
        "can renew it; the person's SSO session dies with no way back (#26802)"
    )


def test_a_refreshable_token_without_an_expiry_keeps_the_one_hour_default(sso, idp):
    """Nearby: with a refresh token to renew it, the conservative hour still applies."""
    idp.sends_expiry = False

    session = stored_session(sso, idp)

    assert session["expires_at"] == pytest.approx(time.time() + HOUR, abs=60)


@pytest.mark.parametrize("refreshable", [True, False], ids=["refreshable", "not-refreshable"])
def test_a_token_with_an_expiry_keeps_it(sso, idp, refreshable):
    """Broad: a stated lifetime is used as it is, with an issue time stamped beside it."""
    idp.token_lifetime = 300
    idp.sends_refresh_token = refreshable

    session = stored_session(sso, idp)

    assert session["expires_at"] == pytest.approx(time.time() + 300, abs=60)
    assert session["token"]["expires_at"] == session["expires_at"]
    assert session["token"]["issued_at"] == pytest.approx(time.time(), abs=60)


# ── MCP OAuth: authorize and callback ──────────────────────────────────────


def connect_mcp_server(admin, server_url: str) -> str:
    """Add an MCP server with static OAuth credentials the way the admin panel does."""
    server_id = f"mcp-{secrets.token_hex(4)}"
    registered = admin.post(
        "/api/v1/configs/oauth/clients/register",
        params={"type": "mcp"},
        json={"url": server_url, "client_id": server_id, "client_secret": "mcp-secret"},
    )
    assert registered.status_code == 200, registered.text
    connection = {
        "url": server_url,
        "path": "",
        "type": "mcp",
        "auth_type": "oauth_2.1_static",
        "key": "",
        "config": {"enable": True},
        "info": {
            "id": server_id,
            "name": server_id,
            "oauth_client_id": "mcp-client",
            "oauth_client_secret": "mcp-secret",
            "oauth_client_info": registered.json()["oauth_client_info"],
        },
    }
    saved = admin.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
    assert saved.status_code == 200, saved.text
    return f"mcp:{server_id}"


def has_connection(actor, client_key: str) -> bool:
    """Whether `actor` holds a stored OAuth connection, read by disconnecting it."""
    with actor.client() as client:
        return client.delete(f"/api/v1/auths/oauth/sessions/{client_key}").status_code == 200


def test_an_mcp_server_without_an_authorize_endpoint_is_sent_to_the_default_one(
    admin, preserve, listener
):
    """Narrow (#26654): metadata without an authorize endpoint never ends in a 500."""
    preserve(TOOL_SERVERS)
    metadata = {"issuer": listener.base_url, "token_endpoint": f"{listener.base_url}/token"}
    listener.route("GET", "/.well-known/oauth-authorization-server", json_answer(metadata))
    with admin.client() as client:
        client_key = connect_mcp_server(client, f"{listener.base_url}/mcp")
        authorize = client.get(f"/oauth/clients/{client_key}/authorize", follow_redirects=False)

    assert authorize.status_code == 302, authorize.text
    assert authorize.headers["location"].startswith(f"{listener.base_url}/authorize?")


def test_an_unknown_mcp_client_is_404(user):
    """Nearby: the unknown-client answer is not swallowed by the new handler."""
    with user.client() as client:
        answer = client.get("/oauth/clients/mcp:never-added/authorize", follow_redirects=False)
    assert answer.status_code == 404


def bearer(actor) -> dict[str, str]:
    return {"Authorization": f"Bearer {actor.token}"}


def mcp_callback_url(browser: httpx.Client, client_key: str, initiator) -> str:
    """`initiator` starts the authorization; returns where the provider sends the browser back."""
    authorize = browser.get(f"/oauth/clients/{client_key}/authorize", headers=bearer(initiator))
    assert authorize.status_code == 302, authorize.text
    approved = browser.get(authorize.headers["location"])
    return approved.headers["location"]


def test_the_mcp_connection_lands_on_the_account_that_started_it(
    instance, admin, preserve, make_user, idp
):
    """Nearby: the initiator coming back finds the connection filed under their account."""
    preserve(TOOL_SERVERS)
    with admin.client() as client:
        client_key = connect_mcp_server(client, f"{idp.base_url}/mcp")
    person = make_user()

    with browser_for(instance) as browser:
        callback = browser.get(
            mcp_callback_url(browser, client_key, person), headers=bearer(person)
        )

    assert error_of(callback) is None
    assert has_connection(person, client_key)


def test_an_mcp_callback_returned_by_another_account_stores_nothing(
    instance, admin, preserve, make_user, idp
):
    """Narrow (c2107e5bb): the code is never filed under whoever happened to come back, and
    the refused state cannot be replayed afterwards."""
    preserve(TOOL_SERVERS)
    with admin.client() as client:
        client_key = connect_mcp_server(client, f"{idp.base_url}/mcp")
    initiator, other = make_user(), make_user()

    with browser_for(instance) as browser:
        callback_url = mcp_callback_url(browser, client_key, initiator)
        refused = browser.get(callback_url, headers=bearer(other))
        replayed = browser.get(callback_url, headers=bearer(initiator))

    assert error_of(refused), "the callback accepted a different account"
    assert error_of(replayed), "the refused state stayed replayable"
    assert not has_connection(other, client_key), "the connection was filed under the returner"
    assert not has_connection(initiator, client_key)


# ── deleted sessions are logged (#34580) ─────────────────────────────────


def session_ids(instance, account_id: str) -> set[str]:
    """The ids of the OAuth sessions the admin sees stored for an account."""
    with instance.client() as admin:
        sessions = admin.get(f"/api/v1/users/{account_id}/oauth/sessions")
    if sessions.status_code == 400:  # the endpoint's answer for an account without any
        return set()
    assert sessions.status_code == 200, sessions.text
    return {session["id"] for session in sessions.json()}


def warned_about(server_log: str, session_id: str) -> bool:
    return any("WARNING" in line and session_id in line for line in server_log.splitlines())


def test_a_session_pruned_at_the_limit_is_logged_as_a_warning(capped_sso, idp):
    """Narrow: the sign-in over the limit names the session it deletes in a warning."""
    idp.sign_in_as()
    first = sign_in(capped_sso)
    assert first.token, f"the sign-in failed: {first.error}"
    account_id = session_user(capped_sso, first.token)["id"]
    assert sign_in(capped_sso).token
    before = session_ids(capped_sso, account_id)
    assert len(before) == 2
    log_offset = capped_sso.log_size()

    assert sign_in(capped_sso).token

    pruned = before - session_ids(capped_sso, account_id)
    assert len(pruned) == 1, f"the sign-in over the limit pruned {pruned}"
    server_log = capped_sso.log_since(log_offset)
    assert warned_about(server_log, pruned.pop()), (
        f"a session pruned at the limit left no warning in the log: {server_log[-2000:]}"
    )


def test_a_session_ended_by_a_back_channel_logout_is_logged_as_a_warning(sso, idp):
    """Narrow: a provider logout names every session it deletes in a warning."""
    person = idp.sign_in_as()
    signed_in = sign_in(sso)
    assert signed_in.token, f"the sign-in failed: {signed_in.error}"
    account_id = session_user(sso, signed_in.token)["id"]
    (session_id,) = session_ids(sso, account_id)
    log_offset = sso.log_size()

    answer = httpx.post(
        f"{sso.base_url}/oauth/backchannel-logout",
        data={"logout_token": idp.logout_token(person["sub"])},
        timeout=60.0,
    )

    assert answer.status_code == 200, answer.text
    assert session_ids(sso, account_id) == set(), "the logout left the session"
    server_log = sso.log_since(log_offset)
    assert warned_about(server_log, session_id), (
        f"a session ended by the provider's logout left no warning in the log: {server_log[-2000:]}"
    )


def test_an_mcp_session_replaced_on_reconnect_is_logged_as_a_warning(
    instance, admin, preserve, make_user, idp
):
    """Narrow: connecting an MCP server again names the replaced session in a warning."""
    preserve(TOOL_SERVERS)
    with admin.client() as client:
        client_key = connect_mcp_server(client, f"{idp.base_url}/mcp")
    person = make_user()
    with browser_for(instance) as browser:
        callback = browser.get(
            mcp_callback_url(browser, client_key, person), headers=bearer(person)
        )
    assert error_of(callback) is None
    (replaced_id,) = session_ids(instance, person.id)
    log_offset = instance.log_size()

    with browser_for(instance) as browser:
        callback = browser.get(
            mcp_callback_url(browser, client_key, person), headers=bearer(person)
        )

    assert error_of(callback) is None
    assert replaced_id not in session_ids(instance, person.id), "the reconnect kept the old session"
    server_log = instance.log_since(log_offset)
    assert warned_about(server_log, replaced_id), (
        f"an MCP session replaced on reconnect left no warning in the log: {server_log[-2000:]}"
    )


# ── archiving deletes stored OAuth sessions (#36242 / PR #36277) ─────────


def test_archiving_a_user_deletes_their_stored_oauth_sessions(sso, preserve, idp):
    """Narrow (#36242): archiving removes SSO and MCP OAuth sessions so none survive a restore."""
    preserve(TOOL_SERVERS, on=sso)
    with sso.client() as admin:
        client_key = connect_mcp_server(admin, f"{idp.base_url}/mcp")

    target_person = idp.sign_in_as()
    target_signin = sign_in(sso)
    assert target_signin.token, f"target sign-in failed: {target_signin.error}"
    target_id = session_user(sso, target_signin.token)["id"]
    with sso.client() as admin:
        approved = admin.post(f"/api/v1/users/{target_id}/update", json={"role": "user"})
    assert approved.status_code == 200, approved.text

    with browser_for(sso) as browser:
        authorize = browser.get(
            f"/oauth/clients/{client_key}/authorize",
            headers={"Authorization": f"Bearer {target_signin.token}"},
        )
        assert authorize.status_code == 302, authorize.text
        approved = browser.get(authorize.headers["location"])
        callback = browser.get(
            approved.headers["location"],
            headers={"Authorization": f"Bearer {target_signin.token}"},
        )
    assert error_of(callback) is None

    idp.sign_in_as()
    bystander_signin = sign_in(sso)
    assert bystander_signin.token, f"bystander sign-in failed: {bystander_signin.error}"
    bystander_id = session_user(sso, bystander_signin.token)["id"]

    before_target = session_ids(sso, target_id)
    before_bystander = session_ids(sso, bystander_id)
    assert len(before_target) == 2, f"expected SSO + MCP OAuth sessions, got {before_target}"
    assert len(before_bystander) == 1, before_bystander

    with sso.client() as admin:
        archived = admin.post(f"/api/v1/users/{target_id}/archive")
    assert archived.status_code == 200 and archived.json()["archived_at"], archived.text

    assert session_ids(sso, target_id) == set(), (
        "archiving a user left their stored OAuth sessions in place (#36242)"
    )
    assert session_ids(sso, bystander_id) == before_bystander, (
        "archiving one user disturbed another user's OAuth sessions"
    )
    with sso.client(target_signin.token) as client:
        assert client.get("/api/v1/auths/").status_code == 401

    idp.sign_in_as(**target_person)
    while_archived = sign_in(sso)
    assert not while_archived.token, "archived user signed back in via OAuth"

    with sso.client() as admin:
        restored = admin.post(f"/api/v1/users/{target_id}/restore")
    assert restored.status_code == 200 and restored.json()["archived_at"] is None, restored.text
    assert session_ids(sso, target_id) == set(), (
        "pre-archive OAuth sessions reappeared after restore (#36242)"
    )

    idp.sign_in_as(**target_person)
    after_restore = sign_in(sso)
    assert after_restore.token, f"sign-in after restore failed: {after_restore.error}"
    after_ids = session_ids(sso, target_id)
    assert len(after_ids) == 1 and after_ids.isdisjoint(before_target), (
        f"expected only a fresh SSO session after restore, got {after_ids} (before {before_target})"
    )
    with sso.client(after_restore.token) as client:
        assert client.delete(f"/api/v1/auths/oauth/sessions/{client_key}").status_code != 200, (
            "pre-archive MCP OAuth connection survived archiving and restore (#36242)"
        )
