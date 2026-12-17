"""Journey: an SSO sign-in's provider token, refreshed before Open WebUI forwards it.

After an OIDC sign-in Open WebUI keeps the provider's tokens as a server-side session and
forwards the access token to connections set to `system_oauth`. Within five minutes of its
expiry it first spends the refresh token at the provider's token endpoint and forwards the new
access token; the provider rotates the refresh token as it does. When the provider refuses the
refresh, the session is dropped and nothing stale is forwarded.

Regression #32820: a model connection set to `system_oauth` got no token when the same user
called the API with a bearer token and no browser cookie, while tool servers fall back to the
user's latest stored session.

Regression #34578: a refresh the provider answered with a 5xx or a 429, at the token endpoint or
for its discovery document, deleted the SSO session, so every tool using the user's provider
token got none until they signed in again. Such an answer now keeps the session and the next call
refreshes with the same refresh token, while a refused refresh still drops it.

Regression #34581: signing out kept the browser's stored session, and once a person reached
`OAUTH_MAX_SESSIONS_PER_USER` the next sign-in pruned the sessions created first, so a device
signed in early and still in use lost its session to signed-out ones. Signing out now drops the
browser's session when the person keeps another one for the provider (a person's only session
stays for automations and API keys), and the cap drops the sessions refreshed least recently.

Regression open-webui/open-webui#34579: once the SSO session behind a browser's sign-in was gone,
a `system_oauth` tool server was still listed as usable, so the person was never asked to sign
in again and every call to it went out without a token. The tool list now marks such a server
`authenticated: false` with `auth_type: system_oauth`, which the chat turns into a sign-in prompt.

Regression open-webui/open-webui#36245 (fix PR #36251): when an admin archived a person or set
them to pending while their chat ran a multi-round tool call, the next round still refreshed their
SSO token and forwarded it to the `system_oauth` tool server.

Discriminates: in a backend copy, returning the stored token without checking its expiry in the
SSO `get_oauth_token` fails the refresh and the refused-refresh tests (no refresh is tried). The
API-call test passes with the #32820 fix and fails on dev ca8f451cc (no Authorization header).
The #34579 test fails on dev e1d272252 (the server is listed without the flag) and, in a
backend copy with the flag left off MCP servers, on the MCP server.
The outage test (all three cases) is red on dev e1d272252 until the fix (branch
fix/sso-refresh-keeps-session-on-transient-error) merges: there nothing is forwarded once the
provider is back, as the session is gone. It passes on the fix branch.
The session-cap, refresh-order and sign-out tests pass with the #34581 fix and fail on dev
e1d272252 (the device still in use is the session pruned; the signed-out session stays stored).
The test that keeps a person's only session passes on both.
The lockout test is red on dev 812bb3864 (the second round forwards a freshly refreshed token)
until the fix (fix branch fix/archived-oauth-tokens) merges. It passes on the fix branch.
"""

from __future__ import annotations

import secrets
import threading
import time

import pytest

from harness import upstream as reply
from harness.chat import send_message, wait_for_reply
from harness.listener import json_answer
from harness.oidc_provider import (
    oauth_settings,
    session_user,
    shared_provider,
    sign_in,
    sso_env,
)
from harness.second_provider import OPENAI_CONFIG, attach
from harness.terminal_server import read_grant

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

TOOL_SERVERS_CONFIG = ("/api/v1/configs/tool_servers", "/api/v1/configs/tool_servers")
EXPIRING_SOON = 60  # inside the five minutes before expiry in which Open WebUI refreshes
TOOL_SPEC = {"openapi": "3.0.0", "info": {"title": "SSO tools", "version": "1"}, "paths": {}}
SSO_MODEL = "sso-protected-model"
MAX_SESSIONS = 10  # the OAUTH_MAX_SESSIONS_PER_USER default
COMPLETION = {
    "id": "sso",
    "object": "chat.completion",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
}


@pytest.fixture
def idp():
    return shared_provider()


@pytest.fixture
def sso(instance_with, idp):
    return instance_with(sso_env(idp))


@pytest.fixture
def tool_server(listener):
    listener.route("GET", "/openapi.json", json_answer(TOOL_SPEC))
    return listener


def sign_in_as_admin(sso, idp):
    """An SSO admin's browser, holding the session and the `oauth_session_id` cookie."""
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        result = sign_in(sso)
    assert result.token, f"the sign-in failed: {result.error}"
    return result.browser


def forwarded_token(browser, tool_server) -> str | None:
    """Verify a `system_oauth` tool server; returns the bearer token it was sent."""
    before = len(tool_server.requests_to("/openapi.json"))
    verified = browser.post(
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
    fetches = tool_server.requests_to("/openapi.json")
    assert len(fetches) > before, (
        f"verifying the tool server never reached it: {verified.status_code} {verified.text}"
    )
    authorization = fetches[-1].headers.get("Authorization")
    return authorization.removeprefix("Bearer ") if authorization else None


def refresh_grants(idp) -> list[dict[str, str]]:
    forms = [entry.form for entry in idp.requests_to("/token")]
    return [form for form in forms if form.get("grant_type") == "refresh_token"]


def test_an_expiring_token_is_refreshed_and_the_new_one_forwarded(sso, idp, tool_server):
    idp.token_lifetime = EXPIRING_SOON
    browser = sign_in_as_admin(sso, idp)
    signed_in = idp.issued[-1]

    forwarded = forwarded_token(browser, tool_server)

    refreshes = refresh_grants(idp)
    assert refreshes, "the expiring token was forwarded without a refresh"
    assert refreshes[0]["refresh_token"] == signed_in["refresh_token"]
    refreshed = idp.issued[-1]
    assert refreshed["refresh_token"] != signed_in["refresh_token"], "the provider did not rotate"
    assert forwarded == refreshed["access_token"], "the expiring token was forwarded unrefreshed"


def test_a_token_far_from_expiry_is_forwarded_without_a_refresh(sso, idp, tool_server):
    browser = sign_in_as_admin(sso, idp)

    assert forwarded_token(browser, tool_server) == idp.issued[-1]["access_token"]
    assert refresh_grants(idp) == []


def test_a_refused_refresh_forwards_nothing_and_drops_the_session(sso, idp, tool_server):
    idp.token_lifetime = EXPIRING_SOON
    browser = sign_in_as_admin(sso, idp)
    idp.revoke_refresh_tokens()

    forwarded = forwarded_token(browser, tool_server)
    disconnected = browser.delete("/api/v1/auths/oauth/sessions/oidc")

    assert refresh_grants(idp), "the refresh was never tried"
    assert forwarded is None, "a token the provider would not refresh was forwarded"
    assert disconnected.status_code == 404, "the refused refresh left the SSO session behind"


@pytest.mark.regression
@pytest.mark.parametrize(
    ("outage", "status"),
    [("refresh_outage", 503), ("refresh_outage", 429), ("discovery_outage", 503)],
    ids=["outage", "rate-limited", "discovery-outage"],
)
def test_a_provider_outage_during_the_refresh_keeps_the_session(
    sso, idp, tool_server, outage, status
):
    idp.token_lifetime = EXPIRING_SOON
    browser = sign_in_as_admin(sso, idp)
    signed_in = idp.issued[-1]
    setattr(idp, outage, status)

    during_outage = forwarded_token(browser, tool_server)
    setattr(idp, outage, None)
    after_outage = forwarded_token(browser, tool_server)

    assert refresh_grants(idp), "the refresh was never tried"
    assert during_outage is None, "a token was forwarded while the provider could not refresh it"
    assert after_outage == idp.issued[-1]["access_token"], (
        f"a {status} from the provider during the refresh deleted the user's SSO session, so "
        "nothing was forwarded once the provider was back (#34578)"
    )
    assert refresh_grants(idp)[-1]["refresh_token"] == signed_in["refresh_token"]


@pytest.mark.regression
def test_an_api_call_forwards_the_token_to_a_system_oauth_model_connection(
    sso, idp, listener, preserve
):
    preserve(OPENAI_CONFIG, on=sso)
    browser = sign_in_as_admin(sso, idp)
    access_token = idp.issued[-1]["access_token"]
    listener.route("POST", "/v1/chat/completions", json_answer(COMPLETION))
    attach(browser, listener, SSO_MODEL, auth_type="system_oauth")

    # the same user over the API: a bearer token, no `oauth_session_id` cookie
    with sso.client(token=browser.cookies.get("token")) as api:
        body = {
            "model": SSO_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        }
        completed = api.post("/api/chat/completions", json=body)

    assert completed.status_code == 200, f"the API completion failed: {completed.text}"
    [sent] = listener.requests_to("/v1/chat/completions")
    assert sent.headers.get("Authorization") == f"Bearer {access_token}", (
        f"the connection got {sent.headers.get('Authorization')!r} instead of the user's token"
    )


def next_second() -> None:
    """Wait for the clock's next whole second, the resolution stored sessions keep time in."""
    second = int(time.time())
    while int(time.time()) == second:
        time.sleep(0.05)


def stored_session_ids(sso, account_id: str) -> set[str]:
    """The ids of the SSO sessions the admin sees stored for an account."""
    with sso.client() as admin:
        listed = admin.get(f"/api/v1/users/{account_id}/oauth/sessions")
    if listed.status_code == 400:  # the endpoint answers 400 when none are stored
        return set()
    assert listed.status_code == 200, listed.text
    return {session["id"] for session in listed.json()}


@pytest.mark.regression
def test_signing_in_and_out_elsewhere_keeps_the_first_devices_session(sso, idp):
    """Narrow (#34581), the issue's repro: sign-ins and sign-outs on another browser up to the
    cap leave the first device's session stored."""
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        first_device = sign_in(sso)
        next_second()
        for _ in range(MAX_SESSIONS):
            elsewhere = sign_in(sso)
            assert elsewhere.token, f"a sign-in failed: {elsewhere.error}"
            signed_out = elsewhere.browser.post("/api/v1/auths/signout")
            assert signed_out.status_code == 200, signed_out.text

    stored = stored_session_ids(sso, session_user(sso, first_device.token)["id"])
    assert first_device.browser.cookies.get("oauth_session_id") in stored, (
        "signing in and out elsewhere pruned the first device's session (#34581)"
    )
    assert len(stored) == 1, f"{len(stored)} sessions stored, the signed-out ones stayed"


@pytest.mark.regression
def test_the_session_cap_keeps_the_session_refreshed_last(sso, idp, tool_server):
    """Narrow (#34581): at the cap the sign-in prunes a session nobody refreshed, not the first
    device's, which refreshed its token after the others signed in."""
    idp.token_lifetime = EXPIRING_SOON
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        first_device = sign_in(sso)
        next_second()
        idle = [sign_in(sso) for _ in range(MAX_SESSIONS - 1)]
        next_second()
        assert forwarded_token(first_device.browser, tool_server), "the tool got no token"
        assert refresh_grants(idp), "using the first device did not refresh its session"
        newest = sign_in(sso)

    assert all(result.token for result in [first_device, *idle, newest]), "a sign-in failed"
    stored = stored_session_ids(sso, session_user(sso, newest.token)["id"])
    assert len(stored) == MAX_SESSIONS, f"{len(stored)} sessions stored, the cap is {MAX_SESSIONS}"
    assert first_device.browser.cookies.get("oauth_session_id") in stored, (
        "the cap pruned the session refreshed last, not one nobody refreshed (#34581)"
    )


@pytest.mark.regression
def test_signing_out_drops_the_session_when_another_one_is_kept(sso, idp):
    """Narrow (#34581): the signed-out browser's session goes, the other browser's stays."""
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        staying, leaving = sign_in(sso), sign_in(sso)
    assert staying.token and leaving.token, "a sign-in failed"
    account_id = session_user(sso, staying.token)["id"]
    leaving_id = leaving.browser.cookies.get("oauth_session_id")
    assert leaving_id in stored_session_ids(sso, account_id)

    signed_out = leaving.browser.post("/api/v1/auths/signout")

    assert signed_out.status_code == 200, signed_out.text
    stored = stored_session_ids(sso, account_id)
    assert leaving_id not in stored, "signing out kept the browser's stored session (#34581)"
    assert staying.browser.cookies.get("oauth_session_id") in stored, "the other browser lost its"


def test_signing_out_keeps_a_persons_only_session(sso, idp):
    """Nearby: a person's only session stays, as automations and API keys use it after sign-out."""
    with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
        idp.sign_in_as(roles=["admin"])
        only = sign_in(sso)
    assert only.token, f"the sign-in failed: {only.error}"
    account_id = session_user(sso, only.token)["id"]
    only_id = only.browser.cookies.get("oauth_session_id")

    signed_out = only.browser.post("/api/v1/auths/signout")

    assert signed_out.status_code == 200, signed_out.text
    assert stored_session_ids(sso, account_id) == {only_id}, "the only session was dropped"


SSO_TOOL_SERVER_IDS = ["server:sso-tools", "server:mcp:sso-mcp"]


def listed_tool_servers(client) -> list[dict]:
    """The OpenAPI and the MCP `system_oauth` server, as the tool list shows them."""
    listed = client.get("/api/v1/tools/")
    assert listed.status_code == 200, f"listing tools failed: {listed.text}"
    servers = {tool["id"]: tool for tool in listed.json() if tool["id"] in SSO_TOOL_SERVER_IDS}
    assert sorted(servers) == sorted(SSO_TOOL_SERVER_IDS), f"servers missing: {sorted(servers)}"
    return list(servers.values())


@pytest.mark.regression
def test_a_system_oauth_tool_server_asks_for_a_new_sign_in_once_the_session_is_gone(
    sso, idp, tool_server, preserve
):
    preserve(TOOL_SERVERS_CONFIG, on=sso)
    browser = sign_in_as_admin(sso, idp)
    shared = {"auth_type": "system_oauth", "key": "", "config": {"enable": True}}
    connections = [
        {
            **shared,
            "url": tool_server.base_url,
            "path": "openapi.json",
            "type": "openapi",
            "info": {"id": "sso-tools", "name": "SSO tools"},
        },
        {
            **shared,
            "url": f"{tool_server.base_url}/mcp",
            "path": "",
            "type": "mcp",
            "info": {"id": "sso-mcp", "name": "SSO MCP"},
        },
    ]
    saved = browser.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": connections})
    assert saved.status_code == 200, f"saving the tool servers failed: {saved.text}"

    for server in listed_tool_servers(browser):
        assert "authenticated" not in server, f"a live session was flagged: {server}"

    disconnected = browser.delete("/api/v1/auths/oauth/sessions/oidc")
    assert disconnected.status_code == 200, f"removing the SSO session failed: {disconnected.text}"
    for server in listed_tool_servers(browser):
        assert server.get("authenticated") is False, (
            f"the tool server stays usable after its SSO session is gone: {server}"
        )
        assert server.get("auth_type") == "system_oauth", server

    # an API call carries no SSO sign-in to renew, so it is not asked to sign in again
    with sso.client(token=browser.cookies.get("token")) as api:
        for server in listed_tool_servers(api):
            assert "authenticated" not in server, f"an API caller was flagged: {server}"


def sign_in_approved_user(sso, idp):
    """An SSO user the admin approved, with their browser holding the `oauth_session_id`."""
    idp.sign_in_as()
    signed_in = sign_in(sso)
    assert signed_in.token, f"the sign-in failed: {signed_in.error}"
    account_id = session_user(sso, signed_in.token)["id"]
    with sso.client() as admin:
        approved = admin.post(f"/api/v1/users/{account_id}/update", json={"role": "user"})
    assert approved.status_code == 200, approved.text
    return signed_in.browser, account_id


def lock_out(sso, account_id: str, how: str) -> None:
    with sso.client() as admin:
        if how == "archived":
            locked = admin.post(f"/api/v1/users/{account_id}/archive")
            assert locked.status_code == 200 and locked.json()["archived_at"], locked.text
        else:
            locked = admin.post(f"/api/v1/users/{account_id}/update", json={"role": "pending"})
            assert locked.status_code == 200, locked.text


@pytest.mark.regression
@pytest.mark.parametrize("how", ["archived", "pending"])
def test_a_user_locked_out_mid_chat_no_longer_has_their_sso_token_forwarded_or_refreshed(
    sso, idp, listener, preserve, how
):
    """Regression test for #36245, fixed by #36251: a tool round after the lockout reaches the
    `system_oauth` tool server without the person's SSO token, which is not refreshed any more."""
    preserve(TOOL_SERVERS_CONFIG, on=sso)
    idp.token_lifetime = EXPIRING_SOON  # every use of the token refreshes it
    browser, account_id = sign_in_approved_user(sso, idp)
    server_id = f"sso_lookup_{secrets.token_hex(4)}"
    operation = {"operationId": server_id, "responses": {"200": {"description": "ok"}}}
    spec = {**TOOL_SPEC, "paths": {"/lookup": {"post": operation}}}
    listener.route("GET", f"/{server_id}/openapi.json", json_answer(spec))
    listener.route("POST", f"/{server_id}/lookup", json_answer({"found": "it"}))
    connection = {
        "url": f"{listener.base_url}/{server_id}",
        "path": "openapi.json",
        "type": "openapi",
        "auth_type": "system_oauth",
        "key": "",
        "config": {"enable": True, "access_grants": [read_grant(account_id)]},
        "info": {"id": server_id, "name": server_id},
    }
    with sso.client() as admin:
        saved = admin.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
    assert saved.status_code == 200, f"saving the tool server failed: {saved.text}"

    prompt = f"look it up twice {server_id}"
    answering = reply.answering(prompt)
    second_round = threading.Event()
    sso.upstream.queue(
        reply.tool_call(server_id, {}, match=answering),
        reply.tool_call(server_id, {}, "call_2", match=answering, hold=second_round),
        reply.text("done", match=answering),
    )
    try:
        turn = send_message(browser, prompt, tool_ids=[f"server:{server_id}"])
        deadline = time.monotonic() + 30
        while not listener.requests_to(f"/{server_id}/lookup"):
            assert time.monotonic() < deadline, "the first tool round never reached the server"
            time.sleep(0.05)
        [first_call] = listener.requests_to(f"/{server_id}/lookup")
        assert first_call.headers.get("Authorization") == (
            f"Bearer {idp.issued[-1]['access_token']}"
        ), f"the first round did not forward the refreshed token: {first_call.headers}"
        refreshes_before = len(refresh_grants(idp))
        assert refreshes_before, "the first round forwarded the expiring token unrefreshed"

        lock_out(sso, account_id, how)
    finally:
        second_round.set()
    with sso.client() as admin:
        wait_for_reply(admin, turn)

    forwarded_after = [
        call.headers["Authorization"]
        for call in listener.requests_to(f"/{server_id}/lookup")[1:]
        if call.headers.get("Authorization")
    ]
    assert forwarded_after == [], (
        f"the tool server was sent the {how} person's SSO token {len(forwarded_after)} time(s) "
        "after the lockout (#36245)"
    )
    refreshed_after = refresh_grants(idp)[refreshes_before:]
    assert refreshed_after == [], (
        f"Open WebUI refreshed the {how} person's SSO token {len(refreshed_after)} time(s) after "
        "the lockout (#36245)"
    )
