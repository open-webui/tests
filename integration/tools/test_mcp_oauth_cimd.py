"""Journey: MCP OAuth 2.1 with Client ID Metadata Document (CIMD), from detection to refresh.

Added in Open WebUI 0.14.0 (commit de27f739e): instead of dynamic client registration, Open WebUI
can identify itself to an MCP authorization server with the HTTPS URL of its own Client ID
Metadata Document (`/oauth/clients/{client_id}/metadata`). Connector auth detection chooses
`oauth_2.1_cimd` when the authorization server advertises `client_id_metadata_document_supported`
and `WEBUI_URL` is HTTPS, falling back to `oauth_2.1` or `oauth_2.1_static` over plain HTTP.
Registration refuses plain HTTP or unsupported servers, the metadata endpoint serves the public
CIMD JSON only for CIMD clients (404 for unknown or non-CIMD clients, 403 when
`ENABLE_TOOL_SERVERS` is off), and sign-in, callback, tool calls and token refresh run as a
public PKCE client using the metadata URL as `client_id` without a client secret.

Discriminates: passes on dev d740c114f; in a backend copy with de27f739e reverted, all 6 tests fail
(auth detection returns `oauth_2.1` instead of `oauth_2.1_cimd`, CIMD registration falls through to
dynamic registration, the metadata endpoint returns 404, and CIMD sign-in/refresh cannot register).
"""

from __future__ import annotations

import secrets
import urllib.parse

import httpx
import pytest

from harness.listener import json_answer
from harness.mcp_oauth import SCOPE, serving_protected_mcp
from harness.oidc_provider import browser_for
from harness.terminal_server import read_grant
from harness.tool_calls import run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PUBLIC_WEBUI_URL = "https://webui.example.com"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
CONNECTORS = ("/api/v1/configs/connectors", "/api/v1/configs/connectors")
PHRASE = "kestrels hover over the ridge"
EXPIRING_SOON = 60  # inside the five minutes before expiry in which Open WebUI refreshes


@pytest.fixture
def mcp():
    with serving_protected_mcp() as server:
        yield server


@pytest.fixture
def person(make_user):
    return make_user()


def _set_webui_url(admin, url: str) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(ADMIN_CONFIG, json={**current.json(), "WEBUI_URL": url})
    assert saved.status_code == 200, f"setting WEBUI_URL to {url} failed: {saved.text}"


def _oauth_as_metadata(issuer: str, *, cimd: bool, registration: bool) -> dict:
    metadata: dict = {
        "issuer": issuer,
        "authorization_endpoint": f"{issuer}/authorize",
        "token_endpoint": f"{issuer}/token",
    }
    if registration:
        metadata["registration_endpoint"] = f"{issuer}/register"
    if cimd:
        metadata["client_id_metadata_document_supported"] = True
    return metadata


def _route_oauth_mcp(listener, slug: str, *, cimd: bool, registration: bool) -> str:
    mcp_path = f"/{slug}/mcp"
    prm_path = f"/{slug}/prm"
    issuer = f"{listener.base_url}/{slug}-as"
    listener.route(
        "POST",
        mcp_path,
        (
            401,
            {
                "Content-Type": "application/json",
                "WWW-Authenticate": f'Bearer resource_metadata="{listener.base_url}{prm_path}"',
            },
            b'{"error": "unauthorized"}',
        ),
    )
    listener.route(
        "GET",
        prm_path,
        json_answer(
            {"resource": f"{listener.base_url}{mcp_path}", "authorization_servers": [issuer]}
        ),
    )
    listener.route(
        "GET",
        f"/.well-known/oauth-authorization-server/{slug}-as",
        json_answer(_oauth_as_metadata(issuer, cimd=cimd, registration=registration)),
    )
    return f"{listener.base_url}{mcp_path}"


def _register_cimd_connection(admin, mcp, person, server_id: str) -> dict:
    with admin.client() as client:
        registered = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": server_id, "auth_type": "oauth_2.1_cimd"},
        )
    assert registered.status_code == 200, f"CIMD registration failed: {registered.text}"
    return {
        "url": mcp.url,
        "path": "",
        "type": "mcp",
        "auth_type": "oauth_2.1_cimd",
        "key": "",
        "config": {"enable": True, "access_grants": [read_grant(person.id)]},
        "info": {
            "id": server_id,
            "name": server_id,
            "oauth_client_info": registered.json()["oauth_client_info"],
        },
    }


def _save_connections(admin, connections: list[dict]) -> None:
    with admin.client() as client:
        saved = client.post(CONNECTORS[1], json={"TOOL_SERVER_CONNECTIONS": connections})
    assert saved.status_code == 200, f"saving connectors failed: {saved.text}"


def _bearer(actor) -> dict[str, str]:
    return {"Authorization": f"Bearer {actor.token}"}


def _connect_cimd(instance, actor, server_id: str) -> dict[str, str]:
    """Walk the CIMD authorize and callback flow; returns the query sent to `/authorize`."""
    expected_callback = f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{server_id}/callback"
    headers = _bearer(actor)
    with browser_for(instance) as browser:
        authorize = browser.get(f"/oauth/clients/mcp:{server_id}/authorize", headers=headers)
        assert authorize.status_code == 302, f"authorize failed: {authorize.text}"
        sign_in_url = authorize.headers["location"]
        approved = browser.get(sign_in_url)
        assert approved.status_code == 302, (
            f"authorization server refused CIMD authorize: {approved.status_code} {approved.text}"
        )
        callback_url = approved.headers["location"]
        assert callback_url.startswith(f"{expected_callback}?"), (
            f"unexpected callback redirect: {callback_url}"
        )
        local_callback = instance.base_url + callback_url.removeprefix(PUBLIC_WEBUI_URL)
        landed = browser.get(local_callback, headers=headers)
    assert landed.is_redirect, f"callback did not redirect: {landed.status_code} {landed.text}"
    landing = urllib.parse.urlsplit(landed.headers["location"])
    error = dict(urllib.parse.parse_qsl(landing.query)).get("error")
    assert error is None, f"CIMD callback landed on an error: {error}"
    assert landed.headers["location"].startswith(PUBLIC_WEBUI_URL), landed.headers["location"]
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(sign_in_url).query))


def _stored_sessions(admin, person) -> list[dict]:
    with admin.client() as client:
        listed = client.get(f"/api/v1/users/{person.id}/oauth/sessions")
    if listed.status_code == 400:
        return []
    assert listed.status_code == 200, listed.text
    return listed.json()


def _listed_server(actor, server_id: str) -> dict:
    with actor.client() as client:
        listed = client.get("/api/v1/tools/")
    assert listed.status_code == 200, listed.text
    [entry] = [tool for tool in listed.json() if tool["id"] == f"server:mcp:{server_id}"]
    return entry


def _echo_through_chat(actor, upstream, server_id: str) -> str:
    with actor.client() as client:
        return run_tool(
            client,
            upstream,
            f"{server_id}_echo",
            {"text": PHRASE},
            tool_ids=[f"server:mcp:{server_id}"],
        )


def test_connector_auth_selects_cimd_only_when_webui_url_is_https(admin, preserve, listener):
    preserve("admin_config")
    cimd_and_dcr = _route_oauth_mcp(listener, "cimd-dcr", cimd=True, registration=True)
    cimd_only = _route_oauth_mcp(listener, "cimd-only", cimd=True, registration=False)
    dcr_only = _route_oauth_mcp(listener, "dcr-only", cimd=False, registration=True)
    static_only = _route_oauth_mcp(listener, "static-only", cimd=False, registration=False)

    # Plain HTTP WEBUI_URL cannot host a valid CIMD URL, so detection falls back to DCR or static.
    http_cases = [
        (cimd_and_dcr, "oauth_2.1"),
        (cimd_only, "oauth_2.1_static"),
        (dcr_only, "oauth_2.1"),
        (static_only, "oauth_2.1_static"),
    ]
    with admin.client() as client:
        for url, expected in http_cases:
            detected = client.post("/api/v1/configs/connectors/auth", json={"url": url})
            assert detected.status_code == 200, detected.text
            assert detected.json() == {"auth_type": expected}, (
                f"over plain HTTP expected {expected!r} for {url}, got {detected.json()}"
            )

    _set_webui_url(admin, PUBLIC_WEBUI_URL)
    https_cases = [
        (cimd_and_dcr, "oauth_2.1_cimd"),
        (cimd_only, "oauth_2.1_cimd"),
        (dcr_only, "oauth_2.1"),
        (static_only, "oauth_2.1_static"),
    ]
    with admin.client() as client:
        for url, expected in https_cases:
            detected = client.post("/api/v1/configs/connectors/auth", json={"url": url})
            assert detected.status_code == 200, detected.text
            assert detected.json() == {"auth_type": expected}, (
                f"over HTTPS expected {expected!r} for {url}, got {detected.json()}"
            )


def test_cimd_registration_requires_https_webui_url_and_server_support(admin, preserve, mcp):
    preserve("admin_config")
    server_id = f"cimd_reg_{secrets.token_hex(4)}"
    mcp.auth_server.cimd_supported = True
    mcp.auth_server.registration_supported = False

    with admin.client() as client:
        over_http = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": server_id, "auth_type": "oauth_2.1_cimd"},
        )
    assert over_http.status_code == 400, (
        f"CIMD registration succeeded over plain HTTP WEBUI_URL: "
        f"{over_http.status_code} {over_http.text}"
    )
    assert "WEBUI_URL" in over_http.text or "HTTPS" in over_http.text, over_http.text

    _set_webui_url(admin, PUBLIC_WEBUI_URL)
    mcp.auth_server.cimd_supported = False
    with admin.client() as client:
        unsupported = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": server_id, "auth_type": "oauth_2.1_cimd"},
        )
    assert unsupported.status_code == 400, (
        f"CIMD registration succeeded against a server without CIMD support: "
        f"{unsupported.status_code} {unsupported.text}"
    )

    mcp.auth_server.cimd_supported = True
    with admin.client() as client:
        verified = client.post(
            "/api/v1/configs/connectors/verify",
            json={
                "url": mcp.url,
                "path": "",
                "type": "mcp",
                "auth_type": "oauth_2.1_cimd",
                "key": "",
                "config": {},
            },
        )
        registered = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": server_id, "auth_type": "oauth_2.1_cimd"},
        )
    assert verified.status_code == 200, verified.text
    assert verified.json()["oauth_server_metadata"]["client_id_metadata_document_supported"] is True
    assert registered.status_code == 200, registered.text
    assert registered.json()["status"] is True
    assert registered.json()["oauth_client_info"]
    assert mcp.auth_server.requests_to("/register") == [], (
        "CIMD registration unexpectedly called dynamic client registration"
    )


def test_metadata_endpoint_serves_cimd_document_and_rejects_unknown_or_non_cimd_clients(
    instance, admin, preserve, mcp, person
):
    preserve("admin_config", CONNECTORS)
    _set_webui_url(admin, PUBLIC_WEBUI_URL)
    mcp.auth_server.cimd_supported = True
    mcp.auth_server.registration_supported = True

    tag = secrets.token_hex(4)
    cimd_id = f"cimd_{tag}"
    dcr_id = f"dcr_{tag}"
    static_id = f"static_{tag}"

    cimd_conn = _register_cimd_connection(admin, mcp, person, cimd_id)
    with admin.client() as client:
        dcr_reg = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": dcr_id, "auth_type": "oauth_2.1"},
        )
        assert dcr_reg.status_code == 200, dcr_reg.text
        static_reg = client.post(
            "/api/v1/configs/oauth/clients/register",
            params={"type": "mcp"},
            json={"url": mcp.url, "client_id": static_id, "client_secret": "static-secret"},
        )
        assert static_reg.status_code == 200, static_reg.text

    dcr_conn = {
        "url": mcp.url,
        "path": "",
        "type": "mcp",
        "auth_type": "oauth_2.1",
        "key": "",
        "config": {"enable": True, "access_grants": [read_grant(person.id)]},
        "info": {
            "id": dcr_id,
            "name": dcr_id,
            "oauth_client_info": dcr_reg.json()["oauth_client_info"],
        },
    }
    static_conn = {
        "url": mcp.url,
        "path": "",
        "type": "mcp",
        "auth_type": "oauth_2.1_static",
        "key": "",
        "config": {"enable": True, "access_grants": [read_grant(person.id)]},
        "info": {
            "id": static_id,
            "name": static_id,
            "oauth_client_id": "static-client",
            "oauth_client_secret": "static-secret",
            "oauth_client_info": static_reg.json()["oauth_client_info"],
        },
    }
    _save_connections(admin, [cimd_conn, dcr_conn, static_conn])

    # Authorization servers fetch the CIMD URL without any Open WebUI session or bearer token.
    with httpx.Client(base_url=instance.base_url, timeout=30.0) as public_client:
        cimd_resp = public_client.get(f"/oauth/clients/mcp:{cimd_id}/metadata")
        dcr_resp = public_client.get(f"/oauth/clients/mcp:{dcr_id}/metadata")
        static_resp = public_client.get(f"/oauth/clients/mcp:{static_id}/metadata")
        unknown_resp = public_client.get(f"/oauth/clients/mcp:missing_{tag}/metadata")

    assert cimd_resp.status_code == 200, f"CIMD metadata endpoint failed: {cimd_resp.text}"
    document = cimd_resp.json()
    assert document["client_id"] == f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{cimd_id}/metadata"
    assert document["client_name"] == "Open WebUI"
    assert document["redirect_uris"] == [f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{cimd_id}/callback"]
    assert document["grant_types"] == ["authorization_code", "refresh_token"]
    assert document["response_types"] == ["code"]
    assert document["token_endpoint_auth_method"] == "none"
    assert document["scope"] == SCOPE
    for internal_field in ("client_secret", "server_metadata", "issuer", "resource"):
        assert internal_field not in document, (
            f"CIMD metadata leaked internal field {internal_field!r}: {document}"
        )

    assert dcr_resp.status_code == 404, f"non-CIMD DCR client served metadata: {dcr_resp.text}"
    assert static_resp.status_code == 404, (
        f"non-CIMD static client served metadata: {static_resp.text}"
    )
    assert unknown_resp.status_code == 404, f"unknown client did not 404: {unknown_resp.text}"


@pytest.mark.slow
def test_metadata_endpoint_returns_403_when_tool_servers_are_disabled(instance_with):
    disabled = instance_with({"ENABLE_TOOL_SERVERS": "false"})
    with httpx.Client(base_url=disabled.base_url, timeout=30.0) as public_client:
        refused = public_client.get("/oauth/clients/mcp:any-server/metadata")
    assert refused.status_code == 403, (
        f"metadata endpoint was reachable with ENABLE_TOOL_SERVERS=false: "
        f"{refused.status_code} {refused.text}"
    )


def test_a_user_connects_a_cimd_server_stores_the_token_and_calls_its_tool(
    instance, admin, preserve, upstream, mcp, person
):
    preserve("admin_config", CONNECTORS)
    _set_webui_url(admin, PUBLIC_WEBUI_URL)
    mcp.auth_server.cimd_supported = True
    mcp.auth_server.registration_supported = False
    mcp.auth_server.cimd_origin_map = (PUBLIC_WEBUI_URL, instance.base_url)

    server_id = f"cimd_flow_{secrets.token_hex(4)}"
    metadata_url = f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{server_id}/metadata"
    callback_url = f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{server_id}/callback"
    _save_connections(admin, [_register_cimd_connection(admin, mcp, person, server_id)])

    assert _listed_server(person, server_id)["authenticated"] is False

    asked = _connect_cimd(instance, person, server_id)

    assert asked.get("client_id") == metadata_url, f"authorize did not send metadata URL: {asked}"
    assert asked.get("redirect_uri") == callback_url, asked
    assert asked.get("code_challenge_method") == "S256" and asked.get("code_challenge"), asked
    assert asked.get("scope") == SCOPE, asked
    assert mcp.auth_server.requests_to("/register") == []
    assert metadata_url in mcp.auth_server.fetched_metadata, (
        "the authorization server never fetched the CIMD metadata document"
    )

    [token_request] = mcp.auth_server.requests_to("/token")
    assert token_request.form.get("grant_type") == "authorization_code"
    assert token_request.form.get("client_id") == metadata_url
    assert token_request.form.get("code_verifier"), "code exchange omitted PKCE verifier"
    assert not token_request.form.get("client_secret"), "CIMD token request sent a client_secret"
    assert "Authorization" not in token_request.headers, (
        f"public CIMD client sent Basic auth header: {token_request.headers}"
    )

    sessions = [s for s in _stored_sessions(admin, person) if s["provider"] == f"mcp:{server_id}"]
    assert len(sessions) == 1, f"expected one stored OAuth session for mcp:{server_id}: {sessions}"
    assert _listed_server(person, server_id)["authenticated"] is True
    assert _echo_through_chat(person, upstream, server_id) == PHRASE
    assert mcp.presented[-1] == mcp.auth_server.issued[-1]["access_token"]
    assert mcp.auth_server.token_grants("refresh_token") == []


def test_an_expiring_cimd_token_refreshes_with_the_metadata_url_and_no_secret(
    instance, admin, preserve, upstream, mcp, person
):
    preserve("admin_config", CONNECTORS)
    _set_webui_url(admin, PUBLIC_WEBUI_URL)
    mcp.auth_server.cimd_supported = True
    mcp.auth_server.registration_supported = False
    mcp.auth_server.cimd_origin_map = (PUBLIC_WEBUI_URL, instance.base_url)
    mcp.auth_server.access_token_lifetime = EXPIRING_SOON

    server_id = f"cimd_refresh_{secrets.token_hex(4)}"
    metadata_url = f"{PUBLIC_WEBUI_URL}/oauth/clients/mcp:{server_id}/metadata"
    _save_connections(admin, [_register_cimd_connection(admin, mcp, person, server_id)])

    _connect_cimd(instance, person, server_id)
    connected = mcp.auth_server.issued[-1]

    assert _echo_through_chat(person, upstream, server_id) == PHRASE

    refresh_requests = [
        req
        for req in mcp.auth_server.requests_to("/token")
        if req.form.get("grant_type") == "refresh_token"
    ]
    assert refresh_requests, "the expiring CIMD token was never refreshed"
    first_refresh = refresh_requests[0]
    assert first_refresh.form.get("client_id") == metadata_url
    assert first_refresh.form.get("refresh_token") == connected["refresh_token"]
    assert not first_refresh.form.get("client_secret"), "CIMD refresh sent a client_secret"
    assert "Authorization" not in first_refresh.headers, (
        f"CIMD refresh sent Basic auth header: {first_refresh.headers}"
    )
    assert connected["access_token"] not in mcp.presented, "the MCP server saw the old token"
    assert mcp.presented[-1] == mcp.auth_server.issued[-1]["access_token"]
