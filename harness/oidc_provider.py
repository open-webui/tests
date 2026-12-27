"""A fake OpenID Connect provider that signs real tokens, and the sign-in flow that uses it.

The provider serves discovery, an authorize endpoint that approves at once, a token endpoint,
userinfo and a JWKS on a local port and records every request it gets. A test says who signs
in next with `sign_in_as(...)`: the claims the ID token and userinfo carry, extra JOSE header
entries or a userinfo answer that differs from the ID token. `rotate_key()` rolls the signing
key under the same `kid`, the way an IdP rotates without renaming its key.
`id_token_algs` is the list of ID token algorithms the discovery document advertises.

The token endpoint also takes `grant_type=refresh_token`: a live refresh token gets new tokens
and is spent (rotation), a spent, revoked or unknown one answers `invalid_grant`. Setting
`token_lifetime` shortens the `expires_in` of the tokens it issues next,
`id_token_lifetime` gives the ID token of the next sign-in a lifetime of its own, `sends_expiry`
and `sends_refresh_token` leave either out of the answers, `revoke_refresh_tokens()` withdraws
every refresh token issued so far and `refresh_delay` holds each refresh answer back that many
seconds after the token was spent, so concurrent refreshes overlap. With `refresh_outage` set to
a status (503, 429) every refresh grant answers it without spending the refresh token, as a
provider does during an outage or under a rate limit, and `discovery_outage` does the same for
the discovery document. While `authorize_gate` is an
unset event, the authorize endpoint answers only once it is set, as a provider showing its own
sign-in page does. `jwks_refused_agent` makes
the key endpoint answer 403 to a client whose User-Agent starts with it, the way a provider's
firewall turns away anonymous scripts.

`endpoint_bases` names an endpoint of the discovery document by another base URL than the
provider's own (`{"token_endpoint": "http://ip6-localhost:PORT"}`), which is how a test reaches
one endpoint by a host name; `serve(addresses)` listens on those local addresses too, on the
provider's port. `serve_get(path, body, content_type=...)` serves a fixed GET response on the
provider's own origin (for same-origin assets like a profile picture) until the next `reset()`.
The introspection endpoint answers `active` for a token the provider issued,
naming `introspected_client_id` as the client it was minted for.

`sso_env(provider)` is the environment that points an instance at it, `sign_in(instance)` walks
the browser's redirect chain with httpx and returns the session the callback handed out, and
`oauth_settings(instance, ...)` changes admin-panel OAuth settings for the length of a block.
`store_oauth_entry(instance, account_id, oauth)` gives an account the `oauth` column an older
release wrote (a sub stored as a JSON number, extra keys beside it), and `oauth_entry` reads the
column back the way the admin's user list shows it.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Iterator, Sequence

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from harness.backends import write_rows
from harness.instance import LaunchedInstance, free_port
from harness.listener import IPv6HTTPServer

CLIENT_ID = "owui-test-client"
CLIENT_SECRET = "owui-test-client-secret-0123456789abcdef"
OAUTH_CONFIG_PATH = "/api/v1/auths/admin/config/oauth"
ENDPOINT_PATHS = {
    "token_endpoint": "/token",
    "userinfo_endpoint": "/userinfo",
    "jwks_uri": "/jwks",
    "end_session_endpoint": "/logout",
    "introspection_endpoint": "/introspect",
}


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@dataclass
class ProviderRequest:
    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    form: dict[str, str]


@dataclass
class OidcProvider:
    base_url: str
    client_id: str = CLIENT_ID
    client_secret: str = CLIENT_SECRET
    kid: str = "signing-key"
    key: rsa.RSAPrivateKey = field(default_factory=_new_key)
    requests: list[ProviderRequest] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # who the next sign-in is; see sign_in_as
    claims: dict = field(default_factory=dict)
    id_token_claims: dict | None = None
    userinfo: dict | None = None
    jose_header: dict = field(default_factory=dict)
    signature: str = "provider"
    id_token_algs: list[str] = field(default_factory=lambda: ["RS256"])  # advertised in discovery
    codes: dict[str, dict] = field(default_factory=dict)
    access_tokens: dict[str, dict] = field(default_factory=dict)
    refresh_tokens: dict[str, dict] = field(default_factory=dict)  # live ones only
    issued: list[dict] = field(default_factory=list)  # every token response, newest last
    token_lifetime: int = 3600  # seconds, for access tokens and ID tokens issued from now on
    id_token_lifetime: int | None = None  # seconds, for ID tokens only when set
    refresh_delay: float = 0.0  # seconds a refresh answer waits after spending the token
    refresh_outage: int | None = None  # the status every refresh grant answers while set
    discovery_outage: int | None = None  # the status the discovery document answers while set
    sends_expiry: bool = True  # whether token answers carry `expires_in`
    sends_refresh_token: bool = True
    jwks_refused_agent: str | None = None  # a User-Agent prefix the key endpoint answers 403
    endpoint_bases: dict[str, str] = field(default_factory=dict)  # discovery key -> base URL
    introspected_client_id: str = CLIENT_ID  # the client the introspection endpoint names
    authorize_gate: threading.Event | None = None  # the authorize answer waits until it is set
    extra_gets: dict[str, tuple[int, dict[str, str], bytes]] = field(default_factory=dict)

    @property
    def issuer(self) -> str:
        return self.base_url

    @property
    def discovery_url(self) -> str:
        return f"{self.base_url}/.well-known/openid-configuration"

    def reset(self) -> None:
        """Forget the request log and script a fresh person; the signing key stays."""
        with self.lock:
            self.requests.clear()
            self.issued.clear()
            self.token_lifetime = 3600
            self.id_token_lifetime = None
            self.refresh_delay = 0.0
            self.refresh_outage = None
            self.discovery_outage = None
            self.sends_expiry = True
            self.sends_refresh_token = True
            self.jwks_refused_agent = None
            self.authorize_gate = None
            self.extra_gets.clear()
        self.sign_in_as()

    def sign_in_as(
        self,
        *,
        id_token_claims: dict | None = None,
        userinfo: dict | None = None,
        jose_header: dict | None = None,
        signature: str = "provider",
        **claims,
    ) -> dict:
        """Script the next sign-in; unset `sub`, `email` and `name` get fresh unique values.

        The claims go into the ID token and the userinfo answer alike, unless `id_token_claims`
        or `userinfo` replaces one of them. `signature` signs the ID token with the provider's
        key (`provider`), a key it never published (`foreign-key`) or, HS256, the client secret
        (`client-secret`) or a secret other than the client's (`wrong-secret`). A secret-signed
        token carries only the `jose_header` entries, so no `kid` unless that names one.
        """
        suffix = secrets.token_hex(4)
        person = {
            "sub": f"sub-{suffix}",
            "email": f"sso-{suffix}@example.com",
            "name": f"SSO {suffix}",
            **claims,
        }
        with self.lock:
            self.claims = person
            self.id_token_claims = id_token_claims
            self.userinfo = userinfo
            self.jose_header = jose_header or {}
            self.signature = signature
        return person

    def rotate_key(self) -> None:
        """Sign with new key material under the same `kid`; the JWKS only serves the new key."""
        with self.lock:
            self.key = _new_key()

    def revoke_refresh_tokens(self) -> None:
        """Withdraw every refresh token issued so far; using one then answers `invalid_grant`."""
        with self.lock:
            self.refresh_tokens.clear()

    def issue_access_token(
        self, userinfo: dict, *, claims: dict | None = None, opaque: bool = False
    ) -> str:
        """An access token whose userinfo answer is `userinfo`, a signed JWT unless `opaque`."""
        if opaque:
            token = secrets.token_urlsafe(24)
        else:
            now = int(time.time())
            expiry = now + self.token_lifetime
            payload = {"iss": self.issuer, "iat": now, "exp": expiry, **(claims or {})}
            payload["jti"] = secrets.token_hex(8)
            token = jwt.encode(payload, self.key, algorithm="RS256", headers={"kid": self.kid})
        with self.lock:
            self.access_tokens[token] = dict(userinfo)
        return token

    def logout_token(self, sub: str | None, *, signature: str = "provider", **claims) -> str:
        """A signed back-channel logout token telling the relying party `sub` signed out.

        `claims` add to the payload, and one set to None is left out; `signature="foreign-key"`
        signs with a key the provider never published.
        """
        payload = {
            "iss": self.issuer,
            "aud": self.client_id,
            "iat": int(time.time()),
            "jti": secrets.token_hex(8),
            "sub": sub,
            "events": {"http://schemas.openid.net/event/backchannel-logout": {}},
            **claims,
        }
        payload = {name: value for name, value in payload.items() if value is not None}
        signing_key = _new_key() if signature == "foreign-key" else self.key
        return jwt.encode(payload, signing_key, algorithm="RS256", headers={"kid": self.kid})

    def serve_get(self, path: str, body: bytes, *, content_type: str, status: int = 200) -> None:
        """Serve `body` on GET `path` under the provider's own origin until the next `reset()`."""
        with self.lock:
            self.extra_gets[path] = (status, {"Content-Type": content_type}, body)

    def requests_to(self, path: str) -> list[ProviderRequest]:
        with self.lock:
            return [entry for entry in self.requests if entry.path == path]

    def discovery(self) -> dict:
        document = self._own_discovery()
        for key, base_url in self.endpoint_bases.items():
            document[key] = f"{base_url}{ENDPOINT_PATHS[key]}"
        return document

    def _own_discovery(self) -> dict:
        return {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.base_url}/authorize",
            "token_endpoint": f"{self.base_url}/token",
            "userinfo_endpoint": f"{self.base_url}/userinfo",
            "jwks_uri": f"{self.base_url}/jwks",
            "end_session_endpoint": f"{self.base_url}/logout",
            "response_types_supported": ["code"],
            "subject_types_supported": ["public"],
            "id_token_signing_alg_values_supported": self.id_token_algs,
            "scopes_supported": ["openid", "email", "profile"],
            "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
        }

    def jwks(self) -> dict:
        public = RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
        return {"keys": [{**public, "kid": self.kid, "use": "sig", "alg": "RS256"}]}

    def _authorize(self, query: dict[str, str]) -> str:
        code = secrets.token_urlsafe(16)
        with self.lock:
            self.codes[code] = {
                "nonce": query.get("nonce"),
                "claims": dict(self.claims),
                "id_token_claims": self.id_token_claims,
                "userinfo": self.userinfo,
                "jose_header": dict(self.jose_header),
                "signature": self.signature,
            }
        answer = {"code": code, **({"state": query["state"]} if "state" in query else {})}
        separator = "&" if "?" in query["redirect_uri"] else "?"
        return f"{query['redirect_uri']}{separator}{urllib.parse.urlencode(answer)}"

    def _token(self, form: dict[str, str]) -> tuple[int, dict]:
        if form.get("grant_type") == "refresh_token":
            return self._refresh(form)
        return self._exchange_code(form)

    def _exchange_code(self, form: dict[str, str]) -> tuple[int, dict]:
        with self.lock:
            grant = self.codes.pop(form.get("code", ""), None)
        if grant is None:
            return 400, {"error": "invalid_grant"}
        person = grant["claims"]
        now = int(time.time())
        id_claims = grant["id_token_claims"] if grant["id_token_claims"] is not None else person
        id_lifetime = (
            self.token_lifetime if self.id_token_lifetime is None else self.id_token_lifetime
        )
        id_payload = {
            "iss": self.issuer,
            "aud": self.client_id,
            "iat": now,
            "exp": now + id_lifetime,
        }
        id_payload.update(id_claims)
        if grant["nonce"]:
            id_payload["nonce"] = grant["nonce"]
        header = {"kid": self.kid, **grant["jose_header"]}
        if grant["signature"] in ("client-secret", "wrong-secret"):
            secret = self.client_secret if grant["signature"] == "client-secret" else "x" * 40
            header = dict(grant["jose_header"])
            id_token = jwt.encode(id_payload, secret, algorithm="HS256", headers=header)
        else:
            signing_key = _new_key() if grant["signature"] == "foreign-key" else self.key
            id_token = jwt.encode(id_payload, signing_key, algorithm="RS256", headers=header)
        userinfo = grant["userinfo"] if grant["userinfo"] is not None else person
        return 200, self._issue_tokens(userinfo, str(person["sub"]), id_token=id_token)

    def _refresh(self, form: dict[str, str]) -> tuple[int, dict]:
        if form.get("client_id") != self.client_id:
            return 401, {"error": "invalid_client"}
        if self.refresh_outage:
            return self.refresh_outage, {"error": "temporarily_unavailable"}
        with self.lock:
            holder = self.refresh_tokens.pop(form.get("refresh_token", ""), None)
        time.sleep(self.refresh_delay)
        if holder is None:
            return 400, {"error": "invalid_grant"}
        return 200, self._issue_tokens(holder["userinfo"], holder["sub"])

    def _issue_tokens(self, userinfo: dict, sub: str, *, id_token: str | None = None) -> dict:
        """A token response for `userinfo`, kept in `issued`; a refresh has no ID token."""
        access_token = self.issue_access_token(userinfo, claims={"sub": sub})
        refresh_token = secrets.token_urlsafe(24)
        answer = {
            "access_token": access_token,
            "token_type": "Bearer",
            **({"expires_in": self.token_lifetime} if self.sends_expiry else {}),
            **({"refresh_token": refresh_token} if self.sends_refresh_token else {}),
            **({"id_token": id_token} if id_token else {}),
            "scope": "openid email profile",
        }
        with self.lock:
            if self.sends_refresh_token:
                self.refresh_tokens[refresh_token] = {"userinfo": dict(userinfo), "sub": sub}
            self.issued.append(answer)
        return answer

    def refuses_key_fetch(self, user_agent: str) -> bool:
        with self.lock:
            refused = self.jwks_refused_agent
        return bool(refused) and user_agent.startswith(refused)

    def _introspect(self, token: str) -> tuple[int, dict]:
        with self.lock:
            active = token in self.access_tokens
        answer = {"active": active}
        return 200, {**answer, "client_id": self.introspected_client_id} if active else answer

    def _userinfo(self, authorization: str) -> tuple[int, dict]:
        token = authorization.removeprefix("Bearer ").strip()
        with self.lock:
            answer = self.access_tokens.get(token)
        return (200, answer) if answer is not None else (401, {"error": "invalid_token"})


def serve(addresses: Sequence[str] = ()) -> tuple[OidcProvider, Callable[[], None]]:
    """Start a provider on a daemon thread; returns it with its shutdown function.

    It listens on 127.0.0.1 and on each of `addresses` (an IPv6 one included), all on one port.
    """
    port = free_port()
    provider = OidcProvider(base_url=f"http://127.0.0.1:{port}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _record(self) -> ProviderRequest:
            url = urllib.parse.urlsplit(self.path)
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode() if length else ""
            entry = ProviderRequest(
                method=self.command,
                path=url.path,
                query=dict(urllib.parse.parse_qsl(url.query)),
                headers=dict(self.headers.items()),
                form=dict(urllib.parse.parse_qsl(body)),
            )
            with provider.lock:
                provider.requests.append(entry)
            return entry

        def _send_bytes(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send(self, status: int, payload: dict, headers: dict | None = None) -> None:
            encoded = json.dumps(payload).encode()
            self._send_bytes(
                status, encoded, {"Content-Type": "application/json", **(headers or {})}
            )

        def do_GET(self) -> None:
            entry = self._record()
            if entry.path == "/.well-known/openid-configuration" and provider.discovery_outage:
                self._send(provider.discovery_outage, {"error": "temporarily_unavailable"})
            elif entry.path == "/.well-known/openid-configuration":
                self._send(200, provider.discovery())
            elif entry.path == "/jwks" and provider.refuses_key_fetch(
                entry.headers.get("User-Agent", "")
            ):
                self._send(403, {"error": "forbidden"})
            elif entry.path == "/jwks":
                self._send(200, provider.jwks())
            elif entry.path == "/authorize":
                gate = provider.authorize_gate
                if gate is not None:
                    gate.wait(timeout=30)
                self._send(302, {}, {"Location": provider._authorize(entry.query)})
            elif entry.path == "/userinfo":
                self._send(*provider._userinfo(entry.headers.get("Authorization", "")))
            else:
                with provider.lock:
                    extra = provider.extra_gets.get(entry.path)
                if extra is not None:
                    status, headers, body = extra
                    self._send_bytes(status, body, headers)
                else:
                    self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            entry = self._record()
            if entry.path == "/token":
                self._send(*provider._token(entry.form))
            elif entry.path == "/introspect":
                self._send(*provider._introspect(entry.form.get("token", "")))
            else:
                self._send(404, {"error": "not_found"})

    servers = []
    for address in ("127.0.0.1", *addresses):
        server_class = IPv6HTTPServer if ":" in address else ThreadingHTTPServer
        servers.append(server_class((address, port), Handler))
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def shutdown() -> None:
        for server in servers:
            server.shutdown()
            server.server_close()

    return provider, shutdown


_shared: OidcProvider | None = None


def shared_provider() -> OidcProvider:
    """The one provider of this test process, so every module shares one OAuth instance."""
    global _shared
    if _shared is None:
        _shared, _shutdown = serve()
    _shared.reset()
    return _shared


def sso_env(provider: OidcProvider) -> dict[str, str]:
    """Env for an instance that signs in through `provider`; other OAuth settings are runtime."""
    return {
        "OAUTH_CLIENT_ID": provider.client_id,
        "OAUTH_CLIENT_SECRET": provider.client_secret,
        "OPENID_PROVIDER_URL": provider.discovery_url,
        "ENABLE_OAUTH_SIGNUP": "true",
        "ENABLE_OAUTH_TOKEN_EXCHANGE": "true",
        "ENABLE_OAUTH_BACKCHANNEL_LOGOUT": "true",
    }


@dataclass
class SignIn:
    token: str | None  # the session token the callback set, None when the sign-in failed
    error: str | None  # the error the sign-in page was sent to show
    browser: httpx.Client


def browser_for(instance: LaunchedInstance) -> httpx.Client:
    """A cookie-keeping client that stops at every redirect, like a browser we can inspect.

    Like a browser, it names the page's origin on every change it sends, unless a test names
    another. Open WebUI refuses a change that carries its cookies but no origin.
    """
    page = urllib.parse.urlsplit(instance.base_url)
    page_origin = f"{page.scheme}://{page.netloc}"

    def send_from_the_page(request: httpx.Request) -> None:
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            request.headers.setdefault("Origin", page_origin)

    return httpx.Client(
        base_url=instance.base_url,
        follow_redirects=False,
        timeout=60.0,
        event_hooks={"request": [send_from_the_page]},
    )


def sign_in(instance: LaunchedInstance, browser: httpx.Client | None = None) -> SignIn:
    """Press "Continue with SSO": Open WebUI, the provider's authorize, back to the callback."""
    browser = browser or browser_for(instance)
    start = browser.get("/oauth/oidc/login")
    assert start.status_code == 302, f"SSO login did not redirect: {start.status_code} {start.text}"
    approved = browser.get(start.headers["location"])
    assert approved.status_code == 302, f"the provider did not approve: {approved.text}"
    callback = browser.get(approved.headers["location"])
    assert callback.status_code in (302, 307), f"callback answered {callback.status_code}"
    landing = urllib.parse.urlsplit(callback.headers["location"])
    error = dict(urllib.parse.parse_qsl(landing.query)).get("error")
    return SignIn(token=callback.cookies.get("token"), error=error, browser=browser)


def session_user(instance: LaunchedInstance, token: str) -> dict:
    """What `GET /api/v1/auths/` says about the account a session token belongs to."""
    with instance.client(token) as client:
        answer = client.get("/api/v1/auths/")
    answer.raise_for_status()
    return answer.json()


@contextmanager
def oauth_settings(instance: LaunchedInstance, **changes) -> Iterator[None]:
    """Save admin-panel OAuth settings for the block, then put the previous ones back."""
    with instance.client() as admin:
        saved = admin.get(OAUTH_CONFIG_PATH)
        saved.raise_for_status()
        applied = admin.post(OAUTH_CONFIG_PATH, json=changes)
        assert applied.status_code == 200, f"saving OAuth settings failed: {applied.text}"
        try:
            yield
        finally:
            restored = admin.post(OAUTH_CONFIG_PATH, json=saved.json())
            assert restored.status_code == 200, f"restoring OAuth settings failed: {restored.text}"


@contextmanager
def group_named(instance: LaunchedInstance, name: str) -> Iterator[dict]:
    """A group the provider's groups claim can name, deleted again afterwards."""
    with instance.client() as admin:
        created = admin.post("/api/v1/groups/create", json={"name": name, "description": ""})
        assert created.status_code == 200, f"creating group {name} failed: {created.text}"
        try:
            yield created.json()
        finally:
            admin.delete(f"/api/v1/groups/id/{created.json()['id']}/delete")


def group_member_ids(instance: LaunchedInstance, group: dict) -> list[str]:
    with instance.client() as admin:
        exported = admin.get(f"/api/v1/groups/id/{group['id']}/export")
    exported.raise_for_status()
    return exported.json()["user_ids"]


def store_oauth_entry(instance: LaunchedInstance, account_id: str, oauth: dict) -> None:
    """Write the account's `oauth` column as given, the way an older release left it."""
    statement = 'UPDATE "user" SET oauth = :oauth WHERE id = :account'
    write_rows(instance, statement, [{"oauth": json.dumps(oauth), "account": account_id}])


def oauth_entry(instance: LaunchedInstance, email: str) -> dict | None:
    """The `oauth` column of the account with `email`, as the admin's user list shows it."""
    with instance.client() as admin:
        listed = admin.get("/api/v1/users/", params={"query": email})
    listed.raise_for_status()
    matches = [user for user in listed.json()["users"] if user["email"] == email]
    assert len(matches) == 1, f"expected one account for {email}, got {matches}"
    return matches[0]["oauth"]
