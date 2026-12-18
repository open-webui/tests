"""Journey: a browser keeps its sign-in in two cookies, renews it and ends it, over HTTP.

A browser sign-in (password, sign-up, LDAP, SSO, token exchange, a second factor, a trusted
proxy header) answers without a token. The session rides on two HttpOnly cookies the page cannot
read: an access cookie for every path that lasts at most the access token lifetime (15 minutes by
default), and a refresh cookie for the sign-in routes only that lasts until the session ends. The
answer is never cached. A script's sign-in, which sends none of a browser's headers, still gets a
short bearer token and no cookies, and its session row expires with that token while browser and
renewable app sessions keep their full lifetimes (c2c188a681, #36738, #36734, v0.14.3).

Renewing from the refresh cookie hands out a new pair. A spent refresh cookie only works again for
the same request within 30 seconds (an answer lost on the way); any other reuse ends the whole
session. Renewals are limited to 30 a minute per signed-in browser session, so one browser hitting
the limit does not block another person or another browser on the same address (df07b1c948, #36697,
#36689, v0.14.2). A renewal must come from the instance's own site. Signing out ends that browser's
session in the database, without Redis, also when only the refresh cookie is left; the account's
other browsers stay signed in. Sign out all devices, a password change, archiving and deleting
the account end every session. A token from before sessions existed is refused. Any change that
carries the session cookie must come from the instance's own site, a sign-in form posted from
another site included; a script with a bearer token is unaffected.

Over HTTPS (a forwarded HTTPS scheme here) a browser session is bound to a key the browser holds:
the sign-in sets no access cookie, the first renewal registers the key with a signed challenge,
and every renewal after that needs a signature by that key. With
`ENABLE_BROWSER_SESSION_BINDING=false`, new HTTPS browser sessions are not bound and renew without
a challenge, while existing bound sessions keep requiring their registered key. With
`WEBUI_AUTH_COOKIE_SECURE` off, the `oauth_session_id` and `mfa_challenge` cookies set during OAuth
and post-MFA completion carry the `Secure` attribute only over forwarded HTTPS (4cbb797ff9, #36728,
v0.14.3).

With `BROWSER_SESSION_IDLE_TIMEOUT` set, the config announces it and a browser session ends once
the person did nothing for that long: an activity report from the page (same site, cookie only)
moves the end, a renewal does not, and a report after the end cannot revive it. Creating an API
key needs a sign-in or an identity confirmation within the confirmation window, bound to that
browser; bad windows are refused, relaxing the policy needs a fresh confirmation, and token
exchange and silent SSO sign-ins never count as fresh. Replacing MFA or regenerating recovery codes
also requires a recent confirmation, and approving a device while `ENABLE_REAUTHENTICATION=false`
keeps the old sign-in timestamp and never marks it fresh. The page's live connection signs in with
the access cookie and takes up a renewal only when the renewal named it, within 30 seconds and
with the same request id, so it lasts through renewals; once its session ends the server drops it
within about 30 seconds. With `ENABLE_BEARER_SESSIONS=false` scripts and apps can no longer sign
in, renew or use the tokens they hold, while browsers and API keys keep working. Changes added on
dev from 32476a1ca2 to 329d64b07b, a17ba0efa2, 7d130ecc86 and 17682e71b5 (v0.14.2).

Discriminates: on dev 0ef83a7345, each of these edits in a backend copy turns its test red:
session cookies without HttpOnly (every sign-in kind), access tokens lasting twice as long (both
script sign-ins), a same-site check that always passes (renewal origin, cookie change, sign-in form
from another site), a replayed refresh cookie that leaves the session open (renewal), dropping the
browser and app check on renewals (the doors test), a sign-out that keeps the session (both
sign-out tests), accepting a token without a session (pre-upgrade), skipping the account-wide
revocation, a password change or archive that keeps the sessions (the latter with the archived
check in token validation dropped) and a delete that keeps the account (one case each), an
activity report that records nothing (idle), ignoring the bearer switch for existing tokens
(browsers only), skipping the browser key's signature check (HTTPS), dropping the 30-second
window, the connection match or the retry's expiry cap (one step each of the connection test),
not keeping the renewed token on the connection or no periodic check of open connections (live
connection), an identity check that never asks (stale session, relaxing), accepting a `0s`
window (bad windows) and counting a token exchange or a silent SSO sign-in as fresh (one step
each). On v0.14.3 (c1314f8247), in a backend copy, each of these edits turns its test red:
dropping the non-renewable expiry cap in `start_session` (both script sign-ins), dropping
`renewable=True` in `create_session` (script sign-in's app session check), reverting
`refresh_browser` throttling from session id to client address (renewal limit), reverting
`secure` to `WEBUI_AUTH_COOKIE_SECURE` alone on `oauth_session_id`, `mfa_challenge` and post-MFA
`oauth_session_id` (each turns the OAuth and MFA cookie test red), removing
`ENABLE_BROWSER_SESSION_BINDING` from `bind_browser` or skipping binding checks for existing rows
when the switch is off (each turns the session-binding switch test red), skipping
`require_recent_auth` in `manage_mfa` (MFA management test) and returning `int(time.time())`
over the existing `auth_time` when `ENABLE_REAUTHENTICATION` is false (relaxing test).
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
import urllib.parse
import uuid
from http.cookies import Morsel, SimpleCookie

import httpx
import jwt
import pytest
import socketio
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from harness import oidc_provider
from harness.actors import create_user
from harness.instance import ADMIN_EMAIL, ADMIN_PASSWORD, WEBUI_SECRET_KEY
from harness.ldap_server import LDAP_CONFIG, save_ldap_settings, serve_directory
from harness.mfa import MFA, Authenticator, add_account, admin_session, new_address, require_mfa
from harness.prepared_data import serving

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SIGN_IN = "/api/v1/auths/signin"
SIGN_UP = "/api/v1/auths/signup"
SIGN_OUT = "/api/v1/auths/signout"
LDAP_SIGN_IN = "/api/v1/auths/ldap"
OWN_SESSION = "/api/v1/auths/"
RENEW = "/api/v1/auths/sessions/refresh/browser"
APP_SESSIONS = "/api/v1/auths/sessions"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
CHATS = "/api/v1/chats"
ACCESS_COOKIE = "token"
REFRESH_COOKIE = "refresh_token"
MFA_CHALLENGE_COOKIE = "mfa_challenge"
OAUTH_SESSION_COOKIE = "oauth_session_id"
AUTH_PATH = "/api/v1/auths"
MFA_PATH = "/api/v1/auths/mfa"
ACCESS_SECONDS = 15 * 60
BROWSER_SESSION_SECONDS = 4 * 7 * 24 * 3600  # Browser Session Max Age's default, four weeks
APP_SESSION_SECONDS = 90 * 24 * 3600  # Session Max Age's default, 90 days
RENEWAL_LIMIT = 30
FOREIGN_SITE = "https://elsewhere.example.com"
NEW_PASSWORD = "a-new-password-456"
EXCHANGE = "/api/v1/auths/oauth/oidc/token/exchange"
ACTIVITY = "/api/v1/auths/sessions/activity"
CONFIRM = "/api/v1/auths/reauth"
API_KEY = "/api/v1/auths/api_key"
EMAIL_HEADER = "X-Forwarded-Email"
IDLE_SECONDS = 6
# a proxy that signs people in by header, ends TLS and asks for strict cookies and an idle limit
PROXY_ENV = {
    "WEBUI_AUTH_TRUSTED_EMAIL_HEADER": EMAIL_HEADER,
    "WEBUI_AUTH_COOKIE_SECURE": "true",
    "WEBUI_AUTH_COOKIE_SAME_SITE": "strict",
    "BROWSER_SESSION_IDLE_TIMEOUT": f"{IDLE_SECONDS}s",
}


class Browser:
    """One browser on an address of its own: it keeps cookies and sends its page's `Origin`."""

    def __init__(
        self,
        instance,
        *,
        origin: str | None = None,
        headers: dict[str, str] | None = None,
        behind_tls: bool = False,
    ):
        self.instance = instance
        self.answers: list[httpx.Response] = []
        hooks = [self.answers.append, self._send_secure_cookies] if behind_tls else []
        self.http = httpx.Client(
            base_url=instance.base_url,
            headers={
                "Origin": origin or instance.base_url,
                "X-Forwarded-For": new_address(),
                **(headers or {}),
            },
            event_hooks={"response": hooks or [self.answers.append]},
            follow_redirects=False,
            timeout=60.0,
        )

    def _send_secure_cookies(self, answer: httpx.Response) -> None:
        # it reaches the instance over HTTPS at a proxy, so its Secure cookies go back too
        for entry in self.http.cookies.jar:
            entry.secure = False

    def cookie(self, name: str) -> str | None:
        return next((entry.value for entry in self.http.cookies.jar if entry.name == name), None)

    def drop(self, name: str) -> None:
        for entry in list(self.http.cookies.jar):
            if entry.name == name:
                self.http.cookies.jar.clear(entry.domain, entry.path, entry.name)

    def account(self) -> httpx.Response:
        return self.http.get(OWN_SESSION)

    def renew(self, request_id: str | None = None, **form) -> httpx.Response:
        return self.http.post(RENEW, json={"request_id": request_id or str(uuid.uuid4()), **form})

    def close(self) -> None:
        self.http.close()


@pytest.fixture
def browsers():
    """`browsers(instance, **options)` opens a `Browser`; all of them close after the test."""
    opened: list[Browser] = []

    def open_browser(instance, **options) -> Browser:
        opened.append(Browser(instance, **options))
        return opened[-1]

    yield open_browser
    for browser in opened:
        browser.close()


def set_cookies(answer: httpx.Response) -> dict[str, Morsel]:
    """The cookies an answer sets, with their attributes, by name."""
    parsed = SimpleCookie()
    for header in answer.headers.get_list("set-cookie"):
        parsed.load(header)
    return dict(parsed)


def signed_in(browser: Browser, account, path: str = SIGN_IN, **form) -> httpx.Response:
    body = form or {"email": account.email, "password": account.password}
    answer = browser.http.post(path, json=body)
    assert answer.status_code == 200, f"the browser sign-in failed: {answer.text}"
    return answer


def status_with_access_cookie(instance, value: str) -> int:
    """What the account page answers a browser holding only this access cookie."""
    with httpx.Client(
        base_url=instance.base_url,
        cookies={ACCESS_COOKIE: value},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    ) as browser:
        return browser.get(OWN_SESSION).status_code


def status_with_bearer(instance, token: str) -> int:
    with instance.client(token) as client:
        return client.get(OWN_SESSION).status_code


def renewal_with_refresh_cookie(instance, value: str, request_id: str | None = None):
    """What a renewal answers a browser holding only this refresh cookie."""
    with httpx.Client(
        base_url=instance.base_url,
        cookies={REFRESH_COOKIE: value},
        headers={"Origin": instance.base_url, "X-Forwarded-For": new_address()},
        timeout=60.0,
    ) as browser:
        return browser.post(RENEW, json={"request_id": request_id or str(uuid.uuid4())})


def claims_of(token: str) -> dict:
    return jwt.decode(token, options={"verify_signature": False})


def assert_session_cookies(
    answer: httpx.Response,
    *,
    secure: bool = False,
    same_site: str = "lax",
    access_seconds: int = ACCESS_SECONDS,
    session_seconds: int = BROWSER_SESSION_SECONDS,
) -> None:
    """Both cookies as the browser receives them: HttpOnly, scoped and as long as they should."""
    cookies = set_cookies(answer)
    assert {ACCESS_COOKIE, REFRESH_COOKIE} <= cookies.keys(), (
        f"the sign-in set {sorted(cookies)}, not both session cookies"
    )
    access, refresh = cookies[ACCESS_COOKIE], cookies[REFRESH_COOKIE]
    for name, cookie, path in ((ACCESS_COOKIE, access, "/"), (REFRESH_COOKIE, refresh, AUTH_PATH)):
        assert cookie["httponly"], f"the page's scripts can read the {name} cookie"
        assert cookie["path"] == path, f"the {name} cookie goes to {cookie['path']!r}"
        assert cookie["samesite"].lower() == same_site, f"{name} is SameSite={cookie['samesite']}"
        assert bool(cookie["secure"]) == secure, f"{name} Secure is {cookie['secure']!r}"
    assert 0 < int(access["max-age"]) <= access_seconds, (
        f"the access cookie lasts {access['max-age']}s, over {access_seconds}s"
    )
    assert abs(int(refresh["max-age"]) - session_seconds) <= 120, (
        f"the refresh cookie lasts {refresh['max-age']}s, the session {session_seconds}s"
    )
    assert "no-store" in answer.headers.get("cache-control", ""), (
        f"the sign-in answer may be cached: {answer.headers.get('cache-control')!r}"
    )
    handed_over = answer.text + answer.headers.get("location", "")
    assert access.value not in handed_over and refresh.value not in handed_over, (
        "the sign-in answer hands the page its session token"
    )


# --------------------------------------------------------------------------- the sign-in


@pytest.fixture
def idp():
    return oidc_provider.shared_provider()


@pytest.fixture
def sso(instance_with, idp):
    return instance_with(oidc_provider.sso_env(idp))


@pytest.fixture
def proxy(instance_with):
    return instance_with(PROXY_ENV)


@pytest.fixture
def mfa_required(sso):
    require_mfa(sso, ENABLE_MFA=True)
    yield
    require_mfa(sso, ENABLE_MFA=False)


@pytest.fixture
def ldap_directory(admin, preserve):
    preserve(LDAP_CONFIG)
    with serve_directory() as directory, admin.client() as client:
        save_ldap_settings(client, directory)
        yield directory


def password_sign_in(request, browsers) -> tuple[Browser, str]:
    instance = request.getfixturevalue("instance")
    account = request.getfixturevalue("make_user")()
    browser = browsers(instance)
    signed_in(browser, account)
    return browser, account.email


def sign_up(request, browsers) -> tuple[Browser, str]:
    instance, admin = request.getfixturevalue("instance"), request.getfixturevalue("admin")
    request.getfixturevalue("preserve")("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        opened = client.post(ADMIN_CONFIG, json={**current, "ENABLE_SIGNUP": True})
    assert opened.status_code == 200, f"opening sign-up failed: {opened.text}"
    email = f"signup-{uuid.uuid4().hex[:12]}@example.com"
    browser = browsers(instance)
    form = {"name": "New Person", "email": email, "password": "signup-password-123"}
    signed_in(browser, None, SIGN_UP, **form)
    return browser, email


def ldap_sign_in(request, browsers) -> tuple[Browser, str]:
    instance = request.getfixturevalue("instance")
    directory = request.getfixturevalue("ldap_directory")
    uid = f"person-{uuid.uuid4().hex[:8]}"
    directory.add_person(uid, "ldap-password-123")
    browser = browsers(instance)
    signed_in(browser, None, LDAP_SIGN_IN, user=uid, password="ldap-password-123")
    return browser, f"{uid}@example.org"


def sso_sign_in(request, browsers) -> tuple[Browser, str]:
    sso, idp = request.getfixturevalue("sso"), request.getfixturevalue("idp")
    person = idp.sign_in_as()
    browser = browsers(sso)
    result = oidc_provider.sign_in(sso, browser.http)
    assert result.token, f"the SSO sign-in failed: {result.error}"
    return browser, person["email"]


def token_exchange(request, browsers) -> tuple[Browser, str]:
    sso, idp = request.getfixturevalue("sso"), request.getfixturevalue("idp")
    person = idp.sign_in_as()
    on_the_web = oidc_provider.sign_in(sso)  # the account exists once it signed in on the web
    on_the_web.browser.close()
    assert on_the_web.token, f"the first SSO sign-in failed: {on_the_web.error}"
    browser = browsers(sso)
    signed_in(browser, None, EXCHANGE, token=idp.issue_access_token(person))
    return browser, person["email"]


def second_factor(request, browsers) -> tuple[Browser, str]:
    sso = request.getfixturevalue("sso")
    request.getfixturevalue("mfa_required")
    email, password, _ = add_account(sso)
    browser = browsers(sso)
    step = signed_in(browser, None, email=email, password=password).json()
    assert step.get("next_step") == "enroll", step
    challenge = {"challenge_token": step["challenge_token"]}
    setup = browser.http.post(f"{MFA}/enroll/start", json=challenge)
    assert setup.status_code == 200, f"starting the authenticator setup failed: {setup.text}"
    code = Authenticator(setup.json()["manual_key"]).code()
    confirmed = browser.http.post(f"{MFA}/enroll/confirm", json={**challenge, "code": code})
    assert confirmed.status_code == 200, f"confirming the authenticator failed: {confirmed.text}"
    return browser, email


def trusted_header(request, browsers) -> tuple[Browser, str]:
    proxy = request.getfixturevalue("proxy")
    email = f"proxied-{uuid.uuid4().hex[:8]}@example.com"
    browser = browsers(proxy, headers={EMAIL_HEADER: email}, behind_tls=True)
    signed_in(browser, None, email="", password="")
    return browser, email


SIGN_IN_KINDS = {
    "password": (password_sign_in, {}),
    "sign-up": (sign_up, {}),
    "ldap": (ldap_sign_in, {}),
    "sso": (sso_sign_in, {}),
    "token-exchange": (token_exchange, {}),
    "second-factor": (second_factor, {}),
    "trusted-header": (trusted_header, {"secure": True, "same_site": "strict"}),
}
ON_AN_INSTANCE_OF_THEIR_OWN = {"sso", "token-exchange", "second-factor", "trusted-header"}


@pytest.mark.parametrize(
    ("sign_in", "cookie_settings"),
    [
        pytest.param(
            *kind,
            id=name,
            marks=[pytest.mark.slow] if name in ON_AN_INSTANCE_OF_THEIR_OWN else [],
        )
        for name, kind in SIGN_IN_KINDS.items()
    ],
)
def test_a_browser_sign_in_keeps_the_session_in_cookies_the_page_cannot_read(
    request, browsers, sign_in, cookie_settings
):
    browser, email = sign_in(request, browsers)

    [signing_in] = [answer for answer in browser.answers if REFRESH_COOKIE in set_cookies(answer)]
    assert_session_cookies(signing_in, **cookie_settings)
    assert "x-webui-session-binding" not in signing_in.headers, "a plain HTTP sign-in got bound"
    me = browser.account()
    assert me.status_code == 200, f"the cookies do not sign the browser in: {me.text}"
    assert me.json()["email"] == email


def _session_rows(instance, token: str) -> dict[str, dict]:
    with instance.client(token) as client:
        listed = client.get(APP_SESSIONS)
    assert listed.status_code == 200, f"listing sessions failed: {listed.text}"
    return {row["id"]: row for row in listed.json()}


def test_a_script_sign_in_gets_a_short_bearer_token_and_no_cookies(instance, make_user, browsers):
    account = make_user()
    now = time.time()

    answer = httpx.post(
        f"{instance.base_url}{SIGN_IN}",
        json={"email": account.email, "password": account.password},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )

    assert answer.status_code == 200, answer.text
    assert not {ACCESS_COOKIE, REFRESH_COOKIE} & set_cookies(answer).keys(), (
        f"a script got session cookies: {answer.headers.get_list('set-cookie')}"
    )
    token = answer.json()["token"]
    assert "refresh_token" not in answer.json(), "a script's password sign-in can renew itself"
    token_claims = claims_of(token)
    assert token_claims["exp"] <= now + ACCESS_SECONDS + 5
    assert answer.json()["expires_at"] == token_claims["exp"]
    assert status_with_bearer(instance, token) == 200

    browser = browsers(instance)
    signed_in(browser, account)
    browser_sid = claims_of(browser.cookie(ACCESS_COOKIE))["sid"]
    opened = httpx.post(
        f"{instance.base_url}{APP_SESSIONS}",
        json={"name": "Desktop"},
        headers={"Authorization": f"Bearer {token}", "X-Forwarded-For": new_address()},
        timeout=60.0,
    )
    assert opened.status_code == 200, f"opening an app session failed: {opened.text}"
    app_sid = opened.json()["session_id"]

    rows = _session_rows(instance, token)
    script_row = rows[token_claims["sid"]]
    assert script_row["expires_at"] == token_claims["exp"], (
        f"a non-browser sign-in stayed active past its token: {script_row['expires_at']}"
    )
    assert abs(rows[browser_sid]["expires_at"] - (now + BROWSER_SESSION_SECONDS)) <= 120, (
        f"the browser session lost its full lifetime: {rows[browser_sid]['expires_at']}"
    )
    assert abs(rows[app_sid]["expires_at"] - (now + APP_SESSION_SECONDS)) <= 120, (
        f"the renewable app session lost its full lifetime: {rows[app_sid]['expires_at']}"
    )


@pytest.mark.slow
def test_a_script_token_exchange_gets_a_short_bearer_token_and_no_cookies(sso, idp):
    now = time.time()
    person = idp.sign_in_as()
    on_the_web = oidc_provider.sign_in(sso)
    on_the_web.browser.close()
    assert on_the_web.token, f"the first SSO sign-in failed: {on_the_web.error}"

    answer = httpx.post(
        f"{sso.base_url}{EXCHANGE}",
        json={"token": idp.issue_access_token(person)},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )

    assert answer.status_code == 200, answer.text
    assert not {ACCESS_COOKIE, REFRESH_COOKIE} & set_cookies(answer).keys()
    token = answer.json()["token"]
    token_claims = claims_of(token)
    assert token_claims["exp"] <= now + ACCESS_SECONDS + 5
    assert oidc_provider.session_user(sso, token)["email"] == person["email"]

    rows = _session_rows(sso, token)
    exchange_row = rows[token_claims["sid"]]
    assert exchange_row["expires_at"] == token_claims["exp"], (
        f"a token exchange stayed active past its token: {exchange_row['expires_at']}"
    )
    web_sid = claims_of(on_the_web.token)["sid"]
    assert abs(rows[web_sid]["expires_at"] - (now + BROWSER_SESSION_SECONDS)) <= 120, (
        f"the SSO browser session lost its full lifetime: {rows[web_sid]['expires_at']}"
    )


# --------------------------------------------------------------------------- renewal


def test_a_renewal_hands_out_new_cookies_and_replaying_a_spent_one_ends_the_session(
    instance, make_user, browsers
):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)
    first_access, first_refresh = browser.cookie(ACCESS_COOKIE), browser.cookie(REFRESH_COOKIE)
    request_id = str(uuid.uuid4())

    renewed = browser.renew(request_id)

    assert renewed.status_code == 200, renewed.text
    assert renewed.json()["expires_at"] <= time.time() + ACCESS_SECONDS + 5, renewed.json()
    assert_session_cookies(renewed)
    access, refresh = browser.cookie(ACCESS_COOKIE), browser.cookie(REFRESH_COOKIE)
    assert (access, refresh) != (first_access, first_refresh), "the renewal kept the old cookies"
    assert browser.account().status_code == 200, "the renewed access cookie is refused"

    retried = renewal_with_refresh_cookie(instance, first_refresh, request_id)
    assert retried.status_code == 200, f"a lost renewal answer is not recoverable: {retried.text}"
    assert set_cookies(retried)[REFRESH_COOKIE].value == refresh, (
        "a retried renewal got another answer than the one it lost"
    )

    replayed = renewal_with_refresh_cookie(instance, first_refresh)
    assert replayed.status_code == 401, f"a spent refresh cookie renewed again: {replayed.text}"
    assert status_with_access_cookie(instance, access) == 401, (
        "the session goes on after its spent refresh cookie was replayed"
    )
    assert renewal_with_refresh_cookie(instance, refresh).status_code == 401


def test_a_renewal_must_come_from_the_instances_own_site(instance, make_user, browsers):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)

    def renewal_with(headers: dict[str, str]) -> int:
        return browser.http.post(
            RENEW, json={"request_id": str(uuid.uuid4())}, headers=headers
        ).status_code

    refused = {
        "no Origin": _without_origin(browser, RENEW, {"request_id": str(uuid.uuid4())}).status_code,
        "another site": renewal_with({"Origin": FOREIGN_SITE}),
        "an opaque origin": renewal_with({"Origin": "null"}),
        "a cross-site fetch": renewal_with({"Sec-Fetch-Site": "cross-site"}),
    }

    assert refused == dict.fromkeys(refused, 403), refused
    renewed = browser.renew()
    assert renewed.status_code == 200, f"a refused renewal spent the cookie: {renewed.text}"
    nothing_to_resume = browsers(instance).renew()
    assert nothing_to_resume.status_code == 200 and nothing_to_resume.json() is None, (
        f"a renewal without a session answered {nothing_to_resume.status_code}: "
        f"{nothing_to_resume.text}"
    )


def _without_origin(browser: Browser, path: str, body: dict) -> httpx.Response:
    """The same request with the browser's cookies but no `Origin`, as a script sends it."""
    headers = {name: value for name, value in browser.http.headers.items() if name != "origin"}
    with httpx.Client(
        base_url=browser.instance.base_url,
        cookies=browser.http.cookies,
        headers=headers,
        timeout=60.0,
    ) as script:
        return script.post(path, json=body)


def test_browser_and_app_refresh_tokens_do_not_open_each_others_door(instance, make_user, browsers):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)
    app_address = new_address()
    with httpx.Client(
        base_url=instance.base_url, headers={"X-Forwarded-For": app_address}, timeout=60.0
    ) as app:
        person = app.post(SIGN_IN, json={"email": account.email, "password": account.password})
        assert person.status_code == 200, person.text
        opened = app.post(
            APP_SESSIONS,
            json={"name": "Desktop"},
            headers={"Authorization": f"Bearer {person.json()['token']}"},
        )
        assert opened.status_code == 200, f"opening an app session failed: {opened.text}"
        app_refresh = opened.json()["refresh_token"]

        browser_refresh_at_app_door = app.post(
            f"{APP_SESSIONS}/refresh", json={"refresh_token": browser.cookie(REFRESH_COOKIE)}
        )
        app_refresh_at_browser_door = renewal_with_refresh_cookie(instance, app_refresh)

        assert browser_refresh_at_app_door.status_code == 401, (
            f"the app route renewed a browser session: {browser_refresh_at_app_door.text}"
        )
        assert app_refresh_at_browser_door.status_code == 401, (
            f"the browser route renewed an app session: {app_refresh_at_browser_door.text}"
        )
        assert browser.renew().status_code == 200
        renewed = app.post(f"{APP_SESSIONS}/refresh", json={"refresh_token": app_refresh})
        assert renewed.status_code == 200, renewed.text


def test_a_browser_hitting_the_renewal_limit_does_not_block_others_on_the_same_address(
    instance, make_user, browsers
):
    shared_address = new_address()
    first_person, second_person = make_user(), make_user()
    limited = browsers(instance, headers={"X-Forwarded-For": shared_address})
    other_person = browsers(instance, headers={"X-Forwarded-For": shared_address})
    other_browser = browsers(instance, headers={"X-Forwarded-For": shared_address})
    signed_in(limited, first_person)
    signed_in(other_person, second_person)
    signed_in(other_browser, first_person)

    for attempt in range(RENEWAL_LIMIT):
        renewed = limited.renew()
        assert renewed.status_code == 200, f"renewal {attempt + 1} failed early: {renewed.text}"

    blocked = limited.renew()
    assert blocked.status_code == 429, f"the browser renewed past its limit: {blocked.text}"
    assert other_person.renew().status_code == 200, (
        "another person on the same address was blocked from renewing"
    )
    assert other_browser.renew().status_code == 200, (
        "another browser of the same account on the same address was blocked from renewing"
    )
    assert limited.account().status_code == 200, "hitting the renewal limit ended the session"


# --------------------------------------------------------------------------- ending sessions


def test_signing_out_ends_that_browsers_session_and_no_other(instance, make_user, browsers):
    account = make_user()
    leaving, staying = browsers(instance), browsers(instance)
    signed_in(leaving, account)
    signed_in(staying, account)
    access, refresh = leaving.cookie(ACCESS_COOKIE), leaving.cookie(REFRESH_COOKIE)

    signed_out = leaving.http.post(SIGN_OUT)

    assert signed_out.status_code == 200, signed_out.text
    cleared = set_cookies(signed_out)
    assert all(int(cleared[name]["max-age"]) == 0 for name in (ACCESS_COOKIE, REFRESH_COOKIE)), (
        f"sign-out left a session cookie: {signed_out.headers.get_list('set-cookie')}"
    )
    assert status_with_access_cookie(instance, access) == 401, "the signed-out cookie still works"
    assert renewal_with_refresh_cookie(instance, refresh).status_code == 401, (
        "the signed-out session still renews"
    )
    assert staying.account().status_code == 200, "signing out one browser signed out another"
    assert staying.renew().status_code == 200


def test_signing_out_with_only_the_refresh_cookie_left_ends_the_session(
    instance, make_user, browsers
):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)
    access, refresh = browser.cookie(ACCESS_COOKIE), browser.cookie(REFRESH_COOKIE)
    browser.drop(ACCESS_COOKIE)  # the 15 minutes of the access cookie ran out

    signed_out = browser.http.post(SIGN_OUT)

    assert signed_out.status_code == 200, signed_out.text
    assert renewal_with_refresh_cookie(instance, refresh).status_code == 401, (
        "a sign-out after the access cookie ran out left the session open"
    )
    assert status_with_access_cookie(instance, access) == 401


def _sign_out_everywhere(admin, account, browser):
    with admin.client() as client:
        return client.post(f"/api/v1/users/{account.id}/sessions/revoke")


def _change_password(admin, account, browser):
    return browser.http.post(
        "/api/v1/auths/update/password",
        json={"password": account.password, "new_password": NEW_PASSWORD},
    )


def _archive(admin, account, browser):
    with admin.client() as client:
        return client.post(f"/api/v1/users/{account.id}/archive")


def _delete(admin, account, browser):
    with admin.client() as client:
        return client.delete(f"/api/v1/users/{account.id}")


ENDINGS = {
    "sign out all devices": _sign_out_everywhere,
    "password change": _change_password,
    "archive": _archive,
    "delete": _delete,
}


@pytest.mark.parametrize("end_every_session", ENDINGS.values(), ids=ENDINGS.keys())
def test_ending_every_session_of_an_account_refuses_its_browser_cookies(
    instance, admin, make_user, browsers, end_every_session
):
    account = make_user()
    acting, other = browsers(instance), browsers(instance)
    signed_in(acting, account)
    signed_in(other, account)
    access, refresh = other.cookie(ACCESS_COOKIE), other.cookie(REFRESH_COOKIE)

    ended = end_every_session(admin, account, acting)

    assert ended.status_code == 200, ended.text
    assert status_with_access_cookie(instance, access) == 401, (
        "the account's other browser is still signed in"
    )
    assert renewal_with_refresh_cookie(instance, refresh).status_code == 401, (
        "the account's other browser can still renew its session"
    )
    assert acting.renew().status_code == 401, "the browser that ended it can still renew"


def test_a_token_from_before_the_upgrade_is_refused(instance, make_user):
    account = make_user()
    script = httpx.post(
        f"{instance.base_url}{SIGN_IN}",
        json={"email": account.email, "password": account.password},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )
    assert script.status_code == 200, script.text
    # the claims a v0.14.1 sign-in signed, which name no session
    claims = {
        key: value for key, value in claims_of(script.json()["token"]).items() if key != "sid"
    }
    claims["exp"] = int(time.time()) + 3600
    old_token = jwt.encode(claims, WEBUI_SECRET_KEY, algorithm="HS256")

    assert status_with_bearer(instance, old_token) == 401, "a pre-upgrade bearer token works"
    assert status_with_access_cookie(instance, old_token) == 401, "a pre-upgrade cookie works"
    assert status_with_bearer(instance, script.json()["token"]) == 200


# --------------------------------------------------------------------------- other sites


def _chat_titles(instance, account) -> set[str]:
    with account.client() as client:
        listed = client.get(f"{CHATS}/")
    assert listed.status_code == 200, listed.text
    return {chat["title"] for chat in listed.json()}


def test_a_change_carrying_the_session_cookie_must_come_from_the_same_site(
    instance, make_user, browsers
):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)
    from_elsewhere = f"from another site {uuid.uuid4().hex[:8]}"
    without_origin = f"without an origin {uuid.uuid4().hex[:8]}"
    from_the_page = f"from the page {uuid.uuid4().hex[:8]}"
    from_a_script = f"from a script {uuid.uuid4().hex[:8]}"

    foreign = browser.http.post(
        f"{CHATS}/new", json={"chat": {"title": from_elsewhere}}, headers={"Origin": FOREIGN_SITE}
    )
    unnamed = _without_origin(browser, f"{CHATS}/new", {"chat": {"title": without_origin}})
    own = browser.http.post(f"{CHATS}/new", json={"chat": {"title": from_the_page}})

    assert (foreign.status_code, unnamed.status_code) == (403, 403), (foreign.text, unnamed.text)
    assert foreign.json()["detail"] == "Invalid request origin."
    assert own.status_code == 200, own.text
    deleted_elsewhere = browser.http.delete(
        f"{CHATS}/{own.json()['id']}", headers={"Origin": FOREIGN_SITE}
    )
    assert deleted_elsewhere.status_code == 403, deleted_elsewhere.text
    reading_elsewhere = browser.http.get(f"{CHATS}/", headers={"Origin": FOREIGN_SITE})
    assert reading_elsewhere.status_code == 200, "a page load from a link elsewhere was refused"
    with account.client() as script:
        by_bearer = script.post(f"{CHATS}/new", json={"chat": {"title": from_a_script}})
    assert by_bearer.status_code == 200, f"a bearer script was refused: {by_bearer.text}"
    assert _chat_titles(instance, account) == {from_the_page, from_a_script}


def test_a_sign_in_form_posted_from_another_site_is_refused(instance, make_user, browsers):
    account = make_user()
    browser = browsers(instance, origin=FOREIGN_SITE)

    refused = browser.http.post(
        SIGN_IN, json={"email": account.email, "password": account.password}
    )

    assert refused.status_code == 403, f"another site signed the browser in: {refused.text}"
    assert not set_cookies(refused), refused.headers.get_list("set-cookie")
    assert browser.account().status_code == 401


# --------------------------------------------------------------------------- HTTPS


def _proof(key: ec.EllipticCurvePrivateKey, challenge: dict, *, register: bool) -> dict:
    der = key.sign(challenge["challenge"].encode(), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    proof = {
        "issued_at": challenge["issued_at"],
        "signature": base64.b64encode(r.to_bytes(32, "big") + s.to_bytes(32, "big")).decode(),
    }
    if register:
        point = key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        proof["public_key"] = base64.b64encode(point).decode()
    return proof


def _challenge(browser: Browser, request_id: str) -> dict:
    asked = browser.renew(request_id)
    assert asked.status_code == 428, f"a bound renewal without a proof answered: {asked.text}"
    return asked.json()["detail"]


def test_an_https_browser_session_renews_only_with_the_key_its_browser_registered(
    instance, make_user, browsers
):
    account = make_user()
    browser = browsers(instance, headers={"X-Forwarded-Proto": "https"}, behind_tls=True)
    held_key, other_key = (
        ec.generate_private_key(ec.SECP256R1()),
        ec.generate_private_key(ec.SECP256R1()),
    )

    answer = signed_in(browser, account)

    assert answer.headers.get("x-webui-session-binding") == "required", answer.headers
    cookies = set_cookies(answer)
    assert int(cookies[ACCESS_COOKIE]["max-age"]) == 0, "a bound sign-in set an access cookie"
    assert cookies[REFRESH_COOKIE]["secure"], "the refresh cookie over HTTPS is not Secure"
    assert int(cookies[REFRESH_COOKIE]["max-age"]) <= 120, "an unregistered session lasts long"
    assert browser.account().status_code == 401

    request_id = str(uuid.uuid4())
    registering = _challenge(browser, request_id)
    assert registering["register"] is True, registering
    registered = browser.renew(request_id, proof=_proof(held_key, registering, register=True))
    assert registered.status_code == 200, f"registering the browser's key failed: {registered.text}"
    assert_session_cookies(registered, secure=True)
    assert browser.account().status_code == 200

    request_id = str(uuid.uuid4())
    challenge = _challenge(browser, request_id)
    assert challenge["register"] is False, challenge
    forged = browser.renew(request_id, proof=_proof(other_key, challenge, register=False))
    assert forged.status_code == 401, f"another key renewed the session: {forged.text}"
    request_id = str(uuid.uuid4())
    challenge = _challenge(browser, request_id)
    renewed = browser.renew(request_id, proof=_proof(held_key, challenge, register=False))
    assert renewed.status_code == 200, f"the registered key cannot renew: {renewed.text}"


def _sso_callback(browser: Browser, *, https: bool) -> httpx.Response:
    start = browser.http.get("/oauth/oidc/login")
    assert start.status_code == 302, f"SSO login did not redirect: {start.status_code} {start.text}"
    approved = browser.http.get(start.headers["location"])
    assert approved.status_code == 302, f"the provider did not approve: {approved.text}"
    callback_url = approved.headers["location"]
    if https:
        callback_url = callback_url.replace("https://", "http://", 1)
    callback = browser.http.get(callback_url)
    assert callback.status_code in (302, 307), f"callback answered {callback.status_code}"
    return callback


@pytest.mark.slow
def test_oauth_and_mfa_cookies_are_marked_secure_only_over_https(sso, idp, browsers):
    for https in (False, True):
        idp.sign_in_as()
        browser = browsers(
            sso,
            headers={"X-Forwarded-Proto": "https"} if https else None,
            behind_tls=https,
        )
        callback = _sso_callback(browser, https=https)
        assert "oauth=1" in callback.headers["location"], callback.headers["location"]
        oauth_cookie = set_cookies(callback)[OAUTH_SESSION_COOKIE]
        assert oauth_cookie["httponly"], "the page's scripts can read oauth_session_id"
        assert bool(oauth_cookie["secure"]) is https, (
            f"oauth_session_id Secure is {oauth_cookie['secure']!r} when https={https}"
        )

    with sso.client() as client:
        before_role = client.get(ADMIN_CONFIG).json()["DEFAULT_USER_ROLE"]
    require_mfa(sso, ENABLE_MFA=True, DEFAULT_USER_ROLE="user")
    try:
        for https in (False, True):
            idp.sign_in_as()
            browser = browsers(
                sso,
                headers={"X-Forwarded-Proto": "https"} if https else None,
                behind_tls=https,
            )
            callback = _sso_callback(browser, https=https)
            assert "mfa=1" in callback.headers["location"], callback.headers["location"]
            challenge_cookie = set_cookies(callback)[MFA_CHALLENGE_COOKIE]
            assert challenge_cookie["httponly"], "the page's scripts can read mfa_challenge"
            assert challenge_cookie["path"] == MFA_PATH, challenge_cookie["path"]
            assert bool(challenge_cookie["secure"]) is https, (
                f"mfa_challenge Secure is {challenge_cookie['secure']!r} when https={https}"
            )

            started = browser.http.post(f"{MFA}/challenge")
            assert started.status_code == 200, f"reading MFA challenge failed: {started.text}"
            challenge = {"challenge_token": started.json()["challenge_token"]}
            setup = browser.http.post(f"{MFA}/enroll/start", json=challenge)
            assert setup.status_code == 200, setup.text
            code = Authenticator(setup.json()["manual_key"]).code()
            confirmed = browser.http.post(f"{MFA}/enroll/confirm", json={**challenge, "code": code})
            assert confirmed.status_code == 200, f"confirming MFA failed: {confirmed.text}"
            oauth_cookie = set_cookies(confirmed)[OAUTH_SESSION_COOKIE]
            assert oauth_cookie["httponly"], "the page's scripts can read oauth_session_id"
            assert bool(oauth_cookie["secure"]) is https, (
                f"post-MFA oauth_session_id Secure is {oauth_cookie['secure']!r} when https={https}"
            )
    finally:
        require_mfa(sso, ENABLE_MFA=False, DEFAULT_USER_ROLE=before_role)


@pytest.mark.slow
def test_switching_off_session_binding_skips_new_sessions_and_keeps_existing_ones_bound(
    tmp_path, browsers
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    email, password = "owner@example.com", "owner-password-123"
    held_key, other_key = (
        ec.generate_private_key(ec.SECP256R1()),
        ec.generate_private_key(ec.SECP256R1()),
    )

    with serving(data_dir) as before:
        before_origin = before.base_url.replace("http://", "https://", 1)
        bound = browsers(
            before,
            origin=before_origin,
            headers={"X-Forwarded-Proto": "https"},
            behind_tls=True,
        )
        answer = signed_in(bound, None, SIGN_UP, name="Owner", email=email, password=password)
        assert answer.headers.get("x-webui-session-binding") == "required", answer.headers
        request_id = str(uuid.uuid4())
        registering = _challenge(bound, request_id)
        registered = bound.renew(request_id, proof=_proof(held_key, registering, register=True))
        assert registered.status_code == 200, registered.text
        assert bound.account().status_code == 200

    with serving(data_dir, {"ENABLE_BROWSER_SESSION_BINDING": "false"}) as after:
        after_origin = after.base_url.replace("http://", "https://", 1)
        earlier = browsers(
            after,
            origin=after_origin,
            headers={"X-Forwarded-Proto": "https"},
            behind_tls=True,
        )
        for entry in bound.http.cookies.jar:
            earlier.http.cookies.jar.set_cookie(entry)
        request_id = str(uuid.uuid4())
        challenge = _challenge(earlier, request_id)
        forged = earlier.renew(request_id, proof=_proof(other_key, challenge, register=False))
        assert forged.status_code == 401, f"another key renewed the bound session: {forged.text}"
        request_id = str(uuid.uuid4())
        challenge = _challenge(earlier, request_id)
        renewed = earlier.renew(request_id, proof=_proof(held_key, challenge, register=False))
        assert renewed.status_code == 200, (
            f"the registered key failed after restart: {renewed.text}"
        )

        fresh = browsers(
            after,
            origin=after_origin,
            headers={"X-Forwarded-Proto": "https"},
            behind_tls=True,
        )
        new_answer = signed_in(fresh, None, email=email, password=password)
        assert "x-webui-session-binding" not in new_answer.headers, (
            "a new HTTPS session was bound with binding switched off"
        )
        assert_session_cookies(new_answer, secure=True)
        assert fresh.account().status_code == 200
        assert fresh.renew().status_code == 200, (
            "a new HTTPS session needed a key challenge with binding switched off"
        )


# --------------------------------------------------------------------------- idle sessions


def _refused_from(instance, access: str, within: float) -> float | None:
    """When the server first refused this access cookie, or None if it lasted `within` seconds."""
    deadline = time.time() + within
    while time.time() < deadline:
        if status_with_access_cookie(instance, access) == 401:
            return time.time()
        time.sleep(0.25)
    return None


@pytest.mark.slow
def test_an_idle_browser_session_ends_unless_the_person_is_active(proxy, browsers):
    with httpx.Client(base_url=proxy.base_url, timeout=60.0) as visitor:
        config = visitor.get("/api/config").json()
    assert config["features"]["browser_session_idle_timeout"] == IDLE_SECONDS, config["features"]
    email = f"idle-{uuid.uuid4().hex[:8]}@example.com"
    browser = browsers(proxy, headers={EMAIL_HEADER: email}, behind_tls=True)
    answer = signed_in(browser, None, email="", password="")
    signed_in_at = time.time()
    assert answer.json()["expires_at"] <= signed_in_at + IDLE_SECONDS + 1, answer.json()

    by_script = browser.http.post(
        ACTIVITY, headers={"Authorization": f"Bearer {browser.cookie(ACCESS_COOKIE)}"}
    )
    from_elsewhere = browser.http.post(ACTIVITY, headers={"Origin": FOREIGN_SITE})
    assert (by_script.status_code, from_elsewhere.status_code) == (403, 403), (
        by_script.text,
        from_elsewhere.text,
    )
    time.sleep(IDLE_SECONDS / 2)  # half the idle time passes before the person clicks
    reported = browser.http.post(ACTIVITY)
    reported_at = time.time()
    assert reported.status_code == 204, f"the activity report was refused: {reported.text}"
    # the page renews its access cookie before it runs out, as it always does
    after_activity = browser.renew()
    assert after_activity.status_code == 200, after_activity.text
    assert after_activity.json()["expires_at"] >= signed_in_at + IDLE_SECONDS + 1, (
        "the person's activity did not move the end of the idle time"
    )
    access = browser.cookie(ACCESS_COOKIE)

    time.sleep(max(0.0, signed_in_at + IDLE_SECONDS + 1 - time.time()))
    assert status_with_access_cookie(proxy, access) == 200, "activity did not keep the session open"
    in_the_background = browser.renew()
    assert in_the_background.status_code == 200, in_the_background.text
    assert in_the_background.json()["expires_at"] <= after_activity.json()["expires_at"], (
        "a renewal without activity moved the end of the idle time"
    )
    ended_at = _refused_from(proxy, browser.cookie(ACCESS_COOKIE), within=IDLE_SECONDS + 5)

    assert ended_at, "requests and renewals without activity kept the session open"
    assert ended_at >= reported_at + IDLE_SECONDS - 1.5, (
        f"the session ended {ended_at - reported_at:.1f}s after the person's last click"
    )
    with httpx.Client(
        base_url=proxy.base_url,
        cookies={ACCESS_COOKIE: access},
        headers={"Origin": proxy.base_url, EMAIL_HEADER: email},
        timeout=60.0,
    ) as late:
        assert late.post(ACTIVITY).status_code == 401, "a late activity report was taken"
    assert status_with_access_cookie(proxy, access) == 401, "a late report revived the session"
    late_renewal = browser.renew()
    assert late_renewal.status_code == 401, f"an idle session renewed: {late_renewal.text}"


# --------------------------------------------------------------------------- the live connection


@pytest.fixture
def tabs():
    """`tabs(instance, access=... | token=..., origin=...)` opens a page's live connection, signed
    in by the access cookie or by a bearer token; all of them close after the test."""
    opened: list[socketio.Client] = []

    def open_tab(
        instance, *, access: str | None = None, token: str | None = None, origin: str | None = None
    ) -> socketio.Client:
        handshake = {"origin": origin or instance.base_url}
        if access:
            handshake["cookie"] = f"{ACCESS_COOKIE}={access}"
        client = socketio.Client(reconnection=False, websocket_extra_options=handshake)
        client.connect(
            instance.base_url,
            socketio_path="/ws/socket.io",
            transports=["websocket"],
            auth={"token": token} if token else None,
            wait_timeout=30,
        )
        opened.append(client)
        return client

    yield open_tab
    for client in opened:
        if client.connected:
            client.disconnect()


def _signed_in_as(tab: socketio.Client) -> str | None:
    """The account the connection is signed in as, as the page asks when it loads."""
    joined = tab.call("user-join", {}, timeout=30)
    return joined["id"] if joined else None


def _takes_up(tab: socketio.Client, request_id: str):
    """What the server answers when the page hands its connection the renewal `request_id`."""
    return tab.call("session:refresh", request_id, timeout=30)


def _dropped_within(tab: socketio.Client, seconds: float) -> bool:
    deadline = time.time() + seconds
    while tab.connected:
        if time.time() > deadline:
            return False
        time.sleep(0.5)
    return True


@pytest.mark.slow
def test_only_the_connection_a_renewal_names_takes_it_up_and_only_for_30_seconds(
    instance, make_user, browsers, tabs
):
    account = make_user()
    browser = browsers(instance)
    signed_in(browser, account)
    this_tab = tabs(instance, access=browser.cookie(ACCESS_COOKIE))
    other_tab = tabs(instance, access=browser.cookie(ACCESS_COOKIE))
    by_token = tabs(instance, token=account.token)
    assert {_signed_in_as(tab) for tab in (this_tab, other_tab, by_token)} == {account.id}

    spent = browser.cookie(REFRESH_COOKIE)
    request_id = str(uuid.uuid4())
    renewed = browser.renew(request_id, socket_id=this_tab.get_sid())

    assert renewed.status_code == 200, renewed.text
    assert _takes_up(other_tab, request_id) is False, "another tab took up this tab's renewal"
    assert _takes_up(this_tab, str(uuid.uuid4())) is False, "a tab took up a renewal it never made"
    assert _takes_up(this_tab, request_id) is True, "the tab that renewed cannot take it up"
    time.sleep(1.5)  # the renewal's answer got lost, and the page retries a moment later
    retried = renewal_with_refresh_cookie(instance, spent, request_id)
    assert retried.status_code == 200, f"a lost renewal answer is not recoverable: {retried.text}"
    assert retried.json()["expires_at"] == renewed.json()["expires_at"], (
        "a retried renewal got another end than the answer it lost"
    )
    request_id = str(uuid.uuid4())
    assert browser.renew(request_id, socket_id=by_token.get_sid()).status_code == 200
    assert _takes_up(by_token, request_id) is False, (
        "a connection signed in with a bearer token took up a browser renewal"
    )
    request_id = str(uuid.uuid4())
    assert browser.renew(request_id, socket_id=this_tab.get_sid()).status_code == 200
    time.sleep(31)
    assert _takes_up(this_tab, request_id) is False, "a tab took up a renewal over 30 seconds old"
    assert _signed_in_as(this_tab) == account.id


# the access token runs out long before the session does, and the session ends within the test
SHORT_LIVED = {"ACCESS_TOKEN_MAX_AGE": "10s", "BROWSER_SESSION_MAX_AGE": "50s"}


@pytest.mark.slow
def test_a_live_connection_lasts_through_renewals_and_closes_once_its_session_ends(
    instance_with, browsers, tabs
):
    launched = instance_with(SHORT_LIVED)
    account = create_user(launched)
    browser = browsers(launched)
    answer = signed_in(browser, account)
    session_end = time.time() + int(set_cookies(answer)[REFRESH_COOKIE]["max-age"])
    renewing = tabs(launched, access=browser.cookie(ACCESS_COOKIE))
    left_behind = tabs(launched, access=browser.cookie(ACCESS_COOKIE))
    assert {_signed_in_as(renewing), _signed_in_as(left_behind)} == {account.id}

    # the page renews before its access runs out and hands each renewal to its connection, past
    # the server's next 30-second check after the first access token ran out
    while time.time() < answer.json()["expires_at"] + 32:
        request_id = str(uuid.uuid4())
        renewed = browser.renew(request_id, socket_id=renewing.get_sid())
        assert renewed.status_code == 200, f"the session did not renew: {renewed.text}"
        assert _takes_up(renewing, request_id) is True
        time.sleep(4)

    assert not left_behind.connected, "a tab whose access ran out was never checked (control)"
    assert renewing.connected, "the server dropped a connection whose page kept renewing"
    assert _signed_in_as(renewing) == account.id
    refresh = browser.cookie(REFRESH_COOKIE)  # the browser itself drops it once the session ends
    time.sleep(max(0.0, session_end - time.time()))
    late = renewal_with_refresh_cookie(launched, refresh)
    assert late.status_code == 401, f"the session renewed past its end: {late.text}"
    assert _dropped_within(renewing, 35), "the connection stayed open after its session ended"


# --------------------------------------------------------------------------- confirming identity


def _admin_sign_in(instance) -> str:
    # a fresh password sign-in, which counts as a recent confirmation of the admin's identity
    answer = httpx.post(
        f"{instance.base_url}{SIGN_IN}",
        json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )
    assert answer.status_code == 200, f"the admin's sign-in failed: {answer.text}"
    return answer.json()["token"]


def _save_admin_settings(instance, token: str, **changes) -> httpx.Response:
    with instance.client(token) as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        return client.post(ADMIN_CONFIG, json={**current.json(), **changes})


@pytest.fixture
def confirmation_policy(instance, preserve):
    """`confirmation_policy(**settings)` saves Authentication settings as a just-signed-in admin;
    the confirmation settings go back first, so restoring the rest asks for nothing."""
    preserve("admin_config")
    with instance.client() as client:
        before = client.get(ADMIN_CONFIG).json()

    def save(**settings) -> httpx.Response:
        return _save_admin_settings(instance, _admin_sign_in(instance), **settings)

    yield save
    restored = save(
        ENABLE_REAUTHENTICATION=before["ENABLE_REAUTHENTICATION"],
        REAUTHENTICATION_MAX_AGE=before["REAUTHENTICATION_MAX_AGE"],
    )
    assert restored.status_code == 200, f"restoring the confirmation policy failed: {restored.text}"


def _wait_until_stale(browser: Browser, within: float = 15.0) -> None:
    deadline = time.time() + within
    while browser.http.get(CONFIRM).status_code != 403:
        assert time.time() < deadline, "the sign-in still counts as recent"
        time.sleep(0.25)


def test_a_stale_browser_session_confirms_its_identity_before_creating_an_api_key(
    instance, make_user, browsers, confirmation_policy
):
    saved = confirmation_policy(ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE="3s")
    assert saved.status_code == 200, saved.text
    account = make_user(role="admin")
    browser = browsers(instance)
    signed_in(browser, account)
    _wait_until_stale(browser)

    stale = browser.http.post(API_KEY)
    assert stale.status_code == 403, f"a stale session created a key: {stale.text}"
    assert stale.json()["detail"] == "reauthentication_required"
    options = browser.http.post(f"{CONFIRM}/options")
    assert options.status_code == 200 and options.json()["password"] is True, options.text
    wrong = browser.http.post(CONFIRM, json={"password": "not-the-password"})
    assert wrong.status_code == 400, f"a wrong password confirmed: {wrong.text}"
    right = browser.http.post(CONFIRM, json={"password": account.password})
    assert right.status_code == 200, right.text

    copied = browser.cookie(ACCESS_COOKIE)
    assert status_with_bearer(instance, copied) == 200
    with instance.client(copied) as elsewhere:
        from_elsewhere = elsewhere.post(API_KEY)
    created = browser.http.post(API_KEY)
    assert from_elsewhere.status_code == 403, (
        f"the confirmation carried over to a copy of the session: {from_elsewhere.text}"
    )
    assert created.status_code == 200, f"the confirmed session cannot create a key: {created.text}"
    key = created.json()["api_key"]
    with instance.client(key) as script:
        assert script.get(f"{CHATS}/").status_code == 200, "the new API key does not work"


def test_bad_confirmation_windows_are_refused(instance, confirmation_policy):
    unreadable = confirmation_policy(REAUTHENTICATION_MAX_AGE="soon")
    zero = confirmation_policy(REAUTHENTICATION_MAX_AGE="0s")

    assert unreadable.status_code == 422, unreadable.text
    assert "5m" in unreadable.json()["detail"], unreadable.json()
    assert zero.status_code == 422, zero.text
    with instance.client() as client:
        assert client.get(ADMIN_CONFIG).json()["REAUTHENTICATION_MAX_AGE"] not in ("soon", "0s")


def _approve_device_session(instance, browser: Browser) -> str:
    """Open a PKCE login request, approve it in `browser` and return the app's access token."""
    verifier = secrets.token_urlsafe(48)
    state = secrets.token_urlsafe(32)
    callback = f"http://127.0.0.1:{40000 + secrets.randbelow(20000)}/callback"
    code_challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(
        b"="
    )
    with httpx.Client(
        base_url=instance.base_url, headers={"X-Forwarded-For": new_address()}, timeout=60.0
    ) as app:
        opened = app.post(
            f"{APP_SESSIONS}/requests",
            json={
                "name": "Desktop",
                "redirect_uri": callback,
                "state": state,
                "code_challenge": code_challenge.decode(),
            },
        )
        assert opened.status_code == 200, f"opening device request failed: {opened.text}"
        session_id = opened.json()["session_id"]
        approved = browser.http.post(
            f"{APP_SESSIONS}/{session_id}/authorize", params={"confirm": "true"}
        )
        assert approved.status_code == 200, f"approving device request failed: {approved.text}"
        query = dict(
            urllib.parse.parse_qsl(urllib.parse.urlsplit(approved.json()["redirect_uri"]).query)
        )
        exchanged = app.post(
            f"{APP_SESSIONS}/exchange",
            json={
                "session_id": session_id,
                "code": query["code"],
                "code_verifier": verifier,
                "redirect_uri": callback,
            },
        )
        assert exchanged.status_code == 200, f"exchanging device code failed: {exchanged.text}"
        return exchanged.json()["token"]


def test_relaxing_the_confirmation_policy_needs_a_fresh_confirmation(
    instance, make_user, browsers, confirmation_policy
):
    saved = confirmation_policy(ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE="3s")
    assert saved.status_code == 200, saved.text
    admin = make_user(role="admin")
    relaxing, signed_in_earlier = browsers(instance), browsers(instance)
    signed_in(signed_in_earlier, admin)
    original_auth_time = claims_of(signed_in_earlier.cookie(ACCESS_COOKIE))["auth_time"]
    signed_in(relaxing, admin)
    _wait_until_stale(relaxing)

    def switch_off() -> httpx.Response:
        current = relaxing.http.get(ADMIN_CONFIG).json()
        return relaxing.http.post(ADMIN_CONFIG, json={**current, "ENABLE_REAUTHENTICATION": False})

    refused = switch_off()
    assert refused.status_code == 403, f"a stale session relaxed the policy: {refused.text}"
    confirmed = relaxing.http.post(CONFIRM, json={"password": admin.password})
    assert confirmed.status_code == 200, confirmed.text
    switched = switch_off()
    assert switched.status_code == 200, switched.text
    assert switched.json()["ENABLE_REAUTHENTICATION"] is False

    unasked = signed_in_earlier.http.post(API_KEY)
    assert unasked.status_code == 200, f"with confirmation off a key was refused: {unasked.text}"
    assert signed_in_earlier.http.get(CONFIRM).status_code == 200

    # approving a device while confirmation is off must not stamp the old sign-in as fresh
    device_token = _approve_device_session(instance, signed_in_earlier)
    assert claims_of(device_token)["auth_time"] == original_auth_time, (
        "approving a device with confirmation off refreshed the sign-in timestamp"
    )
    restored = confirmation_policy(ENABLE_REAUTHENTICATION=True, REAUTHENTICATION_MAX_AGE="3s")
    assert restored.status_code == 200, restored.text
    with instance.client(device_token) as device:
        device_check = device.get(CONFIRM)
    assert device_check.status_code == 403, (
        f"a device approved while confirmation was off counted as fresh: {device_check.text}"
    )
    assert device_check.json()["detail"] == "reauthentication_required"
    assert signed_in_earlier.http.get(CONFIRM).status_code == 403


@pytest.mark.slow
def test_managing_mfa_needs_a_recent_confirmation(sso, browsers, mfa_required):
    with sso.client() as client:
        before_age = client.get(ADMIN_CONFIG).json()["REAUTHENTICATION_MAX_AGE"]
    try:
        saved = _save_admin_settings(sso, sso.admin_token, REAUTHENTICATION_MAX_AGE="3s")
        assert saved.status_code == 200, saved.text
        email, password, _ = add_account(sso)
        browser = browsers(sso)
        step = signed_in(browser, None, email=email, password=password).json()
        assert step.get("next_step") == "enroll", step
        challenge = {"challenge_token": step["challenge_token"]}
        setup = browser.http.post(f"{MFA}/enroll/start", json=challenge)
        assert setup.status_code == 200, setup.text
        authenticator = Authenticator(setup.json()["manual_key"])
        confirmed = browser.http.post(
            f"{MFA}/enroll/confirm", json={**challenge, "code": authenticator.code()}
        )
        assert confirmed.status_code == 200, confirmed.text
        _wait_until_stale(browser)

        # draw both codes before reauthenticating so the 3s window cannot expire while waiting
        code = authenticator.code()
        fresh_code = authenticator.code()
        replace_stale = browser.http.post(f"{MFA}/replace", json={"code": code})
        codes_stale = browser.http.post(f"{MFA}/recovery/codes", json={"code": code})
        assert replace_stale.status_code == 403, replace_stale.text
        assert replace_stale.json()["detail"] == "reauthentication_required"
        assert codes_stale.status_code == 403, codes_stale.text
        assert codes_stale.json()["detail"] == "reauthentication_required"

        reauth = browser.http.post(
            CONFIRM, json={"password": password, "authenticator_token": code}
        )
        assert reauth.status_code == 200, f"confirming identity with MFA failed: {reauth.text}"
        replace_fresh = browser.http.post(f"{MFA}/replace", json={"code": fresh_code})
        assert replace_fresh.status_code == 200, (
            f"replacing MFA after confirmation failed: {replace_fresh.text}"
        )
        assert replace_fresh.json()["next_step"] == "enroll", replace_fresh.json()
        assert replace_fresh.json()["challenge_token"], replace_fresh.json()
    finally:
        sso.admin_token = admin_session(sso, {})
        restored = _save_admin_settings(sso, sso.admin_token, REAUTHENTICATION_MAX_AGE=before_age)
        assert restored.status_code == 200, (
            f"restoring REAUTHENTICATION_MAX_AGE failed: {restored.text}"
        )


@pytest.mark.slow
def test_token_exchange_and_silent_sso_sign_ins_never_count_as_recent(sso, idp, browsers):
    def recent_after(sign_in) -> int:
        browser = browsers(sso)
        sign_in(browser)
        return browser.http.get(CONFIRM).status_code

    def confirmed_at_the_provider(browser: Browser) -> None:
        idp.sign_in_as(auth_time=int(time.time()))
        assert oidc_provider.sign_in(sso, browser.http).token

    def silently(browser: Browser) -> None:
        idp.sign_in_as()
        assert oidc_provider.sign_in(sso, browser.http).token

    def by_exchange(browser: Browser) -> None:
        person = idp.sign_in_as()
        on_the_web = oidc_provider.sign_in(sso)
        on_the_web.browser.close()
        signed_in(browser, None, EXCHANGE, token=idp.issue_access_token(person))

    assert recent_after(confirmed_at_the_provider) == 200, (
        "a sign-in the provider just confirmed does not count as recent"
    )
    assert recent_after(silently) == 403, "a silent SSO sign-in counts as recent"
    assert recent_after(by_exchange) == 403, "a token exchange counts as recent"


# --------------------------------------------------------------------------- browsers only


def _features(backend) -> dict:
    with httpx.Client(base_url=backend.base_url, timeout=60.0) as visitor:
        return visitor.get("/api/config").json()["features"]


def _script_sign_in(backend, email: str, password: str) -> httpx.Response:
    return httpx.post(
        f"{backend.base_url}{SIGN_IN}",
        json={"email": email, "password": password},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )


@pytest.mark.slow
def test_switching_off_bearer_sessions_leaves_browsers_and_api_keys_signed_in(tmp_path, browsers):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    email, password = "owner@example.com", "owner-password-123"
    with serving(data_dir, {"ENABLE_API_KEYS": "true"}) as before:
        assert _features(before)["auth_sessions"] is True
        page = browsers(before)
        signed_in(page, None, SIGN_UP, name="Owner", email=email, password=password)
        key = page.http.post(API_KEY)
        assert key.status_code == 200, f"creating an API key failed: {key.text}"
        script = _script_sign_in(before, email, password)
        assert script.status_code == 200, script.text
        app = httpx.post(
            f"{before.base_url}{APP_SESSIONS}",
            json={"name": "Desktop"},
            headers={
                "Authorization": f"Bearer {script.json()['token']}",
                "X-Forwarded-For": new_address(),
            },
            timeout=60.0,
        )
        assert app.status_code == 200, f"opening an app session failed: {app.text}"

    with serving(data_dir, {"ENABLE_API_KEYS": "true", "ENABLE_BEARER_SESSIONS": "false"}) as after:
        assert _features(after)["auth_sessions"] is False
        refused = _script_sign_in(after, email, password)
        assert refused.status_code == 403, f"a script signed in: {refused.text}"
        assert refused.json()["detail"] == "Bearer sessions are disabled."
        assert status_with_bearer(after, script.json()["token"]) == 401, (
            "a script's token from before the switch still works"
        )
        assert status_with_bearer(after, app.json()["token"]) == 401, (
            "an app's token from before the switch still works"
        )
        with httpx.Client(base_url=after.base_url, timeout=60.0) as desktop:
            renewal = desktop.post(
                f"{APP_SESSIONS}/refresh", json={"refresh_token": app.json()["refresh_token"]}
            )
            asked = desktop.post(
                f"{APP_SESSIONS}/requests",
                json={
                    "name": "Desktop",
                    "redirect_uri": "http://127.0.0.1:53682/callback",
                    "state": "s" * 32,
                    "code_challenge": "c" * 43,
                },
            )
        assert renewal.status_code == 403, f"an app renewed its session: {renewal.text}"
        assert asked.status_code == 403, f"an app could ask for a new session: {asked.text}"

        earlier = browsers(after)
        for entry in page.http.cookies.jar:
            earlier.http.cookies.jar.set_cookie(entry)
        assert earlier.account().status_code == 200, "the browser signed in before was signed out"
        assert earlier.renew().status_code == 200, "the browser signed in before cannot renew"
        browser = browsers(after)
        signed_in(browser, None, email=email, password=password)
        assert browser.account().status_code == 200, "a browser cannot sign in"
        assert status_with_bearer(after, browser.cookie(ACCESS_COOKIE)) == 401, (
            "the browser's access cookie works as a bearer token"
        )
        with httpx.Client(
            base_url=after.base_url,
            headers={"Authorization": f"Bearer {key.json()['api_key']}"},
            timeout=60.0,
        ) as with_key:
            assert with_key.get(f"{CHATS}/").status_code == 200, "the API key stopped working"
