"""Journey: approving a native app's sign-in in the browser.

A native app opens a login request and sends the person to `/auth/sessions/<id>`. The page asks
whether the app, by name, may sign in as the person's account, and only once they approve is the
person handed back to the app's loopback callback with a one-time code and the app's state
(072fc59fa4); cancelling leaves the app without a callback. The app trades that code for a session
of the same account. A signed-out visitor signs in first and then gets the same prompt. A request
that was already used or does not exist, a malformed link and a pending account each end on
"Could not complete sign-in" with the reason, and the app gets no callback. Added in 404d27a36 and
6cd0691eb (0.13.1); the server side is integration/auth/test_native_app_sessions.py.

Since dev 4de45d77d2 and the confirmation dialog commits through 329d64b07b, approving the app
needs a recent sign-in. A person who signed in longer ago than the reauthentication window
approves the app by name and then types the password under "Sign in on a new device", which
shows the account's email read-only. A wrong password leaves the app without a callback, and
Cancel there ends the sign-in as Cancel on the first prompt does. A visitor whose SSO provider
sends no sign-in time signs in at the provider from the app's link and only approves the app by
name (e55d2796a7).

Discriminates: on dev f659c0d12, a backend copy whose approval proof skips the role check turns
the pending test red (the pending account reaches the app's callback), and one whose approval
skips the already-approved checks turns the used-request test red (a second visit approves again).
A copy of the f659c0d12 build whose sign-in page ignores where to continue turns the signed-out and
pending tests red (both land on the chat), and one without the link check on the approval page
turns the malformed-link test red; the signed-in and used-request tests pass on that build. On dev
4cbb797ff9, a backend copy whose device approval skips the recent sign-in check turns the
long-ago test red (no password is asked), and one that never approves a sign-in without a
sign-in time directly turns the SSO visitor test red (the app gets no callback).
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import re
import secrets
import uuid
from typing import Iterator

import httpx
import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from e2e.auth.test_confirm_identity import (  # noqa: F401 (fixture)
    INCORRECT_PASSWORD,
    WINDOW,
    account_in_page,
    confirmation_policy,
    expect_error,
    wait_until_stale,
)
from harness.actors import Actor, sign_in
from harness.listener import Listener, text_answer
from harness.mfa import new_address
from harness.oidc_provider import OidcProvider, oauth_settings, shared_provider, sso_env
from harness.plain_http import serve_at_lan_host

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SESSIONS = "/api/v1/auths/sessions"
APP_PAGE = "You can return to the app now"


class NativeApp:
    """An app waiting on its loopback callback with the PKCE pair of one sign-in."""

    def __init__(self, base_url: str, callback: Listener):
        self.base_url = base_url
        self.address = new_address()
        self.name = f"Desktop {uuid.uuid4().hex[:8]}"
        self.callback = f"{callback.base_url}/callback"
        self.received = callback.received
        self.verifier = secrets.token_urlsafe(48)
        self.state = secrets.token_urlsafe(32)
        challenge = hashlib.sha256(self.verifier.encode()).digest()
        opened = self._post(
            "/requests",
            {
                "name": self.name,
                "redirect_uri": self.callback,
                "state": self.state,
                "code_challenge": base64.urlsafe_b64encode(challenge).rstrip(b"=").decode(),
            },
        )
        assert opened.status_code == 200, f"opening the login request failed: {opened.text}"
        self.session_id = opened.json()["session_id"]

    @property
    def approval_page(self) -> str:
        return f"/auth/sessions/{self.session_id}"

    def _post(self, path: str, body: dict) -> httpx.Response:
        return httpx.post(
            f"{self.base_url}{SESSIONS}{path}",
            json=body,
            headers={"X-Forwarded-For": self.address},
            timeout=60.0,
        )

    def code_from(self, page: Page) -> str:
        expect(page.get_by_text(APP_PAGE)).to_be_visible()
        landed = httpx.URL(page.url)
        assert landed.copy_with(query=None) == httpx.URL(self.callback), landed
        assert landed.params["state"] == self.state, "the callback lost the app's state"
        return landed.params["code"]

    def signed_in_account(self, code: str) -> str:
        exchanged = self._post(
            "/exchange",
            {
                "session_id": self.session_id,
                "code": code,
                "code_verifier": self.verifier,
                "redirect_uri": self.callback,
            },
        )
        assert exchanged.status_code == 200, f"the app could not trade its code: {exchanged.text}"
        me = httpx.get(
            f"{self.base_url}/api/v1/auths/",
            headers={"Authorization": f"Bearer {exchanged.json()['token']}"},
            timeout=60.0,
        )
        assert me.status_code == 200, me.text
        return me.json()["id"]


@pytest.fixture
def callback(listener: Listener) -> Iterator[Listener]:
    listener.route("GET", "/callback", text_answer(f"<p>{APP_PAGE}</p>"))
    yield listener


def signed_in(instance, account: Actor) -> Actor:
    """The account with a session from the sign-in form, which carries how the person signed in."""
    return dataclasses.replace(account, token=sign_in(instance, account.email, account.password))


def sign_in_through_the_form(page: Page, account: Actor) -> None:
    expect(page).to_have_url(re.compile(r"/auth\?redirect="))
    page.get_by_label("Email").fill(account.email)
    page.get_by_label("Password", exact=True).fill(account.password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def approve(page: Page, app: NativeApp, account: Actor) -> None:
    """The page names the app and the account it wants, and the person approves it."""
    expect(page.get_by_role("heading", name="Sign in on a new device")).to_be_visible()
    expect(page.get_by_text(f"Allow {app.name} to sign in as {account.email}?")).to_be_visible()
    assert app.received == [], "the app was called back before the person approved it"
    page.get_by_role("button", name="Sign in", exact=True).click()


def expect_refusal(page: Page, reason: str, app: NativeApp | None = None) -> None:
    main = page.get_by_role("main")
    expect(main.get_by_role("heading", name="Could not complete sign-in")).to_be_visible()
    expect_error(main, reason)
    expect(main.get_by_text("Return to the app and sign in again.")).to_be_visible()
    if app is not None:
        assert app.received == [], "the app's callback was called after a refused sign-in"


def test_a_signed_in_person_is_sent_back_to_the_app_signed_in(
    page_for, make_user, e2e_instance, callback
):
    account = make_user()
    app = NativeApp(e2e_instance.base_url, callback)
    page = page_for(signed_in(e2e_instance, account))

    page.goto(app.approval_page)
    approve(page, app, account)

    assert app.signed_in_account(app.code_from(page)) == account.id
    assert len(app.received) == 1


def test_cancelling_the_prompt_leaves_the_app_signed_out(
    page_for, make_user, e2e_instance, callback
):
    account = make_user()
    app = NativeApp(e2e_instance.base_url, callback)
    page = page_for(signed_in(e2e_instance, account))

    page.goto(app.approval_page)
    expect(page.get_by_text(f"Allow {app.name} to sign in as {account.email}?")).to_be_visible()
    page.get_by_role("button", name="Cancel").click()

    expect_refusal(page, "Sign-in canceled.", app)


def test_a_signed_out_visitor_signs_in_first_and_then_continues_to_the_app(
    page, make_user, e2e_instance, callback
):
    account = make_user()
    app = NativeApp(e2e_instance.base_url, callback)

    page.goto(app.approval_page)
    sign_in_through_the_form(page, account)
    approve(page, app, account)

    assert app.signed_in_account(app.code_from(page)) == account.id


def test_a_used_or_unknown_login_request_is_refused(page_for, make_user, e2e_instance, callback):
    account = make_user()
    app = NativeApp(e2e_instance.base_url, callback)
    page = page_for(signed_in(e2e_instance, account))
    page.goto(app.approval_page)
    approve(page, app, account)
    code = app.code_from(page)
    callback.received.clear()

    page.goto(app.approval_page)
    expect_refusal(page, "Login request expired or already authorized.", app)
    app.signed_in_account(code)
    page.goto(app.approval_page)
    expect_refusal(page, "Login request expired or already authorized.", app)

    page.goto(f"/auth/sessions/{uuid.uuid4()}")
    expect_refusal(page, "Login request expired or already authorized.", app)


def test_a_malformed_login_link_is_refused(page_for, make_user, e2e_instance):
    page = page_for(signed_in(e2e_instance, make_user()), path="/auth/sessions/not-a-login-request")

    expect_refusal(page, "Invalid login request.")


def test_a_pending_account_cannot_sign_an_app_in(page, make_user, e2e_instance, callback):
    app = NativeApp(e2e_instance.base_url, callback)

    page.goto(app.approval_page)
    sign_in_through_the_form(page, make_user(role="pending"))

    expect_refusal(page, "Account approval is required.", app)


def confirm_password(page: Page, account: Actor) -> Locator:
    """The new device prompt that asks a stale sign-in for the password; its password field."""
    expect(page.get_by_role("heading", name="Sign in on a new device")).to_be_visible()
    email = page.get_by_label("Email")
    expect(email).to_have_value(account.email)
    expect(email).to_have_attribute("readonly", "")
    return page.get_by_label("Password", exact=True)


def test_a_person_signed_in_long_ago_confirms_the_password_before_the_app_signs_in(
    page_for, make_user, e2e_instance, callback, request
):
    request.getfixturevalue("confirmation_policy")(e2e_instance, REAUTHENTICATION_MAX_AGE=WINDOW)
    account = make_user()
    app = NativeApp(e2e_instance.base_url, callback)
    page = page_for(account)
    wait_until_stale(page)

    page.goto(app.approval_page)
    approve(page, app, account)
    password = confirm_password(page, account)
    password.fill("not-the-password")
    page.get_by_role("button", name="Sign in", exact=True).click()
    expect_error(page.locator("form"), INCORRECT_PASSWORD)
    assert app.received == [], "a wrong password sent the app its callback"
    page.get_by_role("button", name="Cancel").click()
    expect_refusal(page, "Sign-in canceled.", app)

    page.goto(app.approval_page)
    approve(page, app, account)
    confirm_password(page, account).fill(account.password)
    page.get_by_role("button", name="Sign in", exact=True).click()

    assert app.signed_in_account(app.code_from(page)) == account.id
    assert len(app.received) == 1


@pytest.fixture
def idp() -> OidcProvider:
    return shared_provider()


@pytest.fixture
def sso(instance_with, idp):
    launched = instance_with(sso_env(idp))
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    serve_at_lan_host(launched)
    return launched


@pytest.mark.slow
def test_an_sso_visitor_whose_provider_sends_no_sign_in_time_approves_the_app_by_name(
    browser: Browser, sso, idp, callback
):
    app = NativeApp(sso.base_url, callback)
    # a provider that does not say when the person signed in, so nothing counts as recent
    person = idp.sign_in_as(roles=["user"])
    context = browser.new_context(
        base_url=sso.base_url, extra_http_headers={"X-Forwarded-For": new_address()}
    )
    try:
        page = context.new_page()
        with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
            page.goto(f"{app.approval_page}?provider=oidc")
            expect(page.get_by_role("heading", name="Sign in on a new device")).to_be_visible()
        prompt = page.get_by_text(f"Allow {app.name} to sign in as {person['email']}?")
        expect(prompt).to_be_visible()
        expect(page.get_by_label("Password", exact=True)).to_have_count(0)
        assert app.received == [], "the app was called back before the person approved it"
        account_id = account_in_page(page)
        page.get_by_role("button", name="Sign in", exact=True).click()

        assert app.signed_in_account(app.code_from(page)) == account_id
    finally:
        context.close()
