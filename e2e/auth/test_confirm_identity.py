"""Journey: the "Confirm your identity" dialog before an API key or a looser confirmation policy.

Since dev 4de45d77d2 creating an API key, an admin rotating another account's key and changing
the confirmation policy in Admin Settings > Authentication all need a sign-in or a confirmation
from within the reauthentication window (5m by default). A browser that signed in longer ago gets
the dialog (746d6223ed and the follow-ups through 329d64b07b). A password account types its
current password, an LDAP account its username and password, and an SSO account confirms in a
popup at its provider, which is asked for a fresh sign-in. A wrong password or a provider that
sends no sign-in time leaves the dialog open with an error and creates nothing, and Cancel creates
nothing. Once confirmed, the key shows and works, and within the window nothing asks again. With
"Require reauthentication" switched off nothing asks at all. The HTTP side is in
integration/auth/test_browser_sessions.py; approving a native app's sign-in after a stale sign-in
is in test_native_app_sign_in.py.

The SSO test is red on dev 4cbb797ff9 at its last step (#36755, fix #36758): after a try at the
provider failed, the dialog says "Please try again", but pressing "Continue with SSO" again opens
a popup that only says "Confirmation expired. Please try again." and never reaches the provider.

Discriminates: on dev 4cbb797ff9 with build 929085ab46, each of these edits in a backend copy
turns its test red: a key route that never asks (the password test, no dialog shows), a
confirmation route that skips the password check (the password and LDAP tests, a wrong password
shows no error), a settings route that never asks before a policy change (the admin test, no
dialog on Save) and a provider confirmation that ignores the sign-in time (the SSO test, the
popup without one confirms).
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Callable, Iterator

import httpx
import pytest
from playwright.sync_api import Browser, Locator, Page, Response, expect

from harness.actors import Actor
from harness.instance import ADMIN_EMAIL, ADMIN_PASSWORD, LaunchedInstance
from harness.ldap_server import LDAP_CONFIG, save_ldap_settings, serve_directory
from harness.mfa import new_address
from harness.oidc_provider import OidcProvider, oauth_settings, shared_provider, sso_env
from harness.plain_http import serve_at_lan_host
from utils import admin_areas
from utils.admin_areas import USERS, choose_user_action, user_row
from utils.admin_settings import SAVED, submit
from utils.chat_ui import chat_input
from utils.setting_rows import setting_button
from utils.user_settings import PROFILE_PATH, profile

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
CONFIRM = "/api/v1/auths/reauth"
PERMISSIONS = "/api/v1/users/default/permissions"
API_KEY = "/api/v1/auths/api_key"
AUTHENTICATION = "/settings/admin/authentication"
AUTH_PAGE = re.compile(r"/auth(\?|$)")
INCORRECT_PASSWORD = "The password provided is incorrect. Please check for typos and try again."
# short enough to wait out in a test, long enough for a confirmation to reach the action it is for
WINDOW = "3s"
# an SSO confirmation reaches the page only at its next check, a second or two later
SSO_WINDOW = "8s"


def _fresh_admin_token(instance: LaunchedInstance) -> str:
    # a password sign-in just now, which the confirmation policy accepts as recent
    answer = httpx.post(
        f"{instance.base_url}/api/v1/auths/signin",
        json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        headers={"X-Forwarded-For": new_address()},
        timeout=60.0,
    )
    assert answer.status_code == 200, f"the admin's sign-in failed: {answer.text}"
    return answer.json()["token"]


def _save_admin_settings(instance: LaunchedInstance, **changes) -> dict:
    with instance.client(_fresh_admin_token(instance)) as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), **changes})
    assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"
    return saved.json()


@pytest.fixture
def confirmation_policy(preserve) -> Iterator[Callable[..., dict]]:
    """`confirmation_policy(instance, **settings)` saves Authentication settings as a just-signed-in
    admin. The confirmation settings go back first, so restoring the rest asks for nothing."""
    before: list[tuple[LaunchedInstance, dict]] = []

    def save(instance: LaunchedInstance, **settings) -> dict:
        if not any(known is instance for known, _ in before):
            preserve("admin_config", on=instance)
            with instance.client() as client:
                before.append((instance, client.get(ADMIN_CONFIG).json()))
        return _save_admin_settings(instance, **settings)

    yield save
    for instance, config in before:
        _save_admin_settings(
            instance,
            ENABLE_REAUTHENTICATION=config["ENABLE_REAUTHENTICATION"],
            REAUTHENTICATION_MAX_AGE=config["REAUTHENTICATION_MAX_AGE"],
        )


def wait_until_stale(page: Page, within_s: float = 20.0) -> None:
    """Wait until the page's sign-in no longer counts as recent, as after a long time open."""
    deadline = time.monotonic() + within_s
    while _status_in_page(page, CONFIRM) != 403:
        assert time.monotonic() < deadline, "the page's sign-in still counts as recent"
        page.wait_for_timeout(250)


def _status_in_page(page: Page, path: str) -> int:
    return page.evaluate("(path) => fetch(path, {cache: 'no-store'}).then((r) => r.status)", path)


def account_in_page(page: Page) -> str:
    """The id of the account the page is signed in as."""
    return page.evaluate("() => fetch('/api/v1/auths/').then((r) => r.json()).then((me) => me.id)")


def confirm_dialog(page: Page) -> Locator:
    return page.get_by_role("dialog", name="Confirm your identity")


def expect_error(container: Locator, text: str) -> None:
    """The error shows visibly and reaches the container's live region."""
    expect(container.locator("[aria-live]")).to_have_text(text)
    expect(
        container.get_by_text(text, exact=True).and_(container.page.locator(":not([aria-live])"))
    ).to_be_visible()


def api_keys(page: Page) -> Locator:
    """The API keys section of Settings > Profile, opened to show the key."""
    section = profile(page).locator("section").filter(has_text="API keys")
    setting_button(section, "Secrets").click()
    return section


def stored_key_hint(account: Actor) -> str | None:
    """The masked key the server holds for the account, as the account settings show it."""
    with account.client() as client:
        answer = client.get(API_KEY)
    if answer.status_code == 404:
        return None
    assert answer.status_code == 200, answer.text
    return answer.json()["api_key"]


def key_hint_in_page(page: Page) -> str:
    """The masked key the server holds for the account the page is signed in as."""
    return page.evaluate(
        f"() => fetch('{API_KEY}').then((r) => r.json()).then((key) => key.api_key)"
    )


def hint_of(key: str) -> str:
    return f"{key[:3]}…{key[-4:]}"


def key_works(base_url: str, key: str) -> bool:
    answer = httpx.get(
        f"{base_url}/api/models", headers={"Authorization": f"Bearer {key}"}, timeout=60.0
    )
    return answer.status_code == 200


def shown_key(field: Locator, instead_of: str = "") -> str:
    """The full key the field shows, once it shows one other than `instead_of`."""
    expect(field).to_have_value(re.compile(rf"^(?!{re.escape(instead_of)}$)sk-[0-9a-f]{{8,}}$"))
    return field.input_value()


def test_a_stale_sign_in_confirms_the_password_before_an_api_key_is_created(
    e2e_instance, make_user, page_for, confirmation_policy
):
    confirmation_policy(e2e_instance, ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE=WINDOW)
    account = make_user(role="admin")
    page = page_for(account, path=PROFILE_PATH)
    keys = api_keys(page)
    create = keys.get_by_role("button", name="Create new secret key")
    wait_until_stale(page)

    create.click()
    dialog = confirm_dialog(page)
    password = dialog.get_by_placeholder("Enter your current password")
    password.fill("not-the-password")
    dialog.get_by_role("button", name="Create new key").click()
    expect_error(dialog, INCORRECT_PASSWORD)
    expect(password).to_have_value("")
    assert stored_key_hint(account) is None, "a wrong password created a key"

    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog).to_be_hidden()
    expect(create).to_be_visible()
    assert stored_key_hint(account) is None, "a cancelled confirmation created a key"

    create.click()
    expect(dialog.locator("[aria-live]")).to_have_text("")
    expect(dialog.get_by_text(INCORRECT_PASSWORD)).to_have_count(0)
    password.fill(account.password)
    dialog.get_by_role("button", name="Create new key").click()
    expect(dialog).to_be_hidden()
    expect(page.get_by_text("API Key created.")).to_be_visible()
    key = shown_key(keys.get_by_role("textbox"))
    assert key_works(account.base_url, key), "the new key does not work"
    assert stored_key_hint(account) == hint_of(key)

    # within the window, the confirmation covers the next key too
    confirmation_policy(e2e_instance, REAUTHENTICATION_MAX_AGE="5m")
    keys.get_by_role("button", name="More").last.click()
    page.get_by_role("menuitem", name="Create new key").click()
    replacement = shown_key(keys.get_by_role("textbox"), instead_of=key)
    expect(dialog).to_have_count(0)
    assert key_works(account.base_url, replacement), "the replacement key does not work"
    assert not key_works(account.base_url, key), "the replaced key still works"


def allow_api_keys_by_default(instance: LaunchedInstance, preserve) -> None:
    preserve("permissions")
    with instance.client() as client:
        permissions = client.get(PERMISSIONS).json()
        permissions["features"]["api_keys"] = True
        saved = client.post(PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text


def test_an_admin_confirms_before_rotating_a_key_and_before_changing_the_policy(
    e2e_instance, make_user, page_for, confirmation_policy, preserve
):
    confirmation_policy(e2e_instance, ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE=WINDOW)
    allow_api_keys_by_default(e2e_instance, preserve)
    member = make_user()
    signed_in_earlier = make_user(role="admin")
    earlier = page_for(signed_in_earlier, path=PROFILE_PATH)
    admin = make_user(role="admin")
    page = page_for(admin, path=USERS)
    users = admin_areas.users(page)
    users.get_by_role("textbox", name="Search").fill(member.email)
    choose_user_action(user_row(users, member.email), "Edit User")
    editing = page.get_by_role("dialog", name="Edit User")
    wait_until_stale(page)

    editing.get_by_role("button", name="Rotate", exact=True).click()
    rotating = page.get_by_role("dialog").filter(has_text="Rotate API Key?")
    rotating.get_by_role("button", name="Rotate", exact=True).click()
    dialog = confirm_dialog(page)
    dialog.get_by_placeholder("Enter your current password").fill(admin.password)
    dialog.get_by_role("button", name="Create new key").click()
    expect(dialog).to_be_hidden()
    key = shown_key(editing.get_by_placeholder("API Key"))
    assert key_works(member.base_url, key), "the rotated key does not work"
    assert stored_key_hint(member) == hint_of(key), "the rotated key is not the member's"

    page.goto(AUTHENTICATION)
    settings = admin_areas.admin_tab(page, "Authentication")
    window = settings.get_by_label("Reauthentication window")
    expect(window).to_have_value(WINDOW)
    wait_until_stale(page)
    window.fill("4s")
    submit(settings)
    dialog.get_by_placeholder("Enter your current password").fill(admin.password)
    dialog.get_by_role("button", name="Save", exact=True).click()
    expect(dialog).to_be_hidden()
    expect(page.get_by_text(SAVED).first).to_be_visible()
    with e2e_instance.client() as client:
        assert client.get(ADMIN_CONFIG).json()["REAUTHENTICATION_MAX_AGE"] == "4s"

    wait_until_stale(page)
    settings.get_by_role("switch", name="Require reauthentication").click()
    submit(settings)
    dialog.get_by_placeholder("Enter your current password").fill(admin.password)
    dialog.get_by_role("button", name="Save", exact=True).click()
    expect(dialog).to_be_hidden()
    expect(window).to_be_hidden()
    with e2e_instance.client() as client:
        assert client.get(ADMIN_CONFIG).json()["ENABLE_REAUTHENTICATION"] is False

    # the other admin signed in before all this, and creates a key without being asked
    keys = api_keys(earlier)
    keys.get_by_role("button", name="Create new secret key").click()
    expect(earlier.get_by_text("API Key created.")).to_be_visible()
    expect(confirm_dialog(earlier)).to_have_count(0)
    key = shown_key(keys.get_by_role("textbox"))
    assert key_works(signed_in_earlier.base_url, key), "the key made without asking does not work"


@pytest.fixture
def directory(e2e_instance, preserve):
    preserve(LDAP_CONFIG)
    with serve_directory() as served, e2e_instance.client() as client:
        save_ldap_settings(client, served)
        yield served


def test_an_ldap_account_confirms_with_its_directory_username_and_password(
    e2e_instance, directory, page, confirmation_policy
):
    confirmation_policy(e2e_instance, ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE=WINDOW)
    username = f"confirm-{uuid.uuid4().hex[:8]}"
    directory.add_person(username, "directory-pass-1", cn="Directory Person")
    page.context.set_extra_http_headers({"X-Forwarded-For": new_address()})
    page.goto("/auth")
    page.get_by_label("Username").fill(username)
    page.get_by_label("Password", exact=True).fill("directory-pass-1")
    page.get_by_role("button", name="Authenticate").click()
    expect(page).not_to_have_url(AUTH_PAGE)
    account_id = account_in_page(page)
    with e2e_instance.client() as client:
        promoted = client.post(f"/api/v1/users/{account_id}/update", json={"role": "admin"})
    assert promoted.status_code == 200, promoted.text
    page.goto(PROFILE_PATH)
    keys = api_keys(page)
    wait_until_stale(page)

    keys.get_by_role("button", name="Create new secret key").click()
    dialog = confirm_dialog(page)
    dialog.get_by_label("Username").fill(username)
    dialog.get_by_label("Password", exact=True).fill("not-the-password")
    dialog.get_by_role("button", name="Create new key").click()
    live = dialog.locator("[aria-live]")
    expect(live).not_to_have_text("")
    expect(
        dialog.get_by_text(live.inner_text(), exact=True).and_(page.locator(":not([aria-live])"))
    ).to_be_visible()
    expect(page.get_by_text("API Key created.")).to_have_count(0)

    dialog.get_by_label("Username").fill(username)
    dialog.get_by_label("Password", exact=True).fill("directory-pass-1")
    dialog.get_by_role("button", name="Create new key").click()
    expect(dialog).to_be_hidden()
    key = shown_key(keys.get_by_role("textbox"))
    assert key_works(e2e_instance.base_url, key), "the LDAP account's key does not work"
    assert key_hint_in_page(page) == hint_of(key)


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


def _confirm_at_the_provider(page: Page, dialog: Locator, idp: OidcProvider, person: dict | None):
    """Press "Continue with SSO" and let the provider answer for `person` with a sign-in time from
    after the popup opened, or with no sign-in time when `person` is None; the popup."""
    gate = threading.Event()
    idp.authorize_gate = gate
    asked = len(idp.requests_to("/authorize"))
    refused: list[Response] = []

    def note_refusal(response: Response) -> None:
        if "/oauth/" in response.url and response.url.endswith("/reauth") and not response.ok:
            refused.append(response)

    page.context.on("response", note_refusal)
    try:
        # the popup counts as opened once its first page loads, after the provider answered
        with page.expect_popup() as opened:
            dialog.get_by_role("button", name="Continue with SSO").click()
            deadline = time.monotonic() + 30
            while len(idp.requests_to("/authorize")) == asked:
                assert not refused, f"the popup did not go to the provider: {refused[0].text()}"
                assert time.monotonic() < deadline, "the popup never reached the provider"
                page.wait_for_timeout(100)
            if person is not None:
                idp.sign_in_as(**person, auth_time=int(time.time()))
            gate.set()
    finally:
        gate.set()
        idp.authorize_gate = None
        page.context.remove_listener("response", note_refusal)
    authorize = idp.requests_to("/authorize")[-1].query
    assert authorize.get("prompt") == "login" and authorize.get("max_age") == "0", (
        f"the provider was not asked for a fresh sign-in: {authorize}"
    )
    return opened.value


@pytest.mark.slow
def test_an_sso_account_confirms_at_its_provider_in_a_popup(
    browser: Browser, sso, idp, confirmation_policy
):
    confirmation_policy(sso, ENABLE_API_KEYS=True, REAUTHENTICATION_MAX_AGE=SSO_WINDOW)
    suffix = uuid.uuid4().hex[:8]
    person = {
        "sub": f"confirm-{suffix}",
        "email": f"confirm-{suffix}@example.com",
        "name": f"Confirm {suffix}",
        "roles": ["admin"],
    }
    idp.sign_in_as(**person)
    context = browser.new_context(
        base_url=sso.base_url, extra_http_headers={"X-Forwarded-For": new_address()}
    )
    try:
        page = context.new_page()
        with oauth_settings(sso, ENABLE_OAUTH_ROLE_MANAGEMENT=True):
            page.goto("/auth")
            page.get_by_role("button", name="Continue with SSO").click()
            expect(chat_input(page)).to_be_visible()
        page.goto(PROFILE_PATH)
        keys = api_keys(page)
        wait_until_stale(page)

        keys.get_by_role("button", name="Create new secret key").click()
        dialog = confirm_dialog(page)
        popup = _confirm_at_the_provider(page, dialog, idp, person)
        expect(popup.get_by_text("Identity confirmed. You can close this window.")).to_be_visible()
        expect(dialog).to_be_hidden()
        key = shown_key(keys.get_by_role("textbox"))
        assert key_works(sso.base_url, key), "the SSO account's key does not work"
        assert key_hint_in_page(page) == hint_of(key)
        popup.close()

        wait_until_stale(page)
        keys.get_by_role("button", name="More").last.click()
        page.get_by_role("menuitem", name="Create new key").click()
        popup = _confirm_at_the_provider(page, dialog, idp, None)
        expect(popup.get_by_text("The provider did not confirm a fresh sign-in.")).to_be_visible()
        popup.close()
        expect_error(dialog, "Could not confirm your identity. Please try again.")
        assert key_hint_in_page(page) == hint_of(key), "an unconfirmed try replaced the key"

        # the dialog asks to try again, and the next try at the provider confirms
        popup = _confirm_at_the_provider(page, dialog, idp, person)
        expect(popup.get_by_text("Identity confirmed. You can close this window.")).to_be_visible()
        expect(dialog).to_be_hidden()
        replacement = shown_key(keys.get_by_role("textbox"), instead_of=key)
        assert key_works(sso.base_url, replacement), "the replacement key does not work"
        assert key_hint_in_page(page) == hint_of(replacement)
    finally:
        context.close()
