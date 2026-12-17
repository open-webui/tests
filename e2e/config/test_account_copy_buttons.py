"""Copying the token or API key in the account settings also saved the account form, #30955.

Fix commit `bbfa876af` (open-webui/open-webui#30956). The two copy buttons sat inside the account
form without a button type, so a click submitted the form: any unsaved change to the name or
profile was saved with it. They are plain buttons now. Since acc071faeb the page no longer shows
the session token, so Copy API Key is the copy button left.

Discriminates: passes on dev efe63bd34; with bbfa876af reverted each copy click saves the edited
name; saving with the Save button passes on both. On dev 0ef83a734, a build whose Copy API Key
button has no button type turns the copy test red.
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor
from utils.setting_rows import setting_button
from utils.user_menu import open_settings
from utils.user_settings import PROFILE_TAB

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"


@pytest.fixture
def account_owner(admin, make_user, preserve) -> Actor:
    """An admin with API keys enabled, so the account page offers Copy API Key."""
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**current, "ENABLE_API_KEYS": True})
        assert saved.status_code == 200, saved.text
    return make_user(role="admin")


def _account_settings(page: Page) -> Locator:
    open_settings(page)
    page.get_by_role("tab", name=PROFILE_TAB).click()
    return page.get_by_role("dialog")


def _stored_name(owner: Actor) -> str:
    with owner.client() as client:
        return client.get("/api/v1/auths/").json()["name"]


def test_a_copy_button_does_not_save_an_edited_name(page_for, account_owner):
    page = page_for(account_owner)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    settings = _account_settings(page)
    secrets = settings.locator("section").filter(has_text="API keys")
    setting_button(secrets, "Secrets").click()
    # Since d1de80a59 Copy API Key appears only while a newly created key is revealed.
    secrets.get_by_role("button", name="Create new secret key").click()
    expect(secrets.get_by_role("button", name="Copy API Key")).to_be_visible()
    settings.get_by_role("textbox", name="Name").fill(f"Unsaved {uuid.uuid4().hex[:6]}")

    profile_saves = []
    page.on(
        "request",
        lambda request: "/auths/update/profile" in request.url and profile_saves.append(request),
    )
    secrets.get_by_role("button", name="Copy API Key").click()
    page.wait_for_timeout(1000)  # a form submission fires at once when the button type is missing

    assert profile_saves == [], "Copy API Key saved the account form (#30955)"
    assert _stored_name(account_owner) == account_owner.name


# ---------------------------------------------------------------- nearby


def test_the_save_button_still_saves_the_edited_name(page_for, account_owner):
    page = page_for(account_owner)
    settings = _account_settings(page)
    edited = f"Saved {uuid.uuid4().hex[:6]}"
    settings.get_by_role("textbox", name="Name").fill(edited)

    with page.expect_response(lambda response: "/auths/update/profile" in response.url):
        settings.get_by_role("button", name="Save", exact=True).click()

    expect(page.get_by_text("Settings saved successfully!").first).to_be_visible()
    assert _stored_name(account_owner) == edited
