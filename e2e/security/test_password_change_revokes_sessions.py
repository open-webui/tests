"""Regression: changing a password left the account's other browsers signed in.

open-webui 0.11.1 fix `21e390561` (#28725): a password change revoked nothing, so every browser
signed in before it kept working until its token expired, four weeks by default. The server now
ends every earlier session and the Settings page signs the acting browser out and sends it to the
sign-in page. Since dev 32476a1ca2 the sessions live in the database, so this needs no Redis and
runs on the shared instance.

Two browsers share one account; the first changes the password under Settings > Account while
the second has a chat open. Without a reload the second says its session expired and shows the
sign-in page, a reload keeps it there, and signing in there with the new password returns to the
chat it had open.

Twin of integration/security/test_password_change_revokes_sessions.py.

Red on dev 929085ab46: the last step. The open chat moves to the home page before the sign-in
page, so signing in lands on a new chat; see e2e/admin/test_user_list.py, where Sign out all
devices does the same. open-webui/open-webui#36705 fixed this for a session that runs out only.
Filed as open-webui/open-webui#36768.

Discriminates: passes on dev bbfa876af, fails with both `revoke_user_tokens` calls removed
from the password routes (the second browser is still signed in after a reload). On dev
929085ab46, a backend copy whose password change keeps the sessions and drops no live connection
turns it red (no notice on the open page). The acting browser reaches the sign-in page even with
the page's own sign-out removed, because its revoked session is refused anyway, so that check is
nearby only.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Page, expect

from utils.chat_ui import chat_input
from utils.setting_rows import setting_button
from utils.user_menu import open_settings

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

NEW_PASSWORD = "N3w-password-after-the-change"
SIGN_IN_URL = re.compile(r"/auth")
SESSION_EXPIRED = "Session expired. Please sign in again."
# the open page hears of the change over its live connection
SESSION_END_TIMEOUT_MS = 15_000


def _change_password_in_settings(page: Page, current: str, new: str) -> None:
    open_settings(page)
    page.get_by_role("tab", name="Profile").click()
    form = page.locator("form").filter(has_text="Change Password")
    setting_button(form, "Change Password").click()
    form.get_by_placeholder("Enter your current password").fill(current)
    form.get_by_placeholder("Enter your new password").fill(new)
    form.get_by_placeholder("Confirm your new password").fill(new)
    form.get_by_role("button", name="Update password").click()


def test_changing_the_password_signs_out_the_other_browser(make_user, page_for):
    account = make_user()
    with account.client() as client:
        settings = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"showChangelog": False}}
        )
        assert settings.status_code == 200, settings.text
        created = client.post(
            "/api/v1/chats/new", json={"chat": {"title": f"Kite lines {uuid.uuid4().hex[:6]}"}}
        )
        assert created.status_code == 200, created.text
    chat_id = created.json()["id"]
    acting = page_for(account)
    other = page_for(account, path=f"/c/{chat_id}")
    expect(chat_input(other)).to_be_visible()

    _change_password_in_settings(acting, account.password, NEW_PASSWORD)
    expect(acting).to_have_url(SIGN_IN_URL)

    expect(other.get_by_text(SESSION_EXPIRED), "the open page was not told").to_be_visible(
        timeout=SESSION_END_TIMEOUT_MS
    )
    expect(other.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    expect(chat_input(other)).to_be_hidden()
    other.reload()
    expect(other).to_have_url(SIGN_IN_URL)
    expect(chat_input(other)).to_be_hidden()

    other.get_by_label("Email").fill(account.email)
    other.get_by_label("Password", exact=True).fill(NEW_PASSWORD)
    other.get_by_role("button", name="Sign in", exact=True).click()
    expect(other, "signing in again left the chat").to_have_url(re.compile(rf"/c/{chat_id}$"))
    expect(chat_input(other)).to_be_visible()
