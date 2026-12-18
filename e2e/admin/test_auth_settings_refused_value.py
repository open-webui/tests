"""The admin authentication page kept showing a value the server had refused, #30293.

Fix commit `963071768` (open-webui/open-webui#30433). Saving the page posts the admin config,
and the server quietly kept the stored value for a setting it refused, such as a JWT expiration
without a time unit. The page ignored that answer, so the field still read the refused value, as
if it had been saved. Since dev 21f0758916 the setting is Browser Session Max Age, and since
5f256cff68 the server refuses such a value out loud. The page now shows the reason, never
reports the value saved, and shows the stored value once it is opened again.

Discriminates: passes on dev 0ef83a734; in its frontend build patched so the page takes a
refused save as saved, the refused value test goes red (no error, and the field keeps "10" with
no change pending); the accepted value passes on both.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from harness.actors import Actor
from utils.admin_settings import SAVED, save, submit

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

AUTHENTICATION = "/admin/settings/authentication"
MAX_AGE = "Browser Session Max Age"
REFUSED = "Enter a browser session duration such as 30m or 4w"


def _stored_max_age(admin: Actor) -> str:
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config")
    assert config.status_code == 200, config.text
    return config.json()["BROWSER_SESSION_MAX_AGE"]


def _max_age_field(page: Page) -> Locator:
    return page.get_by_role("dialog").get_by_label(MAX_AGE, exact=True)


def test_a_refused_browser_session_max_age_is_reported_and_not_shown_as_saved(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    stored = _stored_max_age(admin)
    assert stored != "10"
    page = page_for(make_user(role="admin"), path=AUTHENTICATION)
    settings = page.get_by_role("dialog")

    _max_age_field(page).fill("10")
    submit(settings)

    expect(page.get_by_text(REFUSED)).to_be_visible()
    expect(page.get_by_text(SAVED)).to_have_count(0)
    assert _stored_max_age(admin) == stored
    page.reload()
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    expect(_max_age_field(page)).to_have_value(stored)


# ---------------------------------------------------------------- nearby


def test_an_accepted_browser_session_max_age_is_saved_and_shown(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    page = page_for(make_user(role="admin"), path=AUTHENTICATION)

    _max_age_field(page).fill("12h")
    save(page.get_by_role("dialog"))

    expect(_max_age_field(page)).to_have_value("12h")
    assert _stored_max_age(admin) == "12h"
