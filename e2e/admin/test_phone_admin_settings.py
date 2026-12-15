"""Journey: an admin on a phone reaches every admin settings tab, saves one and edits an account.

On a 390 by 844 touch screen the admin settings open in the settings dialog. Its tab strip scrolls
sideways, so each admin tab can be brought onto the screen and tapped, and opens its own panel
within the screen's width. A switch flipped on Features and saved with the Save button on the
screen, and since f2a30994c (#34534) with the Save of the Unsaved changes dialog it opens, is
stored. In the Users tab the row's More menu sits past the screen's edge in a table that
scrolls sideways; scrolled into view, its Edit User opens a dialog that fits the screen and saves.

Discriminates: passes on the ebc6add67 build. In a frontend build of ebc6add67 whose settings tab
strip does not scroll the tabs test goes red at the first admin tab past the screen's edge. In a
backend copy whose admin config update drops `ENABLE_COMMUNITY_SHARING` the saving test goes red,
and in one whose user update drops the name the Edit User test. Retargeted for aae047766, which
merges Images and Videos and puts Code Execution and Pipelines behind a Legacy row, and for
67863f310, which removes the Evaluations tab, for ca16f2c57, which moves Users, Groups and
Functions into the settings dialog and Edit User into the row's More menu, for 0481ad7c2, which
renames Tasks to System Model, and for ac43aee1b, which renames Sub-agents to Subagents; passes on
dev 5168c0b61.
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from utils.admin_areas import USERS, user_row
from utils.admin_areas import users as users_tab
from utils.admin_settings import review_dialog
from utils.phone import PHONE, SCREEN, expect_on_screen, expect_reachable, tap_on_screen

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_TABS = [
    "General",
    "Authentication",
    "Users",
    "Groups",
    "Features",
    "System Model",
    "Interface",
    "Analytics",
    "Database",
    "Connections",
    "Models",
    "Subagents",
    "Integrations",
    "Documents",
    "Web Search",
    "Images & Videos",
    "Audio",
    "Functions",
    "Code Execution",
    "Pipelines",
]
LEGACY_TABS = ("Code Execution", "Pipelines")


FEATURES = "/admin/settings/features"


def admin_settings(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    expect_on_screen(settings.get_by_role("tab", name="Features", selected=True))
    return settings


def expect_within_the_width(element: Locator) -> None:
    expect(element).to_be_visible()
    box = element.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= SCREEN["width"] + 0.5, box


def open_legacy_tabs(settings: Locator) -> None:
    """Code Execution and Pipelines sit behind the Legacy row, which opens on a tap."""
    legacy = settings.get_by_role("button", name="Legacy", exact=True)
    if legacy.get_attribute("aria-expanded") == "false":
        expect_reachable(legacy)
        legacy.tap()
    expect(legacy).to_have_attribute("aria-expanded", "true")


def test_every_admin_tab_can_be_scrolled_onto_the_screen_and_opens_its_panel(page_for, make_user):
    phone = page_for(make_user(role="admin"), path=FEATURES, **PHONE)
    settings = admin_settings(phone)

    for name in ADMIN_TABS:
        if name in LEGACY_TABS:
            open_legacy_tabs(settings)
        # Audio is a personal tab too; the admin's comes after it
        tab = settings.get_by_role("tab", name=name, exact=True).last
        expect_reachable(tab)
        tab.tap()
        expect(tab).to_have_attribute("aria-selected", "true")
        # the panel's name shows only in the breadcrumb above it since dev 54b8e3c06
        breadcrumb = settings.get_by_role("navigation", name="Breadcrumb")
        expect_within_the_width(breadcrumb.locator("xpath=following-sibling::div[1]"))
        expect_on_screen(breadcrumb.locator("[aria-current=page]").get_by_text(name, exact=True))


def test_a_switch_saved_on_a_phone_is_stored(page_for, make_user, admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        sharing = client.get("/api/v1/auths/admin/config").json()["ENABLE_COMMUNITY_SHARING"]
    phone = page_for(make_user(role="admin"), path=FEATURES, **PHONE)
    settings = admin_settings(phone)
    switch = settings.get_by_role("switch", name="Community Sharing")
    expect_reachable(switch)
    switch.tap()
    expect(switch).to_have_attribute("aria-checked", str(not sharing).lower())

    tap_on_screen(settings.get_by_role("button", name="Save", exact=True))
    tap_on_screen(review_dialog(phone).get_by_role("button", name="Save", exact=True))
    expect(phone.get_by_text("Settings saved successfully!").first).to_be_visible()
    with admin.client() as client:
        stored = client.get("/api/v1/auths/admin/config").json()["ENABLE_COMMUNITY_SHARING"]
    assert stored is (not sharing), f"Community Sharing stored as {stored}"


def test_edit_user_is_reached_by_scrolling_the_row_and_saves_from_the_phone(page_for, make_user):
    account = make_user()
    new_name = f"Renamed {uuid.uuid4().hex[:6]}"
    phone = page_for(make_user(role="admin"), path=USERS, **PHONE)
    users = users_tab(phone)
    search = users.get_by_role("textbox", name="Search")
    expect_on_screen(search)
    search.fill(account.email)
    row = user_row(users, account.email)
    expect(row).to_have_count(1)

    more = row.get_by_role("button", name="More", exact=True)
    expect_reachable(more)
    more.tap()
    tap_on_screen(phone.get_by_role("menu").get_by_role("menuitem", name="Edit User", exact=True))
    editing = phone.get_by_role("dialog", name="Edit User")
    expect_within_the_width(editing)
    name = editing.get_by_role("textbox", name="Name")
    expect_reachable(name)
    name.fill(new_name)
    save = editing.get_by_role("button", name="Save")
    expect_reachable(save)
    save.tap()

    expect(editing).to_be_hidden()
    expect(row).to_contain_text(new_name)
    scroll_width = phone.evaluate("document.documentElement.scrollWidth")
    assert scroll_width <= SCREEN["width"], f"the page scrolls sideways ({scroll_width}px wide)"
