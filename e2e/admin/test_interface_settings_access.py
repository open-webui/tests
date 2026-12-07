"""Journey: the default permission Interface Settings Access decides who sees Interface settings.

The Default permissions dialog of Settings > Groups holds Interface Settings Access. With it off an
account's Settings dialog shows no Interface settings, while an admin's still does. Since dev
3572930d3 those settings sit in Preferences under Theme and Language, with no tab of their own.

Discriminates: passes on dev 30f3f6a8f; in a frontend copy, reading the permission as always
granted for the Interface tab turns the test red (the account still gets the tab). Retargeted for
3572930d3 and passes on dev 149d7289d. Retargeted for the Settings dialog Groups tab (ca16f2c57) and
passes on dev 22fbeabe5.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, Page, expect

from utils.admin_areas import GROUPS, default_permissions
from utils.chat_ui import chat_input
from utils.user_menu import open_settings
from utils.user_settings import PREFERENCES_TAB, interface_settings

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def save_default_permission(page: Page, switch: str, turn_on: bool) -> None:
    dialog = default_permissions(page)
    target = dialog.get_by_role("switch", name=switch)
    if (target.get_attribute("aria-checked") == "true") != turn_on:
        target.click()
    expect(target).to_have_attribute("aria-checked", "true" if turn_on else "false")
    dialog.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Default permissions updated successfully")).to_be_visible()


def preferences_from_chat(page: Page) -> Locator:
    """The Preferences tab, once its Theme choice shows, so a missing setting is really missing."""
    expect(chat_input(page)).to_be_visible()
    open_settings(page)
    expect(page.get_by_role("tab", name=PREFERENCES_TAB, exact=True)).to_be_visible()
    preferences = interface_settings(page)
    expect(preferences.get_by_role("combobox", name="Theme")).to_be_visible()
    return preferences


def open_preferences(page: Page) -> Locator:
    page.goto("/")
    return preferences_from_chat(page)


def chat_bubble_switch(preferences: Locator) -> Locator:
    return preferences.get_by_role("switch", name="Chat Bubble UI", exact=True)


def test_switching_interface_settings_access_off_hides_the_interface_settings_for_accounts_only(
    page_for, admin, make_user, preserve
):
    preserve("permissions")
    admin_page = page_for(admin, path=GROUPS)
    save_default_permission(admin_page, "Interface Settings Access", turn_on=False)

    account_preferences = preferences_from_chat(page_for(make_user()))
    expect(chat_bubble_switch(account_preferences)).to_have_count(0)

    admin_preferences = open_preferences(admin_page)
    expect(chat_bubble_switch(admin_preferences)).to_be_visible()
