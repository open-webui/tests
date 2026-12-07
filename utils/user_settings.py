"""The tabs of the account's own Settings dialog, named in one place so a relabel is one repair.

Since dev 3572930d3 General reads Preferences and Account reads Profile, and the Interface settings
have no tab of their own: they sit in Preferences (`general` in a link), under Theme and Language.
"""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect

from utils.model_editor import section

PREFERENCES_TAB = "Preferences"
PROFILE_TAB = "Profile"
INTERFACE_SETTINGS_PATH = "/?settings=general"
PROFILE_PATH = "/?settings=account"


def interface_settings(page: Page) -> Locator:
    """The open Settings tab that holds the Interface settings."""
    return page.locator("#tab-general")


def open_interface_settings(page: Page) -> Locator:
    page.goto(INTERFACE_SETTINGS_PATH)
    return interface_settings(page)


def profile(page: Page) -> Locator:
    """The Profile tab already open in `page`, once it shows the account's name."""
    tab = page.locator("#tab-account")
    expect(tab.get_by_role("textbox", name="Name")).not_to_have_value("")
    return tab


def open_profile(page: Page) -> Locator:
    """The Profile tab, once it shows the account's name."""
    page.goto(PROFILE_PATH)
    return profile(page)


def profile_part(page: Page, title: str) -> Locator:
    """A part of Profile's Advanced section (System Prompt, Advanced Parameters, User Variables),
    opened; they moved there from General and Account in dev 3572930d3."""
    advanced = section(page.locator("#tab-account"), "Advanced")
    return section(advanced, title)
