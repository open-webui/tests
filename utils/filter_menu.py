"""The round Filter button of a list (Admin Settings > Models and the workspace, since e6a8dd052).

Its menu holds one submenu per section (for example Source, Availability, Visibility, Tags), an
entry named by the section and its choice; each submenu lists the choices, All first, as radio
or checkbox items (optionally followed by an item count) whose current one reads checked.
"""

from __future__ import annotations

import re

from playwright.sync_api import Locator, expect


def _open_section(scope: Locator, section: str) -> None:
    page = scope.page
    scope.get_by_role("button", name="Filter", exact=True).click()
    trigger = page.get_by_role("menuitem", name=re.compile(rf"^{re.escape(section)}\b"))
    trigger.click()
    expect(trigger).to_have_attribute("aria-expanded", "true")


def _choice_item(scope: Locator, choice: str) -> Locator:
    page = scope.page
    name = re.compile(rf"^{re.escape(choice)}(?:\s+\d+)?$")
    return page.get_by_role("menuitemradio", name=name).or_(
        page.get_by_role("menuitemcheckbox", name=name)
    )


def _close(scope: Locator) -> None:
    """Both levels stay open after a pick; Escape closes the submenu, then the menu."""
    page = scope.page
    page.keyboard.press("Escape")
    expect(
        page.get_by_role("menuitemradio").or_(page.get_by_role("menuitemcheckbox"))
    ).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def choose_filter(scope: Locator, section: str, choice: str) -> None:
    """Pick `choice` under `section` in the Filter menu inside `scope`."""
    _open_section(scope, section)
    _choice_item(scope, choice).click()
    _close(scope)


def expect_filter(scope: Locator, section: str, choice: str) -> None:
    """The Filter menu inside `scope` has `choice` picked under `section`."""
    _open_section(scope, section)
    picked = _choice_item(scope, choice)
    expect(picked).to_have_attribute("aria-checked", "true")
    _close(scope)
