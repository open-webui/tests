"""The admin areas that live in the Settings dialog: Users, Groups, Functions and Feedback.

Since dev ca16f2c57 the Admin Panel page is gone. Its areas are tabs of the Settings dialog under
the Admin group, at /settings/admin/<tab>, and the user menu's User Management entry opens Users.
The old /admin/... addresses redirect into the dialog. Evaluations now sit in Analytics, whose
title picks the view: Analytics, Leaderboard or Feedback.
"""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED

USERS = "/settings/admin/users"
GROUPS = "/settings/admin/groups"
FUNCTIONS = "/settings/admin/functions"
ANALYTICS = "/settings/admin/analytics"


def admin_tab(page: Page, name: str, *, dialog: str = "Settings", group: str = "Admin") -> Locator:
    """The panel of the Settings dialog's admin tab `name`, once that tab is the one open; pass
    `dialog` and `group` as the page labels them in a language other than English."""
    settings = page.get_by_role("dialog", name=dialog)
    tab = settings.get_by_role("group", name=group).get_by_role("tab", name=name, exact=True)
    expect(tab).to_have_attribute("aria-selected", "true")
    return settings.locator(f"#{tab.get_attribute('aria-controls')}")


def _open(page: Page, path: str) -> None:
    page.goto(path)
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)


def users(page: Page) -> Locator:
    """The Users tab already open in `page`, once its list shows."""
    settings = admin_tab(page, "Users")
    expect(settings.get_by_role("button", name="Add User", exact=True)).to_be_visible()
    return settings


def open_users(page: Page) -> Locator:
    _open(page, USERS)
    return users(page)


def user_row(settings: Locator, email: str) -> Locator:
    return settings.get_by_role("row").filter(has_text=email)


def choose_user_action(row: Locator, action: str) -> None:
    """Pick `action` (Chats, Preview Access, Edit User, Delete User) from the row's More menu."""
    row.get_by_role("button", name="More", exact=True).click()
    row.page.get_by_role("menu").get_by_role("menuitem", name=action, exact=True).click()


def groups(page: Page) -> Locator:
    """The Groups tab already open in `page`, once its list has loaded."""
    settings = admin_tab(page, "Groups")
    expect(settings.get_by_role("textbox", name="Search Groups")).to_be_visible()
    return settings


def open_groups(page: Page) -> Locator:
    """The Groups tab, once its list has loaded."""
    _open(page, GROUPS)
    settings = groups(page)
    expect(everyone_row(settings)).to_be_visible()
    return settings


def everyone_row(settings: Locator) -> Locator:
    """The Everyone row atop the unsearched group list, which holds the default permissions."""
    return settings.get_by_role("row").filter(has_text="Default permissions")


def group_row(settings: Locator, name: str) -> Locator:
    return settings.get_by_role("row", name=name, exact=True)


def default_permissions(page: Page) -> Locator:
    """The Edit Default Permissions dialog, opened from the Everyone row of the Groups tab already
    open in `page`."""
    row = everyone_row(groups(page))
    expect(row).to_be_visible()
    row.get_by_role("button").click()
    dialog = page.get_by_role("dialog", name="Edit Default Permissions")
    expect(dialog).to_be_visible()
    return dialog


def open_default_permissions(page: Page) -> Locator:
    """The Edit Default Permissions dialog, opened from the Everyone row of Groups."""
    _open(page, GROUPS)
    return default_permissions(page)


def group(page: Page, name: str) -> Locator:
    """The Edit User Group dialog of the group `name`, opened from the Groups tab already open."""
    settings = groups(page)
    settings.get_by_role("textbox", name="Search Groups").fill(name)
    group_row(settings, name).click()
    dialog = page.get_by_role("dialog", name="Edit User Group")
    expect(dialog).to_be_visible()
    return dialog


def open_group(page: Page, name: str) -> Locator:
    """The Edit User Group dialog of the group `name`, opened from its row in Groups."""
    _open(page, GROUPS)
    return group(page, name)


def functions(page: Page) -> Locator:
    """The Functions tab already open in `page`."""
    settings = admin_tab(page, "Functions")
    expect(settings.get_by_role("textbox", name="Search Functions")).to_be_visible()
    return settings


def open_functions(page: Page) -> Locator:
    _open(page, FUNCTIONS)
    return functions(page)


def function_row(settings: Locator, name: str) -> Locator:
    """The row of the function named `name` in the Functions tab."""
    page = settings.page
    rows = settings.locator("div[role='presentation']").filter(
        has=page.get_by_role("button", name="More", exact=True)
    )
    return rows.filter(has=page.get_by_role("button", name=name, exact=True))


def analytics_view(page: Page, view: str) -> Locator:
    """The Analytics tab already open in `page`, switched to `view` (Analytics, Leaderboard or
    Feedback) by its title."""
    settings = admin_tab(page, "Analytics")
    title = settings.get_by_role("heading", level=2).get_by_role("button")
    title.click()
    expect(title).to_have_attribute("aria-expanded", "true")
    page.get_by_role("button", name=view, exact=True).and_(page.locator("[aria-pressed]")).click()
    expect(title).to_have_text(view)
    return settings


def open_analytics_view(page: Page, view: str) -> Locator:
    _open(page, ANALYTICS)
    return analytics_view(page, view)
