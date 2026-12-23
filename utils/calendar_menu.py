"""The calendar page's Calendars menu, behind the filter circle in the header: one checked item per
calendar shows or hides its events, Edit opens a calendar to rename or recolour it, and New
calendar makes one. Since dev bf182c104 it replaces the sidebar that listed the calendars.
"""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect


def open_calendars_menu(page: Page) -> Locator:
    """Open the Calendars menu and return it."""
    page.get_by_role("button", name="Calendars", exact=True).click()
    menu = page.get_by_role("menu").filter(has=page.get_by_role("menuitem", name="New calendar"))
    expect(menu).to_be_visible()
    return menu


def calendar_item(menu: Locator, name: str) -> Locator:
    """The menu item that shows or hides the named calendar."""
    return menu.get_by_role("menuitemcheckbox", name=name, exact=True)


def close_menu(page: Page, menu: Locator) -> None:
    page.keyboard.press("Escape")
    expect(menu).to_be_hidden()


def pick_calendar_color(dialog: Locator, color: str) -> None:
    """Pick one of the preset colours in the calendar dialog's Color radio group."""
    choice = dialog.get_by_role("radiogroup", name="Color").get_by_role(
        "radio", name=color, exact=True
    )
    choice.click()
    expect(choice).to_have_attribute("aria-checked", "true")


def make_calendar(page: Page, name: str, color: str | None = None) -> None:
    """Make a calendar from the menu and check that the menu lists it, shown."""
    open_calendars_menu(page).get_by_role("menuitem", name="New calendar").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_placeholder("Calendar name").fill(name)
    if color:
        pick_calendar_color(dialog, color)
    dialog.get_by_role("button", name="Create", exact=True).click()
    expect(dialog).to_be_hidden()
    menu = open_calendars_menu(page)
    expect(calendar_item(menu, name)).to_have_attribute("aria-checked", "true")
    close_menu(page, menu)


def toggle_calendar(page: Page, name: str, shown: bool) -> None:
    """Click the named calendar in the menu and check that it now reads shown or hidden."""
    menu = open_calendars_menu(page)
    calendar_item(menu, name).click()
    expect(calendar_item(menu, name)).to_have_attribute("aria-checked", str(shown).lower())
    close_menu(page, menu)


def open_calendar_editor(page: Page, name: str) -> Locator:
    """Open the named calendar from the menu's Edit list and return its dialog."""
    open_calendars_menu(page).get_by_role("menuitem", name="Edit", exact=True).hover()
    page.get_by_role("menu").get_by_role("menuitem", name=name, exact=True).click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_placeholder("Calendar name")).to_have_value(name)
    return dialog
