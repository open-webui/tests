"""The Note Menu of the open note's editor, the "..." button in its header, opened by its name.

Since dev d54a5e3bc the menu's Access entry opens Access Control, in place of the Access button the
header had; only an owner or an admin allowed to share notes gets it. `note_access_entry` opens the
menu and names that entry, and `open_note_access` opens Access Control through it.
"""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect


def open_note_menu(page: Page) -> Locator:
    page.get_by_role("main").get_by_role("button", name="Note Menu", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Download")).to_be_visible()
    return menu


def note_access_entry(page: Page) -> Locator:
    return open_note_menu(page).get_by_role("menuitem", name="Access", exact=True)


def open_note_access(page: Page) -> Locator:
    """Access Control of the open note, opened from its Note Menu."""
    note_access_entry(page).click()
    panel = page.get_by_role("dialog").filter(has_text="Access Control")
    expect(panel).to_be_visible()
    return panel
