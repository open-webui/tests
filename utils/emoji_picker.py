"""The emoji picker, used the way a person does: search it by name and click the emoji.

Each emoji in it is named by its short code ("rocket") since open-webui 2a48bc7ee, and was named
by its codepoint ("1F680") before.
"""

from __future__ import annotations

from playwright.sync_api import Page, expect

from utils.menus import late_menu_entry

SEARCH_PLACEHOLDER = "Search all emojis"


def pick_emoji(page: Page, short_code: str) -> None:
    """Search the open emoji picker for `short_code` and click the emoji of that name."""
    picker = page.get_by_role("dialog", name="Emoji", exact=True)
    search = picker.get_by_placeholder(SEARCH_PLACEHOLDER)
    search.fill(short_code)
    late_menu_entry(
        picker.get_by_role("menu", name="Emoji", exact=True), short_code, exact=True
    ).click()
    expect(picker).to_be_hidden()
