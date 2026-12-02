"""Opening the Manage Ollama dialog of one connection, the way an admin does."""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect

from utils.admin_connections import admin_connections, connection_row
from utils.tooltips import tooltip_button

CONNECTIONS = "/admin/settings/connections"


def open_manage_ollama(page: Page, url: str) -> Locator:
    """The Manage dialog of the Ollama connection saved with `url`, opened from a page that
    `page_for(admin, path=CONNECTIONS)` opened."""
    row = connection_row(admin_connections(page), url)
    tooltip_button(row, "Manage").click()
    dialog = page.get_by_role("dialog").filter(has_text="Pull a model from Ollama.com")
    expect(dialog).to_be_visible()
    return dialog
