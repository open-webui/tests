"""Driving the Manage Ollama dialog the way an admin does: opening it, pulling and the model list.

The same dialog opens from a connection's Manage button (Admin > Settings > Connections) and from
Manage on Admin > Settings > Models, where it is titled Manage Models."""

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
    dialog = page.get_by_role("dialog", name="Manage Ollama", exact=True)
    expect(pull_field(dialog)).to_be_visible()
    return dialog


def pull_field(dialog: Locator) -> Locator:
    return dialog.get_by_role("textbox", name="Pull a model from Ollama.com", exact=True)


def pull(dialog: Locator, tag: str, typed: str | None = None) -> None:
    """Pulls `tag`, typed into the pull field as `typed` (a pasted `ollama pull ...`) if given."""
    pull_field(dialog).fill(typed or tag)
    dialog.get_by_role("button", name=f'Pull "{tag}" from Ollama.com', exact=True).click()


def download_row(dialog: Locator, label: str) -> Locator:
    """The Downloading entry headed `label` (a tag, or `Updating "<tag>"`) with its percentage and
    its Stop button."""
    page = dialog.page
    heading = page.get_by_text(label, exact=True)
    stop = page.get_by_role("button", name="Stop", exact=True)
    return dialog.locator("div").filter(has=heading).filter(has=stop).last


def listed_model(dialog: Locator, name: str) -> Locator:
    """The entry of the model `name` in the dialog's list of the server's models."""
    return dialog.get_by_role("button").filter(has=dialog.page.get_by_text(name, exact=True))
