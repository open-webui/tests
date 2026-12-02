"""Driving Admin Settings > Connections: the page, a saved connection's row and its dialogs."""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect


def is_openai_save(response) -> bool:
    return "/openai/config/update" in response.url


def is_ollama_save(response) -> bool:
    return "/ollama/config/update" in response.url


def open_admin_connections(page: Page) -> Locator:
    page.goto("/admin/settings/connections")
    return admin_connections(page)


def admin_connections(page: Page) -> Locator:
    """The Connections page already open in `page`, once it has loaded the connection settings."""
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("heading", name="Connections", exact=True)).to_be_visible()
    expect(settings.get_by_role("button", name="Add Connection", exact=True)).to_be_visible()
    return settings


def ollama_switch(settings: Locator) -> Locator:
    return settings.get_by_role("switch", name="Ollama", exact=True)


def ollama_row(settings: Locator) -> Locator:
    """The Ollama row of the page, which holds its Add Connection button while switched on."""
    page = settings.page
    add = page.get_by_role("button", name="Add Connection")
    switch = page.get_by_role("switch", name="Ollama", exact=True)
    return settings.locator("div").filter(has=switch).filter(has=add).last


def add_connection(settings: Locator, kind: str) -> Locator:
    """Picks `kind` ("OpenAI-Compatible (Chat Completions)", "OpenAI-Compatible (Responses)" or
    "Ollama") from the Add Connection menu and returns the dialog it opens."""
    page = settings.page
    settings.get_by_role("button", name="Add Connection", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name=kind, exact=True).click()
    return connection_dialog(page, "Add Connection")


def connection_address(page: Page, url: str) -> Locator:
    """The address button of the connection saved with `url`, which shows its type badges too."""
    return page.get_by_role("button").filter(has=page.get_by_text(url, exact=True))


def connection_row(settings: Locator, url: str) -> Locator:
    """The row of the connection saved with `url`: its address button, buttons and switch."""
    address = connection_address(settings.page, url)
    expect(address).to_be_visible()
    configure = settings.page.get_by_role("button", name="Configure", exact=True)
    return settings.locator("div").filter(has=address).filter(has=configure).last


def connection_dialog(page: Page, heading: str) -> Locator:
    dialog = page.get_by_role("dialog").filter(has=page.get_by_role("heading", name=heading))
    expect(dialog).to_be_visible()
    return dialog
