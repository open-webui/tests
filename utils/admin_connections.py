"""Driving Admin Settings > Connections: the page, a saved connection's row and its dialogs."""

from __future__ import annotations

from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED

CONNECTIONS = "/admin/settings/connections"


def is_openai_save(response) -> bool:
    return "/openai/config/update" in response.url


def is_ollama_save(response) -> bool:
    return "/ollama/config/update" in response.url


def open_admin_connections(page: Page) -> Locator:
    """Opens the Connections page in a page already in use; a new page opens it with `page_for`."""
    page.goto(CONNECTIONS)
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    return admin_connections(page)


def admin_connections(page: Page) -> Locator:
    """The Connections page already open in `page`, once it has loaded the connection settings."""
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("heading", name="Connections", exact=True)).to_be_visible()
    expect(settings.get_by_role("button", name="Add Connection", exact=True)).to_be_visible()
    return settings


def api_switch(settings: Locator, name: str) -> Locator:
    """The "OpenAI-Compatible" or "Ollama" switch for all such connections, under Advanced."""
    advanced = settings.get_by_role("button", name="Advanced", exact=True)
    if advanced.get_attribute("aria-expanded") == "false":
        advanced.click()
    expect(advanced).to_have_attribute("aria-expanded", "true")
    return settings.get_by_role("switch", name=name, exact=True)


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


def model_id_field(dialog: Locator) -> Locator:
    """The Model IDs allowlist combobox under Advanced in Add/Edit Connection."""
    return dialog.get_by_role("combobox", name="Add model", exact=True)


def model_id_suggestions(dialog: Locator) -> Locator:
    """The suggestion listbox for `dialog`'s Model IDs combobox."""
    listbox_id = model_id_field(dialog).get_attribute("aria-controls")
    assert listbox_id, "Model IDs combobox has no aria-controls"
    return dialog.page.locator(f'[id="{listbox_id}"]')


def add_model_id(dialog: Locator, model_id: str) -> None:
    """Type `model_id` into the Model IDs combobox and add it with Enter."""
    field = model_id_field(dialog)
    field.fill(model_id)
    field.press("Enter")
    expect(dialog.get_by_role("button", name=model_id, exact=True)).to_be_visible()
