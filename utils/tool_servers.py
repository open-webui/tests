"""Driving tool server connections: Admin Settings > Integrations and the chat's Tools menu."""

from __future__ import annotations

import re

from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from utils.access_control import choose_visibility
from utils.admin_areas import admin_tab
from utils.chat_surface import ChatSurface
from utils.chat_ui import (
    Chat,
    close_menu,
    conversation,
    integration_row,
    open_integrations_menu,
)

INTEGRATIONS = "/settings/admin/integrations"


def connectors_section(settings: Locator) -> Locator:
    """The Tools section of Admin Settings > Integrations, which lists the Connectors."""
    heading = settings.page.get_by_role("heading", name="Tools", exact=True)
    return settings.locator("section").filter(has=heading)


def expect_connectors_loaded(settings: Locator) -> None:
    # the tab shows its sections only once they have all loaded
    expect(connectors_section(settings).get_by_text("Connectors", exact=True)).to_be_visible()


def admin_integrations(page: Page) -> Locator:
    """The Integrations tab already open in `page`, once its sections have loaded."""
    settings = admin_tab(page, "Integrations")
    expect_connectors_loaded(settings)
    return settings


def open_admin_integrations(page: Page) -> Locator:
    """Opens Integrations in a page already in use; a new page opens it with `page_for`."""
    page.goto(INTEGRATIONS)
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    return admin_integrations(page)


def add_connection(page: Page, kind: str) -> Locator:
    """The Add Connection dialog for a `kind` ("OpenAPI" or "MCP") connector, opened from the
    Integrations tab already open in `page`."""
    section = connectors_section(admin_integrations(page))
    section.get_by_role("button", name="Add Connection").click()
    page.get_by_role("menu").get_by_role("menuitem", name=kind, exact=True).click()
    form = connection_form(page, "Add Connection")
    expect(form).to_be_visible()
    expect(
        type_button(form), f"Add Connection > {kind} opened another type"
    ).to_have_accessible_name(CONNECTION_TYPES[kind])
    return form


def open_add_connection(page: Page, kind: str) -> Locator:
    """The Add Connection dialog for a `kind` ("OpenAPI" or "MCP") connector, opened from the
    admin's settings, where Add Connection asks for the kind first."""
    page.goto(INTEGRATIONS)
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    return add_connection(page, kind)


def connection_form(page: Page, heading: str) -> Locator:
    return page.get_by_role("dialog").filter(has=page.get_by_role("heading", name=heading))


CONNECTION_TYPES = {"OpenAPI": re.compile(r"^OpenAPI$"), "MCP": re.compile(r"^MCP\b")}


def choose_type(form: Locator, kind: str) -> None:
    """Set the dialog's Type to `kind` ("OpenAPI" or "MCP"), whichever type it opened with.

    The Type is one button that names the chosen type and flips to the other one when pressed."""
    button = type_button(form)
    expect(button).to_be_visible()
    if not CONNECTION_TYPES[kind].search(button.inner_text().strip()):
        button.click()
    expect(button, f"the dialog's Type did not switch to {kind}").to_have_accessible_name(
        CONNECTION_TYPES[kind]
    )


def type_button(form: Locator) -> Locator:
    any_type = re.compile("|".join(pattern.pattern for pattern in CONNECTION_TYPES.values()))
    return form.get_by_role("button", name=any_type)


def choose_auth(form: Locator, label: str) -> None:
    session = form.page.get_by_role("option", name="Session")
    auth = form.get_by_role("combobox").filter(has=session)
    auth.select_option(label=label)


def verify(form: Locator, label: str = "Verify Connection") -> None:
    form.get_by_role("button", name=label).click()


def open_access_control(page: Page, form: Locator) -> Locator:
    form.get_by_role("button", name="Access", exact=True).click()
    access = page.get_by_role("dialog").filter(has_text="Access List")
    expect(access).to_be_visible()
    return access


def make_public(page: Page, form: Locator) -> None:
    access = open_access_control(page, form)
    choose_visibility(access, "Public")
    expect(access.get_by_text("Accessible to all users")).to_be_visible()
    page.keyboard.press("Escape")
    expect(access).to_have_count(0)


def share_with_group(page: Page, form: Locator, group_name: str) -> None:
    access = open_access_control(page, form)
    access.get_by_role("button", name="Add Access").click()
    picker = page.get_by_role("dialog").filter(has_text="Add Access").last
    picker.get_by_placeholder("Search").fill(group_name)
    picker.get_by_role("button", name=group_name).click()
    picker.get_by_role("button", name="Add", exact=True).click()
    expect(access.get_by_text(group_name)).to_be_visible()
    page.keyboard.press("Escape")
    expect(access).to_have_count(0)


def save(page: Page, form: Locator) -> None:
    form.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_text("Connections saved successfully").last).to_be_visible()


def connection_row(settings: Locator, name: str) -> Locator:
    """The listed connection named `name`: the innermost block holding it and its switch."""
    blocks = settings.locator("div").filter(has_text=name)
    return blocks.filter(has=settings.page.get_by_role("switch")).last


def open_tools_menu(chat: Chat) -> Locator:
    """The chat's Integrations > Tools list, on a freshly loaded chat page.

    A side chat has no address of its own, so it is not loaded anew: it is new already."""
    if not isinstance(chat, ChatSurface):
        chat.goto("/")
    elif not chat.is_side:
        chat.page.goto("/")
    menu = open_integrations_menu(chat)
    menu.get_by_role("menuitem", name=re.compile(r"^Tools")).click()
    expect(menu.get_by_placeholder("Search tools")).to_be_visible()
    return menu


def press_to_sign_in(menu: Locator, server_name: str) -> None:
    """Press a server under Tools that still needs a sign-in, which sends the browser to it."""
    # the row's dimming layer takes the pointer, so press the row the way a person's click lands
    integration_row(menu, server_name, role="menuitem").click()


def pick_tool(chat: Chat, name: str) -> None:
    """Turn on the tool or tool server `name` for the next message of a new chat."""
    menu = open_tools_menu(chat)
    tool = menu.get_by_role("menuitemcheckbox", name=name)
    tool.click()
    expect(tool).to_have_attribute("aria-checked", "true")
    close_menu(chat)


def tool_output(chat: Chat, call_name: str) -> Locator:
    """Open the reply's call of `call_name` and return its Output section."""
    conversation(chat).get_by_text(f"View Result from {call_name}").click()
    return conversation(chat).get_by_text("Output", exact=True).last.locator("..")
