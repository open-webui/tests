"""Journey: with ENABLE_TOOLS, ENABLE_FUNCTIONS and ENABLE_TOOL_SERVERS off, their areas are gone.

Since 0.12.0 each switch also hides its own part of the web client: the workspace loses its Tools
tab and page (since dev da850248d the page keeps its address and shows a permission message; it sent
the admin to the Models page before), the Settings dialog its admin Functions tab, whose address
then opens Preferences, and Admin Settings > Integrations greys out the Connectors of its Tools
section, so no server can be added. One instance has all three off; the shared instance, with all
on, shows each of them. The Functions address test stays red at its address check until
open-webui/open-webui#35728 is fixed (Settings opened from an address rewrites it to /); it passes
with the fix branch fix/settings-address-on-refresh.
integration/tools/test_plugin_switches.py covers what each switch withholds over the API and that
each leaves the other kinds working.

Discriminates: on dev 22fbeabe5 (with the #35728 fix build), with the three flags of `/api/config`
reported as on in a backend copy, every switched-off test fails (the tabs show and the Connectors'
Add Connection is enabled).
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page, expect

from harness.actors import Actor, create_user
from harness.instance import LaunchedInstance
from utils.admin_areas import FUNCTIONS, admin_tab, functions, users
from utils.page_tabs import expect_no_permission
from utils.tool_servers import INTEGRATIONS, connectors_section, expect_connectors_loaded

pytestmark = [
    pytest.mark.journey,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

ADDRESS_LOST = "the address bar lost the open Settings tab (open-webui/open-webui#35728)"
ALL_OFF = {"ENABLE_TOOLS": "false", "ENABLE_FUNCTIONS": "false", "ENABLE_TOOL_SERVERS": "false"}


@pytest.fixture
def plugins_off(instance_with) -> LaunchedInstance:
    return instance_with(ALL_OFF)


@pytest.fixture(params=["on", "off"])
def switched(request, instance, plugins_off) -> tuple[bool, Actor]:
    """(whether the switches are off, a fresh admin of that instance)."""
    off = request.param == "off"
    return off, create_user(plugins_off if off else instance, role="admin")


def _tab(page: Page, name: str):
    return page.get_by_role("link", name=re.compile(rf"^{name}\b"))


def test_the_workspace_shows_tools_only_while_tools_are_on(page_for, switched):
    off, admin = switched
    page = page_for(admin, path="/workspace/models")

    expect(_tab(page, "Models")).to_be_visible()
    if off:
        expect(_tab(page, "Tools")).to_have_count(0)
    else:
        expect(_tab(page, "Tools")).to_be_visible()


def test_the_tools_page_opens_only_while_tools_are_on(page_for, switched):
    off, admin = switched
    page = page_for(admin, path="/workspace/tools")

    if off:
        expect_no_permission(page, "/workspace/tools")
        expect(page.get_by_role("heading", name="Tools", level=1)).to_have_count(0)
    else:
        expect(page).to_have_url(re.compile(r"/workspace/tools$"))
        expect(page.get_by_role("heading", name="Tools", level=1)).to_be_visible()


def _admin_tabs(page: Page):
    return page.get_by_role("dialog", name="Settings").get_by_role("group", name="Admin")


def test_the_admin_settings_show_functions_only_while_functions_are_on(page_for, switched):
    off, admin = switched
    page = page_for(admin, path="/settings/admin/users")
    users(page)

    admin_tabs = _admin_tabs(page)
    expect(admin_tabs.get_by_role("tab", name="Analytics", exact=True)).to_be_visible()
    if off:
        expect(admin_tabs.get_by_role("tab", name="Functions", exact=True)).to_have_count(0)
    else:
        expect(admin_tabs.get_by_role("tab", name="Functions", exact=True)).to_be_visible()


def test_the_functions_page_opens_only_while_functions_are_on(page_for, switched):
    off, admin = switched
    page = page_for(admin, path=FUNCTIONS)

    if off:
        # an address of a tab the admin lacks opens the dialog on its first tab
        personal_tabs = page.get_by_role("dialog", name="Settings").get_by_role(
            "tablist", name="Personal"
        )
        preferences = personal_tabs.get_by_role("tab", name="Preferences", exact=True)
        expect(preferences).to_have_attribute("aria-selected", "true")
        expect(_admin_tabs(page).get_by_role("tab", name="Functions", exact=True)).to_have_count(0)
        expect(page.get_by_role("textbox", name="Search Functions")).to_have_count(0)
        expect(page, ADDRESS_LOST).to_have_url(re.compile(r"/settings/preferences$"))
    else:
        functions(page)
        expect(page, ADDRESS_LOST).to_have_url(re.compile(rf"{FUNCTIONS}$"))


def test_tool_servers_can_be_added_only_while_tool_servers_are_on(page_for, switched):
    off, admin = switched
    page = page_for(admin, path=INTEGRATIONS)
    settings = admin_tab(page, "Integrations")
    expect_connectors_loaded(settings)

    add = connectors_section(settings).get_by_role("button", name="Add Connection")
    if off:
        expect(add).to_be_disabled()
    else:
        expect(add).to_be_enabled()
