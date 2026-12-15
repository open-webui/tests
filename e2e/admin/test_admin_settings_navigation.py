"""Journey: the settings dialog groups an admin's tabs under System, AI and Capabilities.

An admin opens Settings from the chat and finds, in the tab list named Admin, the admin tabs in
three named groups, in this order, since dev 3572930d3: System (General, Authentication, Users,
Groups, Features, System Model, Interface, Analytics, Database), AI (Connections, Models,
Subagents) and Capabilities (Integrations, Documents, Web Search, Images & Videos, Audio,
Functions, then Code Execution and Pipelines behind a Legacy row that opens on a click, since dev
aae047766). Users, Groups and Functions joined the groups when the admin pages moved into Settings
(dev ca16f2c57), Tasks became System Model in dev 0481ad7c2 and Sub-agents became Subagents in dev
ac43aee1b. A person without the admin role
gets no Admin section and none of its tabs. Since dev 7ed2cb56a (open-webui/open-webui#33064) the
personal and the admin tabs sit apart, Personal and Admin. Since dev 5b7e1255c
(open-webui/open-webui#35436) the Admin section is a group holding one tab list per heading, each
named by its heading, and the legacy tabs a list of their own named by the Legacy row.

An admin area keeps its address: opened from a link, a bookmark or an old /admin/... address it
shows /settings/admin/<tab> (or the group or function it opened), a refresh keeps it open there,
a tab switch moves the address along and Back or closing Settings returns to the chat. On dev
22fbeabe5 the chat's tab view rewrote the address to / once it finished loading under a Settings
opened that way, so a refresh dropped back to the plain chat (open-webui/open-webui#35728).
Leaving an admin settings tab with unsaved edits (0.14.0) asks to discard changes; cancelling
stays on the tab with the edit intact, confirming discards it and navigates cleanly, and saving
clears the dirty state so switching tabs does not prompt.

Discriminates: in a frontend build with the group map back to the earlier grouping (Interface,
Audio and Images under an Experience heading, Integrations and Documents among the system tabs),
the admin test goes red on the headings and their order. Retargeted for ac43aee1b and passes on
dev 5168c0b61. The address tests fail on dev 22fbeabe5 (the address reads / after the load) and
pass with the #35728 fix. The unsaved-changes guard test passes on dev c4588285f.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.plugins import installed_function
from utils import admin_areas
from utils.admin_settings import save
from utils.chat_ui import chat_input
from utils.user_menu import open_settings

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
WATERMARK_PLACEHOLDER = "Enter a watermark for the response. Leave empty for none."

ADMIN_NAVIGATION = [
    "System",
    "General",
    "Authentication",
    "Users",
    "Groups",
    "Features",
    "System Model",
    "Interface",
    "Analytics",
    "Database",
    "AI",
    "Connections",
    "Models",
    "Subagents",
    "Capabilities",
    "Integrations",
    "Documents",
    "Web Search",
    "Images & Videos",
    "Audio",
    "Functions",
    "Legacy",
]
LEGACY_TABS = ["Code Execution", "Pipelines"]
ADMIN_TAB_LISTS = {
    "System": [
        "General",
        "Authentication",
        "Users",
        "Groups",
        "Features",
        "System Model",
        "Interface",
        "Analytics",
        "Database",
    ],
    "AI": ["Connections", "Models", "Subagents"],
    "Capabilities": [
        "Integrations",
        "Documents",
        "Web Search",
        "Images & Videos",
        "Audio",
        "Functions",
    ],
}


def settings_dialog(page: Page) -> Locator:
    """The settings dialog, once its tabs show."""
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_role("tablist", name="Personal").get_by_role("tab").first).to_be_visible()
    return dialog


def listed(admin_tabs: Locator) -> list[str]:
    return [line.strip() for line in admin_tabs.inner_text().splitlines() if line.strip()]


def test_an_admin_finds_the_admin_tabs_in_named_groups(page_for, make_user):
    page = page_for(make_user(role="admin"), path="/admin/settings/general")
    admin_tabs = settings_dialog(page).get_by_role("group", name="Admin", exact=True)
    expect(admin_tabs.get_by_role("tab").first).to_be_visible()

    assert listed(admin_tabs) == ADMIN_NAVIGATION
    for heading, tabs in ADMIN_TAB_LISTS.items():
        tab_list = admin_tabs.get_by_role("tablist", name=heading, exact=True)
        expect(tab_list.get_by_role("tab"), f"the {heading} tab list").to_have_text(tabs)
    legacy_tab_list = admin_tabs.get_by_role("tablist", name="Legacy", exact=True)
    expect(legacy_tab_list).to_have_count(0)

    legacy = admin_tabs.get_by_role("button", name="Legacy", exact=True)
    expect(legacy).to_have_attribute("aria-expanded", "false")
    legacy.click()
    expect(legacy).to_have_attribute("aria-expanded", "true")
    expect(legacy_tab_list.get_by_role("tab")).to_have_text(LEGACY_TABS)
    after_legacy = ADMIN_NAVIGATION.index("Legacy") + 1
    opened = ADMIN_NAVIGATION[:after_legacy] + LEGACY_TABS + ADMIN_NAVIGATION[after_legacy:]
    assert listed(admin_tabs) == opened


def test_a_person_without_the_admin_role_sees_no_admin_tabs(page_for, make_user):
    page = page_for(make_user())
    expect(chat_input(page)).to_be_visible()
    open_settings(page)
    dialog = settings_dialog(page)

    expect(dialog.get_by_role("group", name="Admin", exact=True)).to_have_count(0)
    for admin_tab in (
        "Authentication",
        "Users",
        "Subagents",
        "Functions",
        "Pipelines",
        "Analytics",
    ):
        expect(dialog.get_by_role("tab", name=admin_tab)).to_have_count(0)


def expect_address(page: Page, path: str) -> None:
    """The address bar reads `path`, a pattern for the part after the host."""
    expect(page).to_have_url(re.compile(rf"^https?://[^/]+{path}$"))


def expect_settings_closed_on_the_chat(page: Page) -> None:
    expect(page.get_by_role("dialog", name="Settings")).to_be_hidden()
    expect_address(page, "/")
    expect(chat_input(page)).to_be_visible()


@pytest.mark.regression
def test_an_admin_area_opened_by_its_address_keeps_it_through_refreshes(page_for, make_user):
    page = page_for(make_user(role="admin"), path=admin_areas.USERS)
    admin_areas.users(page)
    expect_address(page, admin_areas.USERS)
    for _ in range(2):
        page.reload()
        admin_areas.users(page)
        expect_address(page, admin_areas.USERS)

    page.get_by_role("dialog", name="Settings").get_by_role("tab", name="Groups").click()
    admin_areas.groups(page)
    expect_address(page, admin_areas.GROUPS)
    page.go_back()
    expect_settings_closed_on_the_chat(page)
    page.go_forward()
    admin_areas.groups(page)
    expect_address(page, admin_areas.GROUPS)

    page.goto("/admin/users")
    admin_areas.users(page)
    expect_address(page, admin_areas.USERS)
    page.reload()
    admin_areas.users(page)
    expect_address(page, admin_areas.USERS)
    page.keyboard.press("Escape")
    expect_settings_closed_on_the_chat(page)


@pytest.fixture
def crew(admin):
    name = f"Crew {uuid.uuid4().hex[:6]}"
    with admin.client() as client:
        created = client.post("/api/v1/groups/create", json={"name": name, "description": ""})
        assert created.status_code == 200, f"creating {name} failed: {created.text}"
    yield created.json()
    with admin.client() as client:
        client.delete(f"/api/v1/groups/id/{created.json()['id']}/delete")


@pytest.mark.regression
def test_a_group_and_a_function_address_keep_their_tab_through_refreshes(
    page_for, make_user, admin, crew
):
    group_address = f"{admin_areas.GROUPS}/{crew['id']}"
    page = page_for(make_user(role="admin"), path=group_address)
    editing = page.get_by_role("dialog", name="Edit User Group")
    expect(editing.get_by_role("textbox", name="Name", exact=True)).to_have_value(crew["name"])
    # Settings addresses name the tab; the group's own address may stay while it is open.
    expect_address(page, rf"{admin_areas.GROUPS}(/{re.escape(crew['id'])})?")
    for _ in range(2):
        page.reload()
        admin_areas.groups(page)
        expect_address(page, rf"{admin_areas.GROUPS}(/{re.escape(crew['id'])})?")

    with installed_function(admin, "class Filter:\n    pass\n") as function_id:
        page.goto(f"{admin_areas.FUNCTIONS}/{function_id}")
        function_name = admin_areas.admin_tab(page, "Functions").get_by_role(
            "textbox", name="Function Name"
        )
        expect(function_name).to_have_value(function_id)
        expect_address(page, rf"{admin_areas.FUNCTIONS}(/{function_id})?")
        for _ in range(2):
            page.reload()
            admin_areas.admin_tab(page, "Functions")
            expect_address(page, rf"{admin_areas.FUNCTIONS}(/{function_id})?")


def _stored_watermark(admin) -> str:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
    assert current.status_code == 200, current.text
    return current.json().get("RESPONSE_WATERMARK") or ""


def test_leaving_an_admin_settings_tab_with_unsaved_changes_asks_before_discarding(
    page_for, make_user, admin, preserve
):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        reset = client.post(ADMIN_CONFIG, json={**current.json(), "RESPONSE_WATERMARK": ""})
        assert reset.status_code == 200, reset.text

    page = page_for(make_user(role="admin"), path="/admin/settings/features")
    dialog = settings_dialog(page)
    watermark = dialog.get_by_placeholder(WATERMARK_PLACEHOLDER)
    expect(watermark).to_have_value("")

    unsaved = f"Draft watermark {uuid.uuid4().hex[:6]}"
    watermark.fill(unsaved)
    asked: list[str] = []

    def answer(accept: bool):
        def handle(prompt):
            asked.append(prompt.message)
            prompt.accept() if accept else prompt.dismiss()

        return handle

    general_tab = dialog.get_by_role("group", name="Admin", exact=True).get_by_role(
        "tab", name="General", exact=True
    )
    features_tab = dialog.get_by_role("group", name="Admin", exact=True).get_by_role(
        "tab", name="Features", exact=True
    )

    page.once("dialog", answer(False))
    general_tab.click()
    assert asked == ["Discard unsaved changes?"], asked
    expect(features_tab).to_have_attribute("aria-selected", "true")
    expect(watermark).to_have_value(unsaved)
    assert _stored_watermark(admin) == ""

    page.once("dialog", answer(True))
    general_tab.click()
    assert asked == ["Discard unsaved changes?"] * 2, asked
    expect(general_tab).to_have_attribute("aria-selected", "true")
    expect_address(page, "/settings/admin/general")
    assert _stored_watermark(admin) == ""

    features_tab.click()
    expect(features_tab).to_have_attribute("aria-selected", "true")
    expect(watermark).to_have_value("")

    saved_value = f"Saved watermark {uuid.uuid4().hex[:6]}"
    watermark.fill(saved_value)
    save(dialog)
    assert _stored_watermark(admin) == saved_value

    unexpected_prompts: list[str] = []

    def record_unexpected(prompt):
        unexpected_prompts.append(prompt.message)
        prompt.accept()

    page.on("dialog", record_unexpected)
    try:
        general_tab.click()
        expect(general_tab).to_have_attribute("aria-selected", "true")
        expect_address(page, "/settings/admin/general")
    finally:
        page.remove_listener("dialog", record_unexpected)

    assert not unexpected_prompts, (
        f"saving did not clear the dirty state before leaving the tab: {unexpected_prompts}"
    )
