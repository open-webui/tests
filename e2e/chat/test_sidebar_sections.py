"""Journey: customizing visible sidebar sections and organizing sidebar folders.

A person hides individual sidebar sections from each section's More menu, hides every visible
section so none remain in the sidebar and brings them back from the user menu's Sidebar checklist.
Every visibility change is saved and survives a reload. Under Folders, a person creates a named
section, drags folders into and out of it, renames and deletes the section without losing its
folders, filters folders by owner or machine, groups folders by owner or machine (temporarily
hiding custom sections without losing them) and sorts folders by name.

Discriminates: passes on dev ee4b7d5e0. In a backend copy whose user-settings update drops the
sidebar layout keys, hiding sections, named folder sections and folder grouping/filtering all fail
after a reload.
"""

from __future__ import annotations

import re
import uuid
from typing import Iterator

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import make_group
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from utils.sidebar_chats import chat_row
from utils.sidebar_folders import drag, folder_row
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

FOLDER_SHARING = {"sharing": {"folders": True}}
SIDEBAR_SECTION_NAMES = ("Teams", "Models", "Notes", "Channels", "Folders", "Chats")
SETTINGS_UPDATE_URL = re.compile(r"/api/v1/users/user/settings/update$")


@pytest.fixture
def terminal(preserve) -> Iterator[FakeTerminalServer]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        yield server


def _create_folder(owner, name: str, data: dict | None = None) -> str:
    payload: dict = {"name": name}
    if data is not None:
        payload["data"] = data
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json=payload)
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _share_folder_read(owner, folder_id: str, group_id: str) -> None:
    grants = [{"principal_type": "group", "principal_id": group_id, "permission": "read"}]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text


def _create_chat(owner, title: str) -> str:
    with owner.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": {"title": title}})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _stored_ui_settings(owner) -> dict:
    with owner.client() as client:
        stored = client.get("/api/v1/users/user/settings")
    assert stored.status_code == 200, stored.text
    return (stored.json() or {}).get("ui") or {}


def _open_sidebar(page: Page) -> Locator:
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    expect(sidebar.get_by_role("button", name="Close Sidebar", exact=True)).to_be_visible()
    return sidebar


def _section_button(sidebar: Locator, name: str) -> Locator:
    return sidebar.get_by_role("button", name=name, exact=True)


def _section_content(sidebar: Locator, name: str) -> Locator:
    button = _section_button(sidebar, name)
    expect(button).to_be_visible()
    controls = button.get_attribute("aria-controls")
    assert controls, f"section {name!r} has no aria-controls attribute"
    return sidebar.locator(f'[id="{controls}"]')


def _set_section_expanded(sidebar: Locator, name: str, expanded: bool) -> None:
    button = _section_button(sidebar, name)
    expect(button).to_be_visible()
    want = "true" if expanded else "false"
    if button.get_attribute("aria-expanded") != want:
        button.click()
    expect(button).to_have_attribute("aria-expanded", want)


def _open_section_menu(sidebar: Locator, name: str) -> Locator:
    page = sidebar.page
    expect(page.get_by_role("menu")).to_have_count(0)
    more = page.get_by_role("button", name="More", exact=True)
    title = page.get_by_role("button", name=name, exact=True)
    heading = sidebar.locator("div").filter(has=title).filter(has=more).last
    heading.get_by_role("button", name="More", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu).to_have_count(1)
    return menu


def _hide_section(sidebar: Locator, name: str) -> None:
    page = sidebar.page
    menu = _open_section_menu(sidebar, name)
    with page.expect_response(SETTINGS_UPDATE_URL) as saved:
        menu.get_by_role("menuitem", name="Hide from sidebar", exact=True).click()
    assert saved.value.ok, saved.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(_section_button(sidebar, name)).to_have_count(0)


def _pick_folders_menu_choice(sidebar: Locator, submenu: str, choice: str) -> None:
    page = sidebar.page
    menu = _open_section_menu(sidebar, "Folders")
    trigger = menu.get_by_role("menuitem", name=re.compile(rf"^{re.escape(submenu)}"))
    trigger.hover()
    option = page.get_by_role("menuitemradio", name=choice, exact=True)
    expect(option).to_be_visible()
    with page.expect_response(SETTINGS_UPDATE_URL) as saved:
        option.click()
    assert saved.value.ok, saved.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)


def _close_open_menus(page: Page) -> None:
    # A portaled submenu intercepts the first Escape so a second closes the parent menu.
    for _ in range(3):
        if page.get_by_role("menu").count() == 0:
            break
        page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def _create_named_section(sidebar: Locator, name: str) -> None:
    page = sidebar.page
    menu = _open_section_menu(sidebar, "Folders")
    with page.expect_response(SETTINGS_UPDATE_URL) as created_section:
        menu.get_by_role("menuitem", name="New section", exact=True).click()
    assert created_section.value.ok, created_section.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)

    rename_input = sidebar.get_by_role("textbox")
    expect(rename_input).to_be_focused()
    rename_input.fill(name)
    with page.expect_response(SETTINGS_UPDATE_URL) as named_section:
        rename_input.press("Enter")
    assert named_section.value.ok, named_section.value.text()
    expect(rename_input).to_have_count(0)
    expect(_section_button(sidebar, name)).to_be_visible()


def test_hiding_and_restoring_sidebar_sections_persists_across_reload(page_for, make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    folder_name = f"Archive {tag}"
    chat_title = f"Harbour log {tag}"
    _create_folder(owner, folder_name)
    _create_chat(owner, chat_title)

    page = page_for(owner)
    sidebar = _open_sidebar(page)
    expect(_section_button(sidebar, "Folders")).to_be_visible()
    expect(_section_button(sidebar, "Chats")).to_be_visible()
    expect(chat_row(sidebar, chat_title)).to_be_visible()

    visible_initially = [
        name for name in SIDEBAR_SECTION_NAMES if _section_button(sidebar, name).count() > 0
    ]
    assert "Folders" in visible_initially and "Chats" in visible_initially, visible_initially

    _hide_section(sidebar, "Folders")
    expect(_section_button(sidebar, "Chats")).to_be_visible()
    assert "folders" in _stored_ui_settings(owner).get("sidebarSectionHidden", [])

    page.reload()
    expect(chat_row(sidebar, chat_title)).to_be_visible()
    expect(
        _section_button(sidebar, "Folders"),
        "the hidden Folders section reappeared after reload",
    ).to_have_count(0)

    # Hide every remaining section so the user menu is the only way back.
    for name in visible_initially:
        if name != "Folders":
            _hide_section(sidebar, name)

    for name in visible_initially:
        expect(_section_button(sidebar, name)).to_have_count(0)

    page.reload()
    expect(sidebar.get_by_role("button", name="Close Sidebar", exact=True)).to_be_visible()
    for name in visible_initially:
        expect(
            _section_button(sidebar, name),
            f"hidden section {name!r} reappeared after reload when all sections were hidden",
        ).to_have_count(0)

    user_menu_trigger(page).click()
    expect(page.get_by_role("menu")).to_have_count(1)
    page.get_by_role("menu").get_by_role("menuitem", name="Sidebar", exact=True).hover()

    for name in ("Folders", "Chats"):
        checkbox = page.get_by_role("menuitemcheckbox", name=name, exact=True)
        expect(checkbox).to_have_attribute("aria-checked", "false")
        with page.expect_response(SETTINGS_UPDATE_URL) as saved:
            checkbox.click()
        assert saved.value.ok, saved.value.text()
        expect(checkbox).to_have_attribute("aria-checked", "true")

    _close_open_menus(page)

    expect(_section_button(sidebar, "Folders")).to_be_visible()
    expect(_section_button(sidebar, "Chats")).to_be_visible()
    hidden_after = _stored_ui_settings(owner).get("sidebarSectionHidden", [])
    assert "folders" not in hidden_after and "chats" not in hidden_after, hidden_after

    page.reload()
    expect(_section_button(sidebar, "Folders")).to_be_visible()
    expect(_section_button(sidebar, "Chats")).to_be_visible()
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, folder_name)).to_be_visible()
    expect(chat_row(sidebar, chat_title)).to_be_visible()


def test_named_folder_sections_hold_folders_rename_persist_and_release_on_delete(
    page_for, make_user
):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    atlas = f"Atlas {tag}"
    beacon = f"Beacon {tag}"
    atlas_id = _create_folder(owner, atlas)
    _create_folder(owner, beacon)

    page = page_for(owner)
    sidebar = _open_sidebar(page)
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(sidebar, beacon)).to_be_visible()

    _create_named_section(sidebar, "Work")

    for name in (atlas, beacon):
        with page.expect_response(SETTINGS_UPDATE_URL) as placed:
            drag(page, folder_row(sidebar, name), _section_button(sidebar, "Work"))
        assert placed.value.ok, placed.value.text()

    work_content = _section_content(sidebar, "Work")
    expect(folder_row(work_content, atlas)).to_be_visible()
    expect(folder_row(work_content, beacon)).to_be_visible()

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(_section_button(sidebar, "Work")).to_be_visible()
    work_content = _section_content(sidebar, "Work")
    expect(folder_row(work_content, atlas)).to_be_visible()
    expect(folder_row(work_content, beacon)).to_be_visible()

    # Dropping a folder onto the Folders heading moves it back out of its custom section.
    with page.expect_response(SETTINGS_UPDATE_URL) as unplaced:
        drag(page, folder_row(work_content, beacon), _section_button(sidebar, "Folders"))
    assert unplaced.value.ok, unplaced.value.text()
    expect(folder_row(work_content, beacon)).to_have_count(0)
    expect(folder_row(sidebar, beacon)).to_be_visible()
    expect(folder_row(work_content, atlas)).to_be_visible()

    # Collapsing the section hides only the folder inside it.
    _set_section_expanded(sidebar, "Work", False)
    expect(folder_row(sidebar, atlas)).to_have_count(0)
    expect(folder_row(sidebar, beacon)).to_be_visible()
    _set_section_expanded(sidebar, "Work", True)
    expect(folder_row(sidebar, atlas)).to_be_visible()

    stored_sections = _stored_ui_settings(owner).get("folderSections", [])
    assert [(section["name"], section["folderIds"]) for section in stored_sections] == [
        ("Work", [atlas_id])
    ], stored_sections

    work_menu = _open_section_menu(sidebar, "Work")
    work_menu.get_by_role("menuitem", name="Rename", exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    rename_input = sidebar.get_by_role("textbox")
    expect(rename_input).to_be_focused()
    rename_input.fill("Clients")
    with page.expect_response(SETTINGS_UPDATE_URL) as renamed:
        rename_input.press("Enter")
    assert renamed.value.ok, renamed.value.text()
    expect(_section_button(sidebar, "Clients")).to_be_visible()
    expect(_section_button(sidebar, "Work")).to_have_count(0)

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(_section_button(sidebar, "Clients")).to_be_visible()
    expect(folder_row(_section_content(sidebar, "Clients"), atlas)).to_be_visible()

    clients_menu = _open_section_menu(sidebar, "Clients")
    with page.expect_response(SETTINGS_UPDATE_URL) as deleted:
        clients_menu.get_by_role("menuitem", name="Delete", exact=True).click()
    assert deleted.value.ok, deleted.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(_section_button(sidebar, "Clients")).to_have_count(0)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(sidebar, beacon)).to_be_visible()

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(_section_button(sidebar, "Clients")).to_have_count(0)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(sidebar, beacon)).to_be_visible()


def test_folder_grouping_filtering_and_sorting_organize_owned_shared_and_machine_folders(
    page_for, make_user, admin, terminal
):
    colleague = make_user()
    viewer = make_user()
    group_id = make_group(admin, [colleague, viewer], FOLDER_SHARING)

    tag = uuid.uuid4().hex[:6]
    machine_name = f"Build Box {tag}"
    shared_name = f"Shared Specs {tag}"
    zeta_name = f"Zeta Plans {tag}"
    alpha_name = f"Alpha Notes {tag}"

    # A machine the viewer can use, so the menus and groups show it by name.
    machine = terminal.connection(
        name=machine_name, config={"access_grants": [read_grant(viewer.id)]}
    )
    with admin.client() as client:
        configure_terminals(client, machine)

    shared_id = _create_folder(colleague, shared_name)
    _share_folder_read(colleague, shared_id, group_id)
    _create_folder(viewer, zeta_name, data={"machine_id": machine["id"]})
    _create_folder(viewer, alpha_name)

    page = page_for(viewer)
    sidebar = _open_sidebar(page)
    _set_section_expanded(sidebar, "Folders", True)
    for name in (shared_name, zeta_name, alpha_name):
        expect(folder_row(sidebar, name)).to_be_visible()

    # Create a custom section to prove grouping hides it temporarily and Default restores it.
    _create_named_section(sidebar, "Pinned Ops")
    with page.expect_response(SETTINGS_UPDATE_URL) as placed:
        drag(page, folder_row(sidebar, zeta_name), _section_button(sidebar, "Pinned Ops"))
    assert placed.value.ok, placed.value.text()
    expect(folder_row(_section_content(sidebar, "Pinned Ops"), zeta_name)).to_be_visible()

    _pick_folders_menu_choice(sidebar, "Owner", "Yours")
    expect(folder_row(sidebar, alpha_name)).to_be_visible()
    expect(folder_row(sidebar, zeta_name)).to_be_visible()
    expect(folder_row(sidebar, shared_name)).to_have_count(0)

    _pick_folders_menu_choice(sidebar, "Owner", "Shared")
    expect(folder_row(sidebar, shared_name)).to_be_visible()
    expect(folder_row(sidebar, alpha_name)).to_have_count(0)
    expect(folder_row(sidebar, zeta_name)).to_have_count(0)

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, shared_name)).to_be_visible()
    expect(
        folder_row(sidebar, alpha_name),
        "the Shared owner filter was not preserved after reload",
    ).to_have_count(0)

    _pick_folders_menu_choice(sidebar, "Owner", "All")
    for name in (shared_name, zeta_name, alpha_name):
        expect(folder_row(sidebar, name)).to_be_visible()

    _pick_folders_menu_choice(sidebar, "Machine", machine_name)
    expect(folder_row(sidebar, zeta_name)).to_be_visible()
    expect(folder_row(sidebar, alpha_name)).to_have_count(0)
    expect(folder_row(sidebar, shared_name)).to_have_count(0)

    _pick_folders_menu_choice(sidebar, "Machine", "None")
    expect(folder_row(sidebar, alpha_name)).to_be_visible()
    expect(folder_row(sidebar, shared_name)).to_be_visible()
    expect(folder_row(sidebar, zeta_name)).to_have_count(0)

    _pick_folders_menu_choice(sidebar, "Machine", "All")
    for name in (shared_name, zeta_name, alpha_name):
        expect(folder_row(sidebar, name)).to_be_visible()

    _pick_folders_menu_choice(sidebar, "Group by", "Owner")
    expect(_section_button(sidebar, "Pinned Ops")).to_have_count(0)
    expect(_section_button(sidebar, "Yours")).to_be_visible()
    expect(_section_button(sidebar, colleague.name)).to_be_visible()

    yours_group = _section_content(sidebar, "Yours")
    colleague_group = _section_content(sidebar, colleague.name)
    expect(folder_row(yours_group, alpha_name)).to_be_visible()
    expect(folder_row(yours_group, zeta_name)).to_be_visible()
    expect(folder_row(colleague_group, shared_name)).to_be_visible()

    _pick_folders_menu_choice(sidebar, "Sort by", "Name")
    yours_rows = yours_group.get_by_role("listitem")
    expect(yours_rows).to_have_count(2)
    expect(yours_rows.nth(0)).to_contain_text(alpha_name)
    expect(yours_rows.nth(1)).to_contain_text(zeta_name)

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(_section_button(sidebar, "Yours")).to_be_visible()
    expect(_section_button(sidebar, colleague.name)).to_be_visible()
    expect(_section_button(sidebar, "Pinned Ops")).to_have_count(0)
    yours_rows = _section_content(sidebar, "Yours").get_by_role("listitem")
    expect(yours_rows).to_have_count(2)
    expect(yours_rows.nth(0)).to_contain_text(alpha_name)
    expect(yours_rows.nth(1)).to_contain_text(zeta_name)

    _pick_folders_menu_choice(sidebar, "Group by", "Machine")
    expect(_section_button(sidebar, "No machine")).to_be_visible()
    expect(_section_button(sidebar, machine_name)).to_be_visible()
    expect(folder_row(_section_content(sidebar, "No machine"), alpha_name)).to_be_visible()
    expect(folder_row(_section_content(sidebar, "No machine"), shared_name)).to_be_visible()
    expect(folder_row(_section_content(sidebar, machine_name), zeta_name)).to_be_visible()

    _pick_folders_menu_choice(sidebar, "Group by", "Default")
    expect(_section_button(sidebar, "No machine")).to_have_count(0)
    expect(_section_button(sidebar, machine_name)).to_have_count(0)
    expect(_section_button(sidebar, "Pinned Ops")).to_be_visible()
    expect(folder_row(_section_content(sidebar, "Pinned Ops"), zeta_name)).to_be_visible()
