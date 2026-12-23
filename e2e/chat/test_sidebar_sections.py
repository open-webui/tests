"""Journey: customizing visible sidebar sections and organizing sidebar folders.

A person hides individual sidebar sections from each section's More menu, hides every visible
section so none remain in the sidebar and brings them back from the user menu's Sidebar checklist.
Every visibility change is saved and survives a reload. Under Folders, a person creates a named
section, drags folders into and out of it, renames and deletes the section without losing its
folders, filters folders by owner or machine, groups folders by owner or machine (temporarily
hiding custom sections without losing them) and sorts folders by name.

Since 0.14.1 (ce6ea318f) a folder's More menu has a Section item: it puts the folder in one of the
person's sections, marks the section the folder is in and offers No section to take it out, all
kept after a reload. A subfolder put in a section leaves its parent for the top level of that
section. A read-only folder shared with the person goes in their section too, while the owner's
sidebar stays as it was. While folders are grouped by owner the sections are hidden and the menu
has no Section item. The menu's Move item files a folder under another folder, never into itself
or its own subfolder, and No folder brings it back to the top level.

Discriminates: passes on dev ee4b7d5e0. In a backend copy whose user-settings update drops the
sidebar layout keys, hiding sections, named folder sections and folder grouping/filtering all fail
after a reload. The folder menu tests pass on dev ee4b7d5e0; both Section tests fail in a backend
copy whose settings update drops `folderSections`, the shared folder test also in one that writes
a person's settings to every account (the section shows in the owner's sidebar) and the Move test
in one whose folder parent route stores no new parent. In a copy of the ee4b7d5e0 frontend build
that offers Section while grouped and not on a shared folder, both Section tests fail there.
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
from utils.sidebar_folders import click_folder_menu_button, drag, folder_row
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

FOLDER_SHARING = {"sharing": {"folders": True}}
SIDEBAR_SECTION_NAMES = ("Teams", "Models", "Notes", "Channels", "Folders", "Chats")
SETTINGS_UPDATE_URL = re.compile(r"/api/v1/users/user/settings/update$")
FOLDER_PARENT_URL = re.compile(r"/api/v1/folders/[^/]+/update/parent$")


@pytest.fixture
def terminal(preserve) -> Iterator[FakeTerminalServer]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        yield server


def _create_folder(owner, name: str, data: dict | None = None, parent_id: str | None = None) -> str:
    payload: dict = {"name": name, "parent_id": parent_id}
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


def _stored_sections(owner) -> dict[str, list[str]]:
    sections = _stored_ui_settings(owner).get("folderSections") or []
    return {section["name"]: section["folderIds"] for section in sections}


def _stored_parent_id(owner, folder_id: str) -> str | None:
    with owner.client() as client:
        stored = client.get(f"/api/v1/folders/{folder_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()["parent_id"]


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


def _folder_item(sidebar: Locator, name: str) -> Locator:
    """The folder's row together with the subfolders listed under it."""
    return sidebar.get_by_role("listitem").filter(has=folder_row(sidebar.page, name))


def _expand_folder(sidebar: Locator, name: str) -> None:
    toggle = sidebar.get_by_role(
        "button", name=re.compile(rf"^(Expand|Collapse) {re.escape(name)}$")
    )
    expect(toggle).to_be_visible()
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()
    expect(toggle).to_have_attribute("aria-expanded", "true")


def _open_folder_menu(sidebar: Locator, name: str) -> Locator:
    page = sidebar.page
    expect(page.get_by_role("menu")).to_have_count(0)
    click_folder_menu_button(folder_row(sidebar, name))
    menu = page.get_by_role("menu")
    expect(menu).to_have_count(1)
    expect(menu.get_by_role("menuitem", name="Mark all as read", exact=True)).to_be_visible()
    return menu.first


def _open_submenu(menu: Locator, item: str) -> Locator:
    page = menu.page
    trigger = menu.get_by_role("menuitem", name=item, exact=True)
    expect(trigger, f"the folder menu has no {item} item").to_be_visible()
    trigger.hover()
    # the submenu is drawn at the end of the page, after the menu it opens from
    expect(page.get_by_role("menu")).to_have_count(2)
    return page.get_by_role("menu").last


def _put_in_section(sidebar: Locator, folder: str, section: str | None) -> None:
    """Pick `section` from the folder's Section submenu, or No section for None."""
    page = sidebar.page
    options = _open_submenu(_open_folder_menu(sidebar, folder), "Section")
    if section is None:
        choice = options.get_by_role("menuitem", name="No section", exact=True)
    else:
        choice = options.get_by_role("menuitemradio", name=section, exact=True)
    with page.expect_response(SETTINGS_UPDATE_URL) as saved:
        choice.click()
    assert saved.value.ok, saved.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)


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


def test_folder_menu_section_puts_folders_in_a_section_and_back_out_unless_grouped(
    page_for, make_user
):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    atlas = f"Atlas {tag}"
    beacon = f"Beacon {tag}"
    cargo = f"Cargo {tag}"
    atlas_id = _create_folder(owner, atlas)
    beacon_id = _create_folder(owner, beacon)
    cargo_id = _create_folder(owner, cargo, parent_id=beacon_id)

    page = page_for(owner)
    sidebar = _open_sidebar(page)
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(sidebar, beacon)).to_be_visible()
    _create_named_section(sidebar, "Work")
    _create_named_section(sidebar, "Later")

    options = _open_submenu(_open_folder_menu(sidebar, atlas), "Section")
    for name in ("Work", "Later"):
        expect(options.get_by_role("menuitemradio", name=name, exact=True)).not_to_be_checked()
    _close_open_menus(page)

    _put_in_section(sidebar, atlas, "Work")
    expect(folder_row(_section_content(sidebar, "Work"), atlas)).to_be_visible()
    expect(folder_row(_section_content(sidebar, "Later"), atlas)).to_have_count(0)
    expect(folder_row(_section_content(sidebar, "Work"), beacon)).to_have_count(0)
    expect(folder_row(sidebar, beacon)).to_be_visible()
    assert _stored_sections(owner) == {"Work": [atlas_id], "Later": []}

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(
        folder_row(_section_content(sidebar, "Work"), atlas),
        "the folder put in Work from its menu left the section after a reload",
    ).to_be_visible()

    options = _open_submenu(_open_folder_menu(sidebar, atlas), "Section")
    expect(
        options.get_by_role("menuitemradio", name="Work", exact=True),
        "the Section menu does not mark the section the folder is in",
    ).to_be_checked()
    expect(options.get_by_role("menuitemradio", name="Later", exact=True)).not_to_be_checked()
    expect(options.get_by_role("menuitem", name="No section", exact=True)).to_be_visible()
    _close_open_menus(page)

    _put_in_section(sidebar, atlas, None)
    expect(folder_row(_section_content(sidebar, "Work"), atlas)).to_have_count(0)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    assert _stored_sections(owner) == {"Work": [], "Later": []}

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(
        folder_row(_section_content(sidebar, "Work"), atlas),
        "No section did not keep the folder out of its section after a reload",
    ).to_have_count(0)

    # A subfolder put in a section leaves its parent for the top level of that section.
    _expand_folder(sidebar, beacon)
    expect(folder_row(_folder_item(sidebar, beacon), cargo)).to_be_visible()
    _put_in_section(sidebar, cargo, "Later")
    expect(folder_row(_section_content(sidebar, "Later"), cargo)).to_be_visible()
    expect(folder_row(_folder_item(sidebar, beacon), cargo)).to_have_count(0)
    assert _stored_parent_id(owner, cargo_id) is None
    assert _stored_sections(owner) == {"Work": [], "Later": [cargo_id]}

    # Grouping hides the sections, so a folder can't be put in one meanwhile.
    _pick_folders_menu_choice(sidebar, "Group by", "Owner")
    expect(_section_button(sidebar, "Yours")).to_be_visible()
    expect(_section_button(sidebar, "Work")).to_have_count(0)
    menu = _open_folder_menu(sidebar, atlas)
    expect(
        menu.get_by_role("menuitem", name="Section", exact=True),
        "the folder menu offers sections while folders are grouped by owner",
    ).to_have_count(0)
    _close_open_menus(page)

    _pick_folders_menu_choice(sidebar, "Group by", "Default")
    expect(_section_button(sidebar, "Work")).to_be_visible()
    menu = _open_folder_menu(sidebar, atlas)
    expect(menu.get_by_role("menuitem", name="Section", exact=True)).to_be_visible()
    _close_open_menus(page)


def test_folder_menu_section_files_a_read_only_shared_folder_for_the_viewer_alone(
    page_for, make_user, admin
):
    owner = make_user()
    viewer = make_user()
    group_id = make_group(admin, [owner, viewer], FOLDER_SHARING)
    shared = f"Shared Specs {uuid.uuid4().hex[:6]}"
    shared_id = _create_folder(owner, shared)
    _share_folder_read(owner, shared_id, group_id)

    page = page_for(viewer)
    sidebar = _open_sidebar(page)
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, shared)).to_be_visible()
    _create_named_section(sidebar, "Reading")

    menu = _open_folder_menu(sidebar, shared)
    expect(
        menu.get_by_role("menuitem", name="Edit", exact=True),
        "the shared folder is not read-only for the viewer",
    ).to_have_count(0)
    _close_open_menus(page)

    _put_in_section(sidebar, shared, "Reading")
    expect(folder_row(_section_content(sidebar, "Reading"), shared)).to_be_visible()
    assert _stored_sections(viewer) == {"Reading": [shared_id]}

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    expect(
        folder_row(_section_content(sidebar, "Reading"), shared),
        "the shared folder put in a section left it after a reload",
    ).to_be_visible()

    owner_sidebar = _open_sidebar(page_for(owner))
    _set_section_expanded(owner_sidebar, "Folders", True)
    expect(folder_row(owner_sidebar, shared)).to_be_visible()
    expect(
        _section_button(owner_sidebar, "Reading"),
        "the viewer's section shows in the folder owner's sidebar",
    ).to_have_count(0)
    assert _stored_sections(owner) == {}


def test_folder_menu_move_files_a_folder_under_another_and_back_to_the_top_level(
    page_for, make_user
):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    atlas = f"Atlas {tag}"
    atlas_notes = f"Atlas Notes {tag}"
    beacon = f"Beacon {tag}"
    atlas_id = _create_folder(owner, atlas)
    _create_folder(owner, atlas_notes, parent_id=atlas_id)
    beacon_id = _create_folder(owner, beacon)

    page = page_for(owner)
    sidebar = _open_sidebar(page)
    _set_section_expanded(sidebar, "Folders", True)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(sidebar, beacon)).to_be_visible()

    targets = _open_submenu(_open_folder_menu(sidebar, atlas), "Move")
    beacon_choice = targets.get_by_role("menuitemradio", name=beacon, exact=True)
    expect(beacon_choice).to_be_visible()
    expect(beacon_choice).not_to_be_checked()
    for name in (atlas, atlas_notes):
        expect(
            targets.get_by_role("menuitemradio", name=name, exact=True),
            f"Move offers {name!r}, the folder itself or its own subfolder",
        ).to_have_count(0)
    with page.expect_response(FOLDER_PARENT_URL) as moved:
        beacon_choice.click()
    assert moved.value.ok, moved.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)
    assert _stored_parent_id(owner, atlas_id) == beacon_id

    _expand_folder(sidebar, beacon)
    expect(folder_row(_folder_item(sidebar, beacon), atlas)).to_be_visible()
    expect(
        folder_row(sidebar, atlas), "the moved folder is still listed at the top level"
    ).to_have_count(1)

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    _expand_folder(sidebar, beacon)
    expect(
        folder_row(_folder_item(sidebar, beacon), atlas),
        "the moved folder is not under its new parent after a reload",
    ).to_be_visible()
    expect(folder_row(sidebar, atlas)).to_have_count(1)

    targets = _open_submenu(_open_folder_menu(sidebar, atlas), "Move")
    current = targets.get_by_role("menuitemradio", name=beacon, exact=True)
    expect(current).to_be_checked()
    expect(current).to_be_disabled()
    with page.expect_response(FOLDER_PARENT_URL) as moved_back:
        targets.get_by_role("menuitem", name="No folder", exact=True).click()
    assert moved_back.value.ok, moved_back.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)
    assert _stored_parent_id(owner, atlas_id) is None
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(folder_row(_folder_item(sidebar, beacon), atlas)).to_have_count(0)

    page.reload()
    _set_section_expanded(sidebar, "Folders", True)
    _expand_folder(sidebar, beacon)
    expect(folder_row(sidebar, atlas)).to_be_visible()
    expect(
        folder_row(_folder_item(sidebar, beacon), atlas),
        "the folder moved to the top level is back under its old parent after a reload",
    ).to_have_count(0)
