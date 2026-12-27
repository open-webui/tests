"""Journey: teams as people use them, from the sidebar's Teams section to a team's page.

With Teams off the sidebar has no Teams section; the admin turns Teams on in Admin Settings >
Features and the section appears. A user allowed to create teams makes one from the section's +,
lands on its page and renames it there; the sidebar follows. On the Members tab the owner adds a
person, makes them an owner and removes another. An owner makes a folder for the team from the
team's menu and pins it; a member finds the team in their sidebar, the pinned folder and the
folder group on the Overview, opens the folder, has no owner actions and leaves the team. A user
joins a public team from its page and another from the section's +. An owner archives a team (it
moves to the section's Archived list and the page says so), restores it and deletes it. A sub-team
nests under its parent in the sidebar and on the parent's Overview. The admin's Teams page lists
every team, archived ones under Archived, and opens an active one for editing.

Discriminates: passes on dev 22fbeabe5; in a backend copy, `/api/config` always reporting
`enable_teams` turns the switch test red (the section shows while Teams are off), and
`remove_members` removing no one turns the Members tab and member tests red (the removed and the
leaving member stay in the team).
"""

from __future__ import annotations

import re
import uuid
from typing import Callable

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.backends import wait_until
from harness.teams import (
    TEAMS,
    add_members,
    create_team,
    enable_teams,
    items,
    member_roles,
    my_team_ids,
    team,
    team_creator,
)
from utils.admin_settings import save
from utils.member_picker import pick_member
from utils.menus import late_menu_entry

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

FOLDER_SHARER = {"sharing": {"folders": True}}
STORED_WAIT = 15.0


@pytest.fixture
def teams_on(admin, preserve) -> None:
    preserve("admin_config")
    enable_teams(admin)


@pytest.fixture
def suffix() -> str:
    return uuid.uuid4().hex[:6]


def _sidebar(page: Page) -> Locator:
    sidebar = page.get_by_role("navigation", name="Chat history")
    open_sidebar = page.get_by_role("button", name="Open Sidebar", exact=True)
    if open_sidebar.is_visible():
        open_sidebar.click()
    expect(sidebar).to_be_visible()
    return sidebar


def _teams_section(page: Page) -> Locator:
    """The sidebar with its Teams section open and done sliding open."""
    sidebar = _sidebar(page)
    heading = sidebar.get_by_role("button", name="Teams", exact=True)
    expect(heading).to_be_visible()
    if heading.get_attribute("aria-expanded") == "false":
        heading.click()
    expect(heading).to_have_attribute("aria-expanded", "true")
    sidebar.locator("#sidebar-teams-content").evaluate(
        "content => Promise.allSettled("
        "content.parentElement.getAnimations().map((animation) => animation.finished))"
    )
    return sidebar


def _team_link(sidebar: Locator, name: str) -> Locator:
    return sidebar.get_by_role("link", name=name, exact=True)


def _heading(page: Page, name: str) -> Locator:
    return page.get_by_role("heading", name=name, exact=True, level=2)


def _team_menu(page: Page, name: str) -> Locator:
    """The team page's ⋯ menu, opened."""
    _heading(page, name).locator("..").get_by_role("button", name="More").click()
    menu = page.get_by_role("menu")
    expect(menu).to_be_visible()
    return menu


def _overview_group(page: Page, label: str) -> Locator:
    """A group of the team's Overview (Pinned, Folders, ...), found by its heading."""
    return page.locator("section").filter(
        has=page.get_by_role("heading", name=label, exact=True, level=3)
    )


def _menu_entries(menu: Locator) -> Locator:
    return menu.get_by_role("menuitem").or_(menu.get_by_role("button"))


def _wait_for(check: Callable[[], bool], message: str) -> None:
    """Wait for the server to hold a change; the page shows it before it is stored."""
    assert wait_until(check, STORED_WAIT), message


def test_the_admin_switches_teams_on_and_the_teams_section_appears(
    make_user, page_for, preserve, admin
):
    preserve("admin_config")
    enable_teams(admin, False)
    owner_admin = make_user(role="admin")

    page = page_for(owner_admin)
    sidebar = _sidebar(page)
    expect(sidebar.get_by_role("button", name="Folders", exact=True)).to_be_visible()
    expect(sidebar.get_by_role("button", name="Teams", exact=True)).to_have_count(0)

    settings_page = page_for(owner_admin, path="/admin/settings/features")
    settings = settings_page.get_by_role("dialog")
    switch = settings.get_by_role("switch", name="Teams", exact=True)
    expect(switch).not_to_be_checked()
    switch.click()
    expect(switch).to_be_checked()
    save(settings)
    with admin.client() as client:
        assert client.get("/api/config").json()["features"]["enable_teams"] is True

    page.reload()
    sidebar = _teams_section(page)
    sidebar.get_by_role("button", name="Add", exact=True).click()
    expect(late_menu_entry(page.get_by_role("menu"), "Create Team")).to_be_visible()


def test_a_team_is_created_from_the_sidebar_and_renamed_on_its_page(
    admin, make_user, page_for, teams_on, suffix
):
    creator = team_creator(admin, make_user)
    name, renamed = f"Design {suffix}", f"Product design {suffix}"
    page = page_for(creator)
    sidebar = _teams_section(page)

    sidebar.get_by_role("button", name="Add", exact=True).click()
    late_menu_entry(page.get_by_role("menu"), "Create Team").click()
    creating = page.get_by_role("dialog", name="Create Team")
    expect(creating.get_by_label("Name", exact=True)).to_be_focused()
    creating.get_by_label("Name", exact=True).fill(name)
    creating.get_by_label("Identifier").fill(f"d{suffix[:5]}")
    creating.get_by_label("Description").fill("Everything about how it looks")
    creating.get_by_role("tab", name="Permissions").click()
    creating.get_by_label("Team Access").select_option(label="Public")
    creating.get_by_role("button", name="Save", exact=True).click()

    expect(page).to_have_url(re.compile(r"/teams/[0-9a-f-]+$"))
    team_id = page.url.rsplit("/", 1)[-1]
    expect(_heading(page, name)).to_be_visible()
    expect(page.get_by_text("Everything about how it looks")).to_be_visible()
    expect(_team_link(sidebar, name)).to_be_visible()
    stored = team(creator, team_id).json()
    assert (stored["name"], stored["identifier"], stored["is_private"], stored["role"]) == (
        name,
        f"D{suffix[:5].upper()}",
        False,
        "owner",
    ), stored

    late_menu_entry(_team_menu(page, name), "Edit", exact=True).click()
    editing = page.get_by_role("dialog", name="Edit Team")
    expect(editing.get_by_label("Name", exact=True)).to_have_value(name)
    editing.get_by_label("Name", exact=True).fill(renamed)
    editing.get_by_role("button", name="Save", exact=True).click()
    expect(editing).to_be_hidden()
    expect(_heading(page, renamed)).to_be_visible()
    expect(_team_link(sidebar, renamed)).to_be_visible()
    expect(_team_link(sidebar, name)).to_have_count(0)
    assert team(creator, team_id).json()["name"] == renamed


def test_an_owner_adds_promotes_and_removes_members_on_the_members_tab(
    admin, make_user, page_for, teams_on, suffix
):
    owner = team_creator(admin, make_user)
    joiner = make_user(name=f"Joiner {suffix}")
    leaver = make_user(name=f"Leaver {suffix}")
    made = create_team(owner, name=f"Support {suffix}")
    add_members(owner, made["id"], leaver)

    page = page_for(owner, path=f"/teams/{made['id']}?tab=members")
    members = page.get_by_role("list", name="Members")
    expect(members.get_by_role("listitem")).to_have_count(2)
    own_row = members.get_by_role("listitem").filter(has_text=owner.name)
    expect(own_row).to_contain_text("You")
    expect(own_row.get_by_label("Role")).to_have_value("owner")

    page.get_by_role("button", name="Add Members").click()
    adding = page.get_by_role("dialog", name="Add Members")
    adding.get_by_placeholder("Search").fill(joiner.name)
    pick_member(adding, joiner.name)
    adding.get_by_role("button", name="Add", exact=True).click()
    expect(adding).to_be_hidden()
    joiner_row = members.get_by_role("listitem").filter(has_text=joiner.name)
    expect(joiner_row.get_by_label("Role")).to_have_value("member")
    assert member_roles(owner, made["id"]).get(joiner.id) == "member"

    joiner_row.get_by_label("Role").select_option("owner")
    _wait_for(
        lambda: member_roles(owner, made["id"]).get(joiner.id) == "owner",
        "choosing Owner in the Role list did not make the member an owner",
    )
    expect(joiner_row.get_by_label("Role")).to_have_value("owner")

    leaver_row = members.get_by_role("listitem").filter(has_text=leaver.name)
    leaver_row.hover()
    leaver_row.get_by_role("button", name=f"Remove {leaver.name}").click()
    expect(leaver_row).to_have_count(0)
    assert leaver.id not in member_roles(owner, made["id"])
    expect(members.get_by_role("listitem")).to_have_count(2)


def test_a_member_finds_the_pinned_folder_and_gets_no_owner_actions(
    admin, make_user, page_for, teams_on, suffix
):
    owner = team_creator(admin, make_user, **FOLDER_SHARER)
    member = make_user()
    name, folder_name = f"Research {suffix}", f"Findings {suffix}"
    made = create_team(owner, name=name)
    add_members(owner, made["id"], member)

    owners_page = page_for(owner, path=f"/teams/{made['id']}")
    late_menu_entry(_team_menu(owners_page, name), "New Folder").click()
    creating = owners_page.get_by_role("dialog", name="Create Folder")
    creating.get_by_placeholder("Enter folder name").fill(folder_name)
    creating.get_by_role("button", name="Save", exact=True).click()
    expect(owners_page).to_have_url(re.compile(r"/folders/[0-9a-f-]+$"))
    folder_id = owners_page.url.rsplit("/", 1)[-1]
    _wait_for(
        lambda: [entry["id"] for entry in items(owner, made["id"])["folder"]] == [folder_id],
        "the folder made from the team's menu is not shared with the team",
    )

    owners_page.goto(f"/teams/{made['id']}")
    expect(owners_page.get_by_text("Pin what your team uses most.")).to_be_visible()
    # the group's heading is named Pinned too, and only it folds
    pin_button = owners_page.get_by_role("button", name="Pinned", exact=True)
    pin_button.and_(owners_page.locator(":not([aria-expanded])")).click()
    pinning = owners_page.get_by_role("dialog", name="Pinned")
    pinning.get_by_role("checkbox", name=folder_name).click()
    pinning.get_by_role("button", name="Save", exact=True).click()
    expect(pinning).to_be_hidden()
    _wait_for(
        lambda: [pin["id"] for pin in items(owner, made["id"])["pinned"]] == [folder_id],
        "the pin was not saved",
    )

    page = page_for(member)
    sidebar = _teams_section(page)
    _team_link(sidebar, name).click()
    expect(_heading(page, name)).to_be_visible()
    expect(_overview_group(page, "Pinned").get_by_role("link", name=folder_name)).to_be_visible()
    folders = _overview_group(page, "Folders")
    expect(folders.get_by_role("link", name=folder_name)).to_be_visible()
    expect(page.get_by_role("button", name="Add Members")).to_have_count(0)
    expect(page.get_by_role("button", name="Edit Team")).to_have_count(0)

    entries = _menu_entries(_team_menu(page, name))
    # members may add folders for the team; running the team stays with the owners
    expect(entries).to_have_text(["New Folder", "Leave"])
    page.keyboard.press("Escape")

    folders.get_by_role("link", name=folder_name).click()
    expect(page).to_have_url(re.compile(rf"/folders/{folder_id}$"))
    _team_link(sidebar, name).click()
    expect(_heading(page, name)).to_be_visible()

    late_menu_entry(_team_menu(page, name), "Leave").click()
    page.get_by_role("dialog").last.get_by_role("button", name="Leave", exact=True).click()
    expect(page).not_to_have_url(re.compile(r"/teams/"))
    expect(_team_link(sidebar, name)).to_have_count(0)
    assert member.id not in member_roles(owner, made["id"])
    assert made["id"] not in my_team_ids(member)


def test_a_user_joins_a_public_team_from_its_page_and_another_from_the_sidebar(
    admin, make_user, page_for, teams_on, suffix
):
    owner, visitor = team_creator(admin, make_user), make_user()
    from_page = create_team(owner, name=f"Open house {suffix}", is_private=False)
    from_sidebar = create_team(owner, name=f"Open door {suffix}", is_private=False)

    page = page_for(visitor, path=f"/teams/{from_page['id']}")
    expect(_heading(page, from_page["name"])).to_be_visible()
    expect(page.get_by_text("Join the team to see what's shared with it.")).to_be_visible()
    page.get_by_role("button", name="Join", exact=True).click()
    expect(page.get_by_text("Join the team to see what's shared with it.")).to_have_count(0)
    expect(page.get_by_role("button", name="Join", exact=True)).to_have_count(0)
    expect(page.get_by_text("Items shared with the team will appear here.")).to_be_visible()
    sidebar = _teams_section(page)
    expect(_team_link(sidebar, from_page["name"])).to_be_visible()
    assert member_roles(owner, from_page["id"]).get(visitor.id) == "member"

    sidebar.get_by_role("button", name="Add", exact=True).click()
    menu = page.get_by_role("dialog", name="Add", exact=True)
    menu.get_by_role("textbox", name="Search").fill(from_sidebar["name"])
    expect(late_menu_entry(menu, from_page["name"])).to_have_count(0)
    expect(late_menu_entry(menu, "Create Team")).to_have_count(0)
    late_menu_entry(menu, from_sidebar["name"]).click()
    expect(page).to_have_url(re.compile(rf"/teams/{from_sidebar['id']}$"))
    expect(_heading(page, from_sidebar["name"])).to_be_visible()
    expect(_team_link(sidebar, from_sidebar["name"])).to_be_visible()
    assert member_roles(owner, from_sidebar["id"]).get(visitor.id) == "member"


def test_an_owner_archives_restores_and_deletes_a_team(
    admin, make_user, page_for, teams_on, suffix
):
    owner = team_creator(admin, make_user)
    name = f"Launch {suffix}"
    made = create_team(owner, name=name)
    page = page_for(owner, path=f"/teams/{made['id']}")
    sidebar = _teams_section(page)
    expect(_team_link(sidebar, name)).to_be_visible()

    late_menu_entry(_team_menu(page, name), "Archive").click()
    expect(page.get_by_text("This team is archived.")).to_be_visible()
    archived_list = sidebar.get_by_role("button", name=re.compile(r"^Archived\s*1$"))
    expect(archived_list).to_have_attribute("aria-expanded", "false")
    expect(_team_link(sidebar, name)).to_have_count(0)
    archived_list.click()
    expect(_team_link(sidebar, name)).to_be_visible()
    assert team(owner, made["id"]).json()["archived_at"], "the archive was not stored"
    expect(_menu_entries(_team_menu(page, name))).to_have_text(["Unarchive", "Delete"])
    page.keyboard.press("Escape")

    page.get_by_role("button", name="Unarchive", exact=True).click()
    expect(page.get_by_text("This team is archived.")).to_have_count(0)
    expect(archived_list).to_have_count(0)
    expect(_team_link(sidebar, name)).to_be_visible()
    assert team(owner, made["id"]).json()["archived_at"] is None

    late_menu_entry(_team_menu(page, name), "Delete").click()
    confirming = page.get_by_role("dialog", name="Delete team?")
    expect(confirming).to_contain_text(f'Are you sure you want to delete "{name}"?')
    confirming.get_by_role("button", name="Confirm").click()
    expect(page).not_to_have_url(re.compile(r"/teams/"))
    expect(_team_link(sidebar, name)).to_have_count(0)
    assert team(owner, made["id"]).status_code == 404


def test_a_sub_team_nests_under_its_parent(admin, make_user, page_for, teams_on, suffix):
    owner = team_creator(admin, make_user)
    parent = create_team(owner, name=f"Engineering {suffix}")
    child = create_team(owner, name=f"Platform {suffix}", parent_id=parent["id"])

    page = page_for(owner, path=f"/teams/{parent['id']}")
    sidebar = _teams_section(page)
    expect(_team_link(sidebar, parent["name"])).to_be_visible()
    expect(_team_link(sidebar, child["name"])).to_have_count(0)
    sidebar.get_by_role("button", name=f"Expand {parent['name']}").click()
    expect(_team_link(sidebar, child["name"])).to_be_visible()

    rail = page.get_by_role("complementary")
    expect(rail.get_by_text("Sub-teams")).to_be_visible()
    rail.get_by_role("link", name=child["name"]).click()
    expect(page).to_have_url(re.compile(rf"/teams/{child['id']}$"))
    expect(_heading(page, child["name"])).to_be_visible()


def test_the_admin_teams_page_lists_active_and_archived_teams(
    admin, make_user, page_for, teams_on, suffix
):
    owner = team_creator(admin, make_user)
    active = create_team(owner, name=f"Active {suffix}", is_private=False)
    shelved = create_team(owner, name=f"Shelved {suffix}")
    with owner.client() as client:
        archived = client.post(f"{TEAMS}/id/{shelved['id']}/archive")
    assert archived.status_code == 200, archived.text

    page = page_for(make_user(role="admin"), path="/settings/admin/teams")
    page.get_by_role("textbox", name="Search Teams").fill(suffix)
    active_rows = page.get_by_role("rowgroup", name="Active").get_by_role("row")
    archived_rows = page.get_by_role("rowgroup", name="Archived").get_by_role("row")
    expect(active_rows).to_have_count(1)
    expect(active_rows).to_contain_text([re.compile(rf"Active {suffix}.*Public.*1")])
    expect(archived_rows).to_have_count(1)
    expect(archived_rows).to_contain_text([re.compile(rf"Shelved {suffix}.*Archived.*Private")])

    active_rows.get_by_role("button", name=active["name"]).click()
    editing = page.get_by_role("dialog", name="Edit Team")
    editing.get_by_label("Name", exact=True).fill(f"Renamed {suffix}")
    editing.get_by_role("button", name="Save", exact=True).click()
    expect(editing).to_be_hidden()
    expect(active_rows).to_contain_text([re.compile(rf"Renamed {suffix}")])
    assert team(owner, active["id"]).json()["name"] == f"Renamed {suffix}"
