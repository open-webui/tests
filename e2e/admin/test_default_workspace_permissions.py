"""Journey: the workspace and sharing switches of the default permissions reach a user's workspace.

Settings > Groups > Default permissions holds a Workspace block and a Sharing block
whose switches are all off by default (only Allow Sharing With Users / Groups start on), so a
fresh user has no workspace and nothing to share with. An admin switches them on in the dialog
and each shows where a person meets it:

- Models, Knowledge, Prompts, Tools and Skills Access: the section opens and its Create button
  is there and opens the create form; switched back off, /workspace/<section> tells the user they
  have no permission and shows no Create button.
- Import and Export of Models, Prompts, Tools and Skills: the section's create menu offers
  Import JSON (Import for skills) and Export JSON, and none when both are off.
- Sharing of Models, Prompts, Knowledge, Tools, Skills and Notes: the item's Access dialog offers
  Add Access; off, the item's page has no Access button (a note's menu no Access entry), however
  Public Sharing is set.
- Public Sharing of the same six: the Access dialog's visibility list offers Public next to
  Private; off, it lists Private only.
- Allow Sharing With Users / Groups: the Add Access picker lists the users or the groups.

The section, import and export and sharing tests each walk all their sections or kinds on one
page after one save of all their switches. Import and Export are no longer tried one at a time per
section; only the skills test keeps one alone (its plain Import entry, no Export beside it).

Discriminates: passes on dev 30f3f6a8f. A frontend build that always grants (workspace pages never
redirect, every import and export entry shown, Add Access and Public always offered, the picker
always listing users and groups) turns red the "switched back off" tests, the skills import test
and the "but not public" tests, and the picker removal tests; one that never grants (every
workspace page redirects, no import or export entry, no Add Access, no Public, an empty picker)
turns red every "switched on" test, the "offers its create button" test and the default picker
test. Retargeted for 9bbb95048, which renamed the skills entry to Import; the import and export
tests pass on dev 178de3666. The Public Sharing tests were retargeted for 784b72f19, whose access
dialog picks the visibility from a menu; they pass on dev 206bf9723, and a build that always
offers Public turns the "but not public" and "withdraws" tests red. The "withdraws" test was
retargeted for ac12b04aa (#32979), which hides the Access button from users without the sharing
permission; it passes on dev 72d86c6b1 and fails on ac12b04aa^ (the button is there and opens a
dialog that can change nothing). The "switched back off" test was retargeted for da850248d, whose
workspace tab tells the user they have no permission in place of sending them home; it passes on
dev 99e7b89be. The tool the sharing tests create was made async for 2a01914ff (#35240), which
refuses to save tools written with plain def; they pass on dev affe67b7d. The dialog was
followed into Settings for ca16f2c57, which moved the Admin Panel's Groups into the Settings
dialog; every test passes on dev 22fbeabe5. The sharing tests open a note's Access dialog from its
Note Menu since d54a5e3bc, which turned the note's Access button into an entry there, and the
"withdraws" test looks for that entry: it passes on dev 40dfd56cc and fails on notes in a backend
copy that always grants notes sharing.
"""

from __future__ import annotations

import re
import uuid
from typing import Callable

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.access import make_group
from harness.actors import Actor
from harness.upstream import MOCK_MODEL_ID
from utils.access_control import visibility_choices
from utils.admin_areas import GROUPS, default_permissions
from utils.note_menu import note_access_entry

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TOOL_SOURCE = "class Tools:\n    async def ping(self) -> str:\n        return 'pong'\n"

# section: the switch that opens it
SECTION_ACCESS = {
    "models": "Models Access",
    "knowledge": "Knowledge Access",
    "prompts": "Prompts Access",
    "tools": "Tools Access",
    "skills": "Skills Access",
}

NO_PERMISSION = "You do not have permission to access this resource."
# the other sections open their create form in a dialog over the list
CREATE_OPENS_A_PAGE = ("models", "tools", "skills")

# section: (Import switch, Export switch); Knowledge has neither
SECTION_IO = {
    "models": ("Import Models", "Export Models"),
    "prompts": ("Import Prompts", "Export Prompts"),
    "tools": ("Import Tools", "Export Tools"),
    "skills": ("Import Skills", "Export Skills"),
}


def save_default_permissions(page: Page, switches: dict[str, bool]) -> None:
    """Set each switch in the Default permissions dialog, in order, and save."""
    dialog = default_permissions(page)
    for switch, turn_on in switches.items():
        target = dialog.get_by_role("switch", name=switch, exact=True)
        if (target.get_attribute("aria-checked") == "true") != turn_on:
            target.click()
        expect(target).to_have_attribute("aria-checked", "true" if turn_on else "false")
    dialog.get_by_role("button", name="Save").click()
    expect(dialog).to_be_hidden()
    expect(page.get_by_text("Default permissions updated successfully").last).to_be_visible()


def open_section(page: Page, section: str) -> None:
    page.goto(f"/workspace/{section}")


@pytest.fixture
def switch_defaults(page_for, admin, preserve) -> Callable[[dict[str, bool]], None]:
    preserve("permissions")
    admin_page = page_for(admin, path=GROUPS)

    def switch(switches: dict[str, bool]) -> None:
        save_default_permissions(admin_page, switches)

    return switch


@pytest.fixture
def notes_on(admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config").json()
        saved = client.post("/api/v1/auths/admin/config", json={**current, "ENABLE_NOTES": True})
    saved.raise_for_status()


def test_every_section_switched_on_offers_its_create_button(switch_defaults, page_for, make_user):
    switch_defaults({switch: True for switch in SECTION_ACCESS.values()})
    sections = list(SECTION_ACCESS)
    page = page_for(make_user(), path=f"/workspace/{sections[0]}")

    for index, section in enumerate(sections):
        if index:
            open_section(page, section)

        expect(page.get_by_role("button", name="Create", exact=True), section).to_be_visible()
        if section in SECTION_IO:
            # with Import and Export off the create button has no menu beside it
            expect(page.get_by_label("Open create menu"), section).to_have_count(0)
        page.get_by_role("button", name="Create", exact=True).click()
        if section in CREATE_OPENS_A_PAGE:
            expect(page).to_have_url(re.compile(rf"/workspace/{section}/create$"))
        else:
            expect(page.get_by_role("dialog")).to_be_visible()


def test_every_section_switched_back_off_is_closed_and_has_no_create_button(
    switch_defaults, page_for, make_user
):
    switch_defaults({switch: True for switch in SECTION_ACCESS.values()})
    switch_defaults({switch: False for switch in SECTION_ACCESS.values()})
    sections = list(SECTION_ACCESS)
    page = page_for(make_user(), path=f"/workspace/{sections[0]}")

    for index, section in enumerate(sections):
        if index:
            open_section(page, section)

        denied = page.get_by_role("tabpanel").get_by_text(NO_PERMISSION, exact=True)
        expect(denied, section).to_be_visible()
        expect(page.get_by_role("button", name="Create", exact=True), section).to_have_count(0)


def create_menu_entries(
    page: Page, section: str, *, navigate: bool = True
) -> tuple[Locator, Locator]:
    if navigate:
        open_section(page, section)
    page.get_by_label("Open create menu").click()
    menu = page.get_by_role("menu")
    # skills import JSON, ZIP or Markdown files, so their entry is just Import
    import_label = "Import" if section == "skills" else "Import JSON"
    return (
        menu.get_by_role("menuitem", name=import_label, exact=True),
        menu.get_by_role("menuitem", name="Export JSON"),
    )


def all_io(turn_on: bool) -> dict[str, bool]:
    return {name: turn_on for switches in SECTION_IO.values() for name in switches}


def test_every_import_and_export_switched_on_adds_its_menu_entries(
    switch_defaults, page_for, make_user
):
    switch_defaults({**{switch: True for switch in SECTION_ACCESS.values()}, **all_io(True)})
    sections = list(SECTION_IO)
    page = page_for(make_user(), path=f"/workspace/{sections[0]}")

    for index, section in enumerate(sections):
        importing, exporting = create_menu_entries(page, section, navigate=bool(index))

        expect(importing, f"{section} import").to_be_visible()
        expect(exporting, f"{section} export").to_be_visible()


def test_the_skills_import_alone_adds_a_plain_import_entry(switch_defaults, page_for, make_user):
    switch_defaults({SECTION_ACCESS["skills"]: True, SECTION_IO["skills"][0]: True})
    page = page_for(make_user(), path="/workspace/skills")

    importing, exporting = create_menu_entries(page, "skills", navigate=False)

    expect(importing).to_be_visible()
    expect(exporting).to_have_count(0)


def test_every_import_and_export_switched_back_off_leaves_the_menu(
    switch_defaults, page_for, make_user
):
    switch_defaults({**{switch: True for switch in SECTION_ACCESS.values()}, **all_io(True)})
    switch_defaults(all_io(False))
    sections = list(SECTION_IO)
    page = page_for(make_user(), path=f"/workspace/{sections[0]}")

    for index, section in enumerate(sections):
        if index:
            open_section(page, section)

        expect(page.get_by_role("button", name="Create", exact=True), section).to_be_visible()
        expect(page.get_by_label("Open create menu"), section).to_have_count(0)


def _create(account: Actor, path: str, form: dict) -> dict:
    with account.client() as client:
        created = client.post(path, json=form)
    assert created.status_code == 200, created.text
    return created.json()


def _model(owner: Actor) -> str:
    model_id = f"shared-{uuid.uuid4().hex[:8]}"
    form = {"id": model_id, "base_model_id": MOCK_MODEL_ID, "name": model_id, "meta": {}}
    _create(owner, "/api/v1/models/create", {**form, "params": {}})
    return f"/workspace/models/edit?id={model_id}"


def _prompt(owner: Actor) -> str:
    suffix = uuid.uuid4().hex[:8]
    form = {"command": f"shared{suffix}", "name": f"Shared {suffix}", "content": "Say hello."}
    return f"/workspace/prompts/{_create(owner, '/api/v1/prompts/create', form)['id']}"


def _knowledge(owner: Actor) -> str:
    form = {"name": f"Shared {uuid.uuid4().hex[:8]}", "description": ""}
    return f"/workspace/knowledge/{_create(owner, '/api/v1/knowledge/create', form)['id']}"


def _tool(owner: Actor) -> str:
    tool_id = f"shared_tool_{uuid.uuid4().hex[:8]}"
    form = {"id": tool_id, "name": tool_id, "content": TOOL_SOURCE, "meta": {"description": "x"}}
    _create(owner, "/api/v1/tools/create", form)
    return f"/workspace/tools/edit?id={tool_id}"


def _skill(owner: Actor) -> str:
    skill_id = f"shared-skill-{uuid.uuid4().hex[:8]}"
    form = {"id": skill_id, "name": skill_id, "content": "Be brief.", "meta": {}, "is_active": True}
    _create(owner, "/api/v1/skills/create", form)
    return f"/workspace/skills/edit?id={skill_id}"


def _note(owner: Actor) -> str:
    form = {"title": f"Shared {uuid.uuid4().hex[:8]}", "data": {"content": {"md": "Berth 4."}}}
    return f"/notes/{_create(owner, '/api/v1/notes/create', form)['id']}"


# kind: (create an item and name its page, section switch or None, Sharing switch, Public switch)
SHARED_KINDS = {
    "models": (_model, "Models Access", "Models Sharing", "Models Public Sharing"),
    "prompts": (_prompt, "Prompts Access", "Prompts Sharing", "Prompts Public Sharing"),
    "knowledge": (_knowledge, "Knowledge Access", "Knowledge Sharing", "Knowledge Public Sharing"),
    "tools": (_tool, "Tools Access", "Tools Sharing", "Tools Public Sharing"),
    "skills": (_skill, "Skills Access", "Skills Sharing", "Skills Public Sharing"),
    "notes": (_note, None, "Notes Sharing", "Notes Public Sharing"),
}


def expect_item_page(page: Page, kind: str) -> None:
    """Wait for the header that holds the Access button on an item page already open."""
    if kind == "notes":
        expect(page.get_by_role("main").get_by_text("Berth 4.")).to_be_visible()
    else:
        expect(page.get_by_role("button", name="Back", exact=True)).to_be_visible()


def open_item_page(page: Page, owner: Actor, kind: str) -> None:
    """Open a fresh item `owner` owns and wait for the header that holds its Access button."""
    page.goto(SHARED_KINDS[kind][0](owner))
    expect_item_page(page, kind)


def access_entry(page: Page, kind: str) -> Locator:
    """What opens the item's Access dialog: the page's Access button, or Access in a note's menu."""
    if kind == "notes":
        return note_access_entry(page)
    return page.get_by_role("button", name="Access", exact=True)


def access_dialog(page: Page, kind: str) -> Locator:
    """The Access dialog of the item page already open in `page`."""
    expect_item_page(page, kind)
    access_entry(page, kind).click()
    return page.get_by_role("dialog").filter(has_text="Access Control")


def open_access_dialog(page: Page, owner: Actor, kind: str) -> Locator:
    """The Access dialog of a fresh item `owner` owns, opened from the item's own page."""
    page.goto(SHARED_KINDS[kind][0](owner))
    return access_dialog(page, kind)


def sharing_switches(kind: str, *names: int) -> dict[str, bool]:
    """The Workspace Access switch (when the kind has one) and the Sharing switches, all on."""
    _, section, sharing, public = SHARED_KINDS[kind]
    switches = {section: True} if section else {}
    return {**switches, **{(sharing, public)[name]: True for name in names}}


@pytest.fixture
def owner_after(switch_defaults, make_user, notes_on):
    """`owner_after(switches)` saves the switches in the dialog and returns a fresh user."""

    def make(switches: dict[str, bool]) -> Actor:
        switch_defaults(switches)
        return make_user()

    return make


def every_kind(*names: int) -> dict[str, bool]:
    """The Workspace Access and Sharing switches of every kind, all on."""
    return {name: True for kind in SHARED_KINDS for name in sharing_switches(kind, *names)}


def test_sharing_switched_on_offers_add_access_but_not_public(owner_after, page_for):
    owner = owner_after(every_kind(0))
    kinds = list(SHARED_KINDS)
    page = page_for(owner, path=SHARED_KINDS[kinds[0]][0](owner))

    for index, kind in enumerate(kinds):
        dialog = open_access_dialog(page, owner, kind) if index else access_dialog(page, kind)

        expect(dialog.get_by_role("button", name="Add Access"), kind).to_be_visible()
        expect(visibility_choices(dialog), kind).to_have_text(["Private"])


def test_public_sharing_switched_on_offers_public(owner_after, page_for):
    owner = owner_after(every_kind(0, 1))
    kinds = list(SHARED_KINDS)
    page = page_for(owner, path=SHARED_KINDS[kinds[0]][0](owner))

    for index, kind in enumerate(kinds):
        dialog = open_access_dialog(page, owner, kind) if index else access_dialog(page, kind)

        expect(dialog.get_by_role("button", name="Add Access"), kind).to_be_visible()
        expect(visibility_choices(dialog), kind).to_have_text(["Private", "Public"])


def test_public_sharing_switched_back_off_withdraws_public_only(
    owner_after, switch_defaults, page_for
):
    owner = owner_after(every_kind(0, 1))
    switch_defaults({SHARED_KINDS[kind][3]: False for kind in SHARED_KINDS})
    kinds = list(SHARED_KINDS)
    page = page_for(owner, path=SHARED_KINDS[kinds[0]][0](owner))

    for index, kind in enumerate(kinds):
        dialog = open_access_dialog(page, owner, kind) if index else access_dialog(page, kind)

        expect(dialog.get_by_role("button", name="Add Access"), kind).to_be_visible()
        expect(visibility_choices(dialog), kind).to_have_text(["Private"])


def test_sharing_switched_back_off_withdraws_the_access_button(
    owner_after, switch_defaults, page_for
):
    owner = owner_after(every_kind(0, 1))
    switch_defaults({SHARED_KINDS[kind][2]: False for kind in SHARED_KINDS})
    kinds = list(SHARED_KINDS)
    page = page_for(owner, path=SHARED_KINDS[kinds[0]][0](owner))

    for index, kind in enumerate(kinds):
        if index:
            open_item_page(page, owner, kind)
        else:
            expect_item_page(page, kind)

        expect(access_entry(page, kind), kind).to_have_count(0)


GRANT_SWITCHES = {"users": "Allow Sharing With Users", "groups": "Allow Sharing With Groups"}


@pytest.fixture
def picker_for(owner_after, page_for, admin, make_user):
    """`picker_for(switches)` opens a prompt's Add Access picker as a fresh user.

    The picker is searched for a token that one group and one user both carry in their names.
    """

    def open_picker(switches: dict[str, bool]) -> Locator:
        group_id = make_group(admin, [])
        with admin.client() as client:
            group_name = client.get(f"/api/v1/groups/id/{group_id}").json()["name"]
            member = make_user(name=f"Member {group_name.split()[-1]}")
            owner = owner_after({**sharing_switches("prompts", 0), **switches})
            # the picker lists the groups its user belongs to
            members = {"user_ids": [member.id, owner.id]}
            client.post(f"/api/v1/groups/id/{group_id}/users/add", json=members).raise_for_status()
        prompt_path = SHARED_KINDS["prompts"][0](owner)
        dialog = access_dialog(page_for(owner, path=prompt_path), "prompts")
        dialog.get_by_role("button", name="Add Access").click()
        picker = dialog.page.get_by_role("dialog").filter(has_text="Add Access").last
        token = group_name.split()[-1]
        if switches.get(GRANT_SWITCHES["users"], True):
            with dialog.page.expect_response(lambda r: "/users/search" in r.url and token in r.url):
                picker.get_by_placeholder("Search").fill(token)
        else:
            # with users withdrawn the picker searches no users at all
            picker.get_by_placeholder("Search").fill(token)
        return picker

    return open_picker


def test_by_default_the_add_access_picker_lists_users_and_groups(picker_for):
    picker = picker_for({})

    expect(picker.get_by_text("Member", exact=False)).to_be_visible()
    expect(picker.get_by_text("Users", exact=True)).to_be_visible()
    expect(picker.get_by_text("Groups", exact=True)).to_be_visible()


@pytest.mark.parametrize(
    ("switch", "withdrawn", "kept"), [("users", "Users", "Groups"), ("groups", "Groups", "Users")]
)
def test_a_grant_switch_switched_off_removes_that_list_from_the_picker(
    switch, withdrawn, kept, picker_for
):
    picker = picker_for({GRANT_SWITCHES[switch]: False})

    expect(picker.get_by_text(kept, exact=True)).to_be_visible()
    expect(picker.get_by_text(withdrawn, exact=True)).to_have_count(0)
