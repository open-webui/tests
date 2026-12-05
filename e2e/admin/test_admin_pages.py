"""Journey: an admin adds a connection, an account and a group from the admin settings.

On Connections the admin adds an OpenAI connection pointing at a local listener, and the
listener's model shows in the chat's model selector. On Users the admin adds an account through
the form, which can then sign in, and changes its role; the new role is there after a reload. On
Groups the admin creates a group and ticks a member, and the group counts that member after a
reload (as a direct member since d4c561d9f). Each test works as a fresh admin.

Discriminates: passes on dev ac00d40e3; in a backend copy, with `/openai/config/update` storing
only the first base URL the connection test fails (the selector never offers the listener's
model), with the user update route dropping `role` the users test fails after the reload, and
with a group's add-users route adding nobody the group test fails (0 members).
Retargeted for 6e3e87b11, which shows a saved connection's address as a button, and for
792dcb2ff, which adds a connection through a menu of kinds and badges the row with its type,
and for ca16f2c57, which moves Users and Groups into the Settings dialog. Both reloads stay red on
dev until the fix for #35728 (PR #35729), as a reloaded Settings address drops to the chat.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import sign_in
from harness.listener import json_answer
from utils import admin_areas
from utils.admin_connections import add_connection, admin_connections, connection_address
from utils.user_roles import expect_role, role_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

OPENAI_CONFIG = ("/openai/config", "/openai/config/update")
LISTENER_MODEL = "harbor-model"


def _admin_page(make_user, page_for, path: str) -> Page:
    """A fresh admin's page on `path`, so nothing here touches the shared admin's settings."""
    return page_for(make_user(role="admin"), path=path)


def test_an_added_connection_offers_its_models_in_the_selector(
    make_user, page_for, listener, preserve
):
    preserve(OPENAI_CONFIG)
    models = {"object": "list", "data": [{"id": LISTENER_MODEL, "object": "model"}]}
    listener.route("GET", "/v1/models", json_answer(models))

    admin_page = page_for(make_user(role="admin"), path="/admin/settings/connections")
    settings = admin_connections(admin_page)
    adding = add_connection(settings, "OpenAI-Compatible (Chat Completions)")
    adding.get_by_role("combobox", name="URL").fill(f"{listener.base_url}/v1")
    adding.get_by_role("textbox", name="API Key").fill("sk-local")
    adding.get_by_role("button", name="Save").click()
    expect(connection_address(admin_page, f"{listener.base_url}/v1")).to_contain_text(
        "Chat Completions"
    )

    admin_page.goto("/")
    admin_page.get_by_role("button", name=re.compile("^Selected model")).click()
    available = admin_page.get_by_role("listbox", name="Available models")
    expect(available.get_by_role("option", name=f"Select {LISTENER_MODEL} model")).to_be_visible()
    assert listener.requests_to("/v1/models")


def test_an_added_account_signs_in_and_keeps_a_changed_role(make_user, page_for, instance):
    suffix = uuid.uuid4().hex[:8]
    email, password = f"added-{suffix}@example.com", "addedpassword123"
    admin_page = _admin_page(make_user, page_for, admin_areas.USERS)
    users = admin_areas.users(admin_page)
    users.get_by_role("button", name="Add User").click()
    form = admin_page.get_by_role("dialog").filter(has_text="Add User")
    form.get_by_role("textbox", name="Name").fill(f"Added {suffix}")
    form.get_by_role("textbox", name="Email").fill(email)
    form.get_by_role("textbox", name="Enter Your Password").fill(password)
    form.get_by_role("button", name="Save").click()

    users.get_by_role("textbox", name="Search").fill(email)
    row = admin_areas.user_row(users, email)
    expect_role(row, "user")
    assert sign_in(instance, email, password)

    role_button(row).click()
    editing = admin_page.get_by_role("dialog").filter(has_text="Edit User")
    editing.get_by_role("combobox", name="Role").select_option(label="Pending")
    editing.get_by_role("button", name="Save").click()
    expect(editing).to_be_hidden()

    admin_page.reload()
    users = admin_areas.users(admin_page)
    users.get_by_role("textbox", name="Search").fill(email)
    expect_role(admin_areas.user_row(users, email), "pending")


@pytest.fixture
def group_name(admin):
    name = f"Crew {uuid.uuid4().hex[:6]}"
    yield name
    with admin.client() as client:
        for group in client.get("/api/v1/groups/").json():
            if group["name"] == name:
                client.delete(f"/api/v1/groups/id/{group['id']}/delete")


def _search_group(groups: Locator, name: str, members: int) -> Locator:
    """The group's row in the searched list, once its Members column reads `members`."""
    groups.get_by_role("textbox", name="Search Groups").fill(name)
    row = admin_areas.group_row(groups, name)
    expect(row.get_by_role("cell").nth(1)).to_have_text(str(members))
    return row


def test_a_new_group_keeps_the_member_ticked_in_it(make_user, page_for, group_name):
    member = make_user()
    admin_page = _admin_page(make_user, page_for, admin_areas.GROUPS)
    groups = admin_areas.groups(admin_page)
    groups.get_by_role("button", name="New Group").click()
    creating = admin_page.get_by_role("dialog", name="Add User Group")
    creating.get_by_role("textbox", name="Name", exact=True).fill(group_name)
    creating.get_by_role("button", name="Save").click()

    _search_group(groups, group_name, members=0).click()
    editing = admin_page.get_by_role("dialog", name="Edit User Group")
    editing.get_by_role("tab", name="Users").click()
    editing.get_by_role("textbox", name="Search").fill(member.name)
    with admin_page.expect_response(lambda response: response.url.endswith("/users/add")):
        editing.get_by_role("checkbox", name=member.name).click()

    admin_page.reload()
    expect(_search_group(admin_areas.groups(admin_page), group_name, members=1)).to_be_visible()
