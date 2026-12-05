"""Journey: the Web Search toggle of the chat input, and who it is offered to.

Turned on in the Integrations menu, Web Search shows as a chip by the input and the model is
offered `search_web` and `fetch_url`; clicking the chip turns it off again, and the next question
goes out without them. With Web Search withdrawn from the default permissions, a group whose
Permissions tab switches Web Search on gives it back to its members, who see the toggle and get
the search, while everyone else still has neither. A chat link carrying `web-search=true` gives a
user without the permission no search either. With Web Search in Chat set to Always in the
Interface settings every message is offered the search without the toggle. The engine is a local
one nobody needs to reach.

The chip shows only with Show Input Selections on (off by default since dev 834c47ee0), so the
chip test turns it on for its account.
Since dev ca16f2c57 Groups is a tab of the Settings dialog, its rows are named by the group alone
and the group editor's sections are tabs (8808e58a8).
Discriminates: passes on dev ebc6add67; run on a frontend build whose Web Search chip leaves the
toggle on and whose chat sends Web Search without the permission check, against a backend copy
that offers the web tools without the permission check and leaves the user's groups out of their
permissions, every test fails: the chip leaves the search on, the link searches, and the member
gets no toggle. The Always test fails on a frontend build that ignores the setting. The group
test, retargeted at Settings > Groups, passes on dev 22fbeabe5.

Every test except the chat link one (an address parameter of the page) runs in the main chat and
in a side chat (`utils/chat_surface.py`), the Always test in every way a side chat starts and
every state it can be in. A side chat ignored Always and searched only with the toggle on
(open-webui/open-webui#34033, fix PR open-webui/open-webui#34064); for it the dev c15f28649 build
is the mutant.
"""

from __future__ import annotations

import uuid
from typing import Iterator

import pytest
from playwright.sync_api import Page, expect

from harness import upstream as reply
from harness.actors import Actor
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results
from utils import admin_areas
from utils.chat_surface import EVERYWHERE, ChatSurface
from utils.chat_ui import expect_reply, open_integrations_menu, send, show_input_selections
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

WEB_TOOLS = {"search_web", "fetch_url"}
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"


@pytest.fixture
def web_search_on(admin, preserve, listener) -> None:
    preserve(RETRIEVAL_CONFIG, "permissions")
    with admin.client() as client:
        save_web_settings(client, **serve_search_results(listener, []))


@pytest.fixture
def withheld_by_default(admin, web_search_on) -> None:
    with admin.client() as client:
        current = client.get(DEFAULT_PERMISSIONS).json()
        withheld = {**current, "features": {**current["features"], "web_search": False}}
        client.post(DEFAULT_PERMISSIONS, json=withheld).raise_for_status()


@pytest.fixture
def crew(admin, make_user) -> Iterator[tuple[str, Actor]]:
    """A group of one member, with no permissions of its own yet; deleted afterwards."""
    member = make_user()
    name = f"Crew {uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post("/api/v1/groups/create", json={"name": name, "description": ""})
        assert created.status_code == 200, created.text
        group_id = created.json()["id"]
        added = client.post(
            f"/api/v1/groups/id/{group_id}/users/add", json={"user_ids": [member.id]}
        )
        assert added.status_code == 200, added.text
    yield name, member
    with admin.client() as client:
        client.delete(f"/api/v1/groups/id/{group_id}/delete")


def offered_tools(chat: Page | ChatSurface, upstream, question: str) -> set[str]:
    upstream.queue(reply.text("Calm seas.", match=reply.answering(question)))
    send(chat, question)
    expect_reply(chat, "Calm seas.")
    sent = next(filter(reply.answering(question), upstream.chat_requests()))
    return {tool["function"]["name"] for tool in sent.get("tools") or []}


def test_the_chip_by_the_input_turns_web_search_off_again(
    chat_for, make_user, upstream, web_search_on
):
    person = make_user()
    show_input_selections(person)
    chat = chat_for(person)
    page = chat.page
    toggle = open_integrations_menu(chat).get_by_role("menuitemcheckbox", name="Web Search")
    toggle.click()
    expect(toggle).to_have_attribute("aria-checked", "true")
    page.keyboard.press("Escape")

    tooltip_button(chat.panel.locator("form"), "Web Search").click()
    expect(
        open_integrations_menu(chat).get_by_role("menuitemcheckbox", name="Web Search")
    ).to_have_attribute("aria-checked", "false")
    page.keyboard.press("Escape")

    assert not WEB_TOOLS & offered_tools(chat, upstream, "Is the sea calm at the quay?")


# one model only: Always holds when every picked model can search, one or several alike
@pytest.mark.chat_surfaces(*EVERYWHERE)
def test_web_search_in_chat_always_offers_the_search_unasked(
    chat_for, make_user, upstream, web_search_on
):
    """In a side chat: open-webui/open-webui#34033."""
    person = make_user()
    with person.client() as client:
        saved = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"webSearch": "always"}}
        )
    assert saved.status_code == 200, saved.text
    chat = chat_for(person)

    offered = offered_tools(chat, upstream, "What is new at the harbour today?")

    assert WEB_TOOLS <= offered, f"Always gave the {chat.place} no web search, only {offered}"


def test_a_group_permission_gives_web_search_back_to_its_members(
    page_for, chat_for, admin, make_user, upstream, withheld_by_default, crew
):
    name, member = crew
    admin_page = page_for(admin, path=admin_areas.GROUPS)
    groups = admin_areas.groups(admin_page)
    groups.get_by_role("textbox", name="Search Groups").fill(name)
    admin_areas.group_row(groups, name).click()
    editing = admin_page.get_by_role("dialog", name="Edit User Group")
    editing.get_by_role("tab", name="Permissions", exact=True).click()
    web_search = editing.get_by_role("switch", name="Web Search", exact=True)
    if web_search.get_attribute("aria-checked") != "true":
        web_search.click()
    expect(web_search).to_have_attribute("aria-checked", "true")
    editing.get_by_role("button", name="Save").click()
    expect(admin_page.get_by_text("Group updated successfully")).to_be_visible()

    outsider = chat_for(make_user())
    expect(
        open_integrations_menu(outsider).get_by_role("menuitemcheckbox", name="Web Search")
    ).to_have_count(0)
    member_chat = chat_for(member)
    open_integrations_menu(member_chat).get_by_role("menuitemcheckbox", name="Web Search").click()
    member_chat.page.keyboard.press("Escape")

    assert WEB_TOOLS <= offered_tools(member_chat, upstream, "Is the sea calm at the slipway?")


def test_a_web_search_link_gives_no_search_without_the_permission(
    page_for, make_user, upstream, withheld_by_default
):
    page = page_for(make_user(), path=f"/?models={MOCK_MODEL_ID}&web-search=true")

    offered = offered_tools(page, upstream, "Is the sea calm at the harbour mouth?")

    assert not WEB_TOOLS & offered, f"a user without web search was offered {offered}"
