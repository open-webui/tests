"""Journey: an admin switches, deletes, exports and imports functions from Settings > Functions.

A global filter that signs every reply stops signing once its switch in the list is turned off,
and once Global is turned off in its menu. Delete in the menu, after a confirmation, removes the
function and its effect. Export JSON downloads every function with its source, and importing
that file, after the warning is confirmed, brings a deleted function back. The list moved from
the Admin Panel into the Settings dialog in dev ca16f2c57.

Discriminates: passes on dev 30f3f6a8f; in a frontend build whose list switch, Global toggle and
delete skip their requests and whose Export JSON saves an empty list, every test but the signed
baseline fails.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.plugins import installed_function
from harness.socket_client import connected
from utils.admin_areas import FUNCTIONS, function_row, functions, open_functions
from utils.chat_ui import expect_reply, last_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

BASE_REPLY = "The ferry leaves at noon."
SIGNATURE = "[filed by the harbour office]"
SIGNED_REPLY = f"{BASE_REPLY} {SIGNATURE}"
CHAT_URL = re.compile(r"/c/[0-9a-f-]+$")
SIGNING_FILTER = f"""class Filter:
    async def outlet(self, body: dict) -> dict:
        reply = body["messages"][-1]
        reply["content"] += " {SIGNATURE}"
        for item in reply.get("output") or []:
            if item.get("type") == "message":
                item["content"][-1]["text"] += " {SIGNATURE}"
        return body
"""


@pytest.fixture
def signing_filter(admin):
    with installed_function(admin, SIGNING_FILTER, is_global=True) as function_id:
        yield function_id


def function_card(page: Page, function_id: str) -> Locator:
    card = function_row(functions(page), function_id)
    expect(card).to_be_visible()
    return card


def open_menu(page: Page, card: Locator) -> Locator:
    card.get_by_role("button", name="More", exact=True).first.click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Edit")).to_be_visible()
    return menu


def expect_unsigned_reply(page_for, make_user, upstream, question: str) -> None:
    person = make_user()
    with connected(person) as socket:
        page = page_for(person)
        upstream.queue(reply.text(BASE_REPLY, match=reply.answering(question)))
        send(page, question)
        expect(page).to_have_url(CHAT_URL)
        chat_id = page.url.rsplit("/", 1)[-1]
        # Wait for the chat task to close so any outlet filter would have run first.
        socket.wait_for(chat_id, "chat:active", active=False)
    expect_reply(page, BASE_REPLY)
    assert SIGNATURE not in last_reply(page).inner_text()
    with person.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}")
    assert stored.status_code == 200, stored.text
    assert SIGNATURE not in json.dumps(stored.json())


def test_a_global_filter_signs_a_users_reply(page_for, make_user, upstream, signing_filter):
    question = "When does the ferry leave?"
    page = page_for(make_user())
    upstream.queue(reply.text(BASE_REPLY, match=reply.answering(question)))
    send(page, question)

    expect_reply(page, SIGNED_REPLY)


def test_a_filter_switched_off_in_the_list_stops_signing(
    page_for, admin, make_user, upstream, signing_filter
):
    admin_page = page_for(admin, path=FUNCTIONS)
    switch = function_card(admin_page, signing_filter).get_by_role("switch")
    with admin_page.expect_response(
        lambda response: (
            response.url.endswith(f"/api/v1/functions/id/{signing_filter}/toggle") and response.ok
        )
    ):
        switch.click()
    expect(switch).not_to_be_checked()

    expect_unsigned_reply(page_for, make_user, upstream, "When does the ferry leave today?")


def test_a_filter_no_longer_global_stops_signing(
    page_for, admin, make_user, upstream, signing_filter
):
    admin_page = page_for(admin, path=FUNCTIONS)
    menu = open_menu(admin_page, function_card(admin_page, signing_filter))
    menu.get_by_role("switch").click()
    expect(admin_page.get_by_text("Filter is now globally disabled")).to_be_visible()

    expect_unsigned_reply(page_for, make_user, upstream, "When does the last ferry leave?")


def test_a_deleted_function_leaves_the_list_and_stops_signing(
    page_for, admin, make_user, upstream, signing_filter
):
    admin_page = page_for(admin, path=FUNCTIONS)
    card = function_card(admin_page, signing_filter)
    open_menu(admin_page, card).get_by_role("menuitem", name="Delete").click()
    admin_page.get_by_role("dialog", name="Delete function?").get_by_role(
        "button", name="Confirm"
    ).click()

    expect(admin_page.get_by_text("Function deleted successfully")).to_be_visible()
    expect(card).to_have_count(0)
    expect_unsigned_reply(page_for, make_user, upstream, "When does the morning ferry leave?")


def test_an_exported_function_comes_back_through_import(page_for, admin, make_user, upstream):
    name = f"Signer {uuid.uuid4().hex[:6]}"
    with installed_function(admin, SIGNING_FILTER, is_global=True) as function_id:
        admin_page = page_for(admin, path=FUNCTIONS)
        function_card(admin_page, function_id)
        with admin_page.expect_download() as downloaded:
            admin_page.get_by_label("Open create menu").click()
            admin_page.get_by_role("menuitem", name="Export JSON").click()
        exported = json.loads(Path(downloaded.value.path()).read_text())
        [saved] = [entry for entry in exported if entry["id"] == function_id]
        assert saved["content"] == SIGNING_FILTER
        with admin.client() as client:
            client.delete(f"/api/v1/functions/id/{function_id}/delete").raise_for_status()

        open_functions(admin_page)
        with admin_page.expect_file_chooser() as chooser:
            admin_page.get_by_label("Open create menu").click()
            admin_page.get_by_role("menuitem", name="Import JSON").click()
        chooser.value.set_files(
            files=[
                {
                    "name": f"{name}.json",
                    "mimeType": "application/json",
                    "buffer": json.dumps([saved]).encode(),
                }
            ]
        )
        warning = admin_page.get_by_role("dialog", name="Confirm your action")
        expect(warning).to_contain_text("Functions allow arbitrary code execution.")
        warning.get_by_role("button", name="Confirm").click()

        expect(admin_page.get_by_text("Functions imported successfully")).to_be_visible()
        open_functions(admin_page)
        expect(function_card(admin_page, function_id)).to_be_visible()
        with admin.client() as client:
            restored = client.get(f"/api/v1/functions/id/{function_id}")
        assert restored.status_code == 200, restored.text
        assert restored.json()["content"] == SIGNING_FILTER
