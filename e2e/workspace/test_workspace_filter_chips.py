"""Journey: narrowing a workspace page with the Filter menu's Owner and Tags, and undoing it.

On the Prompts page, Filter > Owner lists the people who own prompts the account can see, and
picking one shows a chip "Owner is <name>" above the list that keeps only that person's prompts.
Filter > Tags lists the tags in use, and picking one adds a chip "Tags is <tag>" that keeps only
the prompts with it, on top of the owner. Removing the Tags chip brings back the owner's other
prompts, and removing the Owner chip brings back everyone's, with no chip left.

Discriminates: passes on dev 55b4ea435; in a frontend build that does not send the picked owners
or tags with the list request, the Owner and Tags steps fail, and one whose chips do not undo
their filter fails the removal steps.
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor
from utils.filter_menu import choose_filter

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def _prompt(account: Actor, name: str, tags: list[str]) -> str:
    form = {"command": f"chips{uuid.uuid4().hex[:8]}", "name": name, "content": "Say hello."}
    with account.client() as client:
        created = client.post("/api/v1/prompts/create", json={**form, "tags": tags})
        assert created.status_code == 200, created.text
    return created.json()["id"]


def _listed(page: Page, name: str) -> Locator:
    return page.get_by_role("tabpanel").get_by_text(name, exact=True)


def _chip(page: Page, label: str) -> Locator:
    chips = page.locator("div").filter(has=page.get_by_role("button", name="Remove filter"))
    return chips.filter(has_text=re.compile(rf"^{label}\s+is\b")).last


def test_picking_an_owner_and_a_tag_narrows_the_list_and_removing_the_chips_restores_it(
    page_for, make_user
):
    mine, alice, bob = make_user(role="admin"), make_user(role="admin"), make_user(role="admin")
    run = uuid.uuid4().hex[:6]
    tag = f"harbour-{run}"
    names = {
        "mine": f"Harbour {run} mine",
        "alice tagged": f"Harbour {run} alice tagged",
        "alice plain": f"Harbour {run} alice plain",
        "bob tagged": f"Harbour {run} bob tagged",
    }
    owners = {"mine": mine, "alice tagged": alice, "alice plain": alice, "bob tagged": bob}
    tags = {"mine": [tag], "alice tagged": [tag], "alice plain": [], "bob tagged": [tag]}
    ids = {label: _prompt(owners[label], names[label], tags[label]) for label in names}
    try:
        page = page_for(mine, path="/workspace/prompts")
        main = page.get_by_role("main")
        search = page.get_by_role("textbox", name="Search Prompts")
        with page.expect_response(lambda response: "query=" in response.url):
            search.fill(f"Harbour {run}")
        for name in names.values():
            expect(_listed(page, name)).to_be_visible()

        choose_filter(main, "Owner", alice.name)
        expect(_chip(page, "Owner")).to_contain_text(alice.name)
        expect(_listed(page, names["alice tagged"])).to_be_visible()
        expect(_listed(page, names["alice plain"])).to_be_visible()
        for other in ("mine", "bob tagged"):
            expect(_listed(page, names[other])).to_have_count(0)

        choose_filter(main, "Tags", tag)
        expect(_chip(page, "Tags")).to_contain_text(tag)
        expect(_listed(page, names["alice tagged"])).to_be_visible()
        for other in ("alice plain", "mine", "bob tagged"):
            expect(_listed(page, names[other])).to_have_count(0)

        _chip(page, "Tags").get_by_role("button", name="Remove filter").click()
        expect(_chip(page, "Tags")).to_have_count(0)
        expect(_chip(page, "Owner")).to_contain_text(alice.name)
        expect(_listed(page, names["alice plain"])).to_be_visible()
        expect(_listed(page, names["alice tagged"])).to_be_visible()
        for other in ("mine", "bob tagged"):
            expect(_listed(page, names[other])).to_have_count(0)

        _chip(page, "Owner").get_by_role("button", name="Remove filter").click()
        expect(page.get_by_role("button", name="Remove filter")).to_have_count(0)
        for name in names.values():
            expect(_listed(page, name)).to_be_visible()
    finally:
        for label, prompt_id in ids.items():
            with owners[label].client() as client:
                client.delete(f"/api/v1/prompts/id/{prompt_id}/delete")
