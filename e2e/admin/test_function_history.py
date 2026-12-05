"""Journey: the admin function editor keeps, compares and restores a function's versions.

An admin opens a pipe from its row in Functions in the Settings dialog, edits its code and saves
with a message typed beside Save; the version dropdown in the editor header then lists that
message and the server holds it as Production. The older version shows its code read only and
Compare to current shows the removed and added lines. Set as Production puts the older code back
in the editor, editable again as Production, and in the stored function, and the next chat with
the pipe is answered by that code. An older version can be deleted from its menu and the
Production entry offers no delete.

On dev f28453104 the version dropdown lost its aria-label and is named by the version it
shows and then Select version, so the tests find it by its role and check that whole name.
The module was retargeted for ca16f2c57, which moved the editor into Functions in the Settings
dialog, where it opens in place of the list; it passes on dev 22fbeabe5 (3 of 3).

Discriminates: passes on the dev 206bf9723 build; one frontend build turns all three tests red: the
editor's restore no longer copying the restored code in (the editor and chat keep the new code),
the save sending no commit message (the dropdown lists no message), the compare asking for a
version against itself (no diff lines) and the version delete skipping its server call (the
version stays listed).
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor
from harness.plugins import installed_function
from utils.admin_areas import FUNCTIONS, admin_tab, function_row, functions
from utils.chat_ui import expect_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def clock_pipe(answer: str) -> str:
    return f'class Pipe:\n    async def pipe(self, body: dict) -> str:\n        return "{answer}"\n'


OLD_SOURCE = clock_pipe("High tide at nine.")
NEW_SOURCE = clock_pipe("High tide at ten.")


def _function(admin: Actor, function_id: str) -> dict:
    with admin.client() as client:
        return client.get(f"/api/v1/functions/id/{function_id}").json()


def _history(admin: Actor, function_id: str) -> list[dict]:
    with admin.client() as client:
        return client.get(f"/api/v1/functions/id/{function_id}/history").json()


def _version_picker(editor: Locator) -> Locator:
    """The header's version dropdown, named by the version it shows and then Select version."""
    return editor.get_by_role("button", name=re.compile(r"Select version$"))


def _code(editor: Locator) -> Locator:
    return editor.get_by_role("textbox", name="Code Editor")


def _version(page: Page, label: str):
    return page.get_by_role("menuitemradio", name=label)


def _open_editor(page: Page, function_id: str) -> Locator:
    """The editor of the function, opened from its row in the Functions tab open in `page`."""
    settings = functions(page)
    settings.get_by_role("textbox", name="Search Functions").fill(function_id)
    row = function_row(settings, function_id)
    row.get_by_role("button", name=function_id, exact=True).click()
    editor = admin_tab(page, "Functions")
    expect(_code(editor)).to_contain_text("class Pipe")
    return editor


def _save_a_new_version(page: Page, function_id: str) -> Locator:
    """The editor of the function, after saving NEW_SOURCE in it with the message Later tide."""
    editor = _open_editor(page, function_id)
    expect(_version_picker(editor)).to_have_accessible_name("Production Select version")
    _code(editor).click()
    page.keyboard.press("ControlOrMeta+A")
    page.keyboard.insert_text(NEW_SOURCE)
    editor.get_by_label("Describe this change").fill("Later tide")
    editor.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_text("Function updated successfully")).to_be_visible()
    expect(editor.get_by_label("Describe this change")).to_have_value("")
    return editor


def test_a_saved_edit_is_listed_by_its_message_and_is_production(page_for, admin):
    with installed_function(admin, OLD_SOURCE) as function_id:
        first = _function(admin, function_id)["version_id"]
        page = page_for(admin, path=FUNCTIONS)
        editor = _save_a_new_version(page, function_id)

        _version_picker(editor).click()
        expect(_version(page, "Production")).to_contain_text("Later tide")
        expect(_version(page, first[:7])).to_be_visible()
        stored = _function(admin, function_id)
        assert stored["content"] == NEW_SOURCE
        versions = _history(admin, function_id)
        assert [(v["commit_message"], v["id"] == stored["version_id"]) for v in versions] == [
            ("Later tide", True),
            (None, False),
        ]


def test_the_older_version_compares_to_production_and_set_as_production_restores_it(
    page_for, admin
):
    with installed_function(admin, OLD_SOURCE) as function_id:
        first = _function(admin, function_id)["version_id"]
        page = page_for(admin, path=FUNCTIONS)
        editor = _save_a_new_version(page, function_id)

        _version_picker(editor).click()
        _version(page, first[:7]).click()
        expect(_code(editor)).to_contain_text("High tide at nine.")
        expect(_code(editor)).to_have_attribute("contenteditable", "false")
        editor.get_by_role("button", name="Compare to current").click()
        diff = editor.get_by_role("region", name="Compare to current")
        expect(diff.get_by_text('return "High tide at nine."')).to_be_visible()
        expect(diff.get_by_text('return "High tide at ten."')).to_be_visible()

        editor.get_by_role("button", name="Set as Production").click()
        expect(page.get_by_text("Production version updated")).to_be_visible()
        expect(_version_picker(editor)).to_have_accessible_name("Production Select version")
        expect(_code(editor)).to_contain_text("High tide at nine.")
        expect(_code(editor)).to_have_attribute("contenteditable", "true")
        stored = _function(admin, function_id)
        assert stored["content"] == OLD_SOURCE
        assert stored["version_id"] == first

        page.goto(f"/?models={function_id}")
        send(page, "when is high tide?")
        expect_reply(page, "High tide at nine.")


def test_an_older_version_can_be_deleted_but_the_production_one_cannot(page_for, admin):
    with installed_function(admin, OLD_SOURCE) as function_id:
        first = _function(admin, function_id)["version_id"]
        page = page_for(admin, path=FUNCTIONS)
        editor = _save_a_new_version(page, function_id)

        _version_picker(editor).click()
        expect(_version(page, first[:7])).to_be_visible()
        production_row = _version(page, "Production").locator("..")
        expect(production_row.get_by_label("More Options")).to_have_count(0)

        page.get_by_label("More Options").click()
        page.get_by_role("menuitem", name="Delete", exact=True).click()
        dialog = page.get_by_role("dialog", name="Delete Version")
        dialog.get_by_role("button", name="Delete").click()
        expect(page.get_by_text("Version deleted")).to_be_visible()

        _version_picker(editor).click()
        expect(_version(page, "Production")).to_be_visible()
        expect(_version(page, first[:7])).to_have_count(0)
        assert [v["commit_message"] for v in _history(admin, function_id)] == ["Later tide"]
