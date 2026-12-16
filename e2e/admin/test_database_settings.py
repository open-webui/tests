"""Journey: an admin backs up and restores the instance from Admin Settings > Database.

Export Config downloads every stored setting as JSON, with what the admin saved elsewhere in it.
Import Config takes such a file back: an exported file with one setting changed is applied, so
a feature it switches off leaves every user's menu (Notes, which is the user menu's Library
while Canvas and Artifacts are off), while the admin stays signed in. The export section
downloads every account's chats as JSON, the accounts as CSV and, on SQLite, the database file
itself.

Discriminates: passes on dev 30f3f6a8f; in a frontend build whose Export Config saves an empty
object, whose All Chats export saves an empty list, whose Users export drops the rows and whose
Import Config posts an empty config, every test but the database download fails. The import test
looks for the Library entry since 8a0ea3d55 (with Canvas and Artifacts off after e6e9287308
flipped both to on by default) and passes on dev 73cc89edb.
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import backends
from utils.chat_ui import chat_input
from utils.setting_rows import setting_button
from utils.user_menu import settings_item, user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"


def open_database_settings(page_for, admin) -> tuple[Page, Locator]:
    page = page_for(admin, path="/admin/settings/db")
    settings = page.get_by_role("dialog")
    expect(settings.get_by_text("Export Config", exact=True)).to_be_visible()
    return page, settings


def download(page: Page, button: Locator) -> bytes:
    with page.expect_download() as downloaded:
        button.click()
    return Path(downloaded.value.path()).read_bytes()


def save_admin_config(admin, **values) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**current, **values})
    saved.raise_for_status()


def library_link(page: Page) -> Locator:
    """The Library entry of the user menu, opened once the menu's Settings entry is there.

    Since 8a0ea3d55 and c1924b58f5 it holds Notes, Canvas and Artifacts, so with Canvas and
    Artifacts off it is there for Notes alone.
    """
    expect(chat_input(page)).to_be_visible()
    user_menu_trigger(page).click()
    menu = page.get_by_role("menu")
    expect(settings_item(page)).to_be_visible()
    return menu.get_by_role("menuitem", name="Library", exact=True)


def test_export_config_downloads_what_the_admin_saved(page_for, admin, preserve):
    preserve("admin_config")
    watermark = f"Exported watermark {uuid.uuid4().hex[:6]}"
    save_admin_config(admin, RESPONSE_WATERMARK=watermark, ENABLE_NOTES=True)
    page, settings = open_database_settings(page_for, admin)

    exported = json.loads(download(page, setting_button(settings, "Export Config")))

    assert exported["ui.watermark"] == watermark
    assert exported["notes.enable"] is True


def test_an_imported_config_switches_notes_off_for_users(
    page_for, admin, make_user, preserve, tmp_path
):
    preserve("admin_config")
    save_admin_config(admin, ENABLE_NOTES=True, ENABLE_CANVAS=False, ENABLE_ARTIFACTS=False)
    user_page = page_for(make_user())
    expect(library_link(user_page)).to_be_visible()
    page, settings = open_database_settings(page_for, admin)
    exported = json.loads(download(page, setting_button(settings, "Export Config")))
    edited = tmp_path / "config.json"
    edited.write_text(json.dumps({**exported, "notes.enable": False}))

    with page.expect_file_chooser() as chooser:
        setting_button(settings, "Import Config").click()
    chooser.value.set_files(edited)

    expect(page.get_by_text("Config imported successfully")).to_be_visible()
    page.goto("/")
    expect(chat_input(page)).to_be_visible()
    user_page.reload()
    expect(library_link(user_page), "Notes is still offered after the import").to_have_count(0)


def test_all_chats_export_holds_every_accounts_chat(page_for, admin, make_user):
    title = f"Lighthouse log {uuid.uuid4().hex[:6]}"
    with make_user().client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": {"title": title}})
    assert created.status_code == 200, created.text
    page, settings = open_database_settings(page_for, admin)

    exported = json.loads(download(page, setting_button(settings, "All Chats")))

    assert title in [chat["title"] for chat in exported]


def test_users_export_lists_every_account(page_for, admin, make_user):
    account = make_user(name="Keeper Export")
    page, settings = open_database_settings(page_for, admin)

    exported = download(page, setting_button(settings, "Users")).decode()

    rows = list(csv.DictReader(io.StringIO(exported)))
    expected = {"id": account.id, "name": "Keeper Export", "email": account.email, "role": "user"}
    assert expected in rows


@pytest.mark.skipif(backends.DATABASE != "sqlite", reason="only a SQLite database is downloaded")
def test_the_database_download_is_the_sqlite_file(page_for, admin):
    page, settings = open_database_settings(page_for, admin)

    downloaded = download(page, setting_button(settings, "Database"))

    assert downloaded.startswith(b"SQLite format 3\x00")
