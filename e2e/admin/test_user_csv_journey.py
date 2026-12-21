"""Journey: an admin imports accounts from a CSV file and the people in it sign in.

In Settings > Users, Add User > Import CSV takes a file of name, email, password and role. The
imported accounts show in the list with the roles the file gave them, and each signs in on the
auth page with the password from the file: a user reaches the chat, a pending account reaches the
"Account Activation Pending" screen and the wrong password is refused. Switching between Import
CSV and the form via Back or the breadcrumb keeps the dialog usable, and removing a selected file
chip disables Import and drops that file so a replacement file with the same name imports instead.
Each test works as a fresh admin on accounts of its own.

Discriminates: passes on dev ebc6add67 (retargeted for 324f48b25b); in a frontend copy, the import
sending every row with the role `user` turns the roles check red (the admin and pending rows show
"user"), and sending the email in the password column turns the sign-in check red (the file's
password is refused).
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import Page, expect

from utils.add_user_dialog import (
    add_user_dialog,
    import_csv_dialog,
    import_users_csv,
    open_import_csv,
    select_csv_file,
)
from utils.admin_areas import USERS, user_row, users
from utils.chat_ui import chat_input
from utils.user_roles import expect_role

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

PAGE_TIMEOUT_MS = 30_000


def _sign_in(page: Page, email: str, password: str) -> None:
    page.goto("/auth")
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password", exact=True).fill(password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def _forget_the_session(page: Page) -> None:
    """The browser forgets its session: the sign-in cookie and the token older releases kept."""
    page.context.clear_cookies()
    page.evaluate("localStorage.clear()")


def test_imported_accounts_show_their_roles_and_sign_in_with_the_csv_password(
    make_user, page_for, context
):
    suffix = uuid.uuid4().hex[:8]
    rows = [
        (f"Csv Member {suffix}", f"csv-member-{suffix}@example.com", f"member-pw-{suffix}", "user"),
        (f"Csv Boss {suffix}", f"csv-boss-{suffix}@example.com", f"boss-pw-{suffix}", "admin"),
        (f"Csv Wait {suffix}", f"csv-wait-{suffix}@example.com", f"wait-pw-{suffix}", "pending"),
    ]
    page = page_for(make_user(role="admin"), path=USERS)
    settings = users(page)

    importing = import_users_csv(
        settings,
        "\n".join(["Name,Email,Password,Role", *(",".join(row) for row in rows)]) + "\n",
    )
    expect(page.get_by_text("Successfully imported 3 users.")).to_be_visible()
    expect(importing).to_be_hidden()

    settings.get_by_role("textbox", name="Search").fill(suffix)
    for name, email, _, role in rows:
        row = user_row(settings, email)
        expect(row).to_contain_text(name)
        expect_role(row, role)

    visitor = context.new_page()
    (_, member_email, member_password, _), _, (_, wait_email, wait_password, _) = rows
    _sign_in(visitor, member_email, member_password)
    expect(chat_input(visitor)).to_be_visible(timeout=PAGE_TIMEOUT_MS)
    _forget_the_session(visitor)
    _sign_in(visitor, wait_email, wait_password)
    expect(visitor.get_by_text("Account Activation Pending")).to_be_visible(timeout=PAGE_TIMEOUT_MS)
    _forget_the_session(visitor)
    _sign_in(visitor, member_email, "not-the-password")
    expect(visitor.get_by_text("The email or password provided is incorrect.")).to_be_visible()
    expect(chat_input(visitor)).to_be_hidden()


def test_import_csv_view_switches_back_and_replaces_a_removed_file(make_user, page_for):
    suffix = uuid.uuid4().hex[:8]
    removed_email = f"removed-{suffix}@example.com"
    kept_email = f"kept-{suffix}@example.com"
    page = page_for(make_user(role="admin"), path=USERS)
    settings = users(page)

    importing = open_import_csv(settings)
    import_button = importing.get_by_role("button", name="Import", exact=True)
    picker = importing.get_by_role("button", name="Click here to select a csv file.")
    expect(import_button).to_be_disabled()

    importing.get_by_role("button", name="Back", exact=True).click()
    form = add_user_dialog(page)
    expect(form).to_be_visible()
    expect(form.get_by_role("button", name="Create", exact=True)).to_be_visible()

    form.get_by_role("button", name="Import CSV", exact=True).click()
    importing = import_csv_dialog(page)
    expect(importing).to_be_visible()

    select_csv_file(
        importing,
        f"Name,Email,Password,Role\nRemoved {suffix},{removed_email},removed-pw-1,user\n",
        filename="users.csv",
    )
    expect(picker).to_have_count(0)
    expect(import_button).to_be_enabled()

    importing.get_by_role("button", name="Remove", exact=True).click()
    expect(picker).to_be_visible()
    expect(import_button).to_be_disabled()

    importing.get_by_role("button", name="Add User", exact=True).click()
    expect(form).to_be_visible()
    form.get_by_role("button", name="Import CSV", exact=True).click()
    expect(importing).to_be_visible()

    select_csv_file(
        importing,
        f"Name,Email,Password,Role\nKept {suffix},{kept_email},kept-pw-1,admin\n",
        filename="users.csv",
    )
    import_button.click()
    expect(page.get_by_text("Successfully imported 1 users.")).to_be_visible()
    expect(importing).to_be_hidden()

    settings.get_by_role("textbox", name="Search").fill(suffix)
    kept_row = user_row(settings, kept_email)
    expect(kept_row).to_contain_text(f"Kept {suffix}")
    expect_role(kept_row, "admin")
    expect(user_row(settings, removed_email)).to_have_count(0)
