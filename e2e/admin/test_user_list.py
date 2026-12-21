"""Journey: an admin edits, deletes, searches and sorts accounts in Settings > Users.

The edit dialog changes an account's name, email, role and password at once: the list shows the
new name and role, the old credentials stop working, the new ones sign in through the auth page
and the promoted account opens Users. Deleting an account from its row's More menu takes it off
the list, also after a refresh, and its sign-in is refused. The search box narrows the list by
name or email, and the Name and Email column headers sort what is left, flipping direction on a
second click. "Sign out all devices" in the edit dialog, after a confirmation that says API keys
stay active, ends every session of that account: its open chat page says "Session expired. Please
sign in again." and shows the sign-in page without a reload, and signing in there returns to that
chat. Add User with the role Admin creates an account that signs in through the auth page and
opens Users, while an email already registered is refused in the dialog, which stays open, and no
second account appears. With "Create more" turned on, creating two accounts in a row keeps the
dialog open, clears Name, Email and Password, returns focus to Name, keeps the chosen role and
creates both accounts (retargeted for 324f48b25b). Each test works as a fresh admin
on accounts of its own. The edited and the added account use an email address with letters beyond
ASCII (the edited one in its domain too), which both dialogs and the sign-in page accept
(open-webui/open-webui#33681).

Discriminates: passes on dev 176d31d1d; in a frontend copy, the edit dialog sending the stored
role and no password turns the edit test red (the role stays user), the delete confirmation doing
nothing turns the delete test red (the row stays) and the Email header sorting by name turns the
sort test red; in a backend copy, the user search matching emails alone turns the search test red
(the name finds nobody), and the sessions route of the users router returning without revoking
turns the sign-out test red (the account's browser stays in the chat). On dev ebc6add67, a
frontend copy whose Add User form always sends the role `user` turns the added admin test red, and
one whose form drops the server's error turns the duplicate test red. On dev f659c0d12, a
frontend copy with 3bc0ca1cb (#33693) undone, where the browser's own email check blocks such an
address, turns the edit and the added admin tests red (the dialog never saves). On dev 22fbeabe5
the delete test is red at its refresh, which drops Users back to the chat
(open-webui/open-webui#35728); it passes with the fix branch fix/settings-address-on-refresh
(8bb3c06d1).

The header test fails on dev a5bc78300 (open-webui/open-webui#31581): the sorted column's
`aria-sort`, added by #27501 to tell screen readers the sort, keeps the value it had on load,
since in legacy mode Svelte does not re-run a template call to a helper when the state that
helper reads changes. It passes since dev dc713a68a, which hands the sort state to that helper.

The email fields of the sign-in page and of the Add User and Edit User dialogs tell a phone
keyboard not to capitalise, correct or spell check the address (open-webui/open-webui#35415).

Discriminates: passes on the fix branch fix/email-field-autocapitalize (e8a9c6d99); on dev
4a5172623 each of the three fields fails on its own.

Archiving an account from its row's More menu moves it from Active to Filter > Show > Archived,
sends its open page to the sign-in page with the same notice and rejects password sign-in while
still letting an admin open Edit User and its Chats tab. Unarchiving returns the account to Active
and lets it sign in again. The signed-in admin's own row omits Archive User and archiving the
primary admin is refused.

Archived accounts in Users (open-webui/open-webui#36244): Show starts on Active with no dot on the
Filter button, and Clear filters brings Show back to Active, so archived accounts stay out of the
list (#36263). Show > All labels an archived account Archived and shows no online dot for it, even
right after it was used (#36266). The seat-limit banner compares the active accounts with the
license's seats in every view: a search and the Archived view keep it, and adding, archiving,
unarchiving and deleting an account update it at once, as does the chat's own banner (#36268). The
license server is outside the instance, so an init script adds the seat count to the config the
page reads. An open page whose account is set back to pending shows the activation screen at once
(open-webui/open-webui#36276, #36283). A pending account archived on that screen is sent to the
sign-in page, where signing in is refused (#36276). A pending account has no live connection, so
its page finds out at its next heartbeat. That test runs on an instance of its own whose pages send
one every 5 seconds, the shortest interval `WEBSOCKET_HEARTBEAT_INTERVAL` allows.

Discriminates: each fails on the dev 812bb3864 build and passes on the build of its fix branch:
fix/admin-users-show-filter (ce3712f63), fix/admin-archived-user-labels (68116b58f),
fix/admin-seat-banner-refresh (a7fbf707c) and fix/pending-archived-redirect (db00b25d2). The
archived pending account test instead passes on dev 40dfd56cc and on e4a0054f7, which took over
#36283, and fails on 378c08e8d before it, where the page turns blank at its heartbeat.

Since dev 32476a1ca2 sessions live in the database. An account promoted to admin with its page open
gets User Management in its user menu after a reload, still signed in.

Red on dev 929085ab46: the sign-out test's last step. A chat page whose session is ended
elsewhere reloads its chat, is refused, moves to the home page and only then to the sign-in page,
so signing in lands on a new chat instead of the one that was open. A password change in another
browser does the same (e2e/security/test_password_change_revokes_sessions.py).
open-webui/open-webui#36705 fixed this for a session that runs out, not for one ended elsewhere.
Filed as open-webui/open-webui#36768.

Discriminates (session steps): on dev 929085ab46, in a backend copy, the sessions route returning
without ending the sessions turns the sign-out test red (no notice on the open page), an archive
that keeps the sessions and announces nothing turns the archive test red (no notice), and a role
change that also ends the account's sessions turns the promotion test red (signed out after the
reload).
"""

from __future__ import annotations

import re
import uuid

import httpx
import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor, create_user, lock_out, sign_in
from utils.add_user_dialog import (
    choose_role,
    create_more_switch,
    fill_user_form,
    open_add_user,
    role_button,
    submit_add_user,
)
from utils.admin_areas import USERS, choose_user_action, open_users, user_row
from utils.admin_areas import users as users_tab
from utils.chat_ui import chat_input
from utils.filter_menu import choose_filter, expect_filter
from utils.user_menu import settings_item, user_management_item, user_menu_trigger
from utils.user_roles import expect_role

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

INVALID_CREDENTIALS = "The email or password provided is incorrect."
SESSION_EXPIRED = "Session expired. Please sign in again."
# the open page hears of the change over its live connection
ACCESS_CHANGE_TIMEOUT_MS = 15_000
ACCESS_PROHIBITED = (
    "You do not have permission to access this resource. Please contact your administrator for "
    "assistance."
)


@pytest.fixture
def admin_page(make_user, page_for) -> Page:
    """A fresh admin's page opened on Users, so nothing here touches the shared admin's settings."""
    return page_for(make_user(role="admin"), path=USERS)


def _search(users: Locator, query: str) -> None:
    users.get_by_role("textbox", name="Search").fill(query)


def _sign_in(page: Page, email: str, password: str) -> None:
    page.goto("/auth")
    _sign_in_here(page, email, password)


def _sign_in_here(page: Page, email: str, password: str) -> None:
    """Sign in on the sign-in page already open, keeping the page it was sent from."""
    page.get_by_label("Email").fill(email)
    page.get_by_label("Password", exact=True).fill(password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def _dismiss_changelog(client: httpx.Client) -> None:
    # a new admin account meets the changelog on its first page load
    dismissed = client.post(
        "/api/v1/users/user/settings/update", json={"ui": {"showChangelog": False}}
    )
    dismissed.raise_for_status()


def test_an_edited_account_signs_in_with_its_new_details_and_opens_the_admin_panel(
    admin_page, make_user, page
):
    account = make_user()
    with account.client() as client:
        _dismiss_changelog(client)
    suffix = uuid.uuid4().hex[:8]
    new_name, new_email, new_password = (
        f"Edited {suffix}",
        # letters beyond ASCII on both sides of the @ (open-webui/open-webui#33681)
        f"édité-{suffix}@exämple.com",
        "edited-pw-1",
    )

    users = users_tab(admin_page)
    _search(users, account.email)
    choose_user_action(user_row(users, account.email), "Edit User")
    editing = admin_page.get_by_role("dialog", name="Edit User")
    editing.get_by_role("combobox", name="Role").select_option(label="Admin")
    editing.get_by_role("textbox", name="Name").fill(new_name)
    editing.get_by_role("textbox", name="Email").fill(new_email)
    editing.get_by_label("New Password").fill(new_password)
    editing.get_by_role("button", name="Save").click()
    expect(editing).to_be_hidden()

    _search(users, new_email)
    edited = user_row(users, new_email)
    expect(edited).to_contain_text(new_name)
    expect_role(edited, "admin")

    _sign_in(page, account.email, account.password)
    expect(page.get_by_text(INVALID_CREDENTIALS)).to_be_visible()
    _sign_in(page, new_email, new_password)
    expect(chat_input(page)).to_be_visible()
    promoted_users = open_users(page)
    _search(promoted_users, new_email)
    expect(user_row(promoted_users, new_email)).to_be_visible()


def test_a_deleted_account_leaves_the_list_and_cannot_sign_in(admin_page, make_user, page):
    account = make_user()
    users = users_tab(admin_page)
    _search(users, account.email)

    choose_user_action(user_row(users, account.email), "Delete User")
    admin_page.get_by_role("button", name="Confirm").click()

    expect(user_row(users, account.email)).to_have_count(0)
    admin_page.reload()
    users = users_tab(admin_page)
    expect(users.get_by_role("row").nth(1)).to_be_visible()
    with admin_page.expect_response(lambda response: "/api/v1/users/" in response.url):
        _search(users, account.email)
    expect(users.get_by_role("row")).to_have_count(1)  # the header alone
    _sign_in(page, account.email, account.password)
    expect(page.get_by_text(INVALID_CREDENTIALS)).to_be_visible()
    expect(chat_input(page)).to_be_hidden()


def test_the_search_narrows_the_list_by_name_or_email(admin_page, make_user):
    suffix = uuid.uuid4().hex[:8]
    wanted = make_user(name=f"Wanted {suffix}", email=f"wanted-{suffix}@example.com")
    other = make_user(name=f"Other {suffix}", email=f"other-{suffix}@example.com")
    users = users_tab(admin_page)

    _search(users, suffix)
    expect(user_row(users, wanted.email)).to_be_visible()
    expect(user_row(users, other.email)).to_be_visible()

    _search(users, f"Wanted {suffix}")
    expect(user_row(users, other.email)).to_have_count(0)
    expect(user_row(users, wanted.email)).to_be_visible()

    _search(users, other.email)
    expect(user_row(users, wanted.email)).to_have_count(0)
    expect(user_row(users, other.email)).to_be_visible()


def test_the_column_headers_sort_the_list_both_ways(admin_page, make_user):
    suffix = uuid.uuid4().hex[:8]
    # created, name and email orders all differ, so each sort shows a list of its own
    for name, email_prefix in (("Abe", "b"), ("Zed", "c"), ("Mia", "a")):
        make_user(name=f"{name} {suffix}", email=f"{email_prefix}-sort-{suffix}@example.com")
    users = users_tab(admin_page)
    _search(users, f"sort-{suffix}")
    rows = users.get_by_role("row").filter(has_text=suffix)
    expect(rows).to_have_count(3)

    def expect_order(*names: str) -> None:
        expect(rows).to_have_text([re.compile(f"{name} {suffix}") for name in names])

    name_header = users.get_by_role("columnheader", name="Name")
    name_header.get_by_role("button").click()
    expect_order("Abe", "Mia", "Zed")
    name_header.get_by_role("button").click()
    expect_order("Zed", "Mia", "Abe")

    email_header = users.get_by_role("columnheader", name="Email")
    email_header.get_by_role("button").click()
    expect_order("Mia", "Abe", "Zed")
    email_header.get_by_role("button").click()
    expect_order("Zed", "Abe", "Mia")


def test_the_sorted_column_header_tells_assistive_technology_its_direction(admin_page):
    users = users_tab(admin_page)
    name_header = users.get_by_role("columnheader", name="Name")
    created_header = users.get_by_role("columnheader", name="Created at")
    expect(created_header).to_have_attribute("aria-sort", "ascending")

    with admin_page.expect_response(lambda response: "order_by=name" in response.url):
        name_header.get_by_role("button").click()

    stale = "aria-sort keeps its load value after a header click (open-webui/open-webui#31581)"
    expect(name_header, stale).to_have_attribute("aria-sort", "ascending")
    expect(created_header, stale).to_have_attribute("aria-sort", "none")


def _new_chat(account: Actor, title: str) -> str:
    with account.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": {"title": title}})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _expect_sent_to_sign_in(page: Page) -> None:
    """The open page, with no reload, says its session ended and shows the sign-in page."""
    expect(page.get_by_text(SESSION_EXPIRED), "the open page was not told").to_be_visible(
        timeout=ACCESS_CHANGE_TIMEOUT_MS
    )
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    expect(page).to_have_url(re.compile(r"/auth"))
    expect(chat_input(page)).to_be_hidden()


def test_sign_out_all_devices_ends_the_accounts_sessions(admin_page, make_user, page_for):
    account = make_user()
    chat_id = _new_chat(account, f"Tide tables {uuid.uuid4().hex[:6]}")
    accounts_page = page_for(account, path=f"/c/{chat_id}")
    expect(chat_input(accounts_page)).to_be_visible()

    users = users_tab(admin_page)
    _search(users, account.email)
    choose_user_action(user_row(users, account.email), "Edit User")
    editing = admin_page.get_by_role("dialog", name="Edit User")
    editing.get_by_role("button", name="Sign out all devices").click()
    confirming = admin_page.get_by_role("dialog").filter(has_text="Sign out all devices?")
    expect(confirming).to_contain_text("API keys remain active.")
    confirming.get_by_role("button", name="Confirm").click()
    expect(admin_page.get_by_text("All sessions revoked")).to_be_visible()

    _expect_sent_to_sign_in(accounts_page)
    accounts_page.reload()
    expect(accounts_page).to_have_url(re.compile(r"/auth"))
    with account.client() as client:
        assert client.get("/api/v1/auths/").status_code == 401

    _sign_in_here(accounts_page, account.email, account.password)
    expect(accounts_page, "signing in again left the chat").to_have_url(
        re.compile(rf"/c/{chat_id}$")
    )
    expect(chat_input(accounts_page)).to_be_visible()


def _add_user(users: Locator, name: str, email: str, password: str, role: str) -> Locator:
    return submit_add_user(users, name, email, password, role=role)


def test_an_account_added_as_admin_signs_in_and_opens_the_admin_panel(admin_page, page, instance):
    suffix = uuid.uuid4().hex[:8]
    # letters beyond ASCII before the @ (open-webui/open-webui#33681)
    email, password = f"ådded-admin-{suffix}@example.com", "added-admin-pw-1"
    users = users_tab(admin_page)

    form = _add_user(users, f"Added Admin {suffix}", email, password, "admin")
    expect(form).to_be_hidden()
    _search(users, email)
    expect_role(user_row(users, email), "admin")
    with instance.client(sign_in(instance, email, password)) as client:
        _dismiss_changelog(client)

    _sign_in(page, email, password)
    expect(chat_input(page)).to_be_visible()
    added_users = open_users(page)
    _search(added_users, email)
    expect(user_row(added_users, email)).to_be_visible()


def test_create_more_keeps_the_dialog_open_clears_fields_and_keeps_the_role(admin_page, instance):
    suffix = uuid.uuid4().hex[:8]
    first = (f"Batch One {suffix}", f"batch-1-{suffix}@example.com", "batch-pw-one-1")
    second = (f"Batch Two {suffix}", f"batch-2-{suffix}@example.com", "batch-pw-two-2")
    users = users_tab(admin_page)

    dialog = open_add_user(users)
    choose_role(dialog, "admin")
    toggle = create_more_switch(dialog)
    toggle.click()
    expect(toggle).to_be_checked()

    name_field = dialog.get_by_role("textbox", name="Name", exact=True)
    email_field = dialog.get_by_role("textbox", name="Email", exact=True)
    password_field = dialog.get_by_label("Password", exact=True)
    create_button = dialog.get_by_role("button", name="Create", exact=True)

    for name, email, password in (first, second):
        fill_user_form(dialog, name, email, password)
        create_button.click()
        expect(name_field).to_have_value("")
        expect(email_field).to_have_value("")
        expect(password_field).to_have_value("")
        expect(name_field).to_be_focused()
        expect(dialog).to_be_visible()
        expect(role_button(dialog)).to_have_text("Admin")

    dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(dialog).to_be_hidden()

    _search(users, suffix)
    for name, email, password in (first, second):
        row = user_row(users, email)
        expect(row).to_contain_text(name)
        expect_role(row, "admin")
        assert sign_in(instance, email, password)


def test_adding_an_email_already_registered_says_so_and_keeps_the_dialog_open(
    admin_page, make_user, admin
):
    existing = make_user()
    users = users_tab(admin_page)

    form = _add_user(users, "Second Comer", existing.email.upper(), "second-pw-123", "user")

    expect(admin_page.get_by_text("This email is already registered")).to_be_visible()
    expect(form).to_be_visible()
    with admin.client() as client:
        response = client.get("/api/v1/users/", params={"query": existing.email})
        response.raise_for_status()
        found = response.json()["users"]
    assert [account["email"] for account in found] == [existing.email]


# what keeps a phone keyboard from capitalising or correcting an address as it is typed
NO_PHONE_KEYBOARD_EDITS = {"autocapitalize": "off", "autocorrect": "off", "spellcheck": "false"}


def _expect_no_phone_keyboard_edits(field: Locator, where: str) -> None:
    changed = f"a phone keyboard can change the {where} email (open-webui/open-webui#35415)"
    for name, value in NO_PHONE_KEYBOARD_EDITS.items():
        expect(field, changed).to_have_attribute(name, value)


def test_every_email_field_keeps_a_phone_keyboard_from_changing_the_address(
    admin_page, make_user, page
):
    """Red: on an iPhone the sign-in, Add User and Edit User email fields capitalised the first
    letter and autocorrected the address (open-webui/open-webui#35415); passes on the fix branch
    fix/email-field-autocapitalize and fails on dev 4a5172623.
    """
    page.goto("/auth")
    _expect_no_phone_keyboard_edits(page.get_by_label("Email"), "sign-in")

    account = make_user()
    users = users_tab(admin_page)
    adding = open_add_user(users)
    _expect_no_phone_keyboard_edits(adding.get_by_role("textbox", name="Email"), "Add User")
    adding.get_by_role("button", name="Close").click()
    expect(adding).to_be_hidden()

    _search(users, account.email)
    choose_user_action(user_row(users, account.email), "Edit User")
    editing = admin_page.get_by_role("dialog", name="Edit User")
    _expect_no_phone_keyboard_edits(editing.get_by_role("textbox", name="Email"), "Edit User")


def test_archiving_and_restoring_a_user_blocks_access_until_unarchived(
    admin_page, make_user, page_for
):
    account = make_user()
    chat_title = f"Archived ledger {uuid.uuid4().hex[:6]}"
    chat_id = _new_chat(account, chat_title)
    accounts_page = page_for(account, path=f"/c/{chat_id}")
    expect(chat_input(accounts_page)).to_be_visible()

    users = users_tab(admin_page)
    _search(users, account.email)
    choose_user_action(user_row(users, account.email), "Archive User")
    expect(admin_page.get_by_text("User archived")).to_be_visible()
    expect(user_row(users, account.email)).to_have_count(0)

    _expect_sent_to_sign_in(accounts_page)
    accounts_page.reload()
    expect(accounts_page).to_have_url(re.compile(r"/auth"))
    _sign_in(accounts_page, account.email, account.password)
    expect(accounts_page.get_by_text(ACCESS_PROHIBITED)).to_be_visible()
    expect(accounts_page).to_have_url(re.compile(r"/auth"))
    expect(chat_input(accounts_page)).to_be_hidden()

    choose_filter(users, "Show", "Archived")
    archived_row = user_row(users, account.email)
    expect(archived_row).to_be_visible()

    with admin_page.expect_response(
        lambda response: response.url.endswith(f"/{account.id}/groups")
    ):
        choose_user_action(archived_row, "Edit User")
    editing = admin_page.get_by_role("dialog", name="Edit User")
    expect(editing.get_by_text("Archived", exact=True)).to_be_visible()
    with admin_page.expect_response(
        lambda response: f"/chats/list/user/{account.id}" in response.url
    ):
        editing.get_by_role("tab", name="Chats").click()
    expect(editing.get_by_role("link", name=chat_title)).to_be_visible()
    editing.get_by_role("button", name="Back").click()
    expect(editing).to_be_hidden()

    choose_user_action(archived_row, "Unarchive User")
    expect(admin_page.get_by_text("User unarchived")).to_be_visible()
    expect(user_row(users, account.email)).to_have_count(0)

    choose_filter(users, "Show", "Active")
    expect(user_row(users, account.email)).to_be_visible()

    _sign_in(accounts_page, account.email, account.password)
    expect(chat_input(accounts_page)).to_be_visible()


def _filter_dot(users: Locator) -> Locator:
    # the dot that marks a changed filter has no text or label of its own
    return users.get_by_role("button", name="Filter", exact=True).locator("span")


def _archived_pair(admin, make_user) -> tuple[str, Actor, Actor]:
    """A search term and two accounts it finds: one active, one archived after it was just used."""
    suffix = uuid.uuid4().hex[:8]
    active = make_user(name=f"Active {suffix}", email=f"active-{suffix}@example.com")
    archived = make_user(name=f"Retired {suffix}", email=f"retired-{suffix}@example.com")
    for account in (active, archived):
        with account.client() as client:
            assert client.get("/api/v1/auths/").status_code == 200
    with admin.client() as client:
        lock_out(client, archived, "archived")
    return suffix, active, archived


@pytest.mark.regression
def test_the_show_filter_starts_on_active_and_clear_filters_returns_to_it(
    admin_page, admin, make_user
):
    """Regression test for #36244, fixed by #36263: the Filter button showed a changed-filter dot
    on load, and Clear filters switched Show to all accounts, archived ones included."""
    suffix, active, archived = _archived_pair(admin, make_user)
    users = users_tab(admin_page)
    _search(users, suffix)
    expect(user_row(users, active.email)).to_be_visible()
    expect(user_row(users, archived.email)).to_have_count(0)

    expect(_filter_dot(users), "the Filter button marks a changed filter on load").to_have_count(0)
    expect_filter(users, "Show", "Active")

    choose_filter(users, "Show", "Archived")
    expect(user_row(users, archived.email)).to_be_visible()
    expect(user_row(users, active.email)).to_have_count(0)
    expect(_filter_dot(users)).to_have_count(1)

    users.get_by_role("button", name="Filter", exact=True).click()
    admin_page.get_by_role("menuitem", name="Clear filters").click()
    expect(user_row(users, active.email)).to_be_visible()
    expect(user_row(users, archived.email), "Clear filters lists archived accounts").to_have_count(
        0
    )
    expect(_filter_dot(users)).to_have_count(0)
    expect_filter(users, "Show", "Active")


def _online_dot(row: Locator) -> Locator:
    # the green dot of an account active in the last minutes has no text or label of its own
    return row.locator(".bg-green-500")


@pytest.mark.regression
def test_an_archived_account_is_labelled_and_shown_offline_among_all_accounts(
    admin_page, admin, make_user
):
    """Regression test for #36244, fixed by #36266: the list of all accounts showed an archived
    account like an active one, with the green online dot while it had been active lately."""
    suffix, active, archived = _archived_pair(admin, make_user)
    users = users_tab(admin_page)
    _search(users, suffix)
    choose_filter(users, "Show", "All")
    active_row, archived_row = user_row(users, active.email), user_row(users, archived.email)
    expect(active_row).to_be_visible()
    expect(archived_row).to_be_visible()

    expect(archived_row.get_by_text("Archived", exact=True), "no Archived label").to_be_visible()
    expect(_online_dot(archived_row), "the archived account shows as online").to_have_count(0)
    expect(active_row.get_by_text("Archived", exact=True)).to_have_count(0)
    expect(_online_dot(active_row)).to_have_count(1)


SEAT_LIMIT = "Exceeded the number of seats in your license."
ACTIVATION_PENDING = "Account Activation Pending"
# a pending account has no live connection, so its page checks again at each heartbeat
QUICK_HEARTBEAT = {"WEBSOCKET_HEARTBEAT_INTERVAL": "5"}


def _licensed_seats(seats: int) -> str:
    """An init script that answers the config as a license for `seats` seats would.

    The license server is outside the instance, so the page gets its seat count here; the active
    account count stays the instance's own.
    """
    return f"""
    const realFetch = window.fetch;
    window.fetch = async (...args) => {{
        const response = await realFetch(...args);
        const requested = args[0] instanceof Request ? args[0].url : String(args[0]);
        const url = new URL(requested, location.href);
        if (url.pathname !== '/api/config' || !response.ok) return response;
        const config = await response.clone().json();
        if (config.user_count === undefined) return response;
        config.license_metadata = {{ ...(config.license_metadata ?? {{}}), seats: {seats} }};
        return new Response(JSON.stringify(config), {{
            status: response.status,
            headers: response.headers
        }});
    }};
    """


def _active_accounts(admin) -> int:
    with admin.client() as client:
        listed = client.get("/api/v1/users/", params={"archived": "false"})
    listed.raise_for_status()
    return listed.json()["total"]


@pytest.mark.regression
def test_the_seat_limit_banner_follows_the_active_accounts_in_every_view(
    admin, make_user, page_for
):
    """Regression test for #36244, fixed by #36268: the seat-limit banner counted only the listed
    accounts, so a search or the Archived view hid it, and the chat's banner kept the count the
    page had loaded with until a reload."""
    page_admin = make_user(role="admin")
    seats = _active_accounts(admin)
    admin_page = page_for(page_admin, path=USERS, init_script=_licensed_seats(seats))
    users = users_tab(admin_page)
    expect(users.get_by_role("row").nth(1)).to_be_visible()
    users_banner = users.get_by_text(SEAT_LIMIT)
    expect(users_banner, "the banner shows with every seat taken and none over").to_have_count(0)

    suffix = uuid.uuid4().hex[:8]
    email = f"seat-{suffix}@example.com"
    form = _add_user(users, f"Seat {suffix}", email, "seat-pw-123", "user")
    expect(form).to_be_hidden()
    expect(users_banner, "one account over the seats shows no banner").to_be_visible()

    settings = admin_page.get_by_role("dialog", name="Settings")
    settings.get_by_role("button", name="Back", exact=True).click()
    expect(settings).to_be_hidden()
    expect(chat_input(admin_page)).to_be_visible()
    expect(
        admin_page.get_by_text(SEAT_LIMIT), "the chat's banner kept the count from the page load"
    ).to_be_visible()

    users = open_users(admin_page)
    users_banner = users.get_by_text(SEAT_LIMIT)
    _search(users, email)
    expect(user_row(users, email)).to_be_visible()
    expect(users_banner, "a search hid the banner").to_be_visible()
    choose_filter(users, "Show", "Archived")
    expect(user_row(users, email)).to_have_count(0)
    expect(users_banner, "the Archived view hid the banner").to_be_visible()

    choose_filter(users, "Show", "Active")
    choose_user_action(user_row(users, email), "Archive User")
    expect(admin_page.get_by_text("User archived")).to_be_visible()
    expect(users_banner, "archiving the extra account left the banner up").to_have_count(0)

    choose_filter(users, "Show", "Archived")
    choose_user_action(user_row(users, email), "Unarchive User")
    expect(admin_page.get_by_text("User unarchived")).to_be_visible()
    expect(users_banner, "unarchiving an account over the seats showed no banner").to_be_visible()

    choose_filter(users, "Show", "Active")
    choose_user_action(user_row(users, email), "Delete User")
    admin_page.get_by_role("button", name="Confirm").click()
    expect(user_row(users, email)).to_have_count(0)
    expect(users_banner, "deleting the extra account left the banner up").to_have_count(0)


@pytest.mark.regression
def test_an_open_page_shows_the_activation_screen_once_its_account_is_set_to_pending(
    admin, make_user, page_for
):
    """Regression test for #36276, fixed by #36283: an account set back to pending kept using its
    open page until a reload."""
    account = make_user()
    page = page_for(account)
    expect(chat_input(page)).to_be_visible()

    with admin.client() as client:
        lock_out(client, account, "pending")

    expect(page.get_by_text(ACTIVATION_PENDING), "the pending account kept its chat").to_be_visible(
        timeout=ACCESS_CHANGE_TIMEOUT_MS
    )
    expect(chat_input(page)).to_be_hidden()


def test_an_account_promoted_with_its_page_open_gets_the_admin_menu_after_a_reload(
    admin, make_user, page_for
):
    account = make_user()
    with account.client() as client:
        _dismiss_changelog(client)
    page = page_for(account)
    user_menu_trigger(page).click()
    expect(settings_item(page)).to_be_visible()
    expect(user_management_item(page)).to_have_count(0)
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)

    with admin.client() as client:
        promoted = client.post(f"/api/v1/users/{account.id}/update", json={"role": "admin"})
    assert promoted.status_code == 200 and promoted.json()["role"] == "admin", promoted.text

    page.reload()
    expect(chat_input(page), "the promotion signed the open page out").to_be_visible()
    user_menu_trigger(page).click()
    expect(user_management_item(page), "the promoted account has no admin menu").to_be_visible()


@pytest.mark.regression
@pytest.mark.slow
def test_a_pending_account_archived_on_the_activation_screen_is_sent_to_sign_in(
    instance_with, page_for
):
    """Regression test for #36276 (item 3), fixed by e4a0054f7: a pending account archived while
    it looked at the activation screen got a blank page once that page found out."""
    quick_heartbeat = instance_with(QUICK_HEARTBEAT)
    account = create_user(quick_heartbeat, role="pending")
    page = page_for(account)
    expect(page.get_by_text(ACTIVATION_PENDING)).to_be_visible()

    with quick_heartbeat.client() as client:
        lock_out(client, account, "archived")

    sign_in_button = page.get_by_role("button", name="Sign in", exact=True)
    expect(sign_in_button, "the archived account was not sent to sign in").to_be_visible(
        timeout=ACCESS_CHANGE_TIMEOUT_MS
    )
    expect(page).to_have_url(re.compile(r"/auth"))
    expect(page.get_by_text(ACTIVATION_PENDING)).to_be_hidden()

    _sign_in(page, account.email, account.password)
    expect(page.get_by_text(ACCESS_PROHIBITED), "the archived account signed in").to_be_visible()
    expect(page).to_have_url(re.compile(r"/auth"))
    expect(page.get_by_text(ACTIVATION_PENDING)).to_be_hidden()


def test_self_and_primary_admin_cannot_be_archived(admin, make_user, page_for):
    second_admin = make_user(role="admin")
    page = page_for(second_admin, path=USERS)
    users = users_tab(page)

    _search(users, second_admin.email)
    user_row(users, second_admin.email).get_by_role("button", name="More", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Edit User", exact=True)).to_be_visible()
    expect(menu.get_by_role("menuitem", name="Archive User", exact=True)).to_have_count(0)
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)

    _search(users, admin.email)
    primary_row = user_row(users, admin.email)
    expect(primary_row).to_be_visible()
    with page.expect_response(
        lambda response: response.url.endswith(f"/{admin.id}/archive")
    ) as refused:
        choose_user_action(primary_row, "Archive User")
    assert refused.value.status == 403, refused.value.text()
    expect(primary_row).to_be_visible()
    with admin.client() as client:
        assert client.get("/api/v1/auths/").status_code == 200
