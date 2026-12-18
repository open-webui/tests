"""A user CSV import reported the blank line after its last row as invalid, #31373.

Fix commit `db697c7e6` (open-webui/open-webui#31374). The admin's CSV import splits the file on
line breaks and checks every row after the header for four columns. A file ending in a line
break, as most editors and spreadsheet exports write it, has an empty last line, which failed that
check and showed "Row N: invalid format." next to the success message. Empty lines are now
skipped.

Both CSV imports, in Add User and in a group's Users tab, read a cell the way spreadsheet apps
write it: a cell in quote marks may hold a comma, its quote marks are not part of the value, and
a quote mark inside an unquoted cell stays as it is. They split every row on each comma before,
so "Doe, Jane" made a row of five columns, reported as an invalid format, and a quoted email kept
its quote marks (open-webui/open-webui#36589, fix 49213ab1fe, PR open-webui/open-webui#36600).

Discriminates: passes on dev efe63bd34; with db697c7e6 reverted the file ending in a line break
shows "Row 4: invalid format."; the malformed row is reported on both. The quote mark tests pass on
the dev d695b4f281 build and fail on a copy of it whose CSV reader ignores quote marks, as both
imports did before 49213ab1fe ("Row 2: invalid format.").
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness.actors import Actor
from utils.admin_areas import GROUPS, USERS, open_group, users

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

HEADER = "Name,Email,Password,Role"


def _import_csv(page: Page, csv: str) -> None:
    users(page).get_by_role("button", name="Add User", exact=True).click()
    form = page.get_by_role("dialog", name="Add User")
    form.get_by_role("button", name="CSV Import").click()
    with page.expect_file_chooser() as chooser:
        form.get_by_role("button", name="Click here to select a csv file.").click()
    chooser.value.set_files(
        files=[{"name": "users.csv", "mimeType": "text/csv", "buffer": csv.encode()}]
    )
    form.get_by_role("button", name="Save").click()


def _emails(suffix: str, count: int) -> list[str]:
    return [f"csv-{index}-{suffix}@example.com" for index in range(count)]


def _registered(admin: Actor, email: str) -> bool:
    return _registered_name(admin, email) is not None


def _registered_name(admin: Actor, email: str) -> str | None:
    with admin.client() as client:
        found = client.get("/api/v1/users/", params={"query": email}).json()
    return next((user["name"] for user in found["users"] if user["email"] == email), None)


def _no_row_errors(page: Page) -> list[str]:
    # a retrying expect would pass once the error toast times out
    page.wait_for_timeout(500)
    return page.get_by_text(re.compile(r"invalid format", re.I)).all_inner_texts()


def test_a_file_ending_in_a_line_break_imports_without_an_error(page_for, make_user, admin):
    suffix = uuid.uuid4().hex[:8]
    emails = _emails(suffix, 2)
    rows = [f"Csv {index},{email},csvpassword123,user" for index, email in enumerate(emails)]
    page = page_for(make_user(role="admin"), path=USERS)

    _import_csv(page, "\n".join([HEADER, *rows]) + "\n")

    expect(page.get_by_text("Successfully imported 2 users.")).to_be_visible()
    assert _no_row_errors(page) == [], "the blank last line was reported as a row (#31373)"
    assert all(_registered(admin, email) for email in emails)


def test_cells_in_quote_marks_import_as_the_spreadsheet_wrote_them(page_for, make_user, admin):
    suffix = uuid.uuid4().hex[:8]
    quoted, plain = _emails(suffix, 2)
    page = page_for(make_user(role="admin"), path=USERS)

    _import_csv(
        page,
        f'{HEADER}\n"Doe, Jane","{quoted}",csvpassword123,user\n'
        f'Pat O"Brien,{plain},csvpassword123,user\n',
    )

    expect(page.get_by_text("Successfully imported 2 users.")).to_be_visible()
    assert _no_row_errors(page) == [], "a comma inside quote marks split the row (#36589)"
    names = {email: _registered_name(admin, email) for email in (quoted, plain)}
    assert names == {quoted: "Doe, Jane", plain: 'Pat O"Brien'}, (
        f"the import made the users {names}"
    )


def test_a_group_import_reads_a_name_in_quote_marks(page_for, make_user, admin):
    member = make_user(name="Doe, Jane")
    group_name = f"Csv crew {uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post("/api/v1/groups/create", json={"name": group_name, "description": ""})
    assert created.status_code == 200, created.text
    group_id = created.json()["id"]
    try:
        page = page_for(make_user(role="admin"), path=GROUPS)
        editing = open_group(page, group_name)
        editing.get_by_role("tab", name="Users", exact=True).click()
        editing.get_by_role("button", name="Actions").click()
        with page.expect_file_chooser() as chooser:
            page.get_by_role("menuitem", name="Import CSV").click()
        chooser.value.set_files(
            files=[
                {
                    "name": "group-import.csv",
                    "mimeType": "text/csv",
                    "buffer": f'Name,Email\n"Doe, Jane","{member.email}"\n'.encode(),
                }
            ]
        )

        expect(page.get_by_text("Successfully imported 1 users.")).to_be_visible()
        assert _no_row_errors(page) == [], "a comma inside quote marks split the row (#36589)"
        with admin.client() as client:
            members = client.post(f"/api/v1/groups/id/{group_id}/users")
        assert members.status_code == 200, members.text
        assert [entry["id"] for entry in members.json()] == [member.id], members.text
    finally:
        with admin.client() as client:
            client.delete(f"/api/v1/groups/id/{group_id}/delete")


# ---------------------------------------------------------------- nearby


def test_a_malformed_row_is_still_reported(page_for, make_user, admin):
    suffix = uuid.uuid4().hex[:8]
    (email,) = _emails(suffix, 1)
    page = page_for(make_user(role="admin"), path=USERS)

    _import_csv(page, f"{HEADER}\nCsv 0,{email},csvpassword123,user\nonly,three,columns\n")

    expect(page.get_by_text("Row 3: invalid format.")).to_be_visible()
    expect(page.get_by_text("Successfully imported 1 users.")).to_be_visible()
    assert _registered(admin, email)
