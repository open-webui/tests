"""Journey: a person writes a code automation, runs it and reads what it did, on its page.

Since dev 00bc5c3dc the Create dialog and an automation's page offer Code next to Instructions:
Python run without a model on every trigger. The page shows the code in an editor the owner
edits and saves, a State row with what the code kept, and a Run history where a run that sent
no prompt reads Checked and opens what the code printed and returned, and a failed run reads
Failed with its error. A run that returns `done` leaves the automation Paused, and one that
returns `next_run_at` moves the time under Next run. Someone the automation is shared with for
reading sees the code but cannot change it. Admin Settings > Features holds the Automation Code
Timeout (default 30 seconds); an empty field keeps the saved value.
Since dev 96f291864 a nested value in the State row reads indented over several lines. Since dev
52cda2507 the Run history has a Search runs box that finds runs by what they printed or failed
with (Escape or Clear search empties it) and a Filter menu for All, Succeeded or Failed runs; the
two narrow together, "No results found" shows when nothing matches, and the Automation created
entry shows only while neither is set.
Since dev 792dcb2ff the Create dialog picks Code from its Action menu and calls its title box Name.
Since dev 3fe26a867 New automation opens a menu whose Create manually opens the dialog.
Since dev e295907fb (#36571) the Action value is named after the action it shows (Action: Code).

The integration twin, integration/models/test_automation_code_actions.py, pins what runs do over
the API; these tests pin what the pages show and let a person do.

`test_the_page_shows_a_moved_next_run` is red on dev affe67b7d: Next run shows the schedule's own
next time, not the run the code moved (open-webui#35377).

The search test and the nested state step are red on dev affe67b7d (no Search runs box; the
nested value shows on one line as `{"news":2,...}`) and pass on dev eba8cf55a; a backend copy of
eba8cf55a whose run history ignores the status filter turns the search test red at Failed.

Discriminates: passes on dev affe67b7d (except the tests above). One backend copy of affe67b7d
turned all five other tests red: every run saving its state as None (the journey test), runs
ignoring `done` (the paused test), a failed run dropping what the code printed (the failed run
test), an empty timeout field clearing the saved value (the admin test), and the API naming the
viewer as the owner, which hands a reader the owner's editor (the reader test).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor
from harness.automations import FUTURE_DAILY, code_action, create, form
from harness.backends import wait_until
from harness.upstream import MOCK_MODEL_ID
from utils.admin_settings import save
from utils.automations_page import (
    action_button,
    automation_page,
    create_manually,
    dialog_name_box,
    name_box,
    pick_action,
    property_row,
    run_entries,
    save_changes,
    show_run_history,
    wait_until_loaded,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

RUN_WAIT = 30.0


def _create(owner: Actor, code: str) -> dict:
    with owner.client() as client:
        return create(client, form(action=code_action(code), rrule=FUTURE_DAILY))


def code_editor(page: Page) -> Locator:
    """The page's code box, a CodeMirror editor named Code."""
    return automation_page(page).get_by_role("textbox", name="Code", exact=True)


def shown_code(page: Page) -> str:
    # CodeMirror shows each line as an element of its own and nothing else names them
    lines = code_editor(page).locator(".cm-line").all_text_contents()
    return "\n".join(lines).rstrip("\n")


def expect_code(page: Page, code: str) -> None:
    """The page's code box shows `code`; a trailing empty line is not something a person sees."""
    expect(code_editor(page).locator(".cm-line").first).to_be_visible()
    assert wait_until(lambda: shown_code(page) == code, 5), (
        f"the code box shows {shown_code(page)!r}, not {code!r}"
    )


def run_now_in_place(page: Page, owner: Actor, automation_id: str, runs: int) -> None:
    """Press Run now and wait until the server lists `runs` runs, leaving the page as it is so
    a test sees what the open page does with the finished run."""
    page.mouse.move(0, 0)
    triggered = page.get_by_text("Automation triggered")
    expect(triggered).to_be_hidden(timeout=RUN_WAIT * 1000)
    automation_page(page).get_by_role("button", name="Run now", exact=True).click()
    expect(triggered).to_be_visible()
    with owner.client() as client:

        def listed() -> int:
            found = client.get(f"/api/v1/automations/{automation_id}/runs")
            assert found.status_code == 200, found.text
            return len(found.json())

        assert wait_until(lambda: listed() >= runs, RUN_WAIT), (
            f"Run now never recorded run {runs}: the server lists {listed()}"
        )


def code_timeout(page_for, account: Actor) -> tuple[Page, Locator]:
    """Admin Settings > Features in a newly loaded page, and its Automation Code Timeout field."""
    page = page_for(account, path="/admin/settings/features")
    return page, page.get_by_role("dialog").get_by_label("Automation Code Timeout")


def test_a_code_automation_is_written_run_and_its_output_and_state_read(page_for, scheduler):
    title = f"Feed watch {uuid.uuid4().hex[:6]}"
    first_code = 'print("first version")\nreturn None'
    code = (
        'count = (state or {}).get("count", 0) + 1\n'
        'print("checked the feed")\n'
        'return {"state": {"count": count, "seen": {"news": count, "ids": [1, 2]}}}'
    )
    page = page_for(scheduler, path="/automations")
    creating = create_manually(page)
    # a field filled before the dialog finished loading is cleared again
    wait_until_loaded(creating)
    dialog_name_box(creating).fill(title)
    pick_action(page, creating, "Code")
    creating.get_by_role("textbox", name="Code", exact=True).click()
    page.keyboard.insert_text(first_code)
    creating.get_by_role("button", name="Select model").first.click()
    picker = page.get_by_role("menu")
    picker.get_by_role("textbox", name="Search a model").fill(MOCK_MODEL_ID)
    picker.get_by_role("menuitemradio", name=MOCK_MODEL_ID).click()
    creating.get_by_role("button", name="Create", exact=True).click()

    expect(page).to_have_url(re.compile(r"/automations/[0-9a-f-]+$"))
    automation_id = page.url.rsplit("/", 1)[-1]
    expect(name_box(page)).to_have_value(title)
    expect(action_button(automation_page(page))).to_have_text("Code")
    expect(action_button(automation_page(page))).to_have_accessible_name("Action: Code")
    expect_code(page, first_code)
    page.reload()
    expect_code(page, first_code)
    expect(property_row(page, "State")).to_contain_text("Empty")

    code_editor(page).click()
    page.keyboard.press("ControlOrMeta+a")
    page.keyboard.insert_text(code)
    save_changes(page)
    page.reload()
    expect_code(page, code)

    run_now_in_place(page, scheduler, automation_id, runs=1)
    # the page reads the finished run without a reload
    expect(property_row(page, "State")).to_contain_text(re.compile(r"count\s*1"))
    run_now_in_place(page, scheduler, automation_id, runs=2)
    expect(property_row(page, "State")).to_contain_text(re.compile(r"count\s*2"))

    page.reload()
    expect(property_row(page, "State")).to_contain_text(re.compile(r"count\s*2"))
    # a nested value reads indented over several lines, as JSON.stringify(value, null, 2) writes it
    nested = property_row(page, "State").get_by_text('"news": 2')
    expect(nested).to_be_visible()
    shown = nested.inner_text().strip()
    assert shown == json.dumps({"news": 2, "ids": [1, 2]}, indent=2), (
        f"the nested state value is not shown indented: {shown!r}"
    )
    show_run_history(page)
    entries = run_entries(page)
    expect(entries).to_have_count(2)
    expect(entries.first).to_contain_text("Checked")
    entries.first.click()
    expect(entries.first).to_have_attribute("aria-expanded", "true")
    output = automation_page(page).get_by_text("checked the feed")
    expect(output).to_be_visible()
    expect(output).to_contain_text('{"state": {"count": 2, "seen": {"news": 2, "ids": [1, 2]}}}')


def test_a_failed_run_shows_its_error_and_what_the_code_printed(page_for, scheduler):
    automation = _create(
        scheduler, 'print("fetched 2 items")\nraise ValueError("the feed is empty")'
    )
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    expect(name_box(page)).to_have_value(automation["name"])

    run_now_in_place(page, scheduler, automation["id"], runs=1)
    page.reload()
    show_run_history(page)
    entries = run_entries(page)
    expect(entries).to_have_count(1)
    expect(entries.first).to_contain_text("Failed")
    expect(entries.first).to_contain_text("ValueError: the feed is empty")
    entries.first.click()
    expect(automation_page(page).get_by_text("fetched 2 items")).to_be_visible()


def _run_by_api(owner: Actor, automation_id: str, runs: int) -> None:
    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation_id}/run")
        assert started.status_code == 200, started.text
        assert wait_until(
            lambda: len(client.get(f"/api/v1/automations/{automation_id}/runs").json()) >= runs,
            RUN_WAIT,
        ), f"run {runs} was never recorded"


def _set_run_status_filter(page: Page, status: str) -> None:
    automation_page(page).get_by_role("button", name="Filter", exact=True).click()
    choice = page.get_by_role("menuitemradio", name=status, exact=True)
    choice.click()
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def test_the_run_history_is_searched_and_filtered_by_status(page_for, scheduler):
    counter = (
        'count = (state or {}).get("count", 0) + 1\n'
        'print("batch", count)\n'
        'return {"state": {"count": count}}'
    )
    automation = _create(scheduler, counter)
    _run_by_api(scheduler, automation["id"], runs=1)
    _run_by_api(scheduler, automation["id"], runs=2)
    failing = form(
        name=automation["name"],
        action=code_action('print("checking the harbour feed")\nraise ValueError("feed down")'),
        rrule=FUTURE_DAILY,
    )
    with scheduler.client() as client:
        updated = client.post(f"/api/v1/automations/{automation['id']}/update", json=failing)
    assert updated.status_code == 200, updated.text
    _run_by_api(scheduler, automation["id"], runs=3)

    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    show_run_history(page)
    entries = run_entries(page)
    created = automation_page(page).get_by_text("Automation created")
    search = automation_page(page).get_by_role("textbox", name="Search runs")
    nothing_found = (
        automation_page(page)
        .get_by_text("No results found")
        .and_(page.locator(":not([aria-live])"))
    )
    expect(entries).to_have_count(3)
    expect(created).to_be_visible()

    # what a failed run printed finds it
    search.fill("harbour")
    expect(entries).to_have_count(1)
    expect(entries).to_contain_text("Failed")
    expect(entries).to_contain_text("feed down")
    expect(created).to_be_hidden()
    search.press("Escape")
    expect(search).to_have_value("")
    expect(entries).to_have_count(3)
    expect(created).to_be_visible()

    search.fill("batch 2")
    expect(entries).to_have_count(1)
    expect(entries).to_contain_text("Checked")
    entries.click()
    expect(automation_page(page).get_by_text("batch 2")).to_be_visible()
    automation_page(page).get_by_role("button", name="Clear search", exact=True).click()
    expect(search).to_have_value("")
    expect(entries).to_have_count(3)

    search.fill("nothing printed this")
    expect(nothing_found).to_be_visible()
    expect(entries).to_have_count(0)
    expect(created).to_be_hidden()
    search.press("Escape")
    expect(entries).to_have_count(3)

    _set_run_status_filter(page, "Failed")
    expect(entries).to_have_count(1)
    expect(entries).to_contain_text("Failed")
    expect(created).to_be_hidden()
    _set_run_status_filter(page, "Succeeded")
    expect(entries).to_have_count(2)
    for index in range(2):
        expect(entries.nth(index)).to_contain_text("Checked")
    # the status filter and the search narrow together
    search.fill("batch 1")
    expect(entries).to_have_count(1)
    expect(entries).to_contain_text("Checked")
    search.fill("harbour")
    expect(nothing_found).to_be_visible()
    expect(entries).to_have_count(0)
    search.press("Escape")
    _set_run_status_filter(page, "All")
    expect(entries).to_have_count(3)
    expect(created).to_be_visible()


def test_a_run_that_returns_done_leaves_the_automation_paused(page_for, scheduler):
    automation = _create(scheduler, 'return {"state": "all caught up", "done": True}')
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    status = property_row(page, "Status")
    expect(status).to_contain_text("Active")

    run_now_in_place(page, scheduler, automation["id"], runs=1)
    # the page reads the finished run without a reload
    expect(status).to_contain_text("Paused")
    expect(property_row(page, "State")).to_contain_text("all caught up")
    page.reload()
    expect(property_row(page, "Status")).to_contain_text("Paused")
    expect(property_row(page, "Next run")).to_contain_text("Paused")


def test_the_page_shows_a_moved_next_run(page_for, scheduler):
    automation = _create(scheduler, "return {'next_run_at': 'in 2 hours'}")
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    expect(name_box(page)).to_have_value(automation["name"])

    run_now_in_place(page, scheduler, automation["id"], runs=1)
    with scheduler.client() as client:
        moved = client.get(f"/api/v1/automations/{automation['id']}").json()["next_run_at"]
    assert dt.datetime.fromtimestamp(moved / 1e9).year < 2099, "the run did not move the next run"
    page.reload()
    expected = page.evaluate(
        "ms => new Date(ms).toLocaleTimeString('en-US', {hour: 'numeric', minute: '2-digit'})",
        moved // 1_000_000,
    )
    next_run = property_row(page, "Next run")
    expect(next_run).to_contain_text(expected)
    expect(next_run).not_to_contain_text("2099")


def test_the_admin_sets_the_code_timeout(page_for, admin, make_user, preserve):
    preserve("admin_config")
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        saved = client.post(
            "/api/v1/auths/admin/config",
            json={**config, "ENABLE_AUTOMATIONS": True, "AUTOMATION_CODE_TIMEOUT": 30},
        )
    assert saved.status_code == 200, saved.text
    account = make_user(role="admin")
    page, field = code_timeout(page_for, account)
    expect(field).to_have_value("30")
    field.fill("45")
    save(page.get_by_role("dialog"))

    page, field = code_timeout(page_for, account)
    expect(field).to_have_value("45")
    field.fill("")
    save(page.get_by_role("dialog"))

    _, field = code_timeout(page_for, account)
    expect(field).to_have_value("45")
    with admin.client() as client:
        stored = client.get("/api/v1/auths/admin/config").json()["AUTOMATION_CODE_TIMEOUT"]
    assert stored == 45, f"the saved code timeout is {stored}"


def test_a_reader_sees_the_code_but_cannot_change_it(
    page_for, scheduler, admin, make_user, preserve
):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["automations"] = True
        granted = client.post("/api/v1/users/default/permissions", json=permissions)
    assert granted.status_code == 200, granted.text
    reader = make_user()
    code = 'print("owner code")\nreturn None'
    automation = _create(scheduler, code)
    grants = [{"principal_type": "user", "principal_id": reader.id, "permission": "read"}]
    with scheduler.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation['id']}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text

    page = page_for(reader, path=f"/automations/{automation['id']}")
    expect_code(page, code)
    expect(automation_page(page).get_by_text("Shared by")).to_be_visible()
    expect(automation_page(page).get_by_role("button", name="Edit", exact=True)).to_have_count(0)
    code_editor(page).click()
    page.keyboard.insert_text("import os\n")
    expect_code(page, code)
    expect(automation_page(page).get_by_role("button", name="Save", exact=True)).to_have_count(0)
