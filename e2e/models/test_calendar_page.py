"""Journey: a person keeps their calendar on the calendar page.

* The header's Create opens the event editor; the title, day, times, location and description
  are saved as typed, in the browser's local time. An all-day event runs from midnight to the end
  of the day. Clicking an empty day in the month view opens that day, where clicking its nine
  o'clock slot starts an event at nine that day. An event's button reads its start time, its
  title and, for screen readers since dev 4e49d06e5 (#36524), the name of its calendar.
* Opening an event lets its owner change it or delete it, and the page shows the result.
* The month, week and day views each show the events of the days they cover, the arrows step the
  day view to the next day, Today returns to the current day and switching back to month shows all
  events again.
* The event editor offers earlier reminder choices (two hours, one day, two days and one week
  before), saves and reopens them across reloads, and preserves a non-preset reminder set outside
  the editor (such as 45 minutes before).
* A repeating event made in the editor shows on every day its rule names: a weekly one every
  seventh day, a weekday one Monday to Friday in the browser's own zone, which the page hands to
  the server so the occurrences are expanded there.
* Editing a calendar from the Calendars menu (#34136) renames it and gives it another color; it
  stays one calendar with its events. Since dev bf182c104 the menu replaces the sidebar.
* Hiding a calendar in the Calendars menu hides its events; an event the model made with its
  calendar tool shows at the local time it was given; another account sees an event only once its
  calendar is shared with it.
* A scheduled automation shows under Scheduled Tasks on the day and at the time of its next run,
  and clicking it opens the automation; one started only by its webhook or only by hand does not
  show. Since dev 00bc5c3dc an automation keeps its schedules among its triggers.
* Saving a later occurrence of a repeating event moved the whole series to that day, issue
  #30970, fixed by PR #30971.
* The date field's month is a grid a person moves through by keyboard alone, issue
  open-webui/open-webui#35727: focus starts on the field's day, the arrows step a day or a week
  and Home and End to the week's ends, Page Down a month, across the month's edges, and Enter
  picks the day, which is saved on that day in a zone fourteen hours ahead of UTC. Screen readers
  get rows of named day cells under the weekday headers. On dev 22fbeabe5 focus started on
  Previous month, Left and Right did nothing, Up and Down stepped through every button in turn
  and the days were menu items with no rows.
* An event created from the header after 23:00 is saved ending a day late, issue
  open-webui/open-webui#31994. The editor starts from now until an hour later, which ends on the
  next day, and since PR #31303 (6fdbe3ab6) the end keeps that one day offset from whatever day
  is typed, though the editor shows no end date. The other editor tests open it at noon, so they
  do not depend on when they run.
* Calendar sync UI (0.14.0):
  - Subscribing to an iCal link from the Calendars menu imports its events onto the grid, adopts
    the feed name, opens subscribed events read-only (no Save or Delete), excludes the calendar
    from the new-event picker and refreshes updates from the Edit modal.
  - Adding a CalDAV account from the Calendars menu rejects bad credentials, lists only VEVENT
    calendars for selection, connects the chosen calendar, pushes UI edits back to the server,
    shows CalDAV details in Edit and marks connected calendars as Added when reopened.
  - Publishing a local calendar from Edit shows and copies a working `.ics` link (and `webcal:`
    link), rotates the token on Reset link (invalidating the old link) and revokes it on unpublish.
  - On dev c4588285f, opening any modal from the Calendars menu (`Subscribe to calendar…`,
    `Add CalDAV account…`, `Edit`, `New calendar`) leaves the Calendars dropdown open behind the
    modal so it intercepts and swallows the user's next click on the calendar page; the iCal
    subscription and CalDAV journeys stay red at clicking the newly synced event until fixed.
* With Calendar switched off by the admin, or the calendar permission taken away, opening the
  page refuses a user as Notes and Automations do, issue open-webui/open-webui#32834. It stayed
  on an empty month grid with a "401 Unauthorized" toast. Since dev da850248d the refused page
  keeps its address and shows a permission message in place of the calendar; it sent the user
  home before.

Discriminates: in a frontend build with the editor dropping the location on create, the all-day
start taken from the time field, the edit saving the old title, the delete never sent, the week
view placing events by hour alone, "Weekly" saved as every other week, the page no longer sending
the browser's zone and the calendar toggle ignored, the matching test went red and the rest
stayed green; in a backend copy with the calendar tool reading times as UTC the model's event
test went red, and with calendars listed to their owners only the sharing test went red at the
reader. The occurrence test fails on dev 176d31d1d, before PR #30971.
The keyboard test is red on dev 22fbeabe5 (open-webui/open-webui#35727) and passes with the fix.
The late evening test is red on dev ebc6add67 (open-webui/open-webui#31994, fixed by 69a1c5732).
Both refusal tests are red on dev ca8f451cc, whose page shows the calendar
(open-webui/open-webui#32834). The rename test passes on dev 485103cde and fails in a frontend build
whose edit dialog creates a new calendar instead of saving the one it opened. The empty day test
is red on dev c63565927, whose month view opened the editor on a clicked day instead of the day.
The all-day, model's event and scheduled automation tests are red on dev 996ee108c, whose event
button did not name its calendar for screen readers (#36524).
The scheduled automation test passes on dev affe67b7d and fails in a backend copy whose calendar
expands no schedule of an automation (no Backup on the calendar).
On dev c4588285f, the earlier/custom reminder test and the publish/revoke link test pass and went
red in a backend copy where `insert_new_event` hardcoded `alert_minutes` to 10 and where
`unpublish_calendar` skipped clearing the publish token; the iCal subscription and CalDAV tests
are red on dev c4588285f because the Calendars dropdown stays open after opening a modal and
swallows the first click on the synced event.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from calendar import monthrange
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx
import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations as auto
from harness.actors import Actor, create_user
from harness.caldav_server import CalDAVCollection, serve_caldav, vcalendar, vevent
from harness.calendar_api import (
    DAY_NS,
    HOUR_NS,
    NO_REMINDER,
    create_event,
    default_calendar_id,
    events_between,
    set_timezone,
    to_ns,
)
from harness.listener import Listener
from harness.plain_http import loopback_url
from harness.tool_calls import run_tool
from harness.web_retrieval import LOCAL_WEB_FETCH
from utils.calendar_menu import (
    calendar_item,
    close_menu,
    make_calendar,
    open_calendar_editor,
    open_calendars_menu,
    pick_calendar_color,
    toggle_calendar,
)
from utils.calendar_month import day_button, days_showing
from utils.calendar_time_grid import hour_slot
from utils.clipboard import copied, loopback_clipboard
from utils.date_field import date_field, full_date, pick_date
from utils.page_tabs import expect_no_permission

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TOKYO = ZoneInfo("Asia/Tokyo")
IN_TOKYO = {"timezone_id": "Asia/Tokyo", "locale": "en-US"}
KIRITIMATI = ZoneInfo("Pacific/Kiritimati")


@pytest.fixture(scope="module")
def sync_instance(instance_with):
    """One instance with local web fetch on for calendar subscription and CalDAV journeys."""
    launched = instance_with(LOCAL_WEB_FETCH)
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    return launched


def _title(label: str) -> str:
    return f"{label} {uuid.uuid4().hex[:6]}"


def _utc_stamp(day: dt.date, hour: int, minute: int = 0) -> str:
    return f"{day:%Y%m%d}T{hour:02d}{minute:02d}00Z"


def _serve_ics(listener: Listener, path: str, state: dict) -> str:
    def handler(request):
        if_none_match = next(
            (v for k, v in request.headers.items() if k.lower() == "if-none-match"), None
        )
        etag = state.get("etag")
        if etag and if_none_match == etag:
            return 304, {"ETag": etag}, b""
        headers = {"Content-Type": "text/calendar; charset=utf-8"}
        if etag:
            headers["ETag"] = etag
        return 200, headers, state["body"]

    listener.route("GET", path, handler)
    return f"{listener.base_url}{path}"


def _this_month(day: int, hour: int, minute: int = 0) -> dt.datetime:
    today = dt.date.today()
    return dt.datetime(today.year, today.month, day, hour, minute).astimezone()


def _month_grid(today: dt.date) -> list[dt.date]:
    """The 42 days the month view shows, from the Sunday on or before the first."""
    first = today.replace(day=1)
    grid_start = first - dt.timedelta(days=(first.weekday() + 1) % 7)
    return [grid_start + dt.timedelta(days=offset) for offset in range(42)]


def _event(
    owner: Actor,
    title: str,
    start: dt.datetime,
    calendar_id: str | None = None,
    meta: dict | None = None,
    **fields,
):
    with owner.client() as client:
        created = create_event(
            client,
            calendar_id or default_calendar_id(client),
            title=title,
            start_at=to_ns(start),
            end_at=to_ns(start) + HOUR_NS,
            meta=NO_REMINDER if meta is None else meta,
            **fields,
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _saved(owner: Actor, title: str, today: dt.date | None = None) -> dict:
    """The owner's event of that title in this month's view, as the page loads it."""
    grid = _month_grid(today or dt.date.today())
    start = to_ns(dt.datetime.combine(grid[0], dt.time()).astimezone())
    with owner.client() as client:
        listed = events_between(client, start, start + 43 * DAY_NS)
    matching = [event for event in listed if event["title"] == title]
    assert matching, f"no event titled {title!r} was saved"
    return matching[0]


def _chip(page: Page, title: str) -> Locator:
    """The event's own button, not the day or hour cell around it that shares its name."""
    return page.get_by_role("button", name=title).filter(has_not=page.get_by_role("button"))


def _default_calendar_name(owner: Actor) -> str:
    """The account's own calendar, where an event goes when no other is picked."""
    with owner.client() as client:
        listed = client.get("/api/v1/calendars/")
    assert listed.status_code == 200, listed.text
    return next(calendar["name"] for calendar in listed.json() if calendar["is_default"])


def _days_showing(page: Page, title: str) -> list[int]:
    """The day numbers of the month-view squares holding the event, in grid order."""
    return days_showing(page, _chip(page, title))


def _open_editor(page: Page, at: dt.time = dt.time(12), zone: ZoneInfo | None = None) -> Locator:
    """The header's editor, opened at `at` today in `zone` (the runner's by default): its new event
    starts then."""
    page.clock.set_fixed_time(dt.datetime.combine(dt.datetime.now(zone).date(), at, zone))
    page.goto("/calendar")
    page.get_by_role("button", name="Create", exact=True).click()
    editor = page.get_by_role("dialog")
    _no_reminder(editor)
    return editor


def _fill_when(editor: Locator, day: dt.date, start: str, end: str) -> None:
    pick_date(date_field(editor, "Start date"), day)
    editor.locator('input[type="time"]').first.fill(start)
    editor.locator('input[type="time"]').last.fill(end)


def _reminder_select(editor: Locator) -> Locator:
    return editor.locator("select").filter(
        has=editor.page.get_by_role("option", name="At time of event")
    )


def _no_reminder(editor: Locator) -> None:
    _reminder_select(editor).select_option(label="None")


def _repeat(editor: Locator, label: str) -> None:
    repeat = editor.locator("select").filter(has=editor.page.get_by_role("option", name="Weekly"))
    repeat.select_option(label=label)


def _save(editor: Locator, button: str) -> None:
    with editor.page.expect_response(lambda response: "/calendars/events/" in response.url):
        editor.get_by_role("button", name=button, exact=True).click()
    expect(editor).to_be_hidden()


def _switch_view(page: Page, current: str, target: str) -> None:
    page.get_by_role("button", name=current, exact=True).click()
    page.get_by_role("button", name=target, exact=True).click()
    # the menu closes, leaving only the switch that now names the view
    expect(page.get_by_role("button", name=target, exact=True)).to_have_count(1)


# ---------------------------------------------------------------- create, edit, delete


def test_an_event_created_from_the_header_is_saved_as_typed(page_for, make_user):
    owner = make_user()
    title = _title("Dentist")
    page = page_for(owner)

    editor = _open_editor(page)
    editor.get_by_placeholder("Event title").fill(title)
    _fill_when(editor, _this_month(21, 0).date(), "10:30", "11:45")
    editor.get_by_placeholder("Add location").fill("Main St 4")
    editor.get_by_placeholder("Add description").fill("bring the x-rays")
    _save(editor, "Create")

    expect(_chip(page, title)).to_be_visible()
    assert _days_showing(page, title) == [21]
    saved = _saved(owner, title)
    assert (saved["start_at"], saved["end_at"], saved["all_day"]) == (
        to_ns(_this_month(21, 10, 30)),
        to_ns(_this_month(21, 11, 45)),
        False,
    )
    assert (saved["location"], saved["description"]) == ("Main St 4", "bring the x-rays")


def test_an_all_day_event_runs_from_midnight_to_the_end_of_the_day(page_for, make_user):
    owner = make_user()
    title = _title("Holiday")
    page = page_for(owner)

    editor = _open_editor(page)
    editor.get_by_placeholder("Event title").fill(title)
    _fill_when(editor, _this_month(17, 0).date(), "10:00", "11:00")
    editor.get_by_label("All day").check()
    expect(editor.locator('input[type="time"]')).to_have_count(0)
    _save(editor, "Create")

    calendar = _default_calendar_name(owner)
    expect(_chip(page, title)).to_have_text(re.compile(rf"^\s*{title}\s*,\s*{calendar}\s*$"))
    saved = _saved(owner, title)
    assert (saved["start_at"], saved["end_at"], saved["all_day"]) == (
        to_ns(_this_month(17, 0)),
        to_ns(_this_month(17, 23, 59)),
        True,
    )


def test_an_event_created_late_in_the_evening_ends_on_its_own_day(page_for, make_user):
    owner = make_user()
    title = _title("Breakfast")
    page = page_for(owner)

    editor = _open_editor(page, at=dt.time(23, 30))
    editor.get_by_placeholder("Event title").fill(title)
    _fill_when(editor, _this_month(21, 0).date(), "10:30", "11:45")
    _save(editor, "Create")

    expect(_chip(page, title).first).to_be_visible()
    saved = _saved(owner, title)
    assert saved["end_at"] == to_ns(_this_month(21, 11, 45)), (
        "an event created after 23:00 was saved ending a day late, the day after the one typed: "
        "the editor's default end on the next day keeps its offset (open-webui/open-webui#31994)"
    )
    assert _days_showing(page, title) == [21]


@pytest.mark.regression
def test_a_date_two_months_ahead_is_picked_with_the_keyboard_alone(page_for, make_user):
    owner = make_user()
    title = _title("Visa")
    page = page_for(owner, timezone_id=KIRITIMATI.key, locale="en-US")

    editor = _open_editor(page, zone=KIRITIMATI)
    today = dt.datetime.now(KIRITIMATI).date()
    editor.get_by_placeholder("Event title").fill(title)
    field = date_field(editor, "Start date")
    expect(field).to_have_accessible_name(f"Start date: {full_date(today)}")
    field.focus()
    page.keyboard.press("Enter")

    grid = page.get_by_role("grid", name=f"{today:%B %Y}")
    first_weekday, days = monthrange(today.year, today.month)
    weeks = -(-(first_weekday + days) // 7)
    expect(grid.get_by_role("columnheader")).to_have_count(7)
    expect(grid.get_by_role("row")).to_have_count(weeks + 1)
    expect(grid.get_by_role("gridcell")).to_have_count(weeks * 7)
    expect(page.get_by_role("menuitem", name=full_date(today), exact=True)).to_have_count(0)
    _expect_focused_day(page, today)

    monday = today - dt.timedelta(days=today.weekday())
    for key, day in [
        ("ArrowRight", today + dt.timedelta(days=1)),
        ("ArrowLeft", today),
        ("ArrowDown", today + dt.timedelta(days=7)),
        ("ArrowUp", today),
        ("End", monday + dt.timedelta(days=6)),
        ("Home", monday),
        ("PageDown", _months_later(monday, 1)),
        ("PageDown", _months_later(monday, 2)),
    ]:
        page.keyboard.press(key)
        _expect_focused_day(page, day)
    target = day
    # a week at a time over the end of the month and back
    weeks_left = (monthrange(target.year, target.month)[1] - target.day) // 7 + 1
    for key in ["ArrowDown"] * weeks_left + ["ArrowUp"] * weeks_left:
        day += dt.timedelta(days=7 if key == "ArrowDown" else -7)
        page.keyboard.press(key)
        _expect_focused_day(page, day)
    page.keyboard.press("Enter")

    expect(grid).to_be_hidden()
    expect(field).to_have_accessible_name(f"Start date: {full_date(target)}")
    editor.locator('input[type="time"]').first.fill("10:30")
    editor.locator('input[type="time"]').last.fill("11:45")
    _save(editor, "Create")

    day_start = to_ns(dt.datetime.combine(target, dt.time(), KIRITIMATI))
    with owner.client() as client:
        listed = events_between(client, day_start, day_start + DAY_NS)
    saved = [event for event in listed if event["title"] == title]
    assert [event["start_at"] for event in saved] == [
        to_ns(dt.datetime.combine(target, dt.time(10, 30), KIRITIMATI))
    ], "the day picked by keyboard was not saved on that day (open-webui/open-webui#35727)"


def _months_later(day: dt.date, months: int) -> dt.date:
    """The same day `months` later, or that month's last day when it has fewer days."""
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return day.replace(year=year, month=month, day=min(day.day, monthrange(year, month)[1]))


def _expect_focused_day(page: Page, day: dt.date) -> None:
    """Focus is on the day's cell, in a month that shows the day's own month."""
    expect(page.get_by_role("grid", name=f"{day:%B %Y}")).to_be_visible()
    expect(page.get_by_role("gridcell", name=full_date(day), exact=True)).to_be_focused()


def test_clicking_an_empty_day_opens_it_and_its_nine_oclock_slot_starts_an_event(
    page_for, make_user
):
    owner = make_user()
    title = _title("Call")
    day = _this_month(20, 9).date()
    page = page_for(owner, path="/calendar")

    day_button(page, day).click()
    expect(page.get_by_text(day.strftime("%a, %B %-d, %Y"), exact=True)).to_be_visible()
    hour_slot(page, day, 9).click()
    editor = page.get_by_role("dialog")
    editor.get_by_placeholder("Event title").fill(title)
    _no_reminder(editor)
    _save(editor, "Create")

    saved = _saved(owner, title)
    assert (saved["start_at"], saved["end_at"]) == (
        to_ns(_this_month(20, 9)),
        to_ns(_this_month(20, 10)),
    )


def test_an_edited_event_shows_its_new_title_and_keeps_its_time(page_for, make_user):
    owner = make_user()
    title, renamed = _title("Standup"), _title("Retro")
    event_id = _event(owner, title, _this_month(14, 9), location="Room 1")
    page = page_for(owner, path="/calendar")

    _chip(page, title).click()
    editor = page.get_by_role("dialog")
    expect(editor.get_by_placeholder("Add location")).to_have_value("Room 1")
    editor.get_by_placeholder("Event title").fill(renamed)
    editor.get_by_placeholder("Add location").fill("Room 2")
    editor.get_by_placeholder("Add description").fill("bring notes")
    _save(editor, "Save")

    expect(_chip(page, renamed)).to_be_visible()
    expect(_chip(page, title)).to_have_count(0)
    with owner.client() as client:
        stored = client.get(f"/api/v1/calendars/events/{event_id}").json()
    assert (stored["title"], stored["location"], stored["description"]) == (
        renamed,
        "Room 2",
        "bring notes",
    )
    assert stored["start_at"] == to_ns(_this_month(14, 9))


def test_a_deleted_event_leaves_the_calendar(page_for, make_user):
    owner = make_user()
    title = _title("Lunch")
    event_id = _event(owner, title, _this_month(11, 12))
    page = page_for(owner, path="/calendar")

    _chip(page, title).click()
    page.get_by_role("dialog").get_by_role("button", name="Delete", exact=True).click()
    page.get_by_role("button", name="Confirm", exact=True).click()

    expect(_chip(page, title)).to_have_count(0)
    with owner.client() as client:
        assert client.get(f"/api/v1/calendars/events/{event_id}").status_code == 404


# ---------------------------------------------------------------- views


def test_the_week_and_day_views_show_only_their_own_days(page_for, make_user):
    owner = make_user()
    today_title, tomorrow_title = _title("Today"), _title("Tomorrow")
    today = dt.datetime.combine(dt.date.today(), dt.time(14)).astimezone()
    tomorrow = today + dt.timedelta(days=1)
    _event(owner, today_title, today)
    _event(owner, tomorrow_title, tomorrow)
    page = page_for(owner, path="/calendar")
    expect(_chip(page, today_title)).to_be_visible()

    _switch_view(page, "Month", "Week")
    expect(hour_slot(page, today.date(), 1)).to_be_visible()
    expect(_chip(page, today_title)).to_have_count(1)

    _switch_view(page, "Week", "Day")
    expect(page.get_by_text(today.strftime("%a, %B %-d, %Y"), exact=True)).to_be_visible()
    expect(_chip(page, today_title)).to_be_visible()
    expect(_chip(page, tomorrow_title)).to_have_count(0)

    page.get_by_role("button", name="Next", exact=True).click()
    expect(page.get_by_text(tomorrow.strftime("%a, %B %-d, %Y"), exact=True)).to_be_visible()
    expect(_chip(page, tomorrow_title)).to_be_visible()
    expect(_chip(page, today_title)).to_have_count(0)

    page.get_by_role("button", name="Today", exact=True).click()
    expect(page.get_by_text(today.strftime("%a, %B %-d, %Y"), exact=True)).to_be_visible()
    expect(_chip(page, today_title)).to_be_visible()
    expect(_chip(page, tomorrow_title)).to_have_count(0)

    _switch_view(page, "Day", "Month")
    expect(_chip(page, today_title)).to_be_visible()
    expect(_chip(page, tomorrow_title)).to_be_visible()


def test_earlier_and_custom_reminder_choices_save_and_reopen(page_for, make_user):
    owner = make_user()
    preset_title, custom_title = _title("Conference"), _title("Flight")
    next_month = _months_later(dt.date.today().replace(day=20), 1)
    custom_day = next_month.replace(day=21)
    custom_id = _event(
        owner,
        custom_title,
        dt.datetime.combine(custom_day, dt.time(11)).astimezone(),
        meta={"alert_minutes": 45},
    )
    page = page_for(owner, path="/calendar", locale="en-US")

    page.get_by_role("button", name="Create", exact=True).click()
    editor = page.get_by_role("dialog")
    reminder = _reminder_select(editor)
    for choice in ("2 hours before", "1 day before", "2 days before", "1 week before"):
        expect(reminder.get_by_role("option", name=choice, exact=True)).to_have_count(1)
    editor.get_by_placeholder("Event title").fill(preset_title)
    _fill_when(editor, next_month, "09:00", "10:00")
    reminder.select_option(label="1 week before")
    _save(editor, "Create")

    page.get_by_role("button", name="Next", exact=True).click()
    expect(_chip(page, preset_title)).to_be_visible()
    assert _saved(owner, preset_title, next_month)["meta"]["alert_minutes"] == 10080

    _chip(page, preset_title).click()
    editor = page.get_by_role("dialog")
    reminder = _reminder_select(editor)
    expect(reminder.locator("option:checked")).to_have_text("1 week before")
    reminder.select_option(label="1 day before")
    _save(editor, "Save")

    page.reload()
    page.get_by_role("button", name="Next", exact=True).click()
    expect(_chip(page, preset_title)).to_be_visible()
    _chip(page, preset_title).click()
    editor = page.get_by_role("dialog")
    expect(_reminder_select(editor).locator("option:checked")).to_have_text("1 day before")
    editor.get_by_role("button", name="Cancel", exact=True).click()
    expect(editor).to_be_hidden()
    assert _saved(owner, preset_title, next_month)["meta"]["alert_minutes"] == 1440

    _chip(page, custom_title).click()
    editor = page.get_by_role("dialog")
    expect(_reminder_select(editor).locator("option:checked")).to_have_text("45 minutes before")
    _save(editor, "Save")
    with owner.client() as client:
        stored = client.get(f"/api/v1/calendars/events/{custom_id}").json()
    assert stored["meta"]["alert_minutes"] == 45


# ---------------------------------------------------------------- repeating events


def test_a_weekly_event_from_the_editor_shows_every_seventh_day(page_for, make_user):
    owner = make_user()
    title = _title("Choir")
    grid = _month_grid(dt.date.today())
    first_day = grid[3]
    page = page_for(owner)

    editor = _open_editor(page)
    editor.get_by_placeholder("Event title").fill(title)
    _fill_when(editor, first_day, "18:00", "19:30")
    _repeat(editor, "Weekly")
    _save(editor, "Create")

    expect(_chip(page, title).first).to_be_visible()
    expect(_chip(page, title)).to_have_count(6)
    assert _days_showing(page, title) == [grid[3 + 7 * week].day for week in range(6)]


def test_a_weekday_event_stays_on_weekdays_in_a_browser_far_from_utc(page_for, make_user):
    owner = make_user()
    title = _title("Gym")
    today_in_tokyo = dt.datetime.now(TOKYO).date()
    grid = _month_grid(today_in_tokyo)
    first_monday = grid[1]
    page = page_for(owner, **IN_TOKYO)

    # six in the morning in Tokyo is still Sunday in UTC and in Europe
    editor = _open_editor(page, zone=TOKYO)
    editor.get_by_placeholder("Event title").fill(title)
    _fill_when(editor, first_monday, "06:00", "07:00")
    _repeat(editor, "Monday – Friday")
    _save(editor, "Create")

    weekdays = [day for day in grid[1:] if day.weekday() < 5]
    expect(_chip(page, title)).to_have_count(len(weekdays))
    assert _days_showing(page, title) == [day.day for day in weekdays]
    saved = _saved(owner, title, today_in_tokyo)
    assert saved["start_at"] == to_ns(dt.datetime.combine(first_monday, dt.time(6), TOKYO))


@pytest.mark.regression
def test_saving_a_later_occurrence_keeps_the_series_start(page_for, make_user):
    owner = make_user()
    title, renamed = _title("Review"), _title("Design review")
    series_start = _this_month(1, 10)
    event_id = _event(owner, title, series_start, rrule="FREQ=WEEKLY")
    page = page_for(owner, path="/calendar")

    expect(_chip(page, title).first).to_be_visible()
    _chip(page, title).nth(2).click()
    editor = page.get_by_role("dialog")
    editor.get_by_placeholder("Event title").fill(renamed)
    _save(editor, "Save")

    with owner.client() as client:
        stored = client.get(f"/api/v1/calendars/events/{event_id}").json()
    assert stored["start_at"] == to_ns(series_start), (
        "saving the third occurrence moved the series to its day and dropped the earlier ones"
        " (#30970, fix PR #30971)"
    )


# ---------------------------------------------------------------- calendars and sources


def test_hiding_a_calendar_in_the_menu_hides_its_events(page_for, make_user):
    owner = make_user()
    name, title = _title("Club"), _title("Match")
    page = page_for(owner, path="/calendar")

    make_calendar(page, name)
    with owner.client() as client:
        calendars = client.get("/api/v1/calendars/").json()
    calendar_id = next(calendar["id"] for calendar in calendars if calendar["name"] == name)
    _event(owner, title, _this_month(19, 15), calendar_id=calendar_id)

    page.reload()
    expect(_chip(page, title)).to_be_visible()
    toggle_calendar(page, name, shown=False)
    expect(_chip(page, title)).to_have_count(0)
    toggle_calendar(page, name, shown=True)
    expect(_chip(page, title)).to_be_visible()


def test_a_calendar_renamed_and_recoloured_from_the_menu_keeps_its_events(page_for, make_user):
    owner = make_user()
    name, new_name, title = _title("Club"), _title("Sailing club"), _title("Regatta")
    with owner.client() as client:
        created = client.post("/api/v1/calendars/create", json={"name": name, "color": "#3b82f6"})
    assert created.status_code == 200, created.text
    calendar_id = created.json()["id"]
    _event(owner, title, _this_month(18, 10), calendar_id=calendar_id)
    page = page_for(owner, path="/calendar")
    expect(_chip(page, title)).to_be_visible()

    dialog = open_calendar_editor(page, name)
    dialog.get_by_placeholder("Calendar name").fill(new_name)
    colors = dialog.get_by_role("radiogroup", name="Color")
    expect(colors.get_by_role("radio", name="#3b82f6", exact=True)).to_have_attribute(
        "aria-checked", "true"
    )
    pick_calendar_color(dialog, "#22c55e")
    expect(colors.get_by_role("radio", name="#3b82f6", exact=True)).to_have_attribute(
        "aria-checked", "false"
    )
    dialog.get_by_role("button", name="Save", exact=True).click()
    expect(dialog).to_be_hidden()

    menu = open_calendars_menu(page)
    expect(calendar_item(menu, new_name)).to_be_visible()
    expect(calendar_item(menu, name)).to_have_count(0)
    close_menu(page, menu)
    with owner.client() as client:
        calendars = client.get("/api/v1/calendars/").json()
    saved = [calendar for calendar in calendars if calendar["id"] == calendar_id]
    assert [(calendar["name"], calendar["color"]) for calendar in saved] == [
        (new_name, "#22c55e")
    ], f"the calendar was saved as {saved}"
    assert len(calendars) == len({calendar["id"] for calendar in calendars})
    assert [calendar["name"] for calendar in calendars].count(new_name) == 1, (
        "saving the edit made a second calendar"
    )
    page.reload()
    expect(_chip(page, title)).to_be_visible()


def test_an_event_the_model_made_shows_at_its_local_time(page_for, make_user, upstream):
    owner = make_user()
    title = _title("Pharmacy")
    tokyo_month = dt.datetime.now(TOKYO).date().replace(day=20)
    with owner.client() as client:
        set_timezone(client, "Asia/Tokyo")
        result = run_tool(
            client,
            upstream,
            "manage_calendar_event",
            {
                "method": "create",
                "event": {
                    "title": title,
                    "start": f"{tokyo_month.isoformat()} 09:00",
                    "reminder_minutes": -1,
                },
            },
        )
    assert result.startswith("{") and json.loads(result).get("status") == "success", (
        f"calendar tool did not create the event: {result}"
    )

    page = page_for(owner, path="/calendar", **IN_TOKYO)

    calendar = _default_calendar_name(owner)
    expect(_chip(page, title)).to_have_text(
        re.compile(rf"^\s*9:00\W*AM\s*{title}\s*,\s*{calendar}\s*$")
    )
    assert _days_showing(page, title) == [20]


def test_another_account_sees_an_event_only_once_its_calendar_is_shared(page_for, make_user):
    owner, reader, stranger = make_user(), make_user(), make_user()
    title, own_title = _title("Offsite"), _title("Own")
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with owner.client() as client:
        shared = client.post(
            "/api/v1/calendars/create", json={"name": "Team", "access_grants": [grant]}
        )
    assert shared.status_code == 200, shared.text
    _event(owner, title, _this_month(22, 11), calendar_id=shared.json()["id"])
    _event(stranger, own_title, _this_month(22, 13))

    stranger_page = page_for(stranger, path="/calendar")
    expect(_chip(stranger_page, own_title)).to_be_visible()
    expect(_chip(stranger_page, title)).to_have_count(0)

    reader_page = page_for(reader, path="/calendar")
    expect(_chip(reader_page, title)).to_be_visible()


def test_a_scheduled_automation_shows_under_scheduled_tasks_and_opens_its_page(
    page_for, make_user, admin, preserve
):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["automations"] = True
        granted = client.post("/api/v1/users/default/permissions", json=permissions)
    assert granted.status_code == 200, granted.text
    owner = make_user()
    tomorrow = dt.datetime.now(TOKYO).date() + dt.timedelta(days=1)
    once = f"DTSTART:{tomorrow:%Y%m%d}T101500\nRRULE:FREQ=DAILY;COUNT=1"
    names = {kind: _title(kind) for kind in ("Backup", "Deploy hook", "Ad hoc")}
    triggers = {
        "Backup": [auto.schedule(once), auto.webhook()],
        "Deploy hook": [auto.webhook()],
        "Ad hoc": [],
    }
    with owner.client() as client:
        set_timezone(client, "Asia/Tokyo")
        made = {
            kind: auto.create(
                client, auto.form("Check the backups.", name=names[kind], triggers=triggers[kind])
            )
            for kind in names
        }

    page = page_for(owner, path="/calendar", **IN_TOKYO)

    backup = _chip(page, names["Backup"])
    expect(backup).to_have_text(
        re.compile(rf"^\s*10:15\W*AM\s*{names['Backup']}\s*,\s*Scheduled Tasks\s*$")
    )
    assert _days_showing(page, names["Backup"]) == [tomorrow.day]
    for kind in ("Deploy hook", "Ad hoc"):
        expect(_chip(page, names[kind])).to_have_count(0)
    backup.click()
    expect(page).to_have_url(re.compile(rf"/automations/{made['Backup']['id']}$"))


# ---------------------------------------------------------------- calendar sync UI


@pytest.mark.slow
def test_subscribing_to_an_ical_link_shows_read_only_events_and_refreshes(
    page_for, sync_instance, listener
):
    owner = create_user(sync_instance)
    cal_name = _title("Team Feed")
    initial_title, updated_title = _title("Sprint Planning"), _title("Sprint Demo")
    day = dt.datetime.now(dt.timezone.utc).date().replace(day=15)
    feed_state = {
        "etag": '"v1"',
        "body": vcalendar(
            [
                vevent(
                    "sub-1@example.com",
                    initial_title,
                    _utc_stamp(day, 10),
                    _utc_stamp(day, 11),
                    location="Room C",
                    description="Quarterly roadmap",
                )
            ],
            name=cal_name,
        ),
    }
    feed_url = _serve_ics(listener, f"/feed-{uuid.uuid4().hex[:6]}.ics", feed_state)
    page = page_for(owner, path="/calendar", timezone_id="UTC", locale="en-US")

    open_calendars_menu(page).get_by_role("menuitem", name="Subscribe to calendar…").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("iCal link").fill(feed_url)
    with page.expect_response(lambda response: response.url.endswith("/calendars/subscribe")):
        dialog.get_by_role("button", name="Subscribe", exact=True).click()
    expect(dialog).to_be_hidden()

    expect(_chip(page, initial_title)).to_be_visible()
    assert _days_showing(page, initial_title) == [15]

    _chip(page, initial_title).click()
    editor = page.get_by_role("dialog")
    expect(editor).to_be_visible()
    expect(editor.get_by_label("Event title")).to_have_value(initial_title)
    expect(editor.get_by_label("Event title")).to_be_disabled()
    expect(editor.get_by_placeholder("Add location")).to_have_value("Room C")
    expect(editor.get_by_placeholder("Add location")).to_be_disabled()
    expect(editor.get_by_placeholder("Add description")).to_have_value("Quarterly roadmap")
    expect(editor.get_by_placeholder("Add description")).to_be_disabled()
    expect(editor.get_by_text("From a subscribed calendar", exact=True)).to_be_visible()
    expect(editor.get_by_role("button", name="Save", exact=True)).to_have_count(0)
    expect(editor.get_by_role("button", name="Delete", exact=True)).to_have_count(0)
    editor.get_by_role("button", name="Close", exact=True).click()
    expect(editor).to_be_hidden()

    menu = open_calendars_menu(page)
    expect(calendar_item(menu, cal_name)).to_have_attribute("aria-checked", "true")
    close_menu(page, menu)

    page.get_by_role("button", name="Create", exact=True).click()
    new_editor = page.get_by_role("dialog")
    expect(new_editor.get_by_role("option", name=cal_name, exact=True)).to_have_count(0)
    new_editor.get_by_role("button", name="Cancel", exact=True).click()
    expect(new_editor).to_be_hidden()

    feed_state["etag"] = '"v2"'
    feed_state["body"] = vcalendar(
        [
            vevent(
                "sub-1@example.com",
                updated_title,
                _utc_stamp(day, 10),
                _utc_stamp(day, 11),
                location="Room C",
                description="Quarterly roadmap",
            )
        ],
        name=cal_name,
    )
    edit_dialog = open_calendar_editor(page, cal_name)
    expect(edit_dialog.get_by_text("Subscribed from", exact=True)).to_be_visible()
    expect(edit_dialog.get_by_text(feed_url, exact=True)).to_be_visible()
    expect(edit_dialog.get_by_role("switch", name="Publish calendar")).to_have_count(0)
    expect(edit_dialog.get_by_role("button", name="Import .ics", exact=True)).to_have_count(0)
    refresh_button = edit_dialog.get_by_role("button", name="Refresh now", exact=True)
    with page.expect_response(lambda response: response.url.endswith("/refresh")):
        refresh_button.click()
    expect(refresh_button).to_be_enabled()
    edit_dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(edit_dialog).to_be_hidden()

    expect(_chip(page, updated_title)).to_be_visible()
    expect(_chip(page, initial_title)).to_have_count(0)
    assert _days_showing(page, updated_title) == [15]


@pytest.mark.slow
def test_connecting_a_caldav_account_discovers_and_syncs_its_calendar(
    page_for, sync_instance, listener
):
    owner = create_user(sync_instance)
    work_name, extra_name = _title("Work"), _title("Side")
    remote_title, edited_title = _title("Team Sync"), _title("Team Sync Updated")
    skipped_title = _title("Unselected")
    day = dt.datetime.now(dt.timezone.utc).date().replace(day=16)
    caldav = serve_caldav(
        listener,
        username="caluser",
        password="cal-secret-v1",
        collections=(
            CalDAVCollection(slug="work", name=work_name, color="#0ea5e9", components=("VEVENT",)),
            CalDAVCollection(slug="side", name=extra_name, color="#22c55e", components=("VEVENT",)),
            CalDAVCollection(slug="tasks", name="Tasks Only", components=("VTODO",)),
        ),
    )
    caldav.put_remote(
        "work",
        "remote-1.ics",
        vcalendar(
            [
                vevent(
                    "caldav-1@example.com",
                    remote_title,
                    _utc_stamp(day, 14),
                    _utc_stamp(day, 15),
                )
            ],
            name=work_name,
        ),
    )
    caldav.put_remote(
        "side",
        "remote-2.ics",
        vcalendar(
            [
                vevent(
                    "caldav-2@example.com",
                    skipped_title,
                    _utc_stamp(day, 16),
                    _utc_stamp(day, 17),
                )
            ],
            name=extra_name,
        ),
    )
    page = page_for(owner, path="/calendar", timezone_id="UTC", locale="en-US")

    open_calendars_menu(page).get_by_role("menuitem", name="Add CalDAV account…").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_label("Server").fill(caldav.base_url)
    dialog.get_by_label("Username").fill("caluser")
    dialog.get_by_label("Password").fill("wrong-password")
    with page.expect_response(
        lambda response: response.url.endswith("/calendars/caldav/discover")
    ) as failed_discover:
        dialog.get_by_role("button", name="Continue", exact=True).click()
    assert failed_discover.value.status == 400
    expect(dialog.get_by_label("Server")).to_be_visible()
    expect(dialog.get_by_role("button", name="Continue", exact=True)).to_be_enabled()

    dialog.get_by_label("Password").fill("cal-secret-v1")
    with page.expect_response(
        lambda response: response.url.endswith("/calendars/caldav/discover")
    ) as ok_discover:
        dialog.get_by_role("button", name="Continue", exact=True).click()
    assert ok_discover.value.status == 200

    work_box = dialog.get_by_role("checkbox", name=work_name, exact=True)
    extra_box = dialog.get_by_role("checkbox", name=extra_name, exact=True)
    expect(work_box).to_have_attribute("aria-checked", "true")
    expect(extra_box).to_have_attribute("aria-checked", "true")
    expect(dialog.get_by_text("Tasks Only")).to_have_count(0)
    extra_box.click()
    expect(extra_box).to_have_attribute("aria-checked", "false")

    with page.expect_response(
        lambda response: response.url.endswith("/calendars/caldav/connect")
    ) as connected:
        dialog.get_by_role("button", name="Add", exact=True).click()
    assert connected.value.status == 200
    expect(dialog).to_be_hidden()

    expect(_chip(page, remote_title)).to_be_visible()
    assert _days_showing(page, remote_title) == [16]
    expect(_chip(page, skipped_title)).to_have_count(0)

    _chip(page, remote_title).click()
    editor = page.get_by_role("dialog")
    expect(editor).to_be_visible()
    expect(editor.get_by_text("From a subscribed calendar")).to_have_count(0)
    expect(editor.get_by_label("Event title")).to_be_enabled()
    editor.get_by_label("Event title").fill(edited_title)
    _save(editor, "Save")

    expect(_chip(page, edited_title)).to_be_visible()
    expect(_chip(page, remote_title)).to_have_count(0)
    pushed = b"".join(item.content for item in caldav.stored_items("work").values())
    assert f"SUMMARY:{edited_title}".encode("utf-8") in pushed, (
        "saving a CalDAV event in the editor did not push the updated summary to the server"
    )

    menu = open_calendars_menu(page)
    expect(calendar_item(menu, work_name)).to_have_attribute("aria-checked", "true")
    expect(calendar_item(menu, extra_name)).to_have_count(0)
    close_menu(page, menu)

    edit_dialog = open_calendar_editor(page, work_name)
    expect(edit_dialog.get_by_text("CalDAV calendar", exact=True)).to_be_visible()
    expect(edit_dialog.get_by_text(caldav.calendar_url("work"), exact=True)).to_be_visible()
    expect(edit_dialog.get_by_text("caluser", exact=True)).to_be_visible()
    expect(edit_dialog.get_by_role("button", name="Change password", exact=True)).to_be_visible()
    expect(edit_dialog.get_by_role("button", name="Refresh now", exact=True)).to_be_visible()
    expect(edit_dialog.get_by_role("switch", name="Publish calendar")).to_have_count(0)
    edit_dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(edit_dialog).to_be_hidden()
    expect(page.get_by_role("button", name="Calendars", exact=True)).to_have_attribute(
        "aria-expanded", "false"
    )

    open_calendars_menu(page).get_by_role("menuitem", name="Add CalDAV account…").click()
    reopen = page.get_by_role("dialog")
    reopen.get_by_label("Server").fill(caldav.base_url)
    reopen.get_by_label("Username").fill("caluser")
    reopen.get_by_label("Password").fill("cal-secret-v1")
    with page.expect_response(lambda response: response.url.endswith("/calendars/caldav/discover")):
        reopen.get_by_role("button", name="Continue", exact=True).click()
    expect(reopen.get_by_role("checkbox", name=work_name, exact=True)).to_be_disabled()
    expect(reopen.get_by_text("Added", exact=True)).to_be_visible()
    expect(reopen.get_by_role("checkbox", name=extra_name, exact=True)).to_be_enabled()
    reopen.get_by_role("button", name="Cancel", exact=True).click()
    expect(reopen).to_be_hidden()


def test_publishing_a_calendar_copies_a_working_link_and_revoking_stops_it(page_for, make_user):
    owner = make_user()
    cal_name, event_title = _title("Roadmap"), _title("Launch")
    with owner.client() as client:
        created = client.post("/api/v1/calendars/create", json={"name": cal_name})
    assert created.status_code == 200, created.text
    calendar_id = created.json()["id"]
    _event(owner, event_title, _this_month(18, 10), calendar_id=calendar_id)
    page = page_for(owner, path="/calendar")
    expect(_chip(page, event_title)).to_be_visible()

    reader = loopback_clipboard(page, owner)
    try:
        dialog = open_calendar_editor(page, cal_name)
        publish_switch = dialog.get_by_role("switch", name="Publish calendar")
        link_input = dialog.get_by_label("iCal link")
        expect(publish_switch).to_have_attribute("aria-checked", "false")
        expect(link_input).to_have_count(0)

        with page.expect_response(
            lambda response: (
                response.url.endswith(f"/calendars/{calendar_id}/publish")
                and response.request.method == "POST"
            )
        ):
            publish_switch.click()
        expect(publish_switch).to_have_attribute("aria-checked", "true")
        expect(publish_switch).to_be_enabled()
        expect(link_input).to_be_visible()
        first_url = link_input.input_value()
        assert re.search(
            rf"/api/v1/calendars/{re.escape(calendar_id)}/publish/.+\.ics$", first_url
        ), f"unexpected published link shown in dialog: {first_url!r}"
        expect(dialog.get_by_role("link", name="Open in Calendar", exact=True)).to_have_attribute(
            "href", re.sub(r"^https?:", "webcal:", first_url)
        )

        dialog.get_by_role("button", name="Copy", exact=True).click()
        assert copied(reader) == first_url

        first_feed = httpx.get(loopback_url(first_url, urlsplit(first_url).path), timeout=15.0)
        assert first_feed.status_code == 200, first_feed.text
        assert first_feed.headers["content-type"].startswith("text/calendar")
        assert "BEGIN:VCALENDAR" in first_feed.text
        assert f"SUMMARY:{event_title}" in first_feed.text

        reset_button = dialog.get_by_role("button", name="Reset link", exact=True)
        with page.expect_response(
            lambda response: (
                response.url.endswith(f"/calendars/{calendar_id}/publish")
                and response.request.method == "POST"
            )
        ):
            reset_button.click()
        expect(link_input).not_to_have_value(first_url)
        expect(publish_switch).to_be_enabled()
        rotated_url = link_input.input_value()
        assert (
            httpx.get(loopback_url(first_url, urlsplit(first_url).path), timeout=15.0).status_code
            == 404
        )
        rotated_feed = httpx.get(
            loopback_url(rotated_url, urlsplit(rotated_url).path), timeout=15.0
        )
        assert rotated_feed.status_code == 200, rotated_feed.text
        assert f"SUMMARY:{event_title}" in rotated_feed.text

        with page.expect_response(
            lambda response: (
                response.url.endswith(f"/calendars/{calendar_id}/publish")
                and response.request.method == "DELETE"
            )
        ):
            publish_switch.click()
        expect(publish_switch).to_have_attribute("aria-checked", "false")
        expect(publish_switch).to_be_enabled()
        expect(link_input).to_have_count(0)
        expect(reset_button).to_have_count(0)
        assert (
            httpx.get(
                loopback_url(rotated_url, urlsplit(rotated_url).path), timeout=15.0
            ).status_code
            == 404
        )

        dialog.get_by_role("button", name="Cancel", exact=True).click()
        expect(dialog).to_be_hidden()
    finally:
        reader.close()


# ---------------------------------------------------------------- calendar not available


def test_the_admin_switch_refuses_a_user_the_calendar_page(page_for, make_user, admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config").json()
        switched = client.post(
            "/api/v1/auths/admin/config", json={**current, "ENABLE_CALENDAR": False}
        )
    assert switched.status_code == 200, switched.text

    page = page_for(make_user(), path="/calendar")

    expect_no_permission(page, "/calendar")
    expect(page.get_by_role("button", name="Create", exact=True)).to_have_count(0)


def test_a_user_without_the_calendar_permission_is_refused_the_page(
    page_for, make_user, admin, preserve
):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["calendar"] = False
        withdrawn = client.post("/api/v1/users/default/permissions", json=permissions)
    assert withdrawn.status_code == 200, withdrawn.text

    page = page_for(make_user(), path="/calendar")

    expect_no_permission(page, "/calendar")
    expect(page.get_by_role("button", name="Create", exact=True)).to_have_count(0)
