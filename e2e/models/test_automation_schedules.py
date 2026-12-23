"""Journey: an automation made in the Create dialog, by schedule kind, model, folder and calendar.

A fresh admin creates an automation with each kind the Schedule menu offers (once, hourly,
daily, weekly on chosen days, monthly on a chosen day and a custom rule): each is stored as the
rule the menu built and its page and list entry describe it, and the daily one's next run is at
the time chosen, in the browser's own zone. One filed in a folder from the Destination menu
runs into that folder: its chat is listed there and the
folder's system prompt reaches the model. The calendar's Scheduled Tasks show an active
automation's coming runs, which open the automation; once paused they are gone, and a run made
with Run now shows on today and opens its chat.

Renaming an automation on its page keeps every schedule the menu can show as it was, and the new
name shows on its page tab, which since dev da850248d carries the automation's title. Since dev
9723b3a6a the page is the automation's editor: its Schedule row is the Schedule menu, which names
only the kind, and Save in its header replaces the Edit dialog. The renames share a page: each
group of rules is saved as automations over the API and renamed one after the other in one
signed-in page, and a failure names the rule that was rewritten. Since dev 344491461 the page
writes each schedule out on its trigger card (its kind, unit, days, day of the month and time),
and the kind test reads all of it there. Since dev 792dcb2ff the Create dialog lays the schedule out
on the same card and stores each repeating rule with its start date, so the kind test picks a
fixed start (a Monday) and reads it back on the page.

Since 7d205a86d the list words a schedule with weekdays as the Schedule menu names them ("Mo, Th
at 8:15 AM", "Monthly 15 at 6:00 PM").

Since dev 3fe26a867 the Create dialog opens from New automation's Create manually, and since dev
d69c8ee94 its dates are picked from a month and read from the date field's name. The folder's page
lists the run's chat on its Chats tab (ccc46ec0c), as a button that still links to it
(d773f8fad).

Bugs, both red on dev ebc6add67:

* The Once schedule fills its date with today's date in UTC and its time with the browser's
  local time, so in a browser whose day differs from UTC's the dialog starts on the wrong day
  (yesterday east of UTC, where Create is refused as "Scheduled time must be in the future", and
  tomorrow west of it, where the run comes a day late). The browser's zone is picked from the
  clock so the two days always differ. `test_the_once_schedule_starts_on_the_browsers_own_day`,
  issue open-webui/open-webui#31999.
* The Edit dialog (the page since 9723b3a6a) reads a stored rule into the menu's fields and
  builds it again on Save, which keeps only frequency, interval, days and time. A rule that
  ends, after a number of runs (`COUNT` with its `DTSTART`, as an API client or the model's
  automation tool may save one) or on a date (`UNTIL`, typed as a Custom rule), loses its end
  when the automation is only renamed, and then runs forever.
  `test_renaming_an_automation_keeps_the_end_of_its_schedule`, issue open-webui/open-webui#32000.

Bug, red on dev 2fdf4ce6b: the page saves a schedule rebuilt from its fields even when only the
name changed, which drops the start date the model's automation tool writes, so a schedule meant
to start later runs from the next day on (and an every-other-week one can move by a week).
`test_renaming_an_automation_keeps_a_later_start`, issue open-webui/open-webui#34430, fix PR
branch fix-automation-rename-keeps-start-date.

`test_an_automation_filed_in_a_folder_runs_into_it_under_its_prompt` and
`test_the_calendar_shows_an_active_automations_runs_and_opens_them` are red on dev 93fc3fcb7: since
de73bb830 an automation's run, whose reply is stored before it is asked for, is refused with 409 and
the reply is never written (open-webui/open-webui#32066, fixed by 641c82df1). They pass on
de73bb830^.

Discriminates: passes on dev ebc6add67 apart from the two bugs. In a frontend copy building every
weekly rule without its days the weekly create and rename cases go red, and with the Once date
taken from the local day the Once day test turns green. In backend copies: the create route
storing each rule with a stray trailing separator turns every schedule and rename case red; the
next run computed in UTC turns the daily next-run test red; the middleware's folder lookup
returning no folder turns the folder test red (no prompt); the Scheduled Tasks left out of the
calendar listing turn the calendar test red. On dev 2fdf4ce6b, where the page replaced the Edit
dialog, a frontend copy saving the old title turns the weekly rename case red and one whose
Active switch does not save the calendar test.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from zoneinfo import ZoneInfo

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness import upstream as reply
from harness.calendar_api import set_timezone
from harness.upstream import MOCK_MODEL_ID
from utils.automations_page import (
    automation_row,
    create_manually,
    dialog_name_box,
    dialog_trigger_kind,
    expect_instructions,
    expect_trigger,
    name_box,
    pick_trigger_kind,
    property_row,
    run_entries,
    run_now,
    save_changes,
    status_switch,
    wait_until_loaded,
)
from utils.chat_ui import chat_input, chat_tab_bar, conversation, expect_reply
from utils.date_field import date_field, full_date, pick_date
from utils.folder_page import folder_chat, show_folder_section
from utils.page_tabs import page_tab

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ZONE = "Asia/Tokyo"
IN_ZONE = {"timezone_id": ZONE, "locale": "en-US"}
NEXT_YEAR = dt.date.today().year + 1
MARCH_FIRST = dt.date(NEXT_YEAR, 3, 1)
# a Monday, so a weekly rule's own weekday is one of the days picked
START = MARCH_FIRST + dt.timedelta(days=(7 - MARCH_FIRST.weekday()) % 7)
DTSTART = f"DTSTART:{START:%Y%m%d}"
ONCE_DAY = dt.date(NEXT_YEAR, 3, 3)
UNITS = {"Hourly": "hour", "Daily": "day", "Weekly": "week", "Monthly": "month"}
HARBOUR_PROMPT = "Answer as the harbour master of Port Ellen."


def unique(label: str) -> str:
    return f"{label} {uuid.uuid4().hex[:6]}"


def open_create_dialog(page: Page) -> Locator:
    if not page.url.endswith("/automations"):
        page.goto("/automations")
    dialog = create_manually(page)
    expect(dialog.get_by_role("textbox", name="Instructions")).to_be_visible()
    # a model picked before the dialog finished loading is cleared again
    wait_until_loaded(dialog)
    return dialog


def pick_model(page: Page, dialog: Locator, name: str) -> None:
    dialog.get_by_role("button", name="Select model").first.click()
    picker = page.get_by_role("menu")
    picker.get_by_role("textbox", name="Search a model").fill(name)
    picker.get_by_role("menuitemradio", name=name).click()


def choose_schedule(page: Page, dialog: Locator, kind: str) -> None:
    """Make the dialog's trigger `kind`: Once or Custom from its kind menu, else a Schedule
    repeating every hour, day, week or month."""
    if kind not in UNITS:
        pick_trigger_kind(page, dialog, kind)
        return
    expect(dialog_trigger_kind(dialog)).to_have_text("Schedule")
    repeat = dialog.get_by_role("combobox", name="Repeat")
    repeat.select_option(label=UNITS[kind])
    expect(repeat.locator("option:checked")).to_have_text(UNITS[kind])


def finish(page: Page, dialog: Locator, prompt: str, title: str) -> str:
    """Fill the prompt and name, press Create and return the new automation's id."""
    dialog.get_by_role("textbox", name="Instructions").fill(prompt)
    dialog_name_box(dialog).fill(title)
    dialog.get_by_role("button", name="Create", exact=True).click()
    expect(page).to_have_url(re.compile(r"/automations/[0-9a-f-]+$"))
    expect_instructions(page, prompt)
    return page.url.rsplit("/", 1)[-1]


def stored(owner, automation_id: str) -> dict:
    with owner.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def set_start(page: Page, dialog: Locator) -> None:
    pick_date(date_field(dialog, "Start date"), START)


def set_daily(page: Page, dialog: Locator) -> None:
    dialog.get_by_label("Time", exact=True).fill("07:30")


def set_daily_from_start(page: Page, dialog: Locator) -> None:
    set_start(page, dialog)
    set_daily(page, dialog)


def set_weekly(page: Page, dialog: Locator) -> None:
    set_start(page, dialog)
    dialog.get_by_label("Time", exact=True).fill("08:15")
    # the start's Monday is picked already
    days = dialog.get_by_role("button", name="Days", exact=True)
    expect(days).to_have_text("Mo")
    days.click()
    days_menu = page.get_by_role("menu")
    expect(days_menu.get_by_role("menuitemcheckbox", name="Monday", exact=True)).to_be_checked()
    thursday = days_menu.get_by_role("menuitemcheckbox", name="Thursday", exact=True)
    expect(thursday).not_to_be_checked()
    thursday.click()
    expect(thursday).to_be_checked()
    expect(days).to_have_text("Mo, Th")
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def set_monthly(page: Page, dialog: Locator) -> None:
    set_start(page, dialog)
    dialog.get_by_label("Time", exact=True).fill("18:00")
    dialog.get_by_label("Day", exact=True).fill("15")


def set_custom(page: Page, dialog: Locator) -> None:
    dialog.get_by_label("Custom schedule", exact=True).fill(
        "RRULE:FREQ=YEARLY;BYMONTH=6;BYMONTHDAY=1;BYHOUR=9;BYMINUTE=0"
    )


def set_once(page: Page, dialog: Locator) -> None:
    pick_date(date_field(dialog, "Date"), ONCE_DAY)
    dialog.get_by_label("Time", exact=True).fill("10:45")


SCHEDULE_KINDS = {
    "Once": (
        set_once,
        f"DTSTART:{NEXT_YEAR}0303T104500\nRRULE:FREQ=DAILY;COUNT=1",
        "Once · Mar 3 10:45 AM",
        ("Once", {"Date": ONCE_DAY, "Time": "10:45"}),
    ),
    "Hourly": (
        set_start,
        f"{DTSTART}T000000\nRRULE:FREQ=HOURLY;BYMINUTE=0",
        "Hourly",
        ("Schedule", {"Start date": START, "Interval": "1", "Repeat": "hour"}),
    ),
    "Daily": (
        set_daily_from_start,
        f"{DTSTART}T073000\nRRULE:FREQ=DAILY;BYHOUR=7;BYMINUTE=30",
        "Daily at 7:30 AM",
        (
            "Schedule",
            {
                "Start date": START,
                "Interval": "1",
                "Repeat": "day",
                "Days": "all days",
                "Time": "07:30",
            },
        ),
    ),
    "Weekly": (
        set_weekly,
        f"{DTSTART}T081500\nRRULE:FREQ=WEEKLY;BYDAY=MO,TH;BYHOUR=8;BYMINUTE=15",
        "Mo, Th at 8:15 AM",
        (
            "Schedule",
            {
                "Start date": START,
                "Interval": "1",
                "Repeat": "week",
                "Days": "Mo, Th",
                "Time": "08:15",
            },
        ),
    ),
    "Monthly": (
        set_monthly,
        f"{DTSTART}T180000\nRRULE:FREQ=MONTHLY;BYMONTHDAY=15;BYHOUR=18;BYMINUTE=0",
        "Monthly 15 at 6:00 PM",
        (
            "Schedule",
            {
                "Start date": START,
                "Interval": "1",
                "Repeat": "month",
                "Day": "15",
                "Time": "18:00",
            },
        ),
    ),
    "Custom": (
        set_custom,
        "RRULE:FREQ=YEARLY;BYMONTH=6;BYMONTHDAY=1;BYHOUR=9;BYMINUTE=0",
        "RRULE:FREQ=YEARLY;BYMONTH=6;BYMONTHDAY=1;BYHOUR=9;BYMINUTE=0",
        (
            "Custom",
            {"Custom schedule": "RRULE:FREQ=YEARLY;BYMONTH=6;BYMONTHDAY=1;BYHOUR=9;BYMINUTE=0"},
        ),
    ),
}


@pytest.mark.parametrize("kind", list(SCHEDULE_KINDS))
def test_each_schedule_kind_is_saved_as_chosen_and_described(page_for, scheduler, kind):
    fill, rule, described, (shown_kind, shown_fields) = SCHEDULE_KINDS[kind]
    title = unique(f"{kind} report")
    page = page_for(scheduler, path="/automations", **IN_ZONE)
    dialog = open_create_dialog(page)
    pick_model(page, dialog, MOCK_MODEL_ID)

    choose_schedule(page, dialog, kind)
    fill(page, dialog)
    automation_id = finish(page, dialog, f"Write the {kind.lower()} report.", title)

    assert automations.rrule_of(stored(scheduler, automation_id)) == rule
    # the page lays the schedule out in its fields; the list words it
    expect_trigger(page, shown_kind, shown_fields)
    page.goto("/automations")
    page.get_by_role("textbox", name="Search Automations").fill(title)
    row = automation_row(page, title)
    expect(row).to_contain_text(described)


def test_a_daily_run_is_due_at_the_chosen_time_in_the_browsers_zone(page_for, scheduler):
    page = page_for(scheduler, path="/automations", **IN_ZONE)
    dialog = open_create_dialog(page)
    pick_model(page, dialog, MOCK_MODEL_ID)
    choose_schedule(page, dialog, "Daily")
    set_daily(page, dialog)
    automation_id = finish(page, dialog, "Read the morning tides.", unique("Tides"))

    next_run_ns = stored(scheduler, automation_id)["next_run_at"]
    next_run = dt.datetime.fromtimestamp(next_run_ns / 1e9, ZoneInfo(ZONE))
    assert (next_run.hour, next_run.minute) == (7, 30), next_run
    expect(property_row(page, "Next run")).to_contain_text(re.compile(r"7:30\s?AM"))


def zone_on_another_day() -> tuple[str, dt.date]:
    """A zone whose date differs from UTC's right now, away from its midnight, and that date."""
    now = dt.datetime.now(dt.timezone.utc)
    zone = "Etc/GMT-14" if now.hour >= 10 else "Etc/GMT+12"
    return zone, now.astimezone(ZoneInfo(zone)).date()


@pytest.mark.regression
def test_the_once_schedule_starts_on_the_browsers_own_day(page_for, scheduler):
    zone, local_today = zone_on_another_day()
    page = page_for(scheduler, path="/automations", timezone_id=zone, locale="en-US")
    dialog = open_create_dialog(page)

    choose_schedule(page, dialog, "Once")

    expect(
        date_field(dialog, "Date"),
        "the Once date starts on today's date in UTC, not the browser's own day "
        "(open-webui/open-webui#31999)",
    ).to_have_accessible_name(f"Date: {full_date(local_today)}")


def run_now_and_open_the_chat(page: Page, owner, automation_id: str) -> None:
    run_now(page, owner, automation_id)
    run_entries(page).click()
    expect(page).to_have_url(re.compile(r"/c/[0-9a-f-]+$"))


def requests_for(upstream, prompt: str) -> list[dict]:
    return [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]


def system_text(request: dict) -> str:
    return "\n".join(
        str(message["content"]) for message in request["messages"] if message["role"] == "system"
    )


def test_an_automation_filed_in_a_folder_runs_into_it_under_its_prompt(
    page_for, scheduler, upstream
):
    folder = unique("Harbour")
    with scheduler.client() as client:
        created = client.post(
            "/api/v1/folders/", json={"name": folder, "data": {"system_prompt": HARBOUR_PROMPT}}
        )
    assert created.status_code == 200, created.text
    folder_id = created.json()["id"]
    prompt = f"List the ships in port, batch {uuid.uuid4().hex[:6]}."
    title = unique("Harbour log")
    upstream.queue(reply.text("Two trawlers and a ferry.", match=reply.answering(prompt)))
    page = page_for(scheduler, path="/automations", **IN_ZONE)
    dialog = open_create_dialog(page)
    pick_model(page, dialog, MOCK_MODEL_ID)

    dialog.get_by_role("button", name="New chat", exact=True).last.click()
    destinations = page.get_by_role("menu")
    destinations.get_by_role("menuitemradio", name="Folder", exact=True).click()
    destinations.get_by_placeholder("Search folders").fill(folder)
    destinations.get_by_role("menuitemradio", name=folder).click()
    expect(dialog.get_by_role("button", name=folder).last).to_be_visible()
    automation_id = finish(page, dialog, prompt, title)

    assert stored(scheduler, automation_id)["folder_id"] == folder_id
    expect(property_row(page, "Destination")).to_contain_text(folder)
    run_now_and_open_the_chat(page, scheduler, automation_id)
    expect_reply(page, "Two trawlers and a ferry.")
    chat_id = page.url.rsplit("/", 1)[-1]
    with scheduler.client() as client:
        assert client.get(f"/api/v1/chats/{chat_id}").json()["folder_id"] == folder_id

    page.goto(f"/folders/{folder_id}")
    expect(chat_input(page)).to_be_visible()
    # the folder's Chats tab links each chat by its title
    show_folder_section(page, "Chats")
    expect(folder_chat(page, title)).to_have_attribute("href", f"/c/{chat_id}")
    [request] = requests_for(upstream, prompt)
    assert system_text(request).startswith(HARBOUR_PROMPT), system_text(request)


def calendar_chips(page: Page, name: str) -> Locator:
    return page.get_by_role("button", name=name).filter(has_not=page.get_by_role("button"))


def test_the_calendar_shows_an_active_automations_runs_and_opens_them(
    page_for, scheduler, upstream
):
    title = unique("Ferry report")
    prompt = f"Report the ferry times, batch {uuid.uuid4().hex[:6]}."
    tomorrow = dt.datetime.now(ZoneInfo(ZONE)) + dt.timedelta(days=1)
    weekday = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"][tomorrow.weekday()]
    with scheduler.client() as client:
        # the next run is timed in the account's zone, which the page only records on load
        set_timezone(client, ZONE)
        created = client.post(
            "/api/v1/automations/create",
            json={
                "name": title,
                "is_active": True,
                "data": automations.data(
                    prompt,
                    rrule=f"RRULE:FREQ=WEEKLY;BYDAY={weekday};BYHOUR=9;BYMINUTE=0",
                    target={"type": "chat"},
                ),
            },
        )
    assert created.status_code == 200, created.text
    automation_id = created.json()["id"]
    upstream.queue(reply.text("Ferries at ten and four.", match=reply.answering(prompt)))
    page = page_for(scheduler, path="/calendar", **IN_ZONE)

    upcoming = calendar_chips(page, title)
    expect(upcoming.first).to_contain_text(re.compile(r"9:00\s?AM"))
    upcoming.first.click()
    expect(page).to_have_url(re.compile(f"/automations/{automation_id}$"))

    status_switch(page).click()
    expect(status_switch(page)).not_to_be_checked()
    expect(property_row(page, "Status")).to_contain_text("Paused")
    run_now(page, scheduler, automation_id)

    page.goto("/calendar")
    expect(calendar_chips(page, title)).to_have_count(1)
    calendar_chips(page, title).click()
    expect(page).to_have_url(re.compile(r"/c/[0-9a-f-]+$"))
    expect(conversation(page).get_by_text(prompt)).to_be_visible()
    expect_reply(page, "Ferries at ten and four.")


KEPT_ON_RENAME = {
    "weekly": "RRULE:FREQ=WEEKLY;BYDAY=MO,TH;BYHOUR=8;BYMINUTE=15",
    "monthly": "RRULE:FREQ=MONTHLY;BYMONTHDAY=15;BYHOUR=18;BYMINUTE=0",
    "hourly": "RRULE:FREQ=HOURLY;BYMINUTE=30",
    "custom": "RRULE:FREQ=YEARLY;BYMONTH=6;BYMONTHDAY=1;BYHOUR=9;BYMINUTE=0",
    "once": f"DTSTART:{NEXT_YEAR}0303T104500\nRRULE:FREQ=DAILY;COUNT=1",
    "every other day": "RRULE:FREQ=DAILY;INTERVAL=2;BYHOUR=6;BYMINUTE=0",
}
STARTS_LATER = f"DTSTART:{NEXT_YEAR}0601T090000\nRRULE:FREQ=DAILY"
ENDING = {
    "after four runs": f"DTSTART:{NEXT_YEAR}0303T090000\nRRULE:FREQ=DAILY;COUNT=4",
    "on a date": f"RRULE:FREQ=DAILY;BYHOUR=9;BYMINUTE=0;UNTIL={NEXT_YEAR}0601T000000",
}


def _create_rota(scheduler, rule: str) -> tuple[str, str]:
    title = unique("Rota")
    with scheduler.client() as client:
        created = client.post(
            "/api/v1/automations/create",
            json={
                "name": title,
                "is_active": False,
                "data": automations.data("Post the rota.", rrule=rule),
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"], title


def rename_on_its_page(
    page: Page, scheduler, rule: str, *, created: tuple[str, str] | None = None
) -> str:
    """Save `rule` as an automation, rename it on its page and return the stored rule."""
    automation_id, title = created or _create_rota(scheduler, rule)
    target = f"/automations/{automation_id}"
    if not page.url.endswith(target):
        page.goto(target)
    expect_instructions(page, "Post the rota.")

    name = name_box(page)
    expect(name).to_have_value(title)
    renamed = f"{title} renamed"
    name.fill(renamed)
    save_changes(page)
    # the page tab and its panel carry the new name
    tabs = chat_tab_bar(page)
    expect(tabs.get_by_role("tab", name=renamed, exact=True)).to_be_visible()
    expect(page_tab(page, renamed)).to_be_visible()
    return automations.rrule_of(stored(scheduler, automation_id))


def test_renaming_an_automation_keeps_its_schedule(page_for, scheduler):
    items = list(KEPT_ON_RENAME.items())
    first_created = _create_rota(scheduler, items[0][1])
    page = page_for(scheduler, path=f"/automations/{first_created[0]}", **IN_ZONE)

    for index, (label, rule) in enumerate(items):
        saved = rename_on_its_page(
            page, scheduler, rule, created=first_created if index == 0 else None
        )

        assert saved == rule, f"renaming the {label} automation rewrote {rule!r} as {saved!r}"


@pytest.mark.regression
def test_renaming_an_automation_keeps_the_end_of_its_schedule(page_for, scheduler):
    items = list(ENDING.items())
    first_created = _create_rota(scheduler, items[0][1])
    page = page_for(scheduler, path=f"/automations/{first_created[0]}", **IN_ZONE)

    for index, (label, rule) in enumerate(items):
        saved = rename_on_its_page(
            page, scheduler, rule, created=first_created if index == 0 else None
        )

        assert saved == rule, (
            f"renaming the automation that ends {label} rewrote its schedule {rule!r} as "
            f"{saved!r}: it no longer ends (open-webui/open-webui#32000)"
        )


@pytest.mark.regression
def test_renaming_an_automation_keeps_a_later_start(page_for, scheduler):
    # a start date the way the model's automation tool writes it
    first_created = _create_rota(scheduler, STARTS_LATER)
    page = page_for(scheduler, path=f"/automations/{first_created[0]}", **IN_ZONE)
    saved = rename_on_its_page(page, scheduler, STARTS_LATER, created=first_created)
    assert saved == STARTS_LATER, (
        f"renaming the automation rewrote its schedule {STARTS_LATER!r} as {saved!r}: it no "
        "longer waits for its start date (open-webui/open-webui#34430)"
    )
