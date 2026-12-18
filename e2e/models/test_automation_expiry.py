"""Journey: a person sets, clears and keeps an automation's expiry on its page.

Since dev 55521ccd2 an automation's page has an Expires date and time among its Triggers. After
that moment the schedule and the webhook no longer run it; Run now still does, as a manual
override. A person picks the time in their own clock, Save stores it and a reload shows it
again; the field's Clear button removes it. A time in the past or before the first scheduled run
is refused with the server's reason ("The expiry time is in the past.", "The automation expires
before it first runs.") and nothing is saved. An expiry the model set (to the second, "in 2
hours") stays as it is when the person edits something else on the page, also once it has
passed.

The server's rules, the runs it refuses after the expiry, the model's tools and who may change
the expiry are pinned by integration/models/test_automation_expiry.py.

Bug open-webui#35395 (dev eba8cf55a, from 55521ccd2): the page sends the expiry back cut to the
minute, so saving any other edit moves an expiry the model set up to a minute earlier
(`test_editing_the_page_keeps_an_expiry_the_model_set`), and once it has passed the edit is
refused with "The expiry time is in the past."
(`test_an_expired_automation_can_still_be_renamed`).

Discriminates: every test fails on dev affe67b7d, before 55521ccd2 (the page has no Expires
field). The set and refused tests pass on dev eba8cf55a; the two bug tests above are red there.
"""

from __future__ import annotations

import datetime as dt
import re
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness.actors import Actor
from utils.automations_page import automation_page, name_box, open_automation, save_changes

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SECOND_NS = 1_000_000_000
MINUTE_NS = 60 * SECOND_NS
PAST = "The expiry time is in the past."
BEFORE_FIRST_RUN = "The automation expires before it first runs."


def _create(owner: Actor, rrule: str | None = None, expires_at: int | None = None) -> dict:
    form = automations.form(
        f"Check the stock, batch {uuid.uuid4().hex[:6]}.",
        name=f"Stock check {uuid.uuid4().hex[:6]}",
        rrule=rrule,
        target={"type": "chat"},
    )
    if expires_at is not None:
        form["expires_at"] = expires_at
    with owner.client() as client:
        return automations.create(client, form)


def _stored(owner: Actor, automation: dict) -> dict:
    with owner.client() as client:
        found = client.get(f"/api/v1/automations/{automation['id']}")
    assert found.status_code == 200, found.text
    return found.json()


def _expires_field(page: Page) -> Locator:
    return automation_page(page).get_by_label("Expires", exact=True)


def _clear_button(page: Page) -> Locator:
    return _expires_field(page).locator("xpath=..").get_by_role("button", name="Clear")


def _toast(page: Page, text: str) -> Locator:
    return page.locator("[data-sonner-toast]").filter(has_text=text)


def _in_page_clock_ns(page: Page, local: str) -> int:
    """What the person's datetime means: the browser reads it in its own timezone."""
    return int(page.evaluate("value => new Date(value).getTime()", local)) * 1_000_000


def _press_save_refused(page: Page) -> None:
    save = automation_page(page).get_by_role("button", name="Save", exact=True)
    with page.expect_response(
        lambda response: "/update" in response.url and response.request.method == "POST"
    ) as saved:
        save.click()
    assert saved.value.status == 400, f"the save answered {saved.value.status}"


def _when(ns: int | None) -> str:
    if ns is None:
        return "never"
    return dt.datetime.fromtimestamp(ns / SECOND_NS, dt.timezone.utc).isoformat()


def test_the_owner_sets_and_clears_the_expiry_on_the_page(page_for, scheduler):
    """Caught open-webui/open-webui#36735: reloading the page while it renewed the sign-in signed
    the person out."""
    automation = _create(scheduler)
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    open_automation(page, automation)
    expect(_expires_field(page)).to_have_value("")
    picked = f"{dt.date.today().year + 1}-06-15T14:30"

    _expires_field(page).fill(picked)
    save_changes(page)

    stored = _stored(scheduler, automation)["expires_at"]
    assert stored == _in_page_clock_ns(page, picked), (
        f"picking {picked} in the page stored {_when(stored)}"
    )
    page.reload()
    open_automation(page, automation)
    expect(_expires_field(page), "the expiry is gone after a reload").to_have_value(picked)

    _clear_button(page).click()
    expect(_expires_field(page)).to_have_value("")
    save_changes(page)

    assert _stored(scheduler, automation)["expires_at"] is None, "Clear did not remove the expiry"
    page.reload()
    open_automation(page, automation)
    expect(_expires_field(page), "the removed expiry is back after a reload").to_have_value("")


def test_a_refused_expiry_shows_the_reason_and_saves_nothing(page_for, scheduler):
    automation = _create(scheduler, rrule=automations.FUTURE_DAILY)
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    # FUTURE_DAILY first runs in 2099, so next year is before its first run
    refusals = [
        (f"{dt.date.today().year - 1}-06-15T14:30", PAST),
        (f"{dt.date.today().year + 1}-06-15T14:30", BEFORE_FIRST_RUN),
    ]

    for picked, reason in refusals:
        open_automation(page, automation)
        _expires_field(page).fill(picked)
        _press_save_refused(page)
        expect(_toast(page, reason), f"an expiry of {picked} was not refused").to_be_visible()
        assert _stored(scheduler, automation)["expires_at"] is None, f"{picked} was saved"
        # the toast covers the Save button, and a reload shows what was saved
        page.reload()
        open_automation(page, automation)
        expect(_expires_field(page)).to_have_value("")


def test_editing_the_page_keeps_an_expiry_the_model_set(page_for, scheduler):
    # what "in 2 days" gives the model's tool: a time to the nanosecond, not on a whole minute
    expires = time.time_ns() + 2 * 24 * 60 * MINUTE_NS
    automation = _create(scheduler, expires_at=expires)
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    open_automation(page, automation)
    expect(_expires_field(page)).to_have_value(re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d$"))

    name_box(page).fill(f"{automation['name']} renamed")
    save_changes(page)

    stored = _stored(scheduler, automation)["expires_at"]
    assert stored == expires, (
        f"renaming the automation moved its expiry from {_when(expires)} to {_when(stored)}"
    )


def test_an_expired_automation_can_still_be_renamed(page_for, scheduler):
    expires = time.time_ns() + 2 * SECOND_NS + 500_000_000
    automation = _create(scheduler, expires_at=expires)
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    open_automation(page, automation)
    while time.time_ns() <= expires:  # the expiry is a wall-clock time the page cannot show
        time.sleep(0.1)
    renamed = f"{automation['name']} renamed"

    name_box(page).fill(renamed)
    save_changes(page)

    stored = _stored(scheduler, automation)
    assert (stored["name"], stored["expires_at"]) == (renamed, expires), stored
