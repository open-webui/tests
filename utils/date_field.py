"""A date field, as in the calendar's event editor and an automation's schedule: a button named by
its label and the date it holds ("Start date: December 8, 2026") that opens a month dialog to pick
the day from, with Previous month and Next month buttons. It takes no typed date, so a person clicks
through to the month and picks the day.
"""

from __future__ import annotations

import datetime as dt
import re

from playwright.sync_api import Locator, Page, expect

MONTH_HEADING = re.compile(r"^[A-Z][a-z]+ \d{4}$")


def full_date(day: dt.date) -> str:
    """The date as the field and its days name it: "December 8, 2026"."""
    return f"{day:%B} {day.day}, {day.year}"


def date_field(scope: Page | Locator, label: str) -> Locator:
    """The field labelled `label`, empty or holding a date."""
    return scope.get_by_role("button", name=re.compile(rf"^{re.escape(label)}(: .+)?$"))


def date_dialog(page: Page) -> Locator:
    """The open month dialog of a date field (role=dialog since #36917)."""
    return page.get_by_role("dialog").filter(
        has=page.get_by_role("button", name="Next month", exact=True)
    )


def shown_date(field: Locator) -> dt.date:
    """The date the field shows ("Dec 8, 2026")."""
    return dt.datetime.strptime(field.inner_text().strip(), "%b %d, %Y").date()


def pick_date(field: Locator, day: dt.date) -> None:
    """Open the field, step to the day's month and click the day."""
    field.click()
    month = date_dialog(field.page)
    heading = month.get_by_text(MONTH_HEADING)
    expect(heading).to_be_visible()
    shown = dt.datetime.strptime(heading.inner_text(), "%B %Y")
    steps = (day.year - shown.year) * 12 + day.month - shown.month
    arrow = month.get_by_role(
        "button", name="Next month" if steps > 0 else "Previous month", exact=True
    )
    for _ in range(abs(steps)):
        before = heading.inner_text()
        arrow.click()
        expect(heading).not_to_have_text(before)
    expect(heading).to_have_text(f"{day:%B %Y}")
    # by its name alone: a day of the month is a grid cell, it was a menu item before #35727
    month.get_by_label(full_date(day), exact=True).click()
    expect(month).to_be_hidden()
    expect(field).to_have_accessible_name(re.compile(rf": {re.escape(full_date(day))}$"))
