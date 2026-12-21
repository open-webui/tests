"""The Add User dialog in Admin Settings > Users and its Import CSV view.

Retargeted for 324f48b25b, which replaced the Role select with a menu, moved Password onto a
labelled row, renamed Save to Create, added a "Create more" switch and moved CSV import into a
second view of the dialog whose accessible name changes to "Import CSV" with an Import button.
"""

from __future__ import annotations

import re

from playwright.sync_api import Locator, Page, expect

ROLE_LABELS = {"admin": "Admin", "user": "User", "pending": "Pending"}


def add_user_dialog(page: Page) -> Locator:
    return page.get_by_role("dialog", name="Add User", exact=True)


def import_csv_dialog(page: Page) -> Locator:
    return page.get_by_role("dialog", name="Import CSV", exact=True)


def open_add_user(users_panel: Locator) -> Locator:
    users_panel.get_by_role("button", name="Add User", exact=True).click()
    dialog = add_user_dialog(users_panel.page)
    expect(dialog).to_be_visible()
    return dialog


def role_button(dialog: Locator) -> Locator:
    return dialog.get_by_role("button", name=re.compile(r"^Role:"))


def choose_role(dialog: Locator, role: str) -> None:
    """Pick `role` ("admin", "user" or "pending", or its title-cased label) in the Role menu."""
    label = ROLE_LABELS.get(role.lower(), role)
    trigger = role_button(dialog)
    trigger.click()
    expect(trigger).to_have_attribute("aria-expanded", "true")
    dialog.page.get_by_role("menu").get_by_role("menuitemradio", name=label, exact=True).click()
    expect(trigger).to_have_attribute("aria-expanded", "false")
    expect(trigger).to_have_text(label)


def create_more_switch(dialog: Locator) -> Locator:
    return dialog.get_by_role("switch", name="Create more", exact=True)


def fill_user_form(
    dialog: Locator, name: str, email: str, password: str, *, role: str | None = None
) -> None:
    if role is not None:
        choose_role(dialog, role)
    dialog.get_by_role("textbox", name="Name", exact=True).fill(name)
    dialog.get_by_role("textbox", name="Email", exact=True).fill(email)
    dialog.get_by_label("Password", exact=True).fill(password)


def submit_add_user(
    users_panel: Locator, name: str, email: str, password: str, *, role: str | None = None
) -> Locator:
    """Open Add User, fill the form and click Create; returns the dialog for the caller to assert
    whether it closed or stayed open on an error."""
    dialog = open_add_user(users_panel)
    fill_user_form(dialog, name, email, password, role=role)
    dialog.get_by_role("button", name="Create", exact=True).click()
    return dialog


def open_import_csv(users_panel: Locator) -> Locator:
    dialog = open_add_user(users_panel)
    dialog.get_by_role("button", name="Import CSV", exact=True).click()
    importing = import_csv_dialog(users_panel.page)
    expect(importing).to_be_visible()
    return importing


def select_csv_file(dialog: Locator, csv: str, *, filename: str = "users.csv") -> None:
    with dialog.page.expect_file_chooser() as chooser:
        dialog.get_by_role("button", name="Click here to select a csv file.").click()
    chooser.value.set_files(
        files=[{"name": filename, "mimeType": "text/csv", "buffer": csv.encode()}]
    )
    expect(dialog.get_by_text(filename, exact=True)).to_be_visible()


def import_users_csv(users_panel: Locator, csv: str, *, filename: str = "users.csv") -> Locator:
    """Open Import CSV from Users, attach `csv` and click Import; returns the dialog."""
    importing = open_import_csv(users_panel)
    select_csv_file(importing, csv, filename=filename)
    importing.get_by_role("button", name="Import", exact=True).click()
    return importing
