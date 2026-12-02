"""Model parameters (Temperature, Seed, top_p, an admin's own) in Advanced Params, set by hand.

Since 187d2ed3e Advanced Params lists only the parameters that are set, each in a row of its own
with a Remove button that takes it back to the default; the others are picked from the list of the
Add parameter field, and a name it does not list is typed there and added with Enter. The same
block sits in a chat's Controls, the workspace model editor, Model Defaults, the task model and
the account's settings. Inside the chat's Controls menu its buttons are menu items.
"""

from __future__ import annotations

import re

from playwright.sync_api import Locator, expect

from utils.menus import late_menu_entry


def _add_field(scope: Locator) -> Locator:
    return scope.get_by_role("combobox", name="Add parameter", exact=True)


def remove_button(scope: Locator, label: str) -> Locator:
    """The Remove button of the parameter `label`; it shows only while the parameter is set."""
    return late_menu_entry(scope, f"Remove {label}", exact=True)


def add_param(scope: Locator, label: str) -> None:
    """Pick the parameter `label` from the Add parameter list; it starts at its default value."""
    field = _add_field(scope)
    field.fill(label)
    listbox = scope.page.locator(f"#{field.get_attribute('aria-controls')}")
    # An option reads the parameter's label followed by its description.
    listbox.get_by_role("option", name=re.compile(rf"^{re.escape(label)}(\s|$)")).click()
    expect(remove_button(scope, label)).to_be_visible()


def add_custom_param(scope: Locator, name: str) -> None:
    """Type a parameter name the list does not offer and add it with Enter (admins only)."""
    field = _add_field(scope)
    field.fill(name)
    field.press("Enter")
    expect(remove_button(scope, name)).to_be_visible()


def remove_param(scope: Locator, label: str) -> None:
    """Take the parameter `label` back to its default; its row goes away."""
    remove_button(scope, label).click()
    expect(remove_button(scope, label)).to_have_count(0)


def set_number(scope: Locator, label: str, value: str) -> None:
    """Add the number parameter `label` and type `value` into its field."""
    add_param(scope, label)
    scope.get_by_role("spinbutton", name=label, exact=True).fill(value)
