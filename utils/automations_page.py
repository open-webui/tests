"""The automations list and an automation's own page, located the way a person sees them.

The list: each automation is a row named by its title, showing its schedule and holding the
Active switch and the Automation Menu. The row's former `Open automation` label is gone from the
markup; the title is a link inside the row now.

An automation's page is its editor since dev 9723b3a6a: the Name and Instructions boxes, then
Properties whose values (Schedule, Model, Destination, Terminal) are the dropdowns of the Create
dialog shown as plain values, then the Activity list of its runs. A Save button shows in the
page's header while a field differs from the saved automation; Delete moved into its More menu.
Since dev 00bc5c3dc the page opens on its Overview tab (Action, Triggers, Properties) and lists
the runs on its Run history tab, which `show_run_history` opens.
Since dev 86aac87f8 a saved prompt opens collapsed, as a button reading it under the name
Instructions; clicking it opens the Instructions box. Since dev f5cabe6ee only a prompt longer
than the five-line preview collapses; a shorter one shows in the open Instructions box.

The list's header opens the Create dialog with its New automation button (since dev db884d2c3).

The page's Triggers section (since dev 00bc5c3dc): `schedule_values` and `webhook_value`.

The Create dialog's and the page's Terminal dropdown: `terminal_button`, `open_terminal_menu`,
`toggle_terminal`, `close_terminal_menu` and `working_directory`.
"""

from __future__ import annotations

import re

from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness.backends import wait_until
from utils.workspace_list import item_rows

RUN_ENTRY = re.compile(r"^\s*(Ran|Checked|Failed)\b")
RUN_TIMEOUT_MS = 30_000


def new_automation_button(page: Page) -> Locator:
    return page.get_by_role("button", name="New automation", exact=True)


def automation_row(page: Page, name: str) -> Locator:
    return item_rows(page).filter(has_text=name)


def wait_until_loaded(dialog: Locator, save: str = "Create") -> None:
    """The dialog resets its fields once its terminals, folders and channels have loaded."""
    expect(dialog.get_by_role("button", name=save, exact=True)).to_be_enabled()


def automation_page(page: Page) -> Locator:
    """The open automation's page: the page tab panel holding its Name box."""
    return page.get_by_role("tabpanel").filter(has=page.get_by_placeholder("Automation name"))


def instructions(page: Page) -> Locator:
    """The open Instructions box."""
    return automation_page(page).get_by_role("textbox", name="Instructions", exact=True)


def collapsed_instructions(page: Page) -> Locator:
    return automation_page(page).get_by_role("button", name="Instructions", exact=True)


def _collapses(prompt: str) -> bool:
    """More than five lines run past the preview; test prompts stay short enough not to wrap."""
    return prompt.count("\n") >= 5


def expect_instructions(page: Page, prompt: str) -> None:
    """The page has loaded the saved prompt: collapsed when it runs past the preview, else open."""
    if _collapses(prompt):
        expect(collapsed_instructions(page)).to_have_text(prompt)
    else:
        expect(instructions(page)).to_have_value(prompt)
        expect(collapsed_instructions(page)).to_have_count(0)


def edit_instructions(page: Page, prompt: str) -> Locator:
    """The Instructions box holding the saved `prompt`, opened first if it is collapsed."""
    expect_instructions(page, prompt)
    if _collapses(prompt):
        collapsed_instructions(page).click()
    return instructions(page)


def name_box(page: Page) -> Locator:
    return automation_page(page).get_by_role("textbox", name="Name", exact=True)


def open_automation(page: Page, automation: dict) -> None:
    page.goto(f"/automations/{automation['id']}")
    expect_instructions(page, automations.action_of(automation)["prompt"])


def property_row(page: Page, label: str) -> Locator:
    """The row of `label` among the page's Properties, holding its value."""
    return automation_page(page).get_by_text(label, exact=True).locator("xpath=..")


def save_changes(page: Page) -> None:
    """Press the page's Save and wait until the server has the edit and the button is gone."""
    save = automation_page(page).get_by_role("button", name="Save", exact=True)
    with page.expect_response(
        lambda response: "/update" in response.url and response.request.method == "POST"
    ) as saved:
        save.click()
    assert saved.value.ok, saved.value.text()
    expect(save).to_be_hidden()


def show_run_history(page: Page) -> None:
    """Open the page's Run history tab, where its runs are listed."""
    tab = automation_page(page).get_by_role("tab", name="Run history", exact=True)
    if tab.get_attribute("aria-selected") != "true":
        tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")


def run_entries(page: Page) -> Locator:
    """The Run history entries, each reading Ran, Checked or Failed and its time."""
    return automation_page(page).get_by_role("button").filter(has_text=RUN_ENTRY)


def run_now(page: Page, owner, automation_id: str, runs: int = 1) -> None:
    """Press Run now, wait until the server lists `runs` runs, then reload: the page reads its
    runs only once, two seconds after Run now."""
    triggered = page.get_by_text("Automation triggered")
    # the previous run's toast covers the header and stays while the pointer rests on it
    page.mouse.move(0, 0)
    expect(triggered).to_be_hidden(timeout=RUN_TIMEOUT_MS)
    automation_page(page).get_by_role("button", name="Run now", exact=True).click()
    expect(triggered).to_be_visible()
    with owner.client() as client:

        def listed() -> int:
            found = client.get(f"/api/v1/automations/{automation_id}/runs")
            assert found.status_code == 200, found.text
            return len(found.json())

        assert wait_until(lambda: listed() >= runs, RUN_TIMEOUT_MS / 1000), (
            f"Run now never recorded run {runs}: the server lists {listed()}"
        )
    page.reload()
    show_run_history(page)
    expect(run_entries(page)).to_have_count(runs)


def expect_no_runs(page: Page) -> None:
    """The Run history has loaded with only the automation's creation in it."""
    show_run_history(page)
    expect(automation_page(page).get_by_text("Automation created")).to_be_visible()
    expect(run_entries(page)).to_have_count(0)


def open_page_menu_entry(page: Page, name: str) -> None:
    """Pick `name` (Duplicate, Delete) from the page header's More menu."""
    automation_page(page).get_by_role("button", name="More", exact=True).click()
    menu = page.get_by_role("menu")
    menu.get_by_role("button", name=name, exact=True).or_(
        menu.get_by_role("menuitem", name=name, exact=True)
    ).click()


def _trigger_rows(page: Page) -> Locator:
    """The rows of the page's Triggers section: each Schedule row, then the Webhook row."""
    section = (
        automation_page(page)
        .get_by_text("Triggers", exact=True)
        .locator("xpath=following-sibling::div[1]")
    )
    return section.locator("xpath=./div")


def schedule_values(page: Page) -> Locator:
    """The value of every Schedule row, in order (None for no schedule); each opens its menu.
    Add schedule and Remove schedule beside them are the labelled buttons."""
    return (
        _trigger_rows(page)
        .filter(has_not=page.get_by_role("button", name="Webhook"))
        .locator("button:not([aria-label])")
    )


def webhook_value(page: Page) -> Locator:
    """The Webhook row's value: Off, On, or the URL once saved for its owner; opens its menu."""
    return automation_page(page).get_by_role("button", name="Webhook", exact=True)


def terminal_button(scope: Locator, shown: str = "Machine") -> Locator:
    """The Terminal dropdown, which reads the picked terminal's name once one is picked."""
    return scope.get_by_role("button", name=shown, exact=True).first


def open_terminal_menu(page: Page, scope: Locator, shown: str = "Machine") -> Locator:
    terminal_button(scope, shown).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_text("Machine", exact=True)).to_be_visible()
    return menu


def toggle_terminal(page: Page, menu: Locator, name: str) -> None:
    """Click the terminal in the open dropdown, which closes it: picks the terminal, or takes
    it off when it was the picked one."""
    menu.get_by_role("menuitem", name=name).click()
    expect(page.get_by_role("menu")).to_have_count(0)


def close_terminal_menu(page: Page, scope: Locator, shown: str = "Machine") -> None:
    terminal_button(scope, shown).click()
    # a dropdown opened while this one still fades out would be a second menu on the page
    expect(page.get_by_role("menu")).to_have_count(0)


def working_directory(menu: Locator) -> Locator:
    """The Working Directory field of the open Terminal dropdown; it has no label of its own."""
    return menu.get_by_placeholder("/home/user/project")
