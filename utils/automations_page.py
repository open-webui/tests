"""The automations list and an automation's own page, located the way a person sees them.

The list: each automation is a row named by its title, showing its schedule and holding the
Active switch and the Automation Menu. The row's former `Open automation` label is gone from the
markup; the title is a link inside the row now.

An automation's page is its editor since dev 9723b3a6a: the Name and Instructions boxes, then
Properties whose values (Model, Destination, Terminal) are the dropdowns of the Create
dialog shown as plain values, then the Activity list of its runs. A Save button shows in the
page's header while a field differs from the saved automation; Delete moved into its More menu.
Since dev 00bc5c3dc the page opens on its Overview tab (Action, Triggers, Properties) and lists
the runs on its Run history tab, which `show_run_history` opens.
Since dev 86aac87f8 a saved prompt opens collapsed, as a button reading it under the name
Instructions; clicking it opens the Instructions box. Since dev f5cabe6ee only a prompt longer
than the five-line preview collapses; a shorter one shows in the open Instructions box.

The list's header opens the Create dialog with its New automation button (since dev db884d2c3).
Since dev 3fe26a867 that button opens a menu: Create with chat starts a chat that sets one up,
Create manually opens the dialog, which `open_create_menu` and `create_manually` reach.

The page's Triggers section: since dev 344491461 one card per trigger, whose kind menu reads
Schedule, Once, Custom or Webhook, with the schedule's fields (Starting, every, on, at) or the
webhook's URL, Regenerate and Allow GET written out beside it, Remove trigger on hover and Add
trigger below. `trigger_kinds`, `trigger_card`, `repeat_units`, `expect_trigger` and
`expect_schedule` read it, `webhook_card` and `webhook_url` its webhook.

The Create dialog's and the page's Terminal dropdown: `terminal_button`, `open_terminal_menu`,
`toggle_terminal`, `close_terminal_menu` and `working_directory`.
"""

from __future__ import annotations

import datetime as dt
import re

from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness.backends import wait_until
from utils.date_field import date_field, full_date
from utils.workspace_list import item_rows

RUN_ENTRY = re.compile(r"^\s*(Ran|Checked|Failed)\b")
RUN_TIMEOUT_MS = 30_000


def new_automation_button(page: Page) -> Locator:
    return page.get_by_role("button", name="New automation", exact=True)


def open_create_menu(page: Page) -> Locator:
    """Open the New automation menu and return it."""
    new_automation_button(page).click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Create manually", exact=True)).to_be_visible()
    return menu


def create_manually(page: Page) -> Locator:
    """Pick Create manually from the New automation menu; the Create dialog it opens."""
    open_create_menu(page).get_by_role("menuitem", name="Create manually", exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    return page.get_by_role("dialog")


def automation_row(page: Page, name: str) -> Locator:
    return item_rows(page).filter(has_text=name)


def wait_until_loaded(dialog: Locator, save: str = "Create") -> None:
    """The dialog resets its fields once its terminals, folders and channels have loaded."""
    expect(dialog.get_by_role("button", name=save, exact=True)).to_be_enabled()


def dialog_name_box(dialog: Locator) -> Locator:
    """The Create dialog's Name box, called Automation title before dev 792dcb2ff."""
    return dialog.get_by_role("textbox", name="Name", exact=True)


def action_button(dialog: Locator) -> Locator:
    """The Action value, reading Prompt or Code; it opens the menu that switches between them.
    Since dev e295907fb (#36571) its name carries the action it shows (Action: Prompt) and the
    menu marks the chosen action as checked."""
    return dialog.get_by_role("button", name=re.compile(r"^Action: "))


def pick_action(page: Page, dialog: Locator, kind: str) -> None:
    action_button(dialog).click()
    page.get_by_role("menu").get_by_role("menuitemradio", name=kind, exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(action_button(dialog)).to_have_text(kind)
    expect(action_button(dialog)).to_have_accessible_name(f"Action: {kind}")


def dialog_trigger_kind(dialog: Locator) -> Locator:
    """The kind of the Create dialog's one trigger (Schedule, Once, Custom); it opens the kind
    menu. Since dev 792dcb2ff the dialog lays its schedule out on a trigger card like the page,
    and since #36910 its name carries the kind it shows (Trigger: Schedule)."""
    return dialog.get_by_role("button", name=re.compile(r"^Trigger: "))


def pick_trigger_kind(page: Page, dialog: Locator, kind: str) -> None:
    dialog_trigger_kind(dialog).click()
    page.get_by_role("menu").get_by_role("menuitemradio", name=kind, exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(dialog_trigger_kind(dialog)).to_have_text(kind)
    expect(dialog_trigger_kind(dialog)).to_have_accessible_name(f"Trigger: {kind}")


def model_picker(page: Page) -> Locator:
    """The open Model dropdown dialog (role=dialog since #36917)."""
    return page.get_by_role("dialog", name="Model", exact=True)


def open_model_picker(page: Page, trigger: Locator) -> Locator:
    """Open the Model dropdown from `trigger` and return its dialog."""
    trigger.click()
    picker = model_picker(page)
    expect(picker.get_by_role("textbox", name="Search a model")).to_be_visible()
    return picker


def pick_model(page: Page, scope: Locator, name: str, shown: str = "Select model") -> None:
    """Open the Model dropdown in `scope`, search for `name` and pick it."""
    picker = open_model_picker(page, scope.get_by_role("button", name=shown).first)
    picker.get_by_role("textbox", name="Search a model").fill(name)
    picker.get_by_role("menuitemradio", name=name).click()
    expect(picker).to_have_count(0)


def destination_picker(page: Page) -> Locator:
    """The open Destination dropdown dialog (role=dialog since #36917)."""
    return page.get_by_role("dialog", name="Destination", exact=True)


def open_destination_picker(page: Page, trigger: Locator) -> Locator:
    """Open the Destination dropdown from `trigger` and return its dialog."""
    trigger.click()
    picker = destination_picker(page)
    expect(picker.get_by_role("menuitemradio", name="New chat")).to_be_visible()
    return picker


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


def status_switch(page: Page) -> Locator:
    """The page's Status switch, named Status since dev ac966d4f5 (#36908)."""
    return automation_page(page).get_by_role("switch", name="Status", exact=True)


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


def trigger_kinds(page: Page) -> Locator:
    """Each trigger's kind (Schedule, Once, Custom or Webhook) in order; each opens its menu.
    Since #36910 its name carries the kind it shows (Trigger: Schedule)."""
    return automation_page(page).get_by_role("button", name=re.compile(r"^Trigger: "))


def days_button(scope: Locator) -> Locator:
    """The schedule's Days value, named after the days it shows (Days: all days) since #36910."""
    return scope.get_by_role("button", name=re.compile(r"^Days: "))


def _card_of(kind: Locator) -> Locator:
    return kind.locator("xpath=ancestor::div[.//button[@aria-label='Remove trigger']][1]")


def trigger_card(page: Page, index: int = 0) -> Locator:
    """The card of the trigger at `index`: its kind, its fields and Remove trigger."""
    return _card_of(trigger_kinds(page).nth(index))


def webhook_card(page: Page) -> Locator:
    return _card_of(trigger_kinds(page).filter(has_text="Webhook"))


def webhook_url(page: Page) -> Locator:
    """The webhook's URL, shown once saved and only to its owner; a click copies it."""
    return webhook_card(page).get_by_title("Copy", exact=True)


def repeat_units(page: Page) -> Locator:
    """The unit each Schedule trigger repeats in (hour, day, week, month), in order."""
    return automation_page(page).get_by_role("combobox", name="Repeat").locator("option:checked")


def expect_trigger(page: Page, kind: str, fields: dict[str, str | dt.date], index: int = 0) -> None:
    """The trigger at `index` is of `kind` and shows each field (by its label) as given: the
    picked unit of Repeat, the text of Days, the day a date field holds, the value of every field
    typed into."""
    trigger = trigger_kinds(page).nth(index)
    expect(trigger).to_have_text(kind)
    expect(trigger).to_have_accessible_name(f"Trigger: {kind}")
    card = trigger_card(page, index)
    for label, value in fields.items():
        if isinstance(value, dt.date):
            expect(date_field(card, label)).to_have_accessible_name(f"{label}: {full_date(value)}")
            continue
        if label == "Days":
            days = days_button(card)
            expect(days).to_have_text(value)
            expect(days).to_have_accessible_name(f"Days: {value}")
            continue
        field = card.get_by_label(label, exact=True)
        if label == "Repeat":
            expect(field.locator("option:checked")).to_have_text(value)
        else:
            expect(field).to_have_value(value)


def expect_schedule(page: Page, unit: str, at: str | None = None, index: int = 0) -> None:
    """The trigger at `index` is a Schedule running every one `unit`, at `at` when given."""
    fields = {"Interval": "1", "Repeat": unit} | ({"Time": at} if at else {})
    expect_trigger(page, "Schedule", fields, index)


def terminal_button(scope: Locator, shown: str = "None") -> Locator:
    """The Machine dropdown trigger, named `Machine: None` or `Machine: <name>` since #36910."""
    return scope.get_by_role("button", name=f"Machine: {shown}", exact=True).first


def terminal_picker(page: Page) -> Locator:
    """The open Machine dropdown dialog (role=dialog since #36917)."""
    return page.get_by_role("dialog", name="Machine", exact=True)


def open_terminal_menu(page: Page, scope: Locator, shown: str = "None") -> Locator:
    expect(terminal_picker(page)).to_have_count(0)
    terminal_button(scope, shown).click()
    picker = terminal_picker(page)
    expect(picker.get_by_text("Machine", exact=True)).to_be_visible()
    return picker


def toggle_terminal(page: Page, menu: Locator, name: str) -> None:
    """Click the terminal in the open dropdown, which closes it: picks the terminal, or takes
    it off when it was the picked one."""
    menu.get_by_role("menuitemradio", name=name).click()
    expect(terminal_picker(page)).to_have_count(0)


def close_terminal_menu(page: Page, scope: Locator, shown: str = "None") -> None:
    terminal_button(scope, shown).click()
    # a dropdown opened while this one still fades out would be a second popup on the page
    expect(terminal_picker(page)).to_have_count(0)


def working_directory(menu: Locator) -> Locator:
    """The Working Directory field of the open Machine dropdown."""
    return menu.get_by_role("textbox", name="Working Directory", exact=True)
