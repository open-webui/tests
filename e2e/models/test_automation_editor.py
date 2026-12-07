"""Journey: a person fills in, edits and reads a prompt automation in its editor.

Since dev 00bc5c3dc (editor follow-up in affe67b7d) the Create dialog and an automation's page
are one editor for what an automation does (its Instructions or Code), when it runs and where its
runs go. In the Create dialog a person switches between Instructions and Code without losing what
was typed in either, and Create saves only the one picked. A missing model or a schedule that
cannot run is refused with a message that says what is wrong, and nothing is saved; Cancel and
Escape close the dialog without saving, and it opens empty again. Escape in one of its menus
closes only the menu. The whole dialog works from the keyboard. Since dev 792dcb2ff the dialog is
laid out like the page: its Name box, a trigger card for the schedule, the Action menu that
switches between Prompt and Code, and the Properties rows. Since dev 3fe26a867 New automation
opens a menu whose Create manually opens the dialog, and since dev d69c8ee94 a date is picked
from a month in which the days before today are disabled for a Once schedule. Since dev
12ab4324e (#35727) Previous month stops at the month of today and the arrow keys stop at today,
so a past day can be neither clicked nor picked from the keyboard.

On the page, each field a person changes survives a reload, Save shows only while something
differs from the saved automation (also for one the model made in a chat), and the Destination
menu decides whether runs start a new chat each time or continue one chat, which is undone by
switching new chats back on. A channel destination keeps its thread options. Someone the
automation is shared with for reading sees it read-only; someone with write access renames,
reschedules, pauses and runs it but cannot change what it does (docs, Sharing). Since dev
344491461 a schedule is a trigger card with its fields written out: the reader can neither open
its kind or days menus, focus its unit nor remove it, and the writer's new unit keeps the start
date the card shows.

Schedules by kind, the folder chosen in the dialog, the machine, code actions and the runs
themselves have their own modules (test_automation_schedules.py, test_automation_code_actions.py,
test_automation_runs.py, e2e/terminals/test_automation_terminal.py).

Bug, red on dev affe67b7d: a Custom schedule left empty is saved as no schedule, without the
editor's own "Invalid value: Custom schedule" error, so the automation never runs by itself.
`test_create_refuses_what_cannot_run_with_a_readable_error_and_saves_nothing` (its last step),
issue open-webui/open-webui#35386.

Discriminates: passes on dev affe67b7d and 97e758972 apart from the bug above. Frontend copies
of affe67b7d turned each test red at its own step: the dialog clearing the prompt on switching
to Code (switching test), not asking for a model (refused test, at its first step), keeping the last
title for a new automation (Cancel and Escape test), a menu opened from the keyboard not taking
the focus (keyboard test and the continue-one-chat test), the dialog always saving Reply in
thread (channel test), the page saving the stored model (edits test), the page counting an
ongoing chat as a change (model-made test), the name editable for a reader (reader test) and the
Model value opening for a writer (writer test). A backend copy whose runs never continue a chat
turned the continue-one-chat test red at its second run. Frontend copies of dev 5d2539555 whose
month let a day before today be picked from the keyboard, or clicked, turned the refused test red
at its keyboard and its click step.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor
from harness.channel_quotes import enable_channels
from harness.model_presets import preset_with_capabilities
from harness.tool_calls import run_tool
from harness.upstream import MOCK_MODEL_ID
from harness.workspace_search import create_folder
from utils.automations_page import (
    automation_page,
    create_manually,
    dialog_name_box,
    expect_instructions,
    expect_schedule,
    instructions,
    name_box,
    new_automation_button,
    property_row,
    run_now,
    save_changes,
    trigger_card,
    trigger_kinds,
    wait_until_loaded,
)
from utils.date_field import date_field, full_date, pick_date, shown_date

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def unique(label: str) -> str:
    return f"{label} {uuid.uuid4().hex[:6]}"


def open_create_dialog(page: Page) -> Locator:
    dialog = create_manually(page)
    expect(dialog.get_by_role("textbox", name="Instructions")).to_be_visible()
    # a field filled before the dialog finished loading is cleared again
    wait_until_loaded(dialog)
    return dialog


def instructions_box(dialog: Locator) -> Locator:
    return dialog.get_by_role("textbox", name="Instructions", exact=True)


def dialog_code_editor(dialog: Locator) -> Locator:
    return dialog.get_by_role("textbox", name="Code", exact=True)


def action_button(dialog: Locator) -> Locator:
    """The Action value, reading Prompt or Code; it opens the menu that switches between them."""
    return dialog.get_by_role("button", name="Action", exact=True)


def pick_action(page: Page, dialog: Locator, kind: str) -> None:
    action_button(dialog).click()
    page.get_by_role("menu").get_by_role("menuitem", name=kind, exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(action_button(dialog)).to_have_text(kind)


def dialog_trigger_kind(dialog: Locator) -> Locator:
    """The kind of the dialog's one trigger (Schedule, Once, Custom); it opens the kind menu."""
    return dialog.get_by_role("button", name="Trigger", exact=True)


def pick_trigger_kind(page: Page, dialog: Locator, kind: str) -> None:
    dialog_trigger_kind(dialog).click()
    page.get_by_role("menu").get_by_role("menuitem", name=kind, exact=True).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(dialog_trigger_kind(dialog)).to_have_text(kind)


def shown_code(editor: Locator) -> str:
    # CodeMirror shows each line as an element of its own and nothing else names them
    return "\n".join(editor.locator(".cm-line").all_text_contents()).rstrip("\n")


def pick_model(page: Page, dialog: Locator, name: str = MOCK_MODEL_ID) -> None:
    dialog.get_by_role("button", name="Select model").first.click()
    picker = page.get_by_role("menu")
    picker.get_by_role("textbox", name="Search a model").fill(name)
    picker.get_by_role("menuitem", name=name).click()
    expect(page.get_by_role("menu")).to_have_count(0)


def stored_automations(owner: Actor) -> list[dict]:
    with owner.client() as client:
        listed = client.get("/api/v1/automations/list")
    assert listed.status_code == 200, listed.text
    return listed.json().get("items", [])


def stored(owner: Actor, automation_id: str) -> dict:
    with owner.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def toast(page: Page, text: str | re.Pattern) -> Locator:
    return page.locator("[data-sonner-toast]").filter(has_text=text)


def test_switching_between_instructions_and_code_keeps_what_was_typed(page_for, scheduler):
    prompt = f"Summarize the overnight alerts, batch {uuid.uuid4().hex[:6]}."
    code = 'print("checked")'
    title = unique("Overnight alerts")
    page = page_for(scheduler, path="/automations")
    dialog = open_create_dialog(page)

    instructions_box(dialog).fill(prompt)
    pick_action(page, dialog, "Code")
    editor = dialog_code_editor(dialog)
    expect(editor).to_be_visible()
    expect(instructions_box(dialog)).to_have_count(0)
    editor.click()
    page.keyboard.insert_text(code)
    expect(editor).to_contain_text(code)

    pick_action(page, dialog, "Prompt")
    expect(
        instructions_box(dialog), "the prompt typed before switching to Code is gone"
    ).to_have_value(prompt)
    expect(dialog_code_editor(dialog)).to_have_count(0)
    pick_action(page, dialog, "Code")
    expect(dialog_code_editor(dialog)).to_be_visible()
    assert shown_code(dialog_code_editor(dialog)) == code, (
        f"the code typed before switching back is gone: {shown_code(dialog_code_editor(dialog))!r}"
    )

    pick_action(page, dialog, "Prompt")
    pick_model(page, dialog)
    dialog_name_box(dialog).fill(title)
    dialog.get_by_role("button", name="Create", exact=True).click()
    expect(page).to_have_url(re.compile(r"/automations/[0-9a-f-]+$"))

    automation = stored(scheduler, page.url.rsplit("/", 1)[-1])
    action = automations.action_of(automation)
    assert (automation["name"], action["type"], action.get("prompt"), action.get("code")) == (
        title,
        "prompt",
        prompt,
        None,
    ), f"Create saved something other than the prompt picked last: {automation}"


def refused_create(page: Page, dialog: Locator) -> str:
    """Press Create, check the server refused it and its reason shows; the reason."""
    with page.expect_response(lambda r: r.url.endswith("/api/v1/automations/create")) as answer:
        dialog.get_by_role("button", name="Create", exact=True).click()
    assert answer.value.status == 400, f"Create was not refused: {answer.value.status}"
    detail = answer.value.json()["detail"]
    expect(toast(page, detail)).to_be_visible()
    expect(dialog).to_be_visible()
    return detail


def set_custom_rule(page: Page, dialog: Locator, rule: str) -> None:
    if dialog_trigger_kind(dialog).inner_text() != "Custom":
        pick_trigger_kind(page, dialog, "Custom")
    dialog.get_by_role("textbox", name="Custom schedule").fill(rule)


def test_create_refuses_what_cannot_run_with_a_readable_error_and_saves_nothing(
    page_for, scheduler
):
    page = page_for(scheduler, path="/automations")
    dialog = open_create_dialog(page)
    create = dialog.get_by_role("button", name="Create", exact=True)
    dialog_name_box(dialog).fill(unique("Ticket digest"))
    instructions_box(dialog).fill("Summarize the new tickets.")

    create.click()
    expect(toast(page, "Name, prompt, and model are required")).to_be_visible()
    expect(dialog).to_be_visible()

    pick_model(page, dialog)
    set_custom_rule(page, dialog, "RRULE:FREQ=SOMETIMES")
    assert "SOMETIMES" in refused_create(page, dialog)

    pick_trigger_kind(page, dialog, "Once")
    once_date = date_field(dialog, "Date")
    today = dt.date.fromisoformat(page.evaluate("new Date().toLocaleDateString('en-CA')"))
    once_date.click()
    month = page.get_by_role("menu")
    expect(month.get_by_label(full_date(today), exact=True)).to_be_focused()
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("Enter")
    expect(month).to_be_hidden()
    expect(
        once_date, "the day before today can be picked from the keyboard"
    ).to_have_accessible_name(f"Date: {full_date(today)}")

    once_date.click()
    month.get_by_role("menuitem", name="Previous month").click()
    shown_days = month.get_by_role("gridcell")
    expect(shown_days.first).to_be_visible()
    past_days = [
        day
        for day in shown_days.all()
        if dt.datetime.strptime(day.get_attribute("aria-label"), "%B %d, %Y").date() < today
    ]
    # only a Monday the 1st shows no earlier day
    assert past_days or (today.day == 1 and today.weekday() == 0), "no day before today is shown"
    for day in past_days:
        expect(day, "a past day can be picked").to_be_disabled()
    page.keyboard.press("Escape")
    expect(month).to_be_hidden()
    pick_date(once_date, today)
    # midnight today has passed, so it cannot run
    dialog.get_by_label("Time", exact=True).fill("00:00")
    # The dialog's own check or the server's, whichever refuses it first.
    create.click()
    expect(toast(page, re.compile("future"))).to_be_visible()
    expect(dialog).to_be_visible()
    assert stored_automations(scheduler) == [], (
        f"a refused Create saved an automation: {stored_automations(scheduler)}"
    )

    set_custom_rule(page, dialog, "")
    create.click()
    expect(
        toast(page, "Invalid value: Custom schedule"),
        "an empty Custom schedule was not refused (it is saved as no schedule)",
    ).to_be_visible()
    expect(dialog).to_be_visible()
    assert stored_automations(scheduler) == [], (
        f"an empty Custom schedule was saved: {stored_automations(scheduler)}"
    )


def test_cancel_and_escape_close_the_dialog_without_saving(page_for, scheduler):
    page = page_for(scheduler, path="/automations")

    for close in ("Cancel", "Escape"):
        dialog = open_create_dialog(page)
        expect(dialog_name_box(dialog)).to_have_value("")
        expect(instructions_box(dialog)).to_have_value("")
        dialog_name_box(dialog).fill(unique(f"Closed with {close}"))
        instructions_box(dialog).fill(f"Text typed before {close}.")
        pick_model(page, dialog)
        # Escape in an open menu closes only the menu
        dialog_trigger_kind(dialog).click()
        expect(page.get_by_role("menu").get_by_role("menuitem", name="Once")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.get_by_role("menu")).to_have_count(0)
        expect(dialog).to_be_visible()
        expect(dialog_trigger_kind(dialog)).to_have_text("Schedule")
        expect(instructions_box(dialog)).to_have_value(f"Text typed before {close}.")

        if close == "Cancel":
            dialog.get_by_role("button", name="Cancel", exact=True).click()
        else:
            instructions_box(dialog).focus()
            page.keyboard.press("Escape")
        expect(page.get_by_role("dialog")).to_have_count(0)

    assert stored_automations(scheduler) == [], (
        f"closing the dialog saved an automation: {stored_automations(scheduler)}"
    )
    dialog = open_create_dialog(page)
    expect(dialog_name_box(dialog), "the dialog kept a discarded name").to_have_value("")
    expect(instructions_box(dialog), "the dialog kept discarded instructions").to_have_value("")
    expect(dialog.get_by_role("button", name="Select model").first).to_be_visible()


def tab_to(
    page: Page, scope: Locator, target: Locator, key: str = "Tab", presses: int = 50
) -> None:
    """Press Tab (or Shift+Tab) until `target` has focus, as a keyboard user does; the focus
    must stay in `scope` on the way. A date and time field takes one press per part."""
    for _ in range(presses):
        if target.evaluate("element => element === document.activeElement"):
            return
        page.keyboard.press(key)
        assert scope.evaluate("scope => scope.contains(document.activeElement)"), (
            f"{key} moved the focus out of {scope}"
        )
    raise AssertionError(f"{target} is not reached in {presses} presses of {key}")


def test_the_create_dialog_works_from_the_keyboard(page_for, scheduler):
    title = unique("Keyboard digest")
    prompt = "Summarize the release notes."
    page = page_for(scheduler, path="/automations")
    new_automation_button(page).focus()
    page.keyboard.press("Enter")
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Create with chat")).to_be_focused()
    page.keyboard.press("ArrowDown")
    expect(menu.get_by_role("menuitem", name="Create manually")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_role("menu")).to_have_count(0)
    dialog = page.get_by_role("dialog")
    wait_until_loaded(dialog)

    tab_to(page, dialog, dialog_name_box(dialog))
    page.keyboard.type(title)

    repeat = dialog.get_by_role("combobox", name="Repeat")
    tab_to(page, dialog, repeat)
    page.keyboard.press("ArrowUp")
    expect(repeat).to_have_value("HOURLY")
    start = shown_date(date_field(dialog, "Start date"))

    tab_to(page, dialog, action_button(dialog))
    page.keyboard.press("Enter")
    expect(page.get_by_role("menu").get_by_role("menuitem", name="Prompt")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(action_button(dialog)).to_be_focused()
    expect(action_button(dialog)).to_have_text("Prompt")
    tab_to(page, dialog, instructions_box(dialog))
    page.keyboard.type(prompt)

    tab_to(page, dialog, dialog.get_by_role("button", name="Select model").first)
    page.keyboard.press("Enter")
    search = page.get_by_role("menu").get_by_role("textbox", name="Search a model")
    expect(search).to_be_focused()
    page.keyboard.type(MOCK_MODEL_ID)
    page.keyboard.press("Tab")
    expect(page.get_by_role("menuitem", name=MOCK_MODEL_ID)).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(dialog.get_by_role("button", name=MOCK_MODEL_ID).first).to_be_visible()

    tab_to(page, dialog, dialog.get_by_role("button", name="Create", exact=True))
    page.keyboard.press("Enter")
    expect(page).to_have_url(re.compile(r"/automations/[0-9a-f-]+$"))
    automation = stored(scheduler, page.url.rsplit("/", 1)[-1])
    assert (
        automation["name"],
        automations.action_of(automation)["prompt"],
        automations.action_of(automation)["model_id"],
        automations.rrule_of(automation),
    ) == (
        title,
        prompt,
        MOCK_MODEL_ID,
        # hourly runs count from midnight of the start date the dialog showed
        f"DTSTART:{start:%Y%m%d}T000000\nRRULE:FREQ=HOURLY;BYMINUTE=0",
    ), f"the keyboard-made automation was saved as {automation}"


def destination_menu(page: Page, scope: Locator) -> Locator:
    """Open the Destination menu from its value in `scope` and return it."""
    scope.click()
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="New chat")).to_be_visible()
    return menu


def close_menu(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def destination_value(page: Page) -> Locator:
    return property_row(page, "Destination").get_by_role("button")


def make_channel(owner: Actor) -> tuple[str, str]:
    name = f"digest-{uuid.uuid4().hex[:6]}"
    with owner.client() as client:
        created = client.post("/api/v1/channels/create", json={"name": name, "access_grants": []})
    assert created.status_code == 200, created.text
    return created.json()["id"], name


def target_of(owner: Actor, automation_id: str) -> dict:
    return automations.action_of(stored(owner, automation_id)).get("target") or {}


def test_a_channel_and_its_thread_options_are_saved_from_the_dialog_and_the_page(
    page_for, scheduler, admin, preserve
):
    preserve("admin_config")
    enable_channels(admin)
    channel_id, channel = make_channel(scheduler)
    page = page_for(scheduler, path="/automations")
    dialog = open_create_dialog(page)
    dialog_name_box(dialog).fill(unique("Channel digest"))
    instructions_box(dialog).fill("Post the morning digest.")
    pick_model(page, dialog)

    menu = destination_menu(page, dialog.get_by_role("button", name="New chat", exact=True))
    menu.get_by_role("menuitem", name="Channel", exact=True).click()
    menu.get_by_role("menuitem", name=channel).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    menu = destination_menu(page, dialog.get_by_role("button", name=f"#{channel}"))
    reply_in_thread = menu.get_by_role("switch", name="Reply in thread")
    new_thread = menu.get_by_role("switch", name="Start each run in new thread")
    expect(reply_in_thread).to_be_checked()
    expect(new_thread).to_be_checked()
    reply_in_thread.click()
    expect(reply_in_thread).not_to_be_checked()
    # a reply posted in the channel itself cannot continue a thread
    expect(new_thread).to_be_hidden()
    close_menu(page)
    dialog.get_by_role("button", name="Create", exact=True).click()
    expect(page).to_have_url(re.compile(r"/automations/[0-9a-f-]+$"))
    automation_id = page.url.rsplit("/", 1)[-1]

    target = target_of(scheduler, automation_id)
    assert (target.get("type"), target.get("channel_id"), target.get("reply_in_thread")) == (
        "channel",
        channel_id,
        False,
    ), f"the dialog saved the channel destination as {target}"
    expect(destination_value(page)).to_have_text(f"#{channel}")
    menu = destination_menu(page, destination_value(page))
    expect(menu.get_by_role("switch", name="Reply in thread")).not_to_be_checked()
    menu.get_by_role("switch", name="Reply in thread").click()
    new_thread = menu.get_by_role("switch", name="Start each run in new thread")
    expect(new_thread).to_be_checked()
    new_thread.click()
    expect(new_thread).not_to_be_checked()
    close_menu(page)
    save_changes(page)

    page.reload()
    expect(destination_value(page)).to_have_text(f"#{channel}")
    menu = destination_menu(page, destination_value(page))
    expect(menu.get_by_role("switch", name="Reply in thread")).to_be_checked()
    expect(menu.get_by_role("switch", name="Start each run in new thread")).not_to_be_checked()
    close_menu(page)
    target = target_of(scheduler, automation_id)
    assert (target.get("channel_id"), target.get("new_thread"), target.get("reply_in_thread")) == (
        channel_id,
        False,
        True,
    ), f"the page saved the thread options as {target}"


def run_chats(owner: Actor, automation_id: str) -> list[str]:
    """The chat of every run, oldest first."""
    with owner.client() as client:
        listed = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert listed.status_code == 200, listed.text
    runs = sorted(listed.json(), key=lambda run: run["created_at"])
    assert all(run["status"] == "success" for run in runs), f"a run failed: {runs}"
    return [run["chat_id"] for run in runs]


def test_runs_continue_one_chat_until_new_chats_are_switched_back_on(
    page_for, scheduler, make_automation, upstream
):
    automation = make_automation(scheduler)
    prompt = automations.action_of(automation)["prompt"]
    upstream.queue(
        *(reply.text(f"Report {n}.", match=reply.answering(prompt)) for n in range(1, 4))
    )
    page = page_for(scheduler, path=f"/automations/{automation['id']}")
    expect_instructions(page, prompt)
    expect(destination_value(page)).to_have_text("New chat")

    # from the keyboard: open the menu, switch new chats off, close it and save
    destination_value(page).focus()
    page.keyboard.press("Enter")
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="New chat")).to_be_focused()
    new_chat = menu.get_by_role("switch", name="Start each run in new chat")
    expect(new_chat).to_be_checked()
    tab_to(page, menu, new_chat)
    page.keyboard.press("Space")
    expect(new_chat).not_to_be_checked()
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(destination_value(page)).to_be_focused()
    expect(destination_value(page)).to_have_text("Ongoing chat")
    save = automation_page(page).get_by_role("button", name="Save", exact=True)
    tab_to(page, automation_page(page), save, key="Shift+Tab")
    with page.expect_response(lambda r: r.url.endswith("/update")) as saved:
        page.keyboard.press("Enter")
    assert saved.value.ok, saved.value.text()
    expect(save).to_have_count(0)

    page.reload()
    expect(destination_value(page)).to_have_text("Ongoing chat")
    run_now(page, scheduler, automation["id"], runs=1)
    run_now(page, scheduler, automation["id"], runs=2)
    first, second = run_chats(scheduler, automation["id"])
    assert first == second, (
        f"the second run did not continue the first run's chat: {first}, {second}"
    )

    automation_page(page).get_by_role("tab", name="Overview").click()
    menu = destination_menu(page, destination_value(page))
    menu.get_by_role("switch", name="Start each run in new chat").click()
    close_menu(page)
    expect(destination_value(page)).to_have_text("New chat")
    save_changes(page)
    page.reload()
    expect(destination_value(page)).to_have_text("New chat")
    run_now(page, scheduler, automation["id"], runs=3)
    chats = run_chats(scheduler, automation["id"])
    assert chats[2] not in (None, first), (
        f"with new chats switched back on the run still went to the ongoing chat: {chats}"
    )
    assert target_of(scheduler, automation["id"]).get("new_chat") is True


def test_model_destination_and_action_edits_on_the_page_survive_a_reload(
    page_for, scheduler, make_automation
):
    automation = make_automation(scheduler)
    prompt = automations.action_of(automation)["prompt"]
    folder = unique("Reports")
    with scheduler.client() as client:
        folder_id = create_folder(client, folder)
    with preset_with_capabilities(scheduler, {}) as other_model:
        page = page_for(scheduler, path=f"/automations/{automation['id']}")
        expect_instructions(page, prompt)
        save = automation_page(page).get_by_role("button", name="Save", exact=True)
        expect(save).to_have_count(0)

        name_box(page).fill(f"{automation['name']} draft")
        expect(save).to_be_visible()
        name_box(page).fill(automation["name"])
        expect(save, "Save stays after the name is back to the saved one").to_have_count(0)

        automation_page(page).get_by_role("button", name="Action", exact=True).click()
        page.get_by_role("menu").get_by_role("menuitem", name="Code", exact=True).click()
        expect(
            automation_page(page).get_by_role("textbox", name="Code", exact=True)
        ).to_be_visible()
        expect(save).to_be_visible()
        automation_page(page).get_by_role("button", name="Action", exact=True).click()
        page.get_by_role("menu").get_by_role("menuitem", name="Prompt", exact=True).click()
        expect(
            instructions(page), "the prompt is gone after switching to Code and back"
        ).to_have_value(prompt)
        expect(save, "Save stays after switching back to the saved prompt").to_have_count(0)

        property_row(page, "Model").get_by_role("button").click()
        picker = page.get_by_role("menu")
        picker.get_by_role("textbox", name="Search a model").fill(other_model)
        picker.get_by_role("menuitem", name=other_model).click()
        expect(property_row(page, "Model")).to_contain_text(other_model)
        menu = destination_menu(page, destination_value(page))
        menu.get_by_role("menuitem", name="Folder", exact=True).click()
        menu.get_by_role("menuitem", name=folder).click()
        expect(destination_value(page)).to_have_text(folder)
        save_changes(page)

        page.reload()
        expect_instructions(page, prompt)
        expect(property_row(page, "Model")).to_contain_text(other_model)
        expect(destination_value(page)).to_have_text(folder)
        expect(save).to_have_count(0)
        saved = stored(scheduler, automation["id"])
        assert (automations.action_of(saved)["model_id"], saved["folder_id"]) == (
            other_model,
            folder_id,
        ), f"the page saved {saved}"


def test_an_automation_the_model_made_opens_with_nothing_to_save(page_for, scheduler, upstream):
    name = unique("Tides")
    prompt = f"check the tide table {uuid.uuid4().hex[:6]}"
    fields = {
        "name": name,
        "action": {"type": "prompt", "prompt": prompt, "new_chat": False},
        "triggers": [automations.schedule("DTSTART:20990101T090000\nRRULE:FREQ=DAILY")],
    }
    with scheduler.client() as client:
        created = json.loads(
            run_tool(
                client,
                upstream,
                "manage_automation",
                {"method": "create", "automation": fields},
            )
        )
    assert "id" in created, f"the model's tool did not create the automation: {created}"
    made_in = target_of(scheduler, created["id"]).get("chat_id")
    assert made_in, f"the automation does not continue the chat it was made in: {created}"

    page = page_for(scheduler, path=f"/automations/{created['id']}")
    expect_instructions(page, prompt)
    expect(destination_value(page)).to_have_text("Ongoing chat")
    expect_schedule(page, "day", at="09:00")
    save = automation_page(page).get_by_role("button", name="Save", exact=True)
    expect(save, "the page offers Save for an automation nobody changed").to_have_count(0)

    renamed = f"{name} at the harbour"
    name_box(page).fill(renamed)
    save_changes(page)
    page.reload()
    expect(name_box(page)).to_have_value(renamed)
    expect(save).to_have_count(0)
    assert target_of(scheduler, created["id"]).get("chat_id") == made_in, (
        "renaming it on its page cut it off from the chat it was made in"
    )


def shared_with(owner: Actor, automation: dict, account: Actor, permission: str) -> None:
    """Share for reading, or for writing with read as well, as the Share dialog saves it."""
    permissions = ["read"] if permission == "read" else ["read", "write"]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation['id']}/access/update",
            json={"access_grants": [grant("user", account.id, each) for each in permissions]},
        )
    assert shared.status_code == 200, shared.text


def expect_no_menu_from(page: Page, value: Locator) -> None:
    """Clicking the value opens nothing: the field is not this person's to change."""
    expect(value).to_be_visible()
    value.click(force=True)
    expect(page.get_by_role("menu")).to_have_count(0)


def what_it_does(automation: dict) -> dict:
    return {
        "action": automations.action_of(automation),
        "folder_id": automation["folder_id"],
        "webhook": automations.webhook_of(automation),
    }


def test_a_reader_sees_the_editor_read_only(page_for, scheduler, make_automation, make_user, admin):
    reader = make_user()
    make_group(admin, [reader], {"features": {"automations": True}})
    automation = make_automation(scheduler)
    prompt = automations.action_of(automation)["prompt"]
    shared_with(scheduler, automation, reader, "read")
    page = page_for(reader, path=f"/automations/{automation['id']}")
    expect_instructions(page, prompt)
    panel = automation_page(page)

    expect(panel.get_by_text(re.compile(r"Shared by\s.*\s·\s*Read", re.S))).to_be_visible()
    expect(name_box(page)).not_to_be_editable()
    expect(instructions(page)).not_to_be_editable()
    expect(panel.get_by_role("switch", name="Active")).to_be_disabled()
    expect(panel.get_by_role("button", name="Run now", exact=True)).to_have_count(0)
    expect_schedule(page, "day", at="09:00")
    schedule = trigger_card(page)
    expect_no_menu_from(page, trigger_kinds(page).first)
    expect_no_menu_from(page, schedule.get_by_role("button", name="Days", exact=True))
    repeat = schedule.get_by_role("combobox", name="Repeat")
    repeat.focus()
    expect(repeat, "the reader can pick how often it repeats").not_to_be_focused()
    schedule.get_by_role("button", name="Remove trigger").click(force=True)
    expect(trigger_kinds(page)).to_have_count(1)
    expect(panel.get_by_role("button", name="Add trigger")).to_have_count(0)
    for label in ("Model", "Destination"):
        expect_no_menu_from(page, property_row(page, label).get_by_role("button").first)
    panel.get_by_role("button", name="More", exact=True).click()
    more = page.get_by_role("menu")
    expect(more.get_by_role("menuitem", name="Duplicate")).to_be_visible()
    expect(more.get_by_role("menuitem", name="Delete")).to_have_count(0)
    close_menu(page)
    expect(panel.get_by_role("button", name="Save", exact=True)).to_have_count(0)


def test_a_writer_renames_reschedules_pauses_and_runs_but_cannot_change_what_it_does(
    page_for, scheduler, make_automation, make_user, admin, upstream
):
    writer = make_user()
    make_group(admin, [writer], {"features": {"automations": True}})
    automation = make_automation(scheduler)
    prompt = automations.action_of(automation)["prompt"]
    before = what_it_does(stored(scheduler, automation["id"]))
    shared_with(scheduler, automation, writer, "write")
    upstream.queue(reply.text("The writer's run.", match=reply.answering(prompt)))
    page = page_for(writer, path=f"/automations/{automation['id']}")
    expect_instructions(page, prompt)
    panel = automation_page(page)

    expect(panel.get_by_text(re.compile(r"Shared by\s.*\s·\s*Write", re.S))).to_be_visible()
    expect(instructions(page)).not_to_be_editable()
    for label in ("Model", "Destination"):
        expect_no_menu_from(page, property_row(page, label).get_by_role("button").first)
    renamed = f"{automation['name']} for the team"
    name_box(page).fill(renamed)
    expect_schedule(page, "day", at="09:00")
    trigger_card(page).get_by_role("combobox", name="Repeat").select_option(label="hour")
    save_changes(page)
    panel.get_by_role("switch", name="Active").click()
    expect(property_row(page, "Status")).to_contain_text("Paused")

    page.reload()
    expect(name_box(page)).to_have_value(renamed)
    expect_schedule(page, "hour")
    expect(date_field(trigger_card(page), "Start date")).to_have_accessible_name(
        "Start date: January 1, 2099"
    )
    expect(property_row(page, "Status")).to_contain_text("Paused")
    run_now(page, writer, automation["id"])
    saved = stored(scheduler, automation["id"])
    assert (saved["name"], automations.rrule_of(saved), saved["is_active"]) == (
        renamed,
        # still from the start date the page shows; hourly runs count from its midnight
        "DTSTART:20990101T000000\nRRULE:FREQ=HOURLY;BYMINUTE=0",
        False,
    ), f"the writer's rename, schedule or pause was not saved: {saved}"
    assert what_it_does(saved) == before, (
        f"the writer changed what the automation does: was {before}, now {what_it_does(saved)}"
    )
    assert run_chats(scheduler, automation["id"]), "the writer's Run now started no run"
