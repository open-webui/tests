"""Journey: setting what starts an automation on its page.

Since dev 00bc5c3dc the automation page has a Triggers section (docs: Automations > Webhooks).
Since dev 344491461 it holds one card per trigger: its kind menu picks Schedule, Once, Custom or
Webhook (Webhook only while Automation Webhooks is on), a schedule's fields are written out on
the card, the webhook's card shows its URL once saved with Regenerate and Allow GET, Remove
trigger sits on each card and Add trigger adds a daily schedule. The integration twin,
integration/models/test_automation_triggers.py, pins what the server stores and what the URL
starts; these check what a person does and sees.

* Triggers added in the editor (a daily and an hourly schedule and a webhook) are saved with
  the start date their cards show, the webhook's URL shows once saved, the Next run row appears,
  and all of it is still there after a reload; the list row names them. Removing a schedule and
  the webhook is saved too.
* Regenerate shows a new URL, and only the new one starts a run.
* Someone the automation is shared with sees the webhook is on, never its URL.
* With Automation Webhooks off, an automation without a webhook offers none in its kind menu.

Discriminates: passes on dev affe67b7d. In a backend copy whose `hide_webhook_token` returns the
data as it is the shared viewer test goes red (the URL shows), with the regenerate route answering
the old automation the regenerate test goes red (the URL stays), with an update keeping only the
first trigger the editor test goes red after the reload, and with the app config always offering
webhooks the webhooks-off test goes red (the Webhook row shows). Retargeted to the trigger cards
on dev f28453104.
"""

from __future__ import annotations

import re
import uuid

import httpx
import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations as auto
from harness.actors import Actor
from utils.automations_page import (
    automation_page,
    automation_row,
    expect_schedule,
    repeat_units,
    save_changes,
    trigger_card,
    trigger_kinds,
    webhook_card,
    webhook_url,
)
from utils.date_field import date_field, shown_date

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

PERMISSIONS = "/api/v1/users/default/permissions"
ADMIN_CONFIG = "/api/v1/auths/admin/config"


@pytest.fixture
def owner(make_user, admin, preserve) -> Actor:
    """A user holding Features > Automations, with webhooks on for the instance."""
    preserve("permissions", "admin_config")
    with admin.client() as client:
        permissions = client.get(PERMISSIONS).json()
        permissions["features"]["automations"] = True
        granted = client.post(PERMISSIONS, json=permissions)
        config = client.get(ADMIN_CONFIG).json()
        switched = client.post(
            ADMIN_CONFIG,
            json={**config, "ENABLE_AUTOMATIONS": True, "ENABLE_AUTOMATION_WEBHOOKS": True},
        )
    assert granted.status_code == 200 and switched.status_code == 200, (granted.text, switched.text)
    account = make_user()
    yield account
    with account.client() as client:
        listed = client.get("/api/v1/automations/list", params={"view": "mine"})
        for automation in listed.json().get("items", []) if listed.status_code == 200 else []:
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def _create(owner: Actor, triggers: list[dict]) -> dict:
    with owner.client() as client:
        return auto.create(
            client,
            auto.form(
                f"Check the queue {uuid.uuid4().hex[:6]}.",
                name=f"Queue {uuid.uuid4().hex[:6]}",
                triggers=triggers,
            ),
        )


def _stored(owner: Actor, automation_id: str) -> dict:
    with owner.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def _hook_path(automation: dict) -> str:
    token = auto.webhook_of(automation)["token"]
    return f"/api/v1/automations/hooks/{automation['id']}/{token}"


def _shown(page: Page, path: str) -> str:
    """The URL as the page shows it, on the address the page was opened at."""
    return page.evaluate("location.origin") + path


def _open(page_for, actor: Actor, automation: dict) -> Page:
    page = page_for(actor, path=f"/automations/{automation['id']}")
    expect(automation_page(page).get_by_placeholder("Automation name")).to_have_value(
        automation["name"]
    )
    return page


def _add_trigger(page: Page, index: int) -> None:
    """Press Add trigger, which adds a daily Schedule at `index`."""
    automation_page(page).get_by_role("button", name="Add trigger", exact=True).click()
    expect(trigger_kinds(page)).to_have_count(index + 1)
    expect_schedule(page, "day", index=index)


def _pick_schedule(page: Page, index: int, unit: str, time: str | None = None) -> None:
    card = trigger_card(page, index)
    card.get_by_role("combobox", name="Repeat").select_option(label=unit)
    if time:
        card.get_by_label("Time", exact=True).fill(time)
    expect_schedule(page, unit, at=time, index=index)


def _kind_menu(page: Page, index: int) -> Locator:
    trigger_kinds(page).nth(index).click()
    menu = page.get_by_role("menu")
    expect(_kind_entry(menu, "Schedule")).to_be_visible()
    return menu


def _kind_entry(menu: Locator, kind: str) -> Locator:
    return menu.get_by_role("menuitemradio", name=kind, exact=True)


def _close_menu(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def _start_of(page: Page, index: int) -> str:
    """The start date the trigger's card shows, as the rule's DTSTART writes it."""
    field = date_field(trigger_card(page, index), "Start date")
    expect(field).to_have_accessible_name(re.compile(r"^Start date: "))
    return f"{shown_date(field):%Y%m%d}"


def _next_run(page: Page) -> Locator:
    return automation_page(page).get_by_text("Next run", exact=True)


def test_triggers_set_in_the_editor_are_saved_and_still_there_after_a_reload(page_for, owner):
    automation = _create(owner, [])
    page = _open(page_for, owner, automation)
    expect(automation_page(page).get_by_role("button", name="Add trigger")).to_be_visible()
    expect(trigger_kinds(page)).to_have_count(0)
    expect(_next_run(page)).to_be_hidden()

    _add_trigger(page, 0)
    _pick_schedule(page, 0, "day", "07:45")
    _add_trigger(page, 1)
    _pick_schedule(page, 1, "hour")
    _add_trigger(page, 2)
    _kind_entry(_kind_menu(page, 2), "Webhook").click()
    expect(trigger_kinds(page)).to_have_text(["Schedule", "Schedule", "Webhook"])
    expect(webhook_card(page)).to_contain_text("The URL appears once saved.")
    daily_rule = f"DTSTART:{_start_of(page, 0)}T074500\nRRULE:FREQ=DAILY;BYHOUR=7;BYMINUTE=45"
    # an hourly rule counts from midnight of its start date
    hourly_rule = f"DTSTART:{_start_of(page, 1)}T000000\nRRULE:FREQ=HOURLY;BYMINUTE=0"
    save_changes(page)

    saved = _stored(owner, automation["id"])
    assert sorted(t["type"] for t in saved["data"]["triggers"]) == [
        "schedule",
        "schedule",
        "webhook",
    ]
    assert auto.rrules_of(saved) == [daily_rule, hourly_rule]
    url = _shown(page, _hook_path(saved))
    expect(webhook_url(page)).to_have_text(url)

    page.reload()
    expect(trigger_kinds(page)).to_have_text(["Schedule", "Schedule", "Webhook"])
    expect_schedule(page, "day", at="07:45", index=0)
    expect_schedule(page, "hour", index=1)
    expect(webhook_url(page)).to_have_text(url)
    expect(_next_run(page)).to_be_visible()
    page.goto("/automations")
    expect(automation_row(page, automation["name"])).to_contain_text(
        re.compile(r"Daily at 7:45\s*AM \+ Hourly \+ Webhook")
    )

    page.goto(f"/automations/{automation['id']}")
    expect(repeat_units(page)).to_have_text(["day", "hour"])
    trigger_card(page, 0).get_by_role("button", name="Remove trigger").click()
    expect(repeat_units(page)).to_have_text(["hour"])
    webhook_card(page).get_by_role("button", name="Remove trigger").click()
    expect(trigger_kinds(page)).to_have_text(["Schedule"])
    save_changes(page)

    page.reload()
    expect(trigger_kinds(page)).to_have_text(["Schedule"])
    expect_schedule(page, "hour")
    left = _stored(owner, automation["id"])
    assert left["data"]["triggers"] == [auto.schedule(hourly_rule)], left["data"]


def test_regenerate_shows_a_new_url_and_only_that_one_starts_a_run(page_for, owner):
    automation = _create(owner, [auto.webhook()])
    old_path = _hook_path(automation)
    page = _open(page_for, owner, automation)
    old_url = _shown(page, old_path)
    expect(webhook_url(page)).to_have_text(old_url)

    webhook_card(page).get_by_role("button", name="Regenerate", exact=True).click()
    expect(page.get_by_text("New URL created. The old one no longer works.")).to_be_visible()
    new_path = _hook_path(_stored(owner, automation["id"]))
    new_url = _shown(page, new_path)
    assert new_url != old_url, "Regenerate kept the URL"
    expect(webhook_url(page)).to_have_text(new_url)

    with httpx.Client(base_url=owner.base_url, timeout=30) as caller:
        assert caller.post(old_path, json={}).status_code == 404, "the old URL still works"
        assert caller.post(new_path, json={}).status_code == 202, "the new URL starts nothing"


def test_someone_it_is_shared_with_sees_the_webhook_is_on_but_not_its_url(
    page_for, owner, admin, make_user
):
    automation = _create(owner, [auto.schedule(auto.FUTURE_DAILY), auto.webhook()])
    token = auto.webhook_of(automation)["token"]
    reader = make_user()
    with admin.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation['id']}/access/update",
            json={
                "access_grants": [
                    {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
                ]
            },
        )
    assert shared.status_code == 200, shared.text

    page = _open(page_for, reader, automation)

    expect(trigger_kinds(page)).to_have_text(["Schedule", "Webhook"])
    expect_schedule(page, "day", at="09:00")
    expect(webhook_url(page)).to_have_count(0)
    assert token not in page.content(), "the shared page holds the webhook's token"


def test_with_webhooks_off_an_automation_without_one_offers_none(page_for, owner, admin):
    with_hook = _create(owner, [auto.webhook()])
    without = _create(owner, [auto.schedule(auto.FUTURE_DAILY)])
    with admin.client() as client:
        config = client.get(ADMIN_CONFIG).json()
        switched = client.post(ADMIN_CONFIG, json={**config, "ENABLE_AUTOMATION_WEBHOOKS": False})
    assert switched.status_code == 200, switched.text

    page = _open(page_for, owner, without)
    expect(trigger_kinds(page)).to_have_text(["Schedule"])
    menu = _kind_menu(page, 0)
    expect(_kind_entry(menu, "Schedule")).to_be_checked()
    expect(_kind_entry(menu, "Custom")).to_be_visible()
    expect(_kind_entry(menu, "Custom")).not_to_be_checked()
    expect(_kind_entry(menu, "Webhook")).to_have_count(0)
    _close_menu(page)

    page.goto(f"/automations/{with_hook['id']}")
    expect(automation_page(page).get_by_placeholder("Automation name")).to_have_value(
        with_hook["name"]
    )
    expect(trigger_kinds(page)).to_have_text(["Webhook"])
