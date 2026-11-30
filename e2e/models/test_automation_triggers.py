"""Journey: setting what starts an automation on its page.

Since dev 00bc5c3dc the automation page has a Triggers section: one Schedule row per schedule
(None when there is none) with Add schedule and Remove schedule beside it, and a Webhook row
whose menu turns the webhook on, lets GET start it too and, once saved, shows its URL with Copy
and Regenerate (docs: Automations > Webhooks). The integration twin,
integration/models/test_automation_triggers.py, pins what the server stores and what the URL
starts; these check what a person does and sees.

* Triggers added in the editor (a daily and an hourly schedule and a webhook) are saved, the
  webhook's URL shows once saved, the Next run row appears, and all of it is still there after a
  reload; the list row names them. Removing a schedule and turning the webhook off is saved too.
* Regenerate shows a new URL, and only the new one starts a run.
* Someone the automation is shared with sees the webhook is on, never its URL.
* With Automation Webhooks off, an automation without a webhook offers none.

Discriminates: passes on dev affe67b7d. In a backend copy whose `hide_webhook_token` returns the
data as it is the shared viewer test goes red (the URL shows), with the regenerate route answering
the old automation the regenerate test goes red (the URL stays), with an update keeping only the
first trigger the editor test goes red after the reload, and with the app config always offering
webhooks the webhooks-off test goes red (the Webhook row shows).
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
    save_changes,
    schedule_values,
    webhook_value,
)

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


def _pick_schedule(page: Page, row: int, frequency: str, time: str | None = None) -> None:
    schedule_values(page).nth(row).click()
    menu = page.get_by_role("menu")
    menu.get_by_role("combobox", name="Schedule").select_option(label=frequency)
    if time:
        menu.get_by_label("Time").fill(time)
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)
    expect(schedule_values(page).nth(row)).to_have_text(frequency)


def _set_webhook(page: Page, on: bool) -> Locator:
    """Turn the webhook on or off in its menu, which stays open; returns the menu."""
    webhook_value(page).click()
    menu = page.get_by_role("menu")
    switch = menu.get_by_role("switch", name="Webhook")
    if (switch.get_attribute("aria-checked") == "true") != on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if on else "false")
    return menu


def _close_menu(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)


def _next_run(page: Page) -> Locator:
    return automation_page(page).get_by_text("Next run", exact=True)


def test_triggers_set_in_the_editor_are_saved_and_still_there_after_a_reload(page_for, owner):
    automation = _create(owner, [])
    page = _open(page_for, owner, automation)
    expect(schedule_values(page)).to_have_text(["None"])
    expect(webhook_value(page)).to_have_text("Off")
    expect(_next_run(page)).to_be_hidden()

    _pick_schedule(page, 0, "Daily", "07:45")
    automation_page(page).get_by_role("button", name="Add schedule").click()
    expect(schedule_values(page)).to_have_count(2)
    _pick_schedule(page, 1, "Hourly")
    menu = _set_webhook(page, True)
    expect(menu.get_by_text("The URL appears once saved.")).to_be_visible()
    _close_menu(page)
    save_changes(page)

    saved = _stored(owner, automation["id"])
    assert sorted(t["type"] for t in saved["data"]["triggers"]) == [
        "schedule",
        "schedule",
        "webhook",
    ]
    assert auto.rrules_of(saved) == [
        "RRULE:FREQ=DAILY;BYHOUR=7;BYMINUTE=45",
        "RRULE:FREQ=HOURLY;BYMINUTE=0",
    ]
    url = _shown(page, _hook_path(saved))
    expect(webhook_value(page)).to_have_text(url)

    page.reload()
    expect(schedule_values(page)).to_have_text(["Daily", "Hourly"])
    expect(webhook_value(page)).to_have_text(url)
    expect(_next_run(page)).to_be_visible()
    page.goto("/automations")
    expect(automation_row(page, automation["name"])).to_contain_text(
        re.compile(r"Daily at 7:45\s*AM \+ Hourly \+ Webhook")
    )

    page.goto(f"/automations/{automation['id']}")
    expect(schedule_values(page)).to_have_text(["Daily", "Hourly"])
    automation_page(page).get_by_role("button", name="Remove schedule").first.click()
    expect(schedule_values(page)).to_have_text(["Hourly"])
    _set_webhook(page, False)
    _close_menu(page)
    save_changes(page)

    page.reload()
    expect(schedule_values(page)).to_have_text(["Hourly"])
    expect(webhook_value(page)).to_have_text("Off")
    left = _stored(owner, automation["id"])
    assert left["data"]["triggers"] == [auto.schedule("RRULE:FREQ=HOURLY;BYMINUTE=0")], left["data"]


def test_regenerate_shows_a_new_url_and_only_that_one_starts_a_run(page_for, owner):
    automation = _create(owner, [auto.webhook()])
    old_path = _hook_path(automation)
    page = _open(page_for, owner, automation)
    old_url = _shown(page, old_path)
    expect(webhook_value(page)).to_have_text(old_url)

    menu = _set_webhook(page, True)
    expect(menu.get_by_role("menuitem", name=old_url)).to_be_visible()
    menu.get_by_role("menuitem", name="Regenerate", exact=True).click()
    expect(page.get_by_text("New URL created. The old one no longer works.")).to_be_visible()
    new_path = _hook_path(_stored(owner, automation["id"]))
    new_url = _shown(page, new_path)
    assert new_url != old_url, "Regenerate kept the URL"
    expect(menu.get_by_role("menuitem", name=new_url)).to_be_visible()
    _close_menu(page)
    expect(webhook_value(page)).to_have_text(new_url)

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

    expect(webhook_value(page)).to_have_text("On")
    expect(schedule_values(page)).to_have_text(["Daily"])
    assert token not in page.content(), "the shared page holds the webhook's token"


def test_with_webhooks_off_an_automation_without_one_offers_none(page_for, owner, admin):
    with_hook = _create(owner, [auto.webhook()])
    without = _create(owner, [auto.schedule(auto.FUTURE_DAILY)])
    with admin.client() as client:
        config = client.get(ADMIN_CONFIG).json()
        switched = client.post(ADMIN_CONFIG, json={**config, "ENABLE_AUTOMATION_WEBHOOKS": False})
    assert switched.status_code == 200, switched.text

    page = _open(page_for, owner, without)
    expect(schedule_values(page)).to_have_text(["Daily"])
    expect(webhook_value(page)).to_have_count(0)

    page.goto(f"/automations/{with_hook['id']}")
    expect(automation_page(page).get_by_placeholder("Automation name")).to_have_value(
        with_hook["name"]
    )
    expect(webhook_value(page)).to_be_visible()
