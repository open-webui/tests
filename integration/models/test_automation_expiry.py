"""Journey: an automation with an expiry never runs on its own after it.

Since dev 55521ccd2 an automation can carry an expiry (`expires_at`, epoch nanoseconds), set
in the Expires field of its page or by the model's `manage_automation` tool (consolidated from
`create_automation` and `update_automation` in dev d11d602db, accepting "8h", "in 2 hours" or an
RFC 3339 time with a timezone, with an empty string removing it). After
it nothing starts the automation on its own: no scheduled run and no webhook call, which answers
409 "Automation has expired". Run now is a manual override and still runs it, as it runs a paused
one; the maintainer confirmed this is intended. The server refuses an expiry in the past ("The
expiry time is in the past.") and one before the first scheduled run ("The automation expires
before it first runs."). An expiry that already passed and is sent back unchanged does not block
other edits. Runs use the owner's account, so only the owner sets or changes the expiry: a
writer's or the admin's edit keeps it as the owner set it.

What a person sees follows from that: the upcoming runs the page and the model are given and the
Calendar's Scheduled Tasks stop at the expiry, and a run a code action moves past the expiry
never happens.

Bugs (dev eba8cf55a, from 55521ccd2): the upcoming runs and the Calendar keep listing a
schedule's runs after the expiry (`test_the_upcoming_runs_stop_at_the_expiry`,
`test_the_calendar_lists_no_run_after_the_expiry`, open-webui#35394). Dev abdaa9d14: editing the
schedule with the expiry left as it is and resuming a paused automation after its expiry leave a
next run after the expiry on the page and in the model's answer
(`test_editing_the_schedule_past_the_expiry_shows_no_run_after_it`,
`test_resuming_after_the_expiry_shows_no_run_after_it`, open-webui#35401).

Discriminates: every test fails on dev affe67b7d, before 55521ccd2 (the expiry is not stored, no
refusal). In backend copies of eba8cf55a: dropping `check_automation_expiry` turned the past and
before-first-run tests red, dropping the expiry check from the webhook route turned the webhook
test red, dropping the cap in `update_state_by_id` turned the moved-run test red, the scheduler
ignoring the expiry turned the scheduler test red, the update storing a writer's expiry turned the
sharing test red, and the model tools ignoring `expires_at` turned the tool tests red. The edit
and resume tests fail on dev abdaa9d14 and pass with the next run capped at the expiry on update
and on resume. The Run now test passes on dev fc0f0701c and fails in copies of it where the
webhook route drops its expiry check or Run now refuses an expired automation.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import uuid

import httpx
import pytest

from harness import automations as auto
from harness.actors import Actor
from harness.calendar_api import DAY_NS, HOUR_NS, MINUTE_NS, SECOND_NS, events_between, set_timezone
from harness.tool_calls import run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
PERMISSIONS = "/api/v1/users/default/permissions"
SCHEDULED_TASKS = "__scheduled_tasks__"
RUN_WAIT = 30.0
# a run is recorded a moment after the scheduler claims it
RECORD_SLACK_NS = 2 * SECOND_NS
PAST = "The expiry time is in the past."
BEFORE_FIRST_RUN = "The automation expires before it first runs."
EXPIRED = "Automation has expired"
# 2099-01-01 09:00 UTC, the first run of auto.FUTURE_DAILY for an owner in UTC
FIRST_FUTURE_RUN = int(dt.datetime(2099, 1, 1, 9, tzinfo=dt.timezone.utc).timestamp()) * SECOND_NS
RESCHEDULE_SOON = 'return {"state": {"ran_on": trigger["type"]}, "next_run_at": "1s"}'
TELL_TRIGGER = 'return {"state": {"ran_on": trigger["type"]}}'


@pytest.fixture
def automations_allowed(admin, preserve):
    """Automations and their webhooks on, and every user holding Features > Automations."""
    preserve("permissions", "admin_config")
    with admin.client() as client:
        config = client.get(ADMIN_CONFIG).json()
        saved = client.post(
            ADMIN_CONFIG,
            json={**config, "ENABLE_AUTOMATIONS": True, "ENABLE_AUTOMATION_WEBHOOKS": True},
        )
        assert saved.status_code == 200, saved.text
        permissions = client.get(PERMISSIONS).json()
        permissions["features"]["automations"] = True
        granted = client.post(PERMISSIONS, json=permissions)
    assert granted.status_code == 200, granted.text


@pytest.fixture
def owner(make_user, automations_allowed) -> Actor:
    """A user in UTC whose automations are deleted afterwards, so none runs on its own later."""
    account = make_user()
    with account.client() as client:
        set_timezone(client, "UTC")
    yield account
    with account.client() as client:
        listed = client.get("/api/v1/automations/list", params={"view": "mine"})
        for automation in listed.json().get("items", []) if listed.status_code == 200 else []:
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def _now_ns() -> int:
    return time.time_ns()


def _when(ns: int | None) -> str:
    if ns is None:
        return "never"
    return dt.datetime.fromtimestamp(ns / SECOND_NS, dt.timezone.utc).isoformat()


def _body(expires_at: int | None = None, **form) -> dict:
    body = auto.form(f"Check the stock, batch {uuid.uuid4().hex[:8]}.", **form)
    if expires_at is not None:
        body["expires_at"] = expires_at
    return body


def _create(actor: Actor, expires_at: int | None = None, **form) -> dict:
    with actor.client() as client:
        return auto.create(client, _body(expires_at, **form))


def _read(actor: Actor, automation_id: str) -> dict:
    with actor.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def _listed(actor: Actor, automation_id: str) -> dict | None:
    with actor.client() as client:
        listed = client.get("/api/v1/automations/list")
    assert listed.status_code == 200, listed.text
    return next((item for item in listed.json()["items"] if item["id"] == automation_id), None)


def _update(actor: Actor, automation: dict, **changes) -> httpx.Response:
    """The page's Save: the whole automation as read, with `changes` on top."""
    body = {
        "name": automation["name"],
        "folder_id": automation["folder_id"],
        "is_active": automation["is_active"],
        "meta": automation.get("meta"),
        "data": automation["data"],
        "expires_at": automation["expires_at"],
        **changes,
    }
    with actor.client() as client:
        return client.post(f"/api/v1/automations/{automation['id']}/update", json=body)


def _runs(actor: Actor, automation_id: str) -> list[dict]:
    with actor.client() as client:
        listed = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert listed.status_code == 200, listed.text
    return listed.json()


def _wait_for_runs(actor: Actor, automation_id: str, count: int) -> list[dict]:
    deadline = time.monotonic() + RUN_WAIT
    while time.monotonic() < deadline:
        runs = _runs(actor, automation_id)
        if len(runs) >= count and all(run["status"] for run in runs):
            return runs
        time.sleep(0.2)
    raise AssertionError(f"run {count} was never recorded: {_runs(actor, automation_id)}")


def _wait_until_past(expires_at: int) -> None:
    """The expiry is a wall-clock time; the test and the instance share the clock."""
    while _now_ns() <= expires_at:
        time.sleep(0.1)


def _call_hook(actor: Actor, automation: dict) -> httpx.Response:
    """The call another service makes: no sign-in, only the URL."""
    token = auto.webhook_of(automation)["token"]
    with httpx.Client(base_url=actor.base_url, timeout=60.0) as client:
        return client.post(f"/api/v1/automations/hooks/{automation['id']}/{token}", json={})


def _share(owner: Actor, automation_id: str, reader: Actor, writer: Actor) -> None:
    grants = [
        {"principal_type": "user", "principal_id": reader.id, "permission": "read"},
        {"principal_type": "user", "principal_id": writer.id, "permission": "read"},
        {"principal_type": "user", "principal_id": writer.id, "permission": "write"},
    ]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text


def _ids(actor: Actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/automations/list", params={"view": "mine"})
    assert listed.status_code == 200, listed.text
    return {item["id"] for item in listed.json()["items"]}


def _tomorrow_at_nine() -> str:
    """A daily schedule whose first run is tomorrow or later, so never within the next hours."""
    start = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)).strftime("%Y%m%d")
    return f"DTSTART:{start}T090000\nRRULE:FREQ=DAILY;BYHOUR=9;BYMINUTE=0"


# --- what the owner sets ---------------------------------------------------------------------


def test_an_expiry_is_stored_listed_changed_and_removed(owner):
    expires = _now_ns() + 3 * DAY_NS
    automation = _create(owner, expires, rrule=_tomorrow_at_nine())
    assert automation["expires_at"] == expires, (
        f"the created automation expires {_when(automation['expires_at'])}, not {_when(expires)}"
    )
    assert _read(owner, automation["id"])["expires_at"] == expires
    assert _listed(owner, automation["id"])["expires_at"] == expires, (
        "the list does not carry the expiry"
    )

    later = expires + DAY_NS
    changed = _update(owner, automation, expires_at=later)
    assert changed.status_code == 200, changed.text
    assert _read(owner, automation["id"])["expires_at"] == later, "the new expiry was not saved"

    removed = _update(owner, _read(owner, automation["id"]), expires_at=None)
    assert removed.status_code == 200, removed.text
    assert _read(owner, automation["id"])["expires_at"] is None, "the expiry could not be removed"

    without = _create(owner)
    assert without["expires_at"] is None, "an automation made without an expiry got one"


def test_an_expiry_in_the_past_is_refused(owner):
    with owner.client() as client:
        refused = client.post(
            "/api/v1/automations/create", json=_body(_now_ns() - HOUR_NS, rrule=_tomorrow_at_nine())
        )
    assert refused.status_code == 400, f"a past expiry was accepted: {refused.text}"
    assert refused.json()["detail"] == PAST
    assert _ids(owner) == set(), "the refused automation was created anyway"

    automation = _create(owner, rrule=_tomorrow_at_nine())
    moved = _update(owner, automation, expires_at=_now_ns() - MINUTE_NS)
    assert moved.status_code == 400, f"a past expiry was saved: {moved.text}"
    assert moved.json()["detail"] == PAST
    assert _read(owner, automation["id"])["expires_at"] is None


def test_an_expiry_before_the_first_run_is_refused(owner):
    with owner.client() as client:
        refused = client.post(
            "/api/v1/automations/create",
            json=_body(FIRST_FUTURE_RUN - MINUTE_NS, rrule=auto.FUTURE_DAILY),
        )
    assert refused.status_code == 400, (
        f"an automation expiring a minute before its first run was accepted: {refused.text}"
    )
    assert refused.json()["detail"] == BEFORE_FIRST_RUN
    assert _ids(owner) == set(), "the refused automation was created anyway"

    at_first_run = _create(owner, FIRST_FUTURE_RUN, rrule=auto.FUTURE_DAILY)
    assert at_first_run["next_run_at"] == FIRST_FUTURE_RUN
    assert at_first_run["expires_at"] == FIRST_FUTURE_RUN, "an expiry at the first run was refused"

    earlier = _update(owner, at_first_run, expires_at=_now_ns() + DAY_NS)
    assert earlier.status_code == 400, f"an expiry before the first run was saved: {earlier.text}"
    assert earlier.json()["detail"] == BEFORE_FIRST_RUN
    assert _read(owner, at_first_run["id"])["expires_at"] == FIRST_FUTURE_RUN


def test_a_passed_expiry_does_not_block_other_edits(owner):
    expires = _now_ns() + 2 * SECOND_NS
    automation = _create(owner, expires)
    _wait_until_past(expires)

    renamed = _update(owner, automation, name="Stock check, renamed")
    assert renamed.status_code == 200, f"renaming an expired automation was refused: {renamed.text}"
    stored = _read(owner, automation["id"])
    assert (stored["name"], stored["expires_at"]) == ("Stock check, renamed", expires)

    extended = _update(owner, stored, expires_at=_now_ns() + DAY_NS)
    assert extended.status_code == 200, f"moving a passed expiry ahead was refused: {extended.text}"


# --- never runs after it ---------------------------------------------------------------------


def test_a_webhook_call_after_the_expiry_starts_nothing(owner):
    expires = _now_ns() + 3 * SECOND_NS
    automation = _create(owner, expires, hook=auto.webhook())
    before = _call_hook(owner, automation)
    assert before.status_code == 202, f"a call before the expiry answered {before.text}"
    ran = len(_wait_for_runs(owner, automation["id"], 1))
    _wait_until_past(expires)

    after = _call_hook(owner, automation)

    assert after.status_code == 409, f"a call after the expiry answered {after.status_code}"
    assert after.json()["detail"] == EXPIRED
    assert len(_runs(owner, automation["id"])) == ran, "the call after the expiry started a run"


def test_run_now_still_runs_after_the_expiry_while_the_webhook_is_refused(owner):
    expires = _now_ns() + 3 * SECOND_NS
    action = auto.code_action(TELL_TRIGGER)
    automation = _create(owner, expires, action=action, hook=auto.webhook())
    before = _call_hook(owner, automation)
    assert before.status_code == 202, f"a call before the expiry answered {before.text}"
    _wait_for_runs(owner, automation["id"], 1)
    _wait_until_past(expires)

    hooked = _call_hook(owner, automation)
    assert hooked.status_code == 409, f"a call after the expiry answered {hooked.status_code}"
    assert hooked.json()["detail"] == EXPIRED
    assert len(_runs(owner, automation["id"])) == 1, "the call after the expiry started a run"

    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation['id']}/run")
    assert started.status_code == 200, (
        f"Run now on an expired automation answered {started.status_code}: {started.text}"
    )
    runs = _wait_for_runs(owner, automation["id"], 2)
    assert len(runs) == 2, f"expected the webhook run and the Run now run, got {runs}"
    assert all(run["status"] == "success" for run in runs), runs
    ran_on = _read(owner, automation["id"])["state"]
    assert ran_on == {"ran_on": "manual"}, f"the last run was not the Run now run: {ran_on}"


def test_a_run_moved_past_the_expiry_never_comes(owner):
    expires = _now_ns() + HOUR_NS
    action = auto.code_action('return {"next_run_at": "in 2 hours"}')
    automation = _create(owner, expires, action=action, triggers=[])
    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation['id']}/run")
    assert started.status_code == 200, started.text
    runs = _wait_for_runs(owner, automation["id"], 1)

    stored = _read(owner, automation["id"])
    assert runs[0]["status"] == "success", runs[0]
    assert stored["next_run_at"] is None, (
        f"the code moved the next run to {_when(stored['next_run_at'])}, after the expiry "
        f"{_when(expires)}, and it stays scheduled"
    )


def test_the_scheduler_never_runs_it_after_the_expiry(owner):
    # Each run asks for the next one at once, so the scheduler keeps it going until the expiry.
    expires = _now_ns() + 15 * SECOND_NS
    action = auto.code_action(RESCHEDULE_SOON)
    automation = _create(owner, expires, action=action, triggers=[])
    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation['id']}/run")
    assert started.status_code == 200, started.text
    _wait_for_runs(owner, automation["id"], 1)
    _wait_until_past(expires)

    deadline = time.monotonic() + RUN_WAIT
    stored = _read(owner, automation["id"])
    while stored["next_run_at"] is not None and time.monotonic() < deadline:
        time.sleep(0.5)
        stored = _read(owner, automation["id"])
    runs = _runs(owner, automation["id"])

    late = [run for run in runs if run["created_at"] > expires + RECORD_SLACK_NS]
    late_at = [_when(run["created_at"]) for run in late]
    assert not late, f"it ran at {late_at}, after its expiry {_when(expires)}"
    assert stored["next_run_at"] is None, (
        f"after its expiry it is still scheduled for {_when(stored['next_run_at'])}"
    )


# --- what shows after it ---------------------------------------------------------------------


def _scheduled_tomorrow_with_expiry(owner: Actor) -> tuple[dict, int]:
    """A daily automation that expires after its second run, between that and the third."""
    rule = _tomorrow_at_nine()
    first_run = _create(owner, rrule=rule)["next_run_at"]
    expires = first_run + DAY_NS + HOUR_NS
    return _create(owner, expires, rrule=rule), expires


def test_the_upcoming_runs_stop_at_the_expiry(owner):
    automation, expires = _scheduled_tomorrow_with_expiry(owner)

    upcoming = _read(owner, automation["id"])["next_runs"]

    assert upcoming and upcoming[0] == automation["next_run_at"], (
        f"the upcoming runs {[_when(run) for run in upcoming]} miss the next run"
    )
    after = [_when(run) for run in upcoming if run > expires]
    assert not after, f"the upcoming runs list {after}, after the expiry {_when(expires)}"


def test_the_calendar_lists_no_run_after_the_expiry(owner):
    automation, expires = _scheduled_tomorrow_with_expiry(owner)
    start = _now_ns()

    with owner.client() as client:
        listed = events_between(client, start, start + 7 * DAY_NS)
    shown = sorted(
        event["start_at"]
        for event in listed
        if event["calendar_id"] == SCHEDULED_TASKS
        and event["meta"].get("automation_id") == automation["id"]
        and "run_id" not in event["meta"]
    )

    assert automation["next_run_at"] in shown, (
        f"the Calendar misses the next run {_when(automation['next_run_at'])}: "
        f"{[_when(run) for run in shown]}"
    )
    after = [_when(run) for run in shown if run > expires]
    assert not after, f"the Calendar lists runs at {after}, after the expiry {_when(expires)}"


def _after(run: int | None, expires: int) -> bool:
    return run is not None and run > expires


def _a_week_later_at_nine() -> str:
    start = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=7)).strftime("%Y%m%d")
    return f"DTSTART:{start}T090000\nRRULE:FREQ=DAILY;BYHOUR=9;BYMINUTE=0"


def test_editing_the_schedule_past_the_expiry_shows_no_run_after_it(owner, upstream):
    # The expiry stays as it is; only the schedule moves to start after it.
    automation, expires = _scheduled_tomorrow_with_expiry(owner)
    later = [auto.schedule(_a_week_later_at_nine())]

    saved = _update(owner, automation, data={**automation["data"], "triggers": later})

    assert saved.status_code == 200, saved.text
    stored = _read(owner, automation["id"])
    assert auto.rrules_of(stored) == [later[0]["rrule"]], "the new schedule was not saved"
    assert stored["expires_at"] == expires
    assert not _after(stored["next_run_at"], expires), (
        f"after a Save the page shows the next run at {_when(stored['next_run_at'])}, after the "
        f"expiry {_when(expires)}, so a run that never comes"
    )
    assert not _after(saved.json()["next_run_at"], expires), "the Save answered that run too"

    asked, asked_expires = _scheduled_tomorrow_with_expiry(owner)
    result = _manage(owner, upstream, "update", {"triggers": later}, automation_id=asked["id"])

    assert result.get("status") == "success", f"the model's update failed: {result}"
    assert not _after(result.get("next_run_at"), asked_expires), (
        f"the model was told the next run is {_when(result.get('next_run_at'))}, after the "
        f"expiry {_when(asked_expires)}"
    )
    stored = _read(owner, asked["id"])
    assert not _after(stored["next_run_at"], asked_expires), (
        f"after the model's update the page shows the next run at {_when(stored['next_run_at'])}, "
        f"after the expiry {_when(asked_expires)}"
    )


def test_resuming_after_the_expiry_shows_no_run_after_it(owner):
    # A daily schedule whose first run comes in a few seconds and is the last before the expiry.
    first = dt.datetime.now(dt.timezone.utc).replace(microsecond=0) + dt.timedelta(seconds=5)
    rule = f"DTSTART:{first.strftime('%Y%m%dT%H%M%S')}\nRRULE:FREQ=DAILY"
    expires = int(first.timestamp()) * SECOND_NS
    automation = _create(owner, expires, rrule=rule, is_active=False)
    _wait_until_past(expires)

    with owner.client() as client:
        resumed = client.post(f"/api/v1/automations/{automation['id']}/toggle")

    assert resumed.status_code == 200, resumed.text
    stored = _read(owner, automation["id"])
    assert not _after(stored["next_run_at"], expires), (
        f"resumed after its expiry {_when(expires)}, the page shows the next run at "
        f"{_when(stored['next_run_at'])}, a run that never comes"
    )
    assert not _after(resumed.json()["next_run_at"], expires), "the resume answered that run too"
    assert _runs(owner, automation["id"]) == [], "the paused automation ran"


# --- who sets it -----------------------------------------------------------------------------


@pytest.fixture
def sharing_owner(make_user, automations_allowed) -> Actor:
    """An admin in UTC, as only an admin shares automations by default."""
    account = make_user(role="admin")
    with account.client() as client:
        set_timezone(client, "UTC")
    yield account
    with account.client() as client:
        listed = client.get("/api/v1/automations/list", params={"view": "mine"})
        for automation in listed.json().get("items", []) if listed.status_code == 200 else []:
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def test_only_the_owner_sets_or_changes_the_expiry_of_a_shared_automation(
    sharing_owner, make_user, admin
):
    owner = sharing_owner
    reader, writer = make_user(), make_user()
    automation, expires = _scheduled_tomorrow_with_expiry(owner)
    _share(owner, automation["id"], reader, writer)

    for editor in (writer, admin):
        seen = _read(editor, automation["id"])
        assert seen["expires_at"] == expires, "a person it is shared with does not see the expiry"
        name = f"renamed by {editor.email}"
        moved = _update(editor, seen, name=name, expires_at=expires + DAY_NS)
        assert moved.status_code == 200, moved.text
        cleared = _update(editor, _read(editor, automation["id"]), expires_at=None)
        assert cleared.status_code == 200, cleared.text
        stored = _read(owner, automation["id"])
        assert stored["name"] == name, "the shared edit was not saved at all"
        assert stored["expires_at"] == expires, (
            f"an edit by someone it is shared with changed the owner's expiry to "
            f"{_when(stored['expires_at'])}"
        )

    assert _read(reader, automation["id"])["expires_at"] == expires
    refused = _update(reader, _read(reader, automation["id"]), expires_at=None)
    assert refused.status_code in (403, 404), f"a reader saved an edit: {refused.status_code}"

    later = expires + 2 * DAY_NS
    changed = _update(owner, _read(owner, automation["id"]), expires_at=later)
    assert changed.status_code == 200, changed.text
    assert _read(owner, automation["id"])["expires_at"] == later


# --- the model's tools -----------------------------------------------------------------------


def _manage(
    owner: Actor, upstream, method: str, automation: dict, automation_id: str | None = None
) -> dict:
    arguments: dict = {"method": method, "automation": automation}
    if automation_id is not None:
        arguments["id"] = automation_id
    with owner.client() as client:
        raw = run_tool(client, upstream, "manage_automation", arguments)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as err:
        raise AssertionError(f"manage_automation({method}) returned non-JSON: {raw!r}") from err


@pytest.mark.parametrize(
    "asked, offset",
    [("8h", dt.timedelta(hours=8)), ("in 2 hours", dt.timedelta(hours=2)), ("rfc", None)],
    ids=["8h", "in 2 hours", "RFC 3339"],
)
def test_the_model_creates_an_automation_with_an_expiry(asked, offset, owner, upstream):
    when = (dt.datetime.now(dt.timezone(dt.timedelta(hours=2))) + dt.timedelta(days=2)).replace(
        microsecond=0
    )
    if offset is None:
        asked, expected = when.isoformat(), int(when.timestamp()) * SECOND_NS
    else:
        expected = _now_ns() + int(offset.total_seconds()) * SECOND_NS
    arguments = auto.create_tool_arguments("stock check", "check the stock", expires_at=asked)

    result = _manage(owner, upstream, "create", arguments)

    assert result.get("status") == "success", f"the model's create failed: {result}"
    stored = _read(owner, result["id"])["expires_at"]
    assert stored is not None and abs(stored - expected) <= MINUTE_NS, (
        f"asking for an expiry of {asked!r} stored {_when(stored)}, not about {_when(expected)}"
    )


@pytest.mark.parametrize(
    "asked, error",
    [
        ("whenever it feels right", "Invalid expires_at"),
        ("2001-01-01T00:00:00Z", "Invalid expires_at"),
        ("in 2 hours", BEFORE_FIRST_RUN),
    ],
    ids=["unreadable", "in the past", "before the first run"],
)
def test_the_model_gets_a_refused_expiry_back_and_nothing_is_made(asked, error, owner, upstream):
    arguments = auto.create_tool_arguments(
        "stock check", "check the stock", auto.FUTURE_DAILY, expires_at=asked
    )

    result = _manage(owner, upstream, "create", arguments)

    assert error in result.get("error", ""), f"an expiry of {asked!r} gave the model {result}"
    assert _ids(owner) == set(), f"the refused automation was created: {_ids(owner)}"


def test_the_model_changes_keeps_and_removes_the_expiry(owner, upstream):
    automation = _create(owner, rrule=_tomorrow_at_nine())
    asked_at = _now_ns()

    set_result = _manage(
        owner, upstream, "update", {"expires_at": "in 2 days"}, automation_id=automation["id"]
    )
    stored = _read(owner, automation["id"])["expires_at"]
    assert stored is not None and abs(stored - (asked_at + 2 * DAY_NS)) <= MINUTE_NS, (
        f"asking for an expiry in 2 days stored {_when(stored)}: {set_result}"
    )
    assert set_result.get("expires_at") == stored, f"the model was told {set_result}"

    renamed = _manage(owner, upstream, "update", {"name": "Stock"}, automation_id=automation["id"])
    kept = _read(owner, automation["id"])
    assert (kept["name"], kept["expires_at"]) == ("Stock", stored), (
        f"renaming without an expiry changed it to {_when(kept['expires_at'])}: {renamed}"
    )

    removed = _manage(owner, upstream, "update", {"expires_at": ""}, automation_id=automation["id"])
    assert _read(owner, automation["id"])["expires_at"] is None, (
        f"an empty expiry did not remove it: {removed}"
    )

    refused = _manage(
        owner,
        upstream,
        "update",
        {"expires_at": "2001-01-01T00:00:00Z"},
        automation_id=automation["id"],
    )
    assert "error" in refused, f"the model saved an expiry in the past: {refused}"
    assert _read(owner, automation["id"])["expires_at"] is None
