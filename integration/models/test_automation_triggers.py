"""Journey: what starts an automation, as the API and the Calendar show it.

Since dev 00bc5c3dc an automation's `data` holds a list of triggers and one action. A schedule
trigger runs it at the times of its rule, a webhook trigger gives it a URL that starts a run, and
an automation with no trigger runs only with Run now. An automation can have several schedules,
a webhook, or a schedule and a webhook together (docs: Automations > Webhooks).

* Each combination is stored as set, listed as set and keeps it through an edit: the next run
  follows the schedules alone, an automation without one has no next run, and Run now starts a
  run whatever the triggers are.
* The webhook URL `/api/v1/automations/hooks/{id}/{token}` starts a run as the owner and answers
  202. Text sent with the call (JSON body, a `variables` object or query parameters) fills the
  `{{name}}` placeholders of the instructions the model gets; a placeholder the call leaves out
  takes its default, blank for an empty `default=` and `v1=` whole for `default=v1=` (they were
  "true" and "v1" before adbc83f923, #36532); a missing required value is a 400 and no run.
  `GET` answers 405 unless Allow GET is on. A wrong token, a regenerated-away token, a paused
  automation (409), the admin's Automation Webhooks switch off and an owner without the Features >
  Automations permission all start nothing. A call does not move the next scheduled run, and
  saving an edit keeps the URL.
* Only the owner sees the token: a reader, a writer and an admin get the webhook without it, a
  writer's edit leaves the webhook as it was, and only the owner regenerates it.
* The Calendar's Scheduled Tasks view lists the next runs of every schedule under the
  automation's name and nothing for an automation without one or a paused one.

Discriminates: passes on dev affe67b7d. In a backend copy, `hide_webhook_token` returning the data
as it is turns the token test red, the webhook route ignoring `is_active` turns the paused test
red, the route passing no variables to the run turns both variables tests red, the calendar
reading only the first schedule turns the calendar test red, and the next run taken from the
first schedule only turns the two-schedule combination red. With adbc83f923 reverted in the
prompt variable parser the webhook text test goes red (the run is given "true" and "v1").
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness import automations as auto
from harness import upstream as reply
from harness.actors import Actor
from harness.calendar_api import DAY_NS, events_between

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

PERMISSIONS = "/api/v1/users/default/permissions"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
SCHEDULED_TASKS = "__scheduled_tasks__"
RUN_WAIT = 30.0
HOURLY = "RRULE:FREQ=HOURLY;BYMINUTE=17"
DAILY = "RRULE:FREQ=DAILY;BYHOUR=6;BYMINUTE=40"


@pytest.fixture
def automations_allowed(admin, preserve):
    """Automations and their webhooks on, and every user holding Features > Automations."""
    preserve("permissions", "admin_config")
    _set_config(admin, ENABLE_AUTOMATIONS=True, ENABLE_AUTOMATION_WEBHOOKS=True)
    _set_automations_permission(admin, True)


@pytest.fixture
def owner(make_user, automations_allowed) -> Actor:
    """A user whose automations are deleted afterwards, so no schedule of theirs runs later."""
    account = make_user()
    yield account
    with account.client() as client:
        listed = client.get("/api/v1/automations/list", params={"view": "mine"})
        for automation in listed.json().get("items", []) if listed.status_code == 200 else []:
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def _set_config(admin: Actor, **values) -> None:
    with admin.client() as client:
        config_resp = client.get(ADMIN_CONFIG)
        assert config_resp.status_code == 200, config_resp.text
        saved = client.post(ADMIN_CONFIG, json={**config_resp.json(), **values})
    assert saved.status_code == 200, saved.text


def _set_automations_permission(admin: Actor, allowed: bool) -> None:
    with admin.client() as client:
        perm_resp = client.get(PERMISSIONS)
        assert perm_resp.status_code == 200, perm_resp.text
        permissions = perm_resp.json()
        permissions["features"]["automations"] = allowed
        saved = client.post(PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text


def _prompt(text: str = "Summarise the day") -> str:
    return f"{text}, batch {uuid.uuid4().hex[:8]}."


def _create(actor: Actor, triggers: list[dict], prompt: str | None = None, **form) -> dict:
    with actor.client() as client:
        return auto.create(client, auto.form(prompt or _prompt(), triggers=triggers, **form))


def _read(actor: Actor, automation_id: str) -> dict:
    with actor.client() as client:
        found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def _update(actor: Actor, automation: dict, triggers: list[dict]) -> httpx.Response:
    body = {
        "name": automation["name"],
        "is_active": automation["is_active"],
        "data": {"triggers": triggers, "action": auto.action_of(automation)},
    }
    with actor.client() as client:
        return client.post(f"/api/v1/automations/{automation['id']}/update", json=body)


def _hook_path(automation: dict, token: str | None = None) -> str:
    token = token or auto.webhook_of(automation)["token"]
    return f"/api/v1/automations/hooks/{automation['id']}/{token}"


def _call_hook(actor: Actor, path: str, method: str = "POST", **options) -> httpx.Response:
    """The call another service makes: no sign-in, only the URL."""
    with httpx.Client(base_url=actor.base_url, timeout=60.0) as client:
        return client.request(method, path, **options)


def _runs(actor: Actor, automation_id: str) -> list[dict]:
    with actor.client() as client:
        listed = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert listed.status_code == 200, listed.text
    return listed.json()


def _wait_for_runs(actor: Actor, automation_id: str, count: int = 1) -> list[dict]:
    deadline = time.monotonic() + RUN_WAIT
    while time.monotonic() < deadline:
        runs = _runs(actor, automation_id)
        if len(runs) >= count and all(run["status"] for run in runs):
            return runs
        time.sleep(0.2)
    raise AssertionError(
        f"{count} run(s) never recorded in {RUN_WAIT}s: {_runs(actor, automation_id)}"
    )


def _asked(actor: Actor, chat_id: str) -> list[str]:
    """The user messages of a run's chat: the instructions the model was given."""
    with actor.client() as client:
        chat = client.get(f"/api/v1/chats/{chat_id}")
    assert chat.status_code == 200, chat.text
    messages = chat.json()["chat"]["history"]["messages"].values()
    return [message["content"] for message in messages if message["role"] == "user"]


def _types(automation: dict) -> list[str]:
    return sorted(trigger["type"] for trigger in automation["data"]["triggers"])


# ---------------------------------------------------------------- trigger combinations


COMBINATIONS = {
    "schedule-only": [auto.schedule(DAILY)],
    "webhook-only": [auto.webhook()],
    "schedule-and-webhook": [auto.schedule(DAILY), auto.webhook(allow_get=True)],
    "two-schedules": [auto.schedule(DAILY), auto.schedule(HOURLY)],
    "none": [],
}


@pytest.mark.parametrize("combination", list(COMBINATIONS))
def test_the_triggers_a_user_sets_are_stored_listed_and_decide_the_next_run(
    owner, upstream, combination
):
    triggers = COMBINATIONS[combination]
    automation = _create(owner, triggers)
    stored = _read(owner, automation["id"])
    with owner.client() as client:
        listed_resp = client.get("/api/v1/automations/list", params={"view": "mine"})
        assert listed_resp.status_code == 200, listed_resp.text
        listed = listed_resp.json()["items"]
    entry = next((item for item in listed if item["id"] == automation["id"]), None)

    expected_rules = [trigger["rrule"] for trigger in triggers if trigger["type"] == "schedule"]
    expected_types = sorted(trigger["type"] for trigger in triggers)
    for seen, where in ((automation, "create"), (stored, "page"), (entry, "list")):
        assert seen is not None, f"the automation is missing from the list: {listed}"
        assert _types(seen) == expected_types, f"{where} shows triggers {seen['data']['triggers']}"
        assert auto.rrules_of(seen) == expected_rules, f"{where} shows {auto.rrules_of(seen)}"
    hook = auto.webhook_of(stored)
    if any(trigger["type"] == "webhook" for trigger in triggers):
        assert hook["token"], f"the owner sees no webhook URL: {hook}"
        assert hook["allow_get"] == (combination == "schedule-and-webhook")

    if expected_rules:
        assert stored["next_run_at"] and stored["next_runs"], stored
        assert stored["next_run_at"] == stored["next_runs"][0]
        assert stored["next_runs"] == sorted(stored["next_runs"])
    else:
        assert stored["next_run_at"] is None and not stored["next_runs"], (
            f"an automation without a schedule has a next run: {stored['next_run_at']}, "
            f"{stored['next_runs']}"
        )

    prompt = auto.action_of(stored)["prompt"]
    upstream.queue(reply.text("Done.", match=reply.answering(prompt)))
    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation['id']}/run")
    assert started.status_code == 200, started.text
    run = _wait_for_runs(owner, automation["id"])[0]
    assert run["status"] == "success", f"Run now on a {combination} automation failed: {run}"
    assert _asked(owner, run["chat_id"]) == [prompt]


def test_triggers_added_and_removed_in_an_edit_stay_as_saved(owner):
    automation = _create(owner, [auto.schedule(DAILY)])
    first_run = automation["next_run_at"]

    added = _update(
        owner, automation, [auto.schedule(DAILY), auto.schedule(HOURLY), auto.webhook()]
    )
    assert added.status_code == 200, added.text
    both = _read(owner, automation["id"])
    assert auto.rrules_of(both) == [DAILY, HOURLY]
    token = auto.webhook_of(both)["token"]
    assert token, both["data"]["triggers"]
    assert both["next_run_at"] <= first_run, (
        "an added hourly schedule did not bring the next run closer"
    )

    saved_again = _update(owner, both, both["data"]["triggers"])
    assert saved_again.status_code == 200, saved_again.text
    assert auto.webhook_of(_read(owner, automation["id"]))["token"] == token, (
        "saving an edit changed the webhook URL"
    )

    webhook_only = _update(owner, both, [auto.webhook()])
    assert webhook_only.status_code == 200, webhook_only.text
    hook_only = _read(owner, automation["id"])
    assert _types(hook_only) == ["webhook"]
    assert hook_only["next_run_at"] is None and not hook_only["next_runs"], hook_only

    cleared = _update(owner, hook_only, [])
    assert cleared.status_code == 200, cleared.text
    manual = _read(owner, automation["id"])
    assert manual["data"]["triggers"] == [] and manual["next_run_at"] is None, manual
    gone = _call_hook(owner, _hook_path(automation, token), json={})
    assert gone.status_code == 404, f"a removed webhook still answers {gone.status_code}"


def test_an_automation_takes_at_most_one_webhook(owner):
    with owner.client() as client:
        refused = client.post(
            "/api/v1/automations/create",
            json=auto.form(_prompt(), triggers=[auto.webhook(), auto.webhook(allow_get=True)]),
        )
    assert refused.status_code == 400, f"two webhooks were stored: {refused.text}"


# ---------------------------------------------------------------- webhooks


def test_a_webhook_call_runs_the_automation_with_the_text_it_sent(owner, upstream):
    prompt = (
        f"Summarise this alert {uuid.uuid4().hex[:8]}: {{{{message}}}} on {{{{host}}}}"
        " [{{note | text:default=}}] {{release | text:default=v1=}}"
    )
    automation = _create(owner, [auto.schedule(DAILY), auto.webhook()], prompt=prompt)
    next_run = automation["next_run_at"]
    path = _hook_path(automation)

    calls = [
        ({"json": {"message": "disk full", "host": "db-1"}}, "disk full on db-1"),
        ({"json": {"variables": {"message": "cpu hot", "host": "web-2"}}}, "cpu hot on web-2"),
        ({"params": {"message": "queue stuck", "host": "mq-3"}}, "queue stuck on mq-3"),
    ]
    expected = []
    for count, (options, filled) in enumerate(calls, start=1):
        # a value the call leaves out takes its default: blank for `default=`, `v1=` kept whole
        text = prompt.replace("{{message}} on {{host}}", filled).replace(
            " [{{note | text:default=}}] {{release | text:default=v1=}}", " [] v1="
        )
        expected.append(text)
        upstream.queue(reply.text("Looked into it.", match=reply.answering(text)))
        answered = _call_hook(owner, path, **options)
        assert answered.status_code == 202, (
            f"{options} answered {answered.status_code}: {answered.text}"
        )
        _wait_for_runs(owner, automation["id"], count)

    runs = _runs(owner, automation["id"])
    assert [run["status"] for run in runs] == ["success"] * len(calls), runs
    asked = sorted(text for run in runs for text in _asked(owner, run["chat_id"]))
    assert asked == sorted(expected), f"the runs were given {asked}"
    sent = [reply.conversation(body)[-1]["content"] for body in upstream.chat_requests()]
    assert all(any(text in str(content) for content in sent) for text in expected), sent

    after = _read(owner, automation["id"])
    assert after["next_run_at"] == next_run, "a webhook call moved the next scheduled run"
    assert after["last_run_at"], "a webhook run does not count as the last run"


def test_a_webhook_refuses_a_call_it_cannot_run_and_starts_nothing(owner):
    prompt = f"Triage {uuid.uuid4().hex[:8]}: {{{{message | text:required}}}}"
    automation = _create(owner, [auto.webhook()], prompt=prompt)
    path = _hook_path(automation)

    missing = _call_hook(owner, path, json={"other": "x"})
    not_json = _call_hook(owner, path, content=b"plain text")
    not_object = _call_hook(owner, path, json=["a", "list"])
    as_get = _call_hook(owner, path, "GET", params={"message": "x"})

    assert missing.status_code == 400, f"a missing required value answered {missing.status_code}"
    assert not_json.status_code == 400 and not_object.status_code == 400, (
        not_json.status_code,
        not_object.status_code,
    )
    assert as_get.status_code == 405, f"GET without Allow GET answered {as_get.status_code}"
    assert _runs(owner, automation["id"]) == [], "a refused webhook call started a run"


def test_allow_get_lets_a_link_start_the_run(owner, upstream):
    prompt = f"Ping {uuid.uuid4().hex[:8]} from {{{{source}}}}"
    automation = _create(owner, [auto.webhook(allow_get=True)], prompt=prompt)
    text = prompt.replace("{{source}}", "status-page")
    upstream.queue(reply.text("Pong.", match=reply.answering(text)))

    opened = _call_hook(owner, _hook_path(automation), "GET", params={"source": "status-page"})

    assert opened.status_code == 202, opened.text
    run = _wait_for_runs(owner, automation["id"])[0]
    assert _asked(owner, run["chat_id"]) == [text]


def test_a_wrong_or_regenerated_away_token_starts_nothing(owner):
    automation = _create(owner, [auto.webhook()])
    old_path = _hook_path(automation)

    wrong = _call_hook(owner, _hook_path(automation, "not-the-token"), json={})
    other_id = _call_hook(owner, old_path.replace(automation["id"], str(uuid.uuid4())), json={})
    assert wrong.status_code == 404 and other_id.status_code == 404, (wrong.text, other_id.text)

    with owner.client() as client:
        regenerated = client.post(f"/api/v1/automations/{automation['id']}/token/regenerate")
    assert regenerated.status_code == 200, regenerated.text
    new_path = _hook_path(regenerated.json())
    assert new_path != old_path, "Regenerate kept the same URL"
    assert _hook_path(_read(owner, automation["id"])) == new_path

    stale = _call_hook(owner, old_path, json={})
    assert stale.status_code == 404, f"the old URL still answers {stale.status_code}"
    assert _runs(owner, automation["id"]) == [], "a refused call started a run"
    fresh = _call_hook(owner, new_path, json={})
    assert fresh.status_code == 202, fresh.text
    _wait_for_runs(owner, automation["id"])


def test_a_paused_automation_does_not_run_from_its_webhook(owner):
    automation = _create(owner, [auto.webhook()])
    path = _hook_path(automation)
    with owner.client() as client:
        paused = client.post(f"/api/v1/automations/{automation['id']}/toggle")
    assert paused.status_code == 200 and paused.json()["is_active"] is False, paused.text

    refused = _call_hook(owner, path, json={})

    assert refused.status_code == 409, (
        f"a paused automation's webhook answered {refused.status_code}"
    )
    assert _runs(owner, automation["id"]) == [], "a paused automation ran from its webhook"
    with owner.client() as client:
        toggled = client.post(f"/api/v1/automations/{automation['id']}/toggle")
        assert toggled.status_code == 200 and toggled.json()["is_active"], toggled.text
    resumed = _call_hook(owner, path, json={})
    assert resumed.status_code == 202, resumed.text
    _wait_for_runs(owner, automation["id"])


def test_only_the_owner_sees_or_regenerates_the_webhook_token(owner, admin, make_user):
    automation = _create(owner, [auto.schedule(DAILY), auto.webhook()])
    token = auto.webhook_of(automation)["token"]
    reader, writer = make_user(), make_user()
    # the share dialog grants a writer read and write
    grants = [
        {"principal_type": "user", "principal_id": account.id, "permission": permission}
        for account, permission in ((reader, "read"), (writer, "read"), (writer, "write"))
    ]
    with admin.client() as client:
        shared = client.post(
            f"/api/v1/automations/{automation['id']}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text

    for viewer, role in ((reader, "reader"), (writer, "writer"), (admin, "admin")):
        with viewer.client() as client:
            page = client.get(f"/api/v1/automations/{automation['id']}")
            listed_resp = client.get("/api/v1/automations/list")
            assert listed_resp.status_code == 200, f"{role}: {listed_resp.text}"
            listed = listed_resp.json()["items"]
            regenerate = client.post(f"/api/v1/automations/{automation['id']}/token/regenerate")
        assert page.status_code == 200, f"{role}: {page.text}"
        views = [(page.json(), "page")]
        # the list holds one's own and the directly shared; the admin opens others' by link
        if viewer is not admin:
            views.append((next(item for item in listed if item["id"] == automation["id"]), "list"))
        for seen, where in views:
            assert token not in str(seen), f"the {role} sees the webhook token on the {where}"
            assert auto.webhook_of(seen) is not None, f"the {role} does not see the webhook"
        assert regenerate.status_code in (403, 404), f"the {role} regenerated: {regenerate.text}"

    seen_by_writer = _read(writer, automation["id"])
    renamed = {
        "name": f"renamed {uuid.uuid4().hex[:6]}",
        "is_active": True,
        "data": {"triggers": [auto.schedule(HOURLY)], "action": auto.action_of(seen_by_writer)},
    }
    with writer.client() as client:
        edited = client.post(f"/api/v1/automations/{automation['id']}/update", json=renamed)
    assert edited.status_code == 200, edited.text
    after = _read(owner, automation["id"])
    assert auto.rrules_of(after) == [HOURLY], "the writer's schedule change was not kept"
    assert auto.webhook_of(after)["token"] == token, (
        f"a writer's edit changed or dropped the owner's webhook: {after['data']['triggers']}"
    )
    called = _call_hook(owner, _hook_path(automation, token), json={})
    assert called.status_code == 202, called.text
    runs = _wait_for_runs(owner, automation["id"])
    assert runs[0]["status"] == "success", runs[0]


def test_the_webhook_permission_gates_creating_and_calling_a_webhook(owner, admin, make_user):
    automation = _create(owner, [auto.webhook()])
    path = _hook_path(automation)

    _set_config(admin, ENABLE_AUTOMATION_WEBHOOKS=False)
    switched_off = _call_hook(owner, path, json={})
    with owner.client() as client:
        refused_create = client.post(
            "/api/v1/automations/create", json=auto.form(_prompt(), triggers=[auto.webhook()])
        )
        allowed_create = client.post(
            "/api/v1/automations/create", json=auto.form(_prompt(), rrule=DAILY)
        )
    _set_config(admin, ENABLE_AUTOMATION_WEBHOOKS=True)
    switched_on = _call_hook(owner, path, json={})

    assert switched_off.status_code == 404, (
        f"with webhooks off the URL answered {switched_off.status_code}"
    )
    assert refused_create.status_code == 403, (
        f"with webhooks off one was created: {refused_create.text}"
    )
    assert allowed_create.status_code == 200, allowed_create.text
    assert switched_on.status_code == 202, f"switched back on, the URL answered {switched_on.text}"
    _wait_for_runs(owner, automation["id"])

    _set_automations_permission(admin, False)
    lost_permission = _call_hook(owner, path, json={})
    with make_user().client() as client:
        never_allowed = client.post(
            "/api/v1/automations/create", json=auto.form(_prompt(), triggers=[auto.webhook()])
        )
    _set_automations_permission(admin, True)

    assert lost_permission.status_code == 404, (
        f"the webhook of an owner without the permission answered {lost_permission.status_code}"
    )
    assert never_allowed.status_code == 403, never_allowed.text
    assert len(_runs(owner, automation["id"])) == 1, "a refused webhook call started a run"

    with admin.client() as client:
        admin_hook = auto.create(
            client, auto.form(_prompt(), triggers=[auto.webhook()], is_active=False)
        )
        client.delete(f"/api/v1/automations/{admin_hook['id']}/delete")
    assert auto.webhook_of(admin_hook)["token"], "an admin could not add a webhook"


# ---------------------------------------------------------------- the calendar


def _scheduled_tasks(actor: Actor, automation_id: str, days: int = 2) -> list[dict]:
    now = time.time_ns()
    with actor.client() as client:
        listed = events_between(client, now, now + days * DAY_NS)
    return [
        event
        for event in listed
        if event["calendar_id"] == SCHEDULED_TASKS
        and (event.get("meta") or {}).get("automation_id") == automation_id
        and not (event.get("meta") or {}).get("run_id")
    ]


def test_the_calendar_shows_every_schedule_and_nothing_for_an_automation_without_one(owner):
    hourly = _create(
        owner, [auto.schedule(HOURLY), auto.webhook()], name=f"hourly {uuid.uuid4().hex[:6]}"
    )
    two = _create(
        owner, [auto.schedule(DAILY), auto.schedule(HOURLY)], name=f"two {uuid.uuid4().hex[:6]}"
    )
    hook_only = _create(owner, [auto.webhook()])
    manual = _create(owner, [])
    paused = _create(owner, [auto.schedule(HOURLY)], is_active=False)

    hourly_events = _scheduled_tasks(owner, hourly["id"])
    assert hourly_events, "a scheduled automation with a webhook is missing from the Calendar"
    assert {event["title"] for event in hourly_events} == {hourly["name"]}
    starts = sorted(event["start_at"] for event in hourly_events)
    assert starts[: len(hourly["next_runs"])] == hourly["next_runs"], (
        f"the Calendar shows {starts[:5]}, the automation's next runs are {hourly['next_runs']}"
    )

    two_events = _scheduled_tasks(owner, two["id"])
    two_starts = {event["start_at"] for event in two_events}
    assert set(two["next_runs"]) <= two_starts, (
        f"the Calendar misses next runs {sorted(set(two['next_runs']) - two_starts)} of the "
        "automation with two schedules"
    )
    assert {event["rrule"] for event in two_events} == {DAILY, HOURLY}

    for silent, kind in ((hook_only, "webhook-only"), (manual, "manual-only"), (paused, "paused")):
        assert _scheduled_tasks(owner, silent["id"]) == [], (
            f"a {kind} automation is on the Calendar"
        )
