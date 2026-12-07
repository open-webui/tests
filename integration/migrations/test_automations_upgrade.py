"""Journey: automations made on the last release keep working after the upgrade.

v0.13.5 stores an automation's `data` flat (`prompt`, `model_id`, `rrule`, `webhook`, `machine`,
`target`). Since dev 00bc5c3dc it is a list of triggers and one action, and migration
`68fed817af47` rewrites every stored automation. The v0.13.5 data sets hold automations made
through that release's API (`scripts/seed_upgrade_data.py`): one on a schedule with a webhook,
filed into a folder and continuing one chat; one behind a webhook only; one with neither; one
posting into a channel; and a paused one of the admin's on a machine. They were run by hand and
by webhook before the upgrade.

After the upgrade each one reads as its owner set it: the same schedule and next runs, the same
webhook URL with its Allow GET, the same instructions, model, folder, channel, machine and
switch, and its run history. The old webhook URLs still start runs with the text they are sent,
the ongoing chat goes on in the chat the old runs used, Run now works on the one without a
trigger, an edit keeps the URL, and the Calendar lists the scheduled ones and nothing else.
Since dev 55521ccd2 (migration `7a0951ce0fe5`) an automation can expire: the upgraded ones never
expire, and the owner can give one an expiry.

Discriminates: passes on dev eba8cf55a. In a backend copy of affe67b7d whose migration
`68fed817af47` skips the webhook, every webhook test fails (the trigger is gone and the old URL
answers 404); with the schedule dropped the trigger and Calendar tests fail; with the target dropped
the ongoing-chat test fails (the run starts a new chat). On dev affe67b7d, before `7a0951ce0fe5`,
the expiry checks fail (no expiry is read or stored).
"""

from __future__ import annotations

import time
import uuid
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.calendar_api import DAY_NS, MINUTE_NS, events_between
from harness.upgraded_release import Upgraded, data_set_params, upgraded_release

pytestmark = [
    pytest.mark.journey,
    pytest.mark.slow,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.backend_invariant,
]

SCHEDULED_TASKS = "__scheduled_tasks__"
RUN_WAIT = 30.0
# what the manifest records of each run
RUN_FIELDS = ("id", "chat_id", "status", "created_at")


@pytest.fixture(scope="module", params=data_set_params(having="automations"))
def upgraded(request, tmp_path_factory) -> Iterator[Upgraded]:
    name = request.param
    with upgraded_release(name, tmp_path_factory.mktemp(name)) as release:
        yield release


def _seeded(upgraded: Upgraded, key: str) -> dict:
    return upgraded.manifest["automations"][key]


def _read(upgraded: Upgraded, seeded: dict) -> dict:
    found = upgraded.get(seeded["owner"], f"/api/v1/automations/{seeded['id']}")
    assert found.status_code == 200, f"{seeded['name']} is gone after the upgrade: {found.text}"
    return found.json()


def _runs(upgraded: Upgraded, seeded: dict) -> list[dict]:
    listed = upgraded.get(seeded["owner"], f"/api/v1/automations/{seeded['id']}/runs")
    assert listed.status_code == 200, listed.text
    return listed.json()


def _wait_for_runs(upgraded: Upgraded, seeded: dict, count: int) -> list[dict]:
    deadline = time.monotonic() + RUN_WAIT
    while time.monotonic() < deadline:
        runs = _runs(upgraded, seeded)
        if len(runs) >= count:
            return runs
        time.sleep(0.2)
    raise AssertionError(f"{seeded['name']} never recorded run {count}: {_runs(upgraded, seeded)}")


def _hook_url(upgraded: Upgraded, seeded: dict) -> str:
    token = seeded["data"]["webhook"]["token"]
    return f"{upgraded.backend.base_url}/api/v1/automations/hooks/{seeded['id']}/{token}"


def _asked(upgraded: Upgraded, who: str, chat_id: str) -> list[str]:
    chat = upgraded.get(who, f"/api/v1/chats/{chat_id}")
    assert chat.status_code == 200, chat.text
    messages = sorted(
        chat.json()["chat"]["history"]["messages"].values(), key=lambda m: m["timestamp"]
    )
    return [message["content"] for message in messages if message["role"] == "user"]


def _expected_triggers(old: dict) -> list[dict]:
    triggers = [{"type": "schedule", "rrule": old["rrule"]}] if old.get("rrule") else []
    if old.get("webhook"):
        triggers.append({"type": "webhook", **old["webhook"]})
    return triggers


def test_every_automation_reads_as_its_owner_set_it(upgraded):
    seeded_all = upgraded.manifest["automations"]
    assert seeded_all, "the data set holds no automations"
    for key, seeded in seeded_all.items():
        old = seeded["data"]
        now = _read(upgraded, seeded)
        action = now["data"]["action"]
        triggers = sorted(now["data"]["triggers"], key=lambda trigger: trigger["type"])

        assert triggers == _expected_triggers(old), f"{key}: the triggers read {triggers}"
        assert action["type"] == "prompt", f"{key}: {action}"
        assert (action["prompt"], action["model_id"]) == (old["prompt"], old["model_id"]), key
        assert action.get("machine") == old.get("machine"), (
            f"{key}: machine {action.get('machine')}"
        )
        assert action.get("target") == old.get("target"), f"{key}: target {action.get('target')}"
        assert (now["name"], now["folder_id"], now["is_active"]) == (
            seeded["name"],
            seeded["folder_id"],
            seeded["is_active"],
        ), key
        assert now["next_run_at"] == seeded["next_run_at"], (
            f"{key}: the next run moved from {seeded['next_run_at']} to {now['next_run_at']}"
        )
        assert now["next_runs"] == seeded["next_runs"], f"{key}: next runs {now['next_runs']}"
        assert now["expires_at"] is None, f"{key}: an old automation expires {now['expires_at']}"

        kept = [{field: run[field] for field in RUN_FIELDS} for run in _runs(upgraded, seeded)]
        assert kept == seeded["runs"], f"{key}: the run history reads {kept}"


def test_an_old_webhook_url_still_starts_a_run_with_the_text_it_sends(upgraded):
    seeded = _seeded(upgraded, "hook")
    prompt = seeded["data"]["prompt"].replace("{{version | text:required}}", "2.0.0")
    upgraded.provider.queue(reply.text("Notes written.", match=reply.answering(prompt)))

    called = httpx.post(_hook_url(upgraded, seeded), json={"version": "2.0.0"}, timeout=60)
    refused = httpx.post(_hook_url(upgraded, seeded), json={}, timeout=60)

    assert called.status_code == 202, f"the old URL answered {called.status_code}: {called.text}"
    assert refused.status_code == 400, f"a call without the required text answered {refused.text}"
    runs = _wait_for_runs(upgraded, seeded, len(seeded["runs"]) + 1)
    assert runs[0]["status"] == "success", runs[0]
    assert _asked(upgraded, seeded["owner"], runs[0]["chat_id"]) == [prompt]


def test_the_ongoing_chat_goes_on_and_allow_get_still_holds(upgraded):
    seeded = _seeded(upgraded, "digest")
    ongoing = seeded["data"]["target"]["chat_id"]
    assert ongoing, "the seeded digest has no ongoing chat"
    template = seeded["data"]["prompt"]
    before = [template.replace("{{message}}", alert) for alert in seeded["asked"]]
    assert _asked(upgraded, seeded["owner"], ongoing) == before
    prompt = template.replace("{{message}}", f"fan noise on db-{uuid.uuid4().hex[:4]}")
    upgraded.provider.queue(reply.text("Noted.", match=reply.answering(prompt)))

    opened = httpx.get(
        _hook_url(upgraded, seeded),
        params={"message": prompt.split(": ", 1)[1]},
        timeout=60,
    )

    assert opened.status_code == 202, f"GET on the digest's old URL answered {opened.status_code}"
    runs = _wait_for_runs(upgraded, seeded, len(seeded["runs"]) + 1)
    assert runs[0]["status"] == "success", runs[0]
    assert runs[0]["chat_id"] == ongoing, "the run after the upgrade started a new chat"
    assert _asked(upgraded, seeded["owner"], ongoing) == [*before, prompt]


def test_run_now_runs_the_automation_without_a_trigger(upgraded):
    seeded = _seeded(upgraded, "manual")
    prompt = seeded["data"]["prompt"]
    upgraded.provider.queue(reply.text("Lamp is fine.", match=reply.answering(prompt)))
    with upgraded.client(seeded["owner"]) as client:
        started = client.post(f"/api/v1/automations/{seeded['id']}/run")
    assert started.status_code == 200, started.text
    runs = _wait_for_runs(upgraded, seeded, len(seeded["runs"]) + 1)
    assert runs[0]["status"] == "success", runs[0]
    assert _asked(upgraded, seeded["owner"], runs[0]["chat_id"]) == [prompt]


def test_saving_an_upgraded_automation_keeps_its_webhook_url(upgraded):
    seeded = _seeded(upgraded, "digest")
    now = _read(upgraded, seeded)
    body = {
        "name": now["name"],
        "folder_id": now["folder_id"],
        "is_active": now["is_active"],
        "data": now["data"],
    }
    with upgraded.client(seeded["owner"]) as client:
        saved = client.post(f"/api/v1/automations/{seeded['id']}/update", json=body)
    assert saved.status_code == 200, saved.text
    hooks = [t for t in _read(upgraded, seeded)["data"]["triggers"] if t["type"] == "webhook"]
    assert [hook["token"] for hook in hooks] == [seeded["data"]["webhook"]["token"]], (
        "saving the upgraded automation changed its webhook URL"
    )
    assert _read(upgraded, seeded)["next_run_at"] == seeded["next_run_at"]


def test_an_upgraded_automation_takes_an_expiry(upgraded):
    seeded = _seeded(upgraded, "manual")
    now = _read(upgraded, seeded)
    expires = time.time_ns() + 30 * DAY_NS
    body = {
        "name": now["name"],
        "folder_id": now["folder_id"],
        "is_active": now["is_active"],
        "data": now["data"],
        "expires_at": expires,
    }
    with upgraded.client(seeded["owner"]) as client:
        saved = client.post(f"/api/v1/automations/{seeded['id']}/update", json=body)
    assert saved.status_code == 200, saved.text
    assert _read(upgraded, seeded)["expires_at"] == expires, "the expiry was not saved"


def test_the_calendar_lists_the_upgraded_schedules_and_nothing_else(upgraded):
    alice = [
        seeded for seeded in upgraded.manifest["automations"].values() if seeded["owner"] == "alice"
    ]
    scheduled = [seeded for seeded in alice if seeded["data"].get("rrule") and seeded["is_active"]]
    assert scheduled, "the data set holds no scheduled automation of alice's"
    start = min(seeded["next_run_at"] for seeded in scheduled) - MINUTE_NS
    end = max(seeded["next_run_at"] for seeded in scheduled) + MINUTE_NS
    with upgraded.client("alice") as client:
        listed = events_between(client, start, end)
    tasks = [event for event in listed if event["calendar_id"] == SCHEDULED_TASKS]
    shown = {(event["meta"]["automation_id"], event["title"], event["start_at"]) for event in tasks}

    expected = {(seeded["id"], seeded["name"], seeded["next_run_at"]) for seeded in scheduled}
    assert expected <= shown, f"the Calendar misses {expected - shown}"
    unscheduled = {seeded["id"] for seeded in alice if not seeded["data"].get("rrule")}
    assert unscheduled, "the data set holds no automation without a schedule"
    listed_ids = {event["meta"]["automation_id"] for event in tasks}
    assert not unscheduled & listed_ids, "an automation without a schedule is on the Calendar"
