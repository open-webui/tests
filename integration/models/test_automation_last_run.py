"""Journey: a run started with Run now is recorded with its status and counts as the last run.

`POST /api/v1/automations/{id}/run` starts a run in the background. Its record in
`GET /api/v1/automations/{id}/runs` says `success` and names the chat it made, or `error` with
the reason when the automation's model no longer exists, still naming the chat it started (since
dev de446952c a failed run keeps its chat).

A run that posts into a channel is recorded once the model's answer is finished: a success when
the answer is posted, an error with the reason when the model call is refused or cut off partway
(508d273a5, PR #35376; before it the run was recorded as a success as soon as it started).
A run's tools ask for approval the way they do when the owner chats: the continued chat's own
Tool Permissions, else the owner's default. Nobody is there to approve, so a call that needs
approval never runs, the reply is closed with the call rejected and the run fails with
"<tool> needed approval, and nobody was there to give it." (406fe308c; before it the tool ran).

Bug, open-webui/open-webui#31580, fixed by PR #31583: the automation's `last_run_at` ("Last
execution time" in the database reference) was only written when the scheduler claimed a due
automation, so after a Run now run the automation and its list entry still said it never ran, and
the automations page showed "Last run Never" above the run it listed.
`test_a_run_now_run_sets_the_last_run_time` pins it; the browser twin is in
e2e/models/test_automation_runs.py.

`test_a_run_is_recorded_as_a_success_with_its_chat` is red on dev 62f70a844: since de73bb830 a chat
request whose reply message is already stored in the chat, the way automations, sub-agents and
timers prepare their reply, is refused with 409 and the reply is never written
(open-webui/open-webui#32066, fixed by 641c82df1).

Discriminates: passes on dev a5bc78300; the last run test fails on dev 176d31d1d, before PR #31583.
In a backend copy recording every run as `success` the failed run test goes red, and recording a
success without its chat turns the success test red. On dev affe67b7d, before 508d273a5 and
406fe308c, the three channel tests are red (the run is listed as a success before the answer ends
and after it fails) and both approval tests are red (the tool runs and the run succeeds); all pass
on dev eba8cf55a.
"""

from __future__ import annotations

import dataclasses
import threading
import time
import uuid

import httpx
import pytest

from harness import automations
from harness import upstream as reply
from harness.backends import wait_until
from harness.channel_quotes import enable_channels
from harness.tool_calls import without_hidden_calls
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SCHEDULE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"
RUN_WAIT = 30.0


@pytest.fixture
def scheduler(make_user):
    """A fresh admin, whose automations are deleted afterwards so none runs on its own later."""
    account = make_user(role="admin")
    yield account
    with account.client() as client:
        for automation in client.get("/api/v1/automations/list").json().get("items", []):
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def _create(
    client: httpx.Client, model_id: str = MOCK_MODEL_ID, target: dict | None = None
) -> dict:
    created = client.post(
        "/api/v1/automations/create",
        json=automations.form(
            f"Summarise the day, batch {uuid.uuid4().hex[:6]}.",
            name=f"digest {uuid.uuid4().hex[:6]}",
            model_id=model_id,
            rrule=SCHEDULE,
            target=target,
        ),
    )
    assert created.status_code == 200, created.text
    return created.json()


def _runs(client: httpx.Client, automation_id: str) -> list[dict]:
    listed = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert listed.status_code == 200, listed.text
    return listed.json()


def _wait_for_run(client: httpx.Client, automation_id: str) -> dict:
    deadline = time.monotonic() + RUN_WAIT
    while time.monotonic() < deadline:
        runs = _runs(client, automation_id)
        if runs:
            return runs[0]
        time.sleep(0.2)
    raise AssertionError(f"no run was recorded within {RUN_WAIT}s")


def _run_and_wait(client: httpx.Client, automation_id: str) -> dict:
    started = client.post(f"/api/v1/automations/{automation_id}/run")
    assert started.status_code == 200, started.text
    return _wait_for_run(client, automation_id)


def test_a_run_is_recorded_as_a_success_with_its_chat(scheduler, upstream):
    with scheduler.client() as client:
        automation = _create(client)
        prompt = automations.action_of(automation)["prompt"]
        upstream.queue(reply.text("All quiet.", match=reply.answering(prompt)))
        run = _run_and_wait(client, automation["id"])
        chat = client.get(f"/api/v1/chats/{run['chat_id']}")

    assert run["status"] == "success", run
    assert run["error"] is None
    assert chat.status_code == 200, chat.text


def test_a_run_whose_model_is_gone_is_recorded_as_an_error(scheduler):
    with scheduler.client() as client:
        automation = _create(client, model_id=f"retired-{uuid.uuid4().hex[:6]}")
        prompt = automations.action_of(automation)["prompt"]
        run = _run_and_wait(client, automation["id"])
        chat = client.get(f"/api/v1/chats/{run['chat_id']}")

    assert run["status"] == "error", run
    assert "Model not found" in run["error"]
    assert chat.status_code == 200, chat.text
    asked = [
        message["content"]
        for message in chat.json()["chat"]["history"]["messages"].values()
        if message["role"] == "user"
    ]
    assert asked == [prompt], f"the failed run's chat does not hold its prompt: {asked}"


def test_a_run_now_run_sets_the_last_run_time(scheduler, upstream):
    with scheduler.client() as client:
        automation = _create(client)
        assert automation["last_run_at"] is None
        prompt = automations.action_of(automation)["prompt"]
        upstream.queue(reply.text("All quiet.", match=reply.answering(prompt)))
        run = _run_and_wait(client, automation["id"])
        stored_resp = client.get(f"/api/v1/automations/{automation['id']}")
        assert stored_resp.status_code == 200, stored_resp.text
        stored = stored_resp.json()
        listed_resp = client.get("/api/v1/automations/list")
        assert listed_resp.status_code == 200, listed_resp.text
        listed = listed_resp.json()["items"]

    listed_entry = next(item for item in listed if item["id"] == automation["id"])
    assert stored["last_run_at"] is not None and listed_entry["last_run_at"] is not None, (
        f"a {run['status']} run was recorded but the automation says it never ran "
        "(open-webui/open-webui#31580)"
    )


# --- channel runs ---------------------------------------------------------------------------------


@pytest.fixture
def channel_of(admin, preserve, scheduler):
    """A channel the scheduler owns, with channels switched on."""
    preserve("admin_config")
    enable_channels(admin)
    with scheduler.client() as client:
        created = client.post(
            "/api/v1/channels/create", json={"name": f"digest-{uuid.uuid4().hex[:8]}"}
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _channel_target(channel_id: str) -> dict:
    return {"type": "channel", "channel_id": channel_id, "reply_in_thread": False}


def _channel_messages(client: httpx.Client, channel_id: str) -> list[str]:
    listed = client.get(f"/api/v1/channels/{channel_id}/messages")
    assert listed.status_code == 200, listed.text
    return [message.get("content") or "" for message in listed.json()]


def test_a_channel_run_is_recorded_as_a_success_only_once_the_answer_is_posted(
    scheduler, channel_of, upstream
):
    release = threading.Event()
    with scheduler.client() as client:
        automation = _create(client, target=_channel_target(channel_of))
        prompt = automations.action_of(automation)["prompt"]
        upstream.queue(
            reply.text(
                ["Nothing new ", "in the channel today."],
                hold=release,
                hold_after=1,
                match=reply.answering(prompt),
            )
        )
        try:
            started = client.post(f"/api/v1/automations/{automation['id']}/run")
            assert started.status_code == 200, started.text
            assert wait_until(
                lambda: any(reply.answering(prompt)(sent) for sent in upstream.chat_requests()),
                RUN_WAIT,
            ), "the run never asked the model"
            # the answer is half written; a run recorded now would not know how it ends
            time.sleep(1)
            early = _runs(client, automation["id"])
        finally:
            release.set()
        assert early == [], f"the run was recorded before its answer was finished: {early}"

        run = _wait_for_run(client, automation["id"])
        posted = _channel_messages(client, channel_of)

    assert run["status"] == "success" and run["error"] is None, run
    assert run["chat_id"] == f"channel:{channel_of}", run
    assert "Nothing new in the channel today." in posted, posted


@pytest.mark.parametrize(
    "failure",
    [
        reply.error(500, "the provider is down"),
        reply.text(["The first half ", "and never the rest"], hang_up_after=1),
    ],
    ids=["refused", "cut-off"],
)
def test_a_channel_run_whose_model_call_fails_is_recorded_as_an_error(
    scheduler, channel_of, upstream, failure
):
    with scheduler.client() as client:
        automation = _create(client, target=_channel_target(channel_of))
        prompt = automations.action_of(automation)["prompt"]
        upstream.queue(dataclasses.replace(failure, match=reply.answering(prompt)))
        run = _run_and_wait(client, automation["id"])
        posted = _channel_messages(client, channel_of)

    assert run["status"] == "error", (
        f"a channel run whose model call failed is listed as {run['status']}: {run}"
    )
    assert run["error"], f"the failed channel run gives no reason: {run}"
    assert any(prompt in text for text in posted), f"the run did not post its prompt: {posted}"
    if failure.status == 500:
        assert "the provider is down" in run["error"], run["error"]
        assert any("the provider is down" in text for text in posted), (
            f"the channel does not show why the answer failed: {posted}"
        )


# --- tool approval -----------------------------------------------------------------------------

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
NEEDED_APPROVAL = "needed approval, and nobody was there to give it"


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current_resp = client.get(CHAT_CONFIG[0])
        assert current_resp.status_code == 200, current_resp.text
        saved = client.post(
            CHAT_CONFIG[1], json={**current_resp.json(), "ENABLE_TOOL_PERMISSIONS": True}
        )
    assert saved.status_code == 200, saved.text


def _set_default_approval(client: httpx.Client, mode: str) -> None:
    """Pick the account's default Tool Permissions, as the chat's menu saves it."""
    settings_resp = client.get("/api/v1/users/user/settings")
    assert settings_resp.status_code == 200, settings_resp.text
    settings = settings_resp.json() or {}
    ui = settings.get("ui") or {}
    ui["params"] = {**(ui.get("params") or {}), "tool_approval_mode": mode}
    saved = client.post("/api/v1/users/user/settings/update", json={**settings, "ui": ui})
    assert saved.status_code == 200, saved.text


def _timestamp_call(prompt: str, call_id: str) -> reply.Reply:
    return reply.tool_call(
        "get_current_timestamp", {}, call_id=call_id, match=reply.answering(prompt)
    )


def _tool_results_sent(upstream, call_id: str) -> list[dict]:
    return [
        entry
        for request in upstream.chat_requests()
        for entry in reply.conversation(request)
        if entry["role"] == "tool" and entry.get("tool_call_id") == call_id
    ]


def _reply_of(client: httpx.Client, chat_id: str) -> dict:
    chat = client.get(f"/api/v1/chats/{chat_id}")
    assert chat.status_code == 200, chat.text
    history = chat.json()["chat"]["history"]
    return history["messages"][history["currentId"]]


def test_a_run_whose_tool_needs_approval_fails_without_running_the_tool(
    scheduler, tool_approval_on, upstream
):
    call_id = f"call_{uuid.uuid4().hex[:8]}"
    with scheduler.client() as client:
        _set_default_approval(client, "ask")
        automation = _create(client)
        prompt = automations.action_of(automation)["prompt"]
        upstream.queue(
            _timestamp_call(prompt, call_id),
            reply.text("It is nine.", match=reply.mentioning(prompt)),
        )
        run = _run_and_wait(client, automation["id"])
        answer = _reply_of(client, run["chat_id"])

    assert run["status"] == "error", (
        f"a run whose tool waited for an approval nobody can give is listed as {run['status']}"
    )
    assert NEEDED_APPROVAL in (run["error"] or ""), run["error"]
    assert "get_current_timestamp" in run["error"], run["error"]
    assert _tool_results_sent(upstream, call_id) == [], "the tool ran without the approval"
    shown = without_hidden_calls(answer.get("output") or [])
    calls = [item for item in shown if item.get("type") == "function_call"]
    assert [call.get("status") for call in calls] == ["rejected"], (
        f"the run's chat does not show the call as rejected: {calls}"
    )
    assert answer.get("done") is True, "the run's chat is left waiting for an approval"
    assert NEEDED_APPROVAL in ((answer.get("error") or {}).get("content") or ""), answer


def test_a_run_follows_the_approval_mode_of_the_chat_it_continues(
    scheduler, tool_approval_on, upstream
):
    first_call, second_call = (f"call_{uuid.uuid4().hex[:8]}" for _ in range(2))
    with scheduler.client() as client:
        _set_default_approval(client, "full")
        automation = _create(client, target={"type": "chat", "new_chat": False})
        prompt = automations.action_of(automation)["prompt"]

        # Full access: the tool runs and its result goes back to the model
        upstream.queue(
            _timestamp_call(prompt, first_call),
            reply.text("It is nine.", match=reply.mentioning(prompt)),
        )
        first = _run_and_wait(client, automation["id"])
        assert first["status"] == "success", first
        assert len(_tool_results_sent(upstream, first_call)) == 1, "the approved tool never ran"

        # the chat the runs continue is switched to Ask for approval; the default stays Full
        switched = client.patch(
            f"/api/v1/chats/{first['chat_id']}/params", json={"tool_approval_mode": "ask"}
        )
        assert switched.status_code == 200, switched.text
        upstream.queue(
            _timestamp_call(prompt, second_call),
            reply.text("It is ten.", match=reply.mentioning(prompt)),
        )
        started = client.post(f"/api/v1/automations/{automation['id']}/run")
        assert started.status_code == 200, started.text
        assert wait_until(
            lambda: len(_runs(client, automation["id"])) == 2,
            RUN_WAIT,
        ), "the second run was never recorded"
        second = _runs(client, automation["id"])[0]

    assert second["chat_id"] == first["chat_id"], (first, second)
    assert second["status"] == "error" and NEEDED_APPROVAL in (second["error"] or ""), (
        f"a run in a chat set to Ask for approval used the tool unasked: {second}"
    )
    assert _tool_results_sent(upstream, second_call) == [], "the tool ran without the approval"
