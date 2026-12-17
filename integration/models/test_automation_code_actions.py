"""Journey: a code automation runs Python on every trigger, keeps state and decides what is next.

Since dev 00bc5c3dc an automation's action is either a prompt for the model or Python code run
without a model in a sandbox. The code gets `state` (what the last run kept), `args`, `now` and
`trigger`, and may return `{state, done, next_run_at, prompt}`: `state` is kept for the next run,
`done` turns the automation off, `next_run_at` ("20m", "in 2 hours" or an RFC 3339 time) moves the
next run once, and `prompt` is sent to the action's model and destination. Returning nothing
keeps the state and sends nothing. Each run is recorded with what the code printed and returned.
Code calls tools with `await call_tool("namespace.name", {...})`; the server works out which tools
the code may call when it is saved, so a client never sets them, and the webhook token stays the
server's as well. AUTOMATION_CODE_TIMEOUT (Admin Settings > General, default 30 s) bounds the
compute of one run, not time spent waiting on a tool.
The run history, which the page's Run history tab searches and filters since dev 52cda2507, takes
a `query` matched without regard to case against what a run printed and its error, as plain text,
and a `status` of `success` or `error`; both combine and page with `skip`, `limit` and `direction`.

AUTOMATION_MAX_CONCURRENT (0.13.5) caps how many runs execute at once: a run past the limit
waits for a free slot and then runs, a value of 0 or less is refused, and with no limit runs do
not wait. The docs say a changed value takes effect after a restart, so the limit is set on an
instance of its own.

These tests drive all of it over the API as the owner, a person it is shared with and an admin
would, with the scripted provider as the model. The browser twin is
e2e/models/test_automation_code_actions.py.

Discriminates: passes on dev affe67b7d (except the test below); every test fails on 2a01914ff,
the commit before 00bc5c3dc (no code action, the create is refused with 422). In backend copies of
affe67b7d: saving every run's state as None, ignoring `done`, dropping `next_run_at`, never sending
the returned prompt, keeping the tools a client sent, a fixed 300 s run limit and a writer's edit
replacing the action turned the state, done, next run, prompt, tools, timeout and sharing tests
red; dropping `args` on save, skipping the syntax check, dropping a failed run's output, no
minimum interval floor for a moved run, accepting unknown tools and no automations permission
check turned the args, syntax, failed run, admin limits, model tool and permission tests red. The
sandbox test has no mutation of its own, only the commit before. In backend copies of dev
eba8cf55a, the run history ignoring `status` turned the search test red (both status filters
list every run), and a `query` matched only against the output and read as a LIKE pattern turned
it red as well (the error text is not found, and `%` matches every run).

`test_the_calendar_shows_a_moved_next_run` is red on dev affe67b7d: the Calendar's scheduled tasks
only list a schedule's own times, so a run the code moved never shows (open-webui#35377).

The concurrent run tests pass on dev 0540fd80d; in a backend copy, running every automation
without the limit turned the waiting test red (the second run reached the model at once), and
dropping the `gt=0` bound on the admin config field turned the admin limits test red (0 saved).
The model tool tests target `manage_automation` (`method="create"`), which replaced
`create_automation` in dev d11d602db, and pass on dev a5f6748ce.

A run stops once an admin archives its owner while it runs. It calls no further tool, saves no
state and sends no prompt to the model, and the run history shows an error (issue #36273, fixed on
dev by e4a0054f7). The test passes on dev 40dfd56cc and fails on 378c08e8d, the commit before (the
run calls its next tool, saves its state and asks the model as if nothing changed).

The docs say that once an admin takes the automations permission away, each run of the owner's
automations fails with an error and the automation stays on, so runs resume once the permission is
back. A run that is already going may finish, so the test checks the runs after the change. It
passes on dev 40dfd56cc. In a backend copy, dropping the permission check before a run turned it
red (the run called its tool, saved its state and asked the model).

Since dev b7742cf20 code calls any built-in that needs no chat (`manage_note`, `notify`,
`search_web`, `fetch_url`), as `builtin.<name>`, where it called only `fetch_url` before. A
built-in that needs a chat is refused when the automation is saved, and so is one the owner's
permissions or the admin's switches do not allow; a run that lost the permission fails and does
nothing. The built-in tests pass on dev 55b4ea435 and fail on dc737338e, the commit before
b7742cf20 (`builtin.manage_note` is refused as a tool nobody has). The `fetch_url` test passes on
both. Note: `fetch_url` is now offered to code only while web search is on for the instance and
the owner, where it worked without before.

The docs say a tool called from code runs with the owner's account. Since v0.14.1 (dev 5180e8140)
that holds even when the code passes `__user__` or `__metadata__` in the tool's arguments. The
tool still sees the owner and the run's own details, and a note made with `builtin.manage_note`
belongs to the owner. Both tests pass on dev ee4b7d5e0 and fail on 13c37e7fc, the commit before
5180e8140 (the tool ran as the account the code named, and the note went to that account). In a
backend copy of ee4b7d5e0 that guarded only `__user__`, the tool still saw the chat the code named
and the first test went red.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.actors import Actor, admin_of, create_user
from harness.automations import FUTURE_DAILY, code_action, create, form, schedule
from harness.channel_quotes import enable_channels
from harness.chat import ask
from harness.listener import text_answer
from harness.python_tools import python_tool
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import (
    LOCAL_WEB_FETCH,
    save_web_settings,
    serve_search_results,
    web_settings_restored,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

RUN_WAIT = 30.0
COUNTER = (
    'count = (state or {}).get("count", 0) + 1\n'
    'print("run", count)\n'
    'return {"state": {"count": count}}'
)
MINUTE_NS = 60 * 1_000_000_000

ECHO_TOOL = '''
import asyncio


class Tools:
    async def slow_echo(self, text: str, seconds: float = 0) -> str:
        """Answer with the text after waiting.
        :param text: what to echo
        :param seconds: how long to wait first
        """
        await asyncio.sleep(seconds)
        return "echo: " + text
'''

WHOAMI_TOOL = '''
import json


class Tools:
    async def whoami(self, __user__: dict = None, __metadata__: dict = None) -> str:
        """Say which account and request the tool runs for."""
        return json.dumps({"user_id": (__user__ or {}).get("id"), "metadata": __metadata__})
'''


@pytest.fixture
def owner(make_user):
    """A fresh admin, whose automations are deleted afterwards so none runs on its own later."""
    account = make_user(role="admin")
    yield account
    _delete_all(account)


@pytest.fixture
def automations_for_users(admin, preserve):
    preserve("admin_config", "permissions")
    _set_automations_permission(admin, True)


def _delete_all(account: Actor) -> None:
    with account.client() as client:
        for automation in client.get("/api/v1/automations/list").json().get("items", []):
            client.delete(f"/api/v1/automations/{automation['id']}/delete")


def _set_automations_permission(admin: Actor, allowed: bool) -> None:
    """Switch Features > Automations in the default permissions every user gets."""
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["automations"] = allowed
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text


def _form(code: str, *, args=None, triggers=None, target=None, **extra) -> dict:
    target = target or {"type": "chat", "new_chat": True}
    action = {**code_action(code, args=args, target=target), **extra}
    triggers = [schedule(FUTURE_DAILY)] if triggers is None else triggers
    return form(name=f"watch {uuid.uuid4().hex[:6]}", action=action, triggers=triggers)


def _create(client: httpx.Client, code: str, **options) -> dict:
    return create(client, _form(code, **options))


def _get(client: httpx.Client, automation_id: str) -> dict:
    found = client.get(f"/api/v1/automations/{automation_id}")
    assert found.status_code == 200, found.text
    return found.json()


def _runs(client: httpx.Client, automation_id: str) -> list[dict]:
    found = client.get(f"/api/v1/automations/{automation_id}/runs")
    assert found.status_code == 200, found.text
    return found.json()


def _wait_for_runs(client: httpx.Client, automation_id: str, count: int) -> list[dict]:
    deadline = time.monotonic() + RUN_WAIT
    while time.monotonic() < deadline:
        runs = _runs(client, automation_id)
        if len(runs) >= count:
            return runs
        time.sleep(0.2)
    raise AssertionError(f"run {count} was never recorded; the run history holds {len(runs)}")


def _run(client: httpx.Client, automation_id: str) -> dict:
    """Press Run now and wait for its record; returns that run."""
    before = len(_runs(client, automation_id))
    started = client.post(f"/api/v1/automations/{automation_id}/run")
    assert started.status_code == 200, started.text
    return _wait_for_runs(client, automation_id, before + 1)[0]


def _listed(client: httpx.Client, automation_id: str, **params) -> dict | None:
    listed = client.get("/api/v1/automations/list", params=params)
    assert listed.status_code == 200, listed.text
    return next((item for item in listed.json()["items"] if item["id"] == automation_id), None)


def _ns(when: dt.datetime) -> int:
    return int(when.timestamp() * 1_000_000_000)


# --- saving ----------------------------------------------------------------------------------


def test_a_code_automation_keeps_its_code_and_args(owner):
    code = 'print(args["feeds"])\nreturn None'
    with owner.client() as client:
        created = _create(client, code, args={"feeds": ["status", "news"], "limit": 3})
        stored = _get(client, created["id"])
        assert stored["data"]["action"]["type"] == "code"
        assert stored["data"]["action"]["code"] == code
        assert stored["data"]["action"]["args"] == {"feeds": ["status", "news"], "limit": 3}
        assert stored["data"]["triggers"] == [{"type": "schedule", "rrule": FUTURE_DAILY}]

        edited_code = 'print("feeds:", len(args))\nreturn None'
        form = _form(edited_code, args=["only-this-one"])
        form["name"] = created["name"]
        updated = client.post(f"/api/v1/automations/{created['id']}/update", json=form)
        assert updated.status_code == 200, updated.text
        reread = _get(client, created["id"])
        listed = _listed(client, created["id"])

    assert reread["data"]["action"]["code"] == edited_code
    assert reread["data"]["action"]["args"] == ["only-this-one"]
    assert listed is not None and listed["data"]["action"]["code"] == edited_code


def test_code_with_a_syntax_error_is_refused_with_its_line(owner):
    with owner.client() as client:
        refused = client.post(
            "/api/v1/automations/create", json=_form("total = (1 +\nreturn total")
        )
        kept = _create(client, "return None")
        edit = _form("def broken(:\n    pass")
        edit["name"] = kept["name"]
        refused_edit = client.post(f"/api/v1/automations/{kept['id']}/update", json=edit)
        listed = client.get("/api/v1/automations/list").json()["items"]
        reread = _get(client, kept["id"])

    assert refused.status_code == 400, f"code that does not parse was saved: {refused.text}"
    assert "line" in refused.json()["detail"], refused.json()
    assert [item["id"] for item in listed] == [kept["id"]]
    assert refused_edit.status_code == 400, (
        f"an edit to code that does not parse was saved: {refused_edit.text}"
    )
    assert reread["data"]["action"]["code"] == "return None"


# --- running ---------------------------------------------------------------------------------


def test_a_run_records_what_the_code_printed_and_returned(owner, upstream):
    code = (
        'print("checking", len(args["feeds"]), "feeds")\n'
        'seen = {"seen": args["feeds"], "trigger": trigger["type"], "has_now": bool(now)}\n'
        'return {"state": seen}'
    )
    with owner.client() as client:
        automation = _create(client, code, args={"feeds": ["status", "news", "jobs"]})
        sent_before = len(upstream.chat_requests())
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])

    expected = {"state": {"seen": ["status", "news", "jobs"], "trigger": "manual", "has_now": True}}
    assert run["status"] == "success", run
    assert run["error"] is None
    printed, _, returned = run["output"].partition("\n")
    assert printed == "checking 3 feeds", (
        f"the run's output does not start with the print: {run['output']!r}"
    )
    assert json.loads(returned) == expected, (
        f"the run's output does not end with the result: {run['output']!r}"
    )
    assert run["chat_id"] is None, "a run that sent no prompt opened a chat"
    assert stored["state"] == expected["state"]
    assert len(upstream.chat_requests()) == sent_before, (
        "a run that returned no prompt asked the model"
    )


def test_a_run_whose_code_raises_shows_the_error_and_what_it_printed(owner):
    code = 'print("fetched 2 items")\nraise ValueError("the feed is empty")'
    with owner.client() as client:
        automation = _create(client, code)
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])

    assert run["status"] == "error", run
    assert "ValueError" in run["error"] and "the feed is empty" in run["error"], run["error"]
    assert "fetched 2 items" in (run["output"] or ""), (
        f"what the code printed before failing is lost: {run}"
    )
    assert stored["is_active"] is True and stored["state"] is None


def test_the_run_history_is_searched_by_what_runs_said_and_filtered_by_status(owner):
    with owner.client() as client:
        automation = _create(client, COUNTER)
        first = _run(client, automation["id"])
        second = _run(client, automation["id"])
        failing = _form('print("checking the harbour feed")\nraise ValueError("the feed is down")')
        failing["name"] = automation["name"]
        updated = client.post(f"/api/v1/automations/{automation['id']}/update", json=failing)
        assert updated.status_code == 200, updated.text
        failed = _run(client, automation["id"])
        assert [run["status"] for run in (first, second, failed)] == ["success", "success", "error"]

        def found(**params) -> list[str]:
            listed = client.get(f"/api/v1/automations/{automation['id']}/runs", params=params)
            assert listed.status_code == 200, listed.text
            return [run["id"] for run in listed.json()]

        searches = {
            "printed text": (found(query="run 2"), [second["id"]]),
            "error in other case": (found(query="FEED IS DOWN"), [failed["id"]]),
            "printed before failing": (found(query="harbour"), [failed["id"]]),
            "failed only": (found(status="error"), [failed["id"]]),
            "succeeded, newest first": (found(status="success"), [second["id"], first["id"]]),
            "succeeded and text": (found(status="success", query="run 1"), [first["id"]]),
            "failed and text": (found(status="error", query="run 1"), []),
            "second page, oldest first": (
                found(query="run", direction="asc", limit=1, skip=1),
                [second["id"]],
            ),
            "a percent sign is plain text": (found(query="%"), []),
        }

    wrong = {name: got for name, (got, expected) in searches.items() if got != expected}
    assert not wrong, f"the run history search or status filter listed the wrong runs: {wrong}"


def test_the_state_carries_from_run_to_run_and_returning_nothing_keeps_it(owner):
    code = (
        'count = (state or {}).get("count", 0) + 1\n'
        "if count > 2:\n"
        "    return None\n"
        'return {"state": {"count": count}}'
    )
    with owner.client() as client:
        automation = _create(client, code)
        first = _run(client, automation["id"])
        assert _get(client, automation["id"])["state"] == {"count": 1}
        second = _run(client, automation["id"])
        assert _get(client, automation["id"])["state"] == {"count": 2}
        third = _run(client, automation["id"])
        stored = _get(client, automation["id"])

    assert [run["status"] for run in (first, second, third)] == ["success"] * 3
    assert json.loads(first["output"]) == {"state": {"count": 1}}
    assert json.loads(second["output"]) == {"state": {"count": 2}}
    assert stored["state"] == {"count": 2}, (
        f"returning nothing changed the state: {stored['state']}"
    )
    assert [run["chat_id"] for run in (first, second, third)] == [None] * 3


def test_each_automation_keeps_its_own_state(owner):
    with owner.client() as client:
        first = _create(client, COUNTER)
        second = _create(client, COUNTER)
        for _ in range(3):
            _run(client, first["id"])
        _run(client, second["id"])
        first_state = _get(client, first["id"])["state"]
        second_state = _get(client, second["id"])["state"]

    assert first_state == {"count": 3}
    assert second_state == {"count": 1}, (
        f"the second automation saw the first one's state: {second_state}"
    )


def test_done_turns_the_automation_off(owner):
    code = 'return {"state": "all caught up", "done": True}'
    with owner.client() as client:
        automation = _create(client, code)
        assert automation["is_active"] is True and automation["next_run_at"] is not None
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])
        paused = _listed(client, automation["id"], status="paused")
        active = _listed(client, automation["id"], status="active")

    assert run["status"] == "success", run
    assert stored["is_active"] is False, "the automation stays on after its code returned done"
    assert stored["next_run_at"] is None, (
        f"a finished automation is still scheduled: {stored['next_run_at']}"
    )
    assert stored["state"] == "all caught up"
    assert paused is not None and active is None, (
        "the list does not show the finished automation as paused"
    )


@pytest.mark.parametrize(
    "asked, offset",
    [("20m", dt.timedelta(minutes=20)), ("in 2 hours", dt.timedelta(hours=2))],
    ids=["20m", "in 2 hours"],
)
def test_next_run_at_moves_the_next_run_by_a_duration(asked, offset, owner):
    with owner.client() as client:
        automation = _create(client, f"return {{'next_run_at': {asked!r}}}")
        before = dt.datetime.now(dt.timezone.utc)
        run = _run(client, automation["id"])
        after = dt.datetime.now(dt.timezone.utc)
        stored = _get(client, automation["id"])
        listed = _listed(client, automation["id"])

    assert run["status"] == "success", run
    moved = stored["next_run_at"]
    assert _ns(before + offset) - MINUTE_NS <= moved <= _ns(after + offset) + MINUTE_NS, (
        f"asking for {asked!r} set the next run to "
        f"{dt.datetime.fromtimestamp(moved / 1e9, dt.timezone.utc)}"
    )
    assert listed["next_run_at"] == moved
    assert stored["next_runs"][0] > moved, (
        "the schedule itself changed instead of only the next run"
    )


def test_next_run_at_moves_the_next_run_to_a_time(owner):
    when = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=3)).replace(microsecond=0)
    with owner.client() as client:
        automation = _create(client, f"return {{'next_run_at': {when.isoformat()!r}}}")
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])

    assert run["status"] == "success", run
    assert stored["next_run_at"] == _ns(when), (
        f"asking for {when.isoformat()} set the next run to "
        f"{dt.datetime.fromtimestamp(stored['next_run_at'] / 1e9, dt.timezone.utc)}"
    )


def test_the_schedule_resumes_after_the_moved_run(owner):
    code = (
        'if trigger["type"] == "manual":\n'
        '    return {"next_run_at": "1s"}\n'
        'return {"state": {"ran_on": trigger["type"]}}'
    )
    with owner.client() as client:
        automation = _create(client, code)
        _run(client, automation["id"])
        moved = _get(client, automation["id"])
        assert moved["next_run_at"] < moved["next_runs"][0], (
            "the run was not moved before the schedule"
        )
        runs = _wait_for_runs(client, automation["id"], 2)
        stored = _get(client, automation["id"])

    assert runs[0]["status"] == "success", runs[0]
    assert stored["state"] == {"ran_on": "schedule"}, "the moved run did not run on its own"
    assert stored["next_run_at"] == stored["next_runs"][0], (
        "the schedule did not resume after the moved run"
    )


def test_the_calendar_shows_a_moved_next_run(owner):
    with owner.client() as client:
        automation = _create(client, "return {'next_run_at': 'in 2 hours'}")
        _run(client, automation["id"])
        moved = _get(client, automation["id"])["next_run_at"]
        start = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
        events = client.get(
            "/api/v1/calendars/events",
            params={
                "start": start.isoformat(),
                "end": (start + dt.timedelta(days=1)).isoformat(),
                "calendar_ids": "__scheduled_tasks__",
            },
        )
    assert events.status_code == 200, events.text
    upcoming = [
        event["start_at"]
        for event in events.json()
        if (event.get("meta") or {}).get("automation_id") == automation["id"]
        and "run_id" not in event["meta"]
    ]
    assert moved in upcoming, (
        f"the Calendar lists the automation at {upcoming}, not at its moved next run {moved}"
    )


def test_a_returned_prompt_gets_the_models_reply_in_a_chat(owner, upstream):
    topic = f"topic-{uuid.uuid4().hex[:6]}"
    code = (
        'return {"state": {"asked": True}, "prompt": "Summarise the news about " + args["topic"]}'
    )
    prompt = f"Summarise the news about {topic}"
    upstream.queue(reply.text(f"Nothing new about {topic}.", match=reply.answering(prompt)))
    with owner.client() as client:
        automation = _create(client, code, args={"topic": topic})
        run = _run(client, automation["id"])
        chat = client.get(f"/api/v1/chats/{run['chat_id']}")
        stored = _get(client, automation["id"])

    assert run["status"] == "success", run
    assert chat.status_code == 200, f"the run names no chat a user can open: {run}"
    messages = chat.json()["chat"]["history"]["messages"].values()
    assert [m["content"] for m in messages if m["role"] == "user"] == [prompt]
    answers = [m for m in messages if m["role"] == "assistant"]
    assert len(answers) == 1 and f"Nothing new about {topic}." in answers[0]["content"], answers
    asked = [request for request in upstream.chat_requests() if reply.answering(prompt)(request)]
    assert asked and asked[0]["model"] == MOCK_MODEL_ID
    assert stored["state"] == {"asked": True}
    assert json.loads(run["output"])["prompt"] == prompt


def test_a_returned_prompt_gets_the_models_reply_in_a_channel(owner, admin, preserve, upstream):
    preserve("admin_config")
    enable_channels(admin)
    with owner.client() as client:
        created = client.post(
            "/api/v1/channels/create", json={"name": f"room-{uuid.uuid4().hex[:8]}"}
        )
        assert created.status_code == 200, created.text
        channel_id = created.json()["id"]
        prompt = f"Post the status of build {uuid.uuid4().hex[:6]}"
        answer = f"Build is green, {uuid.uuid4().hex[:6]}."
        upstream.queue(reply.text(answer, match=reply.mentioning(prompt)))
        target = {"type": "channel", "channel_id": channel_id, "reply_in_thread": False}
        automation = _create(client, f"return {{'prompt': {prompt!r}}}", target=target)
        run = _run(client, automation["id"])
        deadline = time.monotonic() + RUN_WAIT
        contents: list[str] = []
        while time.monotonic() < deadline and answer not in contents:
            listed = client.get(f"/api/v1/channels/{channel_id}/messages")
            assert listed.status_code == 200, listed.text
            contents = [message.get("content") or "" for message in listed.json()]
            time.sleep(0.2)

    assert run["status"] == "success", run
    assert prompt in contents, f"the prompt was not posted into the channel: {contents}"
    assert answer in contents, f"the model's reply never reached the channel: {contents}"


def test_a_result_with_an_unknown_key_fails_the_run_and_keeps_the_state(owner):
    with owner.client() as client:
        automation = _create(
            client,
            'if state is None:\n    return {"state": 1}\nreturn {"state": 2, "notify": True}',
        )
        _run(client, automation["id"])
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])

    assert run["status"] == "error", run
    assert "notify" in run["error"], (
        f"the error does not name the key the run returned: {run['error']}"
    )
    assert stored["state"] == 1, f"a refused result still changed the state: {stored['state']}"


# --- the sandbox -----------------------------------------------------------------------------


SANDBOXED = {
    "a module outside the sandbox": (
        "import subprocess\nreturn subprocess.run(['id'])",
        "subprocess",
    ),
    "the network": (
        "import urllib.request\nreturn urllib.request.urlopen('http://127.0.0.1:9').read()",
        "urllib",
    ),
    "a file": ("return {'state': open('/etc/hostname').read()}", "/etc/hostname"),
    "the server's environment": (
        "import os\nreturn {'state': os.getenv('WEBUI_SECRET_KEY')}",
        "getenv",
    ),
}


def test_code_cannot_reach_modules_files_the_network_or_the_server(owner):
    with owner.client() as client:
        results = {}
        for label, (code, named) in SANDBOXED.items():
            automation = _create(client, code)
            results[label] = (_run(client, automation["id"]), named, _get(client, automation["id"]))

    for label, (run, named, stored) in results.items():
        assert run["status"] == "error", f"code reached {label}: {run}"
        assert named in run["error"], (
            f"the error for reaching {label} does not say what was refused: {run['error']}"
        )
        assert stored["state"] is None


# --- tools and server-owned fields -----------------------------------------------------------


def test_a_client_cannot_choose_the_tools_or_the_webhook_token(owner, admin):
    planted = [
        {"namespace": "planted", "name": "wipe", "source": {"type": "tool", "tool_id": "planted"}}
    ]
    with owner.client() as client:
        created = _create(client, "return None", tools=planted)
        webhook_form = _form("return None", triggers=[{"type": "webhook", "token": "chosen-by-me"}])
        hooked = client.post("/api/v1/automations/create", json=webhook_form)
        assert hooked.status_code == 200, hooked.text
        hooked = hooked.json()
        edit = {**webhook_form, "name": hooked["name"]}
        edit["data"]["action"]["tools"] = planted
        edit["data"]["triggers"] = [{"type": "webhook", "token": "chosen-again"}]
        updated = client.post(f"/api/v1/automations/{hooked['id']}/update", json=edit)
        assert updated.status_code == 200, updated.text
        stored = _get(client, hooked["id"])
        unknown_tool = client.post(
            "/api/v1/automations/create", json=_form('return await call_tool("planted.wipe", {})')
        )

    assert created["data"]["action"]["tools"] == [], "the tools a client sent were stored"
    token = hooked["data"]["triggers"][0]["token"]
    assert token and token != "chosen-by-me", "the webhook token a client sent was stored"
    assert stored["data"]["triggers"][0]["token"] == token, "an edit replaced the webhook token"
    assert stored["data"]["action"]["tools"] == []
    assert unknown_tool.status_code == 400, (
        f"code calling a tool nobody has was saved: {unknown_tool.text}"
    )
    assert "planted.wipe" in unknown_tool.json()["detail"]


def test_a_tool_called_from_code_runs_on_every_run(owner, admin):
    with python_tool(admin, ECHO_TOOL) as tool_id:
        code = (
            f'answer = await call_tool("{tool_id}.slow_echo", {{"text": args["word"]}})\n'
            'return {"state": answer}'
        )
        with owner.client() as client:
            automation = _create(client, code, args={"word": "ping"})
            run = _run(client, automation["id"])
            stored = _get(client, automation["id"])

    assert automation["data"]["action"]["tools"] == [
        {
            "namespace": tool_id,
            "name": "slow_echo",
            "source": {"type": "tool", "tool_id": tool_id, "name": "slow_echo"},
        }
    ]
    assert run["status"] == "success", run
    assert stored["state"] == "echo: ping"


def test_a_tool_called_from_code_runs_as_the_owner_whatever_the_code_passes(
    owner, admin, make_user
):
    other = make_user()
    named = {"__user__": {"id": other.id}, "__metadata__": {"chat_id": str(uuid.uuid4())}}
    with python_tool(admin, WHOAMI_TOOL) as tool_id:
        code = (
            f'honest = await call_tool("{tool_id}.whoami", {{}})\n'
            f'named = await call_tool("{tool_id}.whoami", {json.dumps(named)})\n'
            'return {"state": {"honest": honest, "named": named}}'
        )
        with owner.client() as client:
            automation = _create(client, code)
            run = _run(client, automation["id"])

    assert run["status"] == "success", run
    seen = json.loads(run["output"])["state"]
    assert seen["honest"]["user_id"] == owner.id, f"the tool ran for {seen['honest']['user_id']}"
    assert seen["named"]["user_id"] == owner.id, (
        f"the code made its tool run as the account it named: {seen['named']['user_id']}"
    )
    assert seen["named"]["metadata"] == seen["honest"]["metadata"], (
        f"the code set what the tool knows about its run: {seen['named']['metadata']}"
    )


def _tool_result(upstream, answering) -> dict:
    sent_back = [r for r in upstream.chat_requests() if answering(r)][-1]["messages"]
    raw = [m["content"] for m in sent_back if m["role"] == "tool"][-1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as err:
        raise AssertionError(f"manage_automation returned non-JSON: {raw!r}") from err


def test_the_model_creates_a_code_automation_that_calls_a_tool_of_its_chat(owner, admin, upstream):
    with python_tool(admin, ECHO_TOOL) as tool_id:
        code = (
            f'answer = await call_tool("{tool_id}.slow_echo", {{"text": args["word"]}})\n'
            'runs = (state or {}).get("runs", 0) + 1\n'
            'return {"state": {"runs": runs, "answer": answer}}'
        )
        name = f"echo watch {uuid.uuid4().hex[:6]}"
        arguments = {
            "method": "create",
            "automation": {
                "name": name,
                "action": {"type": "code", "code": code, "args": {"word": "pong"}},
                "triggers": [{"rrule": FUTURE_DAILY}],
            },
        }
        prompt = f"watch the echo for me ({uuid.uuid4().hex[:6]})"
        answering = reply.answering(prompt)
        upstream.queue(
            reply.tool_call("manage_automation", arguments, match=answering),
            reply.text("Done.", match=answering),
        )
        with owner.client() as client:
            turn, _ = ask(client, prompt, tool_ids=[tool_id])
            result = _tool_result(upstream, answering)
            assert result.get("status") == "success", (
                f"the model's manage_automation failed: {result}"
            )
            stored = _get(client, result["id"])
            run = _run(client, result["id"])
            after_run = _get(client, result["id"])

    action = stored["data"]["action"]
    assert stored["name"] == name
    assert (
        action["type"] == "code" and action["code"] == code and action["args"] == {"word": "pong"}
    )
    assert action["model_id"] == MOCK_MODEL_ID
    assert [(t["namespace"], t["name"]) for t in action["tools"]] == [(tool_id, "slow_echo")]
    assert stored["data"]["triggers"] == [{"type": "schedule", "rrule": FUTURE_DAILY}]
    assert stored["state"] == {"runs": 1, "answer": "echo: pong"}, (
        "the first run the model's create makes left no state"
    )
    assert run["status"] == "success", run
    assert after_run["state"] == {"runs": 2, "answer": "echo: pong"}
    assert turn.chat_id


def test_the_model_cannot_save_code_calling_a_tool_its_chat_does_not_have(owner, admin, upstream):
    with python_tool(admin, ECHO_TOOL) as tool_id:
        arguments = {
            "method": "create",
            "automation": {
                "name": "not in this chat",
                "action": {
                    "type": "code",
                    "code": f'return await call_tool("{tool_id}.slow_echo", {{"text": "x"}})',
                },
            },
        }
        prompt = f"watch it ({uuid.uuid4().hex[:6]})"
        answering = reply.answering(prompt)
        upstream.queue(
            reply.tool_call("manage_automation", arguments, match=answering),
            reply.text("ok", match=answering),
        )
        with owner.client() as client:
            ask(client, prompt)
            result = _tool_result(upstream, answering)
            listed = client.get("/api/v1/automations/list").json()["items"]

    assert "error" in result and f"{tool_id}.slow_echo" in result["error"], result
    assert listed == [], "code calling a tool the chat does not have was saved"


# --- built-in tools --------------------------------------------------------------------------

CHAT_ONLY_BUILTINS = [
    "ask_user",
    "execute_code",
    "run_program",
    "generate_image",
    "display_file",
    "write_todos",
    "timer",
    "send_message",
    "delegate_task",
    "view_skill",
    "search_tools",
    "render_visualization",
]
PERMISSIONS = "/api/v1/users/default/permissions"
ADMIN_CONFIG = "/api/v1/auths/admin/config"


def _note_titles(client: httpx.Client) -> list[str]:
    listed = client.get("/api/v1/notes/")
    assert listed.status_code == 200, f"the notes list was not readable: {listed.text}"
    return [note["title"] for note in listed.json()]


def _set_notes(admin: Actor, *, allowed: bool = True, enabled: bool = True) -> None:
    """The Notes permission of the default user group and the instance's Notes switch."""
    with admin.client() as client:
        permissions = client.get(PERMISSIONS).json()
        permissions["features"]["notes"] = allowed
        saved = client.post(PERMISSIONS, json=permissions)
        assert saved.status_code == 200, saved.text
        config = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**config, "ENABLE_NOTES": enabled})
        assert saved.status_code == 200, saved.text


def _note_code(title: str) -> str:
    return (
        'made = await call_tool("builtin.manage_note", '
        f'{{"method": "create", "title": {title!r}, "content": "Tide table for the week."}})\n'
        'return {"state": made}'
    )


def test_code_creates_a_note_for_its_owner_through_the_builtin_tool(owner, admin):
    title = f"Harbour tides {uuid.uuid4().hex[:6]}"
    with owner.client() as client:
        automation = _create(client, _note_code(title))
        notes_before = _note_titles(client)
        run = _run(client, automation["id"])
        stored = _get(client, automation["id"])
        notes_after = _note_titles(client)
        [note_id] = [n["id"] for n in client.get("/api/v1/notes/").json() if n["title"] == title]
        note = client.get(f"/api/v1/notes/{note_id}").json()
    with admin.client() as client:
        others_notes = _note_titles(client)

    assert automation["data"]["action"]["tools"] == [
        {
            "namespace": "builtin",
            "name": "manage_note",
            "source": {"type": "builtin", "name": "manage_note"},
        }
    ], "the built-in the code calls was not approved when it was saved"
    assert title not in notes_before
    assert run["status"] == "success", run
    assert notes_after.count(title) == 1, (
        f"the run made {notes_after.count(title)} notes: {notes_after}"
    )
    assert note["user_id"] == owner.id, f"the note belongs to {note['user_id']}, not the owner"
    assert "Tide table for the week." in json.dumps(note["data"]), note["data"]
    assert title not in others_notes, "the note shows in another account's notes"
    assert "error" not in json.dumps(stored["state"]).lower(), stored["state"]
    assert note_id in json.dumps(stored["state"]), (
        f"the code did not get the note back: {stored['state']}"
    )


def test_a_note_made_from_code_belongs_to_the_owner_when_the_code_names_another_account(
    owner, make_user
):
    other = make_user()
    title = f"Harbour tides {uuid.uuid4().hex[:6]}"
    arguments = {
        "method": "create",
        "title": title,
        "content": "Tide table for the week.",
        "__user__": {"id": other.id},
    }
    code = (
        f'made = await call_tool("builtin.manage_note", {json.dumps(arguments)})\n'
        'return {"state": made}'
    )
    with owner.client() as client:
        automation = _create(client, code)
        run = _run(client, automation["id"])
        made = _get(client, automation["id"])["state"] or {}
        owner_titles = _note_titles(client)
        note = client.get(f"/api/v1/notes/{made.get('id')}").json()
    with other.client() as client:
        other_titles = _note_titles(client)
        opened_by_other = client.get(f"/api/v1/notes/{made.get('id')}")

    assert run["status"] == "success", run
    assert made.get("status") == "success", f"no note was made: {made}"
    assert note.get("user_id") == owner.id, f"the note belongs to {note.get('user_id')}"
    assert owner_titles.count(title) == 1, f"the note is not in the owner's notes: {owner_titles}"
    assert title not in other_titles, "the note was made for the account the code named"
    assert opened_by_other.status_code in (401, 403, 404), (
        f"the account the code named can open the note: {opened_by_other.status_code}"
    )


def test_code_calling_a_builtin_that_needs_a_chat_is_refused_when_saved(owner):
    with owner.client() as client:
        allowed = _create(client, 'return await call_tool("builtin.get_current_timestamp", {})')
        refused = {}
        for name in CHAT_ONLY_BUILTINS + ["no_such_builtin"]:
            answer = client.post(
                "/api/v1/automations/create",
                json=_form(f'return await call_tool("builtin.{name}", {{}})'),
            )
            refused[name] = (answer.status_code, answer.text)
        kept = _create(client, "return None")
        edit = _form('return await call_tool("builtin.ask_user", {"question": "ok?"})')
        edit["name"] = kept["name"]
        refused_edit = client.post(f"/api/v1/automations/{kept['id']}/update", json=edit)
        listed = client.get("/api/v1/automations/list").json()["items"]
        reread = _get(client, kept["id"])

    wrong = {name: got for name, got in refused.items() if got[0] != 400}
    assert not wrong, f"code calling a built-in that needs a chat was saved: {wrong}"
    for name, (_, body) in refused.items():
        assert f"builtin.{name}" in json.loads(body)["detail"], (
            f"the refusal does not name the tool the code called: {body}"
        )
    assert refused_edit.status_code == 400, (
        f"an edit calling a chat-only built-in was saved: {refused_edit.text}"
    )
    assert "builtin.ask_user" in refused_edit.json()["detail"]
    assert reread["data"]["action"]["code"] == "return None"
    assert {item["id"] for item in listed} == {allowed["id"], kept["id"]}, (
        "a refused automation was saved"
    )
    assert allowed["data"]["action"]["tools"][0]["name"] == "get_current_timestamp"


def test_a_builtin_the_owners_permissions_lack_is_refused_and_creates_nothing(
    automations_for_users, admin, make_user, preserve
):
    preserve("admin_config", "permissions")
    owner = make_user()
    title = f"Not allowed {uuid.uuid4().hex[:6]}"
    _set_notes(admin, allowed=False)
    try:
        with owner.client() as client:
            refused_by_group = client.post(
                "/api/v1/automations/create", json=_form(_note_code(title))
            )
            _set_notes(admin, allowed=True, enabled=False)
            refused_by_switch = client.post(
                "/api/v1/automations/create", json=_form(_note_code(title))
            )
            listed = client.get("/api/v1/automations/list").json()["items"]

            # allowed when saved, then the admin takes Notes away before the run
            _set_notes(admin, allowed=True)
            automation = _create(client, _note_code(title))
            _set_notes(admin, allowed=False)
            while_refused = _run(client, automation["id"])
            stored = _get(client, automation["id"])
            _set_notes(admin, allowed=True)
            titles_after_refused_run = _note_titles(client)
            resumed = _run(client, automation["id"])
            titles_after_resumed_run = _note_titles(client)
    finally:
        _delete_all(owner)

    for refusal in (refused_by_group, refused_by_switch):
        assert refusal.status_code in (400, 403), (
            f"code calling a built-in the owner may not use was saved: {refusal.text}"
        )
        assert "builtin.manage_note" in refusal.text, (
            f"the refusal does not name the tool: {refusal.text}"
        )
    assert listed == [], f"a refused automation was saved: {listed}"
    assert while_refused["status"] == "error" and while_refused["error"], (
        f"a run calling a built-in the owner lost access to did not fail: {while_refused}"
    )
    assert title not in titles_after_refused_run, (
        "a run without the Notes permission still made a note"
    )
    assert stored["is_active"] is True, "the automation was switched off"
    assert resumed["status"] == "success", f"the run did not resume once Notes was back: {resumed}"
    assert titles_after_resumed_run.count(title) == 1, titles_after_resumed_run


@pytest.mark.slow
def test_fetch_url_still_works_from_code(instance_with, listener):
    listener.route(
        "GET", "/page", text_answer("<html><body><p>High water at noon.</p></body></html>")
    )
    fetching = instance_with(LOCAL_WEB_FETCH)
    owner = create_user(fetching, role="admin")
    code = 'page = await call_tool("builtin.fetch_url", {"url": args})\nreturn {"state": page}'
    try:
        with admin_of(fetching).client() as admin_client, web_settings_restored(admin_client):
            save_web_settings(admin_client, **serve_search_results(listener, []))
            with owner.client() as client:
                automation = _create(client, code, args=f"{listener.base_url}/page")
                run = _run(client, automation["id"])
                stored = _get(client, automation["id"])
    finally:
        _delete_all(owner)

    assert automation["data"]["action"]["tools"][0]["source"]["type"] == "builtin"
    assert run["status"] == "success", run
    assert "High water at noon." in json.dumps(stored["state"]), stored["state"]
    assert listener.requests_to("/page"), "the page was never fetched"


# --- the time limit --------------------------------------------------------------------------


def test_the_code_timeout_stops_long_compute_but_not_waiting_on_a_tool(owner, admin, preserve):
    preserve("admin_config")
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        assert config["AUTOMATION_CODE_TIMEOUT"] == 30, (
            "the code timeout does not default to 30 seconds"
        )
        saved = client.post(
            "/api/v1/auths/admin/config", json={**config, "AUTOMATION_CODE_TIMEOUT": 2}
        )
        assert saved.status_code == 200, saved.text
        assert client.get("/api/v1/auths/admin/config").json()["AUTOMATION_CODE_TIMEOUT"] == 2
        emptied = client.post(
            "/api/v1/auths/admin/config", json={**config, "AUTOMATION_CODE_TIMEOUT": None}
        )
        assert emptied.status_code == 200, emptied.text
        assert client.get("/api/v1/auths/admin/config").json()["AUTOMATION_CODE_TIMEOUT"] == 2, (
            "an empty Automation Code Timeout field changed the limit"
        )

    with python_tool(admin, ECHO_TOOL) as tool_id, owner.client() as client:
        spinning = _create(client, "while True:\n    pass")
        waiting = _create(
            client,
            f'late = await call_tool("{tool_id}.slow_echo", {{"text": "late", "seconds": 4}})\n'
            'return {"state": late}',
        )
        stopped = _run(client, spinning["id"])
        waited = _run(client, waiting["id"])

    assert stopped["status"] == "error", f"code computing past the limit was not stopped: {stopped}"
    assert "time limit" in stopped["error"].lower() or "timeout" in stopped["error"].lower(), (
        stopped["error"]
    )
    assert waited["status"] == "success", f"waiting on a tool counted against the limit: {waited}"
    assert json.loads(waited["output"]) == {"state": "echo: late"}


# --- access ----------------------------------------------------------------------------------


def test_code_automations_need_the_automations_permission(make_user):
    plain = make_user()
    with plain.client() as client:
        refused = client.post("/api/v1/automations/create", json=_form("return None"))
    assert refused.status_code == 403, (
        f"an account without the permission saved a code automation: {refused.text}"
    )


def test_the_admin_limits_apply_to_code_automations(automations_for_users, admin, make_user):
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        limited = {**config, "AUTOMATION_MAX_COUNT": 1, "AUTOMATION_MIN_INTERVAL": 3600}
        client.post("/api/v1/auths/admin/config", json=limited).raise_for_status()
        refused_limits = {
            value: client.post(
                "/api/v1/auths/admin/config", json={**limited, "AUTOMATION_MAX_CONCURRENT": value}
            ).status_code
            for value in (0, -1)
        }
        kept_limit = client.get("/api/v1/auths/admin/config").json()["AUTOMATION_MAX_CONCURRENT"]
    user = make_user()
    with user.client() as client:
        too_often = client.post(
            "/api/v1/automations/create",
            json=_form(
                "return None",
                triggers=[{"type": "schedule", "rrule": "RRULE:FREQ=MINUTELY;INTERVAL=30"}],
            ),
        )
        first = _create(client, "return {'next_run_at': '1m'}")
        second = client.post("/api/v1/automations/create", json=_form("return None"))
        before = dt.datetime.now(dt.timezone.utc)
        run = _run(client, first["id"])
        stored = _get(client, first["id"])

    assert too_often.status_code == 400, (
        f"a code automation ran more often than the minimum interval: {too_often.text}"
    )
    assert second.status_code == 403, (
        f"a code automation went past the maximum count: {second.text}"
    )
    assert run["status"] == "success", run
    assert stored["next_run_at"] < stored["next_runs"][0], "the code did not move the next run"
    assert stored["next_run_at"] >= _ns(before + dt.timedelta(seconds=3600)) - MINUTE_NS, (
        "the code moved the next run closer than the minimum interval"
    )
    for value, status in refused_limits.items():
        assert 400 <= status < 500, f"a concurrent run limit of {value} was saved: HTTP {status}"
    assert kept_limit == config["AUTOMATION_MAX_CONCURRENT"], (
        f"a refused concurrent run limit changed the saved one to {kept_limit!r}"
    )


def _run_two_while_the_first_is_held(owner: Actor, upstream) -> tuple[bool, dict, dict]:
    """Start two runs whose replies the model holds for the first; returns whether the second
    reached the model while the first still held its reply, and both recorded runs."""
    tag = uuid.uuid4().hex[:6]
    first_prompt, second_prompt = f"first {tag}", f"second {tag}"
    release = threading.Event()
    upstream.queue(
        reply.text(f"first done {tag}", hold=release, match=reply.answering(first_prompt)),
        reply.text(f"second done {tag}", match=reply.answering(second_prompt)),
    )

    def asked(prompt: str) -> bool:
        return any(reply.answering(prompt)(request) for request in upstream.chat_requests())

    try:
        with owner.client() as client:
            first = _create(client, f'return {{"prompt": "{first_prompt}"}}')
            second = _create(client, f'return {{"prompt": "{second_prompt}"}}')
            started = client.post(f"/api/v1/automations/{first['id']}/run")
            assert started.status_code == 200, started.text
            deadline = time.monotonic() + RUN_WAIT
            while not asked(first_prompt) and time.monotonic() < deadline:
                time.sleep(0.1)
            assert asked(first_prompt), "the first run never asked the model"
            started = client.post(f"/api/v1/automations/{second['id']}/run")
            assert started.status_code == 200, started.text
            deadline = time.monotonic() + 3
            # a run past the limit must not start in this time; a free run starts well within it
            while not asked(second_prompt) and time.monotonic() < deadline:
                time.sleep(0.1)
            second_ran_alongside = asked(second_prompt)
            release.set()
            first_run = _wait_for_runs(client, first["id"], 1)[0]
            second_run = _wait_for_runs(client, second["id"], 1)[0]
            second_chat = client.get(f"/api/v1/chats/{second_run['chat_id']}")
        assert second_chat.status_code == 200, f"the second run names no chat: {second_run}"
        answers = [
            message["content"]
            for message in second_chat.json()["chat"]["history"]["messages"].values()
            if message["role"] == "assistant"
        ]
        assert answers == [f"second done {tag}"], f"the second run's chat holds {answers}"
    finally:
        release.set()
    return second_ran_alongside, first_run, second_run


@pytest.mark.slow
def test_a_run_past_the_concurrent_limit_waits_for_a_free_slot(instance_with):
    limited = instance_with({"AUTOMATION_MAX_CONCURRENT": "1"})
    owner = create_user(limited, role="admin")
    with admin_of(limited).client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
    assert config["AUTOMATION_MAX_CONCURRENT"] == 1, config["AUTOMATION_MAX_CONCURRENT"]
    try:
        second_ran_alongside, first_run, second_run = _run_two_while_the_first_is_held(
            owner, limited.upstream
        )
    finally:
        _delete_all(owner)

    assert not second_ran_alongside, "a second run started while the only run slot was taken"
    assert first_run["status"] == "success", first_run
    assert second_run["status"] == "success", f"the waiting run did not run once free: {second_run}"


def test_without_a_concurrent_limit_runs_do_not_wait(owner, admin, preserve, upstream):
    preserve("admin_config")
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        unlimited = {**config, "AUTOMATION_MAX_CONCURRENT": None}
        client.post("/api/v1/auths/admin/config", json=unlimited).raise_for_status()
    second_ran_alongside, first_run, second_run = _run_two_while_the_first_is_held(owner, upstream)

    assert second_ran_alongside, "a second run waited for the first with no limit set"
    assert first_run["status"] == "success", first_run
    assert second_run["status"] == "success", second_run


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


def test_only_the_owner_changes_the_code_of_a_shared_automation(
    automations_for_users, owner, make_user
):
    reader, writer = make_user(), make_user()
    code = 'return {"state": "owner code"}'
    with owner.client() as client:
        automation = _create(client, code, args={"from": "owner"})
    _share(owner, automation["id"], reader, writer)
    takeover = _form('return {"state": "taken over"}', args={"from": "someone else"})
    takeover["name"] = "renamed by a writer"

    with reader.client() as client:
        seen = _get(client, automation["id"])
        read_edit = client.post(f"/api/v1/automations/{automation['id']}/update", json=takeover)
        read_run = client.post(f"/api/v1/automations/{automation['id']}/run")
    with writer.client() as client:
        write_edit = client.post(f"/api/v1/automations/{automation['id']}/update", json=takeover)
        assert write_edit.status_code == 200, write_edit.text
        run = _run(client, automation["id"])
    with owner.client() as client:
        stored = _get(client, automation["id"])

    assert seen["data"]["action"]["code"] == code, "a reader cannot see the code"
    assert read_edit.status_code in (403, 404), (
        f"a reader changed a shared automation: {read_edit.text}"
    )
    assert read_run.status_code in (403, 404), f"a reader ran a shared automation: {read_run.text}"
    assert stored["name"] == "renamed by a writer"
    assert stored["data"]["action"]["code"] == code, "a writer changed the owner's code"
    assert stored["data"]["action"]["args"] == {"from": "owner"}, (
        "a writer changed the owner's args"
    )
    assert run["status"] == "success" and stored["state"] == "owner code"


FETCH_TOOL = '''
import aiohttp


class Tools:
    async def fetch(self, url: str) -> str:
        """Fetch a page.
        :param url: the page to fetch
        """
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                return await response.text()
'''


def _archive(admin: Actor, owner: Actor) -> None:
    with admin.client() as client:
        archived = client.post(f"/api/v1/users/{owner.id}/archive")
    assert archived.status_code == 200, archived.text


def _prompts_sent(upstream, prompt: str) -> int:
    return len([body for body in upstream.chat_requests() if reply.answering(prompt)(body)])


def test_a_run_stops_when_its_owner_is_archived_while_it_runs(
    automations_for_users, admin, make_user, listener, upstream
):
    """Regression test for #36273, fixed on dev by e4a0054f7."""
    owner = make_user()
    release = threading.Event()

    def first_page(_request):
        # the second run waits here until the admin has archived the owner
        if len(listener.requests_to("/first")) > 1:
            release.wait(RUN_WAIT)
        return text_answer("first page", content_type="text/plain")

    listener.route("GET", "/first", first_page)
    listener.route("GET", "/second", text_answer("second page", content_type="text/plain"))
    prompt = f"Summarise the pages {uuid.uuid4().hex[:6]}"

    with python_tool(admin, FETCH_TOOL) as tool_id, owner.client() as client:
        code = (
            f'first = await call_tool("{tool_id}.fetch", {{"url": args + "/first"}})\n'
            f'second = await call_tool("{tool_id}.fetch", {{"url": args + "/second"}})\n'
            f'return {{"state": {{"pages": [first, second]}}, "prompt": {prompt!r}}}'
        )
        automation = _create(client, code, args=listener.base_url)
        try:
            finished = _run(client, automation["id"])
            started = client.post(f"/api/v1/automations/{automation['id']}/run")
            assert started.status_code == 200, started.text
            deadline = time.monotonic() + RUN_WAIT
            while len(listener.requests_to("/first")) < 2 and time.monotonic() < deadline:
                time.sleep(0.1)
            assert len(listener.requests_to("/first")) == 2, "the second run never called its tool"
            _archive(admin, owner)
            release.set()
            with admin.client() as admin_client:
                stopped = _wait_for_runs(admin_client, automation["id"], 2)[0]
                stored = _get(admin_client, automation["id"])
        finally:
            release.set()
            with admin.client() as admin_client:
                admin_client.delete(f"/api/v1/automations/{automation['id']}/delete")

    second_page_fetches = len(listener.requests_to("/second"))
    assert finished["status"] == "success", finished
    assert second_page_fetches == 1, (
        f"the run kept calling tools after its owner was archived (#36273): the second page was "
        f"fetched {second_page_fetches} times over two runs"
    )
    assert stored["state"] == {"pages": ["first page", "second page"]}, (
        f"the run saved its state after its owner was archived (#36273): {stored['state']}"
    )
    assert stopped["status"] == "error" and stopped["error"], (
        f"the run history does not show the stopped run as failed: {stopped}"
    )
    assert stopped["chat_id"] is None and _prompts_sent(upstream, prompt) == 1, (
        f"the run still sent its prompt after its owner was archived (#36273): {stopped}"
    )


def _wait_for_prompts(upstream, prompt: str, count: int) -> int:
    deadline = time.monotonic() + RUN_WAIT
    while _prompts_sent(upstream, prompt) < count and time.monotonic() < deadline:
        time.sleep(0.2)
    return _prompts_sent(upstream, prompt)


def test_runs_fail_without_the_automations_permission_and_resume_once_it_is_back(
    automations_for_users, admin, make_user, listener, upstream
):
    owner = make_user()
    listener.route("GET", "/page", text_answer("the page", content_type="text/plain"))
    prompt = f"Summarise the page {uuid.uuid4().hex[:6]}"

    with python_tool(admin, FETCH_TOOL) as tool_id, owner.client() as client:
        code = (
            f'page = await call_tool("{tool_id}.fetch", {{"url": args + "/page"}})\n'
            'runs = (state or {}).get("runs", 0) + 1\n'
            f'return {{"state": {{"runs": runs, "page": page}}, "prompt": {prompt!r}}}'
        )
        automation = _create(client, code, args=listener.base_url)
        try:
            allowed = _run(client, automation["id"])
            prompts_before = _wait_for_prompts(upstream, prompt, 1)
            _set_automations_permission(admin, False)
            pressed_by_owner = client.post(f"/api/v1/automations/{automation['id']}/run")
            # an admin's Run now still runs as the owner, as every scheduled run does
            with admin.client() as admin_client:
                refused = _run(admin_client, automation["id"])
                while_refused = _get(admin_client, automation["id"])
            fetches_while_refused = len(listener.requests_to("/page"))
            prompts_while_refused = _prompts_sent(upstream, prompt)
            _set_automations_permission(admin, True)
            resumed = _run(client, automation["id"])
            stored = _get(client, automation["id"])
            prompts_after = _wait_for_prompts(upstream, prompt, 2)
        finally:
            with admin.client() as admin_client:
                admin_client.delete(f"/api/v1/automations/{automation['id']}/delete")

    assert allowed["status"] == "success" and prompts_before == 1, (
        f"the run before the permission was taken did not finish and ask the model: {allowed}"
    )
    assert pressed_by_owner.status_code in (403, 404), (
        f"the owner started a run without the automations permission: {pressed_by_owner.text}"
    )
    assert refused["status"] == "error" and refused["error"], (
        f"the run history does not show a run without the automations permission as failed: "
        f"{refused}"
    )
    assert fetches_while_refused == 1, (
        f"a run without the automations permission called its tool: the page was fetched "
        f"{fetches_while_refused} times over two runs"
    )
    assert while_refused["state"] == {"runs": 1, "page": "the page"}, (
        f"a run without the automations permission saved its state: {while_refused['state']}"
    )
    assert refused["chat_id"] is None and prompts_while_refused == 1, (
        f"a run without the automations permission sent its prompt: {refused}"
    )
    assert while_refused["is_active"] is True and while_refused["next_run_at"] is not None, (
        f"the automation was switched off while the permission was gone: is_active "
        f"{while_refused['is_active']}, next run {while_refused['next_run_at']}"
    )
    assert resumed["status"] == "success", (
        f"the run after the permission was back did not run: {resumed}"
    )
    assert stored["state"] == {"runs": 2, "page": "the page"} and prompts_after == 2, (
        f"the run after the permission was back did not call its tool, keep its state and ask the "
        f"model: state {stored['state']}, the model was asked {prompts_after} times"
    )
