"""Journey: the model keeps a to-do list, schedules automations and events, reads skills, notifies.

* `write_todos` keeps a checklist on the saved chat, replacing the list on every call; blank items
  are dropped and an unknown status falls back to pending.
* `manage_automation` creates a schedule on the current model for an account allowed automations,
  views it in full, updates, pauses, resumes and deletes it; an account without a grant neither
  views nor touches another account's automation (an admin may pause it), and an account without
  the feature is not offered the tools.
  Every example schedule in the tool's description is one the tool accepts (`9f25b1b1a`, PR
  #33732, issue #33730: the examples showed a literal backslash-n the schedule parser refused).
* A prompt automation asked for in a chat (since dev 00bc5c3dc an action plus a list of
  schedules) keeps its prompt, the chat's model and its schedule, and goes in the chat's folder
  while the account may add to that folder (since dev b5d3dfb55c the model no longer names a
  folder, only sets `folder` false to keep it out; 0.14.1, "Automation and folder visibility").
  By default each run starts a new chat in that folder; with `new_chat` false every run
  continues the chat it was asked in and sees what was said there; asked for in a channel, its
  runs post into that channel, and with `new_chat` false into one thread there, each run reading
  the replies people posted in that thread since the run before (0.13.5, "Recurring tasks can
  continue a conversation").
  An update changes only what the model names: a new prompt asked for in another chat leaves the
  runs in the chat they continue, and only an update naming `new_chat` moves them (to the chat it
  was asked in, or back to a new chat per run). The model is shown that a prompt starts a new chat
  by default, an action holding just what that schema requires is accepted, and viewing it gives
  back its full prompt and schedule (`view`, since dev fa3b8f75d, #36304). A missing prompt,
  a folder named by id, an unknown automation or another account's automation (update, list and
  view too) come back as readable errors, and the tools go away with the admin's global switch.
* `manage_calendar_event` writes in the account's local time into its default calendar or a
  calendar shared with write access, never one shared read-only, and deletes only events the
  account may write.
* `view_skill` loads a skill the account may read and refuses one it may not.
* `get_current_timestamp` adds the account's local time; `notify` delivers to the account's
  default notification target.

The scripted model calls each tool and the test reads the result it was sent back and the rows
it left.

Bug (dev affe67b7d, from 00bc5c3dc): the schema marks the action's `type` optional, but an
action without it is refused with a raw validation error
(`test_a_prompt_automation_written_as_the_model_is_shown_is_accepted`, open-webui#35379). Bug (same
commit): switching an existing automation to continue this chat sends the next run to a new
chat, as saving keeps the old, empty ongoing chat
(`test_the_model_changes_only_what_it_names_in_an_update`, open-webui#35380, fixed by 2e648b7e5).

Discriminates: originally proven on earlier dev refs before builtin tool consolidation
(d11d602db, 222785d71): dropping the not-found check on to-do updates turned the to-do test red;
skipping the owner check on automation pause, update or delete turned the foreign automation test
red; checking read instead of write on calendar creation turned the read-only calendar test red;
`_dt_to_ns` reading times as UTC turned the local time test red; `view_skill` skipping its grant
check turned the private skill test red; and `_find_target` ignoring the default target turned the
delivery test red. Reverting 9f25b1b1a on dev f659c0d12 turned the schedule example test red (four
of the six examples refused as an invalid RRULE). On dev affe67b7d, in a backend copy:
`_automation_action` ignoring `new_chat` turned the continue this chat test red, and always
continuing turned the new chat test red; the runner never continuing a chat turned the continue
test red on its runs; ignoring a `channel:` chat turned the channel test red; dropping a default
for `prompt` turned the refusal test red; dropping the `ENABLE_AUTOMATIONS` gate on the tools
turned the offered test red. The two bug tests pass in a copy that reads a missing action type as
a prompt, and one that stores the asked-from chat after the update. On dev affe67b7d, before
2e648b7e5, the test that moves the continued chat is red where the model asks to continue a third
chat (the run goes to the chat continued before); on dev eba8cf55a it passes. The channel thread
test passes on dev 0540fd80d and fails in a backend copy that never reads the thread for a run
(the teammate's reply is not sent to the model). Retargeted to `write_todos`, `manage_automation`
and `manage_calendar_event` for d11d602db and 222785d71; all 20 tests pass on dev a5f6748ce.
Retargeted to the `view` method of fa3b8f75d; all 20 tests pass on dev 40dfd56cc. In a backend copy
of it, `view` cutting the prompt to 100 characters turned the written-as-shown test red, and `view`
skipping its read check turned the foreign automation test red.
Retargeted to the `folder` switch of b5d3dfb55c and to the calendar refusal 5180e81407 took from
the calendar routes (which leave the event untouched and now read "Access denied"); all 20 tests
pass on dev ee4b7d5e05. In a backend copy of it: `_chat_folder_id` skipping its write check
turned the bad folder test red (the read-only member's automation went in the folder); a create
ignoring the chat's folder turned it, the new chat test and the update test red; ignoring
`folder` false turned the update test red; `AutomationFields` ignoring unknown fields turned the
bad folder test red (saved with the folder id dropped); `manage_calendar_event` skipping
its write check turned both calendar access tests red.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
import uuid

import pytest

from harness import automations
from harness import upstream as reply
from harness.access import make_group
from harness.actors import admin_of, create_user
from harness.calendar_api import (
    HOUR_NS,
    default_calendar_id,
    events_between,
    set_timezone,
    to_ns,
)
from harness.channel_chat import enable_channels, mention, model_reply
from harness.chat import ask
from harness.listener import json_answer
from harness.tool_calls import offered_tool_specs, offered_tools, run_tool
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import LOCAL_WEB_FETCH
from harness.workspace_search import create_folder

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

AUTOMATION_TOOLS = {
    "manage_automation",
    "list_automations",
}
AUTOMATIONS_GRANTED = {"features": {"automations": True}}
# first due in 2099, so the scheduler never runs it into another test's script
SCHEDULE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"


def call(actor, upstream, tool: str, **arguments):
    """The result a builtin tool returned when the model called it for `actor`, parsed if JSON."""
    with actor.client() as client:
        result = run_tool(client, upstream, tool, arguments)
    try:
        return json.loads(result)
    except ValueError:
        return result


def call_in_turn(actor, upstream, *calls: tuple[str, dict], **chat_options) -> tuple[str, list]:
    """Have the model call each tool in turn in one reply; the chat id and every result."""
    scripted = [
        reply.tool_call(name, arguments, call_id=f"call_{index}")
        for index, (name, arguments) in enumerate(calls)
    ]
    upstream.queue(*scripted, reply.text("done"))
    with actor.client() as client:
        turn, _ = ask(client, "plan it", **chat_options)
    sent_back = reply.conversation(upstream.chat_requests()[-1])
    results = [json.loads(entry["content"]) for entry in sent_back if entry["role"] == "tool"]
    return turn.chat_id, results


# --- to-dos -------------------------------------------------------------------------------------


def test_a_todo_list_is_kept_on_the_chat(make_user, upstream):
    account = make_user()
    initial = [
        {"content": "draft"},
        {"content": "review", "status": "in_progress"},
        {"content": "   "},
        {"id": "ship", "content": "ship", "status": "someday"},
    ]
    revised = [
        {"id": "1", "content": "draft", "status": "completed"},
        {"id": "2", "content": "review", "status": "in_progress"},
        {"id": "ship", "content": "ship", "status": "pending"},
    ]

    chat_id, (created, updated) = call_in_turn(
        account,
        upstream,
        ("write_todos", {"todos": initial}),
        ("write_todos", {"todos": revised}),
    )

    assert [(todo["id"], todo["status"]) for todo in created["todos"]] == [
        ("1", "pending"),
        ("2", "in_progress"),
        ("ship", "pending"),
    ]
    assert updated["summary"] == {
        "total": 3,
        "pending": 1,
        "in_progress": 1,
        "completed": 1,
        "cancelled": 0,
    }
    with account.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}").json()["todos"]
    assert [(todo["id"], todo["status"]) for todo in stored] == [
        ("1", "completed"),
        ("2", "in_progress"),
        ("ship", "pending"),
    ]


# --- automations --------------------------------------------------------------------------------


def stored_automation(owner, automation_id: str):
    with owner.client() as client:
        return client.get(f"/api/v1/automations/{automation_id}")


def share_folder(owner, folder_id: str, member, *permissions: str) -> None:
    grants = [
        {"principal_type": "user", "principal_id": member.id, "permission": permission}
        for permission in permissions
    ]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text


def test_an_automation_is_created_paused_resumed_and_deleted(make_user, upstream):
    owner = make_user(role="admin")

    created = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation=automations.create_tool_arguments("Digest", "sum up", SCHEDULE),
    )
    paused = call(
        owner,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"is_active": False},
    )
    resumed = call(
        owner,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"is_active": True},
    )
    stored = stored_automation(owner, created["id"]).json()
    deleted = call(owner, upstream, "manage_automation", method="delete", id=created["id"])

    assert (created["action"]["model_id"], created["is_active"]) == ("mock-model", True), created
    assert created["next_runs"], "the schedule produced no upcoming runs"
    assert (paused["is_active"], resumed["is_active"]) == (False, True)
    assert (
        stored["name"],
        automations.action_of(stored)["prompt"],
        automations.rrules_of(stored),
    ) == ("Digest", "sum up", [SCHEDULE])
    assert deleted == {"status": "success", "message": 'Automation "Digest" deleted'}
    assert stored_automation(owner, created["id"]).status_code == 404


def test_another_accounts_automation_is_left_alone(admin, make_user, upstream):
    owner, other = make_user(role="admin"), make_user()
    make_group(admin, [other], AUTOMATIONS_GRANTED)
    created = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation=automations.create_tool_arguments("Mine", "p", SCHEDULE),
    )

    toggled = call(
        other,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"is_active": False},
    )
    deleted = call(other, upstream, "manage_automation", method="delete", id=created["id"])
    updated = call(
        other,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"name": "Theirs", "action": {"type": "prompt", "prompt": "leak it"}},
    )
    listed = call(other, upstream, "list_automations")
    viewed = call(other, upstream, "manage_automation", method="view", id=created["id"])

    assert toggled == deleted == updated == {"error": "Access denied"}, (toggled, deleted, updated)
    assert created["id"] not in [item["id"] for item in listed["automations"]], listed
    assert isinstance(viewed, dict) and set(viewed) == {"error"}, (
        f"another account viewed the automation: {viewed}"
    )
    stored = stored_automation(owner, created["id"])
    assert stored.status_code == 200 and stored.json()["is_active"] is True
    assert (stored.json()["name"], automations.action_of(stored.json())["prompt"]) == ("Mine", "p")
    owners_list = call(owner, upstream, "list_automations")
    assert created["id"] in [item["id"] for item in owners_list["automations"]], owners_list
    owners_view = call(owner, upstream, "manage_automation", method="view", id=created["id"])
    assert (owners_view.get("id"), owners_view.get("name")) == (created["id"], "Mine"), owners_view

    # since automations can be shared (e72b31f01), an admin may pause anyone's
    paused_by_admin = call(
        admin,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"is_active": False},
    )
    assert paused_by_admin.get("is_active") is False, paused_by_admin


def test_a_bad_schedule_or_folder_is_refused(admin, make_user, upstream):
    owner = make_user(role="admin")

    bad_rule = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation=automations.create_tool_arguments("x", "p", "whenever"),
    )
    # since dev b5d3dfb55c the model only keeps it in or out of the chat's folder, never names one
    named_folder = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation=automations.create_tool_arguments("x", "p", SCHEDULE, folder_id="not-my-folder"),
    )

    no_prompt = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation={
            "name": "x",
            "action": {"type": "prompt"},
            "triggers": [automations.schedule(SCHEDULE)],
        },
    )
    unknown_id = call(
        owner,
        upstream,
        "manage_automation",
        method="update",
        id="no-such-automation",
        automation={"is_active": False},
    )

    assert bad_rule["error"].startswith("Invalid schedule"), bad_rule
    assert set(named_folder) == {"error"} and "folder_id" in named_folder["error"], (
        f"a folder named by id was not refused with the argument named: {named_folder}"
    )
    assert "prompt" in no_prompt.get("error", ""), (
        f"a prompt automation without a prompt: {no_prompt}"
    )
    assert unknown_id == {"error": "Automation not found"}, unknown_id
    listed = call(owner, upstream, "list_automations")
    assert listed["total"] == 0, f"a refused automation was saved anyway: {listed}"

    # a chat's folder takes it only while the account may add to that folder
    member = make_user()
    make_group(admin, [member], AUTOMATIONS_GRANTED)
    with owner.client() as client:
        folder_id = create_folder(client, f"Docks {uuid.uuid4().hex[:6]}")
    share_folder(owner, folder_id, member, "read", "write")
    member_chat, [while_writer] = call_in_turn(
        member,
        upstream,
        (
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments("Docks", "p", SCHEDULE),
            },
        ),
        folder_id=folder_id,
    )
    share_folder(owner, folder_id, member, "read")
    # the chat's earlier result is sent back too, so this turn's is the last
    _, [*_, while_reader] = call_in_turn(
        member,
        upstream,
        (
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments("Docks again", "p", SCHEDULE),
            },
        ),
        chat_id=member_chat,
        parent_id=chat_messages(member, member_chat)[-1]["id"],
    )

    assert stored_automation(member, while_writer["id"]).json()["folder_id"] == folder_id, (
        f"asked for in a folder chat its account may add to, it stayed out: {while_writer}"
    )
    assert stored_automation(member, while_reader["id"]).json()["folder_id"] is None, (
        f"asked for in a folder chat its account may only read, it went in the folder: "
        f"{while_reader}"
    )


def test_every_schedule_example_the_model_is_shown_is_accepted(make_user, upstream):
    # the examples once showed a literal backslash-n the parser rejects (issue #33730)
    owner = make_user(role="admin")
    with owner.client() as client:
        description = offered_tool_specs(client, upstream)["manage_automation"]["description"]
    examples = re.findall(r'"((?:DTSTART|RRULE):[^"]*)"', description)
    assert any(example.startswith("DTSTART") for example in examples), description

    # the examples start in the past, which a one-time schedule refuses; a model picks its own date
    schedules = [re.sub(r"DTSTART:\d{4}", "DTSTART:2099", example) for example in examples]
    calls = [
        (
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments(f"Example {index}", "p", schedule),
            },
        )
        for index, schedule in enumerate(schedules)
    ]
    _, results = call_in_turn(owner, upstream, *calls)
    with owner.client() as client:
        for result in results:
            if "id" in result:
                client.delete(f"/api/v1/automations/{result['id']}/delete").raise_for_status()

    refused = {
        schedule: result["error"]
        for schedule, result in zip(schedules, results)
        if "error" in result
    }
    assert not refused, f"schedules copied from the tool description were refused: {refused}"
    assert len(results) == len(examples), results


RUN_WAIT = 60


def run_now(owner, upstream, automation_id: str, prompt: str, runs: int) -> dict:
    """Press Run now and return the newest recorded run once there are `runs` of them."""
    upstream.queue(reply.text(f"run {runs} done", match=reply.answering(prompt)))
    with owner.client() as client:
        started = client.post(f"/api/v1/automations/{automation_id}/run")
        assert started.status_code == 200, started.text
        deadline = time.monotonic() + RUN_WAIT
        recorded: list[dict] = []
        while time.monotonic() < deadline:
            recorded = client.get(f"/api/v1/automations/{automation_id}/runs").json()
            if len(recorded) >= runs:
                assert recorded[0]["status"] == "success", recorded[0]
                return recorded[0]
            time.sleep(0.2)
    raise AssertionError(f"Run now recorded {len(recorded)} of {runs} runs: {recorded}")


def chat_messages(owner, chat_id: str) -> list[dict]:
    """A chat's messages along its current branch, oldest first."""
    with owner.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}")
    assert stored.status_code == 200, stored.text
    history = stored.json()["chat"]["history"]
    branch, message_id = [], history["currentId"]
    while message_id:
        message = history["messages"][message_id]
        branch.append(message)
        message_id = message.get("parentId")
    return branch[::-1]


def test_a_new_chat_automation_from_a_chat_starts_a_new_chat_in_its_folder_each_run(
    make_user, upstream
):
    owner = make_user(role="admin")
    with owner.client() as client:
        folder_id = create_folder(client, f"Reports {uuid.uuid4().hex[:6]}")
    prompt = f"sum up the harbour log {uuid.uuid4().hex[:6]}"

    # asked for in a chat inside the folder, it goes there without naming it (dev b5d3dfb55c)
    chat_id, [created] = call_in_turn(
        owner,
        upstream,
        (
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments("Harbour", prompt, SCHEDULE),
            },
        ),
        folder_id=folder_id,
    )
    stored = stored_automation(owner, created["id"]).json()
    action = automations.action_of(stored)

    assert (stored["name"], stored["folder_id"], stored["is_active"]) == (
        "Harbour",
        folder_id,
        True,
    ), stored
    assert (action["type"], action["prompt"], action["model_id"]) == (
        "prompt",
        prompt,
        "mock-model",
    ), action
    assert (action.get("target") or {}).get("new_chat", True) is True, (
        f"a new-chat automation was told to continue a chat: {action}"
    )
    assert automations.rrules_of(stored) == [SCHEDULE]

    first = run_now(owner, upstream, created["id"], prompt, runs=1)
    second = run_now(owner, upstream, created["id"], prompt, runs=2)

    run_chats = [first["chat_id"], second["chat_id"]]
    assert len(set(run_chats)) == 2 and chat_id not in run_chats, (
        f"each run should start its own chat, apart from the chat it was made in {chat_id}: "
        f"{run_chats}"
    )
    with owner.client() as client:
        for run_chat in run_chats:
            assert client.get(f"/api/v1/chats/{run_chat}").json()["folder_id"] == folder_id
    for run_chat in run_chats:
        assert [m["role"] for m in chat_messages(owner, run_chat)] == ["user", "assistant"]
        assert chat_messages(owner, run_chat)[0]["content"] == prompt


def test_a_continue_this_chat_automation_posts_its_runs_into_the_chat_it_was_made_in(
    make_user, upstream
):
    owner = make_user(role="admin")
    prompt = f"check the tide table {uuid.uuid4().hex[:6]}"
    arguments = automations.create_tool_arguments("Tides", prompt, SCHEDULE)
    arguments["action"]["new_chat"] = False

    chat_id, [created] = call_in_turn(
        owner, upstream, ("manage_automation", {"method": "create", "automation": arguments})
    )
    stored = stored_automation(owner, created["id"]).json()
    target = automations.action_of(stored).get("target") or {}

    assert (target.get("new_chat"), target.get("chat_id")) == (False, chat_id), (
        f"the automation does not continue the chat {chat_id} it was made in: {target}"
    )
    before = chat_messages(owner, chat_id)

    first = run_now(owner, upstream, created["id"], prompt, runs=1)
    second = run_now(owner, upstream, created["id"], prompt, runs=2)

    assert first["chat_id"] == second["chat_id"] == chat_id, (
        f"the runs went to {first['chat_id']} and {second['chat_id']}, not the chat {chat_id}"
    )
    after = chat_messages(owner, chat_id)
    assert [m["id"] for m in after[: len(before)]] == [m["id"] for m in before], (
        "the runs did not continue after the chat's last reply"
    )
    added = after[len(before) :]
    assert [(m["role"], m["content"]) for m in added if m["role"] == "user"] == [
        ("user", prompt),
        ("user", prompt),
    ], added
    assert [m["role"] for m in added] == ["user", "assistant", "user", "assistant"], added
    # a run in the same chat sees what was said there before it
    last_run_request = [r for r in upstream.chat_requests() if reply.answering(prompt)(r)][-1]
    sent = json.dumps(last_run_request["messages"])
    assert "plan it" in sent and "run 1 done" in sent, last_run_request["messages"]


def test_the_model_changes_only_what_it_names_in_an_update(make_user, upstream):
    owner = make_user(role="admin")
    with owner.client() as client:
        folder_id = create_folder(client, f"Ferries {uuid.uuid4().hex[:6]}")
    _, [created] = call_in_turn(
        owner,
        upstream,
        (
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments("Ferry", "ferry times", SCHEDULE),
            },
        ),
        folder_id=folder_id,
    )
    weekly = "DTSTART:20990105T080000\nRRULE:FREQ=WEEKLY;BYDAY=MO"

    # asked for outside the folder, an update that leaves out `folder` keeps it there
    renamed = call(
        owner,
        upstream,
        "manage_automation",
        method="update",
        id=created["id"],
        automation={"name": "Bus"},
    )
    after_rename = stored_automation(owner, created["id"]).json()
    chat_id, [continued] = call_in_turn(
        owner,
        upstream,
        (
            "manage_automation",
            {
                "method": "update",
                "id": created["id"],
                "automation": {
                    "action": {"type": "prompt", "prompt": "bus times", "new_chat": False},
                    "triggers": [automations.schedule(weekly)],
                    "folder": False,
                },
            },
        ),
    )
    after_update = stored_automation(owner, created["id"]).json()

    assert created.get("folder_id") == folder_id, f"made in a folder chat, it stayed out: {created}"
    assert renamed.get("status") == "success", renamed
    assert (
        after_rename["name"],
        automations.action_of(after_rename)["prompt"],
        automations.rrules_of(after_rename),
        after_rename["folder_id"],
    ) == ("Bus", "ferry times", [SCHEDULE], folder_id), "a rename changed more than the name"
    assert continued.get("status") == "success", continued
    action = automations.action_of(after_update)
    assert (action["prompt"], action["model_id"]) == ("bus times", "mock-model"), action
    assert automations.rrules_of(after_update) == [weekly]
    assert after_update["folder_id"] is None, "taken out of its folder with folder false, it stayed"
    assert (action.get("target") or {}).get("new_chat") is False, action
    run = run_now(owner, upstream, created["id"], "bus times", runs=1)
    assert run["chat_id"] == chat_id, (
        f"switched to continue the chat {chat_id} it was asked in, the run went to "
        f"{run['chat_id']} (stored destination {action['target']})"
    )


def test_the_chat_an_automation_continues_moves_only_when_the_model_names_new_chat(
    make_user, upstream
):
    owner = make_user(role="admin")
    prompt = f"check the lock levels {uuid.uuid4().hex[:6]}"
    arguments = automations.create_tool_arguments("Locks", prompt, SCHEDULE)
    arguments["action"]["new_chat"] = False
    first_chat, [created] = call_in_turn(
        owner, upstream, ("manage_automation", {"method": "create", "automation": arguments})
    )
    assert run_now(owner, upstream, created["id"], prompt, runs=1)["chat_id"] == first_chat

    def update_from_a_new_chat(action: dict) -> str:
        chat_id, [updated] = call_in_turn(
            owner,
            upstream,
            (
                "manage_automation",
                {"method": "update", "id": created["id"], "automation": {"action": action}},
            ),
        )
        assert updated.get("status") == "success", updated
        return chat_id

    # a new prompt asked for in another chat leaves the runs where they were
    prompt = f"check the lock levels twice {uuid.uuid4().hex[:6]}"
    other_chat = update_from_a_new_chat({"type": "prompt", "prompt": prompt})
    second = run_now(owner, upstream, created["id"], prompt, runs=2)
    assert second["chat_id"] == first_chat, (
        f"a prompt change asked for in chat {other_chat} moved the runs out of the chat "
        f"{first_chat} they continue, to {second['chat_id']}"
    )

    # asked again to continue this chat, from a third one: the runs follow to that chat
    third_chat = update_from_a_new_chat({"type": "prompt", "prompt": prompt, "new_chat": False})
    third = run_now(owner, upstream, created["id"], prompt, runs=3)
    assert third["chat_id"] == third_chat, (
        f"asked in chat {third_chat} to continue it, the run went to {third['chat_id']}"
    )

    # switched back to a new chat for each run
    fourth_chat = update_from_a_new_chat({"type": "prompt", "prompt": prompt, "new_chat": True})
    fourth = run_now(owner, upstream, created["id"], prompt, runs=4)
    assert fourth["chat_id"] not in {first_chat, third_chat, fourth_chat}, (
        f"switched to a new chat per run, the run still went to {fourth['chat_id']}"
    )
    assert [m["role"] for m in chat_messages(owner, fourth["chat_id"])] == ["user", "assistant"]


def test_an_automation_asked_for_in_a_channel_posts_its_runs_into_that_channel(
    make_user, preserve, upstream
):
    preserve("admin_config")
    owner = make_user(role="admin")
    prompt = f"post the berth list {uuid.uuid4().hex[:6]}"
    asked = f"post the berths every morning {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.tool_call(
            "manage_automation",
            {
                "method": "create",
                "automation": automations.create_tool_arguments("Berths", prompt, SCHEDULE),
            },
            match=reply.answering(asked),
        ),
        reply.text("Scheduled.", match=reply.answering(asked)),
    )
    with owner.client() as client:
        enable_channels(client)
        channel_id, _ = mention(client, MOCK_MODEL_ID, asked)
        model_reply(client, channel_id)
    sent_back = reply.conversation(
        [r for r in upstream.chat_requests() if reply.answering(asked)(r)][-1]
    )
    [created] = [json.loads(entry["content"]) for entry in sent_back if entry["role"] == "tool"]
    assert created.get("status") == "success", created

    target = automations.action_of(stored_automation(owner, created["id"]).json()).get("target")
    assert (target or {}).get("type") == "channel" and target.get("channel_id") == channel_id, (
        f"an automation asked for in channel {channel_id} does not post there: {target}"
    )

    run = run_now(owner, upstream, created["id"], prompt, runs=1)
    with owner.client() as client:
        posted = client.get(f"/api/v1/channels/{channel_id}/messages").json()
    assert prompt in [message["content"] for message in posted], (
        f"the run {run} did not post its prompt into the channel: {posted}"
    )


def channel_thread(client, channel_id: str, root_id: str) -> list[dict]:
    replies = client.get(f"/api/v1/channels/{channel_id}/messages/{root_id}/thread")
    assert replies.status_code == 200, replies.text
    return replies.json()


def test_a_channel_thread_automation_reads_the_replies_posted_there_since_its_last_run(
    make_user, preserve, upstream
):
    preserve("admin_config")
    owner, teammate = make_user(role="admin"), make_user()
    tag = uuid.uuid4().hex[:6]
    prompt, asked = f"post the morning status {tag}", f"post the status in one thread {tag}"
    decision = f"We decided this afternoon to keep berth 4 closed {tag}"
    arguments = automations.create_tool_arguments("Status", prompt, SCHEDULE)
    arguments["action"]["new_chat"] = False
    upstream.queue(
        reply.tool_call(
            "manage_automation",
            {"method": "create", "automation": arguments},
            match=reply.answering(asked),
        ),
        reply.text("Scheduled.", match=reply.answering(asked)),
    )
    with owner.client() as client:
        enable_channels(client)
        channel = client.post(
            "/api/v1/channels/create",
            json={"name": f"status-{tag}", "type": "group", "user_ids": [teammate.id]},
        )
        assert channel.status_code == 200, channel.text
        channel_id = channel.json()["id"]
        posted = client.post(
            f"/api/v1/channels/{channel_id}/messages/post",
            json={"content": f"<@M:{MOCK_MODEL_ID}|{MOCK_MODEL_ID}> {asked}"},
        )
        assert posted.status_code == 200, posted.text
        model_reply(client, channel_id)
    sent_back = reply.conversation(
        [r for r in upstream.chat_requests() if reply.answering(asked)(r)][-1]
    )
    [created] = [json.loads(entry["content"]) for entry in sent_back if entry["role"] == "tool"]
    assert created.get("status") == "success", created

    run_now(owner, upstream, created["id"], prompt, runs=1)
    with owner.client() as client:
        listed = client.get(f"/api/v1/channels/{channel_id}/messages").json()
        [root] = [message for message in listed if message["content"] == prompt]
        first_thread = [
            message["content"] for message in channel_thread(client, channel_id, root["id"])
        ]
    assert "run 1 done" in first_thread, (
        f"the first run's answer is not in its thread: {first_thread}"
    )
    with teammate.client() as client:
        answered = client.post(
            f"/api/v1/channels/{channel_id}/messages/post",
            json={"content": decision, "parent_id": root["id"]},
        )
    assert answered.status_code == 200, (
        f"the teammate could not reply in the thread: {answered.text}"
    )

    second = run_now(owner, upstream, created["id"], prompt, runs=2)
    with owner.client() as client:
        listed = client.get(f"/api/v1/channels/{channel_id}/messages").json()
        thread = [message["content"] for message in channel_thread(client, channel_id, root["id"])]

    started = [message for message in listed if prompt in (message.get("content") or "")]
    assert [message["id"] for message in started] == [root["id"]], (
        f"the second run {second} started a new message in the channel instead of going on in "
        f"the thread: {[message['content'] for message in started]}"
    )
    assert {prompt, "run 2 done", decision} <= set(thread), (
        f"the second run did not post its prompt and answer in the thread: {thread}"
    )
    second_request = [r for r in upstream.chat_requests() if reply.answering(prompt)(r)][-1]
    shown = json.dumps(second_request["messages"])
    assert decision in shown, (
        f"the teammate's reply since the last run did not reach the second run: {shown}"
    )
    assert teammate.name in shown, f"the second run was not told who wrote the reply: {shown}"
    assert "run 1 done" in shown, f"the second run did not see the first run's answer: {shown}"


def test_a_prompt_automation_written_as_the_model_is_shown_is_accepted(make_user, upstream):
    owner = make_user(role="admin")
    with owner.client() as client:
        parameters = offered_tool_specs(client, upstream)["manage_automation"]["parameters"]
    automation_fields = parameters["properties"]["automation"]["properties"]
    actions = automation_fields["action"].get("anyOf") or automation_fields["action"].get(
        "oneOf", []
    )
    [prompt_form] = [
        form for form in actions if form["properties"].get("type", {}).get("const") == "prompt"
    ]
    trigger_form = automation_fields["triggers"]["items"]

    assert "method" in parameters["required"], parameters
    methods = set(parameters["properties"]["method"]["enum"])
    assert {"view", "create", "update", "delete"} <= methods, (
        f"the model is not offered every way to work on an automation: {methods}"
    )
    assert prompt_form["properties"]["new_chat"]["type"] == "boolean", prompt_form
    assert prompt_form["properties"]["new_chat"].get("default") is True, (
        f"the model is not told a prompt automation starts a new chat by default: {prompt_form}"
    )
    assert "prompt" in prompt_form["required"] and "rrule" in trigger_form["required"]

    # longer than the snippet list_automations shows, so view has to give the full text
    prompt = "check the ferry " + "and the harbour timetable " * 8
    # only what the schema marks required: the model may leave out every field with a default
    minimal_action = {field: prompt for field in prompt_form["required"]}
    minimal_trigger = {field: SCHEDULE for field in trigger_form["required"]}
    created = call(
        owner,
        upstream,
        "manage_automation",
        method="create",
        automation={
            "name": "Minimal",
            "action": minimal_action,
            "triggers": [minimal_trigger],
        },
    )

    assert created.get("status") == "success", (
        f"an action holding every field the schema requires was refused: {minimal_action} -> "
        f"{created}"
    )
    stored = stored_automation(owner, created["id"]).json()
    assert automations.action_of(stored)["type"] == "prompt", stored
    assert automations.rrules_of(stored) == [SCHEDULE], stored

    # the model is told to view an automation and edit from its text before an update
    viewed = call(owner, upstream, "manage_automation", method="view", id=created["id"])
    assert isinstance(viewed, dict) and "error" not in viewed, (
        f"the model could not view the automation it just wrote: {viewed}"
    )
    viewed_action = viewed.get("action") or {}
    shown = (
        viewed.get("name"),
        viewed_action.get("type"),
        viewed_action.get("prompt"),
        [trigger.get("rrule") for trigger in viewed.get("triggers") or []],
    )
    assert shown == ("Minimal", "prompt", prompt, [SCHEDULE]), (
        f"viewing the automation it just wrote did not show the model its full prompt and "
        f"schedule: {viewed}"
    )


def test_automation_tools_are_offered_only_with_the_feature(admin, make_user, preserve, upstream):
    granted, admin_account = make_user(), make_user(role="admin")
    make_group(admin, [granted], AUTOMATIONS_GRANTED)
    with make_user().client() as client:
        for_a_user = offered_tools(client, upstream)
    with granted.client() as client:
        for_a_granted_user = offered_tools(client, upstream)
    with admin_account.client() as client:
        for_an_admin = offered_tools(client, upstream)

    assert not AUTOMATION_TOOLS & for_a_user, f"a user without automations got {for_a_user}"
    assert AUTOMATION_TOOLS <= for_a_granted_user, f"a granted user got {for_a_granted_user}"
    assert AUTOMATION_TOOLS <= for_an_admin

    # the admin's global switch takes them from everyone, admins included
    preserve("admin_config")
    with admin.client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        saved = client.post(
            "/api/v1/auths/admin/config", json={**config, "ENABLE_AUTOMATIONS": False}
        )
        assert saved.status_code == 200, saved.text
    with admin_account.client() as client:
        switched_off = offered_tools(client, upstream)
    with granted.client() as client:
        switched_off_for_the_user = offered_tools(client, upstream)
    assert not AUTOMATION_TOOLS & (switched_off | switched_off_for_the_user), (
        f"automations are off, yet the model got {AUTOMATION_TOOLS & switched_off}"
    )


# --- calendar -----------------------------------------------------------------------------------


def test_an_event_is_created_in_the_accounts_local_time(make_user, upstream):
    account = make_user()
    with account.client() as client:
        set_timezone(client, "Europe/Berlin")
        calendar_id = default_calendar_id(client)

    created = call(
        account,
        upstream,
        "manage_calendar_event",
        method="create",
        event={"title": "Dentist", "start": "2026-11-03 09:00", "location": "Main St"},
    )

    assert (created["calendar_id"], created["start"]) == (calendar_id, "2026-11-03 09:00")
    with account.client() as client:
        stored = client.get(f"/api/v1/calendars/events/{created['id']}").json()
    nine_in_berlin = to_ns(dt.datetime(2026, 11, 3, 8, 0, tzinfo=dt.timezone.utc))
    assert stored["start_at"] == nine_in_berlin, "the start was not read as the account's time"
    assert stored["end_at"] - stored["start_at"] == HOUR_NS
    assert (stored["location"], stored["meta"]) == ("Main St", {"alert_minutes": 10})


def shared_calendar(owner, member, permission: str) -> str:
    grant = {"principal_type": "user", "principal_id": member.id, "permission": permission}
    with owner.client() as client:
        created = client.post(
            "/api/v1/calendars/create", json={"name": "Team", "access_grants": [grant]}
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def test_a_shared_calendar_takes_events_only_with_write_access(make_user, upstream):
    owner, reader, writer = make_user(), make_user(), make_user()
    read_only = shared_calendar(owner, reader, "read")
    writable = shared_calendar(owner, writer, "write")

    refused = call(
        reader,
        upstream,
        "manage_calendar_event",
        method="create",
        event={"title": "Kickoff", "start": "2026-11-03 09:00", "calendar_id": read_only},
    )
    accepted = call(
        writer,
        upstream,
        "manage_calendar_event",
        method="create",
        event={
            "title": "Offsite",
            "start": "2026-11-03 09:00",
            "calendar_id": writable,
            "all_day": True,
        },
    )

    assert set(refused) == {"error"} and "Access denied" in refused["error"], (
        f"a read-only member was not refused an event: {refused}"
    )
    assert (accepted["calendar_id"], accepted["all_day"], accepted["end"]) == (
        writable,
        True,
        None,
    )
    with owner.client() as client:
        that_week = events_between(
            client,
            to_ns(dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)),
            to_ns(dt.datetime(2026, 11, 6, tzinfo=dt.timezone.utc)),
        )
    stored = sorted((event["calendar_id"], event["title"]) for event in that_week)
    assert stored == [(writable, "Offsite")], (
        f"the owner's calendars should hold only the writer's event: {stored}"
    )


def test_an_event_is_deleted_only_by_someone_who_may_write_it(make_user, upstream):
    owner, stranger = make_user(), make_user()
    created = call(
        owner,
        upstream,
        "manage_calendar_event",
        method="create",
        event={"title": "Standup", "start": "2026-11-03 09:00"},
    )

    refused = call(stranger, upstream, "manage_calendar_event", method="delete", id=created["id"])
    with owner.client() as client:
        after_refusal = client.get(f"/api/v1/calendars/events/{created['id']}")
    deleted = call(owner, upstream, "manage_calendar_event", method="delete", id=created["id"])

    assert set(refused) == {"error"} and "Access denied" in refused["error"], (
        f"a stranger was not refused deleting an event: {refused}"
    )
    assert after_refusal.status_code == 200, f"a stranger deleted an event: {after_refusal.text}"
    assert deleted == {"status": "success", "message": 'Event "Standup" deleted'}
    with owner.client() as client:
        assert client.get(f"/api/v1/calendars/events/{created['id']}").status_code == 404


def test_an_unparseable_start_is_reported(make_user, upstream):
    result = call(
        make_user(),
        upstream,
        "manage_calendar_event",
        method="create",
        event={"title": "x", "start": "soonish"},
    )

    assert result["error"].startswith("Invalid start datetime"), result


# --- skills and time ----------------------------------------------------------------------------


@pytest.fixture
def skills(admin, make_user):
    """(reader, shared skill id, private skill id), both made by the admin."""
    reader = make_user()
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    ids = {kind: f"{kind}-{uuid.uuid4().hex[:8]}" for kind in ("shared", "private")}
    with admin.client() as client:
        for kind, skill_id in ids.items():
            created = client.post(
                "/api/v1/skills/create",
                json={
                    "id": skill_id,
                    "name": f"{kind} skill",
                    "content": f"{kind} instructions",
                    "access_grants": [grant] if kind == "shared" else [],
                },
            )
            assert created.status_code == 200, created.text
        yield reader, ids["shared"], ids["private"]
        for skill_id in ids.values():
            client.delete(f"/api/v1/skills/id/{skill_id}/delete")


def test_a_skill_is_loaded_only_when_the_account_may_read_it(skills, upstream):
    reader, shared_id, private_id = skills

    loaded = call(reader, upstream, "view_skill", id=shared_id.upper())
    refused = call(reader, upstream, "view_skill", id=private_id)

    assert (loaded["id"], loaded["name"], loaded["content"]) == (
        shared_id,
        "shared skill",
        "shared instructions",
    ), loaded
    assert refused == {"error": "Access denied"}, f"a private skill was loaded: {refused}"


def test_the_current_time_includes_the_accounts_local_time(make_user, upstream):
    account = make_user()
    with account.client() as client:
        set_timezone(client, "Asia/Tokyo")

    now = call(account, upstream, "get_current_timestamp")

    assert now["user_timezone"] == "Asia/Tokyo"
    assert now["user_local_iso"].endswith("+09:00")
    local = dt.datetime.fromisoformat(now["user_local_iso"])
    assert int(local.timestamp()) == now["current_timestamp"]


# --- notify -------------------------------------------------------------------------------------


@pytest.mark.slow
def test_notify_delivers_to_the_default_target(instance_with, preserve, listener):
    fetching = instance_with(LOCAL_WEB_FETCH)
    preserve("admin_config", "permissions", on=fetching)
    with admin_of(fetching).client() as client:
        config = client.get("/api/v1/auths/admin/config").json()
        client.post(
            "/api/v1/auths/admin/config", json={**config, "ENABLE_USER_WEBHOOKS": True}
        ).raise_for_status()
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["webhooks"] = True
        client.post("/api/v1/users/default/permissions", json=permissions).raise_for_status()
    listener.route("POST", "/hook", json_answer({}))
    account = create_user(fetching)
    with account.client() as client:
        target = {"id": "phone", "config": {"url": f"{listener.base_url}/hook"}}
        client.post("/api/v1/notifications/targets", json=target).raise_for_status()

    sent = call(account, fetching.upstream, "notify", message="kettle is on", title="Home")
    missing = call(account, fetching.upstream, "notify", message="x", target="pager")

    assert sent == "Notification sent to phone."
    [delivered] = listener.requests_to("/hook")
    assert delivered.json() == {
        "action": "notify",
        "user_id": account.id,
        "message": "kettle is on",
        "title": "Home",
    }
    assert missing == "Notification failed: Notification target not found"
