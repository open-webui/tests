"""Journey: a sub-agent runs on after the reply ends and reports back into its chat.

The model's delegation call returns a dispatch handle at once, so the reply ends while the
sub-agent works on, registered as a running task of its own chat. When it finishes, its report is
stored in the parent chat as an internal user message that follows the reply which dispatched it,
and the model continues from it without the person sending anything. A report that arrives while
the reply is still written waits for it. The admin's background limit refuses a delegation over
the cap at once and frees its slot when a sub-agent ends, and neither the concurrent limit nor a
second chat holds a sub-agent back or mixes the reports. Stopping a sub-agent through its task
lists it as interrupted and a failing one as failed.

Since dev 8522af2d6 every delegation from a chat works this way: the switch for background
sub-agents and the delegation's `background` argument are gone, and the background limit is the
one the admin sets for them. The test of a background call with the switch off went with it.

The chat's stored current message follows the report's follow-up reply, which the open page
reads when the server tells it to reload. Before PR #31576 it kept pointing at the earlier reply
until the follow-up's first save, so the page showed neither the report nor the follow-up until it
was reloaded (open-webui/open-webui#31566). The test deletes the chat's model while the sub-agent
works, so the follow-up fails before any save of its own and only the storing of the report can
set the pointer.

A report that came while the answer to a later question was still written was attached to the
answer before it and hid that question (open-webui/open-webui#31507, fixed by PR #31557).

A report that came while a later reply waited for the person's answer (Ask User) or a tool
approval started a reply of its own at once on v0.14.0, which could not see the open question
(open-webui/open-webui#36402, fixed on dev by bff833f38). The report now waits and is answered
once, after the answer, on the same line. Passes on dev 3e3c45ee0 and fails there with the
waiting check of bff833f38 removed in a backend copy (the report is answered while the question
is open).

`test_a_background_limit_of_one_refuses_the_next_delegation_and_frees_the_slot_afterwards`,
`test_a_concurrent_limit_of_one_does_not_hold_background_subagents_back`,
`test_a_failing_background_subagent_is_reported_with_its_error`,
`test_a_report_that_arrives_before_a_later_answer_ends_follows_the_answer_that_dispatched_it`,
`test_a_report_that_arrives_while_the_reply_is_written_waits_for_it`,
`test_a_stopped_background_subagent_is_reported_as_interrupted_and_the_chat_continues`,
`test_the_finished_report_follows_the_reply_that_dispatched_it_and_the_model_continues`,
`test_the_reply_ends_with_a_dispatch_handle_while_the_subagent_runs_on`,
`test_the_stored_chat_points_at_the_follow_up_once_the_report_is_stored` and
`test_two_chats_of_one_account_each_get_only_their_own_report` are red on dev 62f70a844: since
de73bb830 a chat request whose reply message is already stored in the chat, the way automations,
sub-agents and timers prepare their reply, is refused with 409 and the reply is never written
(open-webui/open-webui#32066, fixed by 641c82df1).

`test_a_background_limit_of_zero_means_the_default_and_refuses_nothing` (two of three runs on dev
93fc3fcb7) and `test_an_unlimited_background_setting_lets_every_delegation_through` (three of three
on dev 896056690, none on de73bb830^) are red for the same reason.

Since f0cc1bb86 the limits default to none and the settings refuse a limit of 0, which the
documentation up to v0.12.5 named a way back to the default. An instance whose environment or
saved settings still hold 0 answers the Sub-agents settings with HTTP 500 on dev d22c4449c, so
`test_a_limit_of_zero_kept_from_an_older_release_still_loads_and_refuses_nothing` fails there
and passes on dev 3e50233b1 and with 0 read as no limit in a backend copy.

Discriminates: passes on dev a5bc78300; the two tests named above fail on dev 176d31d1d, before
their fixes. In backend copies each test turns red with its edit: the dispatch made to wait for the
sub-agent, the sub-agent left out of the running tasks, the report not stored, stored without its
metadata or under the wrong reply, the report never continuing the chat, a pending report dropped,
the cap ignored, never released, applied to the unlimited setting or to a limit of zero, the stop
not reaching the task, the failure not reported, the concurrent limit applied to background work
and the parent's id mixed up between chats. Passes on dev 9d19883f1 without the switch, and on dev
5168c0b61 after ac43aee1b dropped the hyphen from the cancelled error text.

Regression open-webui/open-webui#35056: deleting a folder with its chats, or all chats, left
their sub-agents running, and a running one kept the only background slot, so the next
delegation was refused. Red on dev 893584700 for those two cases until the fix merges; deleting
the chat itself passes there.

`test_the_report_reply_keeps_the_chats_controls_and_the_subagent_keeps_its_own`: the lead's reply
to a finished sub-agent's report dropped the chat's Chat Controls, so the temperature and max
tokens set there never reached the provider (open-webui/open-webui#35667). Red on dev f1bcf9369,
green with the fix of #35667. The sub-agent itself, which may run another model, keeps its own
model's settings on both; it turns red with the chat's settings handed to the sub-agent as well.

`test_locking_a_user_out_stops_their_subagent_and_frees_the_background_slot`: archiving a user
or setting them to pending left their sub-agent running, or waiting for approval for good, so it
kept the only background slot (open-webui/open-webui#36245). Red on dev 812bb3864 (the
sub-agent's run is still listed after the lockout) until the fix merges.

`test_archiving_an_account_stops_background_subagent_followup_delivery`: archiving an account
while its background sub-agent runs stops `process_pending_internal_messages` (`f5909e2cf`) from
starting a follow-up completion in the parent chat. Turns red if `not user.archived_at` is dropped
from `is_verified_user` (the follow-up reaches the model provider and appends an assistant reply).

Regression open-webui/open-webui#37382, #37383, #37384 and #37385 (fixed by 7d3845bee7, #37394):
archiving a chat or all chats now stops and archives its sub-agents, drops late reports and
refuses cross-chat messages to archived chats while unarchiving (or moving into a folder)
unarchives its sub-agents too; waking a finished sub-agent keeps its parent folder's system
prompt and attached knowledge and enforces both `SUBAGENTS_MAX_ITERATIONS` and
`SUBAGENTS_MAX_ASYNC`; and a message queued while a sub-agent's current turn fails starts a new
reply so the message is still answered. Passes on dev 6d6b9a4720 and fails on 7d3845bee7^.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
import uuid

import pytest

from harness import upstream as reply
from harness.actors import give_access_back, lock_out, sign_in
from harness.backends import wait_until
from harness.chat import ask, send_message, wait_for_reply
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.subagents import delegated, report_of
from harness.tool_calls import without_hidden_calls
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
QUESTION = {
    "id": "plan",
    "header": "Plan",
    "question": "Which plan fits you best?",
    "options": [
        {"label": "Basic", "description": "cheap"},
        {"label": "Pro", "description": "fast"},
    ],
}
CONCURRENT_ENV = {"ENABLE_SUBAGENTS": "true", "SUBAGENTS_MAX_CONCURRENT": "1"}
# a limit of 0 was valid up to v0.12.5 and meant the default
ZERO_LIMITS_ENV = {
    "ENABLE_SUBAGENTS": "true",
    "SUBAGENTS_MAX_CONCURRENT": "0",
    "SUBAGENTS_MAX_ASYNC": "0",
}


@pytest.fixture
def background_on(admin, preserve):
    """`background_on(SUBAGENTS_MAX_ASYNC=1)` turns sub-agents on with a background limit."""
    preserve(SUBAGENTS)

    def switch_on(**settings) -> None:
        with admin.client() as client:
            current = client.get(SUBAGENTS[0]).json()
            body = {**current, "ENABLE_SUBAGENTS": True, **settings}
            client.post(SUBAGENTS[1], json=body).raise_for_status()

    return switch_on


def unique(label: str) -> str:
    return f"{label} {uuid.uuid4().hex[:8]}"


def dispatch(task: str, prompt: str, **arguments) -> reply.Reply:
    return reply.tool_call(
        "delegate_task",
        {"task": task, **arguments},
        match=reply.answering(prompt),
    )


def history_of(client, chat_id: str) -> dict:
    stored = client.get(f"/api/v1/chats/{chat_id}")
    stored.raise_for_status()
    return stored.json()["chat"]["history"]


def wait_for_message(client, chat_id: str, condition, timeout: float = 60.0) -> dict:
    """The first stored message that satisfies `condition`."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for message in history_of(client, chat_id)["messages"].values():
            if condition(message):
                return message
        time.sleep(0.1)
    raise AssertionError(f"no stored message of chat {chat_id} ever satisfied the condition")


def wait_for_request(upstream, condition, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for body in upstream.chat_requests():
            if condition(body):
                return body
        time.sleep(0.1)
    raise AssertionError("the model never got the request")


def wait_for_subagent_finish(client, upstream, prompt: str, answer: str) -> None:
    """Wait until the delegated sub-agent's own chat has finished while the lead is still held."""
    follow_up = wait_for_request(
        upstream,
        lambda body: (
            reply.answering(prompt)(body)
            and any(entry.get("role") == "tool" for entry in reply.conversation(body))
        ),
    )
    tool_results = [
        entry["content"] for entry in reply.conversation(follow_up) if entry.get("role") == "tool"
    ]
    sub_id = json.loads(tool_results[-1])["subagent_chat_id"]
    wait_for_message(client, sub_id, finished_reply(answer))
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if not client.get(f"/api/v1/chats/{sub_id}/runs").json()["run_ids"]:
            return
        time.sleep(0.05)
    raise AssertionError(f"sub-agent {sub_id} run never cleared")


def finished_reply(text: str):
    return lambda message: (
        message["role"] == "assistant" and message.get("done") and message["content"] == text
    )


def dispatch_handles(message: dict) -> list[dict]:
    outputs = [
        item
        for item in without_hidden_calls(message["output"])
        if item["type"] == "function_call_output"
    ]
    return [json.loads(item["output"][0]["text"]) for item in outputs]


def two_dispatches(tasks: list[str], prompt: str) -> reply.Reply:
    calls = [
        {
            "id": f"call_{number}",
            "type": "function",
            "function": {
                "name": "delegate_task",
                "arguments": json.dumps({"task": task}),
            },
        }
        for number, task in enumerate(tasks)
    ]
    return reply.Reply(tool_calls=calls, match=reply.answering(prompt))


def reports_in(client, chat_id: str) -> list[dict]:
    return [
        message
        for message in history_of(client, chat_id)["messages"].values()
        if (message.get("meta") or {}).get("type") == "subagent"
    ]


def test_the_reply_ends_with_a_dispatch_handle_while_the_subagent_runs_on(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("audit the archive")
    checked = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("done auditing", hold=checked, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("The audit is in.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)

            [handle] = dispatch_handles(stored)
            assert (handle["status"], handle["mode"], handle["task"]) == (
                "dispatched",
                "background",
                task,
            )
            assert stored["content"] == "Handed over."
            sub_id = handle["subagent_chat_id"]
            assert client.get(f"/api/v1/chats/{sub_id}/runs").json()["run_ids"] != []
            assert reports_in(client, turn.chat_id) == []
            assert [chat["id"] for chat in client.get("/api/v1/chats/").json()] == [turn.chat_id]

            checked.set()
            wait_for_message(client, turn.chat_id, finished_reply("The audit is in."))
            assert client.get(f"/api/v1/chats/{sub_id}/runs").json()["run_ids"] == []
    finally:
        checked.set()


def test_the_finished_report_follows_the_reply_that_dispatched_it_and_the_model_continues(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("read the ledger")
    answer = unique("the ledger is in March")
    upstream.queue(
        dispatch(task, prompt, context="look at the year 2024"),
        reply.text(answer, match=reply.answering(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("March it is.", match=report_of(task)),
    )
    with make_user().client() as client:
        turn, stored = ask(client, prompt)
        [handle] = dispatch_handles(stored)
        wait_for_message(client, turn.chat_id, finished_reply("March it is."))
        [report] = reports_in(client, turn.chat_id)
        continuation = [r for r in upstream.chat_requests() if report_of(task)(r)][0]

    assert report["role"] == "user"
    assert report["parentId"] == turn.assistant_message_id
    assert report["meta"] == {
        "internal": True,
        "type": "subagent",
        "delegation_id": handle["delegation_id"],
        "subagent_chat_id": handle["subagent_chat_id"],
    }
    for line in (
        f"[ASYNC SUBAGENT COMPLETE - {handle['delegation_id']}]",
        f"Original task: {task}",
        "Context provided: look at the year 2024",
        f"Subagent chat: {handle['subagent_chat_id']}",
        "Status: completed",
        answer,
    ):
        assert line in report["content"]
    sent = reply.conversation(continuation)
    assert [entry["role"] for entry in sent][-3:] == ["tool", "assistant", "user"]
    assert sent[-1]["content"] == report["content"]


def test_a_report_that_arrives_while_the_reply_is_written_waits_for_it(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("look it up")
    parent_held = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("found it", match=delegated(task)),
        reply.text("Handed over.", hold=parent_held, match=reply.answering(prompt)),
        reply.text("Looked up.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            turn = send_message(client, prompt)
            wait_for_subagent_finish(client, upstream, prompt, "found it")
            parent_held.set()
            stored = wait_for_reply(client, turn)
            wait_for_message(client, turn.chat_id, finished_reply("Looked up."))
            [report] = reports_in(client, turn.chat_id)
    finally:
        parent_held.set()

    assert stored["content"] == "Handed over."
    assert report["parentId"] == turn.assistant_message_id
    assert len([r for r in upstream.chat_requests() if report_of(task)(r)]) == 1


def _create_preset(client) -> str:
    model_id = f"report-{uuid.uuid4().hex[:8]}"
    created = client.post(
        "/api/v1/models/create",
        json={
            "id": model_id,
            "base_model_id": MOCK_MODEL_ID,
            "name": model_id,
            "meta": {},
            "params": {},
        },
    )
    assert created.status_code == 200, created.text
    client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    return model_id


def test_the_stored_chat_points_at_the_follow_up_once_the_report_is_stored(
    background_on, make_user, upstream
):
    """The chat's model is deleted while the sub-agent works, so the follow-up fails before its
    own first save and nothing but the storing of the report can set the current message."""
    background_on()
    prompt, task = unique("hand this over"), unique("look it up")
    model_deleted = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("found it", hold=model_deleted, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
    )
    try:
        with make_user(role="admin").client() as client:
            model_id = _create_preset(client)
            turn, _ = ask(client, prompt, model=model_id)
            wait_for_request(upstream, delegated(task))
            deleted = client.post("/api/v1/models/model/delete", json={"id": model_id})
            assert deleted.status_code == 200, deleted.text
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            model_deleted.set()
            wait_for_message(
                client,
                turn.chat_id,
                lambda message: (
                    (message.get("meta") or {}).get("type") == "subagent"
                    and bool(message["childrenIds"])
                ),
            )
            stored = client.get(f"/api/v1/chats/{turn.chat_id}").json()
    finally:
        model_deleted.set()

    history = stored["chat"]["history"]
    assert history["messages"][history["currentId"]]["role"] == "assistant"
    assert stored["current_message_id"] == history["currentId"], (
        "the chat's current message still points at the earlier reply, so the open page keeps "
        "showing it instead of the report and the follow-up"
    )


def test_a_report_that_arrives_before_a_later_answer_ends_follows_the_answer_that_dispatched_it(
    background_on, make_user, upstream
):
    """open-webui/open-webui#31507: the report hung under the earlier answer and hid the turn."""
    background_on()
    first, prompt, task = unique("first question"), unique("hand this over"), unique("look it up")
    parent_held = threading.Event()
    upstream.queue(
        reply.text("First answer.", match=reply.answering(first)),
        dispatch(task, prompt),
        reply.text("found it", match=delegated(task)),
        reply.text("Handed over.", hold=parent_held, match=reply.answering(prompt)),
        reply.text("Looked up.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            opened, _ = ask(client, first)
            second = send_message(
                client,
                prompt,
                chat_id=opened.chat_id,
                parent_id=opened.assistant_message_id,
                history=[
                    {"role": "user", "content": first},
                    {"role": "assistant", "content": "First answer."},
                ],
            )
            wait_for_subagent_finish(client, upstream, prompt, "found it")
            parent_held.set()
            wait_for_reply(client, second)
            wait_for_message(client, opened.chat_id, finished_reply("Looked up."))
            history = history_of(client, opened.chat_id)
    finally:
        parent_held.set()

    [report] = [
        m for m in history["messages"].values() if (m.get("meta") or {}).get("type") == "subagent"
    ]
    assert report["parentId"] == second.assistant_message_id, (
        "the report was attached to the earlier answer, so the chat now shows a branch without "
        "the second question"
    )
    shown, cursor = [], history["currentId"]
    while cursor:
        shown.append(history["messages"][cursor]["content"])
        cursor = history["messages"][cursor]["parentId"]
    assert prompt in shown


def waits_for_the_person(message: dict) -> bool:
    return any(
        item.get("call_id") == "call_wait" and item.get("status") == "pending"
        for item in message.get("output") or []
    )


@pytest.mark.parametrize("waits_for", ["answer", "approval"])
def test_a_report_that_arrives_while_a_later_reply_waits_for_the_person_is_answered_after_it(
    background_on, admin, preserve, make_user, upstream, waits_for
):
    """open-webui/open-webui#36402: the report was answered while the question was still open."""
    background_on()
    first, prompt, task = (
        unique("hand this over"),
        unique("then check with me"),
        unique("look it up"),
    )
    if waits_for == "approval":
        preserve(CHAT_CONFIG)
        with admin.client() as client:
            current = client.get(CHAT_CONFIG[0]).json()
            saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
            assert saved.status_code == 200, saved.text
        waiting_call = reply.tool_call(
            "get_current_timestamp", {}, "call_wait", match=reply.answering(prompt)
        )
        resolution = {"call_id": "call_wait", "action": "approve"}
        options = {"params": {"tool_approval_mode": "ask"}}
    else:
        waiting_call = reply.tool_call(
            "ask_user", {"questions": [QUESTION]}, "call_wait", match=reply.answering(prompt)
        )
        answer = {"type": "option", "option_index": 1, "label": "Pro", "description": "fast"}
        resolution = {"call_id": "call_wait", "action": "answer", "answers": {"plan": answer}}
        options = {}
    question_open = threading.Event()
    upstream.queue(
        dispatch(task, first),
        reply.text("found it", hold=question_open, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(first)),
        waiting_call,
        reply.text("Done with that.", match=reply.answering(prompt)),
        reply.text("Looked up.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            opened, _ = ask(client, first)
            second = send_message(
                client,
                prompt,
                chat_id=opened.chat_id,
                parent_id=opened.assistant_message_id,
                history=[
                    {"role": "user", "content": first},
                    {"role": "assistant", "content": "Handed over."},
                ],
                **options,
            )
            wait_for_message(client, opened.chat_id, waits_for_the_person)
            question_open.set()
            wait_for_message(
                client, opened.chat_id, lambda m: (m.get("meta") or {}).get("type") == "subagent"
            )
            time.sleep(1)  # nothing may answer the report while the question is open
            answered_early = [r for r in upstream.chat_requests() if report_of(task)(r)]

            resolved = client.post(
                f"/api/v1/chats/{opened.chat_id}/messages/{second.assistant_message_id}/resolve",
                json=resolution,
            )
            assert resolved.status_code == 200, resolved.text
            assert wait_for_reply(client, second)["content"] == "Done with that."
            wait_for_message(client, opened.chat_id, finished_reply("Looked up."))
            history = history_of(client, opened.chat_id)
    finally:
        question_open.set()

    assert answered_early == [], (
        f"the report was answered while the {waits_for} was still open (#36402)"
    )
    [continuation] = [r for r in upstream.chat_requests() if report_of(task)(r)]
    sent = reply.conversation(continuation)
    assert [entry["role"] for entry in sent][-3:] == ["tool", "assistant", "user"], (
        f"the report was not answered after the {waits_for} and its reply (#36402): "
        f"{[entry['role'] for entry in sent]}"
    )
    assert sent[-3]["tool_call_id"] == "call_wait" and sent[-2]["content"] == "Done with that.", (
        f"the model got the report without the {waits_for} and its reply before it: {sent[-3:]}"
    )
    if waits_for == "answer":
        assert "Pro" in sent[-3]["content"], f"the model never got the answer: {sent[-3]}"
    else:
        assert not sent[-3]["content"].startswith("Error"), f"the tool did not run: {sent[-3]}"
    [report] = [
        m for m in history["messages"].values() if (m.get("meta") or {}).get("type") == "subagent"
    ]
    shown, cursor = [], history["currentId"]
    while cursor:
        shown.append(history["messages"][cursor]["content"])
        cursor = history["messages"][cursor]["parentId"]
    assert list(reversed(shown)) == [
        first,
        "Handed over.",
        prompt,
        "Done with that.",
        report["content"],
        "Looked up.",
    ], f"the chat does not read as one line after the {waits_for} (#36402): {shown[::-1]}"
    branches = history["messages"][opened.assistant_message_id]["childrenIds"]
    assert branches == [second.user_message_id], (
        f"the earlier reply kept {len(branches)} branches after the {waits_for} (#36402)"
    )


def tool_outputs(message: dict) -> list[str]:
    outputs = [
        item
        for item in without_hidden_calls(message["output"])
        if item["type"] == "function_call_output"
    ]
    return [item["output"][0]["text"] for item in outputs]


def test_a_background_limit_of_one_refuses_the_next_delegation_and_frees_the_slot_afterwards(
    background_on, make_user, upstream
):
    background_on(SUBAGENTS_MAX_ASYNC=1)
    prompt, later = unique("split this up"), unique("one more thing")
    tasks = [unique("first errand"), unique("second errand"), unique("third errand")]
    checked = threading.Event()
    upstream.queue(
        two_dispatches(tasks[:2], prompt),
        *[reply.text("done", hold=checked, match=delegated(task)) for task in tasks[:2]],
        reply.text("done", match=delegated(tasks[2])),
        reply.text("Two were asked for.", match=reply.answering(prompt)),
        reply.text("One came back.", match=lambda body: any(report_of(t)(body) for t in tasks[:2])),
        dispatch(tasks[2], later),
        reply.text("Third sent off.", match=reply.answering(later)),
        reply.text("Third came back.", match=report_of(tasks[2])),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)
            outputs = tool_outputs(stored)
            assert len(outputs) == 2
            refused = [text for text in outputs if text.startswith("Error:")]
            assert refused == [
                "Error: Async subagent capacity reached (1 running). "
                "Wait for one to finish or increase subagents.max_async."
            ]
            dispatched = [json.loads(text) for text in outputs if not text.startswith("Error:")]
            assert [handle["status"] for handle in dispatched] == ["dispatched"]
            checked.set()
            wait_for_message(client, turn.chat_id, finished_reply("One came back."))

            again = send_message(
                client,
                later,
                chat_id=turn.chat_id,
                parent_id=history_of(client, turn.chat_id)["currentId"],
            )
            [handle] = dispatch_handles(wait_for_reply(client, again))
            assert handle["status"] == "dispatched"
            wait_for_message(client, turn.chat_id, finished_reply("Third came back."))
    finally:
        checked.set()


def delete_the_chat(client, chat_id: str):
    return client.delete(f"/api/v1/chats/{chat_id}")


def delete_its_folder(client, chat_id: str):
    created = client.post("/api/v1/folders/", json={"name": unique("Folder")})
    assert created.status_code == 200, created.text
    folder_id = created.json()["id"]
    moved = client.post(f"/api/v1/chats/{chat_id}/folder", json={"folder_id": folder_id})
    assert moved.status_code == 200, moved.text
    return client.delete(f"/api/v1/folders/{folder_id}", params={"delete_contents": True})


def delete_all_chats(client, chat_id: str):
    return client.delete("/api/v1/chats/")


@pytest.mark.parametrize(
    "delete",
    [delete_the_chat, delete_its_folder, delete_all_chats],
    ids=["the chat", "its folder with its chats", "all chats"],
)
def test_deleting_the_chat_stops_its_subagent_and_frees_the_background_slot(
    delete, background_on, admin, make_user, upstream
):
    """The folder and all-chats cases are open-webui/open-webui#35056."""
    background_on(SUBAGENTS_MAX_ASYNC=1)
    prompt, task = unique("hand this over"), unique("watch the queue")
    later, next_task = unique("one more thing"), unique("second errand")
    never_answered = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("never used", hold=never_answered, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        dispatch(next_task, later),
        reply.text("done", match=delegated(next_task)),
        reply.text("Sent off.", match=reply.answering(later)),
        reply.text("It came back.", match=report_of(next_task)),
    )
    try:
        with make_user().client() as client, admin.client() as admin_client:
            turn, stored = ask(client, prompt)
            [handle] = dispatch_handles(stored)
            wait_for_request(upstream, delegated(task))
            running = client.get(f"/api/v1/chats/{handle['subagent_chat_id']}/runs").json()
            assert running["run_ids"], "the sub-agent has no task to stop"

            deleted = delete(client, turn.chat_id)
            assert deleted.status_code == 200 and deleted.json() is True, deleted.text

            listed = set(admin_client.get("/api/v1/runs").json()["runs"])
            still_running = listed & set(running["run_ids"])
            assert not still_running, (
                f"the deleted chat's sub-agent kept running: tasks {sorted(still_running)} listed"
            )
            next_turn, next_stored = ask(client, later)
            assert tool_outputs(next_stored)[0].startswith("{"), (
                "the deleted chat's sub-agent still held the only background slot: "
                f"{tool_outputs(next_stored)}"
            )
            wait_for_message(client, next_turn.chat_id, finished_reply("It came back."))
    finally:
        never_answered.set()


def test_deleting_a_user_stops_their_subagent_and_frees_the_background_slot(
    background_on, admin, make_user, upstream
):
    """Regression open-webui/open-webui#35060: deleting a user left their sub-agent running."""
    background_on(SUBAGENTS_MAX_ASYNC=1)
    prompt, task = unique("hand this over"), unique("watch the queue")
    later, next_task = unique("one more thing"), unique("second errand")
    never_answered = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("never used", hold=never_answered, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        dispatch(next_task, later),
        reply.text("done", match=delegated(next_task)),
        reply.text("Sent off.", match=reply.answering(later)),
        reply.text("It came back.", match=report_of(next_task)),
    )
    leaving = make_user()
    try:
        with (
            leaving.client() as client,
            make_user().client() as other_client,
            admin.client() as admin_client,
        ):
            turn, stored = ask(client, prompt)
            [handle] = dispatch_handles(stored)
            wait_for_request(upstream, delegated(task))
            running = client.get(f"/api/v1/chats/{handle['subagent_chat_id']}/runs").json()
            assert running["run_ids"], "the sub-agent has no task to stop"

            deleted = admin_client.delete(f"/api/v1/users/{leaving.id}")
            assert deleted.status_code == 200 and deleted.json() is True, deleted.text
            assert admin_client.get(f"/api/v1/chats/{turn.chat_id}").status_code != 200

            listed = set(admin_client.get("/api/v1/runs").json()["runs"])
            still_running = listed & set(running["run_ids"])
            assert not still_running, (
                f"the deleted user's sub-agent kept running: tasks {sorted(still_running)} listed"
            )
            next_turn, next_stored = ask(other_client, later)
            assert tool_outputs(next_stored)[0].startswith("{"), (
                "the deleted user's sub-agent still held the only background slot: "
                f"{tool_outputs(next_stored)}"
            )
            wait_for_message(other_client, next_turn.chat_id, finished_reply("It came back."))
    finally:
        never_answered.set()


CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")


def listed_runs(admin_client) -> set[str]:
    return set(admin_client.get("/api/v1/runs").json()["runs"])


def waits_for_approval(message: dict) -> bool:
    return message["role"] == "assistant" and any(
        item.get("type") == "function_call" and item.get("status") == "pending"
        for item in message.get("output") or []
    )


def ask_before_tool_calls(admin, preserve) -> dict:
    """Turn on Tool Permissions; returns the request options of a chat in Ask mode."""
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200 and saved.json()["ENABLE_TOOL_PERMISSIONS"], saved.text
    return {"params": {"tool_approval_mode": "ask"}}


@pytest.mark.regression
@pytest.mark.parametrize(
    ("how", "state"),
    [("archived", "running"), ("pending", "running"), ("archived", "waiting for approval")],
)
def test_locking_a_user_out_stops_their_subagent_and_frees_the_background_slot(
    how, state, instance, background_on, admin, make_user, upstream, preserve
):
    """Regression test for #36245: archiving a user or setting them to pending cancels their
    sub-agent, running or waiting for approval, frees its background slot and starts no reply in
    their chat, also once the access is back."""
    background_on(SUBAGENTS_MAX_ASYNC=1)
    prompt, task = unique("hand this over"), unique("watch the queue")
    later, next_task = unique("one more thing"), unique("second errand")
    never_answered = threading.Event()
    if state == "running":
        options = {}
        sub_agent_work = reply.text("never used", hold=never_answered, match=delegated(task))
    else:
        options = ask_before_tool_calls(admin, preserve)
        sub_agent_work = reply.tool_call("get_current_timestamp", {}, match=delegated(task))
    upstream.queue(
        dispatch(task, prompt),
        sub_agent_work,
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("The queue is fine.", match=report_of(task)),
        dispatch(next_task, later),
        reply.text("done", match=delegated(next_task)),
        reply.text("Sent off.", match=reply.answering(later)),
        reply.text("It came back.", match=report_of(next_task)),
    )
    owner = make_user()
    try:
        with (
            owner.client() as client,
            make_user().client() as other_client,
            admin.client() as admin_client,
        ):
            turn = send_message(client, prompt, **options)
            if options:
                wait_for_message(client, turn.chat_id, waits_for_approval)
                resolved = client.post(
                    f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
                    json={"call_id": "call_1", "action": "approve"},
                )
                assert resolved.status_code == 200, resolved.text
            [handle] = dispatch_handles(wait_for_reply(client, turn))
            sub_chat_id = handle["subagent_chat_id"]
            if options:
                wait_for_message(client, sub_chat_id, waits_for_approval)
            else:
                wait_for_request(upstream, delegated(task))
            running = set(client.get(f"/api/v1/chats/{sub_chat_id}/runs").json()["run_ids"])
            assert running, "the sub-agent has no task to stop"

            lock_out(admin_client, owner, how)
            stopped = wait_until(lambda: not listed_runs(admin_client) & running, timeout=10)
            assert stopped, (
                f"the {how} user's sub-agent ({state}) kept running: runs "
                f"{sorted(listed_runs(admin_client) & running)} still listed (#36245)"
            )
            next_turn, next_stored = ask(other_client, later)
            assert tool_outputs(next_stored)[0].startswith("{"), (
                f"the {how} user's sub-agent ({state}) still held the only background slot: "
                f"{tool_outputs(next_stored)}"
            )
            wait_for_message(other_client, next_turn.chat_id, finished_reply("It came back."))

            give_access_back(admin_client, owner, how)
            never_answered.set()
    finally:
        never_answered.set()

    owner = dataclasses.replace(owner, token=sign_in(instance, owner.email, owner.password))
    with owner.client() as client:
        time.sleep(1.0)  # a sub-agent started again would reach the model within this time
        sub_runs = client.get(f"/api/v1/chats/{sub_chat_id}/runs").json()["run_ids"]
        assert sub_runs == [], f"the sub-agent runs again after the access came back: {sub_runs}"
        [sub_reply] = [
            message
            for message in history_of(client, sub_chat_id)["messages"].values()
            if message["role"] == "assistant"
        ]
        assert sub_reply.get("done"), f"the sub-agent's chat still shows it working: {sub_reply}"
        follow_ups = [
            message
            for message in history_of(client, turn.chat_id)["messages"].values()
            if message["role"] == "assistant" and message["id"] != turn.assistant_message_id
        ]
    assert follow_ups == [], f"a reply was added to the {how} user's chat: {follow_ups}"
    reported = [body for body in upstream.chat_requests() if report_of(task)(body)]
    assert reported == [], f"the {how} user's sub-agent started {len(reported)} reply(s)"
    asked = [body for body in upstream.chat_requests() if delegated(task)(body)]
    assert len(asked) == 1, f"the sub-agent asked the model {len(asked)} times"


def test_archiving_an_account_stops_background_subagent_followup_delivery(
    background_on, admin, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("audit while archiving")
    archived_event = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("done auditing", hold=archived_event, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("The audit is in.", match=report_of(task)),
    )
    owner = make_user()
    try:
        with owner.client() as client, admin.client() as admin_client:
            turn, stored = ask(client, prompt)
            [handle] = dispatch_handles(stored)
            wait_for_request(upstream, delegated(task))

            archived = admin_client.post(f"/api/v1/users/{owner.id}/archive")
            assert archived.status_code == 200 and archived.json()["archived_at"], archived.text
            archived_event.set()

            wait_for_message(
                admin_client,
                turn.chat_id,
                lambda message: (message.get("meta") or {}).get("type") == "subagent",
            )
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                runs = admin_client.get("/api/v1/runs").json()["runs"]
                if handle["delegation_id"] not in runs:
                    break
                time.sleep(0.1)
            else:
                raise AssertionError(
                    f"sub-agent run {handle['delegation_id']} never cleared after finishing"
                )
            # margin for any stray async follow-up task after the sub-agent run cleared
            time.sleep(2.0)
            [report] = reports_in(admin_client, turn.chat_id)
    finally:
        archived_event.set()

    follow_ups = [body for body in upstream.chat_requests() if report_of(task)(body)]
    assert follow_ups == [], (
        f"an archived account's sub-agent report triggered {len(follow_ups)} follow-up call(s)"
    )
    assert report.get("childrenIds") == [], (
        f"an archived account's sub-agent report started a follow-up reply: {report}"
    )


def test_an_unlimited_background_setting_lets_every_delegation_through(
    background_on, make_user, upstream
):
    background_on(SUBAGENTS_MAX_ASYNC=-1)
    prompt = unique("split this up")
    tasks = [unique("first errand"), unique("second errand"), unique("third errand")]
    calls = [
        {
            "id": f"call_{number}",
            "type": "function",
            "function": {
                "name": "delegate_task",
                "arguments": json.dumps({"task": task}),
            },
        }
        for number, task in enumerate(tasks)
    ]
    checked = threading.Event()
    upstream.queue(
        reply.Reply(tool_calls=calls, match=reply.answering(prompt)),
        *[reply.text("done", hold=checked, match=delegated(task)) for task in tasks],
        reply.text("Three sent off.", match=reply.answering(prompt)),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)
            delete_the_chat(client, turn.chat_id)
    finally:
        checked.set()

    assert [handle["status"] for handle in dispatch_handles(stored)] == ["dispatched"] * 3


def test_a_background_limit_of_zero_means_the_default_and_refuses_nothing(
    background_on, make_user, upstream
):
    background_on(SUBAGENTS_MAX_ASYNC=0)
    prompt = unique("split this up")
    tasks = [unique("first errand"), unique("second errand")]
    checked = threading.Event()
    upstream.queue(
        two_dispatches(tasks, prompt),
        *[reply.text("done", hold=checked, match=delegated(task)) for task in tasks],
        reply.text("Two sent off.", match=reply.answering(prompt)),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)
            delete_the_chat(client, turn.chat_id)
    finally:
        checked.set()

    handles = dispatch_handles(stored)
    assert [handle["status"] for handle in handles] == ["dispatched"] * 2, handles


@pytest.mark.slow
def test_a_limit_of_zero_kept_from_an_older_release_still_loads_and_refuses_nothing(instance_with):
    """open-webui/open-webui#33609: a 0 left from an older release broke the Sub-agents settings."""
    from harness.actors import admin_of, create_user

    launched = instance_with(ZERO_LIMITS_ENV)
    with admin_of(launched).client() as client:
        loaded = client.get(SUBAGENTS[0])
    assert loaded.status_code == 200, f"the Sub-agents settings failed to load: {loaded.text}"

    prompt = unique("split this up")
    tasks = [unique("first errand"), unique("second errand")]
    checked = threading.Event()
    launched.upstream.queue(
        two_dispatches(tasks, prompt),
        *[reply.text("done", hold=checked, match=delegated(task)) for task in tasks],
        reply.text("Two sent off.", match=reply.answering(prompt)),
    )
    try:
        with create_user(launched).client() as client:
            turn, stored = ask(client, prompt)
            delete_the_chat(client, turn.chat_id)
    finally:
        checked.set()

    handles = dispatch_handles(stored)
    assert [handle["status"] for handle in handles] == ["dispatched"] * 2, handles


def test_a_stopped_background_subagent_is_reported_as_interrupted_and_the_chat_continues(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("watch the queue")
    cancelled = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("never used", hold=cancelled, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("It was stopped.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)
            [handle] = dispatch_handles(stored)
            sub_id = handle["subagent_chat_id"]
            # stopped earlier, the report (which names the task) would take the helper's reply
            wait_for_request(upstream, delegated(task))

            stopped = client.post(f"/api/v1/chats/{sub_id}/runs/cancel")
            assert stopped.status_code == 200, stopped.text
            cancelled.set()
            wait_for_message(client, turn.chat_id, finished_reply("It was stopped."))
            [report] = reports_in(client, turn.chat_id)
            sub_reply = wait_for_message(client, sub_id, lambda m: m["role"] == "assistant")
    finally:
        cancelled.set()

    assert "Status: interrupted" in report["content"]
    assert "The subagent was interrupted before completing." in report["content"]
    assert "never used" not in report["content"]
    assert sub_reply["done"] is True
    assert sub_reply["error"] == {"content": "Subagent cancelled."}


def test_a_failing_background_subagent_is_reported_with_its_error(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("call the broken model")
    upstream.queue(
        dispatch(task, prompt),
        reply.error(500, "the helper model is down", match=reply.answering(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("The helper failed.", match=report_of(task)),
    )
    with make_user().client() as client:
        turn, _ = ask(client, prompt)
        wait_for_message(client, turn.chat_id, finished_reply("The helper failed."))
        [report] = reports_in(client, turn.chat_id)

    assert "Status: error" in report["content"]
    assert "The subagent did not complete successfully." in report["content"]
    assert "the helper model is down" in report["content"]


def test_two_chats_of_one_account_each_get_only_their_own_report(
    background_on, make_user, upstream
):
    background_on()
    prompts = [unique("hand over the north"), unique("hand over the south")]
    tasks = [unique("count north doors"), unique("count south doors")]
    answers = [unique("north has three"), unique("south has nine")]
    dispatched = threading.Event()
    upstream.queue(
        *[dispatch(task, prompt) for task, prompt in zip(tasks, prompts)],
        *[
            reply.text(answer, hold=dispatched, match=delegated(task))
            for task, answer in zip(tasks, answers)
        ],
        *[reply.text("Sent off.", match=reply.answering(prompt)) for prompt in prompts],
        *[reply.text(f"Read {task}.", match=report_of(task)) for task in tasks],
    )
    try:
        with make_user().client() as client:
            turns = [send_message(client, prompt) for prompt in prompts]
            for turn in turns:
                wait_for_reply(client, turn)
            dispatched.set()
            for turn, task in zip(turns, tasks):
                wait_for_message(client, turn.chat_id, finished_reply(f"Read {task}."))

            for turn, task, answer in zip(turns, tasks, answers):
                [report] = reports_in(client, turn.chat_id)
                other = [a for a in answers if a != answer][0]
                assert task in report["content"] and answer in report["content"]
                assert other not in report["content"]
    finally:
        dispatched.set()


@pytest.mark.slow
def test_a_concurrent_limit_of_one_does_not_hold_background_subagents_back(instance_with):
    from harness.actors import create_user

    launched = instance_with(CONCURRENT_ENV)
    upstream = launched.upstream
    prompt = unique("split the work")
    tasks = [unique("first errand"), unique("second errand")]
    both_started = threading.Event()
    upstream.queue(
        two_dispatches(tasks, prompt),
        *[reply.text("Done.", hold=both_started, match=delegated(t)) for t in tasks],
        reply.text("Both sent off.", match=reply.answering(prompt)),
    )
    try:
        with create_user(launched).client() as client:
            turn = send_message(client, prompt)
            # each waits on its answer, so a second start shows the limit did not hold it back
            deadline = time.monotonic() + 15.0
            started: list[dict] = []
            while time.monotonic() < deadline and len(started) < 2:
                started = [
                    r for r in upstream.chat_requests() if any(delegated(t)(r) for t in tasks)
                ]
                time.sleep(0.05)
            wait_for_reply(client, turn)
            delete_the_chat(client, turn.chat_id)
    finally:
        both_started.set()

    assert len(started) == 2


def test_the_report_reply_keeps_the_chats_controls_and_the_subagent_keeps_its_own(
    background_on, make_user, upstream
):
    background_on()
    prompt, task = unique("hand this over"), unique("count the crates")
    controls = {"temperature": 0.33, "max_tokens": 777}
    upstream.queue(
        dispatch(task, prompt),
        reply.text("forty crates", match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("Forty it is.", match=report_of(task)),
    )
    with make_user().client() as client:
        turn, _ = ask(client, prompt, params=controls)
        wait_for_message(client, turn.chat_id, finished_reply("Forty it is."))

    def sent(match) -> list[dict]:
        bodies = [body for body in upstream.chat_requests() if match(body)]
        return [{name: body.get(name) for name in controls} for body in bodies]

    lead, report, subagent = (
        sent(reply.answering(prompt)),
        sent(report_of(task)),
        sent(delegated(task)),
    )
    assert lead and report and subagent, f"lead {lead}, report {report}, sub-agent {subagent}"
    assert all(values == controls for values in lead), f"the lead's own turn sent {lead}"
    assert all(values == controls for values in report), (
        f"the chat sets {controls} in its Controls, but the reply to the sub-agent's report "
        f"sent {report} (#35667)"
    )
    assert all(values == {"temperature": None, "max_tokens": None} for values in subagent), (
        f"the sub-agent, which may run another model, was sent the lead chat's settings: {subagent}"
    )


KNOWLEDGE_TOOLS = {
    "list_knowledge",
    "list_knowledge_bases",
    "search_knowledge_bases",
    "query_knowledge_bases",
    "grep_knowledge_files",
    "search_knowledge_files",
    "query_knowledge_files",
    "view_knowledge_file",
    "view_file",
}


def message_to(chat_id: str, text: str, prompt: str, **options) -> reply.Reply:
    return reply.tool_call(
        "send_message",
        {"chat_id": chat_id, "message": text},
        match=reply.answering(prompt),
        **options,
    )


def offered_tools(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def system_text(request: dict) -> str:
    return "\n".join(str(m["content"]) for m in request["messages"] if m["role"] == "system")


@pytest.mark.regression
@pytest.mark.parametrize("archive_mode", ["the chat", "all chats"])
def test_archiving_a_chat_or_all_chats_stops_and_archives_its_subagent_and_refuses_messages(
    archive_mode, background_on, admin, make_user, upstream
):
    """open-webui/open-webui#37382 (fixed by 7d3845bee7, #37394)."""
    background_on(SUBAGENTS_MAX_ASYNC=1)
    prompt, task = unique("hand this over"), unique("watch the harbour")
    later, next_task = unique("one more thing"), unique("second errand")
    try_parent, try_sub = unique("ping parent"), unique("ping subagent")
    wake_prompt, wake_note = unique("wake the subagent"), unique("check the buoys again")
    never_answered = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.text("never used", hold=never_answered, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("Should never happen.", match=report_of(task)),
        dispatch(next_task, later),
        reply.text("done", match=delegated(next_task)),
        reply.text("Sent off.", match=reply.answering(later)),
        reply.text("It came back.", match=report_of(next_task)),
    )
    try:
        with make_user().client() as client, admin.client() as admin_client:
            turn, stored = ask(client, prompt)
            [handle] = dispatch_handles(stored)
            sub_id = handle["subagent_chat_id"]
            wait_for_request(upstream, delegated(task))
            running = set(client.get(f"/api/v1/chats/{sub_id}/runs").json()["run_ids"])
            assert running, "the sub-agent has no task to stop"

            if archive_mode == "the chat":
                archived = client.post(f"/api/v1/chats/{turn.chat_id}/archive")
                assert archived.status_code == 200 and archived.json()["archived"] is True, (
                    archived.text
                )
            else:
                archived = client.post("/api/v1/chats/archive/all")
                assert archived.status_code == 200 and archived.json() is True, archived.text

            stopped = wait_until(lambda: not (listed_runs(admin_client) & running), timeout=10)
            assert stopped, (
                f"archiving {archive_mode} left its sub-agent running: "
                f"{sorted(listed_runs(admin_client) & running)} (#37382)"
            )
            parent_chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()
            sub_chat = client.get(f"/api/v1/chats/{sub_id}").json()
            assert parent_chat["archived"] is True, "parent chat is not archived"
            assert sub_chat["archived"] is True, (
                f"archiving {archive_mode} left the sub-agent chat unarchived (#37382)"
            )

            never_answered.set()
            next_turn, next_stored = ask(client, later)
            assert tool_outputs(next_stored)[0].startswith("{"), (
                f"archiving {archive_mode} left the sub-agent holding the background slot: "
                f"{tool_outputs(next_stored)} (#37382)"
            )
            wait_for_message(client, next_turn.chat_id, finished_reply("It came back."))

            # Sending a cross-chat message to either archived chat must be refused.
            blocked_note = unique("still there?")
            upstream.queue(
                message_to(turn.chat_id, blocked_note, try_parent),
                reply.text("Parent refused.", match=reply.answering(try_parent)),
                message_to(sub_id, blocked_note, try_sub),
                reply.text("Sub-agent refused.", match=reply.answering(try_sub)),
                reply.text("Should not wake.", match=reply.answering(blocked_note)),
            )
            _, parent_ping = ask(client, try_parent)
            _, sub_ping = ask(client, try_sub)
            assert tool_outputs(parent_ping) == ["Error: that chat is archived."], (
                f"send_message to an archived parent chat was not refused: "
                f"{tool_outputs(parent_ping)} (#37382)"
            )
            assert tool_outputs(sub_ping) == ["Error: that chat is archived."], (
                f"send_message to an archived sub-agent was not refused: "
                f"{tool_outputs(sub_ping)} (#37382)"
            )

            # No late report or follow-up reply may appear in the archived parent chat.
            assert reports_in(client, turn.chat_id) == [], (
                f"a late report landed in the archived parent chat: "
                f"{reports_in(client, turn.chat_id)} (#37382)"
            )
            assert not [r for r in upstream.chat_requests() if report_of(task)(r)], (
                "an archived parent chat started a follow-up reply to its stopped sub-agent"
            )
            assert not [r for r in upstream.chat_requests() if reply.answering(blocked_note)(r)], (
                "an archived chat woke up on a cross-chat message"
            )

            # Unarchiving the parent (via moving to a folder or toggling archive) unarchives the
            # sub-agent too so it can receive messages again.
            if archive_mode == "the chat":
                folder = client.post("/api/v1/folders/", json={"name": unique("Restored")})
                assert folder.status_code == 200, folder.text
                moved = client.post(
                    f"/api/v1/chats/{turn.chat_id}/folder",
                    json={"folder_id": folder.json()["id"]},
                )
                assert moved.status_code == 200, moved.text
            else:
                unarchived = client.post(f"/api/v1/chats/{turn.chat_id}/archive")
                assert unarchived.status_code == 200 and unarchived.json()["archived"] is False, (
                    unarchived.text
                )

            assert client.get(f"/api/v1/chats/{turn.chat_id}").json()["archived"] is False
            assert client.get(f"/api/v1/chats/{sub_id}").json()["archived"] is False, (
                f"unarchiving {archive_mode} left its sub-agent chat archived (#37382)"
            )

            upstream.queue(
                message_to(sub_id, wake_note, wake_prompt),
                reply.text("Woke it.", match=reply.answering(wake_prompt)),
                reply.text("Buoys checked.", match=reply.answering(wake_note)),
            )
            _, woke = ask(client, wake_prompt)
            assert tool_outputs(woke) == ["Sent."], tool_outputs(woke)
            wait_for_message(client, sub_id, finished_reply("Buoys checked."))
    finally:
        never_answered.set()


@pytest.mark.regression
def test_a_woken_subagent_keeps_its_parent_folders_system_prompt_and_knowledge(
    background_on, make_user, upstream
):
    """open-webui/open-webui#37383 (fixed by 7d3845bee7, #37394)."""
    background_on()
    folder_prompt = unique("Answer as the harbour master")
    prompt, task = unique("hand this over"), unique("check the dock notes")
    wake_prompt, wake_note = unique("follow up with helper"), unique("confirm the bird colony note")
    upstream.queue(
        dispatch(task, prompt),
        reply.text("Initial check done.", match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("Initial report read.", match=report_of(task)),
    )
    with make_user(role="admin").client() as client:
        with (
            knowledge_base(client, unique("Harbour notes")) as knowledge_id,
            knowledge_base(client, unique("Unattached notes")) as other_kb_id,
        ):
            add_text_file(client, knowledge_id, "notes.txt", "Herons nest in colonies.")
            add_text_file(client, other_kb_id, "other.txt", "Pelicans dive for fish.")
            attached = [{"type": "collection", "id": knowledge_id, "name": "Harbour notes"}]
            folder = client.post(
                "/api/v1/folders/",
                json={
                    "name": unique("Harbour"),
                    "data": {"system_prompt": folder_prompt, "files": attached},
                },
            )
            assert folder.status_code == 200, folder.text
            folder_id = folder.json()["id"]

            turn, stored = ask(client, prompt, folder_id=folder_id)
            [handle] = dispatch_handles(stored)
            sub_id = handle["subagent_chat_id"]
            wait_for_message(client, turn.chat_id, finished_reply("Initial report read."))

            # Wake the finished sub-agent from a chat outside the folder.
            upstream.queue(
                message_to(sub_id, wake_note, wake_prompt),
                reply.text("Sent follow-up.", match=reply.answering(wake_prompt)),
                reply.tool_call(
                    "search_knowledge_files",
                    {"query": ""},
                    "wake_kb",
                    match=reply.answering(wake_note),
                ),
                reply.text("Herons nest in colonies.", match=reply.answering(wake_note)),
            )
            _, sent = ask(client, wake_prompt)
            assert tool_outputs(sent) == ["Sent."], tool_outputs(sent)
            wait_for_message(client, sub_id, finished_reply("Herons nest in colonies."))

    [initial_sub] = [r for r in upstream.chat_requests() if delegated(task)(r)]
    woken_requests = [r for r in upstream.chat_requests() if reply.answering(wake_note)(r)]
    assert len(woken_requests) >= 2, f"woken sub-agent did not run its tool turn: {woken_requests}"
    woken_first, woken_last = woken_requests[0], woken_requests[-1]

    assert system_text(woken_first).startswith(folder_prompt), (
        f"woken sub-agent lost its parent folder's system prompt (#37383): "
        f"{system_text(woken_first)!r}"
    )
    assert "search_knowledge_bases" not in offered_tools(woken_first), (
        f"woken sub-agent got global knowledge tools instead of folder-scoped ones (#37383): "
        f"{sorted(offered_tools(woken_first) & KNOWLEDGE_TOOLS)}"
    )
    assert offered_tools(woken_first) & KNOWLEDGE_TOOLS == (
        offered_tools(initial_sub) & KNOWLEDGE_TOOLS
    ), (
        f"woken sub-agent knowledge tools {sorted(offered_tools(woken_first) & KNOWLEDGE_TOOLS)} "
        f"differ from initial {sorted(offered_tools(initial_sub) & KNOWLEDGE_TOOLS)} (#37383)"
    )
    tool_result = [
        entry["content"] for entry in reply.conversation(woken_last) if entry.get("role") == "tool"
    ][-1]
    assert "notes.txt" in tool_result and "other.txt" not in tool_result, (
        f"woken sub-agent was not scoped to its parent folder's knowledge (#37383): {tool_result}"
    )


@pytest.mark.regression
def test_a_woken_subagent_stops_at_max_iterations(background_on, make_user, upstream):
    """open-webui/open-webui#37384 (fixed by 7d3845bee7, #37394): max_iterations on wake."""
    background_on(SUBAGENTS_MAX_ITERATIONS=2)
    prompt, task = unique("hand this over"), unique("check the tide")
    wake_prompt, wake_note = unique("wake the helper"), unique("keep polling the clock")
    upstream.queue(
        dispatch(task, prompt),
        reply.text("Initial tide checked.", match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text("Tide noted.", match=report_of(task)),
    )
    with make_user().client() as client:
        turn, stored = ask(client, prompt)
        [handle] = dispatch_handles(stored)
        sub_id = handle["subagent_chat_id"]
        wait_for_message(client, turn.chat_id, finished_reply("Tide noted."))

        looping = [
            reply.tool_call(
                "get_current_timestamp", {}, call_id=f"wake_{n}", match=reply.answering(wake_note)
            )
            for n in range(5)
        ]
        upstream.queue(
            message_to(sub_id, wake_note, wake_prompt),
            reply.text("Woke it.", match=reply.answering(wake_prompt)),
            *looping,
            reply.text("Should have stopped earlier.", match=reply.answering(wake_note)),
        )
        _, sent = ask(client, wake_prompt)
        assert tool_outputs(sent) == ["Sent."], tool_outputs(sent)

        woken_reply = wait_for_message(
            client,
            sub_id,
            lambda m: (
                m["role"] == "assistant"
                and m.get("done") is True
                and m.get("content") != "Initial tide checked."
            ),
        )

    woken_requests = [r for r in upstream.chat_requests() if reply.answering(wake_note)(r)]
    assert len(woken_requests) == 3, (
        f"woken sub-agent made {len(woken_requests)} model calls with Max iterations=2 (#37384)"
    )
    assert (woken_reply.get("error") or {}).get(
        "content"
    ) == "Tool-call iteration limit reached.", (
        f"woken sub-agent did not stop with iteration limit error (#37384): {woken_reply}"
    )


@pytest.mark.regression
def test_waking_a_subagent_respects_and_occupies_the_max_background_limit(
    background_on, make_user, upstream
):
    """open-webui/open-webui#37384 (fixed by 7d3845bee7, #37394): max_async on wake."""
    background_on(SUBAGENTS_MAX_ASYNC=1)
    p1, task1 = unique("start first"), unique("first job")
    p2, task2 = unique("start second"), unique("second job")
    wake_blocked_p, wake_blocked_note = unique("try wake while full"), unique("should be refused")
    wake_ok_p, wake_ok_note = unique("wake while free"), unique("hold the slot on wake")
    p3, task3 = unique("delegate while woken busy"), unique("third job blocked")
    p4, task4 = unique("delegate after wake done"), unique("fourth job allowed")
    second_held = threading.Event()
    woken_held = threading.Event()
    upstream.queue(
        dispatch(task1, p1),
        reply.text("First done.", match=delegated(task1)),
        reply.text("First handed over.", match=reply.answering(p1)),
        reply.text("First report read.", match=report_of(task1)),
        dispatch(task2, p2),
        reply.text("Second done.", hold=second_held, match=delegated(task2)),
        reply.text("Second handed over.", match=reply.answering(p2)),
        reply.text("Second report read.", match=report_of(task2)),
        dispatch(task3, p3),
        reply.text("Should never run.", match=delegated(task3)),
        reply.text("Third attempt done.", match=reply.answering(p3)),
        dispatch(task4, p4),
        reply.text("Fourth done.", match=delegated(task4)),
        reply.text("Fourth handed over.", match=reply.answering(p4)),
        reply.text("Fourth report read.", match=report_of(task4)),
    )
    try:
        with make_user().client() as client:
            # Sub-agent 1 finishes so it is idle and wakeable.
            turn1, stored1 = ask(client, p1)
            sub1_id = dispatch_handles(stored1)[0]["subagent_chat_id"]
            wait_for_message(client, turn1.chat_id, finished_reply("First report read."))

            # Sub-agent 2 occupies the sole background slot; waking sub-agent 1 must be refused.
            turn2, _ = ask(client, p2)
            wait_for_request(upstream, delegated(task2))
            upstream.queue(
                message_to(sub1_id, wake_blocked_note, wake_blocked_p),
                reply.text("Wake blocked.", match=reply.answering(wake_blocked_p)),
                reply.text("Should never wake.", match=reply.answering(wake_blocked_note)),
            )
            _, blocked = ask(client, wake_blocked_p)
            assert tool_outputs(blocked) == [
                "Error: Async subagent capacity reached (1 running). "
                "Wait for one to finish or increase subagents.max_async."
            ], (
                "waking a finished sub-agent ignored Max background (#37384): "
                f"{tool_outputs(blocked)}"
            )
            assert not [
                r for r in upstream.chat_requests() if reply.answering(wake_blocked_note)(r)
            ], "the refused wake still reached the model"

            # Free slot by letting sub-agent 2 finish, then wake sub-agent 1 and hold it running.
            second_held.set()
            wait_for_message(client, turn2.chat_id, finished_reply("Second report read."))

            upstream.queue(
                message_to(sub1_id, wake_ok_note, wake_ok_p),
                reply.text("Wake sent.", match=reply.answering(wake_ok_p)),
                reply.text(
                    "Woken work done.", hold=woken_held, match=reply.answering(wake_ok_note)
                ),
            )
            _, sent_wake = ask(client, wake_ok_p)
            assert tool_outputs(sent_wake) == ["Sent."], tool_outputs(sent_wake)
            wait_for_request(upstream, reply.answering(wake_ok_note))

            # While woken sub-agent 1 is running, starting another background sub-agent is refused.
            _, refused_delegate = ask(client, p3)
            assert tool_outputs(refused_delegate) == [
                "Error: Async subagent capacity reached (1 running). "
                "Wait for one to finish or increase subagents.max_async."
            ], (
                "a woken sub-agent did not occupy a background slot (#37384): "
                f"{tool_outputs(refused_delegate)}"
            )

            # Once woken sub-agent 1 finishes, the slot is released and a new delegation succeeds.
            woken_held.set()
            wait_for_message(client, sub1_id, finished_reply("Woken work done."))
            turn4, stored4 = ask(client, p4)
            assert dispatch_handles(stored4)[0]["status"] == "dispatched"
            wait_for_message(client, turn4.chat_id, finished_reply("Fourth report read."))
    finally:
        second_held.set()
        woken_held.set()


@pytest.mark.regression
def test_a_message_sent_to_a_subagent_whose_current_turn_fails_is_still_answered(
    background_on, make_user, upstream
):
    """open-webui/open-webui#37385 (fixed by 7d3845bee7, #37394)."""
    background_on()
    prompt, task = unique("hand this over"), unique("draft the status")
    send_prompt, queued_note = unique("send extra info"), unique("Include the Q4 numbers.")
    recovered = unique("Status drafted with Q4 numbers.")
    sub_held = threading.Event()
    upstream.queue(
        dispatch(task, prompt),
        reply.error(500, "temporary upstream failure", hold=sub_held, match=delegated(task)),
        reply.text("Handed over.", match=reply.answering(prompt)),
        reply.text(recovered, match=reply.answering(queued_note)),
        reply.text("Lead got the recovered report.", match=report_of(task)),
    )
    try:
        with make_user().client() as client:
            turn, stored = ask(client, prompt)
            sub_id = dispatch_handles(stored)[0]["subagent_chat_id"]
            wait_for_request(upstream, delegated(task))

            # Queue a cross-chat message while the sub-agent's failing turn is still in flight.
            upstream.queue(
                message_to(sub_id, queued_note, send_prompt),
                reply.text("Queued it.", match=reply.answering(send_prompt)),
            )
            _, sent = ask(client, send_prompt)
            assert tool_outputs(sent) == ["Sent."], tool_outputs(sent)
            wait_for_message(
                client, sub_id, lambda m: m["role"] == "user" and queued_note in str(m["content"])
            )

            sub_held.set()
            wait_for_message(client, sub_id, finished_reply(recovered))
            wait_for_message(client, turn.chat_id, finished_reply("Lead got the recovered report."))
            [report] = reports_in(client, turn.chat_id)
    finally:
        sub_held.set()

    assert "Status: completed" in report["content"], (
        f"the sub-agent did not recover to answer the queued message (#37385): {report['content']}"
    )
    assert recovered in report["content"], (
        f"the final report missed the answer to the queued message (#37385): {report['content']}"
    )
