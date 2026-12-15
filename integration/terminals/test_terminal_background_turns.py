"""Journey: the turns Open WebUI starts by itself in a chat keep the chat's terminal.

A chat with a terminal picked hands that terminal on to what the model sets off: a sub-agent it
gives a task to, in the foreground or in the background, the turn that brings a background
sub-agent's report back into the chat, a timer, and a background command that outlasts its
`run_command` call. Each of them is offered the terminal's tools and its commands reach the
terminal. A report or command completion that comes back while the chat is still writing waits
for that reply and then starts its turn with the terminal of the reply it waited for. A dropped
command stream still notifies the chat with unknown status, while a killed command or a command
whose chat was deleted starts no reply.

The terminal is the fake of `harness.terminal_server`, connected by the admin as a plain
terminal. `test_terminals_background_runs.py` has timers and sub-agents on a terminal of a
Terminals orchestrator.

Discriminates: passes on dev c15f28649 for sub-agents and timers; each mutation below, made in a
backend copy, turns its tests red. The terminal left out of what a delegation hands its sub-agent
fails both sub-agent tests and the report to an idle chat (the report's turn takes it from
there). The terminal left out of what a finished reply passes to a waiting report fails the
still-writing case alone, left out of the report's turn both report cases. The terminal left out
of what a timer keeps fails the timer test. On dev c4588285f, the three background-command
wake-up tests fail because `process_pending_internal_messages` filters only
`('subagent', 'message')` and omits `'process'`, leaving the completion message stored without
starting a reply; adding `'process'` there makes all nine tests pass, after which dropping the
`status == 'killed'` return in `insert_process_message` fails the killed/deleted-chat test and
returning early on `status in (None, 'running')` fails the dropped-stream test.

New in ac43aee1b / 57d4c7858: while a background command is running, `watch_process` emits
`chat:children` to the chat owner, `GET /api/v1/chats/{id}/children` lists a `type='process'` entry
with the command for the chat owner only (never for a shared chat reader or stranger), the initial
reply reports `has_upcoming_reply=True`, and the entry disappears once the command exits or is
killed. Discriminates (these checks): pass on dev 5168c0b61; in a backend copy, dropping the
`Chats.is_chat_owner` check in `routers/chats.py`, dropping the `chat:children` emit in
`watch_process`, or omitting `list_processes` from `has_upcoming_reply` in `utils/subagents.py`
each turns the tracked background command children test red.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Iterator
from urllib.parse import parse_qs, urlparse

import pytest

from harness import upstream as reply
from harness.access import grant
from harness.backends import wait_until
from harness.chat import ask, send_message, wait_for_reply
from harness.listener import json_answer
from harness.socket_client import connected as socket_connected
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    TerminalSession,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from harness.upstream import conversation

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
TURN_WAIT = 60.0
PROCESS_TURN_WAIT = 15.0
PRINTED = "three boats in"
SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {
                "operationId": "run_command",
                "description": "Run a shell command.",
                "responses": {"200": {"description": "ok"}},
            }
        }
    },
}


@pytest.fixture
def terminal(preserve) -> Iterator[FakeTerminalServer]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        server.route("GET", "/openapi.json", json_answer(SPEC))
        server.route("POST", "/execute", json_answer({"output": [{"data": PRINTED}]}))
        yield server


@pytest.fixture
def subagents_on(admin, preserve):
    """Sub-agents, in the background as well, and timers, which the first switch enables too."""
    preserve(SUBAGENTS)
    switches = {"ENABLE_SUBAGENTS": True, "SUBAGENTS_BACKGROUND_ENABLED": True}
    with admin.client() as client:
        current_res = client.get(SUBAGENTS[0])
        assert current_res.status_code == 200, current_res.text
        current = current_res.json()
        client.post(SUBAGENTS[1], json={**current, **switches}).raise_for_status()


def _connect(admin, server: FakeTerminalServer, *people, **fields) -> str:
    connection = server.connection(
        config={"access_grants": [read_grant(person.id) for person in people]},
        **fields,
    )
    with admin.client() as client:
        configure_terminals(client, connection)
    server.clear()
    return connection["id"]


def _run(**options) -> reply.Reply:
    return reply.tool_call("run_command", {"command": "ls", "wait": 10}, "command", **options)


def _report_of(task: str):
    """A `match` for the turn that brings the finished sub-agent's report back to the chat."""

    def matches(request: dict) -> bool:
        users = [entry for entry in request.get("messages", []) if entry.get("role") == "user"]
        content = str(users[-1].get("content")) if users else ""
        return "[ASYNC SUBAGENT COMPLETE" in content and task in content

    return matches


def _handed(task: str):
    """A `match` for the sub-agent's own requests."""
    return lambda request: reply.answering(task)(request) and not _report_of(task)(request)


def _requests(upstream, match) -> list[dict]:
    return [request for request in upstream.chat_requests() if match(request)]


def _offered(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def _told(request: dict) -> str:
    results = [entry["content"] for entry in conversation(request) if entry["role"] == "tool"]
    assert results, f"no tool ran; the model was sent {conversation(request)}"
    return results[-1]


def _report_waiting_in(client, chat_id: str, kind: str = "subagent") -> bool:
    """Whether an internal message of `kind` is stored in the chat, waiting for the reply to end."""
    response = client.get(f"/api/v1/chats/{chat_id}")
    assert response.status_code == 200, response.text
    chat = response.json()["chat"]
    return any(
        (message.get("meta") or {}).get("type") == kind
        for message in chat["history"]["messages"].values()
    )


def _process_report_of(process_id: str):
    """A `match` for the turn that brings a finished background command back to the chat."""

    def matches(request: dict) -> bool:
        users = [entry for entry in request.get("messages", []) if entry.get("role") == "user"]
        content = str(users[-1].get("content")) if users else ""
        return f"[BACKGROUND PROCESS COMPLETE - {process_id}]" in content

    return matches


def _tool_description(request: dict, name: str) -> str:
    for tool in request.get("tools") or []:
        function = tool.get("function") or {}
        if function.get("name") == name:
            return str(function.get("description") or "")
    return ""


def _stored_process_messages(client, chat_id: str) -> list[dict]:
    response = client.get(f"/api/v1/chats/{chat_id}")
    assert response.status_code == 200, response.text
    messages = response.json()["chat"]["history"]["messages"]
    return [
        message
        for message in messages.values()
        if (message.get("meta") or {}).get("internal") is True
        and (message.get("meta") or {}).get("type") == "process"
    ]


def _wait_for_process_reply(
    client, chat_id: str, process_id: str, timeout: float
) -> tuple[dict | None, dict | None]:
    """The stored process message and its finished assistant reply, once the reply is done."""
    found: tuple[dict | None, dict | None] = (None, None)

    def finished() -> bool:
        nonlocal found
        response = client.get(f"/api/v1/chats/{chat_id}")
        assert response.status_code == 200, response.text
        messages = response.json()["chat"]["history"]["messages"]
        marker = f"[BACKGROUND PROCESS COMPLETE - {process_id}]"
        for message in messages.values():
            meta = message.get("meta") or {}
            if (
                meta.get("internal") is True
                and meta.get("type") == "process"
                and marker in (message.get("content") or "")
            ):
                for child_id in message.get("childrenIds") or []:
                    child = messages.get(child_id) or {}
                    if child.get("role") == "assistant" and child.get("done") is True:
                        found = (message, child)
                        return True
        return False

    return found if wait_until(finished, timeout) else (None, None)


@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
def test_a_sub_agent_in_the_foreground_or_the_background_keeps_the_terminal(
    background, subagents_on, admin, make_user, terminal, upstream
):
    person = make_user()
    terminal_id = _connect(admin, terminal, person)
    tag = uuid.uuid4().hex[:8]
    prompt, task = f"hand this over {tag}", f"count the boats {tag}"
    upstream.queue(
        reply.tool_call(
            "delegate_task", {"task": task, "background": background}, match=reply.answering(prompt)
        ),
        reply.text("Handed over.", match=reply.answering(prompt)),
        _run(match=_handed(task)),
        reply.text("Counted.", match=_handed(task)),
        reply.text("Noted.", match=_report_of(task)),
    )

    with person.client() as client:
        ask(client, prompt, machine_id=terminal_id)
    counted = wait_until(lambda: len(_requests(upstream, _handed(task))) == 2, TURN_WAIT)
    if background:
        reported = wait_until(lambda: len(_requests(upstream, _report_of(task))) >= 1, TURN_WAIT)
        assert reported, "the background sub-agent never delivered its report turn"

    delegated = _requests(upstream, _handed(task))
    assert counted, f"the sub-agent never came back from its command: {delegated}"
    [asked] = _requests(upstream, reply.answering(prompt))[:1]
    assert "run_command" in _offered(asked), (
        f"the chat itself was not offered the terminal: {sorted(_offered(asked))}"
    )
    assert "run_command" in _offered(delegated[0]), (
        f"the sub-agent was not offered the chat's terminal: {sorted(_offered(delegated[0]))}"
    )
    assert PRINTED in _told(delegated[-1]), "the sub-agent's command did not reach the terminal"
    assert len(terminal.requests_to("/execute")) == 1, (
        f"the terminal ran {len(terminal.requests_to('/execute'))} commands for one call"
    )


@pytest.mark.parametrize("chat", ["idle", "still writing"])
def test_the_turn_a_background_report_starts_keeps_the_chats_terminal(
    chat, subagents_on, admin, make_user, terminal, upstream
):
    person = make_user()
    terminal_id = _connect(admin, terminal, person)
    tag = uuid.uuid4().hex[:8]
    prompt, task = f"hand this over {tag}", f"count the boats {tag}"
    release = threading.Event()
    waits_for_the_report = {"hold": release} if chat == "still writing" else {}
    waits_for_the_reply = {"hold": release} if chat == "idle" else {}
    upstream.queue(
        reply.tool_call(
            "delegate_task", {"task": task, "background": True}, match=reply.answering(prompt)
        ),
        reply.text("Handed over.", match=reply.answering(prompt), **waits_for_the_report),
        reply.text("Counted.", match=_handed(task), **waits_for_the_reply),
        _run(match=_report_of(task)),
        reply.text("Noted.", match=_report_of(task)),
    )

    try:
        with person.client() as client:
            turn = send_message(client, prompt, machine_id=terminal_id)
            if chat == "still writing":
                arrived = wait_until(lambda: _report_waiting_in(client, turn.chat_id), TURN_WAIT)
                assert arrived, "the report never arrived while the chat was writing"
            else:
                wait_for_reply(client, turn)
            before_release = len(_requests(upstream, _report_of(task)))
            release.set()
            wait_for_reply(client, turn)
            noted = wait_until(lambda: len(_requests(upstream, _report_of(task))) == 2, TURN_WAIT)
    finally:
        release.set()

    reported = _requests(upstream, _report_of(task))
    assert before_release == 0, "the report's turn started before the test let it"
    assert noted, f"the report's turn never came back from its command: {reported}"
    assert "run_command" in _offered(reported[0]), (
        f"the report's turn was not offered the chat's terminal: {sorted(_offered(reported[0]))}"
    )
    assert PRINTED in _told(reported[-1]), "the report turn's command did not reach the terminal"
    [call] = terminal.requests_to("/execute")
    assert call.headers.get("x-session-id") == turn.chat_id, (
        f"the command was not run for the chat: {call.headers.get('x-session-id')}"
    )


def test_a_timer_fires_with_the_terminal_of_its_chat(
    subagents_on, admin, make_user, terminal, upstream
):
    person = make_user()
    terminal_id = _connect(admin, terminal, person)
    tag = uuid.uuid4().hex[:8]
    prompt, ring = f"wake me at high tide {tag}", f"High tide {tag}."
    upstream.queue(
        reply.tool_call("timer", {"prompt": ring, "at": "2s"}, match=reply.answering(prompt)),
        reply.text("Timer set.", match=reply.answering(prompt)),
        _run(match=reply.answering(ring)),
        reply.text("Rang.", match=reply.answering(ring)),
    )

    with person.client() as client:
        turn, message = ask(client, prompt, machine_id=terminal_id)
    # due after two seconds and polled every second
    fired = wait_until(lambda: len(_requests(upstream, reply.answering(ring))) == 2, TURN_WAIT)

    rung = _requests(upstream, reply.answering(ring))
    assert message.get("content", "").endswith("Timer set."), f"no timer was set: {message}"
    assert fired, f"the timer never came back from its command: {rung}"
    assert "run_command" in _offered(rung[0]), (
        f"the timer's turn was not offered the chat's terminal: {sorted(_offered(rung[0]))}"
    )
    assert PRINTED in _told(rung[-1]), "the timer's command did not reach the terminal"
    [call] = terminal.requests_to("/execute")
    assert call.headers.get("x-session-id") == turn.chat_id, (
        f"the timer's command was not run for its chat: {call.headers.get('x-session-id')}"
    )


@pytest.mark.parametrize(
    ("chat", "status", "exit_code", "chunks"),
    [
        ("idle", "done", 0, ("step 1\n", "build ok\n")),
        ("still writing", "failed", 2, ("compile failed\n",)),
    ],
    ids=["idle-exit-0", "still-writing-exit-2"],
)
def test_a_background_command_notifies_the_chat_and_wakes_a_reply_with_the_terminal(
    chat, status, exit_code, chunks, admin, make_user, terminal, upstream
):
    """open-webui/open-webui#35834 (red on dev c4588285f)."""
    person, stranger = make_user(), make_user()
    tag = uuid.uuid4().hex[:8]
    process_id = f"proc-{tag}"
    command = f"make report-{tag}"
    log_path = f"/tmp/report-{tag}.log"
    bearer_key = f"term-key-{tag}"
    next_offset = 12

    execute_calls = 0

    def handle_execute(_request):
        nonlocal execute_calls
        execute_calls += 1
        if execute_calls == 1:
            return json_answer(
                {
                    "id": process_id,
                    "command": command,
                    "status": "running",
                    "next_offset": next_offset,
                    "log_path": log_path,
                }
            )
        return json_answer({"output": [{"data": PRINTED}]})

    terminal.route("POST", "/execute", handle_execute)

    finish_process = threading.Event()
    ws_connected = threading.Event()
    seen_session: dict[str, object] = {}

    def stream_process(session: TerminalSession) -> None:
        auth = session.authenticated()
        seen_session["path"] = session.path
        seen_session["headers"] = dict(session.headers)
        seen_session["auth"] = auth
        ws_connected.set()
        assert finish_process.wait(TURN_WAIT), "test never released the background process"
        for chunk in chunks[:-1]:
            session.send(json.dumps({"output": [{"data": chunk}], "status": "running"}))
        session.send(
            json.dumps(
                {
                    "output": [{"data": chunks[-1]}],
                    "status": status,
                    "exit_code": exit_code,
                }
            )
        )
        session.close()

    terminal.script_sessions(stream_process, path="/execute/*")
    terminal_id = _connect(admin, terminal, person, auth_type="bearer", key=bearer_key)

    prompt = f"start the build {tag}"
    release_reply = threading.Event()
    hold_reply = {"hold": release_reply} if chat == "still writing" else {}
    upstream.queue(
        _run(match=reply.answering(prompt)),
        reply.text("Build running.", match=reply.answering(prompt), **hold_reply),
        _run(match=_process_report_of(process_id)),
        reply.text("Build handled.", match=_process_report_of(process_id)),
    )

    try:
        with person.client() as client:
            turn = send_message(client, prompt, machine_id=terminal_id)
            assert ws_connected.wait(TURN_WAIT), (
                "Open WebUI never opened the status stream for the running background command"
            )
            if chat == "still writing":
                finish_process.set()
                arrived = wait_until(
                    lambda: _report_waiting_in(client, turn.chat_id, kind="process"), TURN_WAIT
                )
                assert arrived, "the background command result never arrived while replying"
                before_release = len(_requests(upstream, _process_report_of(process_id)))
                release_reply.set()
                wait_for_reply(client, turn)
            else:
                wait_for_reply(client, turn)
                before_release = len(_requests(upstream, _process_report_of(process_id)))
                finish_process.set()

            stored_arrived = wait_until(
                lambda: bool(_stored_process_messages(client, turn.chat_id)), PROCESS_TURN_WAIT
            )
            assert stored_arrived, "no background process notification was stored in the chat"
            [process_message] = _stored_process_messages(client, turn.chat_id)

            woke = wait_until(
                lambda: len(_requests(upstream, _process_report_of(process_id))) == 2,
                PROCESS_TURN_WAIT,
            )
            if woke:
                resolved_message, follow_up = _wait_for_process_reply(
                    client, turn.chat_id, process_id, PROCESS_TURN_WAIT
                )
                if resolved_message is not None:
                    process_message = resolved_message
            else:
                follow_up = None
    finally:
        finish_process.set()
        release_reply.set()

    with stranger.client() as stranger_client:
        stranger_read = stranger_client.get(f"/api/v1/chats/{turn.chat_id}")
    assert stranger_read.status_code in (401, 403, 404), (
        f"a stranger could read the chat holding background process output: "
        f"{stranger_read.status_code}"
    )

    first_turn = _requests(upstream, reply.answering(prompt))
    assert "starts your next reply when it exits" in _tool_description(
        first_turn[0], "run_command"
    ), "run_command did not tell the model that a running command wakes the next reply"
    tool_result = _told(first_turn[-1])
    assert "Still running." in tool_result and "starts your next reply" in tool_result, (
        f"the running command result missed its background-continuation note: {tool_result}"
    )

    parsed = urlparse(str(seen_session["path"]))
    query = parse_qs(parsed.query)
    assert parsed.path == f"/execute/{process_id}/status", f"wrong status path: {parsed.path}"
    assert query.get("offset") == [str(next_offset)], f"offset not forwarded: {query}"
    assert seen_session["auth"] == {"type": "auth", "token": bearer_key}, (
        f"wrong status stream auth handshake: {seen_session['auth']}"
    )
    headers = seen_session["headers"]
    assert headers.get("x-user-id") == person.id, f"wrong X-User-Id: {headers}"
    assert headers.get("x-session-id") == turn.chat_id, f"wrong X-Session-Id: {headers}"

    expected_output = "".join(chunks)
    content = process_message.get("content", "")
    assert f"[BACKGROUND PROCESS COMPLETE - {process_id}]" in content, content
    assert f"Command: {command}" in content, content
    assert f"Status: {status}" in content and f"Exit code: {exit_code}" in content, content
    assert f"Log: {log_path}" in content, content
    assert expected_output in content, f"streamed output missing from stored message: {content}"

    assert before_release == 0, "the background command turn started before the test let it"
    reported = _requests(upstream, _process_report_of(process_id))
    assert woke, (
        "Open WebUI stored the background command completion message but never woke the chat "
        f"for a follow-up reply (stored message meta={process_message.get('meta')}, "
        f"provider requests matching process={len(reported)})"
    )
    first_report_user = [entry for entry in reported[0]["messages"] if entry.get("role") == "user"][
        -1
    ]["content"]
    assert expected_output in str(first_report_user), (
        f"streamed output did not reach the model: {first_report_user}"
    )
    assert f"Exit code: {exit_code}" in str(first_report_user), (
        f"exit code did not reach the model: {first_report_user}"
    )
    assert "run_command" in _offered(reported[0]), (
        f"the background command's reply was not offered the chat's terminal: "
        f"{sorted(_offered(reported[0]))}"
    )
    assert PRINTED in _told(reported[-1]), "the follow-up turn's command did not reach the terminal"
    calls = terminal.requests_to("/execute")
    assert len(calls) == 2 and calls[-1].headers.get("x-session-id") == turn.chat_id, (
        f"the follow-up command did not run for the chat: {[c.headers for c in calls]}"
    )
    assert follow_up is not None and follow_up.get("content", "").endswith("Build handled."), (
        f"the follow-up assistant reply was not saved under the process message: {follow_up}"
    )


def test_a_dropped_background_command_stream_still_notifies_the_chat(
    admin, make_user, terminal, upstream
):
    """open-webui/open-webui#35834 (red on dev c4588285f)."""
    person = make_user()
    tag = uuid.uuid4().hex[:8]
    process_id = f"drop-{tag}"
    command = f"long-job {tag}"
    partial_output = f"partial line {tag}\n"

    terminal.route(
        "POST",
        "/execute",
        json_answer(
            {
                "id": process_id,
                "command": command,
                "status": "running",
                "next_offset": 0,
                "log_path": f"/tmp/{process_id}.log",
            }
        ),
    )

    drop_now = threading.Event()
    ws_connected = threading.Event()

    def drop_stream(session: TerminalSession) -> None:
        session.authenticated()
        ws_connected.set()
        assert drop_now.wait(TURN_WAIT), "test never released the dropped stream"
        session.send(json.dumps({"output": [{"data": partial_output}], "status": "running"}))
        session.drop()

    terminal.script_sessions(drop_stream, path="/execute/*")
    terminal_id = _connect(admin, terminal, person)

    prompt = f"run long job {tag}"
    upstream.queue(
        _run(match=reply.answering(prompt)),
        reply.text("Job started.", match=reply.answering(prompt)),
        reply.text("Checking status.", match=_process_report_of(process_id)),
    )

    try:
        with person.client() as client:
            turn = send_message(client, prompt, machine_id=terminal_id)
            assert ws_connected.wait(TURN_WAIT), "Open WebUI never opened the status stream"
            wait_for_reply(client, turn)
            drop_now.set()

            stored_arrived = wait_until(
                lambda: bool(_stored_process_messages(client, turn.chat_id)), PROCESS_TURN_WAIT
            )
            assert stored_arrived, "dropping the status stream stored no notification in the chat"
            [process_message] = _stored_process_messages(client, turn.chat_id)
            woke = wait_until(
                lambda: len(_requests(upstream, _process_report_of(process_id))) >= 1,
                PROCESS_TURN_WAIT,
            )
            if woke:
                resolved_message, follow_up = _wait_for_process_reply(
                    client, turn.chat_id, process_id, PROCESS_TURN_WAIT
                )
                if resolved_message is not None:
                    process_message = resolved_message
            else:
                follow_up = None
    finally:
        drop_now.set()

    content = process_message.get("content", "")
    assert f"[BACKGROUND PROCESS COMPLETE - {process_id}]" in content, content
    assert "Status: unknown" in content, content
    assert "get_process_status" in content, content
    assert partial_output in content, content
    assert woke, (
        "Open WebUI stored the lost-stream notification but never woke the chat for a reply"
    )
    assert follow_up is not None and follow_up.get("content", "").endswith("Checking status."), (
        f"the follow-up reply for the dropped stream was not stored: {follow_up}"
    )


def test_a_killed_or_deleted_chat_background_command_does_not_wake_a_reply(
    admin, make_user, terminal, upstream
):
    person = make_user()
    tag = uuid.uuid4().hex[:8]
    killed_id, deleted_id = f"kill-{tag}", f"del-{tag}"
    current_process = {"id": killed_id}

    def handle_execute(_request):
        process_id = current_process["id"]
        return json_answer(
            {
                "id": process_id,
                "command": f"task {process_id}",
                "status": "running",
                "next_offset": 0,
                "log_path": f"/tmp/{process_id}.log",
            }
        )

    terminal.route("POST", "/execute", handle_execute)

    gates = {killed_id: threading.Event(), deleted_id: threading.Event()}
    connected = {killed_id: threading.Event(), deleted_id: threading.Event()}
    ended = {killed_id: threading.Event(), deleted_id: threading.Event()}

    def script_stream(session: TerminalSession) -> None:
        session.authenticated()
        process_id = killed_id if killed_id in session.path else deleted_id
        connected[process_id].set()
        assert gates[process_id].wait(TURN_WAIT), f"test never released {process_id}"
        if process_id == killed_id:
            session.send(json.dumps({"output": [], "status": "killed", "exit_code": -9}))
        else:
            session.send(
                json.dumps(
                    {"output": [{"data": "late output\n"}], "status": "done", "exit_code": 0}
                )
            )
        session.close()
        ended[process_id].set()

    terminal.script_sessions(script_stream, path="/execute/*")
    terminal_id = _connect(admin, terminal, person)

    kill_prompt = f"start killable job {tag}"
    delete_prompt = f"start deletable job {tag}"
    upstream.queue(
        _run(match=reply.answering(kill_prompt)),
        reply.text("Killable started.", match=reply.answering(kill_prompt)),
        _run(match=reply.answering(delete_prompt)),
        reply.text("Deletable started.", match=reply.answering(delete_prompt)),
    )

    try:
        with person.client() as client:
            kill_turn = send_message(client, kill_prompt, machine_id=terminal_id)
            assert connected[killed_id].wait(TURN_WAIT), "status stream never opened for killed job"
            wait_for_reply(client, kill_turn)
            running_children = client.get(f"/api/v1/chats/{kill_turn.chat_id}/children")
            assert running_children.status_code == 200, running_children.text
            assert [
                (child["type"], child["title"], child["status"])
                for child in running_children.json()
            ] == [("process", f"task {killed_id}", "running")], running_children.json()
            gates[killed_id].set()
            assert ended[killed_id].wait(TURN_WAIT), "killed status stream never ended"
            removed_from_children = wait_until(
                lambda: client.get(f"/api/v1/chats/{kill_turn.chat_id}/children").json() == [],
                PROCESS_TURN_WAIT,
            )
            assert removed_from_children, (
                "killed background command stayed in /children after exiting: "
                f"{client.get(f'/api/v1/chats/{kill_turn.chat_id}/children').json()}"
            )

            current_process["id"] = deleted_id
            delete_turn = send_message(client, delete_prompt, machine_id=terminal_id)
            assert connected[deleted_id].wait(TURN_WAIT), (
                "status stream never opened for deleted-chat job"
            )
            wait_for_reply(client, delete_turn)
            removed = client.delete(f"/api/v1/chats/{delete_turn.chat_id}")
            assert removed.status_code == 200, removed.text
            gates[deleted_id].set()
            assert ended[deleted_id].wait(TURN_WAIT), "deleted-chat status stream never ended"

            # Wait briefly to prove neither finished stream inserts a message or starts a turn.
            time.sleep(1.5)

            assert _stored_process_messages(client, kill_turn.chat_id) == [], (
                "a killed background command inserted a completion message into the chat"
            )
            deleted_check = client.get(f"/api/v1/chats/{delete_turn.chat_id}")
            assert deleted_check.status_code in (401, 404), (
                f"a background command recreated or exposed a deleted chat: "
                f"{deleted_check.status_code}"
            )
    finally:
        for gate in gates.values():
            gate.set()

    assert _requests(upstream, _process_report_of(killed_id)) == [], (
        "a killed background command woke a follow-up reply"
    )
    assert _requests(upstream, _process_report_of(deleted_id)) == [], (
        "a background command for a deleted chat woke a follow-up reply"
    )


def _share_chat_with(client, chat_id: str, *readers) -> str:
    shared = client.post(f"/api/v1/chats/{chat_id}/share", json={"share_mode": "continue"})
    assert shared.status_code == 200, f"sharing the chat failed: {shared.text}"
    saved = client.post(
        f"/api/v1/chats/shared/{chat_id}/access/update",
        json={
            "access_grants": [grant("user", reader.id, "read") for reader in readers],
            "share_mode": "continue",
        },
    )
    assert saved.status_code == 200, f"saving shared chat access failed: {saved.text}"
    return shared.json()["share_id"]


def test_a_running_background_command_shows_in_chat_children_only_for_the_owner_until_it_exits(
    admin, make_user, terminal, upstream
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    tag = uuid.uuid4().hex[:8]
    process_id = f"proc-{tag}"
    command = f"make package-{tag}"

    terminal.route(
        "POST",
        "/execute",
        json_answer(
            {
                "id": process_id,
                "command": command,
                "status": "running",
                "next_offset": 0,
                "log_path": f"/tmp/{process_id}.log",
            }
        ),
    )

    finish_process = threading.Event()
    ws_connected = threading.Event()

    def stream_process(session: TerminalSession) -> None:
        session.authenticated()
        ws_connected.set()
        assert finish_process.wait(TURN_WAIT), "test never released the background process"
        session.send(
            json.dumps({"output": [{"data": "packaged\n"}], "status": "done", "exit_code": 0})
        )
        session.close()

    terminal.script_sessions(stream_process, path="/execute/*")
    terminal_id = _connect(admin, terminal, owner)

    prompt = f"build the package {tag}"
    upstream.queue(
        _run(match=reply.answering(prompt)),
        reply.text("Packaging started.", match=reply.answering(prompt)),
        reply.text("Package ready.", match=_process_report_of(process_id)),
    )

    try:
        with (
            owner.client() as owner_client,
            reader.client() as reader_client,
            stranger.client() as stranger_client,
            socket_connected(owner) as owner_tab,
            socket_connected(reader) as reader_tab,
        ):
            created = owner_client.post(
                "/api/v1/chats/new", json={"chat": {"title": f"Build {tag}"}}
            )
            assert created.status_code == 200, created.text
            chat_id = created.json()["id"]
            share_id = _share_chat_with(owner_client, chat_id, reader)

            turn = send_message(
                owner_client,
                prompt,
                chat_id=chat_id,
                machine_id=terminal_id,
                session_id=owner_tab.sid,
            )
            assert ws_connected.wait(TURN_WAIT), "Open WebUI never opened the status stream"
            wait_for_reply(owner_client, turn)
            children_event = owner_tab.wait_for(chat_id, "chat:children", timeout=PROCESS_TURN_WAIT)
            initial_done = owner_tab.wait_for(
                chat_id, "chat:completion", timeout=PROCESS_TURN_WAIT, done=True
            )

            owner_children = owner_client.get(f"/api/v1/chats/{chat_id}/children")
            assert owner_children.status_code == 200, owner_children.text
            active_children = owner_children.json()

            reader_chat = reader_client.get(f"/api/v1/chats/share/{share_id}")
            assert reader_chat.status_code == 200, (
                f"shared chat reader could not read the shared chat: {reader_chat.text}"
            )
            reader_children = reader_client.get(f"/api/v1/chats/{chat_id}/children")
            assert reader_children.status_code == 200, reader_children.text
            stranger_children = stranger_client.get(f"/api/v1/chats/{chat_id}/children")
            assert stranger_children.status_code == 200, stranger_children.text
            reader_events = [
                event
                for event in reader_tab.events_of(chat_id)
                if event.get("type") == "chat:children"
            ]

            finish_process.set()
            _, follow_up = _wait_for_process_reply(
                owner_client, chat_id, process_id, PROCESS_TURN_WAIT
            )
            assert follow_up is not None and follow_up.get("content", "").endswith(
                "Package ready."
            ), f"the follow-up reply did not finish: {follow_up}"

            after_children = owner_client.get(f"/api/v1/chats/{chat_id}/children")
            assert after_children.status_code == 200, after_children.text
            finished_children = after_children.json()
            follow_up_done = owner_tab.wait_for(
                chat_id,
                "chat:completion",
                timeout=PROCESS_TURN_WAIT,
                done=True,
                has_upcoming_reply=False,
            )
    finally:
        finish_process.set()

    assert children_event.get("type") == "chat:children", children_event
    assert initial_done["data"].get("has_upcoming_reply") is True, (
        f"initial reply did not report an upcoming reply while the command was running: "
        f"{initial_done}"
    )
    assert len(active_children) == 1, f"expected one running process child, got {active_children}"
    [entry] = active_children
    assert entry["type"] == "process", entry
    assert entry["title"] == command, entry
    assert entry["status"] == "running", entry
    assert entry["due_at"] is None, entry
    assert isinstance(entry["id"], str) and entry["id"], entry
    assert isinstance(entry["created_at"], int) and entry["created_at"] > 0, entry
    assert reader_children.json() == [], (
        f"shared chat reader saw the owner's background process: {reader_children.json()}"
    )
    assert stranger_children.json() == [], (
        f"another user saw the owner's background process: {stranger_children.json()}"
    )
    assert reader_events == [], (
        f"shared chat reader received chat:children socket events: {reader_events}"
    )
    assert finished_children == [], (
        f"finished background command stayed in /children: {finished_children}"
    )
    assert follow_up_done["data"].get("has_upcoming_reply") is False, follow_up_done
