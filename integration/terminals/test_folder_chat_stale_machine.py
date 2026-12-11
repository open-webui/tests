"""Regression: folder chats stayed stuck with 409 after the folder's unavailable machine changed.

open-webui#36182 (fix 6472d2873 on branch fix/folder-chat-stale-machine): when a folder's fixed
machine became unavailable (for example, replaced by an orchestrator template machine) and the
folder was updated to the new available fixed machine, existing chats in that folder kept their
saved machine id and every follow-up turn or machine request naming the folder's new machine
failed with 409 ("Chat machine selection changed; refresh the chat").

The fix lets the chat owner's existing folder chat switch to the folder's new fixed machine and
working directory when the chat's saved machine is unavailable, updating the stored chat so later
turns continue cleanly on the new machine. Guard rails stay intact: a chat whose saved machine is
still available keeps it when the folder switches (409), a chat cannot switch to a template other
than the folder's new one (409) and a collaborator with shared write access to the folder and chat
cannot switch the chat owner's unavailable machine (403).

Discriminates: passes on fix/folder-chat-stale-machine 6472d2873 (3/3); fails on dev 7c759cf5d
(2 failed, 1 passed: replacing the folder's unavailable machine is rejected with 409
"Chat machine selection changed; refresh the chat" on both the machine proxy in the switch test
and the paired owner-recovery turn in the non-owner test, while the live-machine guard passes on
both refs).
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.access import grant
from harness.chat import ChatTurn, send_message, wait_for_reply
from harness.listener import json_answer
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    configure_terminals,
    offered_cwd,
    read_grant,
    serving_terminal,
)
from harness.terminals import create_template, share_template
from harness.upstream import conversation

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

HOME = "/home/user"
OLD_WORKSPACE = "/old-workspace"
NEW_WORKSPACE = "/workspace"
ORCHESTRATOR_KEY = "sk-fake-orchestrator"
FOLDER_MACHINE_ONLY = "Chats in this folder run on its machine"
MACHINE_CHANGED = "Chat machine selection changed; refresh the chat"
OWNER_MACHINE_ONLY = "Use the machine selected by the chat owner"

SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {
                "operationId": "run_command",
                "description": "Run a shell command.",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "command": {"type": "string"},
                                    "wait": {"type": "integer"},
                                },
                                "required": ["command"],
                            }
                        }
                    },
                },
                "responses": {"200": {"description": "ok"}},
            }
        }
    },
}


@dataclasses.dataclass
class Exchange:
    turn: ChatTurn
    message: dict
    requests: list[dict]

    def offered_cwd(self) -> str | None:
        for tool in self.requests[0].get("tools") or []:
            if tool["function"]["name"] == "run_command":
                return offered_cwd(tool["function"].get("description", ""))
        raise AssertionError(f"run_command was not offered: {self.requests[0].get('tools')}")

    def command_output(self) -> str:
        results = [
            json.loads(entry["content"])
            for entry in conversation(self.requests[-1])
            if entry["role"] == "tool"
        ]
        assert results, f"run_command never ran; model saw {conversation(self.requests[-1])}"
        return "".join(chunk["data"] for chunk in results[-1]["output"])


def _serve_plain_machine(server: FakeTerminalServer, label: str) -> None:
    """Script a plain machine server that tracks per-session cwd and tags command output."""
    cwds: dict[str, str] = {}
    server.set_cwd_calls = []

    def get_cwd(request):
        sid = request.headers.get("x-session-id", "")
        return json_answer({"cwd": cwds.get(sid, HOME), "home": HOME})

    def post_cwd(request):
        sid = request.headers.get("x-session-id", "")
        path = json.loads(request.body or b"{}").get("path", HOME)
        cwds[sid] = path
        server.set_cwd_calls.append((sid, path))
        return json_answer({"cwd": path, "home": HOME})

    def execute(request):
        sid = request.headers.get("x-session-id", "")
        cwd = cwds.get(sid, HOME)
        return json_answer({"output": [{"data": f"{label}:{cwd}"}], "cwd": cwd, "exit_code": 0})

    server.route("GET", "/openapi.json", json_answer(SPEC))
    server.route("GET", "/files/cwd", get_cwd)
    server.route("POST", "/files/cwd", post_cwd)
    server.route("POST", "/execute", execute)


def _serve_orchestrator(server: FakeTerminalServer) -> None:
    """Script a fake Terminals orchestrator serving user-scoped templates and command routes."""
    templates: dict[str, dict] = {}
    cwds: dict[tuple[str, str], str] = {}
    server.set_cwd_calls = []

    def list_templates(_request):
        return json_answer(list(templates.values()))

    def add_template(request):
        body = json.loads(request.body or b"{}")
        template_id = body["id"]
        row = {"id": template_id, "data": body.get("data") or {}}
        templates[template_id] = row
        server.route("GET", f"/api/v1/terminals/templates/{template_id}", json_answer(row))
        return json_answer(row, 201)

    def get_cwd(request):
        key = (
            request.headers.get("x-terminal-template-id", ""),
            request.headers.get("x-session-id", ""),
        )
        return json_answer({"cwd": cwds.get(key, HOME), "home": HOME})

    def post_cwd(request):
        tpl_id = request.headers.get("x-terminal-template-id", "")
        sid = request.headers.get("x-session-id", "")
        path = json.loads(request.body or b"{}").get("path", HOME)
        cwds[(tpl_id, sid)] = path
        server.set_cwd_calls.append((tpl_id, sid, path))
        return json_answer({"cwd": path, "home": HOME})

    def execute(request):
        tpl_id = request.headers.get("x-terminal-template-id", "")
        sid = request.headers.get("x-session-id", "")
        cwd = cwds.get((tpl_id, sid), HOME)
        return json_answer({"output": [{"data": f"{tpl_id}:{cwd}"}], "cwd": cwd, "exit_code": 0})

    server.route("GET", "/api/v1/terminals/templates", list_templates)
    server.route("POST", "/api/v1/terminals/templates", add_template)
    server.route("GET", "/openapi.json", json_answer(SPEC))
    server.route("GET", "/files/cwd", get_cwd)
    server.route("POST", "/files/cwd", post_cwd)
    server.route("POST", "/execute", execute)


@pytest.fixture
def servers(preserve) -> Iterator[tuple[FakeTerminalServer, FakeTerminalServer]]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as plain, serving_terminal() as orchestrator:
        _serve_plain_machine(plain, "machine-a")
        _serve_orchestrator(orchestrator)
        yield plain, orchestrator


def _plain_connection(server: FakeTerminalServer, machine_id: str, *people) -> dict:
    return server.connection(
        id=machine_id,
        name=machine_id,
        config={"access_grants": [read_grant(person.id) for person in people]},
    )


def _orchestrator_connection(server: FakeTerminalServer, connection_id: str, *people) -> dict:
    return server.connection(
        id=connection_id,
        name="Fake orchestrator",
        server_type="orchestrator",
        auth_type="bearer",
        key=ORCHESTRATOR_KEY,
        config={"access_grants": [read_grant(person.id) for person in people]},
    )


def _configure(admin, *connections: dict, clear: tuple[FakeTerminalServer, ...] = ()) -> None:
    with admin.client() as client:
        configure_terminals(client, *connections)
    for server in clear:
        server.clear()
        server.set_cwd_calls.clear()


def _create_shared_template(admin, connection: dict, name: str, *people) -> tuple[str, str]:
    """Create a user-scoped template shared with `people` and return `(machine_id, id)`."""
    grants = [read_grant(person.id) for person in people]
    with admin.client() as client:
        created = create_template(client, connection, name=name, scope="user")
        share_template(client, created["machine_id"], *grants)
    return created["machine_id"], created["id"]


def _create_folder(owner, machine_id: str, working_directory: str) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/folders/",
            json={
                "name": f"Project {uuid.uuid4().hex[:8]}",
                "data": {"machine_id": machine_id, "working_directory": working_directory},
            },
        )
    assert created.status_code == 200, f"creating the folder failed: {created.text}"
    return created.json()["id"]


def _update_folder(owner, folder_id: str, machine_id: str, working_directory: str) -> None:
    with owner.client() as client:
        updated = client.post(
            f"/api/v1/folders/{folder_id}/update",
            json={"data": {"machine_id": machine_id, "working_directory": working_directory}},
        )
    assert updated.status_code == 200, f"updating the folder failed: {updated.text}"


def _share_folder_for_continue(owner, folder_id: str, collaborator) -> None:
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    grant("user", collaborator.id, "read"),
                    grant("user", collaborator.id, "write"),
                ],
                "share_mode": "continue",
            },
        )
    assert shared.status_code == 200, f"sharing the folder failed: {shared.text}"


def _ask(actor, upstream, *steps: reply.Reply, **options) -> Exchange:
    prompt = f"check workspace {uuid.uuid4().hex[:8]}"
    answering = reply.answering(prompt)
    upstream.queue(*(dataclasses.replace(step, match=answering) for step in steps))
    with actor.client() as client:
        turn = send_message(client, prompt, **options)
        message = wait_for_reply(client, turn)
    requests = [request for request in upstream.chat_requests() if answering(request)]
    return Exchange(turn, message, requests)


def _run_and_reply(answer: str) -> tuple[reply.Reply, reply.Reply]:
    return (
        reply.tool_call("run_command", {"command": "pwd", "wait": 10}),
        reply.text(answer),
    )


def _stored_machine(actor, chat_id: str) -> tuple[str | None, str | None]:
    with actor.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}")
    assert stored.status_code == 200, f"reading the chat failed: {stored.text}"
    chat = stored.json()["chat"]
    return chat.get("machine_id"), chat.get("working_directory")


def _proxy_cwd(actor, machine_id: str, chat_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(
            f"/api/v1/machines/{machine_id}/files/cwd",
            headers={"X-Session-Id": chat_id},
        )


def _error_of(message: dict) -> str:
    return str((message.get("error") or {}).get("content"))


def test_a_folder_chat_switches_when_its_unavailable_machine_is_replaced(
    admin, make_user, servers, upstream
):
    owner = make_user()
    plain, orchestrator = servers
    tag = uuid.uuid4().hex[:8]
    machine_a = f"machine-a-{tag}"

    _configure(admin, _plain_connection(plain, machine_a, owner), clear=(plain,))
    folder_id = _create_folder(owner, machine_a, OLD_WORKSPACE)
    started = _ask(owner, upstream, *_run_and_reply("Started on A."), folder_id=folder_id)
    chat_id = started.turn.chat_id

    assert started.message.get("content") == "Started on A.", (
        f"the initial folder turn did not finish: {started.message}"
    )
    assert started.command_output() == f"machine-a:{OLD_WORKSPACE}"
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    # Replace machine-a with an orchestrator providing two user-scoped fixed templates.
    orch_conn = _orchestrator_connection(orchestrator, f"orch-{tag}", owner)
    _configure(admin, orch_conn, clear=(orchestrator,))
    template_b, template_b_id = _create_shared_template(admin, orch_conn, "Machine B", owner)
    template_c, _ = _create_shared_template(admin, orch_conn, "Machine C", owner)
    _update_folder(owner, folder_id, template_b, NEW_WORKSPACE)
    orchestrator.clear()
    orchestrator.set_cwd_calls.clear()

    # Another template that the folder does not point to stays rejected with 409.
    wrong_proxy = _proxy_cwd(owner, template_c, chat_id)
    assert (wrong_proxy.status_code, wrong_proxy.json().get("detail")) == (
        409,
        FOLDER_MACHINE_ONLY,
    ), (
        f"an unrelated template was not rejected on the proxy: "
        f"{wrong_proxy.status_code} {wrong_proxy.text}"
    )
    wrong_turn = _ask(
        owner,
        upstream,
        *_run_and_reply("Should not run on C."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=template_c,
    )
    assert _error_of(wrong_turn.message) == FOLDER_MACHINE_ONLY, (
        f"sending with an unrelated template was not rejected: {wrong_turn.message}"
    )
    assert wrong_turn.requests == [], "the model was asked on an unrelated template"
    assert orchestrator.requests_to("/execute") == [], "the unrelated template ran a command"
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    # The folder's new template is accepted on the proxy and recovers the existing folder chat.
    replaced_proxy = _proxy_cwd(owner, template_b, chat_id)
    assert replaced_proxy.status_code == 200, (
        f"the folder's new machine was rejected on the proxy (#36182): "
        f"{replaced_proxy.status_code} {replaced_proxy.text}"
    )
    recovered = _ask(
        owner,
        upstream,
        *_run_and_reply("Recovered on B."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=template_b,
    )
    assert not recovered.message.get("error"), (
        f"the follow-up turn failed after replacing the folder machine (#36182): "
        f"{recovered.message}"
    )
    assert recovered.message.get("content") == "Recovered on B.", (
        f"the follow-up turn did not finish cleanly: {recovered.message}"
    )
    assert recovered.offered_cwd() == NEW_WORKSPACE, (
        f"the model was not told the folder's new working directory: {recovered.offered_cwd()!r}"
    )
    assert recovered.command_output() == f"{template_b_id}:{NEW_WORKSPACE}", (
        f"the command did not run on the new machine in the new workspace: "
        f"{recovered.command_output()!r}"
    )
    assert (template_b_id, chat_id, NEW_WORKSPACE) in orchestrator.set_cwd_calls, (
        f"the new machine's working directory was not initialized: {orchestrator.set_cwd_calls}"
    )
    assert _stored_machine(owner, chat_id) == (template_b, NEW_WORKSPACE), (
        f"the chat did not persist the new machine and working directory: "
        f"{_stored_machine(owner, chat_id)}"
    )

    # A subsequent turn continues cleanly on the new machine without conflict.
    continued = _ask(
        owner,
        upstream,
        *_run_and_reply("Continued on B."),
        chat_id=chat_id,
        parent_id=recovered.turn.assistant_message_id,
        machine_id=template_b,
    )
    assert not continued.message.get("error"), f"the subsequent turn failed: {continued.message}"
    assert continued.message.get("content") == "Continued on B.", continued.message
    assert continued.command_output() == f"{template_b_id}:{NEW_WORKSPACE}"
    assert _stored_machine(owner, chat_id) == (template_b, NEW_WORKSPACE)


def test_a_folder_chat_keeps_its_live_machine_when_the_folder_switches(
    admin, make_user, servers, upstream
):
    owner = make_user()
    plain, orchestrator = servers
    tag = uuid.uuid4().hex[:8]
    machine_a = f"machine-a-{tag}"
    orch_conn = _orchestrator_connection(orchestrator, f"orch-{tag}", owner)

    _configure(
        admin,
        _plain_connection(plain, machine_a, owner),
        orch_conn,
        clear=(plain, orchestrator),
    )
    template_b, _ = _create_shared_template(admin, orch_conn, "Machine B", owner)

    folder_id = _create_folder(owner, machine_a, OLD_WORKSPACE)
    started = _ask(owner, upstream, *_run_and_reply("Started on A."), folder_id=folder_id)
    chat_id = started.turn.chat_id
    assert started.command_output() == f"machine-a:{OLD_WORKSPACE}"
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    # Switch the folder to template_b while machine-a is still available.
    _update_folder(owner, folder_id, template_b, NEW_WORKSPACE)
    orchestrator.clear()
    orchestrator.set_cwd_calls.clear()

    refused_proxy = _proxy_cwd(owner, template_b, chat_id)
    assert (refused_proxy.status_code, refused_proxy.json().get("detail")) == (
        409,
        MACHINE_CHANGED,
    ), (
        f"switching away from a live machine was not rejected on the proxy: "
        f"{refused_proxy.status_code} {refused_proxy.text}"
    )

    refused_turn = _ask(
        owner,
        upstream,
        *_run_and_reply("Should not switch while A is live."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=template_b,
    )
    assert _error_of(refused_turn.message) == MACHINE_CHANGED, (
        f"sending with the new folder machine while the saved machine is live was not refused: "
        f"{refused_turn.message}"
    )
    assert refused_turn.requests == [], (
        "the model was asked although the saved machine is still live"
    )
    assert orchestrator.requests_to("/execute") == [], (
        "the new machine ran while the saved one was live"
    )
    assert orchestrator.set_cwd_calls == [], (
        "the new machine's directory was initialized unexpectedly"
    )
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE), (
        f"the chat overwrote its live saved machine: {_stored_machine(owner, chat_id)}"
    )

    # The chat still continues cleanly on its original live machine.
    still_on_a = _ask(
        owner,
        upstream,
        *_run_and_reply("Still on A."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=machine_a,
    )
    assert not still_on_a.message.get("error"), (
        f"the live machine stopped working: {still_on_a.message}"
    )
    assert still_on_a.message.get("content") == "Still on A."
    assert still_on_a.command_output() == f"machine-a:{OLD_WORKSPACE}"


def test_a_non_owner_cannot_switch_an_unavailable_folder_chat_machine(
    admin, make_user, servers, upstream
):
    owner, collaborator = make_user(), make_user()
    plain, orchestrator = servers
    tag = uuid.uuid4().hex[:8]
    machine_a = f"machine-a-{tag}"

    _configure(admin, _plain_connection(plain, machine_a, owner, collaborator), clear=(plain,))
    folder_id = _create_folder(owner, machine_a, OLD_WORKSPACE)
    _share_folder_for_continue(owner, folder_id, collaborator)
    started = _ask(owner, upstream, *_run_and_reply("Started on A."), folder_id=folder_id)
    chat_id = started.turn.chat_id
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    # Remove machine-a and point the folder at template_b (accessible to both users).
    orch_conn = _orchestrator_connection(orchestrator, f"orch-{tag}", owner, collaborator)
    _configure(admin, orch_conn, clear=(orchestrator,))
    template_b, template_b_id = _create_shared_template(
        admin, orch_conn, "Machine B", owner, collaborator
    )
    _update_folder(owner, folder_id, template_b, NEW_WORKSPACE)
    orchestrator.clear()
    orchestrator.set_cwd_calls.clear()

    refused_proxy = _proxy_cwd(collaborator, template_b, chat_id)
    assert (refused_proxy.status_code, refused_proxy.json().get("detail")) == (
        403,
        OWNER_MACHINE_ONLY,
    ), (
        f"a non-owner was not rejected with 403 on the proxy: "
        f"{refused_proxy.status_code} {refused_proxy.text}"
    )

    refused_turn = _ask(
        collaborator,
        upstream,
        *_run_and_reply("Should not switch as collaborator."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=template_b,
    )
    assert _error_of(refused_turn.message) == OWNER_MACHINE_ONLY, (
        f"a collaborator switching the owner's unavailable machine was not refused: "
        f"{refused_turn.message}"
    )
    assert refused_turn.requests == [], (
        "the model was asked when a collaborator tried to switch machines"
    )
    assert orchestrator.requests_to("/execute") == [], "the new machine ran for the collaborator"
    assert orchestrator.set_cwd_calls == [], (
        "the collaborator initialized the new machine's directory"
    )
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE), (
        f"the collaborator mutated the chat's saved machine: {_stored_machine(owner, chat_id)}"
    )

    # The chat owner can still recover the same chat onto the folder's new machine.
    owner_recovered = _ask(
        owner,
        upstream,
        *_run_and_reply("Owner recovered on B."),
        chat_id=chat_id,
        parent_id=started.turn.assistant_message_id,
        machine_id=template_b,
    )
    assert not owner_recovered.message.get("error"), owner_recovered.message
    assert owner_recovered.message.get("content") == "Owner recovered on B."
    assert owner_recovered.command_output() == f"{template_b_id}:{NEW_WORKSPACE}"
    assert _stored_machine(owner, chat_id) == (template_b, NEW_WORKSPACE)
