"""Regression: folder chats stayed locked after the folder's unavailable machine changed or cleared.

open-webui#36182 (fix 59ce5c769, PR #36203): when a folder's fixed machine became unavailable and
was replaced with an available fixed machine, an open chat in that folder stayed on the old
machine with its composer disabled (`inert`) instead of switching to the new machine, saving the
new machine and working directory on the chat and initializing the working directory. When the
folder's unavailable machine was cleared, an open chat in that folder stayed disabled until reload
and the folder page kept the unavailable machine selected.

Discriminates: passes on fix/folder-chat-stale-machine 59ce5c769 (2/2, 5/5 consecutive runs);
fails on dev aa75482a9 (2/2 failed: both tests stay locked with `inert` true after editing the
folder to replace or clear its unavailable machine).
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Iterator

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.backends import wait_until
from harness.chat import send_message, wait_for_reply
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
from utils.cached_chat import ask, calling
from utils.chat_ui import chat_input, expect_reply
from utils.sidebar_folders import click_folder_menu_button, folder_row, open_advanced
from utils.tooltips import tooltip_button
from utils.user_terminals import listed_terminal

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

HOME = "/home/user"
OLD_WORKSPACE = "/old-workspace"
NEW_WORKSPACE = "/workspace"
ORCHESTRATOR_KEY = "sk-fake-orchestrator"
OFFLINE_PLACEHOLDER = "This machine is offline or not shared with you"
READY_PLACEHOLDER = "Send a Message"
UNAVAILABLE_MACHINE = "Unavailable machine"
MACHINE_CHANGED = "Chat machine selection changed"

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


def _serve_plain_machine(server: FakeTerminalServer, label: str) -> None:
    """Script a plain machine server that tracks per-session cwd and tags command output."""
    cwds: dict[str, str] = {}
    server.cors = True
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
    server.route("GET", "/api/config", json_answer({"features": {}}))
    server.route("GET", "/files/cwd", get_cwd)
    server.route("POST", "/files/cwd", post_cwd)
    server.route("GET", "/files/list", json_answer({"dir": HOME, "entries": []}))
    server.route("GET", "/files/read", (404, {"Content-Type": "text/plain"}, b"no such file"))
    server.route("GET", "/skills", json_answer([]))
    server.route("GET", "/files/search", json_answer({"results": []}))
    server.route("POST", "/execute", execute)


def _serve_orchestrator(server: FakeTerminalServer) -> None:
    """Script a fake Terminals orchestrator serving user-scoped templates and command routes."""
    templates: dict[str, dict] = {}
    cwds: dict[tuple[str, str], str] = {}
    server.cors = True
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
            request.headers.get("x-machine-template-id", ""),
            request.headers.get("x-session-id", ""),
        )
        return json_answer({"cwd": cwds.get(key, HOME), "home": HOME})

    def post_cwd(request):
        tpl_id = request.headers.get("x-machine-template-id", "")
        sid = request.headers.get("x-session-id", "")
        path = json.loads(request.body or b"{}").get("path", HOME)
        cwds[(tpl_id, sid)] = path
        server.set_cwd_calls.append((tpl_id, sid, path))
        return json_answer({"cwd": path, "home": HOME})

    def execute(request):
        tpl_id = request.headers.get("x-machine-template-id", "")
        sid = request.headers.get("x-session-id", "")
        cwd = cwds.get((tpl_id, sid), HOME)
        return json_answer({"output": [{"data": f"{tpl_id}:{cwd}"}], "cwd": cwd, "exit_code": 0})

    server.route("GET", "/api/v1/terminals/templates", list_templates)
    server.route("POST", "/api/v1/terminals/templates", add_template)
    server.route("GET", "/openapi.json", json_answer(SPEC))
    server.route("GET", "/api/config", json_answer({"features": {}}))
    server.route("GET", "/files/cwd", get_cwd)
    server.route("POST", "/files/cwd", post_cwd)
    server.route("GET", "/files/list", json_answer({"dir": HOME, "entries": []}))
    server.route("GET", "/files/read", (404, {"Content-Type": "text/plain"}, b"no such file"))
    server.route("GET", "/skills", json_answer([]))
    server.route("GET", "/files/search", json_answer({"results": []}))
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


def _create_folder(owner, name: str, machine_id: str, working_directory: str) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/folders/",
            json={
                "name": name,
                "data": {"machine_id": machine_id, "working_directory": working_directory},
            },
        )
    assert created.status_code == 200, f"creating the folder failed: {created.text}"
    return created.json()["id"]


def _seed_folder_chat(owner, upstream, folder_id: str) -> str:
    prompt = f"start on machine a {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("Started on A.", match=reply.answering(prompt)))
    with owner.client() as client:
        turn = send_message(client, prompt, folder_id=folder_id)
        message = wait_for_reply(client, turn)
    assert message.get("content") == "Started on A.", (
        f"the initial folder turn did not finish: {message}"
    )
    return turn.chat_id


def _stored_machine(actor, chat_id: str) -> tuple[str | None, str | None]:
    with actor.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}")
    assert stored.status_code == 200, f"reading the chat failed: {stored.text}"
    chat = stored.json()["chat"]
    return chat.get("machine_id"), chat.get("working_directory")


def _composer_container(page: Page) -> Locator:
    return chat_input(page).locator("xpath=ancestor::*[@data-composer-id][1]")


def _expect_composer_inert(page: Page, expected: bool, message: str) -> None:
    composer = _composer_container(page)
    input_box = chat_input(page).locator("xpath=ancestor::div[parent::*[@data-composer-id]][1]")
    controls_bar = composer.locator("[data-machine-controls]").locator(
        "xpath=ancestor::div[parent::*[@data-composer-id]][1]"
    )
    expect(input_box, message).to_have_js_property("inert", expected)
    expect(controls_bar, message).to_have_js_property("inert", expected)


def _machine_button(page: Page, label: str) -> Locator:
    return _composer_container(page).get_by_role("button", name=label, exact=True)


def _open_composer_machine_menu(page: Page, picked: str) -> Locator:
    expect(page.get_by_role("menu")).to_have_count(0)
    tooltip_button(_composer_container(page), picked).click()
    menu = page.get_by_role("menu")
    expect(menu).to_be_visible()
    return menu


def _expect_locked_on_unavailable_machine(page: Page) -> None:
    composer = _composer_container(page)
    expect(
        composer, "the composer should be locked while its machine is unavailable"
    ).to_be_visible()
    _expect_composer_inert(
        page, True, "the composer should be locked while its machine is unavailable"
    )
    expect(chat_input(page)).to_have_attribute("aria-label", OFFLINE_PLACEHOLDER)
    expect(composer.get_by_text(UNAVAILABLE_MACHINE, exact=True)).to_be_visible()


def _open_folder_dialog_from_sidebar(page: Page, name: str) -> Locator:
    opener = page.get_by_role("button", name="Open Sidebar", exact=True)
    if opener.is_visible():
        opener.click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    folders = sidebar.get_by_role("button", name="Folders", exact=True)
    expect(folders).to_be_visible()
    if folders.get_attribute("aria-expanded") != "true":
        folders.click()
    click_folder_menu_button(folder_row(sidebar, name))
    page.get_by_role("menu").get_by_role("menuitem", name="Edit", exact=True).click()
    dialog = page.get_by_role("dialog", name="Edit Folder")
    expect(dialog.get_by_placeholder("Enter folder name")).to_have_value(name)
    open_advanced(dialog)
    return dialog


def _open_folder_dialog_from_folder_page(page: Page, name: str) -> Locator:
    page.get_by_role("button", name="Edit Folder", exact=True).click()
    dialog = page.get_by_role("dialog", name="Edit Folder")
    expect(dialog.get_by_placeholder("Enter folder name")).to_have_value(name)
    open_advanced(dialog)
    return dialog


def _folder_machine_button(dialog: Locator) -> Locator:
    return dialog.get_by_role("button", name=re.compile(r"^Machine: "))


def _save_folder_dialog(page: Page, dialog: Locator) -> None:
    dialog.get_by_role("button", name="Save", exact=True).click()
    expect(dialog).to_be_hidden()
    expect(page.get_by_text("Folder updated successfully")).to_be_visible()


def test_replacing_an_unavailable_folder_machine_unlocks_and_continues_the_folder_chat(
    admin, make_user, page_for, servers, upstream
):
    owner = make_user()
    plain, orchestrator = servers
    tag = uuid.uuid4().hex[:8]
    machine_a = f"machine-a-{tag}"
    folder_name = f"Project {tag}"
    machine_b_name = f"Machine B {tag}"

    _configure(admin, _plain_connection(plain, machine_a, owner), clear=(plain,))
    folder_id = _create_folder(owner, folder_name, machine_a, OLD_WORKSPACE)
    chat_id = _seed_folder_chat(owner, upstream, folder_id)
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    orch_conn = _orchestrator_connection(orchestrator, f"orch-{tag}", owner)
    _configure(admin, orch_conn, clear=(orchestrator,))
    template_b, template_b_id = _create_shared_template(admin, orch_conn, machine_b_name, owner)
    orchestrator.clear()
    orchestrator.set_cwd_calls.clear()

    page = page_for(owner, path=f"/c/{chat_id}")
    expect_reply(page, "Started on A.")
    _expect_locked_on_unavailable_machine(page)

    dialog = _open_folder_dialog_from_sidebar(page, folder_name)
    expect(_folder_machine_button(dialog)).to_have_accessible_name(
        f"Machine: {UNAVAILABLE_MACHINE}"
    )
    _folder_machine_button(dialog).click()
    listed_terminal(page, machine_b_name).click()
    expect(_folder_machine_button(dialog)).to_have_accessible_name(f"Machine: {machine_b_name}")
    dialog.get_by_label("Working directory").fill(NEW_WORKSPACE)
    _save_folder_dialog(page, dialog)

    _expect_composer_inert(
        page,
        False,
        "the open folder chat stayed locked after replacing its unavailable machine (#36182)",
    )
    expect(chat_input(page)).to_have_attribute("aria-label", READY_PLACEHOLDER)
    expect(_machine_button(page, machine_b_name)).to_be_visible()
    expect(_composer_container(page).get_by_text(UNAVAILABLE_MACHINE, exact=True)).to_have_count(0)
    expect(
        _composer_container(page).get_by_role("button", name="Choose working directory")
    ).to_contain_text("workspace")

    assert wait_until(lambda: _stored_machine(owner, chat_id) == (template_b, NEW_WORKSPACE), 15), (
        f"the saved chat did not switch to the folder's new machine and working directory: "
        f"{_stored_machine(owner, chat_id)}"
    )
    assert wait_until(
        lambda: (template_b_id, chat_id, NEW_WORKSPACE) in orchestrator.set_cwd_calls, 15
    ), (
        f"the new machine's working directory was not initialized via POST /files/cwd: "
        f"{orchestrator.set_cwd_calls}"
    )

    followup = f"check new workspace {tag}"
    ask(
        page,
        upstream,
        followup,
        calling("run_command", {"command": "pwd", "wait": 10}),
        reply.text("Recovered on B."),
    )
    expect(page.get_by_text(MACHINE_CHANGED)).to_have_count(0)
    expect(page.get_by_text(OFFLINE_PLACEHOLDER)).to_have_count(0)

    answered = [req for req in upstream.chat_requests() if reply.answering(followup)(req)]
    assert answered, f"the provider never received the follow-up turn {followup!r}"
    tool_descriptions = [
        tool["function"].get("description", "")
        for tool in answered[0].get("tools") or []
        if tool["function"]["name"] == "run_command"
    ]
    assert tool_descriptions, f"run_command was not offered: {answered[0].get('tools')}"
    assert offered_cwd(tool_descriptions[0]) == NEW_WORKSPACE, (
        f"the model was not told the new working directory: {offered_cwd(tool_descriptions[0])!r}"
    )
    tool_results = [
        json.loads(entry["content"])
        for entry in conversation(answered[-1])
        if entry["role"] == "tool"
    ]
    assert tool_results, f"run_command never ran; model saw {conversation(answered[-1])}"
    command_output = "".join(chunk["data"] for chunk in tool_results[-1]["output"])
    assert command_output == f"{template_b_id}:{NEW_WORKSPACE}", (
        f"the command did not run on the replacement machine in {NEW_WORKSPACE}: {command_output!r}"
    )
    assert _stored_machine(owner, chat_id) == (template_b, NEW_WORKSPACE)


def test_clearing_an_unavailable_folder_machine_unlocks_the_open_chat_and_clears_the_folder_page(
    admin, make_user, page_for, servers, upstream
):
    owner = make_user()
    plain, orchestrator = servers
    tag = uuid.uuid4().hex[:8]
    machine_a = f"machine-a-{tag}"
    chat_folder_name = f"Chat Project {tag}"
    page_folder_name = f"Page Project {tag}"
    machine_b_name = f"Machine B {tag}"

    _configure(admin, _plain_connection(plain, machine_a, owner), clear=(plain,))
    chat_folder_id = _create_folder(owner, chat_folder_name, machine_a, OLD_WORKSPACE)
    page_folder_id = _create_folder(owner, page_folder_name, machine_a, OLD_WORKSPACE)
    chat_id = _seed_folder_chat(owner, upstream, chat_folder_id)
    assert _stored_machine(owner, chat_id) == (machine_a, OLD_WORKSPACE)

    orch_conn = _orchestrator_connection(orchestrator, f"orch-{tag}", owner)
    _configure(admin, orch_conn, clear=(orchestrator,))
    _create_shared_template(admin, orch_conn, machine_b_name, owner)

    # Part 1: clearing the unavailable folder machine immediately unlocks the open folder chat.
    page = page_for(owner, path=f"/c/{chat_id}")
    expect_reply(page, "Started on A.")
    _expect_locked_on_unavailable_machine(page)

    dialog = _open_folder_dialog_from_sidebar(page, chat_folder_name)
    expect(_folder_machine_button(dialog)).to_have_accessible_name(
        f"Machine: {UNAVAILABLE_MACHINE}"
    )
    _folder_machine_button(dialog).click()
    unavailable_entry = listed_terminal(page, UNAVAILABLE_MACHINE)
    expect(unavailable_entry).to_be_checked()
    unavailable_entry.click()
    expect(_folder_machine_button(dialog)).to_have_accessible_name("Machine: None")
    _save_folder_dialog(page, dialog)

    _expect_composer_inert(
        page,
        False,
        "the open folder chat stayed locked until reload after clearing its machine (#36182)",
    )
    expect(chat_input(page)).to_have_attribute("aria-label", READY_PLACEHOLDER)

    # With the folder lock gone, the person can clear the chat's old machine and keep chatting.
    _open_composer_machine_menu(page, UNAVAILABLE_MACHINE)
    listed_terminal(page, UNAVAILABLE_MACHINE).click()
    expect(_machine_button(page, "Machine")).to_be_visible()
    expect(_machine_button(page, UNAVAILABLE_MACHINE)).to_have_count(0)
    ask(page, upstream, f"continue unlocked {tag}", reply.text("Unlocked without reload."))

    # Part 2: clearing the unavailable machine on the folder page clears its pill right away.
    page.goto(f"/folders/{page_folder_id}")
    expect(page.get_by_role("button", name="Edit Folder", exact=True)).to_be_visible()
    _expect_locked_on_unavailable_machine(page)

    folder_dialog = _open_folder_dialog_from_folder_page(page, page_folder_name)
    expect(_folder_machine_button(folder_dialog)).to_have_accessible_name(
        f"Machine: {UNAVAILABLE_MACHINE}"
    )
    _folder_machine_button(folder_dialog).click()
    unavailable_entry = listed_terminal(page, UNAVAILABLE_MACHINE)
    expect(unavailable_entry).to_be_checked()
    unavailable_entry.click()
    expect(_folder_machine_button(folder_dialog)).to_have_accessible_name("Machine: None")
    _save_folder_dialog(page, folder_dialog)

    _expect_composer_inert(
        page,
        False,
        "the folder page stayed locked after clearing its unavailable machine (#36182)",
    )
    expect(
        _composer_container(page).get_by_text(UNAVAILABLE_MACHINE, exact=True),
        "the folder page kept the unavailable machine pill after clearing it (#36182)",
    ).to_have_count(0)
    expect(_machine_button(page, "Machine")).to_be_visible()
    expect(chat_input(page)).to_have_attribute("aria-label", READY_PLACEHOLDER)
