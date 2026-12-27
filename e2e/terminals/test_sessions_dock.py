"""Journey: the Sessions dock under a terminal's file browser.

Under the file browser the commands the model started in the chat are listed: a strip labelled
Sessions with the number of running ones, hidden while there are none. Opened, each command is a
tab that says in its tooltip whether it runs or with which code it ended, and shows the command
line and its output, read only. A finished command can be dismissed and stays gone although
the terminal still lists it; a running one cannot.

On a real Open Terminal the scripted model starts one command that waits and one that ends
with code 4: both are listed with their state and output, typing into the output reaches
nothing, the waiting command ends once it is fed through the terminal, and both are dismissed.

On a fake terminal the test speaks for the terminal's streams. The dock asks for the list and
the output in the chat's name, reads output on from where it has read to after a broken stream
and says "Live updates unavailable" meanwhile; the arrow keys and Home move between the
commands, and the one in front gets its output. Where the list's stream never delivers anything
the dock asks over HTTP every second instead, and says when earlier output was left out. A
stream the terminal closes with a 4xxx code is not opened again.

Since v0.14.0 (dev c4588285f) the Machine menu's More options also opens a Sessions modal listing
all shells and commands running on that machine across chats, showing each session's chat title
or Temporary chat, opening a saved chat when clicked, refreshing on demand, stopping individual
sessions or all of them via Stop all after confirmation and showing an alert when the listing fails.

Since ac43aee1b, while background machine commands started by the model are running in a saved
chat, the chat UI shows a BackgroundWork strip (`2 commands` / `1 command`) below the messages
whose click opens the chat's Status menu listing the running commands under Threads, updates the
count as each command finishes and clears the strip once all background commands exit.

Discriminates: green on the dev c15f28649 build (and the Sessions modal on dev c4588285f); in
frontend copies of it, three builds:

- A: a dismissed command that comes back with the next list fails the live test; no fallback
  to asking fails the every second test; a stream closed with 4003 that is opened again fails
  the refused test.
- B: output shown without its command line fails the real terminal test (and the two fake
  tests that read the command line).
- C: left out output not mentioned fails the every second test; a broken stream that is not
  opened again fails the refused test; streams that sign in without the chat fail the live test
  and the real terminal test (no command is listed).
- D: arrow keys that do not move fail the live test; finished commands counted as running fail
  the real terminal test.
- E: output read from the start every time fails the live test and the every second test; a
  broken stream that is not mentioned fails the refused test.
- BackgroundWork: passes on dev 5168c0b61; in a backend copy, omitting the `list_processes` block
  from `get_chat_children` in `routers/chats.py` turns
  `test_background_work_shows_running_commands_in_chat_and_clears_when_done` red (the `2 commands`
  strip never appears).
- Touch resize: since v0.14.2 (49a364ecf8, #36634) the Sessions dock drag handle uses pointer
  capture so a finger drag resizes it. Passes on v0.14.3 (c1314f8247); no pre-fix frontend build
  was available locally to run the negative proof.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from urllib.parse import parse_qs, unquote, urlparse

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.chat import ask as api_ask
from harness.listener import json_answer
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    TerminalSession,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from utils.cached_chat import (
    ask,
    calling,
    calling_together,
    choose_terminal,
    open_files_tab,
    pick_terminal,
)
from utils.chat_ui import chat_input, close_menu, expect_reply, send
from utils.phone import PHONE, swipe
from utils.shell_tab import READABLE_SHELL, expect_on_screen, screen_of
from utils.tooltips import tooltip_button
from utils.user_terminals import listed_terminal, open_terminal_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

HOME = "/home/user/"
COMMAND = "make chart"
PROCESS = "chart-1"
NO_LIVE_UPDATES = "Live updates unavailable"
SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {"operationId": "run_command", "responses": {"200": {"description": "ok"}}}
        }
    },
}


@pytest.fixture
def terminal(admin, preserve):
    """A fake terminal that serves an empty home folder; its connection is saved by the test."""
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        server.route("GET", "/openapi.json", json_answer(SPEC))
        server.route("GET", "/api/config", json_answer({"features": {"terminal": True}}))
        server.route("GET", "/files/cwd", json_answer({"cwd": HOME, "home": HOME}))
        server.route("POST", "/files/cwd", json_answer({"cwd": HOME}))
        server.route("GET", "/files/list", json_answer({"entries": [], "writable": True}))
        yield server


def _connect(admin, terminal: FakeTerminalServer, person) -> str:
    name = f"Chart room {uuid.uuid4().hex[:6]}"
    connection = terminal.connection(name=name, config={"access_grants": [read_grant(person.id)]})
    with admin.client() as client:
        configure_terminals(client, connection)
    return name


def _wait_until(condition, seconds: float = 15.0) -> None:
    """Wait for a state the page or the terminal reaches on its own; the caller asserts it."""
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)


def _process(status: str = "running", exit_code: int | None = None, **fields) -> dict:
    listed = {"id": PROCESS, "command": COMMAND, "status": status, "exit_code": exit_code}
    return {**listed, **fields}


def _output(text: str, next_offset: int, **process) -> dict:
    return {
        **_process(**process),
        "output": [{"type": "output", "data": text}],
        "next_offset": next_offset,
        "truncated": False,
    }


def _stream(terminal: FakeTerminalServer, path: str, number: int = 1) -> TerminalSession:
    """The `number`th stream (from 1) a page opened on the terminal's `path`, signed in."""

    def opened() -> list[TerminalSession]:
        return [session for session in terminal.sessions if urlparse(session.path).path == path]

    _wait_until(lambda: len(opened()) >= number)
    assert len(opened()) >= number, (
        f"the page opened {len(opened())} streams on {path}, expected {number}; the terminal "
        f"saw {[session.path for session in terminal.sessions]}"
    )
    session = opened()[number - 1]
    session.authenticated()
    return session


def _asked_for(path: str) -> dict[str, str]:
    """The query of a request or stream path, each parameter once."""
    return {name: values[0] for name, values in parse_qs(urlparse(path).query).items()}


def _saved_chat_with_files(page: Page, upstream, terminal: str) -> str:
    """Pick the terminal, ask one question and open the file browser; returns the chat's id."""
    choose_terminal(page, terminal)
    question = f"plan the harbour walk {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Start at the lighthouse.", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Start at the lighthouse.")
    expect(page).to_have_url(re.compile(r"/c/"))
    open_files_tab(page)
    return page.url.rsplit("/", 1)[-1]


def _dock(page: Page) -> Locator:
    # the dock has no role or name of its own
    return page.locator(".terminal-dock")


def _collapsed(page: Page) -> Locator:
    """The bar of the collapsed dock: Sessions and how many of them run."""
    return _dock(page).get_by_role("button", name=re.compile(r"^Sessions"))


def _session_tabs(page: Page) -> Locator:
    return _dock(page).get_by_role("tablist", name="Sessions").get_by_role("tab")


def _states(page: Page) -> list[str]:
    """Each listed command with its state, as its tab's tooltip reads, sorted."""
    return sorted(tab.get_attribute("title") or "" for tab in _session_tabs(page).all())


def _expect_states(page: Page, *expected: str) -> None:
    _wait_until(lambda: _states(page) == sorted(expected))
    assert _states(page) == sorted(expected), f"the dock lists {_states(page)}"


def _expect_dock_error(page: Page, text: str) -> None:
    """The dock error shows visibly and reaches the dock's live region."""
    dock = _dock(page)
    expect(dock.locator("[aria-live]")).to_have_text(text)
    expect(
        dock.get_by_text(text, exact=True).and_(page.locator(":not([aria-live])"))
    ).to_be_visible()


def test_the_dock_follows_the_terminals_live_list_and_output_of_the_chats_commands(
    terminal, admin, make_user, page_for, upstream
):
    person = make_user()
    name = _connect(admin, terminal, person)
    terminal.script_sessions(lambda session: None, "/execute")
    terminal.script_sessions(lambda session: None, "/execute/*")
    page = page_for(person, init_script=READABLE_SHELL)
    chat_id = _saved_chat_with_files(page, upstream, name)

    listing = _stream(terminal, "/execute")
    assert listing.auth.get("chat_id") == chat_id, (
        f"the dock of chat {chat_id} asked for the commands of {listing.auth}"
    )
    expect(page.get_by_role("region", name="File browser")).to_be_visible()
    listing.send(json.dumps([]))
    expect(_collapsed(page)).to_be_hidden()

    listing.send(json.dumps([_process()]))
    expect(_collapsed(page)).to_have_text(re.compile(r"^\s*Sessions\s*1\s*$"))
    _collapsed(page).click()
    _expect_states(page, f"{COMMAND} (Running)")
    expect(_dock(page).get_by_role("button", name=f"Dismiss {COMMAND}")).to_have_count(0)

    output = _stream(terminal, f"/execute/{PROCESS}/status")
    asked = _asked_for(output.path)
    assert (asked.get("offset"), asked.get("tail")) == ("0", "1000"), (
        f"the dock asked for the command's output with {output.path}"
    )
    assert output.auth.get("chat_id") == chat_id, output.auth
    output.send(json.dumps(_output("plotting depth\r\n", next_offset=1)))
    expect_on_screen(_dock(page), f"$ {COMMAND}")
    expect_on_screen(_dock(page), "plotting depth")
    expect(_dock(page).get_by_text(NO_LIVE_UPDATES)).to_have_count(0)

    # the output's stream breaks and is picked up after what was read
    output.close(1011)
    resumed = _stream(terminal, f"/execute/{PROCESS}/status", 2)
    assert _asked_for(resumed.path)["offset"] == "1", (
        f"after one piece of output the dock asked again with {resumed.path}"
    )
    _expect_dock_error(page, NO_LIVE_UPDATES)
    resumed.send(json.dumps(_output("plotted\r\n", next_offset=2, status="done", exit_code=3)))
    expect_on_screen(_dock(page), "plotted")
    expect(_dock(page).get_by_text(NO_LIVE_UPDATES)).to_have_count(0)
    _expect_states(page, f"{COMMAND} (Exit 3)")
    shown = screen_of(_dock(page))
    assert shown.count(f"$ {COMMAND}") == 1 and shown.count("plotting depth") == 1, (
        f"after the stream was picked up again the output reads {shown!r}"
    )

    second = _process(id="tide-2", command="print tides")
    listing.send(json.dumps([_process("done", 3), second]))
    _expect_states(page, f"{COMMAND} (Exit 3)", "print tides (Running)")
    # the arrow keys move between the commands, and the one in front streams its output
    first, last = _session_tabs(page).all()
    first.focus()
    page.keyboard.press("ArrowRight")
    expect(last).to_have_attribute("aria-selected", "true")
    expect(last).to_be_focused()
    following = _stream(terminal, "/execute/tide-2/status")
    following.send(json.dumps(_output("high 06:20\r\n", 1, id="tide-2", command="print tides")))
    expect_on_screen(_dock(page), "$ print tides")
    expect_on_screen(_dock(page), "high 06:20")
    page.keyboard.press("Home")
    expect(first).to_have_attribute("aria-selected", "true")
    expect_on_screen(_dock(page), "plotted")
    _dock(page).get_by_role("button", name=f"Dismiss {COMMAND}").click()
    _expect_states(page, "print tides (Running)")
    # the terminal still lists the dismissed command
    listing.send(json.dumps([_process("done", 3), {**second, "status": "done", "exit_code": 0}]))
    _expect_states(page, "print tides (Exit 0)")
    _dock(page).get_by_role("button", name="Dismiss print tides").click()
    expect(_dock(page)).to_be_hidden()


def test_without_live_updates_the_dock_asks_the_terminal_every_second(
    terminal, admin, make_user, page_for
):
    person = make_user()
    name = _connect(admin, terminal, person)
    # what the terminal holds of the command: its pieces of output and its state
    held = [(["plotting depth\r\n"], _process())]

    def read(request):
        pieces, process = held[-1]
        offset = int(_asked_for(request.path).get("offset", 0))
        output = [{"type": "output", "data": piece} for piece in pieces[offset:]]
        truncated = process["status"] != "running"
        answer = {**process, "output": output, "next_offset": len(pieces), "truncated": truncated}
        return json_answer(answer)

    terminal.refuse_sessions(404, "/execute")
    terminal.route("GET", "/execute", lambda request: json_answer([held[-1][1]]))
    terminal.route("GET", f"/execute/{PROCESS}/status", read)
    page = page_for(person, init_script=READABLE_SHELL)
    pick_terminal(page, name)

    expect(_collapsed(page)).to_have_text(re.compile(r"^\s*Sessions\s*1\s*$"))
    asked = len(terminal.requests_to("/execute"))
    _wait_until(lambda: len(terminal.requests_to("/execute")) >= asked + 2)
    assert len(terminal.requests_to("/execute")) >= asked + 2, (
        "the dock stopped asking the terminal for its commands"
    )
    _collapsed(page).click()
    _expect_states(page, f"{COMMAND} (Running)")
    expect_on_screen(_dock(page), f"$ {COMMAND}")
    expect_on_screen(_dock(page), "plotting depth")
    first_read = terminal.requests_to(f"/execute/{PROCESS}/status")[0]
    assert _asked_for(first_read.path) == {"wait": "0", "offset": "0", "tail": "1000"}, (
        f"the dock read the command's output with {first_read.path}"
    )

    held.append((["plotting depth\r\n", "plotted\r\n"], _process("done", 0)))
    expect_on_screen(_dock(page), "plotted")
    reads = [request.path for request in terminal.requests_to(f"/execute/{PROCESS}/status")]
    assert {_asked_for(read)["offset"] for read in reads} == {"0", "1"}, (
        f"with one piece of output read the dock read on with {reads}"
    )
    _expect_states(page, f"{COMMAND} (Exit 0)")
    shown = screen_of(_dock(page))
    assert "[Earlier output omitted]" in shown and shown.count("plotting depth") == 1, (
        f"with output left out the dock reads {shown!r}"
    )
    expect(_dock(page).get_by_text(NO_LIVE_UPDATES)).to_have_count(0)


def test_a_dock_refused_the_terminals_live_list_says_so_and_does_not_ask_again(
    terminal, admin, make_user, page_for
):
    person = make_user()
    name = _connect(admin, terminal, person)
    terminal.script_sessions(lambda session: None, "/execute")
    terminal.route("GET", "/execute", json_answer([_process()]))
    page = page_for(person, init_script=READABLE_SHELL)
    pick_terminal(page, name)
    listing = _stream(terminal, "/execute")
    listing.send(json.dumps([_process()]))
    _collapsed(page).click()
    _expect_states(page, f"{COMMAND} (Running)")

    # a broken stream is opened again
    listing.close(1011)
    _expect_dock_error(page, NO_LIVE_UPDATES)
    again = _stream(terminal, "/execute", 2)
    again.send(json.dumps([_process()]))
    expect(_dock(page).get_by_text(NO_LIVE_UPDATES)).to_have_count(0)

    again.close(4003)
    _expect_dock_error(page, NO_LIVE_UPDATES)
    _expect_states(page, f"{COMMAND} (Running)")
    # nothing more happens: no third stream and no request for the list
    time.sleep(3)
    opened = [
        session.path for session in terminal.sessions if urlparse(session.path).path == "/execute"
    ]
    assert len(opened) == 2 and not terminal.requests_to("/execute"), (
        f"after the refusal the dock opened {opened} and asked "
        f"{len(terminal.requests_to('/execute'))} times for the list"
    )


def _commands(person, connection: dict, chat_id: str) -> dict[str, dict]:
    """The commands the terminal lists for the chat, by command line."""
    with person.client() as client:
        listed = client.get(
            f"/api/v1/machines/{connection['id']}/execute", headers={"X-Session-Id": chat_id}
        )
    assert listed.status_code == 200, listed.text
    return {process["command"]: process for process in listed.json()}


def test_the_commands_the_model_runs_are_listed_with_their_output_and_state_until_dismissed(
    open_terminal, admin, make_user, preserve, page_for, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    connection = open_terminal.connection(
        name=f"Harbour {uuid.uuid4().hex[:6]}",
        config={"access_grants": [read_grant(person.id)]},
    )
    with admin.client() as client:
        configure_terminals(client, connection)
    page = page_for(person, init_script=READABLE_SHELL)
    pick_terminal(page, connection["name"])
    page.keyboard.press("Control+Backslash")
    expect(page.get_by_role("region", name="File browser")).to_be_visible()
    expect(_collapsed(page)).to_be_hidden()

    tag = uuid.uuid4().hex[:8]
    waiting = f"printf 'chart %s\\n' open-{tag}; cat"
    finished = f"printf 'chart %s\\n' done-{tag}; exit 4"
    ask(
        page,
        upstream,
        f"start the chart jobs {tag}",
        calling("run_command", {"command": waiting, "background": True}),
        calling("run_command", {"command": finished, "wait": 10}),
        reply.text("Both are started."),
    )
    chat_id = page.url.rsplit("/", 1)[-1]
    expect(_collapsed(page)).to_have_text(re.compile(r"^\s*Sessions\s*1\s*$"))
    _collapsed(page).click()
    _expect_states(page, f"{waiting} (Running)", f"{finished} (Exit 4)")
    expect(_dock(page).get_by_role("button", name=f"Dismiss {waiting}")).to_have_count(0)

    _session_tabs(page).filter(has_text=f"open-{tag}").click()
    expect_on_screen(_dock(page), f"$ {waiting}")
    expect_on_screen(_dock(page), f"chart open-{tag}")
    # the output is only shown: what is typed over it goes nowhere
    typed = _dock(page).get_by_role("textbox", name="Terminal input").locator("visible=true")
    typed.press_sequentially(f"typed-{tag}")
    typed.press("Enter")
    process = _commands(person, connection, chat_id)[waiting]
    with person.client() as client:
        fed = client.post(
            f"/api/v1/machines/{connection['id']}/execute/{process['id']}/input",
            headers={"X-Session-Id": chat_id},
            json={"input": f"fed-{tag}\\n\\x04"},
        )
    assert fed.status_code == 200, fed.text
    expect_on_screen(_dock(page), f"fed-{tag}")
    _expect_states(page, f"{waiting} (Exit 0)", f"{finished} (Exit 4)")
    assert f"typed-{tag}" not in screen_of(_dock(page)), (
        f"what was typed into the dock reached the command: {screen_of(_dock(page))!r}"
    )

    _session_tabs(page).filter(has_text=f"done-{tag}").click()
    expect_on_screen(_dock(page), f"chart done-{tag}")
    _dock(page).get_by_role("button", name=f"Dismiss {finished}").click()
    _expect_states(page, f"{waiting} (Exit 0)")
    _dock(page).get_by_role("button", name=f"Dismiss {waiting}").click()
    expect(_dock(page)).to_be_hidden()
    assert set(_commands(person, connection, chat_id)) == {waiting, finished}, (
        "dismissing a command from the dock removed it from the terminal"
    )


def _open_machine_sessions_modal(page: Page, machine_name: str) -> Locator:
    menu = open_terminal_menu(page)
    row = menu.get_by_role("menuitemradio", name=machine_name, exact=True)
    expect(row).to_be_visible()
    row.hover()
    more = menu.get_by_role("menuitem", name=f"More options for {machine_name}")
    more.click()
    expect(more).to_have_attribute("aria-expanded", "true")
    options = page.get_by_role("menu").filter(has_not=more)
    options.get_by_role("menuitem", name="Settings", exact=True).filter(has_text="Settings").click()
    dialog = page.get_by_role("dialog", name=f"Settings: {machine_name}", exact=True)
    expect(dialog).to_be_visible()
    dialog.get_by_role("tab", name="Sessions", exact=True).click()
    return dialog


def _create_titled_chat(person, upstream, title: str, prompt: str, answer: str) -> str:
    upstream.queue(reply.text(answer, match=reply.answering(prompt)))
    with person.client() as client:
        turn, _ = api_ask(client, prompt)
        renamed = client.post(f"/api/v1/chats/{turn.chat_id}", json={"chat": {"title": title}})
        assert renamed.status_code == 200, renamed.text
    return turn.chat_id


def test_the_machine_sessions_modal_lists_opens_and_stops_sessions_across_chats(
    terminal, admin, make_user, page_for, upstream
):
    person = make_user()
    machine_name = _connect(admin, terminal, person)
    tag = uuid.uuid4().hex[:6]
    chat_a_title = f"Harbour Chart {tag}"
    chat_b_title = f"Tide Forecast {tag}"
    chat_a_answer = f"Harbour chart ready {tag}."
    chat_b_answer = f"Tide forecast ready {tag}."
    chat_a_id = _create_titled_chat(
        person, upstream, chat_a_title, f"prepare harbour chart {tag}", chat_a_answer
    )
    chat_b_id = _create_titled_chat(
        person, upstream, chat_b_title, f"prepare tide forecast {tag}", chat_b_answer
    )

    started = "2026-01-15T10:00:00Z"
    active = [
        {
            "kind": "shell",
            "id": "sh-1",
            "chat_id": chat_a_id,
            "command": "vim",
            "pid": 101,
            "created_at": started,
        },
        {
            "kind": "command",
            "id": "cmd-1",
            "chat_id": chat_b_id,
            "command": "python train.py",
            "pid": 202,
            "created_at": started,
        },
        {
            "kind": "command",
            "id": "cmd-2",
            "chat_id": f"temporary:sess-{tag}:tmp",
            "command": "npm run dev",
            "pid": 303,
            "created_at": started,
        },
    ]
    deleted: list[tuple[str, str]] = []
    fail_list = [False]

    def list_sessions(_request):
        if fail_list[0]:
            return json_answer({"detail": "sessions backend offline"}, 500)
        return json_answer(list(active))

    def stop_session(kind: str, session_id: str):
        def handler(_request):
            deleted.append((kind, session_id))
            active[:] = [
                item
                for item in active
                if not (item["kind"] == kind and item["id"] == unquote(session_id))
            ]
            return json_answer({"status": "stopped"})

        return handler

    terminal.route("GET", "/sessions", list_sessions)
    for kind, sid in [
        ("shell", "sh-1"),
        ("shell", "sh-2"),
        ("command", "cmd-1"),
        ("command", "cmd-2"),
    ]:
        terminal.route("DELETE", f"/sessions/{kind}/{sid}", stop_session(kind, sid))

    page = page_for(person, path=f"/c/{chat_b_id}")
    expect(page.get_by_text(chat_b_answer)).to_be_visible()

    dialog = _open_machine_sessions_modal(page, machine_name)
    expect(dialog.get_by_text("1 shell · 2 commands")).to_be_visible()
    vim_row = dialog.get_by_role("button", name=re.compile(rf"vim.*{re.escape(chat_a_title)}"))
    train_row = dialog.get_by_role(
        "button", name=re.compile(rf"python train\.py.*{re.escape(chat_b_title)}")
    )
    temp_row = dialog.get_by_role("button", name=re.compile(r"npm run dev.*Temporary chat"))
    expect(vim_row).to_be_enabled()
    expect(train_row).to_be_enabled()
    expect(temp_row).to_be_disabled()

    # Clicking a session belonging to another saved chat closes the modal and opens that chat.
    vim_row.click()
    expect(dialog).to_have_count(0)
    expect(page).to_have_url(re.compile(rf"/c/{re.escape(chat_a_id)}$"))
    expect(page.get_by_text(chat_a_answer)).to_be_visible()

    dialog = _open_machine_sessions_modal(page, machine_name)
    expect(dialog.get_by_text("1 shell · 2 commands")).to_be_visible()

    # Refresh picks up a newly started shell (with no foreground command, labelled Shell).
    active.append(
        {
            "kind": "shell",
            "id": "sh-2",
            "chat_id": chat_a_id,
            "command": None,
            "pid": 404,
            "created_at": started,
        }
    )
    dialog.get_by_role("button", name="Refresh", exact=True).click()
    expect(dialog.get_by_text("2 shells · 2 commands")).to_be_visible()
    expect(
        dialog.get_by_role("button", name=re.compile(rf"Shell.*{re.escape(chat_a_title)}"))
    ).to_be_visible()

    # Stopping a single shell asks to confirm, calls DELETE on the terminal and removes the row.
    dialog.get_by_role("button", name=re.compile(rf"vim.*{re.escape(chat_a_title)}")).hover()
    dialog.get_by_role("button", name="Stop vim", exact=True).click()
    confirm_shell = page.get_by_role("dialog", name="Stop this shell?", exact=True)
    expect(confirm_shell).to_be_visible()
    confirm_shell.get_by_role("button", name="Stop", exact=True).click()
    expect(confirm_shell).to_have_count(0)
    expect(dialog.get_by_text("1 shell · 2 commands")).to_be_visible()
    expect(dialog.get_by_role("button", name="Stop vim", exact=True)).to_have_count(0)
    assert ("shell", "sh-1") in deleted, f"terminal did not receive DELETE for sh-1: {deleted}"

    # Stopping a single command asks to confirm, calls DELETE on the terminal and updates counts.
    dialog.get_by_role(
        "button", name=re.compile(rf"python train\.py.*{re.escape(chat_b_title)}")
    ).hover()
    dialog.get_by_role("button", name="Stop python train.py", exact=True).click()
    confirm_cmd = page.get_by_role("dialog", name="Stop this command?", exact=True)
    expect(confirm_cmd).to_be_visible()
    confirm_cmd.get_by_role("button", name="Stop", exact=True).click()
    expect(confirm_cmd).to_have_count(0)
    expect(dialog.get_by_text("1 shell · 1 command")).to_be_visible()
    expect(dialog.get_by_role("button", name="Stop python train.py", exact=True)).to_have_count(0)
    assert ("command", "cmd-1") in deleted, f"terminal did not receive DELETE for cmd-1: {deleted}"

    # Stop all clears every remaining session on the terminal and shows Nothing running.
    dialog.get_by_role("button", name="Stop all", exact=True).click()
    confirm_all = page.get_by_role("dialog", name="Stop all 2?", exact=True)
    expect(confirm_all).to_be_visible()
    confirm_all.get_by_role("button", name="Stop all", exact=True).click()
    expect(confirm_all).to_have_count(0)
    expect(dialog.get_by_text("Nothing running", exact=True)).to_be_visible()
    expect(dialog.get_by_role("button", name="Stop all", exact=True)).to_have_count(0)
    assert active == [], f"Stop all left sessions running on the terminal: {active}"
    assert set(deleted) == {
        ("shell", "sh-1"),
        ("shell", "sh-2"),
        ("command", "cmd-1"),
        ("command", "cmd-2"),
    }, f"unexpected DELETE calls on terminal: {deleted}"

    # A failing sessions listing shows the error visibly and announces it via the live region.
    fail_list[0] = True
    dialog.get_by_role("button", name="Refresh", exact=True).click()
    live = dialog.locator("[aria-live]").filter(has_text="Sessions unavailable")
    expect(live).to_contain_text("sessions backend offline")
    visible = dialog.get_by_text("Sessions unavailable").and_(page.locator(":not([aria-live])"))
    expect(visible).to_be_visible()
    expect(visible).to_contain_text("sessions backend offline")


def _process_report_of(process_id: str):
    """A `match` for the follow-up turn triggered when a background command finishes."""

    def matches(request: dict) -> bool:
        users = [entry for entry in request.get("messages", []) if entry.get("role") == "user"]
        content = str(users[-1].get("content")) if users else ""
        return f"[BACKGROUND PROCESS COMPLETE - {process_id}]" in content

    return matches


def test_background_work_shows_running_commands_in_chat_and_clears_when_done(
    terminal, admin, make_user, page_for, upstream
):
    person = make_user()
    machine_name = _connect(admin, terminal, person)
    tag = uuid.uuid4().hex[:6]
    first_id, first_cmd = f"bg-first-{tag}", f"make chart-{tag}"
    second_id, second_cmd = f"bg-second-{tag}", f"make index-{tag}"

    starts = [
        {
            "id": first_id,
            "command": first_cmd,
            "status": "running",
            "next_offset": 0,
            "log_path": f"/tmp/{first_id}.log",
        },
        {
            "id": second_id,
            "command": second_cmd,
            "status": "running",
            "next_offset": 0,
            "log_path": f"/tmp/{second_id}.log",
        },
    ]
    starts_lock = threading.Lock()

    def start_command(_request):
        with starts_lock:
            process = starts.pop(0)
        return json_answer(process)

    terminal.route("POST", "/execute", start_command)

    connected = {first_id: threading.Event(), second_id: threading.Event()}
    release = {first_id: threading.Event(), second_id: threading.Event()}

    def stream_process(session: TerminalSession) -> None:
        session.authenticated()
        parts = urlparse(session.path).path.strip("/").split("/")
        process_id = parts[1] if len(parts) >= 2 else ""
        if process_id not in connected:
            return
        connected[process_id].set()
        assert release[process_id].wait(30.0), f"test never released {process_id}"
        session.send(
            json.dumps(
                {"output": [{"data": f"{process_id} done\n"}], "status": "done", "exit_code": 0}
            )
        )
        session.close()

    terminal.script_sessions(stream_process, "/execute/*")

    page = page_for(person)
    choose_terminal(page, machine_name)
    bg_button = page.get_by_role("button", name=re.compile(r"^\d+ commands?$"))
    expect(bg_button).to_have_count(0)

    prompt = f"start both background builds {tag}"
    upstream.queue(
        reply.text(f"First build finished {tag}.", match=_process_report_of(first_id)),
        reply.text(f"Second build finished {tag}.", match=_process_report_of(second_id)),
    )

    try:
        ask(
            page,
            upstream,
            prompt,
            calling_together(
                ("run_command", {"command": first_cmd, "background": True}),
                ("run_command", {"command": second_cmd, "background": True}),
            ),
            reply.text(f"Both builds running {tag}."),
        )
        assert connected[first_id].wait(15.0), (
            "backend never opened status stream for first command"
        )
        assert connected[second_id].wait(15.0), (
            "backend never opened status stream for second command"
        )

        two_commands = page.get_by_role("button", name="2 commands", exact=True)
        expect(two_commands).to_be_visible()
        two_commands.click()
        status_menu = page.get_by_role("menu").filter(has_text="Threads")
        expect(status_menu).to_be_visible()
        expect(status_menu.get_by_text(first_cmd, exact=True)).to_be_visible()
        expect(status_menu.get_by_text(second_cmd, exact=True)).to_be_visible()
        page.keyboard.press("Escape")
        expect(status_menu).to_have_count(0)

        # Completing the first command updates the strip to "1 command" and drops it from Threads.
        release[first_id].set()
        expect_reply(page, f"First build finished {tag}.")
        one_command = page.get_by_role("button", name="1 command", exact=True)
        expect(one_command).to_be_visible()
        expect(two_commands).to_have_count(0)
        one_command.click()
        status_menu = page.get_by_role("menu").filter(has_text="Threads")
        expect(status_menu).to_be_visible()
        expect(status_menu.get_by_text(second_cmd, exact=True)).to_be_visible()
        expect(status_menu.get_by_text(first_cmd, exact=True)).to_have_count(0)
        page.keyboard.press("Escape")
        expect(status_menu).to_have_count(0)

        # Completing the remaining command clears BackgroundWork and removes Threads from Status.
        release[second_id].set()
        expect_reply(page, f"Second build finished {tag}.")
        expect(bg_button).to_have_count(0)
        page.get_by_role("button", name="Status", exact=True).click()
        closed_status = page.get_by_role("menu").filter(has_text="Status")
        expect(closed_status).to_be_visible()
        expect(closed_status.get_by_text("Threads", exact=True)).to_have_count(0)
        expect(closed_status.get_by_text(first_cmd, exact=True)).to_have_count(0)
        expect(closed_status.get_by_text(second_cmd, exact=True)).to_have_count(0)
    finally:
        for gate in release.values():
            gate.set()


def test_touch_dragging_the_sessions_dock_handle_resizes_the_terminal(
    terminal, admin, make_user, page_for
):
    """Since v0.14.2 (49a364ecf8, #36634) the dock's resize handle responds to touch dragging."""
    person = make_user()
    name = _connect(admin, terminal, person)
    terminal.script_sessions(lambda session: None, "/execute")
    terminal.script_sessions(lambda session: None, "/execute/*")
    page = page_for(person, init_script=READABLE_SHELL, **PHONE)
    expect(chat_input(page)).to_be_visible()

    tooltip_button(page.get_by_role("main"), "Machine").tap()
    listed_terminal(page, name).tap()
    close_menu(page)
    page.get_by_role("button", name="Tabs", exact=True).tap()
    drawer = page.get_by_role("dialog", name="Tabs")
    expect(drawer.get_by_role("region", name="File browser")).to_be_visible()

    listing = _stream(terminal, "/execute")
    listing.send(json.dumps([_process()]))
    expect(_collapsed(page)).to_be_visible()
    _collapsed(page).tap()
    _expect_states(page, f"{COMMAND} (Running)")
    _stream(terminal, f"/execute/{PROCESS}/status")

    dock = _dock(page)
    # the resize handle has no ARIA role or label of its own
    handle = dock.locator("xpath=preceding-sibling::div[contains(@class, 'cursor-row-resize')]")
    expect(handle).to_be_visible()

    def dock_height() -> float:
        box = dock.bounding_box()
        assert box is not None, "the expanded Sessions dock has no bounding box"
        return box["height"]

    def drag_handle_by(dy: float) -> None:
        box = handle.bounding_box()
        assert box is not None, "the Sessions dock resize handle has no bounding box"
        start_x = box["x"] + box["width"] / 2
        start_y = box["y"] + box["height"] / 2
        swipe(page, (start_x, start_y), (start_x, start_y + dy))

    before = dock_height()
    drag_handle_by(-120)
    _wait_until(lambda: dock_height() > before + 40)
    grown = dock_height()
    assert grown > before + 40, (
        f"dragging the Sessions dock handle up changed height from {before}px to {grown}px"
    )

    drag_handle_by(80)
    _wait_until(lambda: dock_height() < grown - 20)
    shrunk = dock_height()
    assert shrunk < grown - 20, (
        f"dragging the Sessions dock handle down changed height from {grown}px to {shrunk}px"
    )
