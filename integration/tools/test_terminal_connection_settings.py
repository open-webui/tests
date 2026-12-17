"""Regression: two settings of an admin's terminal connection that shape what the model is offered.

Commit `a20b622ba` added them to the Add/Edit Terminal Connection dialog, saved in the
connection's `config`. Working Directory Context (`working_directory_context`, on by default)
switched off stops Open WebUI from asking the terminal for its current directory before a turn,
so the `run_command` description no longer carries "The current working directory is: ..."
and stays the same whichever folder the terminal sits in. The terminal's own system prompt and
the AGENTS.md in its home still reach the model. User Shell Tools (`user_shell_tools`, `auto`
by default) set to `always` keeps the terminal's `read_user_terminal` and
`send_user_terminal_input` offered while the user's tab has no shell open; with `auto` they are
offered only while it has one. An automation is never offered them; that exclusion has no
test here, since an automation run on dev 1c010b438 never reaches the model
(open-webui/open-webui#32066).

Whether the user has a shell open is the terminal's answer: since 47a9e7d48 Open WebUI asks the
terminal for the shell of this user and chat before the turn (Open Terminal answers 404 when there
is none), where it used to ask the user's browser tab.

Discriminates: passes on dev 1c010b438; with a20b622ba's backend hunks reverted in a backend copy
the working-directory-off test and both `always` tests fail (the description names the folder; the
shell tools are dropped). The default, `auto`, open-shell and AGENTS.md tests pass on both. On dev
d22c4449c the `auto` tests turn red when the terminal's answer is ignored in a backend copy.

A connection saved with nothing but its address and key, as an API client or an import may
send it, is switched on, asked for `/openapi.json` and sent its key as bearer, and a field the
form does not know is kept. On dev c15f28649 that test fails in backend copies where the
form's default for Auth is `none` (no key reaches the terminal) and where the form ignores
unknown fields (the extra field is gone); with the address check dropped from Verify
Connection it fails on the answer for an empty address.

Every save of the connections is reported as the event `config.machines.updated`
with the admin who saved and the number of connections, and a save that is refused reports
nothing. `policy` and `lifecycle`, the two entries a connection of the policy model before
templates could be sent with, are not stored; everything else sent is. On dev c15f28649 the
event test fails in a backend copy that saves without publishing the event, and the policy
test in one that stores a connection as it was sent.

What the terminal fails to say never holds a turn up. A terminal that cannot name its folder
leaves `run_command` without the folder line. Its prompt is read for the person at each turn and,
when that read fails or is empty, taken as it was read when the connection was saved; a terminal
that does not announce a prompt (`features.system` in `/api/config`) is not asked for one. A
shell check that fails, answers something else than a shell's output or takes more than five
seconds hides the shell tools.

Discriminates (dev c15f28649, each in a backend copy): the folder line added whatever the
terminal answered turns the folder test red (and the working-directory-off test); the saved
prompt never used, the two fallback cases of the prompt test, and the saved prompt always used,
its first case; the `features.system` check dropped, the first two cases of the announce test,
and the status of `/api/config` ignored, its third; any answer to the shell check taken as an
open shell, the failed-check test (and the `auto` tests); the five second limit on the check
removed, the slow test; the note on `read_user_terminal` dropped, the `always` test.

Two switches of the connection decide what passes between the machine and Open WebUI (new on dev
in 2e9a4ec3a). Open WebUI Access (`open_webui_access`) lets commands and coding agents on the
machine use Open WebUI as the person: a chat or a terminal tab on the machine opens a tunnel to
its `/tunnel`, and a request sent through it, as `owui` sends one, gets the person's files.
Switched off, neither opens a tunnel and the machine's tools still work; coding agent turns are
in integration/tools/test_mcp_host_and_tunnel.py. Switched off while a tunnel is open, the
machine is cut off once the setting is saved (open-webui/open-webui#36386, fixed by #36403).
Switched on again, the next message opens a new one. Since f9c64d2df (#36606) the switch is off
until an admin turns it on, also on a connection saved before it existed: such a connection opens
no tunnel, its model still runs the machine's commands, and the first chat after an admin turns
access on opens one. A later save of other settings keeps it on. The terminal of a Tether device
keeps Open WebUI Access on: a chat on it opens a tunnel to the device that serves its owner.

Content Extraction (`content_extraction`, off by default, shown only while Open WebUI Access is
on) sends the model's `read_file` of a document on the machine (PDF, Word) to the Content
Extraction Engine of Settings > Documents. The model gets the engine's text with `start_line`
and `end_line` applied and the engine's line count, for an absolute path and for one relative to
the machine's folder, from an external engine and from the default one. A text file (by its
type, as source code, without an extension or under an extension Open WebUI does not know) reads
as it is on the machine and never reaches the engine. A document over Max Upload Size or outside
Allowed File Extensions never reaches the engine, and the model gets the machine's own reading,
as with the switch off; so does a document the engine fails on. With the switch off, or on while
Open WebUI Access is off or was never set, the machine reads every file itself; once an admin
turns Open WebUI Access on, the next read goes to the engine.

Discriminates (default off), each in a backend copy of dev 0ef83a734: with f9c64d2df's backend
hunks undone, the never-set cases of the no-tunnel and tab tests and the turned-on-later test fail
(a tunnel opens); with only Content Extraction taking a never-set switch as on, the turned-on-later
test fails (the engine reads the document). A Tether connection without Open WebUI Access fails the
Tether test (no tunnel opens), and so does a tunnel that checks each request against the admin's
connections (Open WebUI refuses the device's request).

Discriminates: passes on dev 55b4ea435, the cut-off-at-once test aside. In a backend copy each
edit turned the named tests red: the Open WebUI Access check dropped from the tunnel, the
access-off chat and tab tests, the coding agent test and the switched-off-again test (the tunnel
opens and stays open); `read_file` never sent to the engine, every engine case and the failing
engine case; Content Extraction applied with Open WebUI Access off, that case of the switch-off
test; the text check before the engine dropped, the `Cargo.lock` case, and every file sent to the
engine, all four text file cases; Allowed File Extensions or Max Upload Size ignored, its case;
no machine reading after the engine is refused or fails, all three of those cases; the line range
ignored, every case reading lines 2 to 3. With the connection's tunnels closed on a save with
access off, the cut-off-at-once test passes.
"""

from __future__ import annotations

import contextlib
import io
import json
import mimetypes
import posixpath
import struct
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

import pytest

from harness import sample_documents
from harness import upstream as reply
from harness.chat import ask
from harness.listener import Answer, Listener, json_answer
from harness.plugins import installed_function
from harness.socket_client import connected
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    SessionEnded,
    TerminalSession,
    configure_terminals,
    offered_cwd,
    read_grant,
    serving_terminal,
)
from harness.tether_device import DeviceSocket, StreamClosed
from harness.tool_calls import run_tool
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

WORKDIR = "/srv/build/project"
HOME = "/home/ada"
AGENTS_MD = "Run the linter before every commit."
TERMINAL_PROMPT = "You are working inside the build box."
CWD_LINE = "The current working directory is:"
SHELL_TOOLS = {"read_user_terminal", "send_user_terminal_input"}
# Open Terminal reads the user's shell here and answers 404 when that user and chat have none open
USER_SHELL_PATH = "/api/terminals/user/output"
NO_SHELL = json_answer({"detail": "No connected user shell"}, status=404)


def _operation(operation_id: str, description: str) -> dict:
    return {
        "operationId": operation_id,
        "description": description,
        "responses": {"200": {"description": "ok"}},
    }


SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "terminal", "version": "1"},
    "paths": {
        "/execute": {"post": _operation("run_command", "Run a shell command.")},
        USER_SHELL_PATH: {"get": _operation("read_user_terminal", "Read the user's shell.")},
        "/api/terminals/user/input": {
            "post": _operation("send_user_terminal_input", "Type into the user's shell.")
        },
    },
}


@pytest.fixture
def terminal(preserve) -> Iterator[FakeTerminalServer]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        server.route("GET", "/openapi.json", json_answer(SPEC))
        server.route("GET", "/files/cwd", json_answer({"cwd": WORKDIR, "home": HOME}))
        server.route("GET", "/files/read", json_answer({"content": AGENTS_MD}))
        server.route("GET", "/api/config", json_answer({"features": {"system": True}}))
        server.route("GET", "/system", json_answer({"prompt": TERMINAL_PROMPT}))
        server.route("GET", USER_SHELL_PATH, NO_SHELL)
        yield server


@pytest.fixture
def member(make_user):
    return make_user()


def _connect(admin, server: FakeTerminalServer, member, **settings) -> str:
    """Save the terminal as the admin's dialog does, shared with `member`; returns its id."""
    connection = server.connection(config={"access_grants": [read_grant(member.id)], **settings})
    with admin.client() as client:
        configure_terminals(client, connection)
    server.clear()
    return connection["id"]


@contextmanager
def _tab(actor) -> Iterator[str]:
    """A signed-in tab of `actor`; yields its socket id."""
    with connected(actor) as session:
        yield session.client.get_sid(namespace="/")


def _open_shell(server: FakeTerminalServer, actor) -> None:
    """The terminal reports a shell `actor` opened in a chat; anyone else still has none."""

    def answer(request) -> tuple:
        if request.headers.get("x-user-id") == actor.id and request.headers.get("x-session-id"):
            return json_answer({"output": "$ "})
        return NO_SHELL

    server.route("GET", USER_SHELL_PATH, answer)


def _chat_request(actor, upstream, **options) -> dict:
    """One turn from a tab of `actor`; returns the request the model was sent."""
    prompt = f"check the build {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("done", match=reply.answering(prompt)))
    with _tab(actor) as session_id, actor.client() as client:
        _, message = ask(client, prompt, session_id=session_id, **options)
    assert message["content"] == "done", message
    return next(
        request
        for request in reversed(upstream.chat_requests())
        if prompt in str(reply.conversation(request)[-1].get("content"))
    )


def _offered(request: dict) -> dict[str, str]:
    return {
        tool["function"]["name"]: tool["function"].get("description", "")
        for tool in request.get("tools") or []
    }


def _texts(request: dict) -> list[str]:
    return [str(entry.get("content")) for entry in request["messages"]]


def test_without_working_directory_context_run_command_names_no_folder(
    admin, terminal, member, upstream
):
    terminal_id = _connect(admin, terminal, member, working_directory_context=False)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    description = _offered(request)["run_command"]
    assert CWD_LINE not in description and WORKDIR not in description, (
        f"Working Directory Context is off, yet run_command reads {description!r}"
    )
    # the one left is the AGENTS.md lookup, which reads the home folder
    asked = terminal.requests_to("/files/cwd")
    assert len(asked) == 1, f"the terminal was asked for its folder {len(asked)} times"


def test_without_working_directory_context_the_terminal_prompt_and_agents_md_still_arrive(
    admin, terminal, member, upstream
):
    terminal_id = _connect(admin, terminal, member, working_directory_context=False)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    texts = _texts(request)
    assert any(TERMINAL_PROMPT in text for text in texts), "the terminal's system prompt is gone"
    assert f"# AGENTS.md\n\n{AGENTS_MD}" in texts, "the AGENTS.md in the home is gone"


@pytest.mark.parametrize("setting", [{}, {"working_directory_context": True}], ids=["unset", "on"])
def test_with_working_directory_context_run_command_names_the_folder(
    admin, terminal, member, upstream, setting
):
    terminal_id = _connect(admin, terminal, member, **setting)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    description = _offered(request)["run_command"]
    assert offered_cwd(description) == WORKDIR, description
    assert f"# AGENTS.md\n\n{AGENTS_MD}" in _texts(request)


def test_user_shell_tools_always_offers_them_with_no_shell_open(admin, terminal, member, upstream):
    terminal_id = _connect(admin, terminal, member, user_shell_tools="always")

    offered = _offered(_chat_request(member, upstream, machine_id=terminal_id))

    assert SHELL_TOOLS <= offered.keys(), (
        f"set to Always Include, yet with the shell closed the model got {sorted(offered)}"
    )
    assert "run_command" in offered
    reading = offered["read_user_terminal"]
    assert reading.startswith("Read the user's shell.") and "Terminal tab" in reading, (
        f"the model is not told that read_user_terminal reads the Terminal tab: {reading!r}"
    )


@pytest.mark.parametrize("setting", [{}, {"user_shell_tools": "auto"}], ids=["unset", "auto"])
def test_user_shell_tools_auto_follows_the_open_shell(admin, terminal, member, upstream, setting):
    terminal_id = _connect(admin, terminal, member, **setting)

    closed = _offered(_chat_request(member, upstream, machine_id=terminal_id))
    _open_shell(terminal, member)
    opened = _offered(_chat_request(member, upstream, machine_id=terminal_id))

    assert not SHELL_TOOLS & closed.keys(), f"offered with the shell closed: {sorted(closed)}"
    assert "run_command" in closed
    assert SHELL_TOOLS <= opened.keys(), f"not offered with the shell open: {sorted(opened)}"
    checks = terminal.requests_to(USER_SHELL_PATH)
    assert len(checks) == 2, f"expected one shell check per turn, got {len(checks)}"
    with member.client() as client:
        for check in checks:
            chat = client.get(f"/api/v1/chats/{check.headers.get('x-session-id')}")
            assert chat.status_code == 200, (
                f"the shell check named no chat of the user: {check.headers}"
            )


def test_a_connection_saved_with_only_its_address_and_key_is_on_and_sends_the_key_as_bearer(
    admin, terminal
):
    connection_id = f"terminal-{uuid.uuid4().hex[:8]}"
    key = f"key-{uuid.uuid4().hex[:8]}"
    sent = {"id": connection_id, "url": terminal.base_url, "key": key, "region": "north"}
    with admin.client() as client:
        saved = client.post(TERMINAL_SERVERS_CONFIG[1], json={"MACHINE_CONNECTIONS": [sent]})
        stored = client.get(TERMINAL_SERVERS_CONFIG[0]).json()["MACHINE_CONNECTIONS"]
        menu = [entry["id"] for entry in client.get("/api/v1/machines/").json()]
        folder = client.get(f"/api/v1/machines/{connection_id}/files/cwd")
        without_address = client.post(
            TERMINAL_SERVERS_CONFIG[1],
            json={"MACHINE_CONNECTIONS": [{"id": connection_id, "key": key}]},
        )
        unverified = client.post("/api/v1/configs/machines/verify", json={"url": "", "key": key})
        still_stored = client.get(TERMINAL_SERVERS_CONFIG[0]).json()["MACHINE_CONNECTIONS"]

    assert saved.status_code == 200, saved.text
    expected = {
        **sent,
        "enabled": True,
        "path": "/openapi.json",
        "auth_type": "bearer",
        "forward_cookies": False,
    }
    assert len(stored) == 1, f"one connection was saved, {len(stored)} are stored: {stored}"
    assert {name: stored[0].get(name) for name in expected} == expected, (
        f"the connection was not stored as sent, with the form's defaults: {stored}"
    )
    assert menu == [connection_id], f"the terminal menu shows {menu}"
    assert folder.status_code == 200, folder.text
    credentials = {
        path: [request.headers.get("authorization") for request in terminal.requests_to(path)]
        for path in ("/openapi.json", "/files/cwd")
    }
    assert credentials == {"/openapi.json": [f"Bearer {key}"], "/files/cwd": [f"Bearer {key}"]}, (
        f"the terminal was asked for its tool list and its folder with {credentials}"
    )
    assert without_address.status_code == 422, (
        f"a connection without an address was saved: {without_address.status_code}"
    )
    assert (unverified.status_code, unverified.json().get("detail")) == (
        400,
        "Machine URL is required",
    ), f"Verify Connection without an address answered {unverified.status_code} {unverified.text}"
    assert still_stored == stored, f"a refused save changed the connections: {still_stored}"


FORWARD_CONNECTION_EVENTS = """
import json
import urllib.request


class Event:
    async def event(self, event):
        if event["event"] == "config.machines.updated":
            body = json.dumps(event).encode()
            headers = {{"Content-Type": "application/json"}}
            request = urllib.request.Request("{url}", data=body, headers=headers)
            urllib.request.urlopen(request, timeout=10).close()
"""


def _eventually(read, timeout: float = 10):
    """The first truthy `read()` within the timeout, else its last value."""
    deadline = time.monotonic() + timeout
    value = read()
    while not value and time.monotonic() < deadline:
        time.sleep(0.1)
        value = read()
    return value


def test_a_save_of_the_connections_is_reported_with_who_saved_and_how_many(
    admin, make_user, terminal, listener
):
    saver, member = make_user(role="admin"), make_user()
    listener.route("POST", "/events", json_answer({}))
    connections = [terminal.connection(), terminal.connection()]

    def reported() -> list[tuple]:
        events = [request.json() for request in listener.requests_to("/events")]
        return [(event["actor"]["id"], event["subject"], event["data"]) for event in events]

    source = FORWARD_CONNECTION_EVENTS.format(url=f"{listener.base_url}/events")
    with installed_function(admin, source):
        with member.client() as client:
            refused = client.post(
                TERMINAL_SERVERS_CONFIG[1], json={"MACHINE_CONNECTIONS": connections}
            )
        with saver.client() as client:
            configure_terminals(client, *connections)
        saves = _eventually(reported)
        with saver.client() as client:
            configure_terminals(client)
        both_saves = _eventually(lambda: reported() if len(reported()) > 1 else None)

    assert refused.status_code == 401, f"a user's save answered {refused.status_code}"
    subject = {"type": "config", "id": "machines.connections"}
    assert saves == [(saver.id, subject, {"count": 2})], (
        f"one save of two connections by an admin, after a refused one, was reported as {saves}"
    )
    assert both_saves == [(saver.id, subject, {"count": 2}), (saver.id, subject, {"count": 0})], (
        f"a second save, of no connection, left the reports at {both_saves or reported()}"
    )


def test_a_connection_sent_with_the_policy_of_the_old_model_is_stored_without_it(admin, terminal):
    connection = terminal.connection(
        policy_id="default",
        policy={"image": "registry.example.com/terminal:1"},
        lifecycle={"idle_timeout_minutes": 30},
    )
    with admin.client() as client:
        saved = client.post(TERMINAL_SERVERS_CONFIG[1], json={"MACHINE_CONNECTIONS": [connection]})
        stored = client.get(TERMINAL_SERVERS_CONFIG[0]).json()["MACHINE_CONNECTIONS"]

    assert saved.status_code == 200, saved.text
    # the kind is stored empty until Verify Connection or the dialog's Save has found it
    kept = {"server_type": None} | {
        name: value for name, value in connection.items() if name not in ("policy", "lifecycle")
    }
    assert stored == [kept], f"the connection was stored as {stored}"
    assert saved.json()["MACHINE_CONNECTIONS"] == [kept], f"the save answered with {saved.text}"


@pytest.mark.parametrize(
    "answer",
    [json_answer({"detail": "no session"}, status=500), json_answer({"home": HOME})],
    ids=["500", "no-folder-named"],
)
def test_a_terminal_that_cannot_name_its_folder_still_serves_the_turn(
    admin, terminal, member, upstream, answer
):
    terminal_id = _connect(admin, terminal, member, working_directory_context=True)
    terminal.route("GET", "/files/cwd", answer)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    description = _offered(request)["run_command"]
    assert description.split("\n\n")[0] == "Run a shell command." and CWD_LINE not in description, (
        f"the terminal named no folder, yet run_command reads {description!r}"
    )
    assert terminal.requests_to("/files/cwd"), "the terminal was not asked for its folder"


PERSONS_PROMPT = "You work for this person only."


def _prompt_per_caller(server: FakeTerminalServer, saved: Answer, live: Answer) -> None:
    """The terminal's prompt as read when the connection is saved, and as read for a person."""
    server.route(
        "GET", "/system", lambda request: live if "x-user-id" in request.headers else saved
    )


@pytest.mark.parametrize(
    ("live", "expected"),
    [
        (
            json_answer({"prompt": "You work for this person only."}),
            "You work for this person only.",
        ),
        (json_answer({"detail": "starting"}, status=503), TERMINAL_PROMPT),
        (json_answer({"prompt": ""}), TERMINAL_PROMPT),
    ],
    ids=["read-for-the-person", "refused-for-the-person", "empty-for-the-person"],
)
def test_the_terminal_prompt_is_read_for_the_person_and_else_as_saved_with_the_connection(
    admin, terminal, member, upstream, live, expected
):
    _prompt_per_caller(terminal, json_answer({"prompt": TERMINAL_PROMPT}), live)
    terminal_id = _connect(admin, terminal, member)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    system = "\n".join(
        str(entry["content"]) for entry in request["messages"] if entry["role"] == "system"
    )
    assert expected in system, f"the model's system prompt lacks {expected!r}: {system!r}"
    if expected != TERMINAL_PROMPT:
        assert TERMINAL_PROMPT not in system, "the prompt saved with the connection came as well"
    asked_as_the_person = [
        entry.headers["x-user-id"]
        for entry in terminal.requests_to("/system")
        if "x-user-id" in entry.headers
    ]
    assert asked_as_the_person == [member.id], asked_as_the_person


@pytest.mark.parametrize(
    "config",
    [
        json_answer({"features": {"system": False}}),
        json_answer({"features": {}}),
        json_answer({"features": {"system": True}}, status=500),
    ],
    ids=["feature-off", "feature-absent", "config-refused"],
)
def test_a_terminal_that_does_not_announce_a_prompt_is_not_asked_for_one(
    admin, terminal, member, upstream, config
):
    terminal_id = _connect(admin, terminal, member)
    with_prompt = _chat_request(member, upstream, machine_id=terminal_id)
    assert any(TERMINAL_PROMPT in text for text in _texts(with_prompt)), (
        "the terminal's prompt did not arrive while it announced one"
    )
    terminal.route("GET", "/api/config", config)
    # saved again, so the prompt kept with the connection is read anew
    _save_again(admin)
    terminal.clear()

    request = _chat_request(member, upstream, machine_id=terminal_id)

    assert not any(TERMINAL_PROMPT in text for text in _texts(request)), (
        "the model got the prompt of a terminal that announces none"
    )
    assert terminal.requests_to("/api/config"), "the terminal's features were never read"
    assert not terminal.requests_to("/system"), "the terminal was asked for a prompt all the same"


def _save_again(admin) -> None:
    with admin.client() as client:
        saved = client.get(TERMINAL_SERVERS_CONFIG[0]).json()
        configure_terminals(client, *saved["MACHINE_CONNECTIONS"])


@pytest.mark.parametrize(
    "answer",
    [
        json_answer({"detail": "shell crashed"}, status=500),
        json_answer({"output": None}),
        json_answer(["$ "]),
    ],
    ids=["500", "no-output", "not-a-shell-state"],
)
def test_a_shell_check_the_terminal_fails_hides_the_shell_tools_and_the_turn_goes_on(
    admin, terminal, member, upstream, answer
):
    terminal_id = _connect(admin, terminal, member, user_shell_tools="auto")
    terminal.route("GET", USER_SHELL_PATH, answer)

    failed = _offered(_chat_request(member, upstream, machine_id=terminal_id))
    _open_shell(terminal, member)
    opened = _offered(_chat_request(member, upstream, machine_id=terminal_id))

    assert "run_command" in failed and not SHELL_TOOLS & failed.keys(), (
        f"with a failed shell check the model got {sorted(failed)}"
    )
    assert SHELL_TOOLS <= opened.keys(), f"not offered with the shell open: {sorted(opened)}"


@pytest.mark.slow
def test_a_shell_check_the_terminal_never_answers_does_not_hold_the_turn(
    admin, terminal, member, upstream
):
    terminal_id = _connect(admin, terminal, member, user_shell_tools="auto")
    answered = threading.Event()

    def after_the_turn(_request):
        answered.wait(30)
        return json_answer({"output": "$ "})

    terminal.route("GET", USER_SHELL_PATH, after_the_turn)
    try:
        offered = _offered(_chat_request(member, upstream, machine_id=terminal_id))
    finally:
        answered.set()

    assert "run_command" in offered and not SHELL_TOOLS & offered.keys(), sorted(offered)


# Open WebUI Access: the tunnel from the machine back to Open WebUI


def _accept_tunnel(session: TerminalSession) -> None:
    """Open Terminal's side of `/tunnel`: take Open WebUI's sign-in and report the tunnel ready."""
    session.authenticated()
    ready = {"type": "ready", "id": f"tunnel-{uuid.uuid4().hex[:6]}", "url": "http://127.0.0.1:1"}
    session.send(json.dumps(ready))


@pytest.fixture
def tunnels(terminal) -> Iterator[None]:
    """The terminal takes the tunnels Open WebUI opens to it; they are closed after the test."""
    terminal.script_sessions(_accept_tunnel, "/tunnel")
    yield
    for tunnel in _tunnels(terminal):
        with contextlib.suppress(SessionEnded, OSError):
            tunnel.close()


def _tunnels(server: FakeTerminalServer) -> list[TerminalSession]:
    with server.lock:
        return [session for session in server.sessions if session.path.split("?")[0] == "/tunnel"]


def _packet(header: dict) -> bytes:
    raw = json.dumps(header).encode()
    return struct.pack("!I", len(raw)) + raw


def _unpacked(message: bytes) -> tuple[dict, bytes]:
    length = struct.unpack("!I", message[:4])[0]
    return json.loads(message[4 : 4 + length]), message[4 + length :]


def _answer_through(
    tunnel: TerminalSession | DeviceSocket, path: str, query: str
) -> tuple[int, bytes] | None:
    """Open WebUI's answer to a request a command on the machine sends through `tunnel`, as
    `owui` does; None when it does not answer."""
    stream = uuid.uuid4().hex
    opening = {
        "type": "http-open",
        "stream": stream,
        "method": "GET",
        "path": path,
        "query": query,
        "headers": [["accept", "application/json"]],
    }
    status, body = None, b""
    try:
        tunnel.send(_packet(opening))
        tunnel.send(_packet({"type": "end", "stream": stream}))
        while True:
            message = tunnel.receive(timeout=10)
            if not isinstance(message, bytes):
                continue
            header, data = _unpacked(message)
            if header.get("stream") != stream:
                continue
            if header["type"] == "http-response":
                status = header["status"]
            elif header["type"] == "data":
                body += data
            elif header["type"] == "end":
                return status, body
            else:
                return None
    except (SessionEnded, StreamClosed, TimeoutError):
        return None


def _uploaded_file(actor) -> str:
    """A file `actor` uploaded to Open WebUI; returns its name."""
    name = f"tide-table-{uuid.uuid4().hex[:6]}.txt"
    with actor.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": (name, b"High water 06:12", "text/plain")},
        )
    assert uploaded.status_code == 200, f"uploading {name} failed: {uploaded.text}"
    return name


def _files_listed_through(tunnel: TerminalSession | DeviceSocket) -> list[str] | None:
    """The files Open WebUI lists for a command on the machine that asks through `tunnel`;
    None when it does not answer or refuses."""
    answer = _answer_through(tunnel, "/api/v1/files/", "content=false")
    if answer is None or answer[0] != 200:
        return None
    return [entry["filename"] for entry in json.loads(answer[1])["items"]]


def _save_settings(admin, terminal_id: str, **settings) -> None:
    """Save the connection again with `settings` changed, as the admin's dialog does."""
    with admin.client() as client:
        stored = client.get(TERMINAL_SERVERS_CONFIG[0]).json()["MACHINE_CONNECTIONS"]
        changed = [
            {**entry, "config": {**entry["config"], **settings}}
            if entry["id"] == terminal_id
            else entry
            for entry in stored
        ]
        configure_terminals(client, *changed)


def test_with_open_webui_access_a_command_on_the_machine_reaches_open_webui_as_the_person(
    admin, terminal, tunnels, member, upstream
):
    terminal_id = _connect(admin, terminal, member, open_webui_access=True)
    uploaded = _uploaded_file(member)

    _chat_request(member, upstream, machine_id=terminal_id)

    opened = _tunnels(terminal)
    assert len(opened) == 1, f"a chat on the machine opened {len(opened)} tunnels to it"
    listed = _files_listed_through(opened[0])
    assert listed == [uploaded], (
        f"a command on the machine asking for the person's files got {listed}, not [{uploaded}]"
    )


MACHINE_OUTPUT = {"output": "built on the machine"}


def _access_named(setting: dict) -> str:
    return {True: "on", False: "off"}.get(setting.get("open_webui_access"), "never set")


@pytest.mark.parametrize("setting", [{}, {"open_webui_access": False}], ids=["never-set", "off"])
def test_without_open_webui_access_a_chat_on_the_machine_opens_no_tunnel(
    admin, terminal, tunnels, member, upstream, setting
):
    terminal.route("POST", "/execute", json_answer(MACHINE_OUTPUT))
    terminal_id = _connect(admin, terminal, member, **setting)

    with member.client() as client:
        told = run_tool(client, upstream, "run_command", {}, machine_id=terminal_id)

    access = _access_named(setting)
    assert json.loads(told) == MACHINE_OUTPUT, (
        f"with Open WebUI Access {access} the model's command on the machine came back as {told!r}"
    )
    assert len(terminal.requests_to("/execute")) == 1, "the command never reached the machine"
    opened = _tunnels(terminal)
    assert opened == [], f"Open WebUI Access is {access}, yet {len(opened)} tunnel opened to it"


@pytest.mark.parametrize(
    ("setting", "expected"),
    [({"open_webui_access": True}, 1), ({}, 0), ({"open_webui_access": False}, 0)],
    ids=["on", "never-set", "off"],
)
def test_opening_a_terminal_tab_opens_a_tunnel_only_with_open_webui_access(
    admin, terminal, tunnels, member, setting, expected
):
    terminal.route("POST", "/api/terminals", json_answer({"id": "shell-1"}))
    terminal_id = _connect(admin, terminal, member, **setting)
    uploaded = _uploaded_file(member)

    with member.client() as client:
        tab = client.post(f"/api/v1/machines/{terminal_id}/api/terminals", json={})

    assert tab.status_code == 200, f"the terminal tab did not open: {tab.status_code} {tab.text}"
    opened = _tunnels(terminal)
    assert len(opened) == expected, (
        f"with Open WebUI Access {_access_named(setting)} the tab opened {len(opened)} tunnels"
    )
    if expected:
        listed = _files_listed_through(opened[0])
        assert listed == [uploaded], f"the tab's shell asking for the person's files got {listed}"


def _accept_device_tunnel(socket: DeviceSocket) -> None:
    """Tether's side of `/tunnel`: take Open WebUI's sign-in and report the tunnel ready."""
    socket.receive()
    ready = {"type": "ready", "id": f"tunnel-{uuid.uuid4().hex[:6]}", "url": "http://127.0.0.1:1"}
    socket.send(json.dumps(ready))


def test_a_chat_on_a_tether_devices_terminal_opens_a_tunnel_that_serves_its_owner(
    make_user, connect_device, upstream
):
    owner = make_user()
    device = connect_device(owner)
    device.route("GET", "/openapi.json", json_answer(SPEC))
    device.route("GET", "/files/cwd", json_answer({"cwd": WORKDIR, "home": HOME}))
    device.route("GET", "/api/config", json_answer({"features": {}}))
    device.route("GET", USER_SHELL_PATH, NO_SHELL)
    device.script_sockets(_accept_device_tunnel, "/tunnel")
    uploaded = _uploaded_file(owner)

    request = _chat_request(owner, upstream, machine_id=device.terminal_id)

    assert "run_command" in _offered(request), f"the model was offered {sorted(_offered(request))}"
    opened = [socket for socket in device.sockets if socket.path.split("?")[0] == "/tunnel"]
    assert len(opened) == 1, f"a chat on the device's terminal opened {len(opened)} tunnels to it"
    listed = _files_listed_through(opened[0])
    assert listed == [uploaded], (
        f"a command on the device asking for its owner's files got {listed}, not [{uploaded}]"
    )


def test_switching_open_webui_access_off_cuts_the_machine_off_open_webui_at_once(
    admin, terminal, tunnels, member, upstream
):
    """Red on dev 55b4ea435 (open-webui/open-webui#36386, fixed by #36403): the open tunnel kept
    serving the machine until the next message."""
    terminal_id = _connect(admin, terminal, member, open_webui_access=True)
    uploaded = _uploaded_file(member)
    _chat_request(member, upstream, machine_id=terminal_id)
    [tunnel] = _tunnels(terminal)
    assert _files_listed_through(tunnel) == [uploaded], "the tunnel did not serve the machine"

    _save_settings(admin, terminal_id, open_webui_access=False)
    # Open WebUI may close the tunnel shortly after the save
    tunnel.ended.wait(5)

    listed = _files_listed_through(tunnel)
    assert listed is None, (
        "Open WebUI Access was switched off and saved, yet a command on the machine still got "
        f"the person's files from Open WebUI: {listed}"
    )


def test_access_switched_off_closes_the_tunnel_by_the_next_message_and_on_again_reopens_it(
    admin, terminal, tunnels, member, upstream
):
    terminal_id = _connect(admin, terminal, member, open_webui_access=True)
    uploaded = _uploaded_file(member)
    _chat_request(member, upstream, machine_id=terminal_id)
    [tunnel] = _tunnels(terminal)
    _save_settings(admin, terminal_id, open_webui_access=False)

    request = _chat_request(member, upstream, machine_id=terminal_id)

    assert "run_command" in _offered(request), "the machine's tools are gone with access off"
    assert tunnel.ended.wait(10), "the tunnel opened while access was on stays open"
    listed = _files_listed_through(tunnel)
    assert listed is None, f"the machine still gets the person's files from Open WebUI: {listed}"
    assert len(_tunnels(terminal)) == 1, "a new tunnel opened with access off"

    _save_settings(admin, terminal_id, open_webui_access=True)
    _chat_request(member, upstream, machine_id=terminal_id)

    opened = _tunnels(terminal)
    assert len(opened) == 2, f"with access back on, {len(opened) - 1} new tunnels opened"
    listed = _files_listed_through(opened[-1])
    assert listed == [uploaded], f"with access back on the machine got the files {listed}"


# Content Extraction: read_file of a document goes to the Content Extraction Engine

DOCUMENT_LINES = [
    "Harbour log",
    "North quay: 12 boats",
    "South quay: 8 boats",
    "Signed by the harbour master",
]
# Docling and the OCR engines answer in Markdown
ENGINE_LINES = [
    "# Harbour log",
    "- North quay: 12 boats",
    "- South quay: 8 boats",
    "Signed by the harbour master",
]
DOCUMENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
NO_FILE_LIMITS = {"FILE_MAX_SIZE": "", "ALLOWED_FILE_EXTENSIONS": []}
# the dialog offers Content Extraction only while Open WebUI Access is on
WITH_OPEN_WEBUI_ACCESS = {"open_webui_access": True}
CONTENT_EXTRACTION = {"content_extraction": True, **WITH_OPEN_WEBUI_ACCESS}


def _read_file_operation() -> dict:
    def query(name: str, kind: str, required: bool = False) -> dict:
        return {"name": name, "in": "query", "required": required, "schema": {"type": kind}}

    return {
        "operationId": "read_file",
        "description": "Read a file.",
        "parameters": [
            query("path", "string", required=True),
            query("start_line", "integer"),
            query("end_line", "integer"),
        ],
        "responses": {"200": {"description": "ok"}},
    }


FILES_SPEC = {**SPEC, "paths": {**SPEC["paths"], "/files/read": {"get": _read_file_operation()}}}


def _pdf() -> bytes:
    """The harbour log as a PDF as writers save it, marked binary in its second line."""
    import pypdf

    written = sample_documents.pdf(["\n".join(DOCUMENT_LINES)])
    writer = pypdf.PdfWriter(clone_from=io.BytesIO(written))
    saved = io.BytesIO()
    writer.write(saved)
    return saved.getvalue()


def _document(kind: str) -> bytes:
    return _pdf() if kind == "pdf" else sample_documents.docx(DOCUMENT_LINES)


def _machine_reading(path: str) -> str:
    """What the terminal's own read_file makes of a document."""
    name = posixpath.basename(path)
    return "".join(f"{name} line {number}, read on the machine\n" for number in range(1, 5))


def _serve_files(server: FakeTerminalServer, files: dict[str, bytes]) -> None:
    """The terminal holds `files` and serves them as Open Terminal does: `read_file` gives a text
    file's lines and its own reading of a document, `/files/view` the file's bytes."""

    def located(request) -> tuple[str, dict[str, list[str]]]:
        query = parse_qs(urlsplit(request.path).query)
        return posixpath.join(WORKDIR, query["path"][0]), query

    def read(request) -> Answer:
        path, query = located(request)
        if path not in files:
            return json_answer({"detail": "File not found"}, status=404)
        try:
            text = files[path].decode()
        except UnicodeDecodeError:
            text = _machine_reading(path)
        lines = text.splitlines(keepends=True)
        start = int(query.get("start_line", ["1"])[0])
        end = int(query.get("end_line", [str(len(lines))])[0])
        shown = "".join(lines[start - 1 : end])
        return json_answer({"path": path, "total_lines": len(lines), "content": shown})

    def view(request) -> Answer:
        path, _ = located(request)
        if path not in files:
            return json_answer({"detail": "File not found"}, status=404)
        kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
        return 200, {"Content-Type": kind}, files[path]

    server.route("GET", "/openapi.json", json_answer(FILES_SPEC))
    server.route("GET", "/files/read", read)
    server.route("GET", "/files/view", view)


@pytest.fixture
def documents(admin, preserve, listener):
    """Settings > Documents with an external Content Extraction Engine, served by `listener`,
    and no file limits; yields a function saving further document settings."""
    preserve(RETRIEVAL_CONFIG)
    listener.route(
        "PUT", "/process", json_answer({"page_content": "\n".join(ENGINE_LINES), "metadata": {}})
    )
    client = admin.client()

    def settings(**changes) -> None:
        saved = client.post(RETRIEVAL_CONFIG[1], json=changes)
        assert saved.status_code == 200, f"saving the document settings failed: {saved.text}"

    settings(
        CONTENT_EXTRACTION_ENGINE="external",
        EXTERNAL_DOCUMENT_LOADER_URL=listener.base_url,
        EXTERNAL_DOCUMENT_LOADER_API_KEY="loader-key",
        PDF_LOADER_MODE="page",
        **NO_FILE_LIMITS,
    )
    yield settings
    client.close()


LINES_TWO_TO_THREE = {"start_line": 2, "end_line": 3}
ENGINE_LINES_TWO_TO_THREE = "".join(f"{line}\n" for line in ENGINE_LINES[1:3])


def _read_file(actor, upstream, terminal_id: str, path: str, lines: dict) -> dict:
    """What the model gets back when it reads `lines` of `path` on the machine."""
    arguments = {"path": path, **lines}
    with actor.client() as client:
        sent_back = run_tool(client, upstream, "read_file", arguments, machine_id=terminal_id)
    try:
        return json.loads(sent_back)
    except json.JSONDecodeError:
        return {"unreadable": sent_back}


def _shown(result: dict) -> tuple:
    return result.get("content"), result.get("total_lines")


def _engine_calls(engine: Listener) -> list:
    return engine.requests_to("/process")


@pytest.mark.parametrize(
    ("kind", "path", "lines", "expected"),
    [
        ("pdf", f"{WORKDIR}/reports/harbour.pdf", LINES_TWO_TO_THREE, ENGINE_LINES_TWO_TO_THREE),
        ("docx", "reports/harbour.docx", LINES_TWO_TO_THREE, ENGINE_LINES_TWO_TO_THREE),
        ("pdf", f"{WORKDIR}/reports/harbour.pdf", {}, "\n".join(ENGINE_LINES)),
    ],
    ids=["pdf-absolute-path", "docx-relative-path", "pdf-whole-file"],
)
def test_with_content_extraction_the_model_reads_a_document_as_the_engine_extracted_it(
    admin, terminal, member, upstream, documents, listener, kind, path, lines, expected
):
    document = _document(kind)
    _serve_files(terminal, {posixpath.join(WORKDIR, path): document})
    terminal_id = _connect(admin, terminal, member, **CONTENT_EXTRACTION)

    result = _read_file(member, upstream, terminal_id, path, lines)

    assert _shown(result) == (expected, 4), (
        f"read_file {lines} of the {kind} did not give those lines of the engine's text: {result}"
    )
    calls = _engine_calls(listener)
    assert len(calls) == 1, f"the Content Extraction Engine was asked {len(calls)} times"
    assert calls[0].body == document, f"the engine was not sent the {kind} as it is on the machine"
    assert calls[0].headers.get("Content-Type") == DOCUMENT_TYPES[kind], calls[0].headers


def test_with_content_extraction_and_the_default_engine_the_model_reads_the_pdf_text(
    admin, terminal, member, upstream, documents, listener
):
    documents(CONTENT_EXTRACTION_ENGINE="")
    path = f"{WORKDIR}/reports/harbour.pdf"
    _serve_files(terminal, {path: _pdf()})
    terminal_id = _connect(admin, terminal, member, **CONTENT_EXTRACTION)

    result = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    assert _shown(result) == ("".join(f"{line}\n" for line in DOCUMENT_LINES[1:3]), 4), (
        f"read_file of the PDF did not give lines 2 to 3 of its text: {result}"
    )


@pytest.mark.parametrize(
    "setting",
    [
        WITH_OPEN_WEBUI_ACCESS,
        {"content_extraction": False, **WITH_OPEN_WEBUI_ACCESS},
        {"content_extraction": True, "open_webui_access": False},
    ],
    ids=["unset", "off", "on-with-open-webui-access-off"],
)
def test_without_content_extraction_the_machine_reads_the_document_itself(
    admin, terminal, member, upstream, documents, listener, setting
):
    path = f"{WORKDIR}/reports/harbour.pdf"
    _serve_files(terminal, {path: _pdf()})
    terminal_id = _connect(admin, terminal, member, **setting)

    result = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    expected = "".join(_machine_reading(path).splitlines(keepends=True)[1:3])
    assert _shown(result) == (expected, 4), (
        f"read_file did not give the machine's own reading of lines 2 to 3: {result}"
    )
    assert _engine_calls(listener) == [], "the document went to the Content Extraction Engine"


TEXT_FILE = "one = 1\ntwo = 2\nthree = 3\nfour = 4\nfive = 5\n"


@pytest.mark.parametrize("name", ["notes.txt", "build.py", "Dockerfile", "Cargo.lock"])
def test_with_content_extraction_a_text_file_reads_as_it_is_on_the_machine(
    admin, terminal, member, upstream, documents, listener, name
):
    path = f"{WORKDIR}/{name}"
    _serve_files(terminal, {path: TEXT_FILE.encode()})
    terminal_id = _connect(admin, terminal, member, **CONTENT_EXTRACTION)

    result = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    assert _shown(result) == ("two = 2\nthree = 3\n", 5), (
        f"read_file of {name} did not give lines 2 to 3 as they are on the machine: {result}"
    )
    assert _engine_calls(listener) == [], f"{name} went to the Content Extraction Engine"


@pytest.mark.parametrize(
    ("settings", "oversized", "engine_answer", "engine_calls"),
    [
        ({"FILE_MAX_SIZE": 1}, True, None, 0),
        ({"ALLOWED_FILE_EXTENSIONS": ["docx", "txt"]}, False, None, 0),
        ({}, False, json_answer({"detail": "engine down"}, status=500), 1),
    ],
    ids=["over-max-upload-size", "extension-not-allowed", "engine-fails"],
)
def test_with_content_extraction_a_document_the_engine_cannot_take_is_read_by_the_machine(
    admin,
    terminal,
    member,
    upstream,
    documents,
    listener,
    settings,
    oversized,
    engine_answer,
    engine_calls,
):
    documents(**settings)
    if engine_answer:
        listener.route("PUT", "/process", engine_answer)
    path = f"{WORKDIR}/reports/harbour.pdf"
    document = _pdf()
    if oversized:
        # past the 1 MB limit; a PDF reader ignores what follows its end
        document += b"%" + b"\x00" * (1024 * 1024)
    _serve_files(terminal, {path: document})
    terminal_id = _connect(admin, terminal, member, **CONTENT_EXTRACTION)

    result = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    expected = "".join(_machine_reading(path).splitlines(keepends=True)[1:3])
    assert _shown(result) == (expected, 4), (
        f"read_file did not give the machine's own reading of lines 2 to 3: {result}"
    )
    calls = _engine_calls(listener)
    assert len(calls) == engine_calls, f"the Content Extraction Engine was asked {len(calls)} times"


def test_a_connection_saved_without_open_webui_access_gets_it_once_an_admin_turns_it_on(
    admin, terminal, tunnels, member, upstream, documents, listener
):
    path = f"{WORKDIR}/reports/harbour.pdf"
    _serve_files(terminal, {path: _pdf()})
    # Content Extraction set over the API, as the dialog hides it while access is off
    terminal_id = _connect(admin, terminal, member, content_extraction=True)
    uploaded = _uploaded_file(member)
    machines_reading = ("".join(_machine_reading(path).splitlines(keepends=True)[1:3]), 4)
    engines_reading = (ENGINE_LINES_TWO_TO_THREE, 4)

    never_set = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    assert _tunnels(terminal) == [], "a connection saved without Open WebUI Access opened a tunnel"
    assert _shown(never_set) == machines_reading, (
        f"without Open WebUI Access read_file did not give the machine's own reading: {never_set}"
    )
    assert _engine_calls(listener) == [], (
        "Content Extraction alone sent the document to the Content Extraction Engine"
    )

    _save_settings(admin, terminal_id, open_webui_access=True)
    turned_on = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    opened = _tunnels(terminal)
    assert len(opened) == 1, (
        f"the first chat after access was turned on opened {len(opened)} tunnels"
    )
    listed = _files_listed_through(opened[0])
    assert listed == [uploaded], f"with access turned on the machine got the files {listed}"
    assert _shown(turned_on) == engines_reading, (
        f"with access turned on read_file did not give the engine's text: {turned_on}"
    )

    _save_settings(admin, terminal_id, working_directory_context=False)
    resaved = _read_file(member, upstream, terminal_id, path, LINES_TWO_TO_THREE)

    with admin.client() as client:
        stored = client.get(TERMINAL_SERVERS_CONFIG[0]).json()["MACHINE_CONNECTIONS"]
    [config] = [entry["config"] for entry in stored if entry["id"] == terminal_id]
    assert config.get("open_webui_access") is True, f"a save of another setting stored {config}"
    listed = _files_listed_through(_tunnels(terminal)[-1])
    assert listed == [uploaded], f"after a save of another setting the machine got {listed}"
    assert _shown(resaved) == engines_reading, (
        f"after a save of another setting read_file gave {resaved}"
    )
    assert len(_engine_calls(listener)) == 2, "the engine was not asked once per read with access"
