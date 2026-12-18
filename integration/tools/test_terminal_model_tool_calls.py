"""Journey: what a terminal an admin connected gets from the model's tool calls, and what the
model gets back when the terminal refuses, is gone or has no usable tool list.

A chat sent with a terminal picked offers the model every operation of the terminal's OpenAPI
document. Each call the model makes goes out with the credential the connection's Auth setting
asks for (Bearer: the connection's key, Session: the person's own session, None and System OAuth
without an OAuth sign-in: no credential), names the person (`X-User-Id`) and the chat
(`X-Session-Id`), and carries the browser's cookies only with Forward cookies on. An answer of
400 or above, a terminal that went away and one slower than `AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER`
all reach the model as the tool's result with an `error` in it, and the reply goes on. The error
of a timed out call is empty on dev, which leaves the model without a reason (red test, draft
issue named in it). A terminal whose tool list cannot be read (the document answers an error,
has no `paths`, or has no operation) fails the reply with "Machine unavailable: ..." before the
model is asked, and so does a `machine_id` that is none of the person's terminals (since
44d55bd0f; before, it was passed over); a YAML document is read like a JSON one. Any terminal
on a model whose Terminal capability is off is passed over: the model answers without terminal
tools.

Discriminates: passes on dev c15f28649. In a backend copy, each of these turned the named test
red and left the others green: the bearer key sent for every Auth setting (credential test, none
and system_oauth and session cases); `X-Session-Id` not set (credential test, all cases); the
cookies passed whatever Forward cookies says (cookie test, off case); an answer of 400 or above
handed on as a normal result (refusal test, all cases); the error of a failed call neither
returned by the call nor caught around it (gone, slow and refusal tests: the reply ends in an
error; with only the first undone the model is still handed the error); a document without
`paths` accepted, a terminal without a tool list taken as one with none, and the "has no
available tools" check dropped (one case each of the unusable tool list test); YAML no longer
read (YAML test, both cases); the Terminal capability ignored (capability test). The
timed-out test is red on dev c15f28649 and on v0.13.3 (the error is empty) and passes with the
timeout's name used as the error text.

New in d86a546e0: `manage_browser`, `manage_terminal` and `manage_desktop` get an optional boolean
`open` parameter (stripped before reaching the machine), emit `chat:tab:open` on `method="create"`
unless `open=False` (and on `view`/`update` or `manage_desktop` only when `open=True` without an
error), are the only machine tools exposed on `/api/v1/mcp?turn=<turn>` during a coding-agent turn,
and `manage_terminal` is excluded from subagent and automation turns.
Discriminates (these tests): pass on dev 5168c0b61. In a backend copy, each edit turned its test
red: dropping the machine tab tools block or the `MACHINE_TAB_TOOLS` filter in `routers/mcp.py`
(coding-agent MCP tab tools test); ignoring `open_tab` or dropping `chat:tab:open` emission in
`utils/tools.py` (tab auto-open test); and dropping the `manage_terminal` exclusion for automation
and internal turns in `utils/tools.py` (subagent and automation exclusion test).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import ExitStack
from typing import Iterator

import httpx
import pytest

from harness import automations
from harness import upstream as reply
from harness.access import make_group
from harness.actors import admin_of, create_user
from harness.agent_carrier import MODEL, AgentRun, serving_agents
from harness.backends import wait_until
from harness.chat import ask, send_message, wait_for_reply
from harness.coding_agent import model_id
from harness.comfyui import PNG
from harness.listener import json_answer
from harness.model_presets import preset_with_capabilities
from harness.socket_client import connected
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from integration.tools.test_mcp_host_and_tunnel import FakeTunnelBridge, _rpc

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CONNECTION_KEY = "terminal-key-5f3a"
HOME = "/home/user"
AGENTS_MD = "Keep every change small."


def _run_command() -> dict:
    body = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }
    return {
        "operationId": "run_command",
        "description": "Run a shell command.",
        "requestBody": {"required": True, "content": {"application/json": {"schema": body}}},
        "responses": {"200": {"description": "ok"}},
    }


SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "terminal", "version": "1"},
    "paths": {"/execute": {"post": _run_command()}},
}
SPEC_AS_YAML = """\
openapi: 3.0.0
info:
  title: terminal
  version: "1"
paths:
  /execute:
    post:
      operationId: run_command
      description: Run a shell command.
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              properties:
                command:
                  type: string
              required: [command]
      responses:
        "200":
          description: ok
"""


NO_PATHS = json_answer({"openapi": "3.0.0", "info": {"title": "terminal", "version": "1"}})


def _serve(server: FakeTerminalServer) -> None:
    server.route("GET", "/openapi.json", json_answer(SPEC))
    server.route("GET", "/files/cwd", json_answer({"cwd": HOME, "home": HOME}))
    server.route("GET", "/files/read", json_answer({"content": AGENTS_MD}))
    server.route("POST", "/execute", json_answer({"output": "ran"}))


@pytest.fixture
def terminal(preserve) -> Iterator[FakeTerminalServer]:
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        _serve(server)
        yield server


@pytest.fixture
def member(make_user):
    return make_user()


def _connect(
    admin, server: FakeTerminalServer, member, config: dict | None = None, **fields
) -> str:
    """Save the terminal as the admin's dialog does, shared with `member`; returns its id.

    `fields` are the connection's own settings (Auth, key, Forward cookies, spec path) and
    `config` adds to its config, where Open WebUI Access is kept.
    """
    connection_config = {"access_grants": [read_grant(member.id)], **(config or {})}
    connection = server.connection(config=connection_config, **fields)
    with admin.client() as client:
        configure_terminals(client, connection)
    server.clear()
    return connection["id"]


def _prompt() -> str:
    return f"tidy the build folder {uuid.uuid4().hex[:8]}"


def _requests_answering(upstream, prompt: str) -> list[dict]:
    answering = reply.answering(prompt)
    return [request for request in upstream.chat_requests() if answering(request)]


def _offered(upstream, prompt: str) -> set[str]:
    request = _requests_answering(upstream, prompt)[0]
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def _plain_turn(actor, upstream, **options) -> str:
    """One message the model answers without a call; returns its prompt."""
    prompt = _prompt()
    upstream.queue(reply.text("done", match=reply.answering(prompt)))
    with actor.client() as client:
        message = wait_for_reply(client, send_message(client, prompt, **options))
    assert message["content"] == "done", f"the reply did not arrive: {message}"
    return prompt


def _command_turn(actor, upstream, terminal_id: str, cookies: dict | None = None):
    """The model runs one command and then answers; returns the turn, the reply and the result."""
    prompt = _prompt()
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call("run_command", {"command": "ls"}, match=answering),
        reply.text("the folder is tidy", match=answering),
    )
    with actor.client() as client:
        for name, value in (cookies or {}).items():
            client.cookies.set(name, value)
        turn = send_message(client, prompt, machine_id=terminal_id)
        message = wait_for_reply(client, turn)
    return turn, message, _command_result(upstream, prompt)


def _command_result(upstream, prompt: str) -> dict | str | None:
    """What the model was handed as the command's result, None when it never was."""
    sent_back = _requests_answering(upstream, prompt)[-1]["messages"]
    results = [entry["content"] for entry in sent_back if entry["role"] == "tool"]
    if not results:
        return None
    try:
        return json.loads(results[-1])
    except ValueError:
        return results[-1]


def _went_on(message: dict, result) -> None:
    assert message.get("content") == "the folder is tidy" and not message.get("error"), (
        f"the reply did not go on after the failed command: {message}"
    )
    assert isinstance(result, dict) and "error" in result, (
        f"the model was not told that the command failed: {result!r}"
    )


@pytest.mark.parametrize("auth_type", ["bearer", "none", "session", "system_oauth"])
def test_a_command_carries_the_credential_of_the_auth_setting_and_names_person_and_chat(
    admin, terminal, member, upstream, auth_type
):
    terminal_id = _connect(admin, terminal, member, auth_type=auth_type, key=CONNECTION_KEY)
    # a password sign-in has no OAuth session, so System OAuth has no token to send
    credential = {"bearer": f"Bearer {CONNECTION_KEY}", "session": f"Bearer {member.token}"}

    turn, message, result = _command_turn(member, upstream, terminal_id)

    assert result == {"output": "ran"}, f"the command's output did not reach the model: {result}"
    assert message["content"] == "the folder is tidy", message
    [command] = terminal.requests_to("/execute")
    assert json.loads(command.body) == {"command": "ls"}
    assert command.headers.get("authorization") == credential.get(auth_type), (
        f"a terminal with Auth {auth_type} was sent {command.headers.get('authorization')!r}"
    )
    named = {name: command.headers.get(name) for name in ("x-user-id", "x-session-id")}
    assert named == {"x-user-id": member.id, "x-session-id": turn.chat_id}, (
        f"the command did not name its person and chat: {named}"
    )


@pytest.mark.parametrize("forward_cookies", [True, False], ids=["on", "off"])
def test_a_command_carries_the_browsers_cookies_only_with_forward_cookies(
    admin, terminal, member, upstream, forward_cookies
):
    terminal_id = _connect(admin, terminal, member, forward_cookies=forward_cookies)

    _command_turn(member, upstream, terminal_id, cookies={"sso_hint": "from-the-browser"})

    [command] = terminal.requests_to("/execute")
    expected = {"sso_hint": "from-the-browser"} if forward_cookies else {}
    assert command.cookies == expected, (
        f"with Forward cookies {'on' if forward_cookies else 'off'} the terminal got "
        f"{command.cookies}"
    )


@pytest.mark.parametrize("status", [401, 403, 500])
def test_a_command_the_terminal_refuses_is_handed_to_the_model_as_an_error(
    admin, terminal, member, upstream, status
):
    terminal_id = _connect(admin, terminal, member)
    refusal = f"refused {uuid.uuid4().hex[:6]}"
    terminal.route("POST", "/execute", json_answer({"detail": refusal}, status=status))

    _, message, result = _command_turn(member, upstream, terminal_id)

    _went_on(message, result)
    assert f"HTTP error {status}" in result["error"] and refusal in result["error"], (
        f"the model was not told what the terminal answered: {result}"
    )


def test_a_command_to_a_terminal_that_went_away_is_handed_to_the_model_as_an_error(
    admin, preserve, member, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    prompt = _prompt()
    answering = reply.answering(prompt)
    release = threading.Event()
    upstream.queue(
        reply.tool_call("run_command", {"command": "ls"}, match=answering, hold=release),
        reply.text("the folder is tidy", match=answering),
    )
    try:
        with ExitStack() as running, member.client() as client:
            server = running.enter_context(serving_terminal())
            _serve(server)
            terminal_id = _connect(admin, server, member)
            turn = send_message(client, prompt, machine_id=terminal_id)
            _wait_until(lambda: _requests_answering(upstream, prompt), "the model was never asked")
            # the model has its tools; the terminal stops before the model's call arrives
            running.close()
            release.set()
            message = wait_for_reply(client, turn)
    finally:
        release.set()

    assert "run_command" in _offered(upstream, prompt)
    _went_on(message, _command_result(upstream, prompt))


def _wait_until(condition, failure: str, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if found := condition():
            return found
        time.sleep(0.05)
    raise AssertionError(failure)


def _slow_command_turn(instance_with, preserve) -> tuple[dict, dict, FakeTerminalServer]:
    """A command the terminal answers only after the one second the instance allows a tool."""
    slow = instance_with({"AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER": "1"})
    preserve(TERMINAL_SERVERS_CONFIG, on=slow)
    person = create_user(slow)
    finished = threading.Event()

    def never_in_time(_request):
        finished.wait(20)
        return json_answer({"output": "ran"})

    with serving_terminal() as server:
        _serve(server)
        server.route("POST", "/execute", never_in_time)
        terminal_id = _connect(admin_of(slow), server, person)
        try:
            _, message, result = _command_turn(person, slow.upstream, terminal_id)
        finally:
            finished.set()
    return message, result, server


@pytest.mark.slow
def test_a_command_slower_than_the_tool_timeout_is_handed_to_the_model_as_an_error(
    instance_with, preserve
):
    message, result, server = _slow_command_turn(instance_with, preserve)

    _went_on(message, result)
    assert len(server.requests_to("/execute")) == 1, "the slow command was sent again"


@pytest.mark.slow
def test_a_command_slower_than_the_tool_timeout_tells_the_model_that_it_timed_out(
    instance_with, preserve
):
    """Red on dev c15f28649 and on v0.13.3: the model is handed an empty error
    (open-webui/open-webui#34096)."""
    _, result, _ = _slow_command_turn(instance_with, preserve)

    assert isinstance(result, dict) and str(result.get("error") or "").strip(), (
        f"the model was handed {result!r} for a command that timed out: nothing says what failed"
    )


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (json_answer({"detail": "the spec is gone"}, status=500), "is unavailable"),
        (NO_PATHS, "is unavailable"),
        (json_answer({**SPEC, "paths": {}}), "has no available tools"),
    ],
    ids=["document-answers-500", "document-without-paths", "document-without-operations"],
)
def test_a_terminal_without_a_usable_tool_list_fails_the_message_and_says_why(
    admin, terminal, member, upstream, document, reason
):
    terminal.route("GET", "/openapi.json", document)
    terminal_id = _connect(admin, terminal, member)
    prompt = _prompt()

    with member.client() as client:
        message = wait_for_reply(client, send_message(client, prompt, machine_id=terminal_id))

    failure = (message.get("error") or {}).get("content", "")
    assert failure.startswith("Machine unavailable:") and terminal_id in failure, (
        f"the message did not fail on its terminal: {message}"
    )
    assert reason in failure, f"the message does not say what is wrong: {failure}"
    assert not _requests_answering(upstream, prompt), "the model was asked all the same"

    # the same terminal with a tool list, saved again as the admin would
    terminal.route("GET", "/openapi.json", json_answer(SPEC))
    with admin.client() as client:
        saved = client.get(TERMINAL_SERVERS_CONFIG[0]).json()
        configure_terminals(client, *saved["MACHINE_CONNECTIONS"])
    assert "run_command" in _offered(
        upstream, _plain_turn(member, upstream, machine_id=terminal_id)
    )


@pytest.mark.parametrize("path", ["/openapi.yaml", "/openapi.json"], ids=["yaml-url", "json-url"])
def test_a_terminal_that_describes_its_tools_in_yaml_serves_the_model(
    admin, terminal, member, upstream, path
):
    terminal.route("GET", path, (200, {"Content-Type": "application/yaml"}, SPEC_AS_YAML.encode()))
    terminal_id = _connect(admin, terminal, member, path=path)

    _, message, result = _command_turn(member, upstream, terminal_id)

    assert result == {"output": "ran"}, f"the command did not run on the terminal: {result}"
    assert message["content"] == "the folder is tidy", message
    assert len(terminal.requests_to("/execute")) == 1


def test_a_terminal_id_that_is_none_of_the_persons_terminals_fails_the_message(
    admin, terminal, member, upstream
):
    terminal_id = _connect(admin, terminal, member)
    known = _plain_turn(member, upstream, machine_id=terminal_id)
    assert "run_command" in _offered(upstream, known), "the person's own terminal gave no tools"
    terminal.clear()
    unknown_id = f"terminal-{uuid.uuid4().hex[:8]}"
    prompt = _prompt()

    with member.client() as client:
        message = wait_for_reply(client, send_message(client, prompt, machine_id=unknown_id))

    failure = (message.get("error") or {}).get("content", "")
    assert failure.startswith("Machine unavailable:") and unknown_id in failure, (
        f"the message did not fail on the unknown terminal: {message}"
    )
    assert not _requests_answering(upstream, prompt), "the model was asked all the same"
    assert not terminal.received, (
        f"the person's terminal was called for another id: {[r.path for r in terminal.received]}"
    )


def test_a_model_with_the_terminal_capability_off_gets_nothing_of_a_picked_terminal(
    admin, terminal, member, upstream
):
    terminal_id = _connect(admin, terminal, member)
    with (
        preset_with_capabilities(admin, {"terminal": False}) as without,
        preset_with_capabilities(admin, {"terminal": True}) as with_terminal,
    ):
        allowed = _plain_turn(member, upstream, machine_id=terminal_id, model=with_terminal)
        refused = _plain_turn(member, upstream, machine_id=terminal_id, model=without)

    agents_md = f"# AGENTS.md\n\n{AGENTS_MD}"
    assert "run_command" in _offered(upstream, allowed)
    assert agents_md in _texts(upstream, allowed), "the AGENTS.md did not reach the capable model"
    assert "run_command" not in _offered(upstream, refused), (
        f"a model with Terminal off was offered {_offered(upstream, refused)}"
    )
    assert agents_md not in _texts(upstream, refused), (
        "a model with Terminal off was handed the terminal's AGENTS.md"
    )


def _texts(upstream, prompt: str) -> list[str]:
    [request] = _requests_answering(upstream, prompt)
    return [str(entry.get("content")) for entry in request["messages"]]


SUBAGENTS_CONFIG = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
TAB_TOOL_NAMES = {"manage_browser", "manage_terminal", "manage_desktop"}


def _post_op(operation_id: str, properties: dict[str, dict], required: list[str] = ()) -> dict:
    schema: dict = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return {
        "operationId": operation_id,
        "description": f"Run {operation_id}.",
        "requestBody": {"required": True, "content": {"application/json": {"schema": schema}}},
        "responses": {"200": {"description": "ok"}},
    }


def _tab_spec() -> dict:
    return {
        "openapi": "3.0.0",
        "info": {"title": "terminal", "version": "1"},
        "paths": {
            "/execute": {"post": _run_command()},
            "/files/read": {
                "get": {
                    "operationId": "read_file",
                    "description": "Read a file.",
                    "parameters": [
                        {
                            "name": "path",
                            "in": "query",
                            "required": True,
                            "schema": {"type": "string"},
                        }
                    ],
                    "responses": {"200": {"description": "ok"}},
                }
            },
            "/terminal": {
                "post": _post_op(
                    "manage_terminal",
                    {
                        "method": {"type": "string"},
                        "session_id": {"type": "string"},
                    },
                    required=["method"],
                )
            },
            "/browser": {
                "post": _post_op(
                    "manage_browser",
                    {
                        "method": {"type": "string"},
                        "session_id": {"type": "string"},
                        "url": {"type": "string"},
                    },
                    required=["method"],
                )
            },
            "/desktop": {
                "post": _post_op(
                    "manage_desktop",
                    {"action": {"type": "string"}},
                    required=["action"],
                )
            },
        },
    }


def _serve_tab_tools(
    server: FakeTerminalServer,
    *,
    terminal_session: str = "term-sess-1",
    browser_session: str = "browser-sess-1",
    browser_url: str = "https://example.com/app",
) -> None:
    server.route("GET", "/openapi.json", json_answer(_tab_spec()))
    server.route("GET", "/files/cwd", json_answer({"cwd": HOME, "home": HOME}))
    server.route("GET", "/files/read", json_answer({"content": AGENTS_MD}))
    server.route("POST", "/execute", json_answer({"output": "ran"}))
    server.route("POST", "/terminal", json_answer({"session_id": terminal_session}))
    server.route(
        "POST",
        "/browser",
        json_answer({"session_id": browser_session, "url": browser_url}),
    )

    def handle_desktop(request):
        body = json.loads(request.body or b"{}")
        if body.get("action") == "fail":
            return json_answer({"detail": "desktop unavailable"}, status=500)
        return (200, {"Content-Type": "image/png"}, PNG)

    server.route("POST", "/desktop", handle_desktop)


def _offered_schemas(upstream, prompt: str) -> dict[str, dict]:
    request = _requests_answering(upstream, prompt)[0]
    return {
        tool["function"]["name"]: tool["function"].get("parameters") or {}
        for tool in request.get("tools") or []
    }


def test_machine_tab_tools_open_tabs_on_create_and_respect_the_open_flag(
    admin, preserve, member, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    prompt = _prompt()
    answering = reply.mentioning(prompt)
    upstream.queue(
        reply.tool_call("manage_terminal", {"method": "create"}, "c1", match=answering),
        reply.tool_call("manage_browser", {"method": "create"}, "c2", match=answering),
        reply.tool_call(
            "manage_terminal", {"method": "create", "open": False}, "c3", match=answering
        ),
        reply.tool_call(
            "manage_browser", {"method": "create", "open": False}, "c4", match=answering
        ),
        reply.tool_call(
            "manage_browser",
            {"method": "view", "session_id": "browser-sess-1"},
            "c5",
            match=answering,
        ),
        reply.tool_call(
            "manage_browser",
            {"method": "view", "session_id": "browser-sess-1", "open": True},
            "c6",
            match=answering,
        ),
        reply.tool_call("manage_desktop", {"action": "screenshot"}, "c7", match=answering),
        reply.tool_call(
            "manage_desktop", {"action": "screenshot", "open": True}, "c8", match=answering
        ),
        reply.tool_call("manage_desktop", {"action": "fail", "open": True}, "c9", match=answering),
        reply.text("Tabs updated.", match=answering),
    )

    with serving_terminal() as server:
        _serve_tab_tools(server)
        terminal_id = _connect(admin, server, member)
        with member.client() as client, connected(member) as tab:
            turn = send_message(client, prompt, machine_id=terminal_id, session_id=tab.sid)
            message = wait_for_reply(client, turn)
            tab.wait_for(turn.chat_id, "chat:completion", done=True)
            tab_events = [
                event["data"]
                for event in tab.events_of(turn.chat_id)
                if event.get("type") == "chat:tab:open"
            ]
        machine_calls = [
            json.loads(req.body or b"{}")
            for path in ("/terminal", "/browser", "/desktop")
            for req in server.requests_to(path)
        ]

    assert message.get("content") == "Tabs updated.", message
    schemas = _offered_schemas(upstream, prompt)
    for name in TAB_TOOL_NAMES:
        open_prop = (schemas[name].get("properties") or {}).get("open")
        assert open_prop and open_prop.get("type") == "boolean", (
            f"{name} was not offered with a boolean open parameter: {schemas[name]}"
        )
    for name in ("run_command", "read_file"):
        assert "open" not in (schemas[name].get("properties") or {}), (
            f"non-tab tool {name} should not get an open parameter: {schemas[name]}"
        )
    assert len(machine_calls) == 9, f"expected 9 machine tool calls, got {len(machine_calls)}"
    assert all("open" not in body for body in machine_calls), (
        f"the open flag leaked to the machine: {machine_calls}"
    )
    assert tab_events == [
        {
            "kind": "terminal",
            "machine_id": terminal_id,
            "session_id": "term-sess-1",
            "url": None,
        },
        {
            "kind": "browser",
            "machine_id": terminal_id,
            "session_id": "browser-sess-1",
            "url": "https://example.com/app",
        },
        {
            "kind": "browser",
            "machine_id": terminal_id,
            "session_id": "browser-sess-1",
            "url": "https://example.com/app",
        },
        {
            "kind": "desktop",
            "machine_id": terminal_id,
            "session_id": None,
            "url": None,
        },
    ], f"unexpected chat:tab:open events: {tab_events}"


def test_a_coding_agent_turn_exposes_machine_tab_tools_over_mcp_and_opens_tabs(
    admin, preserve, member
):
    preserve(TERMINAL_SERVERS_CONFIG)
    bridge = FakeTunnelBridge()
    bridge.start_http()
    observed: dict = {}

    try:
        with serving_terminal() as server:
            _serve_tab_tools(
                server,
                terminal_session="term-agent-1",
                browser_session="browser-agent-1",
                browser_url="https://example.com/agent",
            )
            server.script_sessions(bridge.serve_tunnel, "/tunnel")
            agents = serving_agents(server, "opencode", mcp_http=True)
            # the agent reaches the MCP server through the tunnel, opened only with this on
            terminal_id = _connect(admin, server, member, config={"open_webui_access": True})

            def exercise_tab_tools(run: AgentRun, _params: dict) -> None:
                servers = run.requests("session/new")[-1].get("mcpServers") or []
                observed["mcp_servers"] = servers
                if not servers:
                    run.say("No MCP server.")
                    return
                mcp = servers[0]
                url = mcp["url"]
                headers = {h["name"]: h["value"] for h in mcp.get("headers") or []}
                with httpx.Client(timeout=30) as tunneled:
                    listed = _rpc(tunneled, url, "tools/list", request_id=1, headers=headers).json()
                    observed["tools"] = {
                        tool["name"]: tool for tool in (listed.get("result") or {}).get("tools", [])
                    }
                    observed["calls"] = [
                        _rpc(
                            tunneled,
                            url,
                            "tools/call",
                            {"name": name, "arguments": args},
                            request_id=idx,
                            headers=headers,
                        ).json()
                        for idx, (name, args) in enumerate(
                            [
                                ("manage_terminal", {"method": "create"}),
                                ("manage_browser", {"method": "create"}),
                                ("manage_terminal", {"method": "create", "open": False}),
                                ("manage_browser", {"method": "create", "open": False}),
                            ],
                            start=2,
                        )
                    ]
                run.say("Agent tabs handled.")

            agents.turn = exercise_tab_tools
            with member.client() as client, connected(member) as tab:
                turn = send_message(
                    client,
                    "open tabs for me",
                    model=model_id(terminal_id, MODEL),
                    machine_id=terminal_id,
                    session_id=tab.sid,
                )
                reply_msg = wait_for_reply(client, turn, timeout=60.0)
                tab.wait_for(turn.chat_id, "chat:completion", done=True)
                tab_events = [
                    event["data"]
                    for event in tab.events_of(turn.chat_id)
                    if event.get("type") == "chat:tab:open"
                ]
                standalone = _rpc(client, "/api/v1/mcp", "tools/list", request_id=1).json()
            machine_calls = [
                json.loads(req.body or b"{}")
                for path in ("/terminal", "/browser")
                for req in server.requests_to(path)
            ]
    finally:
        bridge.close()

    assert reply_msg.get("content") == "Agent tabs handled.", reply_msg
    listed_tools = observed.get("tools") or {}
    assert TAB_TOOL_NAMES <= set(listed_tools), (
        f"coding agent turn missed machine tab tools: {sorted(listed_tools)}"
    )
    assert "run_command" not in listed_tools and "read_file" not in listed_tools, (
        f"coding agent turn exposed non-tab machine tools: {sorted(listed_tools)}"
    )
    for name in TAB_TOOL_NAMES:
        open_prop = (listed_tools[name]["inputSchema"].get("properties") or {}).get("open")
        assert open_prop and open_prop.get("type") == "boolean", (
            f"{name} on /api/v1/mcp?turn= lacked boolean open schema: {listed_tools[name]}"
        )
    for call_resp in observed["calls"]:
        result = call_resp.get("result") or {}
        assert not result.get("isError"), f"MCP tab tool call failed: {call_resp}"
    assert all("open" not in body for body in machine_calls), (
        f"the open flag leaked over MCP to the machine: {machine_calls}"
    )
    assert tab_events == [
        {
            "kind": "terminal",
            "machine_id": terminal_id,
            "session_id": "term-agent-1",
            "url": None,
        },
        {
            "kind": "browser",
            "machine_id": terminal_id,
            "session_id": "browser-agent-1",
            "url": "https://example.com/agent",
        },
    ], f"unexpected chat:tab:open events from coding agent turn: {tab_events}"
    standalone_names = {tool["name"] for tool in standalone["result"]["tools"]}
    assert not (TAB_TOOL_NAMES & standalone_names), (
        "standalone /api/v1/mcp without ?turn= exposed machine tab tools: "
        f"{sorted(standalone_names)}"
    )


def test_manage_terminal_is_excluded_from_subagent_and_automation_turns(
    admin, preserve, make_user, upstream
):
    preserve(TERMINAL_SERVERS_CONFIG)
    preserve(SUBAGENTS_CONFIG)
    with admin.client() as client:
        current = client.get(SUBAGENTS_CONFIG[0]).json()
        saved = client.post(SUBAGENTS_CONFIG[1], json={**current, "ENABLE_SUBAGENTS": True})
    assert saved.status_code == 200, saved.text

    person = make_user()
    make_group(admin, [person], {"features": {"automations": True}})
    tag = uuid.uuid4().hex[:8]
    lead_prompt = f"check workspace {tag}"
    sub_task = f"inspect subagent tools {tag}"
    auto_prompt = f"inspect automation tools {tag}"
    upstream.queue(
        reply.tool_call(
            "delegate_task",
            {"task": sub_task, "background": False},
            match=reply.answering(lead_prompt),
        ),
        reply.text("Subagent done.", match=reply.answering(sub_task)),
        reply.text("Lead done.", match=reply.answering(lead_prompt)),
        reply.text("Automation done.", match=reply.mentioning(auto_prompt)),
    )

    with serving_terminal() as server:
        _serve_tab_tools(server)
        terminal_id = _connect(admin, server, person)

        with person.client() as client:
            _, lead_reply = ask(client, lead_prompt, machine_id=terminal_id, timeout=60)
            assert lead_reply.get("content") == "Lead done.", lead_reply

            automation = automations.create(
                client,
                automations.form(
                    auto_prompt,
                    name=f"Tab Check {tag}",
                    is_active=False,
                    rrule=automations.FUTURE_DAILY,
                    machine={"server_id": terminal_id},
                ),
            )
            try:
                started = client.post(f"/api/v1/automations/{automation['id']}/run")
                assert started.status_code == 200, started.text
                runs: list[dict] = []

                def finished() -> bool:
                    nonlocal runs
                    runs = client.get(f"/api/v1/automations/{automation['id']}/runs").json()
                    return bool(runs) and runs[0]["status"] != "running"

                assert wait_until(finished, 60.0), f"automation run never finished: {runs}"
                assert runs[0]["status"] == "success", runs[0]
            finally:
                client.delete(f"/api/v1/automations/{automation['id']}/delete")

    lead_tools = _offered(upstream, lead_prompt)
    sub_tools = _offered(upstream, sub_task)
    auto_requests = [req for req in upstream.chat_requests() if reply.mentioning(auto_prompt)(req)]
    assert auto_requests, "automation never asked the model"
    auto_tools = {tool["function"]["name"] for tool in auto_requests[0].get("tools") or []}

    assert {"run_command", "manage_terminal", "manage_browser", "manage_desktop"} <= lead_tools, (
        f"normal chat did not get all machine tools: {sorted(lead_tools)}"
    )
    assert "manage_terminal" not in sub_tools, (
        f"subagent turn was offered manage_terminal: {sorted(sub_tools)}"
    )
    assert {"run_command", "manage_browser", "manage_desktop"} <= sub_tools, (
        f"subagent turn lost non-terminal machine tools: {sorted(sub_tools)}"
    )
    assert "manage_terminal" not in auto_tools, (
        f"automation turn was offered manage_terminal: {sorted(auto_tools)}"
    )
    assert {"run_command", "manage_browser", "manage_desktop"} <= auto_tools, (
        f"automation turn lost non-terminal machine tools: {sorted(auto_tools)}"
    )
