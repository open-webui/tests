"""Journey: Open WebUI exposes its tools as MCP servers and tunnels them to coding agents.

`/api/v1/mcp` serves Open WebUI's tools over Streamable HTTP as one stateless JSON-RPC server,
and `/api/v1/mcp/{server_id}` proxies a single MCP connector under its native tool names. Both
require authentication, answer GET with 405 and Allow: POST, reject malformed JSON with -32700,
accept notifications with 202, negotiate protocol version on initialize, answer ping with {} and
refuse unknown methods with -32601.

Without `?turn=`, `/api/v1/mcp` lists chat-free built-in tools (excluding agent-loop tools such
as ask_user, execute_code, run_program, display_file, write_todos, timer and skill-reading tools)
and only the enabled MCP connectors the caller has access to, prefixed by server id. It executes
built-in tools and connector tools as the caller, stays usable when another connector is down and
rejects unknown or unauthorized tools with -32602. `/api/v1/mcp/{server_id}` lists and calls one
connector under its native names, respects its name filter, propagates upstream tool errors with
isError: true and answers -32001 when the connector is missing, disabled, unauthorized, needs
OAuth sign-in or is unreachable.

During a coding agent turn, Open WebUI opens a reverse tunnel to the machine's `/tunnel` socket
(carrying X-Chat-Id and X-Folder-Id), mints a turn token for `/api/v1/mcp?turn=<token>` and gives
the tunneled URL and local token to ACP agents advertising `mcpCapabilities.http` and to Codex
agents. Calls through the tunnel run as the chat's user with only that chat's selected tools and
built-ins, obey API key endpoint restrictions, reject other users and expire with -32001 once the
turn ends. A collaborator replying in a shared agent chat never opens a tunnel as the owner, and
agents without HTTP MCP support or machines without `/tunnel` still complete their turns. So does
an agent on a machine whose Open WebUI Access is off (new on dev in 2e9a4ec3a), which opens no
tunnel and hands the agent no MCP server. Since f9c64d2df (#36606) a machine has Open WebUI Access
only once an admin turns it on, so a connection saved without the switch opens no tunnel either,
and every tunnel test here turns it on. For machine templates, shared, user-scoped and
model-scoped templates reuse one `/tunnel` socket across separate saved chats targeting the same
machine instance (fix `d440a7e32d`, #36248 / #36249), while model-scoped templates isolate
different models and chat-scoped templates keep one tunnel per chat.

Discriminates: passes on dev 13c37e7fc (after b647269fcc renamed X-Terminal-* headers to
X-Machine-* and d440a7e32d landed #36248). In a backend copy, each edit turned its test red:
dropping Allow: POST on GET /api/v1/mcp (protocol test); dropping the AGENT_TOOLS filter
(standalone test); prefixing tool names on /api/v1/mcp/{server_id} (single connector test);
dropping invalid/foreign turn rejection (invalid turn test); dropping X-Folder-Id in
machine_headers and turn cleanup in runner.py (reverse tunnel test); ignoring mcpCapabilities.http
in acp.py (agent without HTTP MCP test); dropping the user_id != user.id check in tunnel.py
(collaborator shared chat test); dropping the mcp_servers config block in codex.py (Codex test);
and dropping check_api_key_endpoint in the tunnel auth path (endpoint restrictions test). The
machine template tunnel reuse regression test (#36248 / #36249) passes on dev 13c37e7fc and fails
when d440a7e32d is undone in a backend copy (opening 2 `/tunnel` sessions across 2 chats on a
shared template). On dev 55b4ea435, dropping the Open WebUI Access check in tunnel.py in a
backend copy turns the agent without access test red (the turn opens a tunnel). With f9c64d2df's
backend hunks undone in a backend copy of dev 0ef83a734, its never-set case is red the same way.
"""

from __future__ import annotations

import contextlib
import json
import queue
import secrets
import struct
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from harness.access import grant
from harness.agent_carrier import (
    MODEL,
    SESSION,
    AgentRun,
    ScriptedAgents,
    agent,
    catalog,
    serving_agents,
)
from harness.chat import ChatTurn, send_message, wait_for_reply
from harness.coding_agent import model_id
from harness.instance import free_port
from harness.listener import json_answer, read_body
from harness.mcp_server import CAPSIZE_ERROR, TOOL_SERVERS, mcp_connection, serving_mcp
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    SessionEnded,
    TerminalRequest,
    TerminalSession,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from harness.terminals import create_template, share_template

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

REPLY_TIMEOUT = 60.0
TUNNEL_CHUNK = 65536
# a machine opens no tunnel until an admin turns this on (f9c64d2df)
WITH_OPEN_WEBUI_ACCESS = {"open_webui_access": True}
AGENT_TOOLS = {
    "ask_user",
    "execute_code",
    "run_program",
    "display_file",
    "write_todos",
    "timer",
    "view_skill",
    "read_skill_file",
    "grep_skill_files",
}
WHOAMI_TOOL_SOURCE = '''
class Tools:
    def harbour_badge(self, label: str, __user__: dict = {}) -> str:
        """Return a badge carrying the caller id and label.

        :param label: Short label for the badge.
        """
        return f"badge:{label}:user:{__user__.get('id', '')}"
'''


def _rpc(
    client: httpx.Client,
    path: str,
    method: str,
    params: dict | None = None,
    *,
    request_id: int | str = 1,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    body: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    return client.post(path, json=body, headers=headers)


def _save_tool_servers(admin, preserve, *connections: dict) -> None:
    preserve(TOOL_SERVERS)
    with admin.client() as client:
        saved = client.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": list(connections)})
    assert saved.status_code == 200, f"saving tool servers failed: {saved.text}"


@contextlib.contextmanager
def _workspace_tool(admin, *readers) -> Iterator[str]:
    tool_id = f"badge_{uuid.uuid4().hex[:8]}"
    form = {
        "id": tool_id,
        "name": "Harbour Badge",
        "content": WHOAMI_TOOL_SOURCE,
        "meta": {"description": "Returns a badge with the caller id."},
        "access_grants": [grant("user", reader.id, "read") for reader in readers],
    }
    with admin.client() as client:
        created = client.post("/api/v1/tools/create", json=form)
        assert created.status_code == 200, f"creating workspace tool failed: {created.text}"
        try:
            yield tool_id
        finally:
            client.delete(f"/api/v1/tools/id/{tool_id}/delete")


def _new_chat(client: httpx.Client, **chat) -> str:
    created = client.post("/api/v1/chats/new", json={"chat": {"title": "Tunnel", **chat}})
    assert created.status_code == 200, f"creating chat failed: {created.text}"
    return created.json()["id"]


def _create_folder(owner, data: dict | None = None) -> str:
    payload = {"name": f"Harbour {uuid.uuid4().hex[:8]}"}
    if data:
        payload["data"] = data
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json=payload)
    assert created.status_code == 200, f"creating folder failed: {created.text}"
    return created.json()["id"]


def _share_for_replies(owner, chat_id: str, *members) -> None:
    with owner.client() as client:
        shared = client.post(f"/api/v1/chats/{chat_id}/share", json={"share_mode": None})
        assert shared.status_code == 200, f"sharing the chat failed: {shared.text}"
        saved = client.post(
            f"/api/v1/chats/shared/{chat_id}/access/update",
            json={
                "access_grants": [grant("user", member.id, "read") for member in members],
                "share_mode": "continue",
            },
        )
    assert saved.status_code == 200, f"saving shared chat access failed: {saved.text}"


def _encode_packet(header: dict, data: bytes = b"") -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("!I", len(raw)) + raw + data


def _decode_packet(raw: bytes) -> tuple[dict, bytes]:
    length = struct.unpack("!I", raw[:4])[0]
    header = json.loads(raw[4 : 4 + length])
    return header, raw[4 + length :]


@dataclass
class FakeTunnelBridge:
    """Fake Open Terminal `/tunnel` endpoint bridging a local HTTP port over the WebSocket."""

    tunnel_id: str = field(default_factory=lambda: f"tun-{uuid.uuid4().hex[:8]}")
    port: int = field(default_factory=free_port)
    sessions: list[TerminalSession] = field(default_factory=list)
    tunnel_ids: list[str] = field(default_factory=list)
    auth_messages: list[dict] = field(default_factory=list)
    local_tokens: list[str] = field(default_factory=list)
    _sessions_by_token: dict[str, TerminalSession] = field(default_factory=dict, repr=False)
    _pending: dict[str, tuple[TerminalSession, queue.Queue]] = field(
        default_factory=dict, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _send_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _http_server: ThreadingHTTPServer | None = field(default=None, repr=False)

    @property
    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start_http(self) -> None:
        bridge = self

        class LocalHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def _forward(self) -> None:
                body = read_body(self)
                auth_header = self.headers.get("Authorization") or ""
                token = (
                    auth_header.removeprefix("Bearer ") if auth_header.startswith("Bearer ") else ""
                )
                with bridge._lock:
                    has_sessions = bool(bridge._sessions_by_token)
                    session = bridge._sessions_by_token.get(token)
                if not has_sessions:
                    self._send_plain(503, b"no active tunnel")
                    return
                if session is None:
                    self._send_plain(401, b"invalid local tunnel token")
                    return
                path, _, query = self.path.partition("?")
                # Open Terminal checks the local token and does not forward it to Open WebUI.
                headers = [
                    [name, value]
                    for name, value in self.headers.items()
                    if name.lower() != "authorization"
                ]
                stream_id = uuid.uuid4().hex
                inbox: queue.Queue = queue.Queue()
                with bridge._lock:
                    bridge._pending[stream_id] = (session, inbox)
                try:
                    with bridge._send_lock:
                        session.send(
                            _encode_packet(
                                {
                                    "type": "http-open",
                                    "stream": stream_id,
                                    "method": self.command,
                                    "path": path,
                                    "query": query,
                                    "headers": headers,
                                }
                            )
                        )
                        for offset in range(0, len(body), TUNNEL_CHUNK):
                            chunk = body[offset : offset + TUNNEL_CHUNK]
                            session.send(
                                _encode_packet({"type": "data", "stream": stream_id}, chunk)
                            )
                        session.send(_encode_packet({"type": "end", "stream": stream_id}))
                    self._relay_response(inbox)
                except SessionEnded:
                    self._send_plain(502, b"tunnel disconnected")
                finally:
                    with bridge._lock:
                        bridge._pending.pop(stream_id, None)

            def _relay_response(self, inbox: queue.Queue) -> None:
                status = 502
                response_headers: list[list[str]] = []
                chunks: list[bytes] = []
                while True:
                    try:
                        item = inbox.get(timeout=30)
                    except queue.Empty:
                        self._send_plain(504, b"tunnel response timed out")
                        return
                    if item is None:
                        self._send_plain(502, b"tunnel closed mid-response")
                        return
                    header, data = item
                    kind = header.get("type")
                    if kind == "http-response":
                        status = int(header["status"])
                        response_headers = header.get("headers") or []
                    elif kind == "data":
                        chunks.append(data)
                    elif kind == "end":
                        break
                    elif kind == "error":
                        self._send_plain(502, header.get("message", "tunnel error").encode())
                        return
                payload = b"".join(chunks)
                self.send_response(status)
                for name, value in response_headers:
                    if name.lower() in ("content-length", "transfer-encoding"):
                        continue
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            def _send_plain(self, status: int, payload: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _forward

        self._http_server = ThreadingHTTPServer(("127.0.0.1", self.port), LocalHandler)
        threading.Thread(target=self._http_server.serve_forever, args=(0.05,), daemon=True).start()

    def serve_tunnel(self, session: TerminalSession) -> None:
        auth = session.authenticated()
        local_token = auth.get("local_token") or ""
        with self._lock:
            index = len(self.sessions)
            tunnel_id = self.tunnel_id if index == 0 else f"{self.tunnel_id}-{index + 1}"
            self.sessions.append(session)
            self.tunnel_ids.append(tunnel_id)
            self.auth_messages.append(auth)
            self.local_tokens.append(local_token)
            self._sessions_by_token[local_token] = session
        session.send(json.dumps({"type": "ready", "id": tunnel_id, "url": self.local_url}))
        try:
            while True:
                try:
                    frame = session.receive(timeout=60)
                except (SessionEnded, TimeoutError):
                    return
                if not isinstance(frame, bytes):
                    continue
                header, data = _decode_packet(frame)
                with self._lock:
                    pending = self._pending.get(header.get("stream", ""))
                if pending is not None:
                    pending[1].put((header, data))
        finally:
            with self._lock:
                if self._sessions_by_token.get(local_token) is session:
                    self._sessions_by_token.pop(local_token, None)
                for owner_session, inbox in self._pending.values():
                    if owner_session is session:
                        inbox.put(None)

    def close(self) -> None:
        with self._lock:
            sessions = list(self.sessions)
        for session in sessions:
            with contextlib.suppress(Exception):
                session.close(1000)
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None


@contextlib.contextmanager
def _tunnel_terminal(
    admin,
    preserve,
    *people,
    providers: tuple[str, ...] = ("opencode",),
    mcp_http: bool = True,
    open_webui_access: bool | None = True,
) -> Iterator[tuple[FakeTerminalServer, ScriptedAgents, FakeTunnelBridge, str]]:
    """A machine shared with `people` whose `/tunnel` is the bridge; `open_webui_access=None`
    saves the connection without the switch, as one saved before it existed."""
    preserve(TERMINAL_SERVERS_CONFIG)
    bridge = FakeTunnelBridge()
    bridge.start_http()
    try:
        with serving_terminal() as terminal:
            terminal.script_sessions(bridge.serve_tunnel, "/tunnel")
            agents = serving_agents(terminal, *providers, mcp_http=mcp_http)
            connection = terminal.connection()
            connection["config"]["access_grants"] = [read_grant(person.id) for person in people]
            if open_webui_access is not None:
                connection["config"]["open_webui_access"] = open_webui_access
            with admin.client() as client:
                configure_terminals(client, connection)
            try:
                yield terminal, agents, bridge, connection["id"]
            finally:
                bridge.close()
    finally:
        bridge.close()


@contextlib.contextmanager
def _tunnel_orchestrator(
    admin,
    preserve,
    *people,
    models: tuple[dict, ...] | None = None,
    mcp_http: bool = True,
) -> Iterator[tuple[FakeTerminalServer, ScriptedAgents, FakeTunnelBridge, dict]]:
    preserve(TERMINAL_SERVERS_CONFIG)
    bridge = FakeTunnelBridge()
    bridge.start_http()
    templates: dict[str, dict] = {}
    try:
        with serving_terminal() as terminal:

            def save_template(request: TerminalRequest):
                body = json.loads(request.body)
                row = {"id": body["id"], "data": body.get("data") or {}}
                templates[row["id"]] = row
                terminal.route("GET", f"/api/v1/terminals/templates/{row['id']}", json_answer(row))
                return json_answer(row, status=201)

            terminal.route("POST", "/api/v1/terminals/templates", save_template)
            terminal.route(
                "GET",
                "/api/v1/terminals/templates",
                lambda _: json_answer(list(templates.values())),
            )
            terminal.script_sessions(bridge.serve_tunnel, "/tunnel")
            agent_catalog = catalog(agent("opencode", *(models or ())))
            agents = serving_agents(terminal, "opencode", catalog=agent_catalog, mcp_http=mcp_http)
            connection = terminal.connection(
                server_type="orchestrator",
                key=f"sk-{secrets.token_hex(12)}",
                auth_type="bearer",
                config={
                    "access_grants": [read_grant(person.id) for person in people],
                    **WITH_OPEN_WEBUI_ACCESS,
                },
            )
            with admin.client() as client:
                configure_terminals(client, connection)
            try:
                yield terminal, agents, bridge, connection
            finally:
                bridge.close()
    finally:
        bridge.close()


def _ask_agent(
    client: httpx.Client,
    terminal_id: str,
    text: str,
    provider: str = "opencode",
    model: str = MODEL,
    **extra,
) -> tuple[ChatTurn, dict]:
    turn = send_message(
        client,
        text,
        model=model_id(terminal_id, model, provider),
        machine_id=terminal_id,
        **extra,
    )
    return turn, wait_for_reply(client, turn, REPLY_TIMEOUT)


def test_mcp_endpoints_enforce_authentication_and_streamable_http_protocol(
    instance, admin, make_user, preserve
):
    person = make_user()
    server_id = f"proto_{secrets.token_hex(4)}"
    preserve("admin_config", "permissions")
    with admin.client() as admin_client:
        cfg = admin_client.get("/api/v1/auths/admin/config")
        assert cfg.status_code == 200, cfg.text
        saved_cfg = admin_client.post(
            "/api/v1/auths/admin/config", json={**cfg.json(), "ENABLE_API_KEYS": True}
        )
        assert saved_cfg.status_code == 200, saved_cfg.text
        perms = admin_client.get("/api/v1/users/default/permissions")
        assert perms.status_code == 200, perms.text
        perms_body = perms.json()
        perms_body["features"]["api_keys"] = True
        saved_perms = admin_client.post("/api/v1/users/default/permissions", json=perms_body)
        assert saved_perms.status_code == 200, saved_perms.text

    with person.client() as person_client:
        key_resp = person_client.post("/api/v1/auths/api_key")
        assert key_resp.status_code == 200, key_resp.text
        api_key = key_resp.json()["api_key"]

    with serving_mcp() as url:
        _save_tool_servers(admin, preserve, mcp_connection(url, server_id, [read_grant(person.id)]))
        endpoints = ("/api/v1/mcp", f"/api/v1/mcp/{server_id}")

        with httpx.Client(base_url=instance.base_url, timeout=30) as anonymous:
            for endpoint in endpoints:
                unauth_post = _rpc(anonymous, endpoint, "ping")
                unauth_get = anonymous.get(endpoint)
                assert unauth_post.status_code == 401, (
                    f"unauthenticated POST to {endpoint} was not 401: {unauth_post.status_code}"
                )
                assert unauth_get.status_code == 401, (
                    f"unauthenticated GET to {endpoint} was not 401: {unauth_get.status_code}"
                )

        with instance.client(api_key) as key_client:
            for endpoint in endpoints:
                key_ping = _rpc(key_client, endpoint, "ping", request_id="key-1")
                assert key_ping.status_code == 200, (
                    f"API key auth failed on {endpoint}: {key_ping.status_code} {key_ping.text}"
                )
                assert key_ping.json() == {"jsonrpc": "2.0", "id": "key-1", "result": {}}

        with person.client() as client:
            for endpoint in endpoints:
                get_resp = client.get(endpoint)
                assert get_resp.status_code == 405, (
                    f"GET {endpoint} did not return 405: {get_resp.status_code} {get_resp.text}"
                )
                assert get_resp.headers.get("allow") == "POST", (
                    f"GET {endpoint} missed Allow: POST header: {dict(get_resp.headers)}"
                )

                bad_json = client.post(
                    endpoint, content=b"{not-json", headers={"Content-Type": "application/json"}
                )
                assert bad_json.status_code == 200, bad_json.text
                bad_body = bad_json.json()
                assert bad_body["jsonrpc"] == "2.0"
                assert bad_body["id"] is None
                assert bad_body["error"]["code"] == -32700, (
                    f"invalid JSON on {endpoint} did not return -32700: {bad_body}"
                )

                non_object = client.post(endpoint, json=[1, 2, 3])
                assert non_object.status_code == 400, (
                    f"non-object JSON on {endpoint} did not return 400: {non_object.status_code}"
                )

                notif = client.post(
                    endpoint,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                )
                assert notif.status_code == 202, (
                    f"notification on {endpoint} did not return 202: {notif.status_code}"
                )

                init_supported = _rpc(
                    client,
                    endpoint,
                    "initialize",
                    {"protocolVersion": "2025-03-26", "capabilities": {}},
                    request_id="init-1",
                )
                assert init_supported.status_code == 200, init_supported.text
                init_body = init_supported.json()
                assert init_body["id"] == "init-1"
                assert init_body["result"]["protocolVersion"] == "2025-03-26", (
                    f"supported protocolVersion was not echoed on {endpoint}: {init_body}"
                )
                assert "tools" in init_body["result"]["capabilities"], init_body
                assert init_body["result"]["serverInfo"]["name"] == "open-webui", init_body
                assert init_body["result"]["serverInfo"].get("version"), init_body

                init_fallback = _rpc(
                    client,
                    endpoint,
                    "initialize",
                    {"protocolVersion": "1999-01-01", "capabilities": {}},
                    request_id="init-2",
                )
                fallback_version = init_fallback.json()["result"]["protocolVersion"]
                assert fallback_version != "1999-01-01" and fallback_version, (
                    f"unsupported version did not fall back on {endpoint}: {fallback_version}"
                )

                ping = _rpc(client, endpoint, "ping", request_id=42)
                assert ping.status_code == 200
                assert ping.json() == {"jsonrpc": "2.0", "id": 42, "result": {}}, (
                    f"ping on {endpoint} returned unexpected body: {ping.text}"
                )

                unknown = _rpc(client, endpoint, "resources/list", request_id=43)
                assert unknown.status_code == 200
                unknown_body = unknown.json()
                assert unknown_body["id"] == 43
                assert unknown_body["error"]["code"] == -32601, (
                    f"unknown method on {endpoint} did not return -32601: {unknown_body}"
                )


def test_standalone_mcp_lists_chat_free_builtins_and_authorized_connectors_only(
    admin, make_user, preserve
):
    alice, bob = make_user(), make_user()
    allowed_id = f"harbour_{secrets.token_hex(4)}"
    restricted_id = f"vault_{secrets.token_hex(4)}"
    disabled_id = f"docked_{secrets.token_hex(4)}"
    down_id = f"offline_{secrets.token_hex(4)}"

    with serving_mcp(failing=True) as allowed_url, serving_mcp() as restricted_url:
        disabled = mcp_connection(allowed_url, disabled_id, [read_grant(alice.id)])
        disabled["config"]["enable"] = False
        down_url = f"http://127.0.0.1:{free_port()}/mcp"
        _save_tool_servers(
            admin,
            preserve,
            mcp_connection(allowed_url, allowed_id, [read_grant(alice.id)]),
            mcp_connection(restricted_url, restricted_id, [read_grant(admin.id)]),
            disabled,
            mcp_connection(down_url, down_id, [read_grant(alice.id)]),
        )

        with alice.client() as client:
            listed = _rpc(client, "/api/v1/mcp", "tools/list", request_id=1)
            assert listed.status_code == 200, listed.text
            tools = {tool["name"]: tool for tool in listed.json()["result"]["tools"]}
            assert tools, "standalone /api/v1/mcp returned an empty tool list"

            assert "get_current_timestamp" in tools, f"builtin time tool missing: {sorted(tools)}"
            assert "manage_note" in tools, f"builtin note tool missing: {sorted(tools)}"
            leaked_agent_tools = AGENT_TOOLS & set(tools)
            assert not leaked_agent_tools, (
                f"agent-only tools were exposed on /api/v1/mcp: {sorted(leaked_agent_tools)}"
            )

            allowed_echo = f"{allowed_id}_echo"
            allowed_capsize = f"{allowed_id}_capsize"
            restricted_echo = f"{restricted_id}_echo"
            disabled_echo = f"{disabled_id}_echo"
            assert allowed_echo in tools, f"authorized MCP tool missing: {sorted(tools)}"
            assert isinstance(tools[allowed_echo]["description"], str)
            assert isinstance(tools[allowed_echo]["inputSchema"], dict)
            assert restricted_echo not in tools, "restricted MCP connector leaked to alice"
            assert disabled_echo not in tools, "disabled MCP connector leaked to alice"

            time_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": "get_current_timestamp"},
                request_id=2,
            )
            assert time_call.status_code == 200, time_call.text
            time_result = time_call.json()["result"]
            assert time_result["isError"] is False, f"builtin timestamp failed: {time_result}"
            assert time_result["content"][0]["text"].strip(), f"empty timestamp: {time_result}"

            note_title = f"Harbour Log {uuid.uuid4().hex[:6]}"
            note_body = f"Tide marker {uuid.uuid4().hex[:8]}"
            note_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {
                    "name": "manage_note",
                    "arguments": {"method": "create", "title": note_title, "content": note_body},
                },
                request_id=3,
            )
            assert note_call.status_code == 200, note_call.text
            note_result = note_call.json()["result"]
            assert note_result["isError"] is False, f"builtin manage_note failed: {note_result}"
            alice_notes = client.get("/api/v1/notes/")
            assert alice_notes.status_code == 200, alice_notes.text
            assert any(note.get("title") == note_title for note in alice_notes.json()), (
                f"note created via /api/v1/mcp was not saved for alice: {alice_notes.json()}"
            )

            echo_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": allowed_echo, "arguments": {"text": "calm sea"}},
                request_id=4,
            )
            assert echo_call.status_code == 200, echo_call.text
            echo_result = echo_call.json()["result"]
            assert echo_result["isError"] is False, f"MCP connector call failed: {echo_result}"
            assert "calm sea" in echo_result["content"][0]["text"], echo_result

            capsize_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": allowed_capsize, "arguments": {}},
                request_id=5,
            )
            assert capsize_call.status_code == 200, capsize_call.text
            capsize_result = capsize_call.json()["result"]
            assert capsize_result["isError"] is True, (
                f"upstream MCP failure did not set isError on /api/v1/mcp: {capsize_result}"
            )
            assert CAPSIZE_ERROR in capsize_result["content"][0]["text"], capsize_result

            unknown_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": "nonexistent_tool", "arguments": {}},
                request_id=6,
            )
            assert unknown_call.json()["error"]["code"] == -32602, unknown_call.text

            restricted_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": restricted_echo, "arguments": {"text": "secret"}},
                request_id=7,
            )
            assert restricted_call.json()["error"]["code"] == -32602, (
                f"alice could invoke restricted connector: {restricted_call.text}"
            )

        with bob.client() as client:
            bob_listed = _rpc(client, "/api/v1/mcp", "tools/list", request_id=1)
            bob_tools = {tool["name"] for tool in bob_listed.json()["result"]["tools"]}
            assert allowed_echo not in bob_tools, "bob saw alice's MCP connector in tools/list"
            assert restricted_echo not in bob_tools, "bob saw admin's MCP connector in tools/list"
            bob_call = _rpc(
                client,
                "/api/v1/mcp",
                "tools/call",
                {"name": allowed_echo, "arguments": {"text": "nope"}},
                request_id=2,
            )
            assert bob_call.json()["error"]["code"] == -32602, (
                f"bob could call alice's MCP connector: {bob_call.text}"
            )
            bob_notes = client.get("/api/v1/notes/")
            assert bob_notes.status_code == 200
            assert not any(note.get("title") == note_title for note in bob_notes.json()), (
                "alice's note created via /api/v1/mcp leaked to bob"
            )


def test_single_connector_mcp_proxies_native_tools_errors_and_access(admin, make_user, preserve):
    alice, bob = make_user(), make_user()
    harbour_id = f"harbour_{secrets.token_hex(4)}"
    filtered_id = f"filtered_{secrets.token_hex(4)}"
    disabled_id = f"disabled_{secrets.token_hex(4)}"
    oauth_id = f"oauth_{secrets.token_hex(4)}"
    down_id = f"down_{secrets.token_hex(4)}"

    with serving_mcp(media=True, failing=True) as url:
        filtered = mcp_connection(url, filtered_id, [read_grant(alice.id)])
        filtered["config"]["function_name_filter_list"] = "chime"
        disabled = mcp_connection(url, disabled_id, [read_grant(alice.id)])
        disabled["config"]["enable"] = False
        oauth = mcp_connection(url, oauth_id, [read_grant(alice.id)])
        oauth["auth_type"] = "oauth_2.1"
        down_url = f"http://127.0.0.1:{free_port()}/mcp"
        _save_tool_servers(
            admin,
            preserve,
            mcp_connection(url, harbour_id, [read_grant(alice.id)]),
            filtered,
            disabled,
            oauth,
            mcp_connection(down_url, down_id, [read_grant(alice.id)]),
        )

        with alice.client() as client:
            listed = _rpc(client, f"/api/v1/mcp/{harbour_id}", "tools/list", request_id=1)
            assert listed.status_code == 200, listed.text
            names = {tool["name"] for tool in listed.json()["result"]["tools"]}
            assert names == {"echo", "capsize", "snapshot", "chime"}, (
                f"single connector did not expose native tool names: {names}"
            )
            assert not any(name.startswith(f"{harbour_id}_") for name in names), names

            called = _rpc(
                client,
                f"/api/v1/mcp/{harbour_id}",
                "tools/call",
                {"name": "echo", "arguments": {"text": "foghorn"}},
                request_id=2,
            )
            assert called.status_code == 200, called.text
            call_result = called.json()["result"]
            assert not call_result.get("isError"), f"echo call failed: {call_result}"
            assert "foghorn" in json.dumps(call_result["content"]), call_result

            failed = _rpc(
                client,
                f"/api/v1/mcp/{harbour_id}",
                "tools/call",
                {"name": "capsize", "arguments": {}},
                request_id=3,
            )
            assert failed.status_code == 200, failed.text
            failed_result = failed.json()["result"]
            assert failed_result.get("isError") is True, (
                f"upstream tool error did not propagate isError: true: {failed_result}"
            )
            assert CAPSIZE_ERROR in json.dumps(failed_result["content"]), failed_result

            unknown = _rpc(
                client,
                f"/api/v1/mcp/{harbour_id}",
                "tools/call",
                {"name": "ghost_tool", "arguments": {}},
                request_id=4,
            )
            assert unknown.json()["error"]["code"] == -32602, unknown.text

            filtered_list = _rpc(client, f"/api/v1/mcp/{filtered_id}", "tools/list", request_id=5)
            filtered_names = [tool["name"] for tool in filtered_list.json()["result"]["tools"]]
            assert filtered_names == ["chime"], f"name filter was not applied: {filtered_names}"
            filtered_blocked = _rpc(
                client,
                f"/api/v1/mcp/{filtered_id}",
                "tools/call",
                {"name": "echo", "arguments": {"text": "hidden"}},
                request_id=6,
            )
            assert filtered_blocked.json()["error"]["code"] == -32602, filtered_blocked.text

            missing = _rpc(client, "/api/v1/mcp/no_such_server", "tools/list", request_id=7)
            assert missing.json()["error"]["code"] == -32001, missing.text

            off = _rpc(client, f"/api/v1/mcp/{disabled_id}", "tools/list", request_id=8)
            assert off.json()["error"]["code"] == -32001, off.text

            unauth_oauth = _rpc(client, f"/api/v1/mcp/{oauth_id}", "tools/list", request_id=9)
            oauth_error = unauth_oauth.json()["error"]
            assert oauth_error["code"] == -32001, oauth_error
            assert "sign in" in oauth_error["message"].lower(), oauth_error

            down = _rpc(client, f"/api/v1/mcp/{down_id}", "tools/list", request_id=10)
            down_error = down.json()["error"]
            assert down_error["code"] == -32001, down_error
            assert "unavailable" in down_error["message"].lower(), down_error

        with bob.client() as client:
            denied = _rpc(client, f"/api/v1/mcp/{harbour_id}", "tools/list", request_id=1)
            assert denied.json()["error"]["code"] == -32001, (
                f"unauthorized user accessed /api/v1/mcp/{{server_id}}: {denied.text}"
            )


def test_invalid_turn_token_is_rejected_with_turn_ended_error(make_user):
    person = make_user()
    with person.client() as client:
        listed = _rpc(client, "/api/v1/mcp?turn=no-such-turn-token", "tools/list", request_id=1)
        assert listed.status_code == 200, listed.text
        listed_body = listed.json()
        assert "error" in listed_body, f"invalid turn token was not rejected: {listed_body}"
        listed_error = listed_body["error"]
        assert listed_error["code"] == -32001, listed_error
        assert listed_error["message"] == "This agent turn has ended.", listed_error

        called = _rpc(
            client,
            "/api/v1/mcp?turn=no-such-turn-token",
            "tools/call",
            {"name": "get_current_timestamp", "arguments": {}},
            request_id=2,
        )
        called_body = called.json()
        assert "error" in called_body, f"invalid turn token call was not rejected: {called_body}"
        called_error = called_body["error"]
        assert called_error["code"] == -32001, called_error
        assert called_error["message"] == "This agent turn has ended.", called_error


def test_coding_agent_calls_chat_tools_through_machine_reverse_tunnel_and_turn_expires(
    admin, make_user, preserve
):
    alice, bob = make_user(), make_user()
    selected_id = f"selected_{secrets.token_hex(4)}"
    unselected_id = f"unselected_{secrets.token_hex(4)}"
    folder_id = _create_folder(alice)
    note_title = f"Agent Tunnel Note {uuid.uuid4().hex[:6]}"
    note_body = f"Written over tunnel {uuid.uuid4().hex[:8]}"
    observed: dict = {}

    with (
        serving_mcp() as selected_url,
        serving_mcp() as unselected_url,
        _workspace_tool(admin, alice) as ws_tool_id,
        _tunnel_terminal(admin, preserve, alice, mcp_http=True) as (
            terminal,
            agents,
            bridge,
            terminal_id,
        ),
    ):
        _save_tool_servers(
            admin,
            preserve,
            mcp_connection(selected_url, selected_id, [read_grant(alice.id)]),
            mcp_connection(unselected_url, unselected_id, [read_grant(alice.id)]),
        )

        def call_tools_over_tunnel(run: AgentRun, _params: dict) -> None:
            session_new = run.requests("session/new")
            observed["session_new"] = session_new
            servers = session_new[-1].get("mcpServers") or []
            observed["mcp_servers"] = servers
            if not servers:
                run.say("No MCP servers provided")
                return
            server = servers[0]
            url = server["url"]
            headers = {h["name"]: h["value"] for h in server.get("headers") or []}
            observed["turn_token"] = parse_qs(urlsplit(url).query).get("turn", [""])[0]

            with httpx.Client(timeout=30) as tunneled:
                observed["wrong_local_token_status"] = tunneled.post(
                    url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                    headers={"Authorization": "Bearer wrong-local-token"},
                ).status_code

                observed["init"] = _rpc(
                    tunneled,
                    url,
                    "initialize",
                    {"protocolVersion": "2025-03-26", "capabilities": {}},
                    request_id=1,
                    headers=headers,
                ).json()

                listed = _rpc(tunneled, url, "tools/list", request_id=2, headers=headers).json()
                observed["listed_names"] = {
                    tool["name"] for tool in (listed.get("result") or {}).get("tools", [])
                }

                echo_resp = _rpc(
                    tunneled,
                    url,
                    "tools/call",
                    {"name": f"{selected_id}_echo", "arguments": {"text": "tunnel-beacon"}},
                    request_id=3,
                    headers=headers,
                ).json()
                observed["echo_result"] = echo_resp.get("result", echo_resp)

                badge_resp = _rpc(
                    tunneled,
                    url,
                    "tools/call",
                    {"name": "harbour_badge", "arguments": {"label": "pier-7"}},
                    request_id=4,
                    headers=headers,
                ).json()
                observed["badge_result"] = badge_resp.get("result", badge_resp)

                note_resp = _rpc(
                    tunneled,
                    url,
                    "tools/call",
                    {
                        "name": "manage_note",
                        "arguments": {
                            "method": "create",
                            "title": note_title,
                            "content": note_body,
                        },
                    },
                    request_id=5,
                    headers=headers,
                ).json()
                observed["note_result"] = note_resp.get("result", note_resp)

                large_text = "harbour-chunk-" + ("x" * (TUNNEL_CHUNK + 4096))
                large_resp = _rpc(
                    tunneled,
                    url,
                    "tools/call",
                    {"name": f"{selected_id}_echo", "arguments": {"text": large_text}},
                    request_id=6,
                    headers=headers,
                ).json()
                observed["large_expected"] = large_text
                observed["large_result"] = large_resp.get("result", large_resp)

            # While the turn is live, another user must not be able to use alice's turn token.
            with bob.client() as bob_client:
                observed["bob_turn_call"] = _rpc(
                    bob_client,
                    f"/api/v1/mcp?turn={observed['turn_token']}",
                    "tools/list",
                    request_id=1,
                ).json()

            echo_text = (observed["echo_result"].get("content") or [{}])[0].get("text", "")
            badge_text = (observed["badge_result"].get("content") or [{}])[0].get("text", "")
            run.say(f"Echo={echo_text} Badge={badge_text}")

        agents.turn = call_tools_over_tunnel
        with alice.client() as client:
            turn, reply = _ask_agent(
                client,
                terminal_id,
                "call the chat tools over MCP",
                folder_id=folder_id,
                tool_ids=[f"server:mcp:{selected_id}", ws_tool_id],
            )
            alice_notes = client.get("/api/v1/notes/")
            assert alice_notes.status_code == 200, alice_notes.text

            turn_token = observed.get("turn_token", "")
            after_direct = (
                _rpc(client, f"/api/v1/mcp?turn={turn_token}", "tools/list", request_id=99).json()
                if turn_token
                else {}
            )

        local_headers = (
            {"Authorization": f"Bearer {bridge.local_tokens[0]}"} if bridge.local_tokens else {}
        )
        with httpx.Client(timeout=30) as tunneled:
            after_tunneled = (
                _rpc(
                    tunneled,
                    f"{bridge.local_url}/api/v1/mcp?turn={turn_token}",
                    "tools/list",
                    request_id=100,
                    headers=local_headers,
                ).json()
                if turn_token and local_headers
                else {}
            )
            standalone_tunneled = (
                _rpc(
                    tunneled,
                    f"{bridge.local_url}/api/v1/mcp",
                    "tools/list",
                    request_id=101,
                    headers=local_headers,
                ).json()
                if local_headers
                else {}
            )

    assert bridge.sessions, "Open WebUI never opened /tunnel to the machine"
    tunnel_headers = bridge.sessions[0].headers
    assert tunnel_headers.get("x-user-id") == alice.id, (
        f"wrong X-User-Id on /tunnel: {tunnel_headers}"
    )
    assert tunnel_headers.get("x-chat-id") == turn.chat_id, (
        f"missing or wrong X-Chat-Id on /tunnel: {tunnel_headers}"
    )
    assert tunnel_headers.get("x-folder-id") == folder_id, (
        f"missing or wrong X-Folder-Id on /tunnel: {tunnel_headers}"
    )

    start_run = agents.starts[-1]
    assert start_run.headers.get("x-chat-id") == turn.chat_id, (
        f"missing X-Chat-Id on agent session start: {start_run.headers}"
    )
    assert start_run.headers.get("x-folder-id") == folder_id, (
        f"missing X-Folder-Id on agent session start: {start_run.headers}"
    )
    assert start_run.options.get("tunnel") == bridge.tunnel_id, start_run.options
    assert start_run.options.get("mcp_servers") == [
        {"name": "open-webui", "path": f"/api/v1/mcp?turn={turn_token}"}
    ], start_run.options

    servers = observed["mcp_servers"]
    assert len(servers) == 1, f"expected one MCP server in session/new: {servers}"
    assert servers[0]["type"] == "http"
    assert servers[0]["name"] == "open-webui"
    assert servers[0]["url"] == f"{bridge.local_url}/api/v1/mcp?turn={turn_token}"
    assert servers[0]["headers"] == [
        {"name": "Authorization", "value": f"Bearer {bridge.local_tokens[0]}"}
    ]
    assert observed["wrong_local_token_status"] == 401
    assert observed["init"]["result"]["serverInfo"]["name"] == "open-webui"

    listed_names = observed["listed_names"]
    assert f"{selected_id}_echo" in listed_names, (
        f"selected MCP tool missing: {sorted(listed_names)}"
    )
    assert "harbour_badge" in listed_names, (
        f"selected workspace tool missing: {sorted(listed_names)}"
    )
    assert f"{unselected_id}_echo" not in listed_names, (
        f"unselected MCP connector leaked into turn-scoped MCP: {sorted(listed_names)}"
    )
    assert not (AGENT_TOOLS & listed_names), (
        f"agent-only tools leaked into turn-scoped MCP: {sorted(AGENT_TOOLS & listed_names)}"
    )

    assert observed["echo_result"].get("isError") is False, observed["echo_result"]
    assert "tunnel-beacon" in observed["echo_result"]["content"][0]["text"]
    assert observed["large_result"].get("isError") is False, observed["large_result"]
    assert observed["large_expected"] in observed["large_result"]["content"][0]["text"], (
        "payload exceeding one 64 KiB tunnel chunk did not round-trip intact"
    )
    assert observed["badge_result"].get("isError") is False, observed["badge_result"]
    assert f"badge:pier-7:user:{alice.id}" in observed["badge_result"]["content"][0]["text"], (
        f"workspace tool did not run as the chat user via tunnel: {observed['badge_result']}"
    )
    assert observed["note_result"].get("isError") is False, observed["note_result"]
    assert any(note.get("title") == note_title for note in alice_notes.json()), (
        "note written by coding agent through tunnel was not stored for alice"
    )
    assert "tunnel-beacon" in reply.get("content", "")
    assert f"badge:pier-7:user:{alice.id}" in reply.get("content", "")

    assert observed["bob_turn_call"]["error"] == {
        "code": -32001,
        "message": "This agent turn has ended.",
    }, f"another user accessed alice's live turn token: {observed['bob_turn_call']}"
    assert after_direct["error"] == {
        "code": -32001,
        "message": "This agent turn has ended.",
    }, f"turn token stayed valid directly after turn ended: {after_direct}"
    assert after_tunneled["error"] == {
        "code": -32001,
        "message": "This agent turn has ended.",
    }, f"turn token stayed valid over tunnel after turn ended: {after_tunneled}"
    standalone_names = {tool["name"] for tool in standalone_tunneled["result"]["tools"]}
    assert f"{unselected_id}_echo" in standalone_names, (
        "standalone /api/v1/mcp over the open tunnel did not serve alice's connectors"
    )


def test_agent_without_http_mcp_or_machine_without_tunnel_still_runs_cleanly(
    admin, make_user, preserve
):
    person = make_user()

    with _tunnel_terminal(admin, preserve, person, mcp_http=False) as (
        _terminal,
        agents,
        bridge,
        terminal_id,
    ):
        with person.client() as client:
            _, reply = _ask_agent(client, terminal_id, "no http mcp capability")
        assert reply.get("content") == "Scripted agent heard: no http mcp capability", reply
        assert bridge.sessions, "tunnel should still open when the machine supports /tunnel"
        assert agents.starts[-1].requests("session/new")[-1]["mcpServers"] == [], (
            "agent without mcpCapabilities.http should receive an empty mcpServers list"
        )

    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as terminal:
        terminal.refuse_sessions(404, "/tunnel")
        agents = serving_agents(terminal, "opencode", mcp_http=True)
        connection = terminal.connection()
        connection["config"].update(access_grants=[read_grant(person.id)], **WITH_OPEN_WEBUI_ACCESS)
        with admin.client() as client:
            configure_terminals(client, connection)
        with person.client() as client:
            _, reply = _ask_agent(client, connection["id"], "older terminal without tunnel")
    assert reply.get("content") == "Scripted agent heard: older terminal without tunnel", reply
    assert "tunnel" not in agents.starts[-1].options, agents.starts[-1].options
    assert "mcp_servers" not in agents.starts[-1].options, agents.starts[-1].options
    assert agents.starts[-1].requests("session/new")[-1]["mcpServers"] == []


@pytest.mark.parametrize("access", [None, False], ids=["never-set", "off"])
def test_without_open_webui_access_a_coding_agent_gets_no_tunnel_and_its_turn_runs(
    admin, make_user, preserve, access
):
    person = make_user()

    with _tunnel_terminal(admin, preserve, person, open_webui_access=access) as (
        terminal,
        agents,
        _bridge,
        terminal_id,
    ):
        with person.client() as client:
            _, reply = _ask_agent(client, terminal_id, "work without open webui")
        upgrades = [entry for entry in terminal.sessions if entry.path.split("?")[0] == "/tunnel"]

    assert reply.get("content") == "Scripted agent heard: work without open webui", reply
    assert upgrades == [], (
        f"Open WebUI Access is {'off' if access is False else 'never set'}, yet the turn opened "
        f"{len(upgrades)} tunnels"
    )
    run = agents.starts[-1]
    assert "tunnel" not in run.options and "mcp_servers" not in run.options, run.options
    assert run.requests("session/new")[-1]["mcpServers"] == [], (
        "with Open WebUI Access off the agent was still handed Open WebUI's tools"
    )


def test_collaborator_in_shared_agent_chat_does_not_open_owners_tunnel(admin, make_user, preserve):
    owner, guest = make_user(), make_user()
    with _tunnel_terminal(admin, preserve, owner, mcp_http=True) as (
        _terminal,
        agents,
        bridge,
        terminal_id,
    ):
        with owner.client() as client:
            first, _ = _ask_agent(client, terminal_id, "start shared session")
        _share_for_replies(owner, first.chat_id, guest)
        with guest.client() as client:
            _, reply = _ask_agent(
                client,
                terminal_id,
                "follow up as collaborator",
                chat_id=first.chat_id,
                parent_id=first.assistant_message_id,
            )

    assert reply.get("content") == "Scripted agent heard: follow up as collaborator", reply
    owner_run, guest_run = agents.starts[0], agents.starts[-1]
    assert owner_run.options.get("tunnel") == bridge.tunnel_id
    assert owner_run.requests("session/new")[-1]["mcpServers"], "owner turn missed mcpServers"
    assert "tunnel" not in guest_run.options, (
        f"collaborator turn opened a tunnel as the machine owner: {guest_run.options}"
    )
    assert "mcp_servers" not in guest_run.options, guest_run.options
    assert guest_run.options.get("resume") == SESSION
    assert guest_run.requests("session/load")[-1]["mcpServers"] == [], (
        "collaborator turn received tunneled MCP servers acting as the owner"
    )


def test_codex_agent_receives_tunneled_mcp_server_config(admin, make_user, preserve):
    person = make_user()
    preserve(TERMINAL_SERVERS_CONFIG)
    bridge = FakeTunnelBridge()
    bridge.start_http()
    captured: dict = {}

    try:
        with serving_terminal() as terminal:
            terminal.script_sessions(bridge.serve_tunnel, "/tunnel")
            terminal.route("GET", "/agents", json_answer(catalog(agent("codex"))))
            terminal.route("GET", "/files/cwd", json_answer({"cwd": "/home/user/work"}))

            def start_codex(request: TerminalRequest):
                run_id = f"codex-{uuid.uuid4().hex[:8]}"
                captured["options"] = json.loads(request.body)

                def serve_codex(session: TerminalSession) -> None:
                    session.authenticated()
                    sequence = 0

                    def emit(payload: dict) -> None:
                        nonlocal sequence
                        sequence += 1
                        session.send(
                            json.dumps(
                                {
                                    "type": "output",
                                    "sequence": sequence,
                                    "data": json.dumps(payload) + "\n",
                                }
                            )
                        )

                    while True:
                        try:
                            frame = json.loads(session.receive(timeout=30))
                        except (SessionEnded, TimeoutError):
                            return
                        if frame.get("type") != "input":
                            continue
                        session.send(json.dumps({"type": "ack", "sequence": frame["sequence"]}))
                        message = json.loads(frame["data"])
                        method = message.get("method")
                        req_id = message.get("id")
                        params = message.get("params") or {}
                        if method == "initialize":
                            emit({"id": req_id, "result": {}})
                        elif method == "thread/start":
                            captured["thread_start"] = params
                            emit({"id": req_id, "result": {"thread": {"id": "thr-1"}}})
                        elif method == "turn/start":
                            mcp_url = (captured["thread_start"].get("config") or {}).get(
                                "mcp_servers.open-webui.url", ""
                            )
                            if mcp_url and bridge.local_tokens:
                                with httpx.Client(timeout=30) as tunneled:
                                    captured["ping"] = _rpc(
                                        tunneled,
                                        mcp_url,
                                        "ping",
                                        request_id=7,
                                        headers={
                                            "Authorization": f"Bearer {bridge.local_tokens[0]}"
                                        },
                                    ).json()
                            emit({"id": req_id, "result": {"turn": {"id": "turn-1"}}})
                            emit(
                                {
                                    "method": "item/agentMessage/delta",
                                    "params": {"turnId": "turn-1", "delta": "Codex MCP ready"},
                                }
                            )
                            emit(
                                {
                                    "method": "turn/completed",
                                    "params": {"turn": {"id": "turn-1", "status": "completed"}},
                                }
                            )

                terminal.script_sessions(serve_codex, f"/agents/sessions/{run_id}/connect")
                terminal.route(
                    "DELETE", f"/agents/sessions/{run_id}", json_answer({"status": True})
                )
                return json_answer(
                    {
                        "id": run_id,
                        "agent": "codex",
                        "cwd": "/home/user/work",
                        "running": True,
                        "protocol_version": 1,
                    }
                )

            terminal.route("POST", "/agents/codex/sessions", start_codex)
            connection = terminal.connection()
            connection["config"].update(
                access_grants=[read_grant(person.id)], **WITH_OPEN_WEBUI_ACCESS
            )
            with admin.client() as client:
                configure_terminals(client, connection)
            with person.client() as client:
                _, reply = _ask_agent(client, connection["id"], "ping mcp", provider="codex")
            bridge.close()
    finally:
        bridge.close()

    assert reply.get("content") == "Codex MCP ready", reply
    config = captured["thread_start"].get("config") or {}
    assert config.get("mcp_servers.open-webui.url", "").startswith(
        f"{bridge.local_url}/api/v1/mcp?turn="
    ), f"Codex did not receive tunneled MCP URL: {config}"
    assert config.get("mcp_servers.open-webui.bearer_token_env_var") == "OPEN_WEBUI_TOKEN", config
    assert captured["ping"] == {"jsonrpc": "2.0", "id": 7, "result": {}}, captured["ping"]


def test_tunneled_requests_respect_api_key_endpoint_restrictions(admin, make_user, preserve):
    person = make_user()
    preserve("admin_config")
    with admin.client() as client:
        current = client.get("/api/v1/auths/admin/config")
        assert current.status_code == 200, current.text
        updated = client.post(
            "/api/v1/auths/admin/config",
            json={
                **current.json(),
                "ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS": True,
                "API_KEYS_ALLOWED_ENDPOINTS": "/api/v1/notes",
            },
        )
        assert updated.status_code == 200, updated.text

    observed: dict = {}
    with _tunnel_terminal(admin, preserve, person, mcp_http=True) as (
        _terminal,
        agents,
        bridge,
        terminal_id,
    ):

        def probe_tunnel(run: AgentRun, _params: dict) -> None:
            server = run.requests("session/new")[-1]["mcpServers"][0]
            headers = {h["name"]: h["value"] for h in server["headers"]}
            with httpx.Client(timeout=30) as tunneled:
                observed["mcp_status"] = _rpc(
                    tunneled, server["url"], "ping", request_id=1, headers=headers
                ).status_code
                observed["notes_status"] = tunneled.get(
                    f"{bridge.local_url}/api/v1/notes/", headers=headers
                ).status_code
            run.say("Probed endpoint restrictions")

        agents.turn = probe_tunnel
        with person.client() as client:
            _, reply = _ask_agent(client, terminal_id, "check tunnel restrictions")

    assert reply.get("content") == "Probed endpoint restrictions", reply
    assert observed["mcp_status"] == 403, (
        f"tunneled request bypassed API key endpoint restrictions: {observed}"
    )
    assert observed["notes_status"] == 200, (
        f"allowed endpoint was blocked over the tunnel: {observed}"
    )


@pytest.mark.regression
def test_non_chat_machine_templates_reuse_one_tunnel_across_chats_while_chat_scope_isolates(
    admin, make_user, preserve
):
    person = make_user()
    second_model = "scripted-two"
    catalog_models = (
        {"id": MODEL, "name": "Scripted One"},
        {"id": second_model, "name": "Scripted Two"},
    )
    turn_checks: dict[str, dict] = {}

    with _tunnel_orchestrator(admin, preserve, person, models=catalog_models, mcp_http=True) as (
        _terminal,
        agents,
        bridge,
        connection,
    ):
        with admin.client() as client:
            shared_tpl = create_template(client, connection, scope=None)
            user_tpl = create_template(client, connection, scope="user")
            model_tpl = create_template(client, connection, scope="model")
            chat_tpl = create_template(client, connection, scope="chat")
            for template in (shared_tpl, user_tpl, model_tpl, chat_tpl):
                share_template(client, template["machine_id"], read_grant(person.id))

        def call_timestamp_over_tunnel(run: AgentRun, params: dict) -> None:
            prompt_text = [block.get("text", "") for block in params.get("prompt") or []][-1]
            session_starts = run.requests("session/new") or run.requests("session/load")
            servers = session_starts[-1].get("mcpServers") or []
            if not servers:
                turn_checks[prompt_text] = {"tunnel": run.options.get("tunnel"), "servers": []}
                run.say("No MCP servers provided")
                return
            server = servers[0]
            headers = {h["name"]: h["value"] for h in server.get("headers") or []}
            with httpx.Client(timeout=30) as tunneled:
                call_resp = _rpc(
                    tunneled,
                    server["url"],
                    "tools/call",
                    {"name": "get_current_timestamp"},
                    request_id=1,
                    headers=headers,
                ).json()
            result = call_resp.get("result") or {}
            text = (result.get("content") or [{}])[0].get("text", "")
            turn_checks[prompt_text] = {
                "tunnel": run.options.get("tunnel"),
                "is_error": result.get("isError"),
                "text": text,
            }
            run.say(f"Timestamp: {text}")

        agents.turn = call_timestamp_over_tunnel

        def run_turn(
            client: httpx.Client,
            template_machine_id: str,
            label: str,
            *,
            model: str = MODEL,
            **extra,
        ) -> tuple[ChatTurn, dict]:
            turn, reply = _ask_agent(client, template_machine_id, label, model=model, **extra)
            check = turn_checks.get(label)
            assert check is not None, f"agent turn {label!r} never recorded a tunneled MCP call"
            assert check.get("is_error") is False and check.get("text", "").strip(), (
                f"tunneled MCP call failed on {label!r}: {check}"
            )
            assert reply.get("content") == f"Timestamp: {check['text']}", (
                f"reply on {label!r} did not include tunneled tool output: {reply}"
            )
            return turn, check

        def template_sessions(template_id: str) -> list[TerminalSession]:
            return [
                session
                for session in bridge.sessions
                if session.headers.get("x-machine-template-id") == template_id
            ]

        with person.client() as client:
            shared_a, shared_check_a = run_turn(client, shared_tpl["machine_id"], "shared chat A")
            shared_b, shared_check_b = run_turn(client, shared_tpl["machine_id"], "shared chat B")

            user_a, user_check_a = run_turn(client, user_tpl["machine_id"], "user chat A")
            user_b, user_check_b = run_turn(client, user_tpl["machine_id"], "user chat B")

            model_a, model_check_a = run_turn(
                client, model_tpl["machine_id"], "model chat A", model=MODEL
            )
            model_b, model_check_b = run_turn(
                client, model_tpl["machine_id"], "model chat B", model=MODEL
            )
            model_c, model_check_c = run_turn(
                client, model_tpl["machine_id"], "model chat C", model=second_model
            )

            chat_a_id = _new_chat(client, machine_id=chat_tpl["machine_id"])
            chat_b_id = _new_chat(client, machine_id=chat_tpl["machine_id"])
            chat_a, chat_check_a = run_turn(
                client, chat_tpl["machine_id"], "chat-scoped A", chat_id=chat_a_id
            )
            chat_b, chat_check_b = run_turn(
                client, chat_tpl["machine_id"], "chat-scoped B", chat_id=chat_b_id
            )
            _, chat_check_a2 = run_turn(
                client,
                chat_tpl["machine_id"],
                "chat-scoped A follow-up",
                chat_id=chat_a.chat_id,
                parent_id=chat_a.assistant_message_id,
            )

        shared_sessions = template_sessions(shared_tpl["id"])
        user_sessions = template_sessions(user_tpl["id"])
        model_sessions = template_sessions(model_tpl["id"])
        chat_sessions = template_sessions(chat_tpl["id"])

    assert shared_a.chat_id != shared_b.chat_id
    assert len(shared_sessions) == 1, (
        f"shared template opened {len(shared_sessions)} /tunnel sessions across 2 chats"
    )
    assert shared_check_a["tunnel"] == shared_check_b["tunnel"], (
        f"shared template switched tunnels across chats: {shared_check_a} vs {shared_check_b}"
    )

    assert user_a.chat_id != user_b.chat_id
    assert len(user_sessions) == 1, (
        f"user-scoped template opened {len(user_sessions)} /tunnel sessions across 2 chats"
    )
    assert user_check_a["tunnel"] == user_check_b["tunnel"], (
        f"user-scoped template switched tunnels across chats: {user_check_a} vs {user_check_b}"
    )

    assert len({model_a.chat_id, model_b.chat_id, model_c.chat_id}) == 3
    assert len(model_sessions) == 2, (
        f"model-scoped template opened {len(model_sessions)} /tunnel sessions for 2 models "
        f"across 3 chats (expected 2)"
    )
    assert model_check_a["tunnel"] == model_check_b["tunnel"], (
        f"model-scoped template did not reuse one tunnel across chats on the same model: "
        f"{model_check_a} vs {model_check_b}"
    )
    assert model_check_c["tunnel"] != model_check_a["tunnel"], (
        f"model-scoped template reused one tunnel across two different models: "
        f"{model_check_a} vs {model_check_c}"
    )
    assert {s.headers.get("x-machine-model-id") for s in model_sessions} == {
        model_id(model_tpl["machine_id"], MODEL),
        model_id(model_tpl["machine_id"], second_model),
    }, (
        "model-scoped /tunnel headers did not carry each model id: "
        f"{[s.headers for s in model_sessions]}"
    )

    assert chat_a.chat_id != chat_b.chat_id
    assert len(chat_sessions) == 2, (
        f"chat-scoped template opened {len(chat_sessions)} /tunnel sessions across 2 chats "
        f"(expected 2)"
    )
    assert chat_check_a["tunnel"] != chat_check_b["tunnel"], (
        f"chat-scoped template reused one tunnel across two different chats: "
        f"{chat_check_a} vs {chat_check_b}"
    )
    assert chat_check_a2["tunnel"] == chat_check_a["tunnel"], (
        f"chat-scoped template opened a new tunnel on a follow-up turn in the same chat: "
        f"{chat_check_a} vs {chat_check_a2}"
    )
    assert {s.headers.get("x-machine-chat-id") for s in chat_sessions} == {
        chat_a.chat_id,
        chat_b.chat_id,
    }, (
        "chat-scoped /tunnel headers did not carry each chat id: "
        f"{[s.headers for s in chat_sessions]}"
    )
