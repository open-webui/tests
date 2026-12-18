"""Tool and tool server plumbing regressions fixed in Open WebUI 0.11.1, seen through the API.

* `b606e13da3`: `parse_docstring` matched `:param x: text` one line at a time, so only the first
  line of a multi-line parameter description reached the tool's spec, and a description that
  started on the next line was dropped.
* PR 28630 (`cd9db21c5`): each OpenAPI tool function read the `cookies` the enclosing loop bound
  last, so a bearer tool server called after a session server was sent the browser's cookies.
* PR 27757 (`fd7024f19`) and PR 27755 (`6b4131d1d`): an unreachable tool server or terminal
  server logged a full traceback per attempt, and the terminal proxy read the request body
  outside its `try`, so a client that hung up mid-body escaped the handler.
* `f1a64ccfc2` (issue 28568): the tool and terminal server lists cached in Redis were decoded
  unconditionally and rebuilt whenever the result was falsy. An absent key logged a decode
  error, and an empty cached list was taken for a miss, so every request fetched every server's
  spec again. These run on an instance of their own with a real Redis, whose MONITOR stream shows
  each rebuild as the list being written back.
* `376b1c4176` (PR 36644): an offline OpenAPI tool server leaves an empty list, and an empty list
  counted as none, so every tool list and every chat asked the server for its spec again and
  waited on it. The empty list now stands for 30 seconds, then the server is asked once; saving
  the connections asks at once. Run on the shared instance and on the Redis one.
* PR 32229 (`ee1d9255f`, issue 32213): an MCP server that failed to connect during a chat (a
  refused connection, a 401) was logged at debug level only, so at the default log level the
  chat lost its tools with nothing in the log saying why. The failure is now an error line
  naming the server, with the reason.
* Issue 34170: once an MCP server dropped the connection during a reply (a restart, say), every
  later call to it in that reply failed with "MCP client is not connected.", even after the
  server was back. The model kept retrying a server it could never reach again.
* `69c0f8e80` and `9e6a1093e` (0.14.0): connector auth auto-detection
  (`POST /api/v1/configs/connectors/auth`) probes an MCP server for RFC 9728 Protected Resource
  Metadata (`oauth_2.1` when dynamic registration is advertised, `oauth_2.1_static` otherwise),
  falling back to `bearer` on 401/403 and `none` otherwise, refusing non-admins before any probe
  and returning 502 on unreachable or non-HTTP URLs; `/api/v1/configs/connectors/catalog` and
  `/api/v1/configs/connections/catalog` return 404 in `OFFLINE_MODE=true`; and
  `/api/v1/configs/connectors` stays interchangeable with `/api/v1/configs/tool_servers`
  (including `/verify`).

Twin of unit/tools/test_tool_server_plumbing.py. The empty cached terminal list with no terminal
able to serve stays in unit/tools/test_tool_server_auth_and_terminal_cache.py: a chat on a
terminal without a url fails before the list is read.

Discriminates: passes on dev `bbfa876af`; each narrow test fails with its fix reverted (the
continuation parsing, the per-connection cookies, the connection-error arm of the spec fetch,
the proxy's connection-error arm and the body read inside the `try`, one mutation each). On dev
ef67cc3fa, with `f1a64ccfc2` reverted the empty-list and absent-key cases fail for both lists
(the empty tool list is written back, the absent key logs a decode error); the populated and
corrupt cases pass on both. The MCP failure lines pass on dev 5032e834e and are missing with
`ee1d9255f` reverted. The MCP restart test is red on dev 782f4b705 (the call after the
restart gets "MCP client is not connected.") and green with the fix 7e88a1e7a. The 0.14.0
connector auth, offline catalog and `/connectors` compatibility tests pass on dev c4588285f; in
a backend copy each fails with its guard mutated (always returning `none` and skipping OAuth
discovery fails auth detection, relaxing `get_admin_user` lets an ordinary user probe the
listener, skipping `if OFFLINE_MODE:` turns the catalog 404 into a 502 against the dead proxy,
and dropping the `/tool_servers` route returns 405 on the legacy path). The offline tool server
test passes on dev 0ef83a734 and fails there with `376b1c4176` reverted, with and without Redis
(two lists and two chats ask the server four more times). The save test passes on both, and
fails in a backend copy whose save reuses the cached list instead of asking the servers.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import socket
import threading
import time
import uuid
from urllib.parse import urlsplit

import httpx
import pytest
import redis

from harness import backends
from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import ask, send_message, wait_for_reply
from harness.instance import free_port
from harness.listener import json_answer
from harness.mcp_server import mcp_connection, serving_mcp
from harness.redis_monitor import recording
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    configure_terminals,
    read_grant,
    serving_terminal,
)

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

TOOL_SERVERS_CONFIG = ("/api/v1/configs/tool_servers", "/api/v1/configs/tool_servers")
CONNECTORS_CONFIG = ("/api/v1/configs/connectors", "/api/v1/configs/connectors")
DEAD_URL = "http://127.0.0.1:9"


# --- b606e13da3: every line of a parameter's description reaches the spec ----------------

DOCUMENTED_TOOL = '''
class Tools:
    async def search(
        self, query: str, mode: str = "fast", topic: str = "", __user__: dict = None
    ) -> str:
        """
        Search something.

        :param query: The search query.
            Keep it short.
            Quote exact phrases.
        :param mode:
            One of fast or thorough.
        :param topic: What to search about.
        :param __user__: Injected user.
            Never shown to the model.
        :return: Results.
            As text.
        """
        return "x"
'''


@pytest.fixture
def documented_tool_spec(admin):
    tool_id = f"documented_{uuid.uuid4().hex[:8]}"
    form = {"id": tool_id, "name": "Documented", "content": DOCUMENTED_TOOL, "meta": {}}
    with admin.client() as client:
        created = client.post("/api/v1/tools/create", json=form)
        assert created.status_code == 200, created.text
        yield client.get(f"/api/v1/tools/id/{tool_id}").json()["specs"][0]
        client.delete(f"/api/v1/tools/id/{tool_id}/delete")


def _description(spec: dict, parameter: str) -> str:
    return spec["parameters"]["properties"][parameter].get("description", "")


def test_a_multi_line_parameter_description_keeps_every_line(documented_tool_spec):
    assert _description(documented_tool_spec, "query") == (
        "The search query.\nKeep it short.\nQuote exact phrases."
    ), "only the first line of a multi-line :param description reached the model"


def test_a_description_that_starts_on_the_next_line_is_kept(documented_tool_spec):
    assert _description(documented_tool_spec, "mode") == "One of fast or thorough."


def test_continuation_lines_stop_at_the_next_field(documented_tool_spec):
    assert _description(documented_tool_spec, "topic") == "What to search about."
    assert "__user__" not in documented_tool_spec["parameters"]["properties"]


# --- cd9db21c5: each tool server gets its own cookies -------------------------------------

BROWSER_COOKIE = "browser-session-secret"


def _openapi(operation_id: str) -> dict:
    operation = {"operationId": operation_id, "responses": {"200": {"description": "ok"}}}
    return {
        "openapi": "3.0.0",
        "info": {"title": operation_id, "version": "1"},
        "paths": {"/lookup": {"post": operation}},
    }


@pytest.fixture
def two_tool_servers(admin, preserve, listener):
    """A bearer server, then a session server that forwards cookies, both on the listener."""
    connections = []
    for server_id, auth in (
        ("bearer-srv", {"auth_type": "bearer", "key": "server-key"}),
        ("session-srv", {"auth_type": "session", "forward_cookies": True}),
    ):
        listener.route(
            "GET", f"/{server_id}/openapi.json", json_answer(_openapi(server_id.replace("-", "_")))
        )
        listener.route("POST", f"/{server_id}/lookup", json_answer({"found": server_id}))
        connections.append(
            {
                "url": f"{listener.base_url}/{server_id}",
                "path": "openapi.json",
                "key": "",
                "config": {"enable": True},
                "info": {"id": server_id, "name": server_id},
                **auth,
            }
        )
    preserve(TOOL_SERVERS_CONFIG)
    with admin.client() as client:
        saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": connections})
        assert saved.status_code == 200, saved.text
    return listener


def _call_both_tool_servers(owner, upstream) -> None:
    upstream.queue(
        reply.tool_call("bearer_srv", {}),
        reply.tool_call("session_srv", {}),
        reply.text("both looked up"),
    )
    with owner.client() as client:
        client.cookies.set("browser_session", BROWSER_COOKIE)
        _, message = ask(
            client, "look it up twice", tool_ids=["server:bearer-srv", "server:session-srv"]
        )
    assert message["content"].endswith("both looked up"), message


def test_a_bearer_tool_server_is_not_sent_the_browser_cookies(
    make_user, upstream, two_tool_servers
):
    _call_both_tool_servers(make_user(role="admin"), upstream)

    (bearer_call,) = two_tool_servers.requests_to("/bearer-srv/lookup")
    assert BROWSER_COOKIE not in bearer_call.headers.get("Cookie", ""), (
        "the bearer tool server was sent the browser's cookies, bound for the session server "
        "configured after it (#28630)"
    )
    assert bearer_call.headers.get("Authorization") == "Bearer server-key"


def test_a_session_tool_server_still_gets_the_cookies_and_the_token(
    make_user, upstream, two_tool_servers
):
    owner = make_user(role="admin")
    _call_both_tool_servers(owner, upstream)

    (session_call,) = two_tool_servers.requests_to("/session-srv/lookup")
    assert BROWSER_COOKIE in session_call.headers.get("Cookie", "")
    assert session_call.headers.get("Authorization") == f"Bearer {owner.token}"


# --- fd7024f19 and 6b4131d1d: an unreachable server is one log line ------------------------


def _log_lines(instance, offset: int, text: str) -> list[str]:
    return [line for line in instance.log_since(offset).splitlines() if text in line]


def test_an_unreachable_tool_server_logs_one_line_and_no_traceback(instance, admin, preserve):
    preserve(TOOL_SERVERS_CONFIG)
    dead = {
        "url": DEAD_URL,
        "path": "openapi.json",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True},
        "info": {"id": "dead-srv", "name": "dead"},
    }
    offset = instance.log_size()
    with admin.client() as client:
        saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [dead]})
    assert saved.status_code == 200, saved.text

    assert len(_log_lines(instance, offset, "Could not fetch tool server spec")) == 1
    assert _log_lines(instance, offset, "Traceback") == [], (
        "a plain connection failure to a tool server logged a full traceback (#27757)"
    )


def test_a_tool_server_that_answers_an_error_still_logs_a_traceback(
    instance, admin, preserve, listener
):
    listener.route("GET", "/broken/openapi.json", json_answer({"detail": "boom"}, status=500))
    preserve(TOOL_SERVERS_CONFIG)
    broken = {
        "url": f"{listener.base_url}/broken",
        "path": "openapi.json",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True},
        "info": {"id": "broken-srv", "name": "broken"},
    }
    offset = instance.log_size()
    with admin.client() as client:
        saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [broken]})
    assert saved.status_code == 200, saved.text

    assert _log_lines(instance, offset, "Traceback"), "only connection failures lose the traceback"


@pytest.fixture
def dead_terminal(instance, admin, preserve):
    """A saved terminal connection whose server is down; returns its id."""
    preserve(TERMINAL_SERVERS_CONFIG)
    terminal_id = f"terminal-{uuid.uuid4().hex[:8]}"
    connection = {
        "id": terminal_id,
        "name": "Dead terminal",
        "enabled": True,
        "url": DEAD_URL,
        "path": "/openapi.json",
        "key": "",
        "auth_type": "none",
        "forward_cookies": False,
        "config": {"access_grants": []},
    }
    with admin.client() as client:
        configure_terminals(client, connection)
    return terminal_id


def test_an_unreachable_terminal_logs_one_line_and_no_traceback(instance, admin, dead_terminal):
    offset = instance.log_size()
    with admin.client() as client:
        proxied = client.post(f"/api/v1/machines/{dead_terminal}/api/files", json={})

    assert proxied.status_code == 502, proxied.text
    assert len(_log_lines(instance, offset, "Terminal proxy error")) == 1
    assert _log_lines(instance, offset, "Traceback") == [], (
        "a plain connection failure to a terminal server logged a full traceback (#27755)"
    )


def test_a_client_that_hangs_up_mid_body_is_handled(instance, admin, dead_terminal):
    offset = instance.log_size()
    address = urlsplit(instance.base_url)
    head = (
        f"POST /api/v1/machines/{dead_terminal}/api/files HTTP/1.1\r\n"
        f"Host: {address.netloc}\r\nAuthorization: Bearer {admin.token}\r\n"
        "Content-Type: application/json\r\nContent-Length: 4096\r\n\r\n"
    )
    with socket.create_connection((address.hostname, address.port), timeout=10) as client:
        client.sendall(head.encode() + b'{"partial": "bo')
    # nothing announces the end of an abandoned request; two seconds bound the handler
    time.sleep(2)

    assert _log_lines(instance, offset, "Traceback") == [], (
        "the proxy read the body outside its try, so a client that hung up mid-upload raised "
        "ClientDisconnect out of the handler (#27755)"
    )


def test_an_unknown_terminal_is_still_refused(admin, dead_terminal):
    with admin.client() as client:
        proxied = client.post("/api/v1/machines/no-such-terminal/api/files", json={})

    assert proxied.status_code == 404


# --- ee1d9255f: an MCP server that fails to connect in a chat is logged with the reason -----

# the reason as the traceback under the error line names it. mcp 2 carries its traffic over the
# vendored httpx2, and words a rejected handshake as an MCPError rather than echoing the 4xx.
MCP_FAILURES = {
    "refused": "httpx2.ConnectError",
    "unauthorized": "MCPError: Server returned an error response",
}


@contextlib.contextmanager
def _failing_mcp_url(failure: str):
    if failure == "refused":
        yield f"http://127.0.0.1:{free_port()}/mcp"
        return
    with serving_mcp(bearer_key=secrets.token_hex(8)) as url:
        yield url


@pytest.mark.parametrize("failure", list(MCP_FAILURES))
def test_an_mcp_server_that_fails_in_a_chat_is_logged_with_the_reason(
    instance, admin, make_user, preserve, upstream, failure
):
    person = make_user()
    server_id = f"lighthouse_{secrets.token_hex(4)}"
    preserve(TOOL_SERVERS_CONFIG)
    with _failing_mcp_url(failure) as url:
        connection = mcp_connection(url, server_id, [read_grant(person.id)])
        with admin.client() as client:
            saved = client.post(
                TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [connection]}
            )
        assert saved.status_code == 200, saved.text

        offset = instance.log_size()
        prompt = f"light the lamp {secrets.token_hex(4)}"
        upstream.queue(reply.text("answered without the tools", match=reply.answering(prompt)))
        with person.client() as client:
            _, message = ask(client, prompt, tool_ids=[f"server:mcp:{server_id}"])

    assert message["content"] == "answered without the tools", message
    log = instance.log_since(offset)
    marker = f"Failed to connect to MCP server '{server_id}'"
    error_lines = [line for line in log.splitlines() if marker in line and "ERROR" in line]
    assert error_lines, (
        f"a {failure} MCP connection in a chat left no error line at the default level "
        f"(#32213): {log}"
    )
    assert MCP_FAILURES[failure] in log[log.index(marker) :], (
        f"the error line does not say why the connection failed: {log}"
    )


# --- issue 34170: an MCP server that comes back during a reply is called again -------------


def _wait_for_chat_requests(upstream, match, count: int) -> list[dict]:
    deadline = time.monotonic() + 30
    while True:
        matched = [body for body in upstream.chat_requests() if match(body)]
        if len(matched) >= count:
            return matched
        assert time.monotonic() < deadline, f"the model was not asked {count} times"
        time.sleep(0.05)


def test_an_mcp_server_that_restarts_mid_reply_is_called_again(
    admin, make_user, preserve, upstream
):
    person = make_user()
    server_id = f"beacon_{secrets.token_hex(4)}"
    echo = f"{server_id}_echo"
    port = free_port()
    stopped, restarted = threading.Event(), threading.Event()
    preserve(TOOL_SERVERS_CONFIG)
    prompt = f"light the beacon {secrets.token_hex(4)}"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call(echo, {"text": "lit"}, call_id="call_1", match=answering),
        reply.tool_call(
            echo, {"text": "while down"}, call_id="call_2", hold=stopped, match=answering
        ),
        reply.tool_call(
            echo, {"text": "lit again"}, call_id="call_3", hold=restarted, match=answering
        ),
        reply.text("the beacon is lit", match=answering),
    )
    try:
        with serving_mcp(port=port) as url:
            connection = mcp_connection(url, server_id, [read_grant(person.id)])
            with admin.client() as client:
                saved = client.post(
                    TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [connection]}
                )
            assert saved.status_code == 200, saved.text
            with person.client() as client:
                turn = send_message(client, prompt, tool_ids=[f"server:mcp:{server_id}"])
            _wait_for_chat_requests(upstream, answering, 2)
        stopped.set()
        _wait_for_chat_requests(upstream, answering, 3)
        with serving_mcp(port=port):
            restarted.set()
            with person.client() as client:
                message = wait_for_reply(client, turn)
    finally:
        stopped.set()
        restarted.set()

    assert message["content"] == "the beacon is lit", message
    matched = [body for body in upstream.chat_requests() if answering(body)]
    results = {
        entry["tool_call_id"]: entry["content"]
        for entry in reply.conversation(matched[-1])
        if entry["role"] == "tool"
    }
    assert results["call_1"] == "lit", results
    assert results["call_3"] == "lit again", (
        f"the call after the MCP server came back did not reach it (#34170): {results}"
    )


# --- f1a64ccfc2: an empty cache is a hit, an absent one is no error ------------------------

TOOL_CACHE_KEY = "open-webui:tool_servers"
TERMINAL_CACHE_KEY = "open-webui:machines"
SAVED_SERVERS = {TOOL_CACHE_KEY: 0, TERMINAL_CACHE_KEY: 1}
DECODE_ERRORS = {
    TOOL_CACHE_KEY: "Error fetching tool_servers from Redis",
    TERMINAL_CACHE_KEY: "Error fetching machines from Redis",
}


@pytest.fixture(scope="module")
def redis_url():
    with backends.redis_server() as url:
        yield url


@pytest.fixture(scope="module")
def cached_instance(instance_with, redis_url):
    return instance_with({"REDIS_URL": redis_url})


@pytest.fixture
def cache(cached_instance, redis_url, preserve):
    """The instance's Redis, with no tool server and one terminal saved; yields (store, id)."""
    preserve(TOOL_SERVERS_CONFIG, TERMINAL_SERVERS_CONFIG, on=cached_instance)
    with serving_terminal() as terminal:
        terminal.route("GET", "/openapi.json", json_answer(_openapi("run_command")))
        connection = terminal.connection()
        with cached_instance.client() as client:
            saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": []})
            assert saved.status_code == 200, saved.text
            configure_terminals(client, connection)
        with redis.Redis.from_url(redis_url, decode_responses=True) as store:
            yield store, connection["id"]


def list_tools(instance) -> list[str]:
    with instance.client() as client:
        listed = client.get("/api/v1/tools/")
    assert listed.status_code == 200, listed.text
    return [tool["id"] for tool in listed.json()]


def chat_on_terminal(instance, terminal_id: str) -> None:
    instance.upstream.queue(reply.text("files listed"))
    with admin_of(instance).client() as client:
        _, message = ask(client, "list my files", machine_id=terminal_id)
    assert message["content"] == "files listed", f"the chat on the terminal failed: {message}"


def load(instance, redis_url, key: str, terminal_id: str) -> tuple[int, list[str]]:
    """Read the list behind `key` the way a request does; (times it was written back, errors)."""
    offset = instance.log_size()
    with recording(redis_url) as commands:
        if key == TOOL_CACHE_KEY:
            list_tools(instance)
        else:
            chat_on_terminal(instance, terminal_id)
    return len(commands.sent("SET", key)), _log_lines(instance, offset, DECODE_ERRORS[key])


@pytest.mark.slow
def test_an_empty_cached_tool_list_is_not_rebuilt(cached_instance, redis_url, cache):
    store, terminal_id = cache
    store.set(TOOL_CACHE_KEY, "[]")

    rebuilds, _ = load(cached_instance, redis_url, TOOL_CACHE_KEY, terminal_id)

    assert rebuilds == 0, "an empty tool server list was taken for a miss and rebuilt (#28568)"
    assert store.get(TOOL_CACHE_KEY) == "[]"


@pytest.mark.slow
@pytest.mark.parametrize("key", [TOOL_CACHE_KEY, TERMINAL_CACHE_KEY], ids=["tools", "terminals"])
def test_an_absent_cache_key_is_rebuilt_without_an_error(cached_instance, redis_url, cache, key):
    store, terminal_id = cache
    store.delete(key)

    rebuilds, errors = load(cached_instance, redis_url, key, terminal_id)

    assert rebuilds == 1
    assert errors == [], f"an absent {key} key logged a decode error (#28568): {errors}"
    assert len(json.loads(store.get(key))) == SAVED_SERVERS[key]


@pytest.mark.slow
@pytest.mark.parametrize("key", [TOOL_CACHE_KEY, TERMINAL_CACHE_KEY], ids=["tools", "terminals"])
def test_a_corrupt_cache_is_logged_and_rebuilt(cached_instance, redis_url, cache, key):
    """For the tool server list: open-webui/open-webui#36672."""
    store, terminal_id = cache
    store.set(key, "{not json")

    rebuilds, errors = load(cached_instance, redis_url, key, terminal_id)

    assert rebuilds == 1
    assert errors, "a broken cache value is worth an error line"
    assert len(json.loads(store.get(key))) == SAVED_SERVERS[key]


@pytest.mark.slow
def test_a_cached_tool_server_is_listed_without_fetching_its_spec(
    cached_instance, redis_url, cache, listener
):
    store, terminal_id = cache
    listener.route("GET", "/cached-srv/openapi.json", json_answer(_openapi("cached_lookup")))
    connection = {
        "url": f"{listener.base_url}/cached-srv",
        "path": "openapi.json",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True},
        "info": {"id": "cached-srv", "name": "Cached"},
    }
    with cached_instance.client() as client:
        saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
    assert saved.status_code == 200, saved.text
    cached = json.loads(store.get(TOOL_CACHE_KEY))
    assert [server["id"] for server in cached] == ["cached-srv"]
    fetches_before = len(listener.requests_to("/cached-srv/openapi.json"))

    rebuilds, _ = load(cached_instance, redis_url, TOOL_CACHE_KEY, terminal_id)

    assert "server:cached-srv" in list_tools(cached_instance)
    assert rebuilds == 0
    assert len(listener.requests_to("/cached-srv/openapi.json")) == fetches_before


# --- 376b1c4176: an offline tool server is tried again after 30 seconds, not on every request --

RETRY_COOLDOWN = 30
SERVER_DOWN = json_answer({"detail": "the tool server is down"}, status=503)


@pytest.fixture(
    params=["without Redis", pytest.param("with Redis", marks=pytest.mark.slow)],
)
def tool_server_host(request, preserve):
    """The shared instance, or the one on Redis, with its tool servers restored afterwards."""
    if request.param == "with Redis":
        host = request.getfixturevalue("cached_instance")
        preserve(TOOL_SERVERS_CONFIG, on=host)
    else:
        host = request.getfixturevalue("instance")
        preserve(TOOL_SERVERS_CONFIG)
    return host


def _offline_tool_server(listener) -> tuple[dict, threading.Event]:
    """A tool server whose spec answers 503 until the returned event is set."""
    server_id = f"offline-{uuid.uuid4().hex[:6]}"
    online = threading.Event()
    spec = json_answer(_openapi(server_id.replace("-", "_")))
    listener.route(
        "GET",
        f"/{server_id}/openapi.json",
        lambda _request: spec if online.is_set() else SERVER_DOWN,
    )
    listener.route("POST", f"/{server_id}/lookup", json_answer({"found": "the lighthouse"}))
    connection = {
        "url": f"{listener.base_url}/{server_id}",
        "path": "openapi.json",
        "type": "openapi",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True},
        "info": {"id": server_id, "name": "Offline"},
    }
    return connection, online


def _save_tool_server(host, connection: dict) -> None:
    with host.client() as client:
        saved = client.post(TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
    assert saved.status_code == 200, saved.text


def _ask_with_tool_server(host, server_id: str, prompt: str) -> str:
    with admin_of(host).client() as client:
        _, message = ask(client, prompt, tool_ids=[f"server:{server_id}"])
    return message["content"]


@pytest.mark.slow
def test_an_offline_tool_server_is_tried_again_after_30_seconds_not_on_every_request(
    tool_server_host, listener
):
    host = tool_server_host
    connection, online = _offline_tool_server(listener)
    server_id = connection["info"]["id"]
    spec_path = f"/{server_id}/openapi.json"
    _save_tool_server(host, connection)
    saved_at = time.monotonic()
    tried = len(listener.requests_to(spec_path))
    assert tried >= 1, "saving the tool server never asked it for its spec"

    for _ in range(2):
        assert f"server:{server_id}" not in list_tools(host)
    for turn in range(2):
        prompt = f"find the lighthouse {turn} {server_id}"
        host.upstream.queue(reply.text("answered without it", match=reply.answering(prompt)))
        answered = _ask_with_tool_server(host, server_id, prompt)
        assert answered == "answered without it", answered
    assert time.monotonic() - saved_at < RETRY_COOLDOWN, "the requests outlasted the cooldown"
    retried = len(listener.requests_to(spec_path)) - tried
    assert retried == 0, (
        f"two tool lists and two chats asked the offline tool server {retried} more times, so "
        "every request waits on a server that is down"
    )

    online.set()
    while f"server:{server_id}" not in list_tools(host):
        assert time.monotonic() - saved_at < RETRY_COOLDOWN + 10, (
            "the tool server was still missing from the tools 40 seconds after it went offline, "
            "though it is back"
        )
        time.sleep(1)
    retried = len(listener.requests_to(spec_path)) - tried
    assert retried == 1, (
        f"polling the tools every second until the tool server showed again asked it {retried} "
        "times for its spec; once, after the 30 seconds, is enough"
    )
    prompt = f"find the lighthouse again {server_id}"
    answering = reply.answering(prompt)
    host.upstream.queue(
        reply.tool_call(server_id.replace("-", "_"), {}, match=answering),
        reply.text("found it", match=answering),
    )
    found = _ask_with_tool_server(host, server_id, prompt)
    assert found.endswith("found it"), found
    assert listener.requests_to(f"/{server_id}/lookup"), "the chat never called the tool server"


def test_saving_an_offline_tool_server_again_tries_it_at_once(tool_server_host, listener):
    host = tool_server_host
    connection, online = _offline_tool_server(listener)
    server_id = connection["info"]["id"]
    _save_tool_server(host, connection)
    assert f"server:{server_id}" not in list_tools(host)

    online.set()
    _save_tool_server(host, connection)

    assert f"server:{server_id}" in list_tools(host), (
        "saving the tool server once it was back did not try it again, so the admin waits out "
        "the 30 seconds"
    )


# --- 69c0f8e80 and 9e6a1093e: connector auth auto-detection, offline catalog and /connectors --


def _oauth_as_metadata(issuer: str, *, with_registration: bool) -> dict:
    metadata = {
        "issuer": issuer,
        "authorization_endpoint": f"{issuer}/authorize",
        "token_endpoint": f"{issuer}/token",
    }
    if with_registration:
        metadata["registration_endpoint"] = f"{issuer}/register"
    return metadata


def test_connector_auth_detects_oauth_bearer_and_open_servers(admin, listener):
    # OAuth 2.1 with dynamic client registration advertised through WWW-Authenticate
    dyn_prm = f"{listener.base_url}/oauth-dyn/prm"
    dyn_as = f"{listener.base_url}/oauth-dyn-as"
    listener.route(
        "POST",
        "/oauth-dyn/mcp",
        (
            401,
            {
                "Content-Type": "application/json",
                "WWW-Authenticate": f'Bearer resource_metadata="{dyn_prm}"',
            },
            b'{"error": "unauthorized"}',
        ),
    )
    listener.route(
        "GET",
        "/oauth-dyn/prm",
        json_answer(
            {"resource": f"{listener.base_url}/oauth-dyn/mcp", "authorization_servers": [dyn_as]}
        ),
    )
    listener.route(
        "GET",
        "/.well-known/oauth-authorization-server/oauth-dyn-as",
        json_answer(_oauth_as_metadata(dyn_as, with_registration=True)),
    )

    # OAuth 2.1 static discovered via RFC 9728 well-known URI even when initialize answers 200
    static_as = f"{listener.base_url}/oauth-static-as"
    listener.route(
        "POST", "/oauth-static/mcp", json_answer({"jsonrpc": "2.0", "id": 1, "result": {}})
    )
    listener.route(
        "GET",
        "/.well-known/oauth-protected-resource/oauth-static/mcp",
        json_answer(
            {
                "resource": f"{listener.base_url}/oauth-static/mcp",
                "authorization_servers": [static_as],
            }
        ),
    )
    listener.route(
        "GET",
        "/.well-known/oauth-authorization-server/oauth-static-as",
        json_answer(_oauth_as_metadata(static_as, with_registration=False)),
    )

    # Bearer-protected servers refusing anonymous initialize with 401 or 403 and no OAuth metadata
    listener.route("POST", "/bearer-401/mcp", json_answer({"detail": "unauthorized"}, status=401))
    listener.route("POST", "/bearer-403/mcp", json_answer({"detail": "forbidden"}, status=403))

    # Open server accepting anonymous initialize with no OAuth metadata
    listener.route("POST", "/open/mcp", json_answer({"jsonrpc": "2.0", "id": 1, "result": {}}))

    cases = [
        ("/oauth-dyn/mcp", "oauth_2.1"),
        ("/oauth-static/mcp", "oauth_2.1_static"),
        ("/bearer-401/mcp", "bearer"),
        ("/bearer-403/mcp", "bearer"),
        ("/open/mcp", "none"),
    ]
    with admin.client() as client:
        for path, expected_auth in cases:
            detected = client.post(
                "/api/v1/configs/connectors/auth", json={"url": f"{listener.base_url}{path}"}
            )
            assert detected.status_code == 200, (
                f"auth detection for {path} failed ({detected.status_code}): {detected.text}"
            )
            assert detected.json() == {"auth_type": expected_auth}, (
                f"expected auth_type {expected_auth!r} for {path}, got {detected.json()}"
            )

    open_probes = listener.requests_to("/open/mcp")
    assert open_probes, "auth detection never probed the open server"
    assert open_probes[-1].json()["method"] == "initialize", open_probes[-1].body


def test_connector_auth_refuses_non_admins_and_unreachable_or_non_http_urls(
    instance, admin, make_user, listener
):
    listener.route("POST", "/private/mcp", json_answer({"ok": True}))
    broken_prm = f"{listener.base_url}/broken-oauth/prm"
    listener.route(
        "POST",
        "/broken-oauth/mcp",
        (
            401,
            {
                "Content-Type": "application/json",
                "WWW-Authenticate": f'Bearer resource_metadata="{broken_prm}"',
            },
            b"{}",
        ),
    )
    listener.route(
        "GET",
        "/broken-oauth/prm",
        json_answer({"authorization_servers": [f"{listener.base_url}/missing-as"]}),
    )

    # Non-admin and unauthenticated callers are blocked before any outbound probe runs.
    person = make_user()
    with person.client() as user_client:
        as_user = user_client.post(
            "/api/v1/configs/connectors/auth", json={"url": f"{listener.base_url}/private/mcp"}
        )
    assert as_user.status_code in (401, 403), (
        f"an ordinary account reached connector auth detection: "
        f"{as_user.status_code} {as_user.text}"
    )

    with httpx.Client(base_url=instance.base_url, timeout=30.0) as anon_client:
        as_anon = anon_client.post(
            "/api/v1/configs/connectors/auth", json={"url": f"{listener.base_url}/private/mcp"}
        )
    assert as_anon.status_code in (401, 403), (
        f"an unauthenticated caller reached connector auth detection: {as_anon.status_code}"
    )
    assert listener.requests_to("/private/mcp") == [], (
        "connector auth detection contacted the target URL for a non-admin caller"
    )

    bad_urls = [
        DEAD_URL,
        "file:///etc/passwd",
        "ftp://127.0.0.1:21/mcp",
        f"{listener.base_url}/broken-oauth/mcp",
    ]
    with admin.client() as client:
        for url in bad_urls:
            refused = client.post("/api/v1/configs/connectors/auth", json={"url": url})
            assert refused.status_code == 502, (
                f"expected 502 for {url}, got {refused.status_code}: {refused.text}"
            )


@pytest.mark.slow
def test_connector_catalog_returns_404_in_offline_mode(instance_with):
    # Dead HTTPS_PROXY ensures a broken offline check fails locally without touching the internet.
    offline = instance_with({"OFFLINE_MODE": "true", "HTTPS_PROXY": DEAD_URL})
    person = create_user(offline)

    with offline.client() as admin_client:
        config = admin_client.get("/api/config")
        assert config.status_code == 200, config.text
        assert config.json()["features"]["offline_mode"] is True, config.json()["features"]

        for path in ("/api/v1/configs/connectors/catalog", "/api/v1/configs/connections/catalog"):
            catalog = admin_client.get(path)
            assert catalog.status_code == 404, (
                f"{path} did not return 404 in OFFLINE_MODE: {catalog.status_code} {catalog.text}"
            )
            assert "offline" in catalog.json().get("detail", "").lower(), catalog.text

    with person.client() as user_client:
        for path in ("/api/v1/configs/connectors/catalog", "/api/v1/configs/connections/catalog"):
            as_user = user_client.get(path)
            assert as_user.status_code in (401, 403), (
                f"an ordinary account reached {path}: {as_user.status_code} {as_user.text}"
            )


def _openapi_connection(listener, server_id: str, name: str) -> dict:
    listener.route(
        "GET", f"/{server_id}/openapi.json", json_answer(_openapi(server_id.replace("-", "_")))
    )
    return {
        "url": f"{listener.base_url}/{server_id}",
        "path": "openapi.json",
        "type": "openapi",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True},
        "info": {"id": server_id, "name": name},
    }


def test_connectors_and_tool_servers_endpoints_stay_interchangeable(
    instance, admin, make_user, preserve, listener
):
    preserve(CONNECTORS_CONFIG)
    tag = uuid.uuid4().hex[:6]
    first_id = f"compat-a-{tag}"
    second_id = f"compat-b-{tag}"
    first = _openapi_connection(listener, first_id, "Compat A")
    second = _openapi_connection(listener, second_id, "Compat B")

    with admin.client() as client:
        saved_new = client.post(CONNECTORS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [first]})
        assert saved_new.status_code == 200, saved_new.text

        from_connectors = client.get(CONNECTORS_CONFIG[0])
        from_tool_servers = client.get(TOOL_SERVERS_CONFIG[0])
        assert from_connectors.status_code == 200, from_connectors.text
        assert from_tool_servers.status_code == 200, from_tool_servers.text
        assert from_connectors.json() == from_tool_servers.json(), (
            f"/connectors and /tool_servers disagreed after saving via /connectors: "
            f"{from_connectors.json()} vs {from_tool_servers.json()}"
        )
        assert [c["info"]["id"] for c in from_tool_servers.json()["TOOL_SERVER_CONNECTIONS"]] == [
            first_id
        ]
        assert f"server:{first_id}" in list_tools(instance)

        saved_legacy = client.post(
            TOOL_SERVERS_CONFIG[1], json={"TOOL_SERVER_CONNECTIONS": [second]}
        )
        assert saved_legacy.status_code == 200, saved_legacy.text

        from_connectors = client.get(CONNECTORS_CONFIG[0])
        from_tool_servers = client.get(TOOL_SERVERS_CONFIG[0])
        assert from_connectors.status_code == 200, from_connectors.text
        assert from_tool_servers.status_code == 200, from_tool_servers.text
        assert from_connectors.json() == from_tool_servers.json(), (
            f"/connectors and /tool_servers disagreed after saving via /tool_servers: "
            f"{from_connectors.json()} vs {from_tool_servers.json()}"
        )
        assert [c["info"]["id"] for c in from_connectors.json()["TOOL_SERVER_CONNECTIONS"]] == [
            second_id
        ]
        listed = list_tools(instance)
        assert f"server:{second_id}" in listed, listed
        assert f"server:{first_id}" not in listed, listed

        verified_new = client.post("/api/v1/configs/connectors/verify", json=second)
        verified_legacy = client.post("/api/v1/configs/tool_servers/verify", json=second)
        assert verified_new.status_code == 200, verified_new.text
        assert verified_legacy.status_code == 200, verified_legacy.text
        assert verified_new.json() == verified_legacy.json(), (
            f"/connectors/verify and /tool_servers/verify disagreed: "
            f"{verified_new.json()} vs {verified_legacy.json()}"
        )
        assert verified_new.json()["info"]["title"] == second_id.replace("-", "_")

    with make_user().client() as user_client:
        for method, path, payload in (
            ("GET", "/api/v1/configs/connectors", None),
            ("POST", "/api/v1/configs/connectors", {"TOOL_SERVER_CONNECTIONS": []}),
            ("POST", "/api/v1/configs/connectors/verify", second),
        ):
            refused = user_client.request(method, path, json=payload)
            assert refused.status_code in (401, 403), (
                f"an ordinary account reached {method} {path}: {refused.status_code} {refused.text}"
            )
