"""Journey: the terminal settings an operator can only give in the environment.

Three of them. `MACHINE_CONNECTIONS` names the terminal connections of a new instance,
which are connected (and their tool lists fetched) while it boots. `MACHINE_PROXY_HEADERS`
adds response headers to every answer of the terminal proxy, ahead of the terminal's own. Since
dev eb31f5ced1 Open WebUI sends a sandbox policy of its own with every answer, beside the admin's.
`AIOHTTP_CLIENT_TIMEOUT_MACHINE` is how long a chat waits for its terminal: unset it takes
`AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER_DATA`, a value that is no number means 60 seconds, empty
and `0` mean no limit. Past the limit the message fails with
"Machine '<name>' timed out. It may still be starting. Please try again."

The instances that test the terminal timeout are booted with
`AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER_DATA=1`, so a terminal timeout that falls back to it shows
after one second. The boot fetches the tool lists within that same limit, and a busy CI runner
stalls a booting instance for about a second, so the instance whose boot is checked keeps the
default limit. The terminal is the fake one, whose skill list, the first thing a chat turn asks
it for, a test can hold.

`test_a_header_the_admin_names_in_another_case_than_the_terminal_still_wins` was red on dev
c15f28649 and on v0.13.3 (open-webui/open-webui#34092): a header of `MACHINE_PROXY_HEADERS`
whose name is written in another case than the terminal's was sent beside the terminal's own,
where the docs say the admin's takes precedence. It passes on dev 485103cde (fixed in edecad351).

Discriminates: every other test passes on dev c15f28649, the header test on dev a76bef5a3 (on
0d6473ef8, before eb31f5ced1, the sandbox policy is missing), all of them on dev d695b4f281. In
backend copies of them, one edit each (the start-up call, the raising fetch and the 60-second
default proven again on d695b4f281):
* `terminal_server.connections` defaulting to an empty list: the first-boot test and every
  test that uses the named terminal fail;
* the start-up call of `set_machines` dropped: the first-boot test and the test with
  a terminal that is down fail (no tool list was fetched while booting);
* `MACHINE_PROXY_HEADERS` no longer merged into the answer: the three cases of the header
  test fail, and the test of the other case on its first check;
* Open WebUI's sandbox policy added before `MACHINE_PROXY_HEADERS` is merged: the three cases
  of the header test fail (the admin's policy replaces it);
* the fallback around its JSON parsing dropped: the instance with unreadable headers does not
  boot;
* a failed tool list raising out of the fetch (`return_exceptions=False`): the first-boot test
  and the test with a terminal that is down fail (the working terminal's chat gets no tools);
* `AIOHTTP_CLIENT_TIMEOUT_MACHINE` defaulting to 60 without the tool server value: the
  one-second test fails (the message is still waiting when the test gives up on it);
* a non-number falling back to the tool server value in place of 60, and no limit at all for
  it: the non-number half of the three-second test, then of the minute test, fails;
* empty read as unset, and empty or `0` read as 60: the empty half of the three-second test,
  then the empty and `0` halves of the minute test, fail.
"""

from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator

import pytest

from harness import upstream as reply
from harness.backends import wait_until
from harness.chat import ask
from harness.instance import LaunchedInstance
from harness.listener import json_answer
from harness.terminal_server import FakeTerminalServer, serving_terminal

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

DEAD_URL = "http://127.0.0.1:9"
TOOL_SERVER_TIMEOUT = {"AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER_DATA": "1"}
ADMIN_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
# Open WebUI's own policy on every answer of a machine, beside the admin's (dev eb31f5ced1)
OPEN_WEBUI_SANDBOX = "sandbox allow-scripts allow-downloads allow-forms"
# named in lower case, see open-webui/open-webui#34092 in the module docstring
LOWER_CASE_HEADER = {"x-harbour-zone": "admin"}
STILL_STARTING = "timed out. It may still be starting. Please try again."
SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {"operationId": "run_command", "responses": {"200": {"description": "ok"}}}
        }
    },
}


@dataclass
class HeldTerminal:
    """The fake terminal; while `held` is set its skill list waits for `release`."""

    server: FakeTerminalServer
    held: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)

    def skills(self, _request):
        if self.held.is_set():
            self.release.wait(120)
        return json_answer([])

    def connection(self, name: str, **fields) -> dict:
        return {
            "id": f"terminal-{uuid.uuid4().hex[:8]}",
            "name": name,
            "enabled": True,
            "url": self.server.base_url,
            "path": "/openapi.json",
            "key": "",
            "auth_type": "none",
            **fields,
        }


@pytest.fixture(scope="module")
def terminal() -> Iterator[HeldTerminal]:
    with serving_terminal() as server:
        held = HeldTerminal(server)
        server.route("GET", "/openapi.json", json_answer(SPEC))
        server.route("GET", "/skills", held.skills)
        server.route("GET", "/files/cwd", json_answer({"cwd": "/home/user", "home": "/home/user"}))
        server.route(
            "GET",
            "/files/list",
            (
                200,
                {
                    "Content-Type": "application/json",
                    "X-Frame-Options": "SAMEORIGIN",
                    "Cache-Control": "max-age=60",
                },
                b'{"entries": []}',
            ),
        )
        server.route(
            "GET",
            "/files/download",
            (
                200,
                {"Content-Type": "application/octet-stream", "X-Frame-Options": "SAMEORIGIN"},
                b"archive",
            ),
        )
        server.route(
            "GET",
            "/files/zone",
            (200, {"Content-Type": "application/json", "X-Harbour-Zone": "terminal"}, b"{}"),
        )
        yield held


@pytest.fixture(autouse=True)
def _answering_again(terminal) -> Iterator[None]:
    terminal.release.clear()
    yield
    terminal.held.clear()
    terminal.release.set()


@dataclass
class Booted:
    instance: LaunchedInstance
    connections: list[dict]
    # the tool list fetches the terminal got before the instance was asked anything
    fetched_while_booting: int | None = None

    @property
    def terminal_id(self) -> str:
        return self.connections[-1]["id"]


def _boot(instance_with, connections: list[dict], **env) -> Booted:
    launched = instance_with({"MACHINE_CONNECTIONS": json.dumps(connections), **env})
    return Booted(launched, connections)


@pytest.fixture(scope="module")
def configured(instance_with, terminal) -> Booted:
    """An instance whose environment names a terminal that is down, the terminal and the
    admin's headers, with the default time limit for tool lists."""
    down = terminal.connection("Down terminal", url=DEAD_URL)
    working = terminal.connection("Harbour terminal")
    headers = {**ADMIN_HEADERS, **LOWER_CASE_HEADER}
    fetched_before = len(terminal.server.requests_to("/openapi.json"))
    booted = _boot(instance_with, [down, working], MACHINE_PROXY_HEADERS=json.dumps(headers))

    def fetched() -> int:
        return len(terminal.server.requests_to("/openapi.json")) - fetched_before

    # the boot fetches the tool lists in the background, so it can land after the instance is up
    wait_until(lambda: fetched() > 0, timeout=30)
    booted.fetched_while_booting = fetched()
    return booted


@pytest.fixture(scope="module")
def falling_back(instance_with, terminal) -> Booted:
    """An instance that gives a terminal no time limit of its own."""
    return _boot(instance_with, [terminal.connection("Harbour terminal")], **TOOL_SERVER_TIMEOUT)


@pytest.fixture(scope="module")
def misconfigured(instance_with, terminal) -> Booted:
    """An instance with unreadable headers and a terminal timeout that is no number."""
    return _boot(
        instance_with,
        [terminal.connection("Working terminal")],
        MACHINE_PROXY_HEADERS='{"X-Frame-Options": "DENY"',
        AIOHTTP_CLIENT_TIMEOUT_MACHINE="sixty",
        **TOOL_SERVER_TIMEOUT,
    )


@pytest.fixture(scope="module")
def unlimited(instance_with, terminal) -> dict[str, Booted]:
    """Two instances that give a terminal no time limit: by an empty value and by `0`."""
    return {
        value: _boot(
            instance_with,
            [terminal.connection("Patient terminal")],
            AIOHTTP_CLIENT_TIMEOUT_MACHINE=value,
            **TOOL_SERVER_TIMEOUT,
        )
        for value in ("", "0")
    }


@dataclass
class Asked:
    message: dict
    # what the provider was sent for the message
    requests: list[dict]

    @property
    def error(self) -> str | None:
        return (self.message.get("error") or {}).get("content")

    @property
    def offered(self) -> list[str]:
        tools = self.requests[0].get("tools", []) if self.requests else []
        return [tool["function"]["name"] for tool in tools]


def _ask_with_terminal(booted: Booted, timeout: float = 60.0) -> Asked:
    """The admin sends a message with the instance's terminal picked."""
    prompt = f"where am I {uuid.uuid4().hex[:8]}"
    provider = booted.instance.upstream
    provider.queue(reply.text("In your home folder.", match=reply.answering(prompt)))
    with booted.instance.client() as client:
        _, message = ask(client, prompt, timeout=timeout, machine_id=booted.terminal_id)
    requests = [body for body in provider.chat_requests() if reply.answering(prompt)(body)]
    return Asked(message, requests)


def _menu(booted: Booted) -> dict[str, str]:
    with booted.instance.client() as client:
        listed = client.get("/api/v1/machines/")
    assert listed.status_code == 200, listed.text
    return {entry["id"]: entry["name"] for entry in listed.json()}


def test_a_terminal_named_in_the_environment_is_connected_from_the_first_boot(configured):
    down, connection = configured.connections
    with configured.instance.client() as client:
        saved = client.get("/api/v1/configs/machines")
        features = client.get("/api/config").json()["features"]
        folder = client.get(f"/api/v1/machines/{connection['id']}/files/cwd")
    asked = _ask_with_terminal(configured)

    assert saved.status_code == 200, saved.text
    assert saved.json() == {"MACHINE_CONNECTIONS": [down, connection]}, (
        f"Admin Settings do not show the connections of the environment: {saved.text}"
    )
    assert _menu(configured) == {down["id"]: "Down terminal", connection["id"]: "Harbour terminal"}
    assert features["enable_machines"] is True, features
    assert folder.status_code == 200, f"the terminal was not reached: {folder.text}"
    assert configured.fetched_while_booting == 1, (
        f"the terminal's tool list was fetched {configured.fetched_while_booting} times while "
        "the instance booted"
    )
    assert asked.error is None and "run_command" in asked.offered, (
        f"a chat on the terminal of the environment was offered {asked.offered}: {asked.message}"
    )


@pytest.mark.parametrize(
    "path, kept",
    [
        ("files/list", {"content-type": "application/json", "cache-control": "max-age=60"}),
        ("files/download", {"content-type": "application/octet-stream"}),
        ("files/missing", {}),
    ],
    ids=["buffered", "streamed", "not found"],
)
def test_the_admins_headers_are_on_every_answer_of_the_terminal_and_win_over_its_own(
    configured, path, kept
):
    with configured.instance.client() as client:
        answered = client.get(f"/api/v1/machines/{configured.terminal_id}/{path}")
        own_route = client.get("/api/v1/machines/")

    expected = {name.lower(): [value] for name, value in ADMIN_HEADERS.items()}
    expected["content-security-policy"].append(OPEN_WEBUI_SANDBOX)
    # a browser enforces every policy it gets, whatever their order
    sent = {name: sorted(answered.headers.get_list(name)) for name in expected}
    assert sent == {name: sorted(values) for name, values in expected.items()}, (
        f"the answer of {path} ({answered.status_code}) carries {sent}; the admin set "
        f"{ADMIN_HEADERS}, Open WebUI adds {OPEN_WEBUI_SANDBOX!r} and the terminal sent "
        "X-Frame-Options: SAMEORIGIN on the two it has"
    )
    still_there = {name: answered.headers.get(name) for name in kept}
    assert still_there == kept, f"the terminal's other headers were lost: {dict(answered.headers)}"
    assert not any(name in own_route.headers for name in expected), (
        f"the terminal headers are on Open WebUI's own answer: {dict(own_route.headers)}"
    )


def test_a_header_the_admin_names_in_another_case_than_the_terminal_still_wins(configured):
    """Red on dev c15f28649 and on v0.13.3 (open-webui/open-webui#34092), fixed in edecad351."""
    with configured.instance.client() as client:
        added = client.get(f"/api/v1/machines/{configured.terminal_id}/files/list")
        answered = client.get(f"/api/v1/machines/{configured.terminal_id}/files/zone")

    assert added.headers.get_list("x-harbour-zone") == ["admin"], (
        f"the admin's header is not on an answer without one: {dict(added.headers)}"
    )
    assert answered.headers.get_list("x-harbour-zone") == ["admin"], (
        "the admin set x-harbour-zone: admin and the terminal sent X-Harbour-Zone: terminal; "
        f"the answer carries {answered.headers.get_list('x-harbour-zone')}"
    )


def test_headers_that_are_no_json_add_nothing(misconfigured):
    with misconfigured.instance.client() as client:
        answered = client.get(f"/api/v1/machines/{misconfigured.terminal_id}/files/list")

    assert answered.status_code == 200, answered.text
    assert answered.headers.get_list("x-frame-options") == ["SAMEORIGIN"], (
        "with MACHINE_PROXY_HEADERS unreadable the terminal's own header did not arrive as "
        f"sent: {answered.headers.get_list('x-frame-options')}"
    )


def test_a_terminal_that_is_down_at_boot_leaves_the_instance_and_the_other_terminal_working(
    configured,
):
    down, working = configured.connections
    with configured.instance.client() as client:
        unreachable = client.get(f"/api/v1/machines/{down['id']}/files/cwd")
    asked = _ask_with_terminal(configured)

    assert _menu(configured) == {
        down["id"]: "Down terminal",
        working["id"]: "Harbour terminal",
    }
    assert configured.fetched_while_booting == 1, (
        f"the working terminal's tool list was fetched {configured.fetched_while_booting} "
        "times while the instance booted beside a terminal that is down"
    )
    assert unreachable.status_code == 502, f"{unreachable.status_code} {unreachable.text}"
    assert asked.error is None and "run_command" in asked.offered, (
        f"a chat on the working terminal was offered {asked.offered}: {asked.message}"
    )


def test_without_a_terminal_timeout_a_chat_waits_as_long_as_for_a_tool_server(
    falling_back, terminal
):
    terminal.held.set()
    too_slow = _ask_with_terminal(falling_back)
    terminal.held.clear()
    terminal.release.set()
    in_time = _ask_with_terminal(falling_back)

    assert too_slow.error == f"Machine 'Harbour terminal' {STILL_STARTING}", (
        "with AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER_DATA=1 and no terminal timeout, a message "
        f"whose terminal did not answer ended as {too_slow.message}"
    )
    assert too_slow.requests == [], "the model was asked without the chat's terminal"
    assert in_time.error is None and in_time.message["content"] == "In your home folder.", (
        f"the same terminal answering at once: {in_time.message}"
    )


def _held_for_three_seconds(terminal: HeldTerminal, booted: Booted) -> Asked:
    """A message whose terminal answers after three seconds."""
    terminal.held.set()
    timer = threading.Timer(3, terminal.release.set)
    timer.start()
    try:
        return _ask_with_terminal(booted)
    finally:
        timer.cancel()
        terminal.release.set()


@pytest.mark.parametrize("value", ["sixty", ""], ids=["no number", "empty"])
def test_a_terminal_timeout_that_is_empty_or_no_number_does_not_fall_back_to_the_tool_servers(
    misconfigured, unlimited, terminal, value
):
    booted = misconfigured if value == "sixty" else unlimited[value]

    asked = _held_for_three_seconds(terminal, booted)

    assert asked.error is None and asked.message["content"] == "In your home folder.", (
        f"with AIOHTTP_CLIENT_TIMEOUT_MACHINE={value!r} a terminal that took three seconds "
        f"was given up on after the tool server timeout of one: {asked.message}"
    )


def test_a_terminal_that_takes_over_a_minute_is_waited_for_only_without_a_time_limit(
    misconfigured, unlimited, terminal
):
    terminal.held.set()
    patient = {f"AIOHTTP_CLIENT_TIMEOUT_MACHINE={value!r}": on for value, on in unlimited.items()}
    asked_before = len(terminal.server.requests_to("/skills"))

    def askers() -> set[str]:
        held = terminal.server.requests_to("/skills")[asked_before:]
        return {request.headers["x-user-id"] for request in held}

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            waiting = {
                label: pool.submit(_ask_with_terminal, on, 100.0) for label, on in patient.items()
            }
            # the minute of the two has begun before the minute of the third does
            both_wait = wait_until(lambda: len(askers()) == 2, timeout=30)
            sixty = pool.submit(_ask_with_terminal, misconfigured, 100.0)
            given_up = wait_until(sixty.done, timeout=80)
        finally:
            terminal.release.set()
        answers = {label: asked.result() for label, asked in waiting.items()}

    assert both_wait, f"the terminal was not asked by both instances without a limit: {askers()}"
    assert given_up, "a timeout that is no number never gave up on the terminal"
    assert sixty.result().error == f"Machine 'Working terminal' {STILL_STARTING}", (
        f"a timeout that is no number ended the message as {sixty.result().message}"
    )
    contents = {label: (asked.error, asked.message["content"]) for label, asked in answers.items()}
    assert contents == {label: (None, "In your home folder.") for label in patient}, (
        "the terminal answered after more than a minute, and without a time limit the messages "
        f"ended as {contents}"
    )
