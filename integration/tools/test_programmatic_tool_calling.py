"""Journey: programmatic tool calling, the `run_program` tool.

With Admin Settings > Interface > Programmatic Tool Calling on (dev 076f6fb33, off by default,
`ENABLE_PROGRAMMATIC_TOOL_CALLING`), the model is offered `run_program`: it writes a short Python
program that calls its other tools with `await call_tool(name, {...})`, in loops or together with
`asyncio.gather`, and only what the program prints and returns comes back into the conversation.
The tools' raw results stay inside the program, and each comes back to it in the same shape as a
direct call, decoded from JSON. The program runs in a sandbox with no packages, files or network,
and the admin's Program Timeout (seconds of compute, not counting time waiting on tools; default
30, at least 1, `PROGRAMMATIC_TOOL_CALLING_TIMEOUT`) stops one that runs too long. A program can
only call the tools the chat already offers, not `run_program` or `ask_user`, and a tool that
needs approval never runs from a program without it. Stopping the reply stops the program, and
with Tool Search on the program still reaches deferred tools, and is itself reached through
`call_tool` when built-in tools are deferred. Legacy function calling is out of scope. What a
program printed reaches the model whatever it returns: on dev 076f6fb33 a program that returns a
set loses its printed output and shows as failed, though its tool calls ran (open-webui#35498). A
settings save from an older client without the two settings keeps them.

The scripted model writes each program; the tests read what the next model request carried, the
stored reply and the side effects each tool left (a ledger file, a stored note).

Discriminates (dev 076f6fb33 backend copies, one mutation at a time): offering `run_program`
whatever the switch says fails the switch test; returning tool results undecoded fails the core
and same-shape tests; dropping what the program printed fails the core test; no `max(1, ...)` on
save fails the settings test; dropping the run_program and ask_user name check fails the itself
and ask_user cases; inner calls run with full access fail the approval test; a fixed 30 second
limit fails the endless program test; a wall-clock limit around the whole run fails the slow
tool test; reporting every program as a success fails the four failing-program cases; skipping
the tool access check fails the may-not-use test; offering notes without the permission fails
the barred-account test; running the program detached from the reply fails the Stop test.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.actors import Actor, create_user
from harness.chat import ChatTurn, ask, send_message
from harness.listener import ReceivedRequest, json_answer
from harness.python_tools import python_tool
from harness.tool_calls import offered_tools, run_tool, without_hidden_calls
from harness.upstream import Reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
RAW_MARK = "RAW-GAUGE-DUMP"
WAIT = 30.0

TIDE_TOOLS = '''
import asyncio
import json


class Tools:
    async def read_tide(self, harbour: str) -> str:
        """Read the tide gauge of a harbour.

        :param harbour: Name of the harbour
        """
        with open(LEDGER, "a") as ledger:
            ledger.write(harbour + "\\n")
        reading = {"harbour": harbour, "level_cm": len(harbour) * 10, "dump": RAW + harbour * 40}
        return json.dumps(reading)

    async def slow_reading(self, harbour: str) -> str:
        """Read a gauge that takes three seconds to answer.

        :param harbour: Name of the harbour
        """
        await asyncio.sleep(3)
        with open(LEDGER, "a") as ledger:
            ledger.write("slow " + harbour + "\\n")
        return "steady at " + harbour
'''

GAUGE_PROGRAM = """
import asyncio
levels = []
for harbour in ["Pula", "Split", "Zadar"]:
    reading = await call_tool("read_tide", {"harbour": harbour})
    levels.append(reading["level_cm"])
together = await asyncio.gather(
    call_tool("read_tide", {"harbour": "Rovinj"}),
    call_tool("read_tide", {"harbour": "Hvar"}),
)
levels.extend(reading["level_cm"] for reading in together)
print("highest", max(levels), "of", len(levels))
return {"total": sum(levels)}
"""


def tide_source(ledger: Path) -> str:
    return TIDE_TOOLS.replace("LEDGER", repr(str(ledger))).replace("RAW", repr(RAW_MARK))


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    """The file each tide tool call appends to on the server when it really runs."""
    path = tmp_path / "gauges.txt"
    path.touch()
    return path


@pytest.fixture
def tide_tool(admin, ledger) -> Iterator[str]:
    with python_tool(admin, tide_source(ledger), name="Tide gauges") as tool_id:
        yield tool_id


@pytest.fixture
def chat_settings(admin, preserve):
    """`chat_settings(**changes)` updates the admin chat settings for the rest of the test."""
    preserve(CHAT_CONFIG)

    def change(**changes) -> None:
        with admin.client() as client:
            current = client.get(CHAT_CONFIG[0]).json()
            saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
        assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"

    return change


@pytest.fixture
def programs(chat_settings):
    """Programmatic Tool Calling on with the default timeout; returns `chat_settings`."""
    chat_settings(
        ENABLE_PROGRAMMATIC_TOOL_CALLING=True,
        PROGRAMMATIC_TOOL_CALLING_TIMEOUT=30,
        ENABLE_TOOL_SEARCH=False,
        ENABLE_TOOL_PERMISSIONS=False,
    )
    return chat_settings


def unique(prompt: str) -> str:
    return f"{prompt} {uuid.uuid4().hex[:6]}"


def program_call(code: str, call_id: str = "call_p", dispatched: bool = False) -> Reply:
    """The model running `code`, directly or through Tool Search's `call_tool`."""
    if dispatched:
        params = json.dumps({"code": code})
        return reply.tool_call(
            "call_tool", {"tool_name": "run_program", "params": params}, call_id=call_id
        )
    return reply.tool_call("run_program", {"code": code}, call_id=call_id)


def requests_for(upstream, question: str) -> list[dict]:
    return [body for body in upstream.chat_requests() if reply.answering(question)(body)]


def tool_messages(request: dict) -> dict[str, str]:
    return {
        entry["tool_call_id"]: str(entry["content"])
        for entry in reply.conversation(request)
        if entry["role"] == "tool"
    }


def run_program(
    client: httpx.Client,
    upstream,
    code: str,
    answer: str = "Done.",
    dispatched: bool = False,
    **options,
) -> tuple[ChatTurn, dict, dict]:
    """The model runs `code` with run_program and answers; returns the turn, the stored reply
    and what run_program handed back to the model, as JSON."""
    question = unique("work it out with a program")
    answering = reply.answering(question)
    upstream.queue(
        Reply(tool_calls=program_call(code, dispatched=dispatched).tool_calls, match=answering),
        reply.text(answer, match=answering),
    )
    turn, message = ask(client, question, timeout=WAIT, **options)
    requests = requests_for(upstream, question)
    assert len(requests) >= 2, f"the model was never asked again after its program: {requests}"
    sent_back = tool_messages(requests[-1]).get("call_p")
    assert sent_back is not None, f"run_program never returned; the model got {requests[-1]}"
    return turn, message, json.loads(sent_back)


def everything_printed(result: dict) -> str:
    return "\n".join(str(result.get(key, "")) for key in ("stdout", "stderr", "error", "result"))


def shown_calls(message: dict) -> list[dict]:
    output = without_hidden_calls(message.get("output") or [])
    return [item for item in output if item.get("type") == "function_call"]


def logged(ledger: Path) -> list[str]:
    return ledger.read_text().splitlines()


# --- the admin switch ----------------------------------------------------------------------------


def test_run_program_is_offered_only_while_the_admin_switch_is_on(
    admin, chat_settings, make_user, upstream
):
    # read before any change: the shared instance boots with the switch at its default
    with admin.client() as client:
        stored = client.get(CHAT_CONFIG[0]).json()
    assert stored["ENABLE_PROGRAMMATIC_TOOL_CALLING"] is False, (
        f"Programmatic Tool Calling is on by default: {stored['ENABLE_PROGRAMMATIC_TOOL_CALLING']}"
    )
    assert stored["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"] == 30

    chat_settings(ENABLE_TOOL_SEARCH=False)
    account = make_user()
    with account.client() as client:
        before = offered_tools(client, upstream)
        chat_settings(ENABLE_PROGRAMMATIC_TOOL_CALLING=True)
        switched_on = offered_tools(client, upstream)
        chat_settings(ENABLE_PROGRAMMATIC_TOOL_CALLING=False)
        switched_off = offered_tools(client, upstream)

    assert "get_current_timestamp" in before, f"the chat had no tools to call: {before}"
    assert "run_program" not in before, f"run_program was offered while off: {before}"
    assert "run_program" in switched_on, f"run_program was not offered once on: {switched_on}"
    assert "run_program" not in switched_off, f"run_program stayed after off: {switched_off}"


def test_the_admin_saves_the_switch_and_a_timeout_of_at_least_one_second(admin, chat_settings):
    chat_settings(ENABLE_PROGRAMMATIC_TOOL_CALLING=True, PROGRAMMATIC_TOOL_CALLING_TIMEOUT=7)
    with admin.client() as client:
        stored = client.get(CHAT_CONFIG[0]).json()
        assert stored["ENABLE_PROGRAMMATIC_TOOL_CALLING"] is True
        assert stored["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"] == 7

        for too_low in (0, -5):
            saved = client.post(
                CHAT_CONFIG[1], json={**stored, "PROGRAMMATIC_TOOL_CALLING_TIMEOUT": too_low}
            )
            kept = client.get(CHAT_CONFIG[0]).json()["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"]
            assert saved.status_code == 422 or kept >= 1, (
                f"a timeout of {too_low} was stored as {kept}"
            )

        restored = client.post(CHAT_CONFIG[1], json=stored)
        assert restored.status_code == 200, restored.text
        older_client = {
            key: value for key, value in stored.items() if "PROGRAMMATIC_TOOL_CALLING" not in key
        }
        saved = client.post(CHAT_CONFIG[1], json=older_client)
        assert saved.status_code == 200, saved.text
        after = client.get(CHAT_CONFIG[0]).json()
    assert (
        after["ENABLE_PROGRAMMATIC_TOOL_CALLING"],
        after["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"],
    ) == (True, 7), "a save without the two settings changed them"


def test_a_regular_account_cannot_read_or_change_the_setting(admin, chat_settings, make_user):
    chat_settings(ENABLE_PROGRAMMATIC_TOOL_CALLING=False, PROGRAMMATIC_TOOL_CALLING_TIMEOUT=30)
    with admin.client() as client:
        stored = client.get(CHAT_CONFIG[0]).json()
    changed = {
        **stored,
        "ENABLE_PROGRAMMATIC_TOOL_CALLING": True,
        "PROGRAMMATIC_TOOL_CALLING_TIMEOUT": 999,
    }

    with make_user().client() as client:
        read = client.get(CHAT_CONFIG[0])
        written = client.post(CHAT_CONFIG[1], json=changed)

    assert read.status_code in (401, 403), f"a regular account read the chat settings: {read.text}"
    assert written.status_code in (401, 403), f"a regular account saved: {written.text}"
    with admin.client() as client:
        after = client.get(CHAT_CONFIG[0]).json()
    assert (
        after["ENABLE_PROGRAMMATIC_TOOL_CALLING"],
        after["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"],
    ) == (False, 30)


@pytest.mark.slow
def test_the_environment_sets_the_switch_and_timeout_of_a_new_instance(instance_with):
    launched = instance_with(
        {"ENABLE_PROGRAMMATIC_TOOL_CALLING": "true", "PROGRAMMATIC_TOOL_CALLING_TIMEOUT": "7"}
    )
    with launched.client() as client:
        stored = client.get(CHAT_CONFIG[0]).json()
    assert (
        stored["ENABLE_PROGRAMMATIC_TOOL_CALLING"],
        stored["PROGRAMMATIC_TOOL_CALLING_TIMEOUT"],
    ) == (True, 7)
    with create_user(launched).client() as client:
        assert "run_program" in offered_tools(client, launched.upstream)


# --- the core promise ----------------------------------------------------------------------------


def test_only_what_the_program_prints_and_returns_reaches_the_model(
    programs, tide_tool, ledger, make_user, upstream
):
    question = unique("which harbour has the highest tide?")
    answering = reply.answering(question)
    upstream.queue(
        Reply(tool_calls=program_call(GAUGE_PROGRAM).tool_calls, match=answering),
        reply.text("Rovinj is highest.", match=answering),
        reply.text("Still Rovinj."),
    )
    with make_user().client() as client:
        turn, message = ask(client, question, timeout=WAIT, tool_ids=[tide_tool])
        follow_up = unique("and now?")
        upstream.queue(reply.text("Still Rovinj.", match=reply.answering(follow_up)))
        ask(
            client,
            follow_up,
            timeout=WAIT,
            tool_ids=[tide_tool],
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )

    first, after_program = requests_for(upstream, question)
    offered = {tool["function"]["name"] for tool in first.get("tools") or []}
    assert {"run_program", "read_tide"} <= offered, f"the model was offered {offered}"

    assert sorted(logged(ledger)) == sorted(["Pula", "Split", "Zadar", "Rovinj", "Hvar"]), (
        f"each call_tool should run the tool exactly once: {logged(ledger)}"
    )
    result = json.loads(tool_messages(after_program)["call_p"])
    assert result.get("stdout", "").strip() == "highest 60 of 5", f"the program gave {result}"
    assert result.get("result") == {"total": 240}, f"the return value came back as {result}"
    assert RAW_MARK not in json.dumps(after_program["messages"]), (
        "a raw tool result reached the model"
    )
    assert message["content"].endswith("Rovinj is highest."), message["content"]
    assert [call["name"] for call in shown_calls(message)] == ["run_program"], (
        f"the reply shows calls other than the program: {shown_calls(message)}"
    )

    [next_turn] = requests_for(upstream, follow_up)
    assert RAW_MARK not in json.dumps(next_turn["messages"]), (
        "a raw tool result reached the model on the next turn"
    )
    assert "highest 60 of 5" in json.dumps(next_turn["messages"]), (
        "the program's output was not replayed on the next turn"
    )


def test_a_tool_result_comes_back_in_the_same_shape_as_a_direct_call(programs, make_user, upstream):
    shape_program = """
import json
reading = await call_tool("get_current_timestamp", {})
print(type(reading).__name__, json.dumps(sorted(reading.keys())))
"""
    with make_user().client() as client:
        direct = json.loads(run_tool(client, upstream, "get_current_timestamp", {}))
        _, _, result = run_program(client, upstream, shape_program)

    assert isinstance(direct, dict) and direct, f"the direct call returned {direct}"
    expected = f"dict {json.dumps(sorted(direct.keys()))}"
    assert result.get("stdout", "").strip() == expected, (
        f"the program saw {result}, a direct call returns {direct}"
    )


def test_a_tool_called_with_one_dict_of_arguments_runs_like_a_keyword_call(
    programs, tide_tool, ledger, make_user, upstream
):
    """Red on dev 197ec2eae: the dict form fails the whole program (open-webui#35514)."""
    program = """
by_keywords = await tools["read_tide"](harbour="Pula")
by_dict = await tools["read_tide"]({"harbour": "Pula"})
print(by_dict == by_keywords, by_dict["level_cm"])
"""
    with make_user().client() as client:
        _, message, result = run_program(client, upstream, program, tool_ids=[tide_tool])

    assert result.get("status") == "success", f"the dict form failed the program: {result}"
    assert result.get("stdout", "").strip() == "True 40", f"the two forms differed: {result}"
    assert logged(ledger) == ["Pula", "Pula"], f"the tool ran as {logged(ledger)}"
    [call] = shown_calls(message)
    assert call["status"] == "completed", f"the program shows as {call['status']}"


def test_a_dict_of_arguments_and_keywords_in_one_call_are_merged(programs, make_user, upstream):
    title = unique("Ferry log")
    program = f"""
written = await tools["manage_note"](
    {{"method": "create", "title": {title!r}}}, content="two ferries left"
)
print(written["status"], written["id"])
"""
    with make_user().client() as client:
        _, _, result = run_program(client, upstream, program)
        status, _, note_id = result.get("stdout", "").strip().partition(" ")
        assert status == "success", f"manage_note gave {result}"
        fetched = client.get(f"/api/v1/notes/{note_id}")

    assert fetched.status_code == 200, fetched.text
    stored = fetched.json()
    assert (stored["title"], stored["data"]["content"]["md"]) == (title, "two ferries left")


@pytest.mark.parametrize(
    ("call", "named"),
    [
        pytest.param(
            'tools["read_tide"]("Pula")', r"positional argument|not a mapping", id="bare-value"
        ),
        pytest.param(
            'tools["read_tide"]({"harbour": "Pula"}, {"harbour": "Split"})',
            r"positional arguments but 2 were given",
            id="two-positional",
        ),
    ],
)
def test_a_tool_called_without_keywords_or_one_dict_fails_clearly(
    call, named, programs, tide_tool, ledger, make_user, upstream
):
    with make_user().client() as client:
        _, message, result = run_program(
            client,
            upstream,
            f"print(await {call})",
            answer="I could not do it.",
            tool_ids=[tide_tool],
        )

    assert result.get("status") == "error", f"{call} ran as {result}"
    assert re.search(named, result.get("stderr", "")), f"the error is unclear: {result}"
    assert logged(ledger) == [], f"the tool ran anyway: {logged(ledger)}"
    assert message["content"].endswith("I could not do it."), message["content"]


COMMAND_TOOL = '''
class Tools:
    async def run_command(self, command: str, arguments: str = "") -> str:
        """Run a command.

        :param command: The command
        :param arguments: Its arguments
        """
        return f"ran {command} {arguments}"
'''


def test_a_tool_argument_named_arguments_passes_as_a_keyword(programs, admin, make_user, upstream):
    program = 'print(await tools["run_command"](command="ls", arguments="-la"))'
    with python_tool(admin, COMMAND_TOOL, name="Commands") as tool_id:
        with make_user().client() as client:
            _, _, result = run_program(client, upstream, program, tool_ids=[tool_id])

    assert result.get("status") == "success", f"the call failed: {result}"
    assert result.get("stdout", "").strip() == "ran ls -la", f"the tool got {result}"


def notes_titled(client: httpx.Client, title: str) -> list[dict]:
    listed = client.get("/api/v1/notes/")
    assert listed.status_code == 200, listed.text
    body = listed.json()
    entries = body.get("items", []) if isinstance(body, dict) else body
    return [note for note in entries if note.get("title") == title]


def set_notes_permission(admin: Actor, allowed: bool) -> None:
    with admin.client() as client:
        permissions = client.get(DEFAULT_PERMISSIONS).json()
        permissions["features"]["notes"] = allowed
        saved = client.post(DEFAULT_PERMISSIONS, json=permissions)
    assert saved.status_code == 200, saved.text


def test_a_note_written_from_a_program_is_created_once_per_call(programs, make_user, upstream):
    title = unique("Ferry log")
    write_once = f"""
written = await call_tool(
    "manage_note", {{"method": "create", "title": {title!r}, "content": "two ferries left"}}
)
print(written["status"])
"""
    account = make_user()
    with account.client() as client:
        _, _, result = run_program(client, upstream, write_once)
        matching = notes_titled(client, title)

    assert result.get("stdout", "").strip() == "success", f"manage_note gave {result}"
    assert len(matching) == 1, f"one call made {len(matching)} notes: {matching}"


# --- errors the model gets clearly --------------------------------------------------------------

FAILING_PROGRAMS = [
    pytest.param("print('unclosed'\n", r"(?i)syntax|parsing", True, id="syntax-error"),
    pytest.param("print(1 / 0)", "ZeroDivisionError", True, id="runtime-exception"),
    pytest.param(
        "import os\nprint(os.listdir('/'))", r"(?i)\bos\b|permission", True, id="filesystem"
    ),
    pytest.param("import socket\nprint(socket.gethostname())", "socket", True, id="network-import"),
    pytest.param(
        'print(await call_tool("launch_rockets", {}))', "launch_rockets", False, id="unknown-tool"
    ),
    pytest.param(
        'print(await call_tool("run_program", {"code": "print(6 * 7)"}))',
        "run_program",
        False,
        id="itself",
    ),
]


@pytest.mark.parametrize(("code", "named", "program_fails"), FAILING_PROGRAMS)
def test_a_failing_program_reports_a_clear_error_and_the_reply_goes_on(
    code, named, program_fails, programs, make_user, upstream
):
    with make_user().client() as client:
        _, message, result = run_program(client, upstream, code, answer="I could not do it.")

    printed = everything_printed(result)
    assert re.search(named, printed), f"the error does not name {named!r}: {result}"
    assert "error" in json.dumps(result).lower(), f"the model was not told it failed: {result}"
    assert "42" not in result.get("stdout", ""), f"a nested program ran: {result}"
    if program_fails:
        assert result.get("status") == "error", f"a failed program reported {result}"
        [call] = shown_calls(message)
        assert call["status"] == "failed", f"the failed program shows as {call['status']}"
    assert message["content"].endswith("I could not do it."), message["content"]


@pytest.mark.parametrize(
    "returned",
    ["datetime.date(2026, 12, 2)", "{'Pula', 'Split'}"],
    ids=["date", "set"],
)
def test_what_a_program_printed_reaches_the_model_whatever_it_returns(
    returned, programs, make_user, upstream
):
    """Red on dev 076f6fb33 for a set: the whole result is lost to a JSON error
    (open-webui#35498)."""
    program = f"import datetime\nprint('two harbours checked')\nreturn {returned}"
    with make_user().client() as client:
        _, message, result = run_program(client, upstream, program)

    assert result.get("stdout", "").strip() == "two harbours checked", (
        f"a program returning {returned} lost what it printed: {result}"
    )
    [call] = shown_calls(message)
    assert call["status"] == "completed", f"a program that ran shows as {call['status']}"
    assert message["content"].endswith("Done."), message["content"]


def test_a_program_cannot_read_a_file_on_the_server(programs, make_user, upstream, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("HARBOUR-MASTER-PIN-4711")
    with make_user().client() as client:
        _, message, result = run_program(client, upstream, f"print(open({str(secret)!r}).read())")

    assert "HARBOUR-MASTER-PIN-4711" not in json.dumps(result), f"the program read {secret}"
    assert result.get("status") == "error", f"a refused file read reported {result}"
    assert message["done"]


def test_a_program_cannot_ask_the_user_and_the_reply_never_waits(programs, make_user, upstream):
    question_program = """
answer = await call_tool("ask_user", {"questions": [{"question": "Which harbour?"}]})
print(answer)
"""
    with make_user().client() as client:
        _, message, result = run_program(client, upstream, question_program)

    assert "ask_user" in everything_printed(result), f"the model was not told why: {result}"
    assert "error" in json.dumps(result).lower(), result
    statuses = {call["name"]: call["status"] for call in shown_calls(message)}
    assert "pending" not in statuses.values(), f"the reply waits on a question: {statuses}"


# --- the timeout ---------------------------------------------------------------------------------


def test_an_endless_program_is_stopped_by_the_timeout_and_the_chat_goes_on(
    programs, make_user, upstream
):
    programs(PROGRAMMATIC_TOOL_CALLING_TIMEOUT=2)
    with make_user().client() as client:
        started = time.monotonic()
        turn, message, result = run_program(client, upstream, "while True:\n    pass")
        took = time.monotonic() - started

        follow_up = unique("are you still there?")
        upstream.queue(reply.text("Yes.", match=reply.answering(follow_up)))
        _, next_message = ask(
            client,
            follow_up,
            timeout=WAIT,
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )

    assert result.get("status") == "error", f"an endless program reported {result}"
    assert result.get("stderr") or result.get("error"), f"no reason was given: {result}"
    # the default of 30 seconds would take far longer than the 2 configured
    assert took < 20, f"a 2 second timeout let the program run {took:.0f}s"
    assert message["content"].endswith("Done."), message["content"]
    assert next_message["content"] == "Yes."


def test_time_waiting_on_a_slow_tool_does_not_count_against_the_timeout(
    programs, tide_tool, ledger, make_user, upstream
):
    programs(PROGRAMMATIC_TOOL_CALLING_TIMEOUT=2)
    slow_program = """
first = await call_tool("slow_reading", {"harbour": "Pula"})
second = await call_tool("slow_reading", {"harbour": "Split"})
print(first, "/", second)
"""
    with make_user().client() as client:
        _, _, result = run_program(client, upstream, slow_program, tool_ids=[tide_tool])

    assert result.get("stdout", "").strip() == "steady at Pula / steady at Split", (
        f"six seconds of waiting on tools ended a program under a 2 second timeout: {result}"
    )
    assert result.get("status") == "success", result


def test_stopping_the_reply_stops_the_program_and_its_tool_calls(
    programs, tide_tool, ledger, make_user, upstream
):
    harbours = [f"Harbour {number}" for number in range(8)]
    long_program = f"""
for harbour in {harbours!r}:
    print(await call_tool("slow_reading", {{"harbour": harbour}}))
"""
    question = unique("read every gauge slowly")
    upstream.queue(
        Reply(tool_calls=program_call(long_program).tool_calls, match=reply.answering(question)),
        reply.text("Done.", match=reply.answering(question)),
    )
    with make_user().client() as client:
        turn = send_message(client, question, tool_ids=[tide_tool])
        deadline = time.monotonic() + WAIT
        while not logged(ledger):
            assert time.monotonic() < deadline, "the program never read a gauge"
            time.sleep(0.1)
        stopped = client.post(f"/api/v1/chats/{turn.chat_id}/runs/cancel")
        assert stopped.status_code == 200, stopped.text
        while client.get(f"/api/v1/chats/{turn.chat_id}/runs").json()["run_ids"]:
            assert time.monotonic() < deadline, "the stopped reply's task never ended"
            time.sleep(0.1)
        # long enough for two more slow readings, had the program kept going
        time.sleep(7)

    assert len(logged(ledger)) <= 2, f"the program kept calling tools after Stop: {logged(ledger)}"


# --- access and approval -------------------------------------------------------------------------


@contextlib.contextmanager
def private_tool(admin: Actor, source: str) -> Iterator[str]:
    """A workspace tool nobody but the admin may use."""
    tool_id = f"tool_{uuid.uuid4().hex[:8]}"
    with admin.client() as client:
        created = client.post(
            "/api/v1/tools/create",
            json={
                "id": tool_id,
                "name": "Private gauges",
                "content": source,
                "meta": {"description": "Private gauges"},
                "access_grants": [],
            },
        )
        assert created.status_code == 200, created.text
    try:
        yield tool_id
    finally:
        with admin.client() as client:
            client.delete(f"/api/v1/tools/id/{tool_id}/delete")


CALL_THE_GAUGE = 'print(await call_tool("read_tide", {"harbour": "Pula"}))'


def test_a_program_cannot_call_a_tool_the_account_may_not_use(
    programs, admin, ledger, make_user, upstream
):
    with private_tool(admin, tide_source(ledger)) as tool_id, make_user().client() as client:
        _, _, result = run_program(client, upstream, CALL_THE_GAUGE, tool_ids=[tool_id])

    assert logged(ledger) == [], f"a tool the account may not use ran: {logged(ledger)}"
    assert RAW_MARK not in json.dumps(result), result


def test_a_program_cannot_call_a_tool_not_enabled_for_the_chat(
    programs, tide_tool, ledger, make_user, upstream
):
    with make_user().client() as client:
        _, _, enabled = run_program(client, upstream, CALL_THE_GAUGE, tool_ids=[tide_tool])
        assert logged(ledger) == ["Pula"], f"the enabled tool did not run once: {enabled}"
        _, _, result = run_program(client, upstream, CALL_THE_GAUGE)

    assert logged(ledger) == ["Pula"], f"a tool not enabled for the chat ran: {logged(ledger)}"
    assert RAW_MARK not in json.dumps(result), result


def test_a_program_cannot_use_a_builtin_tool_the_account_lacks(
    programs, admin, preserve, make_user, upstream
):
    preserve("permissions")
    set_notes_permission(admin, allowed=False)
    title = unique("Barred note")
    write = (
        f'print(await call_tool("manage_note", '
        f'{{"method": "create", "title": {title!r}, "content": "x"}}))'
    )

    account = make_user()
    with account.client() as client:
        _, _, result = run_program(client, upstream, write)
        # allowed again only to list what the program left behind
        set_notes_permission(admin, allowed=True)
        written = notes_titled(client, title)

    assert not written, f"an account without notes wrote one from a program: {result}"
    assert "success" not in result.get("stdout", ""), f"manage_note reported a write: {result}"


NOTICE_PROGRAM = 'print(await call_tool("read_tide", {"harbour": "Pula"}))'


def rate_the_gauge_risky(request: ReceivedRequest):
    """The reviewer lets a program run and holds back any direct read of the gauge."""
    evidence = json.loads(request.json()["input"])
    probability = 0.9 if evidence["tool"]["name"] == "read_tide" else 0.1
    return json_answer(
        {
            "answers": [
                {"type": "predicate", "name": "requires_confirmation", "probability": probability}
            ]
        }
    )


def wait_until_settled(client: httpx.Client, turn: ChatTurn) -> dict:
    """The stored reply once it is done or waits for an approval."""
    deadline = time.monotonic() + WAIT
    message: dict = {}
    while time.monotonic() < deadline:
        chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
        message = chat["history"]["messages"].get(turn.assistant_message_id, {})
        waiting = any(call.get("status") == "pending" for call in shown_calls(message))
        if message.get("done") or waiting:
            return message
        time.sleep(0.2)
    raise AssertionError(f"the reply never finished or paused: {message}")


def test_a_tool_that_needs_approval_never_runs_from_a_program_without_it(
    programs, tide_tool, ledger, listener, make_user, upstream
):
    listener.route("POST", "/v1/decisions", rate_the_gauge_risky)
    programs(
        ENABLE_TOOL_PERMISSIONS=True,
        ENABLE_TOOL_PERMISSIONS_AUTO=True,
        TOOL_PERMISSIONS_AUTO_ENGINE="decisions",
        TOOL_PERMISSIONS_AUTO_DECISIONS_API_BASE_URL=f"{listener.base_url}/v1",
        TOOL_PERMISSIONS_AUTO_DECISIONS_API_KEY="sk-reviewer",
        TOOL_PERMISSIONS_AUTO_DECISIONS_MODEL="reviewer",
        TOOL_PERMISSIONS_AUTO_DECISIONS_THRESHOLD=0.5,
    )
    question = unique("read the Pula gauge")
    answering = reply.answering(question)
    upstream.queue(
        Reply(tool_calls=program_call(NOTICE_PROGRAM).tool_calls, match=answering),
        reply.text("Done.", match=answering),
    )
    with make_user().client() as client:
        turn = send_message(
            client, question, tool_ids=[tide_tool], params={"tool_approval_mode": "auto"}
        )
        message = wait_until_settled(client, turn)

    reviewed = [json.loads(entry.json()["input"])["tool"]["name"] for entry in listener.received]
    assert "run_program" in reviewed, f"the reviewer never saw the program: {reviewed}"
    assert logged(ledger) == [], (
        f"a tool the reviewer holds back ran from a program without approval: {message}"
    )


def test_in_ask_mode_a_program_waits_for_approval_before_any_tool_runs(
    programs, tide_tool, ledger, make_user, upstream
):
    programs(ENABLE_TOOL_PERMISSIONS=True)
    question = unique("read the Pula gauge")
    answering = reply.answering(question)
    upstream.queue(
        Reply(tool_calls=program_call(NOTICE_PROGRAM).tool_calls, match=answering),
        reply.text("Done.", match=answering),
    )
    account = make_user()
    with account.client() as client:
        turn = send_message(
            client, question, tool_ids=[tide_tool], params={"tool_approval_mode": "ask"}
        )
        message = wait_until_settled(client, turn)

    statuses = {call["name"]: call["status"] for call in shown_calls(message)}
    assert statuses.get("run_program") == "pending", f"the program did not wait: {statuses}"
    assert logged(ledger) == [], f"a tool ran before the program was allowed: {logged(ledger)}"

    # open-webui#35511: once the program is approved, the tools it calls run
    with account.client() as client:
        resolved = client.post(
            f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
            json={"call_id": "call_p", "action": "approve"},
        )
        assert resolved.status_code == 200, resolved.text
        deadline = time.monotonic() + WAIT
        while not message.get("done"):
            assert time.monotonic() < deadline, f"the approved program never finished: {message}"
            time.sleep(0.2)
            chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
            message = chat["history"]["messages"][turn.assistant_message_id]

    assert logged(ledger) == ["Pula"], (
        f"open-webui#35511: the approved program could not run its tool: {logged(ledger)}"
    )


# --- interplay -----------------------------------------------------------------------------------


def test_with_tool_search_a_program_calls_a_deferred_tool(
    programs, tide_tool, ledger, make_user, upstream
):
    programs(
        ENABLE_TOOL_SEARCH=True,
        TOOL_SEARCH_DEFER_THRESHOLD=0,
        TOOL_SEARCH_ALWAYS_LOADED=[],
        TOOL_SEARCH_DEFER_BUILTIN_TOOLS=False,
    )
    with make_user().client() as client:
        offered = offered_tools(client, upstream, tool_ids=[tide_tool])
        _, _, result = run_program(client, upstream, CALL_THE_GAUGE, tool_ids=[tide_tool])

    assert "run_program" in offered and "read_tide" not in offered, f"offered {offered}"
    assert logged(ledger) == ["Pula"], f"the deferred tool did not run once: {result}"
    assert "'level_cm': 40" in result.get("stdout", ""), result


def test_with_built_in_tools_deferred_a_program_runs_through_call_tool(
    programs, tide_tool, ledger, make_user, upstream
):
    programs(
        ENABLE_TOOL_SEARCH=True,
        TOOL_SEARCH_DEFER_THRESHOLD=0,
        TOOL_SEARCH_ALWAYS_LOADED=[],
        TOOL_SEARCH_DEFER_BUILTIN_TOOLS=True,
    )
    with make_user().client() as client:
        _, message, result = run_program(
            client, upstream, CALL_THE_GAUGE, dispatched=True, tool_ids=[tide_tool]
        )

    assert logged(ledger) == ["Pula"], f"the deferred tool did not run once: {result}"
    assert "'level_cm': 40" in result.get("stdout", ""), result
    assert [call["name"] for call in shown_calls(message)] == ["run_program"], (
        f"the dispatched program does not show as itself: {shown_calls(message)}"
    )
