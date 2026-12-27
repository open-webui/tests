"""Journey: Claude Code, Codex and Pi installed in a terminal run a chat turn in their own protocol.

Open WebUI speaks ACP with most coding agents (`test_terminal_coding_agents.py`) and each of
these three in its own way: Claude Code's stream-json with control requests, the Codex app
server's threads and turns, Pi's commands, events and dialogs. For a person the three behave as
any agent: their models are offered once the terminal is picked, a turn stores thinking, answer
and token use, a tool the agent ran is stored with its result, a request to be allowed something
waits for the person and follows their answer, a question goes through the question card, a
failed turn shows its reason, Stop interrupts the agent and the chat goes on, and the next
message resumes the agent's own conversation. The chat's system prompt and the pictures in the
message, inline or uploaded with the paperclip, reach each agent the way it takes them. Codex
models also bring their reasoning efforts and service tiers as model controls: the default
applies, a pick reaches the turn, and a pick the model does not offer is refused. The agents are
`harness/fake_native_agent.py`, run by a real Open Terminal as its Claude Code, Codex and Pi.

Discriminates: passes on dev c15f28649. Mutations in a backend copy, each turning only the named
tests red here: model controls no longer built from the catalog (the listing and effort tests);
the thinking no longer stored (the turn tests); a finished tool's result dropped (the tool
tests); every request allowed without asking (the permission tests); the answers not handed back
(the question tests); the failed turn not raised (the failed turn tests); no interrupt sent on
Stop (the stop tests); `resume` dropped from the session options (the resume tests); the
instructions dropped (the system prompt tests); pictures dropped (the same tests); the effort and
tier not passed to the turn (the effort test). An uploaded picture is dropped on dev 06491f013
(#33992, fixed by PR #33993), so the picture tests stay red there until the fix merges.

New for 0.13.4. Switching a chat to another model of the same agent goes on in the agent's own
conversation and folder (1782e9bc5), while switching to another agent starts that agent's own
conversation with the chat so far. The reasoning effort of the chat's advanced parameters reaches
Claude Code and Pi (121bc0ec5), none is set when none is picked, and one the model does not offer
ends the reply with the agent's reason before the prompt. Agent model ids keep only letters,
digits, dashes and underscores, so a Pi model's `/` no longer breaks its pin (#34168, PR #34171).
Discriminates: these pass on dev 485103cde. Mutations in a backend copy: the model added to the
keys a resumed session must match (the switching tests); the effort never read from the
parameters (the effort tests); the provider dropped from those keys (the other agent test); the
model name only URL-quoted in the id (the listing test).

In a stored 130 MB chat (`fat_chat`) whose coding agent stretch ran on Claude Code, the next
message after the agent's newest reply resumes the conversation stored in its signed session and
sends the agent only the new message. Discriminates: passes on dev f8a518648 on SQLite and
Postgres; in a backend copy that never looks up the stored session the agent is sent the whole
long chat and the test fails.

In a saved chat the page sends only the system prompt and keeps a picture uploaded with the
paperclip on the user message, so with Chat Uploads in Default mode the picture never reached the
agent, on the first message or a later one (open-webui/open-webui#34660). Each attached picture
now reaches the agent with its own message only, and a message without one sends none.
Discriminates: fails on dev d74882eee and a43c15c7b (no turn gets its picture), passes on dev
c6ef4a523 (fixed by 068fe7a39).

While an agent waits for the person to allow a command, Open WebUI looks up the waiting reply
twice a second, and that lookup read every message of the chat to return one, so in the 130 MB
chat the server kept working for as long as nobody answered (open-webui/open-webui#34674). It
now reads only that reply (fixed by 0f71ee15a). Discriminates: fails on dev d74882eee and
a43c15c7b (about 1 s of server CPU in 6 s of waiting), passes on dev c6ef4a523.

Auto for tool permissions (0.13.4) lets Claude Code and Codex approve routine actions with their
own review: in Auto the person is asked only about the command the agent escalates, the agent gets
their answer, and the routine command shows as run with its output. With Ask for approval the same
turn asks for both. Discriminates: passes on dev f80a4f782 with Open Terminal 0.18.1; fails in a
backend copy that starts the agent as for Ask whatever the chat's mode (the person is asked about
the routine command too) and in one that approves every agent request in Auto (nobody is asked).

New for 0.13.5 ("Steer a coding agent while it works"): a text message the person sends while
Codex works reaches Codex in its running turn (`turn/steer`), and what Codex does next is stored
as the reply to that message, which the person can then go on from in the same conversation. A
message with an attachment waits until the turn ends and is then sent with its file as the next
turn, so the agent gets the instruction and the file together. Claude Code steers through a
stream message whose shape the stand-in cannot vouch for, so only Codex is covered here.
Discriminates: passes on dev 0540fd80d. In a backend copy that never steers the agent the
mid-turn test fails (the message waits for the turn to end); in one that steers a message with
attachments too the attachment test fails (the message is taken mid-turn without its file).

Fix 00f0866619 (PR open-webui/open-webui#37023, issue #37013): long Codex chats whose history
exceeds Open Terminal's 16 MiB limit failed on resume, regenerate, edit and forked-chat
continuation because `thread/resume` and `thread/fork` returned the full turns list. Open WebUI now
sends `excludeTurns: true` and checks the forked turn via `thread/turns/list` (`limit: 1`,
`sortDirection: desc`, `itemsView: notLoaded`), while still refusing older Codex versions that
ignore `lastTurnId` with the update error.
Discriminates: passes on dev 329d62a727; with 00f0866619 reverted, resuming, regenerating, editing
and continuing a forked `[huge-history]` Codex chat fail with a 16 MiB transport `ValueError`.
"""

from __future__ import annotations

import base64
import json
import re
import time
import uuid
from dataclasses import dataclass, replace

import httpx
import jwt
import pytest

from harness.backends import read_rows
from harness.chat import ChatTurn, send_message, wait_for_reply
from harness.coding_agent import AgentTerminal, connect_agent_terminal, model_id
from harness.fake_acp_agent import (
    ROUTINE,
    ROUTINE_OUTPUT,
    SELF_APPROVED,
    UNSTEERED,
    escalation_answer,
    steered_answer,
)
from harness.fake_native_agent import (
    COMMAND,
    NOTES,
    QUESTION,
    REFUSAL,
    THOUGHT,
    effort_refusal,
)
from harness.socket_client import connected
from harness.terminal_server import TERMINAL_SERVERS_CONFIG
from integration.chat.test_queued_message_steering import answer_after, messages_of, waiting_under
from integration.tools.test_terminal_coding_agents import (
    after_the_second_of,
    answer_every_request,
    commands_asked_about,
    routine_runs,
    running_after_its_read,
    wait_for_streamed_text,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
REPLY_TIMEOUT = 60.0
PIXEL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
    "DwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PIXEL_DATA = PIXEL.split(",")[1]
UPLOADED_DATA = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgaPgPAAIDAYAkYfWXAAAAAElFTkSuQmCC"
)
WHOLE_USAGE = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
IDLE_SECONDS = 6
# CPU the server may spend while an agent waits in the 130 MB chat: under 0.1 s with the fix
IDLE_CPU_BOUND = 0.4


@dataclass(frozen=True)
class Native:
    """One of the three agents, with what its stand-in does that the other two do differently."""

    provider: str
    model: str
    usage: dict
    tool: tuple[str, dict]
    asks_as: str
    allowed: str
    denied: str
    question_id: str
    other_model: str


CLAUDE = Native(
    provider="claude-code",
    model="claude-fake-haiku",
    usage={"input_tokens": 11, "output_tokens": 7},
    tool=("Read", {"path": "notes.txt"}),
    asks_as="Bash",
    allowed="allow",
    denied="deny",
    question_id=QUESTION,
    other_model="claude-fake-sonnet",
)
CODEX = Native(
    provider="codex",
    model="codex-fake",
    usage=WHOLE_USAGE,
    tool=(
        "commandExecution",
        {"id": "cmd_1", "type": "commandExecution", "command": "cat notes.txt"},
    ),
    asks_as="agent_tool",
    allowed="accept",
    denied="decline",
    question_id="colour",
    other_model="codex-fake-mini",
)
PI = Native(
    provider="pi",
    model="acme/pi-fake",
    usage=WHOLE_USAGE,
    tool=("read", {"path": "notes.txt"}),
    asks_as="agent_tool",
    allowed="confirmed",
    denied="declined",
    question_id="value",
    other_model="acme/pi-fake-1.5",
)
NATIVES = [CLAUDE, CODEX, PI]
each_agent = pytest.mark.parametrize("native", NATIVES, ids=lambda native: native.provider)


@pytest.fixture
def connect(admin, preserve, native_agent_terminal: AgentTerminal):
    """`connect(*people)` saves a connection to the terminal for those people, returns its id."""
    preserve(TERMINAL_SERVERS_CONFIG)
    return lambda *people: connect_agent_terminal(admin, native_agent_terminal, *people)["id"]


@pytest.fixture
def tool_permissions(admin, preserve):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, f"switching tool permissions on failed: {saved.text}"


@pytest.fixture
def auto_permissions(admin, preserve):
    """Tool Permissions with Auto offered, reviewed by the default engine."""
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        changes = {
            "ENABLE_TOOL_PERMISSIONS": True,
            "ENABLE_TOOL_PERMISSIONS_AUTO": True,
            "TOOL_PERMISSIONS_AUTO_ENGINE": "",
        }
        saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
    assert saved.status_code == 200, f"switching Auto permissions on failed: {saved.text}"


def _send(client: httpx.Client, terminal_id: str, native: Native, text: str, **extra) -> ChatTurn:
    return send_message(
        client,
        text,
        model=model_id(terminal_id, native.model, native.provider),
        machine_id=terminal_id,
        **extra,
    )


def _ask(client: httpx.Client, terminal_id: str, native: Native, text: str, **extra) -> dict:
    return wait_for_reply(client, _send(client, terminal_id, native, text, **extra), REPLY_TIMEOUT)


def _ask_failing(
    client: httpx.Client, terminal_id: str, native: Native, text: str, **extra
) -> dict:
    """The stored reply of a turn the agent fails, once its error is stored as well."""
    turn = _send(client, terminal_id, native, text, **extra)
    reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
    deadline = time.monotonic() + REPLY_TIMEOUT
    # The reply is stored as done a moment before its error.
    while not reply.get("error") and time.monotonic() < deadline:
        time.sleep(0.1)
        chat = client.get(f"/api/v1/chats/{turn.chat_id}")
        assert chat.status_code == 200, chat.text
        reply = chat.json()["chat"]["history"]["messages"][turn.assistant_message_id]
    return reply


def _output_text(message: dict, kind: str) -> str:
    return "".join(
        part.get("text", "")
        for item in message.get("output") or []
        if item.get("type") == kind
        for part in item.get("content") or []
    )


def _pending_call(client: httpx.Client, turn: ChatTurn) -> dict:
    """The agent's request waiting for the person, once it is stored."""
    deadline = time.monotonic() + REPLY_TIMEOUT
    message: dict = {}
    while time.monotonic() < deadline:
        chat = client.get(f"/api/v1/chats/{turn.chat_id}")
        assert chat.status_code == 200, chat.text
        message = chat.json()["chat"]["history"]["messages"][turn.assistant_message_id]
        pending = [item for item in message.get("output") or [] if item.get("status") == "pending"]
        if pending:
            return pending[0]
        assert not message.get("done"), f"the reply ended without asking: {message}"
        time.sleep(0.1)
    raise AssertionError(f"the agent never asked; last stored state: {message}")


def _resolve(client: httpx.Client, turn: ChatTurn, call_id: str, **answer) -> httpx.Response:
    return client.post(
        f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
        json={"call_id": call_id, **answer},
    )


def _option_after(started: list[str], name: str) -> str | None:
    return started[started.index(name) + 1] if name in started else None


def test_claude_code_codex_and_pi_are_offered_with_their_models_and_codex_with_its_controls(
    make_user, connect
):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        listed = client.get("/api/models", params={"machine_id": terminal_id})
    assert listed.status_code == 200, f"the model list failed: {listed.text}"
    offered = {model["id"]: model for model in listed.json()["data"] if model.get("agent")}

    def effort(value: str) -> dict:
        return {"label": value, "params": {"reasoning_effort": value}}

    assert {model["name"] for model in offered.values()} == {
        "claude-code/claude-fake-sonnet",
        "claude-code/claude-fake-haiku",
        "codex/codex-fake",
        "codex/codex-fake-mini",
        "pi/acme/pi-fake",
        "pi/acme/pi-fake-1.5",
    }, f"the three agents' models were not offered as expected: {sorted(offered)}"
    # a pinned model opens by its id, so the id keeps nothing a link would encode (#34168)
    unsafe = [id for id in offered if not re.fullmatch(r"[A-Za-z0-9_-]+", id.rsplit(":", 1)[1])]
    assert not unsafe, f"agent model ids carry characters a link encodes: {unsafe}"
    controls = offered[model_id(terminal_id, "codex-fake", "codex")]["info"]["params"]
    assert controls["model_controls"] == {
        "reasoning_effort": {
            "label": "Reasoning effort",
            "options": {value: effort(value) for value in ("low", "medium", "high")},
            "default": "medium",
        },
        "service_tier": {
            "label": "Service tier",
            "options": {
                "standard": {"label": "Standard", "params": {"service_tier": "standard"}},
                "fast": {"label": "Fast", "params": {"service_tier": "fast"}},
            },
        },
    }, f"the Codex model's efforts and tiers did not become its controls: {controls}"
    plain = offered[model_id(terminal_id, "codex-fake-mini", "codex")]["info"]["params"]
    assert plain["model_controls"] == {}, f"a model without efforts got controls: {plain}"


@each_agent
def test_a_turn_stores_the_agents_thinking_answer_and_token_use(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    prompt = f"say hello {uuid.uuid4().hex[:6]}"

    with person.client() as client:
        reply = _ask(client, terminal_id, native, prompt)

    folder = str(native_agent_terminal.terminal.home)
    assert "error" not in reply, f"the turn failed: {reply.get('error')}"
    assert reply["content"] == (
        f"{native.provider} heard: {prompt} [model {native.model}, folder {folder}]"
    ), f"the answer is not what the agent said for its model and folder: {reply['content']!r}"
    assert _output_text(reply, "reasoning") == THOUGHT, reply.get("output")
    assert reply["usage"] == native.usage, f"the token use was not stored: {reply.get('usage')}"


@each_agent
def test_a_tool_the_agent_ran_is_stored_with_its_result(native, make_user, connect):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        reply = _ask(client, terminal_id, native, "[tool] read it")

    calls = [item for item in reply["output"] if item["type"] == "function_call"]
    results = [item for item in reply["output"] if item["type"] == "function_call_output"]
    name, arguments = native.tool
    assert [(call["name"], call["status"]) for call in calls] == [(name, "completed")], reply
    assert json.loads(calls[0]["arguments"]).items() >= arguments.items(), calls
    assert [result["call_id"] for result in results] == [calls[0]["call_id"]], results
    assert NOTES in results[0]["output"][0]["text"], f"the tool's result was not stored: {results}"
    assert reply["content"] == f"The notes start with: {NOTES}", reply


@each_agent
@pytest.mark.parametrize("action", ["approve", "reject"])
def test_a_request_to_be_allowed_a_command_waits_for_the_person_and_follows_their_answer(
    native, action, make_user, connect, tool_permissions
):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        turn = _send(
            client,
            terminal_id,
            native,
            "[permission] clean up",
            params={"tool_approval_mode": "ask"},
        )
        asked = _pending_call(client, turn)
        answered = _resolve(client, turn, asked["call_id"], action=action)
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    outcome = native.allowed if action == "approve" else native.denied
    assert asked["name"] == native.asks_as, asked
    assert COMMAND in asked["arguments"], f"the person was not shown the command: {asked}"
    assert answered.status_code == 200, answered.text
    assert reply["content"] == f"Permission outcome: {outcome}", (
        f"the agent did not get the person's answer: {reply}"
    )


@pytest.mark.parametrize("native", [CLAUDE, CODEX], ids=lambda native: native.provider)
def test_in_auto_the_agent_runs_routine_commands_itself_and_asks_only_for_what_it_escalates(
    native, make_user, connect, auto_permissions
):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        auto = _send(
            client, terminal_id, native, "[escalate] tidy up", params={"tool_approval_mode": "auto"}
        )
        auto_asked, auto_reply = answer_every_request(client, auto)
        ask = _send(
            client, terminal_id, native, "[escalate] tidy up", params={"tool_approval_mode": "ask"}
        )
        ask_asked, ask_reply = answer_every_request(client, ask)

    assert commands_asked_about(auto_asked) == [COMMAND], (
        f"in Auto {native.provider} showed the person requests for "
        f"{commands_asked_about(auto_asked)} where only {COMMAND!r} was escalated: {auto_asked}"
    )
    assert [item["name"] for item in auto_asked] == [native.asks_as], auto_asked
    assert auto_reply["content"] == escalation_answer(SELF_APPROVED, native.allowed), (
        f"{native.provider} did not get the person's answer in Auto: {auto_reply.get('content')!r}"
    )
    runs = routine_runs(auto_reply)
    assert runs == [{"status": "completed", "output": ROUTINE_OUTPUT}], (
        f"the routine command {native.provider} approved itself is not shown once as run: {runs}"
    )
    assert commands_asked_about(ask_asked) == [ROUTINE, COMMAND], (
        f"with Ask for approval {native.provider} did not ask for each action: {ask_asked}"
    )
    assert ask_reply["content"] == escalation_answer(native.allowed, native.allowed), ask_reply


@each_agent
def test_an_agents_question_is_answered_through_the_question_card(native, make_user, connect):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        turn = _send(client, terminal_id, native, "[ask] style the button")
        asked = _pending_call(client, turn)
        answered = _resolve(
            client, turn, asked["call_id"], action="answer", answers={native.question_id: "amber"}
        )
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert asked["name"] == "ask_user", asked
    questions = json.loads(asked["arguments"])["questions"]
    assert [question["id"] for question in questions] == [native.question_id], questions
    assert QUESTION in questions[0]["question"], questions
    assert [option["label"] for option in questions[0]["options"]] == ["teal", "amber"], questions
    assert answered.status_code == 200, answered.text
    assert reply["content"] == "Colour answer: amber", (
        f"the answer did not reach the agent: {reply}"
    )


@each_agent
def test_a_failed_turn_shows_the_agents_reason(native, make_user, connect):
    """The reply's error is the agent's own reason, not its raw error object (open-webui#35381)."""
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        reply = _ask_failing(client, terminal_id, native, "[refuse] no")

    assert (reply.get("error") or {}).get("content") == REFUSAL, (
        f"the failed turn did not show the agent's reason: {reply}"
    )


def _interrupts(terminal: AgentTerminal, native: Native) -> list[dict]:
    """The messages by which each agent is told to stop its turn."""
    received = terminal.messages(native.provider)
    if native is CLAUDE:
        return [m for m in received if (m.get("request") or {}).get("subtype") == "interrupt"]
    if native is CODEX:
        return [m for m in received if m.get("method") == "turn/interrupt"]
    return [m for m in received if m.get("type") == "abort"]


@each_agent
def test_stop_interrupts_the_agent_and_the_chat_goes_on(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    interrupts_before = len(_interrupts(native_agent_terminal, native))

    with person.client() as client, connected(person) as tab:
        turn = _send(client, terminal_id, native, "[slow] big refactor", session_id=tab.sid)
        wait_for_streamed_text(tab, turn.chat_id, "Working on it... still going")
        stopped = client.post(f"/api/v1/chats/{turn.chat_id}/runs/cancel")
        assert stopped.status_code == 200, f"stopping the reply failed: {stopped.text}"
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
        follow = _ask(
            client,
            terminal_id,
            native,
            "smaller step then",
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )

    assert reply["content"] == "Working on it... still going", reply
    assert len(_interrupts(native_agent_terminal, native)) == interrupts_before + 1, (
        "the agent was not told to stop its turn"
    )
    assert follow.get("content", "").startswith(f"{native.provider} heard: smaller step then ["), (
        f"the chat could not go on after the stop: {follow}"
    )


def _steers(terminal: AgentTerminal, text: str) -> list[dict]:
    """The `turn/steer` requests Codex got that carry `text`."""
    return [
        message["params"]
        for message in terminal.messages(CODEX.provider)
        if message.get("method") == "turn/steer" and text in json.dumps(message)
    ]


def _turns_started(terminal: AgentTerminal, text: str) -> list[dict]:
    """The `turn/start` requests Codex got that carry `text`."""
    return [
        message["params"]
        for message in terminal.messages(CODEX.provider)
        if message.get("method") == "turn/start" and text in json.dumps(message)
    ]


def _queue(client: httpx.Client, terminal_id: str, turn: ChatTurn, text: str, **extra) -> ChatTurn:
    """Send `text` to Codex as the page does while the reply of `turn` still runs."""
    return _send(
        client,
        terminal_id,
        CODEX,
        text,
        chat_id=turn.chat_id,
        parent_id=turn.assistant_message_id,
        queue=True,
        **extra,
    )


def _wait_for_the_reply_to_be_started(client: httpx.Client, turn: ChatTurn) -> None:
    """Waits until the chat holds a reply started for a message sent while `turn` ran."""
    deadline = time.monotonic() + REPLY_TIMEOUT
    messages: dict = {}
    while time.monotonic() < deadline:
        messages = messages_of(client, turn.chat_id)
        asked = [messages[child] for child in messages[turn.assistant_message_id]["childrenIds"]]
        if any(message["role"] == "user" and message.get("childrenIds") for message in asked):
            return
        time.sleep(0.1)
    children = [messages[child] for child in messages[turn.assistant_message_id]["childrenIds"]]
    raise AssertionError(f"the message never got a reply while the agent worked: {children}")


def test_a_message_sent_while_codex_works_reaches_it_mid_turn_and_gets_what_it_does_next(
    make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    tag = uuid.uuid4().hex[:8]
    work, correction = f"[steer:{tag}] fix the parser", f"Edit parser.py, not lexer.py {tag}"

    try:
        with person.client() as client, connected(person) as tab:
            turn = _send(client, terminal_id, CODEX, work, session_id=tab.sid)
            running_after_its_read(tab, turn)
            # a reply stored in the same second reads as a branch, as in the resume tests
            after_the_second_of(messages_of(client, turn.chat_id)[turn.assistant_message_id])
            _queue(client, terminal_id, turn, correction)
            _wait_for_the_reply_to_be_started(client, turn)
            (native_agent_terminal.terminal.home / tag).write_text("")
            question, answer = answer_after(client, turn.chat_id, turn.assistant_message_id)
            first = wait_for_reply(client, turn, REPLY_TIMEOUT)
            chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
            after_the_second_of(answer)
            next_reply = _ask(
                client,
                terminal_id,
                CODEX,
                f"anything left? {tag}",
                chat_id=turn.chat_id,
                parent_id=answer["id"],
            )
    finally:
        (native_agent_terminal.terminal.home / tag).write_text("")

    steers = _steers(native_agent_terminal, correction)
    assert [part["text"] for steer in steers for part in steer["input"]] == [correction], (
        f"Codex was not given the message in its running turn: {steers}"
    )
    assert _turns_started(native_agent_terminal, correction) == [], (
        "the message was sent to Codex as a turn of its own instead of into the running one"
    )
    calls = [item for item in first["output"] if item["type"] == "function_call"]
    assert [call["status"] for call in calls] == ["completed"], (
        f"the reply that was running does not keep the file read Codex did: {first['output']}"
    )
    assert steered_answer(correction) not in first.get("content", "")
    assert question["content"] == correction, question
    assert (question.get("meta") or {}).get("status") != "pending", question
    assert "error" not in answer, f"the steered reply failed: {answer.get('error')}"
    assert answer["content"] == steered_answer(correction), (
        f"what Codex did after the message is not stored as its reply: {answer['content']!r}"
    )
    assert waiting_under(chat["history"]["messages"], turn.assistant_message_id) == []
    assert chat["history"]["currentId"] == answer["id"], (
        f"the chat does not end on the reply to the message: {chat['history']['currentId']}"
    )
    assert next_reply.get("content", "").startswith(f"codex heard: anything left? {tag} ["), (
        f"the person could not go on from the steered reply: {next_reply}"
    )
    ran_in = native_agent_terminal.conversations(CODEX.provider)[-2:]
    assert len(ran_in) == 2 and ran_in[0] == ran_in[1], (
        f"the next message did not go on in the conversation Codex was steered in: {ran_in}"
    )


def test_a_message_with_an_attachment_sent_while_codex_works_waits_for_its_next_turn(
    make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    tag = uuid.uuid4().hex[:8]
    work, follow_up = f"[steer:{tag}] fix the parser", f"Follow this brief {tag}"
    home = native_agent_terminal.terminal.home

    try:
        with person.client() as client, connected(person) as tab:
            uploaded = client.post(
                "/api/v1/files/",
                params={"process": "false"},
                files={"file": ("brief.txt", b"rename the lexer\n", "text/plain")},
            )
            assert uploaded.status_code == 200, f"uploading the file failed: {uploaded.text}"
            file_id = uploaded.json()["id"]
            turn = _send(client, terminal_id, CODEX, work, session_id=tab.sid)
            running_after_its_read(tab, turn)
            queued = _queue(
                client,
                terminal_id,
                turn,
                follow_up,
                message_files=[{"type": "file", "id": file_id, "name": "brief.txt"}],
            )
            # bounded: a text message is steered within this; this one must stay queued
            time.sleep(1.5)
            waiting = waiting_under(messages_of(client, turn.chat_id), turn.assistant_message_id)
            steered_meanwhile = _steers(native_agent_terminal, follow_up)
            (home / tag).write_text("")
            first = wait_for_reply(client, turn, REPLY_TIMEOUT)
            question, answer = answer_after(client, turn.chat_id, turn.assistant_message_id)
    finally:
        (home / tag).write_text("")

    assert [message["id"] for message in waiting] == [queued.user_message_id], (
        f"the message with an attachment did not wait while Codex worked: {waiting}"
    )
    assert steered_meanwhile == [] and _steers(native_agent_terminal, follow_up) == [], (
        "the message was given to Codex mid-turn without its attachment"
    )
    assert first["content"] == UNSTEERED, (
        f"Codex's turn did not finish as it was going: {first['content']!r}"
    )
    assert question["content"] == follow_up, question
    assert "error" not in answer, f"answering the waiting message failed: {answer.get('error')}"
    copy = home / f"{file_id}.txt"
    started = _turns_started(native_agent_terminal, follow_up)
    texts = [part["text"] for params in started for part in params["input"] if "text" in part]
    assert len(texts) == 1 and f"Attached files in this environment:\n{copy}" in texts[0], (
        f"the next turn did not give Codex the message together with its file: {texts}"
    )
    assert copy.read_text() == "rename the lexer\n", (
        "the attached file did not land in the terminal"
    )
    assert answer["content"].startswith(f"codex heard: {follow_up}"), answer["content"]


@each_agent
def test_the_next_message_resumes_the_agents_own_conversation(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        first = _send(client, terminal_id, native, "remember the word lantern")
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        second = _ask(
            client,
            terminal_id,
            native,
            "what was the word?",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=[
                {"role": "user", "content": "remember the word lantern"},
                {"role": "assistant", "content": first_reply["content"]},
            ],
        )

    assert "error" not in second, f"the second turn failed: {second.get('error')}"
    assert second["content"].startswith(f"{native.provider} heard: what was the word? ["), (
        f"a resumed conversation was sent the whole chat again: {second['content']!r}"
    )
    ran_in = native_agent_terminal.conversations(native.provider)[-2:]
    assert len(ran_in) == 2 and ran_in[0] == ran_in[1], (
        f"the second turn did not resume the conversation of the first: {ran_in}"
    )


def test_in_a_long_chat_the_next_message_resumes_the_conversation_stored_in_it(
    make_user, connect, native_agent_terminal, fat_chat
):
    person = make_user()
    terminal_id = connect(person)
    home = str(native_agent_terminal.terminal.home)
    fat = fat_chat(person, "fat-130mb", terminal_id=terminal_id, cwd=home)
    agent_reply = fat.manifest["agent_reply"]

    with person.client() as client:
        stored = client.get(f"/api/v1/chats/{fat.chat_id}")
        assert stored.status_code == 200, stored.text
        token = stored.json()["chat"]["history"]["messages"][agent_reply]["meta"]["agent"]
        session_id = jwt.decode(token, options={"verify_signature": False})["session_id"]
        reply = _ask(
            client,
            terminal_id,
            CLAUDE,
            "what did you find?",
            chat_id=fat.chat_id,
            parent_id=agent_reply,
        )

    assert "error" not in reply, f"the turn in the long chat failed: {reply.get('error')}"
    assert reply["content"].startswith("claude-code heard: what did you find? ["), (
        f"the agent was sent the whole long chat again: {reply['content'][:300]!r}"
    )
    assert native_agent_terminal.conversations("claude-code")[-1] == session_id, (
        f"the turn did not resume the conversation {session_id} stored in the long chat"
    )


def _stored_pending_call(instance, turn: ChatTurn) -> dict:
    """The agent's request once it is stored, read from the reply's own row so the wait loads
    nothing more of the long chat."""
    deadline = time.monotonic() + REPLY_TIMEOUT
    while time.monotonic() < deadline:
        rows = read_rows(
            instance,
            "SELECT output FROM chat_message WHERE id = :id",
            {"id": f"{turn.chat_id}-{turn.assistant_message_id}"},
        )
        output = rows[0]["output"] if rows else None
        output = (json.loads(output) if isinstance(output, str) else output) or []
        pending = [item for item in output if item.get("status") == "pending"]
        if pending:
            return pending[0]
        time.sleep(0.1)
    raise AssertionError("the agent never asked in the long chat")


def test_in_a_long_chat_an_agent_waiting_for_permission_leaves_the_server_idle(
    instance, make_user, connect, native_agent_terminal, fat_chat, tool_permissions
):
    person = make_user()
    terminal_id = connect(person)
    home = str(native_agent_terminal.terminal.home)
    fat = fat_chat(person, "fat-130mb", terminal_id=terminal_id, cwd=home)

    with person.client() as client:
        turn = _send(
            client,
            terminal_id,
            CLAUDE,
            "[permission] clean up",
            chat_id=fat.chat_id,
            parent_id=fat.manifest["agent_reply"],
            params={"tool_approval_mode": "ask"},
        )
        asked = _stored_pending_call(instance, turn)
        time.sleep(0.5)  # let post-commit flush and GC from the 130 MB turn settle
        started = instance.cpu_seconds()
        time.sleep(IDLE_SECONDS)  # nobody answers: the server only waits
        waiting_cpu = instance.cpu_seconds() - started
        answered = _resolve(client, turn, asked["call_id"], action="approve")
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert waiting_cpu < IDLE_CPU_BOUND, (
        f"while the agent waited {IDLE_SECONDS} s for permission in the 130 MB chat the server "
        f"burned {waiting_cpu:.2f} s of CPU; waiting should cost next to nothing"
    )
    assert answered.status_code == 200, answered.text
    assert reply["content"] == f"Permission outcome: {CLAUDE.allowed}", (
        f"the agent did not get the person's answer in the long chat: {reply}"
    )


@each_agent
def test_the_system_prompt_and_a_picture_reach_the_agent(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    system = f"Always answer in haiku {uuid.uuid4().hex[:6]}"
    question = "what is on this?"

    with person.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            files={"file": ("photo.png", base64.b64decode(UPLOADED_DATA), "image/png")},
        )
        assert uploaded.status_code == 200, uploaded.text
        file_id = uploaded.json()["id"]
        # The paperclip sends the uploaded picture by its file id, a temporary chat inline.
        seen = [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": PIXEL}},
            {"type": "image_url", "image_url": {"url": file_id}},
        ]
        reply = _ask(
            client,
            terminal_id,
            native,
            question,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": seen}],
        )

    assert "error" not in reply, f"the turn failed: {reply.get('error')}"
    received = native_agent_terminal.messages(native.provider)
    started = native_agent_terminal.started(native.provider)[-1]
    both = [PIXEL_DATA, UPLOADED_DATA]
    if native is CLAUDE:
        instructions = _option_after(started, "--append-system-prompt")
        blocks = [m for m in received if m.get("type") == "user"][-1]["message"]["content"]
        expected = [{"type": "base64", "media_type": "image/png", "data": data} for data in both]
        pictures = [block["source"] for block in blocks if block["type"] == "image"]
    elif native is CODEX:
        thread = [m for m in received if m.get("method") == "thread/start"][-1]["params"]
        turn = [m for m in received if m.get("method") == "turn/start"][-1]["params"]
        instructions = thread.get("developerInstructions")
        expected = [f"data:image/png;base64,{data}" for data in both]
        pictures = [part["url"] for part in turn["input"] if part["type"] == "image"]
    else:
        instructions = _option_after(started, "--append-system-prompt")
        expected = [{"type": "image", "mimeType": "image/png", "data": data} for data in both]
        pictures = [m for m in received if m.get("type") == "prompt"][-1]["images"]
    assert instructions == system, (
        f"{native.provider} did not get the system prompt as instructions: {instructions!r}"
    )
    assert pictures == expected, f"{native.provider} did not get both pictures (#33992): {pictures}"


def _upload_picture(client: httpx.Client, data: str) -> dict:
    """Upload a PNG and return it as the page keeps it on the user message."""
    uploaded = client.post(
        "/api/v1/files/", files={"file": ("photo.png", base64.b64decode(data), "image/png")}
    )
    assert uploaded.status_code == 200, f"uploading the picture failed: {uploaded.text}"
    file_id = uploaded.json()["id"]
    return {
        "type": "file",
        "id": file_id,
        "url": file_id,
        "name": "photo.png",
        "content_type": "image/png",
        "status": "uploaded",
    }


def _pictures_per_turn(terminal: AgentTerminal, native: Native) -> list[list[str]]:
    """The base64 data of the pictures each turn of the agent got, oldest first."""
    received = terminal.messages(native.provider)
    if native is CLAUDE:
        return [
            [
                block["source"]["data"]
                for block in message["message"]["content"]
                if block["type"] == "image"
            ]
            for message in received
            if message.get("type") == "user"
        ]
    if native is CODEX:
        return [
            [
                part["url"].split(",")[1]
                for part in message["params"]["input"]
                if part["type"] == "image"
            ]
            for message in received
            if message.get("method") == "turn/start"
        ]
    return [
        [image["data"] for image in message["images"]]
        for message in received
        if message.get("type") == "prompt"
    ]


@each_agent
def test_a_picture_attached_in_a_saved_chat_reaches_the_agent_with_its_message_only(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    turns_before = len(_pictures_per_turn(native_agent_terminal, native))

    with person.client() as client:
        first_picture = _upload_picture(client, PIXEL_DATA)
        second_picture = _upload_picture(client, UPLOADED_DATA)
        # a saved chat's request carries no messages; the upload stays on the user message
        first = _send(
            client,
            terminal_id,
            native,
            "what is on this?",
            messages=[],
            message_files=[first_picture],
        )
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        after_the_second_of(first_reply)
        second = _send(
            client,
            terminal_id,
            native,
            "anything else?",
            messages=[],
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        second_reply = wait_for_reply(client, second, REPLY_TIMEOUT)
        after_the_second_of(second_reply)
        third = _send(
            client,
            terminal_id,
            native,
            "and on this one?",
            messages=[],
            message_files=[second_picture],
            chat_id=first.chat_id,
            parent_id=second.assistant_message_id,
        )
        third_reply = wait_for_reply(client, third, REPLY_TIMEOUT)

    for reply in (first_reply, second_reply, third_reply):
        assert "error" not in reply, f"a turn failed: {reply.get('error')}"
    pictures = _pictures_per_turn(native_agent_terminal, native)[turns_before:]
    assert pictures == [[PIXEL_DATA], [], [UPLOADED_DATA]], (
        f"{native.provider} did not get each picture with its own message only "
        f"(open-webui/open-webui#34660): "
        f"{[[data[:16] for data in turn] for turn in pictures]}"
    )


def test_a_codex_turn_runs_with_the_models_default_effort_or_the_persons_pick(
    make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    codex = model_id(terminal_id, CODEX.model, CODEX.provider)

    def last_turn() -> dict:
        turns = [
            m for m in native_agent_terminal.messages("codex") if m.get("method") == "turn/start"
        ]
        return {key: turns[-1]["params"].get(key) for key in ("effort", "serviceTier")}

    with person.client() as client:
        _ask(client, terminal_id, CODEX, "with the defaults")
        by_default = last_turn()
        picked = {"reasoning_effort": "high", "service_tier": "fast"}
        _ask(
            client, terminal_id, CODEX, "with my picks", params={"model_controls": {codex: picked}}
        )
        by_pick = last_turn()
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": codex,
                "machine_id": terminal_id,
                "messages": [{"role": "user", "content": "with an effort it does not have"}],
                "stream": True,
                "params": {"model_controls": {codex: {"reasoning_effort": "extreme"}}},
            },
        )

    assert by_default == {"effort": "medium", "serviceTier": None}, (
        f"the turn did not run with the model's default effort: {by_default}"
    )
    assert by_pick == {"effort": "high", "serviceTier": "fast"}, (
        f"the person's picks did not reach the turn: {by_pick}"
    )
    assert refused.status_code == 400, (
        f"an effort the model does not offer was taken: {refused.text}"
    )
    assert "reasoning_effort" in refused.json()["detail"], refused.text


@each_agent
def test_switching_to_another_model_of_the_same_agent_resumes_its_session_and_folder(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    home = native_agent_terminal.terminal.home
    started_in = home / f"switch-{uuid.uuid4().hex[:6]}"
    started_in.mkdir()

    with person.client() as client:
        first = _send(
            client, terminal_id, native, "remember the word lantern", machine_cwd=str(started_in)
        )
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        assert "error" not in first_reply, f"the first turn failed: {first_reply.get('error')}"
        switched = replace(native, model=native.other_model)
        # the page names the terminal's current folder again with the next message
        second = _ask(
            client,
            terminal_id,
            switched,
            "what was the word?",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            machine_cwd=str(home),
            history=[
                {"role": "user", "content": "remember the word lantern"},
                {"role": "assistant", "content": first_reply["content"]},
            ],
        )

    assert second.get("content") == (
        f"{native.provider} heard: what was the word? "
        f"[model {native.other_model}, folder {started_in}]"
    ), f"the switched model did not go on in the agent's session and folder: {second}"
    ran_in = native_agent_terminal.conversations(native.provider)[-2:]
    assert len(ran_in) == 2 and ran_in[0] == ran_in[1], (
        f"switching the model started a new conversation of the agent: {ran_in}"
    )


def test_switching_to_another_agent_starts_that_agents_own_conversation(
    make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)

    with person.client() as client:
        first = _send(client, terminal_id, CLAUDE, "remember the word lantern")
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        second = _ask(
            client,
            terminal_id,
            CODEX,
            "what was the word?",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=[
                {"role": "user", "content": "remember the word lantern"},
                {"role": "assistant", "content": first_reply["content"]},
            ],
        )

    claude_session = native_agent_terminal.conversations("claude-code")[-1]
    codex_thread = native_agent_terminal.conversations("codex")[-1]
    assert "error" not in second, f"the turn with the other agent failed: {second.get('error')}"
    assert codex_thread != claude_session, (
        f"Codex was told to resume Claude Code's conversation {claude_session}"
    )
    # a new conversation is given the chat so far
    assert "remember the word lantern" in second["content"], (
        f"the other agent did not get the conversation so far: {second['content']!r}"
    )


def _effort_messages(terminal: AgentTerminal, native: Native) -> list[str]:
    """The reasoning efforts the agent was told to use, oldest first."""
    received = terminal.messages(native.provider)
    if native is CLAUDE:
        requests = [m.get("request") or {} for m in received if m.get("type") == "control_request"]
        return [
            r["settings"]["effortLevel"]
            for r in requests
            if r.get("subtype") == "apply_flag_settings"
        ]
    return [m["level"] for m in received if m.get("type") == "set_thinking_level"]


@pytest.mark.parametrize("native", [CLAUDE, PI], ids=lambda native: native.provider)
def test_the_reasoning_effort_reaches_the_agent_and_one_its_model_lacks_stops_the_reply(
    native, make_user, connect, native_agent_terminal
):
    person = make_user()
    terminal_id = connect(person)
    told_before = len(_effort_messages(native_agent_terminal, native))

    with person.client() as client:
        plain = _ask(client, terminal_id, native, "no effort set")
        told_plain = _effort_messages(native_agent_terminal, native)[told_before:]
        picked = _ask(
            client, terminal_id, native, "think hard", params={"reasoning_effort": "high"}
        )
        told_picked = _effort_messages(native_agent_terminal, native)[told_before:]
        lacking = _ask_failing(
            client, terminal_id, native, "think harder", params={"reasoning_effort": "max"}
        )

    assert "error" not in plain and told_plain == [], (
        f"an effort was set without one being picked: {told_plain}, {plain.get('error')}"
    )
    assert "error" not in picked, f"the turn with an effort failed: {picked.get('error')}"
    assert told_picked == ["high"], f"the picked effort did not reach the agent: {told_picked}"
    assert picked["content"].startswith(f"{native.provider} heard: think hard ["), picked
    assert (lacking.get("error") or {}).get("content") == effort_refusal("max", native.model), (
        f"an effort the model lacks did not stop the reply with the agent's reason: {lacking}"
    )
    assert not (lacking.get("content") or "").strip(), (
        f"the agent answered with an effort its model lacks: {lacking['content']!r}"
    )


def test_long_codex_chats_resume_regenerate_edit_and_fork_without_loading_turns(
    make_user, connect, native_agent_terminal
):
    """open-webui/open-webui#37013 (fix 00f0866619): Codex resume, regenerate, edit and forked chat
    pass `excludeTurns: true` so chats over 16 MiB do not fail, verify the forked turn with
    `thread/turns/list`, and still report the update error for older Codex."""
    person = make_user()
    terminal_id = connect(person)
    tag = uuid.uuid4().hex[:8]
    before = len(native_agent_terminal.messages("codex"))

    with person.client() as client:
        # 1. Start a Codex chat marked huge, then send a second turn (thread/resume).
        first = _send(client, terminal_id, CODEX, f"[huge-history] turn one {tag}")
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        assert "error" not in first_reply, f"first Codex turn failed: {first_reply}"
        after_the_second_of(first_reply)

        second = _send(
            client,
            terminal_id,
            CODEX,
            f"turn two {tag}",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        second_reply = wait_for_reply(client, second, REPLY_TIMEOUT)
        assert "error" not in second_reply, f"resuming huge Codex chat failed: {second_reply}"
        assert second_reply["content"].startswith(f"codex heard: turn two {tag} [")
        after_the_second_of(second_reply)

        # 2. Regenerate turn two (thread/fork at turn one + thread/turns/list).
        regen = _send(
            client,
            terminal_id,
            CODEX,
            f"turn two {tag}",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            regeneration_message_id=second.assistant_message_id,
        )
        regen_reply = wait_for_reply(client, regen, REPLY_TIMEOUT)
        assert "error" not in regen_reply, f"regenerating in huge Codex chat failed: {regen_reply}"
        assert regen_reply["content"].startswith(f"codex heard: turn two {tag} [")
        after_the_second_of(regen_reply)

        # 3. Edit turn two (new question branched off turn one's reply -> thread/fork).
        edited = _send(
            client,
            terminal_id,
            CODEX,
            f"turn two edited {tag}",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        edited_reply = wait_for_reply(client, edited, REPLY_TIMEOUT)
        assert "error" not in edited_reply, f"editing in huge Codex chat failed: {edited_reply}"
        assert edited_reply["content"].startswith(f"codex heard: turn two edited {tag} [")
        after_the_second_of(edited_reply)

        # 4. Fork the chat and continue it (thread/fork on copied history).
        forked = client.post(
            f"/api/v1/chats/{first.chat_id}/fork",
            json={"message_id": second.assistant_message_id},
        )
        assert forked.status_code == 200, f"forking chat failed: {forked.text}"
        forked_chat_id = forked.json()["id"]
        forked_history = client.get(f"/api/v1/chats/{forked_chat_id}").json()["chat"]["history"]
        forked_reply = _ask(
            client,
            terminal_id,
            CODEX,
            f"continued fork {tag}",
            chat_id=forked_chat_id,
            parent_id=forked_history["currentId"],
        )
        assert "error" not in forked_reply, (
            f"continuing a forked huge Codex chat failed: {forked_reply}"
        )
        assert forked_reply["content"].startswith(f"codex heard: continued fork {tag} [")

    received = native_agent_terminal.messages("codex")[before:]
    resumes = [m["params"] for m in received if m.get("method") == "thread/resume"]
    forks = [m["params"] for m in received if m.get("method") == "thread/fork"]
    turn_lists = [m["params"] for m in received if m.get("method") == "thread/turns/list"]
    assert resumes and all(p.get("excludeTurns") is True for p in resumes), (
        f"thread/resume did not send excludeTurns=True: {resumes}"
    )
    assert len(forks) == 3 and all(p.get("excludeTurns") is True for p in forks), (
        f"thread/fork did not send excludeTurns=True for regen/edit/fork: {forks}"
    )
    assert len(turn_lists) == 3 and all(
        (p.get("limit"), p.get("sortDirection"), p.get("itemsView")) == (1, "desc", "notLoaded")
        for p in turn_lists
    ), f"thread/turns/list did not check only the latest turn id: {turn_lists}"

    # 5. Nearby: older Codex that ignores lastTurnId still reports the update error.
    with person.client() as client:
        old_first = _send(client, terminal_id, CODEX, f"[old-codex] turn one {tag}")
        old_first_reply = wait_for_reply(client, old_first, REPLY_TIMEOUT)
        assert "error" not in old_first_reply, old_first_reply
        after_the_second_of(old_first_reply)
        old_second = _send(
            client,
            terminal_id,
            CODEX,
            f"turn two {tag}",
            chat_id=old_first.chat_id,
            parent_id=old_first.assistant_message_id,
        )
        old_second_reply = wait_for_reply(client, old_second, REPLY_TIMEOUT)
        assert "error" not in old_second_reply, old_second_reply
        after_the_second_of(old_second_reply)
        old_regen = _ask_failing(
            client,
            terminal_id,
            CODEX,
            f"turn two {tag}",
            chat_id=old_first.chat_id,
            parent_id=old_first.assistant_message_id,
            regeneration_message_id=old_second.assistant_message_id,
        )

    assert "Update Codex to regenerate or edit earlier messages in this chat" in str(
        (old_regen.get("error") or {}).get("content")
    ), f"older Codex did not show the update error: {old_regen}"
