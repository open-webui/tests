"""Journey: a coding agent installed in a terminal is offered as models and runs a chat turn there.

New on dev for 0.13.1 (6ef26be29, a2845c9e6 and their follow-ups, titled `refac`). An admin's
terminal connection that a person can use lists that terminal's installed coding agents as
models, `agent:<terminal>:<agent>:<model>`, in `/api/models` when the page asks for that
terminal, and only then. A chat with one runs the agent in the terminal: the terminal discovers
and starts it, Open WebUI speaks the Agent Client Protocol with it over the terminal's agent
socket, and the agent's thinking, tool calls and answer are stored as the reply. A permission
request asks the person (unless the chat has full access), a question goes through the question
card, and the next message resumes the agent's own session. A new agent chat takes its first
message as its title (18f7633af), and the task model titles it as for any model, also when the
page created the chat before sending, as it does with a terminal picked
(open-webui/open-webui#33970). As in any chat, an attached file reaches the agent (copied into
its terminal, with the path in the prompt), the chat's system prompt reaches it as instructions,
and Stop cancels the agent's turn while the chat goes on. The agent here is
`harness/fake_acp_agent.py`, run by a real Open Terminal as its OpenCode agent.

Discriminates: passes on dev 241c8c0e4. Mutations in a backend copy, each turning only the named
tests red: discovery returning no models (the listing, chat and stranger tests); the access
check in `resolve_terminal_connection` skipped (the stranger listing test); the ACP client
allowing every permission request (the reject and someone-else tests); every agent request
asking even with full access (the full access test); `resume` dropped from the session options
(the continue test); the first-message title for agent chats removed (the title test); the
attached-files note dropped from the prompt (the attachment test); empty instructions (the
system prompt test); no cancel sent to the agent on Stop (the stop test). The page-created chat
title test passes with the fix for #33970 on dev 553b18a34 and fails on dev 553b18a34 (the chat
keeps "New Chat": the agent run skips the post-reply title task).

The rules around a turn: a model id that names no agent model is refused ("Invalid agent model");
an agent does not run in a temporary chat; a picture sent to an agent
that takes none ends the reply with the reason; a request of the agent takes one answer, of its own
kind. The agent's session belongs to the reply it was stored on: a message sent from an earlier
reply resumes that reply's session, and a cloned chat starts a session of its own that is given the
conversation so far. Opening an agent chat whose stored chat names no model, terminal or folder
fills them in from the session.
Discriminates (these tests): pass on dev c15f28649; each fails alone under its mutation in a
backend copy: the id shape check dropped; the saved-chat check dropped; the ACP image check
dropped; the kind check and the pending check of an agent request
dropped (the once-and-in-kind test, the kind check also the question card test); the chat's most
recent session resumed wherever the message is sent from (the earlier-reply test); a session token
of another chat accepted (the clone test); the selections not filled on open (the opening test).

Until dev 1782e9bc5 the server refused a message sent from an earlier point of an agent
conversation ("Agent history cannot be branched in place"). That commit reads the agent's
session from the chain of stored messages and dropped the refusal, so its test went with it. The
page still offers no way to branch an agent conversation, which
e2e/tools/test_terminal_coding_agents.py pins.

New for 0.13.4: a message sent with another model of the same agent goes on in its session
(1782e9bc5, in the continue test), and the reasoning effort of the chat's advanced parameters is
set as the session's `thought_level` option, one the model does not offer ending the reply before
the prompt (121bc0ec5). Discriminates: pass on dev 485103cde; in a backend copy the continue test
fails with the model added to the keys a resumed session must match, the effort test with the
effort never read from the parameters.

Since c82ceaf1f a reply of an agent can be regenerated. An agent that cannot copy part of its
conversation (OpenCode, as here) is then asked in a new session given the conversation up to that
reply, since its old session already holds the reply being replaced. Discriminates: passes on dev
c82ceaf1f; in a backend copy of it that keeps resuming the old session on a regeneration the
regeneration test goes red. Open WebUI tells such a branch apart by whole-second timestamps, so
the continue test sends its second message only after the second the first reply was stored in.

With the terminal's Chat Uploads on Filesystem the page writes an attached file into the terminal
and keeps it on the message only, never in the request's files, so the agent was never told its
path (open-webui/open-webui#34652, since a2845c9e6 in 0.13.1). The filesystem test sends it that
way: the agent is told the path once, the next message does not repeat it, a file of another
terminal is refused, and an API client that sends the file on the request alone, with no stored
message, still gets it to the agent. Discriminates: passes with the fix on dev 2e0e9f25c; fails
on dev 2e0e9f25c (the prompt carries no path).

New for 0.13.4 ("Coding agents as chat models"): any ACP agent an admin adds to Open Terminal with
`OPEN_TERMINAL_ACP_AGENTS` works as a chat model. The stand-in is added as `harbour`: it is offered
as `acp-harbour/<model>` next to Grok, answers with the picked model through its own command, and
the next message continues its session. Auto for tool permissions lets Grok approve routine
actions with its own review, so the person is asked only about what it escalates, while an added
agent keeps asking for each action under the default engine, and the Decisions API engine reviews
its requests as it does any tool call. Each turn (`[escalate]`) runs a routine command, then a
risky one; with Ask for approval Grok asks for both. A real Open Terminal runs the stand-in as its
Grok and as the added agent (`grok_and_added_agent_terminal`).
Discriminates: these pass on dev f80a4f782 with Open Terminal 0.18.1. Mutations in a backend copy:
the agent always started as for Ask fails the Grok case; every agent request approved without
asking in Auto fails both Auto tests and the Decisions test; no runner for added `acp-` agents
fails the added agent test, its Auto case and the Decisions test; the Decisions engine skipped for
agent requests fails the Decisions test.

New for 0.13.5 ("Steer a coding agent while it works"): Claude Code and Codex take a message sent
while they work (pinned in test_terminal_native_coding_agents.py); an ACP agent takes none during
its turn, so the docs have it answer the message after the turn. The message waits in the chat
while the agent works and is then answered in the agent's own session.
Discriminates: passes on dev 0540fd80d; fails in a backend copy whose turn for waiting messages
drops the terminal it ran on (the message is never answered).
"""

from __future__ import annotations

import json
import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.chat import ChatTurn, send_message, wait_for_reply
from harness.coding_agent import (
    ADDED_PROVIDER,
    DEEP,
    FAST,
    AgentTerminal,
    connect_agent_terminal,
    model_id,
)
from harness.fake_acp_agent import (
    REFUSAL,
    RISKY,
    ROUTINE,
    ROUTINE_OUTPUT,
    SELF_APPROVED,
    UNSTEERED,
    escalation_answer,
)
from harness.listener import ReceivedRequest, json_answer
from harness.socket_client import connected
from harness.terminal_server import TERMINAL_SERVERS_CONFIG
from harness.upstream import MOCK_MODEL_ID
from integration.chat.test_queued_message_steering import answer_after, messages_of, waiting_under

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
REPLY_TIMEOUT = 60.0


@pytest.fixture
def connect(admin, preserve, agent_terminal: AgentTerminal):
    """`connect(*people, **fields)` saves a connection to the agent terminal for those people."""
    preserve(TERMINAL_SERVERS_CONFIG)
    return lambda *people, **fields: connect_agent_terminal(
        admin, agent_terminal, *people, **fields
    )


@pytest.fixture
def connect_grok_and_added(admin, preserve, grok_and_added_agent_terminal: AgentTerminal):
    """`connect(*people)` saves a connection to the terminal with Grok and the added agent."""
    preserve(TERMINAL_SERVERS_CONFIG)
    return lambda *people: connect_agent_terminal(admin, grok_and_added_agent_terminal, *people)


@pytest.fixture
def tool_permissions(admin, preserve):
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, f"switching tool permissions on failed: {saved.text}"


def save_chat_settings(admin, **changes) -> None:
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
    assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"


@pytest.fixture
def auto_permissions(admin, preserve):
    """Tool Permissions with Auto offered, reviewed by the default engine."""
    preserve(CHAT_CONFIG)
    save_chat_settings(
        admin,
        ENABLE_TOOL_PERMISSIONS=True,
        ENABLE_TOOL_PERMISSIONS_AUTO=True,
        TOOL_PERMISSIONS_AUTO_ENGINE="",
    )


def risky_when_it_removes(request: ReceivedRequest):
    """The reviewer rates a call risky when it removes something."""
    evidence = json.loads(request.json()["input"])
    probability = 0.9 if "rm -rf" in json.dumps(evidence["arguments"]) else 0.1
    answer = {"type": "predicate", "name": "requires_confirmation", "probability": probability}
    return json_answer({"answers": [answer]})


def agent_models(client: httpx.Client, terminal_id: str | None) -> list[dict]:
    params = {"machine_id": terminal_id} if terminal_id else {}
    listed = client.get("/api/models", params=params)
    assert listed.status_code == 200, f"the model list failed: {listed.text}"
    return [model for model in listed.json()["data"] if model["id"].startswith("agent:")]


def ask_agent(
    client: httpx.Client, terminal_id: str, text: str, model: str = FAST, **extra
) -> ChatTurn:
    return send_message(
        client, text, model=model_id(terminal_id, model), machine_id=terminal_id, **extra
    )


def stored(client: httpx.Client, turn: ChatTurn) -> dict:
    chat = client.get(f"/api/v1/chats/{turn.chat_id}")
    assert chat.status_code == 200, chat.text
    return chat.json()["chat"]["history"]["messages"][turn.assistant_message_id]


def failed_reply(client: httpx.Client, turn: ChatTurn) -> dict:
    """The stored reply of a turn the agent fails, once its error is stored as well."""
    reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
    deadline = time.monotonic() + REPLY_TIMEOUT
    # The reply is stored as done a moment before its error.
    while not reply.get("error") and time.monotonic() < deadline:
        time.sleep(0.1)
        reply = stored(client, turn)
    return reply


def pending_call(client: httpx.Client, turn: ChatTurn) -> dict:
    """The agent request waiting for the person, once it is stored."""
    deadline = time.monotonic() + REPLY_TIMEOUT
    message: dict = {}
    while time.monotonic() < deadline:
        message = stored(client, turn)
        pending = [item for item in message.get("output") or [] if item.get("status") == "pending"]
        if pending:
            return pending[0]
        assert not message.get("done"), f"the reply ended without asking: {message}"
        time.sleep(0.1)
    raise AssertionError(f"the agent never asked; last stored state: {message}")


def resolve(client: httpx.Client, turn: ChatTurn, call_id: str, **answer) -> httpx.Response:
    return client.post(
        f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
        json={"call_id": call_id, **answer},
    )


def answer_every_request(
    client: httpx.Client, turn: ChatTurn, action: str = "approve"
) -> tuple[list[dict], dict]:
    """Answer each request the person is shown with `action` until the reply is done.

    Returns the requests in the order they were shown, and the finished reply."""
    asked: list[dict] = []
    deadline = time.monotonic() + REPLY_TIMEOUT
    message: dict = {}
    while time.monotonic() < deadline:
        message = stored(client, turn)
        seen = {item["call_id"] for item in asked}
        for item in message.get("output") or []:
            if item.get("status") == "pending" and item["call_id"] not in seen:
                asked.append(item)
                answered = resolve(client, turn, item["call_id"], action=action)
                assert answered.status_code == 200, f"answering {item} failed: {answered.text}"
        if message.get("done"):
            return asked, message
        time.sleep(0.1)
    raise AssertionError(f"the reply never finished; last stored state: {message}")


def commands_asked_about(asked: list[dict]) -> list[str]:
    """Which of the routine and the risky command each request showed the person."""
    return [
        command for item in asked for command in (ROUTINE, RISKY) if command in item["arguments"]
    ]


def routine_runs(reply: dict) -> list[dict]:
    """The steps of the reply that show the routine command, with their stored output."""
    outputs = {
        item["call_id"]: "".join(part.get("text", "") for part in item.get("output") or [])
        for item in reply.get("output") or []
        if item["type"] == "function_call_output"
    }
    return [
        {"status": item["status"], "output": outputs.get(item["call_id"], "")}
        for item in reply.get("output") or []
        if item["type"] == "function_call" and ROUTINE in item["arguments"]
    ]


def running_after_its_read(tab, turn: ChatTurn) -> None:
    """Waits until the person's tab shows the file read of a `[steer:<name>]` turn."""
    deadline = time.monotonic() + REPLY_TIMEOUT
    events: list[dict] = []
    while time.monotonic() < deadline:
        events = tab.events_of(turn.chat_id)
        snapshots = [
            event["data"]
            for event in events
            if event.get("type") == "chat:completion" and isinstance(event.get("data"), dict)
        ]
        assert not any(data.get("done") for data in snapshots), (
            "the reply ended before the test let it"
        )
        snapshot_items = [item for data in snapshots for item in data.get("output") or []]
        streamed_items = [
            event["data"]["item"]
            for event in events
            if event.get("type") == "response:completion"
            and isinstance(event.get("data"), dict)
            and event["data"].get("type")
            in ("response.output_item.added", "response.output_item.done")
            and isinstance(event["data"].get("item"), dict)
        ]
        if any(
            item.get("type") == "function_call_output"
            for item in (*snapshot_items, *streamed_items)
        ):
            return
        time.sleep(0.05)
    raise AssertionError(f"the tab never showed the agent's file read: {events[-5:]}")


def wait_for_streamed_text(tab, chat_id: str, expected: str, timeout: float = 30.0) -> None:
    """Waits until the tab received `expected`, whether as snapshots or incremental deltas."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events = tab.events_of(chat_id)
        for event in events:
            data = event.get("data") if isinstance(event.get("data"), dict) else {}
            if event.get("type") == "chat:completion" and data.get("content") == expected:
                return
        deltas = [
            event["data"]
            for event in events
            if event.get("type") == "response:completion"
            and isinstance(event.get("data"), dict)
            and event["data"].get("type") == "response.output_text.delta"
        ]
        deltas.sort(key=lambda data: data.get("sequence", 0))
        if "".join(data.get("delta", "") for data in deltas) == expected:
            return
        time.sleep(0.05)
    raise AssertionError(
        f"the tab never received streamed text {expected!r} within {timeout}s: "
        f"{tab.events_of(chat_id)[-5:]}"
    )


def after_the_second_of(message: dict) -> None:
    """Waits out the second a reply was stored in, as a person's next message always does."""
    # Open WebUI tells a reply that resumed a session from an older one by whole-second timestamps
    while time.time() < message["timestamp"] + 1:
        time.sleep(0.05)


def output_text(message: dict, kind: str) -> str:
    return "".join(
        part.get("text", "")
        for item in message.get("output") or []
        if item.get("type") == kind
        for part in item.get("content") or []
    )


def test_picking_a_terminal_lists_its_installed_agents_models(make_user, connect, agent_terminal):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        without_terminal = agent_models(client, None)
        listed = agent_models(client, terminal["id"])

    assert without_terminal == [], (
        f"agent models showed without a terminal picked: {without_terminal}"
    )
    by_id = {model["id"]: model for model in listed}
    assert set(by_id) == {model_id(terminal["id"], FAST), model_id(terminal["id"], DEEP)}, (
        f"the terminal's agent models were not listed as expected: {sorted(by_id)}"
    )
    fast = by_id[model_id(terminal["id"], FAST)]
    assert fast["name"] == f"opencode/{FAST}", fast
    # the page keeps agent models out of the base model pickers by this marker (d903b4ac0)
    owners = {model["owned_by"] for model in listed}
    assert owners == {"machine"}, f"agent models are not marked as machine models: {owners}"
    assert fast["agent"] == {"machine_id": terminal["id"], "provider": "opencode", "model": FAST}
    # the terminal knows the other agents too, but none of them is installed there
    assert {model["agent"]["provider"] for model in listed} == {"opencode"}


def test_a_person_without_access_to_the_terminal_gets_no_agent_models_and_cannot_chat_with_one(
    make_user, connect, agent_terminal
):
    owner, stranger = make_user(), make_user()
    terminal = connect(owner)

    with owner.client() as client:
        assert agent_models(client, terminal["id"]), "the person with access saw no agent models"
    prompts_before = len(agent_terminal.received("session/prompt"))
    with stranger.client() as client:
        listed = agent_models(client, terminal["id"])
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": model_id(terminal["id"]),
                "machine_id": terminal["id"],
                "messages": [{"role": "user", "content": "use their agent"}],
                "stream": True,
            },
        )

    assert listed == [], f"someone without access to the terminal saw its agents: {listed}"
    assert refused.status_code == 400, f"the stranger's agent chat was not refused: {refused.text}"
    assert "unavailable" in refused.json()["detail"], refused.text
    assert len(agent_terminal.received("session/prompt")) == prompts_before, (
        "the agent ran a turn for someone without access to the terminal"
    )


def test_a_switched_off_terminal_offers_no_agents(make_user, connect):
    person = make_user()
    terminal = connect(person, enabled=False)

    with person.client() as client:
        listed = agent_models(client, terminal["id"])
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": model_id(terminal["id"]),
                "machine_id": terminal["id"],
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )

    assert listed == [], f"a switched-off terminal still offered agents: {listed}"
    assert refused.status_code == 400, refused.text


def test_a_chat_with_an_agent_model_stores_its_thinking_answer_and_usage(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    prompt = f"say hello {uuid.uuid4().hex[:6]}"

    with person.client() as client:
        turn = ask_agent(client, terminal["id"], prompt, model=DEEP)
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    folder = str(agent_terminal.terminal.home)
    assert "error" not in reply, f"the agent turn failed: {reply.get('error')}"
    assert reply["content"] == f"Agent heard: {prompt} [model {DEEP}, folder {folder}]", reply
    assert output_text(reply, "message") == reply["content"]
    assert output_text(reply, "reasoning") == "Thinking it over.", reply.get("output")
    assert reply["usage"] == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    assert agent_terminal.received("session/set_model")[-1]["modelId"] == DEEP


def test_the_reply_streams_to_the_persons_open_tabs(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client, connected(person) as tab:
        turn = ask_agent(client, terminal["id"], "stream please", session_id=tab.sid)
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
        final = tab.wait_for(turn.chat_id, "chat:completion", done=True)

    assert final["data"]["content"] == reply["content"], final
    live = [
        event
        for event in tab.events_of(turn.chat_id)
        if (event.get("type") == "chat:completion" and not event["data"].get("done"))
        or (
            event.get("type") == "response:completion"
            and isinstance(event.get("data"), dict)
            and event["data"].get("type")
            in ("response.output_text.delta", "response.reasoning_text.delta")
        )
    ]
    assert live, "the tab got the agent's reply only once it was finished"


def test_the_next_message_continues_the_agents_own_session(make_user, connect, agent_terminal):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        first = ask_agent(client, terminal["id"], "remember the word lantern")
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        session = agent_terminal.received("session/new")[-1]
        started = agent_terminal.received("session/prompt")[-1]["sessionId"]
        after_the_second_of(first_reply)
        second = ask_agent(
            client,
            terminal["id"],
            "what was the word?",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            history=[
                {"role": "user", "content": "remember the word lantern"},
                {"role": "assistant", "content": first_reply["content"]},
            ],
        )
        second_reply = wait_for_reply(client, second, REPLY_TIMEOUT)
        loads = agent_terminal.received("session/load")
        # another model of the same agent goes on in the same session
        third = ask_agent(
            client,
            terminal["id"],
            "and in one word?",
            model=DEEP,
            chat_id=first.chat_id,
            parent_id=second.assistant_message_id,
        )
        third_reply = wait_for_reply(client, third, REPLY_TIMEOUT)

    assert session["cwd"] == str(agent_terminal.terminal.home)
    assert loads and loads[-1]["sessionId"] == started, (
        f"the second turn did not resume the agent's session {started}: {loads}"
    )
    assert second_reply["content"].startswith("Agent heard: what was the word? ["), (
        f"a resumed session was sent the whole conversation again: {second_reply['content']}"
    )
    switched = agent_terminal.received("session/load")[len(loads) :]
    assert [load["sessionId"] for load in switched] == [started], (
        f"switching to {DEEP} did not resume the agent's session {started}: {switched}"
    )
    assert third_reply.get("content", "").startswith(
        f"Agent heard: and in one word? [model {DEEP}, "
    ), f"the switched model did not go on in the session: {third_reply}"


def test_an_agent_tool_call_is_stored_as_a_tool_call_with_its_result(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        reply = wait_for_reply(
            client, ask_agent(client, terminal["id"], "[tool] read it"), REPLY_TIMEOUT
        )

    calls = [item for item in reply["output"] if item["type"] == "function_call"]
    results = [item for item in reply["output"] if item["type"] == "function_call_output"]
    assert [call["name"] for call in calls] == ["Read notes.txt"], reply
    assert json.loads(calls[0]["arguments"]) == {"path": "notes.txt"}
    assert calls[0]["status"] == "completed"
    assert [result["call_id"] for result in results] == [calls[0]["call_id"]]
    assert "first line of notes" in results[0]["output"][0]["text"], results
    assert reply["content"] == "The notes start with: first line of notes"


@pytest.mark.parametrize(("action", "outcome"), [("approve", "allow-it"), ("reject", "deny-it")])
def test_an_agent_permission_request_waits_for_the_person_and_follows_their_answer(
    make_user, connect, tool_permissions, action, outcome
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        turn = ask_agent(
            client, terminal["id"], "[permission] clean up", params={"tool_approval_mode": "ask"}
        )
        asked = pending_call(client, turn)
        answered = resolve(client, turn, asked["call_id"], action=action)
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert asked["name"] == "agent_tool", asked
    assert json.loads(asked["arguments"])["rawInput"] == {"command": "rm -rf build"}, asked
    assert answered.status_code == 200, answered.text
    assert reply["content"] == f"Permission outcome: {outcome}", reply


def test_with_full_access_an_agent_permission_request_is_allowed_without_asking(
    make_user, connect, tool_permissions
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        turn = ask_agent(
            client, terminal["id"], "[permission] clean up", params={"tool_approval_mode": "full"}
        )
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert reply["content"] == "Permission outcome: allow-it", reply
    approvals = [item for item in reply["output"] if item.get("name") == "agent_tool"]
    assert [item["status"] for item in approvals] == ["completed"], approvals


def test_an_agent_added_with_open_terminal_acp_agents_is_offered_and_chats_like_any_agent(
    make_user, connect_grok_and_added, grok_and_added_agent_terminal
):
    person = make_user()
    terminal = connect_grok_and_added(person)
    added = model_id(terminal["id"], DEEP, ADDED_PROVIDER)
    first_prompt = f"remember the word lantern {uuid.uuid4().hex[:6]}"

    with person.client() as client:
        listed = agent_models(client, terminal["id"])
        first = send_message(client, first_prompt, model=added, machine_id=terminal["id"])
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        started = grok_and_added_agent_terminal.received("session/prompt")[-1]["sessionId"]
        after_the_second_of(first_reply)
        second = send_message(
            client,
            "what was the word?",
            model=added,
            machine_id=terminal["id"],
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        second_reply = wait_for_reply(client, second, REPLY_TIMEOUT)

    names = {model["name"] for model in listed}
    assert names == {
        f"grok/{FAST}",
        f"grok/{DEEP}",
        f"{ADDED_PROVIDER}/{FAST}",
        f"{ADDED_PROVIDER}/{DEEP}",
    }, f"the added agent was not offered next to Grok as the docs name it: {sorted(names)}"
    folder = str(grok_and_added_agent_terminal.terminal.home)
    assert "error" not in first_reply, f"the added agent's turn failed: {first_reply.get('error')}"
    assert first_reply["content"] == (
        f"Agent heard: {first_prompt} [model {DEEP}, folder {folder}]"
    ), f"the added agent did not answer with the picked model: {first_reply['content']!r}"
    assert output_text(first_reply, "reasoning") == "Thinking it over.", first_reply.get("output")
    assert first_reply["usage"] == {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
    log = grok_and_added_agent_terminal.log()
    prompted = {
        entry["pid"]
        for entry in log
        if first_prompt in json.dumps((entry.get("received") or {}).get("params"))
    }
    launches = [
        entry["started"] for entry in log if entry["pid"] in prompted and "started" in entry
    ]
    # the added agent's command has no arguments, where Grok gets `agent stdio`
    assert launches == [[]], f"the turn did not run the added agent's own command: {launches}"
    loads = grok_and_added_agent_terminal.received("session/load")
    assert loads and loads[-1]["sessionId"] == started, (
        f"the next message did not continue the added agent's session {started}: {loads}"
    )
    assert second_reply.get("content", "").startswith("Agent heard: what was the word? ["), (
        f"the added agent's next message did not go on in its session: {second_reply}"
    )


@pytest.mark.parametrize(
    ("provider", "asked_in_auto", "routine_outcome"),
    [
        pytest.param("grok", [RISKY], SELF_APPROVED, id="grok-reviews-itself"),
        pytest.param(ADDED_PROVIDER, [ROUTINE, RISKY], "allow-it", id="added-agent-asks"),
    ],
)
def test_in_auto_grok_asks_only_for_what_it_escalates_and_other_acp_agents_ask_for_each_action(
    make_user, connect_grok_and_added, auto_permissions, provider, asked_in_auto, routine_outcome
):
    person = make_user()
    terminal = connect_grok_and_added(person)
    agent = model_id(terminal["id"], FAST, provider)

    with person.client() as client:
        auto = send_message(
            client,
            "[escalate] tidy up",
            model=agent,
            machine_id=terminal["id"],
            params={"tool_approval_mode": "auto"},
        )
        auto_asked, auto_reply = answer_every_request(client, auto)
        ask = send_message(
            client,
            "[escalate] tidy up",
            model=agent,
            machine_id=terminal["id"],
            params={"tool_approval_mode": "ask"},
        )
        ask_asked, ask_reply = answer_every_request(client, ask)

    assert commands_asked_about(auto_asked) == asked_in_auto, (
        f"in Auto {provider} showed the person requests for "
        f"{commands_asked_about(auto_asked)}: {auto_asked}"
    )
    assert [item["name"] for item in auto_asked] == ["agent_tool"] * len(asked_in_auto)
    assert auto_reply["content"] == escalation_answer(routine_outcome, "allow-it"), (
        f"{provider} did not get the person's answer in Auto: {auto_reply.get('content')!r}"
    )
    runs = routine_runs(auto_reply)
    assert {"status": "completed", "output": ROUTINE_OUTPUT} in runs, (
        f"the routine command {provider} ran in Auto is not shown with its output: {runs}"
    )
    assert commands_asked_about(ask_asked) == [ROUTINE, RISKY], (
        f"with Ask for approval {provider} did not ask for each action: {ask_asked}"
    )
    assert ask_reply["content"] == escalation_answer("allow-it", "allow-it"), ask_reply


def test_in_auto_the_decisions_engine_reviews_an_added_acp_agents_requests(
    make_user, admin, connect_grok_and_added, auto_permissions, listener
):
    listener.route("POST", "/v1/decisions", risky_when_it_removes)
    save_chat_settings(
        admin,
        TOOL_PERMISSIONS_AUTO_ENGINE="decisions",
        TOOL_PERMISSIONS_AUTO_DECISIONS_API_BASE_URL=f"{listener.base_url}/v1",
        TOOL_PERMISSIONS_AUTO_DECISIONS_API_KEY="sk-reviewer-test",
        TOOL_PERMISSIONS_AUTO_DECISIONS_MODEL="reviewer-model",
        TOOL_PERMISSIONS_AUTO_DECISIONS_THRESHOLD=0.5,
    )
    person = make_user()
    terminal = connect_grok_and_added(person)

    with person.client() as client:
        turn = send_message(
            client,
            "[escalate] tidy up",
            model=model_id(terminal["id"], FAST, ADDED_PROVIDER),
            machine_id=terminal["id"],
            params={"tool_approval_mode": "auto"},
        )
        asked, reply = answer_every_request(client, turn)

    reviewed = [
        json.loads(request.json()["input"])["arguments"]
        for request in listener.requests_to("/v1/decisions")
    ]
    assert len(reviewed) == 2, f"the reviewer did not rate both of the agent's actions: {reviewed}"
    assert commands_asked_about(asked) == [RISKY], (
        f"under the Decisions engine the person was asked about {commands_asked_about(asked)}"
    )
    assert reply["content"] == escalation_answer("allow-it", "allow-it"), reply.get("content")


def test_someone_else_cannot_answer_an_agents_permission_request(
    make_user, connect, tool_permissions
):
    person, stranger = make_user(), make_user()
    terminal = connect(person, stranger)

    with person.client() as client:
        turn = ask_agent(
            client, terminal["id"], "[permission] clean up", params={"tool_approval_mode": "ask"}
        )
        asked = pending_call(client, turn)
        with stranger.client() as other:
            meddled = resolve(other, turn, asked["call_id"], action="approve")
        still = [i for i in stored(client, turn)["output"] if i.get("call_id") == asked["call_id"]]
        resolve(client, turn, asked["call_id"], action="reject")
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert meddled.status_code in (401, 403, 404), (
        f"someone else answered the agent's request: {meddled.status_code} {meddled.text}"
    )
    assert still[0]["status"] == "pending", still
    assert reply["content"] == "Permission outcome: deny-it", reply


def test_an_agent_question_is_answered_through_the_question_card(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        turn = ask_agent(client, terminal["id"], "[ask] style the button")
        asked = pending_call(client, turn)
        wrong = resolve(client, turn, asked["call_id"], action="approve")
        answered = resolve(
            client, turn, asked["call_id"], action="answer", answers={"colour": "amber"}
        )
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert asked["name"] == "ask_user", asked
    questions = json.loads(asked["arguments"])["questions"]
    assert [q["id"] for q in questions] == ["colour"], questions
    assert "Which colour should the button be?" in questions[0]["question"], questions
    assert [o["label"] for o in questions[0]["options"]] == ["teal", "amber"], questions
    assert wrong.status_code == 400, f"a question was approved instead of answered: {wrong.text}"
    assert answered.status_code == 200, answered.text
    assert reply["content"] == "Colour answer: amber", reply


def test_an_agent_that_refuses_the_prompt_shows_its_error(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        reply = failed_reply(client, ask_agent(client, terminal["id"], "[refuse] no"))

    assert (reply.get("error") or {}).get("content") == REFUSAL, reply


def test_an_agent_that_crashes_mid_turn_ends_the_reply_with_an_error(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        reply = failed_reply(client, ask_agent(client, terminal["id"], "[crash] go"))

    assert reply.get("error"), f"a crashed agent left no error on the reply: {reply}"
    assert "3" in reply["error"]["content"], reply["error"]
    assert all(
        item.get("status") not in ("pending", "in_progress") for item in reply.get("output") or []
    )


def test_an_agent_that_is_not_installed_in_the_terminal_is_refused(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": model_id(terminal["id"], "some-model", provider="gemini"),
                "machine_id": terminal["id"],
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        works = wait_for_reply(client, ask_agent(client, terminal["id"], "hello"), REPLY_TIMEOUT)

    assert refused.status_code == 400, f"a missing agent was not refused: {refused.text}"
    assert refused.json()["detail"] == "Agent model is unavailable on the selected machine"
    assert "error" not in works, works


def test_an_agent_cannot_share_a_turn_with_another_model(make_user, connect):
    person = make_user()
    terminal = connect(person)
    agent = model_id(terminal["id"])

    with person.client() as client:
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": agent,
                "machine_id": terminal["id"],
                "messages": [{"role": "user", "content": "both of you"}],
                "stream": True,
                "message_ids": [
                    {"model_id": agent, "message_id": str(uuid.uuid4())},
                    {"model_id": MOCK_MODEL_ID, "message_id": str(uuid.uuid4())},
                ],
            },
        )

    assert refused.status_code == 400, f"an agent shared a turn with another model: {refused.text}"
    assert refused.json()["detail"] == "Use one agent at a time in a conversation"


def test_a_new_agent_chat_is_titled_after_its_first_message(make_user, connect):
    person = make_user()
    terminal = connect(person)
    prompt = f"Refactor the parser module {uuid.uuid4().hex[:6]} and keep the tests green please"

    with person.client() as client:
        turn = ask_agent(
            client,
            terminal["id"],
            prompt,
            background_tasks={
                "title_generation": True,
                "tags_generation": False,
                "follow_up_generation": False,
            },
        )
        wait_for_reply(client, turn, REPLY_TIMEOUT)
        deadline = time.monotonic() + 30
        title = ""
        while time.monotonic() < deadline:
            title = client.get(f"/api/v1/chats/{turn.chat_id}").json()["title"]
            if title != "New Chat":
                break
            time.sleep(0.1)

    assert title == prompt[:50], f"the agent chat was not titled after its first message: {title!r}"


def test_a_file_attached_to_the_message_reaches_the_agent_in_its_terminal(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": ("brief.txt", b"ship it on friday\n", "text/plain")},
        )
        assert uploaded.status_code == 200, f"uploading the file failed: {uploaded.text}"
        file_id = uploaded.json()["id"]
        attached = [{"type": "file", "id": file_id, "name": "brief.txt"}]
        turn = ask_agent(
            client, terminal["id"], "read the brief", message_files=attached, files=attached
        )
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert "error" not in reply, f"the agent turn failed: {reply.get('error')}"
    copy = agent_terminal.terminal.home / f"{file_id}.txt"
    assert copy.read_text() == "ship it on friday\n", "the file did not land in the terminal"
    prompt = agent_terminal.received("session/prompt")[-1]["prompt"][-1]["text"]
    assert f"Attached files in this environment:\n{copy}" in prompt, (
        f"the agent was not told where the attached file is: {prompt!r}"
    )


def test_with_chat_uploads_on_filesystem_the_agent_is_told_the_attached_files_path_once(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person, config={"chat_uploads": "filesystem"})
    # the page writes the file into the terminal and keeps it on the message only
    brief = agent_terminal.terminal.home / f"brief-{uuid.uuid4().hex[:6]}.txt"
    brief.write_text("ship it on friday\n")
    attached = {
        "type": "filesystem",
        "id": str(brief),
        "path": str(brief),
        "url": str(brief),
        "name": brief.name,
        "status": "processed",
        "machine_id": terminal["id"],
        "session_id": None,
    }

    with person.client() as client:
        first = ask_agent(client, terminal["id"], "read the brief", message_files=[attached])
        first_reply = wait_for_reply(client, first, REPLY_TIMEOUT)
        first_prompt = agent_terminal.received("session/prompt")[-1]["prompt"][-1]["text"]
        after_the_second_of(first_reply)
        second = ask_agent(
            client,
            terminal["id"],
            "anything else?",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        second_reply = wait_for_reply(client, second, REPLY_TIMEOUT)
        second_prompt = agent_terminal.received("session/prompt")[-1]["prompt"][-1]["text"]
        after_the_second_of(second_reply)
        foreign = ask_agent(
            client,
            terminal["id"],
            "read this one too",
            chat_id=first.chat_id,
            parent_id=second.assistant_message_id,
            message_files=[{**attached, "machine_id": "another-terminal"}],
        )
        foreign_reply = failed_reply(client, foreign)
        # an API client may send the file on the request alone, with no stored message
        api = ask_agent(
            client, terminal["id"], "read it over the api", files=[attached], user_message=None
        )
        api_reply = wait_for_reply(client, api, REPLY_TIMEOUT)
        api_prompt = agent_terminal.received("session/prompt")[-1]["prompt"][-1]["text"]

    assert "error" not in first_reply, f"the agent turn failed: {first_reply.get('error')}"
    assert f"Attached files in this environment:\n{brief}" in first_prompt, (
        f"the agent was not told where the attached file is: {first_prompt!r}"
    )
    assert "error" not in second_reply, f"the next agent turn failed: {second_reply.get('error')}"
    assert str(brief) not in second_prompt, (
        f"the next message told the agent about the earlier file again: {second_prompt!r}"
    )
    assert "Attachment belongs to another machine" in str(foreign_reply.get("error")), (
        f"a file of another terminal was not refused: {foreign_reply}"
    )
    assert "error" not in api_reply, f"the API agent turn failed: {api_reply.get('error')}"
    assert f"Attached files in this environment:\n{brief}" in api_prompt, (
        f"a file sent on the API request alone did not reach the agent: {api_prompt!r}"
    )


def test_the_chats_system_prompt_reaches_the_agent_as_instructions(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    system = f"Always answer in haiku {uuid.uuid4().hex[:6]}"

    with person.client() as client:
        turn = ask_agent(
            client,
            terminal["id"],
            "describe the repo",
            history=[{"role": "system", "content": system}],
        )
        wait_for_reply(client, turn, REPLY_TIMEOUT)

    prompt = agent_terminal.received("session/prompt")[-1]["prompt"]
    instructions = [block for block in prompt if block.get("annotations")]
    assert [block["text"] for block in instructions] == [system], (
        f"the agent did not get the system prompt as instructions: {prompt}"
    )
    assert prompt[-1]["text"] == "describe the repo"


def test_stopping_an_agent_reply_cancels_the_turn_and_the_chat_goes_on(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client, connected(person) as tab:
        turn = ask_agent(client, terminal["id"], "[slow] big refactor", session_id=tab.sid)
        wait_for_streamed_text(tab, turn.chat_id, "Working on it... still going")
        stopped = client.post(f"/api/v1/chats/{turn.chat_id}/runs/cancel")
        assert stopped.status_code == 200, f"stopping the reply failed: {stopped.text}"
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
        follow = ask_agent(
            client,
            terminal["id"],
            "smaller step then",
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
        )
        follow_reply = wait_for_reply(client, follow, REPLY_TIMEOUT)

    assert reply["content"] == "Working on it... still going", reply
    assert agent_terminal.received("session/cancel"), "the agent was never told to stop"
    assert "error" not in follow_reply, (
        f"the chat could not go on after the stop: {follow_reply.get('error')}"
    )
    assert follow_reply["content"].startswith("Agent heard: "), follow_reply


def test_a_message_sent_while_an_acp_agent_works_is_answered_in_its_session_after_the_turn(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    tag = uuid.uuid4().hex[:8]
    work, follow_up = f"[steer:{tag}] tidy the docs", f"and fix the typo in the title {tag}"

    try:
        with person.client() as client, connected(person) as tab:
            turn = ask_agent(client, terminal["id"], work, session_id=tab.sid)
            running_after_its_read(tab, turn)
            queued = ask_agent(
                client,
                terminal["id"],
                follow_up,
                chat_id=turn.chat_id,
                parent_id=turn.assistant_message_id,
                queue=True,
            )
            waiting = waiting_under(messages_of(client, turn.chat_id), turn.assistant_message_id)
            prompted_meanwhile = [
                params
                for params in agent_terminal.received("session/prompt")
                if follow_up in str(params)
            ]
            (agent_terminal.terminal.home / tag).write_text("")
            finished = wait_for_reply(client, turn, REPLY_TIMEOUT)
            question, answer = answer_after(client, turn.chat_id, turn.assistant_message_id)
    finally:
        (agent_terminal.terminal.home / tag).write_text("")

    assert [message["id"] for message in waiting] == [queued.user_message_id], (
        f"the message sent while the agent worked is not waiting in the chat: {waiting}"
    )
    assert prompted_meanwhile == [], f"the agent was prompted mid-turn: {prompted_meanwhile}"
    assert finished["content"] == UNSTEERED, (
        f"the agent's turn did not finish as it was going: {finished['content']!r}"
    )
    assert question["content"] == follow_up, question
    assert (question.get("meta") or {}).get("status") != "pending", question
    assert "error" not in answer, f"answering the waiting message failed: {answer.get('error')}"
    assert answer["content"].startswith(f"Agent heard: {follow_up} ["), (
        f"the waiting message was not answered in the agent's session: {answer['content']!r}"
    )
    sessions = {
        name: [
            params["sessionId"]
            for params in agent_terminal.received("session/prompt")
            if text in str(params)
        ]
        for name, text in (("work", work), ("follow_up", follow_up))
    }
    assert len(sessions["follow_up"]) == 1 and sessions["follow_up"] == sessions["work"], (
        f"the waiting message was not answered once, in the session of the turn: {sessions}"
    )


def test_an_agent_chat_the_page_created_is_titled_by_the_task_model(
    admin, preserve, make_user, connect, upstream
):
    preserve("tasks")
    with admin.client() as client:
        current = client.get("/api/v1/system_model/config").json()
        client.post(
            "/api/v1/system_model/config/update",
            json={
                **current,
                "ENABLE_TITLE_GENERATION": True,
                "SYSTEM_MODEL_EXTERNAL": MOCK_MODEL_ID,
            },
        ).raise_for_status()
    person = make_user()
    terminal = connect(person)
    upstream.queue(reply.text('{"title": "Parser cleanup"}'))

    with person.client() as client:
        created = client.post(
            "/api/v1/chats/new",
            json={
                "chat": {
                    "title": "New Chat",
                    "models": [model_id(terminal["id"])],
                    "history": {"messages": {}, "currentId": None},
                }
            },
        )
        assert created.status_code == 200, created.text
        turn = ask_agent(
            client,
            terminal["id"],
            "Refactor the parser module",
            chat_id=created.json()["id"],
            background_tasks={
                "title_generation": True,
                "tags_generation": False,
                "follow_up_generation": False,
            },
        )
        wait_for_reply(client, turn, REPLY_TIMEOUT)
        deadline = time.monotonic() + 30
        title = ""
        while time.monotonic() < deadline:
            title = client.get(f"/api/v1/chats/{turn.chat_id}").json()["title"]
            if title == "Parser cleanup":
                break
            time.sleep(0.1)

    assert title == "Parser cleanup", f"the agent chat was not titled by the task model: {title!r}"


def test_a_malformed_agent_model_id_is_refused(make_user, connect):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        refused = client.post(
            "/api/chat/completions",
            json={
                "model": f"agent:{terminal['id']}:opencode",
                "machine_id": terminal["id"],
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        works = wait_for_reply(client, ask_agent(client, terminal["id"], "hello"), REPLY_TIMEOUT)

    assert (refused.status_code, refused.json().get("detail")) == (400, "Invalid agent model"), (
        f"an agent model id without a model was not refused: {refused.status_code} {refused.text}"
    )
    assert "error" not in works, works


def test_an_agent_does_not_run_in_a_temporary_chat(make_user, connect, agent_terminal):
    person = make_user()
    terminal = connect(person)
    prompt = f"work without a trace {uuid.uuid4().hex[:6]}"

    with person.client() as client, connected(person) as tab:
        chat_id = tab.temporary_chat_id()
        ask_agent(client, terminal["id"], prompt, chat_id=chat_id, session_id=tab.sid)
        refused = tab.wait_for(chat_id, "chat:message:error")
        saved = wait_for_reply(client, ask_agent(client, terminal["id"], prompt), REPLY_TIMEOUT)

    assert refused["data"]["error"] == {"content": "Agent conversations require a saved chat"}, (
        f"the temporary chat was not told why the agent cannot run: {refused}"
    )
    heard = [
        params for params in agent_terminal.received("session/prompt") if prompt in str(params)
    ]
    assert len(heard) == 1, f"the agent ran for the temporary chat as well: {heard}"
    assert saved["content"].startswith(f"Agent heard: {prompt} ["), saved


def test_regenerating_an_agent_reply_asks_again_in_a_session_without_that_reply(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    tag = uuid.uuid4().hex[:6]
    question, follow_up = f"plan the release {tag}", f"write the changelog {tag}"

    with person.client() as client:
        first = ask_agent(client, terminal["id"], question)
        wait_for_reply(client, first, REPLY_TIMEOUT)
        started = agent_terminal.received("session/prompt")[-1]["sessionId"]
        second = ask_agent(
            client,
            terminal["id"],
            follow_up,
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        wait_for_reply(client, second, REPLY_TIMEOUT)
        loads = len(agent_terminal.received("session/load"))
        again = ask_agent(
            client,
            terminal["id"],
            follow_up,
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
            regeneration_message_id=second.assistant_message_id,
        )
        regenerated = wait_for_reply(client, again, REPLY_TIMEOUT)

    assert "error" not in regenerated, f"regenerating an agent reply failed: {regenerated}"
    resumed = agent_terminal.received("session/load")[loads:]
    assert resumed == [], (
        f"the regenerated reply went on in the session {started} that already holds the reply "
        f"it replaces: {resumed}"
    )
    asked = agent_terminal.received("session/prompt")[-1]
    assert asked["sessionId"] != started, asked
    assert question in str(asked["prompt"]) and follow_up in str(asked["prompt"]), (
        f"the new session was not given the conversation up to the regenerated reply: {asked}"
    )


def test_a_message_sent_from_an_earlier_reply_resumes_that_replys_agent_session(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)

    def session_of(prompt: str) -> str:
        asked = [
            params
            for params in agent_terminal.received("session/prompt")
            if prompt in str(params["prompt"])
        ]
        assert len(asked) == 1, f"the agent was not asked {prompt!r} once: {asked}"
        return asked[0]["sessionId"]

    tag = uuid.uuid4().hex[:6]
    with person.client() as client:
        first = ask_agent(client, terminal["id"], f"first thread {tag}")
        wait_for_reply(client, first, REPLY_TIMEOUT)
        other = ask_agent(client, terminal["id"], f"second thread {tag}", chat_id=first.chat_id)
        wait_for_reply(client, other, REPLY_TIMEOUT)
        branch = ask_agent(
            client,
            terminal["id"],
            f"back to the first {tag}",
            chat_id=first.chat_id,
            parent_id=first.assistant_message_id,
        )
        reply = wait_for_reply(client, branch, REPLY_TIMEOUT)

    assert "error" not in reply, f"a message from an earlier reply was refused: {reply}"
    sessions = [session_of(f"{name} {tag}") for name in ("first thread", "second thread")]
    assert sessions[0] != sessions[1], f"the two threads share one agent session: {sessions}"
    assert session_of(f"back to the first {tag}") == sessions[0], (
        "the message from the first reply did not resume the first reply's agent session"
    )


def test_a_cloned_agent_chat_starts_an_agent_session_of_its_own_with_the_conversation_so_far(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    tag = uuid.uuid4().hex[:6]
    history = [{"role": "user", "content": f"remember the word lantern {tag}"}]

    with person.client() as client:
        first = ask_agent(client, terminal["id"], history[0]["content"])
        history.append(
            {
                "role": "assistant",
                "content": wait_for_reply(client, first, REPLY_TIMEOUT)["content"],
            }
        )
        cloned = client.post(f"/api/v1/chats/{first.chat_id}/clone", json={})
        assert cloned.status_code == 200, f"cloning the chat failed: {cloned.text}"
        for chat_id, question in ((cloned.json()["id"], "clone"), (first.chat_id, "original")):
            turn = ask_agent(
                client,
                terminal["id"],
                f"what was the word, {question} {tag}?",
                chat_id=chat_id,
                parent_id=first.assistant_message_id,
                history=history,
            )
            reply = wait_for_reply(client, turn, REPLY_TIMEOUT)
            assert "error" not in reply, f"the {question} chat's next turn failed: {reply}"

    prompts = {
        question: [
            params
            for params in agent_terminal.received("session/prompt")
            if f"{question} {tag}?" in str(params["prompt"])
        ][-1]
        for question in ("clone", "original")
    }
    started = [
        params
        for params in agent_terminal.received("session/prompt")
        if history[0]["content"] in str(params["prompt"])
    ][0]["sessionId"]
    assert prompts["original"]["sessionId"] == started, (
        "the original chat did not go on in its agent session"
    )
    assert prompts["clone"]["sessionId"] != started, (
        "the cloned chat went on in the original chat's agent session"
    )
    assert prompts["clone"]["prompt"][-1]["text"] == (
        f"user: {history[0]['content']}\n\nassistant: {history[1]['content']}\n\n"
        f"user: what was the word, clone {tag}?"
    ), f"the clone's new agent session was not given the conversation so far: {prompts['clone']}"
    assert prompts["original"]["prompt"][-1]["text"] == f"what was the word, original {tag}?", (
        f"the resumed session was sent the conversation again: {prompts['original']}"
    )


def test_opening_an_agent_chat_restores_its_agent_terminal_and_folder(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        created = client.post(
            "/api/v1/chats/new",
            json={"chat": {"title": "New Chat", "history": {"messages": {}, "currentId": None}}},
        )
        assert created.status_code == 200, created.text
        before = created.json()["chat"]
        turn = ask_agent(client, terminal["id"], "set things up", chat_id=created.json()["id"])
        wait_for_reply(client, turn, REPLY_TIMEOUT)
        opened = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]

    selections = {key: opened.get(key) for key in ("models", "machine_id", "working_directory")}
    assert not any(key in before for key in selections), f"the new chat already had: {before}"
    assert selections == {
        "models": [model_id(terminal["id"])],
        "machine_id": terminal["id"],
        "working_directory": str(agent_terminal.terminal.home),
    }, f"the opened chat does not name its agent, terminal and folder: {selections}"


def test_a_picture_sent_to_an_agent_that_takes_none_ends_the_reply_with_the_reason(
    make_user, connect
):
    person = make_user()
    terminal = connect(person)
    pixel = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQ"
        "DwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    seen = [
        {"type": "text", "text": "what is on this?"},
        {"type": "image_url", "image_url": {"url": pixel}},
    ]

    with person.client() as client:
        turn = ask_agent(
            client,
            terminal["id"],
            "what is on this?",
            messages=[{"role": "user", "content": seen}],
        )
        refused = failed_reply(client, turn)
        plain = wait_for_reply(
            client, ask_agent(client, terminal["id"], "what is on this?"), REPLY_TIMEOUT
        )

    assert (refused.get("error") or {}).get("content") == (
        "This agent does not support image prompts"
    ), f"the picture was not refused with the reason: {refused}"
    assert plain["content"].startswith("Agent heard: what is on this? ["), plain


def test_an_agents_request_is_answered_once_and_only_in_its_own_kind(
    make_user, connect, tool_permissions
):
    person = make_user()
    terminal = connect(person)

    with person.client() as client:
        turn = ask_agent(
            client, terminal["id"], "[permission] clean up", params={"tool_approval_mode": "ask"}
        )
        asked = pending_call(client, turn)
        as_a_question = resolve(
            client, turn, asked["call_id"], action="answer", answers={"colour": "amber"}
        )
        still = [i for i in stored(client, turn)["output"] if i.get("call_id") == asked["call_id"]]
        approved = resolve(client, turn, asked["call_id"], action="approve")
        changed_mind = resolve(client, turn, asked["call_id"], action="reject")
        reply = wait_for_reply(client, turn, REPLY_TIMEOUT)

    assert (as_a_question.status_code, as_a_question.json().get("detail")) == (
        400,
        "Invalid response for this agent request",
    ), f"a permission request took an answer meant for a question: {as_a_question.text}"
    assert still[0]["status"] == "pending", f"the refused answer changed the request: {still}"
    assert approved.status_code == 200, approved.text
    assert (changed_mind.status_code, changed_mind.json().get("detail")) == (
        409,
        "Agent request is no longer pending",
    ), f"an answered request took a second answer: {changed_mind.status_code} {changed_mind.text}"
    assert reply["content"] == "Permission outcome: allow-it", (
        f"the agent did not get the first answer: {reply}"
    )


def _efforts_set(terminal: AgentTerminal) -> list[str]:
    return [
        params["value"]
        for params in terminal.received("session/set_config_option")
        if params.get("configId") == "effort"
    ]


def test_the_reasoning_effort_reaches_the_agent_and_one_its_model_lacks_stops_the_reply(
    make_user, connect, agent_terminal
):
    person = make_user()
    terminal = connect(person)
    set_before = len(_efforts_set(agent_terminal))

    def ask(text: str, model: str, effort: str | None = None) -> dict:
        params = {"reasoning_effort": effort} if effort else {}
        turn = ask_agent(client, terminal["id"], text, model=model, params=params)
        return wait_for_reply(client, turn, REPLY_TIMEOUT)

    with person.client() as client:
        plain = ask("no effort set", FAST)
        set_plain = _efforts_set(agent_terminal)[set_before:]
        high = ask("think hard", FAST, "high")
        deep = ask("think harder", DEEP, "max")
        set_picked = _efforts_set(agent_terminal)[set_before:]
        prompts_before = len(agent_terminal.received("session/prompt"))
        lacking = failed_reply(
            client,
            ask_agent(
                client,
                terminal["id"],
                "think harder",
                model=FAST,
                params={"reasoning_effort": "max"},
            ),
        )
        prompts_after = len(agent_terminal.received("session/prompt"))

    for reply_ in (plain, high, deep):
        assert "error" not in reply_, f"a turn failed: {reply_.get('error')}"
    assert set_plain == [], f"an effort was set without one being picked: {set_plain}"
    assert set_picked == ["high", "max"], (
        f"the picked efforts did not reach the agent for their models: {set_picked}"
    )
    assert (lacking.get("error") or {}).get("content") == (
        "Agent does not support the selected reasoning effort for this model"
    ), f"an effort the model lacks did not stop the reply: {lacking}"
    assert prompts_after == prompts_before, "the agent was prompted with an effort its model lacks"
