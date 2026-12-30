"""Journey: with the page's cache-optimal setup, every request to the provider only appends.

The Prompt Caching docs page promises that a model set up as its checklist says (a static system
prompt, File Upload on, File Context and Citations off, builtin tools on, native function
calling, the memory system context off) sends requests whose start never changes: each request
to the provider repeats the tool list and every message of the one before it byte for byte and
only adds to the end, so the provider's prefix cache is never invalidated.

Each test drives one chat through a feature family over several turns, the way the web client
sends them, and checks every consecutive pair of requests the provider received, tool rounds
included: plain turns, single and multi-step tool rounds, parallel tool calls, reasoning, the
chat file tools, knowledge bases, notes and chats attached to the chat, the model's knowledge,
the memory tools, unchanged memories recalled with the memory system context on, skills, a
sub-agent's report, a timer, web search and fetch, an image a tool
returned, a real Open Terminal connected from the first turn, time passing and a change to
settings outside the prefix. The controls at the end take the breakers the page names (File
Context on, web search switched on mid-chat, an earlier message edited) and show the check goes
red on each. Since dev 8e2ba2937 the citation context goes out with the tool
result it cites, and since e6ae368f5 recalled memories go out as a result of their own after each
question, so Citations on and a memory changing with the memory system context on only append
now and are promise tests; they rewrote the prefix on dev c165ee14f.

The turn a timer or a background sub-agent's report started was sent the chat's finished system
prompt as its own and had the model's system prompt and attached knowledge added to it again, so
the system message changed on that turn and changed back on the next; issue
open-webui/open-webui#31568 reports the same reuse for the sub-agent's own prompt. Dev ecbbff8af
fixed both by handing those turns the chat's own system messages to build on. A model that
called a second tool straight after the first, with no text in between, had both calls folded
into one assistant message on the next round, so that round rewrote the assistant message the
previous request ended with; PR #31593 fixed that (open-webui/open-webui#31588).
Since dev 8522af2d6 every sub-agent of a saved chat works in the background and its answer comes
back as a report the chat answers in a turn of its own, so the report test covers the sub-agent.

A provider caches what the model generated as well, so each request is also checked against the
one before it plus the tool calls the model wrote, arguments byte for byte. With Tool Call Labels
on, the `__labels__` the model wrote (and in Auto approval its `__approval__` mark) were taken off
its calls when they were sent back, in the same turn and every later one; PR #33953 sends the
arguments back as the model wrote them (open-webui/open-webui#33952). The tool round tests run
with labels off and on for that reason. Arguments written as compact JSON, the way most models
write them, still went back re-spaced after PR #33953 (open-webui/open-webui#33958); arguments
that needed repair (a code fence, a second layer of encoding, a Python literal) go back as the
repaired JSON object.
A question the model asked with `ask_user` went back with the header, `allow_other` and
`timeout_ms` Open WebUI filled in, after the answer and in every later turn, whenever its
arguments were spaced the way Python writes JSON (open-webui/open-webui#33957).

`test_a_sub_agent_only_appends`, `test_a_timer_only_appends` and
`test_a_background_sub_agent_report_only_appends` are red on dev 1c010b438: since de73bb830 a chat
request whose reply message is already stored in the chat, the way automations, sub-agents and
timers prepare their reply, is refused with 409 and the reply is never written
(open-webui/open-webui#32066). With that refusal removed in a backend copy of dev 1c010b438 all
three pass three of three; with ecbbff8af reverted as well the timer and report tests fail three
of three.

Discriminates: passes on dev 015dbc861 apart from those two, which fail there; the multi-step
tool loop test fails on dev a5bc78300, before PR #31593. In backend copies, a clock value added
to the model's system prompt and the tool list shuffled per request each turned all twenty
promise tests red; with no stored system prompt handed to a timer or report, all of them passed.
The controls pass on all four. The own-tool-call test, all three cases, and the single, multi-step
and parallel tool round tests with labels on pass on dev a7b364296 and fail on it with PR #33953
reverted in a backend copy (the replayed call lost its marks); with labels off they pass on both.
The compact case fails on dev a7b364296 (its call went back re-spaced) and passes with the fix
for open-webui/open-webui#33958; the repaired-arguments test passes on both.
The own-question test fails on dev a7b364296 (the replayed question carries "header": "Question
1") and passes with the fix for #33957 applied.

Since PR #34259 (open-webui/open-webui#34257) the skills list, the attached knowledge list and
recalled memories go out only when they changed or compaction dropped them, so two tests follow
one chat through a skill added mid-chat, a regenerate, a Continue and a compaction. Since
7c9c4dd20d (open-webui/open-webui#37396) those three blocks (`<available_skills>`,
`<attached_knowledge>` and `<memory_context>`) are appended to the user message sent to the
provider without synthetic context tool calls and without altering the stored chat message.
Those four context tests pass on dev 6d6b9a4720 (with 7c9c4dd20d) and fail on 7c9c4dd20d~1
(where Open WebUI injected synthetic context tool calls).
"""

from __future__ import annotations

import itertools
import json
import time
import uuid

import pytest

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import NO_BACKGROUND_TASKS, ChatTurn, ask, send_message, wait_for_reply
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.listener import text_answer
from harness.mcp_server import TOOL_SERVERS, mcp_connection, serving_mcp
from harness.prompt_caching import (
    ADMIN_CONFIG,
    CAPABILITIES,
    assert_append_only,
    cache_optimal_model,
    first_break,
    prefix_break,
    turn_off_memory_system_context,
)
from harness.python_tools import EVERYONE_READS
from harness.terminal_server import TERMINAL_SERVERS_CONFIG, configure_terminals, read_grant
from harness.upstream import CONTEXT_TAGS, Reply, context_results, synthetic_context_calls
from harness.web_retrieval import (
    LOCAL_WEB_FETCH,
    RETRIEVAL_CONFIG,
    save_web_settings,
    serve_search_results,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CALL_NUMBERS = itertools.count(1)
NOTES = ("berths.txt", "Berth 3 is reserved for the pilot boat.\nBerth 5 is free on Mondays.\n")
SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
TIMER_PROMPT = "Time to leave for the ferry."
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
LABELS = {"running": "Checking the clock", "completed": "Checked the clock"}


@pytest.fixture
def cached_setup(admin, preserve):
    """The page's setup: its model, and the memory system context switched off."""
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    with cache_optimal_model(admin) as model:
        yield model


def turn_on_memory_system_context(admin) -> None:
    """Step 5's other option: memories stay in the system prompt and do not change."""
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**current, "ENABLE_MEMORY_SYSTEM_CONTEXT": True})
    assert saved.status_code == 200, saved.text


@pytest.fixture
def subagents_on(admin, preserve):
    """`subagents_on(**settings)` switches sub-agents and timers on for this test."""
    preserve(SUBAGENTS)

    def switch_on(**settings) -> None:
        with admin.client() as client:
            current = client.get(SUBAGENTS[0]).json()
            body = {**current, "ENABLE_SUBAGENTS": True, **settings}
            client.post(SUBAGENTS[1], json=body).raise_for_status()

    return switch_on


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


@pytest.fixture(params=[False, True], ids=["labels_off", "labels_on"])
def labels(request, chat_settings) -> dict | None:
    """Tool Call Labels switched off or on; the labels the model writes on each call when on."""
    chat_settings(ENABLE_TOOL_CALL_LABELS=request.param)
    return LABELS if request.param else None


def calling(name: str, arguments: dict | str, labels: dict | None = None, **options) -> Reply:
    if labels:
        arguments = {"__labels__": labels, **arguments}
    return reply.tool_call(name, arguments, call_id=f"call_{next(CALL_NUMBERS)}", **options)


def calling_together(*calls: tuple[str, dict], labels: dict | None = None) -> Reply:
    return Reply(
        tool_calls=[calling(name, arguments, labels).tool_calls[0] for name, arguments in calls]
    )


class Conversation:
    """One chat on a model, continued turn after turn the way the web client continues it."""

    def __init__(self, client, upstream, model_id: str, **options):
        self.client, self.upstream, self.model_id = client, upstream, model_id
        self.options = options
        self.chat_id: str | None = None
        self.parent_id: str | None = None
        self.opening: str | None = None
        self.generated: dict[str, dict] = {}  # the tool calls the model wrote, by call id
        self.turn: ChatTurn | None = None
        self.question_parent: str | None = None  # what the last question follows

    def say(self, text: str, *replies: Reply, **options) -> dict:
        message = wait_for_reply(self.client, self.send(text, *replies, **options))
        assert message.get("done") and not message.get("error"), message
        return message

    def send(self, text: str, *replies: Reply, **options) -> ChatTurn:
        """Send the next message without waiting for the reply."""
        prompt = f"{text} [{uuid.uuid4().hex[:6]}]"
        self.opening = self.opening or prompt
        for scripted in replies or (reply.text(f"reply to {text}"),):
            scripted.match = reply.answering(prompt)
            self.upstream.queue(scripted)
            self.generated.update({call["id"]: call for call in scripted.tool_calls})
        turn = send_message(
            self.client,
            prompt,
            model=self.model_id,
            chat_id=self.chat_id,
            parent_id=self.parent_id,
            **{**self.options, **options},
        )
        self.question_parent, self.turn = self.parent_id, turn
        self.chat_id, self.parent_id = turn.chat_id, turn.assistant_message_id
        return turn

    def regenerate(self) -> None:
        """Regenerate the last reply as the web client does; the chat goes on from the new one."""
        reply_id = self._resend(str(uuid.uuid4()))
        self.parent_id = reply_id
        self.turn = ChatTurn(self.turn.chat_id, self.turn.user_message_id, reply_id)

    def continue_reply(self) -> None:
        """Press Continue on the last reply."""
        self._resend(self.turn.assistant_message_id, continuing=True)

    def _messages(self) -> dict:
        return self.client.get(f"/api/v1/chats/{self.chat_id}").json()["chat"]["history"][
            "messages"
        ]

    def _resend(self, reply_id: str, continuing: bool = False) -> str:
        stored = self._messages()[self.turn.user_message_id]
        marker = f"resent {uuid.uuid4().hex[:6]}"
        self.upstream.queue(reply.text(marker, match=reply.answering(stored["content"])))
        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": stored["content"]}],
            "stream": True,
            "chat_id": self.chat_id,
            "parent_id": self.question_parent,
            "id": reply_id,
            "user_message": {
                **stored,
                "childrenIds": sorted({self.turn.assistant_message_id, reply_id}),
            },
            "session_id": f"harness-{uuid.uuid4().hex[:8]}",
            "background_tasks": NO_BACKGROUND_TASKS,
            **self.options,
        }
        if continuing:
            payload["assistant_message_id"] = reply_id
        accepted = self.client.post("/api/chat/completions", json=payload)
        assert accepted.status_code == 200, accepted.text
        # a continued reply is already marked done, so wait for the new text
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            message = self._messages().get(reply_id, {})
            if message.get("done") and marker in str(message.get("content")):
                assert not message.get("error"), message
                return reply_id
            time.sleep(0.2)
        raise AssertionError(f"the resent reply never finished: {message}")

    def requests(self) -> list[dict]:
        """The chat's own requests to the provider, without a sub-agent's."""
        return [
            body
            for body in self.upstream.chat_requests()
            if body.get("stream") and self._opens_with_this_chat(body)
        ]

    def _opens_with_this_chat(self, body: dict) -> bool:
        users = [entry for entry in body.get("messages", []) if entry.get("role") == "user"]
        return bool(users) and self.opening in str(users[0].get("content"))


def upload(client, name: str, text: str) -> dict:
    """Upload a file as the chat input does and return the item the client attaches."""
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "true", "process_in_background": "false"},
        files={"file": (name, text.encode(), "text/plain")},
    )
    assert uploaded.status_code == 200, uploaded.text
    stored = uploaded.json()
    return {
        "type": "file",
        "id": stored["id"],
        "url": f"/api/v1/files/{stored['id']}",
        "name": name,
        "content_type": "text/plain",
        "size": len(text),
        "status": "uploaded",
    }


def wait_for_answer_to(client, chat_id: str, prompt: str, timeout: float = 30.0) -> str:
    """The id of the finished reply to the internal message that starts with `prompt`."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        messages = client.get(f"/api/v1/chats/{chat_id}").json()["chat"]["history"]["messages"]
        for message in messages.values():
            if message.get("role") == "user" and str(message.get("content")).startswith(prompt):
                answer = messages.get((message.get("childrenIds") or [""])[0], {})
                if answer.get("done"):
                    return answer["id"]
        time.sleep(0.3)
    raise AssertionError(f"nothing ever answered {prompt!r} in the chat")


def offered_tools(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def tool_results(request: dict) -> str:
    return "\n".join(
        str(entry["content"]) for entry in request["messages"] if entry["role"] == "tool"
    )


# --- the promise, one feature family at a time -------------------------------------------


def test_plain_turns_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        for text in ("good morning", "when does the ferry leave?", "and on sundays?", "thanks"):
            chat.say(text)

    assert_append_only(chat.requests(), chat.generated)


def test_single_tool_rounds_only_append(labels, cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("hello")
        chat.say(
            "what time is it?",
            calling("get_current_timestamp", {}, labels),
            reply.text("Early."),
        )
        chat.say(
            "and a week ago?",
            calling("get_current_timestamp", {"weeks_ago": 1}, labels),
            reply.text("Last week."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert "error" not in tool_results(requests[-1]).lower(), tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


def test_a_multi_step_tool_loop_only_appends(labels, cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("hello")
        chat.say(
            "how many days since last friday?",
            calling("get_current_timestamp", {}, labels),
            calling("get_current_timestamp", {"days_ago": 3}, labels),
            reply.text("Three days."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert "error" not in tool_results(requests[-1]).lower(), tool_results(requests[-1])
    broken = first_break(requests, chat.generated)
    assert broken is None, (
        "a later tool round rewrote the assistant message an earlier round ended with, by folding "
        f"the next call into it (#31588) or changing the model's own call (#33952): {broken}"
    )


def test_tool_rounds_with_text_between_them_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "how many days since last friday?",
            calling("get_current_timestamp", {}, content="Checking the clock."),
            calling("get_current_timestamp", {"days_ago": 3}, content="Now the date."),
            reply.text("Three days."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert "error" not in tool_results(requests[-1]).lower(), tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


def test_parallel_tool_calls_only_append(labels, cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "now and a week ago?",
            calling_together(
                ("get_current_timestamp", {}),
                ("get_current_timestamp", {"weeks_ago": 1}),
                labels=labels,
            ),
            reply.text("Both done."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert "error" not in tool_results(requests[-1]).lower(), tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


@pytest.mark.parametrize("written", ["labels", "approval", "labels_and_approval", "compact"])
def test_the_model_gets_its_own_tool_call_back_as_it_wrote_it(
    written, cached_setup, chat_settings, make_user, upstream
):
    """open-webui/open-webui#33952: marks Open WebUI read off a call were cut from its replay.

    open-webui/open-webui#33958: compact arguments went back re-spaced.
    """
    arguments, options = {"weeks_ago": 1}, {}
    chat_settings(ENABLE_TOOL_CALL_LABELS="labels" in written)
    if "approval" in written:
        chat_settings(
            ENABLE_TOOL_PERMISSIONS=True,
            ENABLE_TOOL_PERMISSIONS_AUTO=True,
            TOOL_PERMISSIONS_AUTO_ENGINE="",
        )
        options["params"] = {"tool_approval_mode": "auto"}
        arguments = {"__approval__": {"required": False}, **arguments}
    if "labels" in written:
        arguments = {"__labels__": LABELS, **arguments}
    encoded = json.dumps(arguments, separators=(",", ":") if written == "compact" else None)
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id, **options)
        chat.say("hello")
        chat.say(
            "and a week ago?",
            calling("get_current_timestamp", encoded),
            reply.text("Last week."),
        )
        chat.say("thanks")

    requests = chat.requests()
    [tool] = [
        tool for tool in requests[1]["tools"] if tool["function"]["name"] == "get_current_timestamp"
    ]
    asked = set(tool["function"]["parameters"]["properties"])
    marks = {mark for mark in ("__labels__", "__approval__") if mark in encoded}
    assert marks <= asked, f"the model was never asked for {marks - asked}: {sorted(asked)}"
    assert "error" not in tool_results(requests[2]).lower(), tool_results(requests[2])
    broken = first_break(requests, chat.generated)
    assert broken is None, (
        f"the model was sent its own call back changed from what it wrote ({encoded}): {broken}"
    )


@pytest.mark.parametrize(
    "written",
    [
        '```json\n{"weeks_ago": 1}\n```',
        json.dumps(json.dumps({"weeks_ago": 1})),
        "{'weeks_ago': 1}",
    ],
    ids=["fenced", "double_encoded", "python_literal"],
)
def test_repaired_tool_call_arguments_go_back_as_a_json_object(
    written, cached_setup, make_user, upstream
):
    """Arguments the model wrote in a shape Open WebUI repairs go back as the repaired JSON."""
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "and a week ago?",
            calling("get_current_timestamp", written),
            reply.text("Last week."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert "error" not in tool_results(requests[1]).lower(), tool_results(requests[1])
    replayed = [
        call["function"]["arguments"]
        for request in requests[1:]
        for message in request["messages"]
        for call in message.get("tool_calls") or []
        if call["id"] in chat.generated
    ]
    assert len(replayed) == len(requests) - 1, (
        f"the call was not sent back on every request: {replayed}"
    )
    for arguments in replayed:
        assert json.loads(arguments) == {"weeks_ago": 1}, (
            f"the model's call {written!r} was sent back as {arguments!r}, not as a JSON object"
        )
    assert_append_only(requests)


def test_the_model_gets_its_own_question_back_as_it_wrote_it(cached_setup, make_user, upstream):
    """open-webui/open-webui#33957: fields Open WebUI filled into a question were replayed."""
    options = [{"label": "7", "description": "ferry"}, {"label": "9", "description": "pilots"}]
    question = {"id": "pier", "question": "Which pier?", "options": options}
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("hello")
        turn = chat.send(
            "where should I wait?",
            calling("ask_user", {"questions": [question]}),
            reply.text("Wait at pier 7."),
        )
        call = pending_question(client, turn)
        answered = client.post(
            f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
            json={"call_id": call["call_id"], "action": "answer", "answers": {"pier": "7"}},
        )
        assert answered.status_code == 200, f"answering the question failed: {answered.text}"
        message = wait_for_reply(client, turn)
        assert message.get("done") and not message.get("error"), message
        chat.say("thanks")

    requests = chat.requests()
    assert len(requests) == 4, f"expected four provider requests, got {len(requests)}"
    assert "error" not in tool_results(requests[2]).lower(), tool_results(requests[2])
    broken = first_break(requests, chat.generated)
    assert broken is None, (
        f"the model was sent its question back changed from what it wrote: {broken}"
    )


def pending_question(client, turn: ChatTurn, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chat = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
        output = chat["history"]["messages"][turn.assistant_message_id].get("output") or []
        pending = [item for item in output if item.get("status") == "pending"]
        if pending:
            return pending[0]
        time.sleep(0.1)
    raise AssertionError("the question never reached the pending state")


def test_reasoning_replies_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("think first", reply.text("Thought it over.", reasoning="weighing it up"))
        chat.say(
            "check the clock",
            calling("get_current_timestamp", {}, reasoning="I need the time"),
            reply.text("Done.", reasoning="the clock says so"),
        )
        chat.say("thanks")

    assert_append_only(chat.requests(), chat.generated)


def test_the_chat_file_tools_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        attached = upload(client, *NOTES)
        chat = Conversation(client, upstream, cached_setup.id, files=[attached])
        chat.say(
            "which files do I have?",
            calling("list_chat_files", {}),
            reply.text("berths.txt"),
            files=None,
            chat_files=[attached],
        )
        chat.say(
            "which berth is free?",
            calling("query_chat_files", {"query": "free berth"}),
            reply.text("Berth 5 (berths.txt)."),
        )
        chat.say(
            "find the pilot boat",
            calling("grep_chat_files", {"pattern": "pilot"}),
            reply.text("Berth 3 (berths.txt)."),
        )
        chat.say(
            "read me the file",
            calling("view_file", {"file_id": attached["id"]}),
            reply.text("Read it (berths.txt)."),
        )

    requests = chat.requests()
    assert {"list_chat_files", "query_chat_files", "grep_chat_files", "view_file"} <= (
        offered_tools(requests[0])
    )
    assert tool_results(requests[-1]).count("Berth 5 is free") >= 2, tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


def test_knowledge_tools_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "when does the ferry leave?",
            calling("query_knowledge_files", {"query": "ferry"}),
            reply.text("06:40 (handbook.txt)."),
        )
        chat.say(
            "show me the handbook",
            calling("view_file", {"file_id": cached_setup.handbook_file_id}),
            reply.text("Here it is (handbook.txt)."),
        )
        chat.say(
            "anything about piers?",
            calling("grep_knowledge_files", {"pattern": "pier"}),
            reply.text("Pier 7 (handbook.txt)."),
        )

    assert tool_results(chat.requests()[-1]).count("pier 7") >= 3, tool_results(chat.requests()[-1])
    assert_append_only(chat.requests(), chat.generated)


def test_chat_attached_knowledge_notes_and_chats_only_append(cached_setup, make_user, upstream):
    person = make_user(role="admin")  # a user may not create knowledge by default
    with person.client() as client, knowledge_base(client, "Timetables") as knowledge_id:
        add_text_file(client, knowledge_id, "buses.txt", "The harbour bus leaves at 07:15.\n")
        note = client.post(
            "/api/v1/notes/create",
            json={"title": "Packing list", "data": {"content": {"md": "rain jacket, tickets"}}},
        )
        assert note.status_code == 200, note.text
        earlier_chat, _ = ask(client, "an earlier trip", model=cached_setup.id)
        attachments = [
            {"type": "collection", "id": knowledge_id, "name": "Timetables"},
            {"type": "note", "id": note.json()["id"], "name": "Packing list"},
            {"type": "chat", "id": earlier_chat.chat_id, "name": "An earlier trip"},
        ]
        chat = Conversation(client, upstream, cached_setup.id, files=attachments)
        chat.say(
            "when does the bus leave?",
            calling("query_knowledge_files", {"query": "bus"}),
            reply.text("07:15 (buses.txt)."),
            files=None,
            chat_files=attachments,
        )
        chat.say(
            "what should I pack?",
            calling("manage_note", {"method": "view", "note_id": note.json()["id"]}),
            reply.text("A rain jacket."),
        )
        chat.say(
            "what did we say last time?",
            calling("view_chat", {"chat_id": earlier_chat.chat_id}),
            reply.text("We talked about a trip."),
        )

    requests = chat.requests()
    results = tool_results(requests[-1])
    assert "07:15" in results and "rain jacket" in results and "earlier trip" in results, results
    assert_append_only(requests, chat.generated)


def test_memory_tools_only_append(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id, features={"memory": True})
        chat.say("hello")
        chat.say(
            "remember that I take the early ferry",
            calling(
                "update_memory",
                {"operations": [{"action": "add", "content": "takes the early ferry"}]},
            ),
            reply.text("Noted."),
        )
        chat.say(
            "what do you know about me?",
            calling("search_memories", {"query": "ferry"}),
            reply.text("You take the early ferry."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert {"update_memory", "search_memories"} <= offered_tools(requests[0])
    assert "error" not in tool_results(requests[-1]).lower(), tool_results(requests[-1])
    search_result = [
        str(entry["content"]) for entry in requests[-1]["messages"] if entry["role"] == "tool"
    ][-1]
    assert "takes the early ferry" in search_result, search_result
    assert_append_only(requests, chat.generated)


def test_unchanged_memories_in_the_system_context_only_append(
    cached_setup, admin, make_user, upstream
):
    turn_on_memory_system_context(admin)
    with make_user().client() as client:
        for memory in ("lives by the harbour", "takes the early ferry"):
            client.post("/api/v1/memories/add", json={"content": memory}).raise_for_status()
        chat = Conversation(client, upstream, cached_setup.id, features={"memory": True})
        for text in ("good morning", "what about the weather?", "and the tides?"):
            chat.say(text)
        assert_no_context_in_stored_chat(chat)

    requests = chat.requests()
    assert_no_synthetic_context_calls(requests)
    recalled = context_results(requests[0], "memory_context")
    assert recalled and "takes the early ferry" in recalled[0], (
        f"recalled memories were not appended to the first user message: {recalled}"
    )
    assert len(context_results(requests[-1], "memory_context")) == 1, (
        "unchanged memories were appended again on a later turn"
    )
    assert_append_only(requests, chat.generated)


def test_skills_only_append(cached_setup, make_user, upstream):
    author = make_user(role="admin")
    skill_id = f"tide-tables-{uuid.uuid4().hex[:6]}"
    with author.client() as client:
        created = client.post(
            "/api/v1/skills/create",
            json={
                "id": skill_id,
                "name": "Tide tables",
                "description": "Reading tide tables",
                "content": "Read the high tide column first.",
            },
        )
        assert created.status_code == 200, created.text
        chat = Conversation(client, upstream, cached_setup.id, skill_ids=[skill_id])
        chat.say("hello")
        chat.say(
            "when is high tide?",
            calling("view_skill", {"id": skill_id}),
            reply.text("At noon."),
        )
        chat.say("thanks")

    assert "view_skill" in offered_tools(chat.requests()[0])
    assert "Read the high tide column first." in tool_results(chat.requests()[-1])
    assert_append_only(chat.requests(), chat.generated)


@pytest.fixture
def context_account(cached_setup, admin, make_user):
    """`(account, add_skill)`: an account with a memory and a skill of its own, on the page's
    setup with the memory system context switched on; `add_skill(name)` gives it one more."""
    turn_on_memory_system_context(admin)
    account, skills = make_user(), []

    def add_skill(name: str) -> None:
        tag = uuid.uuid4().hex[:6]
        skill_id = f"{name.lower().replace(' ', '-')}-{tag}"
        with admin.client() as client:
            created = client.post(
                "/api/v1/skills/create",
                json={
                    "id": skill_id,
                    "name": f"{name} {tag}",
                    "description": f"Reads {name.lower()}.",
                    "content": f"Read the {name.lower()} line by line.",
                    "meta": {},
                    "access_grants": [read_grant(account.id)],
                },
            )
        assert created.status_code == 200, f"creating the skill failed: {created.text}"
        skills.append(skill_id)

    with account.client() as client:
        added = client.post("/api/v1/memories/add", json={"content": "takes the early ferry"})
        assert added.status_code == 200, f"adding the memory failed: {added.text}"
    add_skill("Harbour charts")
    yield account, add_skill
    with admin.client() as client:
        for skill_id in skills:
            client.delete(f"/api/v1/skills/id/{skill_id}/delete")


def missing_context(request: dict) -> list[str]:
    return [tag for tag in sorted(CONTEXT_TAGS.values()) if not context_results(request, tag)]


def assert_no_synthetic_context_calls(requests: list[dict]) -> None:
    """No provider request carries synthetic context tool calls (#37396)."""
    for index, request in enumerate(requests, start=1):
        calls = synthetic_context_calls(request)
        assert not calls, (
            f"request {index} of {len(requests)} sent synthetic context tool calls {calls} (#37396)"
        )


def assert_no_context_in_stored_chat(chat: Conversation) -> None:
    """Stored user messages stay untouched without injected context blocks (#37396)."""
    user_messages = [entry for entry in chat._messages().values() if entry.get("role") == "user"]
    assert user_messages, "the stored chat has no user messages"
    tags = tuple(f"<{tag}>" for tag in CONTEXT_TAGS.values())
    for entry in user_messages:
        text = str(entry.get("content") or "")
        leaked = [tag for tag in tags if tag in text]
        assert not leaked, (
            f"injected context blocks {leaked} leaked into stored user message: {text!r}"
        )


def test_the_context_lists_only_append_through_a_new_skill_a_regenerate_and_a_continue(
    cached_setup, context_account, upstream
):
    """open-webui/open-webui#34257 sends each list only when it changed; each step only appends."""
    account, add_skill = context_account
    with account.client() as client:
        chat = Conversation(client, upstream, cached_setup.id, features={"memory": True})
        chat.say("good morning")
        chat.say("what about the weather?")
        add_skill("Tide tables")
        chat.say("and the tides?")
        chat.regenerate()
        chat.continue_reply()
        chat.say("thanks")
        assert_no_context_in_stored_chat(chat)

    requests = chat.requests()
    assert len(requests) == 6, f"expected six provider requests, got {len(requests)}"
    assert_no_synthetic_context_calls(requests)
    first, unchanged, new_skill, regenerated, continued, following = requests
    assert missing_context(first) == [], (
        f"the first request did not carry every user-message context block: "
        f"missing {missing_context(first)}"
    )
    unchanged_counts = {
        tag: len(context_results(unchanged, tag)) for tag in sorted(CONTEXT_TAGS.values())
    }
    assert unchanged_counts == dict.fromkeys(sorted(CONTEXT_TAGS.values()), 1), (
        f"an unchanged turn re-appended context blocks: {unchanged_counts}"
    )
    skill_blocks = context_results(new_skill, "available_skills")
    assert len(skill_blocks) == 2 and "Tide tables" in skill_blocks[-1], (
        f"the skill added mid-chat was not appended as a new <available_skills> block: "
        f"{skill_blocks}"
    )
    steps = {
        "an unchanged turn": (first, unchanged),
        "the turn after a skill was added": (unchanged, new_skill),
        "a regenerate": (unchanged, regenerated),
        "a Continue": (regenerated, continued),
        "the message after the Continue": (regenerated, following),
    }
    broken = {step: first_break(list(pair)) for step, pair in steps.items()}
    assert not any(broken.values()), "\n".join(
        f"{step}: {where}" for step, where in broken.items() if where
    )


def test_after_compaction_the_new_prefix_only_appends(
    cached_setup, context_account, chat_settings, upstream
):
    """After a compaction the context lists are listed again once, then every request appends."""
    summary = "They asked about the morning, the weather and the tides."
    account, _ = context_account
    with account.client() as client:
        chat = Conversation(client, upstream, cached_setup.id, features={"memory": True})
        for text in ("good morning", "what about the weather?", "and the tides?"):
            chat.say(text)
        chat_settings(
            ENABLE_CONTEXT_COMPACTION=True,
            CONTEXT_COMPACTION_TOKEN_THRESHOLD=1,
            CONTEXT_COMPACTION_TOKEN_CAP=1,
            CONTEXT_COMPACTION_RETENTION_PERCENTAGE=40,
        )
        upstream.queue(reply.text(summary, match=lambda body: not body.get("stream")))
        chat.say("is the ferry on time?")
        # the summary stays in use; only no second compaction runs
        chat_settings(
            CONTEXT_COMPACTION_TOKEN_THRESHOLD=1_000_000, CONTEXT_COMPACTION_TOKEN_CAP=1_000_000
        )
        chat.say("and tomorrow?")
        chat.say("thanks")
        assert_no_context_in_stored_chat(chat)

    sent = upstream.chat_requests()
    assert len([body for body in sent if not body.get("stream")]) == 1, "nothing was compacted"
    requests = [body for body in sent if body.get("stream")]
    assert len(requests) == 6, f"expected six chat requests, got {len(requests)}"
    assert_no_synthetic_context_calls(requests)
    compacted = requests[3]
    assert summary in str(compacted["messages"][0]["content"]), (
        f"the compacted request carries no summary: {compacted['messages'][0]}"
    )
    assert missing_context(compacted) == [], (
        f"after compaction the model no longer has {missing_context(compacted)}"
    )
    broken = first_break(requests[3:])
    assert broken is None, f"after compaction a request rewrote the new prefix: {broken}"


@pytest.mark.slow
def test_web_search_and_fetch_only_append(instance_with, preserve, listener):
    fetching = instance_with(LOCAL_WEB_FETCH)
    preserve(RETRIEVAL_CONFIG, "admin_config", on=fetching)
    page = f"{listener.base_url}/tides"
    listener.route(
        "GET", "/tides", text_answer("<html><body><p>High tide at noon.</p></body></html>")
    )
    fetching_admin = admin_of(fetching)
    with fetching_admin.client() as client:
        save_web_settings(client, **serve_search_results(listener, [page]))
    turn_off_memory_system_context(fetching_admin)
    with (
        cache_optimal_model(fetching_admin) as model,
        create_user(fetching).client() as client,
    ):
        chat = Conversation(client, fetching.upstream, model.id, features={"web_search": True})
        chat.say("hello")
        chat.say(
            "search the tides", calling("search_web", {"query": "tides"}), reply.text("Found.")
        )
        chat.say("read that page", calling("fetch_url", {"url": page}), reply.text("Noon."))
        chat.say("thanks")

    requests = chat.requests()
    assert {"search_web", "fetch_url"} <= offered_tools(requests[0])
    assert "High tide at noon." in tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


def test_a_tool_image_only_appends(cached_setup, admin, make_user, preserve, upstream):
    preserve(TOOL_SERVERS)
    person = make_user()
    server_id = f"camera_{uuid.uuid4().hex[:8]}"
    with serving_mcp(media=True) as url, person.client() as client:
        connection = mcp_connection(url, server_id, [read_grant(person.id)])
        with admin.client() as admin_client:
            saved = admin_client.post(
                TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [connection]}
            )
            assert saved.status_code == 200, saved.text
        chat = Conversation(client, upstream, cached_setup.id, tool_ids=[f"server:mcp:{server_id}"])
        chat.say("hello")
        chat.say(
            "show me the harbour camera",
            calling(f"{server_id}_snapshot", {}),
            reply.text("Two boats."),
        )
        chat.say("thanks")

    assert "image_url" in str(chat.requests()[2]["messages"][-1]), (
        "the image never reached the model"
    )
    assert_append_only(chat.requests(), chat.generated)


def test_a_timer_only_appends(cached_setup, make_user, subagents_on, upstream):
    subagents_on()
    upstream.queue(reply.text("Time to go.", match=reply.answering(TIMER_PROMPT)))
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "remind me to leave",
            calling("timer", {"prompt": TIMER_PROMPT, "at": "2s"}),
            reply.text("Timer set."),
        )
        chat.parent_id = wait_for_answer_to(client, chat.chat_id, TIMER_PROMPT)
        chat.say("thanks")

    requests = chat.requests()
    assert reply.answering(TIMER_PROMPT)(requests[2]), "the timer's turn is not the third request"
    broken = first_break(requests, chat.generated)
    assert broken is None, (
        "the turn a timer started was sent the chat's finished system prompt with the model's "
        f"system prompt and attached knowledge added to it a second time: {broken}"
    )


def test_a_background_sub_agent_report_only_appends(
    cached_setup, make_user, subagents_on, upstream
):
    subagents_on()
    task = f"find the ferry time {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.text("It leaves at 06:40.", match=reply.answering(task)),
        reply.text("The helper says 06:40.", match=reply.answering("[ASYNC SUBAGENT COMPLETE")),
    )
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "ask a helper about the ferry",
            calling("delegate_task", {"task": task}),
            reply.text("A helper is on it."),
        )
        chat.parent_id = wait_for_answer_to(client, chat.chat_id, "[ASYNC SUBAGENT COMPLETE")
        chat.say("thanks")

    requests = chat.requests()
    assert "delegate_task" in offered_tools(requests[0])
    assert "It leaves at 06:40." in str(requests[2]["messages"][-1]["content"]), (
        "the sub-agent's answer did not reach the chat with its report"
    )
    assert reply.answering("[ASYNC SUBAGENT COMPLETE")(requests[2]), [
        str(request["messages"][-1])[:200] for request in requests
    ]
    broken = first_break(requests, chat.generated)
    assert broken is None, (
        "the turn a background sub-agent's report started was sent the chat's finished system "
        f"prompt with the model's system prompt added to it a second time: {broken}"
    )


def test_an_open_terminal_only_appends(
    cached_setup, admin, make_user, preserve, open_terminal, upstream
):
    # regression open-webui/open-webui#35814 (PR #35833): first terminal command installs owui skill
    preserve(TERMINAL_SERVERS_CONFIG)
    person = make_user()
    connection = open_terminal.connection(config={"access_grants": [read_grant(person.id)]})
    with admin.client() as client:
        configure_terminals(client, connection)
    with person.client() as client:
        chat = Conversation(client, upstream, cached_setup.id, machine_id=connection["id"])
        chat.say("hello")
        chat.say(
            "note the ferry time",
            calling("write_file", {"path": "ferry.txt", "content": "06:40 from pier 7\n"}),
            reply.text("Written."),
        )
        chat.say(
            "list my files",
            calling("run_command", {"command": "ls && cat ferry.txt", "wait": 10}),
            reply.text("ferry.txt is there."),
        )
        chat.say(
            "read it back",
            calling("read_file", {"path": "ferry.txt"}),
            reply.text("06:40 from pier 7."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert {"run_command", "write_file", "read_file"} <= offered_tools(requests[0])
    assert open_terminal.system_prompt() in requests[0]["messages"][0]["content"], (
        "the model was not sent the terminal's system prompt"
    )
    assert tool_results(requests[-1]).count("06:40 from pier 7") >= 2, tool_results(requests[-1])
    assert_append_only(requests, chat.generated)


def test_time_passing_between_turns_changes_nothing(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("first")
        time.sleep(1.5)  # a clock value in the prompt would move on between the turns
        chat.say("second")

    assert_append_only(chat.requests(), chat.generated)


def test_a_change_outside_the_prefix_changes_nothing(cached_setup, admin, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("first")
        chat.say("second", params={"temperature": 0.2})
        with admin.client() as admin_client:
            stored = admin_client.get("/api/v1/models/model", params={"id": cached_setup.id}).json()
            stored["meta"]["description"] = "Answers questions about the harbour"
            updated = admin_client.post("/api/v1/models/model/update", json=stored)
            assert updated.status_code == 200, updated.text
        chat.say("third")

    requests = chat.requests()
    assert requests[1].get("temperature") == 0.2
    assert_append_only(requests, chat.generated)


# --- controls: the breakers the page names do turn the check red -------------------------


def test_the_prefix_check_names_the_first_changed_bytes():
    earlier = {"model": "m", "messages": [{"role": "system", "content": "stable"}]}
    later = {"model": "m", "messages": [{"role": "system", "content": "stab1e"}]}

    assert prefix_break(earlier, earlier) is None
    assert prefix_break(earlier, {**earlier, "messages": [*earlier["messages"], {}]}) is None
    broken = prefix_break(earlier, later)
    assert "messages[0] (system)" in broken and "stab1e" in broken


@pytest.fixture
def model_with(admin):
    """`model_with(**capabilities)` is a model set up like the page's, those capabilities apart."""
    created = []

    def build(**capabilities) -> str:
        model_id = f"breaker-{uuid.uuid4().hex[:8]}"
        form = {
            "id": model_id,
            "base_model_id": reply.MOCK_MODEL_ID,
            "name": model_id,
            "meta": {"capabilities": {**CAPABILITIES, **capabilities}},
            "params": {"system": "A static prompt.", "function_calling": "native"},
            "access_grants": [EVERYONE_READS],
        }
        with admin.client() as client:
            response = client.post("/api/v1/models/create", json=form)
            assert response.status_code == 200, response.text
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
        created.append(model_id)
        return model_id

    yield build
    with admin.client() as client:
        for model_id in created:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_citations_on_only_append(cached_setup, model_with, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, model_with(citations=True))
        chat.say(
            "read the handbook",
            calling("view_file", {"file_id": cached_setup.handbook_file_id}),
            reply.text("Read."),
        )
        chat.say("and when does the ferry leave?")

    requests = chat.requests()
    result = [entry for entry in requests[1]["messages"] if entry["role"] == "tool"][-1]["content"]
    assert "pier 7" in result, "the handbook never reached the model"
    assert '<source id="1"' in result, f"the citation context never reached the model: {result}"
    assert_append_only(requests, chat.generated)


def test_file_context_on_rewrites_the_prefix(model_with, make_user, upstream):
    with make_user().client() as client:
        attached = upload(client, *NOTES)
        chat = Conversation(client, upstream, model_with(file_context=True), files=[attached])
        chat.say("which berth is free?", files=None, chat_files=[attached])
        chat.say("and the pilot boat?")

    assert first_break(chat.requests(), chat.generated) is not None


def test_a_memory_change_with_the_system_context_on_only_appends(
    cached_setup, admin, make_user, upstream
):
    turn_on_memory_system_context(admin)
    with make_user().client() as client:
        client.post("/api/v1/memories/add", json={"content": "lives by the harbour"})
        chat = Conversation(client, upstream, cached_setup.id, features={"memory": True})
        chat.say("hello")
        client.post("/api/v1/memories/add", json={"content": "takes the early ferry"})
        chat.say("again")
        assert_no_context_in_stored_chat(chat)

    requests = chat.requests()
    assert_no_synthetic_context_calls(requests)
    recalled = context_results(requests[-1], "memory_context")
    assert len(recalled) == 2 and "lives by the harbour" in recalled[0], (
        f"the first turn's recalled memory did not stay on the first user message: {recalled}"
    )
    assert "takes the early ferry" in recalled[-1], (
        f"the new memory was not appended as a <memory_context> block: {recalled}"
    )
    assert_append_only(requests, chat.generated)


def test_switching_web_search_on_mid_chat_rewrites_the_prefix(
    cached_setup, admin, preserve, make_user, upstream
):
    preserve(RETRIEVAL_CONFIG)
    with admin.client() as client:
        save_web_settings(client, ENABLE_WEB_SEARCH=True)
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("hello")
        chat.say("look it up", features={"web_search": True})

    assert first_break(chat.requests(), chat.generated) is not None


def test_editing_an_earlier_message_rewrites_the_prefix(cached_setup, make_user, upstream):
    with make_user().client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say("hello")
        branch_point = chat.parent_id
        chat.say("when does the ferry leave?")
        chat.parent_id = branch_point  # the edit is a new version of the second message
        chat.say("when does the bus leave?")

    assert first_break(chat.requests(), chat.generated) is not None
