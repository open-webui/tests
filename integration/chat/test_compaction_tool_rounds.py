"""A reply that ran many tool calls in a row could grow past the model's context.

Dev 67cfa917c (issue open-webui/open-webui#27599). With context compaction on and native
function calling, the context was compacted only before a reply started, so a reply that kept
calling tools sent every earlier round again on each round. Now, once the context passes the token
threshold between two tool rounds, the older rounds are summarized and the next request carries
the user's question, the summary as a system message and the recent rounds. The cut falls only
in front of an assistant message that calls tools, so every call stays with its results, and the
summary prompt now lists each call's tool name and arguments. Below the threshold, or with
compaction switched off, the whole run is sent on every round as before.

The provider's prefix cache only survives requests that append: here that holds for every pair
of requests except the one right after a summary was made.

Fix bcf540a98 (issue open-webui/open-webui#32306) closes two gaps. Between rounds the size was
judged from a character estimate and the token count the provider reported was ignored, so a run
the provider counted far over the threshold (long reasoning, dense code) was never compacted and
died on the context limit; now the count of the last request decides, sent as usage on the closing
chunk, in a trailing chunk or as llama.cpp timings. And a summary made inside a reply was dropped
when the reply finished, so the next message, a regenerate and a Continue resent the whole run;
the reply now keeps its latest summary and where it cut, the next request resumes from there and
the saved chat still shows every round.

Calling tools in legacy mode happens before the reply starts, so it has no rounds to compact and
gets no test here (the suite adds none for legacy mode).

Discriminates: in a backend copy of dev 436f06ca5 with 67cfa917c reverted, no summary is made
inside the reply and every test fails (the threshold-off cases on their control run, the same run
over the threshold, which must be compacted before the quiet run counts).
On bcf540a98~1 (29289f5ba) the provider-count tests fail (no summary is made) and the next-message
test fails (the follow-up resends all twelve pages); the under-count control and the next message
after a run that was never compacted pass on both.
With the cut allowed at any message, the pairing and crossing tests fail (a result is sent
without its call); with the tool calls left out of the summary prompt, only the summary-prompt
test fails, in its plain-prompt case.

Since dev a8b478ed7 the summary request replays the run's own request with the summary
instructions appended, so the calls reach it as they are; the plain prompt, which must name each
call, is sent when the provider refuses the replay or the summary goes to another model. Since dev
4eefb2c310 (open-webui/open-webui#37151, PR #37196) both paths send only the compacted rounds and
leave the kept recent rounds out of the summary request.

Two gaps between turn summaries and summaries made inside a reply. A turn that started from a
summary and then compacted between tool rounds wrote the new summary without the old one whenever
the plain prompt was used, a filter on the model or a refused replay
(open-webui/open-webui#34141), so the next turns lost what the old summary held. And a summary
made inside a reply may keep rounds of earlier replies; a turn summary saved inside those rounds
was ignored on the next message, which went back to the older run summary and resent turns the
newer one covered (open-webui/open-webui#34140).

Discriminates: on dev 262a8c6f7 the filter and refused-replay cases of the previous-summary test
fail (the run's summary request does not hold the turn's summary) and pass with the #34141 fix;
its replayed case passes on both. The turn-summary test fails on dev 262a8c6f7 (the next message
resumes from the run summary) and passes with the #34140 fix.

A reply whose tool result was too big for the next model call ended on the provider's error,
and its stored token count was the one from before that result arrived, so every later message
was judged far under the threshold and resent the result (open-webui/open-webui#34434).
Discriminates: on dev fcff23152 the context-limit test fails (no summary, the result resent)
and passes with fix e1b835769.

When the model call right after a compaction inside a reply failed (a rate limit, mid-stream or
as a 429 before streaming), the reply kept the provider's count from before the compaction, so the
context gauge counted the cut rounds and the next message was compacted again although the history
after the summary was small (open-webui/open-webui#35644).
Discriminates: on dev f1bcf9369 both failing cases fail (the gauge reads the count from before the
compaction) and pass with the fix; the two answered cases pass on both.

Fix 729994a0c3 (PR open-webui/open-webui#37056, issue #37042): after compaction between tool calls
in a multi-turn chat where the cut keeps an earlier turn's tool-call assistant message alongside the
current user turn, the request sent to the provider started with an assistant message after the
system prompt, which providers such as Gemini and Anthropic reject with 400. Open WebUI now inserts
a short user bridge message (`Earlier messages were summarized above.`) before that assistant
message in the outgoing request only, keeping it out of the stored chat.
Discriminates: passes on dev 329d62a727; with 729994a0c3 reverted, the first non-system message
after compaction in the multi-turn tool-compaction test is an assistant message instead of the
bridge user message.
"""

from __future__ import annotations

import itertools
import json
import time
import uuid
from contextlib import ExitStack

import httpx
import pytest

from harness import upstream as reply
from harness.chat import NO_BACKGROUND_TASKS, ChatTurn, ask
from harness.plugins import installed_function
from harness.prompt_caching import prefix_break
from harness.python_tools import python_tool
from harness.tool_calls import without_hidden_calls
from harness.upstream import MOCK_MODEL_ID, Reply, conversation

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
# two rounds of two results stay under it, a third round passes it
THRESHOLD = 2_400
ROUNDS = 6
ANSWER = "The harbour log is clean."
SUMMARIES = ("SUMMARY OF ROUNDS ONE TO THREE", "SUMMARY OF ROUNDS THREE TO FIVE")
CALL_IDS = itertools.count(1)
# the run estimates at a few thousand tokens, far under it
COUNTED_THRESHOLD = 100_000
# the provider's count per request: the third passes it, as a long reasoning trace does
COUNTED_OVER = (8_000, 30_000, 110_000, 12_000, 16_000, 20_000, 24_000)
COUNTED_UNDER = (8_000, 16_000, 24_000, 32_000, 40_000, 48_000, 56_000)
FOLLOW_UP = "and the night shift log?"

TOOL_SOURCE = '''
class Tools:
    async def read_log(self, page: str) -> str:
        """Read one page of the harbour log."""
        return "entry " * 300
'''


@pytest.fixture(scope="module")
def log_tool(admin):
    with python_tool(admin, TOOL_SOURCE, name="Harbour log") as tool_id:
        yield tool_id


@pytest.fixture
def compaction(admin, preserve):
    """`compaction(enable, threshold, retention)`: the chat settings, by default keeping 10% so a
    cut lands mid-round."""
    preserve(CHAT_CONFIG)

    def configure(enable: bool = True, threshold: int = THRESHOLD, retention: int = 10) -> None:
        with admin.client() as client:
            current_resp = client.get(CHAT_CONFIG[0])
            current_resp.raise_for_status()
            updated = client.post(
                CHAT_CONFIG[1],
                json={
                    **current_resp.json(),
                    "ENABLE_CONTEXT_COMPACTION": enable,
                    "CONTEXT_COMPACTION_TOKEN_THRESHOLD": threshold,
                    "CONTEXT_COMPACTION_TOKEN_CAP": threshold,
                    "CONTEXT_COMPACTION_RETENTION_PERCENTAGE": retention,
                },
            )
        assert updated.status_code == 200, updated.text

    return configure


def is_summary_request(body: dict) -> bool:
    return not body.get("stream")


def answering(prompt: str):
    """The chat's own requests only: the summary prompt quotes the question too."""
    asks_about = reply.answering(prompt)
    return lambda body: bool(body.get("stream")) and asks_about(body)


def page_name(number: int) -> str:
    return f"harbour-page-{number}"


def tool_round(number: int) -> Reply:
    """Round `number` reads two log pages at once."""
    calls = [
        reply.tool_call(
            "read_log", {"page": page_name(page)}, call_id=f"call_{next(CALL_IDS)}"
        ).tool_calls[0]
        for page in (2 * number - 1, 2 * number)
    ]
    return Reply(tool_calls=calls)


def counted(scripted: Reply, prompt_tokens: int, shape: str) -> Reply:
    """`scripted` carrying the provider's token count of the request it answers."""
    if shape == "llama.cpp":
        scripted.timings = {"cache_n": prompt_tokens - 500, "prompt_n": 500, "predicted_n": 40}
        return scripted
    scripted.usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 40,
        "total_tokens": prompt_tokens + 40,
    }
    scripted.usage_last = shape == "trailing-usage"
    return scripted


def long_tool_run(
    client: httpx.Client,
    upstream,
    tool_id: str,
    counts: tuple[int, ...] | None = None,
    shape: str = "usage",
) -> tuple[ChatTurn, dict]:
    prompt = f"read the whole harbour log [{uuid.uuid4().hex[:6]}]"
    rounds = [tool_round(number) for number in range(1, ROUNDS + 1)]
    scripted_replies = [*rounds, reply.text(ANSWER)]
    for number, scripted in enumerate(scripted_replies):
        scripted.match = answering(prompt)
        upstream.queue(counted(scripted, counts[number], shape) if counts else scripted)
    upstream.queue(*(reply.text(summary, match=is_summary_request) for summary in SUMMARIES))
    return ask(client, prompt, tool_ids=[tool_id], timeout=90)


def provider_rounds(upstream) -> list[tuple[dict, bool]]:
    """Each streamed request, and whether a summary was made since the request before it."""
    rounds, summarized = [], False
    for body in upstream.chat_requests():
        if is_summary_request(body):
            summarized = True
            continue
        rounds.append((body, summarized))
        summarized = False
    return rounds


def summary_requests(upstream) -> list[dict]:
    return [body for body in upstream.chat_requests() if is_summary_request(body)]


def last_chat_request(upstream) -> dict:
    return [body for body in upstream.chat_requests() if not is_summary_request(body)][-1]


def follow_up(client: httpx.Client, upstream, tool_id: str, run: ChatTurn) -> tuple[ChatTurn, dict]:
    prompt = f"{FOLLOW_UP} [{uuid.uuid4().hex[:6]}]"
    upstream.queue(reply.text("The night shift was quiet.", match=answering(prompt)))
    return ask(
        client, prompt, chat_id=run.chat_id, parent_id=run.assistant_message_id, tool_ids=[tool_id]
    )


def resend(
    client: httpx.Client, upstream, tool_id: str, run: ChatTurn, turn: ChatTurn, *, continuing: bool
) -> dict:
    """Regenerate the reply to `turn`, or continue it, as the web client sends them."""
    chat_resp = client.get(f"/api/v1/chats/{turn.chat_id}")
    chat_resp.raise_for_status()
    stored = chat_resp.json()["chat"]["history"]["messages"]
    question = stored[turn.user_message_id]["content"]
    marker = f"resent {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text(marker, match=answering(question)))
    assistant_id = turn.assistant_message_id if continuing else str(uuid.uuid4())
    payload = {
        "model": MOCK_MODEL_ID,
        "messages": [{"role": "user", "content": question}],
        "stream": True,
        "chat_id": turn.chat_id,
        "parent_id": run.assistant_message_id,
        "id": assistant_id,
        "user_message": {
            **stored[turn.user_message_id],
            "childrenIds": sorted({turn.assistant_message_id, assistant_id}),
        },
        "tool_ids": [tool_id],
        "session_id": f"harness-{uuid.uuid4().hex[:8]}",
        "background_tasks": NO_BACKGROUND_TASKS,
    }
    if continuing:
        payload["assistant_message_id"] = assistant_id
    accepted = client.post("/api/chat/completions", json=payload)
    assert accepted.status_code == 200, accepted.text
    # a continued reply is already marked done, so wait for the new text
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        polled = client.get(f"/api/v1/chats/{turn.chat_id}")
        polled.raise_for_status()
        stored = polled.json()["chat"]["history"]["messages"]
        message = stored.get(assistant_id, {})
        if message.get("done") and marker in str(message.get("content")):
            return last_chat_request(upstream)
        time.sleep(0.1)
    raise AssertionError(f"the resent reply never finished: {stored.get(assistant_id)}")


def resumed_from_the_last_summary(body: dict) -> list[str]:
    """Why a request misses the run's last summary or resends rounds before it."""
    messages, problems = conversation(body), []
    pages = called_pages(messages)
    if pages != [page_name(page) for page in range(9, 13)]:
        problems.append(f"{len(pages)} pages resent ({len(json.dumps(messages))} chars): {pages}")
    system = [entry["content"] for entry in messages if entry["role"] == "system"]
    if f"[CONVERSATION SUMMARY]\n{SUMMARIES[1]}" not in system:
        problems.append(f"the run's last summary is missing: {system}")
    if SUMMARIES[0] in json.dumps(messages):
        problems.append("the run's first summary came back")
    if not str(messages[1]["content"]).startswith("read the whole harbour log"):
        problems.append("the run's question is missing")
    return problems + unpaired(messages)


def called_pages(messages: list[dict]) -> list[str]:
    return [
        json.loads(call["function"]["arguments"])["page"]
        for message in messages
        for call in message.get("tool_calls") or []
        if call["function"]["name"] == "read_log"
    ]


def unpaired(messages: list[dict]) -> list[str]:
    """Calls sent without their result and results sent without their call."""
    problems, open_calls = [], set()
    for message in messages:
        if message["role"] == "tool":
            if message.get("tool_call_id") not in open_calls:
                problems.append(f"result {message.get('tool_call_id')} without its call")
            open_calls.discard(message.get("tool_call_id"))
            continue
        problems += [f"call {call_id} without its result" for call_id in sorted(open_calls)]
        open_calls = {call["id"] for call in message.get("tool_calls") or []}
    return problems + [f"call {call_id} without its result" for call_id in sorted(open_calls)]


def test_a_long_tool_run_is_compacted_between_rounds(make_user, upstream, compaction, log_tool):
    compaction()
    with make_user().client() as client:
        turn, message = long_tool_run(client, upstream, log_tool)

    rounds = provider_rounds(upstream)
    assert len(rounds) == ROUNDS + 1
    assert [summarized for _, summarized in rounds] == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
    ], "the reply was not compacted after its third and fifth rounds"
    fourth = conversation(rounds[3][0])
    assert [entry["role"] for entry in fourth] == ["system", "user", "assistant", "tool", "tool"]
    assert fourth[0]["content"] == f"[CONVERSATION SUMMARY]\n{SUMMARIES[0]}"
    assert fourth[1]["content"].startswith("read the whole harbour log")
    assert called_pages(fourth) == [page_name(5), page_name(6)]
    last = rounds[-1][0]["messages"]
    assert last[0]["content"] == f"[CONVERSATION SUMMARY]\n{SUMMARIES[1]}"
    assert called_pages(last) == [page_name(page) for page in range(9, 13)]

    assert ANSWER in message["content"]
    calls = [
        item for item in without_hidden_calls(message["output"]) if item["type"] == "function_call"
    ]
    assert len(calls) == 2 * ROUNDS, "the stored reply lost rounds the request left out"


def test_each_tool_call_stays_with_its_result(make_user, upstream, compaction, log_tool):
    compaction()
    with make_user().client() as client:
        long_tool_run(client, upstream, log_tool)

    rounds = provider_rounds(upstream)
    assert any(summarized for _, summarized in rounds), "the reply was never compacted"
    for number, (body, _) in enumerate(rounds, start=1):
        assert unpaired(body["messages"]) == [], f"request {number}"


def is_replayed_summary_request(body: dict) -> bool:
    """The run's request replayed with the summary instructions; the plain prompt is one message."""
    return is_summary_request(body) and len(body["messages"]) > 1


@pytest.mark.parametrize("replay_refused", [False, True], ids=["replayed", "plain-prompt"])
def test_the_summary_request_names_the_tools_and_arguments(
    make_user, upstream, compaction, log_tool, replay_refused
):
    compaction()
    if replay_refused:
        upstream.queue(
            *(
                reply.error(400, "context length exceeded", match=is_replayed_summary_request)
                for _ in SUMMARIES
            )
        )
    with make_user().client() as client:
        long_tool_run(client, upstream, log_tool)

    answered = [
        json.dumps(body["messages"])
        for body in summary_requests(upstream)
        if not (replay_refused and is_replayed_summary_request(body))
    ]
    assert len(answered) == len(SUMMARIES), f"{len(answered)} summary requests were answered"
    first, second = answered
    assert "read_log" in first
    for page in range(1, 5):
        assert page_name(page) in first, (
            f"compacted page {page} is missing from the first summary request"
        )
    for page in (5, 6):
        assert page_name(page) not in first, (
            f"kept page {page} was sent to the first summary request"
        )
    assert SUMMARIES[0] in second, "the second summary was not given the first one"
    assert "read_log" in second
    for page in range(5, 9):
        assert page_name(page) in second, (
            f"compacted page {page} is missing from the second summary request"
        )
    for page in (9, 10):
        assert page_name(page) not in second, (
            f"kept page {page} was sent to the second summary request"
        )


def test_between_compactions_requests_only_append(make_user, upstream, compaction, log_tool):
    compaction()
    with make_user().client() as client:
        long_tool_run(client, upstream, log_tool)

    rounds = provider_rounds(upstream)
    appended_after_a_summary = False
    for number in range(1, len(rounds)):
        (earlier, earlier_summarized), (later, summarized) = rounds[number - 1], rounds[number]
        if summarized:
            continue
        broken = prefix_break(earlier, later)
        assert broken is None, f"request {number + 1} of {len(rounds)}: {broken}"
        appended_after_a_summary |= earlier_summarized
    assert appended_after_a_summary, "no request followed a compacted one without a summary"


@pytest.mark.parametrize(
    "enable,threshold",
    [
        pytest.param(True, 1_000_000, id="under-threshold"),
        pytest.param(False, THRESHOLD, id="switched-off"),
    ],
)
def test_without_passing_an_active_threshold_the_run_is_sent_whole(
    make_user, upstream, compaction, log_tool, enable, threshold
):
    compaction()
    with make_user().client() as client:
        long_tool_run(client, upstream, log_tool)
        assert summary_requests(upstream), (
            "control: the same run over the threshold was not compacted"
        )
        upstream.reset()
        compaction(enable=enable, threshold=threshold)
        turn, message = long_tool_run(client, upstream, log_tool)
        follow_up(client, upstream, log_tool, turn)

    assert summary_requests(upstream) == []
    requests = [body for body, _ in provider_rounds(upstream)]
    for number, (earlier, later) in enumerate(zip(requests, requests[1:]), start=2):
        assert prefix_break(earlier, later) is None, f"request {number}"
    assert called_pages(requests[-2]["messages"]) == [page_name(page) for page in range(1, 13)]
    assert ANSWER in message["content"]
    assert called_pages(requests[-1]["messages"]) == [page_name(page) for page in range(1, 13)], (
        "the next message lost rounds of a run that was never compacted"
    )


@pytest.mark.parametrize("shape", ["usage", "trailing-usage", "llama.cpp"])
def test_a_provider_count_over_the_threshold_compacts_short_rounds(
    make_user, upstream, compaction, log_tool, shape
):
    compaction(threshold=COUNTED_THRESHOLD)
    with make_user().client() as client:
        _, message = long_tool_run(client, upstream, log_tool, COUNTED_OVER, shape)

    rounds = provider_rounds(upstream)
    assert [summarized for _, summarized in rounds] == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ], f"the provider counted {COUNTED_OVER[2]} tokens after round three and nothing was compacted"
    fourth = rounds[3][0]["messages"]
    assert fourth[0]["content"] == f"[CONVERSATION SUMMARY]\n{SUMMARIES[0]}"
    assert page_name(1) not in json.dumps(fourth)
    assert unpaired(fourth) == []
    assert ANSWER in message["content"]


def test_a_provider_count_under_the_threshold_keeps_the_run_whole(
    make_user, upstream, compaction, log_tool
):
    compaction(threshold=COUNTED_THRESHOLD)
    with make_user().client() as client:
        long_tool_run(client, upstream, log_tool, COUNTED_UNDER)

    assert summary_requests(upstream) == []
    last = last_chat_request(upstream)["messages"]
    assert called_pages(last) == [page_name(page) for page in range(1, 13)]


def test_the_next_message_resumes_from_the_runs_last_summary(
    make_user, upstream, compaction, log_tool
):
    compaction()
    with make_user().client() as client:
        run, _ = long_tool_run(client, upstream, log_tool)
        assert len(summary_requests(upstream)) == 2, "control: the run was not compacted twice"
        upstream.reset()
        turn, answer = follow_up(client, upstream, log_tool, run)
        sent = {"next message": last_chat_request(upstream)}
        sent["regenerate"] = resend(client, upstream, log_tool, run, turn, continuing=False)
        sent["continue"] = resend(client, upstream, log_tool, run, turn, continuing=True)
        stored_resp = client.get(f"/api/v1/chats/{run.chat_id}")
        stored_resp.raise_for_status()
        stored = stored_resp.json()["chat"]["history"]["messages"]

    assert answer["content"] == "The night shift was quiet."
    for action, body in sent.items():
        assert resumed_from_the_last_summary(body) == [], action
    shown = stored[run.assistant_message_id]
    assert ANSWER in shown["content"]
    for kind in ("function_call", "function_call_output"):
        items = [item for item in without_hidden_calls(shown["output"]) if item["type"] == kind]
        assert len(items) == 2 * ROUNDS, f"the saved run lost {kind} items"


PASS_THROUGH_FILTER = """
class Filter:
    async def inlet(self, body: dict) -> dict:
        return body
"""
EARLIER_SUMMARY = "SUMMARY OF THE FIRST TURNS"
RUN_SUMMARY = "SUMMARY OF THE RUN SO FAR"
TURN_SUMMARY = "SUMMARY UP TO THE FIFTH QUESTION"
UNDER = 1_000
OVER = 110_000


def counted_turn(
    client: httpx.Client,
    upstream,
    tool_id: str,
    number: int,
    counts: tuple[int, ...],
    previous: ChatTurn | None = None,
) -> ChatTurn:
    """Turn `number` reads one page per round, a round per count but the last, which answers.

    Each reply carries its count as the provider's usage."""
    prompt = f"question {number} [{uuid.uuid4().hex[:6]}]"
    rounds = [
        reply.tool_call(
            "read_log", {"page": page_name(100 * number + page)}, call_id=f"call_{next(CALL_IDS)}"
        )
        for page in range(len(counts) - 1)
    ]
    for scripted, prompt_tokens in zip([*rounds, reply.text(f"answer {number}")], counts):
        scripted.match = answering(prompt)
        upstream.queue(counted(scripted, prompt_tokens, "usage"))
    options = (
        {"chat_id": previous.chat_id, "parent_id": previous.assistant_message_id}
        if previous
        else {}
    )
    turn, _ = ask(client, prompt, tool_ids=[tool_id], timeout=60, **options)
    return turn


@pytest.mark.parametrize("route", ["replayed", "filter", "replay-refused"])
def test_a_summary_inside_a_reply_keeps_the_summary_the_turn_started_from(
    admin, make_user, upstream, compaction, log_tool, route
):
    """open-webui/open-webui#34141: with the plain summary prompt, a summary made between tool
    rounds was not given the summary its turn started from, so the next turns lost it."""
    compaction(threshold=COUNTED_THRESHOLD)
    if route == "replay-refused":
        upstream.queue(
            *(
                reply.error(400, "context length exceeded", match=is_replayed_summary_request)
                for _ in range(2)
            )
        )
    upstream.queue(
        *(
            reply.text(summary, match=is_summary_request)
            for summary in (EARLIER_SUMMARY, RUN_SUMMARY)
        )
    )
    with ExitStack() as stack:
        if route == "filter":
            stack.enter_context(installed_function(admin, PASS_THROUGH_FILTER, is_global=True))
        with make_user().client() as client:
            turn = None
            for number, counts in ((1, (UNDER, UNDER)), (2, (UNDER, UNDER)), (3, (UNDER, OVER))):
                turn = counted_turn(client, upstream, log_tool, number, counts, turn)
            # the fourth turn starts compacted, then its run passes the threshold after round two
            counted_turn(client, upstream, log_tool, 4, (UNDER, OVER, UNDER, UNDER), turn)

    answered = [
        body
        for body in summary_requests(upstream)
        if not (route == "replay-refused" and is_replayed_summary_request(body))
    ]
    assert len(answered) == 2, f"{len(answered)} summary requests were answered"
    assert EARLIER_SUMMARY not in json.dumps(answered[0])
    assert EARLIER_SUMMARY in json.dumps(answered[1]), (
        "the summary made inside the run was not given the summary its turn started from"
    )


def test_the_next_message_resumes_from_a_turn_summary_made_after_a_run_summary(
    make_user, upstream, compaction, log_tool
):
    """open-webui/open-webui#34140: a run summary whose kept rounds reach back into earlier
    replies was resumed from even after a newer turn summary was saved inside those rounds."""
    compaction(threshold=COUNTED_THRESHOLD, retention=40)
    upstream.queue(
        *(reply.text(summary, match=is_summary_request) for summary in (RUN_SUMMARY, TURN_SUMMARY))
    )
    with make_user().client() as client:
        turn = None
        for number in (1, 2, 3, 4):
            turn = counted_turn(client, upstream, log_tool, number, (UNDER, UNDER), turn)
        # the fifth run is summarized after its first round and ends over the threshold
        turn = counted_turn(client, upstream, log_tool, 5, (OVER, UNDER, OVER), turn)
        turn = counted_turn(client, upstream, log_tool, 6, (UNDER,), turn)
        assert len(summary_requests(upstream)) == 2, "control: the chat was not compacted twice"
        compacted = last_chat_request(upstream)
        upstream.reset()
        counted_turn(client, upstream, log_tool, 7, (UNDER,), turn)

    sent = last_chat_request(upstream)
    system = [entry["content"] for entry in conversation(sent) if entry["role"] == "system"]
    assert f"[CONVERSATION SUMMARY]\n{TURN_SUMMARY}" in system, (
        f"the turn summary is missing: {system}"
    )
    assert RUN_SUMMARY not in json.dumps(sent), "the older run summary came back"
    pages = called_pages(conversation(sent))
    assert pages == called_pages(conversation(compacted)), (
        f"rounds before the turn summary came back: {pages}"
    )
    assert unpaired(conversation(sent)) == []


DUMP_TOOL_SOURCE = '''
class Tools:
    async def dump_table(self, name: str) -> str:
        """Dump a whole table."""
        return "row " * 20_000
'''


def test_the_next_message_compacts_a_reply_whose_tool_result_hit_the_context_limit(
    make_user, admin, upstream, compaction
):
    """open-webui/open-webui#34434: a tool result too big for the next model call ended the
    reply with an error, and every later message resent it without compacting."""
    compaction(threshold=COUNTED_THRESHOLD)
    tag = uuid.uuid4().hex[:6]
    prompt, follow_up_prompt = f"dump the orders table [{tag}]", f"just the totals then [{tag}]"
    upstream.queue(
        counted(
            reply.tool_call("dump_table", {"name": "orders"}, match=answering(prompt)),
            85_000,
            "usage",
        ),
        reply.error(400, "maximum context length exceeded", match=answering(prompt)),
        reply.text(SUMMARIES[0], match=is_summary_request),
        reply.text("The totals are fine.", match=answering(follow_up_prompt)),
    )
    with python_tool(admin, DUMP_TOOL_SOURCE, name="Table dump") as tool_id:
        with make_user().client() as client:
            turn, failed = ask(client, prompt, tool_ids=[tool_id])
            assert failed.get("error"), f"control: the reply did not hit the limit: {failed}"
            chat_resp = client.get(f"/api/v1/chats/{turn.chat_id}")
            chat_resp.raise_for_status()
            usage = chat_resp.json()["context_usage"]
            ask(
                client,
                follow_up_prompt,
                chat_id=turn.chat_id,
                parent_id=turn.assistant_message_id,
                tool_ids=[tool_id],
            )

    assert usage["tokens"] > COUNTED_THRESHOLD, (
        f"the context gauge leaves out the tool result: {usage['tokens']} tokens"
    )
    assert summary_requests(upstream), "the next message was not compacted"
    sent = last_chat_request(upstream)
    assert "row row" not in json.dumps(sent), (
        f"the next message resent the tool result ({len(json.dumps(sent))} chars)"
    )
    assert f"[CONVERSATION SUMMARY]\n{SUMMARIES[0]}" in sent["messages"][0]["content"]


@pytest.mark.parametrize(
    "after_compaction",
    ["fails-mid-stream", "refused", "answers", "answers-after-an-uncounted-round"],
)
def test_a_call_failing_right_after_a_compaction_does_not_compact_the_next_message(
    make_user, upstream, compaction, log_tool, after_compaction
):
    """open-webui/open-webui#35644: when the model call right after a compaction inside a reply
    failed, mid-stream or with a 429 before streaming, the reply kept the provider's count from
    before the compaction, so the context gauge still counted the cut rounds and the next message
    was compacted again. A call that answers keeps its count, also when an earlier round of the
    run reported none."""
    compaction(threshold=COUNTED_THRESHOLD)
    prompt = f"read the whole harbour log [{uuid.uuid4().hex[:6]}]"
    rounds = [
        counted(tool_round(number), prompt_tokens, "usage")
        for number, prompt_tokens in zip((1, 2, 3), COUNTED_OVER)
    ]
    if after_compaction == "answers-after-an-uncounted-round":
        rounds[0].usage = None
    fails = after_compaction in ("fails-mid-stream", "refused")
    last_call = {
        "fails-mid-stream": reply.failed_stream(),
        "refused": reply.error(429, "Rate limit reached for requests."),
    }.get(after_compaction) or counted(reply.text(ANSWER), COUNTED_OVER[3], "usage")
    for scripted in [*rounds, last_call]:
        scripted.match = answering(prompt)
        upstream.queue(scripted)
    upstream.queue(reply.text(SUMMARIES[0], match=is_summary_request))
    with make_user().client() as client:
        run, message = ask(client, prompt, tool_ids=[log_tool], timeout=90)
        assert len(summary_requests(upstream)) == 1, "control: the run was not compacted"
        assert bool(message.get("error")) == fails, (
            f"control: the call after the compaction did not go as scripted: {message.get('error')}"
        )
        chat_resp = client.get(f"/api/v1/chats/{run.chat_id}")
        chat_resp.raise_for_status()
        usage = chat_resp.json()["context_usage"]
        follow_up(client, upstream, log_tool, run)

    assert usage["tokens"] < COUNTED_THRESHOLD, (
        f"the context gauge still counts the compacted rounds: {usage['tokens']} tokens"
    )
    if not fails:
        assert usage["tokens"] >= COUNTED_OVER[3], (
            "the provider's count after the compaction was ignored"
        )
    assert len(summary_requests(upstream)) == 1, "the next message was compacted again"
    sent = last_chat_request(upstream)
    assert sent["messages"][0]["content"] == f"[CONVERSATION SUMMARY]\n{SUMMARIES[0]}"
    assert called_pages(sent["messages"]) == [page_name(5), page_name(6)]


BRIDGE_MESSAGE = "Earlier messages were summarized above."


@pytest.mark.parametrize("with_system_prompt", [False, True], ids=["no-system", "with-system"])
def test_compaction_between_tool_calls_in_a_multi_turn_chat_starts_with_a_user_bridge_message(
    make_user, upstream, compaction, log_tool, with_system_prompt
):
    """open-webui/open-webui#37042 (fix 729994a0c3): when mid-reply compaction cuts onto an earlier
    assistant tool-call message while keeping the current user prompt, Open WebUI inserts a bridge
    user message in the provider request without saving it to the chat."""
    compaction(threshold=COUNTED_THRESHOLD, retention=40)
    upstream.queue(reply.text(RUN_SUMMARY, match=is_summary_request))
    system_history = [{"role": "system", "content": "Be brief."}] if with_system_prompt else None

    with make_user().client() as client:
        turn = None
        for number in (1, 2, 3):
            turn = counted_turn(client, upstream, log_tool, number, (UNDER, UNDER), turn)
        prompt = f"question 4 [{uuid.uuid4().hex[:6]}]"
        first_call = reply.tool_call(
            "read_log", {"page": page_name(401)}, call_id=f"call_{next(CALL_IDS)}"
        )
        final_answer = reply.text("answer 4")
        for scripted, prompt_tokens in ((first_call, OVER), (final_answer, UNDER)):
            scripted.match = answering(prompt)
            upstream.queue(counted(scripted, prompt_tokens, "usage"))
        turn4, reply4 = ask(
            client,
            prompt,
            chat_id=turn.chat_id,
            parent_id=turn.assistant_message_id,
            tool_ids=[log_tool],
            history=system_history,
            timeout=60,
        )
        stored_chat = client.get(f"/api/v1/chats/{turn4.chat_id}")
        stored_chat.raise_for_status()
        chat_dump = json.dumps(stored_chat.json()["chat"])

    assert reply4["content"] == "answer 4", f"the compacted multi-turn reply failed: {reply4}"
    rounds = provider_rounds(upstream)
    compacted_rounds = [body for body, summarized in rounds if summarized]
    assert len(compacted_rounds) == 1, "control: turn 4 did not compact between tool rounds"

    sent_messages = conversation(compacted_rounds[0])
    leading_system = list(itertools.takewhile(lambda m: m["role"] == "system", sent_messages))
    after_system = sent_messages[len(leading_system) :]
    assert any(f"[CONVERSATION SUMMARY]\n{RUN_SUMMARY}" in m["content"] for m in leading_system), (
        f"the compaction summary is missing from system messages: {leading_system}"
    )
    if with_system_prompt:
        assert leading_system[0]["content"].startswith("Be brief."), leading_system
    assert after_system[0] == {"role": "user", "content": BRIDGE_MESSAGE}, (
        "the first non-system message after multi-turn tool compaction was not the user bridge "
        f"message: {[m['role'] for m in after_system[:3]]}, first={after_system[0]}"
    )
    assert after_system[1]["role"] == "assistant" and after_system[1].get("tool_calls"), (
        f"expected the kept earlier assistant tool call right after the bridge: {after_system[:3]}"
    )
    assert unpaired(sent_messages) == []
    assert BRIDGE_MESSAGE not in chat_dump, "the bridge user message leaked into the saved chat"
