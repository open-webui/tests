"""A reply that ran many tool calls in a row could grow past the model's context.

Dev 67cfa917c (issue open-webui/open-webui#27599). With context compaction on and native
function calling, the context was compacted only before a reply started. Now, once the context
passes the token threshold between two tool rounds, the older rounds are summarized: the chat
shows the Context compacted notice mid-reply, the next request carries the question, the summary
and the recent rounds with every call next to its results, and the reply still finishes. The
stored reply keeps every round and, since dev f465a4be1, each Context compacted notice between the
rounds it summarized, so a reload shows the answer and the next turn is answered.
Between two compactions every request only appends, as the provider's prefix cache needs.
Twin of integration/chat/test_compaction_tool_rounds.py.

Discriminates: passes on dev 436f06ca5; with 67cfa917c reverted in a backend copy the long run is
never compacted, no Context compacted notice appears and the test fails.

The test runs in the main chat and in a side chat. On dev c15f28649 the side chat variant is red
and green on head e791cbdde (fix PR open-webui/open-webui#34064): a New Chat tab beside an empty
chat sent the side conversation instruction ahead of the summary, as open-webui/open-webui#34029
describes for a tab opened from a pinned model.

When the model call right after a compaction inside a reply failed (a rate limit, mid-stream or as
a 429 before streaming), the slash command list and the Status panel still counted the rounds the
summary replaced, from the provider's count before the compaction, and showed the chat over its
threshold where the history left was about 1% of it (open-webui/open-webui#35644, the page's side
of fix PR open-webui/open-webui#35649).
Discriminates: on dev f1bcf9369 both failing cases fail (100% full and 110% used, live and after a
reload) and both answered cases fail while their answer streams (100% and 111%); all pass with the
page's own count fixed. With the cleared count dropped when /compact summarizes the failed reply,
the failing cases fail after the /compact (110% again). With the finished reasoning taken as an
answer, the reasoning case fails while the answer streams (111% again). A call that fails after
some text leaves that text completed and a stopped one leaves it incomplete, both with the count
from before the compaction: on dev both cases fail (110% and 111%), and with the error left out of
the check the failure after some text fails (110%).

A manual /compact stores the summary on the last reply, which kept the provider's count of the
whole history the summary replaced, so the gauge still showed that size, 60% where a few dozen
tokens were left (open-webui/open-webui#35678), and the Status breakdown left `summary` at 0 until
the next turn, hiding its Summary row (open-webui/open-webui#35840).
Discriminates: on dev f1bcf9369 the /compact test fails (60% after the /compact, live and after a
reload) and on dev c4588285f it fails on the missing Summary row right after /compact; both pass
with the page's own count and breakdown fixed; the next reply's count over the threshold shows on
all.

When a message compacted the chat before its reply and that reply failed with a 429 or was
stopped, the gauge kept the count of an earlier reply kept after the summary, which still counted
the history the summary replaced: 101% where a few dozen tokens were left
(open-webui/open-webui#35704). Regenerating the refused reply showed the same old count.
Discriminates: on dev 22fbeabe5 the failed and stopped cases fail (100% full and 101% used) before
the Regenerate step, which the integration twin pins at the server; with the server fixed and the
page not they still fail; all pass with both fixed. The answered case passes on all.
"""

from __future__ import annotations

import itertools
import re
import threading
import time
import uuid

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from harness.prompt_caching import prefix_break
from harness.python_tools import python_tool
from harness.upstream import Reply
from utils.cached_chat import turn_on_tool
from utils.chat_surface import MAIN_CHAT
from utils.chat_ui import (
    chat_input,
    close_menu,
    conversation,
    expect_reply,
    last_reply,
    regenerate_buttons,
    send,
    stop_button,
)

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
THRESHOLD = 2_400
ROUNDS = 6
ANSWER = "The harbour log is clean."
SUMMARIES = ("SUMMARY OF ROUNDS ONE TO THREE", "SUMMARY OF ROUNDS THREE TO FIVE")
LONG_SUMMARY = (
    (
        "The user asked for a full berth inspection across the northern and southern piers, "
        "confirmed tidal windows for three cargo vessels and recorded pilot handoff times. "
    )
    * 3
).strip()
# the run estimates at a few thousand tokens, far under it
COUNTED_THRESHOLD = 100_000
# the provider's count per request: the third passes it, as a long reasoning trace does
COUNTED_OVER = (8_000, 30_000, 110_000)
COUNTED_AFTER_COMPACTION = 12_000
CALL_IDS = itertools.count(1)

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
    preserve(CHAT_CONFIG)

    def configure(enable: bool = True, threshold: int = THRESHOLD) -> None:
        with admin.client() as client:
            current = client.get(CHAT_CONFIG[0]).json()
            updated = client.post(
                CHAT_CONFIG[1],
                json={
                    **current,
                    "ENABLE_CONTEXT_COMPACTION": enable,
                    "CONTEXT_COMPACTION_TOKEN_THRESHOLD": threshold,
                    "CONTEXT_COMPACTION_TOKEN_CAP": threshold,
                    "CONTEXT_COMPACTION_RETENTION_PERCENTAGE": 10,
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


def tool_round(number: int) -> Reply:
    calls = [
        reply.tool_call(
            "read_log", {"page": f"harbour-page-{page}"}, call_id=f"call_{next(CALL_IDS)}"
        ).tool_calls[0]
        for page in (2 * number - 1, 2 * number)
    ]
    return Reply(tool_calls=calls)


def start_long_tool_run(chat, upstream) -> None:
    prompt = f"read the whole harbour log [{uuid.uuid4().hex[:6]}]"
    for scripted in [*(tool_round(number) for number in range(1, ROUNDS + 1)), reply.text(ANSWER)]:
        scripted.match = answering(prompt)
        upstream.queue(scripted)
    upstream.queue(*(reply.text(summary, match=is_summary_request) for summary in SUMMARIES))
    turn_on_tool(chat, "Harbour log")
    send(chat, prompt)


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


def unpaired(messages: list[dict]) -> list[str]:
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


def assert_append_only_between_summaries(rounds: list[tuple[dict, bool]]) -> None:
    for number in range(1, len(rounds)):
        (earlier, _), (later, summarized) = rounds[number - 1], rounds[number]
        if not summarized:
            broken = prefix_break(earlier, later)
            assert broken is None, f"request {number + 1} of {len(rounds)}: {broken}"


def test_a_long_tool_run_is_compacted_mid_reply_and_the_chat_carries_on(
    chat_for, make_user, upstream, compaction, log_tool
):
    """In a side chat: open-webui/open-webui#34029."""
    compaction()
    chat = chat_for(make_user())
    start_long_tool_run(chat, upstream)
    expect(chat.page.get_by_text("Context compacted").first).to_be_visible(timeout=30_000)
    expect_reply(chat, ANSWER)

    rounds = provider_rounds(upstream)
    assert [summarized for _, summarized in rounds] == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
    ], "the reply was not compacted after its third and fifth rounds"
    after_summary = rounds[3][0]["messages"]
    assert after_summary[0]["content"] == f"[CONVERSATION SUMMARY]\n{SUMMARIES[0]}"
    assert [entry["role"] for entry in after_summary[1:]] == ["user", "assistant", "tool", "tool"]
    for number, (body, _) in enumerate(rounds, start=1):
        assert unpaired(body["messages"]) == [], f"request {number}"
    assert_append_only_between_summaries(rounds)

    chat = chat.reload()
    expect_reply(chat, ANSWER)
    # consecutive calls are grouped under one line that counts them, and each compaction stays
    # in the reply between the rounds it summarized: three rounds, two, then the last one
    messages = conversation(chat)
    for calls in (6, 4, 2):
        expect(messages.get_by_text(f"Explored {calls} read_log")).to_be_visible()
    expect(messages.get_by_role("button", name="Context compacted")).to_have_count(2)

    follow_up = f"which page was longest? [{uuid.uuid4().hex[:6]}]"
    upstream.queue(reply.text("They were all the same.", match=answering(follow_up)))
    send(chat, follow_up)
    expect_reply(chat, "They were all the same.")
    sent = provider_rounds(upstream)[-1][0]
    assert reply.conversation(sent)[-1]["content"] == follow_up
    assert unpaired(sent["messages"]) == []

    chat = chat.reload()
    expect_reply(chat, "They were all the same.")
    expect(conversation(chat).get_by_text(ANSWER)).to_be_visible()


def counted(scripted: Reply, prompt_tokens: int) -> Reply:
    """`scripted` carrying the provider's token count of the request it answers."""
    scripted.usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 40,
        "total_tokens": prompt_tokens + 40,
    }
    return scripted


def gauge_percents(chat) -> tuple[int, int]:
    """The share of the context the slash command list and the Status panel show as used."""
    chat_input(chat).click()
    chat.page.keyboard.type("/")
    full = chat.page.get_by_text(re.compile(r"^\d+% full$"))
    expect(full).to_be_visible()
    slash_percent = int(full.text_content().split("%")[0])
    chat.page.keyboard.type("status")
    chat.page.keyboard.press("Enter")
    used = chat.panel.get_by_text(re.compile(r"^Context\s*\d+% used"))
    expect(used).to_be_visible()
    status_percent = int(re.search(r"(\d+)% used", used.text_content()).group(1))
    return slash_percent, status_percent


def assert_gauge(chat, expected: int, moment: str) -> None:
    shown = gauge_percents(chat)
    assert shown == (expected, expected), (
        f"{moment}: the slash command list and the Status panel show {shown}% of the "
        f"context, not {expected}%"
    )


def open_status_menu(chat):
    chat.page.get_by_role("button", name="Status", exact=True).first.click()
    menu = chat.page.get_by_role("menu")
    expect(menu.get_by_text("Chat ID", exact=True)).to_be_visible()
    return menu


def assert_status_summary_row(chat, *, visible: bool, moment: str) -> None:
    """Check whether the Status popup's context breakdown shows the Summary row."""
    menu = open_status_menu(chat)
    try:
        summary_label = menu.get_by_text("Summary", exact=True)
        if visible:
            expect(summary_label, f"{moment}: Status breakdown hid the Summary row").to_be_visible()
            summary_row = summary_label.locator("xpath=..")
            expect(
                summary_row,
                f"{moment}: Status breakdown Summary row did not show a positive token count",
            ).to_have_text(re.compile(r"^\s*Summary\s+[1-9]\d*(?:\.\d)?[km]?\s*$"))
        else:
            expect(
                menu.get_by_text("Conversation", exact=True),
                f"{moment}: Status breakdown did not show Conversation",
            ).to_be_visible()
            expect(
                summary_label, f"{moment}: Status breakdown showed Summary before compaction"
            ).to_have_count(0)
    finally:
        close_menu(chat)


def compact_by_hand(chat, account, upstream, summary: str = SUMMARIES[1]) -> None:
    """/compact, then wait until the summary is stored."""
    upstream.queue(reply.text(summary, match=is_summary_request))
    chat_input(chat).click()
    chat.page.keyboard.type("/compact")
    chat.page.keyboard.press("Enter")
    deadline = time.monotonic() + 30
    with account.client() as client:
        while time.monotonic() < deadline:
            messages = client.get(f"/api/v1/chats/{chat.chat_id}").json()["chat"]["history"]
            if any(m.get("contextSummary") for m in messages["messages"].values()):
                return
            time.sleep(0.2)
    raise AssertionError("/compact stored no summary")


@pytest.mark.chat_surfaces(MAIN_CHAT)
@pytest.mark.parametrize(
    "after_compaction",
    [
        "fails-mid-stream",
        "refused",
        "fails-after-some-text",
        "stopped-after-some-text",
        "answers",
        "answers-after-reasoning",
    ],
)
def test_the_context_gauge_counts_only_what_is_left_when_the_call_after_a_compaction_fails(
    chat_for, make_user, upstream, compaction, log_tool, after_compaction
):
    """open-webui/open-webui#35644: when the model call right after a compaction inside a reply
    failed, mid-stream, with a 429 before streaming or after some text, or was stopped, the gauge
    kept the provider's count from before the compaction and showed the chat over its threshold,
    also after a /compact of that reply. While an answer after the compaction streams, the old
    count does not apply either, also once a reasoning model has finished thinking; once the answer
    ends its own count does."""
    compaction(threshold=COUNTED_THRESHOLD)
    account = make_user()
    chat = chat_for(account)
    prompt = f"read the whole harbour log [{uuid.uuid4().hex[:6]}]"
    rounds = [
        counted(tool_round(number), prompt_tokens)
        for number, prompt_tokens in zip((1, 2, 3), COUNTED_OVER)
    ]
    answer_held = threading.Event()
    reasoning = after_compaction == "answers-after-reasoning"
    last_call = {
        "fails-mid-stream": reply.failed_stream(),
        "refused": reply.error(429, "Rate limit reached for requests."),
        "fails-after-some-text": Reply(
            content=["The harbour ", "log is"],
            stream_error={
                "message": "Rate limit reached for requests.",
                "type": "rate_limit_error",
                "code": "429",
            },
        ),
    }.get(after_compaction) or counted(
        reply.text(
            ["The harbour ", "log is clean."],
            reasoning="Checking the remaining pages." if reasoning else None,
            hold=answer_held,
            # the first piece of the answer, after the role and the reasoning
            hold_after=3 if reasoning else 2,
        ),
        COUNTED_AFTER_COMPACTION,
    )
    for scripted in [*rounds, last_call]:
        scripted.match = answering(prompt)
        upstream.queue(scripted)
    upstream.queue(reply.text(SUMMARIES[0], match=is_summary_request))
    answers = after_compaction.startswith("answers")
    stopped = after_compaction == "stopped-after-some-text"
    try:
        turn_on_tool(chat, "Harbour log")
        send(chat, prompt)
        expect(chat.page.get_by_text("Context compacted").first).to_be_visible(timeout=30_000)
        if answers or stopped:
            expect(last_reply(chat)).to_contain_text("The harbour")
        if answers:
            # the summary and the rounds after it are about 1% of the threshold
            assert_gauge(chat, 1, "while the answer after the compaction streams")
        if stopped:
            stop_button(chat).click()
            expect(stop_button(chat)).to_be_hidden()
    finally:
        answer_held.set()
    shown_reply = ANSWER if answers else "The harbour" if stopped else "Rate limit reached"
    expect_reply(chat, shown_reply)

    expected = 12 if answers else 1
    assert_gauge(chat, expected, "live")
    chat = chat.reload()
    expect_reply(chat, shown_reply)
    assert_gauge(chat, expected, "after a reload")
    if not answers and not stopped:
        compact_by_hand(chat, account, upstream)
        chat = chat.reload()
        assert_gauge(chat, 1, "after /compact of the failed reply")


@pytest.mark.chat_surfaces(MAIN_CHAT)
def test_the_context_gauge_shows_what_is_left_after_a_manual_compact(
    chat_for, make_user, upstream, compaction
):
    """open-webui/open-webui#35678 and #35840: after /compact of a reply the gauge kept the count
    of the history the summary replaced and the Status breakdown hid the Summary row until the next
    turn. A later reply over the threshold still shows its own count."""
    compaction(threshold=COUNTED_THRESHOLD)
    account = make_user()
    chat = chat_for(account)
    prompt = f"describe the harbour [{uuid.uuid4().hex[:6]}]"
    upstream.queue(counted(reply.text(ANSWER, match=answering(prompt)), 60_000))
    send(chat, prompt)
    expect_reply(chat, ANSWER)
    assert_gauge(chat, 60, "before /compact")
    assert_status_summary_row(chat, visible=False, moment="before /compact")

    compact_by_hand(chat, account, upstream, summary=LONG_SUMMARY)
    # the summary and the reply after it are a couple hundred tokens
    used = chat.panel.get_by_text(re.compile(r"^Context\s*\d+% used"))
    expect(used).to_have_text(re.compile(r"^Context\s*0% used"))
    assert_status_summary_row(chat, visible=True, moment="right after /compact")
    chat = chat.reload()
    expect_reply(chat, ANSWER)
    assert_gauge(chat, 0, "after /compact")
    assert_status_summary_row(chat, visible=True, moment="after /compact and reload")

    follow_up = f"and the lighthouse? [{uuid.uuid4().hex[:6]}]"
    upstream.queue(counted(reply.text("It is lit.", match=answering(follow_up)), 120_000))
    send(chat, follow_up)
    expect_reply(chat, "It is lit.")
    shown = gauge_percents(chat)
    assert shown == (100, 120), (
        f"a reply counted over the threshold after /compact shows {shown}% of the context"
    )
    assert_status_summary_row(chat, visible=True, moment="after follow-up")


@pytest.mark.chat_surfaces(MAIN_CHAT)
@pytest.mark.parametrize("reply_after", ["refused", "stopped", "answers"])
def test_the_context_gauge_counts_only_what_is_left_when_the_reply_after_a_compaction_fails(
    chat_for, make_user, upstream, compaction, reply_after
):
    """open-webui/open-webui#35704: when a message compacted the chat before its reply and that
    reply failed with a 429 or was stopped, the gauge kept the count of an earlier reply, which
    still counted the history the summary replaced, also after Regenerate. A reply that answers
    shows its own count. The compaction shows once, on the message that holds the summary."""
    compaction(threshold=COUNTED_THRESHOLD)
    account = make_user()
    chat = chat_for(account)
    tag = uuid.uuid4().hex[:6]
    questions = [f"question {number} [{tag}]" for number in (1, 2, 3)]
    answer_held = threading.Event()
    last_call = {
        "refused": reply.error(429, "Rate limit reached for requests."),
        "stopped": reply.text(["The harbour ", "log is clean."], hold=answer_held, hold_after=2),
        "answers": counted(reply.text(ANSWER), COUNTED_AFTER_COMPACTION),
    }[reply_after]
    last_call.match = answering(questions[2])
    upstream.queue(
        counted(reply.text("First answer.", match=answering(questions[0])), 50_000),
        counted(reply.text("Second answer.", match=answering(questions[1])), 100_500),
        reply.text(SUMMARIES[0], match=is_summary_request),
        last_call,
    )
    shown_reply = {"refused": "Rate limit reached", "stopped": "The harbour", "answers": ANSWER}
    try:
        send(chat, questions[0])
        expect_reply(chat, "First answer.")
        send(chat, questions[1])
        expect_reply(chat, "Second answer.")
        before = gauge_percents(chat)
        assert before == (100, 101), f"control: the second reply's count is not shown: {before}"
        send(chat, questions[2])
        if reply_after == "stopped":
            expect(last_reply(chat)).to_contain_text("The harbour")
            stop_button(chat).click()
            expect(stop_button(chat)).to_be_hidden()
    finally:
        answer_held.set()
    expect_reply(chat, shown_reply[reply_after])

    # the summary and the three short messages left are a few dozen tokens
    expected = 12 if reply_after == "answers" else 0
    assert_gauge(chat, expected, "live")
    chat = chat.reload()
    expect_reply(chat, shown_reply[reply_after])
    assert_gauge(chat, expected, "after a reload")
    expect(conversation(chat).get_by_text("Context compacted")).to_have_count(1)
    if reply_after == "refused":
        upstream.queue(reply.text("Back again.", match=answering(questions[2])))
        regenerate_buttons(chat).last.click()
        chat.page.get_by_text("Try Again").click()
        expect_reply(chat, "Back again.")
        assert_gauge(chat, 0, "after Regenerate")
