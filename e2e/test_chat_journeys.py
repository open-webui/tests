"""The everyday chat journeys, driven through the browser against the scripted model.

Each test signs in as a fresh account, so no test sees another test's chats, and scripts the
exact reply the model gives, so every assertion is about what the page does with it.

`test_stop_keeps_the_partial_reply_and_the_next_message_still_sends` is red on dev 62f70a844: since
de73bb830 a reply stopped with Stop never ends on the page, the Stop button stays and the next
message is not answered (open-webui/open-webui#32081, fixed by d12bf062b).
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    conversation,
    expect_reply,
    last_reply,
    replies,
    send,
    stop_button,
)

pytestmark = [pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def chat_page(page_for, make_user):
    page = page_for(make_user())
    return page


def test_a_sent_message_gets_its_reply_and_both_survive_a_reload(chat_page, upstream):
    question = "What is the capital of France?"
    upstream.queue(reply.text("Paris is the capital of France.", match=reply.answering(question)))
    send(chat_page, question)
    expect_reply(chat_page, "Paris is the capital of France.")
    expect(chat_page).to_have_url(re.compile(r"/c/[0-9a-f-]+$"))

    chat_page.reload()
    expect(conversation(chat_page).get_by_text(question)).to_be_visible()
    expect_reply(chat_page, "Paris is the capital of France.")


def test_a_follow_up_is_sent_with_the_earlier_turn(chat_page, upstream):
    upstream.queue(
        reply.text("first answer", match=reply.answering("first question")),
        reply.text("second answer", match=reply.answering("second question")),
    )
    send(chat_page, "first question")
    expect_reply(chat_page, "first answer")
    send(chat_page, "second question")
    expect_reply(chat_page, "second answer")

    follow_up = [
        body for body in upstream.chat_requests() if reply.answering("second question")(body)
    ]
    assert follow_up, "the follow-up request never reached the provider"
    sent = [entry["content"] for entry in reply.conversation(follow_up[-1])]
    assert sent[-3:] == ["first question", "first answer", "second question"]


def test_stop_keeps_the_partial_reply_and_the_next_message_still_sends(chat_page, upstream):
    pieces = [f"part-{index} " for index in range(30)]
    upstream.queue(
        reply.text(pieces, chunk_delay=0.3, match=reply.answering("tell me a long story")),
        reply.text("fresh reply", match=reply.answering("and now something else")),
    )
    send(chat_page, "tell me a long story")
    expect(last_reply(chat_page)).to_contain_text("part-1", timeout=REPLY_TIMEOUT_MS)
    stop_button(chat_page).click()
    expect(stop_button(chat_page)).to_be_hidden()

    stopped_text = last_reply(chat_page).inner_text()
    chat_page.wait_for_timeout(1500)  # five more chunk intervals
    assert last_reply(chat_page).inner_text() == stopped_text
    assert "part-29" not in stopped_text

    send(chat_page, "and now something else")
    expect_reply(chat_page, "fresh reply")


def test_regenerate_replaces_the_reply_with_a_new_one(chat_page, upstream):
    upstream.queue(
        reply.text("first try", match=reply.answering("give me a name")),
        reply.text("second try", match=reply.answering("give me a name")),
    )
    send(chat_page, "give me a name")
    expect_reply(chat_page, "first try")

    last_reply(chat_page).hover()
    conversation(chat_page).get_by_role("button", name="Regenerate").last.click()
    chat_page.get_by_role("menu").get_by_text("Try Again").click()
    expect_reply(chat_page, "second try")
    expect(replies(chat_page)).to_have_count(1)


def test_editing_a_sent_message_resends_it(chat_page, upstream):
    upstream.queue(
        reply.text("answer to the typo", match=reply.answering("wht is 2+2")),
        reply.text("answer to the fix", match=reply.answering("what is 2+2")),
    )
    send(chat_page, "wht is 2+2")
    expect_reply(chat_page, "answer to the typo")

    question = conversation(chat_page).locator(".chat-user").last
    question.hover()
    question.get_by_role("button", name="Edit").click()
    editor = question.locator("textarea")
    editor.fill("what is 2+2")
    chat_page.locator("#confirm-edit-message-button").click()

    expect_reply(chat_page, "answer to the fix")
    resent = [body for body in upstream.chat_requests() if reply.answering("what is 2+2")(body)]
    assert resent, "the edited message never reached the provider"
    assert reply.conversation(resent[-1])[-1]["content"] == "what is 2+2"


def test_reasoning_is_folded_away_above_the_answer(chat_page, upstream):
    upstream.queue(
        reply.text(
            "the answer",
            reasoning="a private chain of thought",
            match=reply.answering("think first"),
        )
    )
    send(chat_page, "think first")
    expect_reply(chat_page, "the answer")
    expect(last_reply(chat_page).get_by_text("Thought for")).to_be_visible()
    thoughts = conversation(chat_page).get_by_text("a private chain of thought")
    expect(thoughts).to_be_hidden()

    last_reply(chat_page).get_by_text("Thought for").click()
    expect(thoughts).to_be_visible()


def test_a_tool_call_runs_and_the_answer_follows_it(chat_page, upstream):
    prompt = "what time is it?"
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(prompt)),
        reply.text("It is now.", match=reply.answering(prompt)),
    )
    send(chat_page, prompt)
    expect_reply(chat_page, "It is now.")

    answered = [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]
    assert answered, "the tool-call turn never reached the provider"
    replayed = answered[-1]["messages"]
    assert any(
        entry["role"] == "tool" and "current_timestamp" in entry["content"] for entry in replayed
    )
