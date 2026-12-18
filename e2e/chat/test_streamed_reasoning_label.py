"""Streamed reasoning: the thinking block shows how long the model thought while the answer streams.

Commit f55e09e50 (backend `utils/middleware.py`): a reasoning stream now announces its item
with `response.output_item.added` and closes it with `response.output_item.done`, which carries
the duration. Without them the block has no duration until the whole reply finishes, so it reads
a bare "Thought" while the answer is already streaming below it.

Discriminates: passes on dev b5a20423e; in a backend copy with f55e09e50 reverted the block reads
"Thought" without the duration mid-stream and the test fails.

Commit e2691ada3d (PR #36763): opening a finished thought block while the answer still streams
renders its text on first mount without wrapping every word in `.fade-in-token` streaming spans.
Passes on v0.14.3 (c1314f8247); fails on the pre-fix build e303a10 (the expanded finished thought
is empty on the frame it mounts and wraps its words in `.fade-in-token` while the reply streams).

The test runs in the main chat and in a side chat (`utils/chat_surface.py`).
"""

from __future__ import annotations

import re
import threading
import uuid

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from utils.chat_ui import REPLY_TIMEOUT_MS, conversation, last_reply, send

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

REASONING = re.compile(r"^(Thinking|Thought)")
THOUGHT_TEXT = "comparing the tide and the wind"

# captures the collapsible content wrapper in the exact microtask Svelte inserts it, before rAF
EXPAND_AND_MEASURE = """(button) => new Promise((resolve) => {
    const container = button.parentElement;
    const observer = new MutationObserver(() => {
        if (button.getAttribute('aria-expanded') !== 'true') return;
        const body = button.nextElementSibling;
        if (!body) return;
        observer.disconnect();
        resolve({
            textOnMount: body.textContent || '',
            scrollHeightOnMount: body.scrollHeight,
            fadeTokensOnMount: container.querySelectorAll('.fade-in-token').length,
        });
    });
    observer.observe(container, { childList: true, attributes: true, subtree: true });
    button.click();
})"""


def test_the_thinking_block_is_done_while_the_answer_still_streams(chat_for, make_user, upstream):
    chat = chat_for(make_user())
    prompt = f"weigh the tide against the wind {uuid.uuid4().hex[:6]}"
    pieces = [f"word-{index} " for index in range(14)]
    resume = threading.Event()
    upstream.queue(
        reply.text(
            pieces,
            reasoning=THOUGHT_TEXT,
            chunk_delay=0.05,
            hold=resume,
            hold_after=6,
            match=reply.answering(prompt),
        )
    )
    try:
        send(chat, prompt)
        expect(last_reply(chat)).to_contain_text("word-2 ", timeout=REPLY_TIMEOUT_MS)

        block = last_reply(chat).get_by_role("button", name=REASONING)
        label = block.inner_text()
        still_streaming = "word-13" not in conversation(chat).inner_text()
    finally:
        resume.set()
    assert still_streaming, "the reply finished before the label could be read"
    assert re.match(r"Thought for", label), (
        f"the thinking block read {label!r} while the answer was already streaming"
    )


def test_opening_a_finished_thinking_block_mid_stream_renders_it_at_once(
    chat_for, make_user, upstream
):
    """PR #36763 (fix e2691ada3d): expanding a finished thought block while the reply still
    streams left it empty on mount (stalling the 300 ms slide at height 0) and wrapped its words
    in streaming fade-in tokens."""
    chat = chat_for(make_user())
    prompt = f"weigh the tide against the wind {uuid.uuid4().hex[:6]}"
    pieces = [f"word-{index} " for index in range(14)]
    resume = threading.Event()
    upstream.queue(
        reply.text(
            pieces,
            reasoning=THOUGHT_TEXT,
            chunk_delay=0.05,
            hold=resume,
            hold_after=6,
            match=reply.answering(prompt),
        )
    )
    try:
        send(chat, prompt)
        expect(last_reply(chat)).to_contain_text("word-2 ", timeout=REPLY_TIMEOUT_MS)

        block = last_reply(chat).get_by_role("button", name=REASONING)
        expect(block).to_have_text(re.compile(r"^Thought for"))
        mount = block.evaluate(EXPAND_AND_MEASURE)
        expect(last_reply(chat).get_by_text(THOUGHT_TEXT)).to_be_visible()
        fade_tokens_while_streaming = block.locator("xpath=..").locator(".fade-in-token").count()
        still_streaming = "word-13" not in conversation(chat).inner_text()
    finally:
        resume.set()
    assert still_streaming, "the reply finished before the thought block could be checked"
    assert THOUGHT_TEXT in mount["textOnMount"] and mount["scrollHeightOnMount"] > 0, (
        f"finished thought block was empty when opened mid-stream: {mount}"
    )
    assert fade_tokens_while_streaming == 0, (
        f"finished thought block rendered {fade_tokens_while_streaming} streaming fade-in tokens "
        "while the answer was still streaming"
    )
