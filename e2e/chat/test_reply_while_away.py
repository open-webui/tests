"""Journey: a reply that streams while the person looks elsewhere, or watches it from two tabs.

A reply keeps going on the server whatever the page does. It finishes while the person reads
another chat, notifies them with a toast and shows whole, finished, when they come back through the
sidebar; it finishes after they closed the tab and shows whole when they open the chat again, which
still answers the next message. A second tab opened on the chat while the reply streams follows it
to the end with the same text as the first, and Stop in that second tab stops the reply in both.

Twin of integration/chat/test_stream_interruptions.py for the closed tab.

`test_stop_in_a_second_tab_stops_the_reply_in_both` is red on dev 93fc3fcb7: since de73bb830 a
reply stopped with Stop never ends on the page and the Stop button stays
(open-webui/open-webui#32081, fixed by d12bf062b). It passes three of three on de73bb830^ and fails
three of three on de73bb830.

open-webui/open-webui#35903 (fix PR #35905): the root layout called `checkVisibility()` on the chat
container for every streamed event, forcing a full layout pass on every chunk. Only completion,
title and tag updates use that check, so a multi-chunk reply streaming in the open chat must render
in full without checking chat visibility on every chunk while a reply finishing in another chat
still notifies.

Discriminates: passes on dev ebc6add67; the follow test fails on a backend copy that sends a
reply's events only to the tab that asked, the Stop test on one whose stop endpoint leaves the
reply running, the closed-tab test on one that cancels every reply when a socket disconnects and
the other-chat test on one that never saves a finished reply. The visibility-check test fails on
dev 222785d71 (60 `checkVisibility()` calls for a 50-piece reply) and passes on the #35905 fix
branch `perf/skip-check-visibility-streaming` (a8b47af9d, checked only when the reply finishes).
"""

from __future__ import annotations

import re
import threading
import uuid
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Page, expect

from harness import upstream as reply
from harness.inflight import SLOW_PIECES, wait_until_no_reply_runs
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    expect_reply,
    last_reply,
    regenerate_buttons,
    send,
    stop_button,
    typing_cursor,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

WHOLE_REPLY = "".join(SLOW_PIECES).strip()
STORY = "tell me a long story"

COUNT_CHAT_VISIBILITY_CHECKS = r"""
(() => {
    const original = Element.prototype.checkVisibility;
    window.__chatVisibilityChecks = 0;
    Element.prototype.checkVisibility = function (...args) {
        if (this.hasAttribute && this.hasAttribute('data-chat-id')) {
            window.__chatVisibilityChecks += 1;
        }
        return original.apply(this, args);
    };
})();
"""


def _visibility_checks(page: Page) -> int:
    return page.evaluate("window.__chatVisibilityChecks")


def _start_story(page: Page, upstream, **options) -> str:
    """Send the story prompt and return the chat's address once the reply is streaming."""
    upstream.queue(
        reply.text(SLOW_PIECES, chunk_delay=0.3, match=reply.answering(STORY), **options)
    )
    send(page, STORY)
    expect(last_reply(page)).to_contain_text("part-1", timeout=REPLY_TIMEOUT_MS)
    expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
    return page.url


def _wait_for_the_reply_to_finish(account, chat_url: str) -> None:
    with account.client() as client:
        wait_until_no_reply_runs(client, chat_url.rsplit("/", 1)[1])


def _expect_whole_and_finished(page: Page) -> None:
    expect(last_reply(page)).to_contain_text(WHOLE_REPLY, timeout=REPLY_TIMEOUT_MS)
    expect(stop_button(page)).to_be_hidden()
    expect(typing_cursor(last_reply(page))).to_have_count(0)
    expect(regenerate_buttons(page).last).to_be_visible()


def _open_sidebar(page: Page):
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    return page.get_by_role("navigation", name="Chat history")


def _toast(page: Page, text: str):
    return page.locator("[data-sonner-toast]").filter(has_text=text)


def test_a_reply_that_finished_in_another_chat_shows_on_return(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text("Rome is the capital.", match=reply.answering("capital of Italy")))
    send(page, "capital of Italy")
    expect_reply(page, "Rome is the capital.")
    page.goto("/")

    # hold the reply until the page has switched away so the completion notification always fires
    rest_of_reply = threading.Event()
    try:
        story_url = _start_story(page, upstream, hold=rest_of_reply, hold_after=3)
        sidebar = _open_sidebar(page)
        sidebar.get_by_role("button", name="capital of Italy").click()
        expect_reply(page, "Rome is the capital.")
    finally:
        rest_of_reply.set()
    expect(
        _toast(page, "part-0"),
        "a reply finishing in another chat showed no completion notification",
    ).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    _wait_for_the_reply_to_finish(account, story_url)

    sidebar.get_by_role("button", name=STORY).click()
    _expect_whole_and_finished(page)


@pytest.mark.regression
def test_streaming_a_long_reply_checks_chat_visibility_only_when_it_finishes(
    page_for, make_user, upstream
):
    """open-webui/open-webui#35903: every streamed chunk forced a layout check on the chat."""
    account = make_user()
    page = page_for(account, init_script=COUNT_CHAT_VISIBILITY_CHECKS)
    prompt = f"stream a long reply {uuid.uuid4().hex[:8]}"
    pieces = [f"chunk-{index:02d} " for index in range(50)]
    whole = "".join(pieces).strip()
    upstream.queue(reply.text(pieces, chunk_delay=0.03, match=reply.answering(prompt)))

    before = _visibility_checks(page)
    send(page, prompt)
    expect(last_reply(page)).to_contain_text(whole, timeout=REPLY_TIMEOUT_MS)
    expect(stop_button(page)).to_be_hidden()
    expect(typing_cursor(last_reply(page))).to_have_count(0)
    expect(regenerate_buttons(page).last).to_be_visible()
    expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
    _wait_for_the_reply_to_finish(account, page.url)
    expect(
        _toast(page, "chunk-00"),
        "a reply finishing in the open chat showed an away notification",
    ).to_have_count(0)

    checks = _visibility_checks(page) - before
    assert checks >= 1, (
        "the page never checked chat visibility when the reply finished; "
        "the instrumentation may no longer match the chat container"
    )
    # completion plus at most title and tag updates, never once per streamed chunk
    assert checks <= 3, (
        f"streaming a {len(pieces)}-piece reply checked chat visibility {checks} times "
        f"instead of only when it finished (open-webui/open-webui#35903)"
    )


def test_a_second_tab_follows_a_streaming_reply_to_its_end(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    # the reply pauses partway, so it cannot finish before a slow second tab has loaded
    rest_of_reply = threading.Event()
    try:
        chat_url = _start_story(page, upstream, hold=rest_of_reply, hold_after=3)
        # opened like any page, so the cold app load does not eat the first wait
        second_tab = page_for(account, path=urlsplit(chat_url).path)
        expect(last_reply(second_tab)).to_contain_text("part-1")
        expect(stop_button(second_tab)).to_be_visible()
    finally:
        rest_of_reply.set()

    _expect_whole_and_finished(second_tab)
    _expect_whole_and_finished(page)


def test_stop_in_a_second_tab_stops_the_reply_in_both(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    # the reply pauses partway, so it cannot run out before a slow second tab sends Stop
    rest_of_reply = threading.Event()
    try:
        chat_url = _start_story(page, upstream, hold=rest_of_reply, hold_after=3)
        # opened like any page, so the cold app load does not eat the first wait
        second_tab = page_for(account, path=urlsplit(chat_url).path)
        expect(stop_button(second_tab)).to_be_visible()

        stop_button(second_tab).click()

        expect(stop_button(second_tab)).to_be_hidden()
        expect(stop_button(page)).to_be_hidden()
    finally:
        rest_of_reply.set()
    second_tab.wait_for_timeout(1500)  # five more piece intervals
    stopped_text = last_reply(second_tab).inner_text().strip()
    next_piece = SLOW_PIECES[stopped_text.count("part-")].strip()
    expect(last_reply(page)).to_contain_text(stopped_text)
    expect(last_reply(page)).not_to_contain_text(next_piece)
    expect(last_reply(second_tab)).not_to_contain_text(next_piece)


def test_a_reply_finishes_after_its_tab_was_closed(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    chat_url = _start_story(page, upstream)
    browser_context = page.context

    page.close()
    _wait_for_the_reply_to_finish(account, chat_url)
    reopened = browser_context.new_page()
    reopened.goto(chat_url)

    _expect_whole_and_finished(reopened)
    upstream.queue(reply.text("Glad you liked it.", match=reply.answering("thanks")))
    send(reopened, "thanks")
    expect_reply(reopened, "Glad you liked it.")
