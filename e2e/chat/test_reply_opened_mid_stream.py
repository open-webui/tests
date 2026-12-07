"""A chat opened while its reply is still streaming shows the reply so far.

0.11.0 `aadab2f`: `create_task` minted its own task id while the reply saved its progress under
the id `chat_completion` had stamped into the turn. Opening the chat looks its running tasks up
by the registered id, so it found no progress: the page showed an empty reply that only filled
in with the pieces streamed after it opened. `create_task` now registers the caller's id.

The reply is sent over the API and streams for ten seconds; a browser opens the chat after the
first pieces and must show them while the last one is still to come.

Twin of unit/chat/test_socket_and_redis_runtime.py for the task id.

open-webui#35445 (fix PR #35471): a page that had the chat open while someone else's tab ran the
reply (a second tab, a reload) got the whole reply so far about seven times a second. A page
opened mid-reply must still end with the whole reply on screen, having received about one copy
of it; the fix also changes how such a page builds the reply from the small updates.

Discriminates: passes on dev ef67cc3fa; with `create_task` ignoring the id it is handed, the
opened chat never shows the first piece before the reply ends. The traffic test fails on dev
f28453104 (23 times the reply's size) and passes on the fix PR's 01bf88df2 with its own frontend
build (4.4 times). Opening a chat mid-stream can still drop chunks arriving while the page loads
(open-webui/open-webui#35912).
"""

from __future__ import annotations

import threading
import uuid

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from harness.chat import send_message, wait_for_reply
from harness.inflight import LAST_PIECE, SLOW_PIECES, wait_until_streaming
from harness.socket_client import connected
from utils.chat_ui import REPLY_TIMEOUT_MS, last_reply
from utils.socket_traffic import COUNT_RECEIVED, received

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

ESSAY_END = "That is the whole essay."


def test_a_chat_opened_mid_stream_shows_the_reply_so_far(page_for, make_user, upstream):
    account = make_user()
    prompt = f"tell me a long story {uuid.uuid4().hex[:8]}"
    resume = threading.Event()
    upstream.queue(
        reply.text(
            SLOW_PIECES,
            chunk_delay=0.05,
            hold=resume,
            hold_after=3,
            match=reply.answering(prompt),
        )
    )
    with account.client() as client, connected(account) as tab:
        turn = send_message(client, prompt)
        try:
            wait_until_streaming(tab, turn.chat_id)
            page = page_for(account, path=f"/c/{turn.chat_id}")
            answer = last_reply(page)
            expect(answer).to_contain_text("part-0")
            shown_mid_stream = answer.inner_text()
        finally:
            resume.set()

        wait_for_reply(client, turn)

    assert LAST_PIECE not in shown_mid_stream, "the reply had already finished; nothing was shown"


def test_a_chat_opened_mid_reply_shows_all_of_it_and_receives_it_about_once(
    page_for, make_user, upstream
):
    """open-webui#35445: the page got the whole reply so far about seven times a second."""
    account = make_user()
    prompt = f"write a long essay {uuid.uuid4().hex[:8]}"
    pieces = [f"[{index}] " + "lorem ipsum " * 100 for index in range(40)]
    resume = threading.Event()
    upstream.queue(
        reply.text(
            [*pieces, ESSAY_END],
            chunk_delay=0.15,
            hold=resume,
            hold_after=5,
            match=reply.answering(prompt),
        )
    )
    with account.client() as client:
        turn = send_message(client, prompt)
        try:
            page = page_for(account, path=f"/c/{turn.chat_id}", init_script=COUNT_RECEIVED)
            expect(last_reply(page)).to_contain_text("[3]")
            before = received(page)
        finally:
            resume.set()
        message = wait_for_reply(client, turn)
        expect(last_reply(page)).to_contain_text(ESSAY_END, timeout=REPLY_TIMEOUT_MS)
        expect(last_reply(page)).to_contain_text(pieces[20][:12])
        got = received(page) - before

    size = len(message["content"])
    assert size > 40_000, f"the reply came out shorter than scripted: {size} characters"
    # two streams of new text (the account's and the chat's) and a few whole copies at the end
    assert got <= 8 * size, (
        f"a page that opened the chat mid-reply received {got} characters for the rest of a "
        f"{size} character reply, {got / size:.1f} times its size (#35445)"
    )
