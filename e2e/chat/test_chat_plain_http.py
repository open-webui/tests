"""Regression: the chat page loads and answers when Open WebUI is opened over plain HTTP by address.

Opened at an address such as http://192.168.1.20:8080, the page is not a secure context and the
browser offers no `crypto.randomUUID`. Since d4e8493cc (dev, after 0.13.0) the chat page makes the
id of its saved tab layout with it, so over plain HTTP by address the new chat page stops at a
spinner with "crypto.randomUUID is not a function" and no chat can be started or opened. The
browser here reaches the instance by a host name that is neither `localhost` nor a loopback
address, as a phone or another computer on the network does.

Issue open-webui/open-webui#33919. Red on 0.13.1, dev e8c0ad85e (the chat input never shows).
Discriminates: passes with the fix for #33919 on dev d67c70702 (the ids made with the app's uuid
helper), fails on e8c0ad85e.

Over plain HTTP the browser opens at most six connections to the instance at once. The page kept
one request open per attached file until the file was processed, so attaching more than six files
at once queued every other request of the page behind them: another chat took as long to open as
the slowest file took to process. Issue open-webui/open-webui#35613. Discriminates: passes with
the fix on 32061276d (the page hears the status over its socket), fails on dev f1bcf9369 (the
other chat never opens while the files process).
"""

from __future__ import annotations

import threading

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from harness.backends import wait_until
from harness.chat_history import seed_chat
from harness.listener import ReceivedRequest, json_answer
from utils.chat_surface import open_sidebar
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    conversation,
    expect_reply,
    open_input_menu,
    send,
)
from utils.sidebar_chats import chat_row

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

QUESTION = "Which bridge crosses the river first?"
ANSWER = "The old stone bridge does."


def test_a_new_chat_is_answered_over_plain_http(lan_page_for, make_user, upstream):
    page = lan_page_for(make_user())
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.reload()

    # the same cold load `send` allows for
    expect(chat_input(page)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    upstream.queue(reply.text(ANSWER, match=reply.answering(QUESTION)))
    send(page, QUESTION)
    expect_reply(page, ANSWER)
    assert not errors, f"the chat page failed over plain HTTP: {errors}"


EMBEDDING_SETTINGS = ("/api/v1/retrieval/embedding", "/api/v1/retrieval/embedding/update")
# more files than the six connections a browser opens to one host over plain HTTP
ATTACHED_FILES = 8


@pytest.fixture
def held_embeddings(admin, preserve, listener):
    """An embedding service that holds every answer until the test ends."""
    release = threading.Event()

    def embed(request: ReceivedRequest):
        release.wait(120)
        inputs = request.json()["input"]
        texts = inputs if isinstance(inputs, list) else [inputs]
        return json_answer(
            {
                "object": "list",
                "data": [{"index": index, "embedding": [0.1, 0.2]} for index in range(len(texts))],
            }
        )

    listener.route("POST", "/v1/embeddings", embed)
    preserve(EMBEDDING_SETTINGS)
    with admin.client() as client:
        current = client.get(EMBEDDING_SETTINGS[0]).json()
        saved = client.post(
            EMBEDDING_SETTINGS[1],
            json={
                "RAG_EMBEDDING_ENGINE": "openai",
                "RAG_EMBEDDING_MODEL": current["RAG_EMBEDDING_MODEL"],
                "openai_config": {**current["openai_config"], "url": f"{listener.base_url}/v1"},
            },
        )
        assert saved.status_code == 200, saved.text
    try:
        yield listener
    finally:
        release.set()


def test_another_chat_opens_while_many_attached_files_are_processing(
    lan_page_for, make_user, held_embeddings
):
    owner = make_user()
    with owner.client() as client:
        seed_chat(
            client,
            [
                {"role": "user", "content": "Where does the ferry leave from?"},
                {"role": "assistant", "content": "From the north pier at nine."},
            ],
        )
    page = lan_page_for(owner)
    expect(chat_input(page)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    seeded = chat_row(open_sidebar(page), "Seeded chat").first
    expect(seeded).to_be_visible()

    menu = open_input_menu(page)
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files(
        [
            {
                "name": f"log-{number}.txt",
                "mimeType": "text/plain",
                "buffer": f"Ferry log {number}.".encode(),
            }
            for number in range(ATTACHED_FILES)
        ]
    )

    def embedding_requests() -> int:
        return len(held_embeddings.requests_to("/v1/embeddings"))

    processing = wait_until(lambda: embedding_requests() >= ATTACHED_FILES, timeout=60)
    assert processing, (
        f"only {embedding_requests()} of {ATTACHED_FILES} attached files started processing"
    )

    seeded.click()
    expect(conversation(page).get_by_text("From the north pier at nine.")).to_be_visible()
