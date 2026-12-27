"""Journey: the retrieval settings an admin saves in Admin Settings > Documents, seen in a chat.

An admin changes one setting on the Documents tab and saves; a person then attaches a file of
field notes in a chat, asks about it and opens the reply's source. Since 072d0b51d the cited file
opens in a tab beside the chat with the passages the model was given marked in it. Top K decides
how many passages are cited. Hybrid Search with a Relevance Threshold cites only the passages
that match the question, and switched off again cites the rest as well. An External reranker
picked in the panel decides the cited passage, which shows the relevance the reranker gave it.
Chunk Size decides how much of the file each passage holds, and Chunk Overlap repeats a sentence
in the two neighbouring passages that share it, so a second passage takes the paragraph after
it. Always Use Full Text (Full Context Mode before c5f24f588) gives the model the whole file
however low Top K is. A RAG Template frames the context the model is sent, and one that places
the context twice is flagged in the panel and sends it twice.

Since 09bfdcfb1 resting the pointer on a marked passage shows the relevance it was given
(open-webui/open-webui#34913).

The instance embeds through a local service whose vectors follow a few keywords, so a question
about herons is nearest the passages about herons; a local service also plays the reranker.
File Context is ticked in the Model Defaults, since a model in native function calling otherwise
reads the file through its tools and nothing is retrieved up front, and the whole-file threshold
is off.

Discriminates: passes on dev ebc6add67; in a frontend build whose Documents form sends the
retrieval settings it loaded in place of the edited ones, every test fails.

Every test runs in the main chat and in a side chat (`utils/chat_surface.py`), the Top K test in
every way a side chat starts and every state it can be in but temporary: a side chat answer listed
no sources from an attached file until a reload (open-webui/open-webui#34017, fix PR
open-webui/open-webui#34064).

Red on dev 4dc058bbb: a file opened from the source list shows no marked passage once its
source has paragraph citations (open-webui/open-webui#35165).
"""

from __future__ import annotations

import dataclasses
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import Actor, admin_of, create_user
from harness.file_context import file_context_ticked
from harness.keyword_embeddings import keyword_embedding_env, serve_keyword_embeddings
from harness.listener import ReceivedRequest, json_answer, listening
from harness.web_retrieval import RETRIEVAL_CONFIG
from utils.admin_settings import save
from utils.chat_surface import EVERYWHERE, MAIN_CHAT, TEMPORARY_SIDE, ChatOpener, ChatSurface
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    conversation,
    expect_reply,
    listed_source,
    open_input_menu,
    send,
)
from utils.citations_files import expect_marked, expect_relevance_on_hover, file_panel, is_marked

pytestmark = [
    pytest.mark.journey,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

KEYWORDS = ["heron", "otter", "grebe"]
PARAGRAPHS = [
    "The grey heron waits in the shallows at dawn.",
    "Otters slide down the muddy bank after rain.",
    "A second heron stalks frogs along the ditch.",
    "Great crested grebes dance on the open water.",
    "Reed warblers sing from the tall stems.",
    "Coots squabble over weed near the jetty.",
]
HERONS = [PARAGRAPHS[0], PARAGRAPHS[2]]
OTTERS = PARAGRAPHS[1]
GREBES = PARAGRAPHS[3]
NOTES = ("field-notes.txt", "\n\n".join(PARAGRAPHS))
# one paragraph per chunk: two paragraphs together run past it
BASELINE = {
    "CONTENT_EXTRACTION_ENGINE": "",
    "BYPASS_EMBEDDING_AND_RETRIEVAL": False,
    "TEXT_SPLITTER": "",
    "ENABLE_MARKDOWN_HEADER_TEXT_SPLITTER": False,
    "CHUNK_SIZE": 60,
    "CHUNK_OVERLAP": 0,
    "CHUNK_MIN_SIZE_TARGET": 0,
    "TOP_K": 1,
    "TOP_K_RERANKER": 6,
    "RELEVANCE_THRESHOLD": 0.0,
    "ENABLE_RAG_HYBRID_SEARCH": False,
    "RAG_FULL_CONTEXT": False,
    "RAG_RERANKING_ENGINE": "",
    "RAG_RERANKING_MODEL": "",
    "RAG_TEMPLATE": "",
    # a file under the threshold goes whole, and the notes are under the default one
    "RAG_FULL_TEXT_THRESHOLD": 0,
}


@pytest.fixture(scope="module")
def embedder():
    with listening() as service:
        serve_keyword_embeddings(service, KEYWORDS)
        yield service


@pytest.fixture
def ranked(instance_with, embedder, preserve):
    """The keyword-embedding instance on the baseline settings with File Context ticked."""
    launched = instance_with(keyword_embedding_env(embedder))
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    preserve(RETRIEVAL_CONFIG, on=launched)
    with launched.client() as client:
        saved = client.post(RETRIEVAL_CONFIG[1], json=BASELINE)
    assert saved.status_code == 200, saved.text
    with file_context_ticked(admin_of(launched)):
        yield launched


DOCUMENTS_PATH = "/admin/settings/documents"


def _documents_tab(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    # the tab loads the embedding and retrieval settings before it renders
    expect(settings.get_by_text("Allowed File Extensions", exact=True)).to_be_visible(
        timeout=15_000
    )
    return settings


def open_documents(page: Page) -> Locator:
    page.goto(DOCUMENTS_PATH)
    return _documents_tab(page)


def _admin_documents(page_for, ranked) -> Locator:
    """The admin's Documents tab on the keyword-embedding instance."""
    return _documents_tab(page_for(admin_of(ranked), path=DOCUMENTS_PATH))


def _update_retrieval_config(ranked, **changes) -> None:
    with ranked.client() as client:
        saved = client.post(RETRIEVAL_CONFIG[1], json=changes)
    assert saved.status_code == 200, saved.text


@pytest.fixture
def reader(ranked) -> Actor:
    return create_user(ranked)


@pytest.fixture
def ranked_chat_for(chat_for, ranked, preserve) -> ChatOpener:
    """`chat_for` on the keyword-embedding instance, with side chats allowed there."""
    admin = admin_of(ranked)
    if chat_for.place != MAIN_CHAT:
        preserve("permissions", on=ranked)
        with admin.client() as client:
            permissions = client.get("/api/v1/users/default/permissions").json()
            permissions["chat"].update(side_chat=True)
            saved = client.post("/api/v1/users/default/permissions", json=permissions)
        assert saved.status_code == 200, saved.text
    return dataclasses.replace(chat_for, upstream=ranked.upstream, admin=admin)


def field(settings: Locator, label: str, kind: str = "input") -> Locator:
    return settings.get_by_text(label, exact=True).locator(f"xpath=following-sibling::div//{kind}")


def set_switch(settings: Locator, name: str, turn_on: bool) -> None:
    switch = settings.get_by_role("switch", name=name, exact=True)
    if (switch.get_attribute("aria-checked") == "true") != turn_on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if turn_on else "false")


def ask_about_the_notes(chat_for, ranked, reader: Actor, question: str) -> ChatSurface:
    """Attach the field notes in a new chat, ask `question` and wait for the reply."""
    chat = chat_for(reader)
    page = chat.page
    expect(chat_input(chat)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    menu = open_input_menu(chat)
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    name, text = NOTES
    chooser.value.set_files({"name": name, "mimeType": "text/plain", "buffer": text.encode()})
    expect(chat.panel.get_by_role("button", name=name)).to_be_visible()
    ranked.upstream.queue(reply.text("Noted.", match=reply.answering(question)))
    send(chat, question)
    try:
        expect_reply(chat, "Noted.")
    except AssertionError:
        # a reply that finishes before the chat page settles can stay blank until a reload
        expect(page).to_have_url(re.compile("/c/"))
        assert "Noted." in _stored_reply(reader, page.url.rsplit("/c/", 1)[1])
        chat = chat.reload()
        expect_reply(chat, "Noted.")
    return chat


def _stored_reply(reader: Actor, chat_id: str) -> str:
    with reader.client() as client:
        chat = client.get(f"/api/v1/chats/{chat_id}").json()["chat"]
    history = chat["history"]
    return str(history["messages"][history["currentId"]].get("output"))


def sent_to_the_model(ranked, question: str) -> str:
    request = next(filter(reply.answering(question), ranked.upstream.chat_requests()))
    return "\n".join(str(message.get("content")) for message in request["messages"])


def cited_file(chat: ChatSurface) -> Locator:
    """Open the reply's one source; returns the tab showing the cited file."""
    conversation(chat).get_by_role("button", name="Toggle 1 source").click()
    listed_source(chat, NOTES[0]).click()
    panel = file_panel(chat.page, NOTES[0])
    expect(panel.get_by_text(PARAGRAPHS[-1], exact=True)).to_be_visible()
    return panel


def expect_cited(panel: Locator, cited: list[str]) -> None:
    """Exactly the paragraphs in `cited` are marked as cited in the opened file."""
    for paragraph in cited:
        expect_marked(panel.get_by_text(paragraph, exact=True))
    marked = [
        paragraph for paragraph in PARAGRAPHS if is_marked(panel.get_by_text(paragraph, exact=True))
    ]
    assert marked == cited, f"the file marks {marked} as cited, expected {cited}"


def unique_question(text: str) -> str:
    return f"{text} {uuid.uuid4().hex[:6]}"


# one model: the sources belong to the reply the file was retrieved for; a temporary chat sends
# the whole file without retrieving passages, the main chat alike
@pytest.mark.chat_surfaces(*(place for place in EVERYWHERE if place != TEMPORARY_SIDE))
def test_top_k_decides_how_many_passages_are_cited(page_for, ranked_chat_for, ranked, reader):
    """In a side chat: open-webui/open-webui#34017."""
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "Top K").fill("2")
        save(documents)
    else:
        _update_retrieval_config(ranked, TOP_K=2)

    chat = ask_about_the_notes(
        ranked_chat_for, ranked, reader, unique_question("Where do herons hunt?")
    )

    expect_cited(cited_file(chat), HERONS)


def test_hybrid_search_with_a_threshold_cites_only_matching_passages(
    page_for, ranked_chat_for, ranked, reader
):
    documents = None
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "Top K").fill("6")
        set_switch(documents, "Hybrid Search", turn_on=True)
        field(documents, "Top K Reranker").fill("6")
        field(documents, "Relevance Threshold").fill("0.5")
        save(documents)
    else:
        _update_retrieval_config(
            ranked,
            TOP_K=6,
            ENABLE_RAG_HYBRID_SEARCH=True,
            TOP_K_RERANKER=6,
            RELEVANCE_THRESHOLD=0.5,
        )

    question = unique_question("Where do herons hunt?")
    chat = ask_about_the_notes(ranked_chat_for, ranked, reader, question)

    expect_cited(cited_file(chat), HERONS)
    sent = sent_to_the_model(ranked, question)
    assert [paragraph for paragraph in PARAGRAPHS if paragraph in sent] == HERONS, sent

    if documents is not None:
        documents = open_documents(documents.page)
        set_switch(documents, "Hybrid Search", turn_on=False)
        save(documents)
    else:
        _update_retrieval_config(ranked, ENABLE_RAG_HYBRID_SEARCH=False)
    chat = ask_about_the_notes(
        ranked_chat_for, ranked, reader, unique_question("Where do herons hunt?")
    )
    expect_cited(cited_file(chat), PARAGRAPHS)


@pytest.fixture
def reranker():
    """A reranker that scores the grebe paragraph highest; records what it was asked."""

    def rerank(request: ReceivedRequest):
        documents = request.json()["documents"]
        scores = [0.9 if "grebe" in document else 0.1 for document in documents]
        results = [{"index": index, "relevance_score": score} for index, score in enumerate(scores)]
        return json_answer({"results": results})

    with listening() as service:
        service.route("POST", "/rerank", rerank)
        yield service


def test_an_external_reranker_picks_the_cited_passage(
    page_for, ranked_chat_for, ranked, reader, reranker
):
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "Top K").fill("6")
        set_switch(documents, "Hybrid Search", turn_on=True)
        documents.get_by_role("combobox", name="Reranking Engine").select_option("external")
        # the embedding engine's URL and key fields carry the same labels
        field(documents, "API Base URL").last.fill(f"{reranker.base_url}/rerank")
        documents.get_by_placeholder("API Key", exact=True).last.fill("rerank-key")
        field(documents, "Reranking Model").fill("grebe-ranker")
        field(documents, "Top K Reranker").fill("1")
        save(documents)
    else:
        _update_retrieval_config(
            ranked,
            TOP_K=6,
            ENABLE_RAG_HYBRID_SEARCH=True,
            RAG_RERANKING_ENGINE="external",
            RAG_EXTERNAL_RERANKER_URL=f"{reranker.base_url}/rerank",
            RAG_EXTERNAL_RERANKER_API_KEY="rerank-key",
            RAG_RERANKING_MODEL="grebe-ranker",
            TOP_K_RERANKER=1,
        )

    question = unique_question("Where do herons hunt?")
    chat = ask_about_the_notes(ranked_chat_for, ranked, reader, question)

    panel = cited_file(chat)
    expect_cited(panel, [GREBES])
    asked = reranker.requests_to("/rerank")
    assert asked, "the external reranker was never asked"
    assert asked[-1].headers.get("Authorization") == "Bearer rerank-key"
    assert asked[-1].json()["model"] == "grebe-ranker"
    expect_relevance_on_hover(
        panel.get_by_text(GREBES, exact=True),
        "90.00%",
        "the cited passage does not show the relevance the reranker gave it",
    )


def test_chunk_size_decides_how_much_each_cited_passage_holds(
    page_for, ranked_chat_for, ranked, reader
):
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "Chunk Size").fill("1000")
        save(documents)
    else:
        _update_retrieval_config(ranked, CHUNK_SIZE=1000)

    chat = ask_about_the_notes(
        ranked_chat_for, ranked, reader, unique_question("Where do herons hunt?")
    )

    # Top K stays at one passage, which now holds the whole file
    expect_cited(cited_file(chat), PARAGRAPHS)


def test_chunk_overlap_repeats_a_sentence_in_neighbouring_passages(
    page_for, ranked_chat_for, ranked, reader
):
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "Top K").fill("2")
        field(documents, "Chunk Size").fill("100")
        field(documents, "Chunk Overlap").fill("50")
        save(documents)
    else:
        _update_retrieval_config(ranked, TOP_K=2, CHUNK_SIZE=100, CHUNK_OVERLAP=50)

    chat = ask_about_the_notes(
        ranked_chat_for, ranked, reader, unique_question("Where do otters play?")
    )

    # two paragraphs to a passage: only the overlap puts the otters in a second one, which
    # takes the heron paragraph after them rather than the next pair
    expect_cited(cited_file(chat), PARAGRAPHS[:3])


def test_full_context_mode_gives_the_model_the_whole_file(
    page_for, ranked_chat_for, ranked, reader
):
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        set_switch(documents, "Always Use Full Text", turn_on=True)
        expect(documents.get_by_text("Top K", exact=True)).to_have_count(0)
        save(documents)
    else:
        _update_retrieval_config(ranked, RAG_FULL_CONTEXT=True)

    question = unique_question("Where do herons hunt?")
    chat = ask_about_the_notes(ranked_chat_for, ranked, reader, question)

    sent = sent_to_the_model(ranked, question)
    assert [paragraph for paragraph in PARAGRAPHS if paragraph in sent] == PARAGRAPHS, sent
    expect_cited(cited_file(chat), PARAGRAPHS)


def test_a_rag_template_frames_what_the_model_is_sent(page_for, ranked_chat_for, ranked, reader):
    template = "Answer only from these notes:\n{{CONTEXT}}\nThe question was: {{QUERY}}"
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "RAG Template", kind="textarea").fill(template)
        save(documents)
    else:
        _update_retrieval_config(ranked, RAG_TEMPLATE=template)

    question = unique_question("Which grebe dances?")
    ask_about_the_notes(ranked_chat_for, ranked, reader, question)

    sent = sent_to_the_model(ranked, question)
    assert "Answer only from these notes:" in sent, sent
    assert re.search(f"The question was: .*{re.escape(question)}", sent, re.DOTALL), sent
    assert GREBES in sent, sent


def test_a_template_placing_the_context_twice_is_flagged_and_sends_it_twice(
    page_for, ranked_chat_for, ranked, reader
):
    template = "Notes:\n{{CONTEXT}}\nQuestion: {{QUERY}}\nNotes again:\n{{CONTEXT}}"
    if ranked_chat_for.place == MAIN_CHAT:
        documents = _admin_documents(page_for, ranked)
        field(documents, "RAG Template", kind="textarea").fill(template)
        expect(
            documents.get_by_text("This template contains multiple context placeholders")
        ).to_be_visible()
        save(documents)
    else:
        _update_retrieval_config(ranked, RAG_TEMPLATE=template)

    question = unique_question("Which grebe dances?")
    ask_about_the_notes(ranked_chat_for, ranked, reader, question)

    sent = sent_to_the_model(ranked, question)
    assert sent.count(GREBES) == 2, sent
