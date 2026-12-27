"""Journey: the file limits and retrieval an admin sets in Admin Settings > Documents reach chats.

Max Upload Count and Max Upload Size refuse, in the chat input, the files beyond them, with the
limit named. Allowed File Extensions refuses a file of another kind. Top K decides how many
pieces of an uploaded file the model is given (with File Context ticked, which native function
calling leaves off since bd6fc15be, and the full text threshold of 98f7a6146 at 0), and Bypass
Embedding and Retrieval gives it the whole file. The Full Text Threshold (98f7a6146) sends a
file of up to that many characters whole and searches one a character longer; it is kept after a
reload, and Always Use Full Text (renamed from Full Context Mode in c5f24f588) is kept with it and
greys the threshold out. Reindex Vectors (0.14.0) asks to confirm before rebuilding vectors in the
background, shows live progress and Stop while running, reports completion and keeps seeded
knowledge searchable. Decisions API reranking (451751915) defaults its model to gpt-6-luna and an
empty API Base URL to https://api.openai.com/v1 when selected under Hybrid Search, keeps custom
endpoint settings across reloads, reranks hybrid search queries through `/decisions` and refuses an
invalid URL or empty model with the server's error message without changing stored settings. Vector
Database View (5740b67f8) opens the Vector Database modal listing labeled Knowledge and File
collections, opens a collection and displays its stored chunk text and metadata. External reranker
API Timeout and Tiktoken Encoding (#36941) are editable under Documents settings, where an unknown
Tiktoken encoding is refused with "Unknown Tiktoken encoding." without altering stored settings.

Discriminates: passes on dev 30f3f6a8f; in a backend copy whose retrieval settings update ignores
Top K, Bypass Embedding and Retrieval, Max Upload Size, Max Upload Count and Allowed File
Extensions, every test but the default upload fails. On dev f659c0d12, in a backend copy whose
file threshold is ignored the at-the-threshold case fails, and in one whose settings answer leaves
the threshold out the reload test fails (the field comes back empty). The Reindex Vectors UI test
passes on dev c4588285f and fails when reindex skips embedding knowledge files or does not finish.
The Decisions API reranker journey passes on dev 222785d71 (451751915, fbf796594) and fails when
Decisions reranking is omitted or scores are ignored; the invalid Decisions settings test pins
#35854 (Documents.svelte catching errors thrown by updateRAGConfig). The Vector Database inspector
test passes on dev 5168c0b61 and fails in backend copies where `/vector/collections` omits labels or
`/vector/collections/{name}` returns no chunks. The Tiktoken encoding and external reranker
timeout test passes on dev 329d62a727 (fix 808002741a, #36941) and fails before it (no UI fields
or validation for Tiktoken encoding and external reranker timeout).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.listener import Answer, ReceivedRequest, json_answer
from harness.web_retrieval import RETRIEVAL_CONFIG
from utils.admin_settings import save, submit
from utils.chat_ui import expect_reply, open_input_menu, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

EMBEDDING_CONFIG = ("/api/v1/retrieval/embedding", "/api/v1/retrieval/embedding/update")
REINDEX = "/api/v1/retrieval/reindex"
IDLE_REINDEX_DESCRIPTION = (
    "Rebuild memory, knowledge, and file vectors with the current embedding model."
)

LANDMARKS = ["Hochosterwitz", "Landskron", "Griffen", "Taggenbrunn", "Glanegg", "Liebenfels"]
QUESTION = "Which castles does the guide list?"


DOCUMENTS = "/admin/settings/documents"


def documents_settings(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    expect(settings.get_by_text("Allowed File Extensions", exact=True)).to_be_visible()
    return settings


def open_documents(page: Page) -> Locator:
    page.goto(DOCUMENTS)
    return documents_settings(page)


def open_documents_page(page_for, make_user) -> tuple[Page, Locator]:
    """A fresh admin's page opened directly on Documents, after any test setup."""
    page = page_for(make_user(role="admin"), path=DOCUMENTS)
    return page, documents_settings(page)


def field(settings: Locator, label: str) -> Locator:
    return settings.get_by_text(label, exact=True).locator("xpath=following-sibling::div//input")


def set_switch(settings: Locator, name: str, turn_on: bool) -> None:
    switch = settings.get_by_role("switch", name=name, exact=True)
    if (switch.get_attribute("aria-checked") == "true") != turn_on:
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if turn_on else "false")


def choose_files(page: Page, *files: dict) -> None:
    menu = open_input_menu(page)
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files(list(files))


def text_file(name: str, text: str) -> dict:
    return {"name": name, "mimeType": "text/plain", "buffer": text.encode()}


GUIDE = "\n\n".join(f"{castle} castle stands above the valley floor." for castle in LANDMARKS)


def guide() -> dict:
    """A guide whose paragraphs each make one chunk of their own at a chunk size of 60."""
    return text_file("castles.txt", GUIDE)


def landmarks_sent(upstream) -> list[str]:
    sent = json.dumps(next(filter(reply.answering(QUESTION), upstream.chat_requests())))
    return [castle for castle in LANDMARKS if castle in sent]


def ask_about_the_guide(page: Page, upstream) -> list[str]:
    choose_files(page, guide())
    expect(page.get_by_role("button", name="castles.txt")).to_be_visible()
    upstream.queue(reply.text("Six castles.", match=reply.answering(QUESTION)))
    send(page, QUESTION)
    expect_reply(page, "Six castles.")
    return landmarks_sent(upstream)


def test_a_max_upload_count_refuses_more_files_at_once(page_for, make_user, preserve):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    field(settings, "Max Upload Count").fill("1")
    save(settings)
    page = page_for(make_user())

    choose_files(page, text_file("north.txt", "north"), text_file("south.txt", "south"))

    expect(
        page.get_by_text("You can only chat with a maximum of 1 file(s) at a time.")
    ).to_be_visible()
    expect(page.get_by_role("button", name="north.txt")).to_have_count(0)


def test_a_max_upload_size_refuses_a_larger_file(page_for, make_user, preserve):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    field(settings, "Max Upload Size").fill("1")
    save(settings)
    page = page_for(make_user())

    choose_files(page, text_file("atlas.txt", "x" * (2 * 1024 * 1024)))

    expect(page.get_by_text("File size should not exceed 1 MB.")).to_be_visible()
    expect(page.get_by_role("button", name="atlas.txt")).to_have_count(0)


def test_allowed_file_extensions_refuse_a_file_of_another_kind(page_for, make_user, preserve):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    field(settings, "Allowed File Extensions").fill("md")
    save(settings)
    page = page_for(make_user())

    choose_files(page, text_file("notes.txt", "a plain text note"))

    expect(page.get_by_text("File type txt is not allowed")).to_be_visible()
    expect(page.get_by_role("button", name="notes.txt")).to_have_count(0)


def test_a_file_of_an_allowed_kind_still_uploads(page_for, make_user):
    page = page_for(make_user())

    choose_files(page, text_file("notes.txt", "a plain text note"))

    expect(page.get_by_role("button", name="notes.txt")).to_be_visible()


@pytest.mark.usefixtures("file_context_on")
def test_top_k_decides_how_many_pieces_of_a_file_the_model_gets(
    page_for, make_user, preserve, upstream
):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    set_switch(settings, "Bypass Embedding and Retrieval", turn_on=False)
    field(settings, "Chunk Size").fill("60")
    field(settings, "Chunk Overlap").fill("0")
    field(settings, "Top K").fill("2")
    # files under the threshold are handed over whole since 98f7a6146
    field(settings, "Full Text Threshold (Characters)").fill("0")
    save(settings)

    sent = ask_about_the_guide(page_for(make_user()), upstream)

    assert len(sent) == 2, sent


@pytest.mark.usefixtures("file_context_on")
def test_bypass_embedding_and_retrieval_gives_the_model_the_whole_file(
    page_for, make_user, preserve, upstream
):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    field(settings, "Chunk Size").fill("60")
    field(settings, "Chunk Overlap").fill("0")
    field(settings, "Top K").fill("2")
    set_switch(settings, "Bypass Embedding and Retrieval", turn_on=True)
    save(settings)

    sent = ask_about_the_guide(page_for(make_user()), upstream)

    assert sent == LANDMARKS


def test_the_full_text_threshold_and_always_use_full_text_are_kept_after_a_reload(
    admin, page_for, make_user, preserve
):
    preserve(RETRIEVAL_CONFIG)
    admin_page, settings = open_documents_page(page_for, make_user)
    set_switch(settings, "Bypass Embedding and Retrieval", turn_on=False)
    set_switch(settings, "Always Use Full Text", turn_on=False)
    expect(field(settings, "Full Text Threshold (Characters)")).to_be_enabled()
    field(settings, "Full Text Threshold (Characters)").fill("4321")
    save(settings)

    settings = open_documents(admin_page)
    expect(field(settings, "Full Text Threshold (Characters)")).to_have_value("4321")
    set_switch(settings, "Always Use Full Text", turn_on=True)
    # Always Use Full Text sends every file whole, so the threshold has nothing left to decide
    expect(field(settings, "Full Text Threshold (Characters)")).to_be_disabled()
    save(settings)

    settings = open_documents(admin_page)
    always = settings.get_by_role("switch", name="Always Use Full Text", exact=True)
    expect(always).to_have_attribute("aria-checked", "true")
    expect(field(settings, "Full Text Threshold (Characters)")).to_be_disabled()
    expect(field(settings, "Full Text Threshold (Characters)")).to_have_value("4321")
    with admin.client() as client:
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
    assert (stored["RAG_FULL_TEXT_THRESHOLD"], stored["RAG_FULL_CONTEXT"]) == (4321, True)


@pytest.mark.usefixtures("file_context_on")
@pytest.mark.parametrize(
    ("over", "expected"), [(0, LANDMARKS), (1, 2)], ids=["at the threshold", "one character over"]
)
def test_a_file_up_to_the_full_text_threshold_reaches_the_model_whole(
    page_for, make_user, preserve, upstream, over, expected
):
    preserve(RETRIEVAL_CONFIG)
    _, settings = open_documents_page(page_for, make_user)
    set_switch(settings, "Bypass Embedding and Retrieval", turn_on=False)
    set_switch(settings, "Always Use Full Text", turn_on=False)
    field(settings, "Chunk Size").fill("60")
    field(settings, "Chunk Overlap").fill("0")
    field(settings, "Top K").fill("2")
    field(settings, "Full Text Threshold (Characters)").fill(str(len(GUIDE) - over))
    save(settings)

    sent = ask_about_the_guide(page_for(make_user()), upstream)

    if expected == LANDMARKS:
        assert sent == LANDMARKS, f"a file at the threshold was not sent whole: {sent}"
    else:
        assert len(sent) == expected, f"a file over the threshold was not searched: {sent}"


def _wait_until_reindex_idle(client, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        polled = client.get(REINDEX)
        assert polled.status_code == 200, f"checking reindex status failed: {polled.text}"
        last = polled.json()
        if last == {"running": False}:
            return
        time.sleep(0.05)
    raise AssertionError(f"reindex was still running after {timeout}s: {last}")


def test_reindexing_vectors_from_documents_settings_rebuilds_knowledge_and_keeps_it_searchable(
    admin, page_for, make_user, preserve, listener
):
    preserve(EMBEDDING_CONFIG)
    tag = uuid.uuid4().hex[:8]
    kb_name = f"Harbour log {tag}"
    doc_text = f"Beacons along the outer mole were painted red {tag}."
    hold_reindex = False
    reindex_hit = threading.Event()
    release_reindex = threading.Event()
    embedded_after_start: list[str] = []

    def serve_embeddings(request: ReceivedRequest) -> Answer:
        inputs = request.json()["input"]
        texts = inputs if isinstance(inputs, list) else [inputs]
        if hold_reindex:
            embedded_after_start.extend(texts)
            reindex_hit.set()
            release_reindex.wait(timeout=30.0)
        # 3-dim vectors match the shared instance's mock upstream so existing collections stay valid
        vectors = [
            {"object": "embedding", "index": idx, "embedding": [0.1, 0.2, 0.3]}
            for idx in range(len(texts))
        ]
        return json_answer({"object": "list", "data": vectors})

    listener.route("POST", "/embeddings", serve_embeddings)

    with admin.client() as client:
        updated = client.post(
            EMBEDDING_CONFIG[1],
            json={
                "RAG_EMBEDDING_ENGINE": "openai",
                "RAG_EMBEDDING_MODEL": f"reindex-ui-{tag}",
                "openai_config": {"url": listener.base_url, "key": "sk-reindex"},
            },
        )
        assert updated.status_code == 200, f"updating embedding config failed: {updated.text}"

        try:
            with knowledge_base(client, kb_name) as knowledge_id:
                file_id = add_text_file(client, knowledge_id, f"beacons-{tag}.txt", doc_text)
                calls_before = len(listener.requests_to("/embeddings"))

                admin_page, settings = open_documents_page(page_for, make_user)
                reindex_button = settings.get_by_role("button", name="Reindex Vectors", exact=True)
                expect(reindex_button).to_be_visible()
                expect(reindex_button).to_have_text("Reindex")
                expect(settings.get_by_text(IDLE_REINDEX_DESCRIPTION, exact=True)).to_be_visible()

                reindex_button.click()
                confirm = admin_page.get_by_role("dialog", name="Reindex Embedding Data")
                expect(confirm).to_be_visible()
                confirm.get_by_role("button", name="Cancel", exact=True).click()
                expect(confirm).to_be_hidden()
                expect(reindex_button).to_have_text("Reindex")
                assert len(listener.requests_to("/embeddings")) == calls_before, (
                    "cancelling reindex still called the embedding provider"
                )

                hold_reindex = True
                reindex_button.click()
                expect(confirm).to_be_visible()
                confirm.get_by_role("button", name="Confirm", exact=True).click()
                expect(confirm).to_be_hidden()

                assert reindex_hit.wait(timeout=15.0), (
                    "confirming reindex never called the embedding provider"
                )
                expect(reindex_button).to_have_text("Stop")
                expect(settings.get_by_text(re.compile(r"^Reindexing "))).to_be_visible()

                release_reindex.set()
                expect(admin_page.get_by_text("Reindex complete")).to_be_visible()
                expect(reindex_button).to_have_text("Reindex")
                expect(settings.get_by_text(IDLE_REINDEX_DESCRIPTION, exact=True)).to_be_visible()

                _wait_until_reindex_idle(client)
                assert any(doc_text in text for text in embedded_after_start), (
                    f"reindex did not re-embed the seeded document: {embedded_after_start!r}"
                )

                found = client.post(
                    "/api/v1/retrieval/query/collection",
                    json={"collection_names": [knowledge_id], "query": "outer mole", "k": 5},
                )
                assert found.status_code == 200, f"querying knowledge base failed: {found.text}"
                hits = found.json()
                hit_files = {entry["file_id"] for entry in hits["metadatas"][0]}
                assert file_id in hit_files, (
                    f"knowledge base document was not searchable after reindex: {hits}"
                )
                assert any(doc_text in chunk for chunk in hits["documents"][0]), hits
        finally:
            release_reindex.set()
            _wait_until_reindex_idle(client)


def _retrieval_section(settings: Locator) -> Locator:
    return settings.locator("section").filter(
        has=settings.page.get_by_role("heading", name="Retrieval", exact=True)
    )


def _reset_reranking_config(admin) -> None:
    with admin.client() as client:
        reset = client.post(
            RETRIEVAL_CONFIG[1],
            json={
                "BYPASS_EMBEDDING_AND_RETRIEVAL": False,
                "RAG_FULL_CONTEXT": False,
                "ENABLE_RAG_HYBRID_SEARCH": False,
                "RAG_RERANKING_ENGINE": "",
                "RAG_RERANKING_MODEL": "",
                "RAG_EXTERNAL_RERANKER_URL": "",
                "RAG_EXTERNAL_RERANKER_API_KEY": "",
                "TOP_K": 5,
                "TOP_K_RERANKER": 3,
                "RELEVANCE_THRESHOLD": 0.0,
            },
        )
        assert reset.status_code == 200, f"resetting retrieval config failed: {reset.text}"


def test_decisions_api_reranker_defaults_persist_and_rerank_hybrid_search(
    admin, page_for, make_user, preserve, listener
):
    preserve(RETRIEVAL_CONFIG)
    _reset_reranking_config(admin)
    tag = uuid.uuid4().hex[:8]
    api_key = f"sk-decisions-{tag}"
    model_name = f"decisions-judge-{tag}"
    preferred = {"castle": "Liebenfels"}

    def serve_decisions(request: ReceivedRequest) -> Answer:
        body = request.json()
        payload_input = json.loads(body["input"])
        answers = []
        for question in body["questions"]:
            if question["type"] == "choice":
                passages = payload_input["passages"]
                answers.append(
                    {
                        "type": "choice",
                        "name": question["name"],
                        "probabilities": [
                            {
                                "value": choice["value"],
                                "probability": (
                                    0.95
                                    if preferred["castle"] in passages[choice["value"]]
                                    else 0.1
                                ),
                            }
                            for choice in question["choices"]
                        ],
                    }
                )
            else:
                answers.append(
                    {
                        "type": "predicate",
                        "name": question["name"],
                        "probability": (
                            0.95 if preferred["castle"] in payload_input["passage"] else 0.1
                        ),
                    }
                )
        return json_answer({"answers": answers})

    listener.route("POST", "/decisions", serve_decisions)

    admin_page, settings = open_documents_page(page_for, make_user)
    retrieval = _retrieval_section(settings)
    set_switch(retrieval, "Hybrid Search", turn_on=True)
    engine = retrieval.get_by_label("Reranking Engine", exact=True)
    expect(engine).to_be_visible()
    expect(retrieval.get_by_label("API Base URL", exact=True)).to_have_count(0)

    engine.select_option(label="Decisions API")
    expect(retrieval.get_by_label("Reranking Model", exact=True)).to_have_value("gpt-6-luna")
    expect(retrieval.get_by_label("API Base URL", exact=True)).to_have_value(
        "https://api.openai.com/v1"
    )
    expect(field(retrieval, "API Key")).to_be_visible()

    retrieval.get_by_label("API Base URL", exact=True).fill(listener.base_url)
    field(retrieval, "API Key").fill(api_key)
    retrieval.get_by_label("Reranking Model", exact=True).fill(model_name)
    field(retrieval, "Top K Reranker").fill("1")
    save(settings)

    with admin.client() as client:
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
    assert {
        "ENABLE_RAG_HYBRID_SEARCH": stored["ENABLE_RAG_HYBRID_SEARCH"],
        "RAG_RERANKING_ENGINE": stored["RAG_RERANKING_ENGINE"],
        "RAG_EXTERNAL_RERANKER_URL": stored["RAG_EXTERNAL_RERANKER_URL"],
        "RAG_EXTERNAL_RERANKER_API_KEY": stored["RAG_EXTERNAL_RERANKER_API_KEY"],
        "RAG_RERANKING_MODEL": stored["RAG_RERANKING_MODEL"],
        "TOP_K_RERANKER": stored["TOP_K_RERANKER"],
    } == {
        "ENABLE_RAG_HYBRID_SEARCH": True,
        "RAG_RERANKING_ENGINE": "decisions",
        "RAG_EXTERNAL_RERANKER_URL": listener.base_url,
        "RAG_EXTERNAL_RERANKER_API_KEY": api_key,
        "RAG_RERANKING_MODEL": model_name,
        "TOP_K_RERANKER": 1,
    }

    reloaded = _retrieval_section(open_documents(admin_page))
    expect(reloaded.get_by_role("switch", name="Hybrid Search", exact=True)).to_have_attribute(
        "aria-checked", "true"
    )
    expect(reloaded.get_by_label("Reranking Engine", exact=True)).to_have_value("decisions")
    expect(reloaded.get_by_label("API Base URL", exact=True)).to_have_value(listener.base_url)
    expect(field(reloaded, "API Key")).to_have_value(api_key)
    expect(reloaded.get_by_label("Reranking Model", exact=True)).to_have_value(model_name)

    query = f"Which castle overlooks the valley {tag}?"
    with admin.client() as client, knowledge_base(client, f"Castles {tag}") as knowledge_id:
        add_text_file(
            client,
            knowledge_id,
            f"landskron-{tag}.txt",
            f"Landskron castle stands above the rocky valley {tag}.",
        )
        add_text_file(
            client,
            knowledge_id,
            f"liebenfels-{tag}.txt",
            f"Liebenfels castle overlooks the quiet valley {tag}.",
        )

        first = client.post(
            "/api/v1/retrieval/query/collection",
            json={"collection_names": [knowledge_id], "query": query},
        )
        assert first.status_code == 200, f"hybrid query with Decisions failed: {first.text}"
        first_docs = first.json()["documents"][0]
        assert len(first_docs) == 1 and "Liebenfels" in first_docs[0], first_docs

        preferred["castle"] = "Landskron"
        second = client.post(
            "/api/v1/retrieval/query/collection",
            json={"collection_names": [knowledge_id], "query": query},
        )
        assert second.status_code == 200, (
            f"second hybrid query with Decisions failed: {second.text}"
        )
        second_docs = second.json()["documents"][0]
        assert len(second_docs) == 1 and "Landskron" in second_docs[0], second_docs

    calls = listener.requests_to("/decisions")
    assert len(calls) == 2, f"expected 2 Decisions API rerank calls, got {len(calls)}"
    assert calls[0].headers.get("Authorization") == f"Bearer {api_key}"
    payload = calls[0].json()
    assert payload["model"] == model_name
    payload_input = json.loads(payload["input"])
    assert payload_input["query"] == query
    [question] = payload["questions"]
    assert (question["type"], question["name"]) == ("choice", "best"), question
    assert [choice["value"] for choice in question["choices"]] == list(payload_input["passages"])
    passages = "\n".join(payload_input["passages"].values())
    assert "Landskron" in passages and "Liebenfels" in passages, passages


def test_invalid_decisions_api_reranker_settings_are_refused_with_a_message(
    admin, page_for, make_user, preserve
):
    preserve(RETRIEVAL_CONFIG)
    _reset_reranking_config(admin)

    admin_page, settings = open_documents_page(page_for, make_user)
    retrieval = _retrieval_section(settings)
    set_switch(retrieval, "Hybrid Search", turn_on=True)
    retrieval.get_by_label("Reranking Engine", exact=True).select_option(label="Decisions API")

    retrieval.get_by_label("API Base URL", exact=True).fill("not-a-url")
    submit(settings)
    expect(
        admin_page.get_by_text(
            "Decisions API requires an HTTP(S) base URL without credentials, query, or fragment."
        )
    ).to_be_visible()
    with admin.client() as client:
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
    assert stored["ENABLE_RAG_HYBRID_SEARCH"] is False, "invalid Decisions URL was saved"
    assert stored["RAG_RERANKING_ENGINE"] == "", "invalid Decisions engine was saved"
    assert stored["RAG_EXTERNAL_RERANKER_URL"] == "", "invalid Decisions URL persisted"

    retrieval.get_by_label("API Base URL", exact=True).fill("https://decide.example.test/v1")
    retrieval.get_by_label("Reranking Model", exact=True).fill("")
    submit(settings)
    expect(admin_page.get_by_text("Decisions API requires a model name.")).to_be_visible()
    with admin.client() as client:
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
    assert stored["ENABLE_RAG_HYBRID_SEARCH"] is False, "empty Decisions model was saved"
    assert stored["RAG_RERANKING_ENGINE"] == "", "empty Decisions model saved engine"


def test_vector_database_inspector_lists_labeled_collections_and_shows_stored_chunks(
    admin, page_for, make_user
):
    tag = uuid.uuid4().hex[:8]
    kb_name = f"Harbour charts {tag}"
    filename = f"soundings-{tag}.txt"
    doc_text = f"Soundings along the north channel reach twelve fathoms {tag}."

    with admin.client() as client, knowledge_base(client, kb_name) as knowledge_id:
        file_id = add_text_file(client, knowledge_id, filename, doc_text)

        admin_page, settings = open_documents_page(page_for, make_user)
        view_button = settings.get_by_role("button", name="Vector Database", exact=True)
        expect(view_button).to_be_visible()
        expect(view_button).to_have_text("View")
        view_button.click()

        modal = admin_page.get_by_role("dialog", name="Vector Database", exact=True)
        expect(modal).to_be_visible()
        expect(modal.get_by_text("Select a collection", exact=True)).to_be_visible()

        search = modal.get_by_role("textbox", name="Search Collections", exact=True)
        search.fill(tag)
        kb_entry = modal.get_by_role(
            "button", name=re.compile(rf"^{re.escape(kb_name)}\s+Knowledge$")
        )
        file_entry = modal.get_by_role(
            "button", name=re.compile(rf"^{re.escape(filename)}\s+File$")
        )
        expect(kb_entry, f"knowledge collection {kb_name!r} was not listed").to_be_visible()
        expect(file_entry, f"file collection {filename!r} was not listed").to_be_visible()

        kb_entry.click()
        expect(modal.get_by_role("heading", name=kb_name, exact=True)).to_be_visible()
        chunks = modal.get_by_role("listbox", name="Chunks", exact=True)
        expect(chunks.get_by_role("option")).to_have_count(1)
        expect(chunks.get_by_role("option").first).to_have_attribute("aria-selected", "true")
        expect(chunks.get_by_role("option").first).to_contain_text(filename)
        expect(modal.get_by_role("heading", name=filename, exact=True)).to_be_visible()
        expect(modal.get_by_text("Chunk 1", exact=True)).to_be_visible()
        expect(modal.get_by_text(file_id, exact=True)).to_be_visible()
        expect(
            modal.locator("pre").filter(has_text=doc_text),
            "the stored chunk text was not shown in the collection inspector",
        ).to_be_visible()

        modal.get_by_role("button", name="Collections", exact=True).click()
        expect(modal.get_by_role("textbox", name="Search Collections", exact=True)).to_be_visible()
        modal.get_by_role("button", name="Close", exact=True).click()
        expect(modal).to_be_hidden()


@pytest.mark.regression
def test_tiktoken_encoding_and_external_reranker_timeout_save_validate_and_reload(
    admin, page_for, make_user, preserve
):
    preserve(RETRIEVAL_CONFIG)
    _reset_reranking_config(admin)
    with admin.client() as client:
        reset_chunking = client.post(
            RETRIEVAL_CONFIG[1],
            json={
                "TEXT_SPLITTER": "",
                "TIKTOKEN_ENCODING_NAME": "cl100k_base",
                "RAG_FULL_TEXT_THRESHOLD_TYPE": "character",
                "RAG_EXTERNAL_RERANKER_TIMEOUT": "",
            },
        )
        assert reset_chunking.status_code == 200, reset_chunking.text

    admin_page, settings = open_documents_page(page_for, make_user)
    expect(settings.get_by_label("Tiktoken Encoding", exact=True)).to_have_count(0)

    settings.get_by_label("Text Splitter", exact=True).select_option("token")
    encoding_input = settings.get_by_label("Tiktoken Encoding", exact=True)
    expect(encoding_input).to_be_visible()
    expect(encoding_input).to_have_value("cl100k_base")

    # Unknown encoding must be rejected with the server error and leave stored settings intact
    encoding_input.fill("not-a-real-encoding")
    submit(settings)
    expect(admin_page.get_by_text("Unknown Tiktoken encoding.")).to_be_visible()
    with admin.client() as client:
        rejected = client.get(RETRIEVAL_CONFIG[0]).json()
    assert rejected["TIKTOKEN_ENCODING_NAME"] == "cl100k_base", rejected

    # Valid Tiktoken encoding and external reranker API Timeout both save and reload
    encoding_input.fill("o200k_base")
    retrieval = _retrieval_section(settings)
    set_switch(retrieval, "Hybrid Search", turn_on=True)
    retrieval.get_by_label("Reranking Engine", exact=True).select_option("external")
    retrieval.get_by_label("API Base URL", exact=True).fill("https://rerank.example.com/v1")
    retrieval.get_by_label("Reranking Model", exact=True).fill("rerank-v1")
    timeout_input = retrieval.get_by_label("API Timeout", exact=True)
    expect(timeout_input).to_be_visible()
    timeout_input.fill("12")
    save(settings)

    with admin.client() as client:
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
    assert stored["TEXT_SPLITTER"] == "token", stored
    assert stored["TIKTOKEN_ENCODING_NAME"] == "o200k_base", stored
    assert str(stored["RAG_EXTERNAL_RERANKER_TIMEOUT"]) == "12", stored

    reloaded = open_documents(admin_page)
    expect(reloaded.get_by_label("Tiktoken Encoding", exact=True)).to_have_value("o200k_base")
    reloaded_timeout = _retrieval_section(reloaded).get_by_label("API Timeout", exact=True)
    expect(reloaded_timeout).to_have_value("12")

    # Clearing API Timeout removes the limit and persists across reload
    reloaded_timeout.fill("")
    save(reloaded)
    with admin.client() as client:
        cleared = client.get(RETRIEVAL_CONFIG[0]).json()["RAG_EXTERNAL_RERANKER_TIMEOUT"]
    assert not cleared, f"clearing API Timeout persisted {cleared!r}"
    expect(
        _retrieval_section(open_documents(admin_page)).get_by_label("API Timeout", exact=True)
    ).to_have_value("")
