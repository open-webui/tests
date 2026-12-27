"""Journey: what a chat with an attached file or knowledge base hands the model, and cites.

A file attached to a chat is cut into chunks when it is uploaded; each question then embeds the
question, takes the `TOP_K` nearest chunks and wraps them in the RAG template ahead of the
question, and the reply keeps them as citations. Full context sends every chunk, and bypassing
embedding sends the whole text without embedding the question at all. A file sent whole arrives
as every paragraph in order, each after the `[N#P]` marker the model cites it by (376e77cee),
with nothing else added. Hybrid search reranks the candidates and drops those under the relevance
threshold; an external reranker, when set, is the one that scores them, and `TOP_K_RERANKER`
keeps its best. Chunk overlap repeats text between neighbouring chunks, and a minimum chunk size
merges small markdown sections.

The instance embeds through a local service whose vectors follow a few keywords, so a question
about herons is nearest the chunks about herons and nothing else; a local service also plays the
reranker. File Context is ticked in the Model Defaults: without it a model in native function
calling gets the file as a reference to read through its tools, and nothing is retrieved up front.
Files under `RAG_FULL_TEXT_THRESHOLD` go whole, so the threshold is off here except in the
threshold tests: since 98f7a6146 a file of up to that many characters is sent whole and one
character more is searched by its chunks, while a knowledge base is searched whatever its files
measure (d43759c2c). With `RAG_FULL_TEXT_THRESHOLD_TYPE` set to `token` (v0.13.5) the threshold
counts tiktoken tokens instead. A source keeps the `<source id>` number it got for the whole
conversation, so a later turn numbers a file new to it after the earlier ones (v0.13.5).

Discriminates: in a backend copy, the files handler asking for `TOP_K` + 1 chunks turned both
top-k tests red; `get_all_items_from_collections` returning nothing turned the full context test
red; the file branch ignoring the bypass switch turned the bypass test red; `RerankCompressor`
ignoring `r_score` turned the threshold test red; the external reranker pairing its scores with
the wrong chunks turned the reranker test red; the reply dropping its sources turned the citation
test red; the character splitter built without `chunk_overlap` turned the overlap test red; and
`merge_docs_to_target_size` returning its input turned the minimum size test red. On dev
f659c0d12: the file threshold ignored turned the at-the-threshold case red, counted in bytes or
compared with `<` turned it red as well, and every knowledge base sent whole turned the knowledge
base test red. On dev 4dc058bbb: the marked paragraphs dropping the last one, or joined by a
single line break, turned the full, bypass and at-the-threshold tests red. On dev 1c7d79a6e:
the threshold always counting characters turned the at-the-threshold case in tokens red, and the
earlier turns' sources not seeding the chat's numbers turned the conversation numbering test red.

The failing reranker test pins fix 8d7b71f6c (PR open-webui/open-webui#33701): the default server
log held every question sent to an external reranker and, when it failed, its address. It passes
on dev e8c0ad85e and fails on a backend copy with 8d7b71f6c reverted.

The knowledge base, full context and relevance threshold tests also check that the default server
log does not name the file a search found (open-webui/open-webui#34129). They fail on dev
262a8c6f7 and pass on the fix branch Classic298:fix/retrieved-content-in-info-logs.

With `RAG_RERANKING_ENGINE` set to `decisions` (commit 451751915, choice/predicate protocol in
fbf796594), hybrid search and collection queries send candidate passages to `<url>/decisions`
(one `choice` question over all passages when there are two or more, falling back to per-passage
`predicate` questions), order and filter by the returned probabilities, reload config live without
a restart, reject invalid URLs or empty models when hybrid search is on, refuse non-admin updates
and never follow 302 redirects or leak the query, URL or API key into the server log on failure.
In a backend copy of dev afdb27185, dropping `validate_decisions_config` from `update_rag_config`
turned the config validation test red; reversing the returned score list in
`DecisionsReranker.predict` turned the scoring and live-reload test red; and setting
`allow_redirects=True` in `DecisionsReranker.predict` turned the redirect and error resilience
test red. Surrounding whitespace on URL/model (#35852) and `/query/collection` failing when a
reranker returns no scores (#35853) were fixed on dev.

With Retrieval Query Generation on, a blank query the System Model wrote (empty or only spaces,
tabs or line breaks) was searched and shown under Querying, and when every query was blank the
question itself was never searched, so no source was found (open-webui/open-webui#36547, fix
7c49c39b2b, PR #36552). Blank queries are now left out, and with none left the question is
searched. In a backend copy of dev 929085ab46 with 7c49c39b2b undone both cases of the blank
query test fail: the blank queries are searched, and with all blank the question is not.

Fix 808002741a (PR #36941) exposed `TIKTOKEN_ENCODING_NAME` (rejecting unknown names with HTTP
400 "Unknown Tiktoken encoding.") and `RAG_EXTERNAL_RERANKER_TIMEOUT` in admin retrieval settings.
With 808002741a reverted, `TIKTOKEN_ENCODING_NAME` is absent from `/api/v1/retrieval/config` and
unknown encodings are ignored instead of rejected with 400.
"""

from __future__ import annotations

import json
import re
import threading
import uuid

import pytest

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import ask
from harness.file_context import file_context_ticked
from harness.keyword_embeddings import (
    embedded_texts,
    keyword_embedding_env,
    serve_keyword_embeddings,
)
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.listener import Answer, ReceivedRequest, json_answer, listening, text_answer
from harness.tiktoken_encoding import require_default_encoding
from harness.tool_calls import without_paragraph_markers
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [
    pytest.mark.journey,
    pytest.mark.api,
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
HERON_PARAGRAPHS = {PARAGRAPHS[0], PARAGRAPHS[2]}
FIELD_NOTES = "\n\n".join(PARAGRAPHS)
# one paragraph per chunk: two paragraphs together run past it
ONE_PARAGRAPH_CHUNKS = {
    "TEXT_SPLITTER": "",
    "ENABLE_MARKDOWN_HEADER_TEXT_SPLITTER": False,
    "CHUNK_SIZE": 60,
    "CHUNK_OVERLAP": 0,
    "CHUNK_MIN_SIZE_TARGET": 0,
    # a file under the threshold goes whole, and every file here is under the default one
    "RAG_FULL_TEXT_THRESHOLD": 0,
}


@pytest.fixture(scope="module")
def embedder():
    with listening() as service:
        serve_keyword_embeddings(service, KEYWORDS)
        yield service


@pytest.fixture
def ranked(instance_with, embedder, preserve):
    """The keyword-embedding instance with File Context ticked, its settings restored after."""
    launched = instance_with(keyword_embedding_env(embedder))
    preserve(RETRIEVAL_CONFIG, on=launched)
    with file_context_ticked(admin_of(launched)):
        yield launched


@pytest.fixture
def settings(ranked):
    """`settings(**changes)` saves retrieval settings on the keyword-embedding instance."""
    with admin_of(ranked).client() as client:

        def save(**changes) -> None:
            saved = client.post(RETRIEVAL_CONFIG[1], json=changes)
            assert saved.status_code == 200, saved.text

        save(**ONE_PARAGRAPH_CHUNKS)
        yield save


@pytest.fixture
def reader(ranked):
    return create_user(ranked)


def upload(client, filename: str, text: str) -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "true", "process_in_background": "false"},
        files={"file": (filename, text.encode(), "text/plain")},
    )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def sent_text(ranked) -> str:
    """Every message of the last request the model got, as one text."""
    sent = ranked.upstream.chat_requests()[-1]["messages"]
    return "\n".join(str(entry.get("content")) for entry in sent)


def ask_about(ranked, actor, question: str, files: list[dict]) -> tuple[str, dict]:
    """Ask with `files` attached; returns what the model was sent and the stored reply."""
    ranked.upstream.queue(reply.text("noted", match=reply.answering(question)))
    with actor.client() as client:
        _, message = ask(client, question, files=files)
    return sent_text(ranked), message


def attached_file(actor, text: str = FIELD_NOTES, filename: str = "field-notes.txt") -> dict:
    with actor.client() as client:
        file_id = upload(client, filename, text)
    return {"type": "file", "id": file_id, "name": filename}


def paragraphs_in(sent: str) -> set[str]:
    return {paragraph for paragraph in PARAGRAPHS if paragraph in sent}


SOURCE_RE = re.compile(r"<source\s(?P<attributes>[^>]*)>(?P<body>.*?)</source>", re.DOTALL)


def source_text(sent: str, filename: str) -> str:
    """The text the context holds for `filename`, without the `[N#P] ` paragraph markers."""
    name = f' name="{filename}"'
    sources = [match for match in SOURCE_RE.finditer(sent) if name in match["attributes"]]
    assert len(sources) == 1, f"expected {filename} as one source in the context: {sent}"
    source_id = re.search(r'\bid="([^"]+)"', sources[0]["attributes"])[1]
    return without_paragraph_markers(sources[0]["body"], source_id)


def assert_found_files_kept_out_of(logged: str) -> None:
    assert "field-notes.txt" not in logged, (
        "the default server log names the file the search found (#34129)"
    )


# --- which chunks the model gets ----------------------------------------------------------------


def test_the_top_k_nearest_chunks_are_sent(ranked, settings, reader):
    settings(TOP_K=2, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    notes = attached_file(reader)

    sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    assert paragraphs_in(sent) == HERON_PARAGRAPHS, f"expected the two heron chunks: {sent}"


def test_a_larger_top_k_sends_more_chunks(ranked, settings, reader):
    settings(TOP_K=4, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    notes = attached_file(reader)

    sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    assert HERON_PARAGRAPHS < paragraphs_in(sent) and len(paragraphs_in(sent)) == 4, sent


def test_full_context_sends_every_chunk(ranked, settings, reader):
    settings(TOP_K=1, RAG_FULL_CONTEXT=True, ENABLE_RAG_HYBRID_SEARCH=False)
    notes = attached_file(reader)
    log_offset = ranked.log_size()

    sent, _ = ask_about(ranked, reader, "What lives by the heron pond?", [notes])

    assert paragraphs_in(sent) == set(PARAGRAPHS), f"full context left chunks out: {sent}"
    assert_found_files_kept_out_of(ranked.log_since(log_offset))


def test_a_file_attached_in_full_sends_its_whole_text(ranked, settings, reader):
    settings(TOP_K=1, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    notes = {**attached_file(reader), "context": "full"}

    sent, _ = ask_about(ranked, reader, "Tell me about the heron.", [notes])

    assert source_text(sent, "field-notes.txt") == FIELD_NOTES, (
        f"the file was not sent whole: {sent}"
    )


def test_bypassing_embedding_sends_the_text_without_embedding_the_question(
    ranked, settings, reader, embedder
):
    settings(BYPASS_EMBEDDING_AND_RETRIEVAL=True, TOP_K=1)
    notes = attached_file(reader)
    embedded_before = len(embedded_texts(embedder))

    sent, _ = ask_about(ranked, reader, "Anything about otters?", [notes])

    assert source_text(sent, "field-notes.txt") == FIELD_NOTES, (
        f"the file was not sent whole: {sent}"
    )
    assert embedded_texts(embedder)[embedded_before:] == [], "the question was embedded"


def test_a_knowledge_base_attached_to_the_chat_is_searched(ranked, settings, reader):
    # the full text threshold counts single files only (d43759c2c), so the base is still searched
    settings(
        TOP_K=2,
        RAG_FULL_CONTEXT=False,
        ENABLE_RAG_HYBRID_SEARCH=False,
        RAG_FULL_TEXT_THRESHOLD=10 * len(FIELD_NOTES),
    )
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with (
        admin_of(ranked).client() as client,
        knowledge_base(client, "Field guide", [grant]) as guide_id,
    ):
        add_text_file(client, guide_id, "field-notes.txt", FIELD_NOTES)
        guide = {"type": "collection", "id": guide_id, "name": "Field guide"}
        log_offset = ranked.log_size()

        sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [guide])

    assert paragraphs_in(sent) == HERON_PARAGRAPHS, sent
    assert_found_files_kept_out_of(ranked.log_since(log_offset))


@pytest.mark.regression
@pytest.mark.parametrize(
    ("generated", "searched", "found"),
    [
        (["", "   ", "\n\t"], None, HERON_PARAGRAPHS),
        ([" ", "otters and grebes", ""], ["otters and grebes"], {PARAGRAPHS[1], PARAGRAPHS[3]}),
    ],
    ids=["all blank", "blank and real"],
)
def test_blank_generated_queries_are_never_searched(
    ranked, settings, reader, embedder, preserve, generated, searched, found
):
    """Red with 7c49c39b2b undone: open-webui/open-webui#36547, fixed by PR #36552."""
    settings(TOP_K=2, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    preserve("tasks", on=ranked)
    with admin_of(ranked).client() as client:
        current = client.get("/api/v1/system_model/config").json()
        switched = client.post(
            "/api/v1/system_model/config/update",
            json={**current, "ENABLE_RETRIEVAL_QUERY_GENERATION": True},
        )
        assert switched.status_code == 200, switched.text
    notes = attached_file(reader)
    question = f"Where does the heron hunt? {uuid.uuid4().hex[:8]}"

    def generating_queries(body: dict) -> bool:
        task = str(body["messages"][-1].get("content"))
        return "<chat_history>" in task and question in task

    def chatting(body: dict) -> bool:
        return reply.answering(question)(body) and not generating_queries(body)

    ranked.upstream.queue(
        reply.text(json.dumps({"queries": generated}), match=generating_queries),
        reply.text("noted", match=chatting),
    )
    embedded_before = len(embedded_texts(embedder))
    with reader.client() as client:
        _, message = ask(client, question, files=[notes])

    expected_search = searched or [question]
    assert embedded_texts(embedder)[embedded_before:] == expected_search, (
        f"the search ran on other texts than {expected_search}"
    )
    [chat_request] = [body for body in ranked.upstream.chat_requests() if chatting(body)]
    sent = "\n".join(str(entry.get("content")) for entry in chat_request["messages"])
    assert paragraphs_in(sent) == found, f"the model did not get the chunks searched for: {sent}"
    shown = [
        query
        for status in message.get("statusHistory") or []
        for query in status.get("queries") or []
    ]
    assert shown == (searched or []), f"the reply shows other queries than the real ones: {shown}"


# a paragraph no question is about, with letters that take two bytes each
CAFE = "Ébène's café opens by the weir at seven."
NOTES_WITH_CAFE = f"{FIELD_NOTES}\n\n{CAFE}"


def notes_size(threshold_type: str) -> int:
    if threshold_type == "token":
        return len(require_default_encoding().encode(NOTES_WITH_CAFE))
    return len(NOTES_WITH_CAFE)


@pytest.mark.parametrize("threshold_type", ["", "token"], ids=["characters", "tokens"])
@pytest.mark.parametrize(
    ("over", "whole"), [(0, True), (1, False)], ids=["at the threshold", "one unit over"]
)
def test_a_file_up_to_the_full_text_threshold_is_sent_whole(
    ranked, settings, reader, threshold_type, over, whole
):
    # in characters the file is over it in bytes, in tokens it is over it in characters
    settings(
        TOP_K=2,
        RAG_FULL_CONTEXT=False,
        ENABLE_RAG_HYBRID_SEARCH=False,
        RAG_FULL_TEXT_THRESHOLD=notes_size(threshold_type) - over,
        RAG_FULL_TEXT_THRESHOLD_TYPE=threshold_type,
    )
    notes = attached_file(reader, NOTES_WITH_CAFE, "cafe-notes.txt")

    sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    if whole:
        assert source_text(sent, "cafe-notes.txt") == NOTES_WITH_CAFE, (
            f"a file at the threshold was not sent whole: {sent}"
        )
    else:
        assert CAFE not in sent and paragraphs_in(sent) == HERON_PARAGRAPHS, (
            f"a file over the threshold was not searched by its chunks: {sent}"
        )


# --- hybrid search and reranking ----------------------------------------------------------------


def test_the_relevance_threshold_drops_weak_chunks(ranked, settings, reader):
    settings(
        TOP_K=6,
        TOP_K_RERANKER=6,
        ENABLE_RAG_HYBRID_SEARCH=True,
        HYBRID_BM25_WEIGHT=0.5,
        RELEVANCE_THRESHOLD=0.5,
        RAG_FULL_CONTEXT=False,
    )
    notes = attached_file(reader)

    strict, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])
    settings(RELEVANCE_THRESHOLD=0.0)
    log_offset = ranked.log_size()
    lenient, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    assert paragraphs_in(strict) == HERON_PARAGRAPHS, f"weak chunks passed the threshold: {strict}"
    assert paragraphs_in(lenient) == set(PARAGRAPHS)
    assert_found_files_kept_out_of(ranked.log_since(log_offset))


@pytest.fixture
def reranker():
    """A reranker that scores the grebe paragraph highest; records what it was asked."""

    def rerank(request: ReceivedRequest):
        documents = request.json()["documents"]
        scores = [0.9 if "grebe" in document else 0.1 for document in documents]
        results = [{"index": index, "relevance_score": score} for index, score in enumerate(scores)]
        return json_answer({"results": list(reversed(results))})

    with listening() as service:
        service.route("POST", "/rerank", rerank)
        yield service


def test_an_external_reranker_picks_the_chunks(ranked, settings, reader, reranker):
    settings(
        TOP_K=6,
        TOP_K_RERANKER=1,
        ENABLE_RAG_HYBRID_SEARCH=True,
        HYBRID_BM25_WEIGHT=0.5,
        RELEVANCE_THRESHOLD=0.0,
        RAG_FULL_CONTEXT=False,
        RAG_RERANKING_ENGINE="external",
        RAG_RERANKING_MODEL="test-reranker",
        RAG_EXTERNAL_RERANKER_URL=f"{reranker.base_url}/rerank",
        RAG_EXTERNAL_RERANKER_API_KEY="rerank-key",
    )
    notes = attached_file(reader)

    sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    asked = reranker.requests_to("/rerank")
    assert asked, "the external reranker was never asked"
    assert asked[-1].headers.get("Authorization") == "Bearer rerank-key"
    body = asked[-1].json()
    assert (body["model"], body["query"]) == ("test-reranker", "Where does the heron hunt?")
    assert paragraphs_in(sent) == {PARAGRAPHS[3]}, f"the reranker's pick was not sent: {sent}"


def test_a_failing_external_reranker_keeps_the_question_and_its_address_out_of_the_log(
    ranked, settings, reader
):
    with listening() as failing:
        failing.route("POST", "/rerank", json_answer({"error": "overloaded"}, status=500))
        settings(
            TOP_K=6,
            TOP_K_RERANKER=1,
            ENABLE_RAG_HYBRID_SEARCH=True,
            HYBRID_BM25_WEIGHT=0.5,
            RELEVANCE_THRESHOLD=0.0,
            RAG_FULL_CONTEXT=False,
            RAG_RERANKING_ENGINE="external",
            RAG_RERANKING_MODEL="test-reranker",
            RAG_EXTERNAL_RERANKER_URL=f"{failing.base_url}/rerank",
            RAG_EXTERNAL_RERANKER_API_KEY="rerank-key",
        )
        notes = attached_file(reader)
        log_offset = ranked.log_size()
        ask_about(ranked, reader, "Which bird dances on the water?", [notes])
        logged = ranked.log_since(log_offset)

    assert failing.requests_to("/rerank"), "the external reranker was never asked"
    assert "Error in external reranking" in logged, "the reranker's failure was not logged at all"
    for secret in ("Which bird dances on the water?", failing.base_url):
        assert secret not in logged, f"the default server log holds {secret!r} (#33701)"


def _serve_decisions(listener, path: str, scores_by_text: dict[str, float]) -> None:
    """Answer Decisions API rerank requests on `path` using substring scores."""

    def score_text(text: str) -> float:
        return next(
            (value for marker, value in scores_by_text.items() if marker in text),
            0.05,
        )

    def decide(request: ReceivedRequest) -> Answer:
        body = request.json()
        payload_input = json.loads(body["input"])
        answers = []
        for question in body["questions"]:
            if question["type"] == "choice":
                passages = payload_input["passages"]
                answers.append(
                    {
                        "name": question["name"],
                        "type": "choice",
                        "probabilities": [
                            {
                                "value": choice["value"],
                                "probability": score_text(passages[choice["value"]]),
                            }
                            for choice in question["choices"]
                        ],
                    }
                )
            else:
                answers.append(
                    {
                        "name": question["name"],
                        "type": "predicate",
                        "probability": score_text(payload_input["passage"]),
                    }
                )
        return json_answer({"answers": answers})

    listener.route("POST", path, decide)


def test_decisions_reranker_config_validation_and_access_control(ranked, settings, reader):
    with reader.client() as user_client:
        refused = user_client.post(
            RETRIEVAL_CONFIG[1],
            json={
                "ENABLE_RAG_HYBRID_SEARCH": True,
                "RAG_RERANKING_ENGINE": "decisions",
                "RAG_EXTERNAL_RERANKER_URL": "http://127.0.0.1:9999/v1",
                "RAG_RERANKING_MODEL": "judge-1",
            },
        )
    assert refused.status_code in (401, 403), (
        f"a non-admin could update Decisions reranker config: {refused.status_code} {refused.text}"
    )

    valid = {
        "ENABLE_RAG_HYBRID_SEARCH": True,
        "RAG_RERANKING_ENGINE": "decisions",
        "RAG_EXTERNAL_RERANKER_URL": "http://127.0.0.1:9999/v1",
        "RAG_RERANKING_MODEL": "judge-1",
        "RAG_EXTERNAL_RERANKER_API_KEY": "sk-decisions-keep",
        "RAG_EXTERNAL_RERANKER_TIMEOUT": "15",
        "TOP_K_RERANKER": 3,
    }
    with admin_of(ranked).client() as client:
        saved = client.post(RETRIEVAL_CONFIG[1], json=valid)
        assert saved.status_code == 200, saved.text
        stored = client.get(RETRIEVAL_CONFIG[0]).json()
        for key, value in valid.items():
            assert stored[key] == value, f"{key}: expected {value!r}, got {stored[key]!r}"

        invalid_updates = [
            {"RAG_EXTERNAL_RERANKER_URL": ""},
            {"RAG_EXTERNAL_RERANKER_URL": "decide.test/v1"},
            {"RAG_EXTERNAL_RERANKER_URL": "ftp://decide.test/v1"},
            {"RAG_EXTERNAL_RERANKER_URL": "http://user:pass@decide.test/v1"},
            {"RAG_EXTERNAL_RERANKER_URL": "http://decide.test/v1?x=1"},
            {"RAG_EXTERNAL_RERANKER_URL": "http://decide.test/v1#frag"},
            {"RAG_RERANKING_MODEL": ""},
            {"RAG_RERANKING_MODEL": "   "},
        ]
        for bad in invalid_updates:
            rejected = client.post(
                RETRIEVAL_CONFIG[1],
                json={**bad, "TOP_K_RERANKER": 99},
            )
            assert rejected.status_code == 400, (
                f"invalid Decisions config {bad} was not rejected with 400: "
                f"{rejected.status_code} {rejected.text}"
            )
            after = client.get(RETRIEVAL_CONFIG[0]).json()
            for key, value in valid.items():
                assert after[key] == value, (
                    f"rejected update {bad} modified saved {key}: {after[key]!r}"
                )

        # draft settings can be saved while hybrid search is off, then blocked on re-enable
        draft = {
            "ENABLE_RAG_HYBRID_SEARCH": False,
            "RAG_RERANKING_ENGINE": "decisions",
            "RAG_EXTERNAL_RERANKER_URL": "",
            "RAG_RERANKING_MODEL": "",
        }
        saved_draft = client.post(RETRIEVAL_CONFIG[1], json=draft)
        assert saved_draft.status_code == 200, saved_draft.text
        reenable = client.post(RETRIEVAL_CONFIG[1], json={"ENABLE_RAG_HYBRID_SEARCH": True})
        assert reenable.status_code == 400, (
            f"enabling hybrid search with invalid Decisions config was not refused: "
            f"{reenable.status_code} {reenable.text}"
        )
        assert client.get(RETRIEVAL_CONFIG[0]).json()["ENABLE_RAG_HYBRID_SEARCH"] is False


def test_the_decisions_reranker_scores_orders_filters_and_reloads_live(ranked, settings, reader):
    with listening() as decisions:
        _serve_decisions(
            decisions,
            "/v1/decisions",
            {"grebes": 0.95, "warblers": 0.72, "heron": 0.10},
        )
        _serve_decisions(
            decisions,
            "/v2/decisions",
            {"Coots": 0.92, "grebes": 0.10, "heron": 0.10},
        )
        settings(
            TOP_K=6,
            TOP_K_RERANKER=2,
            ENABLE_RAG_HYBRID_SEARCH=True,
            HYBRID_BM25_WEIGHT=0.5,
            RELEVANCE_THRESHOLD=0.5,
            RAG_FULL_CONTEXT=False,
            RAG_RERANKING_ENGINE="decisions",
            RAG_RERANKING_MODEL="judge-1",
            RAG_EXTERNAL_RERANKER_URL=f"{decisions.base_url}/v1/",
            RAG_EXTERNAL_RERANKER_API_KEY="decisions-key-1",
            RAG_EXTERNAL_RERANKER_TIMEOUT="10",
        )
        notes = attached_file(reader)
        collection = f"file-{notes['id']}"

        with reader.client() as client:
            queried = client.post(
                "/api/v1/retrieval/query/collection",
                json={
                    "collection_names": [collection],
                    "query": "Where does the heron hunt?",
                    "k": 6,
                    "k_reranker": 2,
                    "r": 0.5,
                    "hybrid": True,
                },
            )
            assert queried.status_code == 200, queried.text
            found = queried.json()
            assert found["documents"][0] == [PARAGRAPHS[3], PARAGRAPHS[4]], found
            assert found["distances"][0] == [0.95, 0.72], found

            top_one = client.post(
                "/api/v1/retrieval/query/collection",
                json={
                    "collection_names": [collection],
                    "query": "Where does the heron hunt?",
                    "k": 6,
                    "k_reranker": 1,
                    "r": 0.5,
                    "hybrid": True,
                },
            )
            assert top_one.status_code == 200, top_one.text
            assert top_one.json()["documents"][0] == [PARAGRAPHS[3]], top_one.json()

        v1_requests = decisions.requests_to("/v1/decisions")
        assert len(v1_requests) == 2, f"expected two Decisions requests: {decisions.received}"
        assert v1_requests[0].headers.get("Authorization") == "Bearer decisions-key-1"
        body = v1_requests[0].json()
        assert body["model"] == "judge-1"
        payload_input = json.loads(body["input"])
        assert payload_input["query"] == "Where does the heron hunt?"
        expected_labels = [f"p{index}" for index in range(len(PARAGRAPHS))]
        assert list(payload_input["passages"]) == expected_labels, payload_input
        assert set(payload_input["passages"].values()) == set(PARAGRAPHS), (
            f"candidate passages missing from Decisions input: {payload_input}"
        )
        questions = body["questions"]
        assert len(questions) == 1, questions
        [question] = questions
        assert (question["type"], question["name"]) == ("choice", "best"), question
        assert [choice["value"] for choice in question["choices"]] == expected_labels, question

        # chat RAG uses the same Decisions scores, order and relevance threshold
        sent_v1, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])
        assert paragraphs_in(sent_v1) == {PARAGRAPHS[3], PARAGRAPHS[4]}, sent_v1
        assert sent_v1.index(PARAGRAPHS[3]) < sent_v1.index(PARAGRAPHS[4]), (
            f"chat context was not ordered by Decisions score: {sent_v1}"
        )

        # live config reload: new URL, new model, empty API key takes effect without restart
        v1_count = len(decisions.requests_to("/v1/decisions"))
        settings(
            RAG_EXTERNAL_RERANKER_URL=f"{decisions.base_url}/v2",
            RAG_RERANKING_MODEL="judge-2",
            RAG_EXTERNAL_RERANKER_API_KEY="",
            TOP_K_RERANKER=1,
            RELEVANCE_THRESHOLD=0.5,
        )
        with reader.client() as client:
            reloaded = client.post(
                "/api/v1/retrieval/query/collection",
                json={
                    "collection_names": [collection],
                    "query": "Where does the heron hunt?",
                    "k": 6,
                    "k_reranker": 1,
                    "r": 0.5,
                    "hybrid": True,
                },
            )
            assert reloaded.status_code == 200, reloaded.text
            assert reloaded.json()["documents"][0] == [PARAGRAPHS[5]], reloaded.json()
            assert reloaded.json()["distances"][0] == [0.92], reloaded.json()

        assert len(decisions.requests_to("/v1/decisions")) == v1_count, (
            "old Decisions URL was still called after live config update"
        )
        v2_requests = decisions.requests_to("/v2/decisions")
        assert len(v2_requests) == 1, f"new Decisions URL was not called: {decisions.received}"
        header_names = {name.lower() for name in v2_requests[0].headers}
        assert "authorization" not in header_names, (
            f"Authorization header was sent with an empty API key: {v2_requests[0].headers}"
        )
        assert v2_requests[0].json()["model"] == "judge-2"


def test_decisions_reranker_surrounding_whitespace_in_url_and_model_works(ranked, settings, reader):
    with listening() as decisions:
        _serve_decisions(decisions, "/v1/decisions", {"grebes": 0.95, "heron": 0.10})
        settings(
            TOP_K=6,
            TOP_K_RERANKER=1,
            ENABLE_RAG_HYBRID_SEARCH=True,
            HYBRID_BM25_WEIGHT=0.5,
            RELEVANCE_THRESHOLD=0.5,
            RAG_FULL_CONTEXT=False,
            RAG_RERANKING_ENGINE="decisions",
            RAG_RERANKING_MODEL=" judge-1 ",
            RAG_EXTERNAL_RERANKER_URL=f" {decisions.base_url}/v1/ ",
            RAG_EXTERNAL_RERANKER_API_KEY="decisions-key",
        )
        notes = attached_file(reader)
        sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

        asked = decisions.requests_to("/v1/decisions")
        assert asked, (
            f"Decisions URL accepted with surrounding whitespace was never reached: "
            f"{decisions.received}"
        )
        assert asked[0].json()["model"] == "judge-1", asked[0].json()
        assert paragraphs_in(sent) == {PARAGRAPHS[3]}, (
            f"Decisions reranker pick did not reach chat context: {sent}"
        )


def test_decisions_reranker_errors_and_redirects_degrade_cleanly_without_leaking(
    ranked, settings, reader
):
    release_stalled = threading.Event()
    with listening() as failing, listening() as redirect_target:
        redirect_target.route("POST", "/stolen", json_answer({"answers": []}))
        redirect_target.route("GET", "/stolen", json_answer({"answers": []}))
        failing.route(
            "POST",
            "/redirect/decisions",
            (302, {"Location": f"{redirect_target.base_url}/stolen"}, b"redirected"),
        )
        failing.route("POST", "/error/decisions", json_answer({"error": "overloaded"}, status=500))
        failing.route(
            "POST", "/malformed/decisions", text_answer("not-json{{{", "application/json")
        )

        def bad_score(request: ReceivedRequest) -> Answer:
            question = request.json()["questions"][0]
            if question["type"] == "choice":
                return json_answer(
                    {
                        "answers": [
                            {
                                "name": question["name"],
                                "type": "choice",
                                "probabilities": [
                                    {"value": choice["value"], "probability": 1.5}
                                    for choice in question["choices"]
                                ],
                            }
                        ]
                    }
                )
            return json_answer(
                {"answers": [{"name": question["name"], "type": "predicate", "probability": 1.5}]}
            )

        failing.route("POST", "/bad-score/decisions", bad_score)

        def stall(_request: ReceivedRequest) -> Answer:
            release_stalled.wait(timeout=10)
            return json_answer({"answers": []})

        failing.route("POST", "/slow/decisions", stall)

        notes = attached_file(reader)
        secret_key = "sk-decisions-secret-991"
        question = "Which heron hunts near the reeds?"

        try:
            for subpath in ("redirect", "error", "malformed", "bad-score", "slow"):
                settings(
                    TOP_K=6,
                    TOP_K_RERANKER=2,
                    ENABLE_RAG_HYBRID_SEARCH=True,
                    HYBRID_BM25_WEIGHT=0.5,
                    RELEVANCE_THRESHOLD=0.0,
                    RAG_FULL_CONTEXT=False,
                    RAG_RERANKING_ENGINE="decisions",
                    RAG_RERANKING_MODEL="judge-1",
                    RAG_EXTERNAL_RERANKER_URL=f"{failing.base_url}/{subpath}",
                    RAG_EXTERNAL_RERANKER_API_KEY=secret_key,
                    RAG_EXTERNAL_RERANKER_TIMEOUT="1",
                )
                log_offset = ranked.log_size()
                sent, _ = ask_about(ranked, reader, question, [notes])
                logged = ranked.log_since(log_offset)

                assert failing.requests_to(f"/{subpath}/decisions"), (
                    f"Decisions endpoint /{subpath}/decisions was never called"
                )
                assert paragraphs_in(sent), f"chat lost retrieval context on {subpath}: {sent}"
                assert "Error in Decisions reranking" in logged, (
                    f"Decisions failure for {subpath} was not logged"
                )
                for secret in (question, failing.base_url, secret_key):
                    assert secret not in logged, (
                        f"server log leaked {secret!r} on Decisions {subpath} failure"
                    )
        finally:
            release_stalled.set()

        assert redirect_target.received == [], (
            f"Decisions reranker followed a 302 redirect and leaked requests: "
            f"{redirect_target.received}"
        )


def test_query_collection_degrades_cleanly_when_decisions_reranker_fails(ranked, settings, reader):
    with listening() as failing:
        failing.route("POST", "/error/decisions", json_answer({"error": "overloaded"}, status=500))
        settings(
            TOP_K=6,
            TOP_K_RERANKER=2,
            ENABLE_RAG_HYBRID_SEARCH=True,
            HYBRID_BM25_WEIGHT=0.5,
            RELEVANCE_THRESHOLD=0.0,
            RAG_FULL_CONTEXT=False,
            RAG_RERANKING_ENGINE="decisions",
            RAG_RERANKING_MODEL="judge-1",
            RAG_EXTERNAL_RERANKER_URL=f"{failing.base_url}/error",
            RAG_EXTERNAL_RERANKER_API_KEY="sk-err",
        )
        notes = attached_file(reader)
        with reader.client() as client:
            queried = client.post(
                "/api/v1/retrieval/query/collection",
                json={
                    "collection_names": [f"file-{notes['id']}"],
                    "query": "Where does the heron hunt?",
                    "k": 6,
                    "k_reranker": 2,
                    "r": 0.0,
                    "hybrid": True,
                },
            )

    assert failing.requests_to("/error/decisions"), "Decisions endpoint was never called"
    assert queried.status_code == 200, (
        f"/query/collection failed when Decisions reranker returned 500: "
        f"{queried.status_code} {queried.text}"
    )
    assert queried.json()["documents"][0], (
        f"/query/collection returned no fallback documents: {queried.json()}"
    )


# --- citations and the template -----------------------------------------------------------------


def test_the_reply_cites_the_file_and_its_chunks(ranked, settings, reader):
    settings(TOP_K=2, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    notes = attached_file(reader)

    _, message = ask_about(ranked, reader, "Where does the heron hunt?", [notes])

    [source] = message["sources"]
    assert source["source"]["id"] == notes["id"]
    assert set(source["document"]) == HERON_PARAGRAPHS
    assert {entry["file_id"] for entry in source["metadata"]} == {notes["id"]}
    assert {entry["name"] for entry in source["metadata"]} == {"field-notes.txt"}


def source_numbers(sent: str, filename: str) -> set[str]:
    """The `<source id>` numbers the context gives `filename`."""
    name = f' name="{filename}"'
    return {
        re.search(r'\bid="([^"]+)"', match["attributes"])[1]
        for match in SOURCE_RE.finditer(sent)
        if name in match["attributes"]
    }


def stored_numbers(message: dict) -> dict[str, set[int]]:
    """The citation numbers the stored reply keeps for each file it cites."""
    return {
        source["source"]["name"]: set(source.get("citation_ids") or [])
        for source in message["sources"]
    }


def test_a_source_keeps_its_number_for_the_whole_conversation(ranked, settings, reader):
    settings(TOP_K=2, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False)
    field_notes = attached_file(reader)
    bank_notes = attached_file(reader, PARAGRAPHS[1], "bank-notes.txt")
    first_question, second_question = "Where does the heron hunt?", "And what do the otters do?"

    ranked.upstream.queue(reply.text("noted", match=reply.answering(first_question)))
    with reader.client() as client:
        first_turn, first_reply = ask(client, first_question, files=[field_notes])
    first_sent = sent_text(ranked)
    # the new file comes first, so numbering by position in this turn would give it 1
    ranked.upstream.queue(reply.text("noted again", match=reply.answering(second_question)))
    with reader.client() as client:
        _, second_reply = ask(
            client,
            second_question,
            chat_id=first_turn.chat_id,
            parent_id=first_turn.assistant_message_id,
            history=[
                {"role": "user", "content": first_question},
                {"role": "assistant", "content": "noted"},
            ],
            files=[bank_notes, field_notes],
        )
    second_sent = sent_text(ranked)

    assert source_numbers(first_sent, "field-notes.txt") == {"1"}, first_sent
    assert stored_numbers(first_reply) == {"field-notes.txt": {1}}, first_reply["sources"]
    assert source_numbers(second_sent, "field-notes.txt") == {"1"}, (
        f"the file cited as source 1 in the first turn got another number in the second: "
        f"{second_sent}"
    )
    assert source_numbers(second_sent, "bank-notes.txt") == {"2"}, (
        f"the file new in the second turn did not take the next number: {second_sent}"
    )
    assert stored_numbers(second_reply) == {"field-notes.txt": {1}, "bank-notes.txt": {2}}, (
        f"the stored citations do not keep the conversation's numbers: {second_reply['sources']}"
    )


def test_a_custom_rag_template_frames_the_context(ranked, settings, reader):
    template = "Answer only from these notes:\n{{CONTEXT}}\nThe question was: {{QUERY}}"
    settings(TOP_K=1, RAG_FULL_CONTEXT=False, ENABLE_RAG_HYBRID_SEARCH=False, RAG_TEMPLATE=template)
    notes = attached_file(reader)

    sent, _ = ask_about(ranked, reader, "Which grebe dances?", [notes])

    assert "Answer only from these notes:" in sent
    assert "The question was: Which grebe dances?" in sent
    assert f">{PARAGRAPHS[3]}</source>" in sent, sent


# --- chunking -----------------------------------------------------------------------------------


def stored_chunks(actor, file_id: str) -> list[str]:
    """The file's chunks in document order."""
    with actor.client() as client:
        answered = client.post(
            "/api/v1/retrieval/query/doc",
            json={"collection_name": f"file-{file_id}", "query": "heron", "k": 100},
        )
    assert answered.status_code == 200, answered.text
    result = answered.json()
    ordered = sorted(
        zip(result["metadatas"][0], result["documents"][0]),
        key=lambda pair: pair[0]["start_index"],
    )
    return [document for _, document in ordered]


def test_chunk_overlap_repeats_text_between_neighbouring_chunks(ranked, settings, reader):
    settings(CHUNK_SIZE=40, CHUNK_OVERLAP=15)
    words = " ".join(f"word{index:02d}" for index in range(30))
    notes = attached_file(reader, words, "words.txt")

    chunks = stored_chunks(reader, notes["id"])

    assert len(chunks) > 2 and max(map(len, chunks)) <= 40, chunks
    for earlier, later in zip(chunks, chunks[1:]):
        assert later.split()[0] in earlier.split(), f"no overlap between {earlier!r} and {later!r}"
    settings(CHUNK_OVERLAP=0)
    without = stored_chunks(reader, attached_file(reader, words, "plain.txt")["id"])
    assert " ".join(without) == words, "without overlap the chunks should tile the text"


def test_small_markdown_sections_are_merged_up_to_the_minimum(ranked, settings, reader):
    settings(
        ENABLE_MARKDOWN_HEADER_TEXT_SPLITTER=True,
        CHUNK_SIZE=1000,
        CHUNK_MIN_SIZE_TARGET=60,
    )
    sections = "\n\n".join(f"## Bird {index}\n\nA heron." for index in range(6))
    notes = attached_file(reader, sections, "birds.md")

    merged = stored_chunks(reader, notes["id"])
    settings(CHUNK_MIN_SIZE_TARGET=0)
    unmerged = stored_chunks(reader, attached_file(reader, sections, "birds-2.md")["id"])

    assert len(unmerged) == 6, unmerged
    assert 1 < len(merged) < 6, f"the small sections were not merged: {merged}"
    assert all(chunk.startswith("## Bird") for chunk in merged)


@pytest.mark.regression
def test_tiktoken_encoding_and_external_reranker_timeout_settings_round_trip(
    ranked, settings, reader
):
    """Regression test for #36941 (808002741a)."""
    with admin_of(ranked).client() as client:
        initial = client.get(RETRIEVAL_CONFIG[0]).json()
        assert initial["TIKTOKEN_ENCODING_NAME"] == "cl100k_base", initial
        assert "RAG_EXTERNAL_RERANKER_TIMEOUT" in initial, initial

        saved = client.post(
            RETRIEVAL_CONFIG[1],
            json={"TIKTOKEN_ENCODING_NAME": " o200k_base ", "RAG_EXTERNAL_RERANKER_TIMEOUT": "12"},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["TIKTOKEN_ENCODING_NAME"] == "o200k_base", saved.json()
        assert saved.json()["RAG_EXTERNAL_RERANKER_TIMEOUT"] == "12", saved.json()

        stored = client.get(RETRIEVAL_CONFIG[0]).json()
        assert stored["TIKTOKEN_ENCODING_NAME"] == "o200k_base", stored
        assert stored["RAG_EXTERNAL_RERANKER_TIMEOUT"] == "12", stored

        rejected = client.post(
            RETRIEVAL_CONFIG[1],
            json={"TIKTOKEN_ENCODING_NAME": "not_a_real_encoding"},
        )
        assert rejected.status_code == 400, (
            f"unknown Tiktoken encoding was not rejected with 400: "
            f"{rejected.status_code} {rejected.text}"
        )
        assert "Unknown Tiktoken encoding." in rejected.text, rejected.text
        assert client.get(RETRIEVAL_CONFIG[0]).json()["TIKTOKEN_ENCODING_NAME"] == "o200k_base"

        # whitespace-only keeps the existing encoding; empty timeout clears the limit
        cleared = client.post(
            RETRIEVAL_CONFIG[1],
            json={"TIKTOKEN_ENCODING_NAME": "   ", "RAG_EXTERNAL_RERANKER_TIMEOUT": ""},
        )
        assert cleared.status_code == 200, cleared.text
        after = client.get(RETRIEVAL_CONFIG[0]).json()
        assert after["TIKTOKEN_ENCODING_NAME"] == "o200k_base", after
        assert after["RAG_EXTERNAL_RERANKER_TIMEOUT"] == "", after

    release_stalled = threading.Event()
    with listening() as slow_reranker:

        def stall(_request: ReceivedRequest) -> Answer:
            release_stalled.wait(timeout=10)
            return json_answer({"results": []})

        slow_reranker.route("POST", "/rerank", stall)
        settings(
            TOP_K=6,
            TOP_K_RERANKER=2,
            ENABLE_RAG_HYBRID_SEARCH=True,
            HYBRID_BM25_WEIGHT=0.5,
            RELEVANCE_THRESHOLD=0.0,
            RAG_FULL_CONTEXT=False,
            RAG_RERANKING_ENGINE="external",
            RAG_RERANKING_MODEL="test-reranker",
            RAG_EXTERNAL_RERANKER_URL=f"{slow_reranker.base_url}/rerank",
            RAG_EXTERNAL_RERANKER_API_KEY="rerank-key",
            RAG_EXTERNAL_RERANKER_TIMEOUT="1",
        )
        notes = attached_file(reader)
        log_offset = ranked.log_size()
        try:
            sent, _ = ask_about(ranked, reader, "Where does the heron hunt?", [notes])
        finally:
            release_stalled.set()
        logged = ranked.log_since(log_offset)

    assert slow_reranker.requests_to("/rerank"), "the external reranker was never asked"
    assert paragraphs_in(sent), f"chat lost retrieval context after reranker timeout: {sent}"
    assert "Error in external reranking" in logged, "the external reranker timeout was not logged"
