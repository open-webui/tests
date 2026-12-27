"""Journey: querying several collections at once, and the admin's vector store maintenance.

`/query/collection` searches several collections and merges the hits into one list of at most
`k`; with hybrid search and enriched texts, BM25 also reads each chunk's file name, so a file
named for a word outranks a file that only mentions it once, while the returned passage, the
model prompt and Sources still hold only the chunk's own text without the enriched file details
(open-webui/open-webui#36719, fix 3384f77e04, PR #36766). The admin removes one file's
entries from a collection, inspects the vector collections and their paginated chunks, rebuilds
every memory, knowledge and file vector in the background
after changing the embedding provider (watching status and stopping or rejecting overlapping runs),
empties the upload folder and resets the vector store, which also drops every knowledge base.
Each maintenance route is refused to users. The resets run on an instance of this module's own.

Discriminates: in a backend copy, `merge_and_sort_query_results` ignoring `k` turned the merge
test red; `get_enriched_texts` returning the bare chunk text turned the file name test red;
reverting 3384f77e04 (returning `bm25_texts` from `_bm25_search`) turned the enriched text test
red (the collection query, model prompt and Sources carry the enriched filename text); the
delete route filtering on another hash turned the delete test red; skipping `knowledge_files` in
`reindex_all_vectors` turned the background reindex rebuild test red; removing the 409 guard in
`start_reindex` or switching `stop_reindex` to `get_verified_user` turned the running-reindex
test red; `list_collections` returning None or skipping `_is_safe_collection_name` turned the
vector collections inspector test red; and the vector store reset leaving knowledge bases in place
turned the reset test red.

Commit 04a8d4d61b switches BM25 tokenization from whitespace splitting to `regex.findall(r'\\w+',
text.casefold())`, so BM25 matches across case, punctuation, Unicode casefolding (such as `Straße`
vs `strasse`) and combining marks (keeping Devanagari vowel signs attached, such as `किताब` vs
`कताब`, which stdlib `re` splits into identical consonants).
Discriminates: passes on dev 329d62a727; with 04a8d4d61b reverted to whitespace splitting, BM25
misses capitalized/punctuated words and casefolded words.
"""

from __future__ import annotations

import threading
import time
import uuid

import pytest

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import ask
from harness.file_context import file_context_ticked
from harness.keyword_embeddings import embedded_texts, serve_keyword_embeddings
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.listener import Answer, ReceivedRequest, json_answer
from harness.socket_client import connected
from harness.web_retrieval import RETRIEVAL_CONFIG

EMBEDDING_CONFIG = ("/api/v1/retrieval/embedding", "/api/v1/retrieval/embedding/update")
REINDEX = "/api/v1/retrieval/reindex"
REINDEX_STOP = "/api/v1/retrieval/reindex/stop"
VECTOR_COLLECTIONS = "/api/v1/retrieval/vector/collections"

pytestmark = [
    pytest.mark.journey,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]


@pytest.fixture(scope="module")
def own(instance_with):
    return instance_with({"RAG_TOP_K": "5"})


@pytest.fixture
def admin_client(own):
    with admin_of(own).client() as client:
        yield client


def upload(client, filename: str, text: str) -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "true", "process_in_background": "false"},
        files={"file": (filename, text.encode(), "text/plain")},
    )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def query_collections(client, names: list[str], query: str, **options) -> dict:
    answered = client.post(
        "/api/v1/retrieval/query/collection",
        json={"collection_names": names, "query": query, **options},
    )
    assert answered.status_code == 200, answered.text
    return answered.json()


def file_ids_of(result: dict) -> set[str]:
    return {entry["file_id"] for entry in result["metadatas"][0]}


def test_a_query_over_several_collections_merges_them(own):
    reader = create_user(own)
    with reader.client() as client:
        herons = upload(client, "herons.txt", "Herons wait.\n\nHerons stalk.")
        grebes = upload(client, "grebes.txt", "Grebes dive.")
        names = [f"file-{herons}", f"file-{grebes}"]

        merged = query_collections(client, names, "birds", k=10, hybrid=False)
        capped = query_collections(client, names, "birds", k=1, hybrid=False)

    assert file_ids_of(merged) == {herons, grebes}, merged
    assert len(capped["documents"][0]) == 1, f"k=1 returned more than one chunk: {capped}"


def test_enriched_texts_let_a_file_be_found_by_its_name(own, admin_client, preserve):
    preserve(RETRIEVAL_CONFIG, on=own)
    switched = admin_client.post(
        RETRIEVAL_CONFIG[1],
        json={
            "ENABLE_RAG_HYBRID_SEARCH": True,
            "ENABLE_RAG_HYBRID_SEARCH_ENRICHED_TEXTS": True,
            "HYBRID_BM25_WEIGHT": 1.0,
            "TOP_K": 1,
            "TOP_K_RERANKER": 1,
        },
    )
    assert switched.status_code == 200, switched.text
    passage = "Paid 40."
    with knowledge_base(admin_client, "Mixed") as knowledge_id:
        add_text_file(admin_client, knowledge_id, "birds.txt", "A ledger of herons by the reeds.")
        for index, bird in enumerate(("Grebes dive.", "Coots squabble.", "Otters slide.")):
            add_text_file(
                admin_client, knowledge_id, f"filler-{index}.txt", bird
            )  # BM25 needs a corpus
        ledger = add_text_file(admin_client, knowledge_id, "ledger-accounts.txt", passage)

        found = query_collections(
            admin_client,
            [knowledge_id],
            "ledger",
            k=1,
            k_reranker=1,
            hybrid=True,
            hybrid_bm25_weight=1,
            enable_enriched_texts=True,
        )

        assert file_ids_of(found) == {ledger}, f"the file name did not outweigh the text: {found}"
        assert found["documents"] == [[passage]], (
            f"enriched file metadata leaked into the retrieved document text: {found['documents']}"
        )

        with file_context_ticked(admin_of(own)):
            own.upstream.queue(reply.text("It says Paid 40.", match=reply.mentioning("ledger")))
            _, message = ask(
                admin_client,
                "ledger",
                files=[{"type": "collection", "id": knowledge_id, "name": "Mixed"}],
            )

    sent_prompt = str(own.upstream.chat_requests()[-1]["messages"])
    assert passage in sent_prompt, f"the matched passage never reached the model: {sent_prompt}"
    assert "Filename:" not in sent_prompt and "ledger accounts txt" not in sent_prompt, (
        f"enriched file metadata leaked into the model prompt: {sent_prompt}"
    )

    source_docs = [
        doc for source in message.get("sources") or [] for doc in source.get("document") or []
    ]
    assert source_docs == [passage], (
        f"Sources did not show only the passage's own text: {source_docs}"
    )


def test_bm25_matches_across_case_punctuation_casefold_and_combining_marks(
    own, admin_client, preserve
):
    """Commit 04a8d4d61b: BM25 tokenizes with `regex` word boundaries and `casefold()`."""
    preserve(RETRIEVAL_CONFIG, on=own)
    switched = admin_client.post(
        RETRIEVAL_CONFIG[1],
        json={
            "ENABLE_RAG_HYBRID_SEARCH": True,
            "ENABLE_RAG_HYBRID_SEARCH_ENRICHED_TEXTS": False,
            "HYBRID_BM25_WEIGHT": 1.0,
            "TOP_K": 1,
            "TOP_K_RERANKER": 1,
        },
    )
    assert switched.status_code == 200, switched.text

    with knowledge_base(admin_client, f"BM25 tokens {uuid.uuid4().hex[:6]}") as knowledge_id:
        for index, filler in enumerate(
            ("Grebes dive.", "Coots squabble.", "Otters slide.", "Gulls wheel.")
        ):
            add_text_file(admin_client, knowledge_id, f"filler-{index}.txt", filler)
        punct_doc = add_text_file(
            admin_client, knowledge_id, "punct.txt", "Pelican, Cormorant! (Albatross)."
        )
        strasse_doc = add_text_file(
            admin_client, knowledge_id, "strasse.txt", "Die Straße führt zum Hafen."
        )
        plain_dev_doc = add_text_file(
            admin_client, knowledge_id, "plain-dev.txt", "यह कताब, मेज पर है।"
        )
        marked_dev_doc = add_text_file(
            admin_client, knowledge_id, "marked-dev.txt", "यह किताब, मेज पर है।"
        )

        def bm25_top(query: str) -> set[str]:
            found = query_collections(
                admin_client,
                [knowledge_id],
                query,
                k=1,
                k_reranker=1,
                hybrid=True,
                hybrid_bm25_weight=1,
                enable_enriched_texts=False,
            )
            return file_ids_of(found)

        assert bm25_top("pelican") == {punct_doc}, (
            "BM25 did not match a capitalized word followed by punctuation"
        )
        assert bm25_top("albatross") == {punct_doc}, (
            "BM25 did not match a word wrapped in parentheses and a period"
        )
        assert bm25_top("strasse") == {strasse_doc}, (
            "BM25 did not casefold sharp-s (`Straße` -> `strasse`)"
        )
        assert bm25_top("किताब") == {marked_dev_doc}, (
            "BM25 did not keep combining vowel marks attached for `किताब`"
        )
        assert bm25_top("कताब") == {plain_dev_doc}, "BM25 conflated `कताब` with `किताब`"


def test_an_admin_deletes_one_files_entries_from_a_collection(own, admin_client):
    user = create_user(own)
    with knowledge_base(admin_client, "Two files") as knowledge_id:
        kept = add_text_file(admin_client, knowledge_id, "kept.txt", "Herons stay.")
        dropped = add_text_file(admin_client, knowledge_id, "dropped.txt", "Grebes leave.")
        form = {"collection_name": knowledge_id, "file_id": dropped}

        with user.client() as client:
            refused = client.post("/api/v1/retrieval/delete", json=form)
        deleted = admin_client.post("/api/v1/retrieval/delete", json=form)
        unknown = admin_client.post(
            "/api/v1/retrieval/delete", json={"collection_name": knowledge_id, "file_id": "nope"}
        )
        missing = admin_client.post(
            "/api/v1/retrieval/delete", json={"collection_name": "no-such", "file_id": kept}
        )
        left = query_collections(admin_client, [knowledge_id], "birds", k=10, hybrid=False)

    assert refused.status_code in (401, 403), refused.text
    assert deleted.json() == {"status": True}, deleted.text
    assert file_ids_of(left) == {kept}, f"the dropped file's chunks are still there: {left}"
    assert unknown.status_code == 404
    assert missing.json() == {"status": False}


def _set_openai_embedding(client, base_url: str, model: str, api_key: str = "sk-reindex") -> None:
    updated = client.post(
        EMBEDDING_CONFIG[1],
        json={
            "RAG_EMBEDDING_ENGINE": "openai",
            "RAG_EMBEDDING_MODEL": model,
            "openai_config": {"url": base_url, "key": api_key},
        },
    )
    assert updated.status_code == 200, f"updating embedding config failed: {updated.text}"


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


def _wait_for_reindex_status(events: list[dict], target: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in list(events):
            if event.get("status") == target:
                return event
        time.sleep(0.05)
    raise AssertionError(
        f"no reindex:progress event with status {target!r} within {timeout}s: {events}"
    )


def test_reindexing_rebuilds_vectors_with_the_new_embedding_provider(
    own, admin_client, preserve, listener
):
    member = create_user(own)
    tag = uuid.uuid4().hex[:8]
    kb_name = f"Harbour log {tag}"
    heron_memory = f"Herons roost by the north jetty {tag}."
    otter_memory = f"Otters burrow under the boathouse {tag}."
    heron_text = f"Herons nest in the tall reeds {tag}."
    otter_text = f"Otters dive beside the pier {tag}."
    grebe_text = f"Grebes build floating nests {tag}."

    with member.client() as member_client:
        for text in (heron_memory, otter_memory):
            added = member_client.post("/api/v1/memories/add", json={"content": text})
            assert added.status_code == 200, f"adding memory failed: {added.text}"

    unlinked_id = upload(admin_client, f"grebe-{tag}.txt", grebe_text)
    original_embedding = admin_client.get(EMBEDDING_CONFIG[0])
    assert original_embedding.status_code == 200, original_embedding.text
    preserve(EMBEDDING_CONFIG, on=own)
    # 4 dimensions (3 keywords + background) vs the mock upstream's 3, so stale vectors cannot match
    serve_keyword_embeddings(listener, ["heron", "grebe", "otter"])
    progress: list[dict] = []

    try:
        with knowledge_base(admin_client, kb_name) as knowledge_id:
            heron_file = add_text_file(admin_client, knowledge_id, f"heron-{tag}.txt", heron_text)
            otter_file = add_text_file(admin_client, knowledge_id, f"otter-{tag}.txt", otter_text)

            _set_openai_embedding(admin_client, listener.base_url, "reindexed-embed-v2")
            idle = admin_client.get(REINDEX)
            assert idle.status_code == 200 and idle.json() == {"running": False}, idle.text

            with connected(admin_of(own), in_order=True) as session:
                session.client.on("reindex:progress", progress.append)
                started = admin_client.post(REINDEX)
                assert started.status_code == 200 and started.json() == {"status": True}, (
                    started.text
                )
                finished = _wait_for_reindex_status(progress, "done")
            _wait_until_reindex_idle(admin_client)

            seen_stages = {
                event.get("stage") for event in progress if event.get("status") == "running"
            }
            expected_stages = {
                "memories",
                "knowledge_metadata",
                "knowledge_files",
                "unlinked_files",
            }
            assert expected_stages <= seen_stages, (
                f"reindex skipped expected stages: got {seen_stages}, events={progress}"
            )
            assert finished.get("failed") == 0, f"reindex reported failures: {finished}"

            calls = listener.requests_to("/embeddings")
            assert calls, "reindex never called the configured embedding provider"
            models = {call.json().get("model") for call in calls}
            assert models == {"reindexed-embed-v2"}, f"wrong embedding model used: {models}"
            embedded = "\n".join(embedded_texts(listener))
            for expected in (heron_memory, kb_name, heron_text, otter_text, grebe_text):
                assert expected in embedded, f"reindex did not re-embed {expected!r}"

            heron_hits = query_collections(admin_client, [knowledge_id], "heron", k=1, hybrid=False)
            otter_hits = query_collections(admin_client, [knowledge_id], "otter", k=1, hybrid=False)
            unlinked_hits = query_collections(
                admin_client, [f"file-{unlinked_id}"], "grebe", k=1, hybrid=False
            )
            with member.client() as member_client:
                heron_mem_hit = member_client.post(
                    "/api/v1/memories/query", json={"content": "heron", "k": 1}
                )
                otter_mem_hit = member_client.post(
                    "/api/v1/memories/query", json={"content": "otter", "k": 1}
                )

            assert file_ids_of(heron_hits) == {heron_file}, heron_hits
            assert file_ids_of(otter_hits) == {otter_file}, otter_hits
            assert file_ids_of(unlinked_hits) == {unlinked_id}, unlinked_hits
            assert heron_mem_hit.status_code == 200, heron_mem_hit.text
            assert otter_mem_hit.status_code == 200, otter_mem_hit.text
            assert heron_mem_hit.json()["documents"] == [[heron_memory]], heron_mem_hit.json()
            assert otter_mem_hit.json()["documents"] == [[otter_memory]], otter_mem_hit.json()
    finally:
        admin_client.delete(f"/api/v1/files/{unlinked_id}")
        # rebuild shared vector collections back at the original 3-dim embedding size
        admin_client.post(EMBEDDING_CONFIG[1], json=original_embedding.json())
        restored = admin_client.post(REINDEX)
        if restored.status_code == 200:
            _wait_until_reindex_idle(admin_client)


def test_a_running_reindex_rejects_a_second_start_and_stops_cleanly(
    own, admin_client, preserve, listener
):
    regular_user = create_user(own)
    with regular_user.client() as user_client:
        idle_refusals = {
            "GET": user_client.get(REINDEX).status_code,
            "POST": user_client.post(REINDEX).status_code,
            "STOP": user_client.post(REINDEX_STOP).status_code,
        }
    assert all(code in (401, 403) for code in idle_refusals.values()), (
        f"regular user reached an idle reindex route: {idle_refusals}"
    )

    started_embed = threading.Event()
    release_embed = threading.Event()

    def held_embed(request: ReceivedRequest) -> Answer:
        inputs = request.json()["input"]
        texts = inputs if isinstance(inputs, list) else [inputs]
        if not release_embed.is_set():
            started_embed.set()
            release_embed.wait(timeout=30)
        vectors = [
            {"object": "embedding", "index": index, "embedding": [0.1, 0.2, 0.3]}
            for index in range(len(texts))
        ]
        return json_answer({"object": "list", "data": vectors})

    listener.route("POST", "/embeddings", held_embed)
    preserve(EMBEDDING_CONFIG, on=own)
    progress: list[dict] = []

    with knowledge_base(admin_client, f"Held reindex {uuid.uuid4().hex[:8]}") as knowledge_id:
        add_text_file(admin_client, knowledge_id, "held.txt", "Wait until stopped.")
        _set_openai_embedding(admin_client, listener.base_url, "held-embed-model")

        try:
            with connected(admin_of(own), in_order=True) as session:
                session.client.on("reindex:progress", progress.append)
                started = admin_client.post(REINDEX)
                assert started.status_code == 200 and started.json() == {"status": True}, (
                    started.text
                )
                assert started_embed.wait(timeout=15), (
                    "the background reindex never called the embedding provider"
                )

                running = admin_client.get(REINDEX)
                assert running.status_code == 200 and running.json() == {"running": True}, (
                    f"expected reindex to report running while in flight: {running.text}"
                )

                with regular_user.client() as user_client:
                    live_refusals = {
                        "GET": user_client.get(REINDEX).status_code,
                        "POST": user_client.post(REINDEX).status_code,
                        "STOP": user_client.post(REINDEX_STOP).status_code,
                    }
                assert all(code in (401, 403) for code in live_refusals.values()), (
                    f"regular user reached a running reindex route: {live_refusals}"
                )
                still_running = admin_client.get(REINDEX)
                assert still_running.json() == {"running": True}, (
                    f"regular user's stop call stopped the reindex: {still_running.text}"
                )

                duplicate = admin_client.post(REINDEX)
                assert duplicate.status_code == 409, (
                    f"duplicate reindex start was not rejected with 409: "
                    f"{duplicate.status_code} {duplicate.text}"
                )

                stopped = admin_client.post(REINDEX_STOP)
                assert stopped.status_code == 200 and stopped.json().get("status") is True, (
                    f"stopping the running reindex failed: {stopped.status_code} {stopped.text}"
                )
                _wait_until_reindex_idle(admin_client)
                _wait_for_reindex_status(progress, "stopped")
        finally:
            release_embed.set()

        # once stopped, starting a new reindex works again without stale state
        with connected(admin_of(own), in_order=True) as session:
            follow_up_progress: list[dict] = []
            session.client.on("reindex:progress", follow_up_progress.append)
            restarted = admin_client.post(REINDEX)
            assert restarted.status_code == 200 and restarted.json() == {"status": True}, (
                f"starting a fresh reindex after stopping failed: "
                f"{restarted.status_code} {restarted.text}"
            )
            _wait_for_reindex_status(follow_up_progress, "done")
        _wait_until_reindex_idle(admin_client)


def test_an_admin_inspects_vector_collections_and_pages_their_chunks(own, admin_client):
    member = create_user(own)
    tag = uuid.uuid4().hex[:8]
    file_name = f"inspector-{tag}.txt"
    file_text = f"Gannets dive off the headland {tag}."
    kb_name = f"Coastline log {tag}"
    kb_text = f"Puffins nest in the cliff burrows {tag}."
    memory_text = f"Tide turns at seven {tag}."
    paged_name = f"paged-{tag}.txt"
    # 55 distinct ~950-character paragraphs so the default 1000-char splitter yields over 50 chunks
    paged_text = "\n\n".join(
        f"Section {index:02d} {tag} " + (f"marker-{index:02d} " * 85) for index in range(55)
    )

    with member.client() as member_client:
        refused_list = member_client.get(VECTOR_COLLECTIONS)
        refused_detail = member_client.get(f"{VECTOR_COLLECTIONS}/any-collection")
        added_memory = member_client.post("/api/v1/memories/add", json={"content": memory_text})
        assert added_memory.status_code == 200, f"adding memory failed: {added_memory.text}"

    assert refused_list.status_code in (401, 403), (
        f"regular user listed vector collections: {refused_list.status_code} {refused_list.text}"
    )
    assert refused_detail.status_code in (401, 403), (
        f"regular user read a vector collection: {refused_detail.status_code} {refused_detail.text}"
    )

    file_id = upload(admin_client, file_name, file_text)
    paged_file_id = upload(admin_client, paged_name, paged_text)
    try:
        with knowledge_base(admin_client, kb_name) as knowledge_id:
            kb_file_id = add_text_file(admin_client, knowledge_id, f"cliff-{tag}.txt", kb_text)

            listed = admin_client.get(VECTOR_COLLECTIONS)
            assert listed.status_code == 200, f"listing vector collections failed: {listed.text}"
            overview = listed.json()
            assert overview["supported"] is True, overview
            assert isinstance(overview["vector_db"], str) and overview["vector_db"], overview

            by_name = {item["name"]: item for item in overview["items"]}
            file_collection = f"file-{file_id}"
            memory_collection = f"user-memory-{member.id}"
            paged_collection = f"file-{paged_file_id}"
            assert by_name.get(file_collection) == {
                "name": file_collection,
                "type": "file",
                "label": file_name,
            }, f"file collection missing or mislabelled: {by_name.get(file_collection)}"
            assert by_name.get(knowledge_id) == {
                "name": knowledge_id,
                "type": "knowledge",
                "label": kb_name,
            }, f"knowledge collection missing or mislabelled: {by_name.get(knowledge_id)}"
            assert by_name.get(memory_collection) == {
                "name": memory_collection,
                "type": "memory",
                "label": member.name,
            }, f"memory collection missing or mislabelled: {by_name.get(memory_collection)}"
            assert by_name.get(paged_collection) == {
                "name": paged_collection,
                "type": "file",
                "label": paged_name,
            }, f"paged file collection missing or mislabelled: {by_name.get(paged_collection)}"

            file_page = admin_client.get(
                f"{VECTOR_COLLECTIONS}/{file_collection}", params={"page": 1}
            )
            assert file_page.status_code == 200, file_page.text
            file_body = file_page.json()
            assert file_body["has_more"] is False, file_body
            assert file_body["items"], f"file collection returned no chunks: {file_body}"
            assert any(
                file_text in item["text"] and item["metadata"].get("file_id") == file_id
                for item in file_body["items"]
            ), f"uploaded file chunk or metadata missing: {file_body}"

            kb_page = admin_client.get(f"{VECTOR_COLLECTIONS}/{knowledge_id}", params={"page": 1})
            assert kb_page.status_code == 200, kb_page.text
            kb_body = kb_page.json()
            assert kb_body["has_more"] is False, kb_body
            assert kb_body["items"], f"knowledge collection returned no chunks: {kb_body}"
            assert any(
                kb_text in item["text"] and item["metadata"].get("file_id") == kb_file_id
                for item in kb_body["items"]
            ), f"knowledge chunk or metadata missing: {kb_body}"

            mem_page = admin_client.get(
                f"{VECTOR_COLLECTIONS}/{memory_collection}", params={"page": 1}
            )
            assert mem_page.status_code == 200, mem_page.text
            mem_body = mem_page.json()
            assert mem_body["has_more"] is False, mem_body
            assert mem_body["items"], f"memory collection returned no chunks: {mem_body}"
            assert any(
                memory_text in item["text"] and isinstance(item["metadata"], dict)
                for item in mem_body["items"]
            ), f"memory chunk missing: {mem_body}"

            first_page = admin_client.get(
                f"{VECTOR_COLLECTIONS}/{paged_collection}", params={"page": 1}
            )
            assert first_page.status_code == 200, first_page.text
            first_body = first_page.json()
            assert len(first_body["items"]) == 50, (
                f"expected 50 chunks on page 1, got {len(first_body['items'])}"
            )
            assert first_body["has_more"] is True, (
                f"expected has_more=True on a >50-chunk collection: {first_body['has_more']}"
            )

            second_page = admin_client.get(
                f"{VECTOR_COLLECTIONS}/{paged_collection}", params={"page": 2}
            )
            assert second_page.status_code == 200, second_page.text
            second_body = second_page.json()
            assert second_body["items"], "expected remaining chunks on page 2"
            assert second_body["has_more"] is False, second_body
            first_ids = {item["id"] for item in first_body["items"]}
            second_ids = {item["id"] for item in second_body["items"]}
            assert first_ids.isdisjoint(second_ids), (
                f"page 1 and page 2 repeated chunk ids: {first_ids & second_ids}"
            )

            with member.client() as member_client:
                refused_existing = member_client.get(
                    f"{VECTOR_COLLECTIONS}/{file_collection}", params={"page": 1}
                )
            assert refused_existing.status_code in (401, 403), (
                f"regular user read an existing collection: "
                f"{refused_existing.status_code} {refused_existing.text}"
            )

            unsafe = admin_client.get(f"{VECTOR_COLLECTIONS}/bad!name", params={"page": 1})
            assert unsafe.status_code == 404, (
                f"unsafe collection name was not rejected with 404: "
                f"{unsafe.status_code} {unsafe.text}"
            )
    finally:
        admin_client.delete(f"/api/v1/files/{file_id}")
        admin_client.delete(f"/api/v1/files/{paged_file_id}")


def test_resetting_the_uploads_removes_the_stored_files(own, admin_client):
    user = create_user(own)
    with user.client() as client:
        file_id = upload(client, "keep.txt", "Herons wait.")
        assert client.get(f"/api/v1/files/{file_id}/content").status_code == 200
        refused = client.post("/api/v1/retrieval/reset/uploads")

    reset = admin_client.post("/api/v1/retrieval/reset/uploads")

    assert refused.status_code in (401, 403), refused.text
    assert reset.status_code == 200 and reset.json() is True, reset.text
    assert not [path for path in (own.data_dir / "uploads").iterdir()], "uploads remain"
    with user.client() as client:
        assert client.get(f"/api/v1/files/{file_id}/content").status_code == 404


def test_resetting_the_vector_store_drops_every_knowledge_base(own, admin_client):
    user = create_user(own)
    created = admin_client.post(
        "/api/v1/knowledge/create", json={"name": "Doomed", "description": ""}
    )
    assert created.status_code == 200, created.text
    with user.client() as client:
        refused = client.post("/api/v1/retrieval/reset/db")

    reset = admin_client.post("/api/v1/retrieval/reset/db")

    assert refused.status_code in (401, 403), refused.text
    assert reset.status_code == 200, reset.text
    listed = admin_client.get("/api/v1/knowledge/")
    assert listed.status_code == 200
    items = listed.json()
    items = items.get("items", items) if isinstance(items, dict) else items
    assert items == [], f"knowledge bases survived the reset: {items}"
