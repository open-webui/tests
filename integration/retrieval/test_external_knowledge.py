"""External knowledge: a Qdrant or Milvus collection the admin connects, searched by test and chat.

The admin saves a Qdrant connection, tries a query against a collection and adds that collection
as a read-only knowledge base; a chat with the knowledge base attached searches it with the
embedded question and hands the points it found to the model. A local service plays Qdrant, so
the tests read the vector query it got and the context the model was sent. A Milvus collection
is searched the same way through a local gRPC service, from the column names the source names, with
the connection's token and database; a Milvus source without a vector column is refused. The admin
also reads, renames, health-checks and deletes a connection, whose key never comes back and
survives an update that leaves it out; a connection a knowledge base uses is kept. A user is
refused every external knowledge route, and Qdrant is never queried for them. The points a
chat cites, through attached knowledge or the knowledge search tool, carry no file id, so no
citation links to an Open WebUI file that does not exist (open-webui#32231).

Discriminates: fails with the Qdrant branch of `retrieve_external_knowledge_for_connection`
querying `limit=1` (the connection test and the chat each see one point of two). In a backend
copy, `_get_external_auth_config` taking an omitted key as none turns the CRUD test red,
dropping the in-use check from the connection delete turns its test red, and switching
`test_external_knowledge_source` to `get_verified_user` turns the user test red (Qdrant is
queried for the user). With the Milvus search leaving out the database name the Milvus retrieval
test goes red, with its output fields emptied the Milvus chat test does, and with the vector field
no longer required for Milvus the refusal test does, and with the source's column names ignored
the custom-columns test does. Passes on dev 5032e834e; with 1369027db (open-webui#32233)
reverted both chat tests cite a file id (the point id, or `external-<knowledge id>` from the
tool), and with only its tool half reverted the tool test does.

With Retrieval Query Generation on, a chat searches the collection once per generated query, and
since 35d946f27 (open-webui/open-webui#33704, issue #33184) the best points of every search reach
the model, merged by rank; before, the first search filled the whole count and the others were
dropped. That test passes on dev f659c0d12 and fails on a backend copy with 35d946f27 reverted
(only the first search's points reach the model).

When `rerank` is on for an external connection, results are rescored by the configured reranker
and filtered by the relevance threshold, and updating reranker settings via
`/retrieval/config/update` takes effect on the next query without a restart. With
`RAG_RERANKING_ENGINE` set to `decisions` (commit 451751915), external knowledge routes through
`DecisionsReranker`, reloads live and works in `USE_SLIM_DOCKER=true` mode where local rerankers
are refused. In a backend copy of dev afdb27185, skipping the `rerank` branch in
`retrieve_external_knowledge_for_connection` or caching the first `ExternalReranker` in
`get_app_reranking_function` turns the external reranking and live-reload test red; reversing the
returned score list in `DecisionsReranker.predict` turns the Decisions external knowledge test red;
and dropping `'decisions'` from the `USE_SLIM` guard in `update_rag_config` turns the slim-mode
test red.
"""

from __future__ import annotations

import base64
import json
import threading
import uuid

import pytest

from harness import upstream as reply
from harness.actors import admin_of
from harness.chat import ask
from harness.external_knowledge import (
    CONNECTIONS,
    EMBEDDING,
    MILVUS_SOURCE_CONFIG,
    MILVUS_TOKEN,
    QDRANT_API_KEY,
    SOURCE_CONFIG,
    external_connection,
    external_knowledge_base,
    milvus_row,
    point,
    queries_to,
    searches_of,
    serve_milvus,
    serve_qdrant,
)
from harness.listener import Answer, ReceivedRequest, json_answer
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

COLLECTION = "team_docs"
POINTS = [
    point(11, "The harbour gate code is 4471.", 0.92, source="gates.md", page=2, file_id="gates"),
    point(12, "Visitors sign in at the harbour office.", 0.81, source="visitors.md"),
]

MILVUS_COLLECTION = "dock_docs"
MILVUS_ROWS = [
    milvus_row("far", "Cranes are serviced on Mondays.", [0.3, -0.2, 0.1], source="cranes.md"),
    milvus_row("near", "The dock master sits in cabin 7.", EMBEDDING, source="dock.md", page=4),
    milvus_row("mid", "Cabin 7 has a red door.", [0.3, 0.2, 0.1], source="cabins.md"),
]


@pytest.fixture
def connection_id(admin, listener):
    form = serve_qdrant(listener, COLLECTION, POINTS)
    with admin.client() as client, external_connection(client, form) as created:
        yield created


def test_the_admin_retrieval_test_searches_the_collection(admin, listener, upstream, connection_id):
    with admin.client() as client:
        tried = client.post(
            f"{CONNECTIONS}/{connection_id}/retrieve-test",
            json={
                "query": "harbour gate code",
                "count": 3,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
            },
        )

    assert tried.status_code == 200, tried.text
    found = tried.json()
    assert found["documents"] == [
        "The harbour gate code is 4471.",
        "Visitors sign in at the harbour office.",
    ]
    assert found["distances"] == [0.92, 0.81]
    assert found["metadatas"][0]["source"] == "gates.md" and found["metadatas"][0]["page"] == 2
    [query] = queries_to(listener, COLLECTION)
    assert query["query"] == {"nearest": [0.1, 0.2, 0.3]}  # the mock provider's embedding
    assert query["limit"] == 3 and query["with_payload"] is True
    [call] = listener.requests_to(f"/collections/{COLLECTION}/points/query")
    assert call.headers.get("api-key") == QDRANT_API_KEY
    embedded = [entry.body["input"] for entry in upstream.requests_to("/embeddings")]
    assert "harbour gate code" in json.dumps(embedded)


@pytest.mark.usefixtures("file_context_on")
def test_a_chat_with_the_knowledge_base_attached_gets_its_points(
    admin, listener, upstream, connection_id
):
    """Red on dev e24cd406e with Postgres: integer point ids make the file name lookup fail and
    the chat gets no knowledge (open-webui/open-webui#32206)."""
    upstream.queue(reply.text("The code is 4471.", match=reply.answering("gate code")))
    with admin.client() as client, external_knowledge_base(client, connection_id, COLLECTION) as kb:
        _, answer = ask(
            client,
            "what is the harbour gate code?",
            files=[{"type": "collection", "id": kb, "name": "Team vectors"}],
        )

    assert answer["content"] == "The code is 4471."
    [query] = queries_to(listener, COLLECTION)
    assert query["query"] == {"nearest": [0.1, 0.2, 0.3]}
    [chat_request] = [
        body for body in upstream.chat_requests() if reply.answering("gate code")(body)
    ]
    sent = json.dumps(chat_request["messages"])
    assert "The harbour gate code is 4471." in sent
    assert "Visitors sign in at the harbour office." in sent
    cited = [entry for source in answer["sources"] for entry in source["metadata"]]
    assert [entry["source"] for entry in cited] == ["gates.md", "visitors.md"]
    # external points are not Open WebUI files, so no citation may link to one
    assert not [entry for entry in cited if entry.get("file_id")], cited


@pytest.mark.regression
def test_the_knowledge_search_tool_cites_external_points_without_a_file(
    admin, upstream, connection_id
):
    prompt = "search the knowledge for the gate code"
    with admin.client() as client, external_knowledge_base(client, connection_id, COLLECTION) as kb:
        upstream.queue(
            reply.tool_call(
                "query_knowledge_files",
                {"query": "gate code", "knowledge_ids": [kb]},
                match=reply.answering(prompt),
            ),
            reply.text("The code is 4471.", match=reply.answering(prompt)),
        )
        _, answer = ask(client, prompt)

    cited = [entry for source in answer["sources"] for entry in source["metadata"]]
    assert [entry["source"] for entry in cited] == ["gates.md", "visitors.md"]
    assert not [entry for entry in cited if entry.get("file_id")], cited


def _connections(client) -> dict[str, dict]:
    listed = client.get(CONNECTIONS)
    assert listed.status_code == 200, listed.text
    return {connection["id"]: connection for connection in listed.json()["items"]}


def _retrieve_test(client, connection_id: str):
    return client.post(
        f"{CONNECTIONS}/{connection_id}/retrieve-test",
        json={"query": "gate", "count": 1, "source": {"name": COLLECTION, "config": SOURCE_CONFIG}},
    )


def test_the_admin_saves_reads_updates_and_deletes_a_connection(admin, listener):
    form = serve_qdrant(listener, COLLECTION, POINTS)
    with admin.client() as client:
        created = client.post(CONNECTIONS, json=form)
        assert created.status_code == 200, created.text
        connection_id = created.json()["id"]
        listed = _connections(client)[connection_id]
        read = client.get(f"{CONNECTIONS}/{connection_id}")
        renamed = {key: value for key, value in form.items() if key != "auth_config"}
        updated = client.patch(
            f"{CONNECTIONS}/{connection_id}", json={**renamed, "name": "Harbour vectors"}
        )
        tried = _retrieve_test(client, connection_id)
        deleted = client.delete(f"{CONNECTIONS}/{connection_id}")
        gone = client.get(f"{CONNECTIONS}/{connection_id}")
        remaining = _connections(client)

    assert listed["name"] == "Test Qdrant" and listed["auth_configured"] is True, listed
    assert QDRANT_API_KEY not in created.text + json.dumps(listed) + read.text
    assert read.status_code == 200 and read.json()["endpoint"] == listener.base_url, read.text
    assert updated.status_code == 200 and updated.json()["name"] == "Harbour vectors", updated.text
    assert tried.status_code == 200, tried.text
    [call] = listener.requests_to(f"/collections/{COLLECTION}/points/query")
    assert call.headers.get("api-key") == QDRANT_API_KEY, "an update without a key dropped it"
    assert deleted.status_code == 200 and deleted.json() is True, deleted.text
    assert gone.status_code == 404
    assert connection_id not in remaining


def test_a_connection_a_knowledge_base_uses_is_kept(admin, connection_id):
    with admin.client() as client:
        with external_knowledge_base(client, connection_id, COLLECTION):
            refused = client.delete(f"{CONNECTIONS}/{connection_id}")
            still_listed = connection_id in _connections(client)

    assert refused.status_code == 400, refused.text
    assert still_listed, "a connection a knowledge base uses was deleted"


def test_the_connection_test_reports_health_and_saves_it(admin, listener, connection_id):
    form = serve_qdrant(listener, COLLECTION, POINTS)
    with admin.client() as client:
        healthy = client.post(f"{CONNECTIONS}/{connection_id}/test")
        saved_health = client.get(f"{CONNECTIONS}/{connection_id}").json()["health"]
        client.patch(
            f"{CONNECTIONS}/{connection_id}", json={**form, "enabled": False}
        ).raise_for_status()
        disabled = client.post(f"{CONNECTIONS}/{connection_id}/test")

    assert healthy.status_code == 200, healthy.text
    assert healthy.json()["ok"] is True and healthy.json()["provider"] == "qdrant"
    assert saved_health == healthy.json()
    assert disabled.json()["ok"] is False


def test_an_unsaved_connection_is_tried_against_qdrant(admin, listener):
    form = serve_qdrant(listener, COLLECTION, POINTS)
    with admin.client() as client:
        before = _connections(client)
        tried = client.post(
            "/api/v1/knowledge/external/source/test",
            json={
                "connection": form,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
                "query": "harbour gate code",
                "count": 1,
            },
        )
        after = _connections(client)

    assert tried.status_code == 200, tried.text
    assert tried.json()["documents"] == ["The harbour gate code is 4471."]
    assert [query["limit"] for query in queries_to(listener, COLLECTION)] == [1]
    assert after.keys() == before.keys(), "trying a connection saved it"


SOURCE = {"name": COLLECTION, "config": SOURCE_CONFIG}


def _user_routes(form: dict, connection_id: str, knowledge_id: str) -> list[tuple]:
    """Every external knowledge route as (method, path, body), with bodies an admin could send."""
    source_form = {"name": "Mine", "connection": form, "source": SOURCE, "test_query": "gate"}
    return [
        ("GET", CONNECTIONS, None),
        ("POST", CONNECTIONS, form),
        ("GET", f"{CONNECTIONS}/{connection_id}", None),
        ("PATCH", f"{CONNECTIONS}/{connection_id}", {**form, "name": "taken over"}),
        ("DELETE", f"{CONNECTIONS}/{connection_id}", None),
        ("POST", f"{CONNECTIONS}/{connection_id}/test", None),
        (
            "POST",
            f"{CONNECTIONS}/{connection_id}/retrieve-test",
            {"query": "gate", "source": SOURCE},
        ),
        (
            "POST",
            "/api/v1/knowledge/external/source/test",
            {"connection": form, "source": SOURCE, "query": "gate"},
        ),
        (
            "POST",
            "/api/v1/knowledge/external/knowledge/create",
            {"name": "Mine", "connection_id": connection_id, "source": SOURCE},
        ),
        ("POST", "/api/v1/knowledge/external/source/create", source_form),
        ("PATCH", f"/api/v1/knowledge/external/source/{knowledge_id}", source_form),
    ]


def test_a_user_is_refused_every_external_knowledge_route(admin, make_user, listener):
    form = serve_qdrant(listener, COLLECTION, POINTS)
    with (
        admin.client() as admin_client,
        external_connection(admin_client, form) as created,
        external_knowledge_base(admin_client, created, COLLECTION) as knowledge_id,
    ):
        before = _connections(admin_client)
        listener.received.clear()
        with make_user().client() as client:
            answered = {
                f"{method} {path}": client.request(method, path, json=body).status_code
                for method, path, body in _user_routes(form, created, knowledge_id)
            }
        after = _connections(admin_client)
        knowledge = admin_client.get(f"/api/v1/knowledge/{knowledge_id}").json()

    reached = {route: status for route, status in answered.items() if status != 401}
    assert not reached, f"external knowledge routes a user was not refused on: {reached}"
    assert listener.received == [], "Qdrant was queried for a user"
    assert after == before
    assert knowledge["name"] == "Team vectors"


def test_the_admin_retrieval_test_searches_a_milvus_collection(admin, milvus_service):
    form = serve_milvus(milvus_service, MILVUS_COLLECTION, MILVUS_ROWS, db_name="harbour")
    with admin.client() as client, external_connection(client, form) as connection:
        tried = client.post(
            f"{CONNECTIONS}/{connection}/retrieve-test",
            json={
                "query": "who sits in the cabin?",
                "count": 2,
                "source": {"name": MILVUS_COLLECTION, "config": MILVUS_SOURCE_CONFIG},
            },
        )

    assert tried.status_code == 200, tried.text
    found = tried.json()
    assert found["documents"] == ["The dock master sits in cabin 7.", "Cabin 7 has a red door."]
    assert found["distances"][0] == pytest.approx(1.0, abs=1e-4)
    assert found["distances"][0] > found["distances"][1]
    assert found["metadatas"][0]["source"] == "dock.md" and found["metadatas"][0]["page"] == 4
    [(_, vector_field, limit, output_fields)] = searches_of(milvus_service, MILVUS_COLLECTION)
    assert (vector_field, limit) == ("vector", 2)
    assert set(output_fields) == {"data", "metadata", "id"}
    calls = milvus_service.call_metadata
    assert any(call.get("dbname") == "harbour" for call in calls), f"no call named the db: {calls}"
    token = base64.b64encode(MILVUS_TOKEN.encode()).decode()
    assert any(call.get("authorization") == token for call in calls), (
        f"no call sent the token: {calls}"
    )


@pytest.mark.usefixtures("file_context_on")
def test_a_chat_with_a_milvus_knowledge_base_attached_gets_its_rows(
    admin, milvus_service, upstream
):
    form = serve_milvus(milvus_service, MILVUS_COLLECTION, MILVUS_ROWS)
    upstream.queue(reply.text("Cabin 7.", match=reply.answering("dock master")))
    with (
        admin.client() as client,
        external_connection(client, form) as connection,
        external_knowledge_base(
            client, connection, MILVUS_COLLECTION, "Dock vectors", MILVUS_SOURCE_CONFIG
        ) as kb,
    ):
        _, answer = ask(
            client,
            "where does the dock master sit?",
            files=[{"type": "collection", "id": kb, "name": "Dock vectors"}],
        )

    assert answer["content"] == "Cabin 7."
    assert searches_of(milvus_service, MILVUS_COLLECTION), "Milvus was never searched for the chat"
    [chat_request] = [
        body for body in upstream.chat_requests() if reply.answering("dock master")(body)
    ]
    sent = json.dumps(chat_request["messages"])
    assert "The dock master sits in cabin 7." in sent
    assert "Cabin 7 has a red door." in sent


def test_a_milvus_source_without_a_vector_field_is_refused(admin, milvus_service):
    form = serve_milvus(milvus_service, MILVUS_COLLECTION, MILVUS_ROWS)
    config = {key: value for key, value in MILVUS_SOURCE_CONFIG.items() if key != "vector_field"}
    with admin.client() as client:
        tried = client.post(
            "/api/v1/knowledge/external/source/test",
            json={
                "connection": form,
                "source": {"name": MILVUS_COLLECTION, "config": config},
                "query": "dock master",
                "count": 1,
            },
        )

    assert tried.status_code == 400, tried.text
    assert "Vector field is required" in tried.text
    assert searches_of(milvus_service, MILVUS_COLLECTION) == []


def test_a_milvus_source_is_searched_on_the_columns_it_names(admin, milvus_service):
    rows = [
        {"id": "a", "embedding": EMBEDDING, "body": {"text": "Berth 9 is free."}, "tags": {"n": 1}},
        {
            "id": "b",
            "embedding": [0.3, -0.2, 0.1],
            "body": {"text": "Berth 4 is full."},
            "tags": {},
        },
    ]
    config = {
        "content_field": "body.text",
        "vector_field": "embedding",
        "metadata_field": "tags",
        "document_id_field": "id",
    }
    form = serve_milvus(milvus_service, "berths", rows)
    with admin.client() as client, external_connection(client, form) as connection:
        tried = client.post(
            f"{CONNECTIONS}/{connection}/retrieve-test",
            json={
                "query": "which berth?",
                "count": 1,
                "source": {"name": "berths", "config": config},
            },
        )

    assert tried.status_code == 200, tried.text
    found = tried.json()
    assert found["documents"] == ["Berth 9 is free."]
    assert found["metadatas"][0]["n"] == 1
    [(_, vector_field, _, output_fields)] = searches_of(milvus_service, "berths")
    assert vector_field == "embedding"
    assert set(output_fields) == {"body", "tags", "id"}


def _each_search_answering(listener, collection: str, answers: list[list[dict]]) -> None:
    """Answer the collection's searches with `answers` in turn, one list of points per search."""
    remaining = list(answers)
    lock = threading.Lock()

    def query(request: ReceivedRequest) -> Answer:
        with lock:
            points = remaining.pop(0) if remaining else []
        nearest = points[: request.json().get("limit", 10)]
        return json_answer({"result": {"points": nearest}, "status": "ok", "time": 0.001})

    listener.route("POST", f"/collections/{collection}/points/query", query)


@pytest.mark.regression
@pytest.mark.usefixtures("file_context_on")
def test_every_generated_query_adds_its_best_points_to_the_chat(
    admin, listener, upstream, connection_id, preserve
):
    """Fix 35d946f27 (PR open-webui/open-webui#33704, issue #33184): with Retrieval Query
    Generation on, each generated query searched the collection, but only the first search's
    points reached the model."""
    # each search fills the whole count (top k, 10 by default) on its own
    gate_points = [point(100 + rank, f"Gate fact {rank}.", 0.9 - rank / 100) for rank in range(12)]
    visitor_points = [
        point(200 + rank, f"Visitor fact {rank}.", 0.9 - rank / 100) for rank in range(12)
    ]
    _each_search_answering(listener, COLLECTION, [gate_points, visitor_points])
    preserve("tasks")
    with admin.client() as client:
        current = client.get("/api/v1/system_model/config").json()
        switched = client.post(
            "/api/v1/system_model/config/update",
            json={**current, "ENABLE_RETRIEVAL_QUERY_GENERATION": True},
        )
        assert switched.status_code == 200, switched.text

    question = f"how do I get through the harbour gate as a visitor? {uuid.uuid4().hex[:8]}"

    def generating_queries(body: dict) -> bool:
        task = str(body["messages"][-1].get("content"))
        return "<chat_history>" in task and question in task

    def chatting(body: dict) -> bool:
        return reply.answering(question)(body) and not generating_queries(body)

    upstream.queue(
        reply.text('{"queries": ["harbour gate", "visitor sign in"]}', match=generating_queries),
        reply.text("Sign in, then use the gate.", match=chatting),
    )
    with admin.client() as client, external_knowledge_base(client, connection_id, COLLECTION) as kb:
        _, answer = ask(
            client, question, files=[{"type": "collection", "id": kb, "name": "Team vectors"}]
        )

    assert answer["content"] == "Sign in, then use the gate.", answer
    assert len(queries_to(listener, COLLECTION)) == 2, "each generated query is one search"
    [chat_request] = [body for body in upstream.chat_requests() if chatting(body)]
    sent = json.dumps(chat_request["messages"])
    tops = {"Gate fact 0.", "Visitor fact 0."}
    missing = sorted(top for top in tops if top not in sent)
    assert not missing, (
        f"the best point of a generated query's search never reached the model: {missing}; only "
        "the first search's points were kept (#33184)"
    )


def _serve_reranker(listener, path: str, scores_by_text: dict[str, float]) -> None:
    """Answer external rerank requests on `path` using substring scores in reversed index order."""

    def rerank(request: ReceivedRequest) -> Answer:
        documents = request.json()["documents"]
        results = []
        for index, document in enumerate(documents):
            score = next(
                (value for marker, value in scores_by_text.items() if marker in document),
                0.0,
            )
            results.append({"index": index, "relevance_score": score})
        return json_answer({"results": list(reversed(results))})

    listener.route("POST", path, rerank)


def _save_retrieval_config(client, **changes) -> None:
    saved = client.post(RETRIEVAL_CONFIG[1], json=changes)
    assert saved.status_code == 200, f"saving retrieval config failed: {saved.text}"


@pytest.mark.usefixtures("file_context_on")
def test_external_knowledge_reranks_results_and_reloads_reranker_config_live(
    admin, listener, upstream, preserve
):
    points = [
        point(21, "Old harbour rules are archived.", 0.95, source="archive.md"),
        point(22, "Night watch starts at 21:00.", 0.85, source="watch.md"),
        point(23, "The harbour gate code is 8824.", 0.75, source="gate-code.md"),
    ]
    form = serve_qdrant(listener, COLLECTION, points)
    _serve_reranker(listener, "/rerank-v1", {"8824": 0.94, "Night watch": 0.65, "archived": 0.12})
    _serve_reranker(listener, "/rerank-v2", {"archived": 0.97, "Night watch": 0.15, "8824": 0.10})
    preserve(RETRIEVAL_CONFIG)

    with admin.client() as client, external_connection(client, form) as conn_id:
        _save_retrieval_config(
            client,
            ENABLE_RAG_HYBRID_SEARCH=True,
            RAG_RERANKING_ENGINE="external",
            RAG_RERANKING_MODEL="reranker-v1",
            RAG_EXTERNAL_RERANKER_URL=f"{listener.base_url}/rerank-v1",
            RAG_EXTERNAL_RERANKER_API_KEY="rerank-key-v1",
            TOP_K_RERANKER=2,
            RELEVANCE_THRESHOLD=0.5,
            RAG_FULL_CONTEXT=False,
        )

        # without rerank enabled on the connection, Qdrant's original order stays untouched
        plain = client.post(
            f"{CONNECTIONS}/{conn_id}/retrieve-test",
            json={
                "query": "harbour gate code",
                "count": 3,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
            },
        )
        assert plain.status_code == 200, plain.text
        assert plain.json()["documents"] == [
            "Old harbour rules are archived.",
            "Night watch starts at 21:00.",
            "The harbour gate code is 8824.",
        ]
        assert listener.requests_to("/rerank-v1") == [], (
            "external reranker was called when connection reranking was off"
        )

        enabled = client.patch(
            f"{CONNECTIONS}/{conn_id}",
            json={**form, "config": {"rerank": True}},
        )
        assert enabled.status_code == 200, enabled.text
        saved_connection = client.get(f"{CONNECTIONS}/{conn_id}")
        assert saved_connection.status_code == 200, saved_connection.text
        assert saved_connection.json()["config"]["rerank"] is True, saved_connection.json()

        # retrieve-test reranks the external results and drops chunks below the threshold
        reranked = client.post(
            f"{CONNECTIONS}/{conn_id}/retrieve-test",
            json={
                "query": "harbour gate code",
                "count": 3,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
            },
        )
        assert reranked.status_code == 200, reranked.text
        found = reranked.json()
        assert found["documents"] == [
            "The harbour gate code is 8824.",
            "Night watch starts at 21:00.",
        ], found
        assert found["distances"] == [0.94, 0.65], found

        v1_requests = listener.requests_to("/rerank-v1")
        assert len(v1_requests) == 1, f"expected one rerank-v1 call: {v1_requests}"
        assert v1_requests[0].headers.get("Authorization") == "Bearer rerank-key-v1"
        v1_body = v1_requests[0].json()
        assert (v1_body["model"], v1_body["query"]) == ("reranker-v1", "harbour gate code")
        assert set(v1_body["documents"]) == {
            "Old harbour rules are archived.",
            "Night watch starts at 21:00.",
            "The harbour gate code is 8824.",
        }

        with external_knowledge_base(client, conn_id, COLLECTION) as kb:
            question_v1 = f"what is the harbour gate code? {uuid.uuid4().hex[:8]}"
            upstream.queue(reply.text("The code is 8824.", match=reply.answering(question_v1)))
            _, answer_v1 = ask(
                client,
                question_v1,
                files=[{"type": "collection", "id": kb, "name": "Team vectors"}],
            )

            assert answer_v1["content"] == "The code is 8824.", answer_v1
            assert len(listener.requests_to("/rerank-v1")) == 2, (
                "chat with external knowledge did not call the external reranker"
            )
            [chat_v1] = [
                body for body in upstream.chat_requests() if reply.answering(question_v1)(body)
            ]
            sent_v1 = json.dumps(chat_v1["messages"])
            assert "The harbour gate code is 8824." in sent_v1
            assert "Night watch starts at 21:00." in sent_v1
            assert "Old harbour rules are archived." not in sent_v1, (
                "chunk below relevance threshold reached the model"
            )
            assert sent_v1.index("The harbour gate code is 8824.") < sent_v1.index(
                "Night watch starts at 21:00."
            ), "chat context was not ordered by reranker score"
            cited_v1 = [entry for source in answer_v1["sources"] for entry in source["metadata"]]
            assert [entry["source"] for entry in cited_v1] == ["gate-code.md", "watch.md"], cited_v1
            assert not [entry for entry in cited_v1 if entry.get("file_id")], cited_v1

            # updating reranker settings takes effect on the next query with no restart
            v1_count_before_reload = len(listener.requests_to("/rerank-v1"))
            _save_retrieval_config(
                client,
                RAG_RERANKING_MODEL="reranker-v2",
                RAG_EXTERNAL_RERANKER_URL=f"{listener.base_url}/rerank-v2",
                RAG_EXTERNAL_RERANKER_API_KEY="rerank-key-v2",
                TOP_K_RERANKER=1,
                RELEVANCE_THRESHOLD=0.5,
            )

            reloaded = client.post(
                f"{CONNECTIONS}/{conn_id}/retrieve-test",
                json={
                    "query": "archived harbour rules",
                    "count": 3,
                    "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
                },
            )
            assert reloaded.status_code == 200, reloaded.text
            assert reloaded.json()["documents"] == ["Old harbour rules are archived."], (
                reloaded.json()
            )
            assert reloaded.json()["distances"] == [0.97], reloaded.json()
            assert len(listener.requests_to("/rerank-v1")) == v1_count_before_reload, (
                "old reranker URL was still called after live config update"
            )
            v2_requests = listener.requests_to("/rerank-v2")
            assert len(v2_requests) == 1, f"new reranker URL was not called: {v2_requests}"
            assert v2_requests[0].headers.get("Authorization") == "Bearer rerank-key-v2"
            assert v2_requests[0].json()["model"] == "reranker-v2"

            question_v2 = f"what do the archived harbour rules say? {uuid.uuid4().hex[:8]}"
            upstream.queue(reply.text("They are archived.", match=reply.answering(question_v2)))
            _, answer_v2 = ask(
                client,
                question_v2,
                files=[{"type": "collection", "id": kb, "name": "Team vectors"}],
            )

            assert answer_v2["content"] == "They are archived.", answer_v2
            assert len(listener.requests_to("/rerank-v1")) == v1_count_before_reload
            assert len(listener.requests_to("/rerank-v2")) == 2
            [chat_v2] = [
                body for body in upstream.chat_requests() if reply.answering(question_v2)(body)
            ]
            sent_v2 = json.dumps(chat_v2["messages"])
            assert "Old harbour rules are archived." in sent_v2
            assert "The harbour gate code is 8824." not in sent_v2
            cited_v2 = [entry for source in answer_v2["sources"] for entry in source["metadata"]]
            assert [entry["source"] for entry in cited_v2] == ["archive.md"], cited_v2
            assert not [entry for entry in cited_v2 if entry.get("file_id")], cited_v2

            # disabling hybrid search takes effect live so the external reranker is not called
            v2_count_before_off = len(listener.requests_to("/rerank-v2"))
            _save_retrieval_config(client, ENABLE_RAG_HYBRID_SEARCH=False)
            after_off = client.post(
                f"{CONNECTIONS}/{conn_id}/retrieve-test",
                json={
                    "query": "harbour gate code",
                    "count": 3,
                    "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
                },
            )
            assert after_off.status_code == 200, after_off.text
            assert len(listener.requests_to("/rerank-v2")) == v2_count_before_off, (
                "external reranker was still called after disabling hybrid search"
            )


def _serve_decisions_reranker(listener, path: str, scores_by_text: dict[str, float]) -> None:
    """Answer Decisions API rerank requests on `path` using substring scores."""

    def score_text(text: str) -> float:
        return next(
            (value for marker, value in scores_by_text.items() if marker in text),
            0.0,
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


@pytest.mark.usefixtures("file_context_on")
def test_external_knowledge_reranks_results_with_decisions_api(admin, listener, upstream, preserve):
    points = [
        point(31, "Old harbour rules are archived.", 0.95, source="archive.md"),
        point(32, "Night watch starts at 21:00.", 0.85, source="watch.md"),
        point(33, "The harbour gate code is 8824.", 0.75, source="gate-code.md"),
    ]
    form = serve_qdrant(listener, COLLECTION, points)
    _serve_decisions_reranker(
        listener, "/decisions-v1/decisions", {"8824": 0.94, "Night watch": 0.65, "archived": 0.12}
    )
    _serve_decisions_reranker(
        listener, "/decisions-v2/decisions", {"archived": 0.97, "Night watch": 0.15, "8824": 0.10}
    )
    preserve(RETRIEVAL_CONFIG)

    with admin.client() as client, external_connection(client, form) as conn_id:
        enabled = client.patch(
            f"{CONNECTIONS}/{conn_id}",
            json={**form, "config": {"rerank": True}},
        )
        assert enabled.status_code == 200, enabled.text

        _save_retrieval_config(
            client,
            ENABLE_RAG_HYBRID_SEARCH=True,
            RAG_RERANKING_ENGINE="decisions",
            RAG_RERANKING_MODEL="judge-v1",
            RAG_EXTERNAL_RERANKER_URL=f"{listener.base_url}/decisions-v1/",
            RAG_EXTERNAL_RERANKER_API_KEY="decisions-key-v1",
            RAG_EXTERNAL_RERANKER_TIMEOUT="10",
            TOP_K_RERANKER=2,
            RELEVANCE_THRESHOLD=0.5,
            RAG_FULL_CONTEXT=False,
        )

        reranked = client.post(
            f"{CONNECTIONS}/{conn_id}/retrieve-test",
            json={
                "query": "harbour gate code",
                "count": 3,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
            },
        )
        assert reranked.status_code == 200, reranked.text
        found = reranked.json()
        assert found["documents"] == [
            "The harbour gate code is 8824.",
            "Night watch starts at 21:00.",
        ], found
        assert found["distances"] == [0.94, 0.65], found

        v1_requests = listener.requests_to("/decisions-v1/decisions")
        assert len(v1_requests) == 1, f"expected one Decisions v1 call: {v1_requests}"
        assert v1_requests[0].headers.get("Authorization") == "Bearer decisions-key-v1"
        v1_body = v1_requests[0].json()
        assert v1_body["model"] == "judge-v1"
        v1_input = json.loads(v1_body["input"])
        assert v1_input["query"] == "harbour gate code"
        assert set(v1_input["passages"].values()) == {
            "Old harbour rules are archived.",
            "Night watch starts at 21:00.",
            "The harbour gate code is 8824.",
        }
        assert len(v1_body["questions"]) == 1
        [v1_question] = v1_body["questions"]
        assert (v1_question["type"], v1_question["name"]) == ("choice", "best")
        assert [choice["value"] for choice in v1_question["choices"]] == list(v1_input["passages"])

        with external_knowledge_base(client, conn_id, COLLECTION) as kb:
            question_v1 = f"what is the harbour gate code? {uuid.uuid4().hex[:8]}"
            upstream.queue(reply.text("The code is 8824.", match=reply.answering(question_v1)))
            _, answer_v1 = ask(
                client,
                question_v1,
                files=[{"type": "collection", "id": kb, "name": "Team vectors"}],
            )

            assert answer_v1["content"] == "The code is 8824.", answer_v1
            assert len(listener.requests_to("/decisions-v1/decisions")) == 2, (
                "chat with external knowledge did not call the Decisions reranker"
            )
            [chat_v1] = [
                body for body in upstream.chat_requests() if reply.answering(question_v1)(body)
            ]
            sent_v1 = json.dumps(chat_v1["messages"])
            assert "The harbour gate code is 8824." in sent_v1
            assert "Night watch starts at 21:00." in sent_v1
            assert "Old harbour rules are archived." not in sent_v1, (
                "chunk below relevance threshold reached the model"
            )
            assert sent_v1.index("The harbour gate code is 8824.") < sent_v1.index(
                "Night watch starts at 21:00."
            ), "chat context was not ordered by Decisions score"
            cited_v1 = [entry for source in answer_v1["sources"] for entry in source["metadata"]]
            assert [entry["source"] for entry in cited_v1] == ["gate-code.md", "watch.md"], cited_v1
            assert not [entry for entry in cited_v1 if entry.get("file_id")], cited_v1

            # live reload to a second Decisions endpoint with an empty API key
            v1_count = len(listener.requests_to("/decisions-v1/decisions"))
            _save_retrieval_config(
                client,
                RAG_RERANKING_MODEL="judge-v2",
                RAG_EXTERNAL_RERANKER_URL=f"{listener.base_url}/decisions-v2",
                RAG_EXTERNAL_RERANKER_API_KEY="",
                TOP_K_RERANKER=1,
                RELEVANCE_THRESHOLD=0.5,
            )

            reloaded = client.post(
                f"{CONNECTIONS}/{conn_id}/retrieve-test",
                json={
                    "query": "archived harbour rules",
                    "count": 3,
                    "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
                },
            )
            assert reloaded.status_code == 200, reloaded.text
            assert reloaded.json()["documents"] == ["Old harbour rules are archived."], (
                reloaded.json()
            )
            assert reloaded.json()["distances"] == [0.97], reloaded.json()
            assert len(listener.requests_to("/decisions-v1/decisions")) == v1_count, (
                "old Decisions URL was still called after live config update"
            )
            v2_requests = listener.requests_to("/decisions-v2/decisions")
            assert len(v2_requests) == 1, f"new Decisions URL was not called: {v2_requests}"
            assert "authorization" not in {name.lower() for name in v2_requests[0].headers}, (
                f"Authorization header was sent with an empty API key: {v2_requests[0].headers}"
            )
            assert v2_requests[0].json()["model"] == "judge-v2"

            # disabling hybrid search takes effect live so Decisions API is not called
            v2_count = len(listener.requests_to("/decisions-v2/decisions"))
            _save_retrieval_config(client, ENABLE_RAG_HYBRID_SEARCH=False)
            after_off = client.post(
                f"{CONNECTIONS}/{conn_id}/retrieve-test",
                json={
                    "query": "harbour gate code",
                    "count": 3,
                    "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
                },
            )
            assert after_off.status_code == 200, after_off.text
            assert len(listener.requests_to("/decisions-v2/decisions")) == v2_count, (
                "Decisions reranker was still called after disabling hybrid search"
            )


@pytest.mark.slow
def test_decisions_reranker_is_allowed_and_runs_in_slim_mode(instance_with, listener, preserve):
    slim = instance_with({"USE_SLIM_DOCKER": "true"})
    preserve(RETRIEVAL_CONFIG, on=slim)
    points = [
        point(41, "Old harbour rules are archived.", 0.95, source="archive.md"),
        point(42, "The harbour gate code is 8824.", 0.75, source="gate-code.md"),
    ]
    form = serve_qdrant(listener, COLLECTION, points)
    _serve_decisions_reranker(
        listener, "/slim-decisions/decisions", {"8824": 0.96, "archived": 0.11}
    )

    with admin_of(slim).client() as client, external_connection(client, form) as conn_id:
        refused_local = client.post(
            RETRIEVAL_CONFIG[1],
            json={
                "ENABLE_RAG_HYBRID_SEARCH": True,
                "RAG_RERANKING_ENGINE": "",
                "RAG_RERANKING_MODEL": "BAAI/bge-reranker-v2-m3",
            },
        )
        assert refused_local.status_code == 400, (
            f"slim mode accepted a local SentenceTransformers reranker: "
            f"{refused_local.status_code} {refused_local.text}"
        )

        enabled = client.patch(
            f"{CONNECTIONS}/{conn_id}",
            json={**form, "config": {"rerank": True}},
        )
        assert enabled.status_code == 200, enabled.text

        _save_retrieval_config(
            client,
            ENABLE_RAG_HYBRID_SEARCH=True,
            RAG_RERANKING_ENGINE="decisions",
            RAG_RERANKING_MODEL="judge-slim",
            RAG_EXTERNAL_RERANKER_URL=f"{listener.base_url}/slim-decisions",
            RAG_EXTERNAL_RERANKER_API_KEY="sk-slim",
            TOP_K_RERANKER=1,
            RELEVANCE_THRESHOLD=0.5,
        )

        reranked = client.post(
            f"{CONNECTIONS}/{conn_id}/retrieve-test",
            json={
                "query": "harbour gate code",
                "count": 2,
                "source": {"name": COLLECTION, "config": SOURCE_CONFIG},
            },
        )
        assert reranked.status_code == 200, reranked.text
        found = reranked.json()
        assert found["documents"] == ["The harbour gate code is 8824."], found
        assert found["distances"] == [0.96], found
        asked = listener.requests_to("/slim-decisions/decisions")
        assert len(asked) == 1 and asked[0].json()["model"] == "judge-slim", asked
