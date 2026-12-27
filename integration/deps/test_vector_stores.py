"""Dependency smoke: the vector stores, through knowledge bases, memories and upkeep.

Chroma is the default vector store. Without `CHROMA_HTTP_HOST` Open WebUI opens chromadb's
`PersistentClient` in its data directory; with it, an `HttpClient` to a Chroma server, here the
one the chromadb package ships (`harness.chroma_server`). Each test runs on both. A knowledge
base fills its collection with `add` through `create_batches`, refuses content it already holds
by reading the collection with a `where` filter on the content hash, forgets a removed file with
a filtered `delete` and drops the collection with `delete_collection`. `/query/doc` searches with
`query`, cutting to `k` and turning Chroma's cosine distance (0 best, 2 worst) into a score from
0 to 1. Memories are written with `upsert`, so an edit replaces the stored vector. The embeddings
follow keywords (`harness.keyword_embeddings`), so the nearest chunk is known in advance.
A server that asks for credentials gets them through chromadb's `Settings` auth provider, and
`CHROMA_HTTP_HEADERS` on every request, which a proxy in front of the server records.

With `VECTOR_DB=pgvector` on a Postgres app database the same tests run on pgvector: its
SQLAlchemy `Vector` column holds the chunks, written and read through the app's synchronous
psycopg2 session, and a search orders them by `cosine_distance` (pgvector's `<=>`) while the rest
of the app talks to the same database through psycopg. The embedded Postgres (`pgserver`) ships
the vector extension. A second instance booted on that database reflects the existing column
back through pgvector and still answers from it.

With `VECTOR_DB=opensearch` they run once more through opensearch-py against a local stand-in
of an OpenSearch cluster (`harness.opensearch_server`): an index per collection created on first
write, `helpers.bulk` to index, upsert and delete, `search` with a cosine `script_score` and with
`size` for the hash lookup, `delete_by_query` for a removed file and `indices.delete` for a
deleted knowledge base, every request signed with the configured user. A reset lists the
indices by pattern and deletes each.

With `VECTOR_DB=pinecone` they run through the pinecone package's gRPC client against local
stand-ins (`harness.pinecone_server`): the first boot finds no index in `list_indexes` and creates
one serverless with the configured dimension, metric, cloud and region, `describe_index` names the
index host, reached over gRPC and TLS, and chunks are upserted with the collection name in their
metadata, queried with a metadata filter and deleted by filter or id, every call carrying the API
key. A reset deletes every vector.

With `VECTOR_DB=milvus` the same knowledge and memory tests run through pymilvus's
`MilvusClient` against a local gRPC stand-in (`harness.milvus_server`), with a collection per
knowledge base and with the shared collections of multitenancy mode: `create_schema` and
`prepare_index_params` build the collection (a VARCHAR primary id, the vector at the embedding's
dimension, the text with its BM25 sparse vector on a 2.5+ server since PR #31645, JSON metadata,
the HNSW index the admin configured), `insert`, `upsert`, `search`, `query_iterator` for
filtered reads, `delete` by id and by filter, `drop_collection` and `list_collections` on a
reset, and the token and database name travel with every call.

With `VECTOR_DB=qdrant` they go through qdrant-client to a local Qdrant (`harness.qdrant_server`),
once with a collection per knowledge base, once in the default multitenancy mode (one shared
collection, points told apart by a tenant filter) and once in that mode over gRPC:
`create_collection` and `create_payload_index` on first write, `upload_points` and `upsert`,
`scroll` with a filter for the hash lookup, `query_points` whose cosine score (-1 to 1) becomes a
score from 0 to 1, `delete` by filter or ids, `delete_collection`, and `get_collections` when the
admin resets the store.

With `VECTOR_DB=s3vector` the same features go through boto3's `s3vectors` client to a local
fake (`harness.s3_vectors`): `create_index` on first write, `put_vectors`, `query_vectors`,
`list_vectors` for filtered reads, `delete_vectors` and `delete_index`, and `list_indexes` when
the admin resets the vector store.

Discriminates: passes on dev ef67cc3fa; in a backend copy whose Chroma search passes the raw
distance on as the score the ranking test fails, a hash lookup that never matches accepts the
copy, a skipped filtered delete keeps the removed file's chunk, a `delete_collection` that does
nothing keeps the collection and `upsert` swapped for `add` keeps the memory's first text, each on
both stores; leaving out the auth provider and the headers fails the credentials test. In a copy
whose S3 Vectors client skips `put_vectors` on insert the three knowledge tests fail, skipping it
on upsert fails the memory test and a reset that lists no index fails the reset test. On dev
ef67cc3fa, ranking by `l2_distance` in place of `cosine_distance` fails the pgvector ranking case
and a Pinecone score passed on as it comes fails the Pinecone one; an OpenSearch upsert that never
sends its bulk fails its memory case and a skipped `delete_by_query` its removed-file case. With
`vector` dropped from SQLAlchemy's reflected Postgres types the restarted instance no longer
boots; an OpenSearch client without `http_auth` or a reset that lists no index fails the
OpenSearch test, and an index created in another region fails the Pinecone test.
On ef67cc3fa, a Milvus store passing raw scores, dropping no collection and building HNSW without
`M` fails the ranking, deleted-base and settings tests; one without the filtered delete, the
filtered read, the reset listing and the token fails the removed-file, duplicate, reset and
settings tests; in the shared collections, no delete, no filtered read and no reset fail the
removed-file, deleted-base, memory, duplicate and reset tests. Twin of unit/deps/test_pymilvus.py.
Where Qdrant's score is passed on raw, the hash lookup filters on a key no chunk has, a filtered
delete returns early, point ids are fresh on every write, `delete_collection` does nothing and
the reset lists no collection, each Qdrant test fails in all three modes; ignoring
`QDRANT_PREFER_GRPC` fails the gRPC check of the ranking test.
Fix 5a760fc7ce (#37095) normalized cosine scores in `milvus-multitenant` to 0 to 1 (matching
standard Milvus) and converted `PINECONE_METRIC=euclidean` distances to `(0, 1]` so exact matches
rank first when merging queries. Both pass on dev 329d62a727 and fail on 5a760fc7ce~1
(`milvus-multitenant` scores an orthogonal chunk 0.0 instead of 0.5, and Euclidean Pinecone returns
raw distances 0.0 and 2.0 so collection queries rank the farthest chunk first).
"""

from __future__ import annotations

import base64

import httpx
import pytest

from harness import backends
from harness.actors import Actor, admin_of, create_user
from harness.chroma_server import (
    chroma_env,
    collection_names,
    recording_proxy,
    serving_chroma,
)
from harness.instance import LaunchedInstance
from harness.keyword_embeddings import keyword_embedding_env, serve_keyword_embeddings
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.listener import listening
from harness.opensearch_server import PASSWORD, USERNAME, opensearch_env, serving_opensearch
from harness.pinecone_server import API_KEY, INDEX_NAME, REGION, pinecone_env, serving_pinecone
from harness.qdrant_server import FakeQdrant, qdrant_env, serving_qdrant
from harness.s3_vectors import s3_vectors_env, serving_s3_vectors

pytestmark = [pytest.mark.depcheck, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

VECTOR_BUCKET = "owui-vectors"
KEYWORDS = ["lighthouse", "ferry", "tides", "keeper"]
LIGHTHOUSE = "The lighthouse stands on the northern breakwater."
FERRY = "The ferry leaves the harbour every hour."
TIDES = "The tides turn twice a day at the harbour mouth."


@pytest.fixture(scope="module")
def embeddings():
    with listening() as service:
        serve_keyword_embeddings(service, KEYWORDS)
        yield service


@pytest.fixture(scope="module")
def chroma_server():
    with serving_chroma() as base_url:
        yield base_url


@pytest.fixture(scope="module")
def pgvector_database():
    pytest.importorskip("pgserver", reason="pgvector runs on the embedded Postgres (pgserver)")
    with backends.postgres_database() as url:
        yield url


def pgvector_env(database_url: str) -> dict[str, str]:
    return {"DATABASE_URL": database_url, "VECTOR_DB": "pgvector"}


@pytest.fixture(scope="module")
def opensearch():
    with serving_opensearch() as fake:
        yield fake


@pytest.fixture(scope="module")
def pinecone():
    with serving_pinecone() as fake:
        yield fake


@pytest.fixture(scope="module")
def pinecone_euclidean():
    with serving_pinecone() as fake:
        yield fake


@pytest.fixture(scope="module")
def on_pinecone_env(pinecone, tmp_path_factory) -> dict[str, str]:
    directory = tmp_path_factory.mktemp("pinecone-trust")
    return pinecone_env(pinecone, directory, dimension=len(KEYWORDS) + 1)


@pytest.fixture(scope="module")
def milvus():
    pytest.importorskip("pymilvus", reason="pymilvus not installed in this env")
    from harness.milvus_server import serving_milvus

    with serving_milvus() as fake:
        yield fake


def _milvus_env(fake, multitenancy: bool) -> dict[str, str]:
    from harness.milvus_server import milvus_env

    return milvus_env(fake, multitenancy=multitenancy)


def _milvus_rows_of(fake, knowledge_id: str) -> list[dict]:
    """The rows Milvus keeps for a knowledge base, in its own collection or a shared one."""
    suffix = knowledge_id.replace("-", "_")
    return [
        row
        for name, collection in fake.collections.items()
        for row in collection.rows.values()
        if name.endswith(suffix) or row.get("resource_id") == knowledge_id
    ]


@pytest.fixture(scope="module")
def qdrant():
    with serving_qdrant() as fake:
        yield fake


QDRANT_MODES = {
    "qdrant": {"multitenancy": False},
    "qdrant-multitenancy": {"multitenancy": True},
    "qdrant-grpc": {"multitenancy": True, "grpc": True},
}


def _qdrant_holds(fake: FakeQdrant, knowledge_id: str) -> bool:
    """Whether Qdrant keeps a collection or a tenant's point for the knowledge base."""
    with fake.lock:
        return any(
            knowledge_id in name
            or any(point["payload"].get("tenant_id") == knowledge_id for point in points.values())
            for name, points in fake.collections.items()
        )


@pytest.fixture(
    params=[
        "embedded",
        "server",
        "pgvector",
        "opensearch",
        "pinecone",
        "milvus",
        "milvus-multitenant",
        "qdrant",
        "qdrant-multitenancy",
        "qdrant-grpc",
    ]
)
def store(request, instance_with, embeddings) -> tuple[str, LaunchedInstance]:
    """(which store, an instance embedding by keyword and keeping its vectors there)."""
    env = keyword_embedding_env(embeddings)
    if request.param == "server":
        env.update(chroma_env(request.getfixturevalue("chroma_server")))
    if request.param == "pgvector":
        env.update(pgvector_env(request.getfixturevalue("pgvector_database")))
    if request.param == "opensearch":
        env.update(opensearch_env(request.getfixturevalue("opensearch")))
    if request.param == "pinecone":
        env.update(request.getfixturevalue("on_pinecone_env"))
    if request.param.startswith("milvus"):
        fake = request.getfixturevalue("milvus")
        env.update(_milvus_env(fake, multitenancy=request.param == "milvus-multitenant"))
    if request.param.startswith("qdrant"):
        env.update(qdrant_env(request.getfixturevalue("qdrant"), **QDRANT_MODES[request.param]))
    return request.param, instance_with(env)


def _query(client: httpx.Client, collection_name: str, query: str, k: int = 10) -> dict:
    answered = client.post(
        "/api/v1/retrieval/query/doc",
        json={"collection_name": collection_name, "query": query, "k": k},
    )
    assert answered.status_code == 200, answered.text
    return answered.json()


def _documents(client: httpx.Client, collection_name: str, query: str) -> list[str]:
    return [text.strip() for text in _query(client, collection_name, query)["documents"][0]]


def test_a_query_ranks_the_nearest_chunk_first_and_scores_it_near_one(store, request):
    which, instance = store
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        for name, text in (
            ("ferry.txt", FERRY),
            ("lighthouse.txt", LIGHTHOUSE),
            ("tides.txt", TIDES),
        ):
            add_text_file(client, knowledge_id, name, text)

        found = _query(client, knowledge_id, "Where is the lighthouse?", k=2)

    [documents], [scores] = found["documents"], found["distances"]
    assert len(documents) == 2, documents
    assert documents[0].strip() == LIGHTHOUSE
    assert scores[0] == pytest.approx(1.0, abs=1e-3)
    # a chunk sharing no keyword sits at a right angle, giving distance 1 and score one half
    assert scores[1] == pytest.approx(0.5, abs=0.01), scores
    assert found["metadatas"][0][0]["name"] == "lighthouse.txt"
    if which == "qdrant-grpc":
        assert request.getfixturevalue("qdrant").grpc_calls, "the instance never spoke gRPC"


def test_the_same_content_twice_in_a_knowledge_base_is_refused(store):
    _, instance = store
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        again = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": ("ferry-copy.txt", FERRY.encode(), "text/plain")},
        )
        refused = client.post(
            f"/api/v1/knowledge/{knowledge_id}/file/add", json={"file_id": again.json()["id"]}
        )

    assert refused.status_code == 400, refused.text
    assert "Duplicate content" in refused.text


def test_a_file_removed_from_a_knowledge_base_is_no_longer_found(store):
    _, instance = store
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        tides_id = add_text_file(client, knowledge_id, "tides.txt", TIDES)
        assert TIDES in _documents(client, knowledge_id, "tides")

        removed = client.post(
            f"/api/v1/knowledge/{knowledge_id}/file/remove", json={"file_id": tides_id}
        )
        assert removed.status_code == 200, removed.text

        assert _documents(client, knowledge_id, "tides") == [FERRY]


def test_a_deleted_knowledge_base_takes_its_collection_along(store, request):
    which, instance = store
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        if which == "server":
            assert knowledge_id in collection_names(request.getfixturevalue("chroma_server"))
        if which.startswith("qdrant"):
            assert _qdrant_holds(request.getfixturevalue("qdrant"), knowledge_id)

        deleted = client.delete(f"/api/v1/knowledge/{knowledge_id}/delete")
        assert deleted.status_code == 200, deleted.text
        gone = client.post(
            "/api/v1/retrieval/query/doc",
            json={"collection_name": knowledge_id, "query": "ferry"},
        )

    # Milvus and Qdrant refuse a search of a collection they no longer have; the others find
    # nothing in it
    assert gone.status_code == (400 if which in ("milvus", "qdrant") else 200), gone.text
    documents = (gone.json() or {}).get("documents") or []
    assert not any(documents), "the deleted knowledge base still answers"
    if which == "server":
        assert knowledge_id not in collection_names(request.getfixturevalue("chroma_server"))
    if which == "opensearch":
        assert f"open_webui_{knowledge_id}" not in request.getfixturevalue("opensearch").indices
    if which.startswith("milvus"):
        assert _milvus_rows_of(request.getfixturevalue("milvus"), knowledge_id) == []
    if which.startswith("qdrant"):
        assert not _qdrant_holds(request.getfixturevalue("qdrant"), knowledge_id)


def _remember(client: httpx.Client, content: str) -> str:
    added = client.post("/api/v1/memories/add", json={"content": content})
    assert added.status_code == 200, added.text
    return added.json()["id"]


def _recalled(client: httpx.Client, query: str) -> list[str]:
    found = client.post("/api/v1/memories/query", json={"content": query, "k": 5})
    assert found.status_code == 200, found.text
    return found.json()["documents"][0]


def test_an_edited_memory_replaces_its_stored_text(store):
    _, instance = store
    account: Actor = create_user(instance)
    with account.client() as client:
        memory_id = _remember(client, "The keeper rows out at dawn.")
        _remember(client, "The ferry is painted red.")

        edited = client.post(
            f"/api/v1/memories/{memory_id}/update",
            json={"content": "The keeper watches the tides."},
        )
        assert edited.status_code == 200, edited.text
        recalled = _recalled(client, "keeper")

        deleted = client.delete(f"/api/v1/memories/{memory_id}")
        assert deleted.status_code == 200, deleted.text
        after_delete = _recalled(client, "keeper")

    assert len(recalled) == 2, recalled
    assert "The keeper watches the tides." in recalled[0]
    assert not any("rows out at dawn" in text for text in recalled)
    assert len(after_delete) == 1 and "ferry" in after_delete[0]


def test_a_restarted_instance_finds_what_pgvector_holds(
    instance_with, embeddings, pgvector_database
):
    env = {**keyword_embedding_env(embeddings), **pgvector_env(pgvector_database)}
    first = instance_with(env)
    with admin_of(first).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "lighthouse.txt", LIGHTHOUSE)

        # a second boot reflects the existing vector column before it serves
        restarted = instance_with({**env, "WEBUI_NAME": "Restarted"})
        with admin_of(restarted).client() as again:
            found = _documents(again, knowledge_id, "lighthouse")

    assert found == [LIGHTHOUSE]


def test_opensearch_gets_the_configured_user_and_a_reset_drops_every_index(
    instance_with, embeddings, opensearch
):
    instance = instance_with({**keyword_embedding_env(embeddings), **opensearch_env(opensearch)})
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert f"open_webui_{knowledge_id}" in opensearch.indices

        reset = client.post("/api/v1/retrieval/reset/db")

    assert reset.status_code == 200, reset.text
    assert not [name for name in opensearch.indices if name.startswith("open_webui_")]
    basic = "Basic " + base64.b64encode(f"{USERNAME}:{PASSWORD}".encode()).decode()
    assert opensearch.authorizations
    assert set(opensearch.authorizations) == {basic}


def test_pinecone_gets_its_index_created_signed_calls_and_a_reset(
    instance_with, embeddings, pinecone, on_pinecone_env
):
    instance = instance_with({**keyword_embedding_env(embeddings), **on_pinecone_env})
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        collections = {metadata["collection_name"] for _, metadata in pinecone.vectors.values()}
        assert f"open-webui_{knowledge_id}" in collections

        reset = client.post("/api/v1/retrieval/reset/db")

    assert reset.status_code == 200, reset.text
    assert pinecone.vectors == {}
    assert pinecone.indexes[INDEX_NAME] == {
        "dimension": len(KEYWORDS) + 1,
        "metric": "cosine",
        "cloud": "aws",
        "region": REGION,
    }
    assert pinecone.api_keys and set(pinecone.api_keys) == {API_KEY}


def test_pinecone_euclidean_ranks_exact_matches_first_and_normalizes_scores(
    instance_with, embeddings, pinecone_euclidean, tmp_path_factory
):
    env = {
        **keyword_embedding_env(embeddings),
        **pinecone_env(
            pinecone_euclidean,
            tmp_path_factory.mktemp("pinecone-euclidean"),
            dimension=len(KEYWORDS) + 1,
            metric="euclidean",
        ),
    }
    instance = instance_with(env)
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        for name, text in (
            ("ferry.txt", FERRY),
            ("lighthouse.txt", LIGHTHOUSE),
            ("tides.txt", TIDES),
        ):
            add_text_file(client, knowledge_id, name, text)

        doc_found = _query(client, knowledge_id, "Where is the lighthouse?", k=2)
        collection_answer = client.post(
            "/api/v1/retrieval/query/collection",
            json={
                "collection_names": [knowledge_id],
                "query": "Where is the lighthouse?",
                "k": 2,
            },
        )
        assert collection_answer.status_code == 200, collection_answer.text
        collection_found = collection_answer.json()

    assert pinecone_euclidean.indexes[INDEX_NAME]["metric"] == "euclidean"
    for found in (doc_found, collection_found):
        [documents], [scores] = found["documents"], found["distances"]
        assert len(documents) == 2, documents
        assert documents[0].strip() == LIGHTHOUSE, documents
        assert scores[0] == pytest.approx(1.0, abs=1e-3), scores
        assert 0.0 < scores[1] < scores[0], scores
        # squared Euclidean distance between orthogonal keyword vectors is 2, giving 1 / (1 + 2)
        assert scores[1] == pytest.approx(1.0 / 3.0, abs=0.01), scores


CHROMA_CREDENTIALS = "harbour:master-key"


@pytest.fixture(scope="module")
def chroma_proxy(chroma_server):
    with recording_proxy(chroma_server) as proxied:
        yield proxied


def test_a_chroma_server_gets_the_configured_credentials_and_headers(
    instance_with, embeddings, chroma_proxy
):
    proxy_url, seen = chroma_proxy
    instance = instance_with(
        {
            **keyword_embedding_env(embeddings),
            **chroma_env(proxy_url),
            "CHROMA_CLIENT_AUTH_PROVIDER": "chromadb.auth.basic_authn.BasicAuthClientProvider",
            "CHROMA_CLIENT_AUTH_CREDENTIALS": CHROMA_CREDENTIALS,
            "CHROMA_HTTP_HEADERS": "X-Harbour-Tenant=north",
        }
    )
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert _documents(client, knowledge_id, "ferry") == [FERRY]

    basic = "Basic " + base64.b64encode(CHROMA_CREDENTIALS.encode()).decode()
    assert seen, "the instance never reached the Chroma server"
    assert all(headers.get("authorization") == basic for headers in seen)
    assert all(headers.get("x-harbour-tenant") == "north" for headers in seen)


# ---------------------------------------------------------------- S3 Vectors through boto3


@pytest.fixture(scope="module")
def s3_vectors():
    with serving_s3_vectors() as fake:
        yield fake


@pytest.fixture
def on_s3_vectors(instance_with, embeddings, s3_vectors) -> LaunchedInstance:
    return instance_with(
        {**keyword_embedding_env(embeddings), **s3_vectors_env(s3_vectors, VECTOR_BUCKET)}
    )


def test_s3_vectors_keeps_a_knowledge_base_and_answers_its_queries(on_s3_vectors, s3_vectors):
    with admin_of(on_s3_vectors).client() as client, knowledge_base(client) as knowledge_id:
        for name, text in (
            ("ferry.txt", FERRY),
            ("lighthouse.txt", LIGHTHOUSE),
            ("tides.txt", TIDES),
        ):
            add_text_file(client, knowledge_id, name, text)
        stored = len(s3_vectors.indexes[knowledge_id])

        found = _query(client, knowledge_id, "Where is the lighthouse?", k=2)

    assert stored == 3
    [documents] = found["documents"]
    assert len(documents) == 2, documents
    assert documents[0].strip() == LIGHTHOUSE


def test_s3_vectors_refuses_the_same_content_twice(on_s3_vectors):
    with admin_of(on_s3_vectors).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        again = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": ("ferry-copy.txt", FERRY.encode(), "text/plain")},
        )
        refused = client.post(
            f"/api/v1/knowledge/{knowledge_id}/file/add", json={"file_id": again.json()["id"]}
        )

    assert refused.status_code == 400, refused.text
    assert "Duplicate content" in refused.text


def test_s3_vectors_forgets_a_removed_file_and_a_deleted_knowledge_base(on_s3_vectors, s3_vectors):
    with admin_of(on_s3_vectors).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        tides_id = add_text_file(client, knowledge_id, "tides.txt", TIDES)

        removed = client.post(
            f"/api/v1/knowledge/{knowledge_id}/file/remove", json={"file_id": tides_id}
        )
        assert removed.status_code == 200, removed.text
        assert _documents(client, knowledge_id, "tides") == [FERRY]
        assert len(s3_vectors.indexes[knowledge_id]) == 1

        deleted = client.delete(f"/api/v1/knowledge/{knowledge_id}/delete")
        assert deleted.status_code == 200, deleted.text

    assert knowledge_id not in s3_vectors.indexes


def test_s3_vectors_replaces_an_edited_memory(on_s3_vectors):
    with create_user(on_s3_vectors).client() as client:
        memory_id = _remember(client, "The keeper rows out at dawn.")
        edited = client.post(
            f"/api/v1/memories/{memory_id}/update",
            json={"content": "The keeper watches the tides."},
        )
        assert edited.status_code == 200, edited.text

        recalled = _recalled(client, "keeper")

    assert len(recalled) == 1 and "The keeper watches the tides." in recalled[0]


def test_resetting_the_vector_store_deletes_every_s3_vectors_index(on_s3_vectors, s3_vectors):
    with admin_of(on_s3_vectors).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert s3_vectors.indexes

        reset = client.post("/api/v1/retrieval/reset/db")

    assert reset.status_code == 200, reset.text
    assert s3_vectors.indexes == {}


# ---------------------------------------------------------------- Milvus settings

MILVUS_TOKEN = "harbour:master-key"
MILVUS_SETTINGS = {
    "MILVUS_TOKEN": MILVUS_TOKEN,
    "MILVUS_DB": "harbour",
    "MILVUS_INDEX_TYPE": "HNSW",
    "MILVUS_METRIC_TYPE": "COSINE",
    "MILVUS_HNSW_M": "8",
    "MILVUS_HNSW_EFCONSTRUCTION": "64",
}


def test_milvus_gets_the_token_database_and_index_the_admin_configured(
    instance_with, embeddings, milvus
):
    from pymilvus.grpc_gen import schema_pb2

    env = {**keyword_embedding_env(embeddings), **_milvus_env(milvus, False), **MILVUS_SETTINGS}
    instance = instance_with(env)
    milvus.calls.clear()
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert _documents(client, knowledge_id, "ferry") == [FERRY]
        [collection] = [
            name for name in milvus.collections if name.endswith(knowledge_id.replace("-", "_"))
        ]
        fields = {field.name: field for field in milvus.collections[collection].schema.fields}

    types = {name: schema_pb2.DataType.Name(field.data_type) for name, field in fields.items()}
    assert types == {
        "id": "VarChar",
        "vector": "FloatVector",
        "text": "VarChar",
        "sparse": "SparseFloatVector",
        "metadata": "JSON",
    }
    assert fields["id"].is_primary_key
    dimension = {pair.key: pair.value for pair in fields["vector"].type_params}["dim"]
    assert int(dimension) == len(KEYWORDS) + 1
    settings = milvus.index_settings[(collection, "vector")]
    assert (settings["index_type"], settings["metric_type"]) == ("HNSW", "COSINE")
    assert settings == {
        "index_type": "HNSW",
        "metric_type": "COSINE",
        "M": "8",
        "efConstruction": "64",
    }
    sparse = milvus.index_settings[(collection, "sparse")]
    assert (sparse["index_type"], sparse["metric_type"]) == ("SPARSE_INVERTED_INDEX", "BM25")
    credentials = base64.b64encode(MILVUS_TOKEN.encode()).decode()
    assert milvus.calls, "the instance never reached Milvus"
    wrong_auth = [
        (method, metadata.get("authorization"))
        for method, metadata in milvus.calls
        if metadata.get("authorization") != credentials
    ]
    assert not wrong_auth, f"Milvus calls missing the configured token: {wrong_auth}"
    # pymilvus's Connect handshake carries auth only, while every RPC after it carries dbname
    db_calls = [(method, metadata) for method, metadata in milvus.calls if method != "Connect"]
    assert db_calls, "the instance made no database-scoped Milvus call"
    wrong_db = [
        (method, metadata.get("dbname"))
        for method, metadata in db_calls
        if metadata.get("dbname") != "harbour"
    ]
    assert not wrong_db, f"Milvus calls missing the configured database: {wrong_db}"


@pytest.mark.parametrize("multitenancy", [False, True], ids=["milvus", "milvus-multitenant"])
def test_resetting_the_vector_store_empties_milvus(instance_with, embeddings, milvus, multitenancy):
    instance = instance_with(
        {**keyword_embedding_env(embeddings), **_milvus_env(milvus, multitenancy)}
    )
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert _milvus_rows_of(milvus, knowledge_id)

        reset = client.post("/api/v1/retrieval/reset/db")

    assert reset.status_code == 200, reset.text
    assert _milvus_rows_of(milvus, knowledge_id) == []


@pytest.mark.parametrize("mode", list(QDRANT_MODES))
def test_resetting_the_vector_store_drops_every_qdrant_collection(
    instance_with, embeddings, qdrant, mode
):
    instance = instance_with(
        {**keyword_embedding_env(embeddings), **qdrant_env(qdrant, **QDRANT_MODES[mode])}
    )
    with admin_of(instance).client() as client, knowledge_base(client) as knowledge_id:
        add_text_file(client, knowledge_id, "ferry.txt", FERRY)
        assert _qdrant_holds(qdrant, knowledge_id)

        reset = client.post("/api/v1/retrieval/reset/db")

    assert reset.status_code == 200, reset.text
    assert qdrant.collections == {}
