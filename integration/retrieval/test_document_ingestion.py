"""Document ingestion regressions fixed in v0.11.0, seen through uploads and embedding calls.

* With the token splitter, a document containing `<|endoftext|>` failed: the tiktoken splitter
  kept its `disallowed_special="all"` default and raised (`33cf3fb`, issue #27094).
* With PaddleOCR-VL as the extraction engine every file type went to the OCR endpoint, which
  rejects Markdown and spreadsheets (PR #27529, `225e23885`, issues #24988/#26759).
* An upload into a knowledge base was linked before its vectors were written and a failed write
  was swallowed, so a file that never got indexed still showed as part of the knowledge base
  (`f5b196c`). Media whose mime type is enabled for extraction was refused unless the engine
  was literally `external` (`db2d24896`).
* Memories, knowledge base descriptions, the external Qdrant, Milvus and pgvector retrievers
  and the knowledge base search tool embedded without `RAG_EMBEDDING_CONTENT_PREFIX` or
  `RAG_EMBEDDING_QUERY_PREFIX`, so E5 and BGE style models matched worse (`c4f5ac6`, PR #26958,
  issue #26353). The scripted provider records every text sent to `/embeddings`.
* Synchronous uploads (`POST /api/v1/files/?process=true&process_in_background=false`) returned
  the pre-processing file record with `data.status == "pending"` and without the extracted
  content, content hash, collection name or failure reason, even though processing had already
  finished.

Twin of unit/retrieval/test_document_ingestion.py.

A `.msg` upload went through `OutlookMessageLoader` and failed (PR #26704, issue #26690); since dev
7db983b54 Open WebUI reads `.msg` with its own loader, and
integration/deps/test_document_extraction.py pins that its text is read.

Discriminates: passes on dev bbfa876af; fails with each fix reverted (the splitter built without
`disallowed_special`, PaddleOCR-VL taking every file type, the knowledge link written first with its
failure swallowed, media extraction gated on `external`, the prefixes dropped): the upload fails or
reaches the wrong service, the duplicate file is linked, and the embedded texts carry no prefix.
The synchronous upload response cases fail on dev 9b97a5ae8 (the upload response stays `pending`
without extracted content, hash, collection name or error) and pass once the handler reloads the
processed file record before responding.
"""

from __future__ import annotations

import base64
import json
import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.chat import ask
from harness.docling_server import CONVERT, serve_docling
from harness.listener import json_answer

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

RETRIEVAL_CONFIG = ("/api/v1/retrieval/config", "/api/v1/retrieval/config/update")
PREFIX_ENV = {"RAG_EMBEDDING_QUERY_PREFIX": "query: ", "RAG_EMBEDDING_CONTENT_PREFIX": "passage: "}

PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
PIXEL_GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


def _post_file(
    client: httpx.Client,
    name: str,
    content: bytes,
    content_type: str,
    *,
    process: bool = True,
    process_in_background: bool = False,
    **metadata,
) -> dict:
    """Upload a file and return the upload response body itself."""
    uploaded = client.post(
        "/api/v1/files/",
        params={
            "process": str(process).lower(),
            "process_in_background": str(process_in_background).lower(),
        },
        files={"file": (name, content, content_type)},
        data={"metadata": json.dumps(metadata)} if metadata else None,
    )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()


def _upload(client: httpx.Client, name: str, content: bytes, content_type: str, **metadata) -> dict:
    """Upload a file, process it before answering, and return it as stored."""
    uploaded = _post_file(client, name, content, content_type, **metadata)
    stored = client.get(f"/api/v1/files/{uploaded['id']}")
    assert stored.status_code == 200, stored.text
    return stored.json()


@pytest.fixture
def retrieval_settings(preserve, admin):
    """`update(**settings)` changes the document settings for this test."""
    preserve(RETRIEVAL_CONFIG)
    client = admin.client()

    def update(**settings) -> None:
        updated = client.post(RETRIEVAL_CONFIG[1], json=settings)
        assert updated.status_code == 200, updated.text

    yield update
    client.close()


# ---------------------------------------------------------------- special tokens


@pytest.mark.parametrize(
    "text",
    ["intro <|endoftext|> outro", "plain text with no reserved markers"],
    ids=["reserved-marker", "plain"],
)
def test_the_token_splitter_accepts_any_text(retrieval_settings, make_user, text):
    retrieval_settings(TEXT_SPLITTER="token")
    with make_user().client() as client:
        stored = _upload(client, "notes.txt", text.encode(), "text/plain")

    assert stored["data"].get("status") == "completed", (
        f"splitting by tokens failed on {text!r} (#27094): {stored['data'].get('error')}"
    )


# ---------------------------------------------------------------- PaddleOCR-VL routing


@pytest.fixture
def paddle_ocr(retrieval_settings, listener):
    listener.route(
        "POST",
        "/layout-parsing",
        json_answer({"result": {"layoutParsingResults": [{"markdown": {"text": "OCR text"}}]}}),
    )
    retrieval_settings(
        CONTENT_EXTRACTION_ENGINE="paddleocr_vl",
        PADDLEOCR_VL_BASE_URL=listener.base_url,
        PADDLEOCR_VL_TOKEN="token",
    )
    return listener


@pytest.mark.parametrize(
    ("name", "content", "content_type"),
    [
        ("notes.md", b"# Notes\n\nplain markdown", "text/markdown"),
        ("table.csv", b"city,rank\nParis,1\n", "text/csv"),
    ],
)
def test_paddleocr_vl_leaves_non_ocr_files_to_the_local_loaders(
    paddle_ocr, make_user, name, content, content_type
):
    with make_user().client() as client:
        stored = _upload(client, name, content, content_type)

    assert paddle_ocr.requests_to("/layout-parsing") == [], (
        f"{name} was sent to the OCR endpoint, which rejects it (#26759)"
    )
    assert stored["data"].get("status") == "completed", stored["data"].get("error")


def test_paddleocr_vl_still_reads_a_pdf(paddle_ocr, make_user):
    with make_user().client() as client:
        stored = _upload(client, "scan.pdf", b"%PDF-1.4 scanned page", "application/pdf")

    assert len(paddle_ocr.requests_to("/layout-parsing")) == 1
    assert stored["data"]["content"] == "OCR text"


# ---------------------------------------------------------------- knowledge base uploads


def _knowledge_file_ids(client: httpx.Client, knowledge_id: str) -> list[str]:
    listed = client.get(f"/api/v1/knowledge/{knowledge_id}/files")
    assert listed.status_code == 200, listed.text
    return [item["id"] for item in listed.json()["items"]]


@pytest.fixture
def knowledge_base(retrieval_settings, admin):
    with admin.client() as client:
        created = client.post(
            "/api/v1/knowledge/create",
            json={"name": f"kb-{uuid.uuid4().hex[:8]}", "description": ""},
        )
        assert created.status_code == 200, created.text
        yield client, created.json()["id"]
        client.delete(f"/api/v1/knowledge/{created.json()['id']}/delete")


def test_a_knowledge_upload_that_is_never_indexed_is_not_linked(knowledge_base):
    """A second copy of the same text fails the knowledge base's duplicate check."""
    client, knowledge_id = knowledge_base
    text = f"quarterly report {uuid.uuid4().hex}".encode()
    first = _upload(client, "report.txt", text, "text/plain", knowledge_id=knowledge_id)
    duplicate = _upload(client, "copy.txt", text, "text/plain", knowledge_id=knowledge_id)

    linked = _knowledge_file_ids(client, knowledge_id)
    assert duplicate["id"] not in linked, (
        "a file whose knowledge base vectors were never written was linked anyway"
    )
    assert duplicate["data"].get("status") == "failed"
    assert first["id"] in linked


def test_a_knowledge_upload_is_linked_once_indexed(knowledge_base):
    client, knowledge_id = knowledge_base
    stored = _upload(
        client, "notes.txt", b"distinct notes", "text/plain", knowledge_id=knowledge_id
    )

    assert stored["data"].get("status") == "completed", stored["data"].get("error")
    assert stored["id"] in _knowledge_file_ids(client, knowledge_id)


# ---------------------------------------------------------------- media extraction


@pytest.fixture
def docling(retrieval_settings, listener):
    serve_docling(listener, {"status": "success", "document": {"md_content": "a red pixel"}})
    retrieval_settings(
        CONTENT_EXTRACTION_ENGINE="docling",
        DOCLING_SERVER_URL=listener.base_url,
        CONTENT_EXTRACTION_SUPPORTED_MEDIA_MIME_TYPES=["image/png"],
    )
    return listener


def test_an_image_enabled_for_extraction_is_extracted(docling, make_user):
    with make_user().client() as client:
        stored = _upload(client, "pixel.png", PIXEL_PNG, "image/png")

    assert stored["data"].get("status") == "completed", (
        f"an image enabled for extraction was refused by a non-external engine: "
        f"{stored['data'].get('error')}"
    )
    assert stored["data"]["content"] == "a red pixel"


def test_an_image_outside_the_enabled_types_is_still_refused(docling, make_user):
    with make_user().client() as client:
        stored = _upload(client, "pixel.gif", PIXEL_GIF, "image/gif")

    assert stored["data"].get("status") == "failed"
    assert docling.requests_to(CONVERT) == []


def test_a_video_is_still_stored_without_extraction(docling, make_user):
    with make_user().client() as client:
        stored = _upload(client, "clip.mp4", b"\x00\x00\x00\x18ftypmp42\x00\x01\x02", "video/mp4")

    assert stored["data"].get("status") == "completed"
    assert docling.requests_to(CONVERT) == []


# ---------------------------------------------------------------- embedding prefixes


@pytest.fixture
def prefixed(instance_with):
    """An instance embedding with a query and a content prefix, and its admin."""
    launched = instance_with(PREFIX_ENV)
    with launched.client() as client:
        yield launched, client


def _embedded_texts(upstream) -> list[str]:
    texts: list[str] = []
    for request in upstream.requests_to("/embeddings"):
        inputs = request.body["input"]
        texts.extend(inputs if isinstance(inputs, list) else [inputs])
    return texts


def _assert_all_prefixed(upstream, prefix: str) -> None:
    texts = _embedded_texts(upstream)
    assert texts, "nothing was embedded"
    assert all(text.startswith(prefix) for text in texts), (
        f"embedded without the {prefix!r} prefix (#26353): {texts}"
    )


def _add_memory(client: httpx.Client, content: str = "I live by the harbour") -> str:
    added = client.post("/api/v1/memories/add", json={"content": content})
    assert added.status_code == 200, added.text
    return added.json()["id"]


def test_a_new_memory_is_embedded_as_a_passage(prefixed):
    launched, client = prefixed
    _add_memory(client)

    _assert_all_prefixed(launched.upstream, "passage: ")


def test_a_knowledge_base_description_is_embedded_as_a_passage(prefixed):
    launched, client = prefixed
    created = client.post(
        "/api/v1/knowledge/create",
        json={"name": f"kb-{uuid.uuid4().hex[:8]}", "description": "harbour records"},
    )
    assert created.status_code == 200, created.text

    _assert_all_prefixed(launched.upstream, "passage: ")


def _edit_memory(client: httpx.Client, memory_id: str) -> None:
    updated = client.post(
        f"/api/v1/memories/{memory_id}/update", json={"content": "I moved inland"}
    )
    assert updated.status_code == 200, updated.text


def _add_through_the_batch_route(client: httpx.Client, memory_id: str) -> None:
    updated = client.post(
        "/api/v1/memories/update",
        json={"operations": [{"action": "add", "content": "I keep bees"}]},
    )
    assert updated.status_code == 200, updated.text


def _rebuild_the_vectors(client: httpx.Client, memory_id: str) -> None:
    rebuilt = client.post("/api/v1/memories/reset")
    assert rebuilt.status_code == 200, rebuilt.text


@pytest.mark.parametrize(
    "write", [_edit_memory, _add_through_the_batch_route, _rebuild_the_vectors]
)
def test_every_memory_write_embeds_passages(prefixed, write):
    launched, client = prefixed
    memory_id = _add_memory(client)
    launched.upstream.reset()

    write(client, memory_id)

    _assert_all_prefixed(launched.upstream, "passage: ")


EXTERNAL_SOURCES = {
    "qdrant": ("http://127.0.0.1:9", {"content_field": "payload.text"}),
    "milvus": ("invalid://nowhere", {"content_field": "text", "vector_field": "vector"}),
    "pgvector": (
        "postgresql://reader@127.0.0.1:9/vectors",
        {"content_field": "text", "vector_field": "vector"},
    ),
}


@pytest.mark.parametrize("provider", EXTERNAL_SOURCES)
def test_an_external_knowledge_query_is_embedded_as_a_query(prefixed, provider):
    """Each endpoint fails the search at once; the query is embedded before that."""
    launched, client = prefixed
    endpoint, source_config = EXTERNAL_SOURCES[provider]
    client.post(
        "/api/v1/knowledge/external/source/test",
        json={
            "connection": {"name": "vectors", "provider": provider, "endpoint": endpoint},
            "source": {"name": "docs", "config": source_config},
            "query": "what is open webui",
        },
    )

    _assert_all_prefixed(launched.upstream, "query: ")


def test_the_knowledge_base_search_tool_embeds_a_query(prefixed):
    launched, client = prefixed
    prompt = f"which knowledge base covers the harbour? {uuid.uuid4().hex[:6]}"
    matcher = reply.answering(prompt)
    launched.upstream.queue(
        reply.tool_call("query_knowledge_bases", {"query": "harbour records"}, match=matcher),
        reply.text("searched", match=matcher),
    )

    ask(client, prompt)

    _assert_all_prefixed(launched.upstream, "query: ")


def test_a_memory_query_is_still_embedded_as_a_query(prefixed):
    launched, client = prefixed
    _add_memory(client)
    launched.upstream.reset()

    queried = client.post("/api/v1/memories/query", json={"content": "where do I live?"})
    assert queried.status_code == 200, queried.text

    _assert_all_prefixed(launched.upstream, "query: ")


# ---------------------------------------------------------------- synchronous upload responses


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def _get_file(client: httpx.Client, file_id: str) -> dict:
    stored = client.get(f"/api/v1/files/{file_id}")
    assert stored.status_code == 200, stored.text
    return stored.json()


def _query_collection(client: httpx.Client, collection_name: str, query_text: str) -> list[str]:
    queried = client.post(
        "/api/v1/retrieval/query/doc",
        json={"collection_name": collection_name, "query": query_text},
    )
    assert queried.status_code == 200, f"{collection_name}: {queried.text}"
    return queried.json()["documents"][0]


def test_a_synchronous_upload_returns_the_processed_file(make_user):
    text = f"synchronous upload note {uuid.uuid4().hex}"
    with make_user().client() as client:
        body = _post_file(client, "sync-note.txt", text.encode(), "text/plain")
        stored = _get_file(client, body["id"])
        collection_name = (body.get("meta") or {}).get("collection_name")
        docs = _query_collection(client, collection_name, text) if collection_name else []

    data = body.get("data") or {}
    assert data.get("status") == "completed", (
        f"synchronous upload response did not report completed status: {data}"
    )
    assert data.get("error") is None, f"synchronous upload returned an error: {data}"
    assert text in (data.get("content") or ""), (
        f"synchronous upload response omitted extracted content: {data}"
    )
    assert _is_sha256_hex(body.get("hash")), (
        f"synchronous upload response omitted SHA-256 content hash: {body.get('hash')!r}"
    )
    assert body["hash"] == stored["hash"], (
        f"synchronous upload hash {body['hash']!r} differed from stored {stored['hash']!r}"
    )
    assert isinstance(collection_name, str) and collection_name, (
        f"synchronous upload response omitted meta.collection_name: {body.get('meta')}"
    )
    assert collection_name == (stored.get("meta") or {}).get("collection_name"), (
        f"synchronous upload collection_name {collection_name!r} differed from stored "
        f"{(stored.get('meta') or {}).get('collection_name')!r}"
    )
    assert body["data"] == stored["data"], (
        f"synchronous upload data differed from stored record: {body['data']} != {stored['data']}"
    )
    assert body["meta"] == stored["meta"], (
        f"synchronous upload meta differed from stored record: {body['meta']} != {stored['meta']}"
    )
    assert any(text in doc for doc in docs), (
        f"synchronous upload collection {collection_name!r} was not immediately searchable: {docs}"
    )


def test_a_synchronous_knowledge_upload_returns_completed_and_is_searchable(knowledge_base):
    client, knowledge_id = knowledge_base
    text = f"harbour ledger entry {uuid.uuid4().hex}"
    body = _post_file(
        client,
        "ledger.txt",
        text.encode(),
        "text/plain",
        knowledge_id=knowledge_id,
    )
    stored = _get_file(client, body["id"])
    linked = _knowledge_file_ids(client, knowledge_id)
    docs = _query_collection(client, knowledge_id, text)

    data = body.get("data") or {}
    collection_name = (body.get("meta") or {}).get("collection_name")
    assert data.get("status") == "completed", (
        f"synchronous knowledge upload response did not report completed status: {data}"
    )
    assert data.get("error") is None, f"synchronous knowledge upload returned an error: {data}"
    assert text in (data.get("content") or ""), (
        f"synchronous knowledge upload response omitted extracted content: {data}"
    )
    assert _is_sha256_hex(body.get("hash")), (
        f"synchronous knowledge upload omitted SHA-256 content hash: {body.get('hash')!r}"
    )
    assert body["hash"] == stored["hash"]
    assert isinstance(collection_name, str) and collection_name, (
        f"synchronous knowledge upload omitted meta.collection_name: {body.get('meta')}"
    )
    assert collection_name == (stored.get("meta") or {}).get("collection_name")
    assert body["data"] == stored["data"]
    assert body["meta"] == stored["meta"]
    assert body["id"] in linked, (
        f"synchronous knowledge upload {body['id']!r} was not linked immediately: {linked}"
    )
    assert any(text in doc for doc in docs), (
        f"synchronous knowledge upload was not immediately searchable in {knowledge_id!r}: {docs}"
    )


@pytest.mark.parametrize(
    ("name", "content", "content_type"),
    [
        ("pixel.png", PIXEL_PNG, "image/png"),
        ("blank.txt", b"   \n", "text/plain"),
    ],
    ids=["unsupported-image", "blank-text"],
)
def test_a_failed_synchronous_upload_returns_the_failure_and_error(
    make_user, name, content, content_type
):
    with make_user().client() as client:
        body = _post_file(client, name, content, content_type)
        stored = _get_file(client, body["id"])
        status_resp = client.get(f"/api/v1/files/{body['id']}/process/status")
    assert status_resp.status_code == 200, status_resp.text

    data = body.get("data") or {}
    assert data.get("status") == "failed", (
        f"failed synchronous upload for {name} did not report failed status: {data}"
    )
    error = data.get("error")
    assert isinstance(error, str) and error.strip(), (
        f"failed synchronous upload for {name} omitted the error reason: {data}"
    )
    assert body["data"] == stored["data"], (
        f"failed synchronous upload data differed from stored: {body['data']} != {stored['data']}"
    )
    assert status_resp.json() == {"status": "failed", "error": error}, (
        f"status endpoint disagreed with synchronous upload response: {status_resp.json()}"
    )


def test_a_background_upload_completes_when_polled(make_user):
    text = f"background upload note {uuid.uuid4().hex}"
    with make_user().client() as client:
        body = _post_file(
            client,
            "bg-note.txt",
            text.encode(),
            "text/plain",
            process=True,
            process_in_background=True,
        )
        file_id = body["id"]
        deadline = time.monotonic() + 30
        status = None
        while time.monotonic() < deadline:
            resp = client.get(f"/api/v1/files/{file_id}/process/status")
            assert resp.status_code == 200, resp.text
            status = resp.json()
            if status.get("status") not in {"pending", "processing"}:
                break
            time.sleep(0.1)
        stored = _get_file(client, file_id)

    assert status == {"status": "completed", "error": None}, (
        f"background upload did not reach completed status within 30s: {status}"
    )
    stored_data = stored.get("data") or {}
    assert stored_data.get("status") == "completed", stored_data
    assert text in (stored_data.get("content") or ""), stored_data
    assert _is_sha256_hex(stored.get("hash")), stored.get("hash")
    assert (stored.get("meta") or {}).get("collection_name"), stored.get("meta")
