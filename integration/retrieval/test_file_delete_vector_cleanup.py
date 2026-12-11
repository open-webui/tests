"""Regression: deleting a file left its `file-{id}` vector collection behind in the vector store.

Fix 4097f459b (PR #36220, open-webui#34007). `DELETE /api/v1/files/{id}` called the vector store's
item-delete method with no IDs and no filter, which is a no-op on Chroma, Milvus, Pinecone,
Weaviate and several other backends. Open WebUI now checks whether the `file-{id}` collection
exists and drops it.

Discriminates: passes on fixed 4097f459b (2 passed); fails on buggy 7c759cf5d (1 failed, 1 passed:
the indexed file's `file-{id}` vectors stay retrievable in Chroma after `DELETE /api/v1/files/{id}`,
while deleting an unindexed file without vectors still passes).
"""

from __future__ import annotations

import base64
import sqlite3
import uuid
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _upload_file(
    client: httpx.Client,
    name: str,
    content: bytes,
    content_type: str,
    *,
    process: bool = True,
) -> dict:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": str(process).lower(), "process_in_background": "false"},
        files={"file": (name, content, content_type)},
    )
    assert uploaded.status_code == 200, f"uploading {name} failed: {uploaded.text}"
    return uploaded.json()


def _stored_upload_paths(data_dir: Path, file_id: str) -> list[Path]:
    uploads_dir = data_dir / "uploads"
    if not uploads_dir.is_dir():
        return []
    return list(uploads_dir.glob(f"{file_id}*"))


def _chroma_collections(data_dir: Path) -> set[str]:
    chroma_db = data_dir / "vector_db" / "chroma.sqlite3"
    assert chroma_db.is_file(), f"expected embedded Chroma database at {chroma_db}"
    # read-only connection so the running server's Chroma handles stay undisturbed
    connection = sqlite3.connect(f"file:{chroma_db}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT name FROM collections").fetchall()
    finally:
        connection.close()
    return {row[0] for row in rows}


def _query_doc(client: httpx.Client, collection_name: str, query_text: str) -> httpx.Response:
    return client.post(
        "/api/v1/retrieval/query/doc",
        json={"collection_name": collection_name, "query": query_text},
    )


def _documents_from(response: httpx.Response) -> list[str]:
    if response.status_code == 400:
        return []
    assert response.status_code == 200, (
        f"unexpected status querying collection: {response.status_code} {response.text}"
    )
    payload = response.json()
    if not payload or not payload.get("documents"):
        return []
    return payload["documents"][0] or []


def test_deleting_an_indexed_file_removes_its_vector_collection_and_stored_file(
    instance, admin, make_user
):
    owner = make_user()
    stranger = make_user()
    tag = uuid.uuid4().hex[:8]
    doomed_text = f"harbour beacon logbook {tag}"
    kept_text = f"lightship anchor ledger {tag}"

    with owner.client() as owner_client:
        doomed = _upload_file(owner_client, f"beacon-{tag}.txt", doomed_text.encode(), "text/plain")
        kept = _upload_file(owner_client, f"anchor-{tag}.txt", kept_text.encode(), "text/plain")
        doomed_id = doomed["id"]
        kept_id = kept["id"]
        doomed_collection = f"file-{doomed_id}"
        kept_collection = f"file-{kept_id}"

        assert (doomed.get("data") or {}).get("status") == "completed", doomed
        assert (kept.get("data") or {}).get("status") == "completed", kept
        doomed_paths = _stored_upload_paths(instance.data_dir, doomed_id)
        kept_paths = _stored_upload_paths(instance.data_dir, kept_id)
        assert len(doomed_paths) == 1, f"uploaded file missing on disk: {doomed_paths}"
        assert len(kept_paths) == 1, f"sibling file missing on disk: {kept_paths}"

        collections_before = _chroma_collections(instance.data_dir)
        assert doomed_collection in collections_before, (
            f"expected {doomed_collection} in Chroma after upload: {collections_before}"
        )
        assert kept_collection in collections_before, (
            f"expected {kept_collection} in Chroma after upload: {collections_before}"
        )
        doomed_docs = _documents_from(_query_doc(owner_client, doomed_collection, doomed_text))
        kept_docs_before = _documents_from(_query_doc(owner_client, kept_collection, kept_text))
        assert any(doomed_text in doc for doc in doomed_docs), (
            "uploaded file text was not retrievable before deletion"
        )
        assert any(kept_text in doc for doc in kept_docs_before), (
            "sibling file text was not retrievable before deletion"
        )

        with stranger.client() as stranger_client:
            refused = stranger_client.delete(f"/api/v1/files/{doomed_id}")
        assert refused.status_code == 404, (
            f"stranger deletion was not refused: {refused.status_code} {refused.text}"
        )
        assert doomed_collection in _chroma_collections(instance.data_dir), (
            "refused deletion by a stranger removed the file's vector collection"
        )

        log_offset = instance.log_size()
        deleted = owner_client.delete(f"/api/v1/files/{doomed_id}")
        assert deleted.status_code == 200, f"deleting indexed file failed: {deleted.text}"
        assert owner_client.get(f"/api/v1/files/{doomed_id}").status_code == 404
        assert owner_client.get(f"/api/v1/files/{doomed_id}/content").status_code == 404
        assert owner_client.get(f"/api/v1/files/{kept_id}").status_code == 200

    assert not doomed_paths[0].exists(), f"stored file survived deletion: {doomed_paths[0]}"
    assert _stored_upload_paths(instance.data_dir, doomed_id) == []
    assert kept_paths[0].exists(), f"deleting one file removed a sibling file: {kept_paths[0]}"

    # query as admin so missing file ownership does not mask leftover vectors in Chroma
    with admin.client() as admin_client:
        stale_docs = _documents_from(_query_doc(admin_client, doomed_collection, doomed_text))
        kept_docs = _documents_from(_query_doc(admin_client, kept_collection, kept_text))

    assert stale_docs == [], (
        f"deleted file's vectors are still retrievable in {doomed_collection} "
        f"(#34007): {stale_docs}"
    )
    collections_after = _chroma_collections(instance.data_dir)
    assert doomed_collection not in collections_after, (
        f"Chroma kept collection {doomed_collection} after file deletion (#34007)"
    )
    assert kept_collection in collections_after, (
        f"deleting {doomed_collection} also dropped sibling collection {kept_collection}"
    )
    assert any(kept_text in doc for doc in kept_docs), (
        f"sibling file lost its indexed text after deleting another file: {kept_docs}"
    )
    assert "Error deleting files" not in instance.log_since(log_offset)

    # verify an admin deleting another user's indexed file also drops its vectors
    admin_log_offset = instance.log_size()
    with admin.client() as admin_client:
        admin_deleted = admin_client.delete(f"/api/v1/files/{kept_id}")
        assert admin_deleted.status_code == 200, (
            f"admin deleting another user's file failed: {admin_deleted.text}"
        )
        assert admin_client.get(f"/api/v1/files/{kept_id}").status_code == 404
        admin_stale_docs = _documents_from(_query_doc(admin_client, kept_collection, kept_text))

    assert not kept_paths[0].exists(), f"admin deletion left stored file on disk: {kept_paths[0]}"
    assert admin_stale_docs == [], (
        f"admin deletion left vectors retrievable in {kept_collection} (#34007): {admin_stale_docs}"
    )
    assert kept_collection not in _chroma_collections(instance.data_dir), (
        f"admin deletion left Chroma collection {kept_collection} behind (#34007)"
    )
    assert "Error deleting files" not in instance.log_since(admin_log_offset)


def test_deleting_an_unindexed_file_without_vectors_succeeds_cleanly(instance, make_user):
    owner = make_user()
    tag = uuid.uuid4().hex[:8]
    unindexed_files = [
        (f"pixel-{tag}.png", PIXEL_PNG, "image/png"),
        (f"notes-{tag}.txt", f"unindexed notes {tag}".encode(), "text/plain"),
    ]

    with owner.client() as client:
        for filename, content, content_type in unindexed_files:
            uploaded = _upload_file(client, filename, content, content_type, process=False)
            file_id = uploaded["id"]
            collection_name = f"file-{file_id}"
            stored_paths = _stored_upload_paths(instance.data_dir, file_id)

            assert len(stored_paths) == 1, f"unindexed upload {filename} missing on disk"
            assert collection_name not in _chroma_collections(instance.data_dir), (
                f"unindexed file {filename} unexpectedly created collection {collection_name}"
            )

            log_offset = instance.log_size()
            deleted = client.delete(f"/api/v1/files/{file_id}")
            assert deleted.status_code == 200, (
                f"deleting unindexed file {filename} failed: {deleted.status_code} {deleted.text}"
            )
            assert client.get(f"/api/v1/files/{file_id}").status_code == 404
            assert not stored_paths[0].exists(), (
                f"unindexed file {filename} remained on disk after deletion: {stored_paths[0]}"
            )
            assert "Error deleting files" not in instance.log_since(log_offset)
