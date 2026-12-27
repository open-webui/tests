"""Regression: a file is stored in Milvus through `MilvusClient`, even where a scalar index fails.

- open-webui PR #26911 (`f4a6ea930`): the Milvus stores moved from pymilvus's ORM API
  (`Collection`, `connections`, `utility`) to `MilvusClient`. Uploading a file and reading it
  back through retrieval covers the new calls end to end, in both store layouts.
- PR #27521 (`a15e44a5f`, issue #26978): the multitenant store's shared collections carry a
  `resource_id` scalar index. It was created without a type, which Milvus Lite and older servers
  refuse, and the refusal escaped collection creation, so no file could be stored at all. The
  store now retries with an explicit INVERTED index and never fails creation over it.

Milvus is played by `harness.milvus_server`, which can refuse an untyped scalar index the way
those servers do.

Twin of the Milvus part of unit/retrieval/test_document_ingestion.py, which keeps the audit that
neither store imports the ORM API again.

Discriminates: passes on dev ef67cc3fa; without the INVERTED retry (a15e44a5f reverted) the
refused-index case fails (the file is marked failed and nothing is stored); the other cases pass
on both.

Fix ac8bc4552 (PR open-webui/open-webui#33745, issue #33744): adding a file to a knowledge base
looks up the file's stored chunks, and on Milvus that lookup failed with no limit given, so the
file was processed again and its chunks stored a second time. The knowledge base test passes on
dev e8c0ad85e and fails on a backend copy with ac8bc4552 reverted (the file's own collection holds
its chunk twice).

Fix f732a4c3d4 (PR open-webui/open-webui#36926, issue #36925): Milvus Lite rejected metadata
filters containing non-ASCII text, quotes, backslashes or line breaks across search, lookup and
delete. Open WebUI now escapes those values consistently for `.db` Milvus Lite URIs while keeping
the remote Milvus filter path untouched. The Milvus Lite test runs whenever `milvus-lite` is
installed and skips otherwise; remote Milvus delete/lookup coverage always runs when `pymilvus` is
installed.
Discriminates: passes on dev 329d62a727 (remote tests pass, Milvus Lite test skips when
`milvus-lite` is absent); with `milvus-lite` installed and f732a4c3d4 reverted, Milvus Lite
filtered search, query and delete fail on special characters in metadata.
"""

from __future__ import annotations

import json
import uuid

import pytest

from harness.actors import admin_of
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.python_tools import python_tool
from harness.tool_calls import run_tool

pytest.importorskip("pymilvus", reason="pymilvus not installed in this env")

from harness.milvus_server import milvus_env, serving_milvus  # noqa: E402

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

RESOURCE_ID = "resource_id"


@pytest.fixture(scope="module")
def milvus():
    with serving_milvus() as fake:
        yield fake


@pytest.fixture
def fresh_milvus(milvus):
    """The fake with no collections, accepting every index unless a test says otherwise."""
    milvus.collections.clear()
    milvus.index_requests.clear()
    milvus.refuse_untyped_scalar_index = False
    return milvus


@pytest.fixture(scope="module")
def multitenant(instance_with, milvus):
    return admin_of(instance_with(milvus_env(milvus, multitenancy=True)))


@pytest.fixture(scope="module")
def per_collection(instance_with, milvus):
    return admin_of(instance_with(milvus_env(milvus, multitenancy=False)))


def store_and_read_back(owner, text: str) -> list[str]:
    """Upload `text` as a file, then read its own collection back through retrieval."""
    with owner.client() as client:
        uploaded = client.post(
            "/api/v1/files/?process_in_background=false",
            files={"file": (f"{uuid.uuid4().hex[:8]}.txt", text.encode(), "text/plain")},
        )
        assert uploaded.status_code == 200, uploaded.text
        file_id = uploaded.json()["id"]
        processed = client.get(f"/api/v1/files/{file_id}/process/status").json()
        assert processed["status"] == "completed" and not processed.get("error"), (
            f"the file was not stored: {processed}"
        )
        queried = client.post(
            "/api/v1/retrieval/query/doc",
            json={"collection_name": f"file-{file_id}", "query": text},
        )
    assert queried.status_code == 200, queried.text
    return queried.json()["documents"][0]


def scalar_index_types(milvus) -> list[str]:
    return [index_type for _, field, index_type in milvus.index_requests if field == RESOURCE_ID]


def test_a_file_is_stored_in_a_shared_collection(multitenant, fresh_milvus):
    assert store_and_read_back(multitenant, "herons nest in colonies") == [
        "herons nest in colonies"
    ]
    assert "open_webui_files" in fresh_milvus.collections
    assert scalar_index_types(fresh_milvus) == [""], "the server no longer picks the index type"


def test_a_refused_scalar_index_falls_back_to_inverted(multitenant, fresh_milvus):
    fresh_milvus.refuse_untyped_scalar_index = True

    stored = store_and_read_back(multitenant, "ospreys dive for fish")

    assert stored == ["ospreys dive for fish"], "a refused scalar index stopped the upload (#26978)"
    assert scalar_index_types(fresh_milvus) == ["", "INVERTED"]


def test_a_file_is_stored_in_a_collection_of_its_own(per_collection, fresh_milvus):
    assert store_and_read_back(per_collection, "kingfishers perch low") == ["kingfishers perch low"]
    assert any(name.startswith("open_webui_file_") for name in fresh_milvus.collections)


def rows_of(milvus, name: str) -> list[dict]:
    collection = milvus.collections.get(name)
    return list(collection.rows.values()) if collection else []


def test_a_file_added_to_a_knowledge_base_is_stored_once(per_collection, fresh_milvus):
    # the add re-processed the file and stored its chunks a second time (issue #33744)
    with per_collection.client() as client, knowledge_base(client, "Birds") as knowledge_id:
        file_id = add_text_file(client, knowledge_id, "waders.txt", "avocets sweep the mud")
        file_rows = rows_of(fresh_milvus, f"open_webui_file_{file_id.replace('-', '_')}")
        knowledge_rows = rows_of(fresh_milvus, f"open_webui_{knowledge_id.replace('-', '_')}")

    assert [row["text"] for row in file_rows] == ["avocets sweep the mud"], (
        f"the file's own collection holds its chunks {len(file_rows)} times"
    )
    assert [row["text"] for row in knowledge_rows] == ["avocets sweep the mud"], (
        f"the knowledge base holds the file's chunks {len(knowledge_rows)} times"
    )


@pytest.mark.parametrize("layout", ["per_collection", "multitenant"])
def test_removing_a_file_from_a_knowledge_base_deletes_its_remote_milvus_chunks(
    layout, per_collection, multitenant, fresh_milvus
):
    """Nearby: remote Milvus delete and lookup filters remain intact after f732a4c3d4."""
    owner = per_collection if layout == "per_collection" else multitenant
    with owner.client() as client, knowledge_base(client, f"Remote {layout}") as knowledge_id:
        kept = add_text_file(client, knowledge_id, "kept.txt", "curlews probe the flats")
        removed = add_text_file(client, knowledge_id, "removed.txt", "dunlins wheel together")
        resp = client.post(
            f"/api/v1/knowledge/{knowledge_id}/file/remove",
            json={"file_id": removed},
        )
        assert resp.status_code == 200, resp.text
        queried = client.post(
            "/api/v1/retrieval/query/doc",
            json={"collection_name": knowledge_id, "query": "birds", "k": 10},
        )
        assert queried.status_code == 200, queried.text
        remaining = {meta["file_id"] for meta in queried.json()["metadatas"][0]}

    assert remaining == {kept}, f"remote Milvus delete left unexpected chunks: {remaining}"


MILVUS_SPECIAL_FILTER_TOOL = '''
import json
from open_webui.retrieval.vector.main import VECTOR_DB_CLIENT


class Tools:
    async def exercise_special_filters(self, collection: str, special_value: str) -> str:
        """Insert, search, query and delete on Milvus Lite with special-character metadata."""
        VECTOR_DB_CLIENT.insert(
            collection_name=collection,
            items=[
                {
                    "id": "match-1",
                    "text": "matching passage",
                    "vector": [0.9, 0.1, 0.0],
                    "metadata": {"tag": special_value, "group": "keep"},
                },
                {
                    "id": "other-1",
                    "text": "unrelated passage",
                    "vector": [0.1, 0.9, 0.0],
                    "metadata": {"tag": "plain-value", "group": "keep"},
                },
            ],
        )
        searched = VECTOR_DB_CLIENT.search(
            collection_name=collection,
            vectors=[[0.9, 0.1, 0.0]],
            filter={"tag": special_value},
            limit=5,
        )
        queried = VECTOR_DB_CLIENT.query(
            collection_name=collection,
            filter={"tag": special_value},
        )
        VECTOR_DB_CLIENT.delete(
            collection_name=collection,
            filter={"tag": special_value},
        )
        after_delete = VECTOR_DB_CLIENT.query(
            collection_name=collection,
            filter={"group": "keep"},
        )
        return json.dumps(
            {
                "searched": searched.ids[0] if searched and searched.ids else [],
                "queried": queried.ids[0] if queried and queried.ids else [],
                "after_delete": after_delete.ids[0] if after_delete and after_delete.ids else [],
            }
        )
'''


@pytest.mark.parametrize("multitenancy", [False, True], ids=["per-collection", "multitenant"])
def test_milvus_lite_search_query_and_delete_handle_special_characters_in_metadata(
    instance_with, tmp_path, multitenancy
):
    """open-webui/open-webui#36925 (fix f732a4c3d4): Milvus Lite metadata filters escape non-ASCII,
    quotes, backslashes and line breaks consistently across search, query and delete."""
    pytest.importorskip("milvus_lite", reason="milvus-lite not installed in this env")

    db_path = tmp_path / f"lite-{uuid.uuid4().hex[:8]}.db"
    lite = instance_with(
        {
            "VECTOR_DB": "milvus",
            "MILVUS_URI": str(db_path),
            "ENABLE_MILVUS_MULTITENANCY_MODE": "true" if multitenancy else "false",
        }
    )
    owner = admin_of(lite)
    special_values = [
        "café-東京",
        "O'Reilly",
        'quoted "value"',
        "path\\segment",
        "line1\nline2\rline3",
        "café 'O'Reilly' \"q\" \\ \n\r end",
    ]
    with python_tool(owner, MILVUS_SPECIAL_FILTER_TOOL, name="Milvus Lite filter") as tool_id:
        with owner.client() as client:
            for index, value in enumerate(special_values):
                collection = f"special_{uuid.uuid4().hex[:8]}_{index}"
                raw = run_tool(
                    client,
                    lite.upstream,
                    "exercise_special_filters",
                    {"collection": collection, "special_value": value},
                    tool_ids=[tool_id],
                )
                result = json.loads(raw)
                assert result["searched"] == ["match-1"], (
                    f"Milvus Lite search failed for metadata {value!r}: {result}"
                )
                assert result["queried"] == ["match-1"], (
                    f"Milvus Lite query failed for metadata {value!r}: {result}"
                )
                assert result["after_delete"] == ["other-1"], (
                    f"Milvus Lite delete failed for metadata {value!r}: {result}"
                )
