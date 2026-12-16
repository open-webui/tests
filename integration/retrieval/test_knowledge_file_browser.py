"""Journey: what the knowledge base's file browser reads from the server, and what it may change.

The knowledge base page lists a base's files folder by folder and, when searched, across every
folder at once; each listed file names the folder it sits in, as a path from the base's top level,
so a search result shows where the file lives, and renaming a folder renames that path. Opening a
file asks for its stored original; when that upload is gone from storage the original answers 404
and the download falls back to the file's indexed text. Saving edited indexed text while the
embedding provider fails answers an error that says the text was not indexed, and the same save
goes through once the provider answers again. An upload into a base whose processing fails appears
under `/files/failed` with a clean error reason instead of in `/files`, stays visible until a later
upload of the same name in the same folder succeeds or the uploader deletes the failed file, and is
scoped to its uploader while strangers are refused and readers cannot delete another user's failure.
A reader of a shared base browses its folders and opens and downloads its files, but every change
the browser offers (a new folder, renaming, moving or deleting a folder, moving, renaming or
removing a file, editing its indexed text) is refused and leaves the base as it was; a writer may
make each of them.

Discriminates: passes on dev 550311b21 and dev 73cc89edb. In a backend copy, a file listing that
leaves out each file's folder path fails the folder path test, a download that answers 404 when the
stored upload is gone fails the missing upload test, an indexed text save that answers success when
indexing fails fails the embedding failure test, a write check on the knowledge base's folder routes
that lets everyone through fails the reader test, and on dev 73cc89edb dropping the superseding
check or the access check on `/files/failed` (from 433949b858) fails the failed-upload tests.

Regression open-webui/open-webui#35636: on SQLite, deleting a folder left its subfolders behind
as rows no listing shows, so a later upload of a folder with one of their names put its files into
the hidden folder, where browsing never reached them. Discriminates: fails on dev f1bcf9369 on
SQLite (the deleted folders' subfolders are still stored, and the uploaded file sits in no folder
the browser shows) and passes there on Postgres, whose foreign keys cascade.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from typing import Iterator

import httpx
import pytest

from harness.access import grant
from harness.actors import Actor
from harness.backends import read_rows
from harness.knowledge_bases import add_text_file, knowledge_base

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

EMBEDDING_SETTINGS = ("/api/v1/retrieval/embedding", "/api/v1/retrieval/embedding/update")
REFUSED = (400, 401, 403, 404)


@dataclass
class SharedBase:
    id: str
    harbour: str  # a top-level folder
    berths: str  # a folder inside harbour
    nested_file: str  # in berths
    top_file: str  # at the base's top level
    reader: Actor
    writer: Actor


def create_folder(
    client: httpx.Client, knowledge_id: str, name: str, parent: str | None = None
) -> str:
    created = client.post(
        f"/api/v1/knowledge/{knowledge_id}/dirs/create", json={"name": name, "parent_id": parent}
    )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def move_file(
    client: httpx.Client, knowledge_id: str, file_id: str, folder: str | None
) -> httpx.Response:
    return client.post(
        f"/api/v1/knowledge/{knowledge_id}/file/move",
        json={"file_id": file_id, "directory_id": folder},
    )


def listing(client: httpx.Client, knowledge_id: str, **params) -> dict:
    listed = client.get(f"/api/v1/knowledge/{knowledge_id}/files", params=params)
    assert listed.status_code == 200, listed.text
    return listed.json()


def search_paths(client: httpx.Client, knowledge_id: str) -> dict[str, tuple[str | None, str]]:
    """Each file the base's search finds, by name, with its folder id and path."""
    found = listing(client, knowledge_id, query=".txt")["items"]
    return {
        entry["filename"]: (entry.get("directory_id"), entry.get("directory_path"))
        for entry in found
    }


def tree(client: httpx.Client, knowledge_id: str) -> dict:
    """Every folder of the base with its parent and name, every file with its folder."""
    folders: dict[str, tuple[str | None, str]] = {}
    files: dict[str, str | None] = {}
    queue: list[str | None] = [None]
    while queue:
        folder = queue.pop()
        page = listing(client, knowledge_id, directory_id=folder or "")
        for entry in page["directories"]:
            folders[entry["id"]] = (entry["parent_id"], entry["name"])
            queue.append(entry["id"])
        for entry in page["items"]:
            files[entry["id"]] = folder
    return {"folders": folders, "files": files}


@pytest.fixture
def shared_base(admin, make_user) -> Iterator[SharedBase]:
    """An admin's base with a nested folder, shared with a reader and a writer."""
    reader, writer = make_user(), make_user()
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    with admin.client() as client:
        name = f"Port {uuid.uuid4().hex[:6]}"
        with knowledge_base(client, name, access_grants=grants) as knowledge_id:
            harbour = create_folder(client, knowledge_id, "Harbour")
            berths = create_folder(client, knowledge_id, "Berths", harbour)
            nested_file = add_text_file(
                client, knowledge_id, "berth-plan.txt", "Berth four takes the ferry."
            )
            assert move_file(client, knowledge_id, nested_file, berths).status_code == 200
            top_file = add_text_file(client, knowledge_id, "tides.txt", "High tide at noon.")
            yield SharedBase(knowledge_id, harbour, berths, nested_file, top_file, reader, writer)


def test_a_search_names_the_folder_each_file_sits_in(shared_base, admin):
    with shared_base.reader.client() as client:
        found = search_paths(client, shared_base.id)
    assert found == {
        "berth-plan.txt": (shared_base.berths, "Harbour/Berths"),
        "tides.txt": (None, ""),
    }, f"a search result does not name the folder its file sits in: {found}"

    with admin.client() as client:
        renamed = client.post(
            f"/api/v1/knowledge/{shared_base.id}/dirs/{shared_base.harbour}/update",
            json={"name": "Port"},
        )
        assert renamed.status_code == 200, renamed.text
        assert search_paths(client, shared_base.id)["berth-plan.txt"] == (
            shared_base.berths,
            "Port/Berths",
        )


def test_a_folder_listing_holds_only_that_folders_files(shared_base):
    with shared_base.reader.client() as client:
        top = listing(client, shared_base.id, directory_id="")
        inside = listing(client, shared_base.id, directory_id=shared_base.berths)
    assert [entry["id"] for entry in top["items"]] == [shared_base.top_file]
    assert [entry["name"] for entry in top["directories"]] == ["Harbour"]
    assert [entry["id"] for entry in inside["items"]] == [shared_base.nested_file]
    assert inside["items"][0]["directory_path"] == "Harbour/Berths"


def stored_upload(instance, file_id: str):
    uploads = list((instance.data_dir / "uploads").glob(f"{file_id}_*"))
    assert len(uploads) == 1, f"expected one stored upload for {file_id}, found {uploads}"
    return uploads[0]


def test_a_file_whose_stored_upload_is_gone_downloads_its_indexed_text(shared_base, instance):
    stored_upload(instance, shared_base.top_file).unlink()

    with shared_base.reader.client() as client:
        original = client.get(f"/api/v1/files/{shared_base.top_file}/content")
        assert original.status_code == 404, original.text

        downloaded = client.get(f"/api/v1/files/{shared_base.top_file}/content/tides.txt")
    assert downloaded.status_code == 200, (
        f"a download whose upload is gone was refused instead of falling back to its text: "
        f"{downloaded.status_code} {downloaded.text}"
    )
    assert downloaded.text == "High tide at noon."


def test_a_file_whose_stored_upload_is_present_downloads_the_upload(shared_base):
    with shared_base.reader.client() as client:
        original = client.get(f"/api/v1/files/{shared_base.top_file}/content")
        downloaded = client.get(f"/api/v1/files/{shared_base.top_file}/content/tides.txt")
    assert original.status_code == 200 and original.text == "High tide at noon."
    assert downloaded.status_code == 200 and downloaded.text == "High tide at noon."


def save_embedding(client: httpx.Client, url: str) -> None:
    current = client.get(EMBEDDING_SETTINGS[0]).json()
    saved = client.post(
        EMBEDDING_SETTINGS[1],
        json={
            "RAG_EMBEDDING_ENGINE": "openai",
            "RAG_EMBEDDING_MODEL": current["RAG_EMBEDDING_MODEL"],
            "openai_config": {**current["openai_config"], "url": url},
        },
    )
    assert saved.status_code == 200, saved.text


@pytest.fixture
def failing_embeddings(admin, preserve, listener):
    """The embedding provider answers 500 until the test calls the returned function."""
    preserve(EMBEDDING_SETTINGS)
    # Retry-After: 0 avoids backoff sleeps while exercising the same 500 error path
    listener.route(
        "POST",
        "/v1/embeddings",
        (
            500,
            {"Content-Type": "application/json", "Retry-After": "0"},
            json.dumps({"error": {"message": "down"}}).encode(),
        ),
    )
    with admin.client() as client:
        working_url = client.get(EMBEDDING_SETTINGS[0]).json()["openai_config"]["url"]
        save_embedding(client, f"{listener.base_url}/v1")
        yield lambda: save_embedding(client, working_url)
        save_embedding(client, working_url)


def indexed_text(client: httpx.Client, file_id: str) -> str:
    read = client.get(f"/api/v1/files/{file_id}/data/content")
    assert read.status_code == 200, read.text
    return read.json()["content"]


def test_saving_indexed_text_while_embedding_fails_reports_the_failure(
    shared_base, failing_embeddings
):
    edit = {"content": "High tide moved to one."}
    with shared_base.writer.client() as client:
        saved = client.post(f"/api/v1/files/{shared_base.top_file}/data/content/update", json=edit)
        assert saved.status_code == 500, (
            "saving indexed text answered success although it could not be indexed: "
            f"{saved.status_code} {saved.text}"
        )
        assert "not fully indexed" in saved.json()["detail"]

        failing_embeddings()
        retried = client.post(
            f"/api/v1/files/{shared_base.top_file}/data/content/update", json=edit
        )
        assert retried.status_code == 200, retried.text
        assert indexed_text(client, shared_base.top_file) == edit["content"]


def reader_changes(base: SharedBase) -> list[tuple[str, str, str, dict | None]]:
    """Every change the browser offers on this base, as method, label, path and body."""
    prefix = f"/api/v1/knowledge/{base.id}"
    return [
        ("POST", "new folder", f"{prefix}/dirs/create", {"name": "Moorings", "parent_id": None}),
        ("POST", "rename folder", f"{prefix}/dirs/{base.harbour}/update", {"name": "Quay"}),
        ("POST", "move folder", f"{prefix}/dirs/{base.berths}/update", {"parent_id": None}),
        (
            "POST",
            "move file",
            f"{prefix}/file/move",
            {"file_id": base.top_file, "directory_id": base.berths},
        ),
        (
            "POST",
            "rename file",
            f"/api/v1/files/{base.top_file}/rename",
            {"filename": "renamed.txt"},
        ),
        (
            "POST",
            "edit text",
            f"/api/v1/files/{base.top_file}/data/content/update",
            {"content": "rewritten"},
        ),
        ("POST", "remove file", f"{prefix}/file/remove", {"file_id": base.nested_file}),
        ("DELETE", "delete folder", f"{prefix}/dirs/{base.harbour}/delete?move_files=false", None),
    ]


def snapshot(client: httpx.Client, base: SharedBase) -> dict:
    names = {
        file_id: client.get(f"/api/v1/files/{file_id}").json()["filename"]
        for file_id in (base.top_file, base.nested_file)
    }
    return {**tree(client, base.id), "names": names, "text": indexed_text(client, base.top_file)}


def test_a_reader_browses_the_folders_but_every_change_is_refused(shared_base, admin):
    with admin.client() as client:
        before = snapshot(client, shared_base)

    with shared_base.reader.client() as client:
        assert tree(client, shared_base.id) == {
            "folders": before["folders"],
            "files": before["files"],
        }
        assert indexed_text(client, shared_base.nested_file) == "Berth four takes the ferry."
        let_through = []
        for method, label, path, body in reader_changes(shared_base):
            answered = client.request(method, path, json=body)
            if answered.status_code not in REFUSED:
                let_through.append(f"{label}: {answered.status_code}")
    assert not let_through, f"a reader of the base was allowed to change it: {let_through}"

    with admin.client() as client:
        assert snapshot(client, shared_base) == before, "a refused change still altered the base"


def test_a_writer_may_make_every_change_the_browser_offers(shared_base, admin):
    with shared_base.writer.client() as client:
        for method, label, path, body in reader_changes(shared_base):
            answered = client.request(method, path, json=body)
            assert answered.status_code == 200, f"{label}: {answered.status_code} {answered.text}"

    with admin.client() as client:
        after = tree(client, shared_base.id)
    # Berths moved to the top level before Harbour was deleted, so it survives with the moved file
    assert sorted(after["folders"].values()) == [(None, "Berths"), (None, "Moorings")]
    assert after["files"] == {shared_base.top_file: shared_base.berths}


def test_a_stranger_cannot_list_the_base(shared_base, make_user):
    with make_user().client() as client:
        listed = client.get(f"/api/v1/knowledge/{shared_base.id}/files", params={"query": ".txt"})
    assert listed.status_code in REFUSED, listed.text


def upload_folder(
    client: httpx.Client, knowledge_id: str, folder: str, filename: str, text: str
) -> None:
    """Upload a local folder holding one file, the way the knowledge base's folder upload does."""
    checksum = hashlib.sha256(text.encode()).hexdigest()
    manifest = [{"filename": filename, "path": folder, "checksum": checksum, "size": len(text)}]
    diff = client.post(f"/api/v1/knowledge/{knowledge_id}/sync/diff", json={"manifest": manifest})
    assert diff.status_code == 200, diff.text
    folder_ids = dict(diff.json()["directory_map"])
    for path in diff.json()["mkdir"]:
        parent, _, name = path.rpartition("/")
        folder_ids[path] = create_folder(client, knowledge_id, name, folder_ids.get(parent))
    metadata = {
        "knowledge_id": knowledge_id,
        "directory_id": folder_ids[folder],
        "file_hash": checksum,
    }
    uploaded = client.post(
        "/api/v1/files/",
        params={"process_in_background": "false"},
        files={"file": (filename, text.encode(), "text/plain")},
        data={"metadata": json.dumps(metadata)},
    )
    assert uploaded.status_code == 200, uploaded.text


def stored_folder_names(instance, knowledge_id: str) -> list[str]:
    rows = read_rows(
        instance,
        "SELECT name FROM knowledge_directory WHERE knowledge_id = :id",
        {"id": knowledge_id},
    )
    return sorted(row["name"] for row in rows)


@pytest.mark.regression
def test_deleting_a_folder_deletes_its_subfolders_and_a_new_folder_of_that_name_shows(
    admin, instance
):
    with admin.client() as client:
        with knowledge_base(client, f"Atlas {uuid.uuid4().hex[:6]}") as knowledge_id:
            alps = create_folder(client, knowledge_id, "Alps")
            peaks = create_folder(client, knowledge_id, "Peaks", alps)
            glaciers = create_folder(client, knowledge_id, "Glaciers", peaks)
            delta = create_folder(client, knowledge_id, "Delta")
            estuary = create_folder(client, knowledge_id, "Estuary", delta)
            ice_file = add_text_file(client, knowledge_id, "ice.txt", "The glacier retreats.")
            assert move_file(client, knowledge_id, ice_file, glaciers).status_code == 200
            tide_file = add_text_file(client, knowledge_id, "tide.txt", "The tide comes in.")
            assert move_file(client, knowledge_id, tide_file, estuary).status_code == 200

            prefix = f"/api/v1/knowledge/{knowledge_id}/dirs"
            moved = client.delete(f"{prefix}/{alps}/delete", params={"move_files": "true"})
            assert moved.status_code == 200, moved.text
            dropped = client.delete(f"{prefix}/{delta}/delete", params={"move_files": "false"})
            assert dropped.status_code == 200, dropped.text

            assert tree(client, knowledge_id) == {"folders": {}, "files": {ice_file: None}}
            left_behind = stored_folder_names(instance, knowledge_id)
            assert left_behind == [], f"deleted folders' subfolders are still stored: {left_behind}"

            upload_folder(client, knowledge_id, "Estuary", "estuary-new.txt", "Fresh water.")

            browsed = tree(client, knowledge_id)
            assert sorted(browsed["folders"].values()) == [(None, "Estuary")], (
                f"the uploaded folder does not show at the top level: {browsed['folders']}"
            )
            [new_folder] = browsed["folders"]
            new_file = next(
                (file_id for file_id, folder in browsed["files"].items() if folder == new_folder),
                None,
            )
            assert new_file, f"the uploaded file is not in the folder Estuary: {browsed['files']}"
            total = listing(client, knowledge_id)["total"]
            assert total == len(browsed["files"]) == 2, (
                f"the base counts {total} files, browsing reaches {len(browsed['files'])}"
            )
            assert search_paths(client, knowledge_id) == {
                "ice.txt": (None, ""),
                "estuary-new.txt": (new_folder, "Estuary"),
            }
            assert stored_folder_names(instance, knowledge_id) == ["Estuary"]


def upload_into(
    client: httpx.Client,
    knowledge_id: str,
    filename: str,
    text: str,
    folder: str | None = None,
) -> dict:
    """Upload a text file directly into a knowledge base folder and return the stored file."""
    metadata = {"knowledge_id": knowledge_id, "directory_id": folder}
    uploaded = client.post(
        "/api/v1/files/",
        params={"process_in_background": "false"},
        files={"file": (filename, text.encode(), "text/plain")},
        data={"metadata": json.dumps(metadata)},
    )
    assert uploaded.status_code == 200, f"uploading {filename} failed: {uploaded.text}"
    return uploaded.json()


def failed_uploads(client: httpx.Client, knowledge_id: str) -> list[dict]:
    listed = client.get(f"/api/v1/knowledge/{knowledge_id}/files/failed")
    assert listed.status_code == 200, listed.text
    return listed.json()


def wait_for_next_second(previous_created_at: int) -> None:
    # created_at has 1s granularity, so a follow-up upload needs a later epoch second
    remaining = previous_created_at + 1.02 - time.time()
    if remaining > 0:
        time.sleep(remaining)


def test_failed_uploads_appear_with_error_until_superseded_or_deleted(
    shared_base, admin, failing_embeddings, listener
):
    with admin.client() as client:
        in_folder = upload_into(
            client, shared_base.id, "manifest.txt", "Berth cargo list.", shared_base.berths
        )
        at_root = upload_into(client, shared_base.id, "discard.txt", "Temporary draft.")
        assert in_folder["data"]["status"] == "failed", in_folder
        assert at_root["data"]["status"] == "failed", at_root

        failed = failed_uploads(client, shared_base.id)
        by_id = {entry["id"]: entry for entry in failed}
        assert set(by_id) == {in_folder["id"], at_root["id"]}, (
            f"failed uploads did not match expected rows: {failed}"
        )
        for entry in failed:
            error = entry["data"]["error"]
            assert entry["data"]["status"] == "failed", entry
            assert "500" in error, f"failed upload error did not report the 500 failure: {error!r}"
            assert str(listener.port) not in error, (
                f"failed upload error leaked the embedding service address: {error!r}"
            )
        assert by_id[in_folder["id"]]["meta"]["data"]["directory_id"] == shared_base.berths

        root_ids = {
            entry["id"] for entry in listing(client, shared_base.id, directory_id="")["items"]
        }
        folder_ids = {
            entry["id"]
            for entry in listing(client, shared_base.id, directory_id=shared_base.berths)["items"]
        }
        assert at_root["id"] not in root_ids, "a failed upload appeared in the root file listing"
        assert in_folder["id"] not in folder_ids, "a failed upload appeared in the folder listing"

        deleted = client.delete(f"/api/v1/files/{at_root['id']}")
        assert deleted.status_code == 200, deleted.text
        assert [entry["id"] for entry in failed_uploads(client, shared_base.id)] == [
            in_folder["id"]
        ], "deleting a failed upload did not remove it from /files/failed"
        assert client.get(f"/api/v1/files/{at_root['id']}").status_code == 404

        failing_embeddings()
        wait_for_next_second(in_folder["created_at"])

        other_folder_retry = upload_into(
            client, shared_base.id, "manifest.txt", "Root copy of manifest."
        )
        assert other_folder_retry["data"]["status"] == "completed", other_folder_retry
        assert [entry["id"] for entry in failed_uploads(client, shared_base.id)] == [
            in_folder["id"]
        ], "uploading the same name into another folder hid the failure in Berths"

        same_folder_retry = upload_into(
            client, shared_base.id, "manifest.txt", "Berth cargo list v2.", shared_base.berths
        )
        assert same_folder_retry["data"]["status"] == "completed", same_folder_retry
        assert failed_uploads(client, shared_base.id) == [], (
            "re-uploading the same file into the same folder did not hide the superseded failure"
        )
        refreshed_ids = {
            entry["id"]
            for entry in listing(client, shared_base.id, directory_id=shared_base.berths)["items"]
        }
        assert same_folder_retry["id"] in refreshed_ids

        # A newer failure after a successful upload must appear without reviving the older one
        save_embedding(client, f"{listener.base_url}/v1")
        wait_for_next_second(same_folder_retry["created_at"])
        later_failure = upload_into(
            client, shared_base.id, "manifest.txt", "Berth cargo list v3.", shared_base.berths
        )
        assert later_failure["data"]["status"] == "failed", later_failure
        assert [entry["id"] for entry in failed_uploads(client, shared_base.id)] == [
            later_failure["id"]
        ], "a failure newer than the linked file did not show alone in /files/failed"


def test_failed_uploads_enforce_access_control_and_owner_scoping(
    shared_base, admin, make_user, failing_embeddings
):
    stranger = make_user()
    with admin.client() as client:
        owner_failed = upload_into(client, shared_base.id, "owner-log.txt", "Owner notes.")
        assert owner_failed["data"]["status"] == "failed", owner_failed
        missing = client.get(f"/api/v1/knowledge/missing-{uuid.uuid4().hex[:8]}/files/failed")
        assert missing.status_code == 404, missing.text

    with shared_base.writer.client() as client:
        writer_failed = upload_into(client, shared_base.id, "writer-log.txt", "Writer notes.")
        assert writer_failed["data"]["status"] == "failed", writer_failed

    with stranger.client() as client:
        listed = client.get(f"/api/v1/knowledge/{shared_base.id}/files/failed")
        assert listed.status_code in REFUSED, (
            f"a user without access listed failed uploads on a private base: {listed.status_code}"
        )
        for target_id in (owner_failed["id"], writer_failed["id"]):
            deleted = client.delete(f"/api/v1/files/{target_id}")
            assert deleted.status_code in REFUSED, (
                f"a user without access deleted a failed upload: {deleted.status_code}"
            )

    with shared_base.reader.client() as client:
        assert failed_uploads(client, shared_base.id) == [], (
            "a reader saw another user's failed uploads in /files/failed"
        )
        for target_id in (owner_failed["id"], writer_failed["id"]):
            deleted = client.delete(f"/api/v1/files/{target_id}")
            assert deleted.status_code in REFUSED, (
                f"a reader without write access deleted a failed upload: {deleted.status_code}"
            )
        uploaded = client.post(
            "/api/v1/files/",
            params={"process_in_background": "false"},
            files={"file": ("reader-attempt.txt", b"Blocked.", "text/plain")},
            data={"metadata": json.dumps({"knowledge_id": shared_base.id})},
        )
        assert uploaded.status_code in REFUSED, (
            f"a reader without write access uploaded into a shared base: {uploaded.status_code}"
        )

    with shared_base.writer.client() as client:
        assert [entry["id"] for entry in failed_uploads(client, shared_base.id)] == [
            writer_failed["id"]
        ], "a writer saw another user's failed uploads instead of only their own"
        refused = client.delete(f"/api/v1/files/{owner_failed['id']}")
        assert refused.status_code in REFUSED, (
            f"a writer deleted the owner's unlinked failed upload: {refused.status_code}"
        )
        assert client.delete(f"/api/v1/files/{writer_failed['id']}").status_code == 200
        assert failed_uploads(client, shared_base.id) == []

    with admin.client() as client:
        assert [entry["id"] for entry in failed_uploads(client, shared_base.id)] == [
            owner_failed["id"]
        ], "owner's failed upload disappeared or included another user's failure"
        assert client.delete(f"/api/v1/files/{owner_failed['id']}").status_code == 200
        assert failed_uploads(client, shared_base.id) == []
