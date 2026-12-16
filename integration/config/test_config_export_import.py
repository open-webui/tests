"""Journey: exporting the settings and importing them back, the way the admin settings page does.

The export is every stored setting by key. Importing it after a setting has changed puts the
exported value back, both in a fresh export and on the route that serves the setting. An import
whose body is not `{"config": {key: value}}` is refused before anything is stored, so the
settings read the same after it as before. Fix 6e9ee5f483 (open-webui/open-webui#36497) builds the
SQLite database download through SQLite's online backup API instead of sending the live file from
disk, so recent WAL writes appear in the downloaded database and the live database stays intact.

Discriminates: in a backend copy, `import_config` not calling `Config.upsert` turns
`test_importing_an_export_puts_a_changed_setting_back` red, and `import_config` upserting the
raw request body before validating it turns that test and every case of
`test_a_malformed_import_is_refused_and_changes_nothing` red (the junk is stored).
`test_sqlite_database_download_includes_recent_wal_changes` passes on fix 6e9ee5f483
(open-webui/open-webui#36497) and fails on dev 73cc89edb8 (the downloaded SQLite file misses
uncheckpointed WAL writes).
"""

from __future__ import annotations

import contextlib
import sqlite3
import uuid
from pathlib import Path

import httpx
import pytest

from harness import backends

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

EXPORT, IMPORT, BANNERS = (
    "/api/v1/configs/export",
    "/api/v1/configs/import",
    "/api/v1/configs/banners",
)
DB_DOWNLOAD = "/api/v1/utils/db/download"
CHATS_NEW = "/api/v1/chats/new"
SQLITE_MAGIC = b"SQLite format 3\x00"

CHANGED_BANNER = {
    "id": "export-import",
    "type": "info",
    "title": "Changed after the export",
    "content": "set between the export and the import",
    "dismissible": True,
    "timestamp": 1767225600,
}


def _export(client: httpx.Client) -> dict:
    exported = client.get(EXPORT)
    assert exported.status_code == 200, exported.text
    return exported.json()


@pytest.fixture
def admin_client(admin):
    """The admin's client; settings a test left changed are imported back as exported."""
    with admin.client() as client:
        snapshot = _export(client)
        yield client
        if _export(client) != snapshot:
            restored = client.post(IMPORT, json={"config": snapshot})
            assert restored.status_code == 200, restored.text


def test_importing_an_export_puts_a_changed_setting_back(admin_client):
    exported = _export(admin_client)
    changed = admin_client.post(BANNERS, json={"banners": [CHANGED_BANNER]})
    assert changed.status_code == 200, changed.text
    assert _export(admin_client) != exported

    imported = admin_client.post(IMPORT, json={"config": exported})

    assert imported.status_code == 200, imported.text
    assert _export(admin_client) == exported
    banners = admin_client.get(BANNERS)
    assert banners.status_code == 200, banners.text
    assert banners.json() == exported["ui.banners"]


def _unwrapped(exported: dict) -> dict:
    return {**exported, "ui.banners": [CHANGED_BANNER]}


def _pairs(exported: dict) -> dict:
    return {"config": [["ui.banners", [CHANGED_BANNER]]]}


def _text(exported: dict) -> dict:
    return {"config": "ui.banners=changed"}


@pytest.mark.parametrize(
    "malformed",
    [_unwrapped, _pairs, _text],
    ids=["export-without-config-wrapper", "config-as-pairs", "config-as-text"],
)
def test_a_malformed_import_is_refused_and_changes_nothing(admin_client, malformed):
    exported = _export(admin_client)

    refused = admin_client.post(IMPORT, json=malformed(exported))

    assert refused.status_code == 422, refused.text
    assert _export(admin_client) == exported


def _create_chat(client: httpx.Client, title: str) -> dict:
    created = client.post(CHATS_NEW, json={"chat": {"title": title}})
    assert created.status_code == 200, f"creating chat {title!r} failed: {created.text}"
    return created.json()


def _download_sqlite(admin_client: httpx.Client, destination: Path) -> Path:
    response = admin_client.get(DB_DOWNLOAD)
    assert response.status_code == 200, (
        f"admin database download failed: HTTP {response.status_code} {response.text}"
    )
    assert response.content.startswith(SQLITE_MAGIC), (
        f"database download did not return a SQLite file: header={response.content[:32]!r}"
    )
    disposition = response.headers.get("content-disposition", "")
    assert "webui.db" in disposition, f"unexpected Content-Disposition header: {disposition!r}"
    destination.write_bytes(response.content)
    return destination


def _inspect_sqlite(
    path: Path, chat_ids: list[str], user_id: str
) -> tuple[list[tuple[str]], dict[str, str], str | None]:
    placeholders = ", ".join("?" for _ in chat_ids)
    with contextlib.closing(sqlite3.connect(str(path))) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchall()
        chats = dict(
            connection.execute(
                f"SELECT id, title FROM chat WHERE id IN ({placeholders})",
                chat_ids,
            ).fetchall()
        )
        user_row = connection.execute(
            "SELECT email FROM user WHERE id = ?",
            (user_id,),
        ).fetchone()
    return integrity, chats, user_row[0] if user_row else None


@pytest.mark.regression
def test_sqlite_database_download_includes_recent_wal_changes(instance, admin, make_user, tmp_path):
    """open-webui/open-webui#36497: SQLite database download must include recent WAL writes."""
    regular_user = make_user()

    signed_out = httpx.get(f"{instance.base_url}{DB_DOWNLOAD}", timeout=30.0)
    assert signed_out.status_code in (401, 403), (
        f"signed-out request was not refused on {DB_DOWNLOAD}: HTTP {signed_out.status_code}"
    )
    assert not signed_out.content.startswith(SQLITE_MAGIC)

    with regular_user.client() as user_client:
        forbidden = user_client.get(DB_DOWNLOAD)
    assert forbidden.status_code in (401, 403), (
        f"regular user was not refused on {DB_DOWNLOAD}: HTTP {forbidden.status_code}"
    )
    assert not forbidden.content.startswith(SQLITE_MAGIC)

    if backends.on_postgres(instance):
        with admin.client() as admin_client:
            rejected = admin_client.get(DB_DOWNLOAD)
        assert rejected.status_code == 400, (
            f"non-SQLite database download should return 400: "
            f"HTTP {rejected.status_code} {rejected.text}"
        )
        assert not rejected.content.startswith(SQLITE_MAGIC)
        return

    tag = uuid.uuid4().hex[:8]
    first_title = f"WAL marker one {tag}"
    second_title = f"WAL marker two {tag}"
    third_title = f"WAL marker after download {tag}"

    # Two consecutive writes guarantee the latest row stays uncheckpointed in webui.db-wal.
    with regular_user.client() as user_client:
        first_chat = _create_chat(user_client, first_title)
        second_chat = _create_chat(user_client, second_title)

    wal_file = instance.data_dir / "webui.db-wal"
    assert wal_file.is_file() and wal_file.stat().st_size > 0, (
        "expected an active non-empty SQLite WAL before downloading the database"
    )

    with admin.client() as admin_client:
        first_download = _download_sqlite(admin_client, tmp_path / "first.db")

    integrity, downloaded_chats, downloaded_email = _inspect_sqlite(
        first_download,
        [first_chat["id"], second_chat["id"]],
        regular_user.id,
    )
    assert integrity == [("ok",)], (
        f"downloaded SQLite database failed integrity check "
        f"(open-webui/open-webui#36497): {integrity!r}"
    )
    assert downloaded_chats == {
        first_chat["id"]: first_title,
        second_chat["id"]: second_title,
    }, (
        f"downloaded SQLite database missed recent WAL-written chats "
        f"(open-webui/open-webui#36497): got {downloaded_chats!r}"
    )
    assert downloaded_email == regular_user.email, (
        f"downloaded SQLite database missed newly created user {regular_user.email!r} "
        f"(open-webui/open-webui#36497): got {downloaded_email!r}"
    )

    # The live instance stays readable and writable after a download, and later downloads see it.
    with regular_user.client() as user_client:
        for chat_id, expected_title in (
            (first_chat["id"], first_title),
            (second_chat["id"], second_title),
        ):
            fetched = user_client.get(f"/api/v1/chats/{chat_id}")
            assert fetched.status_code == 200, fetched.text
            assert fetched.json()["title"] == expected_title
        third_chat = _create_chat(user_client, third_title)

    with admin.client() as admin_client:
        second_download = _download_sqlite(admin_client, tmp_path / "second.db")

    second_integrity, second_chats, second_email = _inspect_sqlite(
        second_download,
        [first_chat["id"], second_chat["id"], third_chat["id"]],
        regular_user.id,
    )
    assert second_integrity == [("ok",)], (
        f"second downloaded SQLite database failed integrity check "
        f"(open-webui/open-webui#36497): {second_integrity!r}"
    )
    assert second_chats == {
        first_chat["id"]: first_title,
        second_chat["id"]: second_title,
        third_chat["id"]: third_title,
    }, (
        f"second downloaded SQLite database missed post-download WAL writes "
        f"(open-webui/open-webui#36497): got {second_chats!r}"
    )
    assert second_email == regular_user.email
