"""Journey: a page's version history, kept, looked through and restored.

Since dev 71dae0210 a page keeps a version of its text when everyone stops editing it live (the
last editor leaves the page or closes the tab) and before something replaces it from outside the
editor (an API client, the model or a restore). The editor's Version history lists the open
page's versions newest first from `GET /api/v1/notes/{id}/history?page_id=`, shows one from
`GET .../history/{history_id}` and puts it back with `POST .../history/{history_id}/restore`,
which keeps the text it replaces as a version too. Anyone who may open the note may look through
its versions; only those who may edit it restore one.

Discriminates: journey. In backend copies of dev 55b4ea435: the replacement no longer keeping the
old text turns the replace, page and access tests red; the versions listed oldest first turns the
replace test red; the restore not checking write access turns the access test red; the leave and
the disconnect no longer keeping the page turn the live tests red.
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from harness.access import grant
from harness.actors import Actor
from harness.socket_client import connected

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

SAVE_WAIT = 10.0
CLOSE_SETTLE = 1.0


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _note(owner: Actor, text: str, grants: list[dict] | None = None) -> str:
    body = {
        "title": f"Draft {uuid.uuid4().hex[:6]}",
        "data": {"content": {"md": text}},
        "access_grants": grants or [],
    }
    with owner.client() as client:
        return _ok(client.post("/api/v1/notes/create", json=body))["id"]


def _replace(actor: Actor, note_id: str, text: str, page_id: str | None = None) -> None:
    body = {"data": {"content": {"md": text}}, **({"page_id": page_id} if page_id else {})}
    with actor.client() as client:
        _ok(client.post(f"/api/v1/notes/{note_id}/update", json=body))


def _page_text(actor: Actor, note_id: str, page_id: str = "main") -> str:
    with actor.client() as client:
        pages = _ok(client.get(f"/api/v1/notes/{note_id}"))["data"]["pages"]
    return next(page for page in pages if page["id"] == page_id)["content"]["md"]


def _versions(actor: Actor, note_id: str, page_id: str = "main") -> list[dict]:
    with actor.client() as client:
        return _ok(client.get(f"/api/v1/notes/{note_id}/history", params={"page_id": page_id}))


def _version_texts(actor: Actor, note_id: str, page_id: str = "main") -> list[str]:
    """The page's versions as the history lists them, each opened for its text."""
    texts = []
    with actor.client() as client:
        for version in _versions(actor, note_id, page_id):
            opened = _ok(client.get(f"/api/v1/notes/{note_id}/history/{version['id']}"))
            texts.append(opened["snapshot"]["md"])
    return texts


def _add_page(owner: Actor, note_id: str, title: str) -> str:
    page_id = str(uuid.uuid4())
    with owner.client() as client:
        revision = _ok(client.get(f"/api/v1/notes/{note_id}"))["data"]["pages_revision"]
        operation = {"action": "create", "new_id": page_id, "title": title, "revision": revision}
        _ok(client.post(f"/api/v1/notes/{note_id}/pages/update", json=operation))
    return page_id


def test_replacing_a_page_keeps_the_old_text_and_a_restore_brings_it_back(make_user):
    owner = make_user()
    note_id = _note(owner, "first draft")
    _replace(owner, note_id, "second draft")
    _replace(owner, note_id, "third draft")

    versions = _versions(owner, note_id)
    assert _version_texts(owner, note_id) == ["second draft", "first draft"], (
        "the replaced texts are not kept as versions, newest first"
    )
    created = [version["created_at"] for version in versions]
    assert created == sorted(created, reverse=True), f"versions are not newest first: {versions}"

    with owner.client() as client:
        restored = client.post(f"/api/v1/notes/{note_id}/history/{versions[-1]['id']}/restore")
    assert restored.status_code == 200, (
        f"restoring a version: {restored.status_code} {restored.text}"
    )

    assert _page_text(owner, note_id) == "first draft", "the restore did not bring the text back"
    assert _version_texts(owner, note_id) == ["third draft", "second draft", "first draft"], (
        "the text the restore replaced is not kept as the newest version"
    )


def test_each_page_keeps_versions_of_its_own(make_user):
    owner = make_user()
    note_id = _note(owner, "route via the coast")
    packing = _add_page(owner, note_id, "Packing")
    _replace(owner, note_id, "socks", page_id=packing)
    _replace(owner, note_id, "socks and boots", page_id=packing)
    _replace(owner, note_id, "route inland", page_id="main")

    assert _version_texts(owner, note_id, packing) == ["socks"], (
        "the page's history holds other text than the page's own"
    )
    assert _version_texts(owner, note_id, "main") == ["route via the coast"], (
        "the first page's history holds other text than the page's own"
    )

    with owner.client() as client:
        version_id = _versions(owner, note_id, packing)[0]["id"]
        _ok(client.post(f"/api/v1/notes/{note_id}/history/{version_id}/restore"))
    assert (_page_text(owner, note_id, packing), _page_text(owner, note_id)) == (
        "socks",
        "route inland",
    ), "restoring a page's version changed another page or left the page as it was"


def test_a_reader_looks_through_versions_but_only_an_editor_restores_one(make_user):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    grants = [
        grant("user", reader.id, "read"),
        grant("user", writer.id, "read"),
        grant("user", writer.id, "write"),
    ]
    note_id = _note(owner, "agreed budget", grants)
    _replace(owner, note_id, "changed budget")
    version_id = _versions(owner, note_id)[0]["id"]
    version = f"/api/v1/notes/{note_id}/history/{version_id}"

    assert _version_texts(reader, note_id) == ["agreed budget"], (
        "a reader cannot look through versions"
    )
    with reader.client() as client:
        by_reader = client.post(f"{version}/restore")
    with stranger.client() as client:
        stranger_answers = {
            "list": client.get(f"/api/v1/notes/{note_id}/history", params={"page_id": "main"}),
            "open": client.get(version),
            "restore": client.post(f"{version}/restore"),
        }
    assert by_reader.status_code == 403, (
        f"a reader restored a version: {by_reader.status_code} {by_reader.text}"
    )
    assert {name: answer.status_code for name, answer in stranger_answers.items()} == {
        "list": 403,
        "open": 403,
        "restore": 403,
    }, f"an account the note is not shared with reached its versions: {stranger_answers}"
    assert _page_text(owner, note_id) == "changed budget", "a refused restore changed the page"

    with writer.client() as client:
        _ok(client.post(f"{version}/restore"))
    assert _page_text(owner, note_id) == "agreed budget", "an editor's restore did not take"

    other_note = _note(owner, "another note")
    with owner.client() as client:
        elsewhere = client.post(f"/api/v1/notes/{other_note}/history/{version_id}/restore")
    assert elsewhere.status_code == 404, (
        f"a version of one note was restored into another: {elsewhere.status_code} {elsewhere.text}"
    )
    assert _page_text(owner, other_note) == "another note"


def _wait_until_saved(owner: Actor, note_id: str, text: str) -> None:
    deadline = time.monotonic() + SAVE_WAIT
    while _page_text(owner, note_id) != text:
        assert time.monotonic() < deadline, f"the live edit {text!r} was never saved"
        time.sleep(0.2)


def _wait_for_versions(owner: Actor, note_id: str, count: int) -> list[str]:
    """The page's version texts once there are `count`, or as they are when the wait ends."""
    deadline = time.monotonic() + SAVE_WAIT
    texts = _version_texts(owner, note_id)
    while len(texts) < count and time.monotonic() < deadline:
        time.sleep(0.2)
        texts = _version_texts(owner, note_id)
    return texts


@pytest.mark.parametrize("goes", ["leaves the page", "closes the tab"])
def test_the_last_editor_going_keeps_the_live_page_as_a_version(make_user, goes):
    owner, colleague = make_user(), make_user()
    note_id = _note(
        owner, "", [grant("user", colleague.id, "read"), grant("user", colleague.id, "write")]
    )
    text = f"typed live {uuid.uuid4().hex[:6]}"

    with connected(owner) as owner_tab:
        owner_tab.join_note(note_id)
        with connected(colleague) as colleague_tab:
            colleague_tab.join_note(note_id)
            colleague_tab.edit_note(note_id, text)
            _wait_until_saved(owner, note_id, text)
            if goes == "leaves the page":
                colleague_tab.call("ydoc:document:leave", {"document_id": f"note:{note_id}"})
        if goes == "closes the tab":
            # the server handles a closed tab after the client is gone; nothing may follow
            time.sleep(CLOSE_SETTLE)
        assert _versions(owner, note_id) == [], (
            "a version was kept while another editor still had the page open"
        )
        if goes == "leaves the page":
            owner_tab.call("ydoc:document:leave", {"document_id": f"note:{note_id}"})
            assert _version_texts(owner, note_id) == [text], (
                "the page was not kept as a version when its last editor left"
            )

    assert _wait_for_versions(owner, note_id, 1) == [text], (
        f"the page was not kept as a version once its last editor {goes}"
    )

    with connected(owner) as owner_tab:
        owner_tab.join_note(note_id)
        owner_tab.call("ydoc:document:leave", {"document_id": f"note:{note_id}"})
    assert _version_texts(owner, note_id) == [text], (
        "opening and leaving the page without a change kept another version"
    )
