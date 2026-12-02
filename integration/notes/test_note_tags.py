"""Journey: tagging notes, filtering the Notes list by tag and sharing tags with chats.

Since v0.13.5 a note carries the same tags as the owner's chats (open-webui/open-webui#34787). A tag
is added with `POST /api/v1/notes/{id}/tags`, recoloured with `PATCH` and removed with `DELETE`;
the Notes list reads each note's tags with its rows, the tag filter's choices and counts from
`GET /api/v1/notes/tags`, and filters with `tag_ids` on `GET /api/v1/notes/search`, where `none`
names the untagged notes and more than 50 tags are refused. A tag is one per account across notes
and chats, so its colour is shared and removing it from a note leaves it on the chats.

Discriminates: passes on dev 1c7d79a6e; in a backend copy, the search ignoring `tag_ids` turned
the filter test red, the 50 tag limit removed turned the limit test red, the search answer dropping
the note's tags turned the journey test red, and a tag counted as used only by notes, so removing
it from a note deleted it, turned the sharing test red.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import grant
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _create_note(owner: Actor, title: str, grants: list[dict] | None = None) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": title,
                "data": {"content": {"md": title}},
                "access_grants": grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _tag(client: httpx.Client, method: str, path: str, **body) -> list[dict]:
    answered = client.request(method, path, json=body)
    assert answered.status_code == 200, f"{method} {path} {body}: {answered.text}"
    return answered.json()


def _colours(tags: list[dict]) -> dict[str, str | None]:
    """Tag name to colour, from a resource's tags or the list's tag counts."""
    return {tag["name"]: tag.get("color") or (tag.get("meta") or {}).get("color") for tag in tags}


def _listed_row(client: httpx.Client, note_id: str, **params) -> dict | None:
    found = client.get("/api/v1/notes/search", params=params)
    assert found.status_code == 200, found.text
    return next((item for item in found.json()["items"] if item["id"] == note_id), None)


def _listed_ids(client: httpx.Client, **params) -> set[str]:
    found = client.get("/api/v1/notes/search", params=params)
    assert found.status_code == 200, found.text
    return {item["id"] for item in found.json()["items"]}


def test_a_note_tag_is_added_recoloured_listed_and_removed(make_user):
    owner, reader = make_user(), make_user()
    note_id = _create_note(owner, "Ferry timetable", [grant("user", reader.id, "read")])
    name = f"Field Work {uuid.uuid4().hex[:6]}"
    tags_path = f"/api/v1/notes/{note_id}/tags"

    with owner.client() as client:
        added = _tag(client, "POST", tags_path, name=name)
        recoloured = _tag(client, "PATCH", tags_path, name=name, color="blue")
        stored = _tag(client, "GET", tags_path)
        row = _listed_row(client, note_id)
        counts = _tag(client, "GET", "/api/v1/notes/tags")
        refused_none = client.post(tags_path, json={"name": "None"})

    assert [tag["name"] for tag in added] == [name], f"the added tag is not on the note: {added}"
    assert _colours(recoloured) == _colours(stored) == {name: "blue"}, (
        f"the note's tag did not keep its colour: {stored}"
    )
    assert row is not None and _colours(row.get("tags") or []) == {name: "blue"}, (
        f"the Notes list row does not show the note's tag: {row}"
    )
    counted = {tag["name"]: (tag["count"], tag.get("color")) for tag in counts}
    assert counted == {name: (1, "blue")}, f"the tag filter does not offer the tag: {counts}"
    assert refused_none.status_code == 400, (
        f"a tag named None, the filter's name for untagged notes, was accepted: "
        f"{refused_none.status_code} {refused_none.text}"
    )

    with reader.client() as client:
        assert [tag["name"] for tag in _tag(client, "GET", tags_path)] == [name]
        by_reader = client.post(tags_path, json={"name": "Reader's own"})
    assert by_reader.status_code == 403, (
        f"a reader of the note tagged it: {by_reader.status_code} {by_reader.text}"
    )

    with owner.client() as client:
        removed = _tag(client, "DELETE", tags_path, name=name)
        row = _listed_row(client, note_id)
        counts = _tag(client, "GET", "/api/v1/notes/tags")

    assert removed == [], f"the removed tag is still on the note: {removed}"
    assert row is not None and not row.get("tags"), f"the list row still shows the tag: {row}"
    assert counts == [], f"the tag filter still offers the removed tag: {counts}"


def test_the_list_filters_by_tag_and_shows_untagged_notes(make_user):
    owner = make_user()
    suffix = uuid.uuid4().hex[:6]
    harbour, garden = f"Harbour {suffix}", f"Garden {suffix}"
    ids = {
        "harbour": _create_note(owner, "Tide tables"),
        "garden": _create_note(owner, "Seed order"),
        "both": _create_note(owner, "Weekend plan"),
        "untagged": _create_note(owner, "Loose thoughts"),
    }
    with owner.client() as client:
        _tag(client, "POST", f"/api/v1/notes/{ids['harbour']}/tags", name=harbour)
        _tag(client, "POST", f"/api/v1/notes/{ids['garden']}/tags", name=garden)
        _tag(client, "POST", f"/api/v1/notes/{ids['both']}/tags", name=harbour)
        _tag(client, "POST", f"/api/v1/notes/{ids['both']}/tags", name=garden)
        counts = {tag["name"]: tag["count"] for tag in _tag(client, "GET", "/api/v1/notes/tags")}
        harbour_id, garden_id = (
            tag["id"] for tag in _tag(client, "GET", f"/api/v1/notes/{ids['both']}/tags")
        )
        by_filter = {
            "harbour": _listed_ids(client, tag_ids=[harbour_id]),
            "either": _listed_ids(client, tag_ids=[harbour_id, garden_id]),
            "untagged": _listed_ids(client, tag_ids=["none"]),
            "untagged or garden": _listed_ids(client, tag_ids=["none", garden_id]),
        }

    names = {note_id: label for label, note_id in ids.items()}
    listed = {label: {names[note_id] for note_id in found} for label, found in by_filter.items()}
    assert counts == {harbour: 2, garden: 2}, f"the tag filter's counts are wrong: {counts}"
    assert listed == {
        "harbour": {"harbour", "both"},
        "either": {"harbour", "garden", "both"},
        "untagged": {"untagged"},
        "untagged or garden": {"untagged", "garden", "both"},
    }, f"a tag filter listed the wrong notes: {listed}"


def test_a_filter_of_more_than_50_tags_is_refused(make_user):
    owner = make_user()
    note_id = _create_note(owner, "Many filters")
    with owner.client() as client:
        _tag(client, "POST", f"/api/v1/notes/{note_id}/tags", name="tag 0")
        fifty = client.get(
            "/api/v1/notes/search", params={"tag_ids": [f"tag_{n}" for n in range(50)]}
        )
        fifty_one = client.get(
            "/api/v1/notes/search", params={"tag_ids": [f"tag_{n}" for n in range(51)]}
        )

    assert fifty.status_code == 200, f"a filter of 50 tags was refused: {fifty.text}"
    assert [item["id"] for item in fifty.json()["items"]] == [note_id], fifty.text
    assert fifty_one.status_code == 422, (
        f"a filter of 51 tags was not refused: {fifty_one.status_code} {fifty_one.text}"
    )


def test_notes_and_chats_share_one_tag_and_its_colour(make_user):
    owner = make_user()
    name = f"Project {uuid.uuid4().hex[:6]}"
    note_id = _create_note(owner, "Kickoff notes")
    with owner.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": {"title": "Kickoff chat"}})
        assert created.status_code == 200, created.text
        chat_tags = f"/api/v1/chats/{created.json()['id']}/tags"
        note_tags = f"/api/v1/notes/{note_id}/tags"

        _tag(client, "POST", chat_tags, name=name)
        _tag(client, "PATCH", chat_tags, name=name, color="green")
        on_note = _tag(client, "POST", note_tags, name=name)
        _tag(client, "PATCH", note_tags, name=name, color="purple")
        on_chat = _tag(client, "GET", chat_tags)
        account_tags = [tag["name"] for tag in _tag(client, "GET", "/api/v1/chats/all/tags")]
        _tag(client, "DELETE", note_tags, name=name)
        kept_on_chat = _tag(client, "GET", chat_tags)
        kept_on_account = [tag["name"] for tag in _tag(client, "GET", "/api/v1/chats/all/tags")]

    assert _colours(on_note) == {name: "green"}, (
        f"the chat's tag added to a note lost the colour it has on the chat: {on_note}"
    )
    assert _colours(on_chat) == {name: "purple"}, (
        f"recolouring the tag on a note did not recolour it on the chat: {on_chat}"
    )
    assert account_tags.count(name) == 1, (
        f"the account holds the tag more than once: {account_tags}"
    )
    assert _colours(kept_on_chat) == {name: "purple"}, (
        f"removing the tag from the note took it off the chat: {kept_on_chat}"
    )
    assert name in kept_on_account, f"removing the tag from the note deleted it: {kept_on_account}"
