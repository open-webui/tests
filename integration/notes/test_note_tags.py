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

Since dev 71dae0210 a `#tag` written in a page's text tags the note, as in Obsidian: letters,
digits, `_`, `-` and `/` for nesting, never digits alone, and never inside code, a heading mark
or a web address. Taking it out of the text takes the tag off again, but never a tag added by
hand, even one the text also named. A tag typed in the live editor, also by someone the note is
shared with, tags the owner's note the same way. The search takes `tag:name`, which also finds
the nested `name/child` tags. In backend copies of dev 55b4ea435, the update no longer removing
text tags turns the text test red, the update also removing tags added by hand turns it red too,
`tag:` matching only the exact tag turns it red, and text tags read only when the note is created
turn the live test red.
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


def _tag_names(actor: Actor, note_id: str) -> set[str]:
    with actor.client() as client:
        return {tag["name"] for tag in _tag(client, "GET", f"/api/v1/notes/{note_id}/tags")}


def _write(actor: Actor, note_id: str, text: str) -> None:
    with actor.client() as client:
        written = client.post(
            f"/api/v1/notes/{note_id}/update", json={"data": {"content": {"md": text}}}
        )
    assert written.status_code == 200, written.text


def test_tags_written_in_the_text_follow_the_text_and_tags_added_by_hand_stay(make_user):
    owner = make_user()
    suffix = uuid.uuid4().hex[:6]
    nested, urgent, reviewed = f"project{suffix}/alpha", f"Urgent{suffix}", f"Reviewed{suffix}"
    not_tags = (
        "`#in-code` and #2026 and https://example.com/page#section\n\n"
        "# Heading\n\n```\n#in-block\n```"
    )
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": "Launch",
                "data": {"content": {"md": f"Plan the #{nested} launch, #{urgent}.\n\n{not_tags}"}},
            },
        )
    assert created.status_code == 200, created.text
    note_id = created.json()["id"]

    assert _tag_names(owner, note_id) == {nested, urgent}, (
        "the tags written in the text are not exactly the note's tags"
    )
    with owner.client() as client:
        found = {
            query: _listed_ids(client, query=query)
            for query in (f"tag:project{suffix}", f"tag:{nested}", f"tag:proj{suffix}", "tag:alpha")
        }
        _tag(client, "POST", f"/api/v1/notes/{note_id}/tags", name=reviewed)
    assert {query: note_id in ids for query, ids in found.items()} == {
        f"tag:project{suffix}": True,
        f"tag:{nested}": True,
        f"tag:proj{suffix}": False,
        "tag:alpha": False,
    }, "the tag: search does not find the note by its tag and the tag's parents only"

    _write(owner, note_id, f"Plan the #{nested} launch, see #{reviewed.lower()}.")
    assert _tag_names(owner, note_id) == {nested, reviewed}, (
        "a tag taken out of the text stayed, or the hand-added tag was lost"
    )

    _write(owner, note_id, "Plan the launch.")
    assert _tag_names(owner, note_id) == {reviewed}, (
        "the text tags stayed after leaving the text, or the tag added by hand went with them"
    )
    with owner.client() as client:
        assert note_id not in _listed_ids(client, query=f"tag:project{suffix}"), (
            "the tag: search still finds the note after its tag left the text"
        )


def test_a_tag_typed_in_the_live_editor_tags_the_owners_note(make_user):
    owner, writer = make_user(), make_user()
    note_id = _create_note(
        owner, "Packing", [grant("user", writer.id, "read"), grant("user", writer.id, "write")]
    )
    name = f"trip{uuid.uuid4().hex[:6]}"

    with connected(writer) as tab:
        tab.join_note(note_id)
        tab.edit_note(note_id, f"Boots and a map #{name}")
        deadline = time.monotonic() + 10
        while name not in _tag_names(owner, note_id) and time.monotonic() < deadline:
            time.sleep(0.2)

    assert _tag_names(owner, note_id) == {name}, (
        "a tag typed in the live editor did not tag the note"
    )
    with owner.client() as client:
        counts = {tag["name"]: tag["count"] for tag in _tag(client, "GET", "/api/v1/notes/tags")}
    assert counts == {name: 1}, f"the owner's tag filter does not offer the typed tag: {counts}"
