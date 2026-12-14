"""Journey: a note's properties, the typed fields above its first page.

Since dev 71dae0210 the Properties block above a note's first page holds named fields, each of a
type: text, list, number, checkbox, date or date and time. The editor saves only the properties it
changed, as `meta.properties` on `POST /api/v1/notes/{id}/update`, and null removes one, so two
people changing different properties at once both keep their change. A property without one of
those types is refused and changes nothing. The search operators that find notes by property are
in test_note_list_filters.py.

Discriminates: journey. In backend copies of dev 55b4ea435: the update keeping only the
properties it was sent, in place of merging them by name, turns the test red (the other editor's
properties are lost), and the type check removed turns it red too (the untyped property is
stored).
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import grant
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _properties(actor: Actor, note_id: str) -> dict:
    with actor.client() as client:
        note = client.get(f"/api/v1/notes/{note_id}")
    assert note.status_code == 200, note.text
    return (note.json().get("meta") or {}).get("properties") or {}


def _save(actor: Actor, note_id: str, changes: dict) -> httpx.Response:
    """Save changed properties the way the Properties block does."""
    with actor.client() as client:
        return client.post(
            f"/api/v1/notes/{note_id}/update", json={"meta": {"properties": changes}}
        )


def test_properties_are_kept_by_name_and_one_without_a_type_is_refused(make_user):
    owner, writer = make_user(), make_user()
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": f"Release {uuid.uuid4().hex[:6]}",
                "data": {"content": {"md": "Ship it."}},
                "access_grants": [
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                ],
            },
        )
    assert created.status_code == 200, created.text
    note_id = created.json()["id"]

    saves = [
        _save(owner, note_id, {"status": {"type": "text", "value": "draft"}}),
        _save(owner, note_id, {"due": {"type": "date", "value": "2026-12-20"}}),
        _save(writer, note_id, {"priority": {"type": "number", "value": 2}}),
        _save(owner, note_id, {"status": {"type": "text", "value": "done"}}),
        _save(writer, note_id, {"labels": {"type": "list", "value": ["web", "api"]}}),
    ]
    assert [save.status_code for save in saves] == [200] * len(saves), [s.text for s in saves]
    expected = {
        "status": {"type": "text", "value": "done"},
        "due": {"type": "date", "value": "2026-12-20"},
        "priority": {"type": "number", "value": 2},
        "labels": {"type": "list", "value": ["web", "api"]},
    }
    assert _properties(owner, note_id) == expected, (
        "a change to one property lost another person's change to a different one"
    )

    refused = {
        "no type": _save(owner, note_id, {"owner": "me"}),
        "unknown type": _save(writer, note_id, {"colour": {"type": "colour", "value": "red"}}),
        "value only": _save(owner, note_id, {"status": {"value": "open"}}),
    }
    assert {name: answer.status_code for name, answer in refused.items()} == {
        "no type": 400,
        "unknown type": 400,
        "value only": 400,
    }, f"a property without a type was taken: {[answer.text for answer in refused.values()]}"
    assert _properties(owner, note_id) == expected, "a refused property changed the note"

    removed = _save(writer, note_id, {"due": None})
    assert removed.status_code == 200, removed.text
    assert _properties(owner, note_id) == {
        name: value for name, value in expected.items() if name != "due"
    }, "removing one property did not remove exactly that one"
