"""Journey: links between notes, the backlinks a note shows and the graph of the notes.

Since dev 71dae0210 a page links to a note, one of its pages or a block in it by the note's
address (`/notes/{id}`, `?page=` for a page, `#` for a block). An API client or the model writes
it as a Markdown link; the editor's `[[` picker inserts a note link and `![[` an embed. The Links
panel of the linked page lists, under Backlinks, every link into it from a note the reader may
open, with the linking note's title, the text around the link and the block it sits in, from
`GET /api/v1/notes/{id}/backlinks?page_id=`. A link to the whole note shows on its first page, a
link to a page on that page, which the backlink names. Taking the link out of the text, deleting
the page that holds it or deleting the linking note takes the backlink away. The graph view draws
the notes the account may open and the links between them from `GET /api/v1/notes/graph`; a note
it may not open is left out, with its links.

Discriminates: journey. In backend copies of dev 55b4ea435: the update no longer rebuilding the
note's links turns the link test red (the backlink stays after the link is gone); the links read
from the Markdown only turns the editor link test red; the backlinks and the graph read without
the access filter turn the access test red.
"""

from __future__ import annotations

import uuid

import httpx
import pytest

from harness.access import grant
from harness.actors import Actor

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _note(owner: Actor, title: str, text: str = "", grants: list[dict] | None = None) -> str:
    body = {"title": title, "data": {"content": {"md": text}}, "access_grants": grants or []}
    with owner.client() as client:
        return _ok(client.post("/api/v1/notes/create", json=body))["id"]


def _write(actor: Actor, note_id: str, content: dict, page_id: str | None = None) -> None:
    body = {"data": {"content": content}, **({"page_id": page_id} if page_id else {})}
    with actor.client() as client:
        _ok(client.post(f"/api/v1/notes/{note_id}/update", json=body))


def _add_page(owner: Actor, note_id: str, title: str) -> str:
    page_id = str(uuid.uuid4())
    with owner.client() as client:
        revision = _ok(client.get(f"/api/v1/notes/{note_id}"))["data"]["pages_revision"]
        operation = {"action": "create", "new_id": page_id, "title": title, "revision": revision}
        _ok(client.post(f"/api/v1/notes/{note_id}/pages/update", json=operation))
    return page_id


def _backlinks(reader: Actor, note_id: str, page_id: str = "main") -> list[dict]:
    with reader.client() as client:
        return _ok(client.get(f"/api/v1/notes/{note_id}/backlinks", params={"page_id": page_id}))


def _graph(reader: Actor) -> dict:
    with reader.client() as client:
        return _ok(client.get("/api/v1/notes/graph"))


def _editor_content(block_id: str, before: str, link: dict, after: str, embed: dict) -> dict:
    """A paragraph holding a note link, then an embed, as the editor saves them."""
    paragraph = {
        "type": "paragraph",
        "attrs": {"id": block_id},
        "content": [{"type": "text", "text": before}, link, {"type": "text", "text": after}],
    }
    link_href = f"/notes/{link['attrs']['noteId']}"
    embed_href = f"/notes/{embed['attrs']['noteId']}?page={embed['attrs']['pageId']}"
    return {
        "json": {"type": "doc", "content": [paragraph, embed]},
        "html": (
            f'<p data-id="{block_id}">{before}<a data-type="note-link" href="{link_href}">'
            f"{link['attrs']['title']}</a>{after}</p>"
            f'<div data-type="note-embed" data-href="{embed_href}"><a href="{embed_href}">'
            f"{embed['attrs']['noteId']}</a></div>"
        ),
        "md": (
            f"{before}[{link['attrs']['title']}]({link_href}){after}\n\n"
            f"![{embed['attrs']['noteId']}]({embed_href})"
        ),
    }


def test_a_link_in_a_page_shows_as_a_backlink_until_it_is_taken_out(make_user):
    owner = make_user()
    budget = _note(owner, f"Budget {uuid.uuid4().hex[:6]}", "Fuel and ferries.")
    trip_title = f"Trip plan {uuid.uuid4().hex[:6]}"
    trip = _note(owner, trip_title, f"See [the budget](/notes/{budget}) before Friday.")

    linked = _backlinks(owner, budget)
    assert [(row["note_id"], row["note_title"], row["kind"]) for row in linked] == [
        (trip, trip_title, "link")
    ], f"the budget's backlinks do not list the trip plan that links to it: {linked}"
    assert "See the budget before Friday." in (linked[0]["context"] or ""), (
        f"the backlink does not show the text around the link: {linked[0]}"
    )
    assert _backlinks(owner, trip) == [], "a note that only links out shows a backlink"

    _write(owner, trip, {"md": "Nothing linked here any more."})
    assert _backlinks(owner, budget) == [], "the backlink stayed after the link was taken out"

    costs = _add_page(owner, trip, "Costs")
    _write(owner, trip, {"md": f"Taken from [the budget](/notes/{budget})."}, page_id=costs)
    from_page = _backlinks(owner, budget)
    assert [(row["note_id"], row["page_id"], row["page_title"]) for row in from_page] == [
        (trip, costs, "Costs")
    ], f"a link on another page of the note does not show that page: {from_page}"
    with owner.client() as client:
        revision = _ok(client.get(f"/api/v1/notes/{trip}"))["data"]["pages_revision"]
        deletion = {"action": "delete", "page_id": costs, "revision": revision}
        _ok(client.post(f"/api/v1/notes/{trip}/pages/update", json=deletion))
    assert _backlinks(owner, budget) == [], "the backlink stayed after its page was deleted"

    _write(owner, trip, {"md": f"Back to [the budget](/notes/{budget})."})
    assert [row["note_id"] for row in _backlinks(owner, budget)] == [trip], (
        "a link written into the page again does not show as a backlink"
    )
    with owner.client() as client:
        _ok(client.delete(f"/api/v1/notes/{trip}/delete"))
    assert _backlinks(owner, budget) == [], "a deleted note still shows as a backlink"


def test_a_link_and_an_embed_from_the_editor_show_on_the_page_they_point_at(make_user):
    owner = make_user()
    ferries = _note(owner, f"Ferries {uuid.uuid4().hex[:6]}", "Harbour notes.")
    timetable = _add_page(owner, ferries, "Timetable")
    _write(owner, ferries, {"md": "Departures at nine."}, page_id=timetable)
    source = _note(owner, f"Packing {uuid.uuid4().hex[:6]}")
    block_id = str(uuid.uuid4())
    link_attrs = {"noteId": ferries, "pageId": None, "blockId": None, "label": None}
    link = {"type": "noteLink", "attrs": {**link_attrs, "title": "Ferries"}}
    embed = {
        "type": "noteEmbed",
        "attrs": {"noteId": ferries, "pageId": timetable, "blockId": None},
    }
    _write(owner, source, _editor_content(block_id, "Ask ", link, " about the late boat.", embed))

    on_first_page = _backlinks(owner, ferries, "main")
    on_timetable = _backlinks(owner, ferries, timetable)

    assert [(row["note_id"], row["kind"]) for row in on_first_page] == [(source, "link")], (
        f"the note link inserted by the editor does not show on the note's first page: "
        f"{on_first_page}"
    )
    assert on_first_page[0]["block_id"] == block_id, (
        f"the backlink does not lead to the paragraph holding the link: {on_first_page[0]}"
    )
    assert "about the late boat." in (on_first_page[0]["context"] or ""), (
        f"the backlink does not show the paragraph around the link: {on_first_page[0]}"
    )
    assert [(row["note_id"], row["kind"]) for row in on_timetable] == [(source, "embed")], (
        f"the embedded page does not list the embed as a backlink of its own: {on_timetable}"
    )


def test_backlinks_and_the_graph_leave_out_notes_the_reader_cannot_open(make_user):
    reader, colleague, stranger = make_user(), make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    hub = _note(reader, f"Hub {tag}", "Everything starts here.")
    own_link = _note(reader, f"Own link {tag}", f"[hub](/notes/{hub})")
    shared_link = _note(
        colleague,
        f"Shared link {tag}",
        f"From the team: [hub](/notes/{hub})",
        [grant("user", reader.id, "read")],
    )
    private_title = f"Private link {tag}"
    private_link = _note(stranger, private_title, f"Secret plan, see [hub](/notes/{hub})")

    backlinks = _backlinks(reader, hub)
    graph = _graph(reader)
    with stranger.client() as client:
        stranger_backlinks = client.get(
            f"/api/v1/notes/{hub}/backlinks", params={"page_id": "main"}
        )
    stranger_graph = _graph(stranger)

    assert {row["note_id"] for row in backlinks} == {own_link, shared_link}, (
        f"the backlinks are not exactly the linking notes the reader may open: {backlinks}"
    )
    graph_notes = {note["id"]: note["title"] for note in graph["notes"]}
    graph_links = {(link["source_note_id"], link["target_note_id"]) for link in graph["links"]}
    assert {hub, own_link, shared_link} <= graph_notes.keys(), (
        f"the graph leaves out notes the reader may open: {sorted(graph_notes.values())}"
    )
    assert {(own_link, hub), (shared_link, hub)} <= graph_links, (
        f"the graph leaves out the links between the reader's notes: {graph['links']}"
    )
    assert private_link not in graph_notes and private_title not in graph_notes.values(), (
        "the graph shows a note the reader may not open"
    )
    assert (private_link, hub) not in graph_links, (
        "the graph shows a link out of a note the reader may not open"
    )
    assert stranger_backlinks.status_code == 403, (
        f"an account that may not open the note read its backlinks: "
        f"{stranger_backlinks.status_code} {stranger_backlinks.text}"
    )
    assert hub not in {note["id"] for note in stranger_graph["notes"]}, (
        "the graph shows the linked note to an account that may not open it"
    )
