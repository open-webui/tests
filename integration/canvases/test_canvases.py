"""Journey: canvases, the shared whiteboards people and models draw on together.

Canvas (Admin Settings > Features > Canvas, `ENABLE_CANVAS`) is off by default; switched off, every
canvas route answers 403, the live canvas does not open and the model is offered no canvas tools,
and the canvases come back as they were when it is switched on again. A drawing made on one open
page of a canvas reaches every other page that has it open, is saved, shows in the list's preview
and starts the next page opened; edits two people make at the same moment, or a person and the model
within half a second, are all saved (#36412). Search finds the canvas by its title, the text on its
boxes and its arrow labels until it is deleted. Live cursor updates (`ydoc:awareness:update`) relay
to authorized viewers in the canvas room with server-enforced user ids and reject non-readers. Only
the owner and people with write access change the live canvas, a reader whose grant is taken away
stops getting it, and sharing a folder opens the canvases in it and in its subfolders, while
creating a canvas in a folder needs write access to that folder. A canvas's refs show the title of a
note, task, chat, artifact or person only to people who may read it, and artifact refs also
require artifact access and the `features.artifacts` capability with Artifacts enabled. The model's
`manage_canvas` tool turns a
Mermaid flowchart into boxes and arrows laid out top to bottom without overlap, places a second
diagram to the right of the first, turns a Mermaid sequence diagram into lifelines and messages in
their order and relabels those messages on an open and on a closed canvas (#36413), opens the canvas
it creates beside the chat, applies a batch of edits whole or not at all, creates and updates live
HTML nodes while validating self-contained HTML (rejecting empty, >256 KiB, external scripts,
module scripts and direct `file` fields), hiding `html` until requested by `ids` and stripping
internal `file`, places non-image files by file id or connected machine path with file-access
checks, format-specific sizing, stripped client-forged `source` fields and owner-only `linked_to`
visibility, renders PNG screenshots of
a whole canvas or a selective `ids` subset (including placeholder boxes for HTML, artifact and
non-image file nodes) while refusing empty canvases and unknown ids, and acts
with the rights of the person chatting. Attaching a canvas to a chat sends its content in retrieval
context only to accounts with read access. The list filters by what the account owns or was shared,
by read or write access and by owner, sorts by title and dates with totals that match, and names
only owners whose canvases the account may open. An admin lists every canvas only while admins
bypass access control.

Known bugs (dev bff833f38):
- A reader whose grant is taken away keeps getting every live edit of a canvas they have open
  (`test_a_reader_whose_grant_is_taken_away_stops_getting_the_live_canvas`, since 4095e2172):
  the access update works out who lost access before it saves the new grants, so it finds nobody.
- Boxes the model adds without a place are saved without one and pile up on top of each other in
  the canvas's corner, though the tool says such boxes are laid out
  (`test_the_model_draws_a_mermaid_flowchart_on_a_new_canvas_and_opens_it`, since 4095e2172).

Discriminates: in backend copies, each of these turned its test red: never refusing a route with
Canvas off; not saving the live canvas; checking read instead of write for live edits; dropping the
folder grant; not checking note access for refs; dropping Mermaid labels; skipping a failed edit in
a batch; dropping the tool's owner check on delete; leaving box text out of search; ignoring `ids`
and missing-id validation in `manage_canvas` `screenshot` (dev 5168c0b61); dropping
`has_canvas_access` in `get_sources_from_items` for attached canvases (stranger leaks content); and
dropping the room membership check in `yjs_awareness_update` (non-reader cursor reaches viewers).
Saving the new grants before working out who lost access turns the revoked reader test green. The
list carried no preview before 30bbeafd0, and deleting a canvas answered 500 from 4095e2172 until
45c424904. With f6a05659b6 undone (#36545, the save takes the last sender's snapshot) both steps of
`test_edits_made_close_together_by_two_people_or_a_person_and_the_model_are_all_kept` go red,
and with 1e898a3fa5 undone (#36546, whole numbers read from the live document fail the edge type
check) the open and the closed relabel of
`test_the_model_edits_a_sequence_diagrams_messages_on_an_open_and_a_closed_canvas` both fail with
"Edge order has the wrong type". With b377d7296f undone (#36759), adding more than 5,000 elements
in one edit, drawing a path over 100,000 characters or over 20,000 points and nesting Mermaid
subgraphs more than 20 deep are all accepted instead of refused; the two-second edit budget is not
timed here because wall-clock bounds flake on slow runners. On dev 324f48b25 (66d580f213,
8d4e299b98), in a backend copy, each of these turned its test red: disabling `check_html`
(whitespace-only HTML accepted); allowing `file` directly on an HTML node; returning HTML in
`view_canvas` without `ids`; leaving internal `file` in `view_canvas`; skipping `html` nodes in
`draw_canvas` (blank white screenshot); dropping `can_use_artifacts` or `has_artifact_access` in
`resolve_refs`; dropping `has_access_to_file` in `read_file`; flattening `file_size` to one size;
keeping client-forged `source` fields in `place_files`; and exposing `linked_to` in `view_canvas`
to viewers other than `source.user`.
With 7bfd935080 undone (#36921), Mermaid flowcharts containing semicolons, brackets or pipes in
labels fail or split into extra boxes, `A --- B --> C` drops box B, `A --- some text --> B` is
accepted and character codes such as `&gt;` or `#42;` stay raw. With d12586cf5b undone (#36987),
Mermaid sources over 200,000 characters and flowchart statements over 1,000 characters are accepted
instead of refused.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
import time
import uuid

import httpx
import pytest
from PIL import Image

from harness import upstream as reply
from harness.access import grant, make_group
from harness.actors import Actor, admin_of, create_user
from harness.artifacts import ARTIFACTS, create_artifact, switch_artifacts, tiny_png
from harness.canvases import (
    CANVASES,
    LiveCanvas,
    create_canvas,
    node_texts,
    stored_elements,
    switch_canvas,
    wait_until_stored,
)
from harness.chat import ask, send_message, wait_for_reply
from harness.listener import json_answer
from harness.model_presets import preset_with_capabilities
from harness.socket_client import SocketSession, connected
from harness.terminal_files import serving_files
from harness.terminal_server import TERMINAL_SERVERS_CONFIG, configure_terminals, read_grant
from harness.tool_calls import offered_tools, run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CANVAS_TOOLS = {"search_canvases", "manage_canvas"}
ARTIFACT_SHARING = {"sharing": {"artifacts": True}}
FOLDER_SHARING = {"sharing": {"folders": True}}
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
MAX_HTML_BYTES = 256 * 1024
REFUSED = (403, 404)
# the server saves the live document half a second after the last edit
QUIET_PERIOD = 2.0


def _ok(response: httpx.Response) -> dict | list:
    assert response.status_code == 200, (
        f"{response.request.method} {response.request.url}: {response.status_code} {response.text}"
    )
    return response.json()


def _tag() -> str:
    return uuid.uuid4().hex[:8]


@pytest.fixture
def canvas_on(admin, preserve):
    preserve("admin_config")
    switch_canvas(admin, True, ENABLE_FOLDERS=True)


def _share(owner: Actor, canvas_id: str, *grants: dict) -> dict:
    with owner.client() as client:
        return _ok(
            client.post(
                f"{CANVASES}/{canvas_id}/access/update", json={"access_grants": list(grants)}
            )
        )


def _readers_and_writers(*, readers=(), writers=()) -> list[dict]:
    grants = [grant("user", account.id, "read") for account in (*readers, *writers)]
    return grants + [grant("user", account.id, "write") for account in writers]


def _get(actor: Actor, canvas_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.get(f"{CANVASES}/{canvas_id}")


def _rename(actor: Actor, canvas_id: str, title: str) -> httpx.Response:
    with actor.client() as client:
        return client.post(f"{CANVASES}/{canvas_id}/update", json={"title": title})


def _delete(actor: Actor, canvas_id: str) -> httpx.Response:
    with actor.client() as client:
        return client.delete(f"{CANVASES}/{canvas_id}/delete")


def _found(actor: Actor, query: str = "") -> list[str]:
    """The ids of the canvases the list shows `actor` for a search."""
    with actor.client() as client:
        listed = _ok(client.get(f"{CANVASES}/search", params={"query": query} if query else {}))
    return [canvas["id"] for canvas in listed["items"]]


def _box(text: str, x: int = 0, y: int = 0) -> dict:
    return {
        "type": "text",
        "shape": "rectangle",
        "text": text,
        "x": x,
        "y": y,
        "width": 160,
        "height": 60,
    }


def _preview(actor: Actor, canvas_id: str) -> dict:
    """The small drawing the canvas list shows `actor` for a canvas."""
    with actor.client() as client:
        listed = _ok(client.get(f"{CANVASES}/search"))
    tile = next(canvas for canvas in listed["items"] if canvas["id"] == canvas_id)
    return (tile.get("data") or {}).get("preview") or {}


def _open(session: SocketSession, canvas_id: str) -> LiveCanvas:
    page = LiveCanvas(session, canvas_id)
    page.open()
    return page


def _is_refused(session: SocketSession, canvas_id: str) -> bool:
    """Whether joining the canvas's live document gets no state within the quiet period."""
    page = LiveCanvas(session, canvas_id)
    page.join()
    return page.first_state(QUIET_PERIOD) is None


def test_switching_canvas_off_refuses_every_route_the_live_canvas_and_the_tools(
    admin, make_user, upstream, preserve
):
    preserve("admin_config")
    switch_canvas(admin, True)
    owner = make_user()
    canvas = create_canvas(owner, f"Survives the switch {_tag()}")
    with owner.client() as client:
        assert _ok(client.get("/api/config"))["features"]["enable_canvas"] is True
        offered = offered_tools(client, upstream)
    assert CANVAS_TOOLS <= offered, (
        f"with Canvas on the model is not offered {CANVAS_TOOLS - offered}"
    )

    switch_canvas(admin, False)
    canvas_path = f"{CANVASES}/{canvas['id']}"
    routes = [
        ("GET", f"{CANVASES}/search", None),
        ("GET", f"{CANVASES}/owners", None),
        ("POST", f"{CANVASES}/create", {"title": "while off"}),
        ("GET", canvas_path, None),
        ("GET", f"{canvas_path}/refs", None),
        ("POST", f"{canvas_path}/update", {"title": "renamed while off"}),
        ("POST", f"{canvas_path}/access/update", {"access_grants": []}),
        ("DELETE", f"{canvas_path}/delete", None),
    ]
    for actor in (owner, admin):
        with actor.client() as client:
            assert _ok(client.get("/api/config"))["features"]["enable_canvas"] is False, (
                "the app still offers Canvas after the admin switched it off"
            )
            answered = {
                f"{method} {path}": client.request(method, path, json=body).status_code
                for method, path, body in routes
            }
        open_routes = {route: code for route, code in answered.items() if code != 403}
        assert not open_routes, (
            f"with Canvas off these routes still answer {actor.role}: {open_routes}"
        )
    with connected(owner) as tab:
        assert _is_refused(tab, canvas["id"]), "with Canvas off the canvas still opens live"
    with owner.client() as client:
        offered = offered_tools(client, upstream)
    assert not CANVAS_TOOLS & offered, (
        f"with Canvas off the model is still offered {CANVAS_TOOLS & offered}"
    )

    switch_canvas(admin, True)
    kept = _ok(_get(owner, canvas["id"]))
    assert kept["title"] == canvas["title"], f"the canvas changed while Canvas was off: {kept}"


def test_a_drawing_reaches_open_pages_is_saved_and_found_until_the_canvas_is_deleted(
    make_user, canvas_on
):
    owner = make_user()
    tag = _tag()
    canvas = create_canvas(owner, f"Checkout {tag}")
    assert stored_elements(owner, canvas["id"]) == {"nodes": {}, "edges": {}}

    with connected(owner) as first_tab, connected(owner) as second_tab:
        drawing = _open(first_tab, canvas["id"])
        watching = _open(second_tab, canvas["id"])
        drawing.put("nodes", "gateway", _box(f"Payment gateway {tag}"))
        drawing.put("nodes", "bank", _box("Bank", x=300))
        drawing.put(
            "edges", "pays", {"fromNode": "gateway", "toNode": "bank", "label": f"settles{tag}"}
        )
        seen = watching.wait_for(lambda elements: "pays" in elements["edges"])
        stored = wait_until_stored(
            owner, canvas["id"], lambda elements: "pays" in elements["edges"]
        )

    assert node_texts(seen) == {f"Payment gateway {tag}", "Bank"}, (
        f"another open page of the canvas did not get the drawing: {seen}"
    )
    assert drawing.received_updates() == [], "the page that drew got its own edits back"
    assert node_texts(stored) == {f"Payment gateway {tag}", "Bank"}, f"the canvas kept {stored}"
    edge = stored["edges"].get("pays") or {}
    assert (edge.get("fromNode"), edge.get("toNode"), edge.get("label")) == (
        "gateway",
        "bank",
        f"settles{tag}",
    ), f"the arrow was saved as {edge}"

    preview = _preview(owner, canvas["id"])
    tile_boxes = sorted(
        (box["x"], box["y"], box["width"], box["height"]) for box in preview.get("boxes") or []
    )
    assert tile_boxes == [(0, 0, 160, 60), (300, 0, 160, 60)], (
        f"the canvas list's preview does not show the two boxes where they are: {preview}"
    )
    assert len(preview.get("lines") or []) == 1, (
        f"the canvas list's preview does not show the arrow: {preview}"
    )

    with connected(owner) as later_tab:
        reopened = _open(later_tab, canvas["id"]).elements()
    assert (
        node_texts(reopened) == {f"Payment gateway {tag}", "Bank"} and "pays" in reopened["edges"]
    ), f"a page opened later does not start from the drawing: {reopened}"

    for query in (f"checkout {tag}", f"gateway {tag}", f"settles{tag}"):
        assert _found(owner, query) == [canvas["id"]], (
            f"searching {query!r} does not find the canvas"
        )
    assert _found(owner, f"{tag} elephant") == [], (
        "a search with a word on no canvas still finds it"
    )

    _ok(_rename(owner, canvas["id"], f"Billing {tag}"))
    assert _ok(_get(owner, canvas["id"]))["title"] == f"Billing {tag}"
    assert _found(owner, f"billing {tag}") == [canvas["id"]], (
        "the renamed canvas is not found by its name"
    )
    assert node_texts(stored_elements(owner, canvas["id"])) == {f"Payment gateway {tag}", "Bank"}, (
        "renaming the canvas changed what is on it"
    )

    _ok(_delete(owner, canvas["id"]))
    assert _get(owner, canvas["id"]).status_code == 404, "the deleted canvas still opens"
    assert _found(owner, tag) == [], "the deleted canvas is still listed"


def test_only_people_who_may_write_change_the_live_canvas(make_user, canvas_on):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    canvas = create_canvas(owner)
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader], writers=[writer]))

    with (
        connected(owner) as owners_tab,
        connected(reader) as readers_tab,
        connected(writer) as writers_tab,
        connected(stranger) as strangers_tab,
    ):
        owners_page = _open(owners_tab, canvas["id"])
        owners_page.put("nodes", "start", _box("Start"))
        readers_page = _open(readers_tab, canvas["id"])
        read = readers_page.wait_for(lambda elements: "start" in elements["nodes"])
        writers_page = _open(writers_tab, canvas["id"])
        writers_page.wait_for(lambda elements: "start" in elements["nodes"])
        stranger_refused = _is_refused(strangers_tab, canvas["id"])

        readers_page.put("nodes", "graffiti", _box("from the reader"))
        LiveCanvas(strangers_tab, canvas["id"]).put("nodes", "intruder", _box("from a stranger"))
        writers_page.put("nodes", "review", _box("Review"))
        owners_page.wait_for(lambda elements: "review" in elements["nodes"])
        stored = wait_until_stored(
            owner, canvas["id"], lambda elements: "review" in elements["nodes"]
        )
        # long enough for a refused edit to arrive or be saved, had it been let through
        time.sleep(QUIET_PERIOD)
        on_owners_page = owners_page.elements()
        stored = stored_elements(owner, canvas["id"])

    assert "start" in read["nodes"], f"a reader who opens the canvas does not see it: {read}"
    assert stranger_refused, "a stranger was let into the canvas's live document"
    assert set(on_owners_page["nodes"]) == {"start", "review"}, (
        f"the owner's open canvas shows {sorted(on_owners_page['nodes'])}: only the writer's edit "
        "should reach it, never the reader's or a stranger's"
    )
    assert set(stored["nodes"]) == {"start", "review"}, (
        f"the canvas was saved with {sorted(stored['nodes'])}: only the writer's edit belongs there"
    )


def test_a_reader_whose_grant_is_taken_away_stops_getting_the_live_canvas(make_user, canvas_on):
    """open-webui/open-webui#36387: the removed reader kept getting every live edit."""
    owner, removed, kept = make_user(), make_user(), make_user()
    canvas = create_canvas(owner)
    _share(owner, canvas["id"], *_readers_and_writers(readers=[removed, kept]))

    with (
        connected(owner) as owners_tab,
        connected(removed) as removed_tab,
        connected(kept) as kept_tab,
    ):
        owners_page = _open(owners_tab, canvas["id"])
        removed_page = _open(removed_tab, canvas["id"])
        kept_page = _open(kept_tab, canvas["id"])
        owners_page.put("nodes", "before", _box("while shared"))
        removed_before = removed_page.wait_for(lambda elements: "before" in elements["nodes"])
        kept_page.wait_for(lambda elements: "before" in elements["nodes"])
        arrived_while_shared = len(removed_page.received_updates())

        _share(owner, canvas["id"], *_readers_and_writers(readers=[kept]))
        owners_page.put("nodes", "after", _box("after the change"))
        kept_after = kept_page.wait_for(lambda elements: "after" in elements["nodes"])
        # long enough for the edit to reach the removed reader too, had they stayed in the room
        time.sleep(QUIET_PERIOD)
        arrived_after = removed_page.received_updates()[arrived_while_shared:]

    assert "before" in removed_before["nodes"], "a reader did not get live edits while shared"
    assert "after" in kept_after["nodes"], "a reader who kept the grant stopped getting live edits"
    assert arrived_after == [], (
        "a reader whose grant was taken away still got the owner's edits in the open canvas"
    )
    assert _get(removed, canvas["id"]).status_code == 403
    with connected(removed) as reopened_tab:
        assert _is_refused(reopened_tab, canvas["id"]), (
            "a reader whose grant was taken away can open the live canvas again"
        )


def _folder(owner: Actor, name: str, parent_id: str | None = None) -> str:
    with owner.client() as client:
        return _ok(client.post("/api/v1/folders/", json={"name": name, "parent_id": parent_id}))[
            "id"
        ]


def test_a_folder_share_opens_its_canvases_and_creating_in_a_folder_needs_write_on_it(
    admin, make_user, canvas_on
):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], FOLDER_SHARING)
    tag = _tag()
    folder_id = _folder(owner, f"Project {tag}")
    with owner.client() as client:
        _ok(
            client.post(
                f"/api/v1/folders/{folder_id}/access/update",
                json={"access_grants": _readers_and_writers(readers=[reader], writers=[writer])},
            )
        )
    canvas = create_canvas(owner, f"Plan {tag}", folder_id=folder_id)
    nested = create_canvas(owner, f"Detail {tag}", folder_id=_folder(owner, "Inside", folder_id))
    assert canvas["folder_id"] == folder_id and canvas["access_grants"] == []

    for actor, may_edit in ((reader, False), (writer, True)):
        for shown in (canvas, nested):
            opened = _get(actor, shown["id"])
            assert opened.status_code == 200, f"a folder {actor.name} cannot open {shown['title']}"
            assert opened.json()["write_access"] is may_edit, (
                f"the folder's {'writer' if may_edit else 'reader'} is told write_access "
                f"{opened.json()['write_access']}"
            )
        assert set(_found(actor, tag)) == {canvas["id"], nested["id"]}, (
            "the list does not show the folder's canvases to someone the folder is shared with"
        )
    assert _get(stranger, canvas["id"]).status_code == 403
    assert _found(stranger, tag) == [], "the list shows a folder's canvases to a stranger"

    assert _rename(reader, canvas["id"], "renamed by the reader").status_code == 403
    _ok(_rename(writer, canvas["id"], f"Plan v2 {tag}"))
    assert _delete(writer, canvas["id"]).status_code == 403, (
        "a folder writer deleted the owner's canvas"
    )
    with connected(writer) as writers_tab:
        _open(writers_tab, canvas["id"]).put("nodes", "step", _box(f"Step from the folder {tag}"))
        stored = wait_until_stored(
            owner, canvas["id"], lambda elements: "step" in elements["nodes"]
        )
    assert "step" in stored["nodes"], "a folder writer's live edit was not saved"

    for outsider in (reader, stranger):
        with outsider.client() as client:
            refused = client.post(
                f"{CANVASES}/create", json={"title": f"Sneaked in {tag}", "folder_id": folder_id}
            )
        assert refused.status_code in REFUSED, (
            f"a canvas was created in a folder its creator may not write: {refused.text}"
        )
    assert _found(owner, f"sneaked {tag}") == [], "a refused canvas still ended up in the folder"

    added = create_canvas(writer, f"Added by the writer {tag}", folder_id=folder_id)
    assert _get(owner, added["id"]).status_code == 200, (
        "the folder owner cannot open a canvas added to it"
    )
    assert added["id"] in _found(reader, tag), (
        "a canvas added to the folder is hidden from its readers"
    )


def test_refs_show_only_what_the_viewer_may_read(admin, make_user, canvas_on):
    switch_canvas(admin, True, ENABLE_FOLDERS=True, ENABLE_TASKS=True)
    owner, reader = make_user(), make_user()
    tag = _tag()
    secret = {
        "note": f"Salary review {tag}",
        "task": f"Replace the vendor {tag}",
        "chat": f"Private worries {tag}",
    }
    shared_title = f"Team handbook {tag}"
    with owner.client() as client:
        secret_note = _ok(
            client.post(
                "/api/v1/notes/create",
                json={"title": secret["note"], "data": {"content": {"md": ""}}},
            )
        )
        shared_note = _ok(
            client.post(
                "/api/v1/notes/create",
                json={
                    "title": shared_title,
                    "data": {"content": {"md": ""}},
                    "access_grants": [grant("user", reader.id, "read")],
                },
            )
        )
        task = _ok(
            client.post(
                "/api/v1/tasks/create",
                json={"folder_id": _folder(owner, f"Private {tag}"), "title": secret["task"]},
            )
        )
        chat = _ok(
            client.post(
                "/api/v1/chats/new",
                json={"chat": {"title": secret["chat"], "messages": [], "history": {}}},
            )
        )
    canvas = create_canvas(owner)
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader]))
    pointed_at = {
        "secret-note": ("note", secret_note["id"]),
        "task": ("task", task["id"]),
        "chat": ("chat", chat["id"]),
        "shared-note": ("note", shared_note["id"]),
        "person": ("user", reader.id),
    }
    with connected(owner) as tab:
        page = _open(tab, canvas["id"])
        for node_id, (kind, target_id) in pointed_at.items():
            page.put(
                "nodes",
                node_id,
                {"type": "ref", "ref": {"type": kind, "id": target_id}, "x": 0, "y": 0},
            )
        wait_until_stored(
            owner, canvas["id"], lambda elements: len(elements["nodes"]) == len(pointed_at)
        )

    def refs(actor: Actor) -> dict:
        with actor.client() as client:
            return _ok(client.get(f"{CANVASES}/{canvas['id']}/refs"))

    owners_refs, readers_refs = refs(owner), refs(reader)
    owners_titles = {node_id: state.get("title") for node_id, state in owners_refs.items()}
    assert owners_titles == {
        "secret-note": secret["note"],
        "task": secret["task"],
        "chat": secret["chat"],
        "shared-note": shared_title,
        "person": reader.name,
    }, f"the owner's canvas shows its refs as {owners_refs}"
    readers_titles = {node_id: state.get("title") for node_id, state in readers_refs.items()}
    assert readers_titles == {
        "secret-note": None,
        "task": None,
        "chat": None,
        "shared-note": shared_title,
        "person": reader.name,
    }, f"a reader of the canvas sees its refs as {readers_refs}"
    leaked = [title for title in secret.values() if title in json.dumps(readers_refs)]
    assert not leaked, f"the canvas shows a reader what they may not read: {leaked}"


MERMAID = """flowchart TD
    A[Client] --> B{Signed in?}
    B -->|yes| C[API]
    B -->|no| D[Sign-in page]"""
# a second diagram on the same canvas, with Mermaid's `;` between statements
SECOND_MERMAID = """flowchart TD
    A-->B; A-->C"""


def _tool(actor: Actor, upstream, name: str, **arguments) -> dict | list:
    """What a builtin canvas tool returned when the scripted model called it for `actor`."""
    with actor.client() as client:
        return json.loads(run_tool(client, upstream, name, arguments))


def _tab_opened(session: SocketSession, href: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in list(session.events):
            data = event.get("data") or {}
            if data.get("type") == "chat:tab:open" and (data.get("data") or {}).get("href") == href:
                return True
        time.sleep(0.05)
    return False


def _diagram(elements: dict[str, dict]) -> tuple[dict[str, str], set[tuple]]:
    """Each node's shape by its text, and each edge as (from text, to text, label)."""
    texts = {node_id: node.get("text") for node_id, node in elements["nodes"].items()}
    shapes = {node.get("text"): node.get("shape") for node in elements["nodes"].values()}
    edges = {
        (texts.get(edge["fromNode"]), texts.get(edge["toNode"]), edge.get("label"))
        for edge in elements["edges"].values()
    }
    return shapes, edges


def _boxes(elements: dict[str, dict], node_ids) -> dict[str, tuple]:
    """(left, top, right, bottom) of each node, by its text; None for a node without a place."""
    boxes = {}
    for node_id in node_ids:
        node = elements["nodes"][node_id]
        placed = all(
            isinstance(node.get(key), (int, float)) for key in ("x", "y", "width", "height")
        )
        boxes[node["text"]] = (
            (node["x"], node["y"], node["x"] + node["width"], node["y"] + node["height"])
            if placed
            else None
        )
    return boxes


def _overlapping(boxes: dict[str, tuple]) -> list[tuple[str, str]]:
    names = sorted(boxes)
    return [
        (first, second)
        for index, first in enumerate(names)
        for second in names[index + 1 :]
        if boxes[first][0] < boxes[second][2]
        and boxes[second][0] < boxes[first][2]
        and boxes[first][1] < boxes[second][3]
        and boxes[second][1] < boxes[first][3]
    ]


def test_the_model_draws_a_mermaid_flowchart_on_a_new_canvas_and_opens_it(
    make_user, upstream, canvas_on
):
    """Its last step is open-webui/open-webui#36388: boxes added without a place pile up."""
    owner = make_user()
    title = f"Sign-in flow {_tag()}"

    with connected(owner) as tab:
        created = _tool(
            owner,
            upstream,
            "manage_canvas",
            method="create",
            title=title,
            operations=[{"action": "mermaid", "source": MERMAID}],
        )
        assert created.get("status") == "success", (
            f"the model could not create the canvas: {created}"
        )
        opened = _tab_opened(tab, f"/canvases/{created['id']}")
    assert opened, "the canvas the model created did not open beside the chat"

    stored = stored_elements(owner, created["id"])
    shapes, edges = _diagram(stored)
    assert shapes == {
        "Client": "rectangle",
        "Signed in?": "diamond",
        "API": "rectangle",
        "Sign-in page": "rectangle",
    }, f"the flowchart's boxes came out as {shapes}"
    assert edges == {
        ("Client", "Signed in?", None),
        ("Signed in?", "API", "yes"),
        ("Signed in?", "Sign-in page", "no"),
    }, f"the flowchart's arrows came out as {edges}"
    first = _boxes(stored, stored["nodes"])
    assert None not in first.values(), f"the flowchart was saved without places: {first}"
    assert first["Client"][3] <= first["Signed in?"][1], (
        f"the flowchart does not run downwards: {first}"
    )
    for below in ("API", "Sign-in page"):
        assert first["Signed in?"][3] <= first[below][1], (
            f"{below} is not below its question: {first}"
        )
    assert not _overlapping(first), f"the flowchart's boxes overlap: {_overlapping(first)}"
    assert _ok(_get(owner, created["id"]))["title"] == title
    assert created["id"] in _found(owner), "the model's canvas is not in the owner's list"

    api_id = next(node_id for node_id, node in stored["nodes"].items() if node.get("text") == "API")
    with connected(owner) as tab:
        page = _open(tab, created["id"])
        updated = _tool(
            owner,
            upstream,
            "manage_canvas",
            method="update",
            id=created["id"],
            operations=[
                {"action": "mermaid", "source": SECOND_MERMAID},
                {
                    "action": "add_node",
                    "node": {"id": "cache", "text": "Cache", "shape": "cylinder"},
                },
                {"action": "add_node", "node": {"id": "queue", "text": "Queue"}},
                {"action": "add_edge", "edge": {"fromNode": api_id, "toNode": "cache"}},
                {"action": "add_edge", "edge": {"fromNode": api_id, "toNode": "queue"}},
            ],
        )
        on_page = page.wait_for(lambda elements: {"cache", "queue"} <= set(elements["nodes"]))
    assert updated.get("status") == "success", f"the model could not add to its canvas: {updated}"
    landed = _diagram(on_page)[1]
    assert {("API", "Cache", None), ("API", "Queue", None), ("A", "B", None)} <= landed, (
        f"the model's edit did not land in the canvas the user has open: {landed}"
    )

    stored = stored_elements(owner, created["id"])
    second_ids = [
        node_id for node_id, node in stored["nodes"].items() if node.get("text") in ("A", "B", "C")
    ]
    second = _boxes(stored, second_ids)
    assert None not in second.values(), f"the second diagram was saved without places: {second}"
    for below in ("B", "C"):
        assert second["A"][3] <= second[below][1], f"{below} is not below A: {second}"
    assert not _overlapping(second), f"the second diagram's boxes overlap: {_overlapping(second)}"
    first_right = max(box[2] for box in first.values())
    assert min(box[0] for box in second.values()) >= first_right, (
        f"the second diagram was not placed beside the first: {second} next to {first}"
    )
    # boxes the model adds without a place are laid out once saved, on free space
    added = _boxes(stored, ["cache", "queue"])
    unplaced = {text: stored["nodes"][text.lower()] for text, box in added.items() if box is None}
    assert not unplaced, (
        "boxes the model added without a place were saved without one, so the canvas piles "
        f"them on top of each other at its corner: {unplaced}"
    )
    covered = _overlapping({**first, **second, **added})
    assert not covered, f"the boxes the model added land on top of other boxes: {covered}"


def test_the_models_canvas_edits_apply_whole_with_the_users_rights(make_user, upstream, canvas_on):
    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    tag = _tag()
    canvas = create_canvas(owner, f"Roadmap {tag}")
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader], writers=[writer]))
    added = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[{"action": "add_node", "node": {"id": "base", "text": f"Launch {tag}"}}],
    )
    assert added.get("status") == "success", added
    before = stored_elements(owner, canvas["id"])

    half_valid = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[
            {"action": "add_node", "node": {"id": "half", "text": "Half done"}},
            {"action": "add_edge", "edge": {"fromNode": "half", "toNode": "missing"}},
        ],
    )
    assert "error" in half_valid, f"an edit with a broken operation was accepted: {half_valid}"
    assert stored_elements(owner, canvas["id"]) == before, (
        "an edit with a broken operation still changed part of the canvas"
    )
    broken_create = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Broken {tag}",
        operations=[{"action": "add_node", "node": {"text": "fine"}}, {"action": "explode"}],
    )
    assert "error" in broken_create, (
        f"a create with a broken operation was accepted: {broken_create}"
    )
    assert _found(owner, f"broken {tag}") == [], (
        "a create with a broken operation left a canvas behind"
    )

    refused = _tool(
        reader,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[{"action": "clear"}],
    )
    assert "error" in refused, f"the model changed a canvas for a reader: {refused}"
    hidden = _tool(stranger, upstream, "manage_canvas", method="view", id=canvas["id"])
    assert "error" in hidden and tag not in json.dumps(hidden), (
        f"the model showed a stranger someone else's canvas: {hidden}"
    )
    assert stored_elements(owner, canvas["id"]) == before

    viewed = _tool(reader, upstream, "manage_canvas", method="view", id=canvas["id"])
    assert [node.get("text") for node in viewed.get("nodes", [])] == [f"Launch {tag}"], (
        f"the model cannot read a canvas shared with the reader: {viewed}"
    )
    found = _tool(reader, upstream, "search_canvases", query=f"launch {tag}")
    assert [entry.get("id") for entry in found] == [canvas["id"]], (
        f"the model does not find the shared canvas by the text on it: {found}"
    )
    assert _tool(stranger, upstream, "search_canvases", query=tag) == [], (
        "the model finds someone else's canvas for a stranger"
    )

    by_writer = _tool(
        writer,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[{"action": "add_node", "node": {"id": "qa", "text": "QA"}}],
    )
    assert by_writer.get("status") == "success", (
        f"the model could not edit for a writer: {by_writer}"
    )
    assert "qa" in stored_elements(owner, canvas["id"])["nodes"]
    not_theirs = _tool(writer, upstream, "manage_canvas", method="delete", id=canvas["id"])
    assert "error" in not_theirs, f"the model deleted the owner's canvas for a writer: {not_theirs}"
    assert _get(owner, canvas["id"]).status_code == 200, "the owner's canvas is gone"

    deleted = _tool(owner, upstream, "manage_canvas", method="delete", id=canvas["id"])
    assert deleted.get("status") == "success", (
        f"the model could not delete the owner's canvas: {deleted}"
    )
    assert _get(owner, canvas["id"]).status_code == 404, (
        "the canvas the model deleted is still there"
    )


def _put_before_seeing_others(page: LiveCanvas, kind: str, element_id: str, element: dict) -> None:
    """`page.put` from a page the others' newest edits have not reached yet, as when two people
    draw at the same moment."""
    before = page.document.get_state()
    with page.document.transaction():
        page.maps[kind][element_id] = element
    snapshot = {key: page.maps[key].to_py() or {} for key in page.maps}
    page.session.call(
        "ydoc:document:update",
        {
            "document_id": page.document_id,
            "update": list(page.document.get_update(before)),
            "data": {"content": snapshot},
        },
    )


def _tool_right_after(step, actor: Actor, upstream, name: str, **arguments) -> dict | list:
    """What a canvas tool returned when the scripted model called it the moment `step` was done."""
    prompt = f"use {name} ({_tag()})"
    answering = reply.answering(prompt)
    released = threading.Event()
    upstream.queue(
        reply.tool_call(name, arguments, match=answering, hold=released),
        reply.text("done", match=answering),
    )

    def requests() -> list[dict]:
        return [request for request in upstream.chat_requests() if answering(request)]

    with actor.client() as client:
        turn = send_message(client, prompt)
        try:
            deadline = time.monotonic() + 30
            while not requests() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert requests(), "the chat never reached the model"
            step()
        finally:
            released.set()
        wait_for_reply(client, turn)
    sent_back = requests()[-1]["messages"]
    results = [entry["content"] for entry in sent_back if entry["role"] == "tool"]
    assert results, f"{name} never ran; the provider was sent {sent_back}"
    return json.loads(results[-1])


def test_edits_made_close_together_by_two_people_or_a_person_and_the_model_are_all_kept(
    make_user, upstream, canvas_on
):
    """open-webui/open-webui#36412: only one sender's view of the canvas was saved."""
    owner, writer = make_user(), make_user()
    canvas = create_canvas(owner)
    _share(owner, canvas["id"], *_readers_and_writers(writers=[writer]))
    by_people = {"owners-box", "writers-box"}
    with_model = by_people | {"drawn-box", "models-box"}

    with connected(owner) as owners_tab, connected(writer) as writers_tab:
        owners_page = _open(owners_tab, canvas["id"])
        writers_page = _open(writers_tab, canvas["id"])
        owners_page.put("nodes", "owners-box", _box("Owner's box"))
        _put_before_seeing_others(writers_page, "nodes", "writers-box", _box("Writer's box", x=300))
        on_owners_page = owners_page.wait_for(lambda elements: by_people <= set(elements["nodes"]))
        on_writers_page = writers_page.wait_for(
            lambda elements: by_people <= set(elements["nodes"])
        )
        stored_by_people = wait_until_stored(
            owner, canvas["id"], lambda elements: by_people <= set(elements["nodes"])
        )

        added = _tool_right_after(
            lambda: owners_page.put("nodes", "drawn-box", _box("Drawn by hand", y=200)),
            owner,
            upstream,
            "manage_canvas",
            method="update",
            id=canvas["id"],
            operations=[
                {
                    "action": "add_node",
                    "node": {"id": "models-box", **_box("Added by the model", x=300, y=200)},
                }
            ],
        )
        on_page = owners_page.wait_for(lambda elements: with_model <= set(elements["nodes"]))
        # long enough for the save the person's edit started to land after the model's edit
        time.sleep(QUIET_PERIOD)
        stored_with_model = stored_elements(owner, canvas["id"])

    for name, seen in (("owner's", on_owners_page), ("writer's", on_writers_page)):
        assert by_people <= set(seen["nodes"]), (
            f"the {name} open canvas shows {sorted(seen['nodes'])}, not both people's boxes"
        )
    assert set(stored_by_people["nodes"]) == by_people, (
        "two people drew on the canvas at the same moment and it was saved with only "
        f"{sorted(stored_by_people['nodes'])}"
    )
    assert added.get("status") == "success", f"the model could not add to the open canvas: {added}"
    assert set(on_page["nodes"]) == with_model, (
        f"the open canvas shows {sorted(on_page['nodes'])} after the person and the model drew"
    )
    assert set(stored_with_model["nodes"]) == with_model, (
        "the model drew right after a person and the canvas was saved with only "
        f"{sorted(stored_with_model['nodes'])}"
    )
    assert len(_preview(owner, canvas["id"]).get("boxes") or []) == len(with_model), (
        f"the canvas list's preview does not show all four boxes: {_preview(owner, canvas['id'])}"
    )
    with connected(owner) as later_tab:
        reopened = _open(later_tab, canvas["id"]).elements()
    assert set(reopened["nodes"]) == with_model, (
        f"the canvas opened again shows {sorted(reopened['nodes'])}"
    )


SEQUENCE = """sequenceDiagram
    participant B as Browser
    participant S as Server
    B->>S: Sign in
    S-->>B: Session cookie
    B->>S: Load chats"""


def _messages(elements: dict[str, dict]) -> list[tuple]:
    """A sequence diagram's messages from top to bottom, as (from, to, label, dashed)."""
    texts = {node_id: node.get("text") for node_id, node in elements["nodes"].items()}
    ordered = sorted(elements["edges"].values(), key=lambda edge: edge.get("order", 0))
    return [
        (
            texts.get(edge["fromNode"]),
            texts.get(edge["toNode"]),
            edge.get("label"),
            bool(edge.get("dashed")),
        )
        for edge in ordered
    ]


def _relabel(owner: Actor, upstream, canvas_id: str, message_id: str, label: str) -> dict:
    return _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[{"action": "update", "id": message_id, "changes": {"label": label}}],
    )


def test_the_model_edits_a_sequence_diagrams_messages_on_an_open_and_a_closed_canvas(
    make_user, upstream, canvas_on
):
    """open-webui/open-webui#36413: on an open canvas the edit failed with "Edge order has the
    wrong type", and kept failing once the canvas was closed."""
    owner = make_user()
    created = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Sign-in sequence {_tag()}",
        operations=[{"action": "mermaid", "source": SEQUENCE}],
    )
    assert created.get("status") == "success", f"the model could not create the canvas: {created}"
    stored = stored_elements(owner, created["id"])
    lifelines = {node.get("text"): node.get("shape") for node in stored["nodes"].values()}
    assert lifelines == {"Browser": "lifeline", "Server": "lifeline"}, (
        f"the sequence diagram's participants came out as {lifelines}"
    )
    drawn = [
        ("Browser", "Server", "Sign in", False),
        ("Server", "Browser", "Session cookie", True),
        ("Browser", "Server", "Load chats", False),
    ]
    assert _messages(stored) == drawn, (
        f"the sequence diagram's messages came out as {_messages(stored)}"
    )

    relabeled_open = [*drawn[:1], ("Server", "Browser", "Session cookie set", True), *drawn[2:]]
    with connected(owner) as tab:
        page = _open(tab, created["id"])
        viewed = _tool(owner, upstream, "manage_canvas", method="view", id=created["id"])
        message_ids = {edge.get("label"): edge.get("id") for edge in viewed.get("edges") or []}
        relabeled = _relabel(
            owner, upstream, created["id"], message_ids.get("Session cookie"), "Session cookie set"
        )
        on_page = page.wait_for(lambda elements: _messages(elements) == relabeled_open)
        noted = _tool(
            owner,
            upstream,
            "manage_canvas",
            method="update",
            id=created["id"],
            operations=[{"action": "add_node", "node": {"id": "retry", "text": "Retry on 401"}}],
        )
        page.wait_for(lambda elements: "retry" in elements["nodes"])
        # the person's last edit, saved after they closed the canvas
        page.put("nodes", "checked", _box("Checked", y=400))
    assert set(message_ids) == {"Sign in", "Session cookie", "Load chats"}, (
        f"the model does not see the open canvas's messages: {viewed}"
    )
    assert relabeled.get("status") == "success", (
        f"the model could not relabel a message on the open canvas: {relabeled}"
    )
    assert _messages(on_page) == relabeled_open, (
        f"the open canvas shows the messages as {_messages(on_page)}"
    )
    assert noted.get("status") == "success", (
        f"the model could not add a box to the open canvas: {noted}"
    )
    stored = wait_until_stored(
        owner, created["id"], lambda elements: "checked" in elements["nodes"]
    )
    assert _messages(stored) == relabeled_open, (
        f"the canvas saved the messages as {_messages(stored)}"
    )

    closed = _relabel(
        owner, upstream, created["id"], message_ids["Load chats"], "Load the chat list"
    )
    assert closed.get("status") == "success", (
        f"the model could not relabel a message once the canvas was closed: {closed}"
    )
    relabeled_closed = [*relabeled_open[:2], ("Browser", "Server", "Load the chat list", False)]
    stored = stored_elements(owner, created["id"])
    assert _messages(stored) == relabeled_closed, (
        f"the canvas saved the messages as {_messages(stored)}"
    )
    assert {"retry", "checked"} <= set(stored["nodes"]), (
        f"relabeling a message lost other boxes: {sorted(stored['nodes'])}"
    )


def _listing(actor: Actor, **params) -> tuple[list[str], int]:
    """The titles the canvas list shows `actor` for these search parameters, and its total."""
    with actor.client() as client:
        listed = _ok(client.get(f"{CANVASES}/search", params=params))
    return [canvas["title"] for canvas in listed["items"]], listed["total"]


def _owners(actor: Actor) -> list[str]:
    with actor.client() as client:
        return [owner["id"] for owner in _ok(client.get(f"{CANVASES}/owners"))]


def test_the_canvas_list_filters_sorts_and_counts_what_the_account_may_open(make_user, canvas_on):
    me, reading_from, writing_with, unrelated = make_user(), make_user(), make_user(), make_user()
    tag = _tag()
    title = {name: f"{name} {tag}" for name in ("Charlie", "Alpha", "Delta", "Bravo", "Echo")}
    charlie = create_canvas(me, title["Charlie"])
    create_canvas(me, title["Alpha"])
    delta = create_canvas(writing_with, title["Delta"])
    _share(writing_with, delta["id"], *_readers_and_writers(writers=[me]))
    bravo = create_canvas(reading_from, title["Bravo"])
    _share(reading_from, bravo["id"], *_readers_and_writers(readers=[me]))
    create_canvas(unrelated, title["Echo"])
    title["Charlie"] = f"Charlie v2 {tag}"
    _ok(_rename(me, charlie["id"], title["Charlie"]))

    def shown(*names: str) -> tuple[list[str], int]:
        return [title[name] for name in names], len(names)

    expected = {
        "newest change first": ({}, shown("Charlie", "Bravo", "Delta", "Alpha")),
        "oldest change first": ({"direction": "asc"}, shown("Alpha", "Delta", "Bravo", "Charlie")),
        "by title": (
            {"order_by": "name", "direction": "asc"},
            shown("Alpha", "Bravo", "Charlie", "Delta"),
        ),
        "by title, reversed": (
            {"order_by": "name", "direction": "desc"},
            shown("Delta", "Charlie", "Bravo", "Alpha"),
        ),
        "oldest first": (
            {"order_by": "created_at", "direction": "asc"},
            shown("Charlie", "Alpha", "Delta", "Bravo"),
        ),
        "created by you": ({"view_option": "created"}, shown("Charlie", "Alpha")),
        "shared with you": ({"view_option": "shared"}, shown("Bravo", "Delta")),
        "with write access": ({"permission": "write"}, shown("Charlie", "Delta", "Alpha")),
        "read only": ({"permission": "read_only"}, shown("Bravo")),
        "shared with you, write access": (
            {"view_option": "shared", "permission": "write"},
            shown("Delta"),
        ),
        "one owner": ({"owner_ids": [reading_from.id]}, shown("Bravo")),
        "two owners": ({"owner_ids": [reading_from.id, writing_with.id]}, shown("Bravo", "Delta")),
        "an owner whose canvases you may not open": ({"owner_ids": [unrelated.id]}, shown()),
    }
    answered = {case: _listing(me, query=tag, **params) for case, (params, _) in expected.items()}
    wrong = {case: answered[case] for case, (_, want) in expected.items() if answered[case] != want}
    assert not wrong, f"the canvas list shows (titles, total): {wrong}"

    owners = _owners(me)
    assert owners[0] == me.id and set(owners[1:]) == {reading_from.id, writing_with.id}, (
        f"the owner filter offers {owners}: the account first, then whoever shared a canvas with it"
    )
    assert _owners(unrelated) == [unrelated.id], (
        "the owner filter offers owners of canvases it may not open"
    )
    with me.client() as client:
        too_many = client.get(
            f"{CANVASES}/search", params={"owner_ids": [f"user-{n}" for n in range(51)]}
        )
        most = client.get(
            f"{CANVASES}/search", params={"owner_ids": [f"user-{n}" for n in range(50)]}
        )
    assert too_many.status_code == 422, (
        f"51 owners in one filter were accepted: {too_many.status_code}"
    )
    assert most.status_code == 200, f"50 owners in one filter were refused: {most.text}"


# shares one boot with test_admin_shared_chat_access and test_tool_source_exposure
RESTRICTED_ADMIN_ENV = {"ENABLE_ADMIN_CHAT_ACCESS": "false", "BYPASS_ADMIN_ACCESS_CONTROL": "false"}


@pytest.mark.slow
def test_an_admin_lists_everyones_canvases_only_while_admins_bypass_access_control(
    admin, make_user, canvas_on, instance_with, preserve
):
    owner = make_user()
    tag = _tag()
    private = create_canvas(owner, f"Private {tag}")
    assert _found(admin, tag) == [private["id"]], (
        "by default an admin's list leaves out a user's canvas"
    )
    assert owner.id in _owners(admin), "by default an admin's owner filter leaves out a user"

    restricted = instance_with(RESTRICTED_ADMIN_ENV)
    preserve("admin_config", on=restricted)
    restricted_admin = admin_of(restricted)
    switch_canvas(restricted_admin, True)
    sharing, keeping = create_user(restricted), create_user(restricted)
    shared = create_canvas(sharing, f"Shared {tag}")
    _share(sharing, shared["id"], *_readers_and_writers(readers=[restricted_admin]))
    kept = create_canvas(keeping, f"Private {tag}")

    assert _found(restricted_admin, tag) == [shared["id"]], (
        "with BYPASS_ADMIN_ACCESS_CONTROL off an admin's list holds more than what was shared"
    )
    assert keeping.id not in _owners(restricted_admin), (
        "with BYPASS_ADMIN_ACCESS_CONTROL off the owner filter offers an owner of nothing shared"
    )
    assert _get(restricted_admin, kept["id"]).status_code == 200, (
        "an admin can no longer open a known canvas by its id with BYPASS_ADMIN_ACCESS_CONTROL off"
    )


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _screenshot(actor: Actor, upstream, canvas_id: str, ids: list[str] | None = None):
    """Have the model call `manage_canvas(method='screenshot')`; return (tool text, image URLs)."""
    prompt = f"screenshot canvas ({_tag()})"
    arguments: dict = {"method": "screenshot", "id": canvas_id}
    if ids is not None:
        arguments["ids"] = ids
    mentioned = reply.mentioning(prompt)
    upstream.queue(
        reply.tool_call("manage_canvas", arguments, match=mentioned),
        reply.text("seen", match=mentioned),
    )
    with actor.client() as client:
        ask(client, prompt)
    requests = [request for request in upstream.chat_requests() if mentioned(request)]
    assert len(requests) >= 2, f"manage_canvas screenshot did not send a follow-up: {requests}"
    messages = reply.conversation(requests[-1])
    tool_texts = [entry["content"] for entry in messages if entry["role"] == "tool"]
    assert tool_texts, f"manage_canvas screenshot produced no tool message: {messages}"
    images = [
        part["image_url"]["url"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]
    return tool_texts[-1], images


def _png_dimensions(data_url: str) -> tuple[bytes, int, int]:
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix), f"screenshot is not a PNG data URL: {data_url[:60]!r}"
    raw = base64.b64decode(data_url.removeprefix(prefix))
    assert raw[:8] == PNG_MAGIC and len(raw) >= 24, "screenshot payload is not a valid PNG"
    width, height = struct.unpack(">II", raw[16:24])
    return raw, width, height


def test_manage_canvas_screenshot_returns_an_image_filters_by_ids_and_refuses_empty_or_unknown(
    make_user, upstream, canvas_on
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    tag = _tag()
    empty = create_canvas(owner, f"Empty {tag}")
    canvas = create_canvas(owner, f"Wide board {tag}")
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader]))
    populated = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[
            {"action": "add_node", "node": {"id": "left", **_box(f"Left {tag}", x=0, y=0)}},
            {"action": "add_node", "node": {"id": "right", **_box(f"Right {tag}", x=2000, y=0)}},
            {
                "action": "add_edge",
                "edge": {"id": "bridge", "fromNode": "left", "toNode": "right", "label": "link"},
            },
        ],
    )
    assert populated.get("status") == "success", populated

    _, full_images = _screenshot(owner, upstream, canvas["id"])
    assert len(full_images) == 1, f"expected one image for a populated canvas: {full_images}"
    full_bytes, full_w, full_h = _png_dimensions(full_images[0])
    assert full_w > 0 and full_h > 0 and full_w > full_h * 2, (
        f"full screenshot of wide board had unexpected dimensions: {full_w}x{full_h}"
    )

    _, reader_images = _screenshot(reader, upstream, canvas["id"])
    assert len(reader_images) == 1, f"a reader could not screenshot the canvas: {reader_images}"
    _png_dimensions(reader_images[0])

    _, subset_images = _screenshot(owner, upstream, canvas["id"], ids=["left"])
    assert len(subset_images) == 1, f"selective ids screenshot returned no image: {subset_images}"
    subset_bytes, sub_w, sub_h = _png_dimensions(subset_images[0])
    assert subset_bytes != full_bytes and (sub_w / sub_h) < (full_w / full_h) / 2, (
        f"selective ids=['left'] did not frame only the node: "
        f"subset={sub_w}x{sub_h} vs full={full_w}x{full_h}"
    )

    _, edge_images = _screenshot(owner, upstream, canvas["id"], ids=["bridge"])
    assert len(edge_images) == 1, f"selective edge id screenshot returned no image: {edge_images}"
    _png_dimensions(edge_images[0])

    unknown_text, unknown_images = _screenshot(
        owner, upstream, canvas["id"], ids=["left", "no-such-id"]
    )
    unknown = json.loads(unknown_text)
    assert "error" in unknown and "no-such-id" in unknown["error"], (
        f"unknown node/edge id was not refused: {unknown}"
    )
    assert unknown_images == [], f"unknown id still sent an image: {unknown_images}"

    empty_text, empty_images = _screenshot(owner, upstream, empty["id"])
    assert "error" in json.loads(empty_text), f"an empty canvas screenshot succeeded: {empty_text}"
    assert empty_images == [], f"an empty canvas sent an image: {empty_images}"

    stranger_text, stranger_images = _screenshot(stranger, upstream, canvas["id"])
    assert "error" in json.loads(stranger_text), (
        f"a stranger screenshotted someone else's canvas: {stranger_text}"
    )
    assert stranger_images == [], f"a stranger received a canvas image: {stranger_images}"


def test_attaching_a_canvas_to_a_chat_sends_its_content_only_to_accounts_with_access(
    admin, make_user, upstream, canvas_on
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    tag = _tag()
    title = f"Pipeline {tag}"
    canvas = create_canvas(owner, title)
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader]))
    populated = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[
            {"action": "add_node", "node": {"id": "ingest", **_box(f"Ingest {tag}", x=0, y=0)}},
            {"action": "add_node", "node": {"id": "vault", **_box(f"Vault {tag}", x=300, y=0)}},
            {
                "action": "add_edge",
                "edge": {"fromNode": "ingest", "toNode": "vault", "label": f"seals-{tag}"},
            },
        ],
    )
    assert populated.get("status") == "success", populated

    def ask_with_canvas(actor: Actor, model_id: str, attachment_name: str) -> str:
        prompt = f"summarise this canvas ({_tag()})"
        answering = reply.answering(prompt)
        upstream.queue(reply.text("summarised", match=answering))
        with actor.client() as client:
            ask(
                client,
                prompt,
                model=model_id,
                chat_files=[{"type": "canvas", "id": canvas["id"], "name": attachment_name}],
            )
        requests = [request for request in upstream.chat_requests() if answering(request)]
        assert requests, f"the provider never received {prompt!r}"
        return json.dumps(requests[0]["messages"])

    with preset_with_capabilities(admin, {"file_context": True}) as model_id:
        for actor, label in ((owner, "owner"), (reader, "reader")):
            sent = ask_with_canvas(actor, model_id, title)
            for expected in (title, f"Ingest {tag}", f"Vault {tag}", f"seals-{tag}"):
                assert expected in sent, (
                    f"attaching the canvas as {label} left {expected!r} out of retrieval context"
                )

        stranger_sent = ask_with_canvas(stranger, model_id, "unrelated")
        leaked = [
            secret
            for secret in (title, f"Ingest {tag}", f"Vault {tag}", f"seals-{tag}")
            if secret in stranger_sent
        ]
        assert not leaked, (
            f"attaching an unshared canvas leaked another user's content to a stranger: {leaked}"
        )


def _wait_for_cursor(received: list[dict], check, timeout: float = 10.0) -> dict | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for payload in list(received):
            if check(payload):
                return payload
        time.sleep(0.05)
    return None


def test_live_cursor_broadcasts_to_authorized_viewers_and_rejects_non_readers(make_user, canvas_on):
    owner, reader, stranger = make_user(), make_user(), make_user()
    canvas = create_canvas(owner, f"Cursors {_tag()}")
    _share(owner, canvas["id"], *_readers_and_writers(readers=[reader]))
    document_id = f"canvas:{canvas['id']}"

    with (
        connected(owner) as owners_tab,
        connected(reader) as readers_tab,
        connected(stranger) as strangers_tab,
    ):
        owners_cursors: list[dict] = []
        readers_cursors: list[dict] = []
        strangers_cursors: list[dict] = []
        owners_tab.client.on("ydoc:awareness:update", owners_cursors.append)
        readers_tab.client.on("ydoc:awareness:update", readers_cursors.append)
        strangers_tab.client.on("ydoc:awareness:update", strangers_cursors.append)

        _open(owners_tab, canvas["id"])
        _open(readers_tab, canvas["id"])
        assert _is_refused(strangers_tab, canvas["id"]), (
            "a stranger was let into the canvas room before sending a cursor"
        )

        owners_tab.call(
            "ydoc:awareness:update", {"document_id": document_id, "update": {"x": 120, "y": 240}}
        )
        seen_move = _wait_for_cursor(
            readers_cursors,
            lambda payload: (
                payload.get("document_id") == document_id
                and payload.get("update") == {"x": 120, "y": 240}
            ),
        )
        assert seen_move == {
            "document_id": document_id,
            "user_id": owner.id,
            "update": {"x": 120, "y": 240},
        }, f"the reader did not receive the owner's cursor position: {readers_cursors}"
        assert owners_cursors == [], f"the sender got their own cursor back: {owners_cursors}"

        owners_tab.call("ydoc:awareness:update", {"document_id": document_id, "update": None})
        seen_clear = _wait_for_cursor(
            readers_cursors,
            lambda payload: (
                payload.get("document_id") == document_id and payload.get("update") is None
            ),
        )
        assert seen_clear == {
            "document_id": document_id,
            "user_id": owner.id,
            "update": None,
        }, f"the reader did not receive the owner's cursor clear: {readers_cursors}"

        readers_tab.call(
            "ydoc:awareness:update",
            {"document_id": document_id, "user_id": owner.id, "update": {"x": 45, "y": 80}},
        )
        seen_reader = _wait_for_cursor(
            owners_cursors,
            lambda payload: (
                payload.get("document_id") == document_id
                and payload.get("update") == {"x": 45, "y": 80}
            ),
        )
        assert seen_reader == {
            "document_id": document_id,
            "user_id": reader.id,
            "update": {"x": 45, "y": 80},
        }, f"the reader's cursor did not carry their authenticated user id: {owners_cursors}"

        strangers_tab.call(
            "ydoc:awareness:update", {"document_id": document_id, "update": {"x": 999, "y": 999}}
        )
        owners_tab.call(
            "ydoc:awareness:update", {"document_id": document_id, "update": {"x": 50, "y": 60}}
        )
        assert (
            _wait_for_cursor(
                readers_cursors,
                lambda payload: payload.get("update") == {"x": 50, "y": 60},
            )
            is not None
        ), "the owner's follow-up cursor never arrived"
        # long enough for a stranger's cursor to arrive too, had the server let it through
        time.sleep(0.5)

        assert strangers_cursors == [], (
            f"a non-reader received cursor broadcasts for an unshared canvas: {strangers_cursors}"
        )
        assert not any(
            payload.get("user_id") == stranger.id or payload.get("update") == {"x": 999, "y": 999}
            for payload in owners_cursors + readers_cursors
        ), (
            "a non-reader's cursor broadcast reached viewers in the canvas room: "
            f"owner={owners_cursors}, reader={readers_cursors}"
        )


def _nested_mermaid_flowchart(depth: int) -> str:
    opens = [f"subgraph g{level}" for level in range(depth)]
    closes = ["end"] * depth
    return "\n".join(["flowchart TD", *opens, "leaf[Leaf]", *closes])


def test_the_models_canvas_edits_enforce_size_path_and_nesting_limits(
    make_user, upstream, canvas_on
):
    """open-webui/open-webui#36759: canvas tool edits cap element count, path size and nesting."""
    owner = make_user()
    tag = _tag()
    canvas = create_canvas(owner, f"Limits {tag}")
    seeded = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[{"action": "add_node", "node": {"id": "keep", **_box(f"Keep {tag}")}}],
    )
    assert seeded.get("status") == "success", seeded
    before = stored_elements(owner, canvas["id"])

    # Explicit ids and coordinates avoid quadratic id generation and layout on pre-fix refs.
    too_many_nodes = [
        {
            "action": "add_node",
            "node": {"id": f"n{index}", "text": "x", "x": 0, "y": 0, "width": 10, "height": 10},
        }
        for index in range(5_001)
    ]
    # One line command with internal whitespace isolates the character limit from the point limit.
    over_length_path = "M0 0" + " " * 100_000 + "L10 10"
    assert len(over_length_path) > 100_000
    # Each path command expands to 24 drawn points (834 * 24 = 20,016 > 20,000) in ~2.5 KB.
    over_points_path = "M0 0 " + "H1 " * 834
    assert len(over_points_path) <= 100_000

    rejected_cases = [
        ("more than 5,000 elements", too_many_nodes),
        ("a path over 100,000 characters", [{"action": "draw", "path": over_length_path}]),
        ("a path over 20,000 points", [{"action": "draw", "path": over_points_path}]),
        (
            "Mermaid subgraphs nested 21 deep",
            [{"action": "mermaid", "source": _nested_mermaid_flowchart(21)}],
        ),
        (
            "Mermaid source over 200,000 characters",
            [{"action": "mermaid", "source": "flowchart TD\n%% " + "a" * 200_000 + "\nA-->B"}],
        ),
        (
            "Mermaid flowchart statement over 1,000 characters",
            [{"action": "mermaid", "source": "flowchart TD\nA[" + "x" * 1_000 + "]"}],
        ),
    ]
    for label, operations in rejected_cases:
        with owner.client() as client:
            raw = run_tool(
                client,
                upstream,
                "manage_canvas",
                {"method": "update", "id": canvas["id"], "operations": operations},
            )
        assert stored_elements(owner, canvas["id"]) == before, (
            f"refused canvas edit ({label}) still modified the canvas"
        )
        answered = json.loads(raw)
        assert "error" in answered, f"canvas tool accepted {label}: {answered}"

    rejected_create = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Too deep {tag}",
        operations=[{"action": "mermaid", "source": _nested_mermaid_flowchart(21)}],
    )
    assert "error" in rejected_create, (
        f"canvas create accepted Mermaid subgraphs nested 21 deep: {rejected_create}"
    )
    assert _found(owner, f"too deep {tag}") == [], (
        "a refused canvas create still left a canvas behind"
    )

    valid_edit = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas["id"],
        operations=[
            {"action": "add_node", "node": {"id": "extra", **_box("Extra", x=240, y=0)}},
            {"action": "draw", "path": "M0 0 L40 0 L40 40"},
            {"action": "mermaid", "source": _nested_mermaid_flowchart(20)},
            {"action": "mermaid", "source": "flowchart TD\nM[" + "x" * 997 + "]"},
        ],
    )
    assert valid_edit.get("status") == "success", f"valid canvas edit was refused: {valid_edit}"
    after = stored_elements(owner, canvas["id"])
    assert {"keep", "extra"} <= set(after["nodes"]), (
        f"valid edit did not preserve existing node and add new node: {sorted(after['nodes'])}"
    )


SPECIAL_LABELS_MERMAID = """flowchart TD
    A[one; two] --> B["arr[0]"]
    B -->|"a|b"| C["x &gt; y #42; z #gt; &#62; #62; #0;"]
    C -- yes; no --> D[End]
    E --- F --> G"""

ENTITY_SEQUENCE_MERMAID = """sequenceDiagram
    participant B as Browser
    participant S as Server
    B->>S: a &gt; b #42; c #gt; d &#62; e #62;"""


def test_mermaid_flowcharts_handle_special_labels_chained_links_and_character_codes(
    make_user, upstream, canvas_on
):
    """open-webui/open-webui#36892 (fix 7bfd935080): semicolons, brackets, pipes, chained links
    and HTML/numeric character codes in Mermaid flowcharts and sequence diagrams."""
    owner = make_user()
    tag = _tag()

    created = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Mermaid labels {tag}",
        operations=[{"action": "mermaid", "source": SPECIAL_LABELS_MERMAID}],
    )
    assert created.get("status") == "success", (
        f"flowchart with semicolons/brackets/pipes/entities was rejected: {created}"
    )
    canvas_id = created["id"]
    stored = stored_elements(owner, canvas_id)
    shapes, edges = _diagram(stored)
    expected_c = "x > y * z > > > #0;"
    assert set(shapes) == {"one; two", "arr[0]", expected_c, "End", "E", "F", "G"}, (
        f"flowchart labels or chained nodes came out wrong: {shapes}"
    )
    assert edges == {
        ("one; two", "arr[0]", None),
        ("arr[0]", expected_c, "a|b"),
        (expected_c, "End", "yes; no"),
        ("E", "F", None),
        ("F", "G", None),
    }, f"flowchart arrows or labels came out wrong: {edges}"

    before_invalid = stored_elements(owner, canvas_id)
    rejected = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[{"action": "mermaid", "source": "flowchart TD\nA --- some text --> B"}],
    )
    assert "error" in rejected, (
        f"invalid `A --- some text --> B` Mermaid syntax was accepted: {rejected}"
    )
    assert stored_elements(owner, canvas_id) == before_invalid

    seq = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Sequence entities {tag}",
        operations=[{"action": "mermaid", "source": ENTITY_SEQUENCE_MERMAID}],
    )
    assert seq.get("status") == "success", f"sequence diagram with entities failed: {seq}"
    assert _messages(stored_elements(owner, seq["id"])) == [
        ("Browser", "Server", "a > b * c > d > e >", False)
    ]


def _tool_with(actor: Actor, upstream, name: str, arguments: dict, **options) -> dict | list:
    """What a builtin canvas tool returned when called with extra chat options like `machine_id`."""
    with actor.client() as client:
        return json.loads(run_tool(client, upstream, name, arguments, **options))


def _node_by_id(viewed: dict, node_id: str) -> dict:
    matches = [node for node in viewed.get("nodes") or [] if node.get("id") == node_id]
    assert len(matches) == 1, f"expected one node {node_id!r} in view: {viewed}"
    return matches[0]


MACHINE_SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "Open Terminal", "version": "1"},
    "paths": {
        "/files/list": {
            "get": {"operationId": "list_files", "responses": {"200": {"description": "ok"}}}
        }
    },
}


def _set_default_permissions(admin: Actor, **sections: dict) -> None:
    with admin.client() as client:
        current = _ok(client.get(DEFAULT_PERMISSIONS))
        updated = {
            **current,
            **{
                section: {**current.get(section, {}), **values}
                for section, values in sections.items()
            },
        }
        _ok(client.post(DEFAULT_PERMISSIONS, json=updated))


def _upload_file(actor: Actor, filename: str, content: bytes, content_type: str) -> dict:
    with actor.client() as client:
        return _ok(
            client.post(
                "/api/v1/files/?process=false",
                files={"file": (filename, content, content_type)},
            )
        )


def test_live_html_nodes_validate_source_hide_html_until_requested_and_screenshot(
    make_user, upstream, canvas_on
):
    owner, reader, stranger = make_user(), make_user(), make_user()
    tag = _tag()
    initial_html = (
        f"<style>#app{{color:var(--owui-text)}}</style>"
        f"<div id='app'>Calculator {tag}</div>"
        "<script>document.getElementById('app').dataset.ready='1';</script>"
    )
    updated_html = (
        f"<div id='app'>Updated {tag}</div>"
        "<div class='chart-container'><canvas id='c'></canvas></div>"
        "<script>window.updated=true;</script>"
    )

    created = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Live HTML {tag}",
        operations=[
            {
                "action": "add_node",
                "node": {
                    "id": "calc",
                    "type": "html",
                    "label": f"Tip calculator {tag}",
                    "html": initial_html,
                    "width": 360,
                },
            },
            {"action": "add_node", "node": {"id": "note", **_box(f"Convert me {tag}", x=600)}},
        ],
    )
    assert created.get("status") == "success", f"valid HTML node was refused: {created}"
    canvas_id = created["id"]
    _share(owner, canvas_id, *_readers_and_writers(readers=[reader]))

    stored = stored_elements(owner, canvas_id)
    stored_calc = stored["nodes"]["calc"]
    assert stored_calc["type"] == "html" and stored_calc["label"] == f"Tip calculator {tag}"
    assert (stored_calc["width"], stored_calc["height"]) == (360, 320), (
        f"HTML node without height did not get default height 320: {stored_calc}"
    )
    assert stored_calc.get("fit") is True, f"HTML node without height missed fit: {stored_calc}"
    assert "html" not in stored_calc, f"HTML source was stored inline on the node: {stored_calc}"
    stored_file_id = stored_calc.get("file")
    assert isinstance(stored_file_id, str) and stored_file_id, (
        f"HTML node was stored without a file id: {stored_calc}"
    )

    with owner.client() as client:
        owner_file = client.get(f"/api/v1/files/{stored_file_id}/content")
    assert owner_file.status_code == 200 and owner_file.text == initial_html
    with reader.client() as client:
        reader_file = client.get(f"/api/v1/files/{stored_file_id}/content")
    assert reader_file.status_code == 200 and reader_file.text == initial_html, (
        f"a canvas reader could not fetch the HTML node's stored page: {reader_file.status_code}"
    )
    with stranger.client() as client:
        assert client.get(f"/api/v1/files/{stored_file_id}/content").status_code in REFUSED, (
            "a stranger fetched the HTML node's stored page"
        )

    for actor, role in ((owner, "owner"), (reader, "reader")):
        summary_view = _tool(actor, upstream, "manage_canvas", method="view", id=canvas_id)
        summary_calc = _node_by_id(summary_view, "calc")
        assert "html" not in summary_calc and initial_html not in json.dumps(summary_view), (
            f"view without ids included html for {role}: {summary_calc}"
        )
        assert "file" not in summary_calc and "fit" not in summary_calc, (
            f"view exposed internal file or fit fields for {role}: {summary_calc}"
        )

        detailed_view = _tool(
            actor, upstream, "manage_canvas", method="view", id=canvas_id, ids=["calc"]
        )
        detailed_calc = _node_by_id(detailed_view, "calc")
        assert detailed_calc.get("html") == initial_html, (
            f"view with ids=['calc'] did not return the html for {role}: {detailed_calc}"
        )
        assert "file" not in detailed_calc and "fit" not in detailed_calc, (
            f"view with ids exposed internal file or fit fields for {role}: {detailed_calc}"
        )

    other_ids_view = _tool(
        owner, upstream, "manage_canvas", method="view", id=canvas_id, ids=["note"]
    )
    assert "html" not in _node_by_id(other_ids_view, "calc"), (
        f"view with unrelated ids still returned html: {other_ids_view}"
    )

    updated = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[
            {"action": "update", "id": "calc", "changes": {"html": updated_html, "height": 500}},
            {
                "action": "update",
                "id": "note",
                "changes": {"type": "html", "html": f"<p>Converted {tag}</p>"},
            },
        ],
    )
    assert updated.get("status") == "success", f"updating HTML nodes failed: {updated}"
    stored_after = stored_elements(owner, canvas_id)
    assert stored_after["nodes"]["calc"]["height"] == 500
    assert not stored_after["nodes"]["calc"].get("fit"), (
        f"setting an explicit height left fit on the HTML node: {stored_after['nodes']['calc']}"
    )
    assert (stored_after["nodes"]["note"]["width"], stored_after["nodes"]["note"]["height"]) == (
        480,
        320,
    ), f"converting a text box to HTML kept its old size: {stored_after['nodes']['note']}"

    for actor in (owner, reader):
        viewed = _tool(actor, upstream, "manage_canvas", method="view", id=canvas_id, ids=["calc"])
        assert _node_by_id(viewed, "calc").get("html") == updated_html, (
            f"view with ids did not return the updated html: {viewed}"
        )

    before_invalid = stored_elements(owner, canvas_id)
    oversized_html = "<p>" + "a" * MAX_HTML_BYTES + "</p>"
    rejected_cases = [
        ("empty html", [{"action": "add_node", "node": {"id": "b1", "type": "html", "html": ""}}]),
        (
            "whitespace-only html",
            [{"action": "add_node", "node": {"id": "b2", "type": "html", "html": "  \n\t "}}],
        ),
        (
            "html over 256 KiB",
            [{"action": "add_node", "node": {"id": "b3", "type": "html", "html": oversized_html}}],
        ),
        (
            "external script src",
            [
                {
                    "action": "add_node",
                    "node": {
                        "id": "b4",
                        "type": "html",
                        "html": '<script src="https://example.com/lib.js"></script>',
                    },
                }
            ],
        ),
        (
            "uppercase external script src",
            [
                {
                    "action": "add_node",
                    "node": {
                        "id": "b5",
                        "type": "html",
                        "html": '<SCRIPT SRC="https://example.com/lib.js"></SCRIPT>',
                    },
                }
            ],
        ),
        (
            "ES module script",
            [
                {
                    "action": "add_node",
                    "node": {
                        "id": "b6",
                        "type": "html",
                        "html": '<script type="module">export const n = 1;</script>',
                    },
                }
            ],
        ),
        (
            "unquoted ES module script",
            [
                {
                    "action": "add_node",
                    "node": {
                        "id": "b7",
                        "type": "html",
                        "html": "<script type=module>import x from './x.js';</script>",
                    },
                }
            ],
        ),
        (
            "file field instead of html on add_node",
            [{"action": "add_node", "node": {"id": "b8", "type": "html", "file": stored_file_id}}],
        ),
        (
            "file field instead of html on update",
            [
                {
                    "action": "update",
                    "id": "calc",
                    "changes": {"type": "html", "file": stored_file_id},
                }
            ],
        ),
        (
            "html node missing html",
            [{"action": "add_node", "node": {"id": "b9", "type": "html", "label": "Missing"}}],
        ),
    ]
    for label, operations in rejected_cases:
        refused = _tool(
            owner, upstream, "manage_canvas", method="update", id=canvas_id, operations=operations
        )
        assert "error" in refused, f"HTML node accepted {label}: {refused}"
        assert stored_elements(owner, canvas_id) == before_invalid, (
            f"refused HTML operation ({label}) still modified the canvas"
        )

    bad_create = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Bad HTML {tag}",
        operations=[
            {
                "action": "add_node",
                "node": {
                    "id": "bad",
                    "type": "html",
                    "html": '<script src="https://example.com/x.js"></script>',
                },
            }
        ],
    )
    assert "error" in bad_create, f"create accepted external script HTML: {bad_create}"
    assert _found(owner, f"bad html {tag}") == [], "refused HTML create left a canvas behind"

    exact_limit_html = "<div>" + "a" * (MAX_HTML_BYTES - 11) + "</div>"
    assert len(exact_limit_html.encode("utf-8")) == MAX_HTML_BYTES
    at_limit = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[
            {
                "action": "add_node",
                "node": {"id": "maxpage", "type": "html", "html": exact_limit_html, "height": 200},
            }
        ],
    )
    assert at_limit.get("status") == "success", f"HTML at exact 256 KiB was refused: {at_limit}"

    shot_text, shot_images = _screenshot(owner, upstream, canvas_id, ids=["calc"])
    assert len(shot_images) == 1, f"screenshot of HTML node returned no image: {shot_text}"
    shot_bytes, width, height = _png_dimensions(shot_images[0])
    assert width > 0 and height > 0, f"HTML screenshot had empty dimensions: {width}x{height}"
    with Image.open(io.BytesIO(shot_bytes)) as rendered:
        colors = rendered.convert("RGB").getcolors(maxcolors=256)
    assert colors is None or len(colors) > 1, (
        "server-side screenshot of HTML node rendered a blank white image instead of a placeholder"
    )
    assert "plain boxes" in shot_text.lower(), (
        f"server-side HTML screenshot note did not mention plain boxes: {shot_text}"
    )


def test_artifact_refs_resolve_only_for_viewers_with_artifact_access_and_capability(
    admin, make_user, upstream, preserve
):
    preserve("admin_config", "permissions")
    switch_canvas(admin, True, ENABLE_FOLDERS=True)
    switch_artifacts(admin, True, ENABLE_FOLDERS=True)

    owner, reader, no_cap_reader, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], ARTIFACT_SHARING)
    tag = _tag()

    private_art = create_artifact(owner, f"Private dashboard {tag}")
    shared_art = create_artifact(owner, f"Shared calculator {tag}")
    with owner.client() as client:
        _ok(
            client.post(
                f"{ARTIFACTS}/{shared_art['id']}/access/update",
                json={
                    "access_grants": [
                        grant("user", reader.id, "read"),
                        grant("user", no_cap_reader.id, "read"),
                    ]
                },
            )
        )

    created = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Artifact refs {tag}",
        operations=[
            {
                "action": "add_node",
                "node": {
                    "id": "priv-art",
                    "type": "ref",
                    "ref": {"type": "artifact", "id": private_art["id"]},
                },
            },
            {
                "action": "add_node",
                "node": {
                    "id": "pub-art",
                    "type": "ref",
                    "ref": {"type": "artifact", "id": shared_art["id"]},
                },
            },
        ],
    )
    assert created.get("status") == "success", f"placing artifact refs failed: {created}"
    canvas_id = created["id"]
    _share(owner, canvas_id, *_readers_and_writers(readers=[reader, no_cap_reader, stranger]))

    stored = stored_elements(owner, canvas_id)
    for node_id in ("priv-art", "pub-art"):
        node = stored["nodes"][node_id]
        assert (node.get("width"), node.get("height")) == (640, 480), (
            f"artifact ref {node_id} did not get default 640x480 size: {node}"
        )

    def refs_for(actor: Actor) -> dict:
        with actor.client() as client:
            return _ok(client.get(f"{CANVASES}/{canvas_id}/refs"))

    expected_private = {"title": private_art["title"], "href": f"/artifacts/{private_art['id']}"}
    expected_shared = {"title": shared_art["title"], "href": f"/artifacts/{shared_art['id']}"}

    for actor, label in ((owner, "owner"), (admin, "admin")):
        seen_refs = refs_for(actor)
        assert seen_refs == {"priv-art": expected_private, "pub-art": expected_shared}, (
            f"{label} did not see resolved artifact refs: {seen_refs}"
        )
        viewed = _tool(actor, upstream, "manage_canvas", method="view", id=canvas_id)
        assert _node_by_id(viewed, "priv-art").get("state") == expected_private
        assert _node_by_id(viewed, "pub-art").get("state") == expected_shared

    unavailable = {"unavailable": True}

    reader_refs = refs_for(reader)
    assert reader_refs == {"priv-art": unavailable, "pub-art": expected_shared}, (
        f"reader saw wrong artifact refs: {reader_refs}"
    )
    assert private_art["title"] not in json.dumps(reader_refs)
    reader_view = _tool(reader, upstream, "manage_canvas", method="view", id=canvas_id)
    assert _node_by_id(reader_view, "pub-art").get("state") == expected_shared
    assert _node_by_id(reader_view, "priv-art").get("state") == unavailable
    assert private_art["title"] not in json.dumps(reader_view)

    stranger_refs = refs_for(stranger)
    assert stranger_refs == {"priv-art": unavailable, "pub-art": unavailable}, (
        f"a viewer without artifact access saw resolved refs: {stranger_refs}"
    )
    stranger_view = _tool(stranger, upstream, "manage_canvas", method="view", id=canvas_id)
    for secret in (
        private_art["title"],
        shared_art["title"],
        expected_private["href"],
        expected_shared["href"],
    ):
        assert secret not in json.dumps(stranger_refs)
        assert secret not in json.dumps(stranger_view)
    assert _node_by_id(stranger_view, "priv-art").get("state") == unavailable
    assert _node_by_id(stranger_view, "pub-art").get("state") == unavailable

    # Disable default features.artifacts and grant it only to owner and reader, not no_cap_reader.
    _set_default_permissions(admin, features={"artifacts": False})
    make_group(admin, [owner, reader], {"features": {"artifacts": True}})

    no_cap_refs = refs_for(no_cap_reader)
    assert no_cap_refs == {"priv-art": unavailable, "pub-art": unavailable}, (
        f"a user without features.artifacts resolved an artifact ref: {no_cap_refs}"
    )
    assert shared_art["title"] not in json.dumps(no_cap_refs)
    no_cap_view = _tool(no_cap_reader, upstream, "manage_canvas", method="view", id=canvas_id)
    assert _node_by_id(no_cap_view, "pub-art").get("state") == unavailable
    assert shared_art["title"] not in json.dumps(no_cap_view)

    assert refs_for(reader) == {"priv-art": unavailable, "pub-art": expected_shared}, (
        "a reader with features.artifacts lost access to their shared artifact ref"
    )
    assert refs_for(admin) == {"priv-art": expected_private, "pub-art": expected_shared}, (
        "admin lost access to artifact refs when default features.artifacts was turned off"
    )

    # Turning Artifacts off globally hides artifact refs even for owner and admin.
    switch_artifacts(admin, False)
    for actor, label in ((owner, "owner"), (reader, "reader"), (admin, "admin")):
        disabled_refs = refs_for(actor)
        assert disabled_refs == {"priv-art": unavailable, "pub-art": unavailable}, (
            f"{label} still resolved artifact refs with Artifacts off: {disabled_refs}"
        )

    switch_artifacts(admin, True)
    shot_text, shot_images = _screenshot(owner, upstream, canvas_id)
    assert len(shot_images) == 1 and _png_dimensions(shot_images[0])[1] > 0
    assert "plain boxes" in shot_text.lower(), (
        f"screenshot of artifact refs did not note plain boxes: {shot_text}"
    )


def test_non_image_file_nodes_and_machine_linked_files_enforce_access_sizing_and_privacy(
    admin, make_user, upstream, preserve
):
    preserve("admin_config", TERMINAL_SERVERS_CONFIG)
    switch_canvas(admin, True, ENABLE_FOLDERS=True)

    owner, reader, writer, other_owner = make_user(), make_user(), make_user(), make_user()
    tag = _tag()

    pdf_bytes = b"%PDF-1.4\n%canvas-test\n"
    mp3_bytes = b"ID3\x03\x00canvas-audio"
    csv_bytes = b"col1,col2\n1,2\n"
    pdf_file = _upload_file(owner, f"spec-{tag}.pdf", pdf_bytes, "application/pdf")
    mp3_file = _upload_file(owner, f"clip-{tag}.mp3", mp3_bytes, "audio/mpeg")
    csv_file = _upload_file(owner, f"table-{tag}.csv", csv_bytes, "text/csv")
    private_file = _upload_file(
        other_owner, f"secret-{tag}.txt", f"top-secret-{tag}".encode(), "text/plain"
    )

    created = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="create",
        title=f"Files board {tag}",
        operations=[
            {
                "action": "add_node",
                "node": {
                    "id": "pdf",
                    "type": "file",
                    "file": f"/api/v1/files/{pdf_file['id']}/content",
                },
            },
            {"action": "add_node", "node": {"id": "audio", "type": "file", "file": mp3_file["id"]}},
            {"action": "add_node", "node": {"id": "sheet", "type": "file", "file": csv_file["id"]}},
        ],
    )
    assert created.get("status") == "success", f"placing non-image files failed: {created}"
    canvas_id = created["id"]
    _share(owner, canvas_id, *_readers_and_writers(readers=[reader], writers=[writer]))

    stored = stored_elements(owner, canvas_id)
    expected_sizes = {
        "pdf": (f"spec-{tag}.pdf", 480, 620),
        "audio": (f"clip-{tag}.mp3", 360, 96),
        "sheet": (f"table-{tag}.csv", 480, 360),
    }
    for node_id, (filename, width, height) in expected_sizes.items():
        node = stored["nodes"][node_id]
        assert node["type"] == "file" and node.get("name") == filename, (
            f"non-image file node {node_id} lost its name: {node}"
        )
        assert (node.get("width"), node.get("height")) == (width, height), (
            f"non-image file node {node_id} got size {(node.get('width'), node.get('height'))}, "
            f"expected {(width, height)}"
        )
        assert node.get("source") is None, f"uploaded file got a machine source: {node}"

    copied_pdf_id = stored["nodes"]["pdf"]["file"]
    assert copied_pdf_id != pdf_file["id"], "file was not copied to the canvas"
    with reader.client() as client:
        reader_pdf = client.get(f"/api/v1/files/{copied_pdf_id}/content")
    assert reader_pdf.status_code == 200 and reader_pdf.content == pdf_bytes, (
        f"canvas reader could not fetch placed PDF: {reader_pdf.status_code}"
    )
    with other_owner.client() as client:
        assert client.get(f"/api/v1/files/{copied_pdf_id}/content").status_code in REFUSED, (
            "a stranger fetched a file placed on a private canvas"
        )

    # Non-image file access enforcement: owner cannot place another user's private file.
    before_unauth = stored_elements(owner, canvas_id)
    for ref_value in (private_file["id"], f"/api/v1/files/{private_file['id']}/content"):
        denied = _tool(
            owner,
            upstream,
            "manage_canvas",
            method="update",
            id=canvas_id,
            operations=[
                {"action": "add_node", "node": {"id": "stolen", "type": "file", "file": ref_value}}
            ],
        )
        assert "error" in denied, f"unauthorized file {ref_value!r} was placed on canvas: {denied}"
        assert stored_elements(owner, canvas_id) == before_unauth

    # Resizing a non-image file's width keeps its height instead of locking image aspect ratio.
    resized = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[{"action": "update", "id": "sheet", "changes": {"width": 600}}],
    )
    assert resized.get("status") == "success", resized
    sheet_after = stored_elements(owner, canvas_id)["nodes"]["sheet"]
    assert (sheet_after["width"], sheet_after["height"]) == (600, 360), (
        f"resizing width of non-image file distorted height: {sheet_after}"
    )

    # Client-forged `source` fields are stripped on add_node and update.
    forged = _tool(
        owner,
        upstream,
        "manage_canvas",
        method="update",
        id=canvas_id,
        operations=[
            {
                "action": "add_node",
                "node": {
                    "id": "forged-file",
                    "type": "file",
                    "file": csv_file["id"],
                    "source": {"machine": "spoofed", "path": "/etc/passwd", "user": owner.id},
                },
            },
            {
                "action": "add_node",
                "node": {
                    "id": "forged-text",
                    **_box("Plain box", x=900),
                    "source": {"machine": "spoofed", "path": "/etc/shadow", "user": owner.id},
                },
            },
            {
                "action": "update",
                "id": "pdf",
                "changes": {
                    "label": f"Spec v2 {tag}",
                    "source": {"machine": "spoofed", "path": "/root/secret", "user": owner.id},
                },
            },
        ],
    )
    assert forged.get("status") == "success", forged
    stored_forged = stored_elements(owner, canvas_id)
    for node_id in ("forged-file", "forged-text", "pdf"):
        assert stored_forged["nodes"][node_id].get("source") is None, (
            f"client-forged source survived on {node_id}: {stored_forged['nodes'][node_id]}"
        )
    owner_view_forged = _tool(owner, upstream, "manage_canvas", method="view", id=canvas_id)
    for node_id in ("forged-file", "forged-text", "pdf"):
        viewed_node = _node_by_id(owner_view_forged, node_id)
        assert "linked_to" not in viewed_node and "source" not in viewed_node, (
            f"forged source leaked into view for {node_id}: {viewed_node}"
        )

    # Machine-linked files via fake terminal: placement, sizing, update and linked_to privacy.
    glb_v1 = b"glTF-v1-model-bytes"
    glb_v2 = b"glTF-v2-model-bytes"
    docx_bytes = b"PK\x03\x04docx-payload"
    png_bytes = tiny_png()
    with serving_files() as server:
        server.route("GET", "/openapi.json", json_answer(MACHINE_SPEC))
        server.files["bracket.glb"] = glb_v1
        server.files["report.docx"] = docx_bytes
        server.files["render.png"] = png_bytes
        connection = server.connection(
            config={"access_grants": [read_grant(owner.id), read_grant(reader.id)]}
        )
        with admin.client() as client:
            configure_terminals(client, connection)
        machine_id = connection["id"]

        placed_machine = _tool_with(
            owner,
            upstream,
            "manage_canvas",
            {
                "method": "update",
                "id": canvas_id,
                "operations": [
                    {
                        "action": "add_node",
                        "node": {"id": "bracket", "type": "file", "file": "/home/user/bracket.glb"},
                    },
                    {
                        "action": "add_node",
                        "node": {"id": "report", "type": "file", "file": "/home/user/report.docx"},
                    },
                    {
                        "action": "add_node",
                        "node": {"id": "render", "type": "file", "file": "/home/user/render.png"},
                    },
                ],
            },
            machine_id=machine_id,
        )
        assert placed_machine.get("status") == "success", (
            f"placing files from connected machine failed: {placed_machine}"
        )

        # Missing machine path and unauthorized user (writer without terminal grant) are refused.
        before_machine_err = stored_elements(owner, canvas_id)
        missing_path = _tool_with(
            owner,
            upstream,
            "manage_canvas",
            {
                "method": "update",
                "id": canvas_id,
                "operations": [
                    {
                        "action": "add_node",
                        "node": {"id": "nope", "type": "file", "file": "/home/user/missing.glb"},
                    }
                ],
            },
            machine_id=machine_id,
        )
        assert "error" in missing_path, f"missing machine path was accepted: {missing_path}"
        assert stored_elements(owner, canvas_id) == before_machine_err

        no_machine_selected = _tool(
            writer,
            upstream,
            "manage_canvas",
            method="update",
            id=canvas_id,
            operations=[
                {
                    "action": "add_node",
                    "node": {"id": "stolen-m", "type": "file", "file": "/home/user/bracket.glb"},
                }
            ],
        )
        assert "error" in no_machine_selected, (
            f"writer without a machine placed a machine file: {no_machine_selected}"
        )
        assert stored_elements(owner, canvas_id) == before_machine_err

        refused_prompt = f"use machine ({tag})"
        with writer.client() as client:
            upstream.queue(reply.text("should not run", match=reply.answering(refused_prompt)))
            _, refused_chat = ask(client, refused_prompt, machine_id=machine_id)
        error_text = (refused_chat.get("error") or {}).get("content", "")
        assert "Access denied" in error_text or "Machine unavailable" in error_text, (
            f"writer without terminal access was not refused the machine: {refused_chat}"
        )
        assert not [
            req for req in upstream.chat_requests() if reply.answering(refused_prompt)(req)
        ], "unauthorized machine chat still reached the model provider"

        stored_machine = stored_elements(owner, canvas_id)
        bracket = stored_machine["nodes"]["bracket"]
        report = stored_machine["nodes"]["report"]
        render = stored_machine["nodes"]["render"]
        assert (bracket["name"], bracket["width"], bracket["height"]) == ("bracket.glb", 480, 360)
        assert (report["name"], report["width"], report["height"]) == ("report.docx", 480, 620)
        assert render.get("name") is None and (render["width"], render["height"]) == (4, 4), (
            f"machine PNG image was not stored with image dimensions: {render}"
        )
        assert bracket.get("source") == {
            "machine": machine_id,
            "path": "/home/user/bracket.glb",
            "user": owner.id,
        }
        assert report.get("source") == {
            "machine": machine_id,
            "path": "/home/user/report.docx",
            "user": owner.id,
        }
        assert render.get("source") == {
            "machine": machine_id,
            "path": "/home/user/render.png",
            "user": owner.id,
        }

        with owner.client() as client:
            stored_glb = client.get(f"/api/v1/files/{bracket['file']}/content")
        assert stored_glb.status_code == 200 and stored_glb.content == glb_v1

        # Owner sees `linked_to` (and never raw `source`); other viewers and admin see neither.
        owner_view = _tool(owner, upstream, "manage_canvas", method="view", id=canvas_id)
        for node_id, expected_path in (
            ("bracket", "/home/user/bracket.glb"),
            ("report", "/home/user/report.docx"),
            ("render", "/home/user/render.png"),
        ):
            shown = _node_by_id(owner_view, node_id)
            assert shown.get("linked_to") == expected_path and "source" not in shown, (
                f"source owner did not see linked_to={expected_path!r} on {node_id}: {shown}"
            )

        for other_viewer, role in ((reader, "reader"), (writer, "writer"), (admin, "admin")):
            other_view = _tool(other_viewer, upstream, "manage_canvas", method="view", id=canvas_id)
            dumped = json.dumps(other_view)
            for node_id, secret_path in (
                ("bracket", "/home/user/bracket.glb"),
                ("report", "/home/user/report.docx"),
                ("render", "/home/user/render.png"),
            ):
                shown = _node_by_id(other_view, node_id)
                assert "linked_to" not in shown and "source" not in shown, (
                    f"{role} saw machine link fields on {node_id}: {shown}"
                )
                assert secret_path not in dumped, (
                    f"{role} view leaked another user's machine path {secret_path!r}"
                )

        # Updating a machine-linked file copies the new bytes and preserves linked_to.
        server.files["bracket.glb"] = glb_v2
        refreshed = _tool_with(
            owner,
            upstream,
            "manage_canvas",
            {
                "method": "update",
                "id": canvas_id,
                "operations": [
                    {
                        "action": "update",
                        "id": "bracket",
                        "changes": {"file": "/home/user/bracket.glb"},
                    }
                ],
            },
            machine_id=machine_id,
        )
        assert refreshed.get("status") == "success", refreshed
        updated_bracket = stored_elements(owner, canvas_id)["nodes"]["bracket"]
        with owner.client() as client:
            stored_glb_v2 = client.get(f"/api/v1/files/{updated_bracket['file']}/content")
        assert stored_glb_v2.status_code == 200 and stored_glb_v2.content == glb_v2
        refreshed_view = _tool(owner, upstream, "manage_canvas", method="view", id=canvas_id)
        assert _node_by_id(refreshed_view, "bracket").get("linked_to") == "/home/user/bracket.glb"

    # Server-side screenshot handles non-image file nodes without crashing on image decode.
    shot_text, shot_images = _screenshot(owner, upstream, canvas_id)
    assert len(shot_images) == 1 and _png_dimensions(shot_images[0])[1] > 0
    assert "plain boxes" in shot_text.lower(), (
        f"screenshot with non-image files did not mention plain boxes: {shot_text}"
    )
