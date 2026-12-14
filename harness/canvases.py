"""Canvases over the API and over their live document, the way the canvas page uses them.

Canvas (Admin Settings > Features > Canvas, `ENABLE_CANVAS`) is off by default; `switch_canvas`
flips it. `create_canvas` adds one as the New canvas button does, `stored_elements` reads the
nodes and edges the server keeps and `wait_until_stored` waits for an edit to be saved.

`LiveCanvas(session, canvas_id)` is one open canvas page on a `harness.socket_client` session. It
joins the canvas's Yjs document (maps `nodes`, `edges` and `selection`), seeds it from the saved
canvas when nobody else has it open, applies what other pages send, and `put` changes it as the
board does: one update per change, sent with the snapshot the server saves.
`canvas_elements(state)` reads a document state or update the server sent.
"""

from __future__ import annotations

import time
import uuid

import pycrdt

from harness.actors import Actor
from harness.socket_client import SocketSession

CANVASES = "/api/v1/canvases"
ADMIN_CONFIG = "/api/v1/auths/admin/config"
MAPS = ("nodes", "edges", "selection")
EMPTY_STATE = [0, 0]


def switch_canvas(admin: Actor, on: bool, **settings) -> None:
    """Turn Canvas on or off as the admin's Features page does, with any other `settings`."""
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(ADMIN_CONFIG, json={**current.json(), "ENABLE_CANVAS": on, **settings})
    assert saved.status_code == 200, saved.text
    assert saved.json()["ENABLE_CANVAS"] is on, f"the Canvas switch did not take: {saved.text}"


def create_canvas(owner: Actor, title: str = "", **fields) -> dict:
    with owner.client() as client:
        created = client.post(
            f"{CANVASES}/create",
            json={"title": title or f"Board {uuid.uuid4().hex[:8]}", **fields},
        )
    assert created.status_code == 200, created.text
    return created.json()


def stored_elements(actor: Actor, canvas_id: str) -> dict[str, dict]:
    """`{"nodes": ..., "edges": ...}` as the server returns the canvas to `actor`."""
    with actor.client() as client:
        canvas = client.get(f"{CANVASES}/{canvas_id}")
    assert canvas.status_code == 200, canvas.text
    data = canvas.json().get("data") or {}
    return {"nodes": data.get("nodes") or {}, "edges": data.get("edges") or {}}


def wait_until_stored(actor: Actor, canvas_id: str, check, timeout: float = 10.0) -> dict:
    """The stored elements once `check(elements)` holds, or as they are when the wait ends."""
    deadline = time.monotonic() + timeout
    elements = stored_elements(actor, canvas_id)
    while not check(elements) and time.monotonic() < deadline:
        time.sleep(0.2)
        elements = stored_elements(actor, canvas_id)
    return elements


def node_texts(elements: dict[str, dict]) -> set[str]:
    return {node.get("text") for node in elements["nodes"].values() if node.get("text")}


def canvas_elements(state: list[int]) -> dict[str, dict]:
    """The nodes and edges a Yjs state or update of a canvas holds."""
    document = pycrdt.Doc()
    document.apply_update(bytes(state))
    return {key: document.get(key, type=pycrdt.Map).to_py() or {} for key in ("nodes", "edges")}


class LiveCanvas:
    """One open canvas page: the live document as the board keeps it, and its edits."""

    def __init__(self, session: SocketSession, canvas_id: str):
        self.session = session
        self.document_id = f"canvas:{canvas_id}"
        self.document = pycrdt.Doc()
        self.maps = {key: self.document.get(key, type=pycrdt.Map) for key in MAPS}
        self._applied = 0

    def join(self) -> None:
        self.session.call("ydoc:document:join", {"document_id": self.document_id})

    def open(self, timeout: float = 15.0) -> None:
        """Join, and take the server's state or seed it from the saved canvas as the page does."""
        self.join()
        state = self.first_state(timeout)
        assert state is not None, f"the server sent no state for {self.document_id}"
        if state["state"] != EMPTY_STATE:
            self._apply(state["state"])
            return
        seed = pycrdt.Doc()
        seed_maps = {key: seed.get(key, type=pycrdt.Map) for key in MAPS}
        with seed.transaction():
            for key in MAPS:
                for element_id, element in ((state.get("content") or {}).get(key) or {}).items():
                    seed_maps[key][element_id] = element
        kept = self.session.call(
            "ydoc:document:update",
            {
                "document_id": self.document_id,
                "update": list(seed.get_update()),
                "initialize": True,
            },
        )
        if kept:
            self._apply(kept)

    def first_state(self, timeout: float) -> dict | None:
        """The first state the server sent this page for the canvas, or None after `timeout`."""
        deadline = time.monotonic() + timeout
        while True:
            for payload in list(self.session.document_states):
                if payload.get("document_id") == self.document_id:
                    return payload
            if time.monotonic() > deadline:
                return None
            time.sleep(0.05)

    def put(self, kind: str, element_id: str, element: dict) -> object:
        """Add or replace a node or edge (`kind` "nodes" or "edges"); the server's answer."""
        return self._change(lambda: self.maps[kind].__setitem__(element_id, element))

    def elements(self) -> dict[str, dict]:
        self._sync()
        return {key: self.maps[key].to_py() or {} for key in ("nodes", "edges")}

    def wait_for(self, check, timeout: float = 10.0) -> dict[str, dict]:
        """The page's elements once `check(elements)` holds, or as they are when the wait ends."""
        deadline = time.monotonic() + timeout
        elements = self.elements()
        while not check(elements) and time.monotonic() < deadline:
            time.sleep(0.1)
            elements = self.elements()
        return elements

    def received_updates(self) -> list[dict]:
        """The edits other pages made that the server passed on to this page."""
        return [
            update
            for update in list(self.session.document_updates)
            if update.get("document_id") == self.document_id
        ]

    def _change(self, edit) -> object:
        self._sync()
        before = self.document.get_state()
        with self.document.transaction():
            edit()
        snapshot = {key: self.maps[key].to_py() or {} for key in MAPS}
        return self.session.call(
            "ydoc:document:update",
            {
                "document_id": self.document_id,
                "update": list(self.document.get_update(before)),
                "data": {"content": snapshot},
            },
        )

    def _sync(self) -> None:
        updates = self.received_updates()
        for update in updates[self._applied :]:
            self._apply(update["update"])
        self._applied = len(updates)

    def _apply(self, update: list[int]) -> None:
        self.document.apply_update(bytes(update))
