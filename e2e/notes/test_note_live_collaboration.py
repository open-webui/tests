"""Journey: two people writing in the same note at the same time, each in their own browser.

The owner and an account with write access open one note. What one types shows up in the other's
editor without a reload, both edits are still there after both pages reload and are stored in the
note, and typing in both pages at once ends with the same text in both. A read-only editor does not
join the live document (upstream 5078d987f), so a reader who kept the note open sees the writing
once they reload. Each writer's avatar shows in the other's note header (v0.12.5), and clicking it
opens the page that writer is on.

`test_a_reader_with_the_note_open_sees_the_writing_after_a_reload` failed on dev 1c010b438 in CI:
the note was saved a few characters short (open-webui/open-webui#31585, fix PR #31596 open).
`test_both_edits_survive_a_reload_and_are_stored` fails now and then: when both pages reopen the
note at nearly the same moment, both can load the saved text, so the text shows up and is stored
twice (open-webui/open-webui#32824).
`test_typing_in_both_pages_at_once_ends_with_the_same_text` failed in CI on dev d61224179: the
merge interleaved the two pages' keystrokes inside a token, so it now types a distinct letter per
keystroke and checks each writer's letters in order.

Discriminates: passes on dev 176d31d1d. In a frontend copy, the editor not applying remote Yjs
updates turns the three writer tests red (the editor staying editable for a reader is pinned by
`test_a_reader_sees_the_note_read_only` in `test_note_features.py`, which also checks the stored
note is unchanged). In a backend copy, `ydoc:document:update` not broadcasting to the room
turns the same three red, and the live document's save handler not writing the note turns the
stored-edits, typing-at-once and reader reload tests red. On dev c5981aaea, the presence test
fails with clicking an avatar doing nothing in a frontend copy, and with the note presence list
never sent in a backend copy.

A tab that loses its live connection while someone types keeps every word they typed
(open-webui/open-webui#36291, fixed on the fix/note-edits-lost-on-reconnect branch, b4eed5d80).
An admin saving a group's default models disconnects every member's tab. The typing tests type a
word every 60 ms through that save or a second offline, then more words 5 s later. Right after a
reconnect the editor deliberately waits for the server's copy of the note and refuses keystrokes
until it arrives, so the typist sees those letters not appear. Only letters typed from the tab's
new connection opening until 0.25 s after that copy arrives may be missing from the typist's
editor, and that wait lasts under 5 s. Every other letter shows there, including all words typed
before the drop and in the later burst. The other writer's editor, the saved note and the typist's
reloaded note then hold exactly what the typist's editor shows.
Typing alone through the group save, and reopening a note and reconnecting with nothing typed
(the note's edit time stays as it was), are the nearby checks.

Discriminates: the group save and offline tests fail on the dev 812bb3864 build (the other writer
and the saved note miss all 35 words typed from the drop on) and pass on the b4eed5d80 build. The
alone and nothing-typed tests pass on both builds.

Opening an untouched markdown-only note created over the API or by the notes tool saved it back to
the server after the 500 ms debounce and on close, bumping `updated_at` and the page's `revision`
(open-webui/open-webui#37222, fixed in 03d01f7da4). The untouched markdown-note test opens one,
waits past the debounce and closes its tab to confirm neither `updated_at` nor `revision` moves,
adds a selection comment on formatted markdown (no 409 conflict and still no save), then edits the
note and closes its tab to confirm real edits still flush to the server.

Discriminates: the untouched markdown-note test fails on dev 329d62a727 (opening and waiting bumps
`updated_at` and `revision`) and passes on 03d01f7da4.
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterator

import pytest
from playwright.sync_api import Locator, Page, WebSocket, expect

from harness.access import grant
from harness.actors import Actor
from harness.comments import switch_comments, thread
from harness.socket_client import connected, on_live
from harness.upstream import MOCK_MODEL_ID
from utils.note_pages import create_page

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def _create_shared_note(
    owner: Actor, other: Actor, permissions: list[str], markdown: str = ""
) -> str:
    grants = [grant("user", other.id, permission) for permission in permissions]
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": f"Live {uuid.uuid4().hex[:6]}",
                "data": {"content": {"md": markdown}},
                "access_grants": grants,
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _create_own_note(owner: Actor, markdown: str = "") -> str:
    return _create_shared_note(owner, owner, [], markdown=markdown)


def _stored_markdown(owner: Actor, note_id: str) -> str:
    with owner.client() as client:
        note = client.get(f"/api/v1/notes/{note_id}").json()
    return str(((note.get("data") or {}).get("content") or {}).get("md"))


def _wait_until_stored(owner: Actor, note_id: str, texts: list[str], timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    stored = _stored_markdown(owner, note_id)
    while not all(text in stored for text in texts) and time.monotonic() < deadline:
        time.sleep(0.2)
        stored = _stored_markdown(owner, note_id)
    assert all(text in stored for text in texts), f"the note holds {stored!r}, not {texts}"


def _note_editor(page: Page) -> Locator:
    return page.get_by_role("main").get_by_label("Write something...")


def _open_note(page: Page, editable: bool = True) -> Locator:
    editor = _note_editor(page)
    expect(editor).to_have_attribute("contenteditable", "true" if editable else "false")
    return editor


def _document_text(editor: Locator) -> str:
    """The editor's text without the other writer's cursor label."""
    return editor.evaluate(
        """element => {
            const copy = element.cloneNode(true);
            copy.querySelectorAll('.ProseMirror-yjs-cursor').forEach(node => node.remove());
            return copy.textContent.replace(/[\\u2060\\ufeff]/g, '');
        }"""
    )


def _keys_of(text: str, alphabet: str) -> str:
    """The characters of `text` that one writer typed, in the order they appear."""
    return "".join(character for character in text if character in alphabet)


def _wait_until_holds_all_keys(editor: Locator, owner_typed: str, writer_typed: str) -> None:
    deadline = time.monotonic() + 15
    text = _document_text(editor)
    while time.monotonic() < deadline and not (
        _keys_of(text, owner_typed) == owner_typed and _keys_of(text, writer_typed) == writer_typed
    ):
        time.sleep(0.2)
        text = _document_text(editor)
    assert _keys_of(text, owner_typed) == owner_typed, f"the editor holds {text!r}"
    assert _keys_of(text, writer_typed) == writer_typed, f"the editor holds {text!r}"


def _type_line(page: Page, editor: Locator, text: str) -> None:
    editor.click()
    page.keyboard.press("ControlOrMeta+End")
    page.keyboard.type(text)


def _two_writers(page_for, make_user, markdown: str = "") -> tuple[Actor, Actor, str, Page, Page]:
    owner, writer = make_user(), make_user()
    note_id = _create_shared_note(owner, writer, ["read", "write"], markdown=markdown)
    note_path = f"/notes/{note_id}"
    owner_page, writer_page = page_for(owner, path=note_path), page_for(writer, path=note_path)
    _open_note(owner_page)
    _open_note(writer_page)
    return owner, writer, note_id, owner_page, writer_page


def test_each_writer_sees_the_others_typing_appear(page_for, make_user):
    _, _, _, owner_page, writer_page = _two_writers(page_for, make_user)

    _type_line(owner_page, _note_editor(owner_page), "from the owner")
    expect(_note_editor(writer_page)).to_contain_text("from the owner")
    _type_line(writer_page, _note_editor(writer_page), " and the writer")

    expect(_note_editor(owner_page)).to_contain_text("from the owner and the writer")
    expect(_note_editor(writer_page)).to_contain_text("from the owner and the writer")


def test_both_edits_survive_a_reload_and_are_stored(page_for, make_user):
    owner, _, note_id, owner_page, writer_page = _two_writers(page_for, make_user)
    _type_line(owner_page, _note_editor(owner_page), "owner line")
    expect(_note_editor(writer_page)).to_contain_text("owner line")
    _type_line(writer_page, _note_editor(writer_page), " writer line")
    expect(_note_editor(owner_page)).to_contain_text("owner line writer line")
    _wait_until_stored(owner, note_id, ["owner line writer line"])

    owner_page.reload()
    writer_page.reload()

    for page in (owner_page, writer_page):
        editor = _note_editor(page)
        expect(editor).to_contain_text("owner line writer line")
        assert _document_text(editor) == "owner line writer line"


def test_typing_in_both_pages_at_once_ends_with_the_same_text(page_for, make_user):
    # Seed one text node so both pages edit the same Y.XmlText (avoids y-prosemirror#161).
    seed = "0"
    owner, _, note_id, owner_page, writer_page = _two_writers(page_for, make_user, markdown=seed)
    owner_editor, writer_editor = _note_editor(owner_page), _note_editor(writer_page)
    expect(owner_editor).to_contain_text(seed)
    expect(writer_editor).to_contain_text(seed)
    owner_editor.click()
    writer_editor.click()
    # Each page types its own alphabet, since the merge may interleave the two at character level.
    owner_typed, writer_typed = "ABCDEFGHIJKL", "mnopqrstuvwx"

    for owner_key, writer_key in zip(owner_typed, writer_typed):
        owner_page.keyboard.type(owner_key)
        writer_page.keyboard.type(writer_key)

    for editor in (owner_editor, writer_editor):
        expect(editor).to_contain_text(owner_typed[-1])
        expect(editor).to_contain_text(writer_typed[-1])
        _wait_until_holds_all_keys(editor, owner_typed, writer_typed)
    owner_text = _document_text(owner_editor)
    _wait_until_stored(owner, note_id, [owner_text])
    owner_page.reload()
    writer_page.reload()
    expect(owner_editor).to_contain_text(owner_typed[-1])
    expect(writer_editor).to_contain_text(owner_typed[-1])
    _wait_until_holds_all_keys(owner_editor, owner_typed, writer_typed)
    _wait_until_holds_all_keys(writer_editor, owner_typed, writer_typed)
    final_owner, final_writer = _document_text(owner_editor), _document_text(writer_editor)
    assert final_owner == final_writer, f"the pages differ: {final_owner!r} and {final_writer!r}"
    assert _keys_of(final_owner, seed) == seed, final_owner
    assert _keys_of(final_owner, owner_typed) == owner_typed, final_owner
    assert _keys_of(final_owner, writer_typed) == writer_typed, final_owner
    assert len(final_owner) == len(seed) + len(owner_typed) + len(writer_typed), final_owner


def test_a_reader_with_the_note_open_sees_the_writing_after_a_reload(page_for, make_user):
    owner, reader = make_user(), make_user()
    note_id = _create_shared_note(owner, reader, ["read"])
    note_path = f"/notes/{note_id}"
    owner_page, reader_page = page_for(owner, path=note_path), page_for(reader, path=note_path)
    _open_note(owner_page)
    _open_note(reader_page, editable=False)

    _type_line(owner_page, _note_editor(owner_page), "written while you watch")
    _wait_until_stored(owner, note_id, ["written while you watch"])
    reader_page.reload()

    reader_editor = _note_editor(reader_page)
    expect(reader_editor).to_have_text("written while you watch")
    expect(reader_editor).to_have_attribute("contenteditable", "false")


def _wait_until_on_page(owner: Actor, note_id: str, person: Actor, page_id: str) -> None:
    """Wait until the server places `person` on the page, as the note's presence list says."""
    with connected(owner) as tab:
        lists: list[dict] = []
        on_live(tab.client, "note:presence", lists.append)
        tab.call("note:join", {"note_id": note_id, "auth": {"token": owner.token}})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            placed = [
                entry
                for event in list(lists)
                for entry in event["users"]
                if entry["id"] == person.id and entry.get("page_id") == page_id
            ]
            if placed:
                return
            time.sleep(0.05)
    raise AssertionError(f"the server never placed the writer on their page: {lists}")


def test_the_other_writer_shows_in_the_note_and_clicking_them_opens_their_page(page_for, make_user):
    owner, writer = make_user(), make_user()
    note_id = _create_shared_note(owner, writer, ["read", "write"])
    tides = create_page(owner, note_id, "Tides", "low water at six")
    writer_page = page_for(writer, path=f"/notes/{note_id}?page={tides}")
    expect(writer_page.get_by_role("tabpanel", name="Tides")).to_be_visible()
    _wait_until_on_page(owner, note_id, writer, tides)

    owner_page = page_for(owner, path=f"/notes/{note_id}")
    expect(_note_editor(owner_page)).to_have_attribute("contenteditable", "true")
    header = owner_page.get_by_role("main")
    writer_avatar = header.get_by_role("button", name=writer.name, exact=True)
    expect(writer_avatar).to_be_visible()
    expect(header.get_by_role("button", name=owner.name, exact=True)).to_have_count(0)
    expect(owner_page.get_by_role("tabpanel", name="Tides")).to_have_count(0)
    writer_avatar.click()

    expect(owner_page.get_by_role("tabpanel", name="Tides")).to_be_visible()
    expect(_note_editor(owner_page)).to_have_text("low water at six")
    assert f"page={tides}" in owner_page.url, owner_page.url


DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
# the socket retries up to 5 s apart, so it may only reconnect that long after the network returns
RECONNECT_TIMEOUT_S = 15
WORD_GAP_MS = 60
# the editor's deliberate wait: it refuses keystrokes from the reconnect until the server's copy
# arrives, which takes over 1 s on a busy server
EDITOR_WAIT_AFTER_S = 0.25
EDITOR_WAIT_LIMIT_S = 5


@pytest.fixture
def make_team(admin) -> Iterator[Callable[[list[Actor]], dict]]:
    """`make_team(members)` adds a group with the default permissions and returns it."""
    groups: list[dict] = []
    with admin.client() as client:

        def create(members: list[Actor]) -> dict:
            permissions = client.get(DEFAULT_PERMISSIONS).json()
            form = {
                "name": f"Team {uuid.uuid4().hex[:8]}",
                "description": "",
                "permissions": permissions,
            }
            created = client.post("/api/v1/groups/create", json=form)
            assert created.status_code == 200, created.text
            groups.append(created.json())
            added = client.post(
                f"/api/v1/groups/id/{groups[-1]['id']}/users/add",
                json={"user_ids": [member.id for member in members]},
            )
            assert added.status_code == 200, added.text
            return groups[-1]

        yield create
        for group in groups:
            client.delete(f"/api/v1/groups/id/{group['id']}/delete")


def _save_new_default_model(admin: Actor, group: dict) -> None:
    """The admin saves the group with a newly picked default model."""
    form = {
        "name": group["name"],
        "description": group["description"],
        "data": {"config": {"default_models": [MOCK_MODEL_ID]}},
    }
    with admin.client() as client:
        saved = client.post(f"/api/v1/groups/id/{group['id']}/update", json=form)
    assert saved.status_code == 200, saved.text


def _words(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{number:02d}" for number in range(1, count + 1)]


@dataclass
class TypedWord:
    text: str
    started: float
    ended: float


def _type_words(page: Page, words: list[str]) -> list[TypedWord]:
    typed = []
    for word in words:
        started = time.monotonic()
        page.keyboard.type(f"{word} ")
        typed.append(TypedWord(word, started, time.monotonic()))
        page.wait_for_timeout(WORD_GAP_MS)
    return typed


class ServerCopyWatch:
    """When a socket the tab opens from now on brings it the server's copy of the note, and when
    that socket opened."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.opened_at: float | None = None
        self.arrived_at: float | None = None
        page.on("websocket", self._watch)

    def _watch(self, socket: WebSocket) -> None:
        opened_at = time.monotonic()
        socket.on("framereceived", lambda payload: self._note_frame(payload, opened_at))

    def _note_frame(self, payload: str | bytes, opened_at: float) -> None:
        if self.arrived_at is None and "ydoc:document:state" in str(payload):
            self.opened_at, self.arrived_at = opened_at, time.monotonic()

    def wait(self, timeout_s: float) -> tuple[float, float]:
        deadline = time.monotonic() + timeout_s
        while self.arrived_at is None and time.monotonic() < deadline:
            self.page.wait_for_timeout(100)
        assert self.arrived_at is not None, "the note's tab never got the note back after the drop"
        assert self.arrived_at - self.opened_at < EDITOR_WAIT_LIMIT_S, (
            f"the reconnected tab got the note back {self.arrived_at - self.opened_at:.1f} s after"
            " its new connection opened, refusing keystrokes all that time"
        )
        return self.opened_at, self.arrived_at


@dataclass
class TypingThroughADrop:
    words: list[TypedWord]
    before: list[str]
    later: list[str]
    reconnected_at: float
    copy_arrived_at: float

    def in_editor_wait(self, word: TypedWord) -> bool:
        """Typed from the tab's new connection opening until just after it got the server's copy."""
        return (
            word.ended > self.reconnected_at
            and word.started < self.copy_arrived_at + EDITOR_WAIT_AFTER_S
        )


def _type_through_a_drop(
    page: Page, cut: Callable[[], None], restore: Callable[[], None]
) -> TypingThroughADrop:
    """Type steadily while `cut` takes the tab's live connection away, and again 5 s later."""
    server_copy = ServerCopyWatch(page)
    _start_typing(page)
    before = _type_words(page, _words("alpha", 10))
    cut()
    try:
        while_cut = _type_words(page, _words("bravo", 15))
    finally:
        restore()
    while_back = _type_words(page, _words("charlie", 15))
    reconnected_at, copy_arrived_at = server_copy.wait(RECONNECT_TIMEOUT_S)
    # the typist pauses, and what they type after that must still reach the note
    page.wait_for_timeout(5000)
    later = _type_words(page, _words("delta", 5))
    return TypingThroughADrop(
        before + while_cut + while_back + later,
        [word.text for word in before],
        [word.text for word in later],
        reconnected_at,
        copy_arrived_at,
    )


def _start_typing(page: Page) -> None:
    editor = _note_editor(page)
    editor.click()
    page.keyboard.press("ControlOrMeta+End")


def _during_a_group_save(
    admin: Actor, group: dict
) -> tuple[Callable[[], None], Callable[[], None]]:
    """The admin saves the group from another browser while the typist keeps typing."""
    pool = ThreadPoolExecutor(max_workers=1)
    saving = []

    def cut() -> None:
        saving.append(pool.submit(_save_new_default_model, admin, group))

    def restore() -> None:
        try:
            saving[0].result(timeout=30)
        finally:
            pool.shutdown()

    return cut, restore


def _offline_for_a_moment(page: Page) -> tuple[Callable[[], None], Callable[[], None]]:
    return lambda: page.context.set_offline(True), lambda: page.context.set_offline(False)


def _plain(text: str) -> str:
    return " ".join(text.split())


def _is_subsequence(part: str, whole: str) -> bool:
    remaining = iter(whole)
    return all(character in remaining for character in part)


def _expect_typist_text(page: Page, typing: TypingThroughADrop) -> str:
    """The typist's own text: everything typed, less only letters refused in the editor's wait."""
    shown = _plain(_document_text(_note_editor(page)))
    held = shown.split()
    dropped = [word for word in typing.before + typing.later if word not in held]
    assert not dropped, (
        f"the typist's editor lost {dropped}, typed outside any wait; it shows {shown!r}"
    )
    waited = [index for index, word in enumerate(typing.words) if typing.in_editor_wait(word)]
    texts = [word.text for word in typing.words]
    if not waited:
        assert shown == " ".join(texts), f"the typist's editor lost letters; it shows {shown!r}"
        return shown
    head = " ".join(texts[: waited[0]])
    in_wait = " ".join(texts[waited[0] : waited[-1] + 1])
    tail = " ".join(texts[waited[-1] + 1 :])
    middle = shown[len(head) : len(shown) - len(tail)]
    kept_outside_the_wait = (
        shown.startswith(head)
        and shown.endswith(tail)
        and len(shown) >= len(head) + len(tail)
        and _is_subsequence(middle, f" {in_wait} ")
    )
    assert kept_outside_the_wait, (
        f"the typist's editor lost letters typed outside the editor's deliberate wait after the"
        f" reconnect (only {in_wait!r} fell in it); it shows {shown!r}"
    )
    return shown


def _expect_same_text(editor: Locator, typist_text: str, whose: str) -> None:
    deadline = time.monotonic() + 15
    shown = _plain(_document_text(editor))
    while shown != typist_text and time.monotonic() < deadline:
        time.sleep(0.2)
        shown = _plain(_document_text(editor))
    missing = [word for word in typist_text.split() if word not in shown.split()]
    assert shown == typist_text, (
        f"{whose} misses {len(missing)} of the typist's words {missing}; it shows {shown!r},"
        f" the typist's editor {typist_text!r}"
    )


def _expect_saved(owner: Actor, note_id: str, typist_text: str) -> None:
    deadline = time.monotonic() + 15
    stored = _plain(_stored_markdown(owner, note_id))
    while stored != typist_text and time.monotonic() < deadline:
        time.sleep(0.2)
        stored = _plain(_stored_markdown(owner, note_id))
    missing = [word for word in typist_text.split() if word not in stored.split()]
    assert stored == typist_text, (
        f"the saved note misses {len(missing)} of the typist's words {missing}; it holds"
        f" {stored!r}, the typist's editor {typist_text!r}"
    )


def _team_writing_one_note(page_for, make_user, make_team) -> tuple[Actor, str, Page, Page, dict]:
    typist, viewer = make_user(), make_user()
    team = make_team([typist, viewer])
    note_id = _create_shared_note(typist, viewer, ["read", "write"])
    note_path = f"/notes/{note_id}"
    typist_page, viewer_page = page_for(typist, path=note_path), page_for(viewer, path=note_path)
    _open_note(typist_page)
    _open_note(viewer_page)
    return typist, note_id, typist_page, viewer_page, team


@pytest.mark.regression
def test_words_typed_while_an_admin_saves_the_group_reach_the_note_and_the_other_writer(
    page_for, make_user, make_team, admin
):
    """Regression test for #36291, fixed on fix/note-edits-lost-on-reconnect (b4eed5d80)."""
    typist, note_id, typist_page, viewer_page, team = _team_writing_one_note(
        page_for, make_user, make_team
    )

    typing = _type_through_a_drop(typist_page, *_during_a_group_save(admin, team))

    typist_text = _expect_typist_text(typist_page, typing)
    _expect_same_text(_note_editor(viewer_page), typist_text, "the other writer's note")
    _expect_saved(typist, note_id, typist_text)
    typist_page.reload()
    _expect_same_text(_open_note(typist_page), typist_text, "the typist's reloaded note")


@pytest.mark.regression
def test_words_typed_while_the_network_drops_reach_the_note_and_the_other_writer(
    page_for, make_user, make_team
):
    """Regression test for #36291, fixed on fix/note-edits-lost-on-reconnect (b4eed5d80)."""
    typist, note_id, typist_page, viewer_page, _ = _team_writing_one_note(
        page_for, make_user, make_team
    )

    typing = _type_through_a_drop(typist_page, *_offline_for_a_moment(typist_page))

    typist_text = _expect_typist_text(typist_page, typing)
    _expect_same_text(_note_editor(viewer_page), typist_text, "the other writer's note")
    _expect_saved(typist, note_id, typist_text)
    typist_page.reload()
    _expect_same_text(_open_note(typist_page), typist_text, "the typist's reloaded note")


def test_words_typed_alone_while_an_admin_saves_the_group_are_saved(
    page_for, make_user, make_team, admin
):
    typist = make_user()
    team = make_team([typist])
    note_id = _create_own_note(typist)
    typist_page = page_for(typist, path=f"/notes/{note_id}")
    _open_note(typist_page)

    typing = _type_through_a_drop(typist_page, *_during_a_group_save(admin, team))

    typist_text = _expect_typist_text(typist_page, typing)
    _expect_saved(typist, note_id, typist_text)
    typist_page.reload()
    _expect_same_text(_open_note(typist_page), typist_text, "the reloaded note")


def _updated_at(owner: Actor, note_id: str) -> int:
    with owner.client() as client:
        note = client.get(f"/api/v1/notes/{note_id}")
    assert note.status_code == 200, note.text
    return note.json()["updated_at"]


def _note_version(owner: Actor, note_id: str) -> tuple[int, int]:
    """The stored note's edit time and first page revision."""
    with owner.client() as client:
        response = client.get(f"/api/v1/notes/{note_id}")
    assert response.status_code == 200, response.text
    note = response.json()
    return note["updated_at"], note["data"]["pages"][0].get("revision", 0)


def test_opening_a_note_and_reconnecting_without_typing_leaves_it_unedited(
    page_for, make_user, make_team, admin
):
    owner = make_user()
    team = make_team([owner])
    note_id = _create_own_note(owner)
    note_path = f"/notes/{note_id}"
    writing = page_for(owner, path=note_path)
    _open_note(writing)
    _start_typing(writing)
    _type_words(writing, ["left", "as", "it", "was"])
    _expect_saved(owner, note_id, "left as it was")
    writing.close()
    saved_at = _updated_at(owner, note_id)

    page = page_for(owner, path=note_path)
    expect(_open_note(page)).to_have_text("left as it was")
    # bounded: nothing typed, so no save may follow the page's own load
    page.wait_for_timeout(3000)
    opened_at = _updated_at(owner, note_id)
    assert opened_at == saved_at, (
        f"opening the note moved its edit time from {saved_at} to {opened_at}"
    )

    server_copy = ServerCopyWatch(page)
    _save_new_default_model(admin, team)
    server_copy.wait(RECONNECT_TIMEOUT_S)
    page.wait_for_timeout(3000)
    reconnected_at = _updated_at(owner, note_id)
    assert reconnected_at == saved_at, (
        f"reconnecting moved the untouched note's edit time from {saved_at} to {reconnected_at}"
    )

    _start_typing(page)
    _type_words(page, ["edited"])
    _expect_saved(owner, note_id, "left as it was edited")
    assert _updated_at(owner, note_id) > saved_at, "typing in the note left its edit time as it was"


@pytest.mark.regression
def test_opening_an_untouched_markdown_note_does_not_save_it_and_allows_comments_and_edits(
    page_for, make_user, admin, preserve
):
    """Regression test for open-webui/open-webui#37222, fixed in 03d01f7da4."""
    preserve("admin_config")
    switch_comments(admin, True)
    owner = make_user()
    title = f"Harbour log {uuid.uuid4().hex[:6]}"
    markdown = "## Harbour Plan\n\nCheck **tide tables** before boarding."
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": title, "data": {"content": {"md": markdown}}, "access_grants": []},
        )
    assert created.status_code == 200, created.text
    note = created.json()
    note_id = note["id"]
    assert note["data"]["pages"][0]["content"].get("json") is None
    initial_updated_at, initial_revision = _note_version(owner, note_id)

    page = page_for(owner, path=f"/notes/{note_id}")
    editor = _open_note(page)
    expect(editor).to_contain_text("Check tide tables before boarding.")
    # bounded: nothing typed, so no save may follow loading or the 500 ms debounce
    page.wait_for_timeout(1500)
    opened_at, opened_revision = _note_version(owner, note_id)
    assert (opened_at, opened_revision) == (initial_updated_at, initial_revision), (
        "opening an untouched markdown-only note saved it back to the server: "
        f"updated_at {initial_updated_at} -> {opened_at}, "
        f"revision {initial_revision} -> {opened_revision}"
    )

    page.get_by_role("button", name=f"Close {title}", exact=True).click()
    expect(page.get_by_role("tab", name=title, exact=True)).to_have_count(0)
    closed_at, closed_revision = _note_version(owner, note_id)
    assert (closed_at, closed_revision) == (initial_updated_at, initial_revision), (
        "closing an untouched markdown-only note saved it back to the server: "
        f"updated_at {initial_updated_at} -> {closed_at}, "
        f"revision {initial_revision} -> {closed_revision}"
    )

    # Reopen the still-untouched note and add a selection comment on formatted markdown
    page.goto(f"/notes/{note_id}")
    editor = _open_note(page)
    expect(editor).to_contain_text("Check tide tables before boarding.")
    editor.get_by_text("tide tables", exact=True).click()
    page.keyboard.press("End")
    page.keyboard.press("Shift+Home")
    toolbar = page.locator("#bubble-menu")
    expect(toolbar).to_be_visible()
    toolbar.get_by_role("button", name="Comment", exact=True).click()

    comment_box = page.get_by_label("Add a comment…")
    expect(comment_box).to_be_visible()
    comment_text = f"Verify high water {uuid.uuid4().hex[:6]}."
    comment_box.click()
    comment_box.press_sequentially(comment_text)
    with page.expect_response(
        lambda response: "/api/v1/comments" in response.url and response.request.method == "POST"
    ) as posted:
        comment_box.press("Enter")
    assert posted.value.status == 200, (
        f"adding a selection comment on an untouched markdown note answered "
        f"HTTP {posted.value.status}: {posted.value.text()}"
    )
    listed = thread(owner, "note", note_id)
    assert listed.status_code == 200, listed.text
    assert any(item["content"] == comment_text for item in listed.json()["items"]), (
        f"the selection comment was not stored: {listed.json()!r}"
    )
    commented_at, commented_revision = _note_version(owner, note_id)
    assert (commented_at, commented_revision) == (initial_updated_at, initial_revision), (
        "commenting on an untouched markdown note unexpectedly saved the note: "
        f"updated_at {initial_updated_at} -> {commented_at}, "
        f"revision {initial_revision} -> {commented_revision}"
    )

    # Dismiss any comment preview popup, then edit the note and close its tab immediately
    page.keyboard.press("Escape")
    added = f"Bring rain gear {uuid.uuid4().hex[:6]}."
    _type_line(page, editor, f" {added}")
    expect(editor).to_contain_text(added)
    page.get_by_role("button", name=f"Close {title}", exact=True).click()
    expect(page.get_by_role("tab", name=title, exact=True)).to_have_count(0)

    stored = _stored_markdown(owner, note_id)
    assert added in stored, f"closing an edited markdown note lost the edit; stored {stored!r}"
    edited_at, edited_revision = _note_version(owner, note_id)
    assert edited_at > initial_updated_at and edited_revision > initial_revision, (
        f"editing and closing the note did not advance its version: "
        f"updated_at {initial_updated_at} -> {edited_at}, "
        f"revision {initial_revision} -> {edited_revision}"
    )
