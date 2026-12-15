"""Journey: the model searches, reads, writes and edits notes and reads earlier chats.

The notes tools are offered while notes are switched on and the account may use them: a note the
model writes is private to the account, `search_notes` and `manage_note` with `view` see only notes
the account owns or was granted, and `manage_note` (replacing `write_note` and
`replace_note_content` in dev 222785d71) needs write access to update, edits only a note the
model viewed with `manage_note` in the same reply, and applies whole replacements or offset ranges,
refusing a range whose expected text no longer matches. Since v0.12.4 it also finds and replaces
exact text: a single match is replaced, several matches change nothing and come back with each
position and its surroundings unless the model picks an occurrence or asks for every match, and
a missing text or a find mixed with offsets is refused. Since v0.12.5 (b34885efc) a note can
hold several pages: `manage_note` with `view` reads one page by `page_id` or, without it, lists the
pages; `search_notes` names the page holding the match and links to it with `?page=`; and on a note
with several pages `manage_note` edits only the named page, and refuses with
`page_conflict` an edit without a page or of a page changed after the model read it. The chat
tools search and read the account's own earlier chats and never the one being answered. Since
0.13.1 (#33695, issue #33608) the admin's Chat Read Limit (`VIEW_CHAT_MAX_CHARS`, unset by
default) caps what `view_chat` returns: the newest messages are kept, the oldest one kept is cut
to fit, and the result says it was cut and how many messages came back. Empty and non-text
messages are counted as text. The limit is a positive whole number, a save that leaves it out
keeps it and the env var seeds a fresh instance. Since 0.13.4 `search_users` finds people by name
or email, sorted by name, leaves out accounts still pending and gives each person's mention token
for the model to copy into its reply (the inbox entry it raises is in
integration/notifications/test_notification_inbox.py). Since b2fcf30ab
`manage_note(method='create')` inside a folder chat places the new note in that folder when the
caller has write access to the folder, making it visible to folder members, and keeps it private
otherwise. Since c300080bc a note chat still offers `search_notes` and `manage_note` (and no other
built-ins) when the model turns `builtin_tools` off, while still honouring the user's Notes
permission.

The scripted model calls each tool and the test reads the result it was sent back, and the
stored note or chat.

Discriminates: in a backend copy, `view` skipping its grant check turned the stranger test
red; `_has_write_access_to_note` asking for read in place of write turned the reader edit test
red; dropping the expected-text check turned the mismatch test red; dropping the read-first check
turned the unread edit test red; applying ranges front to back turned the two-range test red;
`search_chats` keeping the current chat turned the exclusion test red; `view_chat` not reversing
the walk turned the order test red; the notes gate ignoring the permission turned the
barred-account test red; and for the text form, dropping the ambiguity check turned the
several-matches test red, ignoring occurrence or taking only the first match under replace_all
turned the matching chosen-match case red, skipping a missing text turned text_not_found red,
letting find win over start/end turned invalid_operation red, and refusing replace_text without
find turned its two-range case red. For pages (dev 05e115366): `view` ignoring `page_id`
turned the page read test red, `matching_page` always answering the first page turned the
search test red, an edit without a page falling back to the first page turned the named-page
test red, and skipping the read-revision check together with the revision sent with the write
(either one alone still refuses) turned the changed-page test red. For the chat read limit (dev
e8c0ad85e): never reading the limit turned the cut and empty-message tests red, counting
`len(content)` without the text fallback turned the empty-message test red, the field without
`gt=0, strict=True` turned the 0, -5 and "500" cases red, dropping the keep-when-omitted pop
turned the omitted-save test red and the env default ignored turned the env test red. For
`search_users` (dev 485103cde): searching every role turned the search test red. On dev 5168c0b61:
dropping `has_folder_write_access` in `manage_note` `create` turned the folder-chat note test red
(the downgraded user still dropped a note into the folder), and removing `is_note_chat` from
`if use_builtin_tools or is_note_chat:` in `process_chat_payload` turned the note-chat tool test
red (the note chat offered no tools with `builtin_tools` off).
"""

from __future__ import annotations

import json
import threading
import time
import uuid

import pytest

from harness import upstream as reply
from harness.access import make_group
from harness.backends import wait_until
from harness.chat import ask, send_message, wait_for_reply
from harness.chat_history import seed_chat
from harness.model_presets import preset_with_capabilities
from harness.tool_calls import offered_tools, run_tool

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

NOTE_TOOLS = {"search_notes", "manage_note"}
CHAT_TOOLS = {"search_chats", "view_chat"}
DEFAULT_PERMISSIONS = "/api/v1/users/default/permissions"
NOTE_BODY = "Heron sightings: two by the reed bed, one on the jetty."


def call(actor, upstream, tool: str, **arguments):
    """The JSON a builtin tool returned when the model called it for `actor`."""
    with actor.client() as client:
        return json.loads(run_tool(client, upstream, tool, arguments))


def edit(actor, upstream, note_id: str, **arguments):
    """What `manage_note` returned when the model view the note first."""
    prompt = f"read then edit the note ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call("manage_note", {"method": "view", "note_id": note_id}, match=answering),
        reply.tool_call(
            "manage_note",
            {"method": "update", "note_id": note_id, **arguments},
            "call_2",
            match=answering,
        ),
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        ask(client, prompt)
    [*_, final] = [request for request in upstream.chat_requests() if answering(request)]
    results = [entry["content"] for entry in reply.conversation(final) if entry["role"] == "tool"]
    assert len(results) == 2, f"the model's two tool calls did not both run: {final['messages']}"
    return json.loads(results[-1])


def create_note(actor, title: str, body: str, access_grants: list[dict] | None = None) -> str:
    with actor.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={
                "title": title,
                "data": {"content": {"md": body}},
                "access_grants": access_grants or [],
            },
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def stored_note(actor, note_id: str) -> dict:
    with actor.client() as client:
        fetched = client.get(f"/api/v1/notes/{note_id}")
    assert fetched.status_code == 200, fetched.text
    return fetched.json()


def grant(actor, permission: str) -> dict:
    return {"principal_type": "user", "principal_id": actor.id, "permission": permission}


# --- notes --------------------------------------------------------------------------------------


def test_a_written_note_is_stored_privately_for_its_author(make_user, upstream):
    author, stranger = make_user(), make_user()

    result = call(
        author, upstream, "manage_note", method="create", title="Birding", content=NOTE_BODY
    )

    assert result["status"] == "success"
    stored = stored_note(author, result["id"])
    assert (stored["title"], stored["data"]["content"]["md"]) == ("Birding", NOTE_BODY)
    with stranger.client() as client:
        assert client.get(f"/api/v1/notes/{result['id']}").status_code == 403


def test_search_finds_own_and_shared_notes_with_a_snippet(make_user, upstream):
    owner, reader, stranger = make_user(), make_user(), make_user()
    padding = "Weather was grey all morning and the path was muddy. " * 3
    shared_id = create_note(owner, "Lake log", padding + NOTE_BODY, [grant(reader, "read")])
    private_id = create_note(owner, "Private log", NOTE_BODY)
    own_id = create_note(reader, "My herons", "A heron fished at dawn.")

    found = call(reader, upstream, "search_notes", query="heron")

    by_id = {note["id"]: note for note in found}
    assert set(by_id) == {shared_id, own_id}, f"expected the shared and own notes: {found}"
    assert private_id not in by_id
    snippet = by_id[shared_id]["snippet"]
    assert snippet.startswith("...") and "Heron sightings" in snippet, snippet
    assert call(stranger, upstream, "search_notes", query="heron") == []


def test_search_honours_the_update_window_and_the_count(make_user, upstream):
    owner = make_user()
    for index in range(3):
        create_note(owner, f"Heron {index}", f"heron entry {index}")
    now = int(time.time())

    assert len(call(owner, upstream, "search_notes", query="heron", count=2)) == 2
    assert call(owner, upstream, "search_notes", query="heron", end_timestamp=now - 3600) == []
    later = call(owner, upstream, "search_notes", query="heron", start_timestamp=now - 3600)
    assert len(later) == 3


def test_viewing_a_note_reads_own_and_granted_notes_only(make_user, upstream):
    owner, reader, stranger = make_user(), make_user(), make_user()
    note_id = create_note(owner, "Lake log", NOTE_BODY, [grant(reader, "read")])

    viewed = call(reader, upstream, "manage_note", method="view", note_id=note_id)
    refused = call(stranger, upstream, "manage_note", method="view", note_id=note_id)

    assert (viewed["title"], viewed["content"]) == ("Lake log", NOTE_BODY)
    assert refused == {"error": "Access denied"}, f"a stranger read someone's note: {refused}"
    assert call(owner, upstream, "manage_note", method="view", note_id="no-such-note") == {
        "error": "Note not found",
        "code": "not_found",
    }


def test_replacing_the_whole_note_keeps_the_title_unless_given(make_user, upstream):
    owner = make_user()
    note_id = create_note(owner, "Lake log", NOTE_BODY)

    result = edit(owner, upstream, note_id, content="rewritten")
    edit(owner, upstream, note_id, content="v2", title="Renamed")

    assert result["applied_operation_count"] == 0
    stored = stored_note(owner, note_id)
    assert (stored["title"], stored["data"]["content"]["md"]) == ("Renamed", "v2")


def span(start: int, end: int, content: str, action: str = "replace_range", **extra) -> dict:
    return {"action": action, "start": start, "end": end, "content": content, **extra}


def swap(find: str, content: str, **extra) -> dict:
    return {"action": "replace_text", "find": find, "content": content, **extra}


# replace_range is the older name of the start/end form of replace_text
@pytest.mark.parametrize("action", ["replace_range", "replace_text"])
def test_two_ranges_are_applied_against_the_original_offsets(make_user, upstream, action):
    owner = make_user()
    note_id = create_note(owner, "Counts", "one heron, two geese")
    operations = [span(0, 3, "three", action, expected="one"), span(11, 14, "four", action)]

    result = edit(owner, upstream, note_id, operations=operations)

    assert result["applied_operation_count"] == 2, result
    assert stored_note(owner, note_id)["data"]["content"]["md"] == "three heron, four geese"


def test_text_found_once_is_replaced(make_user, upstream):
    owner = make_user()
    note_id = create_note(owner, "Counts", "one heron, two geese")

    result = edit(owner, upstream, note_id, operations=[swap("two geese", "three swans")])

    assert result.get("status") == "success", result
    assert result["applied_ranges"] == [{"start": 11, "end": 20}], result
    assert stored_note(owner, note_id)["data"]["content"]["md"] == "one heron, three swans"


def test_text_found_several_times_is_left_alone_and_each_match_is_shown(make_user, upstream):
    owner = make_user()
    first = "A heron fished at dawn by the reed bed."
    filler = " The wind dropped and the water went still." * 3
    body = first + filler + " A heron rested at dusk on the jetty."
    second_start = body.index("A heron", 1)
    note_id = create_note(owner, "Lake log", body)

    result = edit(owner, upstream, note_id, operations=[swap("A heron", "An egret")])

    assert result.get("code") == "ambiguous_match", f"an ambiguous find was applied: {result}"
    matches = result["matches"]
    spans = [(match["start"], match["end"]) for match in matches]
    assert spans == [(0, 7), (second_start, second_start + 7)], result
    assert "fished at dawn" in matches[0]["context"], matches[0]
    assert "dusk" not in matches[0]["context"], matches[0]
    assert "rested at dusk" in matches[1]["context"], matches[1]
    assert "dawn" not in matches[1]["context"], matches[1]
    assert stored_note(owner, note_id)["data"]["content"]["md"] == body


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ({"occurrence": 1}, "heron, egret, heron"),
        ({"replace_all": True}, "egret, egret, egret"),
    ],
)
def test_a_chosen_match_or_every_match_is_replaced(make_user, upstream, choice, expected):
    owner = make_user()
    note_id = create_note(owner, "Counts", "heron, heron, heron")

    result = edit(owner, upstream, note_id, operations=[swap("heron", "egret", **choice)])

    assert result.get("status") == "success", result
    assert stored_note(owner, note_id)["data"]["content"]["md"] == expected


BAD_EDITS = {
    "expected_mismatch": [span(0, 3, "x", expected="two")],
    "overlapping_operations": [span(0, 5, "a"), span(4, 8, "b")],
    "range_out_of_bounds": [span(0, 999, "x")],
    "invalid_operations": [{"action": "replace", "content": "a"}, span(0, 1, "b")],
    "invalid_action": [{"action": "append", "content": "x"}],
    "text_not_found": [swap("swan", "x")],
    "invalid_operation": [swap("heron", "x", start=4, end=9)],
    "invalid_occurrence": [swap("heron", "x", occurrence=1)],
}


@pytest.mark.parametrize("code", BAD_EDITS)
def test_a_bad_edit_is_refused_and_the_note_is_unchanged(make_user, upstream, code):
    owner = make_user()
    note_id = create_note(owner, "Counts", "one heron, two geese")

    result = edit(owner, upstream, note_id, operations=BAD_EDITS[code])

    assert result.get("code") == code, result
    assert stored_note(owner, note_id)["data"]["content"]["md"] == "one heron, two geese"


def test_editing_needs_write_access(make_user, upstream):
    owner, reader, writer = make_user(), make_user(), make_user()
    # a writer gets read and write, as the share dialog grants them
    grants = [grant(reader, "read"), grant(writer, "read"), grant(writer, "write")]
    note_id = create_note(owner, "Shared", NOTE_BODY, grants)

    refused = edit(reader, upstream, note_id, content="vandal")
    accepted = edit(writer, upstream, note_id, content="edited")

    assert refused.get("code") == "write_access_denied", f"a reader edited the note: {refused}"
    assert accepted["status"] == "success"
    assert stored_note(owner, note_id)["data"]["content"]["md"] == "edited"


def test_an_unknown_note_and_a_missing_content_are_reported(make_user, upstream):
    owner = make_user()
    note_id = create_note(owner, "Lake log", NOTE_BODY)

    missing = edit(owner, upstream, "no-such-note", content="x")
    empty = edit(owner, upstream, note_id)

    assert (missing["code"], empty["code"]) == ("not_found", "content_required")


def test_an_edit_of_a_note_the_model_has_not_read_is_refused(make_user, upstream):
    owner = make_user()
    note_id = create_note(owner, "Lake log", NOTE_BODY)

    unread = call(owner, upstream, "manage_note", method="update", note_id=note_id, content="blind")

    assert unread.get("code") == "read_required", f"an unread note was edited: {unread}"
    assert stored_note(owner, note_id)["data"]["content"]["md"] == NOTE_BODY


# --- note pages ---------------------------------------------------------------------------------


def add_page(actor, note_id: str, title: str) -> str:
    page_id = str(uuid.uuid4())
    with actor.client() as client:
        revision = client.get(f"/api/v1/notes/{note_id}").json()["data"]["pages_revision"]
        created = client.post(
            f"/api/v1/notes/{note_id}/pages/update",
            json={"action": "create", "new_id": page_id, "title": title, "revision": revision},
        )
    assert created.status_code == 200, created.text
    return page_id


def write_page(actor, note_id: str, page_id: str, text: str) -> None:
    with actor.client() as client:
        written = client.post(
            f"/api/v1/notes/{note_id}/update",
            json={"data": {"content": {"md": text}}, "page_id": page_id},
        )
    assert written.status_code == 200, written.text


def page_texts(actor, note_id: str) -> dict[str, str]:
    pages = stored_note(actor, note_id)["data"]["pages"]
    return {page["id"]: page["content"]["md"] for page in pages}


@pytest.fixture
def two_page_note(make_user) -> tuple:
    """An account's note whose default page holds NOTE_BODY and a second page named Gulls."""
    owner = make_user()
    note_id = create_note(owner, "Lake log", NOTE_BODY)
    gulls = add_page(owner, note_id, "Gulls")
    write_page(owner, note_id, gulls, "Gull count: forty on the breakwater.")
    return owner, note_id, gulls


def test_viewing_a_note_reads_one_page_or_lists_the_pages(two_page_note, upstream):
    owner, note_id, gulls = two_page_note

    page = call(owner, upstream, "manage_note", method="view", note_id=note_id, page_id=gulls)
    whole = call(owner, upstream, "manage_note", method="view", note_id=note_id)

    assert (page["page_id"], page["page_title"]) == (gulls, "Gulls"), page
    assert page["content"] == "Gull count: forty on the breakwater.", page
    directory = [(entry["id"], entry["title"]) for entry in whole["pages"]]
    assert directory == [("main", "Lake log"), (gulls, "Gulls")], whole
    assert whole["page_id"] is None, whole
    assert "Heron sightings" in whole["content"] and "Gull count" in whole["content"], whole


def test_search_notes_points_at_the_page_holding_the_match(two_page_note, upstream):
    owner, note_id, gulls = two_page_note

    [found] = call(owner, upstream, "search_notes", query="breakwater")

    assert (found["id"], found["page_id"], found["page_title"]) == (note_id, gulls, "Gulls"), found
    assert found["url"] == f"/notes/{note_id}?page={gulls}", found
    assert "forty on the breakwater" in found["snippet"], found


def test_a_note_with_several_pages_is_edited_one_named_page_at_a_time(two_page_note, upstream):
    owner, note_id, gulls = two_page_note

    unnamed = edit(owner, upstream, note_id, content="overwritten")
    named = edit(owner, upstream, note_id, page_id=gulls, content="Gull count: none today.")

    assert unnamed.get("code") == "page_conflict", f"an edit without a page was applied: {unnamed}"
    assert named.get("status") == "success", named
    assert page_texts(owner, note_id) == {"main": NOTE_BODY, gulls: "Gull count: none today."}


def test_an_edit_of_a_page_changed_after_it_was_read_is_refused(two_page_note, upstream):
    owner, note_id, gulls = two_page_note
    prompt = f"read then edit the page ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    page_changed = threading.Event()
    arguments = {"note_id": note_id, "page_id": gulls}
    upstream.queue(
        reply.tool_call("manage_note", {"method": "view", **arguments}, match=answering),
        reply.tool_call(
            "manage_note",
            {"method": "update", **arguments, "content": "stale rewrite"},
            "call_2",
            match=answering,
            hold=page_changed,
        ),
        reply.text("done", match=answering),
    )

    try:
        with owner.client() as client:
            turn = send_message(client, prompt)
            # the second request carries the view result, so the page has been read
            read = wait_until(lambda: len(requests_answering(upstream, answering)) >= 2, 30.0)
            assert read, "the model was never asked again after the view"
            write_page(owner, note_id, gulls, "edited by hand meanwhile")
            page_changed.set()
            wait_for_reply(client, turn)
    finally:
        page_changed.set()

    final = requests_answering(upstream, answering)[-1]
    [*_, result] = [
        json.loads(entry["content"])
        for entry in reply.conversation(final)
        if entry["role"] == "tool"
    ]
    assert result.get("code") == "page_conflict", f"a stale page was overwritten: {result}"
    assert page_texts(owner, note_id)[gulls] == "edited by hand meanwhile"


def requests_answering(upstream, answering) -> list[dict]:
    return [request for request in upstream.chat_requests() if answering(request)]


def test_the_notes_tools_follow_the_notes_permission(make_user, upstream, admin, preserve):
    preserve("permissions")
    account = make_user()
    with account.client() as client:
        assert NOTE_TOOLS <= offered_tools(client, upstream)
    with admin.client() as client:
        current = client.get(DEFAULT_PERMISSIONS).json()
        barred = {**current, "features": {**current["features"], "notes": False}}
        client.post(DEFAULT_PERMISSIONS, json=barred).raise_for_status()

    with account.client() as client:
        offered = offered_tools(client, upstream)

    assert not NOTE_TOOLS & offered, f"an account barred from notes was offered {offered}"
    assert CHAT_TOOLS <= offered


def _create_note_in_chat(actor, upstream, title: str, body: str, **chat_options):
    prompt = f"create a note ({uuid.uuid4().hex[:8]})"
    answering = reply.answering(prompt)
    upstream.queue(
        reply.tool_call(
            "manage_note",
            {"method": "create", "title": title, "content": body},
            match=answering,
        ),
        reply.text("done", match=answering),
    )
    with actor.client() as client:
        turn, _ = ask(client, prompt, **chat_options)
    [*_, final] = requests_answering(upstream, answering)
    results = [entry["content"] for entry in reply.conversation(final) if entry["role"] == "tool"]
    assert results, f"manage_note create never ran: {final['messages']}"
    return turn, json.loads(results[-1])


def test_creating_a_note_in_a_folder_chat_places_it_in_that_folder_only_with_write_access(
    admin, make_user, upstream, preserve
):
    preserve("admin_config")
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        assert current.status_code == 200, current.text
        saved = client.post(ADMIN_CONFIG, json={**current.json(), "ENABLE_FOLDERS": True})
    assert saved.status_code == 200, saved.text

    owner, reader, writer, stranger = make_user(), make_user(), make_user(), make_user()
    make_group(admin, [owner], {"sharing": {"folders": True}})
    tag = uuid.uuid4().hex[:8]
    with owner.client() as client:
        folder = client.post("/api/v1/folders/", json={"name": f"Fieldwork {tag}"})
        assert folder.status_code == 200, folder.text
        folder_id = folder.json()["id"]
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    grant(reader, "read"),
                    grant(writer, "read"),
                    grant(writer, "write"),
                ]
            },
        )
        assert shared.status_code == 200, shared.text

    _, owner_created = _create_note_in_chat(
        owner, upstream, f"Owner log {tag}", NOTE_BODY, folder_id=folder_id
    )
    assert owner_created["status"] == "success", owner_created
    assert owner_created["folder_id"] == folder_id, (
        f"a note created in the owner's folder chat did not land in the folder: {owner_created}"
    )
    owner_note_id = owner_created["id"]
    assert stored_note(owner, owner_note_id)["folder_id"] == folder_id
    for member, label in ((reader, "reader"), (writer, "writer")):
        with member.client() as client:
            opened = client.get(f"/api/v1/notes/{owner_note_id}")
        assert opened.status_code == 200, f"folder {label} cannot read folder note: {opened.text}"
        assert opened.json()["data"]["content"]["md"] == NOTE_BODY
    with stranger.client() as client:
        assert client.get(f"/api/v1/notes/{owner_note_id}").status_code == 403

    writer_turn, writer_created = _create_note_in_chat(
        writer, upstream, f"Writer log {tag}", "Water level rising.", folder_id=folder_id
    )
    assert writer_created["status"] == "success", writer_created
    assert writer_created["folder_id"] == folder_id, (
        f"a note created by a folder writer did not land in the folder: {writer_created}"
    )
    writer_note_id = writer_created["id"]
    assert stored_note(writer, writer_note_id)["folder_id"] == folder_id
    for member, label in ((owner, "owner"), (reader, "reader")):
        with member.client() as client:
            opened = client.get(f"/api/v1/notes/{writer_note_id}")
        assert opened.status_code == 200, f"folder {label} cannot read writer's note: {opened.text}"
    with stranger.client() as client:
        assert client.get(f"/api/v1/notes/{writer_note_id}").status_code == 403

    # Downgrade writer to read-only on the folder; their existing folder chat must not write into it
    with owner.client() as client:
        downgraded = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={"access_grants": [grant(reader, "read"), grant(writer, "read")]},
        )
    assert downgraded.status_code == 200, downgraded.text

    _, private_created = _create_note_in_chat(
        writer,
        upstream,
        f"Private after downgrade {tag}",
        "Personal draft.",
        chat_id=writer_turn.chat_id,
        parent_id=writer_turn.assistant_message_id,
    )
    assert private_created["status"] == "success", private_created
    assert private_created["folder_id"] is None, (
        "a user without folder write access placed a created note into the folder: "
        f"{private_created}"
    )
    private_note_id = private_created["id"]
    assert stored_note(writer, private_note_id)["folder_id"] is None
    for other, label in ((owner, "folder owner"), (reader, "folder reader")):
        with other.client() as client:
            refused = client.get(f"/api/v1/notes/{private_note_id}")
        assert refused.status_code == 403, (
            f"{label} could read a note created without folder write access: {refused.status_code}"
        )


def test_a_note_chat_keeps_note_tools_when_the_model_turns_builtin_tools_off(
    admin, make_user, upstream, preserve
):
    preserve("permissions")
    account = make_user()
    note_id = create_note(account, "Field log", NOTE_BODY)
    with account.client() as client:
        note_chat = client.get(f"/api/v1/notes/{note_id}/chat")
    assert note_chat.status_code == 200, note_chat.text
    note_chat_id = note_chat.json()["id"]

    with preset_with_capabilities(admin, {"builtin_tools": False}) as no_builtins:
        with account.client() as client:
            regular = offered_tools(client, upstream, model=no_builtins)
        assert not (NOTE_TOOLS | CHAT_TOOLS) & regular, (
            f"a regular chat on a model without builtin_tools was offered {sorted(regular)}"
        )

        prompt = f"check tools in note chat ({uuid.uuid4().hex[:8]})"
        answering = reply.answering(prompt)
        upstream.queue(reply.text("done", match=answering))
        with account.client() as client:
            first_turn, _ = ask(client, prompt, model=no_builtins, chat_id=note_chat_id)
        [first_request] = requests_answering(upstream, answering)
        offered_in_note_chat = {
            tool["function"]["name"] for tool in first_request.get("tools") or []
        }
        assert offered_in_note_chat == NOTE_TOOLS, (
            "a note chat with builtin_tools off should offer only the note tools, "
            f"got {sorted(offered_in_note_chat)}"
        )

        edit_prompt = f"update this note ({uuid.uuid4().hex[:8]})"
        edit_match = reply.answering(edit_prompt)
        upstream.queue(
            reply.tool_call(
                "manage_note", {"method": "view", "note_id": note_id}, match=edit_match
            ),
            reply.tool_call(
                "manage_note",
                {
                    "method": "update",
                    "note_id": note_id,
                    "content": "Updated from note chat.",
                },
                "call_2",
                match=edit_match,
            ),
            reply.text("updated", match=edit_match),
        )
        with account.client() as client:
            second_turn, _ = ask(
                client,
                edit_prompt,
                model=no_builtins,
                chat_id=note_chat_id,
                parent_id=first_turn.assistant_message_id,
            )
        assert (
            stored_note(account, note_id)["data"]["content"]["md"] == "Updated from note chat."
        ), "manage_note in a note chat with builtin_tools off did not update the note"

        with admin.client() as client:
            current = client.get(DEFAULT_PERMISSIONS).json()
            barred = {**current, "features": {**current["features"], "notes": False}}
            client.post(DEFAULT_PERMISSIONS, json=barred).raise_for_status()

        barred_prompt = f"still have note tools? ({uuid.uuid4().hex[:8]})"
        barred_match = reply.answering(barred_prompt)
        upstream.queue(reply.text("no tools", match=barred_match))
        with account.client() as client:
            ask(
                client,
                barred_prompt,
                model=no_builtins,
                chat_id=note_chat_id,
                parent_id=second_turn.assistant_message_id,
            )
        [barred_request] = requests_answering(upstream, barred_match)
        offered_barred = {tool["function"]["name"] for tool in barred_request.get("tools") or []}
        assert not NOTE_TOOLS & offered_barred, (
            f"an account barred from notes kept note tools in a note chat: {sorted(offered_barred)}"
        )


# --- chats --------------------------------------------------------------------------------------


def earlier_chat(actor, upstream, prompt: str, answer: str) -> str:
    upstream.queue(reply.text(answer, match=reply.answering(prompt)))
    with actor.client() as client:
        turn, _ = ask(client, prompt)
    return turn.chat_id


def test_search_chats_finds_earlier_chats_but_not_the_current_one(make_user, upstream):
    account, stranger = make_user(), make_user()
    earlier_id = earlier_chat(account, upstream, "use search_chats about herons", "noted")
    earlier_chat(stranger, upstream, "use search_chats as a stranger", "noted")

    found = call(account, upstream, "search_chats", query="use search_chats")

    assert [chat["id"] for chat in found] == [earlier_id], (
        f"the search listed the current chat or someone else's: {found}"
    )
    assert "about herons" in found[0]["snippet"]


def test_view_chat_returns_the_conversation_in_order(make_user, upstream):
    account, stranger = make_user(), make_user()
    chat_id = earlier_chat(account, upstream, "where do herons nest?", "in the reeds")

    viewed = call(account, upstream, "view_chat", chat_id=chat_id)
    refused = call(stranger, upstream, "view_chat", chat_id=chat_id)

    assert viewed["messages"] == [
        {"role": "user", "content": "where do herons nest?"},
        {"role": "assistant", "content": "in the reeds"},
    ]
    assert refused == {"error": "Chat not found or access denied"}
    assert "truncated" not in viewed, f"a chat read with no limit set was cut: {viewed}"


def test_search_users_finds_people_by_name_or_email_with_the_mention_to_copy(make_user, upstream):
    tag = uuid.uuid4().hex[:8]
    asker = make_user()
    heron = make_user(name=f"Heron Keeper {tag}", email=f"keeper-{tag}@example.com")
    egret = make_user(name=f"Egret Keeper {tag}")
    waiting = make_user(role="pending", name=f"Pending Keeper {tag}")

    by_name = call(asker, upstream, "search_users", query=f"Keeper {tag}")
    by_email = call(asker, upstream, "search_users", query=f"keeper-{tag}@example")
    capped = call(asker, upstream, "search_users", query=f"Keeper {tag}", count=1)

    assert [person["id"] for person in by_name] == [egret.id, heron.id], (
        f"the search by name did not list both people, by name, without the pending one: {by_name}"
    )
    assert waiting.id not in {person["id"] for person in by_name}
    assert by_email == [
        {"id": heron.id, "name": heron.name, "email": heron.email, "mention": f"<@U:{heron.id}>"}
    ], f"the search by email did not find exactly that person with their mention: {by_email}"
    assert len(capped) == 1, f"the count did not cap the results: {capped}"


# --- chat read limit (#33695) -------------------------------------------------------------------

ADMIN_CONFIG = "/api/v1/auths/admin/config"


@pytest.fixture
def chat_read_limit(admin, preserve):
    """`chat_read_limit(limit)` saves the admin's Chat Read Limit; None leaves it unset."""
    preserve("admin_config")

    def save(limit: int | None) -> None:
        with admin.client() as client:
            current = client.get(ADMIN_CONFIG)
            assert current.status_code == 200, current.text
            saved = client.post(ADMIN_CONFIG, json={**current.json(), "VIEW_CHAT_MAX_CHARS": limit})
        assert saved.status_code == 200, saved.text
        assert saved.json()["VIEW_CHAT_MAX_CHARS"] == limit, saved.json()

    return save


def stored_chat(actor, *contents) -> str:
    """A chat holding `contents` as alternating user and assistant messages, as an import does."""
    roles = ("user", "assistant")
    messages = [{"role": roles[index % 2], "content": text} for index, text in enumerate(contents)]
    with actor.client() as client:
        chat_id, _ = seed_chat(client, messages)
    return chat_id


HERON_CHAT = ("where do herons nest?", "in the reeds", "and where do they fish?", "in the shallows")


def test_a_chat_read_limit_keeps_the_newest_messages_and_says_what_was_cut(
    chat_read_limit, make_user, upstream
):
    chat_read_limit(30)
    account = make_user()
    chat_id = stored_chat(account, *HERON_CHAT)

    viewed = call(account, upstream, "view_chat", chat_id=chat_id)

    assert viewed["messages"] == [
        {"role": "user", "content": "and where do th"},
        {"role": "assistant", "content": "in the shallows"},
    ], f"the read did not keep the newest 30 characters: {viewed}"
    assert (viewed["truncated"], viewed["total_messages"], viewed["returned_messages"]) == (
        True,
        4,
        2,
    ), viewed


def test_a_chat_within_the_read_limit_comes_back_whole(chat_read_limit, make_user, upstream):
    chat_read_limit(sum(map(len, HERON_CHAT)))
    account = make_user()
    chat_id = stored_chat(account, *HERON_CHAT)

    viewed = call(account, upstream, "view_chat", chat_id=chat_id)

    assert [message["content"] for message in viewed["messages"]] == list(HERON_CHAT)
    assert "truncated" not in viewed, f"a chat exactly at the limit was cut: {viewed}"


def test_a_chat_read_limit_reads_a_chat_with_empty_and_non_text_messages(
    chat_read_limit, make_user, upstream
):
    chat_read_limit(10)
    account = make_user()
    chat_id = stored_chat(
        account, "", None, [{"type": "text", "text": "tide tables?"}], "the tide turns at noon"
    )

    viewed = call(account, upstream, "view_chat", chat_id=chat_id)

    assert "error" not in viewed, f"a chat with empty messages could not be read: {viewed}"
    assert viewed["messages"] == [{"role": "assistant", "content": "the tide t"}], viewed
    assert (viewed["total_messages"], viewed["returned_messages"]) == (4, 1), viewed


@pytest.mark.parametrize("limit", [0, -5, "500", 2.5])
def test_a_chat_read_limit_that_is_not_a_positive_whole_number_is_refused(
    limit, admin, preserve, chat_read_limit
):
    chat_read_limit(500)
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        refused = client.post(ADMIN_CONFIG, json={**current, "VIEW_CHAT_MAX_CHARS": limit})
        kept = client.get(ADMIN_CONFIG).json()["VIEW_CHAT_MAX_CHARS"]

    assert refused.status_code == 422, f"a limit of {limit!r} was accepted: {refused.text}"
    assert kept == 500


def test_a_save_without_the_chat_read_limit_keeps_it_and_clearing_it_lifts_it(
    admin, chat_read_limit
):
    chat_read_limit(500)
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        current.pop("VIEW_CHAT_MAX_CHARS")
        saved = client.post(ADMIN_CONFIG, json=current)
    assert saved.status_code == 200, saved.text
    assert saved.json()["VIEW_CHAT_MAX_CHARS"] == 500, "a save that left the limit out cleared it"

    chat_read_limit(None)


@pytest.mark.slow
def test_the_chat_read_limit_env_var_seeds_a_fresh_instance(instance_with):
    launched = instance_with({"VIEW_CHAT_MAX_CHARS": "1234"})
    with launched.client() as client:
        seeded = client.get(ADMIN_CONFIG)

    assert seeded.status_code == 200, seeded.text
    assert seeded.json()["VIEW_CHAT_MAX_CHARS"] == 1234, seeded.json()
