"""Journey: a folder page's statuses, tags, people and filters over the API.

Since 06491f013 a folder's page lists its chats as a list or a board. The folder defines its own
statuses (`meta.statuses`, saved with the folder update) and a chat's owner files the chat under
one of them, or under none, with `PATCH /api/v1/folders/{id}/chats/{chat_id}/status`; a status
the folder does not define is refused with 422, and a chat in a status the folder later deletes
reads as having none. Time in a status adds up across stretches, so going back to a status keeps
its earlier time. With `workspace=true` the folder's chat list pages in fifties, filtered before
paging by a search over titles and message text, by tag (`none` for untagged), by status (`none`
for no status), by person and by activity (unread or read), sorted by title or by last update in
either direction, and each chat names its owner. Since d79836738 the page takes the right to change
a chat's status and tags from the chat being the caller's own or the folder's `write_access`.
`GET /{id}/tags` counts the tags in use and `GET /{id}/users` counts each person's chats, the
caller first. A member of a shared folder files their own chat there; who may reach which route
is pinned by integration/security/test_folder_access_matrix.py. Since 31ef2064d a member who
can edit the folder also tags any chat in it, and the tag lands in the chat owner's tags. A tag
gets a colour with `PATCH /api/v1/chats/{id}/tags`, only through a chat that carries it. Since
6a0223a88 a new folder has no statuses (the ready-made ones are only suggested when adding some),
so it refuses every status until it saves its own. Discriminates: the new folder test passes on
dev c82ceaf1f and fails in a backend copy of it that gives a folder without statuses the five
ready-made ones again (each is taken with 200). Since 0.13.4 a folder's badge
(`unread_count` in the folder list) also counts a chat waiting for a tool approval, once and even
after it was read, on its folder and every folder above, and the `waiting_for_approval` activity
filter lists it; once answered and read it leaves both. Discriminates: passes on dev f80a4f782 and
fails in a backend copy of it whose badge count skips waiting chats (both badges read 0).

Since d79836738 (v0.13.5) a chat also gets a priority (urgent, high, medium or low, or none) with
`PATCH /api/v1/folders/{id}/chats/{chat_id}/priority`, with the same rights as a status: a folder
editor sets it on any chat, anyone else only on their own; an unknown priority is refused with
422. The list filters by priority (`none` for no priority) and sorts by it, urgent first and no
priority last. Since f10d244d0 `GET /api/v1/folders/active` feeds the new chat page's Continue
section: up to three folders with work in progress (a chat waiting for approval or running, or
tabs left open beside the folder page), waiting first, then running, then most recently used.
Discriminates: these pass on dev 1c7d79a6e. In backend copies of it, taking any priority string
fails the set test, ignoring the priority filter or ranking urgent as low fails the filter and
sort test, letting anyone who reads the folder set any chat's priority fails the rights test, and
leaving the waiting folders out of the order or showing four folders fails the Continue test.

Discriminates: journey, no fix. All pass on dev 06491f013 on SQLite and on PostgreSQL with Redis.
In one backend copy of it holding these eight edits, each turns its test red and the other four
stay green: dropping the status check in the status route (the undefined status test, 200),
keeping a deleted status on the chat (the deleted status test), dropping a status's earlier time
when a chat comes back to it (the earlier time test), ignoring the tag filter (the tag test), the
person filter (the people test), matching titles only in the folder search (the search test), a
page of ten in the workspace list (the paging test) and answering every chat as editable (the
reading member test, the owner's chat reads editable). Retargeted for d79836738: in a backend copy
of dev 53d741157 whose folder answer gives every member `write_access`, the reading member test
fails.
"""

from __future__ import annotations

import threading
import time
import uuid

import httpx
import pytest

from harness import upstream as reply
from harness.access import grant
from harness.actors import Actor
from harness.chat import ChatTurn, send_message, wait_for_reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

TODO = {"id": "s_todo", "name": "To do", "glyph": "todo", "color": "gray"}
DOING = {"id": "s_doing", "name": "Doing", "glyph": "in_progress", "color": "amber"}
DONE = {"id": "s_done", "name": "Done", "glyph": "done", "color": "green"}
# the ready-made ids every new folder took until 6a0223a88
READY_MADE = ("backlog", "todo", "in_progress", "waiting", "done")
WORKSPACE_PAGE = 50
OWNERS = "Owner's"


def _folder(client: httpx.Client, statuses: list[dict] | None = None) -> str:
    created = client.post("/api/v1/folders/", json={"name": f"Board {uuid.uuid4().hex[:8]}"})
    assert created.status_code == 200, created.text
    folder_id = created.json()["id"]
    if statuses is not None:
        _set_statuses(client, folder_id, statuses)
    return folder_id


def _set_statuses(client: httpx.Client, folder_id: str, statuses: list[dict]) -> None:
    updated = client.post(
        f"/api/v1/folders/{folder_id}/update", json={"meta": {"statuses": statuses}}
    )
    assert updated.status_code == 200, updated.text


def _chat(client: httpx.Client, folder_id: str, title: str, text: str = "") -> str:
    messages = {}
    if text:
        messages = {
            "q1": {
                "id": "q1",
                "parentId": None,
                "childrenIds": [],
                "role": "user",
                "content": text,
                "timestamp": int(time.time()),
            }
        }
    chat = {"title": title, "history": {"currentId": "q1" if text else None, "messages": messages}}
    created = client.post("/api/v1/chats/new", json={"chat": chat, "folder_id": folder_id})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _file(client: httpx.Client, folder_id: str, chat_id: str, status: str | None) -> httpx.Response:
    return client.patch(
        f"/api/v1/folders/{folder_id}/chats/{chat_id}/status", json={"status": status}
    )


def _listed(client: httpx.Client, folder_id: str, **params) -> dict:
    response = client.get(
        f"/api/v1/folders/{folder_id}/shared/chats",
        params={"workspace": "true", "page": 1, **params},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _write_access(client: httpx.Client, folder_id: str) -> bool:
    """The folder's own answer the page takes edit rights on other people's chats from."""
    folder = client.get(f"/api/v1/folders/{folder_id}")
    assert folder.status_code == 200, folder.text
    return folder.json()["write_access"]


def _by_title(listing: dict) -> dict[str, dict]:
    return {chat["title"]: chat for chat in listing["chats"]}


def _titles(listing: dict) -> list[str]:
    return sorted(chat["title"] for chat in listing["chats"])


def test_a_chat_filed_under_a_status_lists_with_it_and_filters_by_it(make_user):
    person = make_user()
    with person.client() as client:
        folder_id = _folder(client, [TODO, DONE])
        filed = _chat(client, folder_id, "Filed")
        _chat(client, folder_id, "Unfiled")

        answered = _file(client, folder_id, filed, DONE["id"])
        listing = _by_title(_listed(client, folder_id))
        done_only = _listed(client, folder_id, status=DONE["id"])
        no_status = _listed(client, folder_id, status="none")
        either = _listed(client, folder_id, status=[DONE["id"], "none"])
        write_access = _write_access(client, folder_id)

    assert answered.status_code == 200, answered.text
    assert listing["Filed"]["status"] == DONE["id"], listing["Filed"]
    assert isinstance(listing["Filed"]["status_since"], int), listing["Filed"]
    assert listing["Unfiled"]["status"] is None, listing["Unfiled"]
    assert (write_access, listing["Filed"]["user_id"]) == (True, person.id), listing["Filed"]
    assert _titles(done_only) == ["Filed"], done_only
    assert _titles(no_status) == ["Unfiled"], no_status
    assert _titles(either) == ["Filed", "Unfiled"], either
    assert (done_only["total"], no_status["total"]) == (1, 1)


def test_a_status_the_folder_does_not_define_is_refused(make_user):
    with make_user().client() as client:
        folder_id = _folder(client, [TODO])
        chat_id = _chat(client, folder_id, "Kept")

        answered = _file(client, folder_id, chat_id, "s_missing")
        filtered = client.get(
            f"/api/v1/folders/{folder_id}/shared/chats",
            params={"workspace": "true", "page": 1, "status": "s_missing"},
        )
        listing = _by_title(_listed(client, folder_id))

    assert answered.status_code == 422, f"an undefined status was taken: {answered.text}"
    assert filtered.status_code == 422, filtered.text
    assert listing["Kept"]["status"] is None, listing["Kept"]


def test_clearing_a_status_files_the_chat_under_no_status(make_user):
    with make_user().client() as client:
        folder_id = _folder(client, [TODO])
        chat_id = _chat(client, folder_id, "Cleared")
        assert _file(client, folder_id, chat_id, TODO["id"]).status_code == 200

        answered = _file(client, folder_id, chat_id, None)
        no_status = _listed(client, folder_id, status="none")

    assert answered.status_code == 200, answered.text
    assert [(chat["title"], chat["status"]) for chat in no_status["chats"]] == [("Cleared", None)]


def test_a_chat_in_a_deleted_status_reads_as_having_none(make_user):
    with make_user().client() as client:
        folder_id = _folder(client, [TODO, DONE])
        chat_id = _chat(client, folder_id, "Orphaned")
        assert _file(client, folder_id, chat_id, DONE["id"]).status_code == 200

        _set_statuses(client, folder_id, [TODO])
        listing = _by_title(_listed(client, folder_id))
        no_status = _listed(client, folder_id, status="none")

    assert listing["Orphaned"]["status"] is None, (
        f"a chat still shows a status its folder deleted: {listing['Orphaned']}"
    )
    assert _titles(no_status) == ["Orphaned"], no_status


def test_going_back_to_a_status_keeps_its_earlier_time(make_user):
    with make_user().client() as client:
        folder_id = _folder(client, [TODO, DOING])
        chat_id = _chat(client, folder_id, "Back and forth")
        assert _file(client, folder_id, chat_id, TODO["id"]).status_code == 200
        # the clock counts whole seconds
        time.sleep(1.2)
        assert _file(client, folder_id, chat_id, DOING["id"]).status_code == 200
        assert _file(client, folder_id, chat_id, TODO["id"]).status_code == 200

        chat = _by_title(_listed(client, folder_id))["Back and forth"]

    assert chat["status"] == TODO["id"], chat
    assert chat["status_durations"].get(TODO["id"], 0) >= 1, chat
    assert chat["status_since"] <= chat["status_entered_at"] - 1, (
        f"going back to a status started its time from zero: {chat}"
    )


def test_the_folder_search_matches_titles_and_message_text(make_user):
    tag = uuid.uuid4().hex[:6]
    with make_user().client() as client:
        folder_id = _folder(client)
        _chat(client, folder_id, f"Harbour plan {tag}")
        _chat(client, folder_id, "Misc notes", text=f"ask the lighthouse{tag} keeper")
        _chat(client, folder_id, "Unrelated", text="nothing to see")

        by_title = _listed(client, folder_id, search=f"harbour plan {tag}")
        by_text = _listed(client, folder_id, search=f"lighthouse{tag}")

    assert _titles(by_title) == [f"Harbour plan {tag}"], by_title
    assert _titles(by_text) == ["Misc notes"], f"the search missed a message's text: {by_text}"
    assert f"lighthouse{tag}" in (by_text["chats"][0]["search_snippet"] or "").lower(), by_text


def test_tags_filter_the_list_and_are_counted(make_user):
    name = f"alpha{uuid.uuid4().hex[:6]}"
    with make_user().client() as client:
        folder_id = _folder(client)
        tagged = _chat(client, folder_id, "Tagged")
        _chat(client, folder_id, "Untagged")
        added = client.post(f"/api/v1/chats/{tagged}/tags", json={"name": name})
        assert added.status_code == 200, added.text

        with_tag = _listed(client, folder_id, tag_ids=name)
        untagged = _listed(client, folder_id, tag_ids="none")
        counted = client.get(f"/api/v1/folders/{folder_id}/tags")

    assert _titles(with_tag) == ["Tagged"], with_tag
    assert [tag["id"] for tag in with_tag["chats"][0]["tags"]] == [name]
    assert _titles(untagged) == ["Untagged"], untagged
    assert counted.status_code == 200, counted.text
    assert [(tag["id"], tag["count"]) for tag in counted.json()] == [(name, 1)], counted.json()


def test_a_tag_colour_is_kept_and_only_the_tag_owner_sets_it(make_user):
    name = f"beta{uuid.uuid4().hex[:6]}"
    owner, other = make_user(), make_user()
    with owner.client() as client:
        folder_id = _folder(client)
        tagged = _chat(client, folder_id, "Coloured")
        untagged = _chat(client, folder_id, "Plain")
        assert client.post(f"/api/v1/chats/{tagged}/tags", json={"name": name}).status_code == 200

        coloured = client.patch(
            f"/api/v1/chats/{tagged}/tags", json={"name": name, "color": "blue"}
        )
        not_on_chat = client.patch(
            f"/api/v1/chats/{untagged}/tags", json={"name": name, "color": "red"}
        )
        malformed = client.patch(
            f"/api/v1/chats/{tagged}/tags", json={"name": name, "color": "Red; x"}
        )
    with other.client() as client:
        stranger = client.patch(f"/api/v1/chats/{tagged}/tags", json={"name": name, "color": "red"})
    with owner.client() as client:
        listed_tag = _by_title(_listed(client, folder_id))["Coloured"]["tags"][0]

    assert coloured.status_code == 200, coloured.text
    assert (not_on_chat.status_code, malformed.status_code, stranger.status_code) == (403, 422, 403)
    assert listed_tag["color"] == "blue", f"the tag lost or changed its colour: {listed_tag}"


def test_the_list_pages_in_fifties_sorted_by_title_both_ways(make_user):
    titles = [f"Card {index:02d}" for index in range(WORKSPACE_PAGE + 3)]
    with make_user().client() as client:
        folder_id = _folder(client)
        for title in titles:
            _chat(client, folder_id, title)

        first = _listed(client, folder_id, sort_by="title", sort_dir="asc")
        second = _listed(client, folder_id, sort_by="title", sort_dir="asc", page=2)
        descending = _listed(client, folder_id, sort_by="title", sort_dir="desc")
        unsortable = client.get(
            f"/api/v1/folders/{folder_id}/shared/chats",
            params={"workspace": "true", "page": 1, "sort_by": "user_id"},
        )

    assert [chat["title"] for chat in first["chats"]] == titles[:WORKSPACE_PAGE]
    assert (first["total"], first["has_more"]) == (len(titles), True)
    assert [chat["title"] for chat in second["chats"]] == titles[WORKSPACE_PAGE:]
    assert second["has_more"] is False
    assert [chat["title"] for chat in descending["chats"]][:3] == titles[::-1][:3]
    assert unsortable.status_code == 422, unsortable.text


def test_the_activity_filter_separates_unread_from_read_chats(make_user):
    with make_user().client() as client:
        folder_id = _folder(client)
        _chat(client, folder_id, "Seen")
        fresh = _chat(client, folder_id, "Fresh")
        marked = client.post(f"/api/v1/chats/{fresh}/unread")
        assert marked.status_code == 200, marked.text

        unread = _listed(client, folder_id, activity="unread")
        idle = _listed(client, folder_id, activity="idle")

    assert _titles(unread) == ["Fresh"], unread
    assert _titles(idle) == ["Seen"], idle


def test_a_new_folder_offers_no_statuses_until_it_saves_some(make_user):
    with make_user().client() as client:
        folder_id = _folder(client)
        chat_id = _chat(client, folder_id, "Intake")

        refused = {
            status: _file(client, folder_id, chat_id, status).status_code for status in READY_MADE
        }
        _set_statuses(client, folder_id, [TODO])
        filed = _file(client, folder_id, chat_id, TODO["id"])
        listed = _listed(client, folder_id, status=TODO["id"])

    assert refused == dict.fromkeys(READY_MADE, 422), (
        f"a folder that saved no statuses took a ready-made one: {refused}"
    )
    assert filed.status_code == 200, f"the folder refused a status it saved: {filed.text}"
    assert [(chat["title"], chat["status"]) for chat in listed["chats"]] == [
        ("Intake", TODO["id"])
    ], listed


def _shared_folder(owner: Actor, member: Actor, *permissions: str) -> str:
    with owner.client() as client:
        folder_id = _folder(client, [TODO, DONE])
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    grant("user", member.id, permission)
                    for permission in permissions or ("read", "write")
                ]
            },
        )
    assert shared.status_code == 200, shared.text
    return folder_id


def test_a_writing_member_files_and_tags_any_chat(make_user):
    name = f"gamma{uuid.uuid4().hex[:6]}"
    owner, member = make_user(), make_user()
    folder_id = _shared_folder(owner, member)
    with owner.client() as client:
        owners = _chat(client, folder_id, OWNERS)
    with member.client() as client:
        own = _chat(client, folder_id, "Member's")
        filed = _file(client, folder_id, own, DONE["id"])
        filed_owners = _file(client, folder_id, owners, TODO["id"])
        tagged_owners = client.post(f"/api/v1/chats/{owners}/tags", json={"name": name})
        listing = _by_title(_listed(client, folder_id))
        write_access = _write_access(client, folder_id)
    with owner.client() as client:
        owners_tags = client.get(f"/api/v1/chats/{owners}/tags")

    assert (filed.status_code, filed_owners.status_code) == (200, 200), (
        f"a writing member could not file a chat: {filed.text} / {filed_owners.text}"
    )
    assert tagged_owners.status_code == 200, f"a writing member could not tag: {tagged_owners.text}"
    assert (listing["Member's"]["status"], listing[OWNERS]["status"]) == (DONE["id"], TODO["id"])
    assert [tag["id"] for tag in listing[OWNERS]["tags"]] == [name], listing[OWNERS]
    assert [tag["id"] for tag in owners_tags.json()] == [name], (
        f"the member's tag did not land in the owner's tags: {owners_tags.text}"
    )
    assert write_access is True, "a writing member was not offered to change the folder's chats"
    assert (listing["Member's"]["user_id"], listing[OWNERS]["user_id"]) == (member.id, owner.id), (
        f"the chats do not name their owners: {listing}"
    )


def test_a_reading_member_files_no_chat_and_reads_the_owners_as_fixed(make_user):
    owner, reader = make_user(), make_user()
    folder_id = _shared_folder(owner, reader, "read")
    with owner.client() as client:
        owners = _chat(client, folder_id, OWNERS)
    with reader.client() as client:
        refused = _file(client, folder_id, owners, DONE["id"])
        listing = _by_title(_listed(client, folder_id))
        write_access = _write_access(client, folder_id)

    assert refused.status_code == 403, f"a reading member filed the owner's chat: {refused.text}"
    assert listing[OWNERS]["status"] is None, listing[OWNERS]
    assert (write_access, listing[OWNERS]["user_id"]) == (False, owner.id), (
        f"a reading member was offered to change the owner's chat: {listing[OWNERS]}"
    )


def test_the_people_list_counts_chats_and_filters_by_person(make_user):
    owner, member = make_user(), make_user()
    folder_id = _shared_folder(owner, member)
    with owner.client() as client:
        _chat(client, folder_id, "Owner one")
        _chat(client, folder_id, "Owner two")
    with member.client() as client:
        _chat(client, folder_id, "Member one", text="a question")
    with owner.client() as client:
        people = client.get(f"/api/v1/folders/{folder_id}/users")
        members_chats = _listed(client, folder_id, user_ids=member.id)

    assert people.status_code == 200, people.text
    assert [(person["id"], person["count"]) for person in people.json()] == [
        (owner.id, 2),
        (member.id, 1),
    ], people.json()
    assert _titles(members_chats) == ["Member one"], members_chats


CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
APPROVAL_WAIT = 20.0


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, saved.text


def _badges(client: httpx.Client) -> dict[str, int]:
    """Each folder's sidebar badge: its unread and waiting chats, subfolders included."""
    folders = client.get("/api/v1/folders/")
    assert folders.status_code == 200, folders.text
    return {folder["id"]: folder["unread_count"] for folder in folders.json()}


def _wait_until_waiting(client: httpx.Client, turn: ChatTurn) -> None:
    deadline = time.monotonic() + APPROVAL_WAIT
    output: list = []
    while time.monotonic() < deadline:
        stored = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]["history"]
        output = stored["messages"].get(turn.assistant_message_id, {}).get("output") or []
        if any(item.get("status") == "pending" for item in output):
            return
        time.sleep(0.2)
    raise AssertionError(f"the tool call never waited for approval: {output}")


def test_a_chat_waiting_for_approval_counts_on_the_folder_badge_until_answered(
    tool_approval_on, make_user, upstream
):
    question = f"what time is it at the quay? {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.tool_call("get_current_timestamp", {}, match=reply.answering(question)),
        reply.text("Half past four.", match=reply.answering(question)),
    )
    with make_user().client() as client:
        parent_id = _folder(client)
        created = client.post(
            "/api/v1/folders/",
            json={"name": f"Quay {uuid.uuid4().hex[:6]}", "parent_id": parent_id},
        )
        assert created.status_code == 200, created.text
        folder_id = created.json()["id"]
        _chat(client, folder_id, "Already read")
        turn = send_message(
            client, question, folder_id=folder_id, params={"tool_approval_mode": "ask"}
        )
        _wait_until_waiting(client, turn)
        # read, as opening the chat does: only the waiting call keeps it on the badge
        assert client.post("/api/v1/chats/read").status_code == 200
        waiting_badges = _badges(client)
        waiting = _listed(client, folder_id, activity="waiting_for_approval")
        unread = _listed(client, folder_id, activity="unread")

        resolved = client.post(
            f"/api/v1/chats/{turn.chat_id}/messages/{turn.assistant_message_id}/resolve",
            json={"call_id": "call_1", "action": "approve"},
        )
        assert resolved.status_code == 200, resolved.text
        wait_for_reply(client, turn)
        assert client.post("/api/v1/chats/read").status_code == 200
        answered_badges = _badges(client)
        still_waiting = _listed(client, folder_id, activity="waiting_for_approval")

    assert (waiting_badges[folder_id], waiting_badges[parent_id]) == (1, 1), (
        f"a chat waiting for approval should count once on its folder and the folder above: "
        f"{waiting_badges}"
    )
    assert [(chat["id"], chat["pending_approval"]) for chat in waiting["chats"]] == [
        (turn.chat_id, True)
    ], f"the waiting filter should list exactly the waiting chat: {waiting}"
    assert unread["chats"] == [], f"a read chat that waits was listed as unread: {unread}"
    assert (answered_badges[folder_id], answered_badges[parent_id]) == (0, 0), (
        f"the answered and read chat still counts on the badge: {answered_badges}"
    )
    assert still_waiting["chats"] == [], (
        f"the answered chat still lists as waiting: {still_waiting}"
    )


PRIORITIES = ("urgent", "high", "medium", "low")


def _prioritise(
    client: httpx.Client, folder_id: str, chat_id: str, priority: str | None
) -> httpx.Response:
    return client.patch(
        f"/api/v1/folders/{folder_id}/chats/{chat_id}/priority", json={"priority": priority}
    )


def test_a_priority_is_set_cleared_and_an_unknown_one_refused(make_user):
    with make_user().client() as client:
        folder_id = _folder(client)
        chat_id = _chat(client, folder_id, "Ranked")

        shown = {}
        for priority in PRIORITIES:
            answered = _prioritise(client, folder_id, chat_id, priority)
            assert answered.status_code == 200, f"setting {priority} failed: {answered.text}"
            shown[priority] = _by_title(_listed(client, folder_id))["Ranked"]["priority"]
        unknown = _prioritise(client, folder_id, chat_id, "critical")
        after_unknown = _by_title(_listed(client, folder_id))["Ranked"]["priority"]
        cleared = _prioritise(client, folder_id, chat_id, None)
        after_clearing = _by_title(_listed(client, folder_id))["Ranked"]["priority"]

    assert shown == {priority: priority for priority in PRIORITIES}, (
        f"the list did not show the priority just set: {shown}"
    )
    assert unknown.status_code == 422, f"an unknown priority got {unknown.status_code}"
    assert after_unknown == "low", f"a refused priority changed the chat: {after_unknown}"
    assert cleared.status_code == 200, cleared.text
    assert after_clearing is None, f"clearing left the chat at {after_clearing}"


def test_the_list_filters_and_sorts_by_priority(make_user):
    ranked = {"Fire": "urgent", "Bug": "high", "Chore": "medium", "Idea": "low"}
    with make_user().client() as client:
        folder_id = _folder(client)
        for title, priority in ranked.items():
            chat_id = _chat(client, folder_id, title)
            assert _prioritise(client, folder_id, chat_id, priority).status_code == 200
        _chat(client, folder_id, "Someday")

        pressing = _listed(client, folder_id, priority=["urgent", "high"])
        unranked = _listed(client, folder_id, priority="none")
        low_or_none = _listed(client, folder_id, priority=["low", "none"])
        unknown = client.get(
            f"/api/v1/folders/{folder_id}/shared/chats",
            params={"workspace": "true", "page": 1, "priority": "critical"},
        )
        most_urgent_first = _listed(client, folder_id, sort_by="priority", sort_dir="desc")
        least_urgent_first = _listed(client, folder_id, sort_by="priority", sort_dir="asc")

    assert _titles(pressing) == ["Bug", "Fire"], pressing
    assert _titles(unranked) == ["Someday"], f"the no priority filter missed: {unranked}"
    assert _titles(low_or_none) == ["Idea", "Someday"], low_or_none
    assert unknown.status_code == 422, f"an unknown priority filter got {unknown.status_code}"
    descending = [chat["title"] for chat in most_urgent_first["chats"]]
    assert descending == ["Fire", "Bug", "Chore", "Idea", "Someday"], (
        f"sorting by priority did not put urgent first and no priority last: {descending}"
    )
    ascending = [chat["title"] for chat in least_urgent_first["chats"] if chat["title"] in ranked]
    assert ascending == ["Idea", "Chore", "Bug", "Fire"], ascending


def test_a_folder_editor_sets_any_chats_priority_and_a_reader_only_their_own(make_user):
    owner, writer, member, stranger = make_user(), make_user(), make_user(), make_user()
    folder_id = _shared_folder(owner, writer)
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                    grant("user", member.id, "read"),
                    grant("user", member.id, "write"),
                ]
            },
        )
        assert shared.status_code == 200, shared.text
        owners = _chat(client, folder_id, OWNERS)
    with member.client() as client:
        members = _chat(client, folder_id, "Member's")
    # the member keeps their chat in the folder but may only read it from now on
    with owner.client() as client:
        downgraded = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    grant("user", writer.id, "read"),
                    grant("user", writer.id, "write"),
                    grant("user", member.id, "read"),
                ]
            },
        )
        assert downgraded.status_code == 200, downgraded.text

    with writer.client() as client:
        by_writer = _prioritise(client, folder_id, owners, "urgent")
    with member.client() as client:
        own_by_member = _prioritise(client, folder_id, members, "high")
        owners_by_member = _prioritise(client, folder_id, owners, "low")
    with stranger.client() as client:
        by_stranger = _prioritise(client, folder_id, owners, "low")
    with owner.client() as client:
        listing = _by_title(_listed(client, folder_id))

    assert by_writer.status_code == 200, f"a folder editor could not set it: {by_writer.text}"
    assert own_by_member.status_code == 200, (
        f"a reading member could not set their own chat's priority: {own_by_member.text}"
    )
    assert (owners_by_member.status_code, by_stranger.status_code) == (403, 403), (
        f"a reader or a stranger set the owner's priority: {owners_by_member.status_code}, "
        f"{by_stranger.status_code}"
    )
    assert (listing[OWNERS]["priority"], listing["Member's"]["priority"]) == ("urgent", "high"), (
        f"the owner's list shows the wrong priorities: {listing}"
    )


def _open_tabs(client: httpx.Client, folder_id: str, *tabs: dict) -> None:
    """Leave the folder's workspace with these tabs open beside its own page."""
    all_tabs = [{"id": "main-chat", "kind": "chat", "label": "Folder"}, *tabs]
    state = {
        "schemaVersion": 1,
        "selectedMachineId": None,
        "panels": {
            "tabs": all_tabs,
            "activeId": "main-chat",
            "history": [],
            "groups": [
                {"id": "main", "tabIds": [tab["id"] for tab in all_tabs], "activeId": "main-chat"}
            ],
            "activeGroupId": "main",
            "layout": {"type": "group", "groupId": "main"},
        },
    }
    saved = client.post(f"/api/v1/folders/{folder_id}/view", json={"state": state, "revision": 0})
    assert saved.status_code == 200, saved.text


def _continue(client: httpx.Client) -> list[dict]:
    active = client.get("/api/v1/folders/active")
    assert active.status_code == 200, active.text
    return active.json()


def _ask_for_approval(client: httpx.Client, folder_id: str, upstream) -> ChatTurn:
    question = f"which berth is free? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.tool_call("get_current_timestamp", {}, match=reply.answering(question)))
    turn = send_message(client, question, folder_id=folder_id, params={"tool_approval_mode": "ask"})
    _wait_until_waiting(client, turn)
    return turn


def test_continue_lists_three_folders_with_work_in_progress_waiting_first(
    tool_approval_on, make_user, upstream
):
    release = threading.Event()
    running_question = f"draft the tide table {uuid.uuid4().hex[:6]}"
    upstream.queue(
        reply.text("High water at noon.", hold=release, match=reply.answering(running_question))
    )
    with make_user().client() as client:
        assert _continue(client) == [], "an account with no folders has something to continue"
        idle, page_only, tabs, running, waiting, also_waiting = (_folder(client) for _ in range(6))
        _chat(client, idle, "Finished")
        _open_tabs(client, page_only)
        _open_tabs(
            client,
            tabs,
            {"id": "chat-2", "kind": "chat", "label": "Draft reply"},
            {"id": "file-1", "kind": "file", "label": "notes.md", "path": "/home/user/notes.md"},
            {"id": "terminal-1", "kind": "terminal", "label": "Terminal", "terminalNumber": 1},
            {
                "id": "browser-1",
                "kind": "browser",
                "label": "App",
                "path": "http://localhost:5173/",
            },
        )
        with_tabs = _continue(client)

        try:
            running_turn = send_message(client, running_question, folder_id=running)
            with_running = _continue(client)
            _ask_for_approval(client, waiting, upstream)
            with_waiting = _continue(client)
            _ask_for_approval(client, also_waiting, upstream)
            with_two_waiting = _continue(client)
        finally:
            release.set()
        wait_for_reply(client, running_turn)

    assert [folder["id"] for folder in with_tabs] == [tabs], (
        f"only the folder with tabs left open should be listed: {with_tabs}"
    )
    card = with_tabs[0]
    assert (card["tabs"], card["terminals"], card["ports"]) == (
        ["Draft reply", "notes.md"],
        1,
        [5173],
    ), f"the folder does not say what was left open: {card}"
    assert [(folder["id"], folder["running"]) for folder in with_running] == [
        (running, True),
        (tabs, False),
    ], f"a folder with a running chat should come before one with open tabs: {with_running}"
    assert [(folder["id"], folder["waiting"]) for folder in with_waiting] == [
        (waiting, True),
        (running, False),
        (tabs, False),
    ], f"a folder waiting for approval should come first: {with_waiting}"
    listed = [folder["id"] for folder in with_two_waiting]
    assert len(listed) == 3 and set(listed[:2]) == {waiting, also_waiting}, (
        f"Continue should show the two waiting folders first: {with_two_waiting}"
    )
    assert listed[2] == running, f"the third folder should be the running one: {with_two_waiting}"
