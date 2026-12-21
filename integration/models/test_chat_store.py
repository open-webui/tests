"""The 0.11.1 round of chat-store fixes, seen over the chat API.

* `0800c21c6` chat search read only the legacy `$.messages` array on SQLite, so the text of
  current conversations, stored under `$.history.messages`, was never found.
* `5caa91a49` a compacted chat reopened on its summary message instead of the newest turn, and
  editing an older message dragged `currentId` back onto it.
* `b933292d6` (#28035) deleting a message walked `childrenIds[-1]` without remembering where it
  had been, so in a chat whose replies loop the request never returned.
* `7d4747dfd` (#28767) the tags endpoint resolved the chat by ownership only, so an admin or a
  reader of a shared chat or folder was refused the chat's tags. Since de73bb830 a person a chat
  is shared with reads the live chat only when it is shared to continue, so that is the share.
* `1c13fedb1` (#28742) `update_chat_by_id` wrote back the whole blob it was given, so a save that
  named only `files` dropped the conversation and a stale writer dropped newer messages.
* `b4a58be19` (#32755, 0.12.4) a change in a chat's Controls saved the tab's whole settings
  object, so a copy of the chat open elsewhere wiped settings changed since. The client now
  sends `PATCH /api/v1/chats/{id}/params` with the one setting, merged into the stored ones
  under the chat's row lock.

* `ce22e0bb1` (#28820) only `message['content']` was sanitized, so a null byte in any other field
  of a message reached the message's separate record raw, and PostgreSQL refused
  that write. SQLite stores the byte, so the record is read back through the admin's message
  analytics.
* `5c79ccc9e` (#28034) `get_message_list` guarded against cycles with each message's own `id`,
  which an imported message may omit, so a history whose parents loop was walked forever while
  the walk's list grew without bound. The chat stats export walks the stored history; it runs on
  an instance whose process is capped at a gigabyte more than it holds, so the runaway walk ends
  in a refused export instead of exhausting the machine.
* #34143 creating a tag read the account's tags and then inserted the missing ones, so requests
  adding the same new tag at the same moment collided on the insert: all but one tag request
  failed with a 500 and left its chat untagged, and all but one import answered 400.
* #34126 a full save from a window that missed a turn stored that window's older position as the
  chat's open position, while reading the chat back already moved the history to the newest
  turn. The chat page opens on the stored position, so it reopened on the older turn.
* #34962 since dev df6be8c3a every open of a chat with no machine selected read the whole
  conversation again, looking for a coding agent's machine to restore, so a 130 MB chat opened
  about 1.4 times slower than the same chat with a machine saved. With no machine there is
  nothing to look up, so it now opens as fast, also when it was saved before Terminals were
  renamed to Machines.
* #35007 since chats are stored message by message (#34689), a save that left out a reply's
  usage, output or error wiped them from the stored reply, so the admin's analytics lost the
  reply's tokens and its failed status. Before, the analytics kept them.
* #35008 since the same change, the admin's message analytics and session view read every
  question and every reply saved without `done` as `done: null`, where they read `true` before.

Twin of unit/models/test_chat_store.py.

Discriminates: passes on upstream dev `bbfa876af`; with the five fixes reverted together ten
tests fail (both history searches, the compacted reopen, the older-message edit, the looping
delete by timeout, the three tag readers and both partial saves) and the nine nearby tests pass.
On dev ef67cc3fa, the message upsert back on cleaning `content` alone (and the whole chat
blob) fails the sources test, and `get_message_list` back on the `id` field
fails the looping walk; the content, plain-message and plain-chain tests pass on both.
On dev 948432b43, a param save that replaces the stored settings with the sent ones fails the
two merge tests and the same-time test, and a merge read and written without the row lock fails
the same-time test alone; the route does not exist before b4a58be19.
On dev 262a8c6f7 the two #34143 same-time tag tests fail on SQLite and Postgres (statuses such as
[200, 200, 500, 500] and [200, 400, 200, 400]) and pass with the fix 9523b3a1b on branch
fix-concurrent-new-tag; the existing-tag test passes on both.
On dev eecba38c5 the #34126 out-of-date edit test fails (the chat opens on `a1`) and passes with
the fix 967471e29 on branch fix/stale-save-reopens-older-turn; the up-to-date and older-branch
saves pass on both.

The history search and the older-message edit also run on a stored 130 MB chat (`fat_chat`):
the word in one early message is found, and the edit keeps the open position and every message.
Both pass on dev f8a518648 on SQLite and Postgres.

The #34962 open test fails on dev c56ba4e75 just before the fix (no machine opens about 1.4
times slower than a machine on SQLite and 1.65 on Postgres, bound 1.2) and passes on dev
90116cd36 with the fix of PR #34963 merged (0.9 to 1.0).

On dev 36ccecd88 the #35007 save test and the #35008 analytics test fail on SQLite and
Postgres and pass with the fixes on branches fix-rows-save-keeps-output and
fix-rows-analytics-done. On dev b6aac5dee, before #34689, the analytics test passes and the save
test fails only on the reopened reply (the chat then reopened from a copy that the save replaced
whole), while the analytics kept the usage and the error. The cleared-error save passes on all.
"""

from __future__ import annotations

import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

# A separate instance: on a checkout without the delete fix the looping walk wedges its loop.
LOOPING_DELETE_ENV = {"REGRESSION_THROWAWAY_INSTANCE": "looping-chat-delete"}


def message(message_id: str, parent_id: str | None, children: list[str], role: str, **extra):
    return {
        "id": message_id,
        "parentId": parent_id,
        "childrenIds": children,
        "role": role,
        "content": f"{role} {message_id}",
        "timestamp": 1_700_000_000,
        **extra,
    }


def history(current_id: str | None, *messages: dict) -> dict:
    return {"currentId": current_id, "messages": {entry["id"]: entry for entry in messages}}


def create_chat(client: httpx.Client, chat: dict) -> str:
    created = client.post("/api/v1/chats/new", json={"chat": {"title": "Untitled", **chat}})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def read_chat(client: httpx.Client, chat_id: str) -> dict:
    response = client.get(f"/api/v1/chats/{chat_id}")
    assert response.status_code == 200, response.text
    return response.json()["chat"]


def search(client: httpx.Client, text: str) -> list[str]:
    response = client.get("/api/v1/chats/search", params={"text": text})
    assert response.status_code == 200, response.text
    return [chat["id"] for chat in response.json()]


def unique_word() -> str:
    return f"pterodactyl{uuid.uuid4().hex[:8]}"


@pytest.fixture
def owner(make_user):
    return make_user()


@pytest.fixture
def client(owner):
    with owner.client() as owner_client:
        yield owner_client


# --- 0800c21c6: search reads the current storage format -----------------------------------


def test_search_finds_text_that_lives_only_in_the_history(owner, client, fat_chat):
    word = unique_word()
    chat_id = create_chat(
        client,
        {"history": history("m1", message("m1", None, [], "user", content=f"the {word} plan"))},
    )
    fat = fat_chat(owner, "fat-130mb")

    assert search(client, word) == [chat_id], "the text of a current conversation was not searched"
    found = search(client, fat.manifest["search_term"])
    assert found == [fat.chat_id], (
        f"a word in one early message of a long chat was not found: {found}"
    )


def test_search_matches_every_word_of_a_query_in_any_order(client):
    word = unique_word()
    content = f"quarterly {word} budget"
    chat_id = create_chat(
        client, {"history": history("m1", message("m1", None, [], "user", content=content))}
    )

    assert search(client, f"budget {word}") == [chat_id]


def test_search_still_finds_legacy_messages_and_titles(client):
    word = unique_word()
    legacy_id = create_chat(client, {"messages": [{"role": "user", "content": f"old {word}"}]})
    titled_id = create_chat(client, {"title": f"{word} notes", "history": history(None)})

    assert set(search(client, word)) == {legacy_id, titled_id}


def test_search_leaves_out_unrelated_chats_and_other_accounts(client, make_user):
    word = unique_word()
    create_chat(client, {"history": history("m1", message("m1", None, [], "user"))})
    with make_user().client() as other_client:
        create_chat(
            other_client,
            {"history": history("m1", message("m1", None, [], "user", content=word))},
        )

    assert search(client, word) == []


# --- 5caa91a49: where a chat reopens, and edits keep the current position ------------------


def compacted_history(**summary_extra) -> dict:
    return history(
        "summary",
        message("summary", None, ["reply"], "assistant", **summary_extra),
        message("reply", "summary", ["followup"], "user"),
        message("followup", "reply", [], "assistant"),
    )


def test_a_compacted_chat_reopens_on_its_newest_turn(client):
    chat_id = create_chat(client, {"history": compacted_history(contextSummary={"tokens": 512})})

    assert read_chat(client, chat_id)["history"]["currentId"] == "followup", (
        "reopening a compacted chat parked the reader on the summary message"
    )


def test_an_ordinary_newest_message_stays_where_it_is(client):
    history_on_leaf = compacted_history()
    history_on_leaf["currentId"] = "followup"
    chat_id = create_chat(client, {"history": history_on_leaf})

    assert read_chat(client, chat_id)["history"]["currentId"] == "followup"


def test_editing_an_older_message_keeps_the_current_position(owner, client, fat_chat):
    chat_id = create_chat(
        client,
        {
            "history": history(
                "newest",
                message("old", None, ["newest"], "user"),
                message("newest", "old", [], "assistant"),
            )
        },
    )

    edited = client.post(f"/api/v1/chats/{chat_id}/messages/old", json={"content": "edited"})
    assert edited.status_code == 200, edited.text

    stored = read_chat(client, chat_id)["history"]
    assert stored["messages"]["old"]["content"] == "edited"
    assert stored["currentId"] == "newest", "editing an older message moved the reader onto it"

    fat = fat_chat(owner, "fat-130mb")
    first, newest = fat.manifest["first_user"], fat.manifest["last_reply"]
    edited = client.post(
        f"/api/v1/chats/{fat.chat_id}/messages/{first}", json={"content": "edited"}
    )
    assert edited.status_code == 200, edited.text[:500]

    stored = read_chat(client, fat.chat_id)["history"]
    assert stored["messages"][first]["content"] == "edited"
    assert stored["currentId"] == newest, "editing an older message of a long chat moved the reader"
    assert len(stored["messages"]) == fat.manifest["messages"], (
        f"the long chat holds {len(stored['messages'])} of its {fat.manifest['messages']} "
        "messages after the edit"
    )


def test_a_new_message_still_becomes_the_current_position(client):
    chat_id = create_chat(
        client, {"history": history("old", message("old", None, ["fresh"], "user"))}
    )

    saved = client.post(f"/api/v1/chats/{chat_id}/messages/fresh", json={"content": "second"})
    assert saved.status_code == 200, saved.text

    assert read_chat(client, chat_id)["history"]["currentId"] == "fresh"


# --- b933292d6: deleting a message in a chat whose replies loop ----------------------------


def looping_history() -> dict:
    """`a` and `b` list each other as children, so a walk down `childrenIds` loops."""
    return history(
        "victim",
        message("root", None, ["victim", "a"], "user"),
        message("victim", "root", [], "assistant"),
        message("a", "root", ["b"], "user"),
        message("b", "a", ["a"], "assistant"),
    )


@pytest.mark.slow
def test_deleting_a_message_returns_when_replies_loop(instance_with):
    throwaway = instance_with(LOOPING_DELETE_ENV)
    with throwaway.client() as admin_client:
        chat_id = create_chat(admin_client, {"history": looping_history()})
        try:
            deleted = admin_client.delete(f"/api/v1/chats/{chat_id}/messages/victim", timeout=15.0)
        except httpx.TimeoutException:
            pytest.fail("deleting a message in a chat whose replies loop never returned (#28035)")

    assert deleted.status_code == 200, deleted.text
    stored = deleted.json()["chat"]["history"]
    assert "victim" not in stored["messages"]
    assert stored["currentId"] == "b"


def test_deleting_a_message_moves_to_the_deepest_remaining_reply(client):
    chat_id = create_chat(
        client,
        {
            "history": history(
                "victim",
                message("root", None, ["victim", "a"], "user"),
                message("victim", "root", [], "assistant"),
                message("a", "root", ["b"], "user"),
                message("b", "a", [], "assistant"),
            )
        },
    )

    deleted = client.delete(f"/api/v1/chats/{chat_id}/messages/victim")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["chat"]["history"]["currentId"] == "b"


# --- 7d4747dfd: a chat's tags for everyone who may read the chat ---------------------------


@pytest.fixture
def tagged_chat(client) -> str:
    chat_id = create_chat(client, {"history": history("m1", message("m1", None, [], "user"))})
    tagged = client.post(f"/api/v1/chats/{chat_id}/tags", json={"name": "Quarterly"})
    assert tagged.status_code == 200, tagged.text
    return chat_id


def tag_names(response: httpx.Response) -> list[str]:
    assert response.status_code == 200, f"HTTP {response.status_code} {response.text}"
    return [tag["name"] for tag in response.json()]


def test_an_admin_gets_the_tags_of_another_accounts_chat(admin, owner, tagged_chat):
    with admin.client() as admin_client:
        response = admin_client.get(f"/api/v1/chats/{tagged_chat}/tags")

    assert tag_names(response) == ["Quarterly"]
    assert {tag["user_id"] for tag in response.json()} == {owner.id}


def test_a_reader_of_a_shared_chat_gets_its_tags(admin, make_user, client, tagged_chat):
    reader = make_user()
    link = client.post(f"/api/v1/chats/{tagged_chat}/share", json={"share_mode": "continue"})
    assert link.status_code == 200, link.text
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with admin.client() as admin_client:
        shared = admin_client.post(
            f"/api/v1/chats/shared/{tagged_chat}/access/update", json={"access_grants": [grant]}
        )
    assert shared.status_code == 200, shared.text

    with reader.client() as reader_client:
        assert tag_names(reader_client.get(f"/api/v1/chats/{tagged_chat}/tags")) == ["Quarterly"]


def test_a_reader_of_a_shared_folder_gets_its_chats_tags(admin, make_user, client, tagged_chat):
    reader = make_user()
    folder = client.post("/api/v1/folders/", json={"name": f"Shared {uuid.uuid4().hex[:6]}"})
    assert folder.status_code == 200, folder.text
    folder_id = folder.json()["id"]
    moved = client.post(f"/api/v1/chats/{tagged_chat}/folder", json={"folder_id": folder_id})
    assert moved.status_code == 200, moved.text
    grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
    with admin.client() as admin_client:
        shared = admin_client.post(
            f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": [grant]}
        )
    assert shared.status_code == 200, shared.text

    with reader.client() as reader_client:
        assert tag_names(reader_client.get(f"/api/v1/chats/{tagged_chat}/tags")) == ["Quarterly"]


def test_the_owner_still_gets_their_tags(client, tagged_chat):
    assert tag_names(client.get(f"/api/v1/chats/{tagged_chat}/tags")) == ["Quarterly"]


def test_a_stranger_and_a_missing_chat_are_refused(make_user, tagged_chat):
    with make_user().client() as stranger_client:
        assert stranger_client.get(f"/api/v1/chats/{tagged_chat}/tags").status_code == 401
        assert stranger_client.get(f"/api/v1/chats/{uuid.uuid4()}/tags").status_code == 401


# --- #34143: one new tag added by several requests at the same time ------------------------

SAME_TIME_ROUNDS = 5
SAME_TIME_CHATS = 4


def add_tag(owner, chat_id: str, tag: str) -> httpx.Response:
    # A connection of its own: the server closes one after an unhandled error.
    with owner.client() as own_client:
        return own_client.post(f"/api/v1/chats/{chat_id}/tags", json={"name": tag})


def account_tag_ids(client: httpx.Client) -> list[str]:
    listed = client.get("/api/v1/chats/all/tags")
    assert listed.status_code == 200, listed.text
    return [tag["id"] for tag in listed.json()]


def test_a_new_tag_added_to_several_chats_at_the_same_time_reaches_every_chat(owner, client):
    chat_ids = [create_chat(client, {}) for _ in range(SAME_TIME_CHATS)]

    for _ in range(SAME_TIME_ROUNDS):
        tag = f"run-{uuid.uuid4().hex[:8]}"
        with ThreadPoolExecutor(max_workers=len(chat_ids)) as pool:
            answers = list(pool.map(lambda chat_id: add_tag(owner, chat_id, tag), chat_ids))

        statuses = [answer.status_code for answer in answers]
        assert statuses == [200] * len(chat_ids), (
            f"adding the new tag {tag!r} to {len(chat_ids)} chats at once failed some requests: "
            f"{statuses} (#34143)"
        )
        untagged = [
            chat_id
            for chat_id in chat_ids
            if tag not in tag_names(client.get(f"/api/v1/chats/{chat_id}/tags"))
        ]
        assert not untagged, (
            f"{len(untagged)} of {len(chat_ids)} chats did not get {tag!r} (#34143)"
        )
        assert account_tag_ids(client).count(tag) == 1


def test_imports_at_the_same_time_with_one_new_tag_all_succeed(client):
    imports = 4

    for _ in range(SAME_TIME_ROUNDS):
        tag = f"imported-{uuid.uuid4().hex[:8]}"
        form = {"chats": [{"chat": {"title": f"Imported {tag}"}, "meta": {"tags": [tag]}}]}
        with ThreadPoolExecutor(max_workers=imports) as pool:
            answers = list(
                pool.map(lambda _: client.post("/api/v1/chats/import", json=form), range(imports))
            )

        statuses = [answer.status_code for answer in answers]
        assert statuses == [200] * imports, (
            f"importing {imports} chats with the new tag {tag!r} at once failed some imports: "
            f"{statuses} (#34143)"
        )
        assert account_tag_ids(client).count(tag) == 1


def test_a_tag_the_account_already_has_is_added_to_another_chat(client, tagged_chat):
    other_chat = create_chat(client, {})

    added = client.post(f"/api/v1/chats/{other_chat}/tags", json={"name": "Quarterly"})

    assert added.status_code == 200, added.text
    assert tag_names(client.get(f"/api/v1/chats/{other_chat}/tags")) == ["Quarterly"]
    assert account_tag_ids(client).count("quarterly") == 1


# --- 1c13fedb1: a partial save keeps what it did not name ----------------------------------


def test_a_save_naming_only_files_keeps_the_conversation(client):
    chat_id = create_chat(
        client,
        {"models": ["gpt-4"], "history": history("m1", message("m1", None, [], "user"))},
    )

    saved = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"files": [{"id": "f1"}]}})
    assert saved.status_code == 200, saved.text

    stored = read_chat(client, chat_id)
    assert stored["files"] == [{"id": "f1"}]
    assert "m1" in stored.get("history", {}).get("messages", {}), (
        "a save that named only files wiped the conversation (#28742)"
    )
    assert stored["models"] == ["gpt-4"]


def test_a_stale_writer_keeps_a_message_saved_since_its_read(client):
    first = message("m1", None, [], "user")
    chat_id = create_chat(client, {"history": history("m1", first)})
    newer = history("m2", first, message("m2", "m1", [], "assistant"))
    assert client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"history": newer}}).is_success

    stale = client.post(
        f"/api/v1/chats/{chat_id}", json={"chat": {"history": history("m1", first)}}
    )
    assert stale.status_code == 200, stale.text

    assert set(read_chat(client, chat_id)["history"]["messages"]) == {"m1", "m2"}, (
        "a writer holding an older copy deleted the message saved since (#28742)"
    )


REPLY_USAGE = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
REPLY_OUTPUT = [
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Calm seas today."}],
    }
]


def test_a_save_leaving_out_a_replys_output_usage_and_error_keeps_them(client, admin):
    question = message("q1", None, ["a1", "a2"], "user")
    answered = message(
        "a1", "q1", [], "assistant", output=REPLY_OUTPUT, usage=REPLY_USAGE, done=True
    )
    failed = message(
        "a2", "q1", [], "assistant", error={"content": "the provider is down"}, done=True
    )
    chat_id = create_chat(client, {"history": history("a2", question, answered, failed)})

    without = [
        {key: value for key, value in entry.items() if key not in ("output", "usage", "error")}
        for entry in (question, answered, failed)
    ]
    save_history(client, chat_id, history("a2", *without))

    stored = read_chat(client, chat_id)["history"]["messages"]
    assert stored["a1"].get("output") == REPLY_OUTPUT, (
        f"a save that left out the reply's output wiped it: {stored['a1'].get('output')}"
    )
    assert stored["a1"].get("usage", {}).get("total_tokens") == 18, (
        f"a save that left out the reply's usage wiped it: {stored['a1'].get('usage')}"
    )
    assert stored["a2"].get("error") == {"content": "the provider is down"}, (
        f"a save that left out the failed reply's error wiped it: {stored['a2'].get('error')}"
    )
    records = message_records(admin, chat_id)
    assert (records["a1"].get("usage") or {}).get("total_tokens") == 18, (
        f"the admin's analytics lost the reply's tokens: {records['a1'].get('usage')}"
    )
    assert records["a2"].get("error") == {"content": "the provider is down"}, (
        f"the admin's analytics lost the failed reply's error: {records['a2'].get('error')}"
    )


def test_a_save_naming_a_replys_error_and_output_replaces_them(client):
    question = message("q1", None, ["a1"], "user")
    failed = message("a1", "q1", [], "assistant", error={"content": "the provider is down"})
    chat_id = create_chat(client, {"history": history("a1", question, failed)})

    retried = {**failed, "error": None, "output": REPLY_OUTPUT, "done": True}
    save_history(client, chat_id, history("a1", question, retried))

    stored = read_chat(client, chat_id)["history"]["messages"]["a1"]
    assert not stored.get("error"), f"a save that cleared the error kept it: {stored.get('error')}"
    assert stored.get("output") == REPLY_OUTPUT, (
        f"the saved output was not stored: {stored.get('output')}"
    )


# --- #34126: a stale save keeps the chat open on its newest turn ---------------------------


def two_turns(current_id: str, first_question: str = "user q1") -> dict:
    return history(
        current_id,
        {**message("q1", None, ["a1"], "user"), "content": first_question},
        message("a1", "q1", ["q2"], "assistant"),
        message("q2", "a1", ["a2"], "user"),
        message("a2", "q2", [], "assistant"),
    )


def one_turn(first_question: str = "user q1") -> dict:
    return history(
        "a1",
        {**message("q1", None, ["a1"], "user"), "content": first_question},
        message("a1", "q1", [], "assistant"),
    )


def open_position(client: httpx.Client, chat_id: str) -> tuple[str, str]:
    """The position the chat page opens on and the one the stored history shows."""
    response = client.get(f"/api/v1/chats/{chat_id}")
    assert response.status_code == 200, response.text
    return response.json()["current_message_id"], response.json()["chat"]["history"]["currentId"]


def save_history(client: httpx.Client, chat_id: str, saved: dict) -> None:
    response = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"history": saved}})
    assert response.status_code == 200, response.text


def test_an_edit_saved_from_an_out_of_date_window_reopens_on_the_newest_turn(client):
    chat_id = create_chat(client, {"history": one_turn()})
    save_history(client, chat_id, two_turns("a2"))

    save_history(client, chat_id, one_turn("user q1, typo fixed"))

    stored = read_chat(client, chat_id)["history"]
    assert stored["messages"]["q1"]["content"] == "user q1, typo fixed"
    assert open_position(client, chat_id) == ("a2", "a2"), (
        "an edit saved from a window that missed a turn reopened the chat on an older turn (#34126)"
    )


def test_a_save_from_an_up_to_date_window_opens_where_it_left_the_chat(client):
    chat_id = create_chat(client, {"history": one_turn()})

    save_history(client, chat_id, two_turns("a2", "user q1, edited"))

    assert read_chat(client, chat_id)["history"]["messages"]["q1"]["content"] == "user q1, edited"
    assert open_position(client, chat_id) == ("a2", "a2")


def test_a_save_from_a_window_on_an_older_branch_stays_on_that_branch(client):
    branched = two_turns("a2")
    branched["messages"]["q1"]["childrenIds"] = ["a1", "a1b"]
    branched["messages"]["a1b"] = message("a1b", "q1", [], "assistant")
    chat_id = create_chat(client, {"history": branched})

    save_history(client, chat_id, {**branched, "currentId": "a1b"})

    assert open_position(client, chat_id) == ("a1b", "a1b"), (
        "a save from a window on an older branch was moved off that branch"
    )


def test_a_save_still_renames_and_strips_null_bytes(client):
    chat_id = create_chat(client, {"history": history(None)})

    saved = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"title": "Re\x00named"}})

    assert saved.status_code == 200, saved.text
    assert saved.json()["title"] == "Renamed"
    assert read_chat(client, chat_id)["title"] == "Renamed"


def test_a_save_to_a_missing_chat_is_refused(client):
    assert (
        client.post(f"/api/v1/chats/{uuid.uuid4()}", json={"chat": {"title": "x"}}).status_code
        == 401
    )


# --- b4a58be19: a Chat Controls change saves only that setting -----------------------------

STORED_PARAMS = {"system": "You answer like a lighthouse keeper.", "temperature": 0.3}


def save_param(client: httpx.Client, chat_id: str, params: dict) -> httpx.Response:
    return client.patch(f"/api/v1/chats/{chat_id}/params", json=params)


def test_a_param_save_keeps_the_other_settings_and_the_conversation(client):
    chat_id = create_chat(
        client,
        {
            "models": ["gpt-4"],
            "params": STORED_PARAMS,
            "history": history("m1", message("m1", None, [], "user")),
        },
    )

    saved = save_param(client, chat_id, {"seed": 4242})

    assert saved.status_code == 200, saved.text
    assert saved.json() == {**STORED_PARAMS, "seed": 4242}
    stored = read_chat(client, chat_id)
    assert stored["params"] == {**STORED_PARAMS, "seed": 4242}, (
        f"saving one setting changed the others: {stored['params']} (#32755)"
    )
    assert "m1" in stored["history"]["messages"]
    assert stored["models"] == ["gpt-4"]


def test_a_param_save_replaces_only_the_setting_it_names(client):
    chat_id = create_chat(client, {"params": STORED_PARAMS})

    assert save_param(client, chat_id, {"temperature": 0.9}).is_success
    assert save_param(client, chat_id, {"system": None}).is_success

    assert read_chat(client, chat_id)["params"] == {"system": None, "temperature": 0.9}


def test_settings_saved_at_the_same_time_are_all_kept(client):
    chat_id = create_chat(client, {"params": STORED_PARAMS})
    changes = [{f"custom_{index}": index} for index in range(8)]

    with ThreadPoolExecutor(max_workers=len(changes)) as pool:
        answers = list(pool.map(lambda change: save_param(client, chat_id, change), changes))

    assert [answer.status_code for answer in answers] == [200] * len(changes)
    stored = read_chat(client, chat_id)["params"]
    expected = {**STORED_PARAMS}
    for change in changes:
        expected.update(change)
    assert stored == expected, f"settings saved at the same time were lost: {stored}"


def test_a_param_save_starts_params_on_a_chat_without_any(client):
    chat_id = create_chat(client, {"history": history(None)})

    assert save_param(client, chat_id, {"system": "Be\x00 brief."}).is_success

    assert read_chat(client, chat_id)["params"] == {"system": "Be brief."}


def test_a_param_save_to_a_missing_chat_is_refused(client):
    assert save_param(client, str(uuid.uuid4()), {"seed": 1}).status_code == 401


# --- ce22e0bb1: null bytes are cleaned from every field of a saved message -----------------


def message_records(admin, chat_id: str) -> dict:
    """The chat's separate message records, as the admin's analytics list them."""
    with admin.client() as admin_client:
        listed = admin_client.get("/api/v1/analytics/messages", params={"chat_id": chat_id})
    assert listed.status_code == 200, listed.text
    return {record["id"].removeprefix(f"{chat_id}-"): record for record in listed.json()}


def send_event(client: httpx.Client, chat_id: str, message_path: str, event: dict) -> None:
    sent = client.post(f"/api/v1/chats/{chat_id}/messages/{message_path}/event", json=event)
    assert sent.status_code == 200 and sent.json() is True, sent.text


def with_null_bytes(stored) -> list[str]:
    """Every string in `stored`, keys included, that still holds a null byte."""
    if isinstance(stored, dict):
        return [found for key, value in stored.items() for found in with_null_bytes([key, value])]
    if isinstance(stored, list):
        return [found for value in stored for found in with_null_bytes(value)]
    return [stored] if isinstance(stored, str) and "\x00" in stored else []


def test_null_bytes_are_cleaned_from_a_messages_sources(client, admin):
    chat_id = create_chat(client, {"history": history("m1", message("m1", None, [], "assistant"))})
    source = {"source": {"name": "re\x00port"}, "document": ["te\x00xt"], "metadata": [{}]}

    send_event(client, chat_id, "m1", {"type": "source", "data": source})

    stored = read_chat(client, chat_id)["history"]["messages"]["m1"]
    assert stored["sources"][0]["source"]["name"] == "report", (
        "a null byte outside the message content was saved as is; PostgreSQL refuses the write"
    )
    assert not with_null_bytes(stored)
    assert not with_null_bytes(message_records(admin, chat_id)), (
        "the message's separate record kept a null byte outside the content"
    )


def test_null_bytes_are_still_cleaned_from_the_content(client, admin):
    chat_id = create_chat(client, {"history": history("m1", message("m1", None, [], "assistant"))})

    send_event(client, chat_id, "m1", {"type": "replace", "data": {"content": "be\x00fore"}})

    assert read_chat(client, chat_id)["history"]["messages"]["m1"]["content"] == "before"
    assert message_records(admin, chat_id)["m1"]["content"] == "before"


def test_a_message_without_null_bytes_is_saved_as_sent(client, admin):
    chat_id = create_chat(client, {"history": history("m1", message("m1", None, [], "assistant"))})
    source = {"source": {"name": "report"}, "document": ["text"], "metadata": [{}]}

    send_event(client, chat_id, "m1", {"type": "source", "data": source})

    stored = read_chat(client, chat_id)["history"]["messages"]["m1"]
    assert stored["sources"][0]["source"] == {"name": "report"}
    assert message_records(admin, chat_id)["m1"]["sources"][0]["source"] == {"name": "report"}


def session_message_states(admin, chat_id: str) -> dict:
    """Whether each message of the chat reads as done in the admin's session view."""
    with admin.client() as admin_client:
        listed = admin_client.get(f"/api/v1/analytics/sessions/{chat_id}")
    assert listed.status_code == 200, listed.text
    return {item["id"].removeprefix(f"{chat_id}-"): item["done"] for item in listed.json()["items"]}


def test_the_admins_analytics_read_questions_and_saved_replies_as_done(client, admin):
    chat_id = create_chat(
        client,
        {
            "history": history(
                "a2",
                message("q1", None, ["a1"], "user"),
                message("a1", "q1", ["q2"], "assistant"),
                message("q2", "a1", ["a2"], "user"),
                message("a2", "q2", [], "assistant", done=False),
            )
        },
    )

    expected = {"q1": True, "a1": True, "q2": True, "a2": False}
    records = {
        message_id: record["done"] for message_id, record in message_records(admin, chat_id).items()
    }
    assert records == expected, f"the admin's message analytics read the messages as {records}"
    states = session_message_states(admin, chat_id)
    assert states == expected, f"the admin's session view read the messages as {states}"


# --- 5c79ccc9e: walking a history whose parents loop and whose messages carry no id -------

# A separate instance under a memory cap: before the fix the walk grows a list without bound.
LOOPING_WALK_ENV = {"REGRESSION_THROWAWAY_INSTANCE": "looping-parent-walk"}
MEMORY_HEADROOM = 1024**3


def cap_memory(instance) -> None:
    """Let the instance's process grow by `MEMORY_HEADROOM` at most, so a runaway walk fails."""
    resource = pytest.importorskip("resource", reason="capping a process's memory needs Linux")
    status = Path(f"/proc/{instance.pid}/status")
    if not hasattr(resource, "prlimit") or not status.exists():
        pytest.skip("capping another process's memory needs Linux")
    size_line = next(line for line in status.read_text().splitlines() if line.startswith("VmSize:"))
    cap = int(size_line.split()[1]) * 1024 + MEMORY_HEADROOM
    resource.prlimit(instance.pid, resource.RLIMIT_AS, (cap, cap))


@pytest.fixture(scope="module")
def capped_instance(instance_with):
    capped = instance_with(LOOPING_WALK_ENV)
    cap_memory(capped)
    return capped


def id_less_history(current_id: str, parents: dict[str, str | None]) -> dict:
    """A history whose messages, as an import may leave them, carry no `id` of their own."""
    messages = {
        message_id: {"parentId": parent_id, "role": "user", "content": f"message {message_id}"}
        for message_id, parent_id in parents.items()
    }
    return {"currentId": current_id, "messages": messages}


def exported_message_count(admin_client: httpx.Client, chat_history: dict) -> int:
    chat_id = create_chat(admin_client, {"history": chat_history})
    exported = admin_client.get(f"/api/v1/chats/stats/export/{chat_id}", timeout=30.0)
    assert exported.status_code == 200, exported.text
    return exported.json()["stats"]["message_count"]


@pytest.mark.slow
def test_a_history_whose_parents_loop_is_walked_once(capped_instance):
    looping = id_less_history("a", {"a": "b", "b": "a"})
    with capped_instance.client() as admin_client:
        message_count = exported_message_count(admin_client, looping)

    assert message_count == 2, "a history whose parents loop was walked more than once (#28034)"


@pytest.mark.slow
def test_a_plain_history_without_ids_is_walked_from_its_root(capped_instance):
    chain = id_less_history("c", {"a": None, "b": "a", "c": "b"})
    with capped_instance.client() as admin_client:
        assert exported_message_count(admin_client, chain) == 3


# --- #34962: a long chat with no machine opens as fast as one with a machine ---------------

MACHINE_ID = "workshop-terminal"
OPENS_TIMED = 7
# about 1.4 on dev before the fix of #34962 and 0.9 to 1.0 with it
NO_MACHINE_TO_MACHINE_BOUND = 1.2


def save_selection(client: httpx.Client, chat_id: str, machine_id: str | None) -> None:
    """Save the chat's model and machine the way the chat page does."""
    selection = {"models": ["mock-model"], "machine_id": machine_id, "working_directory": ""}
    saved = client.post(f"/api/v1/chats/{chat_id}", json={"chat": selection})
    assert saved.status_code == 200, saved.text[:500]


def timed_open(client: httpx.Client, chat_id: str) -> tuple[float, dict]:
    started = time.perf_counter()
    opened = client.get(f"/api/v1/chats/{chat_id}", headers={"Accept-Encoding": "identity"})
    seconds = time.perf_counter() - started
    assert opened.status_code == 200, opened.text[:500]
    return seconds, opened.json()["chat"]


def test_a_130_mb_chat_with_no_machine_opens_as_fast_as_one_with_a_machine(owner, client, fat_chat):
    """open-webui/open-webui#34962, fixed by open-webui/open-webui#34963."""
    # the stored chat keeps its empty machine under the name it had before the rename
    saved_before_the_rename = fat_chat(owner, "fat-130mb")
    saved_today = fat_chat(owner, "fat-130mb")
    with_machine = fat_chat(owner, "fat-130mb")
    save_selection(client, saved_today.chat_id, None)
    save_selection(client, with_machine.chat_id, MACHINE_ID)
    chats = {
        "no machine, saved before the rename": (saved_before_the_rename.chat_id, None),
        "no machine": (saved_today.chat_id, None),
        "a machine": (with_machine.chat_id, MACHINE_ID),
    }

    timings: dict[str, list[float]] = {name: [] for name in chats}
    for _ in range(OPENS_TIMED):
        for name, (chat_id, machine_id) in chats.items():
            seconds, chat = timed_open(client, chat_id)
            assert chat.get("machine_id") == machine_id and chat["models"] == ["mock-model"], (
                f"the chat with {name} opened with machine {chat.get('machine_id')!r} and models "
                f"{chat['models']}"
            )
            timings[name].append(seconds)

    medians = {name: statistics.median(samples) for name, samples in timings.items()}
    baseline = medians["a machine"]
    for name in ("no machine, saved before the rename", "no machine"):
        assert medians[name] / baseline < NO_MACHINE_TO_MACHINE_BOUND, (
            f"the 130 MB chat with {name} opened in {medians[name]:.3f} s median and the same "
            f"chat with a machine in {baseline:.3f} s. With no machine there is nothing to look up"
        )
