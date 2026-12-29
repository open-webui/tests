"""Chat store and bulk chat latency checks that run serially without parallel worker contention.

Regression open-webui/open-webui#35001: since chats keep their messages only as rows
(open-webui/open-webui#34689), listing many chats with their messages read the messages one chat
at a time, so the admin's database export, a folder's chats, the archive and unarchive all took
several times longer for 1500 short chats than for one chat holding the same 3000 messages.
Export all (`/api/v1/chats/all`) was intentionally changed in 209ffacbf and effd532a9 (#35540
closed) to load one full chat at a time to cap peak memory, so the test checks export all for
completeness across all 1500 chats and times the four batched operations against one chat.
The timing runs on an instance of its own, as the admin's database export holds every chat on the
instance. Each step counts its fastest of five runs, as a full garbage collection in the server
holds up a request now and then by up to a third of a second. With the median of three on the
shared instance, those pauses failed the export check on dev 40dfd56cc and 334cba5d7 alike.
Discriminates: passes on dev 40dfd56cc on SQLite and Postgres (no batched step above three times
the one-chat time, taken as at least 0.1s), fails in a backend copy that reads the messages one
chat at a time (seven to fifteen times), on SQLite.

With 2000 chats of 20 messages and every stored long chat, the sidebar's chat list search and the
workspace search find exactly the chats holding a word of an early message, a word of a late
message or the long chats' term, link each result to the message holding it, find nothing for a
word no chat holds, and answer each first page within a second, as both search while a person
types. Discriminates: passes on dev 893584700 on SQLite and Postgres (about 0.25s a page); in a
backend copy, the workspace search reading only the chat's JSON copy turns it red (every chat
missed), and the chat list search reading every chat's messages before answering turns it red
(about 1.5s a page).

Regression open-webui/open-webui#34962: since dev df6be8c3a every open of a chat with no machine
selected read the whole conversation again, looking for a coding agent's machine to restore, so a
130 MB chat opened about 1.4 times slower than the same chat with a machine saved. With no machine
there is nothing to look up, so it now opens as fast, also when it was saved before Terminals were
renamed to Machines. Discriminates: fails on dev c56ba4e75 just before the fix (no machine opens
about 1.4 times slower than a machine on SQLite and 1.65 on Postgres, bound 1.2) and passes on dev
90116cd36 with the fix of PR #34963 merged (0.9 to 1.0).

Regression open-webui/open-webui#34670 and #37217: opening a chat previously loaded every message
a second time to estimate context usage. PR #34671 skipped that read while compaction was off, and
commit 965e000707 (#37217) reused the messages already loaded for the response so opening a 130 MB
chat with compaction on opens as fast as with it off while still reporting context usage when on
and omitting it when off. Discriminates: fails on dev 965e000707~1 just before #37217 (compaction
on opens about 1.28 times slower than off on SQLite, bound 1.15) and passes on dev 965e000707 and
cbfec02ec0 (about 1.00 to 1.04 times).
"""

from __future__ import annotations

import json
import statistics
import time
import uuid

import httpx
import pytest

from harness.actors import create_user
from harness.fat_chats import FAT_CHATS

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

MANY_CHATS = 1500
# a step may take this many times as long for many chats as for one chat of the same messages
SLOWER_AT_MOST = 3.5
FLOOR_SECONDS = 0.1
# a server pause or a busy runner only ever adds time, so each step counts its fastest run
STEP_RUNS = 5
# the admin's export holds every chat on the instance, so the timing gets an instance of its own
TIMING_ENV = {"REGRESSION_THROWAWAY_INSTANCE": "many-chats-timing"}

SEARCH_CHATS = 2000
SEARCH_TURNS = 10
# both searches answer as a person types, so each page has to come back well within a second
SEARCH_SECONDS = 1.0
LAST_PAGE = 200

MACHINE_ID = "workshop-terminal"
OPENS_TIMED = 7
# about 1.4 on dev before the fix of #34962 and 0.9 to 1.0 with it
NO_MACHINE_TO_MACHINE_BOUND = 1.2
CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
# about 1.28 to 1.4 before #37217 (second DB read with compaction on) and about 1.0 with it
ON_TO_OFF_RATIO_BOUND = 1.15


@pytest.fixture
def owner(make_user):
    return make_user()


@pytest.fixture
def client(owner):
    with owner.client() as owner_client:
        yield owner_client


def create_folder(client: httpx.Client, parent_id: str | None = None) -> str:
    form = {"name": f"Folder {uuid.uuid4().hex[:6]}", "parent_id": parent_id}
    created = client.post("/api/v1/folders/", json=form)
    assert created.status_code == 200, created.text
    return created.json()["id"]


def sidebar_ids(client: httpx.Client) -> set[str]:
    listed = client.get("/api/v1/chats/", params={"include_folders": True, "include_pinned": True})
    assert listed.status_code == 200, listed.text
    return {chat["id"] for chat in listed.json()}


def conversation(title: str, turns: int, folder_id: str | None) -> dict:
    """A chat of `turns` questions and answers, one after the other, as an import form."""
    messages, parent_id = {}, None
    for index in range(2 * turns):
        message_id = str(uuid.uuid4())
        role = ("user", "assistant")[index % 2]
        messages[message_id] = {
            "id": message_id,
            "parentId": parent_id,
            "childrenIds": [],
            "role": role,
            "content": f"{title}, {role} message {index}: a few words of text",
            "timestamp": 1_700_000_000 + index,
        }
        if parent_id:
            messages[parent_id]["childrenIds"].append(message_id)
        parent_id = message_id
    history = {"messages": messages, "currentId": parent_id}
    return {"chat": {"title": title, "history": history}, "folder_id": folder_id}


def import_conversations(client: httpx.Client, count: int, turns: int, folder_id: str) -> set[str]:
    chat_ids = set()
    for start in range(0, count, 100):
        forms = [
            conversation(f"Chat {index}", turns, folder_id)
            for index in range(start, min(count, start + 100))
        ]
        imported = client.post("/api/v1/chats/import", json={"chats": forms})
        assert imported.status_code == 200, imported.text
        chat_ids |= {chat["id"] for chat in imported.json()}
    return chat_ids


def timed(step) -> tuple[float, object]:
    """The median time of three runs of `step`, and what its last run returned."""
    took = []
    for _ in range(3):
        started = time.perf_counter()
        result = step()
        took.append(time.perf_counter() - started)
    return statistics.median(took), result


def fastest(step) -> tuple[float, object]:
    """The fastest of `STEP_RUNS` runs of `step`, and what its last run returned."""
    took = []
    for _ in range(STEP_RUNS):
        started = time.perf_counter()
        result = step()
        took.append(time.perf_counter() - started)
    return min(took), result


def message_counts(chats: list[dict]) -> dict[str, int]:
    return {chat["id"]: len(chat["chat"]["history"]["messages"]) for chat in chats}


def export_all_message_counts(client: httpx.Client) -> dict[str, int]:
    """Every chat returned by export all, mapped to its message count."""
    exported = client.get("/api/v1/chats/all")
    assert exported.status_code == 200, exported.text[:500]
    return message_counts([json.loads(line) for line in exported.text.splitlines() if line])


def walk_the_chat_list(client: httpx.Client, folder_id: str) -> dict[str, tuple[float, dict]]:
    """Each batched bulk step a person takes on their chats, timed, with the chats it returned."""

    def folder_chats():
        listed = client.get(f"/api/v1/chats/folder/{folder_id}")
        assert listed.status_code == 200, listed.text[:500]
        return message_counts(listed.json())

    steps = {"the folder's chats": fastest(folder_chats)}
    archive_list, unarchive = [], []
    for _ in range(STEP_RUNS):
        assert client.post("/api/v1/chats/archive/all").is_success
        started = time.perf_counter()
        archived = client.get("/api/v1/chats/all/archived")
        archive_list.append(time.perf_counter() - started)
        started = time.perf_counter()
        restored = client.post("/api/v1/chats/unarchive/all")
        unarchive.append(time.perf_counter() - started)
        assert archived.status_code == 200, archived.text[:500]
        assert restored.status_code == 200 and restored.json() is True, restored.text
    steps["the archive"] = (min(archive_list), message_counts(archived.json()))
    steps["unarchive all"] = (min(unarchive), None)
    return steps


@pytest.mark.slow
def test_many_chats_list_about_as_fast_as_one_chat_of_the_same_messages(instance_with):
    timing = instance_with(TIMING_ENV)
    one, many = create_user(timing), create_user(timing)

    def admin_export():
        exported = admin_client.get("/api/v1/chats/all/db")
        assert exported.status_code == 200, exported.text[:500]
        return message_counts(exported.json())

    with timing.client() as admin_client:
        before, _ = fastest(admin_export)
        with one.client() as client:
            one_folder = create_folder(client)
            one_ids = import_conversations(client, 1, MANY_CHATS, one_folder)
        with_one, _ = fastest(admin_export)
        with many.client() as client:
            many_folder = create_folder(client)
            many_ids = import_conversations(client, MANY_CHATS, 1, many_folder)
        with_many, everything = fastest(admin_export)

    with one.client() as client:
        # export all intentionally streams one chat at a time to cap memory (209ffacbf, #35540)
        one_export = export_all_message_counts(client)
        one_steps = walk_the_chat_list(client, one_folder)
        assert sidebar_ids(client) == one_ids
    with many.client() as client:
        many_export = export_all_message_counts(client)
        many_steps = walk_the_chat_list(client, many_folder)
        assert sidebar_ids(client) == many_ids

    expected_one = {chat_id: 2 * MANY_CHATS for chat_id in one_ids}
    expected_many = {chat_id: 2 for chat_id in many_ids}
    assert one_export == expected_one, "export all lost chats or messages for the single chat"
    assert many_export == expected_many, "export all lost chats or messages for the many chats"
    for step, (_, chats) in one_steps.items():
        assert chats is None or chats == expected_one, f"{step} lost chats or messages"
    for step, (_, chats) in many_steps.items():
        assert chats is None or chats == expected_many, f"{step} lost chats or messages"
    assert {chat_id: everything.get(chat_id) for chat_id in one_ids | many_ids} == {
        **expected_one,
        **expected_many,
    }
    one_steps["the admin's database export"] = (with_one - before, None)
    many_steps["the admin's database export"] = (with_many - with_one, None)
    slow = {
        step: f"{many_steps[step][0]:.2f}s against {seconds:.2f}s"
        for step, (seconds, _) in one_steps.items()
        if many_steps[step][0] > SLOWER_AT_MOST * max(seconds, FLOOR_SECONDS)
    }
    assert not slow, (
        f"with {MANY_CHATS} short chats these steps took far longer than with one chat holding "
        f"the same messages: {slow}"
    )


def worded_conversations(count: int, early: str, late: str) -> tuple[list[dict], dict]:
    """Import forms of `count` chats, every 25th with `early` in its first message and every
    50th, offset by 7, with `late` in its last; and by word, each chat's title and message."""
    forms, holders = [], {early: {}, late: {}}
    for index in range(count):
        form = conversation(f"Searched {index}", SEARCH_TURNS, None)
        history = form["chat"]["history"]
        messages = history["messages"]
        first = next(message for message in messages.values() if message["parentId"] is None)
        last = messages[history["currentId"]]
        placed = ((early, first, index % 25 == 0), (late, last, index % 50 == 7))
        for word, message, holds in placed:
            if holds:
                message["content"] += f" about {word}"
                holders[word][form["chat"]["title"]] = message["id"]
        forms.append(form)
    return forms, holders


def import_forms(client: httpx.Client, forms: list[dict]) -> dict[str, str]:
    """Chat id by title."""
    ids = {}
    for start in range(0, len(forms), 100):
        imported = client.post("/api/v1/chats/import", json={"chats": forms[start : start + 100]})
        assert imported.status_code == 200, imported.text[:500]
        ids |= {chat["title"]: chat["id"] for chat in imported.json()}
    return ids


def chat_list_search(client: httpx.Client, word: str) -> tuple[float, list[dict]]:
    """The sidebar's search: how long its first page takes, and every chat of all its pages."""

    def page(number: int) -> list[dict]:
        found = client.get("/api/v1/chats/search", params={"text": word, "page": number})
        assert found.status_code == 200, found.text[:500]
        return found.json()

    seconds, first = timed(lambda: page(1))
    chats, number, current = list(first), 1, first
    while current and number < LAST_PAGE:
        number += 1
        current = page(number)
        chats += current
    return seconds, chats


def workspace_search(client: httpx.Client, word: str) -> tuple[float, list[dict]]:
    """The search dialog: how long its first page takes, and every result of all its pages."""

    def page(number: int) -> dict:
        found = client.get("/api/v1/search", params={"q": word, "page": number})
        assert found.status_code == 200, found.text[:500]
        return found.json()

    seconds, first = timed(lambda: page(1))
    items, number, current = list(first["items"]), 1, first
    while current["has_more"] and number < LAST_PAGE:
        number += 1
        current = page(number)
        items += current["items"]
    return seconds, items


def wrong_results(word: str, expected: dict[str, str | None], chats: list, items: list) -> list:
    """What each search got wrong for `word`, given the message of each chat that holds it."""
    wrong = []
    chat_ids = [chat["id"] for chat in chats]
    if sorted(chat_ids) != sorted(expected):
        missing, extra = set(expected) - set(chat_ids), set(chat_ids) - set(expected)
        wrong.append(f"the chat list search for {word!r} missed {missing}, added {extra}")
    found = {item["id"].removeprefix("chat:"): item for item in items}
    if len(found) != len(items) or set(found) != set(expected):
        missing, extra = set(expected) - set(found), set(found) - set(expected)
        wrong.append(f"the workspace search for {word!r} missed {missing}, added {extra}")
    for chat_id, message_id in expected.items():
        item = found.get(chat_id)
        if item is None:
            continue
        if word not in item["snippet"].lower():
            wrong.append(f"{word!r} in chat {chat_id} showed the excerpt {item['snippet'][:80]!r}")
        if message_id and item["url"] != f"/c/{chat_id}?message={message_id}":
            wrong.append(f"{word!r} in chat {chat_id} linked to {item['url']}, not its message")
    return wrong


@pytest.mark.journey
@pytest.mark.slow
def test_both_searches_find_words_in_many_long_chats_quickly(make_user, fat_chat):
    """The sidebar and the search dialog find a word of an early message, one of a late message
    and nothing for a word no chat holds, among 2000 chats of 20 messages and every stored long
    chat, each first page well within a second."""
    owner, tag = make_user(), uuid.uuid4().hex[:8]
    early, late, nowhere = f"bryony{tag}", f"sedgeling{tag}", f"nowhere{tag}"
    fats = [fat_chat(owner, name) for name in FAT_CHATS]
    forms, holders = worded_conversations(SEARCH_CHATS, early, late)
    with owner.client() as client:
        ids = import_forms(client, forms)
        assert len(ids) == SEARCH_CHATS
        # the stored long chats hold their term in one early message only
        fat_term = fats[0].manifest["search_term"]
        expected = {
            early: {ids[title]: message for title, message in holders[early].items()},
            late: {ids[title]: message for title, message in holders[late].items()},
            fat_term: {fat.chat_id: None for fat in fats},
            nowhere: {},
        }
        assert all(fat.manifest["search_term"] == fat_term for fat in fats)
        timings, wrong = {}, []
        for word, holding in expected.items():
            list_seconds, chats = chat_list_search(client, word)
            dialog_seconds, items = workspace_search(client, word)
            timings[f"the chat list search for {word!r}"] = list_seconds
            timings[f"the workspace search for {word!r}"] = dialog_seconds
            wrong += wrong_results(word, holding, chats, items)

    assert wrong == [], "\n".join(wrong)
    slow = [where for where, seconds in timings.items() if seconds > SEARCH_SECONDS]
    assert not slow, (
        f"among {SEARCH_CHATS} chats of {2 * SEARCH_TURNS} messages and the stored long chats, "
        f"{slow} took longer than {SEARCH_SECONDS}s for their first page; every first page took "
        f"{ {where: round(seconds, 2) for where, seconds in timings.items()} }"
    )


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


def test_a_130_mb_chat_with_compaction_on_opens_as_fast_as_with_it_off(
    admin, make_user, fat_chat, preserve
):
    """open-webui/open-webui#34670 and open-webui/open-webui#37217."""
    preserve(CHAT_CONFIG)
    owner = make_user()
    large = fat_chat(owner, "fat-130mb")
    opens: dict[bool, list[tuple[float, dict | None]]] = {True: [], False: []}
    with admin.client() as admin_client, owner.client() as client:
        current_resp = admin_client.get(CHAT_CONFIG[0])
        current_resp.raise_for_status()
        base_config = current_resp.json()
        for _ in range(OPENS_TIMED):
            for enabled in (True, False):
                updated = admin_client.post(
                    CHAT_CONFIG[1],
                    json={
                        **base_config,
                        "ENABLE_CONTEXT_COMPACTION": enabled,
                        "CONTEXT_COMPACTION_THRESHOLD": 50,
                        "CONTEXT_COMPACTION_RETENTION_PERCENTAGE": 25,
                    },
                )
                assert updated.status_code == 200, updated.text
                started = time.perf_counter()
                opened = client.get(
                    f"/api/v1/chats/{large.chat_id}", headers={"Accept-Encoding": "identity"}
                )
                seconds = time.perf_counter() - started
                assert opened.status_code == 200, opened.text[:300]
                opens[enabled].append((seconds, opened.json()["context_usage"]))
    fastest = {enabled: min(timed, key=lambda pair: pair[0]) for enabled, timed in opens.items()}
    (on_seconds, usage_when_on), (off_seconds, usage_when_off) = fastest[True], fastest[False]

    assert usage_when_on and usage_when_on["tokens"] > 0, (
        f"with compaction on the chat reported no context usage: {usage_when_on}"
    )
    assert usage_when_off is None, f"with compaction off the chat reported {usage_when_off}"
    assert on_seconds / off_seconds < ON_TO_OFF_RATIO_BOUND, (
        f"the 130 MB chat opened in {on_seconds:.3f} s with compaction on and {off_seconds:.3f} s "
        f"with it off. Computing context usage should reuse the loaded messages without reading "
        f"the chat again"
    )
