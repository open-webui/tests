"""Journey: real browser flows, reloads, side chats, branches and UI changes keep the prefix.

The Prompt Caching docs page promises that on its cache-optimal setup Open WebUI keeps the start
of every provider request byte-identical and only appends new turns at the end. These browser
journeys exercise multi-turn user flows beyond the baseline prompt caching suite: switching to
another chat in the sidebar and back plus rating a reply and reloading mid-chat, opening and
using a `/side` chat alongside a main chat that already ran tool calls and reloading, opening,
editing and closing a note in split screen beside a saved chat (and beside a new chat whose
first turn attached it, including renaming the note), switching folders in the new-chat
composer's Folder menu before turn 1 for a folder with its own system prompt and knowledge,
continuing both a reasoning reply and a tool-assisted reply, switching between regenerated
sibling branches (one with a tool call) across reloads, running background tasks (title, tags
and follow-up generation) while flipping UI-only settings (Widescreen Mode and Chat direction)
mid-chat, chatting in a temporary chat with tool calls and reasoning, and stopping a streaming
reply mid-stream before reloading and cloning the chat. Every provider request in each chat is
checked byte for byte.

Discriminates: passes on dev 6d6b9a4720; in a backend copy with a per-request timestamp appended
to the system prompt in `apply_system_prompt_to_body`, all ten tests fail in `messages[0] (system)`.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.chat_history import seed_chat
from harness.inflight import wait_until_no_reply_runs
from harness.prompt_caching import (
    assert_append_only,
    cache_optimal_model,
    prefix_break,
    turn_off_memory_system_context,
)
from harness.workspace_search import create_note
from utils.cached_chat import ask, calling, chat_requests
from utils.chat_surface import (
    ask_aside,
    close_sidebar,
    main_chat,
    open_sidebar,
    side_chat_titled,
    side_tab_name,
)
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    conversation,
    expect_reply,
    last_reply,
    last_reply_thumb,
    send,
    split_screen,
    stop_button,
    turn_temporary,
)
from utils.notes_page import note_row
from utils.page_tabs import home_chat_tab, page_tab
from utils.sidebar_chats import chat_menu, chat_row
from utils.user_menu import open_settings
from utils.user_settings import PREFERENCES_TAB

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TITLE_TASK = "Generate a concise title"
TAGS_TASK = '"tags": ['
FOLLOW_UP_TASK = '"follow_ups"'
OTHER_CHAT = [
    {"role": "user", "content": "Where is the lighthouse?"},
    {"role": "assistant", "content": "On the headland north of pier 7."},
]


@pytest.fixture
def cached_setup(admin, preserve):
    """The page's setup: its model, and the memory system context switched off."""
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    with cache_optimal_model(admin) as model:
        yield model


@pytest.fixture
def side_chat_enabled(admin, preserve):
    """Enable the default side-chat permission for this test and restore it afterwards."""
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["chat"]["side_chat"] = True
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text


@pytest.fixture
def background_tasks_on(admin, preserve):
    """Switch title, tags and follow-up generation on for this test and restore afterwards."""
    preserve("tasks")
    with admin.client() as client:
        current = client.get("/api/v1/system_model/config").json()
        saved = client.post(
            "/api/v1/system_model/config/update",
            json={
                **current,
                "ENABLE_TITLE_GENERATION": True,
                "ENABLE_TAGS_GENERATION": True,
                "ENABLE_FOLLOW_UP_GENERATION": True,
            },
        )
    assert saved.status_code == 200, saved.text


def _wait_until(predicate, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.2)
    return bool(predicate())


def _chat_id_from_url(page: Page) -> str:
    expect(page).to_have_url(re.compile(r"/c/[^/?#]+$"), timeout=REPLY_TIMEOUT_MS)
    return page.url.rsplit("/", 1)[-1]


def _requests_holding(upstream, marker: str, *, excluding: str | None = None) -> list[dict]:
    """Streamed chat requests whose messages contain `marker` and not `excluding`."""
    matched = []
    for body in chat_requests(upstream):
        payload = json.dumps(body.get("messages", []), ensure_ascii=False)
        if marker not in payload:
            continue
        if excluding and excluding in payload:
            continue
        matched.append(body)
    return matched


def _beside_pill(page: Page, name: str) -> Locator:
    return main_chat(page).panel.locator("form").get_by_role("button").filter(has_text=name)


def _stored_note_markdown(actor, note_id: str) -> str:
    with actor.client() as client:
        note = client.get(f"/api/v1/notes/{note_id}")
        assert note.status_code == 200, note.text
        return str(((note.json().get("data") or {}).get("content") or {}).get("md") or "")


def _queue_background_tasks(
    upstream, *, title: str | None = None, tags: list[str], follow_ups: list[str]
) -> None:
    # queued ahead of the chat reply so a task quoting the question never steals a chat reply
    if title is not None:
        upstream.queue(reply.text(json.dumps({"title": title}), match=reply.answering(TITLE_TASK)))
    upstream.queue(
        reply.text(json.dumps({"tags": tags}), match=reply.answering(TAGS_TASK)),
        reply.text(json.dumps({"follow_ups": follow_ups}), match=reply.answering(FOLLOW_UP_TASK)),
    )


def test_switching_chats_and_reloading_mid_chat_only_appends(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    other_title = f"Lighthouse chat {uuid.uuid4().hex[:8]}"
    with person.client() as client:
        other_id, _ = seed_chat(client, OTHER_CHAT)
        renamed = client.post(f"/api/v1/chats/{other_id}", json={"chat": {"title": other_title}})
        assert renamed.status_code == 200, renamed.text

    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]
    turn_one = f"good morning from pier 7 ({tag})"
    ask(page, upstream, turn_one, reply.text("Morning, harbour is calm."))
    ask(
        page,
        upstream,
        f"when does the ferry leave? ({tag})",
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("At 06:40 from pier 7 (handbook.txt)."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)
    first_id = _chat_id_from_url(page)
    with person.client() as client:
        first_title = client.get(f"/api/v1/chats/{first_id}").json()["title"]

    # rating a reply stores feedback on the chat and should not touch the prompt prefix
    with page.expect_response(
        lambda response: (
            response.request.method == "POST" and "/evaluations/feedback" in response.url
        )
    ) as rated:
        last_reply_thumb(page, "Good Response").click()
    assert rated.value.ok, rated.value.status

    sidebar = open_sidebar(page)
    chat_row(sidebar, other_title).click()
    expect(page).to_have_url(re.compile(rf"/c/{re.escape(other_id)}$"), timeout=REPLY_TIMEOUT_MS)
    expect_reply(page, OTHER_CHAT[1]["content"])

    other_question = f"is the foghorn working? ({tag})"
    ask(page, upstream, other_question, reply.text("Yes, tested at dawn."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    sidebar = open_sidebar(page)
    chat_row(sidebar, first_title).click()
    expect(page).to_have_url(re.compile(rf"/c/{re.escape(first_id)}$"), timeout=REPLY_TIMEOUT_MS)
    expect_reply(page, "At 06:40 from pier 7 (handbook.txt).")
    close_sidebar(page)

    page.reload()
    expect_reply(page, "At 06:40 from pier 7 (handbook.txt).")
    ask(page, upstream, f"is that every day? ({tag})", reply.text("Every day, rain or shine."))

    first_requests = _requests_holding(upstream, turn_one)
    assert len(first_requests) == 4, (
        f"expected 4 provider requests for the first chat, got {len(first_requests)}"
    )
    assert_append_only(first_requests)


def test_opening_and_using_a_side_chat_keeps_both_prefixes_append_only(
    page_for, cached_setup, side_chat_enabled, make_user, upstream
):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]

    main_one = f"which pier does the ferry use? ({tag})"
    main_two = f"check the handbook for departure time ({tag})"
    main_three = f"any boarding checks? ({tag})"
    side_one = f"how long is the crossing? ({tag})"
    side_two = f"is there a cafe aboard? ({tag})"
    side_three = f"thanks for the side details ({tag})"

    ask(page, upstream, main_one, reply.text("Pier 7."))
    ask(
        page,
        upstream,
        main_two,
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("At 06:40 (handbook.txt)."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)
    main_id = _chat_id_from_url(page)

    upstream.queue(reply.text("About forty minutes.", match=reply.answering(side_one)))
    side = ask_aside(page, side_one)
    side.expect_reply("About forty minutes.")
    expect(side.stop_button).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    ask(side, upstream, side_two, reply.text("Yes, hot coffee on deck two."))
    expect(side.stop_button).to_be_hidden(timeout=REPLY_TIMEOUT_MS)
    side_title = side.title

    page.reload()
    tab = page.get_by_role("tab", name=side_tab_name(side_title))
    expect(tab).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    tab.click()
    side = side_chat_titled(page, side_title, beside=main_id)
    expect_reply(side, "Yes, hot coffee on deck two.")

    ask(side, upstream, side_three, reply.text("Happy to help."))
    expect(side.stop_button).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    main = main_chat(page)
    main.show()
    expect_reply(main, "At 06:40 (handbook.txt).")
    ask(main, upstream, main_three, reply.text("Tickets are checked at the gate."))

    main_requests = _requests_holding(upstream, main_one, excluding=side_one)
    side_requests = _requests_holding(upstream, side_one)
    assert len(main_requests) == 4, (
        f"expected 4 provider requests for the main chat, got {len(main_requests)}"
    )
    assert len(side_requests) == 3, (
        f"expected 3 provider requests for the side chat, got {len(side_requests)}"
    )
    assert main_one in json.dumps(side_requests[0]["messages"]), (
        "the /side chat did not carry the main chat's history"
    )
    assert_append_only(main_requests)
    assert_append_only(side_requests)


def test_opening_editing_and_closing_a_note_beside_a_saved_chat_only_appends(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    tag = uuid.uuid4().hex[:6]
    note_title = f"Harbour log {tag}"
    initial_text = "Morning swell is light."
    added_edit = f"Afternoon wind picking up {tag}."
    with person.client() as client:
        note_id = create_note(client, note_title, initial_text)

    page = page_for(person, path=f"/?models={cached_setup.id}")
    turn_one = f"good morning harbour office ({tag})"
    ask(page, upstream, turn_one, reply.text("Morning."))
    ask(page, upstream, f"when does the ferry leave? ({tag})", reply.text("At 06:40."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    sidebar = open_sidebar(page)
    sidebar.get_by_role("link", name="Library", exact=True).click()
    close_sidebar(page)
    expect(page_tab(page, "Notes").get_by_role("textbox", name="Search Notes")).to_be_visible(
        timeout=REPLY_TIMEOUT_MS
    )
    note_row(page, note_title).click()

    editor = page_tab(page, note_title).get_by_label("Write something...")
    expect(editor).to_contain_text(initial_text, timeout=REPLY_TIMEOUT_MS)
    split_screen(page)
    expect(editor).to_be_visible()
    expect(
        _beside_pill(page, note_title),
        "a note opened beside a saved chat appeared as a beside attachment pill",
    ).to_have_count(0)

    editor.click()
    page.keyboard.press("End")
    page.keyboard.insert_text(f" {added_edit}")
    expect(editor).to_contain_text(added_edit)
    assert _wait_until(lambda: added_edit in _stored_note_markdown(person, note_id)), (
        "the edited note never saved to the server"
    )

    ask(page, upstream, f"which pier is it? ({tag})", reply.text("Pier 7."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    page.get_by_role("button", name=f"Close {note_title}", exact=True).click()
    expect(page.get_by_role("tab", name=note_title, exact=True)).to_have_count(0)
    expect(chat_input(page)).to_be_visible()

    ask(page, upstream, f"thanks for the update ({tag})", reply.text("Safe travels."))

    requests = _requests_holding(upstream, turn_one)
    assert len(requests) == 4, f"expected 4 provider requests, got {len(requests)}"
    all_messages = json.dumps([request["messages"] for request in requests])
    assert '<file type="note"' not in all_messages, (
        "opening a note beside a saved chat attached it to the chat"
    )
    assert added_edit not in all_messages, (
        "editing a note beside a saved chat leaked its text into the chat"
    )
    assert_append_only(requests)


def test_editing_and_closing_a_note_attached_beside_a_new_chat_only_appends(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    tag = uuid.uuid4().hex[:6]
    note_title = f"Deck checklist {tag}"
    initial_text = "Check lifejackets before sailing."
    later_edit = f"Verify bilge pump {tag}."
    with person.client() as client:
        note_id = create_note(client, note_title, initial_text)

    page = page_for(person, path=f"/?models={cached_setup.id}")
    sidebar = open_sidebar(page)
    sidebar.get_by_role("link", name="Library", exact=True).click()
    close_sidebar(page)
    expect(page_tab(page, "Notes").get_by_role("textbox", name="Search Notes")).to_be_visible(
        timeout=REPLY_TIMEOUT_MS
    )
    note_row(page, note_title).click()
    editor = page_tab(page, note_title).get_by_label("Write something...")
    expect(editor).to_contain_text(initial_text, timeout=REPLY_TIMEOUT_MS)

    home_chat_tab(page).click()
    split_screen(page)
    expect(_beside_pill(page, note_title)).to_be_visible(timeout=REPLY_TIMEOUT_MS)

    turn_one = f"read my checklist ({tag})"
    ask(
        page,
        upstream,
        turn_one,
        calling("manage_note", {"method": "view", "note_id": note_id}),
        reply.text("Lifejackets are listed."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)
    expect(_beside_pill(page, note_title)).to_have_count(0)

    note_panel = page_tab(page, note_title)
    renamed_title = f"Updated checklist {tag}"
    title_input = note_panel.get_by_role("textbox", name="Title")
    title_input.fill(renamed_title)

    editor = page_tab(page, renamed_title).get_by_label("Write something...")
    editor.click()
    page.keyboard.press("End")
    page.keyboard.insert_text(f" {later_edit}")
    expect(editor).to_contain_text(later_edit)
    assert _wait_until(lambda: later_edit in _stored_note_markdown(person, note_id)), (
        "the edited note never saved to the server"
    )
    with person.client() as client:
        assert _wait_until(
            lambda: client.get(f"/api/v1/notes/{note_id}").json().get("title") == renamed_title
        ), "the renamed note title never saved to the server"

    ask(page, upstream, f"anything else? ({tag})", reply.text("All clear."))
    page.get_by_role("button", name=f"Close {renamed_title}", exact=True).click()
    expect(page.get_by_role("tab", name=renamed_title, exact=True)).to_have_count(0)
    ask(page, upstream, f"thanks ({tag})", reply.text("Safe travels."))

    requests = _requests_holding(upstream, turn_one)
    assert len(requests) == 4, f"expected 4 provider requests, got {len(requests)}"
    assert f'<file type="note" id="{note_id}"' in str(requests[0]["messages"][1]["content"]), (
        f"turn 1 did not attach the beside note: {requests[0]['messages'][1]!r}"
    )
    assert_append_only(requests)


def test_picking_a_folder_from_the_composer_before_turn_1_only_appends(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    tag = uuid.uuid4().hex[:6]
    decoy_name = f"Shipyard {tag}"
    decoy_prompt = "Answer as the shipyard foreman."
    folder_name = f"Harbour {tag}"
    folder_prompt = "Answer as the harbour master."
    with person.client() as client:
        decoy = client.post(
            "/api/v1/folders/",
            json={"name": decoy_name, "data": {"system_prompt": decoy_prompt}},
        )
        assert decoy.status_code == 200, decoy.text
        created = client.post(
            "/api/v1/folders/",
            json={
                "name": folder_name,
                "data": {
                    "system_prompt": folder_prompt,
                    "files": [
                        {
                            "type": "collection",
                            "id": cached_setup.knowledge_id,
                            "name": "Handbook",
                        }
                    ],
                },
            },
        )
        assert created.status_code == 200, created.text
    folder_id = created.json()["id"]

    page = page_for(person, path=f"/?models={cached_setup.id}")
    page.get_by_role("button", name="Choose a folder", exact=True).click()
    dialog = page.get_by_role("dialog", name="Folder", exact=True)
    expect(dialog).to_be_visible()
    dialog.get_by_role("button", name=decoy_name, exact=True).click()
    expect(page.get_by_role("button", name=f"Folder: {decoy_name}", exact=True)).to_be_visible()

    # switch to the intended folder before turn 1
    page.get_by_role("button", name=f"Folder: {decoy_name}", exact=True).click()
    dialog = page.get_by_role("dialog", name="Folder", exact=True)
    expect(dialog).to_be_visible()
    dialog.get_by_role("button", name=folder_name, exact=True).click()
    expect(page.get_by_role("button", name=f"Folder: {folder_name}", exact=True)).to_be_visible()

    turn_one = f"good morning ({tag})"
    ask(page, upstream, turn_one, reply.text("Good morning from the harbour master."))
    ask(
        page,
        upstream,
        f"when does the ferry leave? ({tag})",
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("At 06:40 (handbook.txt)."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    chat_id = _chat_id_from_url(page)
    with person.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}").json()
    assert stored.get("folder_id") == folder_id, (
        f"expected the chat to be saved in folder {folder_id}, got {stored.get('folder_id')!r}"
    )

    page.reload()
    expect_reply(page, "At 06:40 (handbook.txt).")
    ask(page, upstream, f"thanks ({tag})", reply.text("Fair winds."))

    requests = _requests_holding(upstream, turn_one)
    assert len(requests) == 4, f"expected 4 provider requests, got {len(requests)}"
    system_text = str(requests[0]["messages"][0]["content"])
    assert folder_prompt in system_text, (
        f"the folder system prompt was missing on turn 1: {system_text!r}"
    )
    assert decoy_prompt not in system_text, (
        f"the previously unselected folder prompt leaked into turn 1: {system_text!r}"
    )
    assert_append_only(requests)


def test_continue_response_keeps_the_prefix_and_later_turns_only_append(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]

    turn_one = f"tell me the ferry timetable ({tag})"
    ask(
        page,
        upstream,
        turn_one,
        reply.text("The ferry leaves pier 7", reasoning="checking timetable"),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    upstream.queue(reply.text(" at 06:40 daily.", match=reply.answering(turn_one)))
    last_reply(page).hover()
    conversation(page).get_by_role("button", name="Continue Response", exact=True).click()
    expect_reply(page, "The ferry leaves pier 7 at 06:40 daily.")
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    turn_two = f"check the handbook for details ({tag})"
    ask(
        page,
        upstream,
        turn_two,
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("According to the handbook, the ferry"),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    upstream.queue(reply.text(" runs every morning.", match=reply.answering(turn_two)))
    last_reply(page).hover()
    conversation(page).get_by_role("button", name="Continue Response", exact=True).click()
    expect_reply(page, "According to the handbook, the ferry runs every morning.")
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    page.reload()
    expect_reply(page, "According to the handbook, the ferry runs every morning.")
    ask(page, upstream, f"thanks ({tag})", reply.text("Safe travels."))

    requests = _requests_holding(upstream, turn_one)
    # 0: turn 1, 1: continue turn 1, 2: turn 2 tool call, 3: turn 2 answer,
    # 4: continue turn 2 (after tool call), 5: turn 3 after reload
    assert len(requests) == 6, f"expected 6 provider requests, got {len(requests)}"
    assert (requests[1]["messages"][-1]["role"], requests[1]["messages"][-1]["content"]) == (
        "assistant",
        "The ferry leaves pier 7",
    ), requests[1]["messages"][-1]
    # Continue Response on a plain reply appends the partial reply to turn 1's exact prefix
    assert_append_only([requests[0], requests[1]])
    # Continue Response on a tool-assisted reply keeps turn 2's prefix including the tool round
    assert_append_only([requests[0], requests[2], requests[3], requests[4]])
    # After both continuations settle and the page reloads, turn 3 keeps every prior message steady
    assert_append_only([requests[0], requests[2], requests[3], requests[5]])


def test_switching_between_regenerated_branches_keeps_each_branch_prefix(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]

    turn_one = f"good morning ({tag})"
    turn_two = f"which boat runs today? ({tag})"
    branch_two_q3 = f"how fast is the catamaran? ({tag})"
    branch_two_q4 = f"does the catamaran take bikes? ({tag})"
    branch_one_q3 = f"how many decks has the steam ferry? ({tag})"
    branch_one_q4 = f"does the steam ferry take bikes? ({tag})"

    ask(page, upstream, turn_one, reply.text("Morning."))
    ask(
        page,
        upstream,
        turn_two,
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("The steam ferry runs today (handbook.txt)."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    upstream.queue(reply.text("The catamaran runs today.", match=reply.answering(turn_two)))
    last_reply(page).hover()
    conversation(page).get_by_role("button", name="Regenerate").last.click()
    page.get_by_text("Try Again").click()
    expect_reply(page, "The catamaran runs today.")
    expect(conversation(page).get_by_text("2/2")).to_be_visible()
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    ask(page, upstream, branch_two_q3, reply.text("Twenty-five knots."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    conversation(page).get_by_role("button", name="Previous message", exact=True).click()
    expect(conversation(page).get_by_text("1/2")).to_be_visible()
    expect_reply(page, "The steam ferry runs today (handbook.txt).")
    expect(conversation(page).get_by_text("Twenty-five knots.")).to_be_hidden()

    ask(page, upstream, branch_one_q3, reply.text("Two passenger decks."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    page.reload()
    expect(conversation(page).get_by_text("1/2")).to_be_visible()
    expect_reply(page, "Two passenger decks.")

    ask(page, upstream, branch_one_q4, reply.text("Yes, on the lower deck."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    conversation(page).get_by_role("button", name="Next message", exact=True).click()
    expect(conversation(page).get_by_text("2/2")).to_be_visible()
    expect_reply(page, "Twenty-five knots.")
    expect(conversation(page).get_by_text("Two passenger decks.")).to_be_hidden()

    ask(page, upstream, branch_two_q4, reply.text("Yes, six bike racks aft."))

    requests = _requests_holding(upstream, turn_one)
    # 0: t1, 1: t2_v1 tool call, 2: t2_v1 answer, 3: t2_v2, 4: t3_b2,
    # 5: t3_b1 (after reload on branch 1), 6: t4_b1, 7: t4_b2
    assert len(requests) == 8, f"expected 8 provider requests, got {len(requests)}"
    t1, t2_v1_call, t2_v1_ans, t2_v2, t3_b2, t3_b1, t4_b1, t4_b2 = requests

    # Both regenerated attempts ask the provider with the exact same wire prefix up to turn 2
    assert prefix_break(t2_v1_call, t2_v2) is None, prefix_break(t2_v1_call, t2_v2)
    assert prefix_break(t2_v2, t2_v1_call) is None, prefix_break(t2_v2, t2_v1_call)

    assert "The catamaran runs today." not in json.dumps(t4_b1["messages"])
    assert "The steam ferry runs today" not in json.dumps(t4_b2["messages"])
    assert_append_only([t1, t2_v1_call, t2_v1_ans, t3_b1, t4_b1])
    assert_append_only([t1, t2_v2, t3_b2, t4_b2])


def test_background_tasks_and_ui_only_settings_do_not_mutate_the_prefix(
    page_for, cached_setup, background_tasks_on, make_user, upstream
):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]

    generated_title = f"Harbour Ferry {tag}"
    follow_up = "Does it run on Sunday?"
    turn_one = f"when does the harbour ferry leave? ({tag})"

    _queue_background_tasks(
        upstream, title=generated_title, tags=["Ferries", "Harbour"], follow_ups=[follow_up]
    )
    ask(page, upstream, turn_one, reply.text("At 06:40 daily."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    chat_id = _chat_id_from_url(page)
    expect(conversation(page).get_by_role("button", name=f"Follow up: {follow_up}")).to_be_visible(
        timeout=REPLY_TIMEOUT_MS
    )
    with person.client() as client:
        assert _wait_until(
            lambda: client.get(f"/api/v1/chats/{chat_id}").json().get("title") == generated_title
        ), "title generation never updated the chat title"
        assert _wait_until(lambda: len(client.get(f"/api/v1/chats/{chat_id}/tags").json()) >= 2), (
            "tags generation never filed tags on the chat"
        )

    open_settings(page)
    page.get_by_role("tab", name=PREFERENCES_TAB).click()
    widescreen = page.get_by_role("switch", name="Widescreen Mode")
    expect(widescreen).to_have_attribute("aria-checked", "false")
    with page.expect_response(lambda response: "/user/settings/update" in response.url):
        widescreen.click()
    expect(widescreen).to_have_attribute("aria-checked", "true")

    direction = page.get_by_role("button", name="Chat direction")
    for _ in range(3):
        if "RTL" in direction.inner_text():
            break
        direction.click()
    expect(direction).to_contain_text("RTL")
    page.get_by_role("dialog").get_by_role("button", name="Back", exact=True).click()
    expect(page.get_by_role("dialog")).to_be_hidden()

    _queue_background_tasks(
        upstream, tags=["Ferries", "Timetable"], follow_ups=["Which pier does it use?"]
    )
    ask(page, upstream, f"and on public holidays? ({tag})", reply.text("Same 06:40 schedule."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    page.reload()
    expect_reply(page, "Same 06:40 schedule.")

    _queue_background_tasks(
        upstream, tags=["Ferries", "Pier 7"], follow_ups=["Can I bring a bicycle?"]
    )
    ask(page, upstream, f"thanks ({tag})", reply.text("Safe travels."))

    requests = _requests_holding(upstream, turn_one)
    assert len(requests) == 3, f"expected 3 streaming chat requests, got {len(requests)}"
    assert_append_only(requests)


def test_temporary_chat_with_tool_calls_and_reasoning_only_appends(
    page_for, cached_setup, make_user, upstream
):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    turn_temporary(page)
    tag = uuid.uuid4().hex[:6]

    turn_one = f"good morning temporary harbour ({tag})"
    ask(page, upstream, turn_one, reply.text("Morning.", reasoning="checking harbour status"))
    ask(
        page,
        upstream,
        f"when does the ferry leave? ({tag})",
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("At 06:40 (handbook.txt).", reasoning="handbook says 06:40"),
    )
    ask(
        page,
        upstream,
        f"what time is it now? ({tag})",
        calling("get_current_timestamp", {}),
        reply.text("Just past six."),
    )
    ask(page, upstream, f"thanks ({tag})", reply.text("Safe travels."))

    requests = _requests_holding(upstream, turn_one)
    assert len(requests) == 6, f"expected 6 provider requests, got {len(requests)}"
    assert_append_only(requests)


def test_stopped_reply_and_cloned_chat_keep_the_prefix(page_for, cached_setup, make_user, upstream):
    person = make_user()
    page = page_for(person, path=f"/?models={cached_setup.id}")
    tag = uuid.uuid4().hex[:6]

    turn_one = f"describe the harbour approach ({tag})"
    release = threading.Event()
    pieces = ["Keep the ", "red buoy ", "to port ", "and slow ", "near pier 7."]
    upstream.queue(reply.text(pieces, hold=release, hold_after=3, match=reply.answering(turn_one)))
    try:
        send(page, turn_one)
        expect_reply(page, "red buoy")
        stop_button(page).click()
        expect(stop_button(page)).to_have_count(0)
    finally:
        release.set()

    original_id = _chat_id_from_url(page)
    with person.client() as client:
        wait_until_no_reply_runs(client, original_id)
        original_title = client.get(f"/api/v1/chats/{original_id}").json()["title"]

    ask(
        page,
        upstream,
        f"confirm the ferry time ({tag})",
        calling("query_knowledge_files", {"query": "ferry"}),
        reply.text("At 06:40 (handbook.txt)."),
    )
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    page.reload()
    expect_reply(page, "At 06:40 (handbook.txt).")
    ask(page, upstream, f"any speed limit? ({tag})", reply.text("Five knots inside the basin."))
    expect(stop_button(page)).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    # clone the chat from the sidebar menu and keep chatting in the cloned copy
    sidebar = open_sidebar(page)
    chat_menu(sidebar, original_title).get_by_role("menuitem", name="Clone").click()
    clone_title = f"Clone of {original_title}"
    expect(chat_row(sidebar, clone_title)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(page).not_to_have_url(re.compile(rf"/c/{re.escape(original_id)}$"))
    close_sidebar(page)
    expect_reply(page, "Five knots inside the basin.")

    ask(page, upstream, f"thanks in the clone ({tag})", reply.text("Safe mooring."))
    ask(page, upstream, f"one last check ({tag})", reply.text("All clear."))

    requests = _requests_holding(upstream, turn_one)
    # 0: stopped turn 1, 1: turn 2 tool call, 2: turn 2 answer,
    # 3: turn 3 after reload, 4: turn 4 in clone, 5: turn 5 in clone
    assert len(requests) == 6, f"expected 6 provider requests, got {len(requests)}"
    assert_append_only(requests)
