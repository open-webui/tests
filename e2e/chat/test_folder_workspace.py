"""Journey: a folder page's statuses, board, tags, filter and search, as a person uses them.

Since 06491f013 a folder's page lists its chats with a status control and tags on every row. A
person adds a status in the Statuses dialog, reached from a chat's status menu, and picks it for
the chat from the same menu; the pick is stored and shown after a reload. Under Display options
the page switches to a board with a column per status, kept after a reload, and a card dragged to
another column takes that column's status. A tag typed into a chat's tag control is stored on the
chat, and the Filter menu's Tags entry then narrows the list to the chats carrying it; the folder
search narrows the list to chats whose title or messages match. A member who may only read the
shared folder sees the owner's chats with neither a status menu nor a tag control. Since 6a0223a88
a new folder has no statuses, and its Statuses dialog suggests five ready-made ones (Backlog, To
do, In progress, Waiting, Done); a picked one is saved as the folder's own. Since 871159e7d the
dialog also saves where "No status" sits, as a nameless `{"id": "none"}` entry among them.
Since 6378f94a6 the
page's section switch shows the folder's automations: a member who may write pauses one with its
Active switch, which a reading member finds disabled, and a chat an automation made carries the
"Made by an automation" mark.

Since 4d189c2a9 (0.13.4) the section switch also shows the folder's Knowledge: a knowledge base
and a note picked under Add knowledge, a file uploaded from the picker and one dropped on the
section are listed, stored on the folder, still there after a reload and handed to the model in a
new chat started on the folder page. A file opens in a tab with its text, a knowledge base with its
files and a note as its own tab beside the folder. An item removed there is gone after a reload
and no longer reaches the folder's chats, and a reading member sees the list without the Add or
Remove buttons. Chats, which the 0.13.4 changelog also names, cannot be folder knowledge: the docs
list only knowledge bases, notes and files, and the folder refuses any other entry.

Since dev ccc46ec0c the section switch is a row of tabs and the page opens on Overview, so each
test opens the Chats, Automations or Knowledge tab the way a person does, and the chat search is a
box on the Chats tab.

0.13.4 coverage of the board, the badge, tag colours and folder automations: on a board with
statuses as columns and tags as rows each card sits in its status column and in its tag's lane (an
untagged one under Untagged), a card dragged to another column takes that status and keeps its
tags, and the arrangement is kept after a reload. With activity as columns a chat waiting for a
tool approval sits under Waiting for approval, an unread one under Unread and a read one under
Read, and the folder's badge in the sidebar counts the unread chat and the waiting one. The chat
menu archives a chat from its list row, and archives and renames one from its board card. A tag
made with Create in the Tags submenu of the chat actions menu and given a colour there shows that
colour on every chat of the folder carrying it. A member who may write to a shared folder creates
an automation with New automation on the folder's page, which lands in the folder and lists there
for the owner too, and runs the owner's automation from the page the section opens; a reading
member sees that run on the same page, without Run now.

The board card menu test is red on dev f80a4f782 and on v0.13.4: board cards have no chat menu,
though the 0.13.4 changelog and the docs give every chat on the board the sidebar's menu (board
added without it in 06491f013; open-webui/open-webui#35045). It passes on the build of the fix
branch fix-board-card-chat-menu (9f7f6d34a, 5 of 5).

Discriminates: journey, no fix. All pass on the dev 941bf3674 build. With the dev build on a
backend copy of it whose status route stores nothing the status pick and board drag tests go red,
whose tag filter is ignored the tag test goes red, whose folder search matches nothing the search
test goes red and whose chats all read as editable the reading member test goes red. The tests
added for 6378f94a6 pass on the dev 485103cde build; with that build on backend copies of it, the
manage check falling back to the creator alone turns the pause test red (the toggle answers 404),
and the chat meta no longer carrying the automation the mark test. The suggestions test passes on
the dev c82ceaf1f build (5 of 5) and fails on the dev c82884453 build from before 6a0223a88 (the
status menu still offers the ready-made statuses). The Knowledge tests pass on the dev f80a4f782
build (5 of 5); with it on a backend copy whose chat requests carry no attached knowledge list the
adding and removing tests go red, whose note route finds no note the opening test, and whose
folders all read as writable the reading member test.
The 0.13.4 coverage tests pass on the dev f80a4f782 build (5 of 5), the board card menu test
aside. With that build on backend copies of it: the folder badge no longer counting waiting chats
turns the badge test red (the badge reads 1); a new automation always filed outside any folder
turns the creating test red; the runs of an automation readable only with write access turn the
run test red (the reader sees no run); and the listed tags carrying no colour together with a
status route that stores nothing turn the tag colour and tag rows tests red.

0.13.5 coverage: on a board with priorities as columns and statuses as rows, one drag of a card
to another cell stores both the cell's status and its priority and the card stays there after a
reload. Discriminates: passes on the dev 0540fd80d build; with that build on a backend copy whose
priority route stores nothing it fails (the status moves, the priority stays none).

Since dev 5cf25346cc a folder's automations are listed on Overview and opened in a dedicated
Automations tab (/automations/folders/<id>) from Overview's Go to rail instead of a tab in the
folder tablist. Regression coverage for open-webui/open-webui#36499 checks that Overview loads
folder automations right away on initial open, a read-only shared-folder member sees the
Automations link on a shared folder with automations, a write-access shared-folder member sees
New automation on the shared folder's Automations page and can pick writable shared folders (and
not read-only ones) in the destination picker, and the destination shows the shared folder's name
in both the Create dialog and the automation editor.
"""

from __future__ import annotations

import contextlib
import re
import time
import uuid
from typing import Iterator

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness import upstream as reply
from harness.actors import Actor
from harness.backends import wait_until
from harness.chat import send_message
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.upstream import MOCK_MODEL_ID
from utils.automations_page import (
    automation_page,
    dialog_name_box,
    expect_no_runs,
    property_row,
    run_entries,
    show_run_history,
    wait_until_loaded,
)
from utils.chat_surface import open_sidebar, start_on_folder_page
from utils.chat_ui import expect_reply
from utils.folder_page import folder_chat, folder_page, show_folder_section
from utils.menus import late_menu_entry
from utils.sidebar_folders import folder_row
from utils.tag_picker import open_tag_picker, tag_entry

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

TODO = {"id": "s_todo", "name": "To do", "glyph": "todo", "color": "gray"}
DONE = {"id": "s_done", "name": "Done", "glyph": "done", "color": "green"}
READY_MADE = ("Backlog", "To do", "In progress", "Waiting", "Done")
# a far-off start, so the automations here never run on their own schedule
SCHEDULE = "DTSTART:20990101T090000\nRRULE:FREQ=DAILY"
RUN_WAIT = 30.0


def _folder(owner: Actor, statuses: list[dict] | None = None) -> str:
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json={"name": f"Yard {uuid.uuid4().hex[:6]}"})
        assert created.status_code == 200, created.text
        folder_id = created.json()["id"]
        if statuses is not None:
            updated = client.post(
                f"/api/v1/folders/{folder_id}/update", json={"meta": {"statuses": statuses}}
            )
            assert updated.status_code == 200, updated.text
    return folder_id


def _chat(owner: Actor, folder_id: str, title: str, text: str = "") -> str:
    messages = {}
    if text:
        messages = {
            "q1": {"id": "q1", "parentId": None, "childrenIds": [], "role": "user", "content": text}
        }
    chat = {"title": title, "history": {"currentId": "q1" if text else None, "messages": messages}}
    with owner.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": chat, "folder_id": folder_id})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _file(owner: Actor, folder_id: str, chat_id: str, status: str) -> None:
    with owner.client() as client:
        filed = client.patch(
            f"/api/v1/folders/{folder_id}/chats/{chat_id}/status", json={"status": status}
        )
    assert filed.status_code == 200, filed.text


def _stored_status(owner: Actor, folder_id: str, chat_id: str) -> str | None:
    with owner.client() as client:
        listed = client.get(
            f"/api/v1/folders/{folder_id}/shared/chats", params={"workspace": "true", "page": 1}
        )
    assert listed.status_code == 200, listed.text
    [chat] = [chat for chat in listed.json()["chats"] if chat["id"] == chat_id]
    return chat["status"]


def _saved_statuses(owner: Actor, folder_id: str) -> list[dict]:
    """The folder's own statuses as stored, without the entry marking where "No status" sits."""
    with owner.client() as client:
        folder = client.get(f"/api/v1/folders/{folder_id}")
    assert folder.status_code == 200, folder.text
    entries = folder.json()["meta"]["statuses"]
    markers = [entry for entry in entries if entry.get("id") == "none"]
    assert all(entry == {"id": "none"} for entry in markers), entries
    assert len(markers) <= 1, entries
    return [entry for entry in entries if entry.get("id") != "none"]


def _chats_tab(page_for, account: Actor, folder_id: str) -> Page:
    """The folder's page on its Chats tab, which lists the chats; the page opens on Overview."""
    page = page_for(account, path=f"/folders/{folder_id}")
    show_folder_section(page, "Chats")
    return page


def _status_button(page: Page, title: str) -> Locator:
    return page.get_by_role("button", name=re.compile(f"^Status for {re.escape(title)}: "))


def _status_saved(page: Page):
    return page.expect_response(
        lambda response: response.request.method == "PATCH" and response.url.endswith("/status")
    )


def test_a_status_added_in_the_dialog_is_picked_for_a_chat_and_kept(page_for, make_user):
    owner = make_user()
    folder_id = _folder(owner, [])
    chat_id = _chat(owner, folder_id, "Hull survey")
    page = _chats_tab(page_for, owner, folder_id)

    _status_button(page, "Hull survey").click()
    late_menu_entry(page, "Edit statuses…").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("button", name="Add status").click()
    dialog.get_by_placeholder("Status name").fill("Underway")
    dialog.get_by_role("button", name="Save").click()
    expect(dialog).to_be_hidden()

    _status_button(page, "Hull survey").click()
    with _status_saved(page) as saved:
        page.get_by_role("menuitemradio", name="Underway").click()
    assert saved.value.status == 200, saved.value.text()

    statuses = _saved_statuses(owner, folder_id)
    assert [status.get("name") for status in statuses] == ["Underway"], statuses
    assert _stored_status(owner, folder_id, chat_id) == statuses[0]["id"]
    page.reload()
    expect(_status_button(page, "Hull survey")).to_have_attribute(
        "aria-label", re.compile(r": Underway")
    )


def test_a_card_dragged_to_another_column_on_the_board_takes_its_status(page_for, make_user):
    owner = make_user()
    folder_id = _folder(owner, [TODO, DONE])
    chat_id = _chat(owner, folder_id, "Pier repair")
    _file(owner, folder_id, chat_id, TODO["id"])
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Pier repair")).to_be_visible()

    page.get_by_role("button", name="Display options").click()
    page.get_by_role("menuitemradio", name="Board").click()
    board = page.get_by_label("Conversation board")
    todo, done = board.get_by_role("region", name="To do"), board.get_by_role("region", name="Done")
    expect(folder_chat(todo, "Pier repair")).to_be_visible()
    card = todo.get_by_role("article")
    expect(card).to_have_count(1)
    expect(done.get_by_role("article")).to_have_count(0)

    with _status_saved(page) as saved:
        card.drag_to(done)
    assert saved.value.status == 200, saved.value.text()

    assert _stored_status(owner, folder_id, chat_id) == DONE["id"]
    expect(folder_chat(done, "Pier repair")).to_be_visible()
    expect(todo.get_by_role("article")).to_have_count(0)
    page.reload()
    expect(
        page.get_by_label("Conversation board").get_by_role("region", name="Done")
    ).to_contain_text("Pier repair")


def test_a_tag_added_on_a_row_is_stored_and_filters_the_list(page_for, make_user):
    owner = make_user()
    tag = f"moorings{uuid.uuid4().hex[:4]}"
    folder_id = _folder(owner)
    chat_id = _chat(owner, folder_id, "Anchor log")
    _chat(owner, folder_id, "Buoy log")
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Buoy log")).to_be_visible()

    page.get_by_role("button", name="Edit tags for Anchor log").click()
    tag_box = page.get_by_label("Find or create a tag")
    tag_box.fill(tag)
    with page.expect_response(
        lambda response: response.request.method == "POST" and response.url.endswith("/tags")
    ) as added:
        tag_box.press("Enter")
    assert added.value.status == 200, added.value.text()
    with owner.client() as client:
        stored = client.get(f"/api/v1/chats/{chat_id}/tags").json()
    assert [entry["name"] for entry in stored] == [tag], stored
    page.keyboard.press("Escape")
    # wait for the tag picker's fade-out so Filter's Tags submenu is the only menu
    expect(page.get_by_role("menu")).to_have_count(0)

    folder_page(page).get_by_role("button", name="Filter").click()
    page.get_by_role("menu").get_by_role("menuitem", name="Tags", exact=True).hover()
    page.get_by_role("menuitemcheckbox", name=re.compile(tag)).click()

    expect(folder_chat(page, "Buoy log")).to_have_count(0)
    expect(folder_chat(page, "Anchor log")).to_be_visible()


def test_the_folder_search_narrows_the_list_to_matching_chats(page_for, make_user):
    owner = make_user()
    word = f"lighthouse{uuid.uuid4().hex[:4]}"
    folder_id = _folder(owner)
    _chat(owner, folder_id, "Keeper rota", text=f"who minds the {word} tonight?")
    _chat(owner, folder_id, "Supply run")
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Supply run")).to_be_visible()

    search = folder_page(page).get_by_role("textbox", name="Search Chats", exact=True)
    search.fill(word)
    search.press("Enter")

    expect(folder_chat(page, "Supply run")).to_have_count(0)
    expect(folder_chat(page, "Keeper rota")).to_be_visible()


def test_a_reading_member_gets_no_status_menu_or_tag_control_on_the_owners_chat(
    page_for, make_user
):
    owner, member = make_user(), make_user()
    folder_id = _folder(owner, [TODO, DONE])
    chat_id = _chat(owner, folder_id, "Harbour dues")
    _file(owner, folder_id, chat_id, DONE["id"])
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    {"principal_type": "user", "principal_id": member.id, "permission": "read"}
                ]
            },
        )
    assert shared.status_code == 200, shared.text

    owners_page = _chats_tab(page_for, owner, folder_id)
    expect(_status_button(owners_page, "Harbour dues")).to_be_visible()
    members_page = _chats_tab(page_for, member, folder_id)
    expect(folder_chat(members_page, "Harbour dues")).to_be_visible()

    expect(_status_button(members_page, "Harbour dues")).to_have_count(0)
    expect(members_page.get_by_role("button", name="Edit tags for Harbour dues")).to_have_count(0)


def test_a_new_folders_statuses_dialog_suggests_the_ready_made_statuses(page_for, make_user):
    owner = make_user()
    folder_id = _folder(owner)
    chat_id = _chat(owner, folder_id, "Net mending")
    page = _chats_tab(page_for, owner, folder_id)

    _status_button(page, "Net mending").click()
    expect(page.get_by_role("menuitemradio", name="No status")).to_be_visible()
    for name in READY_MADE:
        expect(page.get_by_role("menuitemradio", name=name, exact=True)).to_have_count(0)
    late_menu_entry(page, "Edit statuses…").click()
    dialog = page.get_by_role("dialog")
    for name in READY_MADE:
        expect(dialog.get_by_role("button", name=name, exact=True)).to_be_visible()
    dialog.get_by_role("button", name="In progress", exact=True).click()
    expect(dialog.get_by_role("button", name="In progress", exact=True)).to_have_count(0)
    dialog.get_by_role("button", name="Save").click()
    expect(dialog).to_be_hidden()

    _status_button(page, "Net mending").click()
    with _status_saved(page) as saved:
        page.get_by_role("menuitemradio", name="In progress", exact=True).click()

    assert saved.value.status == 200, saved.value.text()
    statuses = _saved_statuses(owner, folder_id)
    assert [status.get("name") for status in statuses] == ["In progress"], statuses
    assert _stored_status(owner, folder_id, chat_id) == statuses[0]["id"]
    expect(_status_button(page, "Net mending")).to_have_attribute(
        "aria-label", re.compile(r": In progress")
    )


@pytest.fixture
def automations_allowed(admin, preserve):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["features"]["automations"] = True
        granted = client.post("/api/v1/users/default/permissions", json=permissions)
    assert granted.status_code == 200, granted.text


def _share(owner: Actor, folder_id: str, writer: Actor, reader: Actor) -> None:
    grants = [
        {"principal_type": "user", "principal_id": account.id, "permission": permission}
        for account, permission in ((writer, "read"), (writer, "write"), (reader, "read"))
    ]
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update", json={"access_grants": grants}
        )
    assert shared.status_code == 200, shared.text


@contextlib.contextmanager
def _automation(owner: Actor, folder_id: str, name: str) -> Iterator[dict]:
    """An active automation in the folder, on a schedule far off; deleted afterwards."""
    with owner.client() as client:
        created = client.post(
            "/api/v1/automations/create",
            json={
                "name": name,
                "is_active": True,
                "folder_id": folder_id,
                "data": automations.data(
                    f"Count the boats, batch {uuid.uuid4().hex[:6]}.", rrule=SCHEDULE
                ),
            },
        )
        assert created.status_code == 200, created.text
        try:
            yield created.json()
        finally:
            client.delete(f"/api/v1/automations/{created.json()['id']}/delete")


def _folder_name(owner: Actor, folder_id: str) -> str:
    with owner.client() as client:
        folder = client.get(f"/api/v1/folders/{folder_id}")
    assert folder.status_code == 200, folder.text
    return folder.json()["name"]


def _overview_automations_section(page: Page) -> Locator:
    return (
        folder_page(page)
        .locator("section")
        .filter(has=page.get_by_role("heading", name="Automations", exact=True))
    )


def _expect_overview_automation(page: Page, name: str) -> None:
    expect(
        _overview_automations_section(page).get_by_role("link", name=name, exact=True),
        f"folder Overview did not load automation {name!r} on initial open "
        "(open-webui/open-webui#36499)",
    ).to_be_visible()


def _automations_link(page: Page) -> Locator:
    return (
        folder_page(page)
        .get_by_role("complementary")
        .get_by_role("link", name=re.compile(r"^Automations(?:\s+\d+)?$"))
    )


def _open_folder_automations(page: Page) -> Locator:
    link = _automations_link(page)
    expect(
        link,
        "folder Overview Go to rail is missing the Automations link (open-webui/open-webui#36499)",
    ).to_be_visible()
    link.click()
    panel = page.get_by_role("tabpanel", name="Automations", exact=True)
    expect(panel).to_be_visible()
    return panel


def _show_automations(page: Page) -> Locator:
    return _open_folder_automations(page).get_by_role("list", name="Automations")


def test_a_writing_member_pauses_an_automation_in_the_folders_automations_section(
    page_for, make_user, automations_allowed
):
    owner, writer, reader = make_user(), make_user(), make_user()
    folder_id = _folder(owner)
    _share(owner, folder_id, writer, reader)
    name = f"Boat count {uuid.uuid4().hex[:4]}"

    with _automation(owner, folder_id, name) as automation:
        page = page_for(writer, path=f"/folders/{folder_id}")
        _expect_overview_automation(page, name)
        expect(_automations_link(page)).to_contain_text("1")
        row = _show_automations(page).get_by_role("listitem").filter(has_text=name)
        switch = row.get_by_role("switch", name="Active")
        expect(switch).to_be_checked()
        with page.expect_response(
            lambda response: (
                response.request.method == "POST"
                and response.url.endswith(f"/automations/{automation['id']}/toggle")
            )
        ) as toggled:
            switch.click()
        assert toggled.value.status == 200, toggled.value.text()
        expect(switch).not_to_be_checked()
        expect(row).to_contain_text("Paused")
        with owner.client() as client:
            stored = client.get(f"/api/v1/automations/{automation['id']}").json()
        assert stored["is_active"] is False, f"the member's pause was not stored: {stored}"

        readers_page = page_for(reader, path=f"/folders/{folder_id}")
        _expect_overview_automation(readers_page, name)
        expect(_automations_link(readers_page)).to_contain_text("1")
        readers_panel = _open_folder_automations(readers_page)
        expect(readers_panel.get_by_role("button", name="New automation")).to_have_count(0)
        readers_row = (
            readers_panel.get_by_role("list", name="Automations")
            .get_by_role("listitem")
            .filter(has_text=name)
        )
        expect(readers_row).to_contain_text("Paused")
        expect(readers_row.get_by_role("switch", name="Active")).to_be_disabled()


def test_a_chat_made_by_an_automation_is_marked_in_the_folders_list(
    page_for, make_user, upstream, automations_allowed
):
    owner = make_user()
    folder_id = _folder(owner)
    _chat(owner, folder_id, "Hand written")
    name = f"Tide report {uuid.uuid4().hex[:4]}"

    with _automation(owner, folder_id, name) as automation:
        upstream.queue(
            reply.text(
                "Low water at six.",
                match=reply.answering(automations.action_of(automation)["prompt"]),
            )
        )
        with owner.client() as client:
            started = client.post(f"/api/v1/automations/{automation['id']}/run")
            assert started.status_code == 200, started.text
        _wait_for_run(owner, automation["id"])
        page = _chats_tab(page_for, owner, folder_id)

        expect(folder_chat(page, "Hand written")).to_be_visible()
        expect(folder_chat(page, name)).to_be_visible()
        marks = folder_page(page).get_by_label("Made by an automation")
        expect(marks).to_have_count(1)
        row = (
            folder_page(page)
            .get_by_role("listitem")
            .filter(has=page.get_by_role("link", name=name, exact=True))
        )
        expect(row.get_by_label("Made by an automation")).to_be_visible()


def _wait_for_run(owner: Actor, automation_id: str) -> None:
    with owner.client() as client:
        deadline = time.monotonic() + RUN_WAIT
        while time.monotonic() < deadline:
            runs = client.get(f"/api/v1/automations/{automation_id}/runs").json()
            if runs:
                assert runs[0]["status"] == "success", runs[0]
                return
            time.sleep(0.2)
    raise AssertionError(f"the automation recorded no run within {RUN_WAIT}s")


@contextlib.contextmanager
def _knowledge_base(admin: Actor, readers: list[Actor], name: str, text: str = "") -> Iterator[str]:
    """A knowledge base the admin made and shared for reading, as users get one by default."""
    grants = [
        {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
        for reader in readers
    ]
    with admin.client() as client, knowledge_base(client, name, grants) as knowledge_id:
        if text:
            add_text_file(client, knowledge_id, f"{name}.txt", text)
        yield knowledge_id


def _note(owner: Actor, title: str, text: str) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/notes/create",
            json={"title": title, "data": {"content": {"md": text}}, "access_grants": []},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _upload(owner: Actor, name: str, text: str) -> str:
    with owner.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            params={"process": "true", "process_in_background": "false"},
            files={"file": (name, text.encode(), "text/plain")},
        )
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["id"]


def _attach(owner: Actor, folder_id: str, entries: list[dict]) -> None:
    with owner.client() as client:
        updated = client.post(
            f"/api/v1/folders/{folder_id}/update", json={"data": {"files": entries}}
        )
    assert updated.status_code == 200, updated.text


def _stored_knowledge(owner: Actor, folder_id: str) -> dict[tuple[str, str], str]:
    """The folder's stored knowledge as {(type, name): id}."""
    with owner.client() as client:
        found = client.get(f"/api/v1/folders/{folder_id}")
    assert found.status_code == 200, found.text
    files = (found.json().get("data") or {}).get("files") or []
    return {(entry.get("type", "file"), entry.get("name")): entry["id"] for entry in files}


def _show_knowledge(page: Page) -> Locator:
    """Switch the folder page to its Knowledge tab; returns the section."""
    show_folder_section(page, "Knowledge")
    return folder_page(page).get_by_role("region", name="Knowledge")


def _knowledge_row(section: Locator, name: str) -> Locator:
    return section.get_by_role("listitem").filter(has_text=name)


def _settled(section: Locator) -> None:
    """Wait until every upload and save of the section has finished."""
    expect(section.get_by_text("Uploading")).to_have_count(0)
    expect(section).to_have_attribute("aria-busy", "false")


def _drop_file(section: Locator, name: str, text: str) -> None:
    data = section.page.evaluate_handle(
        """([name, text]) => {
            const data = new DataTransfer();
            data.items.add(new File([text], name, { type: 'text/plain' }));
            return data;
        }""",
        [name, text],
    )
    section.dispatch_event("dragover", {"dataTransfer": data})
    section.dispatch_event("drop", {"dataTransfer": data})


def _knowledge_sent(upstream, question: str) -> str:
    """The folder knowledge list the model was given for `question`."""
    [request] = [body for body in upstream.chat_requests() if reply.answering(question)(body)]
    listed = reply.context_results(request, "list_attached_knowledge")
    assert listed, f"the model got no list of the folder's knowledge: {request['messages']}"
    return "\n".join(listed)


def _ask_in_folder(page: Page, upstream, question: str) -> None:
    """Back on the Chats tab, where the folder page has its message box, start a chat."""
    show_folder_section(page, "Chats")
    upstream.queue(reply.text("Noted.", match=reply.answering(question)))
    chat = start_on_folder_page(page, question)
    expect_reply(chat, "Noted.")


def test_knowledge_added_on_the_folder_page_is_listed_kept_and_reaches_a_new_chat(
    page_for, make_user, admin, upstream
):
    owner = make_user()
    folder_id = _folder(owner)
    tag = uuid.uuid4().hex[:6]
    base_name, note_title = f"Tide tables {tag}", f"Harbour rules {tag}"
    note_id = _note(owner, note_title, "Lifejackets on the pontoon.")

    with _knowledge_base(admin, [owner], base_name) as knowledge_id:
        page = page_for(owner, path=f"/folders/{folder_id}")
        section = _show_knowledge(page)
        expect(section.get_by_text("No knowledge yet")).to_be_visible()
        section.get_by_role("button", name="Add knowledge").click()
        knowledge = page.get_by_role("dialog", name="Knowledge", exact=True)
        knowledge.get_by_placeholder("Search knowledge").fill(tag)
        knowledge.get_by_role("menuitem", name=base_name).click()
        expect(_knowledge_row(section, base_name)).to_be_visible()
        _settled(section)
        knowledge.get_by_role("menuitem", name=note_title).click()
        expect(_knowledge_row(section, note_title)).to_be_visible()
        _settled(section)
        with page.expect_file_chooser() as chooser:
            knowledge.get_by_role("menuitem", name="Upload Files").click()
        chooser.value.set_files(
            files=[{"name": "moorings.txt", "mimeType": "text/plain", "buffer": b"Berth 4."}]
        )
        expect(_knowledge_row(section, "moorings.txt")).to_be_visible()
        _settled(section)
        _drop_file(section, "fuel.txt", "Diesel at the north quay.")
        expect(_knowledge_row(section, "fuel.txt")).to_be_visible()
        _settled(section)

        expect(_knowledge_row(section, base_name)).to_contain_text("Knowledge")
        expect(_knowledge_row(section, note_title)).to_contain_text("Note")
        stored = _stored_knowledge(owner, folder_id)
        assert stored.get(("collection", base_name)) == knowledge_id, stored
        assert stored.get(("note", note_title)) == note_id, stored
        uploaded_id = stored.get(("file", "moorings.txt"))
        dropped_id = stored.get(("file", "fuel.txt"))
        assert uploaded_id and dropped_id, f"the uploaded or dropped file was not stored: {stored}"
        assert len(stored) == 4, stored

        page.reload()
        section = _show_knowledge(page)
        for name in (base_name, note_title, "moorings.txt", "fuel.txt"):
            expect(_knowledge_row(section, name), f"{name} is gone after a reload").to_be_visible()

        question = f"where do I refuel? {tag}"
        _ask_in_folder(page, upstream, question)

    listed = _knowledge_sent(upstream, question)
    for kind, item_id in (
        ("collection", knowledge_id),
        ("note", note_id),
        ("file", uploaded_id),
        ("file", dropped_id),
    ):
        assert f'type="{kind}" id="{item_id}"' in listed, f"{kind} {item_id} missing: {listed}"


def test_each_kind_of_folder_knowledge_opens_from_the_folder_page(page_for, make_user, admin):
    owner = make_user()
    folder_id = _folder(owner)
    tag = uuid.uuid4().hex[:6]
    base_name, note_title = f"Tide tables {tag}", f"Harbour rules {tag}"
    note_id = _note(owner, note_title, "Lifejackets on the pontoon.")
    file_id = _upload(owner, "moorings.txt", "Berth 4 is kept free for the lifeboat.")

    with _knowledge_base(admin, [owner], base_name, "Spring tides.") as knowledge_id:
        _attach(
            owner,
            folder_id,
            [
                {"type": "collection", "id": knowledge_id, "name": base_name},
                {"type": "note", "id": note_id, "name": note_title},
                {"type": "file", "id": file_id, "name": "moorings.txt"},
            ],
        )
        page = page_for(owner, path=f"/folders/{folder_id}")
        section = _show_knowledge(page)
        folder_tab = page.get_by_role("tab", name=re.compile(r"^Yard "))

        _knowledge_row(section, "moorings.txt").get_by_role("button", name="moorings.txt").click()
        file_tab = page.get_by_role("tabpanel", name="moorings.txt", exact=True)
        expect(file_tab.get_by_text("Berth 4 is kept free for the lifeboat.")).to_be_visible()

        _knowledge_row(section, base_name).get_by_role("button", name=base_name).click()
        base_tab = page.get_by_role("tabpanel", name=base_name, exact=True)
        expect(base_tab.get_by_text(f"{base_name}.txt")).to_be_visible()

        _knowledge_row(section, note_title).get_by_role("button", name=note_title).click()
        expect(page.get_by_role("tab", name=note_title, exact=True)).to_have_attribute(
            "aria-selected", "true"
        )
        expect(page).to_have_url(re.compile(f"/notes/{note_id}"))
        expect(page.get_by_text("Lifejackets on the pontoon.")).to_be_visible()
        expect(folder_tab, "the folder's tab closed when the note opened").to_be_visible()


def test_knowledge_removed_on_the_folder_page_no_longer_reaches_its_chats(
    page_for, make_user, admin, upstream
):
    owner = make_user()
    folder_id = _folder(owner)
    tag = uuid.uuid4().hex[:6]
    base_name, note_title = f"Tide tables {tag}", f"Harbour rules {tag}"
    note_id = _note(owner, note_title, "Lifejackets on the pontoon.")

    with _knowledge_base(admin, [owner], base_name) as knowledge_id:
        _attach(
            owner,
            folder_id,
            [
                {"type": "collection", "id": knowledge_id, "name": base_name},
                {"type": "note", "id": note_id, "name": note_title},
            ],
        )
        page = page_for(owner, path=f"/folders/{folder_id}")
        section = _show_knowledge(page)
        expect(_knowledge_row(section, base_name)).to_be_visible()

        _knowledge_row(section, note_title).get_by_role("button", name="Remove File").click()
        expect(_knowledge_row(section, note_title)).to_have_count(0)
        _settled(section)
        stored = _stored_knowledge(owner, folder_id)
        assert stored == {("collection", base_name): knowledge_id}, stored
        page.reload()
        section = _show_knowledge(page)
        expect(_knowledge_row(section, base_name)).to_be_visible()
        expect(
            _knowledge_row(section, note_title), "the removed note is back after a reload"
        ).to_have_count(0)

        question = f"what are the harbour rules? {tag}"
        _ask_in_folder(page, upstream, question)

    listed = _knowledge_sent(upstream, question)
    assert f'type="collection" id="{knowledge_id}"' in listed, listed
    assert note_id not in listed, f"the removed note still reached the model: {listed}"


def test_a_reading_member_sees_the_folders_knowledge_but_cannot_change_it(
    page_for, make_user, admin
):
    owner, reader = make_user(), make_user()
    folder_id = _folder(owner)
    base_name = f"Tide tables {uuid.uuid4().hex[:6]}"
    with owner.client() as client:
        shared = client.post(
            f"/api/v1/folders/{folder_id}/access/update",
            json={
                "access_grants": [
                    {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
                ]
            },
        )
    assert shared.status_code == 200, shared.text

    with _knowledge_base(admin, [owner, reader], base_name) as knowledge_id:
        _attach(owner, folder_id, [{"type": "collection", "id": knowledge_id, "name": base_name}])
        page = page_for(reader, path=f"/folders/{folder_id}")
        section = _show_knowledge(page)
        expect(_knowledge_row(section, base_name)).to_be_visible()
        expect(folder_page(page).get_by_role("button", name="Add knowledge")).to_have_count(0)
        expect(section.get_by_role("button", name="Remove File")).to_have_count(0)


# Board layouts, the chat menu on cards, the waiting badge, tag colours and folder automations.

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
APPROVAL_WAIT = 20.0


def _tag(owner: Actor, chat_id: str, name: str) -> None:
    with owner.client() as client:
        added = client.post(f"/api/v1/chats/{chat_id}/tags", json={"name": name})
    assert added.status_code == 200, added.text


def _arrange(page: Page, menu: str, choice: str) -> None:
    """Pick `choice` under `menu` (Columns, Rows or Grouping) in Display options."""
    options = folder_page(page).get_by_role("button", name="Display options")
    options.click()
    trigger = page.get_by_role("menu").get_by_role("menuitem", name=re.compile(f"^{menu}"))
    trigger.hover()
    page.get_by_role("menuitemradio", name=choice, exact=True).click()
    expect(trigger).to_contain_text(choice)
    # a pick closes only its submenu; the button closes Display options
    options.click()
    expect(page.get_by_role("menu")).to_have_count(0)


def _show_board(page: Page) -> Locator:
    folder_page(page).get_by_role("button", name="Display options").click()
    page.get_by_role("menuitemradio", name="Board").click()
    page.keyboard.press("Escape")
    expect(page.get_by_role("menu")).to_have_count(0)
    return page.get_by_label("Conversation board")


def _lane(board: Locator, column: str, row: str) -> Locator:
    return board.get_by_role("group", name=f"{column} · {row}", exact=True)


def test_a_board_with_tag_rows_files_each_card_by_status_and_tag(page_for, make_user):
    owner = make_user()
    rigging, canvas = f"rigging{uuid.uuid4().hex[:4]}", f"canvas{uuid.uuid4().hex[:4]}"
    folder_id = _folder(owner, [TODO, DONE])
    rope = _chat(owner, folder_id, "Splice the rope")
    sail = _chat(owner, folder_id, "Patch the sail")
    oar = _chat(owner, folder_id, "Varnish the oar")
    for chat_id, status in ((rope, TODO), (sail, DONE), (oar, TODO)):
        _file(owner, folder_id, chat_id, status["id"])
    _tag(owner, rope, rigging)
    _tag(owner, sail, canvas)
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Varnish the oar")).to_be_visible()

    board = _show_board(page)
    _arrange(page, "Columns", "Status")
    _arrange(page, "Rows", "Tags")

    expect(folder_chat(_lane(board, "To do", rigging), "Splice the rope")).to_be_visible()
    expect(folder_chat(_lane(board, "Done", canvas), "Patch the sail")).to_be_visible()
    expect(folder_chat(_lane(board, "To do", "Untagged"), "Varnish the oar")).to_be_visible()
    for column, row in (("Done", rigging), ("To do", canvas), ("Done", "Untagged")):
        expect(_lane(board, column, row).get_by_role("article")).to_have_count(0)

    card = _lane(board, "To do", rigging).get_by_role("article")
    with _status_saved(page) as saved:
        card.drag_to(_lane(board, "Done", rigging))
    assert saved.value.status == 200, saved.value.text()
    expect(folder_chat(_lane(board, "Done", rigging), "Splice the rope")).to_be_visible()
    assert _stored_status(owner, folder_id, rope) == DONE["id"]
    with owner.client() as client:
        kept = [tag["name"] for tag in client.get(f"/api/v1/chats/{rope}/tags").json()]
    assert kept == [rigging], f"a drop between status columns changed the chat's tags: {kept}"

    page.reload()
    board = page.get_by_label("Conversation board")
    expect(folder_chat(_lane(board, "Done", rigging), "Splice the rope")).to_be_visible()
    expect(folder_chat(_lane(board, "To do", "Untagged"), "Varnish the oar")).to_be_visible()


def _stored_status_and_priority(owner: Actor, folder_id: str, chat_id: str) -> tuple:
    with owner.client() as client:
        listed = client.get(
            f"/api/v1/folders/{folder_id}/shared/chats", params={"workspace": "true", "page": 1}
        )
    assert listed.status_code == 200, listed.text
    [chat] = [chat for chat in listed.json()["chats"] if chat["id"] == chat_id]
    return chat["status"], chat["priority"]


def test_one_drag_on_a_priority_by_status_board_sets_both(page_for, make_user):
    owner = make_user()
    folder_id = _folder(owner, [TODO, DONE])
    chat_id = _chat(owner, folder_id, "Caulk the deck")
    _file(owner, folder_id, chat_id, TODO["id"])
    # the board shows a status's row only while some chat holds it
    _file(owner, folder_id, _chat(owner, folder_id, "Bail the bilge"), DONE["id"])
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Caulk the deck")).to_be_visible()

    board = _show_board(page)
    _arrange(page, "Columns", "Priority")
    _arrange(page, "Rows", "Status")
    card = _lane(board, "No priority", "To do").get_by_role("article")
    expect(card).to_have_count(1)
    expect(folder_chat(_lane(board, "No priority", "Done"), "Bail the bilge")).to_be_visible()
    expect(_lane(board, "Urgent", "Done").get_by_role("article")).to_have_count(0)

    with (
        page.expect_response(
            lambda response: (
                response.request.method == "PATCH" and response.url.endswith("/priority")
            )
        ) as ranked,
        _status_saved(page) as saved,
    ):
        card.drag_to(_lane(board, "Urgent", "Done"))
    assert saved.value.status == 200, saved.value.text()
    assert ranked.value.status == 200, ranked.value.text()

    stored = _stored_status_and_priority(owner, folder_id, chat_id)
    assert stored == (DONE["id"], "urgent"), f"one drop did not set status and priority: {stored}"
    expect(folder_chat(_lane(board, "Urgent", "Done"), "Caulk the deck")).to_be_visible()
    page.reload()
    board = page.get_by_label("Conversation board")
    expect(folder_chat(_lane(board, "Urgent", "Done"), "Caulk the deck")).to_be_visible()
    expect(_lane(board, "No priority", "To do").get_by_role("article")).to_have_count(0)


@pytest.fixture
def tool_approval_on(admin, preserve) -> None:
    preserve(CHAT_CONFIG)
    with admin.client() as client:
        current = client.get(CHAT_CONFIG[0]).json()
        saved = client.post(CHAT_CONFIG[1], json={**current, "ENABLE_TOOL_PERMISSIONS": True})
    assert saved.status_code == 200, saved.text


def _waiting_chat(owner: Actor, folder_id: str, upstream) -> str:
    """A chat in the folder whose tool call waits for the owner's approval; returns its title."""
    question = f"what time is high tide? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.tool_call("get_current_timestamp", {}, match=reply.answering(question)))
    with owner.client() as client:
        turn = send_message(
            client, question, folder_id=folder_id, params={"tool_approval_mode": "ask"}
        )

        def waiting() -> bool:
            stored = client.get(f"/api/v1/chats/{turn.chat_id}").json()["chat"]
            output = stored["history"]["messages"][turn.assistant_message_id].get("output") or []
            return any(item.get("status") == "pending" for item in output)

        assert wait_until(waiting, timeout=APPROVAL_WAIT), "the tool call never waited"
        return client.get(f"/api/v1/chats/{turn.chat_id}").json()["title"]


def test_a_chat_waiting_for_approval_shows_on_the_sidebar_badge_and_in_its_board_column(
    page_for, make_user, upstream, tool_approval_on
):
    owner = make_user()
    folder_id = _folder(owner)
    with owner.client() as client:
        name = client.get(f"/api/v1/folders/{folder_id}").json()["name"]
    _chat(owner, folder_id, "Logged catch")
    waiting_title = _waiting_chat(owner, folder_id, upstream)
    with owner.client() as client:
        assert client.post("/api/v1/chats/read").status_code == 200
        fresh = _chat(owner, folder_id, "Fresh catch")
        assert client.post(f"/api/v1/chats/{fresh}/unread").status_code == 200
    page = _chats_tab(page_for, owner, folder_id)

    sidebar = open_sidebar(page)
    section = sidebar.get_by_role("button", name="Folders", exact=True)
    if section.get_attribute("aria-expanded") != "true":
        section.click()
    badge = folder_row(sidebar, name).get_by_title("Unread or waiting for approval")
    expect(badge, "the badge should count the unread chat and the waiting one").to_have_text("2")

    board = _show_board(page)
    _arrange(page, "Columns", "Activity")
    columns = {
        label: board.get_by_role("region", name=label, exact=True)
        for label in ("Waiting for approval", "Unread", "Read")
    }
    expect(folder_chat(columns["Waiting for approval"], waiting_title)).to_be_visible()
    expect(columns["Waiting for approval"].get_by_role("article")).to_have_count(1)
    expect(
        columns["Waiting for approval"].get_by_role("status", name="Waiting for approval")
    ).to_be_visible()
    expect(folder_chat(columns["Unread"], "Fresh catch")).to_be_visible()
    expect(columns["Unread"].get_by_role("article")).to_have_count(1)
    expect(folder_chat(columns["Read"], "Logged catch")).to_be_visible()
    expect(columns["Read"].get_by_role("article")).to_have_count(1)


def _archive_from_menu(page: Page, scope: Locator, chat_id: str) -> None:
    menu_button = scope.get_by_role("button", name="More", exact=True)
    expect(menu_button, "the chat has no chat menu here").to_be_visible()
    menu_button.click()
    with page.expect_response(
        lambda response: (
            response.request.method == "POST" and response.url.endswith(f"/chats/{chat_id}/archive")
        )
    ) as archived:
        page.get_by_role("menuitem", name="Archive", exact=True).click()
    assert archived.value.status == 200, archived.value.text()
    expect(page.get_by_role("menu")).to_have_count(0)


def test_the_sidebars_chat_menu_archives_from_a_row_and_archives_and_renames_from_a_board_card(
    page_for, make_user
):
    owner = make_user()
    folder_id = _folder(owner, [TODO, DONE])
    row_chat = _chat(owner, folder_id, "Old ferry timetable")
    card_chat = _chat(owner, folder_id, "Old harbour map")
    renamed_chat = _chat(owner, folder_id, "Current charts")
    page = _chats_tab(page_for, owner, folder_id)
    expect(folder_chat(page, "Current charts")).to_be_visible()

    row = (
        folder_page(page)
        .get_by_role("listitem")
        .filter(has=page.get_by_role("link", name="Old ferry timetable", exact=True))
    )
    row.hover()
    _archive_from_menu(page, row, row_chat)
    expect(folder_chat(page, "Old ferry timetable")).to_have_count(0)

    board = _show_board(page)
    expect(folder_chat(board, "Current charts")).to_be_visible()
    card = board.get_by_role("article").filter(
        has=page.get_by_role("link", name="Old harbour map", exact=True)
    )
    card.hover()
    _archive_from_menu(page, card, card_chat)
    expect(folder_chat(board, "Old harbour map")).to_have_count(0)

    card = board.get_by_role("article").filter(
        has=page.get_by_role("link", name="Current charts", exact=True)
    )
    card.hover()
    card.get_by_role("button", name="More", exact=True).click()
    page.get_by_role("menuitem", name="Rename", exact=True).click()
    # the title turns into the box, so the card is no longer found by its title
    title_box = board.get_by_role("textbox", name="Rename")
    expect(title_box).to_have_value("Current charts")
    title_box.fill("Charts for spring")
    with page.expect_response(
        lambda response: (
            response.request.method == "POST" and response.url.endswith(f"/chats/{renamed_chat}")
        )
    ) as renamed:
        title_box.press("Enter")
    assert renamed.value.status == 200, renamed.value.text()
    expect(folder_chat(board, "Charts for spring")).to_be_visible()
    with owner.client() as client:
        archived = {chat["id"] for chat in client.get("/api/v1/chats/archived").json()}
        stored_title = client.get(f"/api/v1/chats/{renamed_chat}").json()["title"]
    assert {row_chat, card_chat} <= archived, f"archived chats on the server: {archived}"
    assert stored_title == "Charts for spring", f"the card's rename was not stored: {stored_title}"


def _answered_chat(owner: Actor, folder_id: str, title: str) -> str:
    """A chat with a question and its answer, which the chat page gives its Chat actions menu."""
    question = {"id": "q1", "parentId": None, "childrenIds": ["a1"], "role": "user"}
    answer = {"id": "a1", "parentId": "q1", "childrenIds": [], "role": "assistant", "done": True}
    history = {
        "currentId": "a1",
        "messages": {
            "q1": {**question, "content": "How much ballast?"},
            "a1": {**answer, "content": "Two sacks forward."},
        },
    }
    with owner.client() as client:
        created = client.post(
            "/api/v1/chats/new",
            json={"chat": {"title": title, "history": history}, "folder_id": folder_id},
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _dot_colour(dot: Locator) -> str:
    return dot.evaluate("element => getComputedStyle(element).backgroundColor")


def test_a_tag_made_and_coloured_in_the_chat_menu_shows_its_colour_on_the_folder_page(
    page_for, make_user
):
    owner = make_user()
    tag = f"ballast{uuid.uuid4().hex[:4]}"
    folder_id = _folder(owner)
    first = _answered_chat(owner, folder_id, "Trim the boat")
    second = _chat(owner, folder_id, "Load the hold")
    page = page_for(owner, path=f"/c/{first}")

    picker = open_tag_picker(page)
    picker.get_by_label("Find or create a tag").fill(tag)
    late_menu_entry(picker, f"Create “{tag}”").click()
    expect(tag_entry(picker, tag)).to_have_attribute("aria-checked", "true")
    late_menu_entry(picker, f"Color for {tag}", exact=True).click()
    colours = picker.get_by_role("group", name=f"Color for {tag}")
    current = colours.get_by_role("menuitemradio", checked=True)
    expect(current).to_have_count(1)
    choice = "teal" if current.get_attribute("aria-label") != "teal" else "red"
    swatch = colours.get_by_role("menuitemradio", name=choice, exact=True)
    with page.expect_response(
        lambda response: response.request.method == "PATCH" and response.url.endswith("/tags")
    ) as coloured:
        swatch.click()
    assert coloured.value.status == 200, coloured.value.text()
    expect(swatch).to_have_attribute("aria-checked", "true")
    # the swatch's own dot, the colour the tag should show everywhere
    expected = _dot_colour(swatch.locator("span"))
    _tag(owner, second, tag)

    with owner.client() as client:
        listed = _stored_tags(client, folder_id)
    assert listed == {"Trim the boat": choice, "Load the hold": choice}, listed
    folder = page_for(owner, path=f"/folders/{folder_id}")
    # the folder brings back the chat tab left open above it
    with owner.client() as client:
        folder_name = client.get(f"/api/v1/folders/{folder_id}").json()["name"]
    folder.get_by_role("tab", name=folder_name, exact=True).click()
    show_folder_section(folder, "Chats")
    for title in ("Trim the boat", "Load the hold"):
        pill = folder.get_by_role("button", name=f"Edit tags for {title}").get_by_title(tag)
        expect(pill).to_be_visible()
        # the colour dot has no text or name of its own
        assert _dot_colour(pill.locator("span").first) == expected, (
            f"{title}'s {tag} tag does not show its {choice} colour"
        )


def _stored_tags(client, folder_id: str) -> dict[str, str | None]:
    listed = client.get(
        f"/api/v1/folders/{folder_id}/shared/chats", params={"workspace": "true", "page": 1}
    )
    assert listed.status_code == 200, listed.text
    return {
        chat["title"]: (chat["tags"][0].get("color") if chat["tags"] else None)
        for chat in listed.json()["chats"]
    }


def _open_from_section(page: Page, name: str) -> Locator:
    """Open the automation from the folder's Automations section; returns its page."""
    _show_automations(page).get_by_role("listitem").filter(has_text=name).click()
    opened = automation_page(page)
    expect(opened.get_by_role("textbox", name="Name", exact=True)).to_have_value(name)
    return opened


def test_a_writing_member_creates_an_automation_from_the_shared_folders_page(
    page_for, make_user, automations_allowed
):
    owner, writer, reader = make_user(), make_user(), make_user()
    folder_id = _folder(owner)
    folder_name = _folder_name(owner, folder_id)
    _share(owner, folder_id, writer, reader)
    readonly_folder_id = _folder(owner)
    readonly_folder_name = _folder_name(owner, readonly_folder_id)
    with owner.client() as client:
        shared_ro = client.post(
            f"/api/v1/folders/{readonly_folder_id}/access/update",
            json={
                "access_grants": [
                    {"principal_type": "user", "principal_id": writer.id, "permission": "read"}
                ]
            },
        )
    assert shared_ro.status_code == 200, shared_ro.text

    name = f"Harbour watch {uuid.uuid4().hex[:4]}"
    prompt = f"List the boats that came in, batch {uuid.uuid4().hex[:6]}."
    page = page_for(writer, path=f"/folders/{folder_id}")
    panel = _open_folder_automations(page)

    new_button = panel.get_by_role("button", name="New automation").first
    expect(
        new_button,
        "write-access shared-folder member sees no New automation button "
        "(open-webui/open-webui#36499)",
    ).to_be_visible()
    new_button.click()
    creating = page.get_by_role("dialog").filter(has=page.get_by_placeholder("Automation name"))
    wait_until_loaded(creating)
    destination = (
        creating.get_by_text("Destination", exact=True).locator("xpath=..").get_by_role("button")
    )
    expect(
        destination,
        f"destination picker did not show shared folder {folder_name!r} "
        "(open-webui/open-webui#36499)",
    ).to_have_text(folder_name)

    destination.click()
    destinations = page.get_by_role("dialog", name="Destination", exact=True)
    expect(destinations.get_by_role("menuitemradio", name=folder_name, exact=True)).to_be_checked()
    destinations.get_by_role("menuitemradio", name="New chat", exact=True).click()
    expect(destinations).to_have_count(0)
    expect(destination).to_have_text("New chat")

    destination.click()
    destinations = page.get_by_role("dialog", name="Destination", exact=True)
    expect(destinations.get_by_role("menuitemradio", name="New chat", exact=True)).to_be_checked()
    destinations.get_by_role("menuitemradio", name="Folder", exact=True).click()
    destinations.get_by_placeholder("Search folders").fill(readonly_folder_name)
    expect(
        destinations.get_by_role("menuitemradio", name=readonly_folder_name, exact=True),
        "destination picker listed a read-only shared folder",
    ).to_have_count(0)
    destinations.get_by_placeholder("Search folders").fill(folder_name)
    shared_option = destinations.get_by_role("menuitemradio", name=folder_name, exact=True)
    expect(
        shared_option,
        f"destination picker did not list writable shared folder {folder_name!r} "
        "(open-webui/open-webui#36499)",
    ).to_be_visible()
    shared_option.click()
    expect(destinations).to_have_count(0)
    expect(destination).to_have_text(folder_name)

    creating.get_by_role("button", name="Select model").first.click()
    picker = page.get_by_role("dialog", name="Model", exact=True)
    picker.get_by_role("textbox", name="Search a model").fill(MOCK_MODEL_ID)
    picker.get_by_role("menuitemradio", name=MOCK_MODEL_ID).click()
    dialog_name_box(creating).fill(name)
    creating.get_by_role("textbox", name="Instructions").fill(prompt)
    with page.expect_response(
        lambda response: (
            response.request.method == "POST" and response.url.endswith("/automations/create")
        )
    ) as created:
        creating.get_by_role("button", name="Create", exact=True).click()
    assert created.value.status == 200, created.value.text()
    expect(creating).to_be_hidden()

    stored = created.value.json()
    try:
        row = panel.get_by_role("list", name="Automations").get_by_role("listitem")
        expect(row.filter(has_text=name)).to_contain_text("Not run yet")
        assert (stored["folder_id"], automations.action_of(stored)["prompt"]) == (
            folder_id,
            prompt,
        ), f"the automation made on the folder page did not land in the folder: {stored}"

        row.filter(has_text=name).click()
        opened = automation_page(page)
        expect(opened.get_by_role("textbox", name="Name", exact=True)).to_have_value(name)
        expect(
            property_row(page, "Destination"),
            f"automation editor did not show shared folder {folder_name!r} "
            "(open-webui/open-webui#36499)",
        ).to_contain_text(folder_name)

        owners_page = page_for(owner, path=f"/folders/{folder_id}")
        _expect_overview_automation(owners_page, name)
        expect(_automations_link(owners_page)).to_contain_text("1")
        expect(
            _show_automations(owners_page).get_by_role("listitem").filter(has_text=name)
        ).to_be_visible()
    finally:
        with writer.client() as client:
            client.delete(f"/api/v1/automations/{stored['id']}/delete")


def test_a_writing_member_runs_the_folders_automation_and_a_reader_sees_the_run(
    page_for, make_user, upstream, automations_allowed
):
    owner, writer, reader = make_user(), make_user(), make_user()
    folder_id = _folder(owner)
    folder_name = _folder_name(owner, folder_id)
    _share(owner, folder_id, writer, reader)
    name = f"Ferry count {uuid.uuid4().hex[:4]}"

    with _automation(owner, folder_id, name) as automation:
        upstream.queue(
            reply.text(
                "Four ferries.", match=reply.answering(automations.action_of(automation)["prompt"])
            )
        )
        page = page_for(writer, path=f"/folders/{folder_id}")
        _expect_overview_automation(page, name)
        opened = _open_from_section(page, name)
        expect(
            property_row(page, "Destination"),
            f"automation editor did not show shared folder {folder_name!r} "
            "(open-webui/open-webui#36499)",
        ).to_contain_text(folder_name)
        expect_no_runs(page)
        opened.get_by_role("button", name="Run now", exact=True).click()
        expect(page.get_by_text("Automation triggered")).to_be_visible()
        _wait_for_run(writer, automation["id"])
        page.reload()
        show_run_history(page)
        expect(run_entries(page)).to_have_count(1)
        expect(run_entries(page)).to_contain_text("Ran")

        readers_page = page_for(reader, path=f"/folders/{folder_id}")
        _expect_overview_automation(readers_page, name)
        readers_view = _open_from_section(readers_page, name)
        expect(
            property_row(readers_page, "Destination"),
            f"automation editor did not show shared folder {folder_name!r} for reader "
            "(open-webui/open-webui#36499)",
        ).to_contain_text(folder_name)
        show_run_history(readers_page)
        expect(run_entries(readers_page)).to_have_count(1)
        expect(run_entries(readers_page)).to_contain_text("Ran")
        expect(readers_view.get_by_role("button", name="Run now")).to_have_count(0)
