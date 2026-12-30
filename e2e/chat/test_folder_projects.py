"""Journey: chat folders as projects, from the sidebar and the folder page.

A person creates a folder and a subfolder in the sidebar, gives a folder a system prompt, a
knowledge base and an uploaded file in its settings, drags chats into, between and out of
folders, renames and deletes folders, opens a folder's page and folds folders open and shut.
A pinned chat that also sits in a folder, dragged onto Chats or onto Pinned, lands there with the
stored pinned state that section means (open-webui/open-webui#31368, issue #31367).
A folder's icon, picked on its page, shows on its sidebar row, and a background image uploaded
in its edit dialog shows behind the folder page; both are stored and survive a reload.
Each outcome is read back from what the server stored or after a reload, and the folder's
settings from the request the scripted provider receives for a new chat started in the folder.

Discriminates: passes on the dev a5bc78300 build; in a frontend copy of the dev 176d31d1d build
each test fails, one edit each: the subfolder dialog creating at the top level, the folder dialog
saving without its prompt and files, a chat dropped on a folder not being moved, the in-place
rename saving the old name, the delete confirmation inverting its checkbox (both delete tests), a
chat started on the folder page sent without the folder, the expand toggle not being saved, the
icon pick saved empty and the edit dialog saving without the background image. In the a5bc78300
build with #31368 reverted, the pinned chat dropped on Chats stays under Pinned and the one
dropped on Pinned ends unpinned.
The icon test is red on dev 4acf39ec2: since the folder page was rebuilt in 06491f013, an icon
picked there is stored and shown on the page, but the sidebar keeps showing the folder without it
until a reload. It passes on dev 3bfc168d6.
The folder settings test was retargeted for 8d0ff76f2, whose folder dialog picks knowledge and
uploads files in its Knowledge picker: it passes on dev 76ad6f97c (3 of 3) and fails in a build of
it whose folder dialog saves without its files. Retargeted again for 70e4b9a52, which moves the
prompt and the knowledge under the dialog's Advanced section, and 003c9e085, which hands the model
the folder's knowledge in a context round of its own.

The in-place rename test also pins open-webui/open-webui#31582, fixed by PR #31584: pressing Enter
saved the folder twice, so two update requests and two "Folder updated successfully" toasts
followed one rename. It fails on dev 176d31d1d. It also pins open-webui/open-webui#34986: since
dev a0cc08f1f the first click of the double click opens the folder page, which takes the focus, so
the rename box closes with the old name before anything is typed. It fails on dev 9d19883f1.

New Chat in a folder's sidebar menu (0512f1b37) opens the folder's page, and the chat sent from
there is stored in the folder. With a folder's page open, deleting a different folder from the
sidebar left the address on the open folder but showed the plain new chat screen, and a chat sent
there was filed nowhere (open-webui/open-webui#32697, issue #32696, fix db9aa8c9c). In the
pre-fix build of the 0.12.4 changes (both commits reverted) the New Chat test finds no such entry
and the delete test sees the folder page gone; both pass on dev with the fixes.

Since the folder caching of 0.13.4 a folder's page and its sidebar row show the chats already
loaded and refresh them in the background, and both lists follow a chat renamed, archived or
deleted from the sidebar at once, without a reload; folded shut and open again, the sidebar folder
lists the chats it holds now. Passes on dev 485103cde; in a frontend build whose folder lists ignore
the updates sent after a chat changes it fails (the archived chat stays listed).
Creating a subfolder from a collapsed folder's menu opens the folder and saves it open
(open-webui/open-webui#35283, issue #35282); the subfolder test fails in the build of 4354c061d,
just before the fix, where the parent stays shut.
Since dev ccc46ec0c a folder's page opens on its Overview, so the tests that read its chat list
switch to its Chats tab first.
The Overview's chat list was empty on a folder's first open after the app loaded, and a chat
renamed, archived or deleted in the sidebar stayed listed there as it was
(open-webui/open-webui#35734). The Overview test fails on the dev 22fbeabe5 build (no chats on
the first open) and passes on that build with the fix patched in by hand.
Since 0.14.0 the folder Overview also edits its summary and description inline, shows collapsible
sections for its chats, library items, default models and knowledge plus a right-hand rail with
Go to links and subfolders, and navigates to each linked section or subfolder.
The icon test was retargeted for 2a48bc7ee, which names each emoji in the picker by its short
code: passes on dev 40dfd56cc.
Retargeted for e33dd03dbb: Pinned is a top-level sidebar section orthogonal to folders, so dragging
a folder chat onto Pinned pins it while keeping it in its folder, and dragging it onto Pinned again
leaves both states unchanged.
Retargeted for 5cf25346cc: the folder Overview groups notes under its Library section and removed
Go to -> Chats from the right-hand rail.
Since 95fc14c6b3 / 75c280abbb a new chat's composer offers a Folder menu ("Choose a folder") to
search and pick an existing folder, clear it back to "No folder" or create a new folder inline
whose settings apply when the first message is sent. Passes on dev 6d6b9a4720 and fails in a
backend copy where `create_new_chat` drops `folder_id` (the provider receives no folder system
prompt and the chat is stored unfiled).
"""

from __future__ import annotations

import base64
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.image_engines import PNG_BASE64
from harness.knowledge_bases import knowledge_base
from harness.upstream import MOCK_MODEL_ID
from utils.chat_surface import open_chat_tab_from
from utils.chat_ui import expect_reply, send
from utils.emoji_picker import pick_emoji
from utils.folder_page import folder_chat, folder_page, folder_tab, show_folder_section
from utils.sidebar_chats import chat_menu
from utils.sidebar_chats import chat_row as sidebar_chat_row
from utils.sidebar_folders import (
    click_folder_menu_button,
    drag,
    folder_link,
    folder_row,
    open_advanced,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SYSTEM_PROMPT = "Answer as the harbour master of Port Ellen."


def create_folder(owner, name: str, parent_id: str | None = None) -> str:
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json={"name": name, "parent_id": parent_id})
    assert created.status_code == 200, created.text
    return created.json()["id"]


def expand_folder(owner, folder_id: str) -> None:
    with owner.client() as client:
        expanded = client.post(
            f"/api/v1/folders/{folder_id}/update/expanded", json={"is_expanded": True}
        )
    assert expanded.status_code == 200, expanded.text


def create_chat(owner, title: str, folder_id: str | None = None) -> str:
    with owner.client() as client:
        created = client.post(
            "/api/v1/chats/new", json={"chat": {"title": title}, "folder_id": folder_id}
        )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def stored_folders(owner) -> dict[str, dict]:
    with owner.client() as client:
        listed = client.get("/api/v1/folders/")
    assert listed.status_code == 200, listed.text
    return {folder["name"]: folder for folder in listed.json()}


def stored_folder(owner, folder_id: str) -> dict:
    with owner.client() as client:
        found = client.get(f"/api/v1/folders/{folder_id}")
    assert found.status_code == 200, found.text
    return found.json()


def stored_chat(owner, chat_id: str) -> dict | None:
    with owner.client() as client:
        found = client.get(f"/api/v1/chats/{chat_id}")
    return found.json() if found.status_code == 200 else None


def open_sidebar(page: Page) -> Locator:
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    show_folders(sidebar)
    return sidebar


def show_folders(sidebar: Locator) -> None:
    section = sidebar.get_by_role("button", name="Folders", exact=True)
    expect(section).to_be_visible()
    if section.get_attribute("aria-expanded") != "true":
        section.click()


def reloaded(sidebar: Locator) -> Locator:
    sidebar.page.reload()  # the sidebar stays open
    show_folders(sidebar)
    return sidebar


def expand_toggle(sidebar: Locator, name: str) -> Locator:
    return folder_row(sidebar, name).get_by_role("button").first


def folder_menu(sidebar: Locator, name: str) -> Locator:
    """Open the "More" menu on the folder's row, a tooltip-only button shown on hover."""
    row = folder_row(sidebar, name)
    click_folder_menu_button(row)
    return sidebar.page.get_by_role("menu")


def folder_content(sidebar: Locator, folder_id: str) -> Locator:
    """The folder's row with everything filed under it."""
    row = sidebar.locator(f"#folder-{folder_id}-button")
    return row.locator("xpath=ancestor::div[@draggable][1]")


def chat_row(scope: Locator, title: str) -> Locator:
    return scope.get_by_role("link", name=title)


def submit_folder_dialog(page: Page, name: str) -> None:
    dialog = page.get_by_role("dialog")
    dialog.get_by_placeholder("Enter folder name").fill(name)
    dialog.get_by_role("button", name="Save").click()


def test_a_folder_and_a_subfolder_created_in_the_sidebar_are_kept(page_for, make_user):
    owner = make_user()
    page = page_for(owner)
    sidebar = open_sidebar(page)

    sidebar.get_by_role("button", name="New Folder").click()
    submit_folder_dialog(page, "Garden")
    expect(folder_row(sidebar, "Garden")).to_be_visible()
    folder_menu(sidebar, "Garden").get_by_role("menuitem", name="Create Folder").click()
    with page.expect_response(re.compile("/update/expanded$")) as expanded:
        submit_folder_dialog(page, "Seeds")
        expect(page.get_by_text("Folder created successfully")).to_be_visible()
        expect(
            folder_row(sidebar, "Seeds"), "the collapsed parent stayed shut over its new subfolder"
        ).to_be_visible()
    assert expanded.value.ok, expanded.value.text()

    folders = stored_folders(owner)
    assert folders["Seeds"]["parent_id"] == folders["Garden"]["id"]
    assert folders["Garden"]["is_expanded"], "the parent opened for its subfolder was saved shut"
    reloaded(sidebar)
    expect(folder_row(sidebar, "Seeds")).to_be_visible()
    expand_toggle(sidebar, "Garden").click()
    expect(folder_row(sidebar, "Seeds")).to_have_count(0)


def test_the_folder_settings_reach_a_new_chat_started_in_the_folder(
    page_for, make_user, admin, upstream
):
    owner = make_user()
    folder_id = create_folder(owner, "Harbour")
    base_name = f"Tide tables {uuid.uuid4().hex[:8]}"
    readable = [{"principal_type": "user", "principal_id": owner.id, "permission": "read"}]
    with admin.client() as client, knowledge_base(client, base_name, readable) as knowledge_id:
        page = page_for(owner)
        sidebar = open_sidebar(page)
        folder_menu(sidebar, "Harbour").get_by_role("menuitem", name="Edit").click()
        dialog = page.get_by_role("dialog", name="Edit Folder", exact=True)
        open_advanced(dialog)
        dialog.get_by_placeholder(re.compile("Write your model system prompt")).fill(SYSTEM_PROMPT)
        dialog.get_by_role("button", name=re.compile("^Knowledge")).and_(
            dialog.locator("button[aria-expanded]")
        ).click()
        knowledge = page.get_by_role("dialog", name="Knowledge", exact=True)
        knowledge.get_by_placeholder("Search knowledge").fill(base_name)
        knowledge.get_by_role("menuitem", name=base_name).click()
        expect(dialog.get_by_text(base_name)).to_be_visible()
        with page.expect_file_chooser() as chooser:
            knowledge.get_by_role("menuitem", name="Upload Files").click()
        chooser.value.set_files(
            files=[{"name": "moorings.txt", "mimeType": "text/plain", "buffer": b"Berth 4."}]
        )
        expect(dialog.get_by_text("moorings.txt")).to_be_visible()
        expect(page.get_by_text("Uploading")).to_have_count(0)
        knowledge.get_by_role("menuitem", name="Done").click()
        dialog.get_by_role("button", name="Save").click()
        expect(page.get_by_text("Folder updated successfully")).to_be_visible()

        saved = stored_folder(owner, folder_id)["data"] or {}
        assert saved.get("system_prompt") == SYSTEM_PROMPT
        files = saved.get("files") or []
        attached = {(item["type"], item.get("name")): item["id"] for item in files}
        assert attached[("collection", base_name)] == knowledge_id
        file_id = attached[("file", "moorings.txt")]

        folder_link(sidebar, "Harbour").click()
        expect(page).to_have_url(re.compile(f"/folders/{folder_id}"))
        upstream.queue(reply.text("High tide at noon", match=reply.answering("when is high tide?")))
        send(page, "when is high tide?")
        expect_reply(page, "High tide at noon")
        expect(page).to_have_url(re.compile("/c/"))

    [request] = [r for r in upstream.chat_requests() if reply.answering("when is high tide?")(r)]
    system = "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")
    assert system.startswith(SYSTEM_PROMPT), system
    # since 7c9c4dd20d (#37396) the folder's knowledge reaches the model as a user context block
    [knowledge] = reply.context_results(request, "list_attached_knowledge")
    assert f'type="collection" id="{knowledge_id}"' in knowledge, knowledge
    assert f'type="file" id="{file_id}"' in knowledge, knowledge
    chat_id = page.url.rsplit("/", 1)[-1]
    assert stored_chat(owner, chat_id)["folder_id"] == folder_id


def test_a_chat_dragged_into_between_and_out_of_folders_lands_each_time(page_for, make_user):
    owner = make_user()
    folder_ids = {name: create_folder(owner, name) for name in ("Alpha", "Beta")}
    for folder_id in folder_ids.values():
        expand_folder(owner, folder_id)
    chat_id = create_chat(owner, "Loose ends")
    page = page_for(owner)
    sidebar = open_sidebar(page)
    expect(sidebar.get_by_text("No chats")).to_have_count(2)

    for name, folder_id in folder_ids.items():
        with page.expect_response(re.compile(f"/api/v1/chats/{chat_id}/folder")):
            drag(page, chat_row(sidebar, "Loose ends"), folder_row(sidebar, name))
        expect(chat_row(folder_content(sidebar, folder_id), "Loose ends")).to_be_visible()
        expect(chat_row(sidebar, "Loose ends")).to_have_count(1)
        assert stored_chat(owner, chat_id)["folder_id"] == folder_id

    chats_section = sidebar.get_by_role("button", name="Chats", exact=True)
    with page.expect_response(re.compile(f"/api/v1/chats/{chat_id}/folder")):
        drag(page, chat_row(sidebar, "Loose ends"), chats_section)
    expect(sidebar.get_by_text("No chats")).to_have_count(2)
    expect(chat_row(sidebar, "Loose ends")).to_have_count(1)
    assert stored_chat(owner, chat_id)["folder_id"] is None


def pinned_section(sidebar: Locator) -> Locator:
    """The Pinned section's list in the sidebar."""
    return sidebar.locator("#sidebar-pinned-content")


def pin_chat(owner, chat_id: str) -> None:
    with owner.client() as client:
        pinned = client.post(f"/api/v1/chats/{chat_id}/pin")
    assert pinned.status_code == 200, pinned.text


def pinned_and_filed(owner, title: str, folder_id: str) -> str:
    chat_id = create_chat(owner, title, folder_id)
    pin_chat(owner, chat_id)
    stored = stored_chat(owner, chat_id)
    assert (stored["pinned"], stored["folder_id"]) == (True, folder_id)
    return chat_id


@pytest.mark.regression
def test_a_pinned_chat_in_a_folder_dragged_onto_chats_is_unpinned_and_listed_there(
    page_for, make_user
):
    owner = make_user()
    folder_id = create_folder(owner, "Alpha")
    expand_folder(owner, folder_id)
    chat_id = pinned_and_filed(owner, "Pinned and filed", folder_id)
    sidebar = open_sidebar(page_for(owner))
    pinned = pinned_section(sidebar)
    expect(chat_row(pinned, "Pinned and filed")).to_be_visible()

    drag(
        sidebar.page,
        chat_row(pinned, "Pinned and filed"),
        sidebar.get_by_role("button", name="Chats", exact=True),
    )

    chats_content = sidebar.locator("#sidebar-chats-content")
    expect(
        sidebar.get_by_role("button", name="Pinned", exact=True),
        "the chat dropped on Chats stayed under Pinned (open-webui/open-webui#31367)",
    ).to_have_count(0)
    expect(chat_row(chats_content, "Pinned and filed")).to_be_visible()
    stored = stored_chat(owner, chat_id)
    assert stored["pinned"] is False, "the chat dropped on Chats is still pinned (#31367)"
    assert stored["folder_id"] is None
    reloaded(sidebar)
    expect(chat_row(chats_content, "Pinned and filed")).to_be_visible()


@pytest.mark.regression
def test_a_chat_in_a_folder_dragged_onto_pinned_is_pinned_and_kept_in_its_folder(
    page_for, make_user
):
    owner = make_user()
    folder_id = create_folder(owner, "Alpha")
    expand_folder(owner, folder_id)
    anchor_id = create_chat(owner, "Anchor")
    pin_chat(owner, anchor_id)
    chat_id = create_chat(owner, "Filed chat", folder_id)
    sidebar = open_sidebar(page_for(owner))
    pinned = pinned_section(sidebar)
    in_folder = folder_content(sidebar, folder_id)
    expect(chat_row(pinned, "Anchor")).to_be_visible()
    expect(chat_row(in_folder, "Filed chat")).to_be_visible()
    expect(chat_row(pinned, "Filed chat")).to_have_count(0)

    pinned_button = sidebar.get_by_role("button", name="Pinned", exact=True)
    with sidebar.page.expect_response(re.compile(f"/api/v1/chats/{chat_id}/pin$")) as pin_res:
        drag(sidebar.page, chat_row(in_folder, "Filed chat"), pinned_button)
    assert pin_res.value.ok, pin_res.value.text()

    expect(chat_row(pinned, "Filed chat")).to_be_visible()
    expect(chat_row(in_folder, "Filed chat")).to_be_visible()
    stored = stored_chat(owner, chat_id)
    assert stored["pinned"] is True, "the folder chat dropped on Pinned was not pinned"
    assert stored["folder_id"] == folder_id, (
        "dropping a folder chat on Pinned removed it from its folder"
    )

    # Dropping an already-pinned folder chat on Pinned is a no-op and keeps both states.
    with sidebar.page.expect_response(
        lambda res: res.request.method == "GET" and res.url.endswith(f"/api/v1/chats/{chat_id}")
    ) as checked:
        drag(sidebar.page, chat_row(in_folder, "Filed chat"), pinned_button)
    assert checked.value.ok, checked.value.text()

    reloaded(sidebar)
    expect(chat_row(pinned_section(sidebar), "Filed chat")).to_be_visible()
    expect(chat_row(folder_content(sidebar, folder_id), "Filed chat")).to_be_visible()
    stored = stored_chat(owner, chat_id)
    assert stored["pinned"] is True, "re-dropping a pinned chat on Pinned unpinned it"
    assert stored["folder_id"] == folder_id, (
        "re-dropping a pinned folder chat on Pinned removed it from its folder"
    )


def test_a_folder_renamed_in_place_keeps_its_new_name(page_for, make_user):
    owner = make_user()
    folder_id = create_folder(owner, "Drafts")
    update_path = f"/api/v1/folders/{folder_id}/update"
    sidebar = open_sidebar(page_for(owner))

    folder_link(sidebar, "Drafts").dblclick()
    updates = []
    sidebar.page.on(
        "request",
        lambda request: updates.append(request) if request.url.endswith(update_path) else None,
    )
    rename_input = sidebar.get_by_role("textbox")
    rename_input.fill("Final copies")
    rename_input.press("Enter")
    toasts = sidebar.page.get_by_text("Folder updated successfully")
    expect(toasts.first).to_be_visible()
    expect(toasts, "one rename showed several toasts (open-webui/open-webui#31582)").to_have_count(
        1
    )
    assert len(updates) == 1, (
        f"one rename saved the folder {len(updates)} times (open-webui/open-webui#31582)"
    )

    assert stored_folder(owner, folder_id)["name"] == "Final copies"
    reloaded(sidebar)
    expect(folder_row(sidebar, "Final copies")).to_be_visible()
    expect(folder_row(sidebar, "Drafts")).to_have_count(0)


def delete_from_the_sidebar(sidebar: Locator, name: str, delete_contents: bool) -> None:
    folder_menu(sidebar, name).get_by_role("menuitem", name="Delete").click()
    dialog = sidebar.page.get_by_role("dialog", name="Delete folder?")
    expect(dialog.get_by_text(f'Are you sure you want to delete "{name}"?')).to_be_visible()
    checkbox = dialog.get_by_role("checkbox")
    expect(checkbox).to_be_checked()  # deleting the contents is the default
    checkbox.set_checked(delete_contents)
    dialog.get_by_role("button", name="Confirm").click()
    expect(sidebar.page.get_by_text("Folder deleted successfully")).to_be_visible()


@pytest.fixture
def filed_owner(make_user):
    """An account with a folder "Trips" holding a chat and a subfolder holding another.

    Returns the account and the ids of the two chats.
    """
    owner = make_user()
    folder_id = create_folder(owner, "Trips")
    subfolder_id = create_folder(owner, "Spring", parent_id=folder_id)
    chat_ids = [
        create_chat(owner, "Ferry times", folder_id),
        create_chat(owner, "Hostel list", subfolder_id),
    ]
    return owner, chat_ids


def test_deleting_a_folder_with_its_contents_deletes_its_chats_and_subfolders(
    page_for, filed_owner
):
    owner, chat_ids = filed_owner
    anchor = "Unfiled anchor"
    create_chat(owner, anchor)
    sidebar = open_sidebar(page_for(owner))

    delete_from_the_sidebar(sidebar, "Trips", delete_contents=True)

    expect(folder_row(sidebar, "Trips")).to_have_count(0)
    assert stored_folders(owner) == {}
    assert [stored_chat(owner, chat_id) for chat_id in chat_ids] == [None, None]
    reloaded(sidebar)
    expect(chat_row(sidebar, anchor)).to_be_visible()
    expect(chat_row(sidebar, "Ferry times")).to_have_count(0)


def test_deleting_a_folder_but_not_its_contents_moves_its_chats_to_the_chat_list(
    page_for, filed_owner
):
    owner, chat_ids = filed_owner
    sidebar = open_sidebar(page_for(owner))

    delete_from_the_sidebar(sidebar, "Trips", delete_contents=False)

    expect(folder_row(sidebar, "Trips")).to_have_count(0)
    assert stored_folders(owner) == {}
    stored = [stored_chat(owner, chat_id) for chat_id in chat_ids]
    assert None not in stored, "the chats were deleted along with the folder"
    assert [chat["folder_id"] for chat in stored] == [None, None]
    expect(chat_row(sidebar, "Ferry times")).to_be_visible()
    expect(chat_row(sidebar, "Hostel list")).to_be_visible()


def test_the_folder_page_lists_its_chats_and_files_a_new_chat_there(page_for, make_user, upstream):
    owner = make_user()
    folder_id = create_folder(owner, "Recipes")
    filed_chat_id = create_chat(owner, "Bread starter", folder_id)
    create_chat(owner, "Unfiled musings")
    page = page_for(owner, path=f"/folders/{folder_id}")
    show_folder_section(page, "Chats")

    expect(page.get_by_text("Recipes", exact=True).first).to_be_visible()
    expect(folder_chat(page, "Bread starter")).to_have_attribute("href", f"/c/{filed_chat_id}")
    expect(folder_chat(page, "Unfiled musings")).to_have_count(0)

    upstream.queue(reply.text("Knead for ten minutes", match=reply.answering("how long to knead?")))
    send(page, "how long to knead?")
    expect_reply(page, "Knead for ten minutes")
    expect(page).to_have_url(re.compile("/c/"))
    new_chat_id = page.url.rsplit("/", 1)[-1]
    assert stored_chat(owner, new_chat_id)["folder_id"] == folder_id

    page.goto(f"/folders/{folder_id}")
    # since 1fbb42be9 a folder opens on the tab it was left on, here the new chat; the folder's tab
    # names its open section after the folder since ccc46ec0c
    page.get_by_role("tab", name=re.compile("^Recipes")).click()
    show_folder_section(page, "Chats")
    expect(folder_chat(page, "how long to knead?")).to_have_attribute("href", f"/c/{new_chat_id}")


@pytest.mark.regression
def test_new_chat_in_a_folders_menu_starts_a_chat_filed_in_that_folder(
    page_for, make_user, upstream
):
    """New Chat from another page opened no new chat tab: open-webui/open-webui#35002."""
    # the folder menu's New Chat entry, added in 0512f1b37
    owner = make_user()
    folder_id = create_folder(owner, "Voyages")
    page = page_for(owner)
    sidebar = open_sidebar(page)

    new_chat = folder_menu(sidebar, "Voyages").get_by_role("menuitem", name="New Chat")
    expect(new_chat, "the folder's menu has no New Chat entry").to_be_visible()
    # since 06b47d455 the folder opens as the page's tab and the new chat in a tab beside it
    chat = open_chat_tab_from(page, new_chat, place="folder chat")
    expect(page.get_by_role("tab", name=re.compile("^New Chat"))).to_have_attribute(
        "aria-selected", "true"
    )
    expect(page.get_by_role("tab", name="Voyages", exact=True)).to_be_visible()

    question = f"where do we sail next? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Due north", match=reply.answering(question)))
    send(chat, question)
    expect_reply(chat, "Due north")
    expect(page).to_have_url(re.compile("/c/"))
    chat_id = page.url.rsplit("/", 1)[-1]
    assert stored_chat(owner, chat_id)["folder_id"] == folder_id, (
        "the chat started from the folder menu's New Chat was not filed in the folder"
    )


@pytest.mark.regression
def test_new_chat_in_a_folders_menu_opens_a_tab_beside_a_chat_of_that_folder(
    page_for, make_user, upstream
):
    """New Chat from the folder's menu did nothing while its chat was open
    (open-webui/open-webui#35002).
    """
    owner = make_user()
    folder_id = create_folder(owner, "Voyages")
    chat_id = create_chat(owner, "Harbour list", folder_id)
    page = page_for(owner, path=f"/c/{chat_id}")
    expect(page.get_by_role("tab", name="Voyages", exact=True)).to_be_visible()
    sidebar = open_sidebar(page)

    new_chat = folder_menu(sidebar, "Voyages").get_by_role("menuitem", name="New Chat")
    chat = open_chat_tab_from(page, new_chat, place="folder chat")
    expect(page.get_by_role("tab", name=re.compile("^New Chat"))).to_have_attribute(
        "aria-selected", "true"
    )

    question = f"which harbour first? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Lisbon", match=reply.answering(question)))
    send(chat, question)
    expect_reply(chat, "Lisbon")
    expect(page).not_to_have_url(re.compile(f"/c/{chat_id}$"))
    new_chat_id = page.url.rsplit("/", 1)[-1]
    assert new_chat_id != chat_id, "the question went into the open chat, not a new one"
    assert stored_chat(owner, new_chat_id)["folder_id"] == folder_id, (
        "the chat started from the folder menu's New Chat was not filed in the folder"
    )


@pytest.mark.regression
def test_deleting_another_folder_keeps_the_open_folders_page(page_for, make_user, upstream):
    # open-webui/open-webui#32697 (issue #32696), fix db9aa8c9c
    owner = make_user()
    folder_id = create_folder(owner, "Recipes")
    create_chat(owner, "Bread starter", folder_id)
    create_folder(owner, "Old drafts")
    page = page_for(owner, path=f"/folders/{folder_id}")
    folder_icon = page.get_by_label("Change folder icon")
    expect(folder_icon).to_be_visible()
    sidebar = open_sidebar(page)

    delete_from_the_sidebar(sidebar, "Old drafts", delete_contents=True)

    expect(folder_row(sidebar, "Old drafts")).to_have_count(0)
    expect(page).to_have_url(re.compile(f"/folders/{folder_id}$"))
    expect(
        folder_icon, "deleting another folder closed the open folder's page (#32696)"
    ).to_be_visible()
    show_folder_section(page, "Chats")
    expect(folder_chat(page, "Bread starter")).to_be_visible()
    question = f"how long to prove? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Two hours", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Two hours")
    expect(page).to_have_url(re.compile("/c/"))
    chat_id = page.url.rsplit("/", 1)[-1]
    assert stored_chat(owner, chat_id)["folder_id"] == folder_id, (
        "a chat started on the open folder's page after deleting another folder was not filed in it"
    )


def test_a_folder_stays_open_or_shut_across_reloads(page_for, make_user):
    owner = make_user()
    folder_id = create_folder(owner, "Letters")
    create_chat(owner, "Dear Ada", folder_id)
    sidebar = open_sidebar(page_for(owner))
    expect(folder_row(sidebar, "Letters")).to_be_visible()
    expect(chat_row(sidebar, "Dear Ada")).to_have_count(0)

    with sidebar.page.expect_response(re.compile(f"/folders/{folder_id}/update/expanded")):
        expand_toggle(sidebar, "Letters").click()
    expect(chat_row(sidebar, "Dear Ada")).to_be_visible()
    assert stored_folder(owner, folder_id)["is_expanded"] is True
    reloaded(sidebar)
    expect(chat_row(sidebar, "Dear Ada")).to_be_visible()

    with sidebar.page.expect_response(re.compile(f"/folders/{folder_id}/update/expanded")):
        expand_toggle(sidebar, "Letters").click()
    expect(chat_row(sidebar, "Dear Ada")).to_have_count(0)
    assert stored_folder(owner, folder_id)["is_expanded"] is False
    reloaded(sidebar)
    expect(folder_row(sidebar, "Letters")).to_be_visible()
    expect(chat_row(sidebar, "Dear Ada")).to_have_count(0)


def test_a_folders_icon_and_background_image_show_and_are_stored(page_for, make_user, tmp_path):
    """Emoji picked on the folder page missing from the sidebar row: open-webui/open-webui#34374.

    Fix branch Classic298:fix/folder-icon-sidebar.
    """
    owner = make_user()
    folder_id = create_folder(owner, "Seascapes")
    picture = tmp_path / "backdrop.png"
    picture.write_bytes(base64.b64decode(PNG_BASE64))
    page = page_for(owner, path=f"/folders/{folder_id}")
    background = page.locator("[style*='background-image']")
    expect(background).to_have_count(0)

    page.get_by_label("Change folder icon").click()
    with page.expect_response(re.compile(f"/folders/{folder_id}/update$")) as saved:
        pick_emoji(page, "anchor")
    assert saved.value.ok, saved.value.text()
    assert stored_folder(owner, folder_id)["meta"]["icon"] == "anchor"
    expect(page.get_by_label("Change folder icon").get_by_alt_text("anchor")).to_be_visible()

    sidebar = open_sidebar(page)
    expect(
        sidebar.locator(f"#folder-{folder_id}-button").get_by_alt_text("anchor"),
        "the sidebar kept showing the folder without the icon picked on its page",
    ).to_be_visible()

    row = sidebar.locator(f"#folder-{folder_id}-button")
    click_folder_menu_button(row)
    page.get_by_role("menu").get_by_role("menuitem", name="Edit").click()
    dialog = page.get_by_role("dialog")
    dialog.locator("#folder-background-image-input").set_input_files(picture)
    expect(dialog.get_by_role("button", name="Reset")).to_be_visible()
    dialog.get_by_role("button", name="Save").click()
    expect(background).to_have_count(1)

    stored = stored_folder(owner, folder_id)["meta"]
    assert stored["icon"] == "anchor", "saving the background dropped the icon"
    assert stored["background_image_url"].startswith("data:image/png;base64,")

    page.reload()
    expect(background).to_have_count(1)
    show_folders(sidebar)
    expect(sidebar.locator(f"#folder-{folder_id}-button").get_by_alt_text("anchor")).to_be_visible()


def test_the_folder_lists_follow_a_rename_an_archive_and_a_delete_at_once(page_for, make_user):
    owner = make_user()
    suffix = uuid.uuid4().hex[:6]
    kept, renamed = f"Ferry times {suffix}", f"Ferry timetable {suffix}"
    archived, deleted = f"Old tides {suffix}", f"Wrong berth {suffix}"
    folder_id = create_folder(owner, "Logbook")
    expand_folder(owner, folder_id)
    for title in (kept, archived, deleted):
        create_chat(owner, title, folder_id)
    page = page_for(owner, path=f"/folders/{folder_id}")
    show_folder_section(page, "Chats")
    sidebar = open_sidebar(page)
    in_folder = folder_content(sidebar, folder_id)
    for title in (kept, archived, deleted):
        expect(folder_chat(page, title)).to_be_visible()
        expect(sidebar_chat_row(in_folder, title)).to_be_visible()

    chat_menu(sidebar, kept).get_by_role("menuitem", name="Rename").click()
    expect(sidebar.get_by_role("textbox", name="Rename")).to_be_focused()
    page.keyboard.press("Control+A")
    page.keyboard.type(renamed)
    # wait for the sidebar's folder refresh so equal-timestamp chats stop shifting rows
    with page.expect_response(
        re.compile(rf"/api/v1/folders/{folder_id}/shared/chats\?page=1$")
    ) as refreshed:
        page.keyboard.press("Enter")
    assert refreshed.value.ok, refreshed.value.text()
    expect(sidebar_chat_row(in_folder, renamed)).to_be_visible()
    chat_menu(sidebar, archived).get_by_role("menuitem", name="Archive").click()
    expect(sidebar_chat_row(in_folder, archived)).to_have_count(0)
    chat_menu(sidebar, deleted).get_by_role("menuitem", name="Delete").click()
    page.get_by_role("dialog", name="Delete chat?").get_by_role("button", name="Confirm").click()

    expect(folder_chat(page, renamed)).to_be_visible()
    expect(sidebar_chat_row(in_folder, renamed)).to_be_visible()
    for title in (kept, archived, deleted):
        expect(folder_chat(page, title)).to_have_count(0)
        expect(sidebar_chat_row(in_folder, title)).to_have_count(0)

    with page.expect_response(re.compile(f"/folders/{folder_id}/update/expanded")):
        expand_toggle(sidebar, "Logbook").click()
    expect(sidebar_chat_row(in_folder, renamed)).to_have_count(0)
    with page.expect_response(re.compile(f"/folders/{folder_id}/update/expanded")):
        expand_toggle(sidebar, "Logbook").click()
    expect(sidebar_chat_row(in_folder, renamed)).to_be_visible()
    expect(sidebar_chat_row(in_folder, archived)).to_have_count(0)


@pytest.mark.regression
def test_the_folder_overview_lists_its_chats_and_follows_a_rename_an_archive_and_a_delete(
    page_for, make_user
):
    """The Overview listed no chats on a folder's first open and kept chats changed in the
    sidebar as they were: open-webui/open-webui#35734."""
    owner = make_user()
    suffix = uuid.uuid4().hex[:6]
    kept, renamed = f"Ferry times {suffix}", f"Ferry timetable {suffix}"
    archived, deleted = f"Old tides {suffix}", f"Wrong berth {suffix}"
    folder_id = create_folder(owner, "Logbook")
    expand_folder(owner, folder_id)
    for title in (kept, archived, deleted):
        create_chat(owner, title, folder_id)
    page = page_for(owner, path=f"/folders/{folder_id}")
    expect(folder_tab(page, "Overview")).to_have_attribute("aria-selected", "true")
    for title in (kept, archived, deleted):
        expect(
            folder_chat(page, title),
            f"the folder's Overview did not list {title!r} on its first open (open-webui#35734)",
        ).to_be_visible()
    sidebar = open_sidebar(page)
    in_folder = folder_content(sidebar, folder_id)

    chat_menu(sidebar, kept).get_by_role("menuitem", name="Rename").click()
    expect(sidebar.get_by_role("textbox", name="Rename")).to_be_focused()
    page.keyboard.press("Control+A")
    page.keyboard.type(renamed)
    # wait for the sidebar's folder refresh so equal-timestamp chats stop shifting rows
    with page.expect_response(
        re.compile(rf"/api/v1/folders/{folder_id}/shared/chats\?page=1$")
    ) as refreshed:
        page.keyboard.press("Enter")
    assert refreshed.value.ok, refreshed.value.text()
    expect(sidebar_chat_row(in_folder, renamed)).to_be_visible()
    chat_menu(sidebar, archived).get_by_role("menuitem", name="Archive").click()
    expect(sidebar_chat_row(in_folder, archived)).to_have_count(0)
    chat_menu(sidebar, deleted).get_by_role("menuitem", name="Delete").click()
    page.get_by_role("dialog", name="Delete chat?").get_by_role("button", name="Confirm").click()
    for title in (kept, archived, deleted):
        expect(sidebar_chat_row(in_folder, title)).to_have_count(0)

    expect(
        folder_chat(page, renamed),
        "the Overview did not show the chat renamed in the sidebar (open-webui#35734)",
    ).to_be_visible()
    for title, change in ((kept, "renamed"), (archived, "archived"), (deleted, "deleted")):
        expect(
            folder_chat(page, title),
            f"the Overview still listed {title!r} after it was {change} in the sidebar "
            "(open-webui#35734)",
        ).to_have_count(0)


def test_the_folder_overview_edits_summary_and_description_inline_and_shows_summary_sections(
    page_for, make_user, admin
):
    owner = make_user()
    tag = uuid.uuid4().hex[:6]
    folder_id = create_folder(owner, f"Harbour Ops {tag}")
    subfolder_name = f"Maintenance {tag}"
    subfolder_id = create_folder(owner, subfolder_name, parent_id=folder_id)
    chat_title = f"Berth schedule {tag}"
    create_chat(owner, chat_title, folder_id)
    note_title = f"Dock checklist {tag}"
    with owner.client() as client:
        created_note = client.post(
            "/api/v1/notes/create",
            json={
                "title": note_title,
                "folder_id": folder_id,
                "data": {"content": {"md": "Inspect bollards."}},
            },
        )
        assert created_note.status_code == 200, created_note.text

    base_name = f"Harbour manual {tag}"
    readable = [{"principal_type": "user", "principal_id": owner.id, "permission": "read"}]
    with admin.client() as client, knowledge_base(client, base_name, readable) as knowledge_id:
        with owner.client() as owner_client:
            configured = owner_client.post(
                f"/api/v1/folders/{folder_id}/update",
                json={
                    "data": {
                        "model_ids": [MOCK_MODEL_ID],
                        "files": [{"type": "collection", "id": knowledge_id, "name": base_name}],
                    }
                },
            )
            assert configured.status_code == 200, configured.text

        page = page_for(owner, path=f"/folders/{folder_id}")
        expect(folder_tab(page, "Overview")).to_have_attribute("aria-selected", "true")
        overview = folder_page(page)

        summary_text = f"Daily berth and tide coordination {tag}."
        description_text = f"Track incoming ferries and dock maintenance {tag}."
        summary_input = overview.get_by_role("textbox", name="Summary", exact=True)
        description_input = overview.get_by_role("textbox", name="Description", exact=True)

        with page.expect_response(re.compile(f"/api/v1/folders/{folder_id}/update$")) as saved_sum:
            summary_input.fill(summary_text)
            summary_input.press("Enter")
        assert saved_sum.value.ok, saved_sum.value.text()
        assert stored_folder(owner, folder_id)["data"]["summary"] == summary_text

        with page.expect_response(re.compile(f"/api/v1/folders/{folder_id}/update$")) as saved_desc:
            description_input.fill(description_text)
            description_input.blur()
        assert saved_desc.value.ok, saved_desc.value.text()
        assert stored_folder(owner, folder_id)["data"]["description"] == description_text

        page.reload()
        expect(folder_tab(page, "Overview")).to_have_attribute("aria-selected", "true")
        expect(overview.get_by_role("textbox", name="Summary", exact=True)).to_have_value(
            summary_text
        )
        expect(overview.get_by_role("textbox", name="Description", exact=True)).to_have_value(
            description_text
        )

        # Edit Folder dialog reflects the description saved inline on the Overview
        overview.get_by_role("complementary").get_by_role(
            "button", name="Edit Folder", exact=True
        ).click()
        edit_dialog = page.get_by_role("dialog", name="Edit Folder")
        expect(edit_dialog.get_by_role("textbox", name="Description", exact=True)).to_have_value(
            description_text
        )
        edit_dialog.get_by_role("button", name="Back", exact=True).click()
        expect(edit_dialog).to_have_count(0)

        # Summary sections show the folder's chats, library, default model, knowledge and subfolders
        expect(folder_chat(page, chat_title)).to_be_visible()
        note_link = overview.get_by_role("link", name=note_title, exact=True)
        expect(note_link).to_be_visible()
        expect(overview.get_by_text(MOCK_MODEL_ID, exact=True)).to_be_visible()
        knowledge_button = overview.get_by_role("button", name=base_name, exact=True)
        expect(knowledge_button).to_be_visible()
        subfolder_link = overview.get_by_role("link", name=subfolder_name, exact=True)
        expect(subfolder_link).to_have_attribute("href", f"/folders/{subfolder_id}")

        # Collapsing a section hides its items and persists across reload
        library_toggle = overview.get_by_role("button", name="Library", exact=True)
        expect(library_toggle).to_have_attribute("aria-expanded", "true")
        library_toggle.click()
        expect(library_toggle).to_have_attribute("aria-expanded", "false")
        expect(note_link).to_have_count(0)
        page.reload()
        expect(overview.get_by_role("button", name="Library", exact=True)).to_have_attribute(
            "aria-expanded", "false"
        )
        expect(note_link).to_have_count(0)
        overview.get_by_role("button", name="Library", exact=True).click()
        expect(note_link).to_be_visible()

        # Clicking a knowledge item jumps to its tab, and a subfolder opens it
        knowledge_button.click()
        expect(folder_tab(page, "Knowledge")).to_have_attribute("aria-selected", "true")
        show_folder_section(page, "Overview")
        subfolder_link.click()
        expect(page).to_have_url(re.compile(f"/folders/{subfolder_id}$"))
        expect(page.get_by_role("heading", name=subfolder_name, exact=True)).to_be_visible()


def test_a_new_chat_picks_clears_and_creates_its_folder_from_the_composer(
    page_for, make_user, upstream
):
    owner = make_user()
    create_folder(owner, "Harbour")
    create_folder(owner, "Shipyard")
    page = page_for(owner)

    choose = page.get_by_role("button", name="Choose a folder", exact=True)
    expect(choose).to_be_visible()
    choose.click()
    folder_dialog = page.get_by_role("dialog", name="Folder", exact=True)
    expect(folder_dialog).to_be_visible()
    expect(folder_dialog.get_by_role("button", name="Harbour", exact=True)).to_be_visible()
    expect(folder_dialog.get_by_role("button", name="Shipyard", exact=True)).to_be_visible()
    expect(folder_dialog.get_by_role("button", name="No folder", exact=True)).to_have_count(0)

    search = folder_dialog.get_by_placeholder("Search folders")
    search.fill("Ship")
    expect(folder_dialog.get_by_role("button", name="Harbour", exact=True)).to_have_count(0)
    expect(folder_dialog.get_by_role("button", name="Shipyard", exact=True)).to_be_visible()

    search.fill("Unmatched")
    expect(folder_dialog.get_by_role("button", name="Shipyard", exact=True)).to_have_count(0)
    expect(folder_dialog.get_by_text("No folders found", exact=True)).to_be_visible()

    search.fill("Harb")
    expect(folder_dialog.get_by_text("No folders found", exact=True)).to_have_count(0)
    folder_dialog.get_by_role("button", name="Harbour", exact=True).click()
    expect(folder_dialog).to_have_count(0)
    picked_harbour = page.get_by_role("button", name="Folder: Harbour", exact=True)
    expect(picked_harbour).to_be_visible()
    expect(choose).to_have_count(0)

    picked_harbour.click()
    expect(folder_dialog).to_be_visible()
    folder_dialog.get_by_role("button", name="No folder", exact=True).click()
    expect(folder_dialog).to_have_count(0)
    expect(choose).to_be_visible()
    expect(picked_harbour).to_have_count(0)

    choose.click()
    expect(folder_dialog).to_be_visible()
    folder_dialog.get_by_role("button", name="New Folder", exact=True).click()
    expect(folder_dialog).to_have_count(0)
    create_dialog = page.get_by_role("dialog", name="Create Folder", exact=True)
    expect(create_dialog).to_be_visible()
    name_input = create_dialog.get_by_placeholder("Enter folder name")
    expect(name_input).to_be_focused()
    name_input.fill("Drydock")
    create_dialog.get_by_role("textbox", name="System Prompt", exact=True).fill(SYSTEM_PROMPT)
    with page.expect_response(
        lambda res: res.request.method == "POST" and res.url.endswith("/api/v1/folders/")
    ) as created_res:
        create_dialog.get_by_role("button", name="Save", exact=True).click()
    assert created_res.value.ok, created_res.value.text()
    expect(create_dialog).to_have_count(0)

    picked_drydock = page.get_by_role("button", name="Folder: Drydock", exact=True)
    expect(
        picked_drydock,
        "creating a folder from the composer did not select it for the new chat",
    ).to_be_visible()
    drydock_id = stored_folders(owner)["Drydock"]["id"]
    saved = stored_folder(owner, drydock_id)["data"] or {}
    assert saved.get("system_prompt") == SYSTEM_PROMPT

    question = f"which berth is open? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text("Berth two is open", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Berth two is open")
    expect(page).to_have_url(re.compile("/c/"))
    expect(picked_drydock).to_have_count(0)
    expect(choose).to_have_count(0)

    [request] = [r for r in upstream.chat_requests() if reply.answering(question)(r)]
    system = "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")
    assert system.startswith(SYSTEM_PROMPT), system
    chat_id = page.url.rsplit("/", 1)[-1]
    assert stored_chat(owner, chat_id)["folder_id"] == drydock_id, (
        "the new chat created with a composer-selected folder was not stored in that folder"
    )
