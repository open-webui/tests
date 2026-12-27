"""Journey: pages open as tabs beside the chat, and a new chat opens Home with tabs of its own.

Since 0.13.4 a page picked from the sidebar (the Library, on its Notes) or from the user menu
(Workspace) opens in a tab of its own beside the chat that is open, which stays in its tab; picking
the page again selects its tab instead of adding one. Calendar, Automations and the Playground open
the same way from the user menu and, once pinned, from the sidebar, each showing its own content in
its tab. A page dragged from the sidebar into the tab bar opens as a tab there, and onto the edge of
the chat it opens in a pane beside it. A note, the notes list or the home page linked in a reply
opens the same way. New
Chat opens Home, which keeps tabs of its own (since 063c00c80): the chat's page tabs stay with the
chat and come back when it is reopened, and a page opened on Home is there again on the next New
Chat. A folder keeps tabs of its own as well and, reopened from the sidebar after leaving it,
comes back as it was left, with the tab last in front still in front.

Discriminates: passes on dev 485103cde. In a frontend copy of it whose sidebar, user menu and note
links navigate in place of opening a tab, all three fail (the chat's tab is gone, no Notes tab
opens); in one whose new chat clears the open tabs, the third fails while the note test passes.
The narrow window test fails on dev d3e87f8b1 (the tabs panel opens over the chat, #34314) and
passes with its fix 468db999e. The Calendar, Automations and Playground tests and the home page
link pass on dev f80a4f782; in a frontend copy of it whose user menu Calendar loads the page in
place of the app the user menu test fails (the chat's tab is gone), whose Automations tab has no
page the sidebar test fails, whose sidebar pages cannot be dragged the sidebar test fails (no tab
from the drop) and whose reply links to the home page are no page tab the link test fails.
The new chat test passes on dev 5d2539555 and fails on dev cd1f6d570, before 063c00c80 gave Home
tabs of its own (the chat's Notes tab was carried onto Home). Its folder steps failed on dev
5fc1b1b59, before ee7846286 made a folder reopened from outside come back as it was left (the
folder's own tab was in front). The tab list test fails on dev ee4b7d5e0, where the Chat actions
and Close Notes buttons sit inside the tab list among the tabs (open-webui/open-webui#36599), and
passes with its fix.

Since 8a0ea3d55 the sidebar's Notes entry is Library, which opens the notes list at /library/notes
in a tab named Notes, and a reply's link to /notes leads there too. Since 9638439e2 an open chat
keeps its own /c/<id> address while a page tab is in front, whereas Home and a folder still show
the page tab's address. The first six tests pass on dev 5168c0b61.

Since 324f48b25b an attachable page open in split screen beside a new chat (such as a note) shows
as an attachment pill in the chat input, flushes unsaved edits before sending and is attached to
the first message, unless dismissed from the composer until another new chat starts. Clicking New
Chat keeps an attachable beside tab open next to the new chat, and opening a new chat tab while
an attachable page is active opens it in the pane beside that page, leaving the page uncovered.

Discriminates: the three split attachment and keep-beside tests pass on dev 324f48b25b (five
sequential runs on default slow mode and two runs in parallel). The first pins the beside note
pill, flushing unsaved note edits before sending and attaching the note to the first message only.
The second pins dismissing the beside pill so the note stays omitted until a new chat starts. The
third pins keeping an attachable note on New Chat while dropping a non-attachable list, and
opening a new chat tab beside an active note with that note attached. No mutated frontend build
was run for these three tests.

A note tab can be closed while the note's live document is still loading (#37128, fix bd2f561214)
without flushing an unsynced editor and failing with "Tab is not connected", while closing a loaded
note tab still flushes unsaved edits. Discriminates: passes on dev 329d62a727; fails before
bd2f561214 (closing the note tab before its live state arrives raises "Tab is not connected" and
keeps the tab open).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from contextlib import contextmanager

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import automations
from harness import upstream as reply
from harness.calendar_api import HOUR_NS, NO_REMINDER, create_event, default_calendar_id, to_ns
from harness.chat_history import seed_chat
from harness.workspace_search import create_note
from utils.cached_chat import this_turns_tool_results
from utils.chat_surface import ChatSurface, enter_chat_text, main_chat, open_sidebar
from utils.chat_ui import (
    REPLY_TIMEOUT_MS,
    chat_input,
    chat_tab_bar,
    expect_reply,
    send,
    split_screen,
)
from utils.page_tabs import home_chat_tab, page_tab
from utils.sidebar_chats import chat_row
from utils.sidebar_folders import folder_link
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

# since 8a0ea3d55 the notes list is a section of the Library, the old /notes leads there
LIBRARY_NOTES = "/library/notes"

CHAT = [
    {"role": "user", "content": "Which ferry crosses to the island?"},
    {"role": "assistant", "content": "The morning ferry leaves from the east pier."},
]


def _tabs(page: Page) -> Locator:
    return page.get_by_role("tablist", name="Tabs").first


def _bar(page: Page) -> Locator:
    # the tab list only names its tabs for screen readers, the tabs and their buttons sit in the bar
    return chat_tab_bar(page).first


def _tab(page: Page, name: str) -> Locator:
    return _bar(page).get_by_role("tab", name=name, exact=True)


def _expect_only_tabs(page: Page, names: list[str]) -> None:
    """A screen reader finds exactly these tabs in the tab list, and nothing else in it."""
    tabs = "\n".join(f'  - tab "{name}"' for name in names)
    expect(
        _tabs(page),
        "the tab list holds more than its tabs, so screen readers meet the buttons beside them "
        "as part of it (open-webui/open-webui#36599)",
    ).to_match_aria_snapshot(f'- tablist "Tabs":\n  - /children: equal\n{tabs}')


def _saved_chat(account, title: str) -> str:
    with account.client() as client:
        chat_id, _ = seed_chat(client, CHAT)
        renamed = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"title": title}})
    assert renamed.status_code == 200, renamed.text
    return chat_id


def _open_chat(page_for, account) -> tuple[Page, str, str]:
    title = f"Island ferry {uuid.uuid4().hex[:8]}"
    chat_id = _saved_chat(account, title)
    page = page_for(account, path=f"/c/{chat_id}")
    expect_reply(page, CHAT[1]["content"])
    return page, chat_id, title


def _library_link(page: Page) -> Locator:
    """The sidebar's Library entry, which opens on the notes list in a tab named Notes."""
    return page.get_by_role("link", name="Library", exact=True)


def _expect_selected(page: Page, name: str, path: str) -> None:
    """The tab `name` is selected and the address shows `path` and nothing around it."""
    expect(_tab(page, name)).to_have_attribute("aria-selected", "true")
    expect(page).to_have_url(re.compile(rf"^[a-z]+://[^/]+{re.escape(path)}$"))


@contextmanager
def _calendar_automations_and_playground(account):
    """Each of the three pages with something of the account's own to show: an event today, an
    automation and the playground's message box. Yields (label, content) rows.
    """
    event_title = f"Harbour tour {uuid.uuid4().hex[:8]}"
    noon = dt.datetime.combine(dt.date.today(), dt.time(12)).astimezone()
    automation_name = f"Tide report {uuid.uuid4().hex[:8]}"
    with account.client() as client:
        event = create_event(
            client,
            default_calendar_id(client),
            title=event_title,
            start_at=to_ns(noon),
            end_at=to_ns(noon) + HOUR_NS,
            meta=NO_REMINDER,
        )
        assert event.status_code == 200, event.text
        automation = client.post(
            "/api/v1/automations/create",
            json={
                "name": automation_name,
                "is_active": False,
                "data": automations.data(
                    "Write the tide report.",
                    rrule="DTSTART:20990101T090000\nRRULE:FREQ=DAILY;BYHOUR=9;BYMINUTE=0",
                    target={"type": "chat"},
                ),
            },
        )
        assert automation.status_code == 200, automation.text
    try:
        yield [
            ("Calendar", lambda panel: panel.get_by_role("button", name=event_title)),
            ("Automations", lambda panel: panel.get_by_text(automation_name)),
            (
                "Playground",
                lambda panel: panel.get_by_role("textbox", name="Enter a user message here"),
            ),
        ]
    finally:
        with account.client() as client:
            client.delete(f"/api/v1/automations/{automation.json()['id']}/delete")


def _expect_page_content(page: Page, label: str, content) -> None:
    expect(
        content(page_tab(page, label)).first, f"the {label} tab opened without its page in it"
    ).to_be_visible()


def _drag_to(page: Page, source: Locator, x: float, y: float) -> None:
    """Drag `source` by the mouse to the point, in steps as a hand moves."""
    start = source.bounding_box()
    page.mouse.move(start["x"] + start["width"] / 2, start["y"] + start["height"] / 2)
    page.mouse.down()
    page.mouse.move(start["x"] + start["width"] / 2 + 10, start["y"] + start["height"] / 2, steps=5)
    page.mouse.move(x, y, steps=20)
    page.mouse.up()


def _empty_part_of_tab_bar(page: Page) -> tuple[float, float]:
    """A point on the tab bar past its tabs and New tab button, where a dropped page joins it."""
    bar = chat_tab_bar(page).first
    last_tab = bar.get_by_role("tab").last.bounding_box()
    box = bar.bounding_box()
    tabs_end = last_tab["x"] + last_tab["width"]
    return (tabs_end + box["x"] + box["width"]) / 2, box["y"] + box["height"] / 2


def _back_to_the_chat(page: Page, chat_id: str, title: str) -> None:
    chat_tab = _tab(page, title)
    expect(chat_tab, "the chat's tab is gone once a page opened").to_be_visible()
    chat_tab.click()
    _expect_selected(page, title, f"/c/{chat_id}")
    expect(
        page.get_by_role("region", name="Chat Conversation").get_by_text(CHAT[1]["content"])
    ).to_be_visible()


def test_a_page_from_the_sidebar_or_the_user_menu_opens_in_a_tab_beside_the_chat(
    page_for, make_user
):
    # an admin's user menu offers the workspace whatever the default permissions say
    account = make_user(role="admin")
    page, chat_id, title = _open_chat(page_for, account)
    chat_path = f"/c/{chat_id}"

    _library_link(page).click()
    # since 9638439e2 an open chat keeps its own address while a page tab is in front
    _expect_selected(page, "Notes", chat_path)
    _expect_page_content(
        page, "Notes", lambda panel: panel.get_by_role("textbox", name="Search Notes")
    )
    _back_to_the_chat(page, chat_id, title)

    user_menu_trigger(page).click()
    page.get_by_role("menu").get_by_role("menuitem", name="Workspace").click()
    # /workspace redirects an admin to /workspace/models, renaming the tab to Models
    _expect_selected(page, "Models", chat_path)
    _expect_page_content(
        page, "Models", lambda panel: panel.get_by_role("textbox", name="Search Models")
    )
    _back_to_the_chat(page, chat_id, title)

    # a page already in a tab is selected again, not opened twice
    _library_link(page).click()
    _expect_selected(page, "Notes", chat_path)
    # the chat, the Library and the workspace
    expect(_bar(page).get_by_role("tab")).to_have_count(3)


def test_calendar_automations_and_the_playground_open_from_the_user_menu_in_tabs_beside_the_chat(
    page_for, make_user
):
    # the playground is offered to admins only
    account = make_user(role="admin")
    with _calendar_automations_and_playground(account) as pages:
        page, chat_id, title = _open_chat(page_for, account)
        chat_path = f"/c/{chat_id}"
        for label, content in pages:
            user_menu_trigger(page).click()
            page.get_by_role("menu").get_by_role("menuitem", name=label, exact=True).click()
            _expect_selected(page, label, chat_path)
            _expect_page_content(page, label, content)
            _back_to_the_chat(page, chat_id, title)
        # the chat and the three pages
        expect(_bar(page).get_by_role("tab")).to_have_count(4)


def test_a_page_from_the_sidebar_opens_in_a_tab_or_dragged_beside_the_chat(page_for, make_user):
    account = make_user(role="admin")
    with account.client() as client:
        pinned = client.post(
            "/api/v1/users/user/settings/update",
            json={
                "ui": {
                    "showChangelog": False,
                    "pinnedMenuItems": ["calendar", "automations", "playground"],
                }
            },
        )
    assert pinned.status_code == 200, pinned.text
    with _calendar_automations_and_playground(account) as pages:
        (calendar, calendar_content), automations, playground = pages
        page, chat_id, title = _open_chat(page_for, account)
        chat_path = f"/c/{chat_id}"

        label, content = playground
        page.get_by_role("link", name=label, exact=True).click()
        _expect_selected(page, label, chat_path)
        _expect_page_content(page, label, content)
        _back_to_the_chat(page, chat_id, title)

        _drag_to(
            page,
            page.get_by_role("link", name=calendar, exact=True),
            *_empty_part_of_tab_bar(page),
        )
        expect(
            _tab(page, calendar), "Calendar dropped on the tab bar opened no tab"
        ).to_be_visible()
        expect(chat_tab_bar(page)).to_have_count(1)
        _tab(page, calendar).click()
        _expect_selected(page, calendar, chat_path)
        _expect_page_content(page, calendar, calendar_content)
        _back_to_the_chat(page, chat_id, title)

        label, content = automations
        chat_area = page.get_by_role("tabpanel", name=title, exact=True).bounding_box()
        _drag_to(
            page,
            page.get_by_role("link", name=label, exact=True),
            chat_area["x"] + chat_area["width"] - 20,
            chat_area["y"] + chat_area["height"] / 2,
        )
        # dropped on the chat's right edge it opens in a pane of its own beside the chat
        panes = chat_tab_bar(page)
        expect(panes, "the page dropped on the chat's edge opened no pane").to_have_count(2)
        expect(panes.last.get_by_role("tab")).to_have_count(1)
        expect(panes.last.get_by_role("tab", name=label, exact=True)).to_have_attribute(
            "aria-selected", "true"
        )
        expect(_tab(page, title)).to_have_attribute("aria-selected", "true")
        _expect_page_content(page, label, content)
        expect(
            page.get_by_role("region", name="Chat Conversation").get_by_text(CHAT[1]["content"]),
            "the chat is no longer shown beside the dropped page",
        ).to_be_visible()


def test_a_note_or_notes_page_linked_in_a_reply_opens_in_a_tab_beside_the_chat(
    page_for, make_user, upstream
):
    account = make_user()
    note_title = f"Packing list {uuid.uuid4().hex[:8]}"
    with account.client() as client:
        note_id = create_note(client, note_title, "Rain jacket, ferry tickets.")
    page, chat_id, title = _open_chat(page_for, account)
    question = f"Where is my packing list? ({uuid.uuid4().hex[:8]})"
    upstream.queue(
        reply.text(
            f"It is in your note [packing list](/notes/{note_id}), or open the "
            "[notes page](/notes).",
            match=reply.answering(question),
        )
    )
    send(page, question)
    expect_reply(page, "It is in your note")

    page.get_by_role("region", name="Chat Conversation").get_by_role(
        "button", name=re.compile(re.escape(note_title))
    ).click()

    chat_path = f"/c/{chat_id}"
    _expect_selected(page, note_title, chat_path)
    _expect_page_content(
        page, note_title, lambda panel: panel.get_by_text("Rain jacket, ferry tickets.")
    )
    _back_to_the_chat(page, chat_id, title)

    page.get_by_role("region", name="Chat Conversation").get_by_role(
        "link", name="notes page", exact=True
    ).click()
    _expect_selected(page, "Notes", chat_path)
    _expect_page_content(page, "Notes", lambda panel: panel.get_by_text(note_title))
    _back_to_the_chat(page, chat_id, title)


def test_a_narrow_window_shows_the_chat_once_the_tab_beside_it_is_closed(page_for, make_user):
    """Regression open-webui/open-webui#34314: once the tab beside a chat was closed, narrowing
    the window to phone width covered the chat with an empty tabs panel."""
    account = make_user()
    page, chat_id, title = _open_chat(page_for, account)
    _library_link(page).click()
    _expect_selected(page, "Notes", f"/c/{chat_id}")
    _bar(page).get_by_role("button", name="Close Notes", exact=True).click()
    expect(_tab(page, "Notes")).to_have_count(0)
    _expect_selected(page, title, f"/c/{chat_id}")

    page.set_viewport_size({"width": 390, "height": 844})
    tabs_button = page.get_by_role("button", name="Tabs", exact=True)
    drawer = page.get_by_role("dialog", name="Tabs")
    expect(tabs_button, "narrowing the window opened the tabs panel").to_have_attribute(
        "aria-expanded", "false"
    )
    expect(drawer, "an empty tabs panel covers the chat").to_have_count(0)
    expect(
        page.get_by_role("region", name="Chat Conversation").get_by_text(CHAT[1]["content"])
    ).to_be_in_viewport()

    # the panel still opens when asked for
    tabs_button.click()
    expect(drawer).to_be_visible()
    drawer.get_by_role("button", name="Hide tabs").click()
    expect(drawer).to_have_count(0)
    expect(tabs_button).to_have_attribute("aria-expanded", "false")


@pytest.mark.regression
def test_the_tab_list_holds_only_the_tabs_and_tab_moves_on_to_their_buttons(page_for, make_user):
    """Regression open-webui/open-webui#36599: the chat's Chat actions button and each other tab's
    Close button sat inside the tab list, which may hold only tabs."""
    account = make_user()
    page, _, title = _open_chat(page_for, account)
    chat = main_chat(page)
    bar = chat.tab_bar
    chat_tab = chat.tab
    expect(chat_tab).to_have_accessible_name(title)
    actions = bar.get_by_role("button", name="Chat actions", exact=True)
    _expect_only_tabs(page, [title])

    # the chat's menu is the next stop after its tab and opens from the keyboard
    chat_tab.click()
    expect(chat_tab).to_be_focused()
    page.keyboard.press("Tab")
    expect(actions, "Tab from the chat's tab does not reach Chat actions").to_be_focused()
    page.keyboard.press("Enter")
    menu = page.get_by_role("menu")
    expect(menu.get_by_role("menuitem", name="Rename")).to_be_visible()
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)

    _library_link(page).click()
    notes_tab = bar.get_by_role("tab", name="Notes", exact=True)
    expect(notes_tab).to_have_attribute("aria-selected", "true")
    _expect_only_tabs(page, [title, "Notes"])

    # the arrow keys move between the tabs, and Tab moves on to the selected tab's own button
    chat_tab.click()
    expect(chat_tab).to_be_focused()
    page.keyboard.press("ArrowRight")
    expect(notes_tab, "ArrowRight on the chat's tab does not move to Notes").to_be_focused()
    expect(notes_tab).to_have_attribute("aria-selected", "true")
    page.keyboard.press("Tab")
    expect(bar.get_by_role("button", name="Close Notes", exact=True)).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(notes_tab).to_be_focused()
    page.keyboard.press("ArrowLeft")
    expect(chat_tab, "ArrowLeft on Notes does not move back to the chat's tab").to_be_focused()
    expect(chat_tab).to_have_attribute("aria-selected", "true")
    page.keyboard.press("Tab")
    expect(actions, "Tab from the chat's tab does not reach Chat actions").to_be_focused()


def test_a_new_chat_opens_home_with_its_own_tabs_and_the_chat_keeps_its_own(page_for, make_user):
    account = make_user()
    folder_name = f"Islands {uuid.uuid4().hex[:8]}"
    with account.client() as client:
        created = client.post("/api/v1/folders/", json={"name": folder_name})
    assert created.status_code == 200, created.text
    folder_id = created.json()["id"]
    page, chat_id, title = _open_chat(page_for, account)
    _library_link(page).click()
    _expect_selected(page, "Notes", f"/c/{chat_id}")
    _tab(page, title).click()

    # since 063c00c80 Home keeps tabs of its own: the chat's pages stay with the chat
    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    expect(chat_input(page)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(_tab(page, title)).to_have_count(0)
    expect(
        _bar(page).get_by_role("tab"), "the chat's Notes tab was carried onto Home"
    ).to_have_count(1)
    _library_link(page).click()
    _expect_selected(page, "Notes", LIBRARY_NOTES)

    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    chat_row(sidebar, title).click()
    _expect_selected(page, title, f"/c/{chat_id}")
    expect(_tab(page, "Notes"), "the chat lost the Notes tab opened in it").to_be_visible()
    expect(_bar(page).get_by_role("tab")).to_have_count(2)
    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    expect(_tab(page, "Notes"), "Home lost the Notes tab opened on it").to_be_visible()
    expect(_bar(page).get_by_role("tab")).to_have_count(2)

    folders = sidebar.get_by_role("button", name="Folders", exact=True)
    if folders.get_attribute("aria-expanded") != "true":
        folders.click()
    folder_link(sidebar, folder_name).click()
    expect(page).to_have_url(re.compile(rf"/folders/{folder_id}$"))
    expect(_tab(page, folder_name)).to_have_attribute("aria-selected", "true")
    # since 1fbb42be9 a folder keeps tabs of its own: none are carried in, its own stay
    expect(_tab(page, "Notes"), "the Notes tab of Home was carried into the folder").to_have_count(
        0
    )
    _library_link(page).click()
    _expect_selected(page, "Notes", LIBRARY_NOTES)
    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    # since ee7846286 a folder reopened from outside comes back as it was left, Notes in front
    folder_link(sidebar, folder_name).click()
    expect(_tab(page, "Notes"), "the folder lost the Notes tab opened in it").to_be_visible()
    _expect_selected(page, "Notes", LIBRARY_NOTES)
    expect(_bar(page).get_by_role("tab")).to_have_count(2)
    _tab(page, folder_name).click()
    _expect_selected(page, folder_name, f"/folders/{folder_id}")


def _beside_pill(chat: ChatSurface, name: str) -> Locator:
    """The attachment pill for `name` inside `chat`'s composer."""
    return chat.panel.locator("form").get_by_role("button").filter(has_text=name)


def _note_editor(page: Page, title: str) -> Locator:
    return page_tab(page, title).get_by_label("Write something...")


def _requests_answering(upstream, prompt: str) -> list[dict]:
    return [body for body in upstream.chat_requests() if reply.answering(prompt)(body)]


def test_a_note_beside_a_new_chat_attaches_its_flushed_edits_to_the_first_message(
    page_for, make_user, upstream
):
    account = make_user()
    note_title = f"Field notes {uuid.uuid4().hex[:8]}"
    original_text = "Check tide tables before boarding."
    with account.client() as client:
        note_id = create_note(client, note_title, original_text)

    page = page_for(account, path=f"/notes/{note_id}")
    editor = _note_editor(page, note_title)
    expect(editor).to_contain_text(original_text)

    # hidden behind Home in one pane, the note is not offered as a beside attachment
    home_chat_tab(page).click()
    main = main_chat(page)
    expect(main.input).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(main.button(re.compile("^Selected model"))).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(
        _beside_pill(main, note_title),
        "a note hidden behind Home in the same pane appeared as a beside attachment",
    ).to_have_count(0)

    # in split screen beside the new chat, the note shows as an attachment pill in the composer
    split_screen(page)
    expect(chat_tab_bar(page)).to_have_count(2)
    expect(editor).to_be_visible()
    pill = _beside_pill(main, note_title)
    expect(
        pill, "the note open in split screen beside a new chat did not appear as an attachment pill"
    ).to_be_visible()
    expect(pill).to_contain_text("Note")

    question = f"What is in my field notes? ({uuid.uuid4().hex[:8]})"
    unsaved_edit = f"Pack dry socks {uuid.uuid4().hex[:6]}."
    main.input.click()
    enter_chat_text(page, question)
    send_button = main.button("Send message")
    expect(send_button).to_be_enabled()

    upstream.queue(
        reply.tool_call(
            "manage_note", {"method": "view", "note_id": note_id}, match=reply.answering(question)
        ),
        reply.text("Checked the field notes.", match=reply.answering(question)),
    )

    # type an unsaved edit in the note and send right away without waiting for autosave
    editor.click()
    page.keyboard.press("End")
    page.keyboard.insert_text(f" {unsaved_edit}")
    expect(editor).to_contain_text(unsaved_edit)
    send_button.click()
    main.expect_reply("Checked the field notes.")
    expect(main.stop_button).to_be_hidden(timeout=REPLY_TIMEOUT_MS)

    requests = _requests_answering(upstream, question)
    assert len(requests) >= 2, (
        f"expected the model to read the attached note and answer, got {len(requests)} requests"
    )
    first_user_message = str(reply.conversation(requests[0])[-1]["content"])
    assert f'<file type="note" id="{note_id}"' in first_user_message, (
        f"the first message did not attach the beside note {note_id}: {first_user_message!r}"
    )
    assert note_title in first_user_message, (
        f"the attached note tag did not carry the note title {note_title!r}: {first_user_message!r}"
    )
    read_note = json.dumps(this_turns_tool_results(requests[-1]))
    assert original_text in read_note, (
        f"the model's note view missed the original note text: {read_note!r}"
    )
    assert unsaved_edit in read_note, (
        f"unsaved note edits were not flushed before sending the chat message: {read_note!r}"
    )

    # once the chat has its first message, the beside pill disappears and later turns skip it
    expect(
        _beside_pill(main, note_title),
        "the beside note pill stayed in the composer after the first message was sent",
    ).to_have_count(0)
    follow_up = f"Anything else to pack? ({uuid.uuid4().hex[:8]})"
    upstream.queue(reply.text("All set.", match=reply.answering(follow_up)))
    send(main, follow_up)
    main.expect_reply("All set.")
    [follow_up_request] = _requests_answering(upstream, follow_up)
    follow_up_message = str(reply.conversation(follow_up_request)[-1]["content"])
    assert '<file type="note"' not in follow_up_message, (
        f"a follow-up message re-attached the beside note: {follow_up_message!r}"
    )


def test_dismissing_the_beside_note_omits_it_until_another_new_chat_starts(
    page_for, make_user, upstream
):
    account = make_user()
    note_title = f"Foghorn log {uuid.uuid4().hex[:8]}"
    note_text = "Harbour foghorn sounds every thirty seconds."
    with account.client() as client:
        note_id = create_note(client, note_title, note_text)

    page = page_for(account, path=f"/notes/{note_id}")
    editor = _note_editor(page, note_title)
    expect(editor).to_contain_text(note_text)
    split_screen(page)

    main = main_chat(page)
    pill = _beside_pill(main, note_title)
    expect(pill).to_be_visible()
    pill.hover()
    pill.locator("xpath=..").get_by_role("button", name="Remove File", exact=True).click()
    expect(pill, "dismissing the beside note pill left it in the composer").to_have_count(0)

    # interacting with the note again does not bring the dismissed pill back in this chat
    editor.click()
    main.input.click()
    expect(pill).to_have_count(0)

    omitted_question = f"Any weather alerts? ({uuid.uuid4().hex[:8]})"
    upstream.queue(reply.text("Clear skies.", match=reply.answering(omitted_question)))
    send(main, omitted_question)
    main.expect_reply("Clear skies.")
    expect(main.stop_button).to_be_hidden(timeout=REPLY_TIMEOUT_MS)
    expect(page).to_have_url(re.compile(r"/c/"), timeout=REPLY_TIMEOUT_MS)
    [omitted_request] = _requests_answering(upstream, omitted_question)
    omitted_message = str(reply.conversation(omitted_request)[-1]["content"])
    assert '<file type="note"' not in omitted_message and note_id not in omitted_message, (
        f"the dismissed beside note was still sent with the message: {omitted_message!r}"
    )

    # starting another new chat keeps the note beside it and restores the attachment pill
    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    expect(chat_tab_bar(page)).to_have_count(2)
    expect(editor).to_be_visible()
    expect(
        _beside_pill(main, note_title),
        "starting a new chat did not restore the beside note pill after an earlier dismissal",
    ).to_be_visible()

    attached_question = f"Check the foghorn log ({uuid.uuid4().hex[:8]})"
    upstream.queue(reply.text("Checked.", match=reply.answering(attached_question)))
    send(main, attached_question)
    main.expect_reply("Checked.")
    [attached_request] = _requests_answering(upstream, attached_question)
    attached_message = str(reply.conversation(attached_request)[-1]["content"])
    assert f'<file type="note" id="{note_id}"' in attached_message, (
        f"the new chat after dismissal did not re-attach the beside note: {attached_message!r}"
    )


def test_new_chat_keeps_an_attachable_beside_tab_and_new_chat_tabs_open_beside_it(
    page_for, make_user, upstream
):
    account = make_user()
    note_title = f"Mooring guide {uuid.uuid4().hex[:8]}"
    note_text = "West quay berths four to six are reserved for ferries."
    with account.client() as client:
        note_id = create_note(client, note_title, note_text)

    page, chat_id, title = _open_chat(page_for, account)

    # a non-attachable page beside a saved chat (the Notes list) is not kept on New Chat
    _library_link(page).click()
    _expect_selected(page, "Notes", f"/c/{chat_id}")
    split_screen(page)
    expect(chat_tab_bar(page)).to_have_count(2)

    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    expect(chat_input(page)).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(
        chat_tab_bar(page),
        "clicking New Chat kept a non-attachable Notes list open beside Home",
    ).to_have_count(1)
    expect(_tab(page, "Notes")).to_have_count(0)

    # reopen the saved chat and open the note in the split pane beside it
    sidebar = open_sidebar(page)
    chat_row(sidebar, title).click()
    expect(chat_tab_bar(page)).to_have_count(2)
    notes_list = page_tab(page, "Notes")
    note_link = notes_list.get_by_role("link", name=note_title, exact=True)
    expect(note_link).to_be_visible()
    note_link.click()
    editor = _note_editor(page, note_title)
    expect(editor).to_contain_text(note_text)
    note_bar = chat_tab_bar(page).filter(has=page.get_by_role("tab", name=note_title, exact=True))
    expect(note_bar).to_have_count(1)
    expect(main_chat(page).tab_bar.get_by_role("tab", name=note_title, exact=True)).to_have_count(0)

    # clicking New Chat keeps the attachable note open beside Home and offers it in the composer
    page.get_by_role("link", name="New Chat").first.click()
    expect(page).to_have_url(re.compile(r"/$"))
    expect(
        chat_tab_bar(page),
        "clicking New Chat did not keep the attachable note open in split screen beside Home",
    ).to_have_count(2)
    expect(home_chat_tab(page)).to_have_attribute("aria-selected", "true")
    expect(note_bar).to_have_count(1)
    expect(note_bar.get_by_role("tab", name=note_title, exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    expect(main_chat(page).tab_bar.get_by_role("tab", name=note_title, exact=True)).to_have_count(0)
    expect(editor).to_be_visible()
    expect(_beside_pill(main_chat(page), note_title)).to_be_visible()

    # with the attachable note active, opening a new chat tab puts it beside the note, not over it
    editor.click()
    note_bar.get_by_role("button", name="New tab", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name=re.compile(r"^New Chat\b")).click()

    expect(chat_tab_bar(page)).to_have_count(2)
    expect(
        main_chat(page).tab_bar.get_by_role("tab", name="New Chat 1", exact=True),
        "opening a new chat tab while a note was active did not open it in the pane beside "
        "the note",
    ).to_have_attribute("aria-selected", "true")
    expect(
        note_bar.get_by_role("tab", name="New Chat 1", exact=True),
        "opening a new chat tab while a note was active covered the note in its own pane",
    ).to_have_count(0)
    expect(
        note_bar.get_by_role("tab", name=note_title, exact=True),
        "the active note was covered when opening a new chat tab",
    ).to_have_attribute("aria-selected", "true")
    expect(editor).to_be_visible()

    new_panel = page.get_by_role("tabpanel", name="New Chat 1", exact=True)
    expect(new_panel).to_have_count(1, timeout=REPLY_TIMEOUT_MS)
    panel_id = new_panel.get_attribute("id")
    assert panel_id, "the new chat tab panel has no id"
    new_chat = ChatSurface(page, page.locator(f"[id='{panel_id}']"), "side chat")
    expect(new_chat.input).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    expect(
        _beside_pill(new_chat, note_title),
        "the new chat tab opened beside the note does not show the note as an attachment",
    ).to_be_visible()

    question = f"Which berths are reserved? ({uuid.uuid4().hex[:8]})"
    upstream.queue(reply.text("Berths four to six.", match=reply.answering(question)))
    send(new_chat, question)
    new_chat.expect_reply("Berths four to six.")
    [asked] = _requests_answering(upstream, question)
    assert f'<file type="note" id="{note_id}"' in str(reply.conversation(asked)[-1]["content"]), (
        "the new chat tab beside the note did not attach the note to its first message"
    )


# Holds the server's ydoc:document:state frame while window.__holdNoteSync is true.
HOLD_NOTE_SYNC = """
(() => {
    window.__holdNoteSync = true;
    const PageWebSocket = window.WebSocket;
    const setOnMessage = Object.getOwnPropertyDescriptor(PageWebSocket.prototype, 'onmessage').set;
    window.WebSocket = new Proxy(PageWebSocket, {
        construct: (target, args) => {
            const socket = new target(...args);
            if (!String(args[0]).includes('/ws/socket.io/')) return socket;
            Object.defineProperty(socket, 'onmessage', {
                set: (handler) =>
                    setOnMessage.call(
                        socket,
                        handler &&
                            ((event) => {
                                if (
                                    window.__holdNoteSync &&
                                    typeof event.data === 'string' &&
                                    event.data.includes('ydoc:document:state')
                                ) {
                                    return;
                                }
                                handler.call(socket, event);
                            })
                    )
            });
            return socket;
        }
    });
})();
"""


@pytest.mark.regression
def test_a_note_tab_can_be_closed_while_the_note_is_still_loading(page_for, make_user):
    account = make_user()
    note_title = f"Loading note {uuid.uuid4().hex[:8]}"
    original_text = "Harbour signal flags."
    with account.client() as client:
        note_id = create_note(client, note_title, original_text)
    chat_title = f"Island ferry {uuid.uuid4().hex[:8]}"
    chat_id = _saved_chat(account, chat_title)

    page = page_for(account, path=f"/c/{chat_id}", init_script=HOLD_NOTE_SYNC)
    expect_reply(page, CHAT[1]["content"])

    _library_link(page).click()
    notes_list = page_tab(page, "Notes")
    note_link = notes_list.get_by_role("link", name=note_title, exact=True)
    expect(note_link).to_be_visible()
    note_link.click()

    expect(_tab(page, note_title)).to_have_attribute("aria-selected", "true")
    editor = _note_editor(page, note_title)
    expect(editor).to_be_visible()
    # Live sync is held, so the editor is still read-only while loading
    expect(editor).to_have_attribute("contenteditable", "false")

    _bar(page).get_by_role("button", name=f"Close {note_title}", exact=True).click()

    expect(_tab(page, note_title), "the loading note tab refused to close").to_have_count(0)
    expect(page.get_by_text("Tab is not connected")).to_have_count(0)
    _expect_selected(page, "Notes", f"/c/{chat_id}")

    # Once live sync arrives, closing a loaded note tab still flushes unsaved edits
    page.evaluate("window.__holdNoteSync = false")
    note_link.click()
    expect(editor).to_have_attribute("contenteditable", "true")
    expect(editor).to_contain_text(original_text)
    added = f"Red pennant {uuid.uuid4().hex[:6]}."
    editor.click()
    page.keyboard.press("End")
    page.keyboard.insert_text(f" {added}")
    expect(editor).to_contain_text(added)

    _bar(page).get_by_role("button", name=f"Close {note_title}", exact=True).click()
    expect(_tab(page, note_title)).to_have_count(0)
    with account.client() as client:
        stored = client.get(f"/api/v1/notes/{note_id}").json()
    assert added in str((stored.get("data") or {}).get("content")), stored
