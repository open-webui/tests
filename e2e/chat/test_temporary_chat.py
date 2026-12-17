"""A temporary chat is answered but never saved, and switching it off gives a normal chat.

The toggle sits in the header beside the model selector on a new chat, also in the tabbed
layout a wide window gets (#33680). With it on, the reply arrives as usual while the chat stays
out of the sidebar history, out of the chat search and out of the database, and a reload of the
page leaves an empty new chat that is temporary again, so a message sent there is not saved
either. Since da850248d the first message put an address in the address bar that a reload could
not open, and the reload left a normal new chat whose messages were saved (#34049). Before the
first message the address ends in `?temporary-chat=true`, which is what the reload goes by; a
visit to another tab (Notes, in the Library since 8a0ea3d55) and back, or a reload inside a
folder, dropped that ending while the label still showed, so the next reload left a normal new
chat (#34071). With it off,
the same message makes a saved chat. A temporary chat that has an answer can still be kept
through the header's Save Chat button, and an account that turned on Temporary Chat by Default in
its Interface settings starts every new chat temporary. A temporary chat offers no Fork chat
under its reply and no Fork in its / menu (#32833), since a fork copies a stored chat and there
is none. That a temporary chat offers no per chat terminal (#33866) is pinned in
e2e/terminals/test_terminals_per_chat.py, against a real Terminals orchestrator. The toggle
tells a screen reader whether it is on: reached with Shift+Tab and pressed with Enter, it reads
pressed while the chat is temporary, also after a reload, and not pressed once it is off, and it
keeps the focus each time. It read the same on and off (open-webui/open-webui#36596).

Twin of integration/chat/test_temporary_chat.py.

Discriminates: passes with the #34049 fix and fails on dev c15f28649 (after the reload the
Temporary Chat label is gone and the next message is saved and listed in the sidebar). With the
fix it fails with the server taking the first message under a `temporary:` id for a new chat (it
is stored, listed in the sidebar and shown again after the reload). The fork test passes with
the #32833 fix and fails on dev ca8f451cc (Fork chat and the / menu's Fork are offered and fail).
The Notes and folder tests pass with the #34071 fix and fail on dev c15f28649 (after the reload,
in the folder after the second one, the Temporary Chat label is gone and the message is saved).
Since b598efb4e a folder's page shows no Temporary Chat label, so the folder test reads the
address the reloads go by and what was saved.
On dev f659c0d12, a frontend copy with 40b7b5201 (#33680) undone turns every test red that turns
Temporary Chat on (no toggle on a new chat).
The pressed state test fails on dev ee4b7d5e0 (the toggle has no pressed state, on or off) and
passes on the build of the #36596 fix, 37d997658 on that dev.

The fork test and the storage test run in a side chat (the storage test only there, as the first
test is its main chat case), made temporary with `/temporary` as it has no header of its own
(`utils/chat_surface.py`), in every way a side chat starts empty. The
other tests pin the header's toggle and Save Chat, the address a reload goes by, folders, the
Notes tab and new chats of the page, which a side chat does not have.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from harness import upstream as reply
from utils.chat_surface import EMPTY_SIDE_CONDITIONS, MAIN_CHAT, TEMPORARY_SIDE
from utils.chat_ui import chat_input, conversation, expect_reply, send, turn_temporary
from utils.search_dialog import no_matches, open_search_from_sidebar, search
from utils.user_menu import open_settings
from utils.user_settings import PREFERENCES_TAB

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

PROMPT = "Which lake is the deepest in Carinthia?"
ANSWER = "That is the Millstatter See."
PROMPT_TWO = "Which pass links Salzburg and Carinthia?"
ANSWER_TWO = "The Tauern pass does."
PROMPT_THREE = "How high is the Grossglockner?"
ANSWER_THREE = "It is 3798 metres high."


def temporary_toggle(page: Page):
    return page.get_by_role("button", name="Temporary Chat")


def temporary_label(page: Page):
    return page.locator("#chat-pane").get_by_text("Temporary Chat", exact=True)


# a folder's page shows no Temporary Chat label (b598efb4e), only its address says so
TEMPORARY_ADDRESS = re.compile(r"/folders/[\w-]+\?temporary-chat=true$")


def folder_page(page: Page):
    return page.get_by_role("region", name="Folder")


def new_chat_greeting(page: Page):
    """The message box as only a chat without messages shows it."""
    return chat_input(page).locator('[data-placeholder="How can I help you today?"]')


def reload(page: Page) -> None:
    """Reload the page and wait, as `page_for` does, until the app has loaded."""
    page.reload()
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)


def stored_chats(account, text: str) -> list[dict]:
    """The chats the server lists for the account whose title or content matches `text`."""
    with account.client() as client:
        found = client.get("/api/v1/chats/search", params={"text": text})
        listed = client.get("/api/v1/chats/", params={"page": 1})
    found.raise_for_status()
    listed.raise_for_status()
    matching = [*found.json(), *[chat for chat in listed.json() if text in chat["title"]]]
    return list({chat["id"]: chat for chat in matching}.values())


def reply_chain(history: dict) -> list[str]:
    """The contents of the conversation a saved chat opens on, first message first."""
    contents = []
    message_id = history["currentId"]
    while message_id:
        message = history["messages"][message_id]
        contents.insert(0, message["content"])
        message_id = message["parentId"]
    return contents


def sidebar_entry(page: Page):
    """The sidebar link of the chat the page shows."""
    chat_id = page.url.rsplit("/", 1)[-1]
    return page.locator(f'a[href="/c/{chat_id}"]')


def shift_tab_to(page: Page, target: Locator, limit: int = 40) -> None:
    """Press Shift+Tab until `target` holds the focus, as someone tabbing back towards it does."""
    for _ in range(limit):
        if target.evaluate("(element) => element === document.activeElement"):
            return
        page.keyboard.press("Shift+Tab")
    expect(target).to_be_focused()


def test_a_temporary_chat_is_answered_and_left_out_of_history_search_and_storage(
    page_for, make_user, upstream
):
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text(ANSWER, match=reply.answering(PROMPT)))
    expect(chat_input(page)).to_be_visible()

    temporary_toggle(page).click()
    expect(temporary_label(page)).to_be_visible()
    send(page, PROMPT)

    expect_reply(page, ANSWER)
    expect(page.locator('a[href^="/c/"]')).to_have_count(0)
    dialog = open_search_from_sidebar(page)
    search(dialog, "Carinthia")
    expect(no_matches(dialog)).to_be_visible()
    assert stored_chats(account, "Carinthia") == []

    reload(page)

    expect(new_chat_greeting(page)).to_be_visible()
    expect(page.get_by_text(PROMPT)).to_have_count(0)
    expect(page.get_by_text(ANSWER)).to_have_count(0)
    expect(page.locator('a[href^="/c/"]')).to_have_count(0)
    assert stored_chats(account, "Carinthia") == []
    expect(
        temporary_label(page), "the new chat after the reload is no longer temporary (#34049)"
    ).to_be_visible()

    upstream.queue(reply.text(ANSWER_TWO, match=reply.answering(PROMPT_TWO)))
    send(page, PROMPT_TWO)

    expect_reply(page, ANSWER_TWO)
    expect(
        page.locator('a[href^="/c/"]'), "the message sent after the reload made a sidebar chat"
    ).to_have_count(0)
    saved = stored_chats(account, "Salzburg")
    assert saved == [], f"the message sent after the reload was saved (#34049): {saved}"


@pytest.mark.regression
def test_a_temporary_chat_is_still_temporary_after_a_visit_to_notes_and_a_reload(
    page_for, make_user, upstream
):
    """#34071: back on the chat tab the address had lost `?temporary-chat=true`."""
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text(ANSWER, match=reply.answering(PROMPT)))
    expect(chat_input(page)).to_be_visible()

    temporary_toggle(page).click()
    expect(temporary_label(page)).to_be_visible()
    # since 8a0ea3d55 the sidebar's Library opens the notes list, in a tab named Notes
    page.get_by_role("link", name="Library", exact=True).click()
    expect(page.get_by_role("tab", name="Notes", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    expect(page).to_have_url(re.compile(r"/library/notes$"))
    page.get_by_role("tab", name="Home", exact=True).click()
    expect(temporary_label(page)).to_be_visible()
    reload(page)

    expect(new_chat_greeting(page)).to_be_visible()
    expect(
        temporary_label(page), "the new chat after the reload is no longer temporary (#34071)"
    ).to_be_visible()
    send(page, PROMPT)
    expect_reply(page, ANSWER)
    expect(page.locator('a[href^="/c/"]'), "the message made a sidebar chat").to_have_count(0)
    saved = stored_chats(account, "Carinthia")
    assert saved == [], f"the message sent after the reload was saved (#34071): {saved}"


@pytest.mark.regression
def test_a_temporary_chat_in_a_folder_is_still_temporary_after_two_reloads(
    page_for, make_user, upstream
):
    """#34071: the first reload dropped `?temporary-chat=true` from the folder's address."""
    account = make_user()
    with account.client() as client:
        created = client.post("/api/v1/folders/", json={"name": "Lighthouse"})
    assert created.status_code == 200, created.text
    page = page_for(account, path=f"/folders/{created.json()['id']}")
    upstream.queue(reply.text(ANSWER_TWO, match=reply.answering(PROMPT_TWO)))
    expect(chat_input(page)).to_be_visible()

    temporary_toggle(page).click()
    expect(page).to_have_url(TEMPORARY_ADDRESS)
    reload(page)
    expect(page).to_have_url(TEMPORARY_ADDRESS)
    reload(page)

    expect(folder_page(page)).to_be_visible()
    expect(chat_input(page)).to_be_visible()
    expect(page, "the folder's address no longer opens a temporary chat (#34071)").to_have_url(
        TEMPORARY_ADDRESS
    )
    send(page, PROMPT_TWO)
    expect_reply(page, ANSWER_TWO)
    saved = stored_chats(account, "Salzburg")
    assert saved == [], f"the message sent after the reloads was saved (#34071): {saved}"


def test_turning_temporary_chat_off_again_saves_the_chat(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text(ANSWER, match=reply.answering(PROMPT)))
    expect(chat_input(page)).to_be_visible()

    temporary_toggle(page).click()
    expect(temporary_label(page)).to_be_visible()
    temporary_toggle(page).click()
    expect(temporary_label(page)).to_have_count(0)
    send(page, PROMPT)

    expect_reply(page, ANSWER)
    expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
    expect(sidebar_entry(page)).to_be_visible()
    assert len(stored_chats(account, "Carinthia")) == 1


@pytest.mark.regression
def test_the_temporary_chat_toggle_tells_a_screen_reader_whether_it_is_on(page_for, make_user):
    """open-webui/open-webui#36596: the toggle read the same on and off, so a screen reader user
    could not tell whether the chat would be saved."""
    page = page_for(make_user())
    toggle = temporary_toggle(page)
    expect(chat_input(page)).to_be_focused()
    expect(
        toggle, "the Temporary Chat toggle does not say it is off (open-webui/open-webui#36596)"
    ).to_have_attribute("aria-pressed", "false")

    shift_tab_to(page, toggle)
    page.keyboard.press("Enter")

    expect(temporary_label(page)).to_be_visible()
    expect(
        toggle, "Temporary Chat is on but its toggle does not say so (open-webui/open-webui#36596)"
    ).to_have_attribute("aria-pressed", "true")
    expect(toggle, "Enter on the Temporary Chat toggle moved the focus away").to_be_focused()

    reload(page)
    expect(chat_input(page)).to_be_focused()
    expect(temporary_label(page)).to_be_visible()
    expect(
        toggle,
        "after a reload Temporary Chat is on but its toggle does not say so"
        " (open-webui/open-webui#36596)",
    ).to_have_attribute("aria-pressed", "true")

    shift_tab_to(page, toggle)
    page.keyboard.press("Enter")

    expect(temporary_label(page)).to_have_count(0)
    expect(
        toggle,
        "Temporary Chat is off but its toggle still says it is on (open-webui/open-webui#36596)",
    ).to_have_attribute("aria-pressed", "false")
    expect(toggle, "Enter on the Temporary Chat toggle moved the focus away").to_be_focused()


def test_saving_a_temporary_chat_keeps_the_conversation(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text(ANSWER_TWO, match=reply.answering(PROMPT_TWO)))
    expect(chat_input(page)).to_be_visible()

    temporary_toggle(page).click()
    send(page, PROMPT_TWO)
    expect_reply(page, ANSWER_TWO)
    assert stored_chats(account, "Salzburg") == []
    page.get_by_role("button", name="Save Chat").click()

    expect(page.get_by_text("Conversation saved successfully")).to_be_visible()
    expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
    expect(temporary_label(page)).to_have_count(0)
    expect(sidebar_entry(page)).to_be_visible()
    chats = stored_chats(account, "Salzburg")
    assert chats
    with account.client() as client:
        chat = client.get(f"/api/v1/chats/{chats[0]['id']}").json()["chat"]
    assert len(chat["history"]["messages"]) == 2
    assert reply_chain(chat["history"]) == [PROMPT_TWO, ANSWER_TWO]
    reload(page)
    expect(conversation(page)).to_contain_text(
        re.compile(f"{re.escape(PROMPT_TWO)}.*{re.escape(ANSWER_TWO)}", re.S)
    )


def test_temporary_chat_by_default_starts_new_chats_temporary(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    upstream.queue(reply.text(ANSWER, match=reply.answering(PROMPT)))
    expect(chat_input(page)).to_be_visible()
    expect(temporary_label(page)).to_have_count(0)

    open_settings(page)
    settings = page.get_by_role("dialog")
    settings.get_by_role("tab", name=PREFERENCES_TAB).click()
    with page.expect_response(lambda response: "/user/settings/update" in response.url):
        settings.get_by_role("switch", name="Temporary Chat by Default").click()
    page.keyboard.press("Escape")
    page.get_by_role("link", name="New Chat").click()

    expect(temporary_label(page)).to_be_visible()
    send(page, PROMPT)
    expect_reply(page, ANSWER)
    assert stored_chats(account, "Carinthia") == []


# only a chat without messages can turn temporary; the temporary side chat already is
SIDE_TURNED_TEMPORARY = tuple(place for place in EMPTY_SIDE_CONDITIONS if place != TEMPORARY_SIDE)
TURNED_TEMPORARY = (MAIN_CHAT, *SIDE_TURNED_TEMPORARY)


# the main chat does the same in the first test of this module
@pytest.mark.chat_surfaces(*SIDE_TURNED_TEMPORARY)
def test_a_temporary_chat_is_answered_and_never_stored(chat_for, make_user, upstream):
    account = make_user()
    chat = chat_for(account)
    upstream.queue(reply.text(ANSWER, match=reply.answering(PROMPT)))
    expect(chat_input(chat)).to_be_visible()

    turn_temporary(chat)
    send(chat, PROMPT)

    expect_reply(chat, ANSWER)
    dialog = open_search_from_sidebar(chat.page)
    search(dialog, "Carinthia")
    expect(no_matches(dialog)).to_be_visible()
    assert stored_chats(account, "Carinthia") == []


@pytest.mark.regression
@pytest.mark.chat_surfaces(*TURNED_TEMPORARY)
def test_a_temporary_chat_offers_no_fork(chat_for, make_user, upstream):
    """#32833: a temporary chat is never stored, so forking it could only fail."""
    chat = chat_for(make_user())
    page = chat.page
    upstream.queue(reply.text(ANSWER_THREE, match=reply.answering(PROMPT_THREE)))
    expect(chat_input(chat)).to_be_visible()

    turn_temporary(chat)
    send(chat, PROMPT_THREE)
    expect_reply(chat, ANSWER_THREE)

    expect(conversation(chat).get_by_role("button", name="Copy").last).to_be_visible()
    expect(conversation(chat).get_by_role("button", name="Fork chat")).to_have_count(0)
    chat_input(chat).click()
    page.keyboard.type("/")
    menu = page.get_by_role("tooltip")
    expect(menu.get_by_role("button", name=re.compile(r"^Status:"))).to_be_visible()
    expect(menu.get_by_role("button", name=re.compile(r"^Fork:"))).to_have_count(0)
