"""Driving the chat page the way a person does: type, press Enter, read what appears.

Every helper that acts on the chat takes the page, meaning the page's main chat, or a
`ChatSurface` from `utils/chat_surface.py`, meaning that chat: the main one or one in a side tab.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from harness.plain_http import loopback_url
from utils.browser_session import session_token
from utils.chat_surface import REPLY_TIMEOUT_MS as REPLY_TIMEOUT_MS
from utils.chat_surface import (
    ChatSurface,
    enter_chat_text,
    main_chat,
    open_new_chat_tab,
    side_tab_name,
)

Chat = Page | ChatSurface


def _page(chat: Chat) -> Page:
    return chat.page if isinstance(chat, ChatSurface) else chat


def chat_scope(chat: Chat) -> Page | Locator:
    """What a chat's own elements are looked for in: its panel, or the page for a main chat."""
    return chat.panel if isinstance(chat, ChatSurface) else chat


CHANNEL_MESSAGE_BOX = "[id^='channel-input-'][id$='-main']"
# since da850248d a channel opens as a page tab with a box of its own, the chat's hidden behind
PAGE_MESSAGE_BOX = f"#chat-input, {CHANNEL_MESSAGE_BOX}"
# since 1fbb42be9 a chat in a folder opens in a tab beside the folder
TAB_MESSAGE_BOX = "[role='textbox'][id^='note-chat-input-']"


def chat_input(chat: Chat) -> Locator:
    """The message box of the chat, or the one the page shows: its chat's or its channel's, else
    the box of the chat tab in view."""
    if isinstance(chat, ChatSurface):
        return chat.input
    shown = chat.locator(PAGE_MESSAGE_BOX).filter(visible=True)
    return shown.or_(chat.locator(TAB_MESSAGE_BOX).filter(visible=True)).first


def send(chat: Chat, text: str) -> None:
    page = _page(chat)
    box = chat_input(chat)
    expect(box).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    # a chat drops a message sent before it shows the model that answers; a channel has none
    if not (box.get_attribute("id") or "").startswith("channel-input-"):
        picker = box.locator("xpath=ancestor::form[1]").get_by_role(
            "button", name=re.compile("^Selected model")
        )
        expect(picker.first).to_be_visible(timeout=REPLY_TIMEOUT_MS)
    box.click()
    enter_chat_text(page, text)
    page.keyboard.press("Enter")


def link_dialog(page: Page) -> Locator:
    """The dialog a chat link asks in before it loads its `load-url` or `youtube` page or calls."""
    return page.get_by_role("dialog", name="Open link")


def conversation(chat: Chat) -> Locator:
    """The open chat's messages, never the preview a hovered sidebar chat shows."""
    if isinstance(chat, ChatSurface):
        return chat.conversation
    return chat.get_by_role("main").get_by_label("Chat Conversation")


def replies(chat: Chat) -> Locator:
    return conversation(chat).locator(".chat-assistant")


def last_reply(chat: Chat) -> Locator:
    return replies(chat).last


def last_reply_thumb(chat: Chat, verdict: str) -> Locator:
    """The last reply's "Good Response" or "Bad Response" thumb, once that reply is done.

    A reply shows its thumbs only when it is done, so until then the last thumb on the page is
    an earlier reply's, which takes no click unless that reply is hovered."""
    thumbs = conversation(chat).get_by_role("button", name=verdict)
    expect(thumbs).to_have_count(replies(chat).count(), timeout=REPLY_TIMEOUT_MS)
    return thumbs.last


def listed_source(chat: Chat, name: str) -> Locator:
    """An entry of an opened source list, which reads out its number before the name."""
    label = re.compile(rf"^View source: \d+ {re.escape(name)}$")
    return conversation(chat).get_by_role("button", name=label)


def expect_reply(chat: Chat, text: str) -> None:
    expect(last_reply(chat)).to_contain_text(text, timeout=REPLY_TIMEOUT_MS)


def tool_step(scope: Locator, label: str, tool_name: str) -> Locator:
    """A call of `tool_name` in `scope` that shows `label`, with the tool's name as hover text.

    Since dev 6e5f3fda3 a call of an Open WebUI tool (the time, web search, code, images, skills)
    shows a fixed label such as "Checked the time" where it read "View Result from <tool>"."""
    return scope.get_by_role("button", name=label, exact=True).filter(
        has=scope.page.get_by_title(tool_name, exact=True)
    )


def steps_summary(
    scope: Locator, shows: str | re.Pattern[str], expanded: bool | None = None
) -> Locator:
    """The summary line of a reply's group of collapsed steps, which opens and closes them, found
    by the text it shows. That text is its name since open-webui/open-webui#36598, where it was
    named "Toggle details"."""
    return scope.get_by_role("button", expanded=expanded).filter(has_text=shows)


def side_chat_tab(page: Page, question: str) -> Locator:
    """The tab of the side chat opened with `question`, which it takes as its title once saved."""
    return page.get_by_role("tab", name=side_tab_name(question))


def side_chat_panel(page: Page, question: str) -> Locator:
    return page.get_by_role("tabpanel", name=side_tab_name(question))


def chat_tab_bar(page: Page) -> Locator:
    """The bar over the open chat: its tabs, the "Chat actions" menu and who else has it open."""
    # the bar has no role or name of its own, only the tab list inside it
    return (
        page.get_by_role("main")
        .locator("[data-panel-tab-bar]")
        .filter(has=page.get_by_role("tablist", name="Tabs"))
    )


def split_screen(page: Page) -> None:
    """Show the conversation beside the other tabs. Since 617618c9e the tabs fill the window, so
    a tab opened by the chat (artifacts, a call) covers the conversation; with no other tab yet,
    Split screen opens the first one the chat offers."""
    button = page.get_by_role("button", name="Split screen", exact=True)
    button.click()
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(chat_input(page)).to_be_visible()


def expect_split_screen(chat: Chat) -> None:
    """Wait until the conversation shows beside the other tabs, as it does once the chat opens
    the artifacts pane (since 0b6d43405, open-webui/open-webui#33878)."""
    button = _page(chat).get_by_role("button", name="Split screen", exact=True)
    expect(button).to_have_attribute("aria-pressed", "true")
    expect(chat_input(chat)).to_be_visible()


def artifacts_pane(page: Page) -> Locator:
    """The open Preview tab (named Artifacts before 8cd2d2e63); a side chat's own reads
    "Preview · <its title>" (a14385816)."""
    return page.get_by_role("tabpanel", name=re.compile(r"^Preview(?: · |$)"))


def stop_button(chat: Chat) -> Locator:
    if isinstance(chat, ChatSurface):
        return chat.stop_button
    return chat.get_by_role("button", name="Stop")


def regenerate_buttons(chat: Chat) -> Locator:
    """The Regenerate button under each finished reply."""
    return conversation(chat).get_by_label("Regenerate", exact=True)


def typing_cursor(reply: Locator) -> Locator:
    """The blinking cursor a reply shows while it is still being written."""
    return reply.locator(".animate-cursor-pulse")


def close_menu(chat: Chat) -> None:
    """Close the open menu and wait until it is gone, so the next click or key reaches the page."""
    page = _page(chat)
    menu = page.get_by_role("menu")
    # a tooltip the pointer left open over the menu takes an Escape for itself, and a search view
    # steps back to its parent menu before closing
    for attempt in range(4):
        page.keyboard.press("Escape")
        try:
            menu.first.wait_for(state="detached", timeout=300 if attempt < 2 else 2_000)
            break
        except PlaywrightTimeoutError:
            continue
    expect(menu).to_have_count(0)


def menu_entries(menu: Locator) -> Locator:
    """Every entry of a chat input menu: plain items and the ones that switch on and off."""
    return (
        menu.get_by_role("menuitem")
        .or_(menu.get_by_role("menuitemcheckbox"))
        .or_(menu.get_by_role("menuitemradio"))
    )


def _open_composer_menu(chat: Chat, button: str) -> Locator:
    page = _page(chat)
    box = chat_input(chat)
    expect(box).to_be_visible()
    box.locator("xpath=ancestor::form[1]").get_by_role("button", name=button, exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu_entries(menu).first).to_be_visible()
    return menu


def open_input_menu(chat: Chat) -> Locator:
    """The chat input's More menu (uploads, attachments, tool permissions), once it shows."""
    return _open_composer_menu(chat, "More")


def open_integrations_menu(chat: Chat) -> Locator:
    """The chat input's integrations (tools, skills, filters, web search), once they show: since
    dev 834c47ee0 they sit in the More menu, under its own entries."""
    return _open_composer_menu(chat, "More")


def skill_group_of(entry: Locator) -> Locator:
    """The heading a skill of the integrations menu's Skills list is listed under: since dev
    cdbe9788c the list is grouped by source, a terminal's skills under the terminal's name."""
    return entry.locator("xpath=preceding-sibling::div[1]")


def expect_picked(chat: Chat, entry: str, count: int) -> None:
    """Check that the integrations' `entry` row (Tools, Skills) counts `count` picks, then close."""
    row = open_integrations_menu(chat).get_by_role("menuitem", name=re.compile(rf"^{entry}"))
    expect(row).to_contain_text(f"{count} selected")
    close_menu(chat)


def show_input_selections(actor) -> None:
    """Turn on the account's Show Input Selections, which puts the picked tools, skills and
    switches beside the + button (off by default since dev 834c47ee0)."""
    with actor.client() as client:
        saved = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"showInputSelections": True}}
        )
    assert saved.status_code == 200, saved.text


def integration_row(menu: Locator, name: str, role: str = "menuitemcheckbox") -> Locator:
    """The Integrations menu row of `name`: the innermost block holding its entry and the buttons
    beside it (Valves, Disconnect OAuth)."""
    entry = menu.page.get_by_role(role, name=name)
    return menu.locator("div").filter(has=entry).last


def set_tool_approval_mode(chat: Chat, mode: str) -> None:
    """Pick how this chat's tool calls are approved, under the More menu's Tool Permissions. Since
    dev 7fa4e4837c the pick goes back to the menu's first page, whose Tool Permissions entry names
    the picked mode (dev f94747246e closed the menu instead), as does the menu once reopened."""
    menu = open_input_menu(chat)
    menu.get_by_role("menuitem", name="Tool Permissions").click()
    menu.get_by_role("menuitemradio", name=mode).click()
    expect(
        menu.get_by_role("menuitemradio"), f"picking {mode} left the Tool Permissions list open"
    ).to_have_count(0)
    permissions = menu.get_by_role("menuitem", name="Tool Permissions")
    expect(permissions, f"the menu does not name {mode} as picked").to_contain_text(mode)
    close_menu(chat)
    permissions = open_input_menu(chat).get_by_role("menuitem", name="Tool Permissions")
    expect(permissions, f"the reopened menu does not name {mode} as picked").to_contain_text(mode)
    close_menu(chat)


def integration_switch(chat: Chat, name: str) -> Locator:
    """The Integrations menu's `name` switch (Web Search, Image), with the menu open."""
    # with several image models the Image entry also names the picked one ("Image Default")
    entry_name = re.compile(rf"^{re.escape(name)}(\s|$)")
    return open_integrations_menu(chat).get_by_role("menuitemcheckbox", name=entry_name)


def turn_on_integration(chat: Chat, name: str) -> None:
    """Switch `name` on for the next message from the chat's Integrations menu."""
    switch = integration_switch(chat, name)
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    close_menu(chat)


def open_add_context(chat: Chat) -> Locator:
    """The More menu's Attachments list (webpages, files, knowledge, notes, chats), once it shows:
    since dev 834c47ee0 they sit there, a level down from the menu's first page (named Add Context
    before dev 244145d9a)."""
    menu = open_input_menu(chat)
    menu.get_by_role("menuitem", name="Attachments").click()
    expect(menu.get_by_role("menuitem", name="Upload Files")).to_have_count(0)
    return menu


def open_input_dialog(
    chat: Chat,
    entry: str | re.Pattern[str],
    title: str,
    *,
    under_attachments: bool = False,
) -> Locator:
    """Open one of the More menu's searchable views (Tools, Skills, Files, Library, Knowledge,
    Chats, Image model), which becomes a dialog named `title` since open-webui/open-webui#36919."""
    menu = open_add_context(chat) if under_attachments else open_integrations_menu(chat)
    menu.get_by_role("menuitem", name=entry).click()
    dialog = _page(chat).get_by_role("dialog", name=title, exact=True)
    expect(dialog).to_be_visible()
    return dialog


def _get(page: Page, path: str):
    """What `path` answers the page's account."""
    answered = page.request.get(
        loopback_url(page.url, path),
        headers={"Authorization": f"Bearer {session_token(page)}"},
    )
    assert answered.ok, f"{path} answered {answered.status}: {answered.text()}"
    return answered.json()


def _names_by_id(page: Page, path: str) -> dict[str, str]:
    """The name of each model or tool the account is offered at `path`, by id."""
    entries = _get(page, path)
    if isinstance(entries, dict):
        entries = entries["data"]
    return {entry["id"]: entry["name"] for entry in entries}


def _pick_model(chat: ChatSurface, name: str) -> None:
    page = chat.page
    chat.button(re.compile("^(Select a model|Selected model)")).last.click()
    page.get_by_role("combobox", name="Search In Models").fill(name)
    page.get_by_role("listbox", name="Available models").get_by_role(
        "option", name=f"Select {name} model", exact=True
    ).click()
    expect(chat.button(f"Selected model: {name}")).to_be_visible()


def _pick_tool(chat: ChatSurface, name: str) -> None:
    tools = open_input_dialog(chat, re.compile(r"^Tools"), "Tools")
    tool = tools.get_by_role("menuitemcheckbox", name=name, exact=True)
    if tool.get_attribute("aria-checked") != "true":
        tool.click()
    expect(tool).to_have_attribute("aria-checked", "true")
    close_menu(chat)


def start_from_link(chat: ChatSurface, link: str) -> None:
    """Start the chat the way a link such as `/?models=<id>&tools=<id>` does.

    The main chat opens the link. A side chat has no address of its own, so the model is picked
    in its model selector and each tool in its More menu."""
    if not chat.is_side:
        chat.page.goto(link)
        return
    asked = parse_qs(urlsplit(link).query)
    model_ids = [
        model_id
        for value in asked.pop("models", []) + asked.pop("model", [])
        for model_id in value.split(",")
    ]
    tool_ids = [tool_id for value in asked.pop("tools", []) for tool_id in value.split(",")]
    assert not asked, f"a side chat cannot be started with {sorted(asked)} from a link"
    if model_ids:
        names = _names_by_id(chat.page, "/api/models")
        first, *others = (names[model_id] for model_id in model_ids)
        _pick_model(chat, first)
        _compare_with(chat, first, others)
    if tool_ids:
        tool_names = _names_by_id(chat.page, "/api/v1/tools/")
        for tool_id in tool_ids:
            _pick_tool(chat, tool_names[tool_id])


def _compare_with(chat: ChatSurface, current: str, names: list[str]) -> None:
    """Add the models `names` beside `current` through the chat's Compare."""
    if not names:
        return
    chat.button(f"Selected model: {current}").click()
    chat.page.get_by_role("button", name="Compare").click()
    for name in names:
        chat.page.get_by_role("combobox", name="Search In Models").fill(name)
        chat.page.get_by_role("option", name=f"Select {name} model", exact=True).click()
    chat.page.keyboard.press("Escape")


def start_another_chat(chat: ChatSurface, link: str = "/") -> ChatSurface:
    """Start a further new chat the way a link does, and return the chat it is.

    The main chat opens the link in the same page. A side chat opens a New Chat tab beside it."""
    if not chat.is_side:
        chat.page.goto(link)
        return chat
    # the shortcut opens beside the main chat, which a selected side tab hides
    main_chat(chat.page).show()
    another = open_new_chat_tab(chat.page)
    start_from_link(another, link)
    return another


def start_on_default_models(chat: ChatSurface) -> None:
    """Have a new chat ask the account's default models, as a new main chat does.

    A side chat starts on the model of the chat it was opened from, so it picks them in its own
    model selector: the first, then the others through Compare."""
    model_ids = _get(chat.page, "/api/v1/users/user/settings")["ui"]["models"]
    names = _names_by_id(chat.page, "/api/models")
    first, *others = (names[model_id] for model_id in model_ids)
    if chat.is_side:
        _pick_model(chat, first)
        _compare_with(chat, first, others)
    shown = f"Selected model: {first} +{len(others)}" if others else f"Selected model: {first}"
    expect(chat.button(shown)).to_be_visible()


def turn_temporary(chat: Chat) -> None:
    """Make a chat without messages temporary: the main chat with the Temporary Chat toggle in
    its header, a side chat, which has no header of its own, with `/temporary`."""
    page = _page(chat)
    if not isinstance(chat, ChatSurface) or not chat.is_side:
        page.get_by_role("button", name="Temporary Chat").click()
        expect(page.locator("#chat-pane").get_by_text("Temporary Chat", exact=True)).to_be_visible()
        return
    chat.input.click()
    page.keyboard.type("/temporary")
    # the / menu's entry; a new main chat beside has a Temporary Chat toggle as well
    page.get_by_role("tooltip").get_by_role("button", name=re.compile(r"^Temporary")).click()
    expect(chat.input).to_have_text("")
