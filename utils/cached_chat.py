"""Chatting in the browser on the Prompt Caching page's model, and reading what the provider got.

`ask` sends a prompt and waits for the last of its scripted replies, each tied to that prompt, so
a tool round and the answer after it are one call. `attach` uploads a file through the chat
input's menu and `attach_from_menu` attaches a knowledge base, note or chat from it.
`choose_terminal` picks an Open Terminal for the chat before the first message, `pick_terminal`
also opens its file browser (`open_files_tab` alone opens it again, `home_files_tab` is the tab
of one showing the terminal's home), `open_new_terminal`
opens a shell of it in the side panel and `open_terminal_options` opens a terminal's More options
in the Terminal menu (System info, View files, Terminal settings); `chat_requests` is every
streamed request the provider received, the ones the cache sees, and `this_turns_tool_results`
what the model's own tool calls returned since the last question.
"""

from __future__ import annotations

import itertools
import re

from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.open_terminal import HOME_TAB
from harness.upstream import Reply
from utils.chat_surface import ChatSurface
from utils.chat_ui import (
    Chat,
    chat_input,
    chat_scope,
    close_menu,
    expect_reply,
    open_add_context,
    open_input_dialog,
    open_input_menu,
    send,
)
from utils.menus import late_menu_entry
from utils.shell_tab import panel_of_the_added_tab
from utils.tooltips import tooltip_button

CALL_NUMBERS = itertools.count(1)


def attach(chat: Chat, name: str, content: str | bytes, mime_type: str = "text/plain") -> None:
    page = chat.page if isinstance(chat, ChatSurface) else chat
    menu = open_input_menu(chat)
    with page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    buffer = content.encode() if isinstance(content, str) else content
    chooser.value.set_files({"name": name, "mimeType": mime_type, "buffer": buffer})


def attach_from_menu(chat: Chat, submenu: str, name: str) -> None:
    """Attach a knowledge base, note or chat through the chat input's More menu, Attachments."""
    menu = open_add_context(chat)
    menu.get_by_role("menuitem", name=submenu).click()
    late_menu_entry(menu, name).first.click()
    expect(chat_scope(chat).locator("form").get_by_text(name).first).to_be_visible()
    # wait for the dropdown's fade-out so the next menu or dialog lookup does not see it
    expect(menu).to_have_count(0)


def ask(page: Page, upstream, prompt: str, *replies: Reply) -> None:
    """Send `prompt` and wait for the last scripted reply's text to show."""
    for scripted in replies:
        scripted.match = reply.answering(prompt)
        upstream.queue(scripted)
    send(page, prompt)
    expect_reply(page, replies[-1].content)


def calling(name: str, arguments: dict, **options) -> Reply:
    return reply.tool_call(name, arguments, call_id=f"call_{next(CALL_NUMBERS)}", **options)


def calling_together(*calls: tuple[str, dict]) -> Reply:
    return Reply(tool_calls=[calling(name, arguments).tool_calls[0] for name, arguments in calls])


def choose_terminal(page: Page, name: str) -> None:
    """Pick the terminal in the Machine menu; the composer's machine button then shows it."""
    expect(chat_input(page)).to_be_visible()
    expect(page.get_by_role("menu")).to_have_count(0)
    tooltip_button(page.get_by_role("main"), "Machine").click()
    page.get_by_role("menu").get_by_role("menuitemradio", name=name).click()
    expect(page.get_by_role("main").get_by_role("button", name=name, exact=True)).to_be_visible()
    # while the menu fades out, keys like the voice note's Esc are left to it
    expect(page.get_by_role("menu")).to_have_count(0)


def open_terminal_options(page: Page, name: str) -> Locator:
    """Open the Machine menu and the More options of the terminal `name` in it; returns the
    options menu."""
    expect(chat_input(page)).to_be_visible()
    # a menu just used stays in the page while it fades out, beside the one opened next
    expect(page.get_by_role("menu")).to_have_count(0)
    tooltip_button(page.get_by_role("main"), "Machine").click()
    menu = page.get_by_role("menu")
    # the button shows once the pointer is on the terminal's row
    menu.get_by_role("menuitemradio", name=name).hover()
    more = menu.get_by_role("menuitem", name=f"More options for {name}")
    more.click()
    expect(more).to_have_attribute("aria-expanded", "true")
    return page.get_by_role("menu").filter(has_not=more)


def pick_terminal(page: Page, name: str) -> None:
    choose_terminal(page, name)
    # since def1d048b picking a terminal no longer opens Files; it opens from New tab
    open_files_tab(page)


def open_files_tab(page: Page) -> Locator:
    """Open the picked terminal's File browser from the New tab menu; returns its region."""
    page.get_by_role("button", name="New tab", exact=True).click()
    # the item's name carries its shortcut hint once the shortcuts have loaded
    page.get_by_role("menu").get_by_role("menuitem", name=re.compile(r"^Files\b")).click()
    files = page.get_by_role("region", name="File browser")
    expect(files).to_be_visible()
    # wait for the New tab menu's fade-out so the next menu lookup sees only the new menu
    expect(page.get_by_role("menu")).to_have_count(0)
    return files


def home_files_tab(page: Page) -> Locator:
    """The tab of a Files view on the terminal's home. The tab of a chat not saved yet is named Home
    as well, and the folder's path in this tab's tooltip tells them apart."""
    path = page.get_by_title(re.compile(r"^\/"))
    return page.get_by_role("tab", name=HOME_TAB, exact=True).and_(path)


def open_new_terminal(page: Page) -> Locator:
    """Open a shell of the picked terminal from the New tab menu of the Files tab's pane; returns
    its panel."""
    # a new tab opens in the pane whose New tab was pressed, beside the conversation once split;
    # since 0b7e7b3f7 the Files tab is named after the folder it shows
    files_view = page.get_by_role("tabpanel").filter(
        has=page.get_by_role("region", name="File browser")
    )
    files_tab = page.locator(f'[id="{files_view.get_attribute("aria-labelledby")}"]')
    files_pane = page.locator("[data-panel-tab-bar]").filter(has=files_tab)
    files_pane.get_by_role("button", name="New tab", exact=True).click()
    entry = page.get_by_role("menu").get_by_role("menuitem", name="New Terminal")
    return panel_of_the_added_tab(page, entry.click)


def chat_requests(upstream) -> list[dict]:
    return [body for body in upstream.chat_requests() if body.get("stream")]


def offered_tools(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def called_tools(request: dict) -> set[str]:
    """Every tool the model called in the conversation `request` carries."""
    return {
        call["function"]["name"]
        for message in reply.conversation(request)
        for call in message.get("tool_calls") or []
    }


def this_turns_tool_results(request: dict) -> list[dict]:
    """The results of the tools the model called since the last question in `request`."""
    turn = reply.conversation(request)
    asked = max(index for index, entry in enumerate(turn) if entry["role"] == "user")
    return [entry for entry in turn[asked:] if entry["role"] == "tool"]


def tool_results(request: dict) -> str:
    return "\n".join(
        str(entry["content"]) for entry in request["messages"] if entry["role"] == "tool"
    )


def turn_on_tool(chat: Chat, tool_name: str | re.Pattern) -> None:
    """Switch a workspace tool on for this chat from the Integrations menu."""
    tools = open_input_dialog(chat, re.compile(r"^Tools"), "Tools")
    tool = tools.get_by_role("menuitemcheckbox", name=tool_name)
    tool.click()
    expect(tool).to_have_attribute("aria-checked", "true")
    close_menu(chat)
