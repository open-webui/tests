"""Journey: chats move into another account through every format the importer reads.

Export Chats in one account's Data Controls downloads a file that Import Chats in a fresh
account's Data Controls reads back: the chat shows in the sidebar with its conversation, and the
next message carries on from it, so the model is sent the imported turns. The same importer reads
a ChatGPT `conversations.json` (turned into a chat of its user and assistant turns, its folder
entries skipped, edited prompts and regenerated replies kept as switchable branches while hidden,
empty and internal tool entries are omitted) and the bare chat objects of old exports, and a file
of exported chats dropped onto the sidebar's Chats list is imported as well.

Discriminates: passes on dev ebc6add67; in a frontend copy whose importer sends the ChatGPT file
without converting it, sends a bare chat object without wrapping it and whose sidebar drop
ignores the dropped file, the format and drop tests fail, and in a backend copy whose
`POST /api/v1/chats/import` stores every chat with an empty history the carry-on test fails. The
branching ChatGPT regression test (open-webui/open-webui#36494) fails on dev 73cc89edb8 (edited
prompts, regenerated replies and hidden or internal tool nodes are flattened into one linear list)
and passes on fix 9626bd8673.
"""

from __future__ import annotations

import json
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.upstream import MOCK_MODEL_ID
from utils.chat_ui import conversation, expect_reply, replies, send
from utils.setting_rows import setting_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

QUESTION = "how long do the tide pools stay open?"
ANSWER = "About two hours either side of low tide."


def _bare_chat(title: str) -> dict:
    """A chat object as the client stores it, the shape old exports listed without a wrapper."""
    question = {"id": "q1", "parentId": None, "childrenIds": ["a1"], "role": "user"}
    answer = {"id": "a1", "parentId": "q1", "childrenIds": [], "role": "assistant", "done": True}
    messages = [{**question, "content": QUESTION}, {**answer, "content": ANSWER}]
    return {
        "title": title,
        "models": [MOCK_MODEL_ID],
        "messages": messages,
        "history": {"currentId": "a1", "messages": {entry["id"]: entry for entry in messages}},
    }


def _store_chat(account, title: str) -> None:
    with account.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": _bare_chat(title)})
    assert created.status_code == 200, created.text


def _open_sidebar(page: Page) -> Locator:
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    return page.get_by_role("navigation", name="Chat history")


DATA_CONTROLS = "/?settings=data_controls"


def _data_controls(page: Page) -> Locator:
    settings = page.get_by_role("dialog")
    expect(settings.get_by_text("Export Chats", exact=True)).to_be_visible()
    return settings


def _export(page: Page) -> bytes:
    settings = _data_controls(page)
    with page.expect_download() as downloaded:
        setting_button(settings, "Export Chats").click()
    with open(downloaded.value.path(), "rb") as exported:
        return exported.read()


def _import(page: Page, content: bytes, imported: int, *, filename: str = "chats.json") -> None:
    settings = _data_controls(page)
    with page.expect_file_chooser() as chooser:
        setting_button(settings, "Import Chats").click()
    chooser.value.set_files({"name": filename, "mimeType": "application/json", "buffer": content})
    expect(page.get_by_text(f"Successfully imported {imported} chats.")).to_be_visible()
    page.keyboard.press("Escape")


def _open_imported(page: Page, title: str) -> None:
    page.goto("/")
    _open_sidebar(page).get_by_role("link", name=title).click()
    expect(page).to_have_url(re.compile(r"/c/"))


def _titles(account) -> set[str]:
    with account.client() as client:
        listed = client.get("/api/v1/chats/")
    assert listed.status_code == 200, listed.text
    return {chat["title"] for chat in listed.json()}


def test_exported_chats_import_into_a_fresh_account_and_carry_on(page_for, make_user, upstream):
    owner, newcomer = make_user(), make_user()
    title = f"Tide pools {uuid.uuid4().hex[:6]}"
    _store_chat(owner, title)
    exported = _export(page_for(owner, path=DATA_CONTROLS))

    page = page_for(newcomer, path=DATA_CONTROLS)
    _import(page, exported, 1)
    _open_imported(page, title)
    expect(conversation(page).get_by_text(QUESTION)).to_be_visible()
    expect_reply(page, ANSWER)

    follow_up = "and at spring tide?"
    upstream.queue(reply.text("A little longer.", match=reply.answering(follow_up)))
    send(page, follow_up)
    expect_reply(page, "A little longer.")
    sent = reply.conversation(next(filter(reply.answering(follow_up), upstream.chat_requests())))
    assert [entry["content"] for entry in sent if entry["role"] != "system"] == [
        QUESTION,
        ANSWER,
        follow_up,
    ]

    page.reload()
    expect_reply(page, "A little longer.")
    assert _titles(newcomer) == {title}
    assert _titles(owner) == {title}


def _chatgpt_turn(turn_id: str, parent: str, child: str | None, role: str, text: str) -> dict:
    message = {
        "id": turn_id,
        "author": {"role": role},
        "content": {"content_type": "text", "parts": [text]},
        "create_time": 1_700_000_100,
        "metadata": {"model_slug": "gpt-4o"} if role == "assistant" else {},
    }
    children = [child] if child else []
    return {"id": turn_id, "message": message, "parent": parent, "children": children}


def _chatgpt_conversation(title: str) -> dict:
    root = {"id": "root", "message": None, "parent": None, "children": ["q1"]}
    return {
        "id": f"conversation-{uuid.uuid4().hex[:8]}",
        "title": title,
        "create_time": 1_700_000_000,
        "update_time": 1_700_000_200,
        "mapping": {
            "root": root,
            "q1": _chatgpt_turn("q1", "root", "a1", "user", QUESTION),
            "a1": _chatgpt_turn("a1", "q1", None, "assistant", ANSWER),
        },
    }


def test_a_chatgpt_export_imports_as_a_chat_of_its_turns(page_for, make_user):
    account = make_user()
    title = f"From ChatGPT {uuid.uuid4().hex[:6]}"
    project_entry = {"id": "project-1", "title": "A ChatGPT project"}
    export = [_chatgpt_conversation(title), project_entry]
    page = page_for(account, path=DATA_CONTROLS)

    _import(page, json.dumps(export).encode(), 1)

    _open_imported(page, title)
    expect(conversation(page).get_by_text(QUESTION)).to_be_visible()
    expect_reply(page, ANSWER)
    assert _titles(account) == {title}


def test_bare_chat_objects_of_an_old_export_import(page_for, make_user):
    account = make_user()
    title = f"Old export {uuid.uuid4().hex[:6]}"
    page = page_for(account, path=DATA_CONTROLS)

    _import(page, json.dumps([_bare_chat(title)]).encode(), 1)

    _open_imported(page, title)
    expect(conversation(page).get_by_text(QUESTION)).to_be_visible()
    expect_reply(page, ANSWER)


def test_exported_chats_dropped_on_the_sidebar_chat_list_are_imported(page_for, make_user):
    owner, newcomer = make_user(), make_user()
    title = f"Dropped {uuid.uuid4().hex[:6]}"
    _store_chat(owner, title)
    exported = _export(page_for(owner, path=DATA_CONTROLS)).decode()
    page = page_for(newcomer)
    sidebar = _open_sidebar(page)
    chats_section = sidebar.get_by_role("button", name="Chats", exact=True)
    expect(chats_section).to_be_visible()

    dropped = page.evaluate_handle(
        """(text) => {
            const transfer = new DataTransfer();
            transfer.items.add(new File([text], 'chats.json', { type: 'application/json' }));
            return transfer;
        }""",
        exported,
    )
    chats_section.dispatch_event("drop", {"dataTransfer": dropped})

    expect(sidebar.get_by_role("link", name=title)).to_be_visible()
    assert _titles(newcomer) == {title}


def _chatgpt_node(
    node_id: str,
    parent: str | None,
    children: list[str],
    role: str,
    text: str,
    *,
    create_time: int,
    recipient: str | None = None,
    metadata: dict | None = None,
) -> dict:
    node_metadata = {"model_slug": "gpt-4o"} if role == "assistant" else {}
    if metadata:
        node_metadata.update(metadata)
    message: dict = {
        "id": node_id,
        "author": {"role": role},
        "content": {"content_type": "text", "parts": [text]},
        "create_time": create_time,
        "metadata": node_metadata,
    }
    if recipient is not None:
        message["recipient"] = recipient
    return {"id": node_id, "message": message, "parent": parent, "children": children}


def _chatgpt_branching_conversation(title: str) -> tuple[dict, dict[str, str]]:
    """ChatGPT export with edited root prompt, regenerated reply and skipped internal nodes."""
    texts = {
        "hidden_context": "Hidden profile note that must not appear",
        "original_prompt": "Where do sea otters sleep?",
        "original_reply": "In kelp beds along the coast.",
        "edited_prompt": "Where do harbour seals rest?",
        "first_regen_reply": "On sandy tidal flats.",
        "tool_call": 'search("harbour seal haul-out sites")',
        "tool_result": "Raw search snippet payload",
        "second_regen_reply": "On rocky reefs and sandbars at low tide.",
        "trailing_tool": "Trailing tool bookkeeping payload",
    }
    mapping = {
        "root": {"id": "root", "message": None, "parent": None, "children": ["hidden-ctx"]},
        "hidden-ctx": _chatgpt_node(
            "hidden-ctx",
            "root",
            ["prompt-v1", "prompt-v2"],
            "user",
            texts["hidden_context"],
            create_time=1_700_000_050,
            metadata={"is_visually_hidden_from_conversation": True},
        ),
        "prompt-v1": _chatgpt_node(
            "prompt-v1",
            "hidden-ctx",
            ["reply-b1"],
            "user",
            texts["original_prompt"],
            create_time=1_700_000_100,
        ),
        "reply-b1": _chatgpt_node(
            "reply-b1",
            "prompt-v1",
            [],
            "assistant",
            texts["original_reply"],
            create_time=1_700_000_110,
        ),
        "prompt-v2": _chatgpt_node(
            "prompt-v2",
            "hidden-ctx",
            ["reply-b2-v1", "preamble-empty"],
            "user",
            texts["edited_prompt"],
            create_time=1_700_000_200,
        ),
        "reply-b2-v1": _chatgpt_node(
            "reply-b2-v1",
            "prompt-v2",
            [],
            "assistant",
            texts["first_regen_reply"],
            create_time=1_700_000_210,
        ),
        "preamble-empty": _chatgpt_node(
            "preamble-empty",
            "prompt-v2",
            ["tool-call"],
            "assistant",
            "",
            create_time=1_700_000_220,
        ),
        "tool-call": _chatgpt_node(
            "tool-call",
            "preamble-empty",
            ["tool-result"],
            "assistant",
            texts["tool_call"],
            create_time=1_700_000_221,
            recipient="web",
        ),
        "tool-result": _chatgpt_node(
            "tool-result",
            "tool-call",
            ["reply-b2-v2"],
            "tool",
            texts["tool_result"],
            create_time=1_700_000_222,
        ),
        "reply-b2-v2": _chatgpt_node(
            "reply-b2-v2",
            "tool-result",
            ["trailing-tool"],
            "assistant",
            texts["second_regen_reply"],
            create_time=1_700_000_225,
            recipient="all",
        ),
        "trailing-tool": _chatgpt_node(
            "trailing-tool",
            "reply-b2-v2",
            [],
            "tool",
            texts["trailing_tool"],
            create_time=1_700_000_226,
        ),
    }
    conversation_export = {
        "id": f"conversation-{uuid.uuid4().hex[:8]}",
        "title": title,
        "create_time": 1_700_000_000,
        "update_time": 1_700_000_300,
        "current_node": "trailing-tool",
        "mapping": mapping,
    }
    return conversation_export, texts


def _expect_active_branch(page: Page, texts: dict[str, str]) -> tuple[Locator, Locator]:
    chat = conversation(page)
    user_turns = chat.get_by_role("listitem").filter(has=page.locator(".chat-user"))
    assistant_turns = chat.get_by_role("listitem").filter(has=page.locator(".chat-assistant"))
    expect(chat.locator(".chat-user")).to_have_count(1)
    expect(replies(page)).to_have_count(1)
    expect(chat.get_by_role("listitem")).to_have_count(2)
    expect(user_turns.first).to_contain_text(texts["edited_prompt"])
    expect(user_turns.first.get_by_text("2/2")).to_be_visible()
    expect_reply(page, texts["second_regen_reply"])
    expect(assistant_turns.first.get_by_text("2/2")).to_be_visible()
    for hidden_key in (
        "hidden_context",
        "original_prompt",
        "original_reply",
        "first_regen_reply",
        "tool_call",
        "tool_result",
        "trailing_tool",
    ):
        expect(chat.get_by_text(texts[hidden_key])).to_be_hidden()
    return user_turns.first, assistant_turns.first


@pytest.mark.regression
def test_chatgpt_import_preserves_branches_and_skips_hidden_or_tool_nodes(page_for, make_user):
    """open-webui/open-webui#36494: ChatGPT imports flattened branches and kept internal entries."""
    account = make_user()
    title = f"Branching ChatGPT {uuid.uuid4().hex[:6]}"
    exported_chat, texts = _chatgpt_branching_conversation(title)
    page = page_for(account, path=DATA_CONTROLS)

    _import(page, json.dumps([exported_chat]).encode(), 1, filename="conversations.json")
    _open_imported(page, title)

    user_turn, assistant_turn = _expect_active_branch(page, texts)

    assistant_turn.hover()
    assistant_turn.get_by_role("button", name="Previous message").click()
    expect(replies(page)).to_have_count(1)
    expect_reply(page, texts["first_regen_reply"])
    expect(assistant_turn.get_by_text("1/2")).to_be_visible()
    expect(conversation(page).get_by_text(texts["second_regen_reply"])).to_be_hidden()

    assistant_turn.hover()
    assistant_turn.get_by_role("button", name="Next message").click()
    expect_reply(page, texts["second_regen_reply"])
    expect(assistant_turn.get_by_text("2/2")).to_be_visible()

    user_turn.hover()
    user_turn.get_by_role("button", name="Previous message").click()
    expect(conversation(page).locator(".chat-user")).to_have_count(1)
    expect(replies(page)).to_have_count(1)
    expect(user_turn).to_contain_text(texts["original_prompt"])
    expect(user_turn.get_by_text("1/2")).to_be_visible()
    expect_reply(page, texts["original_reply"])
    expect(conversation(page).get_by_text("2/2")).to_be_hidden()
    expect(conversation(page).get_by_text("1/2")).to_have_count(1)
    expect(conversation(page).get_by_text(texts["edited_prompt"])).to_be_hidden()
    expect(conversation(page).get_by_text(texts["second_regen_reply"])).to_be_hidden()

    user_turn.hover()
    user_turn.get_by_role("button", name="Next message").click()
    _expect_active_branch(page, texts)

    page.reload()
    user_turn, assistant_turn = _expect_active_branch(page, texts)

    assistant_turn.hover()
    assistant_turn.get_by_role("button", name="Previous message").click()
    expect_reply(page, texts["first_regen_reply"])
    expect(assistant_turn.get_by_text("1/2")).to_be_visible()

    user_turn.hover()
    user_turn.get_by_role("button", name="Previous message").click()
    expect(user_turn).to_contain_text(texts["original_prompt"])
    expect(user_turn.get_by_text("1/2")).to_be_visible()
    expect_reply(page, texts["original_reply"])
