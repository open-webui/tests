"""Regression: pasted text reached the model changed, an email repeated, inline code cut short.

Issue open-webui/open-webui#24657, fix c5dac0070 (PR open-webui/open-webui#31890). With Rich Text
Input for Chat on, pasting an email or newsletter (tables nested inside other tables) looked fine
in the input, but the sent message repeated the same text as markdown table rows: converting a
table read every row below it, nested ones included, so each inner table's content was counted
again for every table around it. Only the table's own rows and cells are read now, and a plain
table still becomes one markdown table.

Pasted text with inline code in backticks shows the code formatted and keeps the character before
the opening backtick, such as the "(" of print(`value`). The formatting deleted that character
when it was not a space, so the model was sent print`value`) (open-webui/open-webui#36539, fix
e2c8cfb9b5, PR open-webui/open-webui#36544).

Discriminates: passes on the dev b859124f9 build, fails on that build with c5dac0070 reverted
(the model receives the email's text several times). The inline code test passes on the dev
d695b4f281 build and fails on a copy of it with e2c8cfb9b5 reverted (the "(" is gone).

Every test runs in the main chat and in a side chat (`utils/chat_surface.py`).
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from utils.chat_surface import ChatSurface
from utils.chat_ui import chat_input, expect_reply

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

NESTED_EMAIL = """
<table><tbody><tr><td>
  <table><tbody><tr><td>
    <table><tbody>
      <tr><td>Quarterly newsletter</td></tr>
      <tr><td>Harbour update for March</td></tr>
    </tbody></table>
  </td></tr></tbody></table>
</td></tr></tbody></table>
"""

PLAIN_TABLE = """
<table><thead><tr><th>Fruit</th><th>Colour</th></tr></thead>
<tbody><tr><td>Plum</td><td>Purple</td></tr><tr><td>Lime</td><td>Green</td></tr></tbody></table>
"""

PASTE = """
(target, [type, content]) => {
    const data = new DataTransfer();
    data.setData(type, content);
    target.dispatchEvent(
        new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true })
    );
}
"""


def paste_html(chat: ChatSurface, html: str) -> None:
    expect(chat_input(chat)).to_be_visible()
    chat_input(chat).click()
    chat_input(chat).evaluate(PASTE, ["text/html", html])


def paste_text(chat: ChatSurface, plain: str) -> None:
    expect(chat_input(chat)).to_be_visible()
    chat_input(chat).click()
    chat_input(chat).evaluate(PASTE, ["text/plain", plain])


def sent_text(upstream, words: str) -> str:
    [request] = [body for body in upstream.chat_requests() if reply.answering(words)(body)]
    [message] = [entry for entry in request["messages"] if entry["role"] == "user"]
    return message["content"]


def paste_and_send(chat: ChatSurface, upstream, html: str, words: str) -> str:
    upstream.queue(reply.text("Noted.", match=reply.answering(words)))
    paste_html(chat, html)
    chat.page.keyboard.press("Enter")
    expect_reply(chat, "Noted.")
    return sent_text(upstream, words)


def test_a_pasted_email_with_nested_tables_is_sent_once(chat_for, make_user, upstream):
    chat = chat_for(make_user())

    sent = paste_and_send(chat, upstream, NESTED_EMAIL, "Quarterly newsletter")

    assert sent.count("Quarterly newsletter") == 1, sent
    assert sent.count("Harbour update for March") == 1, sent


def test_a_pasted_plain_table_still_becomes_one_markdown_table(chat_for, make_user, upstream):
    chat = chat_for(make_user())

    sent = paste_and_send(chat, upstream, PLAIN_TABLE, "Plum")

    rows = [line.strip() for line in sent.splitlines() if line.strip()]
    assert rows == [
        "| Fruit | Colour |",
        "| --- | --- |",
        "| Plum | Purple |",
        "| Lime | Green |",
    ], sent


def test_pasted_inline_code_keeps_the_character_before_it(chat_for, make_user, upstream):
    """open-webui/open-webui#36539, fix e2c8cfb9b5 (PR #36544)."""
    chat = chat_for(make_user())
    pasted = "Call print(`value`) and run `ls` twice"
    upstream.queue(reply.text("Noted.", match=reply.answering("and run")))

    paste_text(chat, pasted)

    code = chat_input(chat).get_by_role("code")
    expect(code).to_have_text(["value", "ls"])
    expect(chat_input(chat)).to_have_text("Call print(value) and run ls twice")
    chat.page.keyboard.press("Enter")
    expect_reply(chat, "Noted.")
    assert sent_text(upstream, "and run") == pasted
