"""Journey: a document attached in the chat composer that cannot be read says why.

The composer uploads an attachment and follows its processing; when reading it fails, the
reason the server stored is shown as a warning: a PDF that needs a password to open (which pypdf
cannot decrypt) says so. Twin of the password case in integration/deps/test_document_extraction.py.

Discriminates: on dev ef67cc3fa, with the loader opening a locked PDF with its owner password the
PDF is read without a warning.

The test runs in the main chat and in a side chat, which attaches through its own More menu and
shows the same warning. The side chat variants are green on dev c15f28649 and on dev e791cbdde.

An .rst case here showed the missing pandoc program and caught
https://github.com/open-webui/open-webui/issues/35064. Since dev d426c4485 the default install
reads .rst as plain text without pandoc, so no upload reaches that message any more; the
integration suite pins what the formats that need the `unstructured` extra answer instead.
"""

from __future__ import annotations

import io

import pytest
from playwright.sync_api import expect

from utils.chat_ui import Chat, chat_input, open_input_menu

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

WARNING_TIMEOUT_MS = 30_000


def _attach(chat: Chat, name: str, mime_type: str, content: bytes) -> None:
    expect(chat_input(chat)).to_be_visible()
    menu = open_input_menu(chat)
    with chat.page.expect_file_chooser() as chooser:
        menu.get_by_role("menuitem", name="Upload Files").click()
    chooser.value.set_files({"name": name, "mimeType": mime_type, "buffer": content})


def _locked_pdf() -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(user_password="harbour-password", owner_password="harbour-owner")
    locked = io.BytesIO()
    writer.write(locked)
    return locked.getvalue()


def test_an_attached_pdf_that_needs_a_password_says_it_cannot_be_read(chat_for, make_user):
    chat = chat_for(make_user())

    _attach(chat, "survey.pdf", "application/pdf", _locked_pdf())

    expect(chat.page.get_by_text("decrypt", exact=False)).to_be_visible(timeout=WARNING_TIMEOUT_MS)
