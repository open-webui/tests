"""Journey: citations of files that are not PDFs, from the reply's marker to the cited passage.

A person attaches files or a knowledge base, the model answers with `[n]` markers, and each
marker shows as a chip named after the source it points to, at the place it was written. Clicking
it, or pressing Enter on it, opens that source with the cited passage on screen and marked. Every
cited file opens in a tab beside the chat, so the answer stays readable: a text file (Markdown,
CSV, HTML) shows its whole text rendered, and a Word document opens scrolled to the cited
passage, with only that passage highlighted. Since e0eb2297d a marker highlights only the lines of
the passage that the answer text before it draws on, and the whole passage when it draws on none
of them; resting the pointer on the highlight shows
the retrieved passage, in a card at the cited text. The highlights stay on the cited text when the
window is widened or narrowed. The same holds after a reload and on a phone. A picture sent to the
model is no source, and a marker pointing past the sources shows nothing.

Dev cc2e033b0 opens a cited Word, PowerPoint or Excel file beside the chat and marks its cited
passages (9b6241e54 started the rework in the citation dialog). Dev 072d0b51d opens text files
there too, where the source dialog showed them before; the dialog gave the original file by its
name, and the tab offers no download (the download test, open-webui/open-webui#34832).

Red on dev c1f3b6fd1, each with its issue:
- the source list under a reply opens a cited Word document in the plain dialog, not beside the
  chat as its marker does (open-webui/open-webui#34831);
- an opened cited document offers no way to download the original file
  (open-webui/open-webui#34832);
- a passage cited from a long text file shows alone, never where it sits in the file
  (open-webui/open-webui#34833);
- once the window is widened, the Word document's page moves to the middle of the wider tab but
  its highlights stay where the page was, off the page to the left of the cited text, and resting
  the pointer on the cited text shows no card (fixed on dev by c3747e844).

A cited Excel row opens on its own sheet and is marked there; another marker of the same file
opens its own sheet, and a marker citing the whole workbook opens the first (fix 62e9c82857, PR
open-webui/open-webui#36556, issue #36551). A cited CSV that is not UTF-8 (Shift_JIS) opens as
its table in its own characters, with the cited row marked (fix 75331b72b9, PR #36555). Chinese
and Japanese answers mark only the matching CSV row (including a short three-character cell) and
the matching sentence inside a multi-sentence paragraph (fix c1314f8247, PR #36764, issue #36741).

Red on dev 929085ab46: a cited Excel row whose number and date cells are formatted marks none of
them and opens the first sheet (open-webui/open-webui#36721).

Discriminates: the text file and knowledge base tests pass on dev c1f3b6fd1. In copies of that
build: a Word file left out of the marker's open-beside-the-chat check turned the knowledge base
test red at the tab; no cited line kept for marking turned it red at the first highlight, with the
text file test green there as the control; a marker opening the wrong source turned the text file
test red at its first dialog. On the dev d331f062e build, before a marker marked only the lines
its sentence draws on, the Word document test fails at its second marker and the long text file
test at its second cited line. On the dev d695b4f281 build with the sheet pick undone (the
workbook's sheet finder answering none, 62e9c82857 undone) the Excel sheet test fails at its
first marker, the Shift_JIS test green there as the control; with the content route naming no
charset in a backend copy of dev 929085ab46 (75331b72b9 undone) the Shift_JIS test fails at the
tab, which shows only the retrieved text. On the pre-fix build e303a10 (before c1314f8247) the
Chinese and Japanese citation test fails because the preview either skips the three-character cell
or marks the wrong rows and the whole Japanese paragraph; it passes on v0.14.3 (c1314f8247).
"""

from __future__ import annotations

import base64
import datetime
import io
import re
import time
import uuid
from typing import Callable
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import sample_documents
from harness import upstream as reply
from harness.knowledge_bases import knowledge_base
from harness.web_retrieval import RETRIEVAL_CONFIG
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, listed_source, send
from utils.citation_marks import expect_card_at, expect_marks_on_cited_text
from utils.citations_files import (
    DOCX_TYPE,
    attach,
    expect_in_view,
    expect_marked,
    file_panel,
    file_tab,
    hover_mark_over,
    is_marked,
    source_ids_sent,
)
from utils.phone import PHONE

pytestmark = [
    pytest.mark.journey,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
    # retrieval puts the file text into the prompt only with File Context ticked
    pytest.mark.usefixtures("file_context_on"),
]

MARKDOWN = ("notes.md", "text/markdown", b"# Herons\n\nGrey **herons** wait in the reeds.\n")
CSV = ("table.csv", "text/csv", b"animal,habitat\nheron,reeds\notter,river bank\n")
HTML = (
    "page.html",
    "text/html",
    b"<html><body><h1>Otters</h1><p>Otters slide down the muddy bank.</p></body></html>",
)
PICTURE = ("picture.png", "image/png", sample_documents.png())
LEDGER = [
    f"Section {number}: ledger entry {number} records {number * 7} crates of apples."
    for number in range(60)
]
SECTION = re.compile(r"Section (\d+):")


@pytest.fixture
def one_passage_retrieval(admin, preserve):
    """Files searched by their chunks and only the best chunk cited, so a reply cites one part."""
    preserve(RETRIEVAL_CONFIG)
    with admin.client() as client:
        saved = client.post(RETRIEVAL_CONFIG[1], json={"RAG_FULL_TEXT_THRESHOLD": 0, "TOP_K": 1})
    assert saved.status_code == 200, f"setting retrieval to one chunk failed: {saved.text}"


def _ask(page: Page, upstream, answer: str | Callable[[dict], str], last_words: str) -> str:
    question = f"what do my files say? {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    send(page, question)
    expect_reply(page, last_words)
    return question


def _cited_passage(account, page: Page, name: str) -> str:
    """The passage of `name` the stored reply cites, as retrieval picked it."""
    chat_id = page.url.rsplit("/", 1)[-1]
    answer: dict = {}
    deadline = time.monotonic() + 15
    with account.client() as client:
        # the page shows the reply before the server has stored it as done
        while not answer.get("done") and time.monotonic() < deadline:
            stored = client.get(f"/api/v1/chats/{chat_id}")
            assert stored.status_code == 200, stored.text
            messages = stored.json()["chat"]["history"]["messages"].values()
            answer = next((message for message in messages if message["role"] == "assistant"), {})
            time.sleep(0.1)
    assert answer.get("done"), f"the reply was never stored as done: {answer}"
    passages = [
        text
        for source in answer.get("sources", [])
        for text, metadata in zip(source["document"], source["metadata"])
        if metadata.get("name") == name
    ]
    assert len(passages) == 1, f"expected one cited passage of {name}, the reply has {passages}"
    return passages[0]


def _upload(client, name: str, kind: str, content: bytes) -> str:
    uploaded = client.post(
        "/api/v1/files/",
        params={"process": "true", "process_in_background": "false"},
        files={"file": (name, content, kind)},
    )
    assert uploaded.status_code == 200, f"uploading {name} failed: {uploaded.text}"
    return uploaded.json()["id"]


def _expect_file_tab(page: Page, name: str, shows: list[str]) -> Locator:
    """`name` is open in a tab beside the chat with each text of `shows`; returns what it shows."""
    tab = file_tab(page, name)
    expect(tab, f"{name} did not open in a tab").to_have_attribute("aria-selected", "true")
    panel = page.locator(f"[id='{tab.get_attribute('aria-controls')}']")
    # a web page is shown in a frame of its own
    shown = panel.frame_locator("iframe").locator("body") if name.endswith(".html") else panel
    for text in shows:
        expect(shown, f"the tab of {name} lacks its text").to_contain_text(text)
    expect(chat_input(page), "the opened file hides the chat").to_be_visible()
    expect(page.get_by_role("dialog")).to_have_count(0)
    return shown


def test_cited_text_files_open_their_cited_text(page_for, make_user, upstream):
    account = make_user()
    page = page_for(account)
    attach(page, page, [MARKDOWN, CSV, HTML, PICTURE])
    expect(page.get_by_role("button", name=re.compile("picture.png"))).to_be_visible()
    question = _ask(
        page,
        upstream,
        "Herons wait [1]. Otters live by the river [2]. Otters slide [3]. Both [2][3]. "
        "The picture [4]. Herons again [1]. End of files.",
        "End of files.",
    )
    sources = source_ids_sent(upstream, question)
    assert sources == {"1": "notes.md", "2": "table.csv", "3": "page.html"}, (
        f"the model was told of other sources than the three text files: {sources}"
    )

    shown = last_reply(page)
    # each marker shows as its source's name where it was written; [4] points past the sources
    expect(shown).to_have_text(
        re.compile(
            r"Herons wait\s*notes\.md\s*\. Otters live by the river\s*table\.csv\s*\. "
            r"Otters slide\s*page\.html\s*\. Both\s*table\.csv\s*\+1\s*\. The picture\s*\. "
            r"Herons again\s*notes\.md\s*\. End of files\."
        )
    )
    expect(shown).not_to_contain_text("[")

    shows = {
        "notes.md": ["Grey herons wait in the reeds."],
        "table.csv": ["heron", "reeds", "otter", "river bank"],
        "page.html": ["Otters slide down the muddy bank."],
    }
    for name, texts in shows.items():
        shown.get_by_role("button", name=f"View source: {name}", exact=True).first.click()
        opened = _expect_file_tab(page, name, texts)
        if name == "notes.md":
            expect(opened.get_by_role("heading", name="Herons")).to_be_visible()
            expect(opened.locator("strong", has_text="herons")).to_be_visible()
        if name == "page.html":
            expect(opened.get_by_role("heading", name="Otters")).to_be_visible()
            expect(opened).not_to_contain_text("<h1>")
        page.get_by_role("button", name=f"Close {name}", exact=True).click()
        expect(file_tab(page, name)).to_have_count(0)

    # the second marker of the same file opens that file too
    shown.get_by_role("button", name="View source: notes.md", exact=True).last.click()
    _expect_file_tab(page, "notes.md", shows["notes.md"])

    # the marker of two sources shows each in its card, and each opens its own text
    group = shown.get_by_role("button", name="table.csv +1 more sources").last
    group.hover()
    card = page.locator("[data-link-preview-content]")
    expect(card.get_by_role("button", name="View source: table.csv")).to_be_visible()
    card.get_by_role("button", name="Next").click()
    card.get_by_role("button", name="View source: page.html").click()
    _expect_file_tab(page, "page.html", shows["page.html"])
    expect(card, "the card stays open over the opened file").to_have_count(0)

    # by keyboard: Enter on a marker opens it
    marker = shown.get_by_role("button", name="View source: table.csv", exact=True)
    marker.focus()
    page.keyboard.press("Enter")
    _expect_file_tab(page, "table.csv", shows["table.csv"])

    # the source list numbers the three files and opens the same text
    conversation(page).get_by_role("button", name="Toggle 3 sources").click()
    for number, name in sources.items():
        entry = listed_source(page, name)
        expect(entry).to_have_accessible_name(f"View source: {number} {name}")
        entry.click()
        _expect_file_tab(page, name, shows[name])

    page.reload()
    expect_reply(page, "End of files.")
    last_reply(page).get_by_role("button", name="View source: page.html", exact=True).click()
    _expect_file_tab(page, "page.html", shows["page.html"])


def test_a_cited_word_document_opens_beside_the_chat_at_the_cited_passage(
    page_for, make_user, upstream, one_passage_retrieval
):
    account = make_user(role="admin")
    with account.client() as client, knowledge_base(client, name="Ledger") as knowledge_id:
        file_id = _upload(client, "ledger.docx", DOCX_TYPE, sample_documents.docx(LEDGER))
        added = client.post(f"/api/v1/knowledge/{knowledge_id}/file/add", json={"file_id": file_id})
        assert added.status_code == 200, f"adding the file failed: {added.text}"

        page = page_for(account)
        chat_input(page).click()
        page.keyboard.type("#Ledger")
        page.get_by_role("tooltip").get_by_role("button", name="Ledger", exact=True).click()
        question = _ask(page, upstream, _ledger_answer, "End.")
        passage = _cited_passage(account, page, "ledger.docx")
        sent = "\n".join(
            str(message.get("content"))
            for request in upstream.chat_requests()
            if reply.answering(question)(request)
            for message in request["messages"]
        )
        sent_plain = re.sub(r"\[\d+#\d+\] ", "", sent)
        assert passage.strip() in sent_plain, "the model was not sent the passage the reply cites"
        cited = sorted(int(number) for number in SECTION.findall(passage))
        assert cited, f"the cited passage names no section: {passage!r}"
        uncited = next(number for number in range(60) if number not in cited)
        claimed = [cited[0], cited[-1]]

        shown = last_reply(page)
        expect(shown).to_have_text(
            re.compile(
                rf"Shipments went north\s*ledger\.docx\s*\. Entry {cited[0]} records .* crates"
                rf"\s*ledger\.docx"
            )
        )
        markers = shown.get_by_role("button", name="View source: ledger.docx", exact=True)
        expect(markers).to_have_count(2)

        def section(number: int):
            return (
                file_panel(page, "ledger.docx")
                .get_by_role("article")
                .get_by_text(LEDGER[number], exact=True)
            )

        def expect_opened_at_the_passage(marked: list[int]) -> None:
            expect(file_tab(page, "ledger.docx")).to_have_attribute("aria-selected", "true")
            # the answer stays readable beside the document
            expect(chat_input(page)).to_be_visible()
            expect(page.get_by_role("dialog")).to_have_count(0)
            expect_in_view(section(cited[0]))
            for number in marked:
                expect_marked(section(number))
            for number in [uncited, *(number for number in cited if number not in marked)]:
                expect(section(number)).to_be_attached()
                assert not is_marked(section(number)), f"section {number} is marked, uncited"

        # the first marker's sentence draws on no line of its own, so it cites the whole passage
        markers.first.click()
        expect_opened_at_the_passage(cited)

        # resting on the highlight shows the cited paragraph
        hover_mark_over(page, section(cited[-1]))
        card = page.get_by_role("tooltip").filter(has_text=LEDGER[cited[-1]])
        expect(card).to_be_visible()
        expect_card_at(card, section(cited[-1]))
        page.mouse.move(0, 0)

        # the highlights stay on the cited text as the window is widened and narrowed
        panel = file_panel(page, "ledger.docx")
        cited_lines = [section(number) for number in cited]
        expect_marks_on_cited_text(panel, *cited_lines)
        page.set_viewport_size({"width": 2600, "height": 1080})
        expect_marks_on_cited_text(panel, *cited_lines)
        hover_mark_over(page, section(cited[-1]))
        expect_card_at(card, section(cited[-1]))
        page.mouse.move(0, 0)
        page.set_viewport_size({"width": 1280, "height": 1080})
        expect_marks_on_cited_text(panel, *cited_lines)
        page.set_viewport_size({"width": 1920, "height": 1080})

        page.get_by_role("button", name="Close ledger.docx").click()
        expect(file_tab(page, "ledger.docx")).to_have_count(0)
        expect(markers.last).to_be_visible()

        # the second marker, by keyboard, marks only the two entries its sentence names
        markers.last.focus()
        page.keyboard.press("Enter")
        expect_opened_at_the_passage(claimed)
        page.get_by_role("button", name="Close ledger.docx").click()

        page.reload()
        expect_reply(page, "End.")
        last_reply(page).get_by_role("button", name="View source: ledger.docx").first.click()
        expect_opened_at_the_passage(cited)

        phone = page_for(account, path=urlsplit(page.url).path, **PHONE)
        expect_reply(phone, "End.")
        last_reply(phone).get_by_role("button", name="View source: ledger.docx").first.tap()
        phone_section = file_panel(phone, "ledger.docx").get_by_text(LEDGER[cited[0]], exact=True)
        expect_marked(phone_section)
        expect_in_view(phone_section)
        phone.get_by_role("button", name="Close ledger.docx").tap()
        expect(last_reply(phone)).to_be_visible()

        # once the file is gone the tab shows what was retrieved from it (since 072d0b51d; it
        # said "Preview failed" before), it does not load forever
        deleted = client.delete(f"/api/v1/files/{file_id}")
        assert deleted.status_code == 200, deleted.text
        page.reload()
        expect_reply(page, "End.")
        last_reply(page).get_by_role("button", name="View source: ledger.docx").first.click()
        expect(file_panel(page, "ledger.docx")).to_contain_text(LEDGER[cited[0]])


def _ledger_answer(request: dict) -> str:
    """A reply on the ledger passage the model was sent, its second claim naming two entries."""
    sent = "\n".join(str(message.get("content")) for message in request["messages"])
    entries = [number for number, line in enumerate(LEDGER) if line in sent]
    first, last = (entries[0], entries[-1]) if entries else (0, 0)
    paragraphs = "".join(re.findall(r"\[1#\d+\]", sent)) or "[1]"
    return (
        f"Shipments went north {paragraphs}. Entry {first} records {first * 7} crates, and entry "
        f"{last} records {last * 7} crates [1]. End."
    )


REPORT = ["The heron colony nests near the old mill.", "Otters were seen by the weir in May."]


def _attached_report(page_for, make_user, upstream) -> Page:
    page = page_for(make_user())
    attach(page, page, [("report.docx", DOCX_TYPE, sample_documents.docx(REPORT))])
    expect(page.get_by_role("button", name=re.compile("report.docx"))).to_be_visible()
    _ask(page, upstream, "Herons nest by the mill [1]. End.", "End.")
    return page


def test_the_source_list_opens_a_cited_word_document_as_its_marker_does(
    page_for, make_user, upstream
):
    """Red on dev c1f3b6fd1: open-webui/open-webui#34831; red on dev 4dc058bbb: #35165."""
    page = _attached_report(page_for, make_user, upstream)
    last_reply(page).get_by_role("button", name="View source: report.docx").click()
    line = file_panel(page, "report.docx").get_by_text(REPORT[0], exact=True)
    expect_marked(line)
    page.get_by_role("button", name="Close report.docx").click()
    expect(file_tab(page, "report.docx")).to_have_count(0)

    conversation(page).get_by_role("button", name="Toggle 1 source").click()
    listed_source(page, "report.docx").click()
    expect(file_tab(page, "report.docx")).to_have_attribute("aria-selected", "true")
    expect_marked(file_panel(page, "report.docx").get_by_text(REPORT[0], exact=True))


FETCH_BYTES = """async (url) => {
    const response = await fetch(url);
    const bytes = new Uint8Array(await response.arrayBuffer());
    let text = '';
    for (const byte of bytes) text += String.fromCharCode(byte);
    return [response.status, btoa(text)];
}"""


def test_an_opened_cited_document_downloads_the_original_file(page_for, make_user, upstream):
    """Red on dev c1f3b6fd1: open-webui/open-webui#34832, fixed by e1855444a with an Open file
    link on the document view that leads to the original file."""
    page = _attached_report(page_for, make_user, upstream)
    last_reply(page).get_by_role("button", name="View source: report.docx").click()
    panel = file_panel(page, "report.docx")
    expect(panel.get_by_text(REPORT[0], exact=True)).to_be_visible()
    open_file = panel.get_by_role("link", name="Open file")
    expect(open_file, "the opened document offers no way to the original file").to_be_visible()
    href = open_file.get_attribute("href")
    assert href, "the Open file link leads nowhere"
    # what the browser gets when the link is followed, with the account's own session
    status, body = page.evaluate(FETCH_BYTES, href)
    assert status == 200, f"opening the original file got {status}"
    from docx import Document

    served = [
        paragraph.text for paragraph in Document(io.BytesIO(base64.b64decode(body))).paragraphs
    ]
    assert served == REPORT, f"the link serves another document: {served}"


TRAIL = [
    f"Trail note {number}: the path past marker {number} climbs {number * 3} metres."
    for number in range(60)
]


def _trail_answer(request: dict) -> str:
    """A reply on the first trail note of the passage the model was sent."""
    sent = "\n".join(str(message.get("content")) for message in request["messages"])
    number = next((number for number, line in enumerate(TRAIL) if line in sent), 0)
    return f"Past marker {number} the path climbs {number * 3} metres [1]. End."


def test_a_passage_cited_from_a_long_text_file_shows_where_it_sits_in_the_file(
    page_for, make_user, upstream, one_passage_retrieval
):
    """Red on dev c1f3b6fd1: open-webui/open-webui#34833."""
    account = make_user()
    page = page_for(account)
    attach(page, page, [("trail.md", "text/markdown", "\n\n".join(TRAIL).encode())])
    expect(page.get_by_role("button", name=re.compile("trail.md"))).to_be_visible()
    _ask(page, upstream, _trail_answer, "End.")
    passage = _cited_passage(account, page, "trail.md")
    cited = [line for line in TRAIL if line in passage]
    assert cited and len(cited) < len(TRAIL), f"the reply cites no part of the file: {passage!r}"
    around = (
        TRAIL[TRAIL.index(cited[0]) - 1]
        if TRAIL.index(cited[0])
        else TRAIL[TRAIL.index(cited[-1]) + 1]
    )

    last_reply(page).get_by_role("button", name="View source: trail.md").click()
    # the file shows around the passage, and only the cited line the reply draws on is marked
    around_line = page.get_by_text(around).first
    expect(around_line, "the text around the cited passage is not shown").to_be_attached()
    expect_marked(page.get_by_text(cited[0]).first)
    assert not is_marked(around_line), f"the uncited line {around!r} is marked"
    for other in cited[1:2]:
        assert not is_marked(page.get_by_text(other).first), f"{other!r} is marked, never drawn on"


XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
TIDES = [("day", "tide"), ("Monday", "high at noon"), ("Tuesday", "low at dawn")]
FERRIES = [("route", "departs"), ("North pier", "early morning"), ("South pier", "late evening")]


def _workbook(sheets: dict[str, list[tuple]], formats: dict[str, str] | None = None) -> bytes:
    """A workbook of `sheets` in order; `formats` gives a cell's number format by its address."""
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    for address, number_format in (formats or {}).items():
        sheet_name, cell = address.split("!")
        workbook[sheet_name][cell].number_format = number_format
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _paragraph_of(request: dict, text: str) -> str:
    """The `[N#P]` marker the model was given for the paragraph holding `text`."""
    sent = "\n".join(str(message.get("content")) for message in request["messages"])
    markers = re.findall(r"(\[\d+#\d+\])\s([^\[]*)", sent)
    found = [marker for marker, paragraph in markers if text in paragraph]
    assert len(found) == 1, f"expected one paragraph with {text!r} in what the model got: {sent}"
    return found[0]


def _sheet_tab(page: Page, file: str, sheet: str) -> Locator:
    worksheets = file_panel(page, file).get_by_role("tablist", name="Worksheets")
    return worksheets.get_by_role("tab", name=sheet, exact=True)


def _sheet_row(page: Page, file: str, text: str) -> Locator:
    return file_panel(page, file).get_by_role("row").filter(has_text=text)


def test_a_cited_excel_row_opens_on_its_own_sheet(page_for, make_user, upstream):
    """Red with 62e9c82857 undone (PR #36556): open-webui/open-webui#36551, a citation from a
    later sheet opened the first sheet with nothing marked."""
    page = page_for(make_user())
    workbook = _workbook({"Tides": TIDES, "Ferries": FERRIES})
    attach(page, page, [("harbour.xlsx", XLSX_TYPE, workbook)])
    expect(page.get_by_role("button", name=re.compile("harbour.xlsx"))).to_be_visible()

    def answer(request: dict) -> str:
        ferries, tides = _paragraph_of(request, "North pier"), _paragraph_of(request, "Monday")
        return (
            f"The South pier ferry departs late evening {ferries}. On Monday the tide is high "
            f"at noon {tides}. Both sheets [1]. End."
        )

    _ask(page, upstream, answer, "End.")
    markers = last_reply(page).get_by_role("button", name="View source: harbour.xlsx", exact=True)
    expect(markers).to_have_count(3)

    markers.nth(0).click()
    expect(file_tab(page, "harbour.xlsx")).to_have_attribute("aria-selected", "true")
    expect(
        _sheet_tab(page, "harbour.xlsx", "Ferries"), "the cited sheet is not the one open"
    ).to_have_attribute("aria-selected", "true")
    expect_marked(_sheet_row(page, "harbour.xlsx", "South pier"))
    assert not is_marked(_sheet_row(page, "harbour.xlsx", "North pier")), "an uncited row is marked"

    # a marker citing the first sheet switches back to it
    markers.nth(1).click()
    expect(_sheet_tab(page, "harbour.xlsx", "Tides")).to_have_attribute("aria-selected", "true")
    expect_marked(_sheet_row(page, "harbour.xlsx", "Monday"))
    assert not is_marked(_sheet_row(page, "harbour.xlsx", "Tuesday")), "an uncited row is marked"

    # a marker citing the whole workbook opens it on its first sheet
    markers.nth(0).click()
    expect(_sheet_tab(page, "harbour.xlsx", "Ferries")).to_have_attribute("aria-selected", "true")
    markers.nth(2).click()
    expect(_sheet_tab(page, "harbour.xlsx", "Tides")).to_have_attribute("aria-selected", "true")


def test_a_cited_excel_row_marks_its_number_and_date_cells(page_for, make_user, upstream):
    """Red on dev 929085ab46: open-webui/open-webui#36721 (fixed in #36771), a number or date cell
    shown in its number format is never marked, as the cited text holds the raw value. Still red on
    dev 82b0bc811: open-webui/open-webui#36869 (fix PR #36873), dot-separated date formats such as
    dd.mm.yyyy render as raw Excel serial numbers (46374) instead of 18.12.2026."""
    fares = [
        ("route", "fare", "sails"),
        ("North pier", 4200, datetime.datetime(2026, 11, 2)),
        ("South pier", 13440, datetime.datetime(2026, 12, 18)),
    ]
    euro, day = '#,##0.00 "EUR"', "dd.mm.yyyy"
    workbook = _workbook(
        {"Tides": TIDES, "Fares": fares},
        {"Fares!B2": euro, "Fares!B3": euro, "Fares!C2": day, "Fares!C3": day},
    )
    page = page_for(make_user())
    attach(page, page, [("fares.xlsx", XLSX_TYPE, workbook)])
    expect(page.get_by_role("button", name=re.compile("fares.xlsx"))).to_be_visible()

    def answer(request: dict) -> str:
        cited = _paragraph_of(request, "South pier")
        return f"The South pier ferry costs 13440 and sails on 2026-12-18 {cited}. End."

    _ask(page, upstream, answer, "End.")
    last_reply(page).get_by_role("button", name="View source: fares.xlsx", exact=True).click()

    expect(_sheet_tab(page, "fares.xlsx", "Fares")).to_have_attribute("aria-selected", "true")
    row = _sheet_row(page, "fares.xlsx", "South pier")
    expect_marked(row.get_by_text("South pier", exact=True))
    expect_marked(row.get_by_text("13,440.00 EUR", exact=True))
    expect_marked(row.get_by_text("18.12.2026", exact=True))


# each sailing has a code, so a Japanese sentence can name its row in a word the page matches
SAILINGS = [
    ("便名", "港", "出発", "行き先"),
    ("KX-4101", "北桟橋", "早朝の便", "ひがしの島へ向かう定期船です"),
    ("KX-4202", "南桟橋", "夕方の便", "みなみの港へ向かう高速船です"),
    ("KX-4303", "西桟橋", "正午の便", "にしの灯台を回る観光船です"),
    ("KX-4404", "東桟橋", "深夜の便", "きたの漁港へ向かう貨物船です"),
]


def test_a_cited_shift_jis_csv_opens_as_its_table_with_the_row_marked(
    page_for, make_user, upstream
):
    """Red with 75331b72b9 undone (PR #36555): the tab of a cited text file that is not UTF-8
    decoded it as UTF-8, so it never showed the file's own text."""
    table = "".join(",".join(row) + "\n" for row in SAILINGS).encode("shift_jis")
    page = page_for(make_user())
    attach(page, page, [("sailings.csv", "text/csv", table)])
    expect(page.get_by_role("button", name=re.compile("sailings.csv"))).to_be_visible()
    _ask(page, upstream, "KX-4202 は夕方の便です [1]. End.", "End.")
    last_reply(page).get_by_role("button", name="View source: sailings.csv", exact=True).click()

    panel = _expect_file_tab(page, "sailings.csv", [row[3] for row in SAILINGS])
    rows = panel.get_by_role("row")
    expect(rows, "the file does not show as a table of its rows").to_have_count(len(SAILINGS))
    for row in SAILINGS:
        expect(rows.filter(has_text=row[0])).to_contain_text("".join(row))
    expect_marked(rows.filter(has_text="KX-4202"))
    for uncited in ("KX-4101", "KX-4303"):
        assert not is_marked(rows.filter(has_text=uncited)), f"the uncited row {uncited} is marked"


# whether a cited-passage mark overlaps the exact substring inside the element's text nodes
SUBSTRING_MARKED = """(element, phrase) => {
    const scope = element.closest('[role="tabpanel"]') ?? document;
    const marks = Array.from(scope.querySelectorAll('[data-quote]'))
        .map((mark) => mark.getBoundingClientRect())
        .filter((area) => area.width > 0);
    const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    const rects = [];
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const index = node.nodeValue.indexOf(phrase);
        if (index === -1) continue;
        const range = document.createRange();
        range.setStart(node, index);
        range.setEnd(node, index + phrase.length);
        for (const box of range.getClientRects()) {
            if (box.width > 0 && box.height > 0) rects.push(box);
        }
    }
    if (!rects.length) return null;
    return rects.some((box) =>
        marks.some(
            (area) =>
                area.left < box.right - 1 &&
                area.right > box.left + 1 &&
                area.top < box.bottom - 1 &&
                area.bottom > box.top + 1
        )
    );
}"""


def _expect_substring_marked(panel: Locator, phrase: str) -> None:
    panel.page.wait_for_function(
        f"([el, text]) => ({SUBSTRING_MARKED})(el, text) === true",
        arg=[panel.element_handle(), phrase],
    )


def _is_substring_marked(panel: Locator, phrase: str) -> bool:
    result = panel.evaluate(SUBSTRING_MARKED, phrase)
    assert result is not None, f"phrase {phrase!r} was not found in the opened panel"
    return bool(result)


CHINESE_PORTS = (
    "港口,班次,说明\n"
    "北海港,早班,前往东岛的客轮\n"
    "南海港,晚班,前往南岛的快船\n"
    "西海港,午班,前往西岛的货船\n"
)
JAPANESE_DIARY_SENTENCES = [
    "朝は北の灯台まで歩きました。",
    "昼は南の港で船を見ました。",
    "夕方は西の丘から海を眺めました。",
]


@pytest.mark.regression
def test_chinese_and_japanese_citations_mark_only_the_matching_row_and_sentence(
    page_for, make_user, upstream
):
    """#36741 (fix c1314f8247, PR #36764): CJK answers marked nothing, every row, the wrong cell
    or the whole paragraph instead of the matching short cell or sentence."""
    page = page_for(make_user())
    attach(
        page,
        page,
        [
            ("ports.csv", "text/csv", CHINESE_PORTS.encode("utf-8")),
            ("diary.md", "text/markdown", "".join(JAPANESE_DIARY_SENTENCES).encode("utf-8")),
        ],
    )
    expect(page.get_by_role("button", name=re.compile("diary.md"))).to_be_visible()
    _ask(
        page,
        upstream,
        "船从南海港出发 [1]。昼に南の港で船を見ました [2]。End.",
        "End.",
    )
    shown = last_reply(page)

    shown.get_by_role("button", name="View source: ports.csv", exact=True).click()
    csv_panel = _expect_file_tab(page, "ports.csv", ["北海港", "南海港", "西海港"])
    rows = csv_panel.get_by_role("row")
    south_row = rows.filter(has_text="南海港")
    expect_marked(south_row.get_by_text("南海港", exact=True))
    for uncited in ("北海港", "西海港"):
        assert not is_marked(rows.filter(has_text=uncited)), (
            f"the uncited Chinese row {uncited} is marked"
        )
    page.get_by_role("button", name="Close ports.csv", exact=True).click()
    expect(file_tab(page, "ports.csv")).to_have_count(0)

    shown.get_by_role("button", name="View source: diary.md", exact=True).click()
    md_panel = _expect_file_tab(page, "diary.md", JAPANESE_DIARY_SENTENCES)
    _expect_substring_marked(md_panel, JAPANESE_DIARY_SENTENCES[1])
    for uncited in (JAPANESE_DIARY_SENTENCES[0], JAPANESE_DIARY_SENTENCES[2]):
        assert not _is_substring_marked(md_panel, uncited), (
            f"the uncited Japanese sentence {uncited!r} is marked"
        )
