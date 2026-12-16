"""Journey: what the artifacts pane shows for the HTML, CSS, JavaScript and SVG blocks of a reply.

An SVG block opens the pane on the drawing itself, sanitised in the page rather than framed, and
offers no full screen. HTML, CSS and JavaScript blocks of one reply make one page: the CSS styles
the HTML and the script runs inside the page's own frame, which cannot reach the chat around it.
Two HTML blocks in one reply are two versions, and a block's Preview button moves the pane to
that block's version, also when the pane was closed first. The pane's Copy puts the whole page
on the clipboard and Download saves it as an HTML file. The Content Security Policy the admin
set for frames (`IFRAME_CSP`) goes into the page, so a policy without scripts stops its script
although the frame allows scripts. Versions and full screen of HTML artifacts are covered in
test_artifacts_versions.py.

Discriminates: passes on the dev ebc6add67 build. In its mutation build (the `rendering-front`
copy: SVG blocks no longer collected as artifacts, CSS and JavaScript blocks left out of the
page and Preview no longer selecting the block's version) the SVG, page and Preview tests go red;
the Copy and Download test stays green there as a control. The closed pane test goes red on the
0.12.4 pre-fix build (9862a5bd6 reverted among other fixes): the reopened pane shows the newest
version. Retargeted for 2d7cf5ec9, which shows the pane as a tab of the side panel: the test
closes that tab. Retargeted for 8cd2d2e63, which renamed that tab from Artifacts to Preview and
the downloaded file prefix from `artifact-` to `preview-`. Since 0b6d43405 the pane opens beside
the conversation, so the Preview test checks the split instead of turning it on.

Every test runs in the main chat and in a side chat (`utils/chat_surface.py`), the SVG and page
tests in every way a side chat starts and every state it can be in. The page has one artifacts
pane, which shows the main chat's artifacts, so a side chat answer's blocks never reach it
(open-webui/open-webui#34026; PR open-webui/open-webui#34064 leaves it as it is): the side chat
variants are red on dev c15f28649 and on dev e791cbdde.

The frame policy test moved here from the HTML preview of a terminal a person added themselves,
which Open WebUI removed in 44d55bd0f; it shares the policy step of every framed page.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.actors import create_user
from utils.chat_surface import EVERYWHERE, ChatSurface
from utils.chat_ui import artifacts_pane, expect_reply, expect_split_screen, last_reply, send
from utils.clipboard import read_text
from utils.tooltips import tooltip_button, wake_tooltips

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SUN = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60" width="240" height="120">'
    '<circle cx="30" cy="30" r="20" fill="orange"/>'
    '<text x="60" y="35">Sunny day</text></svg>'
)
PAGE_BLOCKS = (
    "```html\n<h1 id='title'>Harbour page</h1>\n<p id='note'>waiting</p>\n```\n\n"
    "```css\n#title { color: rgb(0, 128, 0); }\n```\n\n"
    "```javascript\n"
    "document.getElementById('note').textContent = 'script ran';\n"
    "try { parent.document.title = 'changed by the artifact'; } catch (error) {\n"
    "  document.getElementById('note').textContent += ', chat out of reach';\n"
    "}\n```"
)

POLICY = "script-src 'none'"


def fenced(lang: str, code: str) -> str:
    return f"```{lang}\n{code}\n```"


def ask(chat: ChatSurface, upstream, answer: str, prompt: str) -> Locator:
    upstream.queue(reply.text(f"{answer}\n\nArtifact done.", match=reply.answering(prompt)))
    send(chat, prompt)
    expect_reply(chat, "Artifact done.")
    return last_reply(chat)


def artifact_page(page: Page):
    return artifacts_pane(page).frame_locator("iframe")


# the model count cannot matter: the pane shows the blocks of the reply that holds them
@pytest.mark.chat_surfaces(*EVERYWHERE)
def test_an_svg_block_opens_the_pane_on_the_drawing(chat_for, make_user, upstream):
    """In a side chat: open-webui/open-webui#34026."""
    chat = chat_for(make_user())
    page = chat.page

    ask(chat, upstream, fenced("svg", SUN), "draw me a sun")

    pane = artifacts_pane(page)
    expect(pane).to_contain_text("Version 1 of 1")
    drawing = pane.locator("svg").filter(has_text="Sunny day")
    expect(drawing).to_be_visible()
    expect(drawing.locator("circle")).to_have_attribute("fill", "orange")
    expect(pane.locator("iframe")).to_have_count(0)
    wake_tooltips(pane.get_by_role("button"))
    tooltips = pane.get_by_role("button").evaluate_all(
        "buttons => buttons.map(button => button.parentElement?._tippy?.props.content)"
    )
    assert "Download" in tooltips and "Open in full screen" not in tooltips, tooltips


@pytest.mark.chat_surfaces(*EVERYWHERE)
def test_html_css_and_script_blocks_make_one_styled_page_that_cannot_reach_the_chat(
    chat_for, make_user, upstream
):
    """In a side chat: open-webui/open-webui#34026."""
    chat = chat_for(make_user())
    page = chat.page

    ask(chat, upstream, PAGE_BLOCKS, "build me a harbour page")

    expect(artifacts_pane(page)).to_contain_text("Version 1 of 1")
    title = artifact_page(page).locator("#title")
    expect(title).to_have_text("Harbour page")
    expect(title).to_have_css("color", "rgb(0, 128, 0)")
    expect(artifact_page(page).locator("#note")).to_have_text("script ran, chat out of reach")
    assert page.title() != "changed by the artifact"


@pytest.mark.slow
def test_the_admins_frame_policy_is_put_into_the_page(page_for, instance_with):
    guarded = instance_with({"IFRAME_CSP": POLICY})
    page = page_for(create_user(guarded))
    prompt = "build me a harbour page under the policy"
    guarded.upstream.queue(
        reply.text(f"{PAGE_BLOCKS}\n\nArtifact done.", match=reply.answering(prompt))
    )

    send(page, prompt)
    expect_reply(page, "Artifact done.")

    expect(artifact_page(page).locator("#title")).to_have_text("Harbour page")
    policy = artifact_page(page).locator('meta[http-equiv="Content-Security-Policy"]')
    expect(policy).to_have_attribute("content", POLICY)
    artifacts_pane(page).locator("iframe").element_handle().content_frame().wait_for_load_state()
    # the frame allows scripts by default; it is the admin's policy that stops this one
    expect(artifact_page(page).locator("#note")).to_have_text("waiting")


def test_preview_moves_the_pane_to_that_blocks_version(chat_for, make_user, upstream):
    """In a side chat: open-webui/open-webui#34026."""
    chat = chat_for(make_user())
    page = chat.page
    answer = (
        fenced("html", "<h1>first draft</h1>") + "\n\n" + fenced("html", "<h1>second draft</h1>")
    )

    box = ask(chat, upstream, answer, "give me two drafts")

    pane = artifacts_pane(page)
    expect(pane).to_contain_text("Version 2 of 2")
    expect(artifact_page(page).locator("h1")).to_have_text("second draft")
    expect_split_screen(chat)
    box.get_by_role("button", name="Preview", exact=True).first.click()
    expect(pane).to_contain_text("Version 1 of 2")
    expect(artifact_page(page).locator("h1")).to_have_text("first draft")


def test_preview_on_an_earlier_block_reopens_the_closed_pane_on_that_blocks_version(
    chat_for, make_user, upstream
):
    """open-webui/open-webui#32688, fix 9862a5bd6: the reopened pane showed the newest version.

    In a side chat: open-webui/open-webui#34026."""
    chat = chat_for(make_user())
    page = chat.page
    answer = fenced("html", "<h1>first plan</h1>") + "\n\n" + fenced("html", "<h1>second plan</h1>")
    box = ask(chat, upstream, answer, "give me two plans")
    pane = artifacts_pane(page)
    expect(pane).to_contain_text("Version 2 of 2")

    # a side chat's tab is "Preview · <its title>" since 8cd2d2e63 (formerly "Artifacts")
    page.get_by_role("button", name=re.compile(r"^Close Preview( · .+)?$")).click()
    expect(pane).to_have_count(0)
    box.get_by_role("button", name="Preview", exact=True).first.click()

    expect(pane).to_contain_text("Version 1 of 2")
    expect(artifact_page(page).locator("h1")).to_have_text("first plan")


def test_copy_and_download_give_the_whole_page(chat_for, make_user, upstream):
    """In a side chat: open-webui/open-webui#34026."""
    chat = chat_for(make_user(), permissions=["clipboard-read", "clipboard-write"])
    page = chat.page
    ask(chat, upstream, fenced("html", "<h1>saved card</h1>"), "make a card to keep")
    pane = artifacts_pane(page)
    expect(artifact_page(page).locator("h1")).to_have_text("saved card")
    chat_id = page.url.rsplit("/", 1)[-1]

    pane.get_by_role("button", name="Copy", exact=True).click()

    expect(pane.get_by_role("button", name="Copied", exact=True)).to_be_visible()
    copied = read_text(page)
    assert re.search(r"<!DOCTYPE html>.*<h1>saved card</h1>", copied, re.S), copied
    with page.expect_download() as download_info:
        tooltip_button(pane, "Download").click()
    download = download_info.value
    assert download.suggested_filename == f"preview-{chat_id}-0.html"
    with open(download.path(), encoding="utf-8") as saved:
        assert "<h1>saved card</h1>" in saved.read()
