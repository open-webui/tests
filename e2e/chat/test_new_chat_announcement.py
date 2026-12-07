"""Regression: pressing New Chat was not announced to screen readers.

Issue open-webui/open-webui#35766, fixed in 451751915. Opening a chat or Workspace from the sidebar
is announced with the page title through a live region, but New Chat changed the address and the
tab title without any live region text, from an open chat and from Workspace alike. Pressing New
Chat twice in a row clears and re-fills the live region so the unchanged title is read again, the
top bar's New Chat button on a phone announces it as well, and opening an embedded side chat does
not pollute the main page's live region.

Discriminates: passes on dev 451751915, fails on dev 4f5773ed8 (no live region text after pressing
New Chat from an open chat or the top bar, and no clear-then-announce on a repeated press).
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness import chat
from harness import upstream as reply
from utils.chat_surface import open_new_chat_tab

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

PHONE = {"width": 390, "height": 844}

RECORD_LIVE_REGION_TEXT = """() => {
  window.__announced = [];
  window.__liveSequences = new Map();
  const inLiveRegion = (node) => {
    const el = node.nodeType === 1 ? node : node.parentElement;
    return el && el.closest('[aria-live]:not([aria-live=off]), [role=status], [role=alert]');
  };
  new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      const region = inLiveRegion(mutation.target);
      if (!region) continue;
      const text = region.textContent.trim();
      if (text) window.__announced.push(text);
      const seq = window.__liveSequences.get(region) || [];
      seq.push(text);
      window.__liveSequences.set(region, seq);
    }
  }).observe(document.body, {childList: true, characterData: true, subtree: true});
}"""


def _record_after(page: Page, action) -> tuple[list[str], list[list[str]]]:
    page.evaluate("() => { window.__announced = []; window.__liveSequences.clear(); }")
    action()
    page.wait_for_timeout(1500)  # a live region fills a moment after the action
    return page.evaluate("() => [window.__announced, Array.from(window.__liveSequences.values())]")


def _announced_after(page: Page, press) -> list[str]:
    announced, _ = _record_after(page, press)
    return announced


def _seed_titled_chat(account, upstream) -> tuple[str, str]:
    title = f"Owls {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("Hoo.", match=reply.answering("Who?")))
    with account.client() as client:
        first, _ = chat.ask(client, "Who?")
        renamed = client.post(f"/api/v1/chats/{first.chat_id}", json={"chat": {"title": title}})
        assert renamed.status_code == 200, renamed.text
    return first.chat_id, title


def test_pressing_new_chat_is_announced_by_the_page_title(page_for, make_user, upstream):
    account = make_user(role="admin")
    _, title = _seed_titled_chat(account, upstream)

    page = page_for(account)
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    # the collapsed rail stays next to the open sidebar, so the open one is the last link
    new_chat = sidebar.get_by_role("link", name="New Chat", exact=True).last
    page.evaluate(RECORD_LIVE_REGION_TEXT)

    sidebar.get_by_role("button", name=title).click()
    expect(page).to_have_title(f"{title} / Open WebUI")
    announced = _announced_after(page, new_chat.click)
    expect(page).to_have_title("Open WebUI")
    assert "Open WebUI" in announced, (
        f"open-webui#35766: New Chat from an open chat announced {announced!r} to a screen reader, "
        "expected the new page's title 'Open WebUI'"
    )

    # pressing New Chat again clears the live region first so the same title is read again
    again, sequences = _record_after(page, new_chat.click)
    expect(page).to_have_title("Open WebUI")
    assert "Open WebUI" in again, (
        f"pressing New Chat a second time announced {again!r}, expected 'Open WebUI'"
    )
    assert any("" in seq and "Open WebUI" in seq[seq.index("") + 1 :] for seq in sequences), (
        f"the live region was not cleared before re-announcing 'Open WebUI': {sequences!r}"
    )

    # an embedded side chat does not announce the main page title or hijack sidebar New Chat
    sidebar.get_by_role("button", name=title).click()
    expect(page).to_have_title(f"{title} / Open WebUI")
    side_announced = _announced_after(page, lambda: open_new_chat_tab(page))
    assert not any(entry in ("Open WebUI", f"{title} / Open WebUI") for entry in side_announced), (
        f"opening an embedded side chat polluted the live region with {side_announced!r}"
    )
    after_side = _announced_after(page, new_chat.click)
    expect(page).to_have_title("Open WebUI")
    assert "Open WebUI" in after_side, (
        f"New Chat after opening an embedded side chat announced {after_side!r}, "
        "expected 'Open WebUI'"
    )

    page.goto("/workspace/models")  # Workspace is not in the sidebar's default list
    expect(page).to_have_title(re.compile("^Models / "), timeout=20_000)  # a cold load of the page
    expect(new_chat).to_be_visible()
    page.evaluate(RECORD_LIVE_REGION_TEXT)
    announced = _announced_after(page, new_chat.click)
    expect(page).to_have_title("Open WebUI")
    assert "Open WebUI" in announced, (
        f"open-webui#35766: New Chat from Workspace announced {announced!r} to a screen reader, "
        "expected the new page's title 'Open WebUI'"
    )


def test_pressing_new_chat_in_the_top_bar_is_announced_by_the_page_title(
    page_for, make_user, upstream
):
    account = make_user()
    chat_id, title = _seed_titled_chat(account, upstream)

    page = page_for(account, path=f"/c/{chat_id}", viewport=PHONE, has_touch=True)
    expect(page).to_have_title(f"{title} / Open WebUI")
    top_bar_new_chat = page.get_by_role("button", name="New Chat", exact=True)
    expect(top_bar_new_chat).to_be_visible()
    page.evaluate(RECORD_LIVE_REGION_TEXT)

    announced = _announced_after(page, top_bar_new_chat.click)
    expect(page).to_have_title("Open WebUI")
    assert "Open WebUI" in announced, (
        f"open-webui#35766: New Chat from the top bar announced {announced!r} to a screen reader, "
        "expected the new page's title 'Open WebUI'"
    )
