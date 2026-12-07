"""Regression: pressing New Chat in the sidebar was not announced to screen readers.

Issue open-webui/open-webui#35766. Opening a chat or Workspace from the sidebar is announced with
the page title through a live region, but New Chat changed the address and the tab title without
any live region text, from an open chat and from Workspace alike. The test records the text that
reaches a live region after each press and expects the new page's title.

Discriminates: passes with the fix for open-webui#35766, fails on dev 4f5773ed8 (no live region
text after either press).
"""

from __future__ import annotations

import re
import uuid

import pytest
from playwright.sync_api import Page, expect

from harness import chat
from harness import upstream as reply

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

RECORD_LIVE_REGION_TEXT = """() => {
  window.__announced = [];
  const inLiveRegion = (node) => {
    const el = node.nodeType === 1 ? node : node.parentElement;
    return el && el.closest('[aria-live]:not([aria-live=off]), [role=status], [role=alert]');
  };
  new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      const region = inLiveRegion(mutation.target);
      const text = region && region.textContent.trim();
      if (text) window.__announced.push(text);
    }
  }).observe(document.body, {childList: true, characterData: true, subtree: true});
}"""


def _announced_after(page: Page, press) -> list[str]:
    page.evaluate("() => { window.__announced = []; }")
    press()
    page.wait_for_timeout(1500)  # a live region fills a moment after the press
    return page.evaluate("() => window.__announced")


def test_pressing_new_chat_is_announced_by_the_page_title(page_for, make_user, upstream):
    account = make_user(role="admin")
    title = f"Owls {uuid.uuid4().hex[:8]}"
    upstream.queue(reply.text("Hoo.", match=reply.answering("Who?")))
    with account.client() as client:
        first, _ = chat.ask(client, "Who?")
        renamed = client.post(f"/api/v1/chats/{first.chat_id}", json={"chat": {"title": title}})
        assert renamed.status_code == 200, renamed.text

    page = page_for(account)
    page.get_by_role("button", name="Open Sidebar", exact=True).click()
    sidebar = page.get_by_role("navigation", name="Chat history")
    # the collapsed rail stays in the page next to the open sidebar, so the open one is the last link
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
