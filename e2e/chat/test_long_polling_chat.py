"""Journey: a chat streams its reply to the browser over HTTP long polling.

With `ENABLE_WEBSOCKET_SUPPORT=false`, for a proxy that cannot pass websockets, python-socketio
serves Socket.IO over HTTP long polling only and the web client connects that way. With
`ENABLE_WEBSOCKET_SUPPORT=true`, a proxy that blocks WebSocket upgrades makes the client fall back
to HTTP long polling (`2e94d3c1fc`). Over plain HTTP outside a secure context, polling requests
carry neither `Origin` nor `Sec-Fetch-Site`, so without `e4a833902b` (#36702, fixes #36701) the
connection lost its sign-in, stopped streaming replies live and kept reconnecting. Twin, in the
browser, of the long polling tests in integration/deps/test_transport_stack.py.

Discriminates: both pass on v0.14.3 (c1314f8247). On the pre-fix frontend build 13980d86de (before
e4a833902b) and in a backend copy with e4a833902b reverted, both fail because the first chunk never
streams live over plain-HTTP polling. In a backend copy with 2e94d3c1fc reverted, the
WebSocket-off test passes and the blocked-WebSocket fallback test fails because the server refuses
polling and the socket never connects.
"""

from __future__ import annotations

import threading
import uuid

import pytest
from playwright.sync_api import Response, expect

from harness import upstream as reply
from harness.actors import create_user
from utils.chat_ui import REPLY_TIMEOUT_MS, expect_reply, last_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

PROMPT = "are you there without a websocket?"
# matches e2e/models/test_chat_branch_links.py: redirect Socket.IO WebSockets to a closed port so
# the upgrade fails before reaching python-engineio, as behind a proxy that blocks WebSockets
BLOCK_WEBSOCKET = """(() => {
    window.__blockedWebSockets = 0;
    window.WebSocket = new Proxy(window.WebSocket, {
        construct: (target, args) => {
            if (String(args[0]).includes('/ws/socket.io/')) {
                window.__blockedWebSockets += 1;
                const next = [...args];
                const query = new URL(String(args[0]), location.href).search;
                next[0] = 'ws://127.0.0.1:1/ws/socket.io/' + query;
                return new target(...next);
            }
            return new target(...args);
        }
    });
})();"""


@pytest.fixture(scope="module")
def long_polling(instance_with):
    launched = instance_with({"ENABLE_WEBSOCKET_SUPPORT": "false"})
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    return launched


def _record_socket_traffic(page) -> tuple[list[str], list[str]]:
    """Collect Socket.IO URLs and 401/403 responses without blocking Playwright callbacks."""
    urls: list[str] = []
    refused: list[str] = []

    def on_request(sent) -> None:
        if "/ws/socket.io/" in sent.url:
            urls.append(sent.url)

    def on_response(response: Response) -> None:
        if "/ws/socket.io/" in response.url and response.status in (401, 403):
            refused.append(f"{response.status} {response.url}")

    page.on("request", on_request)
    page.on("response", on_response)
    return urls, refused


def _assert_streams_live(page, upstream, prompt: str, first: str, second: str) -> None:
    rest = threading.Event()
    upstream.queue(
        # the role chunk is piece 1, so hold after piece 2 (the first text chunk)
        reply.text([first, second], hold=rest, hold_after=2, match=reply.answering(prompt))
    )
    try:
        send(page, prompt)
        expect(last_reply(page)).to_contain_text(first, timeout=REPLY_TIMEOUT_MS)
    finally:
        rest.set()
    expect_reply(page, f"{first}{second}")


def test_a_reply_streams_to_the_page_over_long_polling(page_for, long_polling):
    page = page_for(create_user(long_polling))
    socket_urls, refused = _record_socket_traffic(page)

    _assert_streams_live(page, long_polling.upstream, PROMPT, "here, ", "polling")

    assert any("transport=polling" in url for url in socket_urls), socket_urls
    assert not any("transport=websocket" in url for url in socket_urls), socket_urls
    assert not refused, f"long-polling requests lost sign-in: {refused}"


@pytest.mark.regression
def test_a_reply_streams_over_long_polling_when_websockets_are_blocked(
    page_for, make_user, upstream
):
    """Regression: blocking WebSocket upgrades on plain HTTP falls back to authenticated polling
    without losing sign-in (`2e94d3c1fc`, `e4a833902b` / #36702)."""
    page = page_for(make_user(), init_script=BLOCK_WEBSOCKET)
    socket_urls, refused = _record_socket_traffic(page)

    prompt = f"fallback stream check {uuid.uuid4().hex[:6]}"
    _assert_streams_live(page, upstream, prompt, "falling ", "back")

    assert page.evaluate("window.__blockedWebSockets") >= 1, (
        "the page never attempted a WebSocket upgrade to block"
    )
    assert any("transport=polling" in url for url in socket_urls), socket_urls
    assert not refused, f"fallback polling requests lost sign-in: {refused}"
    assert "/auth" not in page.url, f"the page was sent to sign-in at {page.url}"
