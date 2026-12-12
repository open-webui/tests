"""What a page does over its live connection: how much it receives and which sockets it holds.

Open the page with `page_for(actor, init_script=COUNT_RECEIVED)`; `received(page)` is then the
number of characters of every frame its sockets got since the page loaded. Read it before and
after a step and compare the difference with the size of what the step added. The sockets stay
the browser's own, as `harness.reply_gate` needs.

`LiveConnections(page)` watches every socket the page opens from then on, through Playwright's
own websocket events: `still_open()` lists the ones not closed yet, and `wait_until_closed()` and
`wait_until_open()` wait a bounded time for the page to close or open one.
"""

from __future__ import annotations

import time

from playwright.sync_api import Page, WebSocket

COUNT_RECEIVED = r"""
(() => {
    const PageWebSocket = window.WebSocket;
    window.__socketReceived = 0;
    window.WebSocket = new Proxy(PageWebSocket, {
        construct: (target, args) => {
            const socket = new target(...args);
            socket.addEventListener('message', (event) => {
                const data = event.data;
                window.__socketReceived +=
                    typeof data === 'string' ? data.length : (data.byteLength ?? data.size ?? 0);
            });
            return socket;
        }
    });
})();
"""


def received(page: Page) -> int:
    return page.evaluate("window.__socketReceived")


class LiveConnections:
    """Every socket a page opens after this is made, and whether each is still open."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.opened: list[WebSocket] = []
        page.on("websocket", self._remember)

    def _remember(self, socket: WebSocket) -> None:
        self.opened.append(socket)

    def still_open(self) -> list[str]:
        return [socket.url for socket in self.opened if not socket.is_closed()]

    def wait_until_closed(self, timeout_s: float) -> list[str]:
        """The sockets still open once all closed or `timeout_s` ran out, whichever came first."""
        deadline = time.monotonic() + timeout_s
        while self.still_open() and time.monotonic() < deadline:
            self.page.wait_for_timeout(100)
        return self.still_open()

    def wait_until_open(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while not self.still_open() and time.monotonic() < deadline:
            self.page.wait_for_timeout(100)
        return bool(self.still_open())
