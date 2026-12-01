"""How much a page receives over its live connection, for tests on what a running reply costs a tab.

Open the page with `page_for(actor, init_script=COUNT_RECEIVED)`; `received(page)` is then the
number of characters of every frame its sockets got since the page loaded. Read it before and
after a step and compare the difference with the size of what the step added. The sockets stay
the browser's own, as `harness.reply_gate` needs.
"""

from __future__ import annotations

from playwright.sync_api import Page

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
