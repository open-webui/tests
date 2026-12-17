"""A page whose live connection is slow, as on a phone with a weak signal.

A page opened with `page_for(person, init_script=SLOW_SOCKET)` sends and receives every message of
the app's live connection (the Socket.IO connection under `/ws/socket.io/`) 0.4 s late in each
direction, in order. The browser's own network throttling leaves a WebSocket alone, and a proxy on
another port is a different origin, where the browser session cannot sign in.
"""

from __future__ import annotations

SLOW_SOCKET = """
(() => {
    const DELAY_MS = 400;
    const PageWebSocket = window.WebSocket;
    const setOnMessage = Object.getOwnPropertyDescriptor(PageWebSocket.prototype, 'onmessage').set;
    window.WebSocket = new Proxy(PageWebSocket, {
        construct: (target, args) => {
            const socket = new target(...args);
            if (!String(args[0]).includes('/ws/socket.io/')) return socket;
            const send = socket.send.bind(socket);
            socket.send = (data) =>
                setTimeout(() => socket.readyState === PageWebSocket.OPEN && send(data), DELAY_MS);
            Object.defineProperty(socket, 'onmessage', {
                set: (handler) =>
                    setOnMessage.call(
                        socket,
                        handler &&
                            ((event) => setTimeout(() => handler.call(socket, event), DELAY_MS))
                    )
            });
            return socket;
        }
    });
})();
"""
