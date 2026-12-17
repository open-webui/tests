"""The session a signed-in browser holds, for a test that calls the API as the page's account.

Open WebUI keeps a browser's session in the cookie its sign-in sets, where the page's own scripts
cannot read it. `session_token(page)` reads it from the browser, so a request from Python carries
the same session as the page; a script in the page sends the cookie by itself.
"""

from __future__ import annotations

from playwright.sync_api import Page

SESSION_COOKIE = "token"


def session_token(page: Page) -> str:
    """The token of the session `page`'s browser is signed in with."""
    tokens = [
        cookie["value"]
        for cookie in page.context.cookies(page.url)
        if cookie["name"] == SESSION_COOKIE
    ]
    assert tokens, f"the browser at {page.url} holds no session"
    return tokens[0]
