"""Journey: signing out in one browser ends that browser's session and leaves the others.

An account is signed in in two browsers, one of them with two tabs. Sign Out in the user menu of
the first browser lands on the sign-in page, its second tab follows by itself, a reload keeps it
there, and the cookies that browser held, copied into a fresh browser, open the sign-in page too.
The second browser is untouched: a reply it was waiting for streams in to the end without a
reload, and after a reload it is still in the chat. Since dev 32476a1ca2 the session lives in the
database and sign-out needs no Redis, so this runs on the shared instance. Signing in brings the
browser's other tabs along: a tab waiting on the sign-in page opens the chat by itself, and after
signing in as another account it shows that account. Signing out everywhere at once is the
admin's "Sign out all devices" (e2e/admin/test_user_list.py) or a password change
(e2e/security/test_password_change_revokes_sessions.py); the HTTP side of all of this is
integration/auth/test_browser_sessions.py.

Issue open-webui/open-webui#35648: a second tab of the same browser, open on a chat, shares the
signed-out session. It reconnected a few times, drew a burst of refused requests and then showed
New Chat as if still signed in. It has to go to the sign-in page and stay there, without the burst.

Issue open-webui/open-webui#36276 (item 4, fixed by #36289): the sign-in page a person lands on
after signing out opened a live connection of its own, which checked in with the server every 30
seconds. Signing out has to leave that browser without a live connection.

Red on dev 929085ab46: the sign-in test's last step. Signing out sends every tab to the sign-in
page in its signed-out state, which never restores a session, so when the person signs in again
in one tab the other stays on the sign-in page, even after a reload; only opening the app again
brings it in. A tab that was on the sign-in page before comes along. The tab sync came with dev
74cddd110b.

Discriminates: on dev ebc6add67, a backend copy whose sign-out route skips revoking the token
turns the test red (the signed-out session still answers), and one whose sign-out revokes every
session of the account turns it red as well (the second browser is sent to sign in; on dev
929085ab46 the held reply in it never finishes). The first test fails on the dev 812bb3864 build
(the sign-in page connects) and passes on the #36289 build. The second-tab test fails on the dev
f1bcf9369 build (the tab ends on New Chat after about 20 refused requests) and passes with the
#35648 fix compiled into that build. The sign-in test fails at its first step on a copy of the
dev 929085ab46 build whose sign-in tells no other tab (the waiting tab stays on the sign-in page).
"""

from __future__ import annotations

import re
import threading

import httpx
import pytest
from playwright.sync_api import BrowserContext, Page, expect

from harness import upstream as reply
from harness.actors import Actor
from harness.instance import LaunchedInstance
from harness.mfa import new_address
from utils.browser_session import session_token
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, send
from utils.socket_traffic import LiveConnections
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SIGN_IN_URL = re.compile(r"/auth")
# the app connects as soon as it has loaded
NO_CONNECTION_MS = 6_000
QUESTION = "How many puffins nest on the cliff?"
FIRST_PIECE = "About four hundred pairs"
REST = " nest there each spring."


def _sign_in(page: Page, account: Actor) -> None:
    page.get_by_label("Email").fill(account.email)
    page.get_by_label("Password", exact=True).fill(account.password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def _sign_out(page: Page) -> None:
    user_menu_trigger(page).click()
    page.get_by_role("menuitem", name="Sign Out").click()


def _expect_sign_in_page(page: Page) -> None:
    expect(page).to_have_url(SIGN_IN_URL)
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()


def _expect_signed_in_as(page: Page, account: Actor) -> None:
    expect(chat_input(page)).to_be_visible()
    user_menu_trigger(page).click()
    menu = page.get_by_role("menu")
    expect(menu, "the tab shows another account").to_contain_text(account.name)
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)


def _open_chat(instance: LaunchedInstance, token: str) -> str:
    chat = {
        "title": "Puffin counts",
        "messages": [],
        "history": {"messages": {}, "currentId": None},
    }
    created = httpx.post(
        f"{instance.base_url}/api/v1/chats/new",
        json={"chat": chat},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert created.status_code == 200, created.text
    return created.json()["id"]


def _session_status(instance: LaunchedInstance, token: str) -> int:
    return httpx.get(
        f"{instance.base_url}/api/v1/auths/", headers={"Authorization": f"Bearer {token}"}
    ).status_code


@pytest.mark.regression
def test_signing_out_in_one_browser_ends_its_session_and_leaves_the_other(
    instance, make_user, page_for, page, upstream
):
    """Regression test for #36276: the sign-in page after signing out held a live connection."""
    account = make_user()
    staying = page_for(account)
    released = threading.Event()
    upstream.queue(
        reply.text(
            # the role chunk, then the first piece
            [FIRST_PIECE, REST],
            hold=released,
            hold_after=2,
            match=reply.answering(QUESTION),
        )
    )
    send(staying, QUESTION)
    expect_reply(staying, FIRST_PIECE)
    staying_session = session_token(staying)

    leaving = page_for(account)
    leaving_session = session_token(leaving)
    cookies_before_sign_out = leaving.context.cookies()
    connections_after_sign_out = LiveConnections(leaving)

    _sign_out(leaving)

    _expect_sign_in_page(leaving)
    leaving.wait_for_timeout(NO_CONNECTION_MS)  # bounded: nothing may connect the sign-in page
    still_open = connections_after_sign_out.still_open()
    assert not still_open, (
        f"the sign-in page after signing out holds {len(still_open)} live connection(s)"
    )
    leaving.goto("/")
    expect(leaving).to_have_url(SIGN_IN_URL)
    assert _session_status(instance, leaving_session) == 401, "the signed-out session still answers"

    # the same browser restored from its saved cookies, as a backup or a copied profile would be
    page.context.add_cookies(cookies_before_sign_out)
    page.goto("/")
    _expect_sign_in_page(page)
    expect(chat_input(page), "the signed-out cookies opened the chat").to_have_count(0)

    released.set()
    expect(last_reply(staying), "the other browser's reply stopped").to_contain_text(
        FIRST_PIECE + REST
    )
    staying.reload()
    expect(chat_input(staying), "the other browser was signed out").to_be_visible()
    expect(conversation(staying)).to_contain_text(FIRST_PIECE + REST)
    assert _session_status(instance, staying_session) == 200


def test_signing_out_in_one_tab_sends_the_other_tab_to_sign_in(instance, make_user, page_for):
    account = make_user()
    first_tab = page_for(account)
    second_tab = first_tab.context.new_page()
    second_tab.goto(f"/c/{_open_chat(instance, account.token)}")
    expect(chat_input(second_tab)).to_be_visible()
    refused: list[str] = []
    second_tab.on(
        "response", lambda response: response.status == 401 and refused.append(response.url)
    )

    _sign_out(first_tab)

    expect(first_tab).to_have_url(SIGN_IN_URL)
    _expect_sign_in_page(second_tab)
    # nothing should move the tab off the sign-in page once it is there
    second_tab.wait_for_timeout(2000)
    expect(second_tab).to_have_url(SIGN_IN_URL)
    expect(chat_input(second_tab)).to_have_count(0)
    assert len(refused) <= 2, f"the second tab drew {len(refused)} refused requests: {refused}"


def test_signing_in_in_one_tab_brings_the_other_tab_along(
    make_user, context: BrowserContext, page: Page
):
    """Regression test for #36748 (fix #36753): after signing out and back in, the other tab
    stayed on the sign-in page."""
    first, second = make_user(), make_user()
    # each person browses from an address of their own, as page_for's browsers do
    context.set_extra_http_headers({"X-Forwarded-For": new_address()})
    waiting = context.new_page()
    for tab in (page, waiting):
        tab.goto("/auth")
        _expect_sign_in_page(tab)

    _sign_in(page, first)
    _expect_signed_in_as(page, first)
    expect(chat_input(waiting), "the waiting tab stayed on the sign-in page").to_be_visible()
    _expect_signed_in_as(waiting, first)

    _sign_out(page)
    _expect_sign_in_page(page)
    _expect_sign_in_page(waiting)

    # a person signs in again on the page the sign-out left them on
    _sign_in(page, second)
    _expect_signed_in_as(page, second)
    expect(
        chat_input(waiting), "after signing in again the other tab stayed on the sign-in page"
    ).to_be_visible()
    _expect_signed_in_as(waiting, second)
