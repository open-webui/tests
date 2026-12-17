"""Journey: signing out in one browser ends that browser's session and leaves the others.

An account signs in through the auth page in two browsers on an instance with Redis, which is
where signed-out sessions are remembered. Sign Out in the user menu of the first lands on the
sign-in page, a reload keeps it there, and the session that browser held is refused from then
on. The second browser is still in the chat after a reload. Signing out everywhere at once is the
admin's "Sign out all devices" (e2e/admin/test_user_list.py) or a password change
(e2e/security/test_password_change_revokes_sessions.py).

Issue open-webui/open-webui#35648: a second tab of the same browser, open on a chat, shares the
signed-out token. It reconnected a few times, drew a burst of refused requests and then showed New
Chat as if still signed in. It has to go to the sign-in page and stay there, without the burst.

Issue open-webui/open-webui#36276 (item 4, fixed by #36289): the sign-in page a person lands on
after signing out opened a live connection of its own, which checked in with the server every 30
seconds. Signing out has to leave that browser without a live connection.

Discriminates: on dev ebc6add67, a backend copy whose sign-out route skips revoking the token
turns the test red (the signed-out session still answers), and one whose sign-out revokes every
session of the account turns it red as well (the second browser is sent to sign in). The first
test fails on the dev 812bb3864 build (the sign-in page connects) and passes on the #36289
build. The second-tab test fails on the dev f1bcf9369 build (the tab ends on New Chat after about
20 refused requests) and passes with the #35648 fix compiled into that build.
"""

from __future__ import annotations

import re
from typing import Callable, Generator

import httpx
import pytest
from playwright.sync_api import Browser, BrowserContext, Page, expect

from harness.actors import Actor, create_user
from harness.instance import LaunchedInstance
from integration.stateful_redis import StatefulRedis
from utils.browser_session import session_token
from utils.chat_ui import chat_input
from utils.socket_traffic import LiveConnections

pytestmark = [
    pytest.mark.journey,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

PAGE_TIMEOUT_MS = 30_000
SIGN_IN_URL = re.compile(r"/auth")
# the app connects as soon as it has loaded
NO_CONNECTION_MS = 6_000


@pytest.fixture(scope="module")
def revocation_store() -> Generator[StatefulRedis, None, None]:
    store = StatefulRedis()
    yield store
    store.close()


@pytest.fixture
def redis_instance(revocation_store, instance_with) -> LaunchedInstance:
    launched = instance_with({"REDIS_URL": revocation_store.url})
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    return launched


@pytest.fixture
def new_browser(
    browser: Browser, redis_instance: LaunchedInstance
) -> Generator[Callable[[], Page], None, None]:
    contexts: list[BrowserContext] = []

    def open_page() -> Page:
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080}, base_url=redis_instance.base_url
        )
        context.set_default_timeout(PAGE_TIMEOUT_MS)
        contexts.append(context)
        return context.new_page()

    yield open_page
    for context in contexts:
        context.close()


def _sign_in(page: Page, account: Actor) -> str:
    page.goto("/auth")
    page.get_by_label("Email").fill(account.email)
    page.get_by_label("Password", exact=True).fill(account.password)
    page.get_by_role("button", name="Sign in", exact=True).click()
    expect(chat_input(page)).to_be_visible()
    return session_token(page)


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
    redis_instance, new_browser
):
    """Regression test for #36276: the sign-in page after signing out held a live connection."""
    account = create_user(redis_instance)
    leaving, staying = new_browser(), new_browser()
    leaving_session = _sign_in(leaving, account)
    staying_session = _sign_in(staying, account)
    connections_after_sign_out = LiveConnections(leaving)

    leaving.get_by_role("navigation", name="Chat history").get_by_label("User menu").click()
    leaving.get_by_role("menuitem", name="Sign Out").click()

    expect(leaving).to_have_url(SIGN_IN_URL)
    expect(leaving.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    leaving.wait_for_timeout(NO_CONNECTION_MS)  # bounded: nothing may connect the sign-in page
    still_open = connections_after_sign_out.still_open()
    assert not still_open, (
        f"the sign-in page after signing out holds {len(still_open)} live connection(s)"
    )
    leaving.goto("/")
    expect(leaving).to_have_url(SIGN_IN_URL)
    assert _session_status(redis_instance, leaving_session) == 401, (
        "the signed-out session still answers"
    )
    staying.reload()
    expect(chat_input(staying)).to_be_visible()
    assert _session_status(redis_instance, staying_session) == 200


def test_signing_out_in_one_tab_sends_the_other_tab_to_sign_in(redis_instance, new_browser):
    account = create_user(redis_instance)
    first_tab = new_browser()
    session = _sign_in(first_tab, account)
    second_tab = first_tab.context.new_page()
    second_tab.goto(f"/c/{_open_chat(redis_instance, session)}")
    expect(chat_input(second_tab)).to_be_visible()
    refused: list[str] = []
    second_tab.on(
        "response", lambda response: response.status == 401 and refused.append(response.url)
    )

    first_tab.get_by_role("navigation", name="Chat history").get_by_label("User menu").click()
    first_tab.get_by_role("menuitem", name="Sign Out").click()

    expect(first_tab).to_have_url(SIGN_IN_URL)
    expect(second_tab).to_have_url(SIGN_IN_URL)
    expect(second_tab.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    # nothing should move the tab off the sign-in page once it is there
    second_tab.wait_for_timeout(2000)
    expect(second_tab).to_have_url(SIGN_IN_URL)
    expect(chat_input(second_tab)).to_have_count(0)
    assert len(refused) <= 2, f"the second tab drew {len(refused)} refused requests: {refused}"
