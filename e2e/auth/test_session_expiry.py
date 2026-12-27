"""Journey: an ended session sends the person to the sign-in page and back to where they were.

A page opened without a session goes to the sign-in page with the page it wanted in `redirect`,
and signing in there lands on that page. The admin's Browser Session Max Age (JWT Expiration in
releases before it) decides how long a session lasts: while a page is open the app watches the
session's expiry, and once it ends says "Session expired. Please sign in again." and sends the
person to sign in, keeping the page; a page opened later with a session that has already expired
does the same without the notice. In each case signing in again lands on the chat the person had
open. The chats are the account's own, so the page they land on shows its messages.

The sign-in page holds no live connection (open-webui/open-webui#36276, item 4, fixed by #36289):
an ended session closes the page's socket, a sign-in page loaded fresh never opens one, and a
dropped network there shows no "Connection lost" warning. Signing in opens the connection again,
so the next reply streams in and a dropped network warns and reconnects.

Discriminates: on dev ebc6add67, a frontend copy whose app layout sends a signed-out visitor to
the sign-in page without the page they wanted turns all three tests red (they land on a new chat),
and one whose expiry watch never ends the session turns the open-page test red. The two tests of
an ended session fail on the dev 812bb3864 build (the sign-in page keeps the expired session's
socket open, or opens one of its own) and pass on the #36289 build.

An admin can also end a browser session left idle (`BROWSER_SESSION_IDLE_TIMEOUT`, dev
c56c821b6a): only a key press, a click, the mouse wheel or a touch counts as activity, in any tab
of the browser. A reply that streams and scrolls the page is not activity, so a person who only
reads along is signed out once the idle time passes, with the same notice, and signing in again
lands on that chat. Working in one tab keeps every tab signed in, well past the idle time, and the
next reply streams. However much the person works, the session still ends at its max age: the
notice shows, a reload stays on the sign-in page, and signing in lands on the chat. The HTTP side
is in integration/auth/test_browser_sessions.py.

Red on dev 4cbb797ff9 (build 929085ab46): a session that ends on a chat the person started in that
page sends them to the sign-in page for the home page, so signing in again opens a new chat. A chat
opened from its link returns fine. No issue yet. The sign-in page gets the app's own page address,
which stays on the home page when a new chat takes its link.

Discriminates (idle timeout and max age): on dev 4cbb797ff9 with the 929085ab46 build the max age
and the one-tab work tests pass and the reply test is red at its sign-in page step, as above. In
backend copies, activity that also pushes the session's end out turns the max age test red (still
open 105s on), an idle timeout that is never enforced turns the reply test red (no notice), and
activity reports that record nothing turn the work test red (sent to sign-in) and the max age test
too (ended after 17s). A build copy that counts scrolling as activity turns the reply test red at
its notice step.

A pending account whose session ends while it looks at the activation screen goes to the
sign-in page (open-webui/open-webui#36276, #36283). Discriminates: fails on the dev
812bb3864 build (the screen stays) and passes on the fix/pending-archived-redirect
(db00b25d2) build.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Iterator
from urllib.parse import quote, urlsplit

import httpx
import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from e2e.conftest import sign_in_browser
from harness import upstream as reply
from harness.actors import Actor, create_user
from harness.chat import ask
from harness.instance import LaunchedInstance
from utils.browser_session import session_token
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, send
from utils.socket_traffic import LiveConnections

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"
LENGTH_KEYS = ("BROWSER_SESSION_MAX_AGE", "JWT_EXPIRES_IN")
EXPIRED_NOTICE = "Session expired. Please sign in again."
CONNECTION_LOST = "Connection lost. Reconnecting..."
RECONNECTED = "Reconnected"
PAGE_TIMEOUT_MS = 30_000
# the app checks every 15 seconds and ends a one-minute session once it expires (a minute before
# in releases that keep the session in the page)
EXPIRY_WATCH_MS = 90_000
CONNECTION_TIMEOUT_S = 10
# the app warns 2 seconds after losing its connection and retries at most 5 seconds apart
QUIET_MS = 6_000
RECONNECT_TIMEOUT_MS = 15_000


class SessionLength:
    """The admin's Browser Session Max Age (JWT Expiration in releases before it): `set("1m")`
    changes it, `restore()` puts the original back. `admin` is the admin account or an instance
    from `instance_with`, which calls as its admin."""

    def __init__(self, admin: Actor | LaunchedInstance) -> None:
        self.admin = admin
        config = self._config()
        self.key = next(key for key in LENGTH_KEYS if key in config)
        self.original = config[self.key]

    def _config(self) -> dict:
        with self.admin.client() as client:
            current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        return current.json()

    def set(self, duration: str) -> None:
        with self.admin.client() as client:
            saved = client.post(ADMIN_CONFIG, json={**self._config(), self.key: duration})
        assert saved.status_code == 200, saved.text

    def restore(self) -> None:
        self.set(self.original)


@pytest.fixture
def session_length(admin, preserve) -> SessionLength:
    preserve("admin_config")
    return SessionLength(admin)


@pytest.fixture
def chat_owner(make_user, upstream) -> tuple[Actor, str, str]:
    """An account with one chat of its own: (account, chat path, the reply in that chat)."""
    account = make_user()
    question = "When is high tide?"
    answer = f"Tide tables for berth {uuid.uuid4().hex[:6]}"
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    with account.client() as client:
        turn, _ = ask(client, question)
    return account, f"/c/{turn.chat_id}", answer


def _sign_in_page_for(path: str) -> re.Pattern:
    return re.compile(re.escape(f"/auth?redirect={quote(path, safe='')}"))


def _sign_in_on_the_form(page: Page, account: Actor) -> None:
    page.get_by_label("Email").fill(account.email)
    page.get_by_label("Password", exact=True).fill(account.password)
    page.get_by_role("button", name="Sign in", exact=True).click()


def _expect_the_chat(page: Page, path: str, answer: str) -> None:
    expect(page).to_have_url(re.compile(re.escape(path) + "$"), timeout=PAGE_TIMEOUT_MS)
    expect(page.get_by_text(answer)).to_be_visible(timeout=PAGE_TIMEOUT_MS)


def _wait_until_refused(instance: LaunchedInstance, token: str) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        answer = httpx.get(
            f"{instance.base_url}/api/v1/auths/", headers={"Authorization": f"Bearer {token}"}
        )
        if answer.status_code == 401:
            return
        time.sleep(0.5)
    raise AssertionError("the short session was still accepted after its expiry")


def _shows_within(page: Page, text: str, timeout_ms: int) -> bool:
    try:
        page.get_by_text(text).wait_for(timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return False
    return True


def _expect_the_sign_in_page_disconnected(page: Page, connections: LiveConnections) -> None:
    """The sign-in page holds no live connection, so a dropped network shows no warning."""
    still_open = connections.wait_until_closed(CONNECTION_TIMEOUT_S)
    assert not still_open, (
        f"the sign-in page kept {len(still_open)} live connection(s) of the ended session open,"
        f" checking in with the server: {still_open}"
    )
    opened = len(connections.opened)
    page.context.set_offline(True)
    warned = _shows_within(page, CONNECTION_LOST, QUIET_MS)
    page.context.set_offline(False)
    assert not warned, f"the sign-in page warned '{CONNECTION_LOST}' when the network dropped"
    page.wait_for_timeout(QUIET_MS)  # bounded: a connection still retrying reopens by then
    assert len(connections.opened) == opened, (
        f"the sign-in page opened {len(connections.opened) - opened} live connection(s)"
    )


def _expect_no_connection_opened(page: Page, connections: LiveConnections) -> None:
    page.wait_for_timeout(QUIET_MS)  # bounded: the app connects as soon as it has loaded
    assert not connections.opened, (
        f"the sign-in page opened {len(connections.opened)} live connection(s):"
        f" {[socket.url for socket in connections.opened]}"
    )


def _expect_live(page: Page, connections: LiveConnections, upstream) -> None:
    """The signed-in page streams the next reply and warns of a dropped network, then reconnects."""
    assert connections.wait_until_open(CONNECTION_TIMEOUT_S), "signing in opened no live connection"
    question = f"And low tide {uuid.uuid4().hex[:6]}?"
    upstream.queue(reply.text("Low tide is at noon.", match=reply.answering(question)))
    send(page, question)
    expect_reply(page, "Low tide is at noon.")
    page.context.set_offline(True)
    expect(page.get_by_text(CONNECTION_LOST)).to_be_visible()
    page.context.set_offline(False)
    expect(page.get_by_text(RECONNECTED)).to_be_visible(timeout=RECONNECT_TIMEOUT_MS)


def test_a_link_opened_without_a_session_lands_on_its_page_after_signing_in(page, chat_owner):
    account, path, answer = chat_owner

    page.goto(path)
    expect(page).to_have_url(_sign_in_page_for(path), timeout=PAGE_TIMEOUT_MS)
    _sign_in_on_the_form(page, account)

    _expect_the_chat(page, path, answer)


def _short_open_page_duration(session_length: SessionLength) -> str:
    # legacy JWT_EXPIRES_IN ends a session a minute early, so it needs a full minute
    return "15s" if session_length.key == "BROWSER_SESSION_MAX_AGE" else "1m"


@pytest.mark.regression
def test_a_session_expiring_while_the_page_is_open_disconnects_and_signs_in_again_to_the_same_page(
    page, chat_owner, session_length: SessionLength, upstream
):
    """Regression test for #36276: the sign-in page kept the ended session's live connection."""
    account, path, answer = chat_owner
    connections = LiveConnections(page)
    session_length.set(_short_open_page_duration(session_length))
    page.goto(path)
    _sign_in_on_the_form(page, account)
    _expect_the_chat(page, path, answer)
    assert connections.wait_until_open(CONNECTION_TIMEOUT_S), "signing in opened no live connection"

    expect(page.get_by_text(EXPIRED_NOTICE)).to_be_visible(timeout=EXPIRY_WATCH_MS)
    expect(page).to_have_url(_sign_in_page_for(path))
    _expect_the_sign_in_page_disconnected(page, connections)
    session_length.restore()
    _sign_in_on_the_form(page, account)

    _expect_the_chat(page, path, answer)
    _expect_live(page, connections, upstream)


@pytest.mark.regression
def test_a_page_opened_with_an_expired_session_connects_only_once_signed_in_again_to_that_page(
    page, instance, chat_owner, session_length: SessionLength
):
    """Regression test for #36276: a sign-in page opened its own live connection."""
    account, path, answer = chat_owner
    connections = LiveConnections(page)
    page.goto("/auth")
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    _expect_no_connection_opened(page, connections)
    session_length.set("2s")
    sign_in_browser(page, account)
    expired = session_token(page)
    session_length.restore()
    _wait_until_refused(instance, expired)

    page.goto(path)
    expect(page).to_have_url(_sign_in_page_for(path), timeout=PAGE_TIMEOUT_MS)
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    _expect_no_connection_opened(page, connections)
    _sign_in_on_the_form(page, account)

    _expect_the_chat(page, path, answer)
    assert connections.wait_until_open(CONNECTION_TIMEOUT_S), "signing in opened no live connection"


@pytest.mark.regression
def test_a_session_expiring_on_the_activation_screen_sends_the_pending_account_to_sign_in(
    page, make_user, session_length: SessionLength
):
    """Regression test for #36276, fixed by #36283: a pending account whose session ended stayed
    on the activation screen."""
    account = make_user(role="pending")
    session_length.set(_short_open_page_duration(session_length))
    page.goto("/auth")
    _sign_in_on_the_form(page, account)
    expect(page.get_by_text("Account Activation Pending")).to_be_visible(timeout=PAGE_TIMEOUT_MS)

    expect(
        page.get_by_role("button", name="Sign in", exact=True),
        "the ended session stayed on the activation screen",
    ).to_be_visible(timeout=EXPIRY_WATCH_MS)
    expect(page).to_have_url(re.compile(r"/auth"))
    expect(page.get_by_text("Account Activation Pending")).to_be_hidden()


# ---------------------------------------------------------------------------------------------
# Max age and idle timeout while the person works: an instance with an idle timeout of its own
# ---------------------------------------------------------------------------------------------

IDLE_SECONDS = 12
IDLE_TIMEOUT = {"BROWSER_SESSION_IDLE_TIMEOUT": f"{IDLE_SECONDS}s"}
MAX_AGE_SECONDS = 30
# the app checks every 15 seconds, so an ended session shows within two checks of its end
ENDED_WITHIN_S = 35
RENEWAL = "/api/v1/auths/sessions/refresh/browser"
# a reply that keeps streaming, and scrolling the page, for longer than the idle session lasts
WAVES = 120
WAVE_DELAY_S = 0.5
# nothing should move a signed-out page off the sign-in page once its load has settled
SETTLE_MS = 3_000


@pytest.fixture(scope="module")
def idle_timeout(instance_with) -> LaunchedInstance:
    launched = instance_with(IDLE_TIMEOUT)
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    return launched


def _work_in(page: Page) -> None:
    """One trusted key press and wheel turn, as a person reading and scrolling makes."""
    page.keyboard.press("Shift")
    page.mouse.wheel(0, 200)


def _work_until_ended(page: Page, limit_s: float) -> float:
    """Keep working in `page` until the expiry notice shows; when it showed (monotonic)."""
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        _work_in(page)
        if _shows_within(page, EXPIRED_NOTICE, 1_000):
            return time.monotonic()
    raise AssertionError(f"the session was still open {limit_s:.0f}s on, with the person working")


def _renewals_of(page: Page) -> list[int]:
    """The status of every renewal the page makes from now on."""
    renewals: list[int] = []
    page.on(
        "response",
        lambda response: RENEWAL in response.url and renewals.append(response.status),
    )
    return renewals


def _session_status(page: Page) -> int:
    """What the server answers the page's own session, asked without any input from the person."""
    return page.evaluate(
        "async () => (await fetch('/api/v1/auths/', {credentials: 'same-origin'})).status"
    )


def test_a_session_ends_at_its_max_age_while_the_person_keeps_working(
    idle_timeout, page_for, preserve
):
    preserve("admin_config", on=idle_timeout)
    session_length = SessionLength(idle_timeout)
    account = create_user(idle_timeout)
    question = "When does the ferry leave?"
    answer = f"The ferry leaves at dawn {uuid.uuid4().hex[:6]}"
    idle_timeout.upstream.queue(reply.text(answer, match=reply.answering(question)))
    with account.client() as client:
        turn, _ = ask(client, question)
    path = f"/c/{turn.chat_id}"
    session_length.set(f"{MAX_AGE_SECONDS}s")

    signed_in_at = time.monotonic()
    page = page_for(account, path=path)
    _expect_the_chat(page, path, answer)
    ended_at = _work_until_ended(page, MAX_AGE_SECONDS + ENDED_WITHIN_S + 10)

    lasted = ended_at - signed_in_at
    assert lasted >= MAX_AGE_SECONDS - 2, (
        f"the session ended after {lasted:.0f}s of work, before its {MAX_AGE_SECONDS}s max age:"
        " the person's activity did not keep it past the idle timeout"
    )
    expect(page).to_have_url(_sign_in_page_for(path))
    page.reload()
    page.wait_for_timeout(SETTLE_MS)  # bounded: the reloaded page restores no session
    expect(page).to_have_url(_sign_in_page_for(path))
    expect(page.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    expect(chat_input(page), "a reload opened the chat of the ended session").to_have_count(0)
    session_length.restore()
    _sign_in_on_the_form(page, account)

    _expect_the_chat(page, path, answer)


def _streaming_waves(flush_now: threading.Event) -> Iterator[str]:
    for number in range(WAVES):
        yield f"Wave {number} rolls in.\n\n"
        if not flush_now.is_set():
            flush_now.wait(WAVE_DELAY_S)


def test_an_idle_session_ends_while_a_reply_streams_and_signs_in_again_to_that_chat(
    idle_timeout, page_for
):
    account = create_user(idle_timeout)
    question = f"Read me the shipping forecast {uuid.uuid4().hex[:6]}"
    flush_now = threading.Event()
    idle_timeout.upstream.queue(
        reply.text(lambda _body: _streaming_waves(flush_now), match=reply.answering(question))
    )
    page = page_for(account)
    connections = LiveConnections(page)

    try:
        send(page, question)
        sent_at = time.monotonic()
        expect(last_reply(page)).to_contain_text("Wave 0 rolls in.")
        expect(page).to_have_url(re.compile(r"/c/[\w-]+$"))
        path = urlsplit(page.url).path
        # the person reads along while the reply streams and scrolls, and does nothing else
        expect(page.get_by_text(EXPIRED_NOTICE)).to_be_visible(
            timeout=(IDLE_SECONDS + ENDED_WITHIN_S) * 1000
        )
        idle_for = time.monotonic() - sent_at
        assert idle_for >= IDLE_SECONDS - 2, (
            f"the session ended {idle_for:.0f}s after the last key press, before its idle timeout"
        )
        assert idle_for < WAVES * WAVE_DELAY_S, "the reply ended before the session did"
        # open-webui/open-webui#36773, fixed in #36774
        expect(page, "the sign-in page forgot the chat the person had open").to_have_url(
            _sign_in_page_for(path)
        )
        _sign_in_on_the_form(page, account)

        _expect_the_chat(page, path, "Wave 0 rolls in.")
        assert connections.wait_until_open(CONNECTION_TIMEOUT_S), (
            "signing in opened no live connection"
        )
        flush_now.set()
        final_wave = f"Wave {WAVES - 1} rolls in."
        expect(conversation(page)).to_contain_text(final_wave, timeout=PAGE_TIMEOUT_MS)
    finally:
        flush_now.set()


def test_working_in_one_tab_keeps_every_tab_signed_in_past_the_idle_timeout(idle_timeout, page_for):
    account = create_user(idle_timeout)
    upstream = idle_timeout.upstream
    tag = uuid.uuid4().hex[:6]
    question = f"Is the harbour open? {tag}"
    answer = f"The harbour is open {tag}"
    upstream.queue(reply.text(answer, match=reply.answering(question)))
    with account.client() as client:
        turn, _ = ask(client, question)
    path = f"/c/{turn.chat_id}"

    signed_in_at = time.monotonic()
    page = page_for(account, path=path)
    _expect_the_chat(page, path, answer)
    other_tab = page.context.new_page()
    other_renewals = _renewals_of(other_tab)
    other_tab.goto(path)
    _expect_the_chat(other_tab, path, answer)

    # the person works only in the first tab, for well past the idle timeout
    work_until = signed_in_at + 26
    while time.monotonic() < work_until:
        _work_in(page)
        page.wait_for_timeout(1_000)

    for tab in (page, other_tab):
        expect(tab, "the idle timeout ended a session the person worked in").to_have_url(
            re.compile(re.escape(path) + "$")
        )
        expect(chat_input(tab)).to_be_visible()
    assert other_renewals, "the other tab never renewed its sign-in"
    assert set(other_renewals) == {200}, f"the other tab's renewals were refused: {other_renewals}"
    assert _session_status(other_tab) == 200, "the other tab's session ended"
    follow_up = f"And tomorrow? {tag}"
    upstream.queue(reply.text(f"Calm seas tomorrow {tag}", match=reply.answering(follow_up)))
    send(page, follow_up)
    expect_reply(page, f"Calm seas tomorrow {tag}")
