"""Journey: a browser stays signed in across reloads, tabs, a restart and a long open page.

Since dev 74cddd110b a browser's sign-in lives in two cookies the page cannot read, and every page
that opens renews it from the refresh cookie. A person signs in once and stays signed in: a reload,
a second tab, a browser restart, a shared link or a folder page opened directly all show their
page, and no session credential sits where a script in the page could read it. A token an older
release left in the page's storage is removed and never signs anyone in. Tabs opened at the same
moment, as a browser restoring its tabs does, all stay signed in, over plain HTTP as on HTTPS. An
open page renews before its access runs out, after the computer slept, and while a reply streams,
without a notice and without losing the reply. The HTTP side is in
integration/auth/test_browser_sessions.py.

Issue open-webui/open-webui#36735: a page reloaded or closed before its renewal's answer came back
signed the browser out of every tab, because the next page renewed with the spent cookie.

Tabs opened at the same moment over plain HTTP renewed together with one cookie, and the server
ended the session as stolen (open-webui/open-webui#36688, fixed by d6cb92a091). The renewals here
wait out a slow network's round trip, so tabs that do not take turns renew at the same time.

Discriminates: on dev 929085ab46 all pass except the reload test, which is red until #36735 is
fixed and passes on a build of the fix branch (4dc11b26f6). The plain HTTP tabs test fails on the
dev 310d09a79a build, before d6cb92a091 (the tabs land on the sign-in page), and its secure
context twin passes there. In backend copies, a refresh cookie that ends with the browser turns
the restart step red, and a renewal that hands out no new access cookie turns the open page test
red (the second chat does not open once the first access ran out). A frontend build whose sign-in
page ignores `redirect` turns the shared link test red (the visitor lands on a new chat). On
v0.14.3 (c1314f8247) the mid-renewal close lock-release test (open-webui/open-webui#36703, fixed by
c69ad326f0, #36704) passes, and on the pre-fix frontend build 13980d86de it fails because closing
the tab leaves `webui-session-lock` in localStorage.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Callable, Generator
from urllib.parse import urlsplit

import httpx
import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Request, Route, expect

from harness import upstream as reply
from harness.actors import Actor, create_user, sign_in
from harness.instance import LaunchedInstance
from harness.mfa import new_address
from harness.sample_documents import png
from harness.upstream import MOCK_MODEL_ID
from utils.chat_surface import open_sidebar
from utils.chat_ui import chat_input, conversation, expect_reply, last_reply, send
from utils.folder_page import folder_chat
from utils.sidebar_chats import chat_row
from utils.user_menu import user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

RENEWAL = "**/api/v1/auths/sessions/refresh/browser"
LOCK_KEY = "webui-session-lock"
ACCESS_COOKIE = "token"
EXPIRED_NOTICE = "Session expired. Please sign in again."
SIGN_IN_PAGE = "Sign in"
HOLD_LIMIT_S = 30
# a notice or a sign-out shows within a few seconds of a refused renewal
SETTLE_MS = 3_000
# an access that runs out a few times within a test; the page checks every 15 seconds
SHORT_ACCESS = {"ACCESS_TOKEN_MAX_AGE": "20s"}
RENEWAL_WAIT_S = 60
# a slow network's round trip, during which tabs that do not take turns renew at the same time
NETWORK_DELAY_S = 1.5
# longer than the access lasts
SLEEP_MS = 25_000


def _seed_chat(account: Actor, title: str, question: str, answer: str, files=None) -> str:
    user_message, reply = str(uuid.uuid4()), str(uuid.uuid4())
    now = int(time.time())
    question_message = {
        "id": user_message,
        "role": "user",
        "content": question,
        "parentId": None,
        "childrenIds": [reply],
        "timestamp": now,
        "models": [MOCK_MODEL_ID],
    }
    if files:
        question_message["files"] = files
    messages = {
        user_message: question_message,
        reply: {
            "id": reply,
            "role": "assistant",
            "content": answer,
            "parentId": user_message,
            "childrenIds": [],
            "timestamp": now,
            "model": MOCK_MODEL_ID,
            "done": True,
        },
    }
    chat = {
        "title": title,
        "models": [MOCK_MODEL_ID],
        "history": {"currentId": reply, "messages": messages},
        "messages": list(messages.values()),
    }
    with account.client() as client:
        created = client.post("/api/v1/chats/new", json={"chat": chat})
    assert created.status_code == 200, f"seeding the chat failed: {created.text}"
    return created.json()["id"]


def _expect_chat(page: Page, answer: str) -> None:
    expect(conversation(page)).to_contain_text(answer)
    expect(chat_input(page)).to_be_visible()


def _expect_sign_in_page(page: Page) -> None:
    expect(page.get_by_role("button", name=SIGN_IN_PAGE, exact=True)).to_be_visible()
    expect(chat_input(page)).to_have_count(0)


def _readable_storage(page: Page) -> str:
    return page.evaluate(
        """() => [document.cookie,
            ...Object.values(localStorage), ...Object.values(sessionStorage)].join('\\n')"""
    )


def _session_cookies(context: BrowserContext) -> list[dict]:
    return [cookie for cookie in context.cookies() if cookie["httpOnly"]]


@pytest.fixture
def new_browser(
    browser: Browser, e2e_instance: LaunchedInstance
) -> Generator[Callable[..., Page], None, None]:
    """`new_browser()` is a page in a browser of its own with nothing in it, from an address of
    its own; `new_browser(cookies)` starts it with those cookies, as a restarted browser does."""
    contexts: list[BrowserContext] = []

    def open_page(cookies: list[dict] | None = None) -> Page:
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080}, base_url=e2e_instance.base_url
        )
        contexts.append(context)
        context.set_extra_http_headers({"X-Forwarded-For": new_address()})
        if cookies:
            context.add_cookies(cookies)
        return context.new_page()

    yield open_page
    for context in contexts:
        context.close()


def test_a_sign_in_survives_reloads_tabs_and_a_restart_and_leaves_no_readable_token(
    new_browser, make_user, e2e_instance
):
    account = make_user()
    answer = f"Forty puffins on the cliff {uuid.uuid4().hex[:6]}"
    chat_id = _seed_chat(account, "Puffin count", "How many puffins?", answer)
    page = new_browser()

    page.goto("/auth")
    page.get_by_label("Email").fill(account.email)
    page.get_by_label("Password", exact=True).fill(account.password)
    page.get_by_role("button", name=SIGN_IN_PAGE, exact=True).click()
    expect(chat_input(page)).to_be_visible()
    chat_row(open_sidebar(page), "Puffin count").click()
    _expect_chat(page, answer)
    user_menu_trigger(page).click()
    expect(page.get_by_role("menu")).to_contain_text(account.name)
    page.keyboard.press("Escape")

    page.reload()
    _expect_chat(page, answer)
    expect(page).to_have_url(f"{page.url.split('/c/')[0]}/c/{chat_id}")
    user_menu_trigger(page).click()
    expect(page.get_by_role("menu")).to_contain_text(account.name)
    page.keyboard.press("Escape")

    second_tab = page.context.new_page()
    second_tab.goto(f"/c/{chat_id}")
    _expect_chat(second_tab, answer)

    session_cookies = _session_cookies(page.context)
    assert session_cookies, "the browser holds no session cookie after signing in"
    for tab in (page, second_tab):
        assert tab.evaluate("localStorage.getItem('token')") is None, (
            "the page keeps a token in its storage"
        )
        readable = _readable_storage(tab)
        exposed = [cookie["name"] for cookie in session_cookies if cookie["value"] in readable]
        assert not exposed, f"a script in the page can read the session cookie(s) {exposed}"

    # a restart keeps the cookies that outlive the browser; the access one has run out by then
    kept = [
        cookie
        for cookie in page.context.cookies()
        if cookie["expires"] > 0 and cookie["name"] != ACCESS_COOKIE
    ]
    restarted = new_browser(kept)
    restarted.goto(f"/c/{chat_id}")
    _expect_chat(restarted, answer)

    planted_token = sign_in(e2e_instance, account.email, account.password)
    old_release = new_browser()
    old_release.goto("/health")
    old_release.evaluate("token => localStorage.setItem('token', token)", planted_token)
    old_release.goto(f"/c/{chat_id}")
    _expect_sign_in_page(old_release)
    assert old_release.evaluate("localStorage.getItem('token')") is None, (
        "the token an older release left in the page's storage is still there"
    )


def _forward_to_server(route: Route, instance: LaunchedInstance) -> int:
    """Send the held request on to the server as the browser sent it, cookies included."""
    request: Request = route.request
    headers = {
        name: value
        for name, value in request.all_headers().items()
        if not name.startswith(":") and name != "content-length"
    }
    address = urlsplit(request.url)
    headers["host"] = address.netloc
    answer = httpx.post(
        f"{instance.base_url}{address.path}", headers=headers, content=request.post_data_buffer
    )
    return answer.status_code


@pytest.mark.regression
def test_a_page_reloaded_while_it_renews_the_sign_in_keeps_every_tab_signed_in(
    page_for, make_user, e2e_instance
):
    """Regression test for open-webui/open-webui#36735: a reload during the renewal signed the
    browser out of every tab."""
    account = make_user()
    answer = f"Gannets dive at sixty miles an hour {uuid.uuid4().hex[:6]}"
    chat_id = _seed_chat(account, "Gannet dives", "How fast do gannets dive?", answer)
    page = page_for(account, path=f"/c/{chat_id}")
    _expect_chat(page, answer)
    other_tab = page.context.new_page()
    other_tab.goto(f"/c/{chat_id}")
    _expect_chat(other_tab, answer)
    held: list[Route] = []

    def hold_first_renewal(route: Route) -> None:
        if held:
            route.continue_()
            return
        held.append(route)

    page.route(RENEWAL, hold_first_renewal)
    page.reload(wait_until="commit")
    deadline = time.monotonic() + HOLD_LIMIT_S
    while not held and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert held, "the reloaded page did not renew its sign-in"
    # the renewal reaches the server, and the person reloads again before its answer is back
    assert _forward_to_server(held[0], e2e_instance) == 200
    page.reload()

    _expect_chat(page, answer)
    other_tab.reload()
    _expect_chat(other_tab, answer)


@pytest.mark.regression
def test_closing_a_plain_http_tab_mid_renewal_releases_the_lock_for_the_next_tab(
    page_for, make_user
):
    """Regression test for open-webui/open-webui#36703 (fixed by c69ad326f0, #36704): on plain HTTP
    a tab closed while renewing its sign-in left the storage lock behind for 15 seconds."""
    account = make_user()
    answer = f"Guillemots nest on narrow ledges {uuid.uuid4().hex[:6]}"
    chat_id = _seed_chat(account, "Guillemot ledges", "Where do guillemots nest?", answer)
    opener = page_for(account, path=f"/c/{chat_id}")
    _expect_chat(opener, answer)

    tab_one = opener.context.new_page()
    held: list[Route] = []

    def hold_renewal(route: Route) -> None:
        held.append(route)

    tab_one.route(RENEWAL, hold_renewal)
    tab_one.goto(f"/c/{chat_id}", wait_until="commit")
    deadline = time.monotonic() + HOLD_LIMIT_S
    while not held and time.monotonic() < deadline:
        tab_one.wait_for_timeout(50)
    assert held, "tab one did not start renewing its sign-in"
    assert opener.evaluate("key => localStorage.getItem(key)", LOCK_KEY) is not None, (
        "tab one did not hold the plain-HTTP session lock while renewing"
    )

    tab_one.close(run_before_unload=True)
    # pagehide removes the lock immediately; a 15-second stale lock blocks the next tab
    assert opener.evaluate("key => localStorage.getItem(key)", LOCK_KEY) is None, (
        "closing tab one mid-renewal left the session lock behind in localStorage"
    )

    tab_two = opener.context.new_page()
    with tab_two.expect_response(
        lambda response: "/auths/sessions/refresh/browser" in response.url
    ) as refreshed:
        tab_two.goto(f"/c/{chat_id}")
    assert refreshed.value.status == 200, (
        f"tab two renewal failed with HTTP {refreshed.value.status}"
    )
    _expect_chat(tab_two, answer)


class SlowRenewals:
    """Holds a browser's renewals a moment before they leave, as a slow network does, and lets
    the ones held together go at once; tabs that take turns send one renewal at a time."""

    def __init__(self, context: BrowserContext) -> None:
        self.held: list[Route] = []
        self.first_held_at = 0.0
        self.holding = True
        context.route(RENEWAL, self._hold)

    def hold(self) -> None:
        """Hold the renewals of the page loads that follow."""
        self.holding = True

    def _hold(self, route: Route) -> None:
        if not self.holding:
            route.continue_()
            return
        if not self.held:
            self.first_held_at = time.monotonic()
        self.held.append(route)

    def let_through(self, page: Page, renewals: int) -> None:
        """Send the held renewals once all `renewals` page loads wait or the first waited
        `NETWORK_DELAY_S`, until each page load has renewed; later renewals go straight."""
        sent = 0
        deadline = time.monotonic() + HOLD_LIMIT_S
        while sent < renewals:
            assert time.monotonic() < deadline, (
                f"{renewals - sent} of {renewals} tabs never renewed their sign-in while loading"
            )
            page.wait_for_timeout(50)
            if self.held and (
                sent + len(self.held) >= renewals
                or time.monotonic() - self.first_held_at > NETWORK_DELAY_S
            ):
                waiting, self.held = self.held, []
                for route in waiting:
                    route.continue_()
                sent += len(waiting)
        self.holding = False


def _open_at_once(opener: Page, paths: list[str]) -> list[Page]:
    """Open `paths` in new tabs in one go, as a browser restoring its tabs does."""
    opened: list[Page] = []

    def note(tab: Page) -> None:
        opened.append(tab)

    opener.context.on("page", note)
    opener.evaluate("paths => paths.forEach((path) => window.open(path, '_blank'))", paths)
    deadline = time.monotonic() + HOLD_LIMIT_S
    while len(opened) < len(paths) and time.monotonic() < deadline:
        opener.wait_for_timeout(50)
    opener.context.remove_listener("page", note)
    assert len(opened) == len(paths), f"opened {len(opened)} of {len(paths)} tabs"
    for tab in opened:
        tab.wait_for_url("**/c/*")
    return opened


def _answer_shown_in(tab: Page, answers: dict[str, str]) -> str:
    shown = [answer for chat_id, answer in answers.items() if chat_id in tab.url]
    assert shown, f"a tab left its chat for {tab.url}"
    return shown[0]


@pytest.mark.parametrize(
    "connection",
    [
        pytest.param("plain_http", id="plain_http"),
        # the browser lets tabs take turns natively only on HTTPS or localhost
        pytest.param("secure_context", id="secure_context", marks=pytest.mark.secure_context),
    ],
)
def test_tabs_opened_at_the_same_moment_all_stay_signed_in(page_for, make_user, connection):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    answers = [f"Razorbill colony {number} {tag}" for number in range(3)]
    answer_of = {
        _seed_chat(account, f"Colony {number}", "Which colony?", answer): answer
        for number, answer in enumerate(answers)
    }
    opener = page_for(account)
    refused: list[str] = []
    opener.context.on(
        "response",
        lambda response: (
            "/auths/sessions/refresh/browser" in response.url
            and response.status != 200
            and refused.append(f"{response.status} {response.url}")
        ),
    )

    network = SlowRenewals(opener.context)

    tabs = _open_at_once(opener, [f"/c/{chat_id}" for chat_id in answer_of])
    network.let_through(opener, len(tabs))
    for tab in tabs:
        _expect_chat(tab, _answer_shown_in(tab, answer_of))

    network.hold()
    for tab in [*tabs, opener]:
        tab.evaluate("setTimeout(() => location.reload(), 0)")
    network.let_through(tabs[0], len(tabs) + 1)
    for tab in tabs:
        _expect_chat(tab, _answer_shown_in(tab, answer_of))
        expect(tab.get_by_text(EXPIRED_NOTICE)).to_have_count(0)
    expect(chat_input(opener)).to_be_visible()
    assert not refused, f"renewals were refused: {refused}"


def _upload_picture(account: Actor, name: str) -> str:
    with account.client() as client:
        uploaded = client.post(
            "/api/v1/files/",
            files={"file": (name, png(), "image/png")},
            params={"process": "false"},
        )
    assert uploaded.status_code == 200, f"uploading {name} failed: {uploaded.text}"
    return uploaded.json()["id"]


def _picture(file_id: str, name: str) -> dict:
    return {
        "type": "image",
        "id": file_id,
        "url": file_id,
        "name": name,
        "content_type": "image/png",
    }


def _expect_picture_shown(page: Page, file_id: str) -> None:
    picture = conversation(page).locator(f"img[src*='{file_id}']")
    expect(picture).to_be_visible()
    page.wait_for_function(
        "picture => picture.complete && picture.naturalWidth > 0", arg=picture.element_handle()
    )


@pytest.fixture(scope="module")
def short_access(instance_with) -> LaunchedInstance:
    launched = instance_with(SHORT_ACCESS)
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    return launched


def _wait_for_renewals(page: Page, renewals: list[int], count: int) -> None:
    deadline = time.monotonic() + RENEWAL_WAIT_S
    while len(renewals) < count and time.monotonic() < deadline:
        page.wait_for_timeout(200)
    assert len(renewals) >= count, f"the open page renewed {len(renewals)} time(s), not {count}"


@pytest.mark.slow
def test_an_open_page_renews_its_sign_in_when_access_runs_out_after_a_sleep_and_mid_reply(
    short_access, page_for
):
    upstream = short_access.upstream
    account = create_user(short_access)
    tag = uuid.uuid4().hex[:6]
    tern, skua = _upload_picture(account, "tern.png"), _upload_picture(account, "skua.png")
    tern_chat = _seed_chat(
        account, f"Tern nest {tag}", "Here is the tern", "A tern", [_picture(tern, "tern.png")]
    )
    _seed_chat(
        account, f"Skua nest {tag}", "Here is the skua", "A skua", [_picture(skua, "skua.png")]
    )
    renewals: list[int] = []
    refused: list[str] = []

    def note(response) -> None:
        if "/auths/sessions/refresh/browser" in response.url:
            renewals.append(response.status)
        elif "/api/" in response.url and response.status == 401:
            refused.append(response.url)

    page = page_for(account, path=f"/c/{tern_chat}")
    page.on("response", note)
    _expect_chat(page, "A tern")
    _expect_picture_shown(page, tern)

    # the access the page opened with runs out twice while it stays open
    _wait_for_renewals(page, renewals, 2)
    chat_row(open_sidebar(page), f"Skua nest {tag}").click()
    _expect_chat(page, "A skua")
    _expect_picture_shown(page, skua)

    # the computer sleeps past the access and wakes, and the person sends at once
    lifecycle = page.context.new_cdp_session(page)
    lifecycle.send("Page.setWebLifecycleState", {"state": "frozen"})
    page.wait_for_timeout(SLEEP_MS)
    lifecycle.send("Page.setWebLifecycleState", {"state": "active"})
    after_sleep = f"still there after the nap {tag}"
    upstream.queue(reply.text(f"Awake {tag}", match=reply.answering(after_sleep)))
    send(page, after_sleep)
    expect_reply(page, f"Awake {tag}")

    # the access runs out while a reply streams
    rest = threading.Event()
    mid_reply = f"tell me about skuas {tag}"
    upstream.queue(
        reply.text(
            ["Skuas chase ", "other seabirds ", f"for their catch {tag}"],
            hold=rest,
            hold_after=2,
            match=reply.answering(mid_reply),
        )
    )
    send(page, mid_reply)
    expect(last_reply(page)).to_contain_text("Skuas chase")
    _wait_for_renewals(page, renewals, len(renewals) + 1)
    rest.set()
    whole_reply = f"Skuas chase other seabirds for their catch {tag}"
    expect_reply(page, whole_reply)
    with account.client() as client:
        stored = client.get(f"/api/v1/chats/{page.url.rsplit('/', 1)[-1]}").json()
    stored_messages = stored["chat"]["history"]["messages"].values()
    assert any(whole_reply == message.get("content") for message in stored_messages), (
        "the stored chat does not hold the whole reply"
    )

    next_prompt = f"and terns? {tag}"
    upstream.queue(reply.text(f"Terns hover {tag}", match=reply.answering(next_prompt)))
    send(page, next_prompt)
    expect_reply(page, f"Terns hover {tag}")
    assert set(renewals) == {200}, f"renewals were refused: {renewals}"
    assert not refused, f"requests were refused: {refused}"
    expect(page.get_by_text(EXPIRED_NOTICE)).to_have_count(0)


def _share(owner: Actor, chat_id: str, reader: Actor) -> str:
    with owner.client() as client:
        shared = client.post(f"/api/v1/chats/{chat_id}/share")
        assert shared.status_code == 200, shared.text
        grant = {"principal_type": "user", "principal_id": reader.id, "permission": "read"}
        granted = client.post(
            f"/api/v1/chats/shared/{chat_id}/access/update", json={"access_grants": [grant]}
        )
        assert granted.status_code == 200, granted.text
    return shared.json()["share_id"]


def _folder_with_chat(owner: Actor, name: str, chat_id: str) -> str:
    with owner.client() as client:
        created = client.post("/api/v1/folders/", json={"name": name})
        assert created.status_code == 200, created.text
        folder_id = created.json()["id"]
        moved = client.post(f"/api/v1/chats/{chat_id}/folder", json={"folder_id": folder_id})
        assert moved.status_code == 200, moved.text
    return folder_id


def test_a_shared_link_and_a_folder_opened_directly_find_the_person_signed_in(
    page_for, make_user, new_browser
):
    owner, reader = make_user(), make_user()
    tag = uuid.uuid4().hex[:6]
    answer = f"Fulmars glide on stiff wings {tag}"
    shared_chat = _seed_chat(owner, f"Fulmars {tag}", "How do fulmars fly?", answer)
    share_id = _share(owner, shared_chat, reader)
    filed_chat = _seed_chat(owner, f"Shags {tag}", "Where do shags nest?", "On ledges")
    folder_id = _folder_with_chat(owner, f"Cliff birds {tag}", filed_chat)

    owner_page = page_for(owner)
    folder_tab = owner_page.context.new_page()
    folder_tab.goto(f"/folders/{folder_id}")
    expect(folder_chat(folder_tab, f"Shags {tag}")).to_be_visible()

    reader_page = page_for(reader)
    shared_tab = reader_page.context.new_page()
    shared_tab.goto(f"/s/{share_id}")
    expect(shared_tab.get_by_text(answer)).to_be_visible()
    shared_tab.get_by_role("button", name="Clone Chat").click()
    expect(shared_tab).to_have_url(re.compile(r"/c/[\w-]+$"))
    _expect_chat(shared_tab, answer)
    clone_id = shared_tab.url.rsplit("/", 1)[-1]
    with reader.client() as client:
        listed = [chat["id"] for chat in client.get("/api/v1/chats/").json()]
    assert listed == [clone_id], f"the reader's chats are {listed}, not the clone {clone_id}"

    visitor = new_browser()
    visitor.goto(f"/s/{share_id}")
    _expect_sign_in_page(visitor)
    visitor.get_by_label("Email").fill(reader.email)
    visitor.get_by_label("Password", exact=True).fill(reader.password)
    visitor.get_by_role("button", name=SIGN_IN_PAGE, exact=True).click()
    expect(visitor).to_have_url(re.compile(rf"/s/{share_id}$"))
    expect(visitor.get_by_text(answer)).to_be_visible()
