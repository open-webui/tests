"""Point the browser suite at the shared scratch instance and give every account its own browser.

The instance serves the checkout's built frontend (`npm run build`, or `OPEN_WEBUI_BUILD_DIR`)
and answers every chat from the scripted provider, so a test controls what the model says.
Each signed-in page lives in its own browser context, signed in as the sign-in form does it: two
accounts in one context would share one session cookie and the second sign-in would silently
replace the first. Every context is traced; a failing test leaves its traces in `test-results/`,
which `playwright show-trace` replays step by step.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import threading
import time
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Callable, Generator
from urllib.parse import urlsplit

import greenlet
import httpx
import psutil
import pytest
from playwright.sync_api import Browser, BrowserContext, CDPSession, Page
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from conftest import AppConfig
from harness import plain_http
from harness.actors import Actor, create_user
from harness.fixtures import TEST_USER_EMAIL, TEST_USER_PASSWORD, _launch_published
from harness.instance import (
    ADMIN_EMAIL,
    ADMIN_PASSWORD,
    LaunchedInstance,
    resolve_backend,
    resolve_frontend_build,
)
from harness.mfa import new_address
from harness.prepared_data import serving
from harness.reply_gate import GATE
from harness.terminals import wait_until_addresses_settle
from utils.chat_surface import MAIN_CHAT, SIDE_CHAT, ChatOpener

ARTIFACTS_DIR = Path("test-results")
LOAD_TRIES = 3
LOAD_CHECK_MS = 1000
MICROPHONE_BROWSERS = {"speaking_browser", "capturing_browser"}
TEARDOWN_LIMIT_S = 120
STORAGE_TYPES_TO_CLEAR = "local_storage,indexeddb,websql,service_workers,cache_storage"
MAX_POOLED_CONTEXTS_PER_ORIGIN = 4
MAX_POOLED_CONTEXTS_PER_BROWSER = 6
# Playwright keeps HAR bodies across chunks when snapshots are on, so rotate pooled contexts
MAX_TRACE_SNAPSHOT_CHUNKS = 15
# loopback traffic gains nothing from zstd/brotli compression on the backend event loop
E2E_ENV = {"ENABLE_COMPRESSION_MIDDLEWARE": "false"}
POOLABLE_CONTEXT_OPTIONS = frozenset(
    {
        "viewport",
        "screen",
        "device_scale_factor",
        "is_mobile",
        "has_touch",
        "user_agent",
        "timezone_id",
        "locale",
        "color_scheme",
        "reduced_motion",
        "forced_colors",
        "geolocation",
    }
)
SAME_SITE_VALUES = {"strict": "Strict", "lax": "Lax", "none": "None"}
# Playwright cannot take a faked clock off a context, so every later page would keep its time
CLOCK_FAKED = "(realNow) => '__pwClock' in globalThis || Math.abs(Date.now() - realNow) > 5000"
DOCKER_TERMINAL_ENVS = ("TERMINALS_SERVICE_IMAGE", "OPEN_TERMINAL_FULL_IMAGE")
DOCKER_TERMINAL_FIXTURES = {"terminals_service", "full_open_terminal"}
SIGN_IN_PATH = "/api/v1/auths/signin"
DEVICE_COOKIE = "device_cookie"

_dismissed_modals: set[tuple[str, str]] = set()
_docker_terminals_active = False
# a browser that brings its last device cookie has a sign-in limit of its own, so the many pages
# a run opens for one account never reach that account's limit
_device_cookies: dict[tuple[str, str], str] = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"report_{report.when}", report)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item):
    # a page stuck in a script blocks saving its trace and closing it, until its renderer ends
    watchdog = threading.Timer(TEARDOWN_LIMIT_S, _end_the_pages)
    watchdog.start()
    yield
    watchdog.cancel()


def _end_the_pages() -> None:
    for process in psutil.Process().children(recursive=True):
        with contextlib.suppress(psutil.NoSuchProcess):
            if "--type=renderer" in process.cmdline():
                process.kill()


@pytest.hookimpl(hookwrapper=True)
def pytest_timeout_set_timer(item, settings):
    yield
    on_timeout = signal.getsignal(signal.SIGALRM)
    if callable(on_timeout):
        signal.signal(signal.SIGALRM, _failing_the_test(on_timeout))


def _failing_the_test(on_timeout):
    """Raise the timeout in the test, outside Playwright's event loop, which it would stop."""

    def fail(signum, frame) -> None:
        current = greenlet.getcurrent()
        if current.parent is None:
            on_timeout(signum, frame)
            return
        try:
            on_timeout(signum, frame)
        except BaseException as failure:
            test = current
            while test.parent is not None:
                test = test.parent
            test.throw(failure)

    return fail


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # the browser offers the microphone only in a secure context
    for item in items:
        if MICROPHONE_BROWSERS & set(item.fixturenames):
            item.add_marker(pytest.mark.secure_context)


def _uses_docker_terminals(item: pytest.Item) -> bool:
    if not any(os.getenv(name) for name in DOCKER_TERMINAL_ENVS):
        return False
    return bool(
        item.get_closest_marker("terminal")
        or item.get_closest_marker("full_terminal")
        or DOCKER_TERMINAL_FIXTURES & set(getattr(item, "fixturenames", ()))
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _docker_terminals_active
    if not _docker_terminals_active and _uses_docker_terminals(item):
        _docker_terminals_active = True


def _test_failed(item: pytest.Item) -> bool:
    reports = (getattr(item, f"report_{when}", None) for when in ("setup", "call"))
    return any(report is not None and report.failed for report in reports)


@pytest.fixture(scope="session")
def instance(_shared_upstream) -> Generator[LaunchedInstance, None, None]:
    """The scratch instance the browser tests share."""
    yield from _launch_published(_shared_upstream, E2E_ENV)


@pytest.fixture
def make_user(instance: LaunchedInstance) -> Callable[..., Actor]:
    """A factory for fresh accounts; browser tests sign in through the browser."""

    def factory(role: str = "user", signed_in: bool = False, **options) -> Actor:
        return create_user(instance, role=role, signed_in=signed_in, **options)

    return factory


@pytest.fixture(scope="session")
def e2e_instance(instance: LaunchedInstance) -> LaunchedInstance:
    if not instance.serves_frontend:
        pytest.skip(
            "no built frontend (run `npm run build` in the checkout or set OPEN_WEBUI_BUILD_DIR)"
        )
    plain_http.serve_at_any_address(instance)
    return instance


def _served_at_any_address(
    factory: Callable[[dict[str, str]], LaunchedInstance],
) -> Callable[[dict[str, str]], LaunchedInstance]:
    # the browsers of one run open pages on the LAN host and on loopback
    def launched(env: dict[str, str]) -> LaunchedInstance:
        instance = factory({**E2E_ENV, **env})
        if instance.serves_frontend:
            plain_http.serve_at_any_address(instance)
        return instance

    return launched


@pytest.fixture(scope="module")
def instance_with(instance_with) -> Callable[[dict[str, str]], LaunchedInstance]:
    return _served_at_any_address(instance_with)


@pytest.fixture(scope="package")
def package_instance_with(package_instance_with) -> Callable[[dict[str, str]], LaunchedInstance]:
    return _served_at_any_address(package_instance_with)


@pytest.fixture(scope="session")
def config(e2e_instance: LaunchedInstance) -> AppConfig:
    return AppConfig(
        base_url=e2e_instance.base_url,
        test_user_email=TEST_USER_EMAIL,
        test_user_password=TEST_USER_PASSWORD,
        admin_user_email=ADMIN_EMAIL,
        admin_user_password=ADMIN_PASSWORD,
    )


def _dismiss_first_run_modals(actor: Actor) -> None:
    # the changelog modal covers an admin's first page load
    if actor.role != "admin":
        return
    key = (actor.base_url, actor.id)
    if key in _dismissed_modals:
        return
    with actor.client() as client:
        dismissed = client.post(
            "/api/v1/users/user/settings/update", json={"ui": {"showChangelog": False}}
        )
    dismissed.raise_for_status()
    _dismissed_modals.add(key)


@pytest.fixture(scope="session")
def user_token(user: Actor) -> str:
    _dismiss_first_run_modals(user)
    return user.token


@pytest.fixture(scope="session")
def admin_token(admin: Actor) -> str:
    _dismiss_first_run_modals(admin)
    return admin.token


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _artifact_prefix(item: pytest.Item, label: str) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", item.nodeid)
    return ARTIFACTS_DIR / f"{name}-{label}"


def _save_failure_screenshots(
    context: BrowserContext, prefix: Path, skip: Page | None = None
) -> None:
    pages = [page for page in context.pages if page is not skip and not page.is_closed()]
    for index, page in enumerate(pages):
        path = f"{prefix}.png" if len(pages) == 1 else f"{prefix}-{index}.png"
        with contextlib.suppress(PlaywrightError):
            page.screenshot(path=path, timeout=5_000)


def _listener_snapshot(context: BrowserContext) -> dict[str, int] | None:
    events = getattr(getattr(context, "_impl_obj", None), "_events", None)
    if not isinstance(events, dict):
        return None
    return {name: len(handlers) for name, handlers in events.items()}


TRACE_SNAPSHOTS = os.getenv("OWUI_TEST_TRACE_SNAPSHOTS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _new_context(
    browser: Browser, config: AppConfig, base_url: str, **context_options
) -> BrowserContext:
    options = {"viewport": {"width": 1920, "height": 1080}, **context_options}
    context = browser.new_context(base_url=base_url, **options)
    context.set_default_timeout(config.default_timeout)
    context.set_default_navigation_timeout(config.navigation_timeout)
    context.tracing.start(screenshots=False, snapshots=TRACE_SNAPSHOTS)
    return context


def _close_context(context: BrowserContext, item: pytest.Item, label: str) -> None:
    try:
        if _test_failed(item):
            prefix = _artifact_prefix(item, label)
            try:
                context.tracing.stop(path=f"{prefix}.zip")
            finally:
                _save_failure_screenshots(context, prefix)
        else:
            context.tracing.stop()
    finally:
        context.close()


def _freeze_option(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, dict):
        return tuple(sorted((key, _freeze_option(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_option(item) for item in value)
    raise TypeError(f"unpoolable context option value: {type(value).__name__}")


def _pool_options_key(options: dict[str, Any]) -> tuple | None:
    if not set(options).issubset(POOLABLE_CONTEXT_OPTIONS):
        return None
    normalized = {"viewport": {"width": 1920, "height": 1080}, **options}
    try:
        return _freeze_option(normalized)
    except TypeError:
        return None


@dataclass
class _PooledContext:
    context: BrowserContext
    anchor: Page
    cdp: CDPSession
    browser_id: int
    effective_origin: str
    pool_key: tuple[int, str, tuple]
    baseline_listeners: dict[str, int] | None
    origins: set[str] = field(default_factory=set)
    chunks: int = 0
    tracing_active: bool = False

    def start_trace(self) -> None:
        self.context.tracing.start_chunk()
        self.tracing_active = True
        self.chunks += 1


class _ContextPool:
    """Reuses compatible browser contexts across tests to keep Chromium's HTTP and V8 caches."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._idle: dict[int, list[_PooledContext]] = {}

    def acquire(
        self,
        browser: Browser,
        base_url: str,
        *,
        start_trace: bool = True,
        **context_options,
    ) -> _PooledContext | None:
        options = dict(context_options)
        permissions = options.pop("permissions", None)
        options_key = _pool_options_key(options)
        if options_key is None:
            return None
        effective_url = (
            base_url if plain_http.is_secure_context_test() else plain_http.lan_url(base_url)
        )
        browser_id = id(browser)
        pool_key = (browser_id, effective_url, options_key)
        idle = self._idle.get(browser_id, [])
        for index in range(len(idle) - 1, -1, -1):
            if idle[index].pool_key != pool_key:
                continue
            entry = idle.pop(index)
            try:
                if entry.anchor.is_closed():
                    self._discard(entry)
                    continue
                if start_trace:
                    entry.start_trace()
                if permissions:
                    entry.context.grant_permissions(list(permissions))
                return entry
            except PlaywrightError:
                self._discard(entry)
        entry = self._create(
            browser,
            base_url,
            effective_url,
            pool_key,
            options,
            start_trace=start_trace,
        )
        if permissions:
            entry.context.grant_permissions(list(permissions))
        return entry

    def _create(
        self,
        browser: Browser,
        raw_base_url: str,
        effective_url: str,
        pool_key: tuple[int, str, tuple],
        options: dict[str, Any],
        *,
        start_trace: bool,
    ) -> _PooledContext:
        context = _new_context(browser, self._config, raw_base_url, **options)
        # keeping an about:blank anchor open preserves Chromium's HTTP and V8 caches between tests
        anchor = context.new_page()
        cdp = context.new_cdp_session(anchor)
        context.tracing.stop_chunk()
        effective_origin = _origin(effective_url)
        origins = {effective_origin}

        def track_page(page: Page) -> None:
            def remember_origin(closed: Page) -> None:
                if closed.url.startswith(("http://", "https://")):
                    origins.add(_origin(closed.url))

            page.on("close", remember_origin)

        context.on("page", track_page)
        baseline_listeners = _listener_snapshot(context)
        entry = _PooledContext(
            context=context,
            anchor=anchor,
            cdp=cdp,
            browser_id=id(browser),
            effective_origin=effective_origin,
            pool_key=pool_key,
            baseline_listeners=baseline_listeners,
            origins=origins,
        )
        if start_trace:
            entry.start_trace()
        return entry

    def release(self, entry: _PooledContext, item: pytest.Item, label: str) -> None:
        healthy = True
        failed = _test_failed(item)
        prefix = _artifact_prefix(item, label) if failed else None
        if entry.tracing_active:
            entry.tracing_active = False
            try:
                if prefix is not None:
                    entry.context.tracing.stop_chunk(path=f"{prefix}.zip")
                else:
                    entry.context.tracing.stop_chunk()
            except PlaywrightError:
                healthy = False
        if prefix is not None:
            _save_failure_screenshots(entry.context, prefix, skip=entry.anchor)
        under_chunk_limit = not (TRACE_SNAPSHOTS and entry.chunks >= MAX_TRACE_SNAPSHOT_CHUNKS)
        if healthy and under_chunk_limit and self._reset(entry):
            idle = self._idle.setdefault(entry.browser_id, [])
            idle.append(entry)
            same_key = [index for index, item in enumerate(idle) if item.pool_key == entry.pool_key]
            if len(same_key) > MAX_POOLED_CONTEXTS_PER_ORIGIN:
                self._discard(idle.pop(same_key[0]))
            while len(idle) > MAX_POOLED_CONTEXTS_PER_BROWSER:
                self._discard(idle.pop(0))
            return
        self._discard(entry)

    def _reset(self, entry: _PooledContext) -> bool:
        context = entry.context
        if entry.anchor.is_closed():
            return False
        if (
            entry.baseline_listeners is not None
            and _listener_snapshot(context) != entry.baseline_listeners
        ):
            return False
        try:
            if entry.anchor.evaluate(CLOCK_FAKED, time.time() * 1000):
                return False
            origins = set(entry.origins)
            for page in list(context.pages):
                if page is entry.anchor:
                    continue
                if page.url.startswith(("http://", "https://")):
                    origins.add(_origin(page.url))
                if not page.is_closed():
                    page.close()
            context.clear_cookies()
            context.clear_permissions()
            context.unroute_all(behavior="ignoreErrors")
            context.set_offline(False)
            context.set_extra_http_headers({})
            context.set_default_timeout(self._config.default_timeout)
            context.set_default_navigation_timeout(self._config.navigation_timeout)
            for origin in origins:
                entry.cdp.send(
                    "Storage.clearDataForOrigin",
                    {"origin": origin, "storageTypes": STORAGE_TYPES_TO_CLEAR},
                )
            entry.origins.clear()
            entry.origins.add(entry.effective_origin)
            return True
        except PlaywrightError:
            return False

    def _discard(self, entry: _PooledContext) -> None:
        with contextlib.suppress(PlaywrightError):
            entry.context.tracing.stop()
        with contextlib.suppress(PlaywrightError):
            entry.context.close()

    def close_browser(self, browser: Browser) -> None:
        for entry in self._idle.pop(id(browser), ()):
            self._discard(entry)

    def close_all(self) -> None:
        for idle in self._idle.values():
            for entry in idle:
                self._discard(entry)
        self._idle.clear()


@pytest.fixture(scope="session")
def _context_pool(config: AppConfig) -> Generator[_ContextPool, None, None]:
    pool = _ContextPool(config)
    yield pool
    pool.close_all()


@pytest.fixture
def context(
    browser: Browser,
    _context_pool: _ContextPool,
    config: AppConfig,
    request: pytest.FixtureRequest,
) -> Generator[BrowserContext, None, None]:
    """The signed-out browser behind `page`, traced like the signed-in ones."""
    entry = _context_pool.acquire(browser, config.base_url)
    yield entry.context
    _context_pool.release(entry, request.node, "signed-out")


# The splash stays until the app has its config and account; the signed-in layout then shows a
# spinner beside the sidebar until its data is in and #main-content replaces it. A chat shows its
# input before the model list is in and takes no message until it has the list and its model
# picker shows (since dev 14892a184). A channel URL mounts Home briefly before activating its tab,
# so wait until Home's #chat-input is hidden on desktop or covered by the Tabs drawer on a phone
# (or a redirect leaves /channels/). A reply reaches the page over its socket. A message sent
# before the socket connects goes out without it, and its reply never shows, so a page whose
# socket is still connecting (`WATCH_SOCKET`) is not loaded yet. A person never types that fast.
APP_LOADED = """() => window.__appSocket !== 'connecting'
    && !document.getElementById('splash-screen')
    && (!document.getElementById('sidebar-new-chat-button')
        || !!document.getElementById('main-content'))
    && (!document.getElementById('chat-input')
        || !!document.querySelector('[id^="model-selector-"][id$="-button"]'))
    && (!location.pathname.startsWith('/channels/')
        || location.pathname.endsWith('/encrypted')
        || !document.getElementById('chat-input')
        || document.getElementById('chat-input').getClientRects().length === 0
        || !!document.querySelector('[role="dialog"][aria-label="Tabs"] [role="tabpanel"]'))"""

# `window.__appSocket` reads 'connecting' from the moment the page opens the app's Socket.IO
# connection, on WebSocket or long polling, until the server accepts it (a `40` packet).
WATCH_SOCKET = r"""
(() => {
    const isAppSocket = (url) => String(url).includes('/ws/socket.io/');
    const isHandshake = (url) => !new URL(String(url), location.href).searchParams.has('sid');
    const accepts = (data) =>
        typeof data === 'string' && data.split('\x1e').some((packet) => packet.startsWith('40'));

    const PageWebSocket = window.WebSocket;
    window.WebSocket = new Proxy(PageWebSocket, {
        construct: (target, args) => {
            const socket = new target(...args);
            if (!isAppSocket(args[0])) return socket;
            if (isHandshake(args[0])) window.__appSocket = 'connecting';
            socket.addEventListener('message', (event) => {
                if (accepts(event.data)) window.__appSocket = 'connected';
            });
            return socket;
        }
    });

    const pageOpen = XMLHttpRequest.prototype.open;
    XMLHttpRequest.prototype.open = function (method, url, ...rest) {
        if (isAppSocket(url)) {
            if (isHandshake(url)) window.__appSocket = 'connecting';
            this.addEventListener('load', () => {
                if (accepts(this.responseText)) window.__appSocket = 'connected';
            });
        }
        return pageOpen.call(this, method, url, ...rest);
    };
})();
"""


_APP_LOADED_WITH_CONTEXT = f"""(expectedSecure) => {{
    if (!({APP_LOADED})()) return false;
    if (isSecureContext !== expectedSecure) {{
        throw new Error(`the page opened at ${{location.href}} (secure=${{isSecureContext}})`);
    }}
    return true;
}}"""


def _loaded(
    page: Page, path: str, load_timeout_ms: float, *, retry_on_network_change: bool = False
) -> bool:
    """Load `path` and wait for the app; False when the browser dropped part of the load because
    this machine's network addresses changed under it (net::ERR_NETWORK_CHANGED)."""
    expected_secure = plain_http.is_secure_context_test()
    if not retry_on_network_change:
        page.goto(path)
        page.wait_for_function(
            _APP_LOADED_WITH_CONTEXT, arg=expected_secure, timeout=load_timeout_ms
        )
        return True
    dropped: list[str] = []

    def note_dropped(request) -> None:
        if "ERR_NETWORK_CHANGED" in (request.failure or ""):
            dropped.append(request.url)

    page.on("requestfailed", note_dropped)
    deadline = time.monotonic() + load_timeout_ms / 1000
    try:
        page.goto(path)
        # a cold load is slow on a busy runner; the test's first default wait should not pay for it
        while not dropped:
            try:
                page.wait_for_function(
                    _APP_LOADED_WITH_CONTEXT, arg=expected_secure, timeout=LOAD_CHECK_MS
                )
                break
            except PlaywrightTimeoutError:
                if time.monotonic() >= deadline:
                    raise
    except PlaywrightError:
        if not dropped:
            raise
    finally:
        page.remove_listener("requestfailed", note_dropped)
    return not dropped


def _parse_set_cookies(headers: list[str], domain: str, *, is_https: bool) -> list[dict[str, Any]]:
    now = time.time()
    cookies: list[dict[str, Any]] = []
    for raw in headers:
        parsed = SimpleCookie()
        parsed.load(raw)
        for name, morsel in parsed.items():
            cookie: dict[str, Any] = {
                "name": name,
                "value": morsel.value,
                "domain": domain,
                "path": morsel["path"] or "/",
                "httpOnly": bool(morsel["httponly"]),
                "secure": bool(morsel["secure"]) and is_https,
            }
            same_site = SAME_SITE_VALUES.get(str(morsel["samesite"]).lower())
            if same_site:
                cookie["sameSite"] = same_site
            max_age = morsel["max-age"]
            raw_expires = morsel["expires"]
            if max_age:
                seconds = int(max_age)
                if seconds <= 0:
                    continue
                cookie["expires"] = now + seconds
            elif raw_expires:
                parsed_date = parsedate_to_datetime(raw_expires)
                if parsed_date.tzinfo is None:
                    parsed_date = parsed_date.replace(tzinfo=timezone.utc)
                expires = parsed_date.timestamp()
                if expires <= now:
                    continue
                cookie["expires"] = expires
            cookies.append(cookie)
    return cookies


def sign_in_browser(page: Page, actor: Actor, *, address: str | None = None) -> None:
    """Sign `actor` in as the browser sign-in form does and apply the session to `page`."""
    effective_url = (
        _origin(page.url)
        if page.url.startswith(("http://", "https://"))
        else (
            actor.base_url
            if plain_http.is_secure_context_test()
            else plain_http.lan_url(actor.base_url)
        )
    )
    parts = urlsplit(effective_url)
    known = (actor.base_url, actor.id)
    cookies = {DEVICE_COOKIE: _device_cookies[known]} if known in _device_cookies else {}
    headers = {
        "X-WebUI-Client": "browser",
        "Origin": effective_url,
        "Sec-Fetch-Site": "same-origin",
        "X-Forwarded-For": address or new_address(),
    }
    answer = httpx.post(
        f"{actor.base_url}{SIGN_IN_PATH}",
        json={"email": actor.email, "password": actor.password},
        headers=headers,
        cookies=cookies,
        timeout=60.0,
    )
    session = None
    with contextlib.suppress(ValueError):
        session = answer.json()
    assert answer.status_code == 200, (
        f"{actor.email} could not sign in: HTTP {answer.status_code} {session}"
    )
    parsed_cookies = _parse_set_cookies(
        answer.headers.get_list("set-cookie"),
        parts.hostname or "127.0.0.1",
        is_https=parts.scheme == "https",
    )
    for cookie in parsed_cookies:
        if cookie["name"] == DEVICE_COOKIE:
            _device_cookies[known] = str(cookie["value"])
    if parsed_cookies:
        page.context.add_cookies(parsed_cookies)
    # releases before cookie-only browser auth return a bearer token for localStorage
    if isinstance(session, dict) and session.get("token"):
        page.goto("/health")
        page.evaluate("token => localStorage.setItem('token', token)", session["token"])


def _signed_in_page(
    context: BrowserContext,
    actor: Actor,
    load_timeout_ms: float,
    hold_events: bool = True,
    path: str = "/",
    init_script: str | None = None,
    retry_on_network_change: bool | None = None,
    start_trace: Callable[[], None] | None = None,
) -> Page:
    """A page on `path` signed in as `actor`, handed over once loaded."""
    # the instance limits session restores per address, and each person browses from their own
    address = new_address()
    context.set_extra_http_headers({"X-Forwarded-For": address})
    page = context.new_page()
    retry = _docker_terminals_active if retry_on_network_change is None else retry_on_network_change
    if retry:
        wait_until_addresses_settle()
    sign_in_browser(page, actor, address=address)
    if start_trace is not None:
        start_trace()
    scripts = [GATE, WATCH_SOCKET] if hold_events else [WATCH_SOCKET]
    if init_script:
        scripts.append(init_script)
    page.add_init_script("\n;\n".join(scripts))
    if retry:
        for _ in range(LOAD_TRIES):
            # a container that comes or goes (a terminal's machine) changes this machine's addresses
            wait_until_addresses_settle()
            if _loaded(page, path, load_timeout_ms, retry_on_network_change=True):
                break
        else:
            pytest.fail(f"{LOAD_TRIES} loads of {path} in a row were cut short by a network change")
    else:
        _loaded(page, path, load_timeout_ms, retry_on_network_change=False)
    return page


@pytest.fixture
def page_for(
    browser: Browser,
    _context_pool: _ContextPool,
    config: AppConfig,
    request: pytest.FixtureRequest,
) -> Generator[Callable[[Actor], Page], None, None]:
    """`page_for(actor)` opens a signed-in page on the actor's instance, in a browser of its own.

    `path` opens that page directly in place of the chat page, such as
    `path="/settings/admin/users"`.
    `init_script` runs in the page before the app does, such as `utils.shell_tab.READABLE_SHELL`.
    Further keywords go to the browser context, such as `timezone_id` for a browser in another zone
    or `utils.phone.PHONE` for a phone's screen.
    """
    opened: list[BrowserContext | _PooledContext] = []
    hold_events = request.node.get_closest_marker("real_socket_timing") is None

    def open_page(
        actor: Actor, path: str = "/", init_script: str | None = None, **context_options
    ) -> Page:
        _dismiss_first_run_modals(actor)
        entry = _context_pool.acquire(browser, actor.base_url, start_trace=False, **context_options)
        if entry is not None:
            opened.append(entry)
            browser_context = entry.context
            start_trace = entry.start_trace
        else:
            browser_context = _new_context(browser, config, actor.base_url, **context_options)
            opened.append(browser_context)
            start_trace = None
        return _signed_in_page(
            browser_context,
            actor,
            config.navigation_timeout,
            hold_events,
            path,
            init_script,
            start_trace=start_trace,
        )

    yield open_page
    with contextlib.ExitStack() as closing:
        for index, handle in enumerate(opened):
            label = f"browser-{index}"
            if isinstance(handle, _PooledContext):
                closing.callback(_context_pool.release, handle, request.node, label)
            else:
                closing.callback(_close_context, handle, request.node, label)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """A test that opens its chat with `chat_for` runs once per place a chat can be in: the main
    chat and a side chat, or the places its `chat_surfaces` marker names."""
    if "chat_for" not in metafunc.fixturenames:
        return
    marker = metafunc.definition.get_closest_marker("chat_surfaces")
    places = marker.args if marker else (MAIN_CHAT, SIDE_CHAT)
    metafunc.parametrize("chat_place", places)


@pytest.fixture(scope="module")
def _side_chat_permission_enabled(
    admin: Actor, request: pytest.FixtureRequest
) -> Generator[None, None, None]:
    """Enable side chat once per module that uses `chat_for` on a side surface."""
    needs_side = any(
        getattr(item, "callspec", None) is not None
        and item.callspec.params.get("chat_place", MAIN_CHAT) != MAIN_CHAT
        for item in request.session.items
        if item.module is request.module
    )
    enabled_here = False
    if needs_side:
        with admin.client() as client:
            permissions = client.get("/api/v1/users/default/permissions").json()
            if not permissions.get("chat", {}).get("side_chat"):
                permissions["chat"].update(side_chat=True)
                saved = client.post("/api/v1/users/default/permissions", json=permissions)
                assert saved.status_code == 200, saved.text
                enabled_here = True
    yield
    if enabled_here:
        with admin.client() as client:
            permissions = client.get("/api/v1/users/default/permissions").json()
            permissions["chat"].update(side_chat=False)
            restored = client.post("/api/v1/users/default/permissions", json=permissions)
            assert restored.status_code == 200, restored.text


@pytest.fixture
def chat_for(
    chat_place: str, page_for, upstream, admin: Actor, _side_chat_permission_enabled
) -> Generator[ChatOpener, None, None]:
    """`chat_for(actor)` opens a new chat of `actor` and `chat_for(actor, chat_id=...)` a saved
    one, in the place this run of the test is for; see `utils/chat_surface.py`."""
    held: list[threading.Event] = []
    yield ChatOpener(chat_place, page_for, upstream, admin, held)
    for release in held:
        release.set()


@pytest.fixture
def authenticated_page(page_for: Callable[[Actor], Page], user: Actor, user_token: str) -> Page:
    return page_for(user)


@pytest.fixture
def admin_page(page_for: Callable[[Actor], Page], admin: Actor, admin_token: str) -> Page:
    return page_for(admin)


@pytest.fixture
def fresh_install(tmp_path):
    """The checkout serving its built frontend on an empty data directory, before any account."""
    backend = resolve_backend()
    if backend is None:
        pytest.skip("open-webui backend source not found (set OPEN_WEBUI_SOURCE_DIR)")
    build = resolve_frontend_build(backend)
    if build is None:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    settings = {**E2E_ENV, "FRONTEND_BUILD_DIR": str(build), "CORS_ALLOW_ORIGIN": "*"}
    with serving(tmp_path, settings=settings) as server:
        yield server
