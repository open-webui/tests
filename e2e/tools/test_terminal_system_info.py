"""Journey: the chat's Terminal menu opens a terminal's System Info with what the terminal reports.

New on dev for 0.13.1 (7d4dda270, 36d049490, 8a8e42d17, d49756cf1, titled `refac`). Each terminal
in the Terminal menu has a More options button whose menu holds System info (a button of its own
on the row until f4cf2ca0c), which opens a window reading the terminal's `system/info` through
the instance: host name, CPU, memory and disk use, cores and the busiest
processes, its uptime and, folded under Network, each interface with its addresses. When the
terminal cannot answer, the window says System info unavailable with the reason. A terminal
that gives every chat its own environment offers no System info in a chat that is not saved yet,
as it has nothing to report there, and offers it once a message has saved the chat. Since dev
after 0.13.3 (titled `refac`) a terminal's setup script reports to System info as well: a script
that failed shows "Setup script failed (exit <code>)" with the end of its log as an alert, one that
is still running shows "Setup script is running", and one that finished shows nothing. A local fake
terminal answers with fixed numbers; the per-chat terminal is one scoped to the chat on a real
Terminals orchestrator on Docker (`harness.terminals`, since 6f2fc7bc7), and its test skips
without it.

Discriminates: passes on dev f659c0d12; with the System info button removed from the menu in a
frontend build every test fails; on the integration side, test_terminal_system_info.py pins the
proxy's refusal for an unsaved per-chat terminal.
The uptime and Network checks pass on dev e8c0ad85e and fail on a copy of the dev e8c0ad85e build
whose window labels the uptime otherwise and lists no interface addresses.
The per-chat test passes on the dev c15f28649 build and fails with the terminal list no longer
telling the browser a terminal's scope, in a backend copy (More options, with System info, is
offered before the chat is saved).
The setup script test passes on the dev 485103cde build; its failed and running cases fail on a
build of it without the setup notice, the finished case passing there as it should.
Retargeted at the More options menu on dev c15f28649: both window tests were red there on the old
button and pass again; with the instance answering 404 for `system/info` in a backend copy the
reports test fails (the window says System info unavailable). The cannot-answer test has no
backend mutation, a refusal being what it expects; the frontend proofs above still hold for it,
the window being reached through the one System info entry.

Since dev b0bc1f8e6 and 34cd85107 the machine Settings dialog combines System info, Sessions and
Git accounts tabs. Against a fake terminal, switching across the three tabs, signing in with a
personal access token and signing out, completing a device flow sign-in after the one-time code
renders, adding a custom forge server (after rejecting an unknown host) and recovering from a
Clone repository authentication failure via the inline Sign in prompt all pass on dev 5168c0b61.
In a backend copy returning 404 for `git/account` both Git account tests fail (the tab reports Git
support unavailable and Clone repository offers no Sign in button), while the system info test
passes as a control.

Since v0.14.2 (675336f448) the Git accounts tab also renders a Commit as section backed by
`GET` and `POST /git/identity`. Before saving it suggests the signed-in Open WebUI account (or the
suggestion returned by the terminal, such as a GitHub private email), disables Save when a field is
blank, surfaces save errors without marking the identity saved, and persists custom or updated
names and emails across closing the dialog and reloading the page. Discriminates: passes on
v0.14.3 (c1314f8247) and fails on the pre-fix dev 310d09a79a build (no Commit as region in Git
accounts), where the system info test passes as a control.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Locator, Page, expect

from harness import upstream as reply
from harness.listener import json_answer
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    FakeTerminalServer,
    TerminalRequest,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from harness.terminals import create_template, share_template
from utils.cached_chat import choose_terminal, open_terminal_options
from utils.chat_ui import chat_input, expect_reply, send
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

GIB = 1024**3
SYSTEM_INFO = {
    "hostname": "lab-host-7",
    "os": "Linux",
    "arch": "x86_64",
    "environment": "host",
    "cpu": {"percent": 12.5, "cores": 6, "scope": "host"},
    "memory": {"total": 16 * GIB, "used": 4 * GIB, "scope": "host"},
    "disk": {"path": "/workspace", "total": 100 * GIB, "used": 25 * GIB, "free": 75 * GIB},
    "network": [{"name": "eth0", "up": True, "addresses": ["10.1.2.3"]}],
    "processes": [
        {"pid": 4242, "name": "busy-worker", "cpu_percent": 87.5, "memory_bytes": 512 * 1024**2}
    ],
    "process_scope": "environment",
    "uptime_seconds": 7200,
    "service_uptime_seconds": 600,
    "sampled_at": 1_800_000_000,
}


@pytest.fixture
def fake_terminal():
    with serving_terminal() as server:
        server.route("GET", "/api/config", json_answer({"features": {}}))
        yield server


def _connect(admin, preserve, server, person, **fields) -> str:
    preserve(TERMINAL_SERVERS_CONFIG)
    name = f"Lab box {uuid.uuid4().hex[:6]}"
    connection = server.connection(name=name, **fields)
    connection["config"]["access_grants"] = [read_grant(person.id)]
    with admin.client() as client:
        configure_terminals(client, connection)
    return name


def _terminal_menu(page: Page) -> Locator:
    expect(chat_input(page)).to_be_visible()
    tooltip_button(page.get_by_role("main"), "Machine").click()
    menu = page.get_by_role("menu")
    expect(menu).to_be_visible()
    return menu


def _open_system_info(page: Page, name: str) -> Locator:
    options = open_terminal_options(page, name)
    options.get_by_role("menuitem", name="Settings", exact=True).filter(has_text="Settings").click()
    dialog = page.get_by_role("dialog", name=f"Settings: {name}")
    expect(dialog).to_be_visible()
    return dialog


def test_system_info_shows_what_the_terminal_reports(
    page_for, make_user, admin, preserve, fake_terminal
):
    fake_terminal.route("GET", "/system/info", json_answer(SYSTEM_INFO))
    person = make_user()
    name = _connect(admin, preserve, fake_terminal, person)
    page = page_for(person)

    dialog = _open_system_info(page, name)

    expect(dialog).to_contain_text("lab-host-7")
    expect(dialog.get_by_role("progressbar", name="CPU")).to_have_attribute(
        "aria-valuetext", "12.5%"
    )
    expect(dialog.get_by_role("progressbar", name="Memory")).to_have_attribute(
        "aria-valuetext", "4.0 GiB / 16.0 GiB"
    )
    expect(dialog.get_by_role("progressbar", name="Disk")).to_have_attribute(
        "aria-valuetext", "25.0 GiB / 100.0 GiB"
    )
    expect(dialog).to_contain_text("6 cores")
    expect(dialog.get_by_role("table")).to_contain_text("busy-worker")
    expect(dialog).to_contain_text("Uptime: 2h 0m")
    dialog.get_by_text("Network", exact=True).click()
    network = dialog.get_by_role("definition").filter(has_text="10.1.2.3")
    expect(network).to_be_visible()
    expect(dialog.get_by_role("term").filter(has_text="eth0")).to_be_visible()
    assert fake_terminal.requests_to("/system/info"), "the window never asked the terminal"


def _expect_error(container: Locator, text: str) -> Locator:
    """The error shows visibly and reaches a live region inside `container`; returns it."""
    expect(container.locator("[aria-live]").filter(has_text=text)).to_have_count(1)
    visible = container.get_by_text(text).and_(container.page.locator(":not([aria-live])"))
    expect(visible).to_be_visible()
    return visible


def test_system_info_says_when_the_terminal_cannot_answer(
    page_for, make_user, admin, preserve, fake_terminal
):
    fake_terminal.route("GET", "/system/info", (500, {"Content-Type": "text/plain"}, b"down"))
    person = make_user()
    name = _connect(admin, preserve, fake_terminal, person)
    page = page_for(person)

    dialog = _open_system_info(page, name)

    _expect_error(dialog, "System info unavailable")
    expect(dialog.get_by_role("progressbar")).to_have_count(0)


@pytest.mark.parametrize(
    "setup, role, shown",
    [
        (
            {"status": "failed", "exit_code": 3, "log_tail": "npm ERR! no package.json here\n"},
            "alert",
            ["Setup script failed (exit 3)", "npm ERR! no package.json here"],
        ),
        ({"status": "running", "started_at": 1_800_000_000}, "status", ["Setup script is running"]),
        ({"status": "ok", "exit_code": 0}, None, []),
    ],
    ids=["failed", "running", "done"],
)
def test_a_setup_script_that_failed_or_still_runs_shows_in_system_info(
    page_for, make_user, admin, preserve, fake_terminal, setup, role, shown
):
    fake_terminal.route("GET", "/system/info", json_answer({**SYSTEM_INFO, "setup": setup}))
    person = make_user()
    name = _connect(admin, preserve, fake_terminal, person)
    page = page_for(person)

    dialog = _open_system_info(page, name)

    expect(dialog).to_contain_text("lab-host-7")
    if not role:
        expect(dialog.get_by_text("Setup script")).to_have_count(0)
        return
    notice = dialog.get_by_role(role).filter(has_text=shown[0])
    for text in shown:
        expect(notice).to_contain_text(text)


def test_a_per_chat_terminal_offers_no_system_info_before_the_chat_is_saved(
    page_for, make_user, admin, connect_terminals, upstream
):
    person = make_user()
    tag = uuid.uuid4().hex[:6]
    per_user, per_chat = f"Own box {tag}", f"Per chat box {tag}"
    connection = connect_terminals(read_grant(person.id))
    with admin.client() as client:
        for name, scope in ((per_user, "user"), (per_chat, "chat")):
            terminal_id = create_template(client, connection, name=name, scope=scope)["machine_id"]
            share_template(client, terminal_id, read_grant(person.id))
    page = page_for(person)

    menu = _terminal_menu(page)

    expect(menu.get_by_role("menuitemradio", name=per_chat)).to_be_visible()
    expect(menu.get_by_role("menuitem", name=f"More options for {per_user}")).to_have_count(1)
    expect(menu.get_by_role("menuitem", name=f"More options for {per_chat}")).to_have_count(0)

    # once a message has saved the chat, the chat has a machine to report on
    menu.get_by_role("menuitemradio", name=per_chat).click()
    expect(page.get_by_role("menu")).to_have_count(0)
    prompt = f"which box is this {tag}"
    upstream.queue(reply.text("Yours.", match=reply.answering(prompt)))
    send(page, prompt)
    expect_reply(page, "Yours.")
    page.get_by_role("main").get_by_role("button", name=per_chat, exact=True).click()
    # a terminal's More options show once its row is pointed at
    page.get_by_role("menu").get_by_role("menuitemradio", name=per_chat).hover()
    page.get_by_role("menuitem", name=f"More options for {per_chat}").click()
    expect(page.get_by_role("menuitem", name="Settings", exact=True)).to_be_visible()


@dataclass
class FakeGitAccounts:
    """Stateful fake for Open Terminal's `/git/account` routes on a `FakeTerminalServer`."""

    forges: dict[str, dict] = field(
        default_factory=lambda: {
            "github.com": {
                "provider": "github",
                "methods": ["device", "token"],
                "token_url": "https://github.com/settings/tokens/new",
                "user": "octo-sailor",
            },
            "gitlab.com": {
                "provider": "gitlab",
                "methods": ["token"],
                "token_url": "https://gitlab.com/-/user_settings/personal_access_tokens",
                "user": "mariner",
            },
            "git.example.com": {
                "provider": "forgejo",
                "methods": ["token"],
                "token_url": "https://git.example.com/user/settings/applications",
                "user": "harbour-bot",
            },
        }
    )
    accounts: dict[str, str | None] = field(default_factory=dict)
    pending_device: dict[str, dict] = field(default_factory=dict)
    approve_device: threading.Event = field(default_factory=threading.Event)
    connected_tokens: list[tuple[str, str]] = field(default_factory=list)
    disconnected_hosts: list[str] = field(default_factory=list)
    identity: dict = field(default_factory=lambda: {"name": "", "email": "", "saved": False})
    identity_saves: list[tuple[str, str]] = field(default_factory=list)
    identity_error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _host_of(self, raw: str) -> str:
        raw = raw.strip()
        if "://" in raw:
            return (urlparse(raw).hostname or "").lower()
        return raw.split("/", 1)[0].lower()

    def _payload(self, host: str) -> dict:
        forge = self.forges[host]
        signed_in = sorted(name for name, user in self.accounts.items() if user)
        return {
            "provider": forge["provider"],
            "host": host,
            "base": f"https://{host}",
            "methods": forge["methods"],
            "token_url": forge["token_url"],
            "account": self.accounts.get(host),
            "login": self.pending_device.get(host),
            "hosts": signed_in,
        }

    def get(self, request: TerminalRequest):
        query = parse_qs(urlparse(request.path).query)
        host = self._host_of((query.get("host") or [""])[0])
        if host not in self.forges:
            return json_answer({"detail": f"Unsupported Git host: {host}"}, status=400)
        if query.get("wait") and host in self.pending_device:
            self.approve_device.wait(timeout=15)
            with self.lock:
                if self.approve_device.is_set() and host in self.pending_device:
                    self.pending_device.pop(host, None)
                    self.accounts[host] = self.forges[host]["user"]
        with self.lock:
            return json_answer(self._payload(host))

    def post(self, request: TerminalRequest):
        body = json.loads(request.body or b"{}")
        host = self._host_of(body.get("host", ""))
        if host not in self.forges:
            return json_answer({"detail": f"Unsupported Git host: {host}"}, status=400)
        method = body.get("method")
        with self.lock:
            if method == "token":
                token = body.get("token", "")
                self.connected_tokens.append((host, token))
                self.accounts[host] = self.forges[host]["user"]
                self.pending_device.pop(host, None)
            elif method == "device":
                self.pending_device[host] = {
                    "code": "HARB-4242",
                    "url": f"https://{host}/login/device",
                }
            else:
                return json_answer({"detail": f"Unknown method: {method}"}, status=400)
            return json_answer(self._payload(host))

    def delete(self, request: TerminalRequest):
        body = json.loads(request.body or b"{}")
        host = self._host_of(body.get("host", ""))
        with self.lock:
            self.disconnected_hosts.append(host)
            self.accounts.pop(host, None)
            self.pending_device.pop(host, None)
        return json_answer({"message": "Disconnected"})

    def get_identity(self, _request: TerminalRequest):
        with self.lock:
            return json_answer(dict(self.identity))

    def post_identity(self, request: TerminalRequest):
        body = json.loads(request.body or b"{}")
        with self.lock:
            if self.identity_error:
                return json_answer({"detail": self.identity_error}, status=500)
            name = str(body.get("name", "")).strip()
            email = str(body.get("email", "")).strip()
            self.identity_saves.append((name, email))
            self.identity = {"name": name, "email": email, "saved": True}
            return json_answer(dict(self.identity))

    def mount(self, server: FakeTerminalServer) -> None:
        server.route("GET", "/git/account", self.get)
        server.route("POST", "/git/account", self.post)
        server.route("DELETE", "/git/account", self.delete)
        server.route("GET", "/git/identity", self.get_identity)
        server.route("POST", "/git/identity", self.post_identity)


def _git_row(section: Locator, host: str) -> Locator:
    """The card of `host` in the Git accounts tab, holding its status, action button and form."""
    return section.get_by_text(host, exact=True).locator("xpath=../..")


def _saves_git_identity(response) -> bool:
    return response.request.method == "POST" and "/git/identity" in response.url


def _open_git_accounts(page: Page, name: str) -> Locator:
    dialog = _open_system_info(page, name)
    tabs = dialog.get_by_role("tablist", name="Settings")
    tabs.get_by_role("tab", name="Git accounts", exact=True).click()
    expect(tabs.get_by_role("tab", name="Git accounts", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    return dialog


def test_machine_settings_switches_tabs_and_manages_git_accounts_and_identity(
    page_for, make_user, admin, preserve, fake_terminal, config
):
    git = FakeGitAccounts()
    fake_terminal.route("GET", "/system/info", json_answer(SYSTEM_INFO))
    fake_terminal.route(
        "GET",
        "/sessions",
        json_answer(
            [
                {
                    "kind": "shell",
                    "id": "sh-1",
                    "chat_id": "",
                    "command": "python3",
                    "pid": 4242,
                    "created_at": "2026-12-16T00:00:00Z",
                }
            ]
        ),
    )
    git.mount(fake_terminal)
    person = make_user()
    name = _connect(admin, preserve, fake_terminal, person)
    page = page_for(person)

    dialog = _open_system_info(page, name)
    tabs = dialog.get_by_role("tablist", name="Settings")
    expect(tabs.get_by_role("tab", name="System info", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    expect(dialog).to_contain_text("lab-host-7")

    tabs.get_by_role("tab", name="Sessions", exact=True).click()
    expect(tabs.get_by_role("tab", name="Sessions", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    sessions = dialog.get_by_role("region", name=f"Sessions on {name}")
    expect(sessions).to_contain_text("1 shell")
    expect(sessions).to_contain_text("python3")

    tabs.get_by_role("tab", name="Git accounts", exact=True).click()
    expect(tabs.get_by_role("tab", name="Git accounts", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    section = dialog.get_by_role("region", name="Git accounts")
    gitlab = _git_row(section, "gitlab.com")
    github = _git_row(section, "github.com")
    expect(gitlab).to_contain_text("GitLab")
    expect(github).to_contain_text("GitHub")

    # Commit as falls back to the signed-in Open WebUI account when nothing is saved yet
    commit_as = dialog.get_by_role("region", name="Commit as")
    expect(commit_as).to_contain_text(
        "Not set on this machine yet. Save a name and email to commit."
    )
    name_input = commit_as.get_by_label("Name", exact=True)
    email_input = commit_as.get_by_label("Email", exact=True)
    save_identity = commit_as.get_by_role("button", name="Save", exact=True)
    expect(name_input).to_have_value(person.name)
    expect(email_input).to_have_value(person.email)
    expect(save_identity).to_be_enabled()

    # Personal access token sign-in and disconnect
    gitlab.get_by_role("button", name="Sign in", exact=True).click()
    expect(gitlab.get_by_role("button", name="Connect", exact=True)).to_be_disabled()
    gitlab.get_by_label("Access token").fill("glpat-harbour-123")
    gitlab.get_by_role("button", name="Connect", exact=True).click()
    expect(gitlab).to_contain_text("mariner · GitLab")
    expect(gitlab.get_by_role("button", name="Sign out", exact=True)).to_be_visible()
    assert ("gitlab.com", "glpat-harbour-123") in git.connected_tokens

    gitlab.get_by_role("button", name="Sign out", exact=True).click()
    expect(gitlab.get_by_role("button", name="Sign in", exact=True)).to_be_visible()
    expect(gitlab).not_to_contain_text("mariner")
    assert "gitlab.com" in git.disconnected_hosts

    # Device flow sign-in: hold completion until the one-time code is asserted
    github.get_by_role("button", name="Sign in", exact=True).click()
    try:
        github.get_by_role("button", name="Sign in with GitHub", exact=True).click()
        expect(github.get_by_role("button", name="HARB-4242", exact=True)).to_be_visible()
        open_link = github.get_by_role("link", name="Open github.com")
        expect(open_link).to_have_attribute("href", "https://github.com/login/device")
        expect(github.get_by_role("button", name="Waiting for approval…")).to_be_disabled()
    finally:
        git.approve_device.set()

    expect(github).to_contain_text("octo-sailor · GitHub")
    expect(github.get_by_role("button", name="Sign out", exact=True)).to_be_visible()

    # Add a custom self-hosted forge server (error on unknown host, then valid Forgejo host)
    section.get_by_role("button", name="Add server", exact=True).click()
    address = section.get_by_label("Server address")
    expect(section.get_by_role("button", name="Add", exact=True)).to_be_disabled()
    address.fill("unknown.example.invalid")
    section.get_by_role("button", name="Add", exact=True).click()
    _expect_error(section, "Unsupported Git host: unknown.example.invalid")

    address.fill("git.example.com")
    section.get_by_role("button", name="Add", exact=True).click()
    custom = _git_row(section, "git.example.com")
    expect(custom).to_contain_text("Forgejo")
    custom.get_by_label("Access token").fill("forge-pat-789")
    custom.get_by_role("button", name="Connect", exact=True).click()
    expect(custom).to_contain_text("harbour-bot · Forgejo")
    expect(custom.get_by_role("button", name="Sign out", exact=True)).to_be_visible()
    assert ("git.example.com", "forge-pat-789") in git.connected_tokens

    # A suggestion from the terminal (such as a GitHub private email) overrides the account fallback
    git.identity = {
        "name": "Octo Sailor",
        "email": "octo@users.noreply.github.com",
        "saved": False,
    }
    tabs.get_by_role("tab", name="Sessions", exact=True).click()
    tabs.get_by_role("tab", name="Git accounts", exact=True).click()
    commit_as = dialog.get_by_role("region", name="Commit as")
    name_input = commit_as.get_by_label("Name", exact=True)
    email_input = commit_as.get_by_label("Email", exact=True)
    save_identity = commit_as.get_by_role("button", name="Save", exact=True)
    expect(name_input).to_have_value("Octo Sailor")
    expect(email_input).to_have_value("octo@users.noreply.github.com")
    expect(commit_as).to_contain_text("Not set on this machine yet.")
    expect(save_identity).to_be_enabled()

    # Blank or whitespace-only fields disable Save
    name_input.fill("   ")
    expect(save_identity).to_be_disabled()
    name_input.fill("Ada Harbour")
    email_input.fill("")
    expect(save_identity).to_be_disabled()
    email_input.fill("ada@example.com")
    expect(save_identity).to_be_enabled()

    # Save errors surface in the live region and visibly and leave the identity unsaved
    git.identity_error = "Permission denied writing gitconfig"
    with page.expect_response(_saves_git_identity):
        save_identity.click()
    _expect_error(commit_as, "Permission denied writing gitconfig")
    expect(commit_as).to_contain_text("Not set on this machine yet.")
    expect(save_identity).to_be_enabled()
    assert git.identity_saves == []

    # Saving persists to the terminal server and survives a reload and reopening the dialog
    git.identity_error = None
    with page.expect_response(_saves_git_identity):
        save_identity.click()
    expect(commit_as.locator("[aria-live]")).to_have_text("")
    expect(commit_as.get_by_text("Permission denied writing gitconfig")).to_have_count(0)
    expect(commit_as).to_contain_text("The name and email on commits made on this machine.")
    expect(name_input).to_be_enabled()
    expect(save_identity).to_be_disabled()
    assert git.identity_saves == [("Ada Harbour", "ada@example.com")]

    dialog.get_by_role("button", name="Back", exact=True).click()
    expect(dialog).to_have_count(0)
    page.reload()
    expect(chat_input(page)).to_be_visible(timeout=config.navigation_timeout)
    dialog = _open_git_accounts(page, name)
    commit_as = dialog.get_by_role("region", name="Commit as")
    name_input = commit_as.get_by_label("Name", exact=True)
    email_input = commit_as.get_by_label("Email", exact=True)
    save_identity = commit_as.get_by_role("button", name="Save", exact=True)
    expect(name_input).to_have_value("Ada Harbour")
    expect(email_input).to_have_value("ada@example.com")
    expect(commit_as).to_contain_text("The name and email on commits made on this machine.")
    expect(save_identity).to_be_disabled()

    # Updating a saved identity re-enables Save and persists across reopening the dialog
    name_input.fill("Grace Hopper")
    email_input.fill("grace@example.com")
    expect(save_identity).to_be_enabled()
    with page.expect_response(_saves_git_identity):
        save_identity.click()
    expect(name_input).to_be_enabled()
    expect(save_identity).to_be_disabled()
    assert git.identity_saves == [
        ("Ada Harbour", "ada@example.com"),
        ("Grace Hopper", "grace@example.com"),
    ]
    dialog.get_by_role("button", name="Back", exact=True).click()
    expect(dialog).to_have_count(0)
    dialog = _open_git_accounts(page, name)
    commit_as = dialog.get_by_role("region", name="Commit as")
    expect(commit_as.get_by_label("Name", exact=True)).to_have_value("Grace Hopper")
    expect(commit_as.get_by_label("Email", exact=True)).to_have_value("grace@example.com")


def test_clone_repository_auth_failure_opens_git_sign_in_and_retries(
    page_for, make_user, admin, preserve, fake_terminal
):
    git = FakeGitAccounts()
    fake_terminal.route("GET", "/api/config", json_answer({"features": {"git": True}}))
    fake_terminal.route("GET", "/files/cwd", json_answer({"cwd": "/home/user"}))
    fake_terminal.route("POST", "/files/cwd", json_answer({"cwd": "/home/user/private-charts"}))

    def list_files(request: TerminalRequest):
        directory = (parse_qs(urlparse(request.path).query).get("directory") or ["/"])[0]
        if directory.rstrip("/") == "/home/user/private-charts":
            return json_answer(
                {"dir": "/home/user/private-charts", "writable": True, "entries": []}
            )
        return json_answer(
            {
                "dir": "/home/user",
                "writable": True,
                "entries": [{"name": "charts", "type": "directory"}],
            }
        )

    def execute_clone(request: TerminalRequest):
        if not git.accounts.get("github.com"):
            return json_answer(
                {
                    "id": "proc-auth-fail",
                    "status": "done",
                    "exit_code": 128,
                    "output": [
                        {
                            "type": "stderr",
                            "data": (
                                "fatal: could not read Username for 'https://github.com': "
                                "terminal prompts disabled\n"
                            ),
                        }
                    ],
                }
            )
        return json_answer({"id": "proc-cloned", "status": "done", "exit_code": 0, "output": []})

    fake_terminal.route("GET", "/files/list", list_files)
    fake_terminal.route("POST", "/execute", execute_clone)
    git.mount(fake_terminal)

    person = make_user()
    name = _connect(admin, preserve, fake_terminal, person)
    page = page_for(person)

    choose_terminal(page, name)
    dir_button = page.get_by_role("main").get_by_role("button", name="Choose working directory")
    dir_button.click()
    page.get_by_role("menu").get_by_role("menuitem").filter(
        has=page.get_by_text("Open folder", exact=True)
    ).click()
    picker = page.get_by_role("dialog", name="Choose working directory")
    expect(picker.get_by_text("charts", exact=True)).to_be_visible()

    picker.get_by_role("button", name="Clone repository").click()
    picker.get_by_label("Repository URL").fill("https://github.com/harbour/private-charts.git")
    picker.get_by_role("button", name="Clone repository").click()

    error = _expect_error(picker.locator("form"), "could not read Username")
    sign_in_prompt = error.get_by_role("button", name="Sign in to github.com…", exact=True)
    expect(sign_in_prompt).to_be_visible()
    expect(picker).to_contain_text("github.com · not signed in")

    sign_in_prompt.click()
    settings = page.get_by_role("dialog", name="Settings", exact=True)
    expect(settings).to_be_visible()
    expect(
        settings.get_by_role("tablist", name="Settings").get_by_role(
            "tab", name="Git accounts", exact=True
        )
    ).to_have_attribute("aria-selected", "true")
    section = settings.get_by_role("region", name="Git accounts")
    github = _git_row(section, "github.com")
    expect(github.get_by_role("button", name="Sign in with GitHub", exact=True)).to_be_visible()

    github.get_by_role("button", name="Use an access token instead", exact=True).click()
    github.get_by_label("Access token").fill("ghp-clone-456")
    github.get_by_role("button", name="Connect", exact=True).click()
    expect(github).to_contain_text("octo-sailor · GitHub")

    settings.get_by_role("button", name="Back", exact=True).click()
    expect(settings).to_have_count(0)
    expect(picker.locator("form [aria-live]")).to_have_text("")
    expect(picker.get_by_text("could not read Username")).to_have_count(0)
    expect(picker).to_contain_text("github.com · signed in as octo-sailor")

    picker.get_by_role("button", name="Clone repository").click()
    expect(picker).to_have_count(0)
    expect(dir_button).to_contain_text("private-charts")
