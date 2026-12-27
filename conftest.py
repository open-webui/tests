"""
Open WebUI Test Suite - Shared Fixtures and Configuration

This module provides pytest fixtures for:
- Playwright browser management
- Authentication (regular user and admin)
- Page navigation utilities
- Console error tracking
"""

import atexit
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Generator

import pytest
from dotenv import load_dotenv
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

# Give each xdist worker its own temp and data dirs so workers never race on SQLite migrations.
_xdist_worker = os.getenv("PYTEST_XDIST_WORKER")
if _xdist_worker:
    _worker_tmp = tempfile.mkdtemp(prefix=f"owui-worker-{_xdist_worker}-")
    os.environ["TMPDIR"] = _worker_tmp
    tempfile.tempdir = _worker_tmp
    for _dir_var in ("DATA_DIR", "STATIC_DIR"):
        if os.environ.get(_dir_var):
            _worker_dir = os.path.join(os.environ[_dir_var], _xdist_worker)
            os.makedirs(_worker_dir, exist_ok=True)
            os.environ[_dir_var] = _worker_dir
    atexit.register(shutil.rmtree, _worker_tmp, ignore_errors=True)

# Load environment variables
load_dotenv()

pytest_plugins = ["harness.fixtures", "harness.sharding"]

from harness import coverage_run, fresh_connections, plain_http, slow_machine  # noqa: E402

# before anything imports open_webui, so module-level lines count too
coverage_run.start()
slow_machine.install()
plain_http.install()
fresh_connections.install()

# The venv ships a .pth that puts a fixed open-webui checkout on sys.path at
# interpreter startup. It otherwise wins over OPEN_WEBUI_SOURCE_DIR, and once
# anything imports open_webui the package __path__ is pinned, so submodule
# lookups follow that __path__ and no later sys.path edit can redirect them.
# This runs in the root conftest because pytest imports it before any test
# module, which is the last point where the ordering can still be corrected.
_source_dir = os.getenv("OPEN_WEBUI_SOURCE_DIR")
if _source_dir:
    _target = Path(_source_dir).expanduser().resolve()
    if "open_webui" in sys.modules:
        raise RuntimeError(
            "open_webui was imported before conftest could point it at "
            f"{_target}; the suite would silently test a different checkout."
        )
    sys.path[:] = [
        entry
        for entry in sys.path
        if not (
            entry and (Path(entry) / "open_webui").is_dir() and Path(entry).resolve() != _target
        )
    ]
    sys.path.insert(0, str(_target))


@dataclass
class AppConfig:
    """Test configuration loaded from environment variables."""

    base_url: str = os.getenv("OPEN_WEBUI_URL", "http://localhost:8080")
    test_user_email: str = os.getenv("TEST_USER_EMAIL", "test@example.com")
    test_user_password: str = os.getenv("TEST_USER_PASSWORD", "testpassword123")
    admin_user_email: str = os.getenv("ADMIN_USER_EMAIL", "admin@example.com")
    admin_user_password: str = os.getenv("ADMIN_USER_PASSWORD", "adminpassword123")
    headless: bool = os.getenv("HEADLESS", "true").lower() == "true"
    slow_mo: int = int(os.getenv("SLOW_MO", "0"))
    default_timeout: int = int(os.getenv("DEFAULT_TIMEOUT", "30000"))
    navigation_timeout: int = int(os.getenv("NAVIGATION_TIMEOUT", "60000"))


@pytest.fixture(scope="session")
def config() -> AppConfig:
    """Provide test configuration."""
    return AppConfig()


@pytest.fixture(scope="session")
def playwright_instance() -> Generator[Playwright, None, None]:
    """Create a Playwright instance for the test session."""
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="session")
def browser(playwright_instance: Playwright, config: AppConfig) -> Generator[Browser, None, None]:
    """Create a browser instance for the test session."""
    browser = playwright_instance.chromium.launch(
        headless=config.headless,
        slow_mo=config.slow_mo,
    )
    yield browser
    browser.close()


@pytest.fixture(scope="function")
def page(context: BrowserContext) -> Generator[Page, None, None]:
    """Create a new page for each test."""
    page = context.new_page()
    yield page
    page.close()


@pytest.fixture(scope="function")
def page_with_console_tracking(context: BrowserContext) -> Generator[tuple[Page, list], None, None]:
    """Create a page that tracks console errors."""
    page = context.new_page()
    console_errors: list[str] = []

    def handle_console(msg):
        if msg.type == "error":
            console_errors.append(msg.text)

    page.on("console", handle_console)
    yield page, console_errors
    page.close()


class AuthHelper:
    """Helper class for authentication operations."""

    def __init__(self, page: Page, config: AppConfig):
        self.page = page
        self.config = config

    def login(self, email: str | None = None, password: str | None = None) -> bool:
        """
        Log in to Open WebUI with the given credentials.
        Returns True if login was successful, False otherwise.
        """
        email = email or self.config.test_user_email
        password = password or self.config.test_user_password

        try:
            # Navigate to auth page
            self.page.goto("/auth")
            self.page.wait_for_load_state("networkidle")

            # Fill in credentials using id selectors (more reliable)
            # For LDAP mode, use username field; for signin mode, use email field
            email_field = self.page.locator("#email, #username").first
            email_field.fill(email)

            password_field = self.page.locator("#password")
            password_field.fill(password)

            # Click sign in button
            self.page.click('button[type="submit"]')

            # Wait for successful login - either redirect to home or URL changes from /auth
            self.page.wait_for_function(
                "() => !window.location.pathname.startsWith('/auth')", timeout=15000
            )
            return True
        except Exception as e:
            print(f"Login failed: {e}")
            return False

    def login_as_admin(self) -> bool:
        """Log in as admin user."""
        return self.login(
            email=self.config.admin_user_email,
            password=self.config.admin_user_password,
        )

    def logout(self) -> None:
        """Log out of Open WebUI."""
        # Navigate to settings and find logout option
        # This may need adjustment based on UI structure
        self.page.goto("/")
        # Click user menu and logout - adjust selectors as needed
        try:
            self.page.click('[data-testid="user-menu"]', timeout=5000)
            self.page.click('[data-testid="logout"]', timeout=5000)
        except Exception:
            # Fallback: clear cookies
            self.page.context.clear_cookies()

    def is_authenticated(self) -> bool:
        """Check if the current session is authenticated."""
        try:
            response = self.page.request.get("/api/v1/auths/")
            return response.ok
        except Exception:
            return False


@pytest.fixture(scope="function")
def auth_helper(page: Page, config: AppConfig) -> AuthHelper:
    """Provide authentication helper for tests."""
    return AuthHelper(page, config)


# ============================================================================
# Page Route Definitions
# ============================================================================

# Public pages (no authentication required)
PUBLIC_ROUTES = [
    ("/auth", "Authentication Page"),
    ("/error", "Error Page"),
]

# Pages requiring regular user authentication
USER_ROUTES = [
    ("/", "Home"),
    ("/playground", "Playground"),
    ("/playground/completions", "Completions Playground"),
    ("/workspace", "Workspace Home"),
    ("/workspace/models", "Models List"),
    ("/workspace/models/create", "Create Model"),
    ("/workspace/prompts", "Prompts List"),
    ("/workspace/prompts/create", "Create Prompt"),
    ("/workspace/tools", "Tools List"),
    ("/workspace/tools/create", "Create Tool"),
    ("/workspace/knowledge", "Knowledge Base List"),
    ("/workspace/knowledge/create", "Create Knowledge"),
    ("/workspace/functions/create", "Create Function"),
    ("/notes", "Notes List"),
    ("/notes/new", "New Note"),
]

# Pages requiring admin authentication
ADMIN_ROUTES = [
    ("/admin", "Admin Dashboard"),
    ("/admin/analytics", "Analytics"),
    ("/admin/settings", "Admin Settings"),
    ("/admin/settings/general", "General Settings"),
    ("/admin/settings/users", "User Settings"),
    ("/admin/settings/connections", "Connection Settings"),
    ("/admin/settings/models", "Model Settings"),
    ("/admin/settings/interface", "Interface Settings"),
    ("/admin/settings/audio", "Audio Settings"),
    ("/admin/settings/images", "Image Settings"),
    ("/admin/settings/pipelines", "Pipeline Settings"),
    ("/admin/settings/documents", "Document Settings"),
    ("/admin/settings/web", "Web Settings"),
    ("/admin/settings/database", "Database Settings"),
    ("/admin/users", "User Management"),
    ("/admin/evaluations", "Evaluations"),
    ("/admin/functions", "Admin Functions"),
    ("/admin/functions/create", "Create Admin Function"),
]

# Dynamic routes that require specific IDs (tested separately)
DYNAMIC_ROUTES = [
    ("/c/{id}", "Chat Conversation"),
    ("/channels/{id}", "Channel View"),
    ("/notes/{id}", "Note View"),
    ("/workspace/models/edit", "Edit Model"),  # Requires query param
    ("/workspace/prompts/edit", "Edit Prompt"),  # Requires query param
    ("/workspace/tools/edit", "Edit Tool"),  # Requires query param
    ("/workspace/knowledge/{id}", "Knowledge Detail"),
    ("/s/{id}", "Shared Content"),
    ("/watch", "Watch Page"),  # May require specific setup
]


@pytest.fixture(scope="session")
def public_routes() -> list[tuple[str, str]]:
    """Return list of public routes (path, description)."""
    return PUBLIC_ROUTES


@pytest.fixture(scope="session")
def user_routes() -> list[tuple[str, str]]:
    """Return list of user-authenticated routes (path, description)."""
    return USER_ROUTES


@pytest.fixture(scope="session")
def admin_routes() -> list[tuple[str, str]]:
    """Return list of admin-authenticated routes (path, description)."""
    return ADMIN_ROUTES


# ============================================================================
# Skeptic verification layer
# ----------------------------------------------------------------------------
# Printed after any FAILING run. Regression guards in this suite can produce
# FALSE POSITIVES — a test may exercise a behavior through a shortcut that
# production never uses (e.g. calling a function directly while production
# routes through a wrapper that coerces/validates first), assert something
# already fixed/merged, or depend on stale source / an absent service. So a
# failure is a HYPOTHESIS, not a verdict. This prints the verification an agent
# (or human) must run before reporting any failure as a real bug.
# (Born from #25641: a direct-call test wrongly flagged a TypeError that the
# tool wrapper coerces away — the failure was unreachable in production.)
# ============================================================================

SKEPTIC_PROMPT = """\
These failures are HYPOTHESES, not verdicts. Each is a regression guard and may be a
FALSE POSITIVE. Before reporting ANY of them as a real bug, run the skeptic pass below.
Default to doubt: assume the issue is already handled until you prove otherwise.

A failure is NOT a real bug if any of these hold — check them:
  - Layer-handled: the test exercises the behavior through a shortcut production never
    uses (e.g. it calls a function directly, but production routes through a wrapper that
    coerces/validates/guards the input first). Trace the REAL call path and list every
    layer between the entrypoint and the asserted code (wrappers, middleware, schema /
    pydantic validation, decorators, coercion).
  - Already fixed: a recent commit addresses it (git log / blame / grep the touched code).
  - Test artifact: direct-call bypass, cross-test state pollution, or a missing
    service / instance / env (not a code bug).
  - Stale assumption: the source moved or was renamed and the test's premise no longer holds.

For EACH failure, produce a verdict WITH evidence:
  real            -> reproduced THROUGH the real production path  (file:line of the repro)
  already-handled -> the layer or commit that handles it          (file:line / commit sha)
  test-artifact   -> why the test's path is unreachable / what service or env it needs

Report ONLY the 'real' survivors as bugs; annotate the rest with their evidence.
If you cannot reproduce a failure through the real production path, it is NOT real."""


# failures raised before any assertion when upstream renamed, moved or re-signed a target
DRIFT_SIGNATURES = (
    (ModuleNotFoundError, "No module named"),
    (ImportError, "cannot import name"),
    (AttributeError, "module '"),
    (AttributeError, "type object '"),
    (TypeError, "unexpected keyword argument"),
    (TypeError, "required positional argument"),
    (TypeError, "positional arguments but"),
)


def _is_drift(excinfo) -> bool:
    message = str(excinfo.value)
    # a circular import is a real regression, not a rename
    if "partially initialized module" in message:
        return False
    return any(
        excinfo.errisinstance(kind) and marker in message for kind, marker in DRIFT_SIGNATURES
    )


# the tests that only run where the full Open Terminal image is, by the fixture they ask for
FULL_TERMINAL_FIXTURES = {"full_open_terminal", "full_terminal_image"}


def _is_terminal_test(path: Path) -> bool:
    return "terminals" in path.parts[:-1] or "terminal" in path.name or "tether" in path.name


def pytest_configure(config) -> None:
    if os.getenv("PYTEST_XDIST_WORKER") or config.option.collectonly:
        return
    if not getattr(config.option, "numprocesses", None):
        return
    from harness import preload
    from harness.instance import BOOT_IMPORT, BOOT_SERVE, ISOLATED_ENV, resolve_backend

    backend = resolve_backend()
    if backend is not None:
        preload.start_shared(backend, BOOT_IMPORT, BOOT_SERVE, ISOLATED_ENV)


def pytest_unconfigure(config) -> None:
    if os.getenv("PYTEST_XDIST_WORKER"):
        return
    from harness import preload

    preload.stop_shared()


def pytest_collection_modifyitems(config, items) -> None:
    # `-m terminal` is every test of a terminal module, with no marker in the files themselves
    for item in items:
        if _is_terminal_test(item.path.relative_to(config.rootpath)):
            item.add_marker(pytest.mark.terminal)
        if FULL_TERMINAL_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.full_terminal)


def pytest_collection_finish(session) -> None:
    slow_machine.limit_to_browser_runs(session.items)


def pytest_runtest_setup(item) -> None:
    plain_http.follow(item)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed and call.excinfo is not None and _is_drift(call.excinfo):
        report.user_properties.append(("drift", call.excinfo.exconly()))


def _drift_reports(reports) -> list:
    # collection errors carry no user_properties
    return [
        report for report in reports if dict(getattr(report, "user_properties", [])).get("drift")
    ]


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Append the skeptic-verification instruction whenever tests fail."""
    tr = terminalreporter
    total = coverage_run.report()
    if total is not None:
        tr.write_sep("-", f"backend coverage {total:.1f}%, report in {coverage_run.REPORT_DIR}")
    failed = tr.stats.get("failed", [])
    errored = tr.stats.get("error", [])

    drifted = _drift_reports(failed + errored)
    if drifted:
        tr.write_sep("=", "LIKELY UPSTREAM DRIFT (still failures, retarget these)", yellow=True)
        for report in drifted:
            tr.write_line(f"  {report.nodeid}: {dict(report.user_properties)['drift']}")

    if not failed:
        if errored:
            tr.write_sep("-", "skeptic note", yellow=True)
            tr.write_line(
                f"{len(errored)} setup error(s) and no failures. A scratch instance that did not "
                "boot shows its log above: an import error or a failed migration there is a real "
                "regression; a missing browser is the environment."
            )
        return

    tr.write_sep("=", "SKEPTIC VERIFICATION REQUIRED", red=True, bold=True)
    for line in SKEPTIC_PROMPT.splitlines():
        tr.write_line(line)
    tr.write_line("")
    tr.write_line("Verify each before reporting it as a bug:")
    for rep in failed:
        tr.write_line(f"  [ ] {rep.nodeid}")
    if errored:
        tr.write_line(
            f"  (+ {len(errored)} setup error(s): read the boot log before blaming the setup.)"
        )
    tr.write_sep("=", "trace the real path; default to doubt", red=True, bold=True)
