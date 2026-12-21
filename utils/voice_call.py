"""Starting a voice call on the chat page and reading what the floating call window shows."""

from __future__ import annotations

import time

from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from harness.audio_engine import AudioEngine
from utils.chat_ui import chat_input

TURN_TIMEOUT_MS = 20_000


def call_panel(page: Page) -> Locator:
    """The floating Voice call window."""
    return page.get_by_role("region", name="Voice call")


def end_call_button(page: Page) -> Locator:
    return call_panel(page).get_by_role("button", name="End call")


def start_call(page: Page) -> None:
    expect(chat_input(page)).to_be_visible()
    # a call started before the model list is in is dropped once the list arrives
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    page.get_by_role("button", name="Voice mode").click()
    expect(end_call_button(page)).to_be_visible()


def minimize_call(page: Page) -> None:
    call_panel(page).get_by_role("button", name="Minimize").click()
    expect(call_panel(page).get_by_role("button", name="Expand")).to_be_visible()


def expand_call(page: Page) -> None:
    call_panel(page).get_by_role("button", name="Expand").click()
    expect(call_panel(page).get_by_role("button", name="Minimize")).to_be_visible()


def call_status(page: Page, status: str) -> Locator:
    return call_panel(page).get_by_text(status, exact=True)


def wait_for_transcriptions(engine: AudioEngine, count: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while len(engine.transcription_requests()) < count:
        if time.monotonic() > deadline:
            raise AssertionError(
                f"expected {count} recordings to be transcribed, got "
                f"{len(engine.transcription_requests())}"
            )
        time.sleep(0.1)


# a screen wake lock that counts what the page asks of it
RECORD_WAKE_LOCKS = """() => {
    window.wakeLocks = { requested: 0, released: 0 };
    const wakeLock = {
        request: async (type) => {
            window.wakeLocks.requested += 1;
            const sentinel = new EventTarget();
            sentinel.type = type;
            sentinel.released = false;
            sentinel.release = async () => {
                if (sentinel.released) return;
                sentinel.released = true;
                window.wakeLocks.released += 1;
            };
            return sentinel;
        }
    };
    Object.defineProperty(Navigator.prototype, 'wakeLock', {
        configurable: true,
        get: () => wakeLock
    });
}"""


def record_wake_locks(page: Page) -> None:
    """Count the page's screen wake lock requests and releases, from a reload on."""
    page.add_init_script(f"({RECORD_WAKE_LOCKS})()")
    page.reload()


def expect_screen_kept_on(page: Page, kept_on: bool) -> None:
    """Wait until the page holds a screen wake lock (`kept_on`) or holds none, having asked once."""
    held = 1 if kept_on else 0
    page.wait_for_function(
        f"() => window.wakeLocks.requested > 0 && "
        f"window.wakeLocks.requested - window.wakeLocks.released === {held}",
        timeout=TURN_TIMEOUT_MS,
    )
