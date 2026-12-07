"""The hover toolbar of a channel message, found the way a person does: hover the message, then pick
the button the pointer can reach there by the tooltip it shows.

Since open-webui 08f197ad8 the toolbar floats in the page outside the message it acts on, so it is
found by where it shows (on the hovered message, reachable by the pointer), not inside the message.
"""

from __future__ import annotations

import time

from playwright.sync_api import Locator

from utils.tooltips import TOOLTIP_WAIT_SECONDS

# wake only reachable Tooltip wrappers after rAF, never avatar ProfilePreview buttons
REACHABLE_TOOLTIPS = """async (buttons, message) => {
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const box = message.getBoundingClientRect();
    const reachable = buttons.map((button) => {
        const rect = button.getBoundingClientRect();
        const hit = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
        return button.contains(hit) && rect.bottom > box.top && rect.top < box.bottom;
    });
    for (let index = 0; index < buttons.length; index++) {
        if (reachable[index]) {
            buttons[index].parentElement?.dispatchEvent(new Event('pointerenter'));
        }
    }
    await new Promise((resolve) => setTimeout(resolve));
    return buttons.map((button, index) =>
        reachable[index] ? (button.parentElement?._tippy?.props.content ?? null) : null
    );
}"""


def message_tooltips(message: Locator) -> list[str | None]:
    """Each page button's tooltip, or None where a person cannot reach it on the hovered message."""
    message.hover()
    buttons = message.page.get_by_role("button")
    return buttons.evaluate_all(REACHABLE_TOOLTIPS, message.element_handle())


def message_action(message: Locator, tooltip: str) -> Locator:
    """The button on the hovered `message` whose tooltip reads `tooltip`."""
    deadline = time.monotonic() + TOOLTIP_WAIT_SECONDS
    while True:
        tooltips = message_tooltips(message)
        if tooltip in tooltips or time.monotonic() > deadline:
            break
        message.page.wait_for_timeout(100)
    assert tooltip in tooltips, (
        f"hovering the message shows no button with the tooltip {tooltip!r}, "
        f"only {[shown for shown in tooltips if shown]}"
    )
    return message.page.get_by_role("button").nth(tooltips.index(tooltip))
