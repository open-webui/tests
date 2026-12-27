"""Finding an icon-only button the way a person does: by the tooltip it shows."""

from __future__ import annotations

import itertools
import time

from playwright.sync_api import Locator

# as long as an `expect` waits for a button to show
TOOLTIP_WAIT_SECONDS = 5.0
MATCH_ATTR = "data-tooltip-match"
_MATCH_TOKENS = itertools.count(1)


# wake lazy Tooltip wrappers; skip elements themselves when include_self=False to avoid hover cards
WAKE_TOOLTIPS = """async (elements, includeSelf) => {
    for (const element of elements) {
        const targets = includeSelf ? [element, element.parentElement] : [element.parentElement];
        for (const target of targets) {
            target?.dispatchEvent(new Event('pointerenter'));
        }
    }
    await new Promise((resolve) => setTimeout(resolve));
}"""

WAKE_AND_MATCH_TOOLTIP = """async (buttons, [tooltip, attr, token]) => {
    for (const button of buttons) {
        button.parentElement?.dispatchEvent(new Event('pointerenter'));
    }
    await new Promise((resolve) => setTimeout(resolve));
    const match = buttons.find(
        (button) => button.parentElement?._tippy?.props.content === tooltip
    );
    if (!match) return null;
    let id = match.getAttribute(attr);
    if (!id) {
        id = token;
        match.setAttribute(attr, id);
    }
    return id;
}"""


def wake_tooltips(elements: Locator, *, include_self: bool = True) -> None:
    """Set up the tooltips of `elements` (or only their parent wrappers) so `_tippy` can be read."""
    elements.evaluate_all(WAKE_TOOLTIPS, include_self)


def tooltip_button(scope: Locator, tooltip: str, role: str = "button") -> Locator:
    """The button (or other `role`) in `scope` whose tooltip reads `tooltip`; hover first when it
    shows on hover. Waits for the button, as a control the page draws once a list loads (the
    machine menu) can come after the chat input."""
    buttons = scope.get_by_role(role)
    token = f"m{next(_MATCH_TOKENS)}"
    deadline = time.monotonic() + TOOLTIP_WAIT_SECONDS
    while True:
        matched = buttons.evaluate_all(WAKE_AND_MATCH_TOOLTIP, [tooltip, MATCH_ATTR, token])
        if matched is not None or time.monotonic() > deadline:
            break
        scope.page.wait_for_timeout(40)
    assert matched is not None, f"no button shows the tooltip {tooltip!r}"
    # pin the matched element so buttons mounting or unmounting before it cannot shift nth()
    return buttons.and_(scope.locator(f'[{MATCH_ATTR}="{matched}"]'))
