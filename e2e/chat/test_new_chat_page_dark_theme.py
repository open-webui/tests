"""Regression: in the dark theme the new chat page showed rings around the message box.

open-webui#35470, fix PR #35475 (f28453104). A faint blurred glow sat behind the message box of
the new chat page. In the dark theme it had the page's own colour, yet the browser drew it as
flat steps a shade darker than the page, so a person saw rings, one inside the other, around the
box. The glow is now off in the dark theme. The test reads the screenshot beside the box, past the
box's own shadow, and wants the page colour there and nothing else.

Discriminates: passes on dev f28453104, fails on its parent 344491461 (the stretch beside the box
steps between two shades of grey).
"""

from __future__ import annotations

import io
import re

import pytest
from playwright.sync_api import expect

from utils.chat_ui import chat_input

Image = pytest.importorskip("PIL.Image")

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]

DARK = re.compile(r"(^|\s)dark(\s|$)")
# the box's frame and its own shadow reach about 32 px past the text field, the glow some 120 px
NEAR, FAR = 40, 125
# well clear of the glow, still on the empty page beside the box
PAGE_SAMPLE = 300


def _strip(shot, top: int, bottom: int, start: int, end: int) -> set[tuple]:
    return {shot.getpixel((x, y)) for y in range(top, bottom) for x in range(start, end)}


def test_the_new_chat_page_in_the_dark_theme_has_no_rings_around_the_message_box(
    page_for, make_user
):
    """open-webui#35470: the glow behind the box was drawn as bands a shade off the page."""
    page = page_for(make_user())
    page.evaluate("localStorage.theme = 'dark'")
    page.reload()
    box = chat_input(page)
    expect(box).to_be_visible()
    expect(page.locator("html")).to_have_class(DARK)
    field = box.bounding_box()
    assert field, "the message box has no place on the page"

    shot = Image.open(io.BytesIO(page.screenshot(animations="disabled"))).convert("RGB")

    left, right = int(field["x"]), int(field["x"] + field["width"])
    top, bottom = int(field["y"]), int(field["y"] + field["height"])
    assert left - PAGE_SAMPLE >= 0, f"the message box starts {left} px from the page's edge"
    page_colour = shot.getpixel((left - PAGE_SAMPLE, top))
    beside = _strip(shot, top, bottom, left - FAR, left - NEAR) | _strip(
        shot, top, bottom, right + NEAR, right + FAR
    )

    assert beside == {page_colour}, (
        f"beside the message box the dark page shows {sorted(beside)} where the page is "
        f"{page_colour}: the box is ringed by bands of another shade"
    )
