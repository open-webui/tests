"""Regression: the installed app looked wrong on the home screen and while it launched.

The new icons in open-webui 0.13.0 drew the logo on a rounded tile with a transparent margin, and
the apple-touch-icon got the same file. iOS keeps no transparency in home screen icons: it paints
transparent pixels black and rounds the square itself, so the margin showed as a black ring
(#34762). The fix ships a fully opaque square icon.

An installed app on Android opens on a splash screen in the manifest's background colour, with its
status bar in the manifest's theme colour. The manifest named a blue-grey `#343541` and no theme
colour, so the launch flashed a colour the app never shows before the dark page (#171717)
appeared (open-webui/open-webui#35410). The fix names the page's own dark background in both.

The tests read the page the way the browser does: the served page when the instance has a built
frontend, else the page template it is built from. The icon test follows the apple-touch-icon
link to the file the instance serves; the colour test compares the manifest with the page's
theme-color.

Discriminates: the icon test passes on fix/ios-pwa-icon-34762 661ded33e, fails on dev d3e87f8b1
(13121 of 32400 pixels are transparent). The colour test passes on fix/manifest-launch-colour
20007c707, fails on dev b1c40acbb (background `#343541`, no theme colour).
"""

from __future__ import annotations

import io
import re

import pytest
from PIL import Image

from harness.instance import resolve_backend

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

APPLE_TOUCH_ICON_LINK = re.compile(r"<link\b[^>]*\brel=\"apple-touch-icon\"[^>]*>", re.S)
THEME_COLOR_META = re.compile(r"<meta\b[^>]*\bname=\"theme-color\"[^>]*>", re.S)


def _app_page(instance) -> str:
    """The HTML of the page the browser loads, or the template it is built from."""
    if not instance.serves_frontend:
        return (resolve_backend().parent / "src" / "app.html").read_text()
    with instance.client() as client:
        page = client.get("/")
    assert page.status_code == 200, f"the app page answered HTTP {page.status_code}"
    return page.text


def _advertised_icon(instance) -> tuple[str, str]:
    """The apple-touch-icon link's href and sizes from the page Safari loads."""
    link = APPLE_TOUCH_ICON_LINK.search(_app_page(instance))
    assert link, "the app page names no apple-touch-icon, so iOS falls back to a screenshot"
    href = re.search(r"\bhref=\"([^\"]+)\"", link.group(0)).group(1)
    sizes = re.search(r"\bsizes=\"([^\"]+)\"", link.group(0))
    return href, sizes.group(1) if sizes else ""


def test_the_ios_home_screen_icon_has_no_transparent_pixels(instance):
    href, sizes = _advertised_icon(instance)
    with instance.client() as client:
        served = client.get(href)
    assert served.status_code == 200, f"{href}: HTTP {served.status_code}"

    icon = Image.open(io.BytesIO(served.content)).convert("RGBA")
    alpha = icon.getchannel("A")
    transparent = sum(alpha.histogram()[:255])

    assert icon.width == icon.height, f"{href} is {icon.size}, iOS expects a square"
    if sizes:
        assert f"{icon.width}x{icon.height}" == sizes, (
            f"{href} is {icon.size}, the link says {sizes}"
        )
    assert transparent == 0, (
        f"{transparent} of {icon.width * icon.height} pixels of {href} are transparent; iOS paints "
        "them black, so the home screen icon shows a black ring (#34762)"
    )


def test_the_installed_app_launches_in_the_page_dark_background(instance):
    """open-webui/open-webui#35410: the launch screen flashed a blue-grey the app never shows."""
    meta = THEME_COLOR_META.search(_app_page(instance))
    assert meta, "the app page names no theme-color"
    page_colour = re.search(r"\bcontent=\"([^\"]+)\"", meta.group(0)).group(1).lower()

    with instance.client() as client:
        served = client.get("/manifest.json")
    assert served.status_code == 200, f"/manifest.json: HTTP {served.status_code}"
    manifest = served.json()
    colours = {
        key: (manifest.get(key) or "").lower() for key in ("background_color", "theme_color")
    }

    assert colours == {"background_color": page_colour, "theme_color": page_colour}, (
        f"the installed app launches in {colours} while the page is {page_colour}, so its launch "
        "screen flashes a colour the app never shows (open-webui/open-webui#35410)"
    )
