"""Journey: Settings > Usage counts the account's own chats, and Settings > About shows the version.

A fresh account's Usage tab says there is no usage yet. After one chat it counts that chat, its
token totals, one message each way and the model it went to, while a second account still has none.
Download image fetches that year's usage for the account and downloads a rendered PNG summary
image. The About tab shows the release, and See what's new opens the release notes with an entry
for the newest release in the changelog. Dev raises the version before its notes are written (as
a6b1c0b35 did for 0.12.0), so the running release may have no entry yet.

Discriminates: passes on dev 176d31d1d; in a frontend copy, the Usage tab treating every
account as having no usage turns the usage test red, and the About tab showing no release turns
the about test red. On dev c4588285f, skipping the yearly usage fetch or returning a blank canvas
from UsageExportCard turns the usage export assertions red.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from PIL import Image
from playwright.sync_api import Locator, Page, expect

from harness import slow_machine
from harness import upstream as reply
from harness.upstream import MOCK_MODEL_ID
from utils.chat_ui import expect_reply, send

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

RELEASE = re.compile(r"v\d+\.\d+\.\d+")
NO_USAGE = "No usage data found"
# a cold app load opening the dialog takes over 5s at the throttled CPU, with nothing racing it
SETTINGS_OPEN_TIMEOUT_MS = slow_machine.scaled(5_000)


def _open_tab(page: Page, tab_name: str) -> Locator:
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("tab", name=tab_name, exact=True, selected=True)).to_be_visible(
        timeout=SETTINGS_OPEN_TIMEOUT_MS
    )
    return settings


def settings_tab(page: Page, tab_id: str, tab_name: str) -> Locator:
    page.goto(f"/?settings={tab_id}")
    return _open_tab(page, tab_name)


def usage_row(tab: Locator, label: str) -> Locator:
    return tab.get_by_text(label, exact=True).locator("xpath=..")


def test_usage_counts_the_accounts_own_chat(page_for, make_user, upstream):
    page = page_for(make_user(), path="/?settings=usage")
    expect(_open_tab(page, "Usage").get_by_text(NO_USAGE)).to_be_visible()

    question = "How many gulls are on the rock?"
    upstream.queue(
        reply.text(
            "Seven gulls.",
            usage={"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            match=reply.answering(question),
        )
    )
    page.goto("/")
    send(page, question)
    expect_reply(page, "Seven gulls.")

    usage = settings_tab(page, "usage", "Usage")
    expect(usage_row(usage, "Lifetime tokens")).to_have_text(re.compile(r"^165\s*Lifetime tokens$"))
    expect(usage_row(usage, "Peak tokens")).to_have_text(re.compile(r"^165\s*Peak tokens$"))
    expect(usage_row(usage, "Current streak")).to_have_text(re.compile(r"^1\s*Current streak$"))
    expect(usage_row(usage, "Longest streak")).to_have_text(re.compile(r"^1\s*Longest streak$"))
    expect(usage_row(usage, "Total chats")).to_have_text(re.compile(r"^Total chats\s*1$"))
    expect(usage_row(usage, "User messages")).to_have_text(re.compile(r"^User messages\s*1 ·"))
    expect(usage_row(usage, "Assistant messages")).to_have_text(
        re.compile(r"^Assistant messages\s*1 ·")
    )
    expect(usage.get_by_text(MOCK_MODEL_ID, exact=True).first).to_be_visible()
    expect(usage.get_by_text(NO_USAGE)).to_have_count(0)

    year = usage.get_by_label("Year", exact=True).input_value()
    assert re.fullmatch(r"\d{4}", year), f"unexpected export year: {year!r}"
    with (
        page.expect_response(
            lambda response: "/api/v1/users/usage" in response.url and "start_date=" in response.url
        ) as export_api,
        page.expect_download() as download_info,
    ):
        usage.get_by_role("button", name="Download image", exact=True).click()
    assert export_api.value.status == 200
    export_payload = export_api.value.json()
    assert export_payload["totals"]["messages"] == 2, export_payload["totals"]
    assert export_payload["totals"]["period_chats"] == 1, export_payload["totals"]
    assert export_payload["totals"]["lifetime_tokens"] == 165, export_payload["totals"]
    assert any(entry["model_id"] == MOCK_MODEL_ID for entry in export_payload["top_models"]), (
        export_payload["top_models"]
    )
    expect(page.get_by_text("Failed to export image")).to_have_count(0)

    download = download_info.value
    assert download.suggested_filename == f"usage-{year}.png"
    downloaded_path = download.path()
    assert downloaded_path is not None, "usage export download did not produce a file"
    png_bytes = Path(downloaded_path).read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "exported file is not a valid PNG"
    with Image.open(io.BytesIO(png_bytes)) as image:
        assert image.format == "PNG"
        assert image.size == (2160, 2160), f"unexpected usage card dimensions: {image.size}"
        rgb = image.convert("RGB")
        # a rendered card draws dark text, heatmap squares and emblem ink on a white sheet
        extrema = rgb.getextrema()
        assert any(low < 60 for low, _ in extrema), (
            f"exported usage image appears blank: channel extrema {extrema}"
        )

    other = page_for(make_user(), path="/?settings=usage")
    expect(_open_tab(other, "Usage").get_by_text(NO_USAGE)).to_be_visible()


def test_about_shows_the_release_and_its_notes(page_for, make_user):
    account = make_user()
    with account.client() as client:
        changelog = client.get("/api/changelog")
        changelog.raise_for_status()
        newest = next(iter(changelog.json()))
    page = page_for(account, path="/?settings=about")
    about = _open_tab(page, "About")
    expect(about.get_by_text(RELEASE).first).to_be_visible()

    about.get_by_role("button", name="See what's new").click()

    notes = page.get_by_role("dialog").filter(has_text="What's New in")
    expect(notes).to_be_visible()
    expect(notes.get_by_role("heading", name=f"v{newest}", exact=True)).to_be_visible()
