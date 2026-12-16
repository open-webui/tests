"""Journey: the Library, the one page that holds Notes, Canvas and Artifacts.

The sidebar's Library pin and the user menu's Library entry open the Library on its Notes. A row
of section links above the list names each enabled section with how many the account has there
("Notes 2", "Canvas 1", "Artifacts 1"), the shown one marked as the current page, and each section
lists the account's items (opening a canvas is e2e/canvases/test_canvases.py's, opening an
artifact is e2e/artifacts/test_artifacts.py's). The old addresses lead there: /notes to the notes
list, search and all, /canvases to the canvas list and /artifacts to the artifacts list. Library
is offered while any of Notes, Canvas or Artifacts is on: with Notes and Artifacts off it holds
Canvas alone and its other section addresses go home; with only Artifacts on it holds Artifacts
alone and opens straight there; with all three off neither the user menu nor the sidebar offers
it, and its address is refused like any page the account may not open. Picked again while open in
a tab, Library selects that tab as it was left, as Workspace does.

Discriminates: on dev 5168c0b61, the 6 journey tests pass (including the "picked again" test fixed
in Tabs.svelte) and `test_library_tab_keeps_the_library_label_across_sections` fails
(open-webui/open-webui#36447: the opened Library tab is labelled "Notes" instead of "Library", and
switches to "Canvas" or "Artifacts" as sections change). In a backend copy whose /api/config forces
enable_artifacts to True, both the Canvas-alone test (Artifacts section still offered) and the
all-three-off test (Library still offered in the sidebar) fail. Earlier frontend mutations on
035630ec0 also proved /notes query retention and Library section counts.
"""

from __future__ import annotations

import re
import uuid
from urllib.parse import quote

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import Actor
from harness.artifacts import create_artifact, switch_artifacts
from harness.canvases import create_canvas, switch_canvas
from harness.chat_history import seed_chat
from harness.workspace_search import create_note
from utils.chat_ui import chat_input, expect_reply
from utils.notes_page import note_row, note_rows
from utils.page_tabs import expect_no_permission
from utils.user_menu import settings_item, user_menu_trigger

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

LIBRARY_NOTES = "/library/notes"
LIBRARY_CANVASES = "/library/canvases"
LIBRARY_ARTIFACTS = "/library/artifacts"


def _unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:8]}"


def _visible_totals(account: Actor) -> tuple[int, int, int]:
    """How many notes, canvases and artifacts the account can open."""
    with account.client() as client:
        notes = client.get("/api/v1/notes/search", params={"page": 1})
        canvases = client.get("/api/v1/canvases/search", params={"page": 1})
        artifacts = client.get("/api/v1/artifacts/search", params={"page": 1})
    assert notes.status_code == 200, notes.text
    assert canvases.status_code == 200, canvases.text
    assert artifacts.status_code == 200, artifacts.text
    return notes.json()["total"], canvases.json()["total"], artifacts.json()["total"]


def _url_path(path: str) -> re.Pattern:
    """The address is `path` (and a query, when given one) and nothing around it."""
    return re.compile(rf"^[a-z]+://[^/]+{re.escape(path)}$")


def _section(page: Page, name: str) -> Locator:
    """The Library's section link `name`, which reads the section's count after its name."""
    return page.get_by_role("link", name=re.compile(rf"^{name} \d+$"))


def _library_entry(page: Page) -> Locator:
    """The user menu's Library entry, once the menu shows its Settings entry."""
    expect(chat_input(page)).to_be_visible()
    user_menu_trigger(page).click()
    expect(settings_item(page)).to_be_visible()
    return page.get_by_role("menu").get_by_role("menuitem", name="Library", exact=True)


def _sidebar_library(page: Page) -> Locator:
    return page.get_by_role("link", name="Library", exact=True)


@pytest.fixture
def library_sections_on(admin, preserve) -> None:
    preserve("admin_config")
    switch_canvas(admin, True, ENABLE_NOTES=True, ENABLE_ARTIFACTS=True)


@pytest.fixture
def librarian(make_user, library_sections_on) -> tuple[Actor, list[str], str, str]:
    """A fresh account with two notes, a canvas and an artifact."""
    account = make_user()
    titles = [_unique("Tide table"), _unique("Harbour fees")]
    with account.client() as client:
        for title in titles:
            create_note(client, title, f"{title} in full.")
    canvas = _unique("Quay plan")
    create_canvas(account, canvas)
    artifact = _unique("Berth schedule")
    create_artifact(account, artifact)
    return account, titles, canvas, artifact


def test_the_library_opens_on_notes_with_each_sections_count_and_lists_canvas_and_artifacts(
    page_for, librarian
):
    account, note_titles, canvas_title, artifact_title = librarian
    note_total, canvas_total, artifact_total = _visible_totals(account)
    assert note_total >= 2 and canvas_total >= 1 and artifact_total >= 1, (
        note_total,
        canvas_total,
        artifact_total,
    )
    page = page_for(account)

    _sidebar_library(page).click()

    expect(page).to_have_url(_url_path(LIBRARY_NOTES))
    notes = _section(page, "Notes")
    canvases = _section(page, "Canvas")
    artifacts = _section(page, "Artifacts")
    expect(notes, "the Notes section does not read the account's count").to_have_accessible_name(
        f"Notes {note_total}"
    )
    expect(
        canvases, "the Canvas section does not read the account's count"
    ).to_have_accessible_name(f"Canvas {canvas_total}")
    expect(
        artifacts, "the Artifacts section does not read the account's count"
    ).to_have_accessible_name(f"Artifacts {artifact_total}")
    expect(notes).to_have_attribute("aria-current", "page")
    expect(canvases).not_to_have_attribute("aria-current", "page")
    expect(artifacts).not_to_have_attribute("aria-current", "page")
    for title in note_titles:
        expect(note_row(page, title), f"the note {title!r} is not listed").to_have_count(1)

    canvases.click()

    expect(page).to_have_url(_url_path(LIBRARY_CANVASES))
    expect(canvases).to_have_attribute("aria-current", "page")
    expect(notes).not_to_have_attribute("aria-current", "page")
    expect(artifacts).not_to_have_attribute("aria-current", "page")
    canvas = page.get_by_role("link", name=canvas_title, exact=True)
    expect(canvas, "the Canvas section does not list the account's canvas").to_be_visible()
    expect(note_row(page, note_titles[0])).to_have_count(0)

    artifacts.click()

    expect(page).to_have_url(_url_path(LIBRARY_ARTIFACTS))
    expect(artifacts).to_have_attribute("aria-current", "page")
    expect(notes).not_to_have_attribute("aria-current", "page")
    expect(canvases).not_to_have_attribute("aria-current", "page")
    artifact = page.get_by_role("link", name=artifact_title, exact=True)
    expect(artifact, "the Artifacts section does not list the account's artifact").to_be_visible()
    expect(canvas).to_have_count(0)


def test_the_old_notes_canvas_and_artifacts_addresses_open_their_library_section(
    page_for, librarian
):
    account, (found, other), canvas_title, artifact_title = librarian
    search = f"?query={quote(found)}"

    page = page_for(account, path=f"/notes{search}")

    expect(page).to_have_url(_url_path(f"{LIBRARY_NOTES}{search}"))
    expect(page.get_by_role("textbox", name="Search Notes")).to_have_value(found)
    expect(note_rows(page), "the notes list lost the search /notes had").to_have_count(1)
    expect(note_row(page, found)).to_have_count(1)
    expect(note_row(page, other)).to_have_count(0)
    expect(_section(page, "Notes")).to_have_attribute("aria-current", "page")

    page.goto("/canvases")

    expect(page).to_have_url(_url_path(LIBRARY_CANVASES))
    expect(_section(page, "Canvas")).to_have_attribute("aria-current", "page")
    expect(page.get_by_role("link", name=canvas_title, exact=True)).to_be_visible()

    page.goto("/artifacts")

    expect(page).to_have_url(_url_path(LIBRARY_ARTIFACTS))
    expect(_section(page, "Artifacts")).to_have_attribute("aria-current", "page")
    expect(page.get_by_role("link", name=artifact_title, exact=True)).to_be_visible()


def test_with_notes_and_artifacts_off_the_library_holds_canvas_alone(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    switch_canvas(admin, True, ENABLE_NOTES=False, ENABLE_ARTIFACTS=False)
    account = make_user()
    canvas_title = _unique("Slipway sketch")
    create_canvas(account, canvas_title)
    page = page_for(account)

    expect(_sidebar_library(page), "Canvas on, yet the sidebar has no Library").to_be_visible()
    entry = _library_entry(page)
    expect(entry, "Canvas on, yet the user menu offers no Library").to_be_visible()
    entry.click()

    expect(page).to_have_url(_url_path(LIBRARY_CANVASES))
    expect(page.get_by_role("link", name=canvas_title, exact=True)).to_be_visible()
    expect(_section(page, "Canvas")).to_have_attribute("aria-current", "page")
    expect(_section(page, "Notes"), "Notes is off, yet the Library offers it").to_have_count(0)
    expect(
        _section(page, "Artifacts"), "Artifacts is off, yet the Library offers it"
    ).to_have_count(0)

    page.goto(LIBRARY_NOTES)

    expect(page, "the notes address of the Library opened with Notes off").to_have_url(
        _url_path("/")
    )
    expect(chat_input(page)).to_be_visible()

    page.goto(LIBRARY_ARTIFACTS)

    expect(page, "the artifacts address of the Library opened with Artifacts off").to_have_url(
        _url_path("/")
    )
    expect(chat_input(page)).to_be_visible()


def test_with_only_artifacts_on_the_library_holds_artifacts_alone(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    switch_artifacts(admin, True, ENABLE_NOTES=False, ENABLE_CANVAS=False)
    account = make_user()
    artifact_title = _unique("Signal log")
    create_artifact(account, artifact_title)
    page = page_for(account)

    expect(_sidebar_library(page), "Artifacts on, yet the sidebar has no Library").to_be_visible()
    entry = _library_entry(page)
    expect(entry, "Artifacts on, yet the user menu offers no Library").to_be_visible()
    entry.click()

    expect(page).to_have_url(_url_path(LIBRARY_ARTIFACTS))
    expect(page.get_by_role("link", name=artifact_title, exact=True)).to_be_visible()
    expect(_section(page, "Artifacts")).to_have_attribute("aria-current", "page")
    expect(_section(page, "Notes"), "Notes is off, yet the Library offers it").to_have_count(0)
    expect(_section(page, "Canvas"), "Canvas is off, yet the Library offers it").to_have_count(0)

    page.goto(LIBRARY_CANVASES)

    expect(page, "the canvas address of the Library opened with Canvas off").to_have_url(
        _url_path("/")
    )
    expect(chat_input(page)).to_be_visible()


def test_with_notes_canvas_and_artifacts_off_no_library_is_offered(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    switch_canvas(admin, False, ENABLE_NOTES=False, ENABLE_ARTIFACTS=False, ENABLE_CALENDAR=True)
    account = make_user()
    with account.client() as client:
        pinned = client.post(
            "/api/v1/users/user/settings/update",
            json={"ui": {"pinnedMenuItems": ["library", "calendar"]}},
        )
    assert pinned.status_code == 200, pinned.text
    page = page_for(account)

    # the Calendar pin beside it shows the pinned entries have loaded
    expect(page.get_by_role("link", name="Calendar", exact=True)).to_be_visible()
    expect(_sidebar_library(page), "the sidebar offers Library with all three off").to_have_count(0)
    expect(_library_entry(page), "the user menu offers Library with all three off").to_have_count(0)

    page.goto("/library")

    expect_no_permission(page, "/library")
    expect(_section(page, "Notes")).to_have_count(0)
    expect(_section(page, "Canvas")).to_have_count(0)
    expect(_section(page, "Artifacts")).to_have_count(0)


def test_library_picked_again_selects_its_tab_on_the_section_it_was_left_on(page_for, librarian):
    """open-webui/open-webui#36397: Library picked again moved its tab from Canvas to Notes."""
    account, _, canvas_title, _ = librarian
    chat_title = _unique("Ferry times")
    with account.client() as client:
        chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": "When is the last ferry?"},
                {"role": "assistant", "content": "The last ferry leaves at nine."},
            ],
        )
        renamed = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"title": chat_title}})
    assert renamed.status_code == 200, renamed.text
    page = page_for(account, path=f"/c/{chat_id}")
    expect_reply(page, "The last ferry leaves at nine.")
    tabs = page.get_by_role("tablist", name="Tabs").first

    _sidebar_library(page).click()
    expect(_section(page, "Notes")).to_have_attribute("aria-current", "page")
    _section(page, "Canvas").click()
    expect(_section(page, "Canvas")).to_have_attribute("aria-current", "page")
    expect(page.get_by_role("link", name=canvas_title, exact=True)).to_be_visible()
    tabs.get_by_role("tab", name=chat_title, exact=True).click()
    expect(tabs.get_by_role("tab", name=chat_title, exact=True)).to_have_attribute(
        "aria-selected", "true"
    )

    _sidebar_library(page).click()

    expect(tabs.get_by_role("tab"), "Library opened a second tab").to_have_count(2)
    # the tab is selected at once; a move to another section would follow within this time
    page.wait_for_timeout(3000)
    expect(
        _section(page, "Canvas"), "Library picked again left the Canvas section it was on"
    ).to_have_attribute("aria-current", "page")
    expect(tabs.get_by_role("tab", name="Canvas", exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    expect(page.get_by_role("link", name=canvas_title, exact=True)).to_be_visible()


@pytest.mark.regression
def test_library_tab_keeps_the_library_label_across_sections(page_for, librarian):
    """open-webui/open-webui#36447: Library opened beside a chat takes its section's label."""
    account, note_titles, canvas_title, artifact_title = librarian
    chat_title = _unique("Berth notes")
    with account.client() as client:
        chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": "Which berth is free?"},
                {"role": "assistant", "content": "Berth three is clear."},
            ],
        )
        renamed = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"title": chat_title}})
    assert renamed.status_code == 200, renamed.text
    page = page_for(account, path=f"/c/{chat_id}")
    expect_reply(page, "Berth three is clear.")
    tabs = page.get_by_role("tablist", name="Tabs").first

    _sidebar_library(page).click()
    expect(tabs.get_by_role("tab"), "Library did not open as a second tab").to_have_count(2)
    expect(_section(page, "Notes")).to_have_attribute("aria-current", "page")
    expect(note_row(page, note_titles[0])).to_have_count(1)
    expect(
        tabs.get_by_role("tab", selected=True),
        "opening Library beside a chat did not label the tab Library (open-webui/open-webui#36447)",
    ).to_have_accessible_name("Library")

    _section(page, "Canvas").click()
    expect(_section(page, "Canvas")).to_have_attribute("aria-current", "page")
    expect(page.get_by_role("link", name=canvas_title, exact=True)).to_be_visible()
    expect(
        tabs.get_by_role("tab", selected=True),
        "switching to Canvas renamed the Library tab (open-webui/open-webui#36447)",
    ).to_have_accessible_name("Library")

    _section(page, "Artifacts").click()
    expect(_section(page, "Artifacts")).to_have_attribute("aria-current", "page")
    expect(page.get_by_role("link", name=artifact_title, exact=True)).to_be_visible()
    expect(
        tabs.get_by_role("tab", selected=True),
        "switching to Artifacts renamed the Library tab (open-webui/open-webui#36447)",
    ).to_have_accessible_name("Library")
