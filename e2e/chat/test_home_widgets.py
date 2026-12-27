"""Journey: customizable Home widget grid and the /home redirect.

Visiting /home redirects to /. In Edit layout mode, removing Greeting and Activity hides both tiles
across reloads, puts them under Edit Home > Add widget, and Reset to Defaults restores them without
a confirmation dialog when no custom widget is added. Pinning an artifact with widget.html and
index.html through Edit Home > Add widget enters layout edit mode and renders widget.html live
inside the Home tile; after clicking Done, clicking an empty area opens the full artifact in its
own tab, removing it through tile options in Edit layout takes it off Home, re-pinning through the
artifact's Add to Home menu puts it back, and Reset to Defaults asks for confirmation before
removing pinned widgets while keeping the artifact itself. Turning ENABLE_ARTIFACTS off hides
pinned artifact widgets and artifact creation from Home without breaking Greeting, Composer,
Activity or built-in widgets.

Discriminates: passes on dev 73cc89edb (3/3). In a backend copy where
/api/v1/users/user/settings/update drops ui.homeWidgets before saving, both the built-in removal
test and the artifact-pinning test fail (homeWidgets stays empty). In a backend copy whose
/api/config forces enable_artifacts to True, the disabling-artifacts test fails (pinned artifact
widget stays on Home and Add widget still offers Ask a model for a new one when Artifacts is off).
"""

from __future__ import annotations

import re
import time
import uuid

import pytest
from playwright.sync_api import FrameLocator, Locator, Page, expect

from harness.actors import Actor
from harness.artifacts import create_artifact, get_artifact, switch_artifacts
from harness.chat_history import seed_chat
from utils.chat_ui import chat_input, chat_tab_bar
from utils.page_tabs import home_chat_tab, page_tab

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


def _unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:8]}"


def _url_path(path: str) -> re.Pattern:
    return re.compile(rf"^[a-z]+://[^/]+{re.escape(path)}$")


def _stored_home_widgets(actor: Actor) -> list[dict]:
    with actor.client() as client:
        response = client.get("/api/v1/users/user/settings")
    assert response.status_code == 200, response.text
    ui = (response.json() or {}).get("ui") or {}
    return ui.get("homeWidgets") or []


def _wait_until_home_widgets(actor: Actor, check, timeout: float = 10.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    widgets = _stored_home_widgets(actor)
    while not check(widgets) and time.monotonic() < deadline:
        time.sleep(0.15)
        widgets = _stored_home_widgets(actor)
    return widgets


def _seed_activity_chat(account: Actor, title: str) -> None:
    with account.client() as client:
        chat_id, _ = seed_chat(
            client,
            [
                {"role": "user", "content": "Log the tide."},
                {"role": "assistant", "content": "Logged."},
            ],
        )
        renamed = client.post(f"/api/v1/chats/{chat_id}", json={"chat": {"title": title}})
    assert renamed.status_code == 200, renamed.text


def _widgets_list(page: Page) -> Locator:
    return page.get_by_role("list", name="Widgets", exact=True)


def _artifact_frame(scope: Locator, title: str) -> FrameLocator:
    return scope.frame_locator(f'iframe[title="{title}"]').frame_locator(f'iframe[title="{title}"]')


def _reload_home(page: Page) -> None:
    page.reload()
    chat_input(page).wait_for(state="visible")


def _open_edit_home(page: Page) -> Locator:
    page.get_by_role("button", name="Edit Home", exact=True).click()
    menu = page.get_by_role("menu").filter(
        has=page.get_by_role("menuitem", name="Edit layout", exact=True)
    )
    expect(menu).to_be_visible()
    return menu


def _enter_edit_layout(page: Page) -> None:
    _open_edit_home(page).get_by_role("menuitem", name="Edit layout", exact=True).click()
    expect(page.get_by_role("button", name="Done", exact=True)).to_be_visible()


def _exit_edit_layout(page: Page) -> None:
    page.get_by_role("button", name="Done", exact=True).click()
    expect(page.get_by_role("button", name="Edit Home", exact=True)).to_be_visible()


def _open_add_widget(page: Page) -> tuple[Locator, Locator]:
    menu = _open_edit_home(page)
    menu.get_by_role("menuitem", name="Add widget", exact=True).click()
    sub_menu = page.get_by_role("dialog", name="Add widget", exact=True)
    expect(sub_menu.get_by_placeholder("Search widgets")).to_be_visible()
    return menu, sub_menu


def _remove_tile(page: Page, widgets: Locator, name: str) -> None:
    widgets.get_by_role("button", name=f"Options for {name}", exact=True).click()
    page.get_by_role("menu").last.get_by_role(
        "menuitem", name="Remove from Home", exact=True
    ).click()


@pytest.fixture
def artifacts_on(admin, preserve) -> None:
    preserve("admin_config")
    switch_artifacts(admin, True)


def test_home_redirect_and_built_in_widget_toggles_persist_and_reset_without_confirmation(
    page_for, make_user
):
    account = make_user(name="Ada Lovelace")
    activity_title = _unique("Harbour log")
    _seed_activity_chat(account, activity_title)

    page = page_for(account, path="/home")

    expect(page, "/home did not redirect to /").to_have_url(_url_path("/"))
    widgets = _widgets_list(page)
    greeting = widgets.get_by_role("heading", level=2)
    expect(greeting).to_contain_text("Ada")
    expect(widgets.get_by_text(activity_title, exact=True)).to_be_visible()
    expect(chat_input(page)).to_be_visible()

    menu = _open_edit_home(page)
    expect(menu.get_by_role("menuitem", name="Reset to Defaults", exact=True)).to_have_count(0)
    menu.get_by_role("menuitem", name="Edit layout", exact=True).click()
    expect(page.get_by_role("button", name="Done", exact=True)).to_be_visible()

    _remove_tile(page, widgets, "Greeting")
    expect(greeting).to_have_count(0)

    _remove_tile(page, widgets, "Activity")
    expect(widgets.get_by_text(activity_title, exact=True)).to_have_count(0)

    _exit_edit_layout(page)

    saved = _wait_until_home_widgets(
        account,
        lambda items: (
            any(w.get("id") == "greeting" and w.get("hidden") for w in items)
            and any(w.get("id") == "activity" and w.get("hidden") for w in items)
        ),
    )
    assert any(w.get("id") == "greeting" and w.get("hidden") for w in saved), saved
    assert any(w.get("id") == "activity" and w.get("hidden") for w in saved), saved

    _reload_home(page)
    widgets = _widgets_list(page)
    expect(widgets.get_by_role("heading", level=2)).to_have_count(0)
    expect(widgets.get_by_text(activity_title, exact=True)).to_have_count(0)

    # Hidden Home tiles appear under Add widget, and resetting them skips confirmation.
    menu, sub_menu = _open_add_widget(page)
    expect(sub_menu.get_by_role("menuitem", name="Greeting", exact=True)).to_be_visible()
    expect(sub_menu.get_by_role("menuitem", name="Activity", exact=True)).to_be_visible()
    menu.get_by_role("menuitem", name="Reset to Defaults", exact=True).click()

    expect(
        page.get_by_role("dialog", name="Reset Home?", exact=True),
        "resetting built-in toggles unexpectedly opened a confirmation dialog",
    ).to_have_count(0)
    reset_state = _wait_until_home_widgets(account, lambda items: items == [])
    assert reset_state == [], f"homeWidgets did not reset on the server: {reset_state}"
    expect(widgets.get_by_role("heading", level=2)).to_contain_text("Ada")
    expect(widgets.get_by_text(activity_title, exact=True)).to_be_visible()


def test_pinning_opening_removing_and_resetting_an_artifact_widget_on_home(
    page_for, make_user, artifacts_on
):
    account = make_user()
    tag = uuid.uuid4().hex[:6]
    title = f"Weather Tile {tag}"
    other_title = f"Other Widget {tag}"
    index_html = f"<!doctype html><html><body><h1>Full Artifact {tag}</h1></body></html>"
    widget_html = (
        f"<!doctype html><html><body>"
        f'<div id="tile" style="width:100%;height:100%">'
        f"<p>Compact Widget {tag}</p>"
        f'<button type="button" onclick="this.textContent=\'Tapped\'">Tap</button>'
        f"</div></body></html>"
    )
    artifact = create_artifact(
        account, title, {"index.html": index_html, "widget.html": widget_html}
    )
    create_artifact(
        account, other_title, {"index.html": "<!doctype html><html><body>Other</body></html>"}
    )
    artifact_id = artifact["id"]

    page = page_for(account, path="/")
    widgets = _widgets_list(page)

    # Pin via Edit Home -> Add widget search.
    _, sub_menu = _open_add_widget(page)
    search = sub_menu.get_by_placeholder("Search widgets")
    search.fill(title)
    target_item = sub_menu.get_by_role("menuitem", name=title, exact=True)
    expect(target_item).to_be_visible()
    expect(sub_menu.get_by_role("menuitem", name=other_title, exact=True)).to_have_count(0)
    target_item.click()

    # Adding a widget enters layout edit mode so tiles stay inert until Done is clicked.
    expect(page.get_by_role("button", name="Done", exact=True)).to_be_visible()
    saved = _wait_until_home_widgets(
        account, lambda items: any(w.get("id") == artifact_id for w in items)
    )
    assert any(w.get("id") == artifact_id for w in saved), saved
    _exit_edit_layout(page)

    widget_frame = _artifact_frame(widgets, title)
    expect(
        widget_frame.get_by_text(f"Compact Widget {tag}", exact=True),
        "Home did not render the artifact's widget.html",
    ).to_be_visible()
    expect(widget_frame.get_by_text(f"Full Artifact {tag}", exact=True)).to_have_count(0)

    # Clicking an empty non-interactive area of the widget opens the full artifact.
    widget_frame.locator("#tile").click(position={"x": 10, "y": 10})
    expect(page).to_have_url(_url_path(f"/artifacts/{artifact_id}"))
    expect(page.get_by_role("tab", name=title, exact=True)).to_have_attribute(
        "aria-selected", "true"
    )
    expect(
        _artifact_frame(page_tab(page, title), title).get_by_role(
            "heading", name=f"Full Artifact {tag}"
        ),
        "opening the widget did not render the full index.html page",
    ).to_be_visible()

    # Removing the widget via its Home tile options in Edit layout takes it off Home.
    home_chat_tab(page).click()
    expect(widgets.locator(f'iframe[title="{title}"]')).to_be_visible()
    _enter_edit_layout(page)
    _remove_tile(page, widgets, title)
    _exit_edit_layout(page)

    after_remove = _wait_until_home_widgets(
        account, lambda items: all(w.get("id") != artifact_id for w in items)
    )
    assert all(w.get("id") != artifact_id for w in after_remove), after_remove
    expect(widgets.locator(f'iframe[title="{title}"]')).to_have_count(0)

    # Re-pin from the artifact tab's Add to Home menu, then Reset Home with confirmation.
    page.get_by_role("tab", name=title, exact=True).click()
    tablist = chat_tab_bar(page).first
    tablist.get_by_role("button", name="More", exact=True).click()
    page.get_by_role("menu").last.get_by_role("menuitem", name="Add to Home", exact=True).click()
    repinned = _wait_until_home_widgets(
        account, lambda items: any(w.get("id") == artifact_id for w in items)
    )
    assert any(w.get("id") == artifact_id for w in repinned), repinned

    home_chat_tab(page).click()
    expect(
        _artifact_frame(widgets, title).get_by_text(f"Compact Widget {tag}", exact=True)
    ).to_be_visible()

    _open_edit_home(page).get_by_role("menuitem", name="Reset to Defaults", exact=True).click()
    confirm_dialog = page.get_by_role("dialog", name="Reset Home?", exact=True)
    expect(
        confirm_dialog,
        "resetting Home with a pinned artifact did not ask for confirmation",
    ).to_be_visible()
    confirm_dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(confirm_dialog).to_have_count(0)
    expect(widgets.locator(f'iframe[title="{title}"]')).to_be_visible()

    _open_edit_home(page).get_by_role("menuitem", name="Reset to Defaults", exact=True).click()
    expect(confirm_dialog).to_be_visible()
    confirm_dialog.get_by_role("button", name="Reset", exact=True).click()

    reset_state = _wait_until_home_widgets(account, lambda items: items == [])
    assert reset_state == [], reset_state
    expect(widgets.locator(f'iframe[title="{title}"]')).to_have_count(0)
    # Reset removes the widget from Home while keeping the artifact itself.
    assert get_artifact(account, artifact_id)["id"] == artifact_id


def test_disabling_artifacts_hides_pinned_widgets_without_breaking_home(
    page_for, admin, make_user, preserve
):
    preserve("admin_config")
    switch_artifacts(admin, True)
    account = make_user(name="Grace Hopper")
    tag = uuid.uuid4().hex[:6]
    activity_title = f"Shift notes {tag}"
    _seed_activity_chat(account, activity_title)
    title = f"Pinned Gauge {tag}"
    artifact = create_artifact(
        account,
        title,
        {
            "index.html": f"<!doctype html><html><body><h1>Full {tag}</h1></body></html>",
            "widget.html": f"<!doctype html><html><body><p>Gauge {tag}</p></body></html>",
        },
    )
    with account.client() as client:
        saved = client.post(
            "/api/v1/users/user/settings/update",
            json={"ui": {"homeWidgets": [{"id": artifact["id"]}]}},
        )
    assert saved.status_code == 200, saved.text

    page = page_for(account, path="/")
    widgets = _widgets_list(page)
    expect(widgets.get_by_role("heading", level=2)).to_contain_text("Grace")
    expect(chat_input(page)).to_be_visible()
    expect(widgets.get_by_text(activity_title, exact=True)).to_be_visible()
    expect(_artifact_frame(widgets, title).get_by_text(f"Gauge {tag}", exact=True)).to_be_visible()

    switch_artifacts(admin, False)
    _reload_home(page)

    widgets = _widgets_list(page)
    expect(widgets.get_by_role("heading", level=2)).to_contain_text("Grace")
    expect(chat_input(page)).to_be_visible()
    expect(widgets.get_by_text(activity_title, exact=True)).to_be_visible()
    expect(
        widgets.locator(f'iframe[title="{title}"]'),
        "a pinned artifact widget stayed on Home after Artifacts was turned off",
    ).to_have_count(0)
    expect(
        widgets.get_by_text("Unavailable", exact=True),
        "a broken placeholder tile stayed on Home after Artifacts was turned off",
    ).to_have_count(0)
    _, sub_menu = _open_add_widget(page)
    expect(sub_menu.get_by_role("menuitem", name="Clock", exact=True)).to_be_visible()
    expect(
        sub_menu.get_by_role("menuitem", name="Ask a model for a new one", exact=True),
        "Add widget still offered artifact creation after Artifacts was turned off",
    ).to_have_count(0)

    # Turning Artifacts back on restores the pinned widget on Home.
    switch_artifacts(admin, True)
    _reload_home(page)
    expect(
        _artifact_frame(_widgets_list(page), title).get_by_text(f"Gauge {tag}", exact=True)
    ).to_be_visible()
