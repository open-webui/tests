"""Journey: running a saved artifact, live state sync, version restore and read-only sharing.

Opening an artifact at /artifacts/[id] runs its index.html inside a nested sandboxed iframe with
the window.openwebui bridge. Clicking a control that writes via window.openwebui.set persists the
state across reloads, reads back via window.openwebui.get and pushes live changes via
window.openwebui.watch to another open browser viewing the same artifact. A shared read-only user
runs the artifact without Rename, Share or Delete controls, cannot persist state writes and cannot
restore or delete history versions. Selecting an earlier version in Artifact History previews it,
and clicking Restore reverts the saved artifact so the earlier page stays rendered after reload.

Discriminates: passes on dev 5168c0b61 (2/2). In a backend copy where set_artifact_state omits
its artifact:state:updated broadcast and set_artifact_version returns without reverting the
stored version, the state-sync test fails (the second open viewer stays at Count: 0) and the
history-restore test fails (the stored version never reverts to v1).
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import FrameLocator, Locator, Page, expect

from harness.access import grant
from harness.artifacts import (
    create_artifact,
    share_artifact,
    stored_artifact_state,
    switch_artifacts,
    update_artifact,
    wait_until_artifact_state,
    wait_until_artifact_version,
)
from utils.chat_ui import chat_tab_bar
from utils.page_tabs import page_tab

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

COUNTER_HTML = """<!doctype html>
<html>
<body>
  <h1 id="heading">Harbour Counter</h1>
  <p id="watched">Count: 0</p>
  <p id="readout">Read: none</p>
  <p id="status">Idle</p>
  <button id="increment" type="button">Increment</button>
  <button id="read" type="button">Read saved</button>
  <script>
    let current = 0;
    const watched = document.getElementById('watched');
    const readout = document.getElementById('readout');
    const status = document.getElementById('status');
    window.openwebui.watch('count', (value) => {
      current = typeof value === 'number' ? value : 0;
      watched.textContent = `Count: ${current}`;
    });
    document.getElementById('increment').addEventListener('click', async () => {
      status.textContent = 'Saving';
      try {
        await window.openwebui.set('count', current + 1);
        status.textContent = 'Saved';
      } catch (error) {
        status.textContent = `Error: ${error.message}`;
      }
    });
    document.getElementById('read').addEventListener('click', async () => {
      const stored = await window.openwebui.get('count');
      readout.textContent = `Read: ${stored ?? 'none'}`;
    });
  </script>
</body>
</html>
"""


def _unique(prefix: str) -> str:
    return f"{prefix} {uuid.uuid4().hex[:8]}"


def _artifact_frame(page: Page, title: str) -> FrameLocator:
    panel = page_tab(page, title)
    return panel.frame_locator(f'iframe[title="{title}"]').frame_locator(f'iframe[title="{title}"]')


def _open_tab_menu(page: Page, title: str) -> Locator:
    tablist = chat_tab_bar(page).first
    expect(tablist.get_by_role("tab", name=title, exact=True)).to_be_visible()
    tablist.get_by_role("button", name="More", exact=True).click()
    menu = page.get_by_role("menu").last
    expect(menu).to_be_visible()
    return menu


def _reload_artifact(page: Page, title: str) -> None:
    page.reload()
    page_tab(page, title).wait_for(state="visible")


@pytest.fixture
def artifacts_on(admin, preserve) -> None:
    preserve("admin_config", "permissions")
    switch_artifacts(admin, True)
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions")
        assert permissions.status_code == 200, permissions.text
        updated = permissions.json()
        updated.setdefault("sharing", {})["artifacts"] = True
        saved = client.post("/api/v1/users/default/permissions", json=updated)
    assert saved.status_code == 200, saved.text


def test_an_artifact_saves_state_across_reloads_and_syncs_live_to_a_read_only_viewer(
    page_for, make_user, artifacts_on
):
    owner, viewer = make_user(), make_user()
    title = _unique("Tide Counter")
    artifact = create_artifact(owner, title, {"index.html": COUNTER_HTML})
    artifact_id = artifact["id"]
    share_artifact(owner, artifact_id, [grant("user", viewer.id, "read")])

    owner_page = page_for(owner, path=f"/artifacts/{artifact_id}")
    viewer_page = page_for(viewer, path=f"/artifacts/{artifact_id}")

    owner_frame = _artifact_frame(owner_page, title)
    viewer_frame = _artifact_frame(viewer_page, title)
    expect(owner_frame.get_by_role("heading", name="Harbour Counter")).to_be_visible()
    expect(owner_frame.get_by_text("Count: 0", exact=True)).to_be_visible()
    expect(viewer_frame.get_by_role("heading", name="Harbour Counter")).to_be_visible()
    expect(viewer_frame.get_by_text("Count: 0", exact=True)).to_be_visible()

    # Owner sees Rename, Share and Delete; read-only viewer sees none of them.
    owner_menu = _open_tab_menu(owner_page, title)
    expect(owner_menu.get_by_role("menuitem", name="Rename", exact=True)).to_be_visible()
    expect(owner_menu.get_by_role("menuitem", name="Share", exact=True)).to_be_visible()
    expect(owner_menu.get_by_role("menuitem", name="Delete", exact=True)).to_be_visible()
    owner_page.keyboard.press("Escape")
    expect(owner_menu).to_be_hidden()

    viewer_menu = _open_tab_menu(viewer_page, title)
    expect(viewer_menu.get_by_role("menuitem", name="History", exact=True)).to_be_visible()
    expect(viewer_menu.get_by_role("menuitem", name="Rename", exact=True)).to_have_count(0)
    expect(viewer_menu.get_by_role("menuitem", name="Share", exact=True)).to_have_count(0)
    expect(viewer_menu.get_by_role("menuitem", name="Delete", exact=True)).to_have_count(0)
    viewer_page.keyboard.press("Escape")
    expect(viewer_menu).to_be_hidden()

    viewer_frame.get_by_role("button", name="Increment").click()
    expect(
        viewer_frame.locator("#status"),
        "a read-only viewer's state write was not rejected",
    ).to_contain_text("Error:")
    expect(viewer_frame.get_by_text("Count: 0", exact=True)).to_be_visible()
    assert stored_artifact_state(owner, artifact_id) == {}

    # Owner saves state: it persists on the server and reaches the viewer live.
    owner_frame.get_by_role("button", name="Increment").click()
    expect(owner_frame.get_by_text("Saved", exact=True)).to_be_visible()
    expect(owner_frame.get_by_text("Count: 1", exact=True)).to_be_visible()
    stored = wait_until_artifact_state(owner, artifact_id, lambda state: state.get("count") == 1)
    assert stored.get("count") == 1, f"artifact state did not persist on the server: {stored}"

    expect(
        viewer_frame.get_by_text("Count: 1", exact=True),
        "the second open page did not receive the live state update",
    ).to_be_visible()

    # Reloading the owner's page keeps the saved state via both watch() and get().
    _reload_artifact(owner_page, title)
    reloaded_frame = _artifact_frame(owner_page, title)
    expect(
        reloaded_frame.get_by_text("Count: 1", exact=True),
        "saved artifact state was lost after reload",
    ).to_be_visible()
    reloaded_frame.get_by_role("button", name="Read saved").click()
    expect(
        reloaded_frame.get_by_text("Read: 1", exact=True),
        "window.openwebui.get did not return the persisted value after reload",
    ).to_be_visible()


def test_restoring_an_earlier_artifact_version_reverts_the_rendered_page(
    page_for, make_user, artifacts_on
):
    owner, reader = make_user(), make_user()
    title = _unique("Signal Board")
    v1_html = "<!doctype html><html><body><h1>Version One Ready</h1></body></html>"
    v2_html = "<!doctype html><html><body><h1>Version Two Live</h1></body></html>"
    v1 = create_artifact(owner, title, {"index.html": v1_html}, commit_message="Initial release")
    artifact_id = v1["id"]
    v2 = update_artifact(
        owner,
        artifact_id,
        v1["version_id"],
        {"index.html": v2_html},
        commit_message="Second release",
    )
    share_artifact(owner, artifact_id, [grant("user", reader.id, "read")])

    # Read-only viewer can preview history but has no Restore or version Delete controls.
    reader_page = page_for(reader, path=f"/artifacts/{artifact_id}")
    reader_panel = page_tab(reader_page, title)
    expect(
        _artifact_frame(reader_page, title).get_by_role("heading", name="Version Two Live")
    ).to_be_visible()
    _open_tab_menu(reader_page, title).get_by_role("menuitem", name="History", exact=True).click()
    reader_panel.get_by_role("button", name="Current version").click()
    reader_history_menu = reader_page.get_by_role("menu").last
    earlier = reader_history_menu.get_by_role("menuitemradio", name="Initial release", exact=True)
    expect(earlier).to_be_visible()
    expect(
        reader_history_menu.get_by_role("button", name="More Options", exact=True),
        "a read-only viewer was offered version deletion in History",
    ).to_have_count(0)
    earlier.click()
    expect(
        _artifact_frame(reader_page, title).get_by_role("heading", name="Version One Ready")
    ).to_be_visible()
    expect(
        reader_panel.get_by_role("button", name="Restore", exact=True),
        "a read-only viewer was offered Restore in History",
    ).to_have_count(0)

    # Owner previews the earlier version and restores it.
    owner_page = page_for(owner, path=f"/artifacts/{artifact_id}")
    owner_panel = page_tab(owner_page, title)
    expect(
        _artifact_frame(owner_page, title).get_by_role("heading", name="Version Two Live")
    ).to_be_visible()

    _open_tab_menu(owner_page, title).get_by_role("menuitem", name="History", exact=True).click()
    owner_panel.get_by_role("button", name="Current version").click()
    owner_history_menu = owner_page.get_by_role("menu").last
    owner_earlier = owner_history_menu.get_by_role(
        "menuitemradio", name="Initial release", exact=True
    )
    expect(owner_earlier).to_be_visible()
    owner_earlier.click()

    expect(
        _artifact_frame(owner_page, title).get_by_role("heading", name="Version One Ready")
    ).to_be_visible()
    restore_button = owner_panel.get_by_role("button", name="Restore", exact=True)
    expect(restore_button).to_be_visible()
    restore_button.click()

    restored = wait_until_artifact_version(
        owner, artifact_id, lambda current: current["version_id"] != v2["version_id"]
    )
    assert restored["version_id"] == v1["version_id"], (
        f"artifact version did not revert to v1: {restored['version_id']}"
    )
    expect(owner_panel.get_by_role("button", name="Current version")).to_be_visible()
    expect(
        _artifact_frame(owner_page, title).get_by_role("heading", name="Version One Ready")
    ).to_be_visible()

    _reload_artifact(owner_page, title)
    expect(
        _artifact_frame(owner_page, title).get_by_role("heading", name="Version One Ready"),
        "restored artifact version did not stick after reload",
    ).to_be_visible()
