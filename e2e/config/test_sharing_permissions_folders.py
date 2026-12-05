"""Regression: the admin's folder sharing toggle reverted after saving the default permissions.

open-webui 0.11.0, fix `3cf3f8e18` (PR #27296, issue #27120): the default permissions endpoint
validated through a schema without `sharing.folders`, so the switch the admin turned on in
the Default permissions dialog was dropped on save and showed off again on the next visit. The fix
adds the field. The dialog opens from the Everyone row of Settings > Groups since dev ca16f2c57.

Discriminates: passes on bbfa876af, fails with the `folders` field removed from
`SharingPermissions` (the switch is off again after the reload). Retargeted for the Settings dialog
Groups tab (ca16f2c57); the reload of that tab hits open-webui#35728 on dev 22fbeabe5.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, expect

from utils.admin_areas import default_permissions, open_default_permissions

pytestmark = [pytest.mark.regression, pytest.mark.requires_browser, pytest.mark.requires_source]


def _folder_sharing_switch(dialog: Locator) -> Locator:
    return dialog.get_by_role("switch", name="Folders Sharing")


def test_enabled_folder_sharing_is_still_on_after_a_reload(page_for, admin, preserve):
    preserve("permissions")
    with admin.client() as client:
        permissions = client.get("/api/v1/users/default/permissions").json()
        permissions["sharing"]["folders"] = False
        saved = client.post("/api/v1/users/default/permissions", json=permissions)
    assert saved.status_code == 200, saved.text
    page = page_for(admin)

    dialog = open_default_permissions(page)
    switch = _folder_sharing_switch(dialog)
    expect(switch).to_have_attribute("aria-checked", "false")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    dialog.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Default permissions updated successfully")).to_be_visible()

    page.reload()
    expect(_folder_sharing_switch(default_permissions(page))).to_have_attribute(
        "aria-checked", "true"
    )
