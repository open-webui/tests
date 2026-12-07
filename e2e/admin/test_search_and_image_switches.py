"""Journey: the Web Search and Image Generation switches decide what the Integrations menu offers.

The Web Search switch in the Web Search tab and the Image Generation switch in the Images & Videos
tab of Settings, with an engine set up behind each, put Web Search and Image in a user's
Integrations menu of the chat input; switched off and saved, the entry is gone. With the switch
on, the Web Search and Image Generation switches of the default permissions (Settings > Groups)
take the entry away from users while an admin keeps it.

Discriminates: passes on dev 30f3f6a8f; in a frontend build whose Web Search and Images forms
send the stored settings back in place of the edited ones and whose Default permissions dialog
saves the permissions it opened with, every test but the admin one fails. Retargeted for the
Settings dialog admin tabs (ca16f2c57) and passes on dev 22fbeabe5.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from harness.image_engines import IMAGES_CONFIG, save_image_settings, serve_gemini
from harness.web_retrieval import RETRIEVAL_CONFIG, save_web_settings, serve_search_results
from utils.admin_areas import GROUPS, admin_tab, default_permissions
from utils.admin_settings import save
from utils.chat_ui import integration_switch

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]


@pytest.fixture
def engines(admin, preserve, listener):
    """A search engine and an image engine set up, both switched off for the instance."""
    preserve(RETRIEVAL_CONFIG, IMAGES_CONFIG, "permissions")
    with admin.client() as client:
        save_web_settings(
            client, **{**serve_search_results(listener, []), "ENABLE_WEB_SEARCH": False}
        )
        save_image_settings(client, **{**serve_gemini(listener), "ENABLE_IMAGE_GENERATION": False})


def switch_on_instance(admin, entry: str) -> None:
    with admin.client() as client:
        if entry == "Web Search":
            save_web_settings(client, ENABLE_WEB_SEARCH=True)
        else:
            save_image_settings(client, ENABLE_IMAGE_GENERATION=True)


TABS = {
    "Web Search": ("/settings/admin/web", "Web Search", "Web Search"),
    "Image": ("/settings/admin/images", "Images & Videos", "Image Generation"),
}


def save_tab_switch(page_for, admin, entry: str, turn_on: bool) -> None:
    path, tab, switch_name = TABS[entry]
    settings = admin_tab(page_for(admin, path=path), tab)
    switch = settings.get_by_role("switch", name=switch_name, exact=True)
    expect(switch).to_have_attribute("aria-checked", "false" if turn_on else "true")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true" if turn_on else "false")
    save(settings)


def save_default_permission(page: Page, switch: str, turn_on: bool) -> None:
    dialog = default_permissions(page)
    target = dialog.get_by_role("switch", name=switch, exact=True)
    if (target.get_attribute("aria-checked") == "true") != turn_on:
        target.click()
    expect(target).to_have_attribute("aria-checked", "true" if turn_on else "false")
    dialog.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Default permissions updated successfully")).to_be_visible()


@pytest.mark.parametrize("entry", TABS)
def test_a_switched_on_feature_is_offered_in_the_integrations_menu(
    entry, page_for, admin, make_user, engines
):
    save_tab_switch(page_for, admin, entry, turn_on=True)

    page = page_for(make_user())

    expect(integration_switch(page, entry)).to_be_visible()


@pytest.mark.parametrize("entry", TABS)
def test_a_switched_off_feature_leaves_the_integrations_menu(
    entry, page_for, admin, make_user, engines
):
    switch_on_instance(admin, entry)
    save_tab_switch(page_for, admin, entry, turn_on=False)

    page = page_for(make_user())

    expect(integration_switch(page, entry)).to_have_count(0)


@pytest.mark.parametrize("entry", TABS)
def test_the_default_permission_withdraws_the_feature_from_users(
    entry, page_for, admin, make_user, engines
):
    switch_on_instance(admin, entry)
    save_default_permission(page_for(admin, path=GROUPS), TABS[entry][2], turn_on=False)

    page = page_for(make_user())

    expect(integration_switch(page, entry)).to_have_count(0)


def test_an_admin_keeps_web_search_without_the_default_permission(
    page_for, admin, make_user, engines
):
    switch_on_instance(admin, "Web Search")
    save_default_permission(page_for(admin, path=GROUPS), "Web Search", turn_on=False)

    page = page_for(make_user(role="admin"))

    expect(integration_switch(page, "Web Search")).to_be_visible()
