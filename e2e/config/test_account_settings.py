"""Journey: Settings > Account, the profile and the API key.

A name and a Bio saved in the account tab show where people see them after a reload: the name in
the user menu and in Settings > Users, the Bio on the profile card that opens from the avatar
in that list. With the admin's API Keys switch on and the default permission for API Keys on, the
tab offers a key: one created there answers `/api/models` over HTTP, and once it is deleted in
the tab the same key is refused. Copy API Key puts the newly revealed key on the clipboard; after
reloading and reopening the tab only the masked hint (`sk-…<last4>`) is shown and Copy API Key is
hidden until Create new key reveals a replacement key, whose old predecessor is refused. With
the admin switch off, or the permission off, the tab offers no API keys section at all. A photo
uploaded there is the profile picture everybody is served, and Remove puts the default picture
back. A picture of the initials is redrawn when the name changes later. A profile banner uploaded
there renders with non-zero dimensions, is served to other accounts and survives a reload until it
is removed.

Discriminates: passes on dev 30f3f6a8f; in a frontend copy, the save leaving the name out of the
profile it sends turns the name test red, leaving the Bio out turns the Bio test red, the delete
confirmation not calling the delete route turns the key test red (the key still works), and
`canUseApiKeys` ignoring the permission turns the permission case of the section test red. A save
that sends the stored profile picture in place of the chosen one turns the photo test red. On
dev ebc6add67, a frontend copy whose Copy API Key copies the session token turns the copy test
red, one whose Create new key only closes the menu turns the replacement test red, and one whose
save keeps the picture when the name changes turns the initials test red. On dev c4588285f, a
save that skips the profile banner upload or delete route turns the profile banner test red. On
v0.14.3 (c1314f8247) the slow-load profile overwrite test (9cc09f20b1, #36684, fixes #36681) passes,
and on the pre-fix frontend build 310d09a79a it fails because the late profile fetch overwrites the
typed name with the old server value.
"""

from __future__ import annotations

import time
import uuid

import httpx
import pytest
from playwright.sync_api import Locator, Page, Route, expect

from harness.actors import Actor
from utils.admin_areas import GROUPS, USERS, default_permissions, user_row
from utils.admin_areas import users as users_tab
from utils.clipboard import read_text
from utils.setting_rows import setting_button
from utils.user_menu import open_settings
from utils.user_settings import PROFILE_PATH, PROFILE_TAB

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

ADMIN_CONFIG = "/api/v1/auths/admin/config"


def save_default_permission(page: Page, switch: str, turn_on: bool) -> None:
    dialog = default_permissions(page)
    target = dialog.get_by_role("switch", name=switch)
    if (target.get_attribute("aria-checked") == "true") != turn_on:
        target.click()
    expect(target).to_have_attribute("aria-checked", "true" if turn_on else "false")
    dialog.get_by_role("button", name="Save").click()
    expect(page.get_by_text("Default permissions updated successfully")).to_be_visible()


def _set_api_keys_switch(admin: Actor, enabled: bool) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG)
        current.raise_for_status()
        saved = client.post(ADMIN_CONFIG, json={**current.json(), "ENABLE_API_KEYS": enabled})
    assert saved.status_code == 200, saved.text


def _account_settings(page: Page) -> Locator:
    open_settings(page)
    page.get_by_role("tab", name=PROFILE_TAB).click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_role("textbox", name="Name")).not_to_have_value("")
    return dialog


def _save(page: Page, settings: Locator) -> None:
    with page.expect_response(lambda response: "/auths/update/profile" in response.url):
        settings.get_by_role("button", name="Save", exact=True).click()
    expect(page.get_by_text("Settings saved successfully!").first).to_be_visible()


def _user_row(page: Page, account: Actor) -> Locator:
    """The account's row in the Users tab open in `page`, found through the search box."""
    users = users_tab(page)
    users.get_by_role("textbox", name="Search").fill(account.email)
    return user_row(users, account.email)


def _models_status(key: str, base_url: str) -> int:
    response = httpx.get(f"{base_url}/api/models", headers={"Authorization": f"Bearer {key}"})
    return response.status_code


@pytest.fixture
def keys_allowed(admin, make_user, page_for, preserve) -> Actor:
    """An account whose default permissions offer API keys, with the admin's switch on."""
    preserve("admin_config", "permissions")
    _set_api_keys_switch(admin, True)
    save_default_permission(
        page_for(make_user(role="admin"), path=GROUPS), "API Keys", turn_on=True
    )
    return make_user()


def test_a_changed_name_shows_in_the_user_menu_and_the_admin_user_list_after_a_reload(
    page_for, make_user
):
    account = make_user()
    page = page_for(account)
    new_name = f"Renamed {uuid.uuid4().hex[:8]}"
    settings = _account_settings(page)
    settings.get_by_role("textbox", name="Name").fill(new_name)
    _save(page, settings)

    page.reload()
    # the settings are an address of their own and stay open through a reload
    settings.get_by_role("button", name="Back", exact=True).click()

    page.get_by_role("navigation", name="Chat history").get_by_label("User menu").click()
    expect(page.get_by_role("menuitem", name=new_name)).to_be_visible()
    admin_page = page_for(make_user(role="admin"), path=USERS)
    expect(_user_row(admin_page, account)).to_contain_text(new_name)


@pytest.mark.regression
def test_a_name_typed_while_profile_settings_reload_is_not_overwritten(page_for, make_user):
    """Regression: a slow GET /api/v1/auths/ on opening Profile keeps edited fields while filling
    untouched fields (`9cc09f20b1`, #36684, fixes #36681)."""
    account = make_user(name="Ada Lovelace")
    page = page_for(account)
    open_settings(page)

    fresh_bio = f"Writes notes on engines {uuid.uuid4().hex[:6]}"
    with account.client() as client:
        current = client.get("/api/v1/auths/").json()
        updated = client.post(
            "/api/v1/auths/update/profile",
            json={
                "name": "Ada Lovelace",
                "profile_image_url": current["profile_image_url"],
                "bio": fresh_bio,
            },
        )
    assert updated.status_code == 200, updated.text

    held: list[Route] = []

    def hold_profile_fetch(route: Route) -> None:
        if route.request.method == "GET" and not held:
            held.append(route)
            return
        route.continue_()

    page.route("**/api/v1/auths/", hold_profile_fetch)
    try:
        page.get_by_role("tab", name=PROFILE_TAB).click()
        settings = page.get_by_role("dialog")
        name_field = settings.get_by_role("textbox", name="Name")
        bio_field = settings.get_by_role("textbox", name="Bio")
        expect(name_field).to_have_value("Ada Lovelace")
        expect(bio_field).to_have_value("")

        deadline = time.monotonic() + 30
        while not held and time.monotonic() < deadline:
            page.wait_for_timeout(50)
        assert held, "opening Profile did not request GET /api/v1/auths/"

        new_name = f"Grace Hopper {uuid.uuid4().hex[:6]}"
        name_field.fill(new_name)
        expect(name_field).to_have_value(new_name)

        held[0].continue_()
    finally:
        page.unroute("**/api/v1/auths/", hold_profile_fetch)

    expect(bio_field).to_have_value(fresh_bio)
    expect(name_field).to_have_value(new_name)
    _save(page, settings)

    with account.client() as client:
        saved = client.get("/api/v1/auths/").json()
    assert saved["name"] == new_name, f"expected saved name {new_name!r}, got {saved['name']!r}"
    assert saved["bio"] == fresh_bio, f"expected saved bio {fresh_bio!r}, got {saved['bio']!r}"


def test_a_saved_bio_shows_on_the_profile_card_in_the_admin_user_list(page_for, make_user):
    account = make_user()
    bio = f"Keeps bees near Villach {uuid.uuid4().hex[:8]}"
    page = page_for(account)
    settings = _account_settings(page)
    settings.get_by_role("textbox", name="Bio").fill(bio)
    _save(page, settings)

    row = _user_row(page_for(make_user(role="admin"), path=USERS), account)
    row.get_by_role("img", name="user").hover()

    expect(row.page.get_by_text(bio)).to_be_visible()


def test_an_api_key_created_in_the_account_settings_works_until_it_is_deleted(
    page_for, keys_allowed
):
    page = page_for(keys_allowed)
    settings = _account_settings(page)
    secrets = settings.locator("section").filter(has_text="API keys")
    setting_button(secrets, "Secrets").click()

    secrets.get_by_role("button", name="Create new secret key").click()
    expect(page.get_by_text("API Key created.")).to_be_visible()
    key = secrets.get_by_role("textbox").input_value()

    assert key.startswith("sk-")
    assert _models_status(key, keys_allowed.base_url) == 200

    # the menu's trigger is wrapped in a second element with the same name
    secrets.get_by_role("button", name="More").last.click()
    page.get_by_role("menuitem", name="Delete", exact=True).click()
    confirming = page.get_by_role("dialog").filter(has_text="Delete API Key?")
    confirming.get_by_role("button", name="Delete", exact=True).click()
    expect(page.get_by_text("API Key deleted.")).to_be_visible()

    assert _models_status(key, keys_allowed.base_url) == 401


def _created_key(page: Page, secrets: Locator) -> str:
    setting_button(secrets, "Secrets").click()
    secrets.get_by_role("button", name="Create new secret key").click()
    expect(page.get_by_text("API Key created.")).to_be_visible()
    return secrets.get_by_role("textbox").input_value()


def test_copy_api_key_puts_the_shown_key_on_the_clipboard(page_for, keys_allowed):
    page = page_for(keys_allowed)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    settings = _account_settings(page)
    secrets = settings.locator("section").filter(has_text="API keys")
    key = _created_key(page, secrets)
    expected_hint = f"{key[:3]}…{key[-4:]}"

    assert key.startswith("sk-") and "…" not in key
    secrets.get_by_role("button", name="Copy API Key").click()

    copied = read_text(page)
    assert copied == key
    assert _models_status(copied, keys_allowed.base_url) == 200

    # After a reload only the hint is served and Copy API Key stays hidden until a new key is made.
    page.reload()
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("textbox", name="Name")).not_to_have_value("")
    secrets = settings.locator("section").filter(has_text="API keys")
    setting_button(secrets, "Secrets").click()

    key_field = secrets.get_by_role("textbox")
    expect(key_field).to_have_value(expected_hint)
    expect(secrets.get_by_role("button", name="Copy API Key")).to_have_count(0)

    secrets.get_by_role("button", name="More").last.click()
    page.get_by_role("menuitem", name="Create new key").click()

    expect(key_field).not_to_have_value(expected_hint)
    expect(secrets.get_by_role("button", name="Copy API Key")).to_be_visible()
    new_key = key_field.input_value()
    assert new_key.startswith("sk-") and "…" not in new_key and new_key != key

    secrets.get_by_role("button", name="Copy API Key").click()
    copied_new = read_text(page)
    assert copied_new == new_key
    assert _models_status(copied_new, keys_allowed.base_url) == 200
    assert _models_status(key, keys_allowed.base_url) == 401


def test_create_new_key_replaces_the_key_and_the_old_one_stops_working(page_for, keys_allowed):
    page = page_for(keys_allowed)
    settings = _account_settings(page)
    secrets = settings.locator("section").filter(has_text="API keys")
    old_key = _created_key(page, secrets)
    key_field = secrets.get_by_role("textbox")

    secrets.get_by_role("button", name="More").last.click()
    page.get_by_role("menuitem", name="Create new key").click()

    expect(key_field).not_to_have_value(old_key)
    new_key = key_field.input_value()
    assert new_key.startswith("sk-")
    assert _models_status(new_key, keys_allowed.base_url) == 200
    assert _models_status(old_key, keys_allowed.base_url) == 401


def test_the_account_settings_offer_api_keys_while_the_switch_and_the_permission_are_on(
    page_for, keys_allowed
):
    settings = _account_settings(page_for(keys_allowed))

    expect(settings.locator("section").filter(has_text="API keys")).to_be_visible()


@pytest.mark.parametrize("withdrawn", ["the admin switch", "the permission"])
def test_the_account_settings_offer_no_api_keys_when_either_is_off(
    withdrawn, admin, page_for, make_user, keys_allowed
):
    if withdrawn == "the admin switch":
        _set_api_keys_switch(admin, False)
    else:
        save_default_permission(
            page_for(make_user(role="admin"), path=GROUPS), "API Keys", turn_on=False
        )
    settings = _account_settings(page_for(keys_allowed))

    expect(settings.get_by_role("textbox", name="Name")).to_be_visible()
    expect(settings.locator("section").filter(has_text="API keys")).to_have_count(0)


# a PNG of one red pixel; the account tab redraws any photo as a 250 pixel WebP
RED_PIXEL_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
    "53de0000000c4944415478da63f8cfc000000301010018dd8db00000000049454e44ae426082"
)


def _profile_image_type(viewer: Actor, account: Actor) -> str:
    with viewer.client() as client:
        served = client.get(f"/api/v1/users/{account.id}/profile/image")
    assert served.status_code == 200, served.text
    return served.headers["content-type"]


def test_an_uploaded_photo_is_the_profile_picture_others_are_served(page_for, make_user, admin):
    account = make_user()
    assert _profile_image_type(admin, account) == "image/png"
    page = page_for(account)
    settings = _account_settings(page)

    with page.expect_file_chooser() as chooser:
        settings.get_by_role("button", name="Upload Photo").click()
    chooser.value.set_files(
        files=[{"name": "portrait.png", "mimeType": "image/png", "buffer": RED_PIXEL_PNG}]
    )
    expect(settings.locator("img[src^='data:image/webp']").first).to_be_visible()
    _save(page, settings)

    assert _profile_image_type(admin, account) == "image/webp"

    page.goto("/")
    settings = _account_settings(page)
    settings.get_by_role("button", name="Remove", exact=True).click()
    _save(page, settings)

    assert _profile_image_type(admin, account) == "image/png"


def _profile_image(viewer: Actor, account: Actor) -> bytes:
    with viewer.client() as client:
        served = client.get(f"/api/v1/users/{account.id}/profile/image")
    assert served.status_code == 200, served.text
    return served.content


def test_an_initials_picture_follows_a_later_change_of_name(page_for, make_user, admin):
    account = make_user(name="Ada Lovelace")
    default_picture = _profile_image(admin, account)
    page = page_for(account)
    settings = _account_settings(page)
    settings.get_by_role("button", name="Initials", exact=True).click()
    _save(page, settings)
    initials_picture = _profile_image(admin, account)
    assert initials_picture != default_picture

    page.reload()
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("textbox", name="Name")).not_to_have_value("")
    settings.get_by_role("textbox", name="Name").fill("Grace Hopper")
    _save(page, settings)

    renamed_picture = _profile_image(admin, account)
    assert renamed_picture not in (default_picture, initials_picture), (
        "the initials picture kept the old name's initials"
    )


# a valid 8x4 PNG with verified chunk CRCs, accepted by both the browser and Pillow
BANNER_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000080000000408020000003cafe9a7"
    "0000001449444154789c63d4c8dbc2800d306115254b02007fbc01523d5301a50000000049454e44ae426082"
)


def _profile_banner_response(viewer: Actor, account: Actor) -> httpx.Response:
    with viewer.client() as client:
        return client.get(f"/api/v1/users/{account.id}/profile/banner")


def _expect_rendered_banner(settings: Locator) -> None:
    banner = settings.locator("img[src*='/profile/banner']")
    expect(banner).to_be_visible()
    expect(banner).to_have_js_property("complete", True)
    natural_size = banner.evaluate(
        "img => ({ width: img.naturalWidth, height: img.naturalHeight })"
    )
    assert natural_size["width"] > 0 and natural_size["height"] > 0, (
        f"profile banner image did not decode with non-zero dimensions: {natural_size}"
    )
    box = banner.bounding_box()
    assert box is not None and box["width"] > 0 and box["height"] > 0, (
        f"profile banner rendered with zero bounding box: {box}"
    )


def test_an_uploaded_profile_banner_renders_survives_reload_and_can_be_removed(
    page_for, make_user, admin
):
    account = make_user()
    assert _profile_banner_response(admin, account).status_code == 404
    page = page_for(account, path=PROFILE_PATH)
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("textbox", name="Name")).not_to_have_value("")
    banner_controls = settings.get_by_title(
        "PNG, JPEG, WebP, or GIF. Up to 5 MiB and 25 megapixels."
    )
    expect(banner_controls.get_by_role("button", name="Add banner")).to_be_visible()
    expect(settings.locator("img[src*='/profile/banner']")).to_have_count(0)

    with page.expect_file_chooser() as chooser:
        banner_controls.get_by_role("button", name="Add banner").click()
    chooser.value.set_files(
        files=[{"name": "banner.png", "mimeType": "image/png", "buffer": BANNER_PNG}]
    )
    expect(settings.locator("img[src^='blob:']")).to_be_visible()
    expect(banner_controls.get_by_role("button", name="Change", exact=True)).to_be_visible()
    expect(banner_controls.get_by_role("button", name="Remove", exact=True)).to_be_visible()
    expect(banner_controls.get_by_role("button", name="Add banner")).to_have_count(0)

    with page.expect_response(
        lambda response: (
            response.request.method == "POST" and "/users/user/profile/banner" in response.url
        )
    ) as upload_response:
        _save(page, settings)
    assert upload_response.value.status == 200
    _expect_rendered_banner(settings)
    served = _profile_banner_response(admin, account)
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    assert served.content == BANNER_PNG

    page.reload()
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("textbox", name="Name")).not_to_have_value("")
    banner_controls = settings.get_by_title(
        "PNG, JPEG, WebP, or GIF. Up to 5 MiB and 25 megapixels."
    )
    _expect_rendered_banner(settings)
    expect(banner_controls.get_by_role("button", name="Change", exact=True)).to_be_visible()
    expect(banner_controls.get_by_role("button", name="Remove", exact=True)).to_be_visible()

    banner_controls.get_by_role("button", name="Remove", exact=True).click()
    expect(settings.locator("img[src*='/profile/banner']")).to_have_count(0)
    expect(banner_controls.get_by_role("button", name="Add banner")).to_be_visible()

    with page.expect_response(
        lambda response: (
            response.request.method == "DELETE" and "/users/user/profile/banner" in response.url
        )
    ) as delete_response:
        _save(page, settings)
    assert delete_response.value.status == 200

    page.reload()
    settings = page.get_by_role("dialog")
    expect(settings.get_by_role("textbox", name="Name")).not_to_have_value("")
    banner_controls = settings.get_by_title(
        "PNG, JPEG, WebP, or GIF. Up to 5 MiB and 25 megapixels."
    )
    expect(banner_controls.get_by_role("button", name="Add banner")).to_be_visible()
    expect(banner_controls.get_by_role("button", name="Change", exact=True)).to_have_count(0)
    expect(settings.locator("img[src*='/profile/banner']")).to_have_count(0)
    assert _profile_banner_response(admin, account).status_code == 404
