"""Journey: what an admin sets on a model's row in Admin Settings > Models reaches every user.

Each row carries a switch that enables the model, and its More menu sets it as a selected model for
new chats, pins it to everyone's sidebar, makes it private and hides it. A user who opens the app
afterwards finds the model gone from the selector once it is switched off, made private or hidden,
finds a new chat starting on it once it is a selected model, and finds it pinned in the sidebar
once it is a pinned model. Disable All and Hide All in the Actions menu take only the models the
search shows out of the selector, Enable All and Show All bring them back, and a model exported
with Export and deleted comes back for users through Import. A model a connection offers with
no settings saved yet can be switched off and back on, and hidden and shown again.

Discriminates: passes on dev 30f3f6a8f; in a frontend build whose row actions save the model as
it was (the enable switch skipping its toggle request, hide and privacy sending the stored meta
and grants, the selected and pinned saves sending the previous lists), every "switched off",
"private", "hidden", "selected" and "pinned" test fails. In one whose Disable All sends nothing,
whose Export saves an empty list and whose Import sends an empty list, the Disable All and the
export tests fail; in one whose Enable All, Hide All and Show All send nothing, their tests fail.
With 6e40c1714 (open-webui#32354) reverted in a frontend build both provider model tests fail (the
second change tries to create the model again). On dev 5032e834e the switch test passes and the
show again test is red: Show Model sends the row without `params` and gets a 422, so the model
stays hidden.
Make Public on a provider model with no settings saved yet stored the model, but the page went
on treating it as unsaved, so the next Hide or enable switch tried to create it again and was
refused, Hide still showing "is now hidden" (open-webui/open-webui#32655, issue #32654, fix
d8bef1ef9). That test fails in the pre-fix build of the 0.12.4 changes, which has it reverted.
Searching by model ID (open-webui/open-webui#35297, issue #35296, commit fcfdc472a) matches a
model whose display name does not contain its ID, hides unrelated models and restores the list
on Clear search; passes on dev c4588285f.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.upstream import MOCK_MODEL_ID
from utils.model_selector import SELECTOR_BUTTON, model_options
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

MODELS_CONFIG = ("/api/v1/configs/models", "/api/v1/configs/models")
EVERYONE_READS = {"principal_type": "user", "principal_id": "*", "permission": "read"}


def create_preset(admin, label: str) -> dict:
    suffix = uuid.uuid4().hex[:8]
    form = {
        "id": f"{label.lower()}-{suffix}",
        "name": f"{label} {suffix}",
        "base_model_id": "mock-model",
        "meta": {"description": f"{label} for the harbour"},
        "params": {},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text
    return form


def delete_preset(admin, form: dict) -> None:
    with admin.client() as client:
        client.post("/api/v1/models/model/delete", json={"id": form["id"]})


@pytest.fixture
def preset(admin, preserve):
    """A public preset on the scripted model, under a name no other test uses."""
    preserve(MODELS_CONFIG)
    form = create_preset(admin, "Atlas")
    yield form
    delete_preset(admin, form)


@pytest.fixture
def second_preset(admin):
    form = create_preset(admin, "Boreas")
    yield form
    delete_preset(admin, form)


def model_row(page: Page, name: str) -> Locator:
    settings = page.get_by_role("dialog")
    settings.get_by_role("textbox", name="Search Models").fill(name)
    row = settings.locator("#model-list > div").filter(has_text=name)
    expect(row).to_have_count(1)
    return row


def open_models(page_for, admin) -> Page:
    return page_for(admin, path="/admin/settings/models")


def is_model_save(response) -> bool:
    return response.request.method == "POST" and "/models" in response.url


def choose_from_menu(page: Page, row: Locator, entry: str) -> None:
    tooltip_button(row, "More").click()
    with page.expect_response(is_model_save) as saved:
        page.get_by_role("menu").get_by_role("menuitem", name=entry).click()
    assert saved.value.ok, saved.value.status


def offered_to(page: Page, name: str) -> Locator:
    expect(page.get_by_role("button", name=SELECTOR_BUTTON)).to_be_visible()
    return model_options(page, name)


def expect_not_offered(page: Page, name: str, *, present: str = MOCK_MODEL_ID) -> None:
    """Prove the selector's model list loaded via `present`, then assert `name` is absent."""
    expect(offered_to(page, present)).to_have_count(1)
    expect(offered_to(page, name)).to_have_count(0)


def test_a_model_is_offered_to_a_user_by_default(page_for, make_user, preset):
    page = page_for(make_user())

    expect(offered_to(page, preset["name"])).to_have_count(1)


def test_a_model_switched_off_in_its_row_leaves_the_users_selector(
    page_for, admin, make_user, preset
):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    with admin_page.expect_response(is_model_save) as saved:
        row.get_by_role("switch").click()
    assert saved.value.ok, saved.value.status
    expect(row.get_by_role("switch")).to_have_attribute("aria-checked", "false")

    expect_not_offered(page_for(make_user()), preset["name"])


@pytest.fixture
def provider_model(upstream, admin):
    """A model the scripted provider serves, with no settings saved for it yet."""
    model_id = f"Harbour-{uuid.uuid4().hex[:8]}"
    upstream.models.append(model_id)
    with admin.client() as client:
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    yield model_id
    with admin.client() as client:
        client.post("/api/v1/models/model/delete", json={"id": model_id})


def stored_model(admin, model_id: str) -> dict:
    with admin.client() as client:
        stored = client.get("/api/v1/models/model", params={"id": model_id})
    assert stored.status_code == 200, stored.text
    return stored.json()


@pytest.mark.regression
def test_a_provider_model_switched_off_can_be_switched_back_on(page_for, admin, provider_model):
    # open-webui#32354: the first change saved the model, the second tried to create it again
    page = open_models(page_for, admin)
    switch = model_row(page, provider_model).get_by_role("switch")
    for wanted in (False, True):
        with page.expect_response(is_model_save):
            switch.click()
        expect(switch).to_have_attribute("aria-checked", str(wanted).lower())
        assert stored_model(admin, provider_model)["is_active"] is wanted


@pytest.mark.regression
def test_a_hidden_provider_model_can_be_shown_again(page_for, admin, provider_model):
    # red on dev 5032e834e: after #32354 Show Model still sends the row without params (422)
    page = open_models(page_for, admin)
    row = model_row(page, provider_model)
    for wanted, entry in ((True, "Hide Model"), (False, "Show Model")):
        choose_from_menu(page, row, entry)
        assert stored_model(admin, provider_model)["meta"].get("hidden", False) is wanted


def is_public(stored: dict) -> bool:
    return any(
        (entry["principal_type"], entry["principal_id"], entry["permission"])
        == ("user", "*", "read")
        for entry in stored.get("access_grants") or []
    )


@pytest.mark.regression
def test_a_provider_model_made_public_is_then_hidden_and_switched_off(
    page_for, admin, provider_model
):
    # open-webui/open-webui#32655 (issue #32654), fix d8bef1ef9
    page = open_models(page_for, admin)
    row = model_row(page, provider_model)
    choose_from_menu(page, row, "Make Public")
    expect(page.get_by_text("Model is now public")).to_be_visible()
    assert is_public(stored_model(admin, provider_model))

    tooltip_button(row, "More").click()
    with page.expect_response(is_model_save):
        page.get_by_role("menu").get_by_role("menuitem", name="Hide Model").click()
    switch = row.get_by_role("switch")
    with page.expect_response(is_model_save):
        switch.click()
    expect(switch).to_have_attribute("aria-checked", "false")

    stored = stored_model(admin, provider_model)
    assert stored["meta"].get("hidden", False) is True, (
        "hiding a model right after Make Public was not saved (#32654)"
    )
    assert stored["is_active"] is False, (
        "switching a model off right after Make Public was not saved (#32654)"
    )
    assert is_public(stored), "the model lost its public access"


def test_a_model_made_private_leaves_the_users_selector(page_for, admin, make_user, preset):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    choose_from_menu(admin_page, row, "Make Private")
    expect(admin_page.get_by_text("Model is now private")).to_be_visible()

    expect_not_offered(page_for(make_user()), preset["name"])


def test_a_hidden_model_leaves_the_users_selector(page_for, admin, make_user, preset):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    choose_from_menu(admin_page, row, "Hide Model")
    expect(admin_page.get_by_text(f"Model {preset['id']} is now hidden")).to_be_visible()

    expect_not_offered(page_for(make_user()), preset["name"])


def test_a_selected_model_is_where_a_new_users_chat_starts(page_for, admin, make_user, preset):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    choose_from_menu(admin_page, row, "Set as Selected Model")
    expect(admin_page.get_by_text("Model added to selected models")).to_be_visible()

    page = page_for(make_user())

    expect(page.get_by_role("button", name=f"Selected model: {preset['name']}")).to_be_visible()


def test_a_pinned_model_shows_in_a_new_users_sidebar(page_for, admin, make_user, preset):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    choose_from_menu(admin_page, row, "Set as Pinned Model")
    expect(admin_page.get_by_text("Model added to pinned models")).to_be_visible()

    page = page_for(make_user())
    page.get_by_role("button", name="Open Sidebar", exact=True).click()

    pinned = page.get_by_role("navigation", name="Chat history").get_by_role(
        "link", name=preset["name"]
    )
    expect(pinned).to_be_visible()
    expect(pinned).to_have_attribute("href", re.compile(f"model={preset['id']}"))


def choose_action(page: Page, action: str) -> None:
    settings = page.get_by_role("dialog")
    settings.get_by_role("button", name="Actions").first.click()
    page.get_by_role("menu").get_by_role("menuitem", name=action, exact=True).click()


def test_disable_all_switches_off_only_the_searched_models(
    page_for, admin, make_user, preset, second_preset
):
    admin_page = open_models(page_for, admin)
    row = model_row(admin_page, preset["name"])
    with admin_page.expect_response(is_model_save) as saved:
        choose_action(admin_page, "Disable All")
    assert saved.value.ok, saved.value.status
    expect(row.get_by_role("switch")).to_have_attribute("aria-checked", "false")

    expect_not_offered(page_for(make_user()), preset["name"], present=second_preset["name"])


def test_an_exported_model_comes_back_through_import(page_for, admin, make_user, preset):
    admin_page = open_models(page_for, admin)
    model_row(admin_page, preset["name"])
    with admin_page.expect_download() as downloaded:
        choose_action(admin_page, "Export")
    exported = json.loads(Path(downloaded.value.path()).read_text())
    [saved] = [entry for entry in exported if entry["id"] == preset["id"]]
    delete_preset(admin, preset)

    admin_page.goto("/admin/settings/models")
    with admin_page.expect_file_chooser() as chooser:
        choose_action(admin_page, "Import")
    chooser.value.set_files(
        files=[
            {
                "name": "models.json",
                "mimeType": "application/json",
                "buffer": json.dumps([saved]).encode(),
            }
        ]
    )
    expect(admin_page.get_by_text("Models imported successfully")).to_be_visible()

    page = page_for(make_user())
    expect(offered_to(page, preset["name"])).to_have_count(1)
    with admin.client() as client:
        response = client.get("/api/v1/models/model", params={"id": preset["id"]})
        response.raise_for_status()
        restored = response.json()
    assert restored["meta"]["description"] == "Atlas for the harbour"


def put_away(admin, preset: dict, how: str) -> None:
    """Switch the preset off or hide it over the API, the way the row and its menu do."""
    with admin.client() as client:
        if how == "disabled":
            switched = client.post("/api/v1/models/model/toggle", params={"id": preset["id"]})
            switched.raise_for_status()
            return
        response = client.get("/api/v1/models/model", params={"id": preset["id"]})
        response.raise_for_status()
        stored = response.json()
        stored["meta"] = {**stored["meta"], "hidden": True}
        updated = client.post(
            "/api/v1/models/model/update", params={"id": preset["id"]}, json=stored
        )
        updated.raise_for_status()


@pytest.mark.parametrize(("action", "how"), [("Enable All", "disabled"), ("Show All", "hidden")])
def test_a_bulk_action_brings_back_the_searched_model(
    action, how, page_for, admin, make_user, preset
):
    put_away(admin, preset, how)
    expect_not_offered(page_for(make_user()), preset["name"])
    admin_page = open_models(page_for, admin)
    model_row(admin_page, preset["name"])

    with admin_page.expect_response(is_model_save) as saved:
        choose_action(admin_page, action)
    assert saved.value.ok, saved.value.status

    expect(offered_to(page_for(make_user()), preset["name"])).to_have_count(1)


def test_hide_all_takes_the_searched_model_out_of_the_selector(
    page_for, admin, make_user, preset, second_preset
):
    admin_page = open_models(page_for, admin)
    model_row(admin_page, preset["name"])

    with admin_page.expect_response(is_model_save) as saved:
        choose_action(admin_page, "Hide All")
    assert saved.value.ok, saved.value.status
    expect(admin_page.get_by_text("All models are now hidden")).to_be_visible()

    expect_not_offered(page_for(make_user()), preset["name"], present=second_preset["name"])


@pytest.mark.regression
def test_searching_models_by_id_filters_to_that_model_and_clearing_restores_all(
    page_for, admin, second_preset
):
    suffix = uuid.uuid4().hex[:8]
    model_id = f"zz-unique-id-{suffix}"
    display_name = f"Friendly Helper {suffix}"
    form = {
        "id": model_id,
        "name": display_name,
        "base_model_id": MOCK_MODEL_ID,
        "meta": {"description": "Model whose display name does not contain its ID"},
        "params": {},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text

    try:
        admin_page = open_models(page_for, admin)
        settings = admin_page.get_by_role("dialog")
        rows = settings.locator("#model-list > div")
        expect(rows.filter(has_text=display_name)).to_have_count(1)
        expect(rows.filter(has_text=second_preset["name"])).to_have_count(1)

        search = settings.get_by_role("textbox", name="Search Models")
        search.fill(model_id)

        expect(rows, "searching by model ID did not narrow to that model alone").to_have_count(1)
        expect(rows.first).to_contain_text(display_name)
        expect(rows.filter(has_text=second_preset["name"])).to_have_count(0)

        clear = settings.get_by_role("button", name="Clear search", exact=True)
        expect(clear).to_be_visible()
        clear.click()

        expect(search).to_have_value("")
        expect(rows.filter(has_text=display_name)).to_have_count(1)
        expect(rows.filter(has_text=second_preset["name"])).to_have_count(1)
    finally:
        delete_preset(admin, form)
