"""Journey: an admin manages the instance's model connections in Admin Settings > Connections.

The admin adds an OpenAI-compatible connection through the Add Connection menu and dialog (URL, key,
connection type, prefix, a model allowlist and a tag), verifies it and saves; its allowed models
then show in the chat's model selector under the prefix, and nothing else it serves does. A
connection switched off in its row, or deleted from its settings, takes its models out of the
selector; a new key saved in its settings is the one the provider gets on the next chat. Once a
connection is verified, the allowlist's model field suggests the models the provider served that
are not yet on the list, and Enter in that field does not save the dialog. An Ollama
connection added the same way lists its models under its prefix. The OpenAI-Compatible switch under
Advanced takes every OpenAI-compatible model out of a user's selector and brings them back. Every
provider is a local stand-in, and every test puts the connection settings back afterwards.

Twin of integration/models/test_admin_connection_settings.py.

`test_an_edited_key_is_the_one_the_provider_gets_on_the_next_chat` failed on dev 10fdca6e3 in CI
with the reply left blank although the server answered it, and passed 3 of 3 locally: since
de73bb830 the reply in a new chat sometimes stays blank until a reload although the server saved
it whole (open-webui/open-webui#32091).

Discriminates: passes on the dev 176d31d1d build; in a frontend build, the dialog saving an empty
allowlist turns the add test red (the model left off the list shows), the row switch not saving
turns the switch-off test red, the edited key not reaching the saved settings turns the key test
red (the provider gets the old key), the delete not saving turns the delete test red, and the
Ollama add dropping the dialog's settings turns the Ollama test red (its model shows without the
prefix). In a frontend build without the verified models' suggestions and the Enter guard, the two
allowlist tests go red (no suggestions; the dialog saves on Enter). In a frontend build of dev
30f3f6a8f whose OpenAI API switch saves the stored state, the switch test goes red.
Retargeted for 792dcb2ff, which adds a connection through a menu of kinds and moves the
OpenAI-Compatible and Ollama switches under Advanced, and for b94518d7a / b185d6c02, which
replaces the Model IDs input and datalist with a Tags combobox and suggestion listbox.
Adding a model provider from the catalog (#36898, fix 954b532833 / #36922) fetches a fresh copy of
its SVG logo even after the catalog preview cached it, saves it as a PNG data URL and serves that
PNG logo for the provider's models instead of falling back to the default favicon. Passes on dev
329d62a727; fails before 954b532833 (stored as SVG or dropped on cache hit, so the model profile
image redirects to `/static/favicon.png`).
Named and reordered connections (493248e7fe) show name and URL in each row, match search by name,
persist dragged order across reloads and order the chat model selector headers to match. Secret
references in SensitiveInput (d06600bb17, 185c2d10bf) unmask automatically and show their provider
badge (`File`, `AWS`) in place of the visibility toggle while plain keys stay masked. Both pass on
dev 6d6b9a4720.
"""

from __future__ import annotations

import json
import re
import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from conftest import AppConfig
from e2e.conftest import APP_LOADED
from harness import upstream as reply
from harness.listener import Listener, json_answer
from harness.ollama_provider import OLLAMA_CONFIG, serve_ollama
from harness.second_provider import OPENAI_CONFIG, attach, sse
from utils.admin_connections import (
    add_connection,
    add_model_id,
    admin_connections,
    api_switch,
    connection_address,
    connection_dialog,
    connection_row,
    is_ollama_save,
    is_openai_save,
    model_id_field,
    model_id_suggestions,
    open_admin_connections,
)
from utils.chat_ui import chat_input, expect_reply, send
from utils.model_selector import SELECTOR_BUTTON, model_options, model_search, select_model
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

SERVED_MODELS = ("alpha", "beta", "gamma")
CONNECTIONS = "/admin/settings/connections"
CHAT_COMPLETIONS = "OpenAI-Compatible (Chat Completions)"
# refused at once, so the switched-on Ollama API does not wait on a real server
UNREACHABLE_OLLAMA = "http://127.0.0.1:9"


def _expect_chat_ready(page: Page) -> None:
    expect(chat_input(page)).to_be_visible()
    # the instance's own model shows the list has loaded
    expect(model_options(page, reply.MOCK_MODEL_ID)).to_have_count(1)


def open_chat(page: Page) -> None:
    page.goto("/")
    page.wait_for_function(APP_LOADED, timeout=AppConfig().navigation_timeout)
    _expect_chat_ready(page)


def saved_openai_connection(admin, url: str) -> tuple[str, dict] | None:
    """The saved key and settings of the OpenAI connection at `url`, or None when there is none."""
    with admin.client() as client:
        saved = client.get(OPENAI_CONFIG[0]).json()
    if url not in saved["OPENAI_API_BASE_URLS"]:
        return None
    index = saved["OPENAI_API_BASE_URLS"].index(url)
    return saved["OPENAI_API_KEYS"][index], saved["OPENAI_API_CONFIGS"][str(index)]


def serve_chat(listener: Listener, answer: str) -> None:
    listener.route("POST", "/v1/chat/completions", sse({"content": answer}))


@pytest.fixture
def prefix() -> str:
    return f"conn{uuid.uuid4().hex[:6]}"


@pytest.fixture
def attached(admin, preserve, listener, prefix) -> str:
    """A connection to the listener saved with `prefix`; returns its model's listed id."""
    preserve(OPENAI_CONFIG)
    with admin.client() as client:
        attach(client, listener, "alpha", prefix_id=prefix)
    return f"{prefix}.alpha"


# --------------------------------------------------------------------------- add


def test_an_added_connection_lists_only_its_allowed_models_under_the_prefix(
    page_for, make_user, admin, preserve, listener, prefix
):
    preserve(OPENAI_CONFIG)
    served = [{"id": name, "object": "model"} for name in SERVED_MODELS]
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": served}))
    url = f"{listener.base_url}/v1"
    tag = f"team-{prefix}"
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    form = add_connection(settings, CHAT_COMPLETIONS)
    form.get_by_label("URL", exact=True).fill(url)
    form.get_by_role("textbox", name="API Key").fill("sk-admin-added")
    form.get_by_role("button", name="Connection Type External", exact=True).click()
    expect(form.get_by_role("button", name="Connection Type Local", exact=True)).to_be_visible()
    form.get_by_role("button", name="Verify Connection").click()
    expect(page.get_by_text("Server connection verified")).to_be_visible()
    verified = listener.requests_to("/v1/models")[-1]
    assert verified.headers.get("Authorization") == "Bearer sk-admin-added"

    form.get_by_role("button", name="Advanced").click()
    form.get_by_role("textbox", name="Prefix ID").fill(prefix)
    for allowed in ("alpha", "beta"):
        add_model_id(form, allowed)
    form.get_by_placeholder("Add a tag...").fill(tag)
    form.get_by_placeholder("Add a tag...").press("Enter")
    with page.expect_response(is_openai_save):
        form.get_by_role("button", name="Save").click()
    expect(form).to_be_hidden()
    expect(connection_row(settings, url)).to_be_visible()

    key, config = saved_openai_connection(admin, url)
    assert key == "sk-admin-added"
    assert config["connection_type"] == "local"
    assert config["tags"] == [{"name": tag}]

    open_chat(page)
    expect(model_options(page, f"{prefix}.alpha")).to_have_count(1)
    expect(model_options(page, f"{prefix}.beta")).to_have_count(1)
    expect(model_options(page, f"{prefix}.gamma")).to_have_count(0)
    expect(model_options(page, "gamma")).to_have_count(0)


# --------------------------------------------------------------------------- switch off


def test_switching_a_connection_off_in_its_row_removes_its_models(
    page_for, make_user, listener, attached
):
    page = page_for(make_user(role="admin"))
    _expect_chat_ready(page)
    expect(model_options(page, attached)).to_have_count(1)

    settings = open_admin_connections(page)
    row = connection_row(settings, f"{listener.base_url}/v1")
    switch = row.get_by_role("switch")
    expect(switch).to_be_checked()
    with page.expect_response(is_openai_save):
        switch.click()
    expect(switch).not_to_be_checked()

    open_chat(page)
    expect(model_options(page, attached)).to_have_count(0)


# --------------------------------------------------------------------------- key


def test_an_edited_key_is_the_one_the_provider_gets_on_the_next_chat(
    page_for, make_user, admin, listener, attached
):
    serve_chat(listener, "answered with the new key")
    url = f"{listener.base_url}/v1"
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    tooltip_button(connection_row(settings, url), "Configure").click()
    editing = connection_dialog(page, "Edit Connection")
    expect(editing.get_by_role("textbox", name="API Key")).to_have_value("sk-second")
    editing.get_by_role("textbox", name="API Key").fill("sk-rotated")
    with page.expect_response(is_openai_save):
        editing.get_by_role("button", name="Save").click()
    expect(editing).to_be_hidden()
    assert saved_openai_connection(admin, url)[0] == "sk-rotated"

    open_chat(page)
    select_model(page, attached)
    send(page, f"Which key, {uuid.uuid4().hex[:6]}?")
    expect_reply(page, "answered with the new key")
    chat = listener.requests_to("/v1/chat/completions")[-1]
    assert chat.headers.get("Authorization") == "Bearer sk-rotated"
    assert chat.json()["model"] == "alpha", "the prefix reached the provider"


# --------------------------------------------------------------------------- delete


def test_deleting_a_connection_removes_it_and_its_models(
    page_for, make_user, admin, listener, attached
):
    url = f"{listener.base_url}/v1"
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    tooltip_button(connection_row(settings, url), "Configure").click()
    editing = connection_dialog(page, "Edit Connection")
    editing.get_by_role("button", name="Delete").click()
    with page.expect_response(is_openai_save):
        page.get_by_role("dialog").get_by_role("button", name="Delete").last.click()
    expect(editing).to_be_hidden()
    assert saved_openai_connection(admin, url) is None, "the deleted connection is still saved"

    open_chat(page)
    expect(model_options(page, attached)).to_have_count(0)


# --------------------------------------------------------------------------- Ollama


def test_an_added_ollama_connection_lists_its_models_under_the_prefix(
    page_for, make_user, admin, preserve, listener, prefix
):
    preserve(OLLAMA_CONFIG)
    server = serve_ollama(listener, "llama3:latest")
    with admin.client() as client:
        current = client.get(OLLAMA_CONFIG[0]).json()
        switched_off = {
            **current,
            "ENABLE_OLLAMA_API": False,
            "OLLAMA_BASE_URLS": [UNREACHABLE_OLLAMA],
            "OLLAMA_API_CONFIGS": {},
        }
        client.post(OLLAMA_CONFIG[1], json=switched_off).raise_for_status()
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    switch = api_switch(settings, "Ollama")
    with page.expect_response(is_ollama_save):
        switch.click()
    expect(switch).to_be_checked()
    form = add_connection(settings, "Ollama")
    form.get_by_label("URL", exact=True).fill(listener.base_url)
    form.get_by_role("button", name="Verify Connection").click()
    expect(page.get_by_text("Server connection verified")).to_be_visible()
    form.get_by_role("button", name="Advanced").click()
    form.get_by_role("textbox", name="Prefix ID").fill(prefix)
    with page.expect_response(is_ollama_save):
        form.get_by_role("button", name="Save").click()
    expect(form).to_be_hidden()
    expect(connection_row(settings, listener.base_url)).to_be_visible()

    open_chat(page)
    expect(model_options(page, f"{prefix}.llama3:latest")).to_have_count(1)
    assert server.listener.requests_to("/api/tags"), "the Ollama stand-in was never asked"


# --------------------------------------------------------------------------- allowlist suggestions


def verified_dialog(page: Page, listener: Listener, url: str) -> Locator:
    """The Add Connection dialog with `url` verified and its Advanced section open."""
    form = add_connection(admin_connections(page), CHAT_COMPLETIONS)
    form.get_by_label("URL", exact=True).fill(url)
    form.get_by_role("button", name="Verify Connection").click()
    expect(page.get_by_text("Server connection verified")).to_be_visible()
    form.get_by_role("button", name="Advanced").click()
    return form


def test_the_verified_models_are_suggested_for_the_allowlist(
    page_for, make_user, preserve, listener
):
    preserve(OPENAI_CONFIG)
    served = [{"id": name, "object": "model"} for name in SERVED_MODELS]
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": served}))
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    form = add_connection(admin_connections(page), CHAT_COMPLETIONS)
    form.get_by_label("URL", exact=True).fill(f"{listener.base_url}/v1")
    form.get_by_role("button", name="Advanced").click()

    field = model_id_field(form)
    suggestions = model_id_suggestions(form)
    field.click()
    expect(field, "models were suggested before the connection was verified").to_have_attribute(
        "aria-expanded", "false"
    )
    expect(suggestions).to_have_count(0)

    form.get_by_role("button", name="Verify Connection").click()
    expect(page.get_by_text("Server connection verified")).to_be_visible()

    field.click()
    expect(field).to_have_attribute("aria-expanded", "true")
    expect(suggestions.get_by_role("option")).to_have_text(list(SERVED_MODELS))

    suggestions.get_by_role("option", name="beta", exact=True).click()
    expect(form.get_by_role("button", name="beta", exact=True)).to_be_visible()
    expect(suggestions).to_have_count(0)

    field.press("ArrowDown")
    expect(field).to_have_attribute("aria-expanded", "true")
    expect(suggestions.get_by_role("option")).to_have_text(["alpha", "gamma"])


def test_enter_in_the_model_field_does_not_save_the_connection(
    page_for, make_user, admin, preserve, listener
):
    preserve(OPENAI_CONFIG)
    url = f"{listener.base_url}/v1"
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": [{"id": "alpha"}]}))
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    form = verified_dialog(page, listener, url)

    add_model_id(form, "alpha")
    # A second Enter on the empty field must not submit the dialog either.
    model_id_field(form).press("Enter")

    expect(form).to_be_visible()
    assert saved_openai_connection(admin, url) is None, "Enter in the model field saved the dialog"


def test_the_openai_api_switch_takes_every_openai_model_away_and_back(
    page_for, make_user, preserve
):
    preserve(OPENAI_CONFIG)
    admin_page = page_for(make_user(role="admin"), path=CONNECTIONS)
    switch = api_switch(admin_connections(admin_page), "OpenAI-Compatible")
    expect(switch).to_be_checked()
    with admin_page.expect_response(is_openai_save):
        switch.click()
    expect(switch).not_to_be_checked()

    page = page_for(make_user())
    expect(chat_input(page)).to_be_visible()
    expect(model_options(page, reply.MOCK_MODEL_ID)).to_have_count(0)

    switch = api_switch(open_admin_connections(admin_page), "OpenAI-Compatible")
    expect(switch).not_to_be_checked()
    with admin_page.expect_response(is_openai_save):
        switch.click()
    page.reload()
    expect(chat_input(page)).to_be_visible()
    expect(model_options(page, reply.MOCK_MODEL_ID)).to_have_count(1)


# --------------------------------------------------------------------------- catalog provider logo

CATALOG_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<circle cx="12" cy="12" r="10" fill="#1d4ed8"/>'
    "</svg>"
)


@pytest.mark.regression
def test_a_catalog_model_provider_saves_its_svg_logo_as_png_and_serves_it_for_models(
    page_for, make_user, admin, preserve, listener, prefix
):
    preserve(OPENAI_CONFIG)
    model_id = f"catalog-model-{prefix}"
    provider_name = f"Harbour AI {prefix}"
    url = f"{listener.base_url}/v1"
    logo_url = f"{listener.base_url}/provider-logo.svg"
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": [{"id": model_id}]}))
    listener.route(
        "GET",
        "/provider-logo.svg",
        (
            200,
            {
                "Content-Type": "image/svg+xml",
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "public, max-age=3600",
            },
            CATALOG_SVG.encode(),
        ),
    )

    page = page_for(make_user(role="admin"))

    def enable_catalog(route):
        response = route.fetch()
        body = response.json()
        body.setdefault("features", {})["offline_mode"] = False
        route.fulfill(response=response, json=body)

    page.route("**/api/config", enable_catalog)
    page.route(
        "**/api/v1/configs/connections/catalog",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    "providers": [
                        {
                            "id": f"harbour-{prefix}",
                            "name": provider_name,
                            "base_url": url,
                            "logo_url": logo_url,
                            "protocol": "chat_completions",
                        }
                    ]
                }
            ),
        ),
    )

    settings = open_admin_connections(page)
    settings.get_by_role("button", name="Add Connection", exact=True).click()
    page.get_by_role("menu").get_by_role("menuitem", name="Search providers", exact=True).click()
    catalog_dialog = page.get_by_role("dialog", name="Search providers")
    expect(catalog_dialog).to_be_visible()
    provider_button = catalog_dialog.get_by_role(
        "button", name=re.compile(re.escape(provider_name))
    )
    expect(provider_button).to_be_visible()
    # Wait for the catalog preview image to finish loading and prime the browser cache
    expect(provider_button.locator("img")).to_have_js_property("complete", True)
    assert len(listener.requests_to("/provider-logo.svg")) >= 1

    provider_button.click()
    form = connection_dialog(page, "Add Connection")
    expect(form.get_by_label("URL", exact=True)).to_have_value(url)
    with page.expect_response(is_openai_save):
        form.get_by_role("button", name="Save").click()
    expect(form).to_be_hidden()

    _, config = saved_openai_connection(admin, url)
    saved_logo = config.get("profile_image_url") or ""
    assert saved_logo, "catalog provider logo was dropped instead of saved"
    assert len(listener.requests_to("/provider-logo.svg")) >= 2, (
        "catalogLogoImage did not fetch a fresh copy of the cached preview logo"
    )

    # Confirm the backend stores and serves the saved PNG logo (not SVG or a 302 fallback)
    with admin.client() as client:
        if saved_logo.startswith("/api/v1/files/"):
            file_res = client.get(saved_logo)
            assert file_res.status_code == 200, file_res.text
            assert file_res.headers["content-type"].startswith("image/png"), file_res.headers
            assert file_res.content.startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert saved_logo.startswith("data:image/png;base64,"), saved_logo
        listed = client.get("/api/models")
        assert listed.status_code == 200, listed.text
        logo_res = client.get(
            "/api/v1/models/model/profile/image",
            params={"id": model_id},
            follow_redirects=False,
        )
    assert logo_res.status_code == 200, (
        f"model profile image fell back instead of serving the PNG logo: "
        f"{logo_res.status_code} {logo_res.headers.get('location')}"
    )
    assert logo_res.headers["content-type"].startswith("image/png"), logo_res.headers
    assert logo_res.content.startswith(b"\x89PNG\r\n\x1a\n")

    open_chat(page)
    option = model_options(page, model_id)
    expect(option).to_have_count(1)
    logo_img = option.locator("img").first
    expect(logo_img).to_be_visible()
    expect(logo_img).to_have_js_property("complete", True)
    assert logo_img.evaluate("el => el.naturalWidth") == 128


# --------------------------------------------------------------------------- naming & reordering


def _sortable_connection_item(settings: Locator, url: str) -> Locator:
    """The draggable list item for the connection saved with `url`, including its drag handle."""
    address = connection_address(settings.page, url)
    expect(address).to_be_visible()
    handle = settings.page.locator(".connection-item-handle")
    return settings.locator("div").filter(has=address).filter(has=handle).last


def _row_top(locator: Locator) -> float:
    box = locator.bounding_box()
    assert box is not None, f"expected a visible bounding box for {locator}"
    return box["y"]


def test_named_connections_can_be_searched_by_name_and_reordered(
    page_for, make_user, admin, preserve, listener, prefix
):
    preserve(OPENAI_CONFIG, OLLAMA_CONFIG)
    north_model = f"north-model-{prefix}"
    south_model = f"south-model-{prefix}"
    north_name = f"North Cluster {prefix}"
    south_name = f"South Cluster {prefix}"
    north_url = f"{listener.base_url}/north/v1"
    south_url = f"{listener.base_url}/south/v1"
    listener.route(
        "GET", "/north/v1/models", json_answer({"object": "list", "data": [{"id": north_model}]})
    )
    listener.route(
        "GET", "/south/v1/models", json_answer({"object": "list", "data": [{"id": south_model}]})
    )

    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    for url, name, key in (
        (north_url, north_name, "sk-north"),
        (south_url, south_name, "sk-south"),
    ):
        form = add_connection(settings, CHAT_COMPLETIONS)
        form.get_by_label("URL", exact=True).fill(url)
        form.get_by_label("Name", exact=True).fill(name)
        form.get_by_role("textbox", name="API Key").fill(key)
        with page.expect_response(is_openai_save):
            form.get_by_role("button", name="Save").click()
        expect(form).to_be_hidden()

    north_row = connection_row(settings, north_url)
    south_row = connection_row(settings, south_url)
    expect(north_row.get_by_text(north_name, exact=True)).to_be_visible()
    expect(north_row.get_by_text(north_url, exact=True)).to_be_visible()
    expect(south_row.get_by_text(south_name, exact=True)).to_be_visible()
    expect(south_row.get_by_text(south_url, exact=True)).to_be_visible()
    assert saved_openai_connection(admin, north_url)[1]["name"] == north_name
    assert saved_openai_connection(admin, south_url)[1]["name"] == south_name

    search = settings.locator("form").get_by_role("textbox", name="Search", exact=True)
    search.fill(south_name)
    expect(connection_address(page, south_url)).to_be_visible()
    expect(connection_address(page, north_url)).to_have_count(0)
    settings.get_by_role("button", name="Clear search", exact=True).click()
    expect(connection_address(page, north_url)).to_be_visible()
    expect(connection_address(page, south_url)).to_be_visible()

    north_item = _sortable_connection_item(settings, north_url)
    south_item = _sortable_connection_item(settings, south_url)
    assert _row_top(north_item) < _row_top(south_item), (
        "newly added connections did not start in insertion order"
    )

    north_box = north_item.bounding_box()
    south_handle = south_item.locator(".connection-item-handle")
    assert north_box is not None
    with page.expect_response(is_openai_save), page.expect_response(is_ollama_save):
        south_handle.drag_to(
            north_item,
            target_position={"x": north_box["width"] / 2, "y": 2},
        )

    assert _row_top(south_item) < _row_top(north_item), (
        "dragging South Cluster above North Cluster did not reorder the connection list"
    )
    _, north_saved = saved_openai_connection(admin, north_url)
    _, south_saved = saved_openai_connection(admin, south_url)
    assert south_saved["order"] < north_saved["order"], (
        f"reordered connection order was not saved: south={south_saved}, north={north_saved}"
    )

    page.reload()
    settings = admin_connections(page)
    assert _row_top(_sortable_connection_item(settings, south_url)) < _row_top(
        _sortable_connection_item(settings, north_url)
    ), "reordered connection order did not persist across reload"

    open_chat(page)
    expect(model_options(page, south_model)).to_have_count(1)
    expect(model_options(page, north_model)).to_have_count(1)
    model_search(page).fill("")
    listbox = page.get_by_role("listbox", name="Available models")
    south_header = listbox.get_by_text(south_name, exact=True)
    north_header = listbox.get_by_text(north_name, exact=True)
    expect(south_header).to_be_visible()
    expect(north_header).to_be_visible()
    assert _row_top(south_header) < _row_top(north_header), (
        "chat model selector headers did not follow the saved connection order"
    )
    page.keyboard.press("Escape")
    expect(page.get_by_role("button", name=SELECTOR_BUTTON)).to_be_visible()


# --------------------------------------------------------------------------- secret references


def test_secret_references_unmask_and_show_a_provider_badge_in_api_key_input(
    page_for, make_user, admin, preserve, listener
):
    preserve(OPENAI_CONFIG)
    url = f"{listener.base_url}/v1"
    file_ref = "file:///run/secrets/openai_key"
    aws_ref = "arn:aws:secretsmanager:us-east-1:123456789012:secret:openai-key"
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    form = add_connection(settings, CHAT_COMPLETIONS)
    key_input = form.get_by_role("textbox", name="API Key", exact=True)
    key_container = key_input.locator("..")
    reveal_button = key_container.get_by_role(
        "button", name="Make password visible in the user interface", exact=True
    )

    key_input.fill("sk-plain-key")
    expect(key_input, "a plain API key was not masked").to_have_css("-webkit-text-security", "disc")
    expect(reveal_button).to_be_visible()
    expect(key_container.get_by_text("File", exact=True)).to_have_count(0)
    expect(key_container.get_by_text("AWS", exact=True)).to_have_count(0)

    key_input.fill(file_ref)
    expect(key_input, "a file secret reference stayed masked").to_have_css(
        "-webkit-text-security", "none"
    )
    expect(key_container.get_by_text("File", exact=True)).to_be_visible()
    expect(reveal_button).to_have_count(0)

    key_input.fill(aws_ref)
    expect(key_input, "an AWS secret reference stayed masked").to_have_css(
        "-webkit-text-security", "none"
    )
    expect(key_container.get_by_text("AWS", exact=True)).to_be_visible()
    expect(key_container.get_by_text("File", exact=True)).to_have_count(0)
    expect(reveal_button).to_have_count(0)

    key_input.fill("sk-plain-again")
    expect(key_input, "returning to a plain API key did not re-mask the field").to_have_css(
        "-webkit-text-security", "disc"
    )
    expect(key_container.get_by_text("AWS", exact=True)).to_have_count(0)
    expect(reveal_button).to_be_visible()

    form.get_by_label("URL", exact=True).fill(url)
    key_input.fill(file_ref)
    expect(key_container.get_by_text("File", exact=True)).to_be_visible()
    with page.expect_response(is_openai_save):
        form.get_by_role("button", name="Save").click()
    expect(form).to_be_hidden()
    assert saved_openai_connection(admin, url)[0] == file_ref

    tooltip_button(connection_row(settings, url), "Configure").click()
    editing = connection_dialog(page, "Edit Connection")
    edit_key = editing.get_by_role("textbox", name="API Key", exact=True)
    edit_container = edit_key.locator("..")
    expect(edit_key).to_have_value(file_ref)
    expect(edit_key, "saved secret reference opened masked in Edit Connection").to_have_css(
        "-webkit-text-security", "none"
    )
    expect(edit_container.get_by_text("File", exact=True)).to_be_visible()
    expect(
        edit_container.get_by_role(
            "button", name="Make password visible in the user interface", exact=True
        )
    ).to_have_count(0)
