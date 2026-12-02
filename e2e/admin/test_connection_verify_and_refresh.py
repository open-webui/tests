"""Journey: what Verify Connection shows for a refused key, and refreshing a cached model list.

The Verify Connection button in the admin's connection dialog asks the provider for its models
through the server and says what came back: an OpenAI-compatible provider refusing the key has
its own reason shown. With Cache Base Model List on, a model the provider adds stays out of
everyone's selector until the admin presses Refresh next to the switch, which sits under
Admin Settings > Models > Advanced since dev 9efb093fe (in Connections before).

Discriminates: passes on the dev ebc6add67 build; in a backend copy, the verify passing on an
OpenAI-compatible refusal as a bare error turns the refusal test red, and the model list ignoring
`refresh` while the cache is on turns the refresh test red.
"""

from __future__ import annotations

import uuid

import pytest
from playwright.sync_api import Locator, Page, expect

from harness.listener import json_answer
from harness.second_provider import OPENAI_CONFIG, attach
from utils.admin_connections import connection_dialog, open_admin_connections
from utils.chat_ui import chat_input
from utils.model_selector import model_options
from utils.tooltips import tooltip_button

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CONNECTIONS_CONFIG = ("/api/v1/configs/connections", "/api/v1/configs/connections")


def add_dialog(page: Page, section: Locator, url: str, key: str = "") -> Locator:
    tooltip_button(section, "Add Connection").click()
    form = connection_dialog(page, "Add Connection")
    form.get_by_label("URL", exact=True).fill(url)
    if key:
        form.get_by_role("textbox", name="API Key").fill(key)
    return form


def open_chat(page: Page) -> None:
    page.goto("/")
    expect(chat_input(page)).to_be_visible()


# --------------------------------------------------------------------------- refused keys


def test_a_refused_key_shows_the_openai_compatible_providers_reason(
    page_for, make_user, preserve, listener
):
    preserve(OPENAI_CONFIG)
    refusal = {"error": {"message": "Incorrect API key provided: sk-wro***"}}
    listener.route("GET", "/v1/models", json_answer(refusal, status=401))
    page = page_for(make_user(role="admin"))
    form = add_dialog(page, open_admin_connections(page), f"{listener.base_url}/v1", "sk-wrong")

    form.get_by_role("button", name="Verify Connection").click()

    expect(page.get_by_text("OpenAI: Incorrect API key provided: sk-wro***")).to_be_visible()
    expect(page.get_by_text("Server connection verified")).to_have_count(0)
    assert listener.requests_to("/v1/models")[-1].headers["Authorization"] == "Bearer sk-wrong"


# --------------------------------------------------------------------------- cached model list


def test_the_refresh_button_brings_a_new_provider_model_into_a_cached_list(
    page_for, make_user, admin, preserve, listener
):
    preserve(OPENAI_CONFIG, CONNECTIONS_CONFIG)
    prefix = f"cache{uuid.uuid4().hex[:6]}"
    with admin.client() as client:
        attach(client, listener, "early", prefix_id=prefix)
    admin_page = page_for(make_user(role="admin"), path="/admin/settings/models")
    settings = admin_page.get_by_role("dialog")
    advanced = settings.get_by_role("button", name="Advanced", exact=True)
    advanced.click()
    expect(advanced).to_have_attribute("aria-expanded", "true")
    cache_switch = settings.get_by_role("switch", name="Cache Base Model List")
    expect(cache_switch).not_to_be_checked()
    with admin_page.expect_response(lambda response: "/configs/connections" in response.url):
        cache_switch.click()
    expect(cache_switch).to_be_checked()

    served = [{"id": "early"}, {"id": "late"}]
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": served}))
    viewer = page_for(make_user(role="admin"))
    open_chat(viewer)
    expect(model_options(viewer, f"{prefix}.early")).to_have_count(1)
    expect(model_options(viewer, f"{prefix}.late")).to_have_count(0)

    settings.get_by_role("button", name="Refresh", exact=True).click()
    expect(admin_page.get_by_text("Model list refreshed")).to_be_visible()

    open_chat(viewer)
    expect(model_options(viewer, f"{prefix}.late")).to_have_count(1)
