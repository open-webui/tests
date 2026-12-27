"""Journey: an admin adds an MCP tool server over Streamable HTTP and people use it in chat.

In Integrations > Connectors the admin picks MCP under Add Connection, which opens the dialog with
its Type set to MCP, names the server (the Connection ID follows the name), enters its URL and the
auth it needs, checks the connection and opens it to everyone. A person picks the server under the
chat's Tools, the model calls its `echo` tool, named after the connection, and the reply shows what
the tool returned. A server keyed by an API key is reached with the key the admin typed, and the
check refuses a wrong one. Sign-in with OAuth 2.1 is in test_mcp_oauth_sign_in.py.

`test_an_mcp_server_the_admin_adds_is_called_in_chat` is red on dev 1c010b438: a tool written with
the official MCP SDK that returns plain text also sends it as structured data, and the model gets
the text twice, the second time wrapped as `{"result": ...}` (open-webui/open-webui#32126, fixed by
ab15284a4).

Discriminates: on dev ebc6add67, in a backend copy whose MCP check answers success without
connecting the key check fails; with the MCP branch of the chat's tool resolution skipped both chat
cases fail (the model is offered no `echo`), as they do in a frontend build whose dialog saves no
access grants. Adding a shared connector from the catalog (#36898, fix 954b532833 / #36922) saves
its SVG logo as a PNG data URL so a regular user's Tools menu loads the connector icon instead of
breaking on SVG blocking; passes on dev 329d62a727 and fails before 954b532833.
"""

from __future__ import annotations

import json
import re
import secrets

import pytest
from playwright.sync_api import expect

from harness import upstream as reply
from harness.mcp_server import TOOL_SERVERS, serving_mcp
from utils.admin_areas import admin_tab
from utils.chat_ui import expect_reply, send
from utils.tool_servers import (
    CONNECTION_TYPES,
    INTEGRATIONS,
    choose_auth,
    connection_form,
    connectors_section,
    expect_connectors_loaded,
    make_public,
    open_admin_integrations,
    open_tools_menu,
    pick_tool,
    save,
    tool_output,
    type_button,
    verify,
)

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

KEY = "chart-room-key"


@pytest.fixture
def admin_page(page_for, make_user, preserve):
    preserve(TOOL_SERVERS)
    return page_for(make_user(role="admin"), path=INTEGRATIONS)


def _add_mcp_dialog(page):
    settings = admin_tab(page, "Integrations")
    expect_connectors_loaded(settings)
    connectors_section(settings).get_by_role("button", name="Add Connection").click()
    page.get_by_role("menu").get_by_role("menuitem", name="MCP", exact=True).click()
    form = connection_form(page, "Add Connection")
    expect(form).to_be_visible()
    expect(type_button(form), "Add Connection > MCP opened another type").to_have_accessible_name(
        CONNECTION_TYPES["MCP"]
    )
    return form


def add_mcp_server(page, name: str, url: str, auth: str, key: str = "") -> None:
    form = _add_mcp_dialog(page)
    form.get_by_label("Name", exact=True).fill(name)
    form.get_by_label("URL", exact=True).fill(url)
    choose_auth(form, auth)
    if key:
        form.get_by_placeholder("API Key").fill(key)
    verify(form)
    expect(page.get_by_text("Connection successful")).to_be_visible()
    make_public(page, form)
    save(page, form)


@pytest.mark.parametrize("auth", ["None", "Bearer"])
def test_an_mcp_server_the_admin_adds_is_called_in_chat(
    admin_page, page_for, make_user, upstream, auth
):
    token = secrets.token_hex(3)
    name = f"Chart Room {token}"
    phrase = f"the buoy {token} is green"
    with serving_mcp(bearer_key=KEY if auth == "Bearer" else None) as url:
        add_mcp_server(admin_page, name, url, auth, KEY if auth == "Bearer" else "")

        page = page_for(make_user())
        pick_tool(page, name)
        question = f"say it back {token}"
        upstream.queue(
            reply.tool_call(
                f"chart-room-{token}_echo", {"text": phrase}, match=reply.answering(question)
            ),
            reply.text("Said it back.", match=reply.answering(question)),
        )
        send(page, question)
        expect_reply(page, "Said it back.")

    expect(tool_output(page, f"chart-room-{token}_echo")).to_contain_text(phrase)
    tool_results = [
        entry["content"]
        for entry in reply.conversation(upstream.chat_requests()[-1])
        if entry["role"] == "tool"
    ]
    assert tool_results == [phrase], tool_results


def test_the_check_refuses_a_wrong_key(admin_page):
    with serving_mcp(bearer_key=KEY) as url:
        form = _add_mcp_dialog(admin_page)
        form.get_by_label("Name", exact=True).fill(f"Chart Room {secrets.token_hex(3)}")
        form.get_by_label("URL", exact=True).fill(url)
        choose_auth(form, "Bearer")
        form.get_by_placeholder("API Key").fill("not-the-key")

        verify(form)

        expect(admin_page.get_by_text("Connection failed")).to_be_visible()
        expect(admin_page.get_by_text("Connection successful")).to_have_count(0)


CONNECTOR_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<rect x="3" y="3" width="18" height="18" rx="4" fill="#0f766e"/>'
    "</svg>"
)


@pytest.mark.regression
def test_a_shared_catalog_connector_saves_its_svg_logo_as_png_for_regular_users(
    admin_page, admin, page_for, make_user, listener
):
    token = secrets.token_hex(3)
    connector_name = f"Harbour Docs {token}"
    connector_id = f"harbour-docs-{token}"
    logo_url = f"{listener.base_url}/connector-logo.svg"
    listener.route(
        "GET",
        "/connector-logo.svg",
        (
            200,
            {
                "Content-Type": "image/svg+xml",
                "Access-Control-Allow-Origin": "*",
                "Cache-Control": "public, max-age=3600",
            },
            CONNECTOR_SVG.encode(),
        ),
    )

    with serving_mcp() as mcp_url:

        def enable_catalog(route):
            response = route.fetch()
            body = response.json()
            body.setdefault("features", {})["offline_mode"] = False
            route.fulfill(response=response, json=body)

        admin_page.route("**/api/config", enable_catalog)
        admin_page.route(
            "**/api/v1/configs/connectors/catalog",
            lambda route: route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "connectors": [
                            {
                                "id": connector_id,
                                "name": connector_name,
                                "description": "Harbour documents connector",
                                "type": "mcp",
                                "url": mcp_url,
                                "logo_url": logo_url,
                                "headers": [],
                            }
                        ]
                    }
                ),
            ),
        )

        settings = open_admin_integrations(admin_page)
        connectors_section(settings).get_by_role("button", name="Add Connection").click()
        admin_page.get_by_role("menu").get_by_role(
            "menuitem", name="Search connectors", exact=True
        ).click()

        catalog_dialog = admin_page.get_by_role("dialog", name="Search connectors")
        expect(catalog_dialog).to_be_visible()
        entry = catalog_dialog.get_by_role("button", name=re.compile(re.escape(connector_name)))
        expect(entry).to_be_visible()
        expect(entry.locator("img")).to_have_js_property("complete", True)
        assert len(listener.requests_to("/connector-logo.svg")) >= 1

        entry.click()
        form = connection_form(admin_page, "Add Connection")
        expect(form).to_be_visible()
        expect(form.get_by_label("Name", exact=True)).to_have_value(connector_name)
        choose_auth(form, "None")
        verify(form)
        expect(admin_page.get_by_text("Connection successful")).to_be_visible()
        make_public(admin_page, form)
        save(admin_page, form)

        with admin.client() as client:
            saved = client.get(TOOL_SERVERS[0]).json()["TOOL_SERVER_CONNECTIONS"]
        [entry_saved] = [
            item for item in saved if (item.get("info") or {}).get("id") == connector_id
        ]
        saved_logo = (entry_saved.get("info") or {}).get("profile_image_url") or ""
        assert saved_logo, "catalog connector logo was dropped instead of saved"
        assert len(listener.requests_to("/connector-logo.svg")) >= 2, (
            "catalogLogoImage did not fetch a fresh copy of the cached connector preview logo"
        )

        # A regular user can load the shared connector logo as PNG in the chat Tools menu
        regular_user = make_user()
        if saved_logo.startswith("/api/v1/files/"):
            with regular_user.client() as client:
                file_res = client.get(saved_logo)
            assert file_res.status_code == 200, file_res.text
            assert file_res.headers["content-type"].startswith("image/png"), file_res.headers
            assert file_res.content.startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert saved_logo.startswith("data:image/png;base64,"), saved_logo

        user_page = page_for(regular_user)
        tools_menu = open_tools_menu(user_page)
        row = tools_menu.get_by_role("menuitemcheckbox", name=connector_name)
        expect(row).to_be_visible()
        icon = row.locator("img").first
        expect(icon).to_be_visible()
        expect(icon).to_have_js_property("complete", True)
        assert icon.evaluate("el => el.naturalWidth") == 128
