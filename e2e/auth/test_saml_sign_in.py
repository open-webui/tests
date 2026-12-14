"""Journey: "Continue with <provider>" on the sign-in page signs a person in through SAML.

With `SAML_IDP_METADATA_URL` set, the sign-in page offers a button named by `SAML_PROVIDER_NAME`.
Pressing it takes the browser to the identity provider's single sign-on URL with a login request;
the provider's page posts the signed response back to Open WebUI's ACS URL, and the person lands
in the app signed in. Twin of integration/auth/test_saml_sign_in.py, which checks the request,
the response, the account and every refusal over HTTP; this pins the button and the round trip a
browser makes through the provider.

Discriminates: passes on dev 55b4ea435; in a backend copy whose ACS answers the posted response
with a 307 instead of a 303, the browser posts again to /auth and never reaches the app.
"""

from __future__ import annotations

from typing import Iterator

import pytest
from playwright.sync_api import Browser, Page, expect

from conftest import AppConfig
from e2e.conftest import _close_context, _new_context
from harness.plain_http import lan_url, serve_at_lan_host
from harness.saml_idp import saml_env, serving_idp
from utils.chat_ui import chat_input

pytestmark = [
    pytest.mark.journey,
    pytest.mark.requires_browser,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

PROVIDER_NAME = "Example IdP"


@pytest.fixture(scope="module")
def provider():
    with serving_idp() as idp:
        yield idp


@pytest.fixture
def saml(instance_with, provider):
    provider.reset()
    launched = instance_with(
        saml_env(provider, SAML_PROVIDER_NAME=PROVIDER_NAME, DEFAULT_USER_ROLE="user")
    )
    if not launched.serves_frontend:
        pytest.skip("no built frontend (set OPEN_WEBUI_BUILD_DIR)")
    serve_at_lan_host(launched)
    return launched


@pytest.fixture
def sign_in_page(
    browser: Browser, saml, config: AppConfig, request: pytest.FixtureRequest
) -> Iterator[Page]:
    """The sign-in page in a browser that has never signed in."""
    context = _new_context(browser, config, saml.base_url)
    page = context.new_page()
    page.goto("/auth")
    yield page
    _close_context(context, request.node, "signed-out")


def test_the_provider_button_signs_a_person_in_through_the_provider(
    sign_in_page, saml, provider, config
):
    button = sign_in_page.get_by_role("button", name=f"Continue with {PROVIDER_NAME}")
    expect(button).to_be_visible()

    button.click()

    # the sign-in ends in a cold app load, which page_for also gives the navigation limit
    expect(chat_input(sign_in_page)).to_be_visible(timeout=config.navigation_timeout)
    [login_request] = provider.login_requests()
    acs = login_request.document.get("AssertionConsumerServiceURL")
    assert acs == lan_url(f"{saml.base_url}/oauth/saml/acs"), f"the provider was told {acs}"
