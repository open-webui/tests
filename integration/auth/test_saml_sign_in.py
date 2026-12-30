"""Journey: SAML 2.0 sign-in through an identity provider's signed response.

The admin points `SAML_IDP_METADATA_URL` at the provider's metadata. Open WebUI then offers
"Continue with <SAML_PROVIDER_NAME>", publishes its own metadata (the entity ID and the ACS URL
built from the WebUI URL) at /oauth/saml/metadata, sends the browser from /oauth/saml/login to
the provider with a login request, and takes the provider's posted response at /oauth/saml/acs.
A good response creates the account from the attributes, signs the person in and brings them
back to the same account on later sign-ins, always landing on this site's sign-in page, marked as
an SSO return, whatever RelayState the post carries. Attributes map through the `OAUTH_*_CLAIM`
settings like OIDC claims (a multi-valued attribute is a list), and merging by email, sign-up,
role and group management and the SSO master switch follow the OAuth settings.

Only an assertion the provider signed, meant for this service provider, answering a login request
started by the same browser, within its validity window and carrying the bearer NotOnOrAfter the
Web SSO profile requires, signs anyone in, and only once. An unsolicited response sends the
browser to start a login request, a cross-site post without session cookies bounces through a
same-origin form and completes once the originating browser posts it back, and a response for
another browser's request is refused. Everything else (unsigned, signed only around the assertion,
signed by another key, changed after signing, expired, not yet valid, for another audience,
recipient or destination, from another issuer, a failed status, a wrapped assertion, a replay,
garbage) lands back on the sign-in page with the provider-failed message, without an account or a
session. A comment slipped into a signed address does not shorten it to someone else's, and while
the provider's metadata is unreachable no one signs in.

With an SP certificate and key set, a provider that asks for signed login requests gets them and
an assertion encrypted for the SP is read. The provider's metadata is read at each sign-in, so a
rotated provider key works without a restart and the retired key stops working.

Discriminates: passes on dev 329d62a727; the browser-binding test fails on 8202fa6e39~1 (before
#37119, unsolicited and cross-browser responses sign in). In a backend copy, sending a signed-in
browser to the posted RelayState fails the new-person test; making the replay check always pass
fails the replay test; dropping the NotOnOrAfter check fails the two missing-NotOnOrAfter cases;
`wantAssertionsSigned` False fails the response-signed-only case and the metadata test; `strict`
False (with the NotOnOrAfter check dropped too, which non-strict parsing never feeds) fails the
expiry, not-yet-valid, audience, recipient, destination and issuer cases; keeping only the first
value of a multi-valued attribute fails the multi-valued role and the groups test; dropping the
signing requirement the provider's metadata states fails both signed-request tests; reading the
email and NameID text only up to a comment (the CVE-2017-11427 class) fails both comment tests;
leaving the SAML routes open with SSO off fails the switched-off test; building the URLs from the
request's host fails the metadata and login request tests.
The XML signature transform and encrypted key-reference tests pass on dev 6d6b9a4720; on
042a1b8e28~1, XPath/XSLT transforms, 3 transforms, 2 references, a CipherReference and a transform
inside EncryptedData sign in or fetch the probe listener; on 0dbb775bb5~1 (#37306), a key
reference with child elements, 11 key references and external RetrievalMethod/KeyInfoReference
elements sign in or fetch the probe listener.
"""

from __future__ import annotations

import base64
import copy
import secrets
import urllib.parse

import httpx
import pytest
from lxml import etree

from harness.actors import create_user
from harness.listener import listening
from harness.oidc_provider import group_member_ids, group_named, oauth_settings, session_user
from harness.saml_idp import (
    DS,
    EMAIL_ADDRESS,
    HTTP_POST,
    MD,
    REQUESTER,
    SAML,
    SAMLP,
    SamlIdp,
    SamlSignIn,
    acs_url,
    browser_for,
    default_entity_id,
    encode,
    encrypt,
    new_key_pair,
    post_response,
    saml_env,
    serving_idp,
    sign_in,
    started_login,
    xmlsec,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source, pytest.mark.slow]

PROVIDER_FAILED = (
    "Sign-in with your identity provider failed. Please contact your administrator for assistance."
)
EMAIL_TAKEN = (
    "Uh-oh! This email is already registered. Sign in with your existing account or choose "
    "another email to start anew."
)
ACCESS_PROHIBITED = (
    "You do not have permission to access this resource. Please contact your administrator for "
    "assistance."
)
# the attribute names Entra ID and AD FS send
EMAIL_URI = "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress"
NAME_URI = "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name"
ROLE_URI = "http://schemas.microsoft.com/ws/2008/06/identity/claims/role"
GROUPS_URI = "http://schemas.microsoft.com/ws/2008/06/identity/claims/groups"

SERVICE_PROVIDER = new_key_pair("sp.example.com")
CONFIGURED_ENTITY_ID = "https://sp.example.com/saml"
CONFIGURED_NAME = "Example IdP"


@pytest.fixture(scope="module")
def provider():
    with serving_idp() as idp:
        yield idp


@pytest.fixture
def idp(provider) -> SamlIdp:
    provider.reset()
    return provider


@pytest.fixture
def saml(instance_with, provider):
    return instance_with(saml_env(provider))


@pytest.fixture
def configured(instance_with, provider):
    """An instance with its own entity ID, an SP key pair and a provider name."""
    return instance_with(
        saml_env(
            provider,
            SAML_SP_ENTITY_ID=CONFIGURED_ENTITY_ID,
            SAML_SP_CERT=SERVICE_PROVIDER.certificate_body,
            SAML_SP_PRIVATE_KEY=SERVICE_PROVIDER.key_pem.decode(),
            SAML_PROVIDER_NAME=CONFIGURED_NAME,
        )
    )


def signed_in_landing(instance) -> str:
    """Where a signed-in browser goes: this site's sign-in page, marked as an SSO return."""
    return f"{instance.base_url}/auth?oauth=1"


def addressed_to(instance, entity_id: str | None = None) -> dict:
    """The ACS URL and audience a provider puts on a response for this instance."""
    return {"acs_url": acs_url(instance), "audience": entity_id or default_entity_id(instance)}


def accounts_matching(instance, query: str) -> list[dict]:
    """What the admin's user search finds for `query` (a name or an email)."""
    with instance.client() as admin:
        listed = admin.get("/api/v1/users/", params={"query": query})
    listed.raise_for_status()
    return listed.json()["users"]


def accounts_with(instance, email: str) -> list[dict]:
    return [user for user in accounts_matching(instance, email) if user["email"] == email.lower()]


def accounts_named(instance, name: str) -> list[dict]:
    return [user for user in accounts_matching(instance, name) if user["name"] == name]


def signed_in_user(instance) -> dict:
    result = sign_in(instance)
    assert result.token, f"the SAML sign-in failed: {result.error}"
    return session_user(instance, result.token)


def assert_sent_back_with(result, instance, message: str) -> None:
    """No session, and the browser is sent to the sign-in page to show `message`."""
    assert result.token is None, "a refused response still handed out a session"
    assert result.answer.status_code in (302, 303), (
        f"the ACS URL answered {result.answer.status_code} instead of sending the browser back: "
        f"{result.answer.text[:300]}"
    )
    landing = result.answer.headers["location"]
    assert landing.startswith(f"{instance.base_url}/auth"), f"the browser was sent to {landing}"
    assert result.error == message, f"the sign-in page was told to show {result.error!r}"


def login_request(instance, idp, **headers):
    """Press the button: where /oauth/saml/login sends the browser, and what it carried."""
    with httpx.Client(base_url=instance.base_url, follow_redirects=False, timeout=30) as browser:
        start = browser.get("/oauth/saml/login", headers=headers)
    assert start.is_redirect, f"SAML login did not redirect: {start.status_code} {start.text}"
    location = start.headers["location"]
    assert location.startswith(f"{idp.sso_url}?"), f"the browser was sent to {location}"
    httpx.get(location, timeout=30)  # the provider records the request it was brought
    return idp.login_requests()[-1]


# --------------------------------------------------------------------------- service provider


def test_the_metadata_names_the_entity_id_and_the_acs_url_from_the_webui_url(saml):
    # a proxy in front may pass another host; the WebUI URL still decides
    with httpx.Client(base_url=saml.base_url, timeout=30) as anonymous:
        answer = anonymous.get("/oauth/saml/metadata", headers={"Host": "internal.example.com"})

    assert answer.status_code == 200, f"metadata answered {answer.status_code}: {answer.text}"
    assert "xml" in answer.headers["content-type"]
    descriptor = etree.fromstring(answer.content)
    assert descriptor.get("entityID") == default_entity_id(saml)
    [consumer] = descriptor.findall(f".//{{{MD}}}AssertionConsumerService")
    assert consumer.get("Location") == acs_url(saml)
    assert consumer.get("Binding") == HTTP_POST
    [sp] = descriptor.findall(f"{{{MD}}}SPSSODescriptor")
    assert sp.get("WantAssertionsSigned") == "true"


def test_a_configured_entity_id_and_certificate_are_published(configured):
    with httpx.Client(base_url=configured.base_url, timeout=30) as anonymous:
        answer = anonymous.get("/oauth/saml/metadata")

    assert answer.status_code == 200, f"metadata answered {answer.status_code}: {answer.text}"
    descriptor = etree.fromstring(answer.content)
    assert descriptor.get("entityID") == CONFIGURED_ENTITY_ID
    [consumer] = descriptor.findall(f".//{{{MD}}}AssertionConsumerService")
    assert consumer.get("Location") == acs_url(configured)
    certificates = [
        "".join(element.text.split()) for element in descriptor.iter(f"{{{DS}}}X509Certificate")
    ]
    assert SERVICE_PROVIDER.certificate_body in certificates, "the SP certificate is not published"


def test_the_sign_in_options_name_the_saml_provider(saml, configured):
    named = {}
    for instance in (saml, configured):
        with httpx.Client(base_url=instance.base_url, timeout=30) as anonymous:
            providers = anonymous.get("/api/config").json()["oauth"]["providers"]
        named[instance.base_url] = providers.get("saml")

    assert named[saml.base_url] == "SSO", f"the default button name is {named[saml.base_url]!r}"
    assert named[configured.base_url] == CONFIGURED_NAME


# --------------------------------------------------------------------------- login request


def test_login_sends_the_browser_to_the_provider_with_a_login_request(saml, idp):
    request = login_request(saml, idp, Host="internal.example.com")

    authn = request.document
    assert authn.tag == f"{{{SAMLP}}}AuthnRequest"
    assert authn.get("Destination") == idp.sso_url
    assert authn.get("AssertionConsumerServiceURL") == acs_url(saml)
    assert authn.get("ProtocolBinding") == HTTP_POST
    assert request.issuer == default_entity_id(saml)


def test_a_provider_that_wants_signed_requests_gets_them_and_signs_people_in(configured, idp):
    idp.require_signed_requests(SERVICE_PROVIDER.certificate_pem)
    person = idp.sign_in_as()

    account = signed_in_user(configured)

    [request] = idp.login_requests()
    assert request.issuer == CONFIGURED_ENTITY_ID
    assert request.signature_valid_for(SERVICE_PROVIDER.certificate_pem)
    assert account["email"] == person.email


def test_a_provider_that_wants_signed_requests_without_an_sp_key_fails_on_the_sign_in_page(
    saml, idp
):
    idp.require_signed_requests(SERVICE_PROVIDER.certificate_pem)

    with httpx.Client(base_url=saml.base_url, follow_redirects=False, timeout=30) as browser:
        start = browser.get("/oauth/saml/login")

    landing = start.headers.get("location", "")
    assert start.is_redirect, f"login answered {start.status_code}: {start.text[:300]}"
    assert not landing.startswith(idp.sso_url), "an unsigned login request went to the provider"
    assert landing.startswith(f"{saml.base_url}/auth?"), f"the browser was sent to {landing}"
    error = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(landing).query)).get("error")
    assert error == PROVIDER_FAILED, f"the sign-in page was told to show {error!r}"


def test_while_the_provider_metadata_is_unreachable_no_one_signs_in(saml, idp):
    person = idp.sign_in_as()
    with started_login(saml) as (browser, request_id):
        genuine = idp.response(**addressed_to(saml), in_response_to=request_id)
        idp.metadata_outage = 503

        with httpx.Client(base_url=saml.base_url, follow_redirects=False, timeout=30) as fresh:
            start = fresh.get("/oauth/saml/login")
        posted = post_response(saml, genuine, browser=browser)
        idp.metadata_outage = None

        landing = start.headers.get("location", "")
        assert start.is_redirect, f"login answered {start.status_code}: {start.text[:300]}"
        assert landing.startswith(f"{saml.base_url}/auth?"), f"the browser was sent to {landing}"
        assert_sent_back_with(posted, saml, PROVIDER_FAILED)
        assert accounts_with(saml, person.email) == []
        # the same response is still good once the metadata is back
        recovered = post_response(saml, genuine, browser=browser)
        assert recovered.token, f"the response was spent by the failed attempt: {recovered.error}"


# --------------------------------------------------------------------------- signing in


def test_a_new_person_gets_an_account_and_comes_back_to_it(saml, idp):
    person = idp.sign_in_as(name="Ada Lovelace")

    first = sign_in(saml)

    assert first.token, f"the SAML sign-in failed: {first.error}"
    assert first.answer.status_code in (302, 303)
    landing = first.answer.headers["location"]
    assert landing == signed_in_landing(saml), f"the browser was sent to {landing}"
    account = session_user(saml, first.token)
    assert (account["email"], account["name"]) == (person.email, "Ada Lovelace")
    assert account["role"] == "pending", "a new account did not get the default user role"

    # a later sign-in, with the name changed at the provider, reaches the same account and stays
    # on this site whatever RelayState the post carries
    idp.sign_in_as(name_id=person.name_id, email=person.email, name="Ada King")
    with started_login(saml) as (browser, request_id):
        again = post_response(
            saml,
            idp.response(**addressed_to(saml), in_response_to=request_id),
            relay_state="https://elsewhere.example.com/",
            browser=browser,
        )
    assert again.token, f"the returning sign-in failed: {again.error}"
    landing = again.answer.headers["location"]
    assert landing == signed_in_landing(saml), f"the RelayState sent the browser to {landing}"
    assert session_user(saml, again.token)["id"] == account["id"]
    assert len(accounts_with(saml, person.email)) == 1


def _submit_same_origin_bounce(
    instance, browser: httpx.Client, answer: httpx.Response
) -> SamlSignIn:
    """Submit the auto-posting form the ACS returns when a cross-site post drops cookies."""
    assert answer.status_code == 200, (
        f"expected the same-origin repost form, got {answer.status_code}: {answer.text[:300]}"
    )
    page = etree.HTML(answer.text)
    form = page.find(".//form")
    assert form is not None, f"the ACS answer has no repost form: {answer.text[:300]}"
    fields = {
        element.get("name"): element.get("value") or ""
        for element in form.findall(".//input")
        if element.get("name")
    }
    resubmitted = browser.post(
        form.get("action") or "/oauth/saml/acs",
        data=fields,
        headers={"Origin": instance.base_url, "Referer": acs_url(instance)},
    )
    landing = urllib.parse.urlsplit(resubmitted.headers.get("location", ""))
    error = dict(urllib.parse.parse_qsl(landing.query)).get("error")
    return SamlSignIn(token=resubmitted.cookies.get("token"), error=error, answer=resubmitted)


def test_a_response_must_match_a_login_request_from_the_same_browser(saml, idp):
    # an unsolicited response has no InResponseTo and starts a real login instead of signing in
    unsolicited_person = idp.sign_in_as()
    unsolicited = post_response(saml, idp.response(**addressed_to(saml)))
    assert unsolicited.token is None, "an unsolicited response handed out a session"
    assert unsolicited.answer.status_code == 303
    assert unsolicited.answer.headers["location"] == f"{saml.base_url}/oauth/saml/login"
    assert accounts_with(saml, unsolicited_person.email) == []

    # a response for browser A's login request cannot sign in browser B, even after the repost
    person = idp.sign_in_as()
    with started_login(saml) as (originating_browser, request_id):
        genuine = idp.response(**addressed_to(saml), in_response_to=request_id)

        with browser_for(saml) as other_browser:
            first_try = post_response(saml, genuine, browser=other_browser)
            assert first_try.token is None, "another browser signed in without a matching request"
            reposted = _submit_same_origin_bounce(saml, other_browser, first_try.answer)
            assert_sent_back_with(reposted, saml, PROVIDER_FAILED)
        assert accounts_with(saml, person.email) == []

        # a cross-site post that drops SameSite cookies still completes once the originating browser
        # submits the same-origin repost form with its session cookie
        cross_site = post_response(saml, genuine)
        assert cross_site.token is None
        finished = _submit_same_origin_bounce(saml, originating_browser, cross_site.answer)
        assert finished.token, f"the same-origin repost failed to sign in: {finished.error}"
        assert session_user(saml, finished.token)["email"] == person.email


def test_an_email_nameid_stands_in_for_a_missing_email_attribute(saml, idp):
    address = f"nameid-{secrets.token_hex(4)}@example.com"
    named = idp.sign_in_as(name_id=address, name_id_format=EMAIL_ADDRESS, email=None)
    assert signed_in_user(saml)["email"] == address
    assert len(accounts_named(saml, named.attributes["name"])) == 1

    # with neither an email attribute nor an email NameID there is no one to sign in
    nobody = idp.sign_in_as(email=None)
    result = sign_in(saml)
    assert_sent_back_with(result, saml, PROVIDER_FAILED)
    assert accounts_named(saml, nobody.attributes["name"]) == []


def test_attributes_named_by_uri_map_through_the_claim_settings(saml, idp):
    address = f"uri-{secrets.token_hex(4)}@example.com"
    idp.sign_in_as(email=None, name=None, attributes={EMAIL_URI: address, NAME_URI: "Grace Hopper"})

    with oauth_settings(saml, OAUTH_EMAIL_CLAIM=EMAIL_URI, OAUTH_USERNAME_CLAIM=NAME_URI):
        account = signed_in_user(saml)

    assert (account["email"], account["name"]) == (address, "Grace Hopper")


# --------------------------------------------------------------------------- refused responses


def _forged_identity(assertion: etree._Element) -> str:
    """Point an assertion at another person; returns the address it now claims."""
    victim = f"victim-{secrets.token_hex(4)}@example.com"
    assertion.find(f".//{{{SAML}}}NameID").text = victim
    email = assertion.find(f".//{{{SAML}}}Attribute[@Name='email']/{{{SAML}}}AttributeValue")
    email.text = victim
    return victim


def _without_signature(assertion: etree._Element) -> etree._Element:
    for signature in assertion.findall(f"{{{DS}}}Signature"):
        assertion.remove(signature)
    return assertion


def changed_after_signing(idp, instance, request_id):
    document = idp.document(**addressed_to(instance), in_response_to=request_id)
    victim = _forged_identity(document.find(f"{{{SAML}}}Assertion"))
    return encode(document), [victim]


def unsigned_assertion_beside_the_signed_one(idp, instance, request_id):
    document = idp.document(**addressed_to(instance), in_response_to=request_id)
    signed = document.find(f"{{{SAML}}}Assertion")
    forged = _without_signature(copy.deepcopy(signed))
    forged.set("ID", f"_{secrets.token_hex(16)}")
    victim = _forged_identity(forged)
    signed.addprevious(forged)
    return encode(document), [victim]


def signed_assertion_hidden_in_an_unsigned_one(idp, instance, request_id):
    document = idp.document(**addressed_to(instance), in_response_to=request_id)
    signed = document.find(f"{{{SAML}}}Assertion")
    forged = _without_signature(copy.deepcopy(signed))
    forged.set("ID", f"_{secrets.token_hex(16)}")
    victim = _forged_identity(forged)
    signed.addprevious(forged)
    advice = etree.Element(f"{{{SAML}}}Advice")
    forged.find(f"{{{SAML}}}Conditions").addnext(advice)
    advice.append(signed)
    return encode(document), [victim]


def keyword_case(**bends):
    return lambda idp, instance, request_id: (
        idp.response(**{**addressed_to(instance), "in_response_to": request_id, **bends}),
        [],
    )


HOUR = 3600
REFUSED = {
    "unsigned": keyword_case(signature="none"),
    "only-the-response-signed": keyword_case(signature="response"),
    "signed-by-another-key": keyword_case(signature="foreign-key"),
    "changed-after-signing": changed_after_signing,
    "expired": keyword_case(
        issued=-HOUR,
        not_before=-HOUR,
        not_on_or_after=-HOUR / 2,
        conditions_not_on_or_after=-HOUR / 2,
    ),
    "bearer-confirmation-expired": keyword_case(issued=-HOUR, not_on_or_after=-HOUR / 2),
    "conditions-expired": keyword_case(issued=-HOUR, conditions_not_on_or_after=-HOUR / 2),
    "not-yet-valid": keyword_case(not_before=HOUR),
    "no-not-on-or-after": keyword_case(not_on_or_after=None, conditions_not_on_or_after=None),
    "not-on-or-after-only-on-conditions": keyword_case(not_on_or_after=None),
    "for-another-audience": keyword_case(audience="https://other-sp.example.com/metadata"),
    "for-another-recipient": keyword_case(recipient="https://other-sp.example.com/acs"),
    "for-another-destination": keyword_case(destination="https://other-sp.example.com/acs"),
    "from-another-issuer": keyword_case(issuer="https://other-idp.example.com"),
    "failed-status": keyword_case(status=REQUESTER),
    "unsigned-assertion-beside-the-signed-one": unsigned_assertion_beside_the_signed_one,
    "signed-assertion-inside-an-unsigned-one": signed_assertion_hidden_in_an_unsigned_one,
    "not-a-saml-response": lambda idp, instance, request_id: ("bm90IGEgU0FNTCByZXNwb25zZQ==", []),
}


@pytest.mark.parametrize("build", REFUSED.values(), ids=REFUSED.keys())
def test_a_forged_or_broken_response_signs_no_one_in(saml, idp, build):
    person = idp.sign_in_as()
    with started_login(saml) as (browser, request_id):
        value, claimed = build(idp, saml, request_id)
        refused = post_response(saml, value, browser=browser)

    assert_sent_back_with(refused, saml, PROVIDER_FAILED)
    for email in [person.email, *claimed]:
        assert accounts_with(saml, email) == [], f"the refused response created {email}"
    # the same person's genuine response does sign in
    assert signed_in_user(saml)["email"] == person.email


def test_a_replayed_assertion_signs_no_one_in(saml, idp):
    person = idp.sign_in_as()
    with started_login(saml) as (browser, request_id):
        captured = idp.document(**addressed_to(saml), in_response_to=request_id)

        first = post_response(saml, encode(captured), browser=browser)
        assert first.token, f"the genuine response was refused: {first.error}"
        # drop the auth cookie so the replay reaches the assertion check instead of CSRF origin
        browser.cookies.delete("token")

        replayed = post_response(saml, encode(captured), browser=browser)
        assert_sent_back_with(replayed, saml, PROVIDER_FAILED)

        # the captured signed assertion inside a fresh response is the same assertion
        rewrapped = idp.document(**addressed_to(saml), in_response_to=request_id, signature="none")
        rewrapped.remove(rewrapped.find(f"{{{SAML}}}Assertion"))
        rewrapped.append(copy.deepcopy(captured.find(f"{{{SAML}}}Assertion")))
        assert rewrapped.get("ID") != captured.get("ID")
        assert_sent_back_with(
            post_response(saml, encode(rewrapped), browser=browser), saml, PROVIDER_FAILED
        )
    assert len(accounts_with(saml, person.email)) == 1


@pytest.mark.parametrize("carrier", ["email-attribute", "email-nameid"])
def test_a_comment_inside_a_signed_address_cannot_reach_the_account_it_spells(saml, idp, carrier):
    """The provider signed `victim@example.com.attacker.example` for the attacker; a comment
    slipped in after `example.com` leaves the signature valid and must not cut the address."""
    victim = create_user(saml)
    attacker = f"{victim.email}.attacker.example"
    if carrier == "email-attribute":
        idp.sign_in_as(email=attacker)
        path = f".//{{{SAML}}}Attribute[@Name='email']/{{{SAML}}}AttributeValue"
    else:
        idp.sign_in_as(name_id=attacker, name_id_format=EMAIL_ADDRESS, email=None)
        path = f".//{{{SAML}}}NameID"
    with started_login(saml) as (browser, request_id):
        document = idp.document(**addressed_to(saml), in_response_to=request_id)
        carrying = document.find(path)
        carrying.text = victim.email
        carrying.append(etree.Comment(""))
        carrying[-1].tail = ".attacker.example"

        with oauth_settings(saml, OAUTH_MERGE_ACCOUNTS_BY_EMAIL=True):
            result = post_response(saml, encode(document), browser=browser)

    assert result.answer.headers.get("location") != f"{saml.base_url}/oauth/saml/login"
    if result.token:
        signed_in_as = session_user(saml, result.token)
        assert signed_in_as["id"] != victim.id, "the attacker signed in to the victim's account"
        assert signed_in_as["email"] == attacker
    [untouched] = accounts_with(saml, victim.email)
    assert untouched["oauth"] in (None, {}), f"the victim's account was linked: {untouched}"


# --------------------------------------------------------------------------- the OAuth settings


@pytest.mark.parametrize("merge", [True, False], ids=["merge-on", "merge-off"])
def test_an_existing_account_is_merged_by_email_only_when_merging_is_on(saml, idp, merge):
    existing = create_user(saml)
    idp.sign_in_as(email=existing.email)

    with oauth_settings(saml, OAUTH_MERGE_ACCOUNTS_BY_EMAIL=merge):
        result = sign_in(saml)

    if merge:
        assert result.token, f"the merge sign-in failed: {result.error}"
        assert session_user(saml, result.token)["id"] == existing.id
    else:
        assert_sent_back_with(result, saml, EMAIL_TAKEN)
    assert len(accounts_with(saml, existing.email)) == 1


def test_with_oauth_sign_up_off_only_known_people_sign_in(saml, idp):
    known = idp.sign_in_as()
    account = signed_in_user(saml)

    with oauth_settings(saml, ENABLE_OAUTH_SIGNUP=False):
        idp.sign_in_as(name_id=known.name_id, email=known.email)
        returning = sign_in(saml)
        newcomer = idp.sign_in_as()
        refused = sign_in(saml)

    assert returning.token, f"a known person was refused with sign-up off: {returning.error}"
    assert session_user(saml, returning.token)["id"] == account["id"]
    assert_sent_back_with(refused, saml, ACCESS_PROHIBITED)
    assert accounts_with(saml, newcomer.email) == []


def test_with_sso_turned_off_saml_signs_no_one_in(saml, idp):
    person = idp.sign_in_as()
    with started_login(saml) as (browser, request_id):
        genuine = idp.response(**addressed_to(saml), in_response_to=request_id)

        with oauth_settings(saml, ENABLE_OAUTH=False):
            with httpx.Client(base_url=saml.base_url, timeout=30) as anonymous:
                providers = anonymous.get("/api/config").json()["oauth"]["providers"]
                login = anonymous.get("/oauth/saml/login", follow_redirects=False)
            posted = post_response(saml, genuine, browser=browser)

    assert "saml" not in providers, "the sign-in page still offers SAML"
    assert not login.headers.get("location", "").startswith(idp.sso_url)
    assert posted.token is None, "a response was accepted with SSO turned off"
    assert accounts_with(saml, person.email) == []


@pytest.mark.parametrize(
    ("roles", "expected"),
    [(["staff", "admin"], "admin"), ("user", "user"), (["staff"], None)],
    ids=["multi-valued-admin", "single-user", "no-allowed-role"],
)
def test_a_roles_attribute_sets_the_role(saml, idp, roles, expected):
    person = idp.sign_in_as(attributes={ROLE_URI: roles})

    with oauth_settings(
        saml,
        ENABLE_OAUTH_ROLE_MANAGEMENT=True,
        OAUTH_ROLES_CLAIM=ROLE_URI,
        OAUTH_ALLOWED_ROLES="user,admin",
        OAUTH_ADMIN_ROLES="admin",
    ):
        result = sign_in(saml)

    if expected is None:
        assert_sent_back_with(result, saml, ACCESS_PROHIBITED)
        assert accounts_with(saml, person.email) == []
        return
    assert result.token, f"the SAML sign-in failed: {result.error}"
    assert session_user(saml, result.token)["role"] == expected


def test_a_groups_attribute_sets_the_memberships(saml, idp):
    with (
        group_named(saml, f"red-{secrets.token_hex(3)}") as red,
        group_named(saml, f"blue-{secrets.token_hex(3)}") as blue,
        oauth_settings(saml, ENABLE_OAUTH_GROUP_MANAGEMENT=True, OAUTH_GROUP_CLAIM=GROUPS_URI),
    ):
        person = idp.sign_in_as(attributes={GROUPS_URI: [red["name"], blue["name"]]})
        account = signed_in_user(saml)
        both = (
            account["id"] in group_member_ids(saml, red),
            account["id"] in group_member_ids(saml, blue),
        )

        # one value is a single group, and leaving blue out takes the account out of it
        idp.sign_in_as(
            name_id=person.name_id, email=person.email, attributes={GROUPS_URI: [red["name"]]}
        )
        signed_in_user(saml)
        only_red = (
            account["id"] in group_member_ids(saml, red),
            account["id"] in group_member_ids(saml, blue),
        )

    assert both == (True, True), "a multi-valued groups attribute did not join both groups"
    assert only_red == (True, False), f"a single-valued groups attribute left {only_red}"


# --------------------------------------------------------------------------- provider keys


def test_a_rotated_provider_key_works_without_a_restart(saml, idp):
    retired = idp.rotate_key()
    person = idp.sign_in_as()

    assert signed_in_user(saml)["email"] == person.email

    stale = idp.sign_in_as()
    refused = post_response(saml, idp.response(**addressed_to(saml), signer=retired))
    assert_sent_back_with(refused, saml, PROVIDER_FAILED)
    assert accounts_with(saml, stale.email) == []


def test_an_assertion_encrypted_for_the_service_provider_signs_in(configured, idp):
    idp.encrypt_assertions_for(SERVICE_PROVIDER.certificate_pem)
    person = idp.sign_in_as()

    assert signed_in_user(configured)["email"] == person.email

    # encrypted for a key this service provider does not hold
    stranger = idp.sign_in_as()
    unreadable = idp.response(
        **addressed_to(configured, CONFIGURED_ENTITY_ID),
        encrypt_for=new_key_pair("other-sp.example.com").certificate_pem,
    )
    assert_sent_back_with(post_response(configured, unreadable), configured, PROVIDER_FAILED)
    assert accounts_with(configured, stranger.email) == []


# --------------------------------------------------------------------------- XML hardening


XENC = "http://www.w3.org/2001/04/xmlenc#"
DSIG11 = "http://www.w3.org/2009/xmldsig11#"
RETRIEVAL_ENCRYPTED_KEY = "http://www.w3.org/2001/04/xmlenc#EncryptedKey"
IDENTITY_XSLT = (
    b'<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">'
    b'<xsl:template match="@*|node()"><xsl:copy><xsl:apply-templates select="@*|node()"/>'
    b"</xsl:copy></xsl:template></xsl:stylesheet>"
)


def _sign_assertion_with(assertion: etree._Element, signer, kind: str) -> None:
    """Sign `assertion` with the real IdP key using a shape SAMLResponse must refuse."""
    signature = xmlsec.template.create(
        assertion,
        xmlsec.constants.TransformExclC14N,
        xmlsec.constants.TransformRsaSha256,
        ns="ds",
    )
    assertion.find(f"{{{SAML}}}Issuer").addnext(signature)
    uri = f"#{assertion.get('ID')}"
    if kind == "multiple-references":
        for _ in range(2):
            reference = xmlsec.template.add_reference(
                signature, xmlsec.constants.TransformSha256, uri=uri
            )
            xmlsec.template.add_transform(reference, xmlsec.constants.TransformEnveloped)
    else:
        reference = xmlsec.template.add_reference(
            signature, xmlsec.constants.TransformSha256, uri=uri
        )
        xmlsec.template.add_transform(reference, xmlsec.constants.TransformEnveloped)
        if kind == "xpath-transform":
            transform = xmlsec.template.add_transform(reference, xmlsec.constants.TransformXPath)
            etree.SubElement(transform, f"{{{DS}}}XPath").text = "true()"
        elif kind == "xslt-transform":
            transform = xmlsec.template.add_transform(reference, xmlsec.constants.TransformXslt)
            transform.append(etree.fromstring(IDENTITY_XSLT))
        elif kind == "too-many-transforms":
            xmlsec.template.add_transform(reference, xmlsec.constants.TransformExclC14N)
            xmlsec.template.add_transform(reference, xmlsec.constants.TransformExclC14N)
    xmlsec.template.add_x509_data(xmlsec.template.ensure_key_info(signature))
    xmlsec.tree.add_ids(assertion, ["ID"])
    key = xmlsec.Key.from_memory(signer.key_pem, xmlsec.constants.KeyDataFormatPem)
    key.load_cert_from_memory(signer.certificate_pem, xmlsec.constants.KeyDataFormatPem)
    context = xmlsec.SignatureContext()
    context.key = key
    context.sign(signature)


def _encrypted_with_sibling_key(idp: SamlIdp, instance, request_id: str) -> etree._Element:
    """An encrypted response whose sibling EncryptedKey is referenced by #enc-key."""
    document = idp.document(
        **addressed_to(instance, CONFIGURED_ENTITY_ID),
        in_response_to=request_id,
        encrypt_for=SERVICE_PROVIDER.certificate_pem,
    )
    document = etree.fromstring(etree.tostring(document))
    encrypted_assertion = document.find(f"{{{SAML}}}EncryptedAssertion")
    encrypted_data = encrypted_assertion.find(f"{{{XENC}}}EncryptedData")
    key_info = encrypted_data.find(f"{{{DS}}}KeyInfo")
    encrypted_key = key_info.find(f"{{{XENC}}}EncryptedKey")
    encrypted_key.set("Id", "enc-key")
    key_info.remove(encrypted_key)
    encrypted_assertion.append(encrypted_key)
    etree.SubElement(
        key_info,
        f"{{{DS}}}RetrievalMethod",
        URI="#enc-key",
        Type=RETRIEVAL_ENCRYPTED_KEY,
    )
    return document


@pytest.mark.parametrize(
    "kind",
    ["xpath-transform", "xslt-transform", "too-many-transforms", "multiple-references"],
)
def test_a_signature_with_disallowed_transforms_or_references_is_refused(saml, idp, kind):
    """Regression test for 042a1b8e28: signatures with unsafe transforms or references fail."""
    person = idp.sign_in_as()
    with started_login(saml) as (browser, request_id):
        document = idp.document(**addressed_to(saml), in_response_to=request_id, signature="none")
        _sign_assertion_with(document.find(f"{{{SAML}}}Assertion"), idp.signer, kind)
        refused = post_response(saml, encode(document), browser=browser)

    assert_sent_back_with(refused, saml, PROVIDER_FAILED)
    assert accounts_with(saml, person.email) == []


def test_an_encrypted_assertion_with_disallowed_signature_transform_is_refused(configured, idp):
    """Regression test for 042a1b8e28: transforms inside a decrypted assertion are checked too."""
    person = idp.sign_in_as()
    with started_login(configured) as (browser, request_id):
        document = idp.document(
            **addressed_to(configured, CONFIGURED_ENTITY_ID),
            in_response_to=request_id,
            signature="none",
        )
        assertion = document.find(f"{{{SAML}}}Assertion")
        _sign_assertion_with(assertion, idp.signer, "xpath-transform")
        encrypt(assertion, SERVICE_PROVIDER.certificate_pem)
        refused = post_response(configured, encode(document), browser=browser)

    assert_sent_back_with(refused, configured, PROVIDER_FAILED)
    assert accounts_with(configured, person.email) == []


def test_encrypted_assertion_refuses_cipher_references_and_unsafe_key_references(configured, idp):
    """Regression test for 042a1b8e28 and #37306 (0dbb775bb5): encrypted XML hardening."""
    # Nearby: a clean same-document #enc-key RetrievalMethod with no child elements signs in.
    clean_person = idp.sign_in_as()
    with started_login(configured) as (browser, request_id):
        clean_doc = _encrypted_with_sibling_key(idp, configured, request_id)
        signed = post_response(configured, encode(clean_doc), browser=browser)
    assert signed.token, f"a valid same-document RetrievalMethod failed: {signed.error}"
    assert session_user(configured, signed.token)["email"] == clean_person.email

    with listening() as probe:
        # 1. RetrievalMethod carrying a child element (even with an allowed C14N transform).
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = _encrypted_with_sibling_key(idp, configured, request_id)
            rm = doc.find(f".//{{{DS}}}RetrievalMethod")
            transforms = etree.SubElement(rm, f"{{{DS}}}Transforms")
            etree.SubElement(
                transforms,
                f"{{{DS}}}Transform",
                Algorithm="http://www.w3.org/2001/10/xml-exc-c14n#",
            )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        # 2. More than 10 key references (11 same-document #enc-key RetrievalMethods).
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = _encrypted_with_sibling_key(idp, configured, request_id)
            key_info = doc.find(f".//{{{XENC}}}EncryptedData/{{{DS}}}KeyInfo")
            for _ in range(10):
                etree.SubElement(
                    key_info,
                    f"{{{DS}}}RetrievalMethod",
                    URI="#enc-key",
                    Type=RETRIEVAL_ENCRYPTED_KEY,
                )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        # 3. External RetrievalMethod URI alongside a working EncryptedKey.
        probe.route("GET", "/key", (200, {"Content-Type": "application/xml"}, b"<empty/>"))
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = idp.document(
                **addressed_to(configured, CONFIGURED_ENTITY_ID),
                in_response_to=request_id,
                encrypt_for=SERVICE_PROVIDER.certificate_pem,
            )
            doc = etree.fromstring(etree.tostring(doc))
            key_info = doc.find(f".//{{{XENC}}}EncryptedData/{{{DS}}}KeyInfo")
            etree.SubElement(
                key_info,
                f"{{{DS}}}RetrievalMethod",
                URI=f"{probe.base_url}/key",
                Type=RETRIEVAL_ENCRYPTED_KEY,
            )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        # 4. External KeyInfoReference URI alongside a working EncryptedKey.
        probe.route("GET", "/keyinfo", (200, {"Content-Type": "application/xml"}, b"<empty/>"))
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = idp.document(
                **addressed_to(configured, CONFIGURED_ENTITY_ID),
                in_response_to=request_id,
                encrypt_for=SERVICE_PROVIDER.certificate_pem,
            )
            doc = etree.fromstring(etree.tostring(doc))
            key_info = doc.find(f".//{{{XENC}}}EncryptedData/{{{DS}}}KeyInfo")
            etree.SubElement(
                key_info, f"{{{DSIG11}}}KeyInfoReference", URI=f"{probe.base_url}/keyinfo"
            )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        # 5. External xenc:CipherReference instead of CipherValue.
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = idp.document(
                **addressed_to(configured, CONFIGURED_ENTITY_ID),
                in_response_to=request_id,
                encrypt_for=SERVICE_PROVIDER.certificate_pem,
            )
            doc = etree.fromstring(etree.tostring(doc))
            cipher_data = doc.find(f".//{{{XENC}}}EncryptedData/{{{XENC}}}CipherData")
            cipher_value = cipher_data.find(f"{{{XENC}}}CipherValue")
            raw_cipher = base64.b64decode(cipher_value.text)
            probe.route(
                "GET", "/cipher", (200, {"Content-Type": "application/octet-stream"}, raw_cipher)
            )
            cipher_data.remove(cipher_value)
            etree.SubElement(
                cipher_data, f"{{{XENC}}}CipherReference", URI=f"{probe.base_url}/cipher"
            )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        # 6. Disallowed transform placed inside EncryptedData before decryption.
        person = idp.sign_in_as()
        with started_login(configured) as (browser, request_id):
            doc = idp.document(
                **addressed_to(configured, CONFIGURED_ENTITY_ID),
                in_response_to=request_id,
                encrypt_for=SERVICE_PROVIDER.certificate_pem,
            )
            doc = etree.fromstring(etree.tostring(doc))
            key_info = doc.find(f".//{{{XENC}}}EncryptedData/{{{DS}}}KeyInfo")
            etree.SubElement(
                key_info,
                f"{{{DS}}}Transform",
                Algorithm="http://www.w3.org/TR/1999/REC-xslt-19991116",
            )
            assert_sent_back_with(
                post_response(configured, encode(doc), browser=browser), configured, PROVIDER_FAILED
            )
        assert accounts_with(configured, person.email) == []

        assert probe.received == [], (
            f"Open WebUI fetched external XML references before rejecting them: {probe.received}"
        )
