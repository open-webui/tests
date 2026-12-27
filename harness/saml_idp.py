"""A fake SAML 2.0 identity provider that signs real responses, and the sign-in flow that uses it.

`serving_idp()` publishes the provider's metadata (its entity ID, a single sign-on URL with the
HTTP-Redirect binding and its signing certificate) on a local listener. A test says who signs in
next with `sign_in_as(...)`: the NameID and the attributes, a list for a multi-valued one.

The single sign-on URL reads the login request, records it and answers with the page a real
provider shows once the person is through: a form that posts the signed response to the ACS URL
the request named, with the request's RelayState. `require_signed_requests(certificate)` makes
the metadata ask for signed login requests and the sign-on URL refuse one the service provider
did not sign with that certificate. `encrypt_assertions_for(certificate)` encrypts each
assertion for the service provider holding that certificate's key. `rotate_key()` signs with new
key material from then on and publishes only the new certificate, as a provider rotating its
key, and `metadata_outage` makes the metadata answer that status, as a provider that is down.

`response(...)` builds a response outside that flow, for a test to post to the ACS URL itself.
Its keywords bend it the ways a forged or stale response would: who signed what (`signature`),
the issuer, audience, recipient, destination, status and the validity window, all relative to
now. `document(...)` returns the same response as XML for a test to tamper with after signing,
and `encode` turns it into the posted form value.

`saml_env(idp)` is the environment that points an instance at it, `sign_in(instance)` walks the
browser's path from "Continue with ..." through the provider and back, and `post_response`
posts a response to the ACS URL the way the provider's page does.
"""

from __future__ import annotations

import base64
import datetime
import html
import re
import secrets
import threading
import urllib.parse
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import httpx
import pytest
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.x509.oid import NameOID
from lxml import etree

from harness.instance import LaunchedInstance
from harness.listener import Listener, ReceivedRequest, listening, text_answer

xmlsec = pytest.importorskip(
    "xmlsec", reason="xmlsec signs the fake provider's responses (installed with python3-saml)"
)

SAMLP = "urn:oasis:names:tc:SAML:2.0:protocol"
SAML = "urn:oasis:names:tc:SAML:2.0:assertion"
MD = "urn:oasis:names:tc:SAML:2.0:metadata"
DS = "http://www.w3.org/2000/09/xmldsig#"

SUCCESS = "urn:oasis:names:tc:SAML:2.0:status:Success"
REQUESTER = "urn:oasis:names:tc:SAML:2.0:status:Requester"
PERSISTENT = "urn:oasis:names:tc:SAML:2.0:nameid-format:persistent"
EMAIL_ADDRESS = "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress"
BEARER = "urn:oasis:names:tc:SAML:2.0:cm:bearer"
HTTP_POST = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST"
HTTP_REDIRECT = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect"
RSA_SHA256 = "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256"
SIGNATURE_ALGORITHMS = {
    RSA_SHA256: hashes.SHA256(),
    "http://www.w3.org/2000/09/xmldsig#rsa-sha1": hashes.SHA1(),
}


@dataclass
class KeyPair:
    key_pem: bytes
    certificate_pem: bytes

    @property
    def certificate_body(self) -> str:
        """The certificate in PEM form without the header lines, as metadata and env carry it."""
        lines = self.certificate_pem.decode().strip().splitlines()
        return "".join(line for line in lines if not line.startswith("-----"))


def new_key_pair(common_name: str = "saml.example.com") -> KeyPair:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    key_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return KeyPair(key_pem, certificate.public_bytes(serialization.Encoding.PEM))


def _instant(offset_seconds: float = 0) -> str:
    moment = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
        seconds=offset_seconds
    )
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_id() -> str:
    return f"_{secrets.token_hex(16)}"


def _child(
    parent: etree._Element, tag: str, text: str | None = None, **attributes
) -> etree._Element:
    present = {name: value for name, value in attributes.items() if value is not None}
    element = etree.SubElement(parent, tag, present)
    if text is not None:
        element.text = text
    return element


def sign(element: etree._Element, signer: KeyPair) -> None:
    """An enveloped RSA-SHA256 signature over `element`, placed after its Issuer, with the cert."""
    signature = xmlsec.template.create(
        element, xmlsec.constants.TransformExclC14N, xmlsec.constants.TransformRsaSha256, ns="ds"
    )
    element.find(f"{{{SAML}}}Issuer").addnext(signature)
    reference = xmlsec.template.add_reference(
        signature, xmlsec.constants.TransformSha256, uri=f"#{element.get('ID')}"
    )
    xmlsec.template.add_transform(reference, xmlsec.constants.TransformEnveloped)
    xmlsec.template.add_transform(reference, xmlsec.constants.TransformExclC14N)
    xmlsec.template.add_x509_data(xmlsec.template.ensure_key_info(signature))
    xmlsec.tree.add_ids(element, ["ID"])
    key = xmlsec.Key.from_memory(signer.key_pem, xmlsec.constants.KeyDataFormatPem)
    key.load_cert_from_memory(signer.certificate_pem, xmlsec.constants.KeyDataFormatPem)
    context = xmlsec.SignatureContext()
    context.key = key
    context.sign(signature)


def encrypt(assertion: etree._Element, certificate_pem: bytes) -> None:
    """Replace `assertion` with an EncryptedAssertion only that certificate's key can open."""
    wrapper = etree.Element(f"{{{SAML}}}EncryptedAssertion")
    assertion.addprevious(wrapper)
    wrapper.append(assertion)
    template = xmlsec.template.encrypted_data_create(
        wrapper,
        xmlsec.constants.TransformAes128Cbc,
        type=xmlsec.constants.TypeEncElement,
        ns="xenc",
    )
    xmlsec.template.encrypted_data_ensure_cipher_value(template)
    key_info = xmlsec.template.encrypted_data_ensure_key_info(template, ns="ds")
    encrypted_key = xmlsec.template.add_encrypted_key(key_info, xmlsec.constants.TransformRsaOaep)
    xmlsec.template.encrypted_data_ensure_cipher_value(encrypted_key)
    manager = xmlsec.KeysManager()
    manager.add_key(xmlsec.Key.from_memory(certificate_pem, xmlsec.constants.KeyDataFormatCertPem))
    context = xmlsec.EncryptionContext(manager)
    context.key = xmlsec.Key.generate(
        xmlsec.constants.KeyDataAes, 128, xmlsec.constants.KeyDataTypeSession
    )
    context.encrypt_xml(template, assertion)


def encode(document: etree._Element) -> str:
    """The SAMLResponse form value for a response document."""
    return base64.b64encode(etree.tostring(document)).decode()


@dataclass
class Person:
    name_id: str
    name_id_format: str
    attributes: dict[str, str | list[str]]

    @property
    def email(self) -> str | None:
        email = self.attributes.get("email")
        return email if isinstance(email, str) else None


@dataclass
class LoginRequest:
    """A login request the provider's single sign-on URL got, as the browser brought it."""

    query: dict[str, str]
    raw_query: str
    document: etree._Element

    @property
    def issuer(self) -> str:
        return self.document.findtext(f"{{{SAML}}}Issuer")

    def signature_valid_for(self, certificate_pem: bytes) -> bool:
        """Whether the HTTP-Redirect signature verifies with that certificate's key."""
        if "Signature" not in self.query or self.query.get("SigAlg") not in SIGNATURE_ALGORITHMS:
            return False
        raw = dict(part.split("=", 1) for part in self.raw_query.split("&") if "=" in part)
        signed = "&".join(
            f"{name}={raw[name]}" for name in ("SAMLRequest", "RelayState", "SigAlg") if name in raw
        )
        public_key = x509.load_pem_x509_certificate(certificate_pem).public_key()
        try:
            public_key.verify(
                base64.b64decode(self.query["Signature"]),
                signed.encode(),
                padding.PKCS1v15(),
                SIGNATURE_ALGORITHMS[self.query["SigAlg"]],
            )
        except InvalidSignature:
            return False
        return True


def read_login_request(received: ReceivedRequest) -> LoginRequest:
    raw_query = urllib.parse.urlsplit(received.path).query
    query = dict(urllib.parse.parse_qsl(raw_query))
    deflated = base64.b64decode(query["SAMLRequest"])
    return LoginRequest(query, raw_query, etree.fromstring(zlib.decompress(deflated, -15)))


def auto_post_form(action: str, fields: dict[str, str]) -> str:
    inputs = "".join(
        f'<input type="hidden" name="{name}" value="{html.escape(value)}"/>'
        for name, value in fields.items()
    )
    return (
        '<!doctype html><html><body onload="document.forms[0].submit()">'
        f'<form method="post" action="{html.escape(action)}">{inputs}'
        "<noscript><button>Continue</button></noscript></form></body></html>"
    )


def read_auto_post_form(page: str) -> tuple[str, dict[str, str]]:
    action = re.search(r'<form method="post" action="([^"]*)"', page)
    assert action, f"the provider's page has no form to post: {page[:300]}"
    fields = re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"', page)
    return html.unescape(action.group(1)), {name: html.unescape(value) for name, value in fields}


@dataclass
class SamlIdp:
    listener: Listener
    signer: KeyPair = field(default_factory=new_key_pair)
    person: Person | None = None
    signed_requests_from: bytes | None = None  # the SP certificate a login request must verify with
    encrypt_for: bytes | None = None  # the SP certificate assertions are encrypted for
    metadata_outage: int | None = None  # the status the metadata answers while set
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def base_url(self) -> str:
        return self.listener.base_url

    @property
    def entity_id(self) -> str:
        return f"{self.base_url}/idp"

    @property
    def metadata_url(self) -> str:
        return f"{self.base_url}/metadata.xml"

    @property
    def sso_url(self) -> str:
        return f"{self.base_url}/sso"

    def reset(self) -> None:
        """Forget the recorded requests and the SP-specific switches; script a fresh person."""
        with self.listener.lock:
            self.listener.received.clear()
        self.signed_requests_from = None
        self.encrypt_for = None
        self.metadata_outage = None
        self.sign_in_as()

    def sign_in_as(
        self,
        *,
        name_id: str | None = None,
        name_id_format: str = PERSISTENT,
        attributes: dict | None = None,
        **named,
    ) -> Person:
        """Script the next sign-in; unset `email` and `name` get fresh unique values.

        `named` and `attributes` (for names that are URIs) are the attribute statement; a list is
        a multi-valued attribute and None leaves the attribute out.
        """
        suffix = secrets.token_hex(4)
        values = {"email": f"saml-{suffix}@example.com", "name": f"SAML {suffix}"}
        values.update(named)
        values.update(attributes or {})
        person = Person(
            name_id=name_id or f"saml-{suffix}",
            name_id_format=name_id_format,
            attributes={name: value for name, value in values.items() if value is not None},
        )
        self.person = person
        return person

    def rotate_key(self) -> KeyPair:
        """Sign with a new key from now on and publish only its certificate; returns the old one."""
        with self.lock:
            retired, self.signer = self.signer, new_key_pair()
        return retired

    def require_signed_requests(self, certificate_pem: bytes) -> None:
        self.signed_requests_from = certificate_pem

    def encrypt_assertions_for(self, certificate_pem: bytes) -> None:
        self.encrypt_for = certificate_pem

    def login_requests(self) -> list[LoginRequest]:
        return [read_login_request(received) for received in self.listener.requests_to("/sso")]

    def metadata(self) -> str:
        wants_signed = "true" if self.signed_requests_from else "false"
        return (
            f'<md:EntityDescriptor xmlns:md="{MD}" xmlns:ds="{DS}" entityID="{self.entity_id}">'
            f'<md:IDPSSODescriptor protocolSupportEnumeration="{SAMLP}" '
            f'WantAuthnRequestsSigned="{wants_signed}">'
            '<md:KeyDescriptor use="signing"><ds:KeyInfo><ds:X509Data><ds:X509Certificate>'
            f"{self.signer.certificate_body}"
            "</ds:X509Certificate></ds:X509Data></ds:KeyInfo></md:KeyDescriptor>"
            f'<md:SingleSignOnService Binding="{HTTP_REDIRECT}" Location="{self.sso_url}"/>'
            "</md:IDPSSODescriptor></md:EntityDescriptor>"
        )

    def document(
        self,
        *,
        acs_url: str,
        audience: str,
        person: Person | None = None,
        in_response_to: str | None = None,
        signature: str = "assertion",
        signer: KeyPair | None = None,
        issuer: str | None = None,
        status: str = SUCCESS,
        recipient: str | None = None,
        destination: str | None = None,
        issued: float = 0,
        not_before: float | None = -60,
        not_on_or_after: float | None = 300,
        conditions_not_on_or_after: float | None = 300,
        encrypt_for: bytes | None = None,
    ) -> etree._Element:
        """A response for `person`, signed as `signature` says.

        `signature` is `assertion` (the assertion signed, as most providers do), `response` (only
        the response around it), `both`, `none` or `foreign-key` (the assertion signed by a key
        the provider never published, its certificate in the signature). Times are seconds
        from now; None leaves that attribute out.
        """
        person = person or self.person
        signer = signer or self.signer
        issuer = issuer or self.entity_id
        response = etree.Element(
            f"{{{SAMLP}}}Response",
            nsmap={"samlp": SAMLP, "saml": SAML},
            ID=_new_id(),
            Version="2.0",
            IssueInstant=_instant(issued),
            Destination=destination or acs_url,
        )
        if in_response_to:
            response.set("InResponseTo", in_response_to)
        _child(response, f"{{{SAML}}}Issuer", issuer)
        status_element = _child(response, f"{{{SAMLP}}}Status")
        _child(status_element, f"{{{SAMLP}}}StatusCode", Value=status)
        if status != SUCCESS:
            _child(status_element, f"{{{SAMLP}}}StatusMessage", "the person was not let in")

        assertion = _child(
            response,
            f"{{{SAML}}}Assertion",
            ID=_new_id(),
            Version="2.0",
            IssueInstant=_instant(issued),
        )
        _child(assertion, f"{{{SAML}}}Issuer", issuer)
        subject = _child(assertion, f"{{{SAML}}}Subject")
        _child(subject, f"{{{SAML}}}NameID", person.name_id, Format=person.name_id_format)
        confirmation = _child(subject, f"{{{SAML}}}SubjectConfirmation", Method=BEARER)
        _child(
            confirmation,
            f"{{{SAML}}}SubjectConfirmationData",
            NotOnOrAfter=None if not_on_or_after is None else _instant(not_on_or_after),
            Recipient=recipient or acs_url,
            InResponseTo=in_response_to,
        )
        conditions = _child(
            assertion,
            f"{{{SAML}}}Conditions",
            NotBefore=None if not_before is None else _instant(not_before),
            NotOnOrAfter=(
                None if conditions_not_on_or_after is None else _instant(conditions_not_on_or_after)
            ),
        )
        restriction = _child(conditions, f"{{{SAML}}}AudienceRestriction")
        _child(restriction, f"{{{SAML}}}Audience", audience)
        statement = _child(
            assertion,
            f"{{{SAML}}}AuthnStatement",
            AuthnInstant=_instant(issued),
            SessionIndex=_new_id(),
        )
        context = _child(statement, f"{{{SAML}}}AuthnContext")
        _child(
            context,
            f"{{{SAML}}}AuthnContextClassRef",
            "urn:oasis:names:tc:SAML:2.0:ac:classes:PasswordProtectedTransport",
        )
        if person.attributes:
            attributes = _child(assertion, f"{{{SAML}}}AttributeStatement")
            for name, value in person.attributes.items():
                attribute = _child(attributes, f"{{{SAML}}}Attribute", Name=name)
                for single in value if isinstance(value, list) else [value]:
                    _child(attribute, f"{{{SAML}}}AttributeValue", str(single))

        if signature in ("assertion", "both"):
            sign(assertion, signer)
        elif signature == "foreign-key":
            sign(assertion, new_key_pair("forger.example.com"))
        if encrypt_for:
            encrypt(assertion, encrypt_for)
        if signature in ("response", "both"):
            sign(response, signer)
        return response

    def response(self, **options) -> str:
        """`document(...)` as the posted SAMLResponse value."""
        return encode(self.document(**options))

    def answer_metadata(self, _received: ReceivedRequest):
        if self.metadata_outage:
            return text_answer("the provider is down", "text/plain", self.metadata_outage)
        return text_answer(self.metadata(), "application/xml")

    def answer_login(self, received: ReceivedRequest):
        """The single sign-on URL: the person is through at once, the page posts the response."""
        request = read_login_request(received)
        if self.signed_requests_from and not request.signature_valid_for(self.signed_requests_from):
            return text_answer("this provider only takes signed login requests", status=400)
        acs_url = request.document.get("AssertionConsumerServiceURL")
        response = self.response(
            acs_url=acs_url,
            audience=request.issuer,
            in_response_to=request.document.get("ID"),
            encrypt_for=self.encrypt_for,
        )
        fields = {"SAMLResponse": response}
        if "RelayState" in request.query:
            fields["RelayState"] = request.query["RelayState"]
        return text_answer(auto_post_form(acs_url, fields))


@contextmanager
def serving_idp() -> Iterator[SamlIdp]:
    """A provider on a local listener, for the length of the block."""
    with listening() as listener:
        idp = SamlIdp(listener)
        listener.route("GET", "/metadata.xml", idp.answer_metadata)
        listener.route("GET", "/sso", idp.answer_login)
        idp.reset()
        yield idp


def saml_env(idp: SamlIdp, **settings: str) -> dict[str, str]:
    """Env for an instance whose SAML sign-in goes through `idp` and may create accounts."""
    return {"SAML_IDP_METADATA_URL": idp.metadata_url, "ENABLE_OAUTH_SIGNUP": "true", **settings}


def acs_url(instance: LaunchedInstance) -> str:
    return f"{instance.base_url}/oauth/saml/acs"


def default_entity_id(instance: LaunchedInstance) -> str:
    return f"{instance.base_url}/oauth/saml/metadata"


@dataclass
class SamlSignIn:
    token: str | None  # the session token the ACS URL set, None when the sign-in failed
    error: str | None  # the error the sign-in page was sent to show
    answer: httpx.Response  # what the ACS URL answered the posted response with


def browser_for(instance: LaunchedInstance) -> httpx.Client:
    """A cookie-keeping client that stops at every redirect, like a browser we can inspect."""
    return httpx.Client(base_url=instance.base_url, follow_redirects=False, timeout=60.0)


@contextmanager
def started_login(instance: LaunchedInstance) -> Iterator[tuple[httpx.Client, str]]:
    """Start /oauth/saml/login in a fresh browser and yield it with the login request's ID."""
    with browser_for(instance) as browser:
        start = browser.get("/oauth/saml/login")
        assert start.is_redirect, f"SAML login did not redirect: {start.status_code} {start.text}"
        raw_query = urllib.parse.urlsplit(start.headers["location"]).query
        query = dict(urllib.parse.parse_qsl(raw_query))
        document = etree.fromstring(zlib.decompress(base64.b64decode(query["SAMLRequest"]), -15))
        request_id = document.get("ID")
        assert request_id, "the login request carried no ID"
        yield browser, request_id


def post_response(
    instance: LaunchedInstance,
    saml_response: str,
    *,
    relay_state: str | None = None,
    browser: httpx.Client | None = None,
) -> SamlSignIn:
    """Post a response to the ACS URL as the provider's page does, and read where it leads."""
    if browser is None:
        with browser_for(instance) as own:
            return post_response(instance, saml_response, relay_state=relay_state, browser=own)
    fields = {"SAMLResponse": saml_response}
    if relay_state is not None:
        fields["RelayState"] = relay_state
    answer = browser.post("/oauth/saml/acs", data=fields)
    landing = urllib.parse.urlsplit(answer.headers.get("location", ""))
    error = dict(urllib.parse.parse_qsl(landing.query)).get("error")
    return SamlSignIn(token=answer.cookies.get("token"), error=error, answer=answer)


def sign_in(instance: LaunchedInstance, browser: httpx.Client | None = None) -> SamlSignIn:
    """Press "Continue with ...": Open WebUI, the provider's sign-on page, its post back."""
    if browser is None:
        with browser_for(instance) as own:
            return sign_in(instance, own)
    start = browser.get("/oauth/saml/login")
    assert start.is_redirect, f"SAML login did not redirect: {start.status_code} {start.text}"
    page = httpx.get(start.headers["location"], timeout=30.0)
    assert page.status_code == 200, f"the provider refused the login request: {page.text}"
    action, fields = read_auto_post_form(page.text)
    assert action == acs_url(instance), f"the provider was told to post to {action}"
    return post_response(
        instance, fields["SAMLResponse"], relay_state=fields.get("RelayState"), browser=browser
    )
