"""Journey: external secret references resolve at use time without leaking or blocking the app.

Admins can store secret manager references (AWS Secrets Manager, Azure Key Vault, Google Secret
Manager and files under `/run/secrets`) in settings instead of plain credentials. `/api/config`
advertises the configured `secret_providers` to admins only so the settings UI recognizes them.
Stored references stay raw in admin config reads and exports, resolve only when an outbound call
needs the credential, strip trailing line breaks on both plain and JSON-extracted values
(open-webui/open-webui#37379, commit 5873f02f35), and support version stages and version ids.
Malformed references, `file://` paths outside `/run/secrets` or using `..`, and references to a
startup secret such as `WEBUI_SECRET_KEY` (including alternate spellings that resolve to the same
canonical secret) are refused with HTTP 400. Secret manager errors return a safe HTTP 503 without
exposing internals while logging the real reason. When a secret manager stops answering, requests
waiting on it coalesce and never starve sign-in, `/api/config` or chats on other models, and
`GOOGLE_DRIVE_API_KEY` is only looked up when Google Drive is enabled (open-webui/open-webui#37390,
commit a59d5ea49f).

Discriminates: passes on dev 6d6b9a4720; in a backend copy, reverting 5873f02f35 (#37379) turns
`test_openai_connection_resolves_secrets_without_leaking_values` and the Google Drive check in
`test_stalled_secret_manager_does_not_block_signin_config_or_other_models` red (trailing line
breaks remain in resolved secrets and break outbound headers), reverting a59d5ea49f (#37390) turns
`test_stalled_secret_manager_does_not_block_signin_config_or_other_models` red (stalled lookups
starve sign-in and `/api/config` queries the disabled Google Drive secret), and skipping
`_check_allowed` or `validate_secret_references` turns
`test_invalid_disallowed_and_startup_secret_references_are_rejected` red.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import httpx
import pytest

from harness import upstream as reply
from harness.actors import admin_of, create_user
from harness.chat import ask
from harness.listener import ReceivedRequest, json_answer
from harness.second_provider import OPENAI_CONFIG, sse
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import RETRIEVAL_CONFIG

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OPENAI_VERIFY = "/openai/verify"
CONFIG_EXPORT = "/api/v1/configs/export"
CONFIG_IMPORT = "/api/v1/configs/import"
SAFE_SECRET_ERROR = "A secret this feature needs could not be read. Check the server logs."

ACCOUNT_ID = "123456789012"
REGION = "us-east-1"


def _aws_arn(name: str, suffix: str = "AbCdEf", extra: str = "") -> str:
    base = f"arn:aws:secretsmanager:{REGION}:{ACCOUNT_ID}:secret:{name}"
    if suffix:
        base = f"{base}-{suffix}"
    return f"{base}{extra}"


STARTUP_SECRET_NAME = "owui-startup-key"
STARTUP_SHORT_ARN = _aws_arn(STARTUP_SECRET_NAME, suffix="")
STARTUP_CANONICAL_ARN = _aws_arn(STARTUP_SECRET_NAME, suffix="AbCdEf")
STARTUP_SECRET_VALUE = "startup-signing-secret-must-never-leak"

GDRIVE_ARN = _aws_arn("owui-gdrive-key")
GDRIVE_SECRET_VALUE = "gdrive-picker-api-key-value"


@dataclass
class _FakeSecretsManager:
    """Local AWS Secrets Manager JSON-RPC server driven by real boto3 clients."""

    base_url: str = ""
    secrets: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    errors: dict[str, tuple[int, str, str]] = field(default_factory=dict)
    holds: dict[str, tuple[threading.Event, threading.Event]] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def put(
        self,
        secret_id: str,
        value: str,
        *,
        canonical_arn: str | None = None,
        version_stage: str = "",
        version_id: str = "",
    ) -> None:
        arn = canonical_arn or secret_id
        with self.lock:
            self.errors.pop(secret_id, None)
            self.secrets[(secret_id, version_stage, version_id)] = (arn, value)

    def fail(self, secret_id: str, status: int, code: str, message: str) -> None:
        with self.lock:
            self.errors[secret_id] = (status, code, message)

    def hold(self, secret_id: str) -> tuple[threading.Event, threading.Event]:
        arrived = threading.Event()
        release = threading.Event()
        with self.lock:
            self.holds[secret_id] = (arrived, release)
        return arrived, release

    def unhold(self, secret_id: str) -> None:
        with self.lock:
            pair = self.holds.pop(secret_id, None)
        if pair is not None:
            pair[1].set()

    def release_all(self) -> None:
        with self.lock:
            pairs = list(self.holds.values())
            self.holds.clear()
        for _arrived, release in pairs:
            release.set()

    def calls_for(self, secret_id: str) -> list[dict]:
        with self.lock:
            return [entry for entry in self.calls if entry.get("SecretId") == secret_id]

    def lookup(self, body: dict) -> tuple[int, dict]:
        secret_id = body.get("SecretId", "")
        version_stage = body.get("VersionStage", "")
        version_id = body.get("VersionId", "")
        with self.lock:
            self.calls.append(dict(body))
            hold_pair = self.holds.get(secret_id)
        if hold_pair is not None:
            arrived, release = hold_pair
            arrived.set()
            release.wait(timeout=20.0)
        with self.lock:
            if secret_id in self.errors:
                status, code, message = self.errors[secret_id]
                return status, {"__type": code, "message": message}
            found = self.secrets.get((secret_id, version_stage, version_id))
            if found is None and not version_stage and not version_id:
                found = self.secrets.get((secret_id, "", ""))
            if found is None:
                return 400, {
                    "__type": "ResourceNotFoundException",
                    "message": f"Secrets Manager cannot find {secret_id}",
                }
            arn, value = found
            return 200, {"ARN": arn, "SecretString": value}


@pytest.fixture(scope="module")
def secrets_manager() -> Iterator[_FakeSecretsManager]:
    fake = _FakeSecretsManager()
    # Both canonical and short ARNs resolve to the same canonical ARN, as AWS Secrets Manager does.
    fake.put(
        STARTUP_CANONICAL_ARN,
        f"{STARTUP_SECRET_VALUE}\n",
        canonical_arn=STARTUP_CANONICAL_ARN,
    )
    fake.put(
        STARTUP_SHORT_ARN,
        f"{STARTUP_SECRET_VALUE}\n",
        canonical_arn=STARTUP_CANONICAL_ARN,
    )
    fake.put(GDRIVE_ARN, f"{GDRIVE_SECRET_VALUE}\r\n")

    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def handle(self) -> None:
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            status, payload = fake.lookup(body)
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/x-amz-json-1.1")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    server.daemon_threads = True
    fake.base_url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield fake
    finally:
        fake.release_all()
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def secret_instance(instance_with, secrets_manager):
    return instance_with(
        {
            "AWS_ENDPOINT_URL_SECRETS_MANAGER": secrets_manager.base_url,
            "AWS_ACCESS_KEY_ID": "AKIAOPENWEBUITEST",
            "AWS_SECRET_ACCESS_KEY": "open-webui-test-secret",
            "WEBUI_SECRET_KEY": STARTUP_CANONICAL_ARN,
            "GOOGLE_DRIVE_API_KEY": GDRIVE_ARN,
            "ENABLE_GOOGLE_DRIVE_INTEGRATION": "false",
        }
    )


def _strict_openai_provider(
    listener,
    model_id: str,
    expected_token: str,
    expected_header: str | None = None,
    reply_text: str = "secret verified reply",
) -> None:
    """Provider that refuses any request whose Authorization or custom header mismatches."""

    def authorized(request: ReceivedRequest) -> bool:
        auth = request.headers.get("Authorization")
        if auth != f"Bearer {expected_token}":
            return False
        if expected_header is not None and (
            request.headers.get("X-Custom-Secret") != expected_header
        ):
            return False
        return True

    def handle_models(request: ReceivedRequest):
        if not authorized(request):
            return json_answer({"error": {"message": "invalid credentials"}}, status=401)
        return json_answer({"object": "list", "data": [{"id": model_id}]})

    def handle_completions(request: ReceivedRequest):
        if not authorized(request):
            return json_answer({"error": {"message": "invalid credentials"}}, status=401)
        return sse({"content": reply_text})

    listener.route("GET", "/v1/models", handle_models)
    listener.route("POST", "/v1/chat/completions", handle_completions)


def _attach_secret_connection(
    client: httpx.Client,
    listener,
    model_id: str,
    api_key: str,
    **config,
) -> None:
    current = client.get(OPENAI_CONFIG[0])
    current.raise_for_status()
    connections = current.json()
    index = str(len(connections["OPENAI_API_BASE_URLS"]))
    updated = {
        **connections,
        "OPENAI_API_BASE_URLS": [*connections["OPENAI_API_BASE_URLS"], f"{listener.base_url}/v1"],
        "OPENAI_API_KEYS": [*connections["OPENAI_API_KEYS"], api_key],
        "OPENAI_API_CONFIGS": {
            **connections["OPENAI_API_CONFIGS"],
            index: {"enable": True, **config},
        },
    }
    saved = client.post(OPENAI_CONFIG[1], json=updated)
    assert saved.status_code == 200, f"saving OpenAI secret connection failed: {saved.text}"
    listed = client.get("/api/models")
    listed.raise_for_status()
    served = [model["id"] for model in listed.json()["data"] if model["id"] == model_id]
    assert served, f"secret-backed model {model_id!r} was not registered in /api/models"
    grant = {"principal_type": "user", "principal_id": "*", "permission": "read"}
    shared = client.post(
        "/api/v1/models/model/access/update",
        json={"id": model_id, "name": model_id, "access_grants": [grant]},
    )
    assert shared.status_code == 200, f"publishing {model_id!r} failed: {shared.text}"


def test_api_config_advertises_secret_providers_only_to_admins(secret_instance):
    admin_actor = admin_of(secret_instance)
    regular_user = create_user(secret_instance)

    with admin_actor.client() as admin_client:
        admin_response = admin_client.get("/api/config")
    assert admin_response.status_code == 200, admin_response.text
    providers = admin_response.json().get("secret_providers")
    assert isinstance(providers, list) and providers, (
        f"admin /api/config missing secret_providers: {providers!r}"
    )

    by_label = {entry["label"]: entry["pattern"] for entry in providers}
    assert {"AWS", "Azure", "Google", "File"}.issubset(by_label), (
        f"unexpected secret_providers labels in /api/config: {sorted(by_label)}"
    )
    samples = {
        "AWS": "arn:aws:secretsmanager:us-east-1:123456789012:secret:demo-AbCdEf",
        "Azure": "https://demo-vault.vault.azure.net/secrets/openai-key",
        "Google": "projects/demo-proj/secrets/openai-key/versions/latest",
        "File": "file:///run/secrets/openai_key",
    }
    for label, sample in samples.items():
        compiled = re.compile(by_label[label])
        assert compiled.match(sample), (
            f"provider {label!r} pattern {by_label[label]!r} did not match {sample!r}"
        )
        assert not compiled.match("sk-plain-api-key-123"), (
            f"provider {label!r} pattern {by_label[label]!r} falsely matched a plain API key"
        )

    with regular_user.client() as user_client:
        user_response = user_client.get("/api/config")
    assert user_response.status_code == 200, user_response.text
    assert "secret_providers" not in user_response.json(), (
        "regular user /api/config should not expose secret_providers"
    )

    anon_response = httpx.get(f"{secret_instance.base_url}/api/config", timeout=30.0)
    assert anon_response.status_code == 200, anon_response.text
    assert "secret_providers" not in anon_response.json(), (
        "signed-out /api/config should not expose secret_providers"
    )


@pytest.mark.regression
def test_openai_connection_resolves_secrets_without_leaking_values(
    secret_instance, secrets_manager, listener, preserve
):
    """open-webui/open-webui#37379: resolve plain, JSON-key and versioned secrets."""
    preserve(OPENAI_CONFIG, on=secret_instance)
    admin_actor = admin_of(secret_instance)
    regular_user = create_user(secret_instance)
    tag = uuid.uuid4().hex[:8]

    plain_arn = _aws_arn(f"owui-plain-{tag}")
    plain_secret = f"sk-resolved-plain-{tag}"
    # Editors and `echo` leave trailing CR/LF characters that must be stripped (#37379).
    secrets_manager.put(plain_arn, f"{plain_secret}\r\n\n")

    json_arn = _aws_arn(f"owui-json-{tag}")
    header_secret = f"hdr-resolved-json-{tag}"
    secrets_manager.put(
        json_arn,
        json.dumps({"header_token": f"{header_secret}\n\n", "unused": "ignored"}),
    )
    header_ref = f"{json_arn}:header_token::"

    model_id = f"secret-model-{tag}"
    _strict_openai_provider(
        listener,
        model_id=model_id,
        expected_token=plain_secret,
        expected_header=header_secret,
        reply_text=f"reply-from-{tag}",
    )

    with admin_actor.client() as admin_client:
        _attach_secret_connection(
            admin_client,
            listener,
            model_id=model_id,
            api_key=plain_arn,
            headers={"X-Custom-Secret": header_ref},
        )

        # Stored config and export keep only the raw references, never the resolved credentials.
        for label, payload in (
            ("GET /openai/config", admin_client.get(OPENAI_CONFIG[0]).json()),
            ("GET /api/v1/configs/export", admin_client.get(CONFIG_EXPORT).json()),
        ):
            serialized = json.dumps(payload)
            assert plain_arn in serialized, f"{label} lost the raw API key reference"
            assert header_ref in serialized, f"{label} lost the raw custom header reference"
            assert plain_secret not in serialized, f"{label} leaked the resolved API key"
            assert header_secret not in serialized, f"{label} leaked the resolved header secret"

        verified = admin_client.post(
            OPENAI_VERIFY,
            json={
                "url": f"{listener.base_url}/v1",
                "key": plain_arn,
                "config": {"headers": {"X-Custom-Secret": header_ref}},
            },
        )
        assert verified.status_code == 200, (
            f"verifying OpenAI connection with secret references failed: "
            f"HTTP {verified.status_code} {verified.text}"
        )

        # Caching: a repeat verify reuses the cached secret without hitting AWS again.
        calls_before = len(secrets_manager.calls_for(plain_arn))
        verified_again = admin_client.post(
            OPENAI_VERIFY,
            json={
                "url": f"{listener.base_url}/v1",
                "key": plain_arn,
                "config": {"headers": {"X-Custom-Secret": header_ref}},
            },
        )
        assert verified_again.status_code == 200, verified_again.text
        assert len(secrets_manager.calls_for(plain_arn)) == calls_before, (
            "repeat verification re-fetched a cached secret from AWS Secrets Manager"
        )

        # A wrong resolved secret must be rejected by the provider (proves auth is enforced).
        wrong_arn = _aws_arn(f"owui-wrong-{tag}")
        secrets_manager.put(wrong_arn, f"sk-wrong-{tag}\n")
        rejected = admin_client.post(
            OPENAI_VERIFY,
            json={
                "url": f"{listener.base_url}/v1",
                "key": wrong_arn,
                "config": {"headers": {"X-Custom-Secret": header_ref}},
            },
        )
        assert rejected.status_code == 401, (
            f"provider should have rejected the wrong resolved key with 401: "
            f"got HTTP {rejected.status_code} {rejected.text}"
        )

        # VersionStage and VersionId selectors pass through to AWS and strip trailing newlines.
        versioned_arn = _aws_arn(f"owui-versioned-{tag}")
        version_id = str(uuid.uuid4())
        secrets_manager.put(
            versioned_arn,
            json.dumps({"api_key": f"{plain_secret}\n"}),
            version_stage="AWSPENDING",
        )
        secrets_manager.put(
            versioned_arn,
            json.dumps({"api_key": f"{plain_secret}\r\n"}),
            version_id=version_id,
        )
        for ref, expected_field, expected_val in (
            (f"{versioned_arn}:api_key:AWSPENDING:", "VersionStage", "AWSPENDING"),
            (f"{versioned_arn}:api_key::{version_id}", "VersionId", version_id),
        ):
            answer = admin_client.post(
                OPENAI_VERIFY,
                json={
                    "url": f"{listener.base_url}/v1",
                    "key": ref,
                    "config": {"headers": {"X-Custom-Secret": header_ref}},
                },
            )
            assert answer.status_code == 200, (
                f"verifying versioned reference {ref!r} failed: "
                f"HTTP {answer.status_code} {answer.text}"
            )
            matching_calls = [
                call
                for call in secrets_manager.calls_for(versioned_arn)
                if call.get(expected_field) == expected_val
            ]
            assert matching_calls, (
                f"AWS Secrets Manager never received {expected_field}={expected_val!r}"
            )

    # A regular user chats through the secret-backed connection and gets the model's reply.
    with regular_user.client() as user_client:
        _turn, reply_message = ask(user_client, f"hello secret {tag}", model=model_id)
    assert f"reply-from-{tag}" in (reply_message.get("content") or ""), (
        f"chat through secret-backed OpenAI connection missed expected reply: {reply_message!r}"
    )

    chat_calls = listener.requests_to("/v1/chat/completions")
    assert chat_calls, "chat completion never reached the secret-backed OpenAI provider"
    assert chat_calls[-1].headers.get("Authorization") == f"Bearer {plain_secret}"
    assert chat_calls[-1].headers.get("X-Custom-Secret") == header_secret

    # After live resolution, readback and export still hold raw references and round-trip.
    with admin_actor.client() as admin_client:
        exported = admin_client.get(CONFIG_EXPORT).json()
        serialized = json.dumps(exported)
        assert plain_arn in serialized and header_ref in serialized
        assert plain_secret not in serialized, "export leaked resolved API key after chat"
        assert header_secret not in serialized, "export leaked resolved header secret after chat"
        reimported = admin_client.post(CONFIG_IMPORT, json={"config": exported})
        assert reimported.status_code == 200, f"re-importing secret config failed: {reimported}"


def test_invalid_disallowed_and_startup_secret_references_are_rejected(
    secret_instance, secrets_manager, listener, preserve
):
    preserve(OPENAI_CONFIG, on=secret_instance)
    admin_actor = admin_of(secret_instance)
    tag = uuid.uuid4().hex[:8]
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": []}))

    disallowed_references = [
        ("file-outside-secrets-dir", "file:///etc/passwd"),
        ("file-parent-traversal", "file:///run/secrets/../etc/passwd"),
        ("file-nested-traversal", "file:///run/secrets/sub/../../etc/passwd"),
        ("malformed-aws-arn", "arn:aws:secretsmanager:not-a-valid-arn"),
        ("malformed-azure-url", "https://myvault.vault.azure.net/keys/not-a-secret"),
        ("malformed-google-name", "projects/my-proj/secrets/my-key"),
        ("startup-secret-canonical", STARTUP_CANONICAL_ARN),
        ("startup-secret-with-json-key", f"{STARTUP_CANONICAL_ARN}:key::"),
    ]

    with admin_actor.client() as admin_client:
        baseline = admin_client.get(OPENAI_CONFIG[0]).json()

        for label, bad_ref in disallowed_references:
            saved = admin_client.post(
                OPENAI_CONFIG[1],
                json={
                    **baseline,
                    "OPENAI_API_KEYS": [bad_ref, *baseline["OPENAI_API_KEYS"][1:]],
                },
            )
            assert saved.status_code == 400, (
                f"saving {label} ({bad_ref!r}) should be rejected with 400: "
                f"got HTTP {saved.status_code} {saved.text}"
            )
            assert admin_client.get(OPENAI_CONFIG[0]).json() == baseline, (
                f"rejected save for {label} mutated stored OpenAI config"
            )

            imported = admin_client.post(
                CONFIG_IMPORT,
                json={"config": {"openai.api_keys": [bad_ref]}},
            )
            assert imported.status_code == 400, (
                f"importing {label} ({bad_ref!r}) should be rejected with 400: "
                f"got HTTP {imported.status_code} {imported.text}"
            )
            assert admin_client.get(OPENAI_CONFIG[0]).json() == baseline, (
                f"rejected import for {label} mutated stored OpenAI config"
            )

            verified = admin_client.post(
                OPENAI_VERIFY,
                json={"url": f"{listener.base_url}/v1", "key": bad_ref},
            )
            assert verified.status_code == 400, (
                f"verifying {label} ({bad_ref!r}) should be rejected with 400: "
                f"got HTTP {verified.status_code} {verified.text}"
            )

        # Startup secret placed in custom headers must also be refused on save and verify.
        header_save = admin_client.post(
            OPENAI_CONFIG[1],
            json={
                **baseline,
                "OPENAI_API_CONFIGS": {
                    **baseline["OPENAI_API_CONFIGS"],
                    "0": {"enable": True, "headers": {"X-Leak": STARTUP_CANONICAL_ARN}},
                },
            },
        )
        assert header_save.status_code == 400, (
            f"saving startup secret in custom header was not refused: {header_save.text}"
        )

        # Short ARN aliases resolving to the startup secret must fail before contacting providers.
        short_verify = admin_client.post(
            OPENAI_VERIFY,
            json={"url": f"{listener.base_url}/v1", "key": STARTUP_SHORT_ARN},
        )
        assert short_verify.status_code == 400, (
            f"verifying short ARN alias of startup secret was not refused with 400: "
            f"got HTTP {short_verify.status_code} {short_verify.text}"
        )
        assert STARTUP_SECRET_VALUE not in short_verify.text
        assert listener.requests_to("/v1/models") == [], (
            "disallowed or startup secret verification sent an outbound request to the provider"
        )

        # Valid syntax saves even when the file does not exist or AWS is down; readback stays raw.
        down_arn = _aws_arn(f"owui-down-save-{tag}")
        secrets_manager.fail(down_arn, 500, "InternalServiceError", "outage")
        missing_file_ref = f"file:///run/secrets/not-mounted-{tag}"
        for valid_ref in (down_arn, missing_file_ref):
            saved = admin_client.post(
                OPENAI_CONFIG[1],
                json={
                    **baseline,
                    "OPENAI_API_KEYS": [valid_ref, *baseline["OPENAI_API_KEYS"][1:]],
                },
            )
            assert saved.status_code == 200, (
                f"valid reference {valid_ref!r} should save while backend is down: {saved.text}"
            )
            assert admin_client.get(OPENAI_CONFIG[0]).json()["OPENAI_API_KEYS"][0] == valid_ref

        missing_verify = admin_client.post(
            OPENAI_VERIFY,
            json={"url": f"{listener.base_url}/v1", "key": missing_file_ref},
        )
        assert missing_verify.status_code == 503, (
            f"unreadable file secret should return 503: "
            f"got HTTP {missing_verify.status_code} {missing_verify.text}"
        )
        assert missing_verify.json().get("detail") == SAFE_SECRET_ERROR
        assert "/run/secrets" not in missing_verify.text


def test_secret_manager_errors_return_safe_503_and_log_reason(
    secret_instance, secrets_manager, listener
):
    admin_actor = admin_of(secret_instance)
    tag = uuid.uuid4().hex[:8]
    listener.route("GET", "/v1/models", json_answer({"object": "list", "data": []}))

    missing_arn = _aws_arn(f"owui-missing-{tag}")
    outage_arn = _aws_arn(f"owui-outage-{tag}")
    secrets_manager.fail(outage_arn, 500, "InternalServiceError", "service outage")

    non_json_arn = _aws_arn(f"owui-not-json-{tag}")
    non_json_secret = f"raw-secret-must-not-leak-{tag}"
    secrets_manager.put(non_json_arn, non_json_secret)

    missing_key_arn = _aws_arn(f"owui-missing-key-{tag}")
    other_secret = f"other-key-must-not-leak-{tag}"
    secrets_manager.put(missing_key_arn, json.dumps({"present": other_secret}))

    cases = [
        ("missing-secret", missing_arn, "ResourceNotFoundException"),
        ("provider-outage", outage_arn, "InternalServiceError"),
        ("non-json-object", f"{non_json_arn}:api_key::", "not a JSON object"),
        ("missing-json-key", f"{missing_key_arn}:absent::", 'no key "absent"'),
    ]

    with admin_actor.client() as admin_client:
        for label, ref, expected_log in cases:
            log_offset = secret_instance.log_size()
            response = admin_client.post(
                OPENAI_VERIFY,
                json={"url": f"{listener.base_url}/v1", "key": ref},
            )
            assert response.status_code == 503, (
                f"{label} should return HTTP 503: got HTTP {response.status_code} {response.text}"
            )
            assert response.json().get("detail") == SAFE_SECRET_ERROR, (
                f"{label} exposed unexpected error detail: {response.text}"
            )
            assert non_json_secret not in response.text
            assert other_secret not in response.text
            log_tail = secret_instance.log_since(log_offset)
            assert expected_log in log_tail, (
                f"server log did not record {expected_log!r} for {label}; got:\n{log_tail[-1000:]}"
            )

    assert listener.requests_to("/v1/models") == [], (
        "failed secret resolution should not send an outbound request to the provider"
    )


@pytest.mark.regression
def test_stalled_secret_manager_does_not_block_signin_config_or_other_models(
    secret_instance, secrets_manager, listener, preserve
):
    """open-webui/open-webui#37390: an unanswered secret manager must not hang unrelated traffic."""
    preserve(RETRIEVAL_CONFIG, on=secret_instance)
    admin_actor = admin_of(secret_instance)
    regular_user = create_user(secret_instance)
    tag = uuid.uuid4().hex[:8]

    stalled_arn = _aws_arn(f"owui-stalled-{tag}")
    stalled_secret = f"sk-stalled-{tag}"
    secrets_manager.put(stalled_arn, f"{stalled_secret}\n")
    _strict_openai_provider(listener, model_id=f"stalled-{tag}", expected_token=stalled_secret)

    # Exceed Python's default ThreadPoolExecutor size so pre-#37390 `asyncio.to_thread` starves.
    waiter_count = max(24, (os.cpu_count() or 4) + 12)
    arrived, release = secrets_manager.hold(stalled_arn)
    gdrive_arrived, gdrive_release = secrets_manager.hold(GDRIVE_ARN)

    def call_verify() -> int:
        with admin_actor.client() as client:
            response = client.post(
                OPENAI_VERIFY,
                json={"url": f"{listener.base_url}/v1", "key": stalled_arn},
            )
            return response.status_code

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=waiter_count)
    try:
        stalled_futures = [pool.submit(call_verify) for _ in range(waiter_count)]
        assert arrived.wait(timeout=15.0), (
            "fake AWS Secrets Manager never received the stalled GetSecretValue call"
        )

        # While the secret manager has not answered, sign-in, /api/config and other models proceed.
        signin = httpx.post(
            f"{secret_instance.base_url}/api/v1/auths/signin",
            json={"email": regular_user.email, "password": regular_user.password},
            timeout=15.0,
        )
        assert signin.status_code == 200, (
            f"sign-in failed while secret manager stalled: HTTP {signin.status_code} {signin.text}"
        )

        with regular_user.client() as user_client:
            config_response = user_client.get("/api/config", timeout=15.0)
            assert config_response.status_code == 200, config_response.text
            assert config_response.json().get("google_drive", {}).get("api_key") == "", (
                "disabled Google Drive should report an empty api_key"
            )
            assert not gdrive_arrived.is_set() and secrets_manager.calls_for(GDRIVE_ARN) == [], (
                "/api/config queried GOOGLE_DRIVE_API_KEY while Google Drive integration was off"
            )

            secret_instance.upstream.reset()
            secret_instance.upstream.queue(
                reply.text(f"other-model-ok-{tag}", match=reply.answering(f"ping {tag}"))
            )
            _turn, other_reply = ask(user_client, f"ping {tag}", model=MOCK_MODEL_ID, timeout=15.0)
            assert f"other-model-ok-{tag}" in (other_reply.get("content") or ""), (
                f"chat on plain-key model failed while secret manager was stalled: {other_reply!r}"
            )

        # Unrelated work must have finished before the stalled lookups timed out or returned.
        assert not any(future.done() for future in stalled_futures), (
            "unrelated requests waited until the stalled secret lookup timed out instead of "
            "running alongside it (open-webui/open-webui#37390)"
        )
        stalled_calls = secrets_manager.calls_for(stalled_arn)
        assert len(stalled_calls) <= 2, (
            f"expected concurrent requests for one secret to coalesce into one read, "
            f"got {len(stalled_calls)} AWS calls for {waiter_count} waiters"
        )

        release.set()
        statuses = [future.result(timeout=30.0) for future in stalled_futures]
        assert statuses == [200] * waiter_count, (
            f"stalled verify requests did not all succeed after AWS answered: {statuses!r}"
        )
    finally:
        release.set()
        gdrive_release.set()
        secrets_manager.unhold(stalled_arn)
        secrets_manager.unhold(GDRIVE_ARN)
        pool.shutdown(wait=True)

    # Once Google Drive is turned on, /api/config resolves GOOGLE_DRIVE_API_KEY and strips CR/LF.
    with admin_actor.client() as admin_client:
        enabled = admin_client.post(
            RETRIEVAL_CONFIG[1],
            json={"ENABLE_GOOGLE_DRIVE_INTEGRATION": True},
        )
        assert enabled.status_code == 200, enabled.text
        drive_config = admin_client.get("/api/config")
        assert drive_config.status_code == 200, drive_config.text
        assert drive_config.json().get("google_drive", {}).get("api_key") == GDRIVE_SECRET_VALUE, (
            f"enabled Google Drive did not resolve and strip GOOGLE_DRIVE_API_KEY: "
            f"{drive_config.json().get('google_drive')!r}"
        )
