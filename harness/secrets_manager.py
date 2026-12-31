"""A fake AWS Secrets Manager that Open WebUI's real AWS client reads secrets from.

`serve_secrets_manager()` runs one on a local port for the length of a block and
`secrets_manager_env(fake)` points an instance at it. `put(secret_id, value)` stores a secret,
`fail(secret_id, status, code, message)` answers every read of it with that AWS error until the
next `put`, and `hold(secret_id)` keeps reads waiting until they are released.
`calls_for(secret_id)` lists the reads the fake got. `aws_arn(name)` is a reference to a secret.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

ACCOUNT_ID = "123456789012"
REGION = "us-east-1"


def aws_arn(name: str, suffix: str = "AbCdEf", extra: str = "") -> str:
    base = f"arn:aws:secretsmanager:{REGION}:{ACCOUNT_ID}:secret:{name}"
    if suffix:
        base = f"{base}-{suffix}"
    return f"{base}{extra}"


@dataclass
class FakeSecretsManager:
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


@contextmanager
def serve_secrets_manager() -> Iterator[FakeSecretsManager]:
    fake = FakeSecretsManager()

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


def secrets_manager_env(fake: FakeSecretsManager) -> dict[str, str]:
    """Env for an instance that reads its AWS secret references from `fake`."""
    return {
        "AWS_ENDPOINT_URL_SECRETS_MANAGER": fake.base_url,
        "AWS_ACCESS_KEY_ID": "AKIAOPENWEBUITEST",
        "AWS_SECRET_ACCESS_KEY": "open-webui-test-secret",
    }
