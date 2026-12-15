"""Journey: managing local model runtimes (llama.cpp and Ollama) through Open WebUI.

Verifies feature gating when `ENABLE_RUNTIMES` is off, admin-only access control across every
runtime route, empty listing, unknown runtime 404 handling and input validation, system probing
and catalog offer filtering (including untrusted release URLs and unreachable catalog errors),
Hugging Face search and GGUF variant grouping (sharding, mmproj vision projectors, imatrix
exclusion and gated repo refusal), and full local runtime lifecycle management: public URL
shaping, duplicate id 409 and retry after error, enable/disable syncing OpenAI and Ollama
connections and routing through `RuntimeResolver`, restart, streamed logs, update checks,
uninstall and force removal, and llama.cpp model listing, GGUF header parsing, pull conflict
handling and model deletion with reload notification.

Discriminates: passes on dev 5168c0b61; in a backend copy, mounting `runtimes.router` without
`if ENABLE_RUNTIMES`, dropping `get_admin_user` on `list_runtimes`, returning 400 in `_fail` for
unknown runtimes, exposing `files` in `probe`, keeping gated repos in `huggingface_search`,
dropping the duplicate-id 409 guard in `install` and dropping the Ollama/ready guard in
`_llama_runtime` turn all 7 tests red.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import socket
import socketserver
import ssl
import struct
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from harness.actors import create_user
from harness.listener import Listener, ReceivedRequest, json_answer, listening
from harness.ollama_provider import OLLAMA_CONFIG
from harness.second_provider import OPENAI_CONFIG
from harness.tls_authority import issue_certificate

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CATALOG_HOST = "catalog.openwebui.com"
HF_HOST = "huggingface.co"
PROXY_HOSTS = (CATALOG_HOST, HF_HOST)

LLAMA_RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000.tar.gz"
OLLAMA_RELEASE = "https://github.com/ollama/ollama/releases/download/v0.6.0/ollama-linux.tgz"
RUNTIME_MODEL_ID = "local-demo-model"


@dataclass
class _RuntimeCatalogProxy:
    proxy_url: str
    ca_bundle: Path
    listener: Listener
    refused_hosts: list[str] = field(default_factory=list)

    def reset(self) -> None:
        with self.listener.lock:
            self.listener.received.clear()
        self.listener.routes.clear()
        self.refused_hosts.clear()

    def requests_for(self, host: str, path_prefix: str = "") -> list[ReceivedRequest]:
        with self.listener.lock:
            entries = list(self.listener.received)
        return [
            entry
            for entry in entries
            if entry.headers.get("Host", "").split(":")[0] == host
            and entry.path.startswith(path_prefix)
        ]


def _relay(source: socket.socket, target: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while chunk := source.recv(65536):
            target.sendall(chunk)
    with contextlib.suppress(OSError):
        target.shutdown(socket.SHUT_WR)


def _proxy_handler(proxy: _RuntimeCatalogProxy, tls: ssl.SSLContext):
    class Proxy(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            request_line = self.rfile.readline().decode("latin-1")
            while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                pass
            method, target, _ = (request_line.split(" ") + ["", "", ""])[:3]
            host = target.split(":")[0]
            if method != "CONNECT" or host not in PROXY_HOSTS:
                proxy.refused_hosts.append(host)
                self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                return
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            self.wfile.flush()
            with contextlib.suppress(OSError, ssl.SSLError):
                decrypted = tls.wrap_socket(self.connection, server_side=True)
                with socket.create_connection(("127.0.0.1", proxy.listener.port)) as service:
                    answering = threading.Thread(target=_relay, args=(service, decrypted))
                    answering.start()
                    _relay(decrypted, service)
                    answering.join(timeout=30)

    return Proxy


@contextlib.contextmanager
def _serving_catalog_proxy() -> Iterator[_RuntimeCatalogProxy]:
    with tempfile.TemporaryDirectory(prefix="runtimes-catalog-") as directory, listening() as srv:
        issued = issue_certificate(Path(directory), "Runtimes catalog test authority", PROXY_HOSTS)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(issued.certificate, issued.key)
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), None)
        server.daemon_threads = True
        host, port = server.server_address
        proxy = _RuntimeCatalogProxy(f"http://{host}:{port}", issued.authority, srv)
        server.RequestHandlerClass = _proxy_handler(proxy, tls)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        try:
            yield proxy
        finally:
            server.shutdown()
            server.server_close()


@dataclass
class _RuntimesEnv:
    instance: object
    proxy: _RuntimeCatalogProxy
    home: Path


@pytest.fixture(scope="module")
def _runtimes_stack(instance_with):
    with tempfile.TemporaryDirectory(prefix="owui-runtimes-home-") as home_dir:
        home = Path(home_dir)
        with _serving_catalog_proxy() as proxy:
            extra = instance_with(
                {
                    "OFFLINE_MODE": "false",
                    "ENABLE_RUNTIMES": "true",
                    "HOME": str(home),
                    "HTTPS_PROXY": proxy.proxy_url,
                    "SSL_CERT_FILE": str(proxy.ca_bundle),
                    "NO_PROXY": "127.0.0.1,localhost",
                }
            )
            yield _RuntimesEnv(instance=extra, proxy=proxy, home=home)


@pytest.fixture
def runtimes_env(_runtimes_stack: _RuntimesEnv, preserve):
    env = _runtimes_stack
    env.proxy.reset()
    preserve(OPENAI_CONFIG, OLLAMA_CONFIG, on=env.instance)
    with env.instance.client() as client:
        seeded = client.post("/api/v1/configs/import", json={"config": {"runtimes": []}})
        assert seeded.status_code == 200, f"clearing runtimes failed: {seeded.text}"
    try:
        yield env
    finally:
        with env.instance.client() as client:
            cleared = client.post("/api/v1/configs/import", json={"config": {"runtimes": []}})
            assert cleared.status_code == 200, f"restoring runtimes failed: {cleared.text}"
        shutil.rmtree(env.home / ".open-webui", ignore_errors=True)
        assert not env.proxy.refused_hosts, (
            f"instance tried to contact unexpected hosts: {env.proxy.refused_hosts}"
        )


def _seed_runtimes(client: httpx.Client, entries: list[dict]) -> None:
    response = client.post("/api/v1/configs/import", json={"config": {"runtimes": entries}})
    assert response.status_code == 200, f"seeding runtimes failed: {response.text}"


def _prepare_local_root(home: Path, runtime_id: str, *, log_lines: list[str] | None = None) -> Path:
    root = home / ".open-webui" / runtime_id
    root.mkdir(parents=True, exist_ok=True)
    events = root / "events.log"
    events.write_text("", encoding="utf-8")
    for action in ("start", "stop"):
        script = root / f"{action}.sh"
        script.write_text(f"#!/bin/sh\necho {action} >> {events}\n", encoding="utf-8")
        script.chmod(0o700)
    if log_lines is not None:
        (root / "server.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return root


def _read_events(root: Path) -> list[str]:
    text = (root / "events.log").read_text(encoding="utf-8").strip()
    return text.splitlines() if text else []


def _gguf_bytes(
    *,
    version: int = 3,
    tensor_count: int = 12,
    metadata: list[tuple[str, int, object]] | None = None,
) -> bytes:
    """Build a minimal valid GGUF header readable by Open WebUI's GGUF parser."""
    items = metadata or []
    parts = [b"GGUF", struct.pack("<IQQ", version, tensor_count, len(items))]

    def pack_str(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    for key, kind, value in items:
        parts.append(pack_str(key))
        parts.append(struct.pack("<I", kind))
        if kind == 8:
            parts.append(pack_str(str(value)))
        elif kind == 4:
            parts.append(struct.pack("<I", int(value)))
        elif kind == 9:
            item_kind, elements = value
            parts.append(struct.pack("<IQ", item_kind, len(elements)))
            for element in elements:
                parts.append(
                    pack_str(str(element)) if item_kind == 8 else struct.pack("<I", element)
                )
        else:
            raise ValueError(f"unsupported GGUF kind {kind}")
    return b"".join(parts)


def _catalog_offer(
    runtime_type: str,
    *,
    version: str,
    label: str,
    file_url: str,
    sha256: str = "a" * 64,
    tools: list[str] | None = None,
) -> dict:
    return {
        "id": runtime_type,
        "version": version,
        "build": {
            "label": label,
            "tools": tools or [],
            "files": [{"url": file_url, "sha256": sha256}],
        },
    }


def _wait_until(predicate, *, timeout: float = 10.0, message: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    pytest.fail(message)


def test_runtimes_endpoints_are_gated_when_feature_is_disabled(instance, admin):
    with admin.client() as client:
        config = client.get("/api/config")
        assert config.status_code == 200, config.text
        assert config.json()["features"]["enable_runtimes"] is False, (
            f"shared offline instance unexpectedly enabled runtimes: {config.json()['features']}"
        )

        gated_calls = [
            ("GET", "/api/v1/runtimes/", None),
            ("POST", "/api/v1/runtimes/probe", {"id": "m_11111111"}),
            (
                "POST",
                "/api/v1/runtimes/",
                {"id": "m_11111111", "type": "llama.cpp", "name": "Local", "port": 49152},
            ),
            ("GET", "/api/v1/runtimes/huggingface/search", None),
            ("GET", "/api/v1/runtimes/m_11111111/models", None),
        ]
        for method, path, payload in gated_calls:
            response = client.request(method, path, json=payload)
            assert response.status_code == 404, (
                f"{method} {path} stayed reachable with ENABLE_RUNTIMES off: "
                f"{response.status_code} {response.text}"
            )


@pytest.mark.slow
def test_non_admin_and_anonymous_callers_are_refused_on_all_runtime_routes(runtimes_env):
    inst = runtimes_env.instance
    regular_user = create_user(inst, role="user")

    with inst.client() as admin_client:
        config = admin_client.get("/api/config")
        assert config.status_code == 200, config.text
        assert config.json()["features"]["enable_runtimes"] is True, config.json()["features"]

    protected_calls = [
        ("GET", "/api/v1/runtimes/", None),
        ("POST", "/api/v1/runtimes/probe", {"id": "m_11111111"}),
        (
            "POST",
            "/api/v1/runtimes/",
            {"id": "m_11111111", "type": "llama.cpp", "name": "Local", "port": 49152},
        ),
        ("POST", "/api/v1/runtimes/m_11111111/enabled", {"enabled": False}),
        ("POST", "/api/v1/runtimes/m_11111111/update", None),
        ("POST", "/api/v1/runtimes/m_11111111/restart", None),
        ("GET", "/api/v1/runtimes/m_11111111/logs", None),
        ("DELETE", "/api/v1/runtimes/m_11111111", None),
        ("GET", "/api/v1/runtimes/huggingface/search", None),
        ("GET", "/api/v1/runtimes/huggingface?repo=acme/demo", None),
        ("GET", "/api/v1/runtimes/m_11111111/models", None),
        ("GET", "/api/v1/runtimes/m_11111111/models/demo.gguf", None),
        ("POST", "/api/v1/runtimes/m_11111111/models", {"repo": "acme/demo", "stem": "demo-Q4"}),
        ("DELETE", "/api/v1/runtimes/m_11111111/models/pull", None),
        ("DELETE", "/api/v1/runtimes/m_11111111/models/demo.gguf", None),
    ]

    with (
        regular_user.client() as user_client,
        httpx.Client(base_url=inst.base_url, timeout=30.0) as anon_client,
    ):
        for label, client in (("regular user", user_client), ("anonymous caller", anon_client)):
            for method, path, payload in protected_calls:
                response = client.request(method, path, json=payload)
                assert response.status_code in (401, 403), (
                    f"{label} reached {method} {path}: {response.status_code} {response.text}"
                )


@pytest.mark.slow
def test_empty_list_unknown_runtime_404s_and_input_validation(runtimes_env):
    with runtimes_env.instance.client() as client:
        listed = client.get("/api/v1/runtimes/")
        assert listed.status_code == 200 and listed.json() == [], listed.text

        unknown_id = "m_deadbeef"
        unknown_calls = [
            ("POST", f"/api/v1/runtimes/{unknown_id}/enabled", {"enabled": False}),
            ("POST", f"/api/v1/runtimes/{unknown_id}/update", None),
            ("POST", f"/api/v1/runtimes/{unknown_id}/restart", None),
            ("GET", f"/api/v1/runtimes/{unknown_id}/logs", None),
            ("DELETE", f"/api/v1/runtimes/{unknown_id}", None),
            ("DELETE", f"/api/v1/runtimes/{unknown_id}?force=true", None),
            ("GET", f"/api/v1/runtimes/{unknown_id}/models", None),
            ("GET", f"/api/v1/runtimes/{unknown_id}/models/demo.gguf", None),
            (
                "POST",
                f"/api/v1/runtimes/{unknown_id}/models",
                {"repo": "acme/demo", "stem": "demo-Q4"},
            ),
            ("DELETE", f"/api/v1/runtimes/{unknown_id}/models/pull", None),
            ("DELETE", f"/api/v1/runtimes/{unknown_id}/models/demo.gguf", None),
        ]
        for method, path, payload in unknown_calls:
            response = client.request(method, path, json=payload)
            assert response.status_code == 404, (
                f"{method} {path} for unknown runtime returned {response.status_code}: "
                f"{response.text}"
            )

        invalid_payloads = [
            ("POST", "/api/v1/runtimes/probe", {"id": "not-a-valid-id"}),
            (
                "POST",
                "/api/v1/runtimes/",
                {"id": "bad_id", "type": "llama.cpp", "name": "Bad", "port": 49152},
            ),
            (
                "POST",
                "/api/v1/runtimes/",
                {"id": "m_12345678", "type": "llama.cpp", "name": "Zero", "port": 0},
            ),
            (
                "POST",
                "/api/v1/runtimes/",
                {"id": "m_12345678", "type": "llama.cpp", "name": "High", "port": 70000},
            ),
            (
                "POST",
                "/api/v1/runtimes/",
                {"id": "m_12345678", "type": "vllm", "name": "Unsupported", "port": 49152},
            ),
        ]
        for method, path, payload in invalid_payloads:
            response = client.request(method, path, json=payload)
            assert response.status_code == 422, (
                f"{method} {path} accepted invalid payload {payload}: "
                f"{response.status_code} {response.text}"
            )


@pytest.mark.slow
def test_probe_reports_system_and_catalog_offers_and_handles_catalog_failures(runtimes_env):
    proxy = runtimes_env.proxy
    proxy.listener.route(
        "GET",
        "/v1/runtimes",
        json_answer(
            {
                "runtimes": [
                    _catalog_offer(
                        "llama.cpp",
                        version="b5000",
                        label="CPU",
                        file_url=LLAMA_RELEASE,
                    ),
                    _catalog_offer(
                        "ollama",
                        version="0.6.0",
                        label="Linux",
                        file_url=OLLAMA_RELEASE,
                    ),
                ]
            }
        ),
    )

    with runtimes_env.instance.client() as client:
        probed = client.post("/api/v1/runtimes/probe", json={"id": "m_10000001"})
        assert probed.status_code == 200, probed.text
        body = probed.json()
        assert "Linux" in body["system"], f"expected Linux system summary, got {body['system']!r}"
        by_type = {offer["type"]: offer for offer in body["runtimes"]}
        assert set(by_type) == {"llama.cpp", "ollama"}, body
        assert by_type["llama.cpp"]["available"] is True, by_type["llama.cpp"]
        assert by_type["llama.cpp"]["build"] == "CPU"
        assert by_type["llama.cpp"]["version"] == "b5000"
        assert by_type["llama.cpp"]["port"] >= 49152
        assert "files" not in by_type["llama.cpp"], "probe must not expose raw download file list"
        assert by_type["ollama"]["available"] is True, by_type["ollama"]
        assert by_type["ollama"]["version"] == "0.6.0"

        catalog_hits = proxy.requests_for(CATALOG_HOST, "/v1/runtimes")
        assert len(catalog_hits) == 1, catalog_hits
        query = parse_qs(urlsplit(catalog_hits[0].path).query)
        assert query.get("os") == ["linux"] and query.get("arch"), query

        # Untrusted release URL is rejected; missing build carries the catalog's reason.
        proxy.listener.route(
            "GET",
            "/v1/runtimes",
            json_answer(
                {
                    "runtimes": [
                        _catalog_offer(
                            "llama.cpp",
                            version="b5001",
                            label="Tampered",
                            file_url="https://untrusted.example.com/llama.tar.gz",
                        ),
                        {"id": "ollama", "build": None, "reason": "No build for this machine."},
                    ]
                }
            ),
        )
        filtered = client.post("/api/v1/runtimes/probe", json={"id": "m_10000001"})
        assert filtered.status_code == 200, filtered.text
        filtered_by_type = {offer["type"]: offer for offer in filtered.json()["runtimes"]}
        assert filtered_by_type["llama.cpp"]["available"] is False, filtered_by_type["llama.cpp"]
        assert "releases" in (filtered_by_type["llama.cpp"]["reason"] or "").lower()
        assert filtered_by_type["ollama"]["available"] is False
        assert filtered_by_type["ollama"]["reason"] == "No build for this machine."

        # Unreachable catalog still returns 200 with a clear reason per runtime.
        proxy.listener.route("GET", "/v1/runtimes", (502, {"Content-Type": "text/plain"}, b"down"))
        degraded = client.post("/api/v1/runtimes/probe", json={"id": "m_10000001"})
        assert degraded.status_code == 200, degraded.text
        degraded_offers = degraded.json()["runtimes"]
        assert len(degraded_offers) == 2
        assert all(offer["available"] is False for offer in degraded_offers), degraded_offers
        assert all("catalog" in (offer["reason"] or "").lower() for offer in degraded_offers), (
            degraded_offers
        )


@pytest.mark.slow
def test_huggingface_search_and_gguf_variant_grouping(runtimes_env):
    proxy = runtimes_env.proxy
    curated = [{"repo": "acme/curated-model-gguf", "downloads": 9000, "likes": 42}]
    proxy.listener.route("GET", "/v1/huggingface/models", json_answer({"models": curated}))
    proxy.listener.route(
        "GET",
        "/api/models",
        json_answer(
            [
                {"id": "acme/qwen-gguf", "downloads": 500, "likes": 10, "gated": False},
                {"id": "acme/gated-model", "downloads": 999, "likes": 99, "gated": True},
                {"id": "not-owner-slash-name", "downloads": 10, "likes": 1, "gated": False},
            ]
        ),
    )
    proxy.listener.route(
        "GET",
        "/v1/huggingface/models/acme/demo-gguf",
        json_answer(
            {
                "gated": False,
                "siblings": [
                    {"rfilename": "README.md", "size": 500},
                    {"rfilename": "demo-imatrix.gguf", "size": 1000},
                    {"rfilename": "mmproj-f16.gguf", "size": 2000},
                    {"rfilename": "mmproj-q8_0.gguf", "size": 1000},
                    {"rfilename": "sub/demo-Q8_0-00002-of-00002.gguf", "size": 4000},
                    {"rfilename": "sub/demo-Q8_0-00001-of-00002.gguf", "size": 4000},
                    {"rfilename": "demo-Q4_K_M.gguf", "size": 5000},
                ],
            }
        ),
    )
    proxy.listener.route(
        "GET",
        "/v1/huggingface/models/acme/gated-gguf",
        json_answer({"gated": True, "siblings": []}),
    )
    proxy.listener.route(
        "GET",
        "/v1/huggingface/models/acme/missing-gguf",
        json_answer({"error": "not found"}, status=404),
    )

    with runtimes_env.instance.client() as client:
        default_list = client.get("/api/v1/runtimes/huggingface/search")
        assert default_list.status_code == 200, default_list.text
        assert default_list.json() == curated

        searched = client.get("/api/v1/runtimes/huggingface/search", params={"q": "qwen"})
        assert searched.status_code == 200, searched.text
        assert searched.json() == [{"repo": "acme/qwen-gguf", "downloads": 500, "likes": 10}]
        hf_hits = proxy.requests_for(HF_HOST, "/api/models")
        assert len(hf_hits) == 1, hf_hits
        hf_query = parse_qs(urlsplit(hf_hits[0].path).query)
        assert hf_query.get("filter") == ["gguf"] and hf_query.get("search") == ["qwen"], hf_query

        variants = client.get("/api/v1/runtimes/huggingface", params={"repo": "acme/demo-gguf"})
        assert variants.status_code == 200, variants.text
        assert variants.json() == [
            {
                "stem": "demo-Q4_K_M",
                "name": "Q4_K_M",
                "files": ["demo-Q4_K_M.gguf", "mmproj-q8_0.gguf"],
                "size": 6000,
                "vision": True,
            },
            {
                "stem": "demo-Q8_0",
                "name": "Q8_0",
                "files": [
                    "sub/demo-Q8_0-00001-of-00002.gguf",
                    "sub/demo-Q8_0-00002-of-00002.gguf",
                    "mmproj-q8_0.gguf",
                ],
                "size": 9000,
                "vision": True,
            },
        ]

        before_bad_repo = len(proxy.requests_for(CATALOG_HOST, "/v1/huggingface/models/"))
        for bad_repo in ("not-a-repo", "../escape", "acme/bad name"):
            rejected = client.get("/api/v1/runtimes/huggingface", params={"repo": bad_repo})
            assert rejected.status_code == 400, (
                f"invalid repo {bad_repo!r} was not rejected: {rejected.status_code} "
                f"{rejected.text}"
            )
        after_bad_repo = len(proxy.requests_for(CATALOG_HOST, "/v1/huggingface/models/"))
        assert after_bad_repo == before_bad_repo, "invalid repo name still contacted catalog"

        gated = client.get("/api/v1/runtimes/huggingface", params={"repo": "acme/gated-gguf"})
        assert gated.status_code == 400, gated.text
        assert "gated" in gated.json()["detail"].lower(), gated.text

        missing = client.get("/api/v1/runtimes/huggingface", params={"repo": "acme/missing-gguf"})
        assert missing.status_code == 400, missing.text
        assert "no public repository" in missing.json()["detail"].lower(), missing.text

        proxy.listener.route(
            "GET", "/v1/huggingface/models", (502, {"Content-Type": "text/plain"}, b"down")
        )
        broken_curated = client.get("/api/v1/runtimes/huggingface/search")
        assert broken_curated.status_code == 400, broken_curated.text
        assert "catalog" in broken_curated.json()["detail"].lower(), broken_curated.text


@pytest.mark.slow
def test_runtime_lifecycle_connections_routing_logs_update_and_uninstall(runtimes_env, listener):
    proxy = runtimes_env.proxy
    home = runtimes_env.home
    listener.route(
        "GET",
        "/v1/models",
        json_answer({"object": "list", "data": [{"id": RUNTIME_MODEL_ID, "object": "model"}]}),
    )

    llama_id = "m_a1b2c3d4"
    ollama_id = "m_b2c3d4e5"
    error_id = "m_e1e2e3e4"
    broken_ssh_id = "m_f1f2f3f4"
    llama_root = _prepare_local_root(home, llama_id, log_lines=["boot-1", "ready-2", "serve-3"])
    ollama_root = _prepare_local_root(home, ollama_id)

    llama_url = "http://m-a1b2c3d4.runtime.localhost/v1"
    ollama_url = "http://m-b2c3d4e5.runtime.localhost"

    with runtimes_env.instance.client() as client:
        _seed_runtimes(
            client,
            [
                {
                    "id": llama_id,
                    "local": {},
                    "type": "llama.cpp",
                    "name": "Local Llama",
                    "port": listener.port,
                    "root": str(llama_root),
                    "build": "CPU",
                    "version": "b5000",
                    "status": "ready",
                    "enabled": False,
                },
                {
                    "id": ollama_id,
                    "local": {},
                    "type": "ollama",
                    "name": "Local Ollama",
                    "port": listener.port,
                    "root": str(ollama_root),
                    "build": "Linux",
                    "version": "0.6.0",
                    "status": "ready",
                    "enabled": False,
                },
                {
                    "id": error_id,
                    "local": {},
                    "type": "llama.cpp",
                    "name": "Failed Llama",
                    "port": 49199,
                    "status": "error",
                    "error": "previous failure",
                },
                {
                    "id": broken_ssh_id,
                    "ssh": {
                        "host": "192.0.2.1",
                        "port": 22,
                        "username": "user",
                        "host_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA",
                    },
                    "type": "llama.cpp",
                    "name": "Gone SSH",
                    "port": 49198,
                    "root": "/home/user/.open-webui/m_f1f2f3f4",
                    "status": "ready",
                    "enabled": False,
                },
            ],
        )

        # Public listing shapes runtime URLs and connection types.
        listed = client.get("/api/v1/runtimes/")
        assert listed.status_code == 200, listed.text
        by_id = {entry["id"]: entry for entry in listed.json()}
        assert by_id[llama_id]["url"] == llama_url
        assert by_id[llama_id]["connection"] == "openai"
        assert by_id[ollama_id]["url"] == ollama_url
        assert by_id[ollama_id]["connection"] == "ollama"

        # Duplicate active runtime id is refused with 409.
        duplicate = client.post(
            "/api/v1/runtimes/",
            json={"id": llama_id, "type": "llama.cpp", "name": "Dup", "port": listener.port},
        )
        assert duplicate.status_code == 409, duplicate.text

        # Retrying an id whose previous install ended in error is allowed.
        proxy.listener.route(
            "GET",
            "/v1/runtimes/llama.cpp",
            json_answer({"id": "llama.cpp", "build": None, "reason": "No GPU build available."}),
        )
        retried = client.post(
            "/api/v1/runtimes/",
            json={"id": error_id, "type": "llama.cpp", "name": "", "port": 49199},
        )
        assert retried.status_code == 200, retried.text
        assert retried.json() == {
            "id": error_id,
            "status": "installing",
            "url": "http://m-e1e2e3e4.runtime.localhost/v1",
        }
        settled_error: dict | None = None

        def retry_settled() -> bool:
            nonlocal settled_error
            entry = next(
                (r for r in client.get("/api/v1/runtimes/").json() if r["id"] == error_id),
                None,
            )
            # Wait past the pre-retry error state until the retried background install settles.
            if (
                entry
                and entry.get("status") == "error"
                and entry.get("error") not in (None, "previous failure")
            ):
                settled_error = entry
                return True
            return False

        _wait_until(retry_settled, message="retried install did not settle back to error state")
        assert settled_error is not None
        assert settled_error["name"] == "llama.cpp"
        assert settled_error["error"] == "No GPU build available."

        # Enabling llama.cpp links its OpenAI connection and routes /api/models through it.
        enabled = client.post(f"/api/v1/runtimes/{llama_id}/enabled", json={"enabled": True})
        assert enabled.status_code == 200 and enabled.json() == {"status": True}, enabled.text
        openai_cfg = client.get("/openai/config").json()
        assert llama_url in openai_cfg["OPENAI_API_BASE_URLS"], openai_cfg
        assert len(openai_cfg["OPENAI_API_KEYS"]) == len(openai_cfg["OPENAI_API_BASE_URLS"])

        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200, models_resp.text
        model_ids = {m["id"] for m in models_resp.json()["data"]}
        assert RUNTIME_MODEL_ID in model_ids, (
            f"enabled runtime model {RUNTIME_MODEL_ID!r} missing from /api/models: {model_ids}"
        )
        assert listener.requests_to("/v1/models"), "RuntimeResolver did not reach local listener"
        assert "start" in _read_events(llama_root), "RuntimeResolver did not run start.sh"

        # Disabling llama.cpp removes its OpenAI connection and stops the runtime.
        disabled = client.post(f"/api/v1/runtimes/{llama_id}/enabled", json={"enabled": False})
        assert disabled.status_code == 200 and disabled.json() == {"status": True}, disabled.text
        openai_after = client.get("/openai/config").json()
        assert llama_url not in openai_after["OPENAI_API_BASE_URLS"], openai_after
        assert _read_events(llama_root)[-1] == "stop", _read_events(llama_root)

        # Enabling and disabling Ollama toggles ollama.base_urls, not OpenAI.
        ollama_on = client.post(f"/api/v1/runtimes/{ollama_id}/enabled", json={"enabled": True})
        assert ollama_on.status_code == 200, ollama_on.text
        assert ollama_url in client.get("/ollama/config").json()["OLLAMA_BASE_URLS"]
        assert ollama_url not in client.get("/openai/config").json()["OPENAI_API_BASE_URLS"]

        ollama_off = client.post(f"/api/v1/runtimes/{ollama_id}/enabled", json={"enabled": False})
        assert ollama_off.status_code == 200, ollama_off.text
        assert ollama_url not in client.get("/ollama/config").json()["OLLAMA_BASE_URLS"]
        assert _read_events(ollama_root) == ["stop"], _read_events(ollama_root)

        # Restart runs stop.sh followed by start.sh.
        (llama_root / "events.log").write_text("", encoding="utf-8")
        restarted = client.post(f"/api/v1/runtimes/{llama_id}/restart")
        assert restarted.status_code == 200 and restarted.json() == {"status": True}, restarted.text
        assert _read_events(llama_root) == ["stop", "start"], _read_events(llama_root)

        # Logs stream NDJSON lines from server.log.
        received_logs: list[str] = []
        with client.stream("GET", f"/api/v1/runtimes/{llama_id}/logs", params={"lines": 2}) as resp:
            assert resp.status_code == 200, resp.read().decode()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                received_logs.append(json.loads(raw_line))
                if len(received_logs) == 2:
                    break
        assert received_logs == ["ready-2\n", "serve-3\n"], received_logs

        # Update refuses non-ready runtimes and reports up-to-date when versions match.
        err_update = client.post(f"/api/v1/runtimes/{error_id}/update")
        assert err_update.status_code == 400, err_update.text
        assert "installed runtime" in err_update.json()["detail"].lower(), err_update.text

        proxy.listener.route(
            "GET",
            "/v1/runtimes/llama.cpp",
            json_answer(
                _catalog_offer(
                    "llama.cpp",
                    version="b5000",
                    label="CPU",
                    file_url=LLAMA_RELEASE,
                )
            ),
        )
        up_to_date = client.post(f"/api/v1/runtimes/{llama_id}/update")
        assert up_to_date.status_code == 200, up_to_date.text
        assert up_to_date.json() == {"updating": False, "version": "b5000"}

        # Uninstall stops the runtime, removes its files, unlinks its connection and drops config.
        re_enabled = client.post(f"/api/v1/runtimes/{llama_id}/enabled", json={"enabled": True})
        assert re_enabled.status_code == 200, re_enabled.text
        assert llama_url in client.get("/openai/config").json()["OPENAI_API_BASE_URLS"]

        uninstalled = client.delete(f"/api/v1/runtimes/{llama_id}")
        assert uninstalled.status_code == 200 and uninstalled.json() == {"status": True}, (
            uninstalled.text
        )
        assert not llama_root.exists(), f"uninstall left runtime folder behind: {llama_root}"
        assert llama_url not in client.get("/openai/config").json()["OPENAI_API_BASE_URLS"]
        assert llama_id not in {r["id"] for r in client.get("/api/v1/runtimes/").json()}

        # Unreachable runtime refuses normal delete, but force=true removes it cleanly.
        refused_del = client.delete(f"/api/v1/runtimes/{broken_ssh_id}")
        assert refused_del.status_code == 400, refused_del.text
        assert broken_ssh_id in {r["id"] for r in client.get("/api/v1/runtimes/").json()}

        forced_del = client.delete(f"/api/v1/runtimes/{broken_ssh_id}", params={"force": "true"})
        assert forced_del.status_code == 200 and forced_del.json() == {"status": True}, (
            forced_del.text
        )
        assert broken_ssh_id not in {r["id"] for r in client.get("/api/v1/runtimes/").json()}


@pytest.mark.slow
def test_llama_runtime_models_list_gguf_info_pull_conflict_and_delete(runtimes_env, listener):
    proxy = runtimes_env.proxy
    home = runtimes_env.home
    listener.route("GET", "/models", json_answer({"reloaded": True}))

    llama_id = "m_c1c2c3c4"
    ollama_id = "m_d1d2d3d4"
    error_id = "m_e9e8e7e6"
    llama_root = _prepare_local_root(home, llama_id)
    ollama_root = _prepare_local_root(home, ollama_id)
    models_dir = home / ".open-webui" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    single_file = models_dir / "tiny-Q4_K_M.gguf"
    single_file.write_bytes(
        _gguf_bytes(
            version=3,
            tensor_count=12,
            metadata=[
                ("general.name", 8, "Tiny Demo"),
                ("general.architecture", 8, "llama"),
                ("llama.context_length", 4, 4096),
                ("tokenizer.ggml.tokens", 9, (8, ["<s>", "hello", "world"])),
            ],
        )
    )
    folder = models_dir / "vision-Q8_0"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vision-Q8_0-00001-of-00002.gguf").write_bytes(
        _gguf_bytes(
            version=3,
            tensor_count=8,
            metadata=[("general.name", 8, "Vision Main"), ("general.type", 8, "model")],
        )
    )
    # Non-GGUF bytes in shard 2 prove model_info skips secondary shards.
    (folder / "vision-Q8_0-00002-of-00002.gguf").write_bytes(b"not-a-gguf-header")
    (folder / "mmproj-q8_0.gguf").write_bytes(
        _gguf_bytes(
            version=3,
            tensor_count=4,
            metadata=[("general.name", 8, "Vision Projector"), ("general.type", 8, "mmproj")],
        )
    )
    (folder / "notes.txt").write_text("ignored", encoding="utf-8")
    corrupt_file = models_dir / "broken.gguf"
    corrupt_file.write_bytes(b"NOT_GGUF_DATA")

    with runtimes_env.instance.client() as client:
        _seed_runtimes(
            client,
            [
                {
                    "id": llama_id,
                    "local": {},
                    "type": "llama.cpp",
                    "name": "Models Llama",
                    "port": listener.port,
                    "root": str(llama_root),
                    "build": "CPU",
                    "version": "b5000",
                    "status": "ready",
                    "enabled": False,
                },
                {
                    "id": ollama_id,
                    "local": {},
                    "type": "ollama",
                    "name": "Models Ollama",
                    "port": listener.port,
                    "root": str(ollama_root),
                    "build": "Linux",
                    "version": "0.6.0",
                    "status": "ready",
                    "enabled": False,
                },
                {
                    "id": error_id,
                    "local": {},
                    "type": "llama.cpp",
                    "name": "Unready Llama",
                    "port": 49197,
                    "status": "error",
                },
            ],
        )

        # Model endpoints refuse Ollama and non-ready llama.cpp runtimes with 400.
        for gated_id in (ollama_id, error_id):
            for method, suffix, payload in (
                ("GET", "/models", None),
                ("GET", "/models/tiny-Q4_K_M.gguf", None),
                ("POST", "/models", {"repo": "acme/demo", "stem": "demo-Q4_K_M"}),
                ("DELETE", "/models/pull", None),
                ("DELETE", "/models/tiny-Q4_K_M.gguf", None),
            ):
                resp = client.request(method, f"/api/v1/runtimes/{gated_id}{suffix}", json=payload)
                assert resp.status_code == 400, (
                    f"{method} /{gated_id}{suffix} was not refused: {resp.status_code} {resp.text}"
                )

        # Model listing reports files and folders with positive byte sizes.
        listed = client.get(f"/api/v1/runtimes/{llama_id}/models")
        assert listed.status_code == 200, listed.text
        sizes = {item["name"]: item["size"] for item in listed.json()}
        assert {"tiny-Q4_K_M.gguf", "vision-Q8_0", "broken.gguf"} <= set(sizes), sizes
        assert all(sizes[name] > 0 for name in ("tiny-Q4_K_M.gguf", "vision-Q8_0")), sizes

        # Single-file GGUF metadata parsing summarizes tokenizer arrays.
        info = client.get(f"/api/v1/runtimes/{llama_id}/models/tiny-Q4_K_M.gguf")
        assert info.status_code == 200, info.text
        assert info.json() == [
            {
                "file": "tiny-Q4_K_M.gguf",
                "version": 3,
                "tensor_count": 12,
                "metadata": {
                    "general.name": "Tiny Demo",
                    "general.architecture": "llama",
                    "llama.context_length": 4096,
                    "tokenizer.ggml.tokens": {"count": 3},
                },
            }
        ]

        # Multi-file folder skips secondary shards and non-GGUF files, sorting mmproj last.
        vision_info = client.get(f"/api/v1/runtimes/{llama_id}/models/vision-Q8_0")
        assert vision_info.status_code == 200, vision_info.text
        assert [entry["file"] for entry in vision_info.json()] == [
            "vision-Q8_0-00001-of-00002.gguf",
            "mmproj-q8_0.gguf",
        ]

        # Corrupt GGUF, missing model and invalid model name return 400.
        corrupt = client.get(f"/api/v1/runtimes/{llama_id}/models/broken.gguf")
        assert corrupt.status_code == 400, corrupt.text
        assert "not a gguf" in corrupt.json()["detail"].lower(), corrupt.text

        for bad_name in ("does-not-exist.gguf", "..bad"):
            missing = client.get(f"/api/v1/runtimes/{llama_id}/models/{bad_name}")
            assert missing.status_code == 400, (
                f"model_info accepted {bad_name!r}: {missing.status_code} {missing.text}"
            )

        # Concurrent pull on the same runtime is refused with 409 while one is in flight.
        pull_reached = threading.Event()
        release_pull = threading.Event()

        def hold_quant(_request: ReceivedRequest):
            pull_reached.set()
            release_pull.wait(timeout=15.0)
            return json_answer({"error": "not found"}, status=404)

        proxy.listener.route(
            "GET", "/v1/huggingface/models/acme/demo/quants/demo-Q4_K_M", hold_quant
        )
        try:
            first_pull = client.post(
                f"/api/v1/runtimes/{llama_id}/models",
                json={"repo": "acme/demo", "stem": "demo-Q4_K_M"},
            )
            assert first_pull.status_code == 200 and first_pull.json() == {
                "status": "downloading"
            }, first_pull.text
            assert pull_reached.wait(timeout=10.0), "pull did not query catalog quant endpoint"

            conflict = client.post(
                f"/api/v1/runtimes/{llama_id}/models",
                json={"repo": "acme/demo", "stem": "demo-Q4_K_M"},
            )
            assert conflict.status_code == 409, (
                f"concurrent pull was not rejected with 409: {conflict.status_code} {conflict.text}"
            )
        finally:
            release_pull.set()

        # Cancel pull cleans up pull.pid cleanly and returns status True.
        pid_file = llama_root / "pull.pid"
        pid_file.write_text("", encoding="utf-8")
        cancelled = client.delete(f"/api/v1/runtimes/{llama_id}/models/pull")
        assert cancelled.status_code == 200 and cancelled.json() == {"status": True}, cancelled.text
        assert not pid_file.exists(), "cancel_pull did not remove pull.pid"

        # Wait for the released background pull task to clear its slot before continuing.
        def pull_slot_freed() -> bool:
            # Invalid stem exits immediately inside pull() without touching the proxy or disk.
            probe_pull = client.post(
                f"/api/v1/runtimes/{llama_id}/models",
                json={"repo": "acme/demo", "stem": "bad/stem"},
            )
            return probe_pull.status_code == 200

        _wait_until(pull_slot_freed, message="in-flight pull never released its lock")

        # Deleting a model removes it from disk and triggers the runtime's reload endpoint.
        deleted = client.delete(f"/api/v1/runtimes/{llama_id}/models/tiny-Q4_K_M.gguf")
        assert deleted.status_code == 200 and deleted.json() == {"status": True}, deleted.text
        assert not single_file.exists(), "delete_model left file on disk"
        reload_hits = listener.requests_to("/models")
        assert any(hit.path == "/models?reload=1" for hit in reload_hits), reload_hits
        remaining = {
            item["name"] for item in client.get(f"/api/v1/runtimes/{llama_id}/models").json()
        }
        assert "tiny-Q4_K_M.gguf" not in remaining and "vision-Q8_0" in remaining, remaining

        bad_delete = client.delete(f"/api/v1/runtimes/{llama_id}/models/..bad")
        assert bad_delete.status_code == 400, bad_delete.text
