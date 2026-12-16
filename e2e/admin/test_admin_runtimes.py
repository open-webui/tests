"""Journey: managing local model runtimes in Admin Settings > Connections.

When `ENABLE_RUNTIMES` is off, Admin Settings > Connections hides the Runtimes section and Add
Runtime controls. When `ENABLE_RUNTIMES` is on, the Runtimes section appears, AddRuntimeModal
probes the local system and displays catalog offers (llama.cpp and Ollama with build details,
switching name and hint on selection) or disables offers with the catalog-unreachable reason when
the catalog cannot be reached. A seeded local llama.cpp runtime row displays its badges alongside
error status on a failed runtime, toggles enabled/disabled (linking and unlinking its OpenAI
connection and exposing Restart while enabled), streams server.log into the Logs modal, opens
RuntimeModelsModal with local GGUF models, parsed GGUF metadata (including multi-file vision
models and Hugging Face variants) and delete confirmation (cancel preserves, confirm deletes and
triggers runtime reload), and removes the runtime after confirmation.

Twin of integration/models/test_runtimes.py.

Discriminates: passes on dev 5168c0b61; in a backend copy, forcing `'enable_runtimes': True` in
`main.py` turns the feature-gating test red (the Runtimes heading renders with `ENABLE_RUNTIMES`
off), returning `'runtimes': []` in `routers/runtimes.py` `probe` turns the Add Runtime modal test
red (no runtime offers appear) and making `routers/runtimes.py` `set_enabled` a no-op turns the
local llama.cpp runtime lifecycle test red (the OpenAI connection is never linked).
"""

from __future__ import annotations

import contextlib
import re
import shutil
import socket
import socketserver
import ssl
import struct
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import httpx
import pytest
from playwright.sync_api import Locator, Page, expect

from harness.actors import admin_of
from harness.listener import Listener, json_answer, listening
from harness.ollama_provider import OLLAMA_CONFIG
from harness.second_provider import OPENAI_CONFIG
from harness.tls_authority import issue_certificate
from utils.admin_connections import CONNECTIONS, admin_connections

pytestmark = [pytest.mark.journey, pytest.mark.requires_browser, pytest.mark.requires_source]

CATALOG_HOST = "catalog.openwebui.com"
HF_HOST = "huggingface.co"
PROXY_HOSTS = (CATALOG_HOST, HF_HOST)

LLAMA_RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b5000/llama-b5000.tar.gz"
OLLAMA_RELEASE = "https://github.com/ollama/ollama/releases/download/v0.6.0/ollama-linux.tgz"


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
    with (
        tempfile.TemporaryDirectory(prefix="runtimes-ui-catalog-") as directory,
        listening() as srv,
    ):
        issued = issue_certificate(
            Path(directory), "Runtimes UI catalog test authority", PROXY_HOSTS
        )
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
    with tempfile.TemporaryDirectory(prefix="owui-runtimes-ui-home-") as home_dir:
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
) -> dict:
    return {
        "id": runtime_type,
        "version": version,
        "build": {
            "label": label,
            "tools": [],
            "files": [{"url": file_url, "sha256": sha256}],
        },
    }


def _runtimes_section(settings: Locator) -> Locator:
    heading = settings.page.get_by_role("heading", name=re.compile(r"^Runtimes\b"))
    expect(settings.get_by_role("heading", name=re.compile(r"^Runtimes\b"))).to_be_visible()
    return settings.locator("section").filter(has=heading)


def _runtime_row(section: Locator, name: str) -> Locator:
    page = section.page
    name_button = page.get_by_role("button", name=name, exact=True)
    expect(section.get_by_role("button", name=name, exact=True)).to_be_visible()
    return (
        section.locator("div").filter(has=name_button).filter(has=page.get_by_role("switch")).last
    )


def _open_more_options(row: Locator, page: Page) -> Locator:
    row.get_by_role("button", name="More Options", exact=True).click()
    menu = page.get_by_role("menu")
    expect(menu).to_be_visible()
    return menu


def test_runtimes_controls_are_hidden_when_feature_is_disabled(page_for, make_user):
    page = page_for(make_user(role="admin"), path=CONNECTIONS)
    settings = admin_connections(page)

    expect(settings.get_by_role("heading", name=re.compile(r"^Runtimes\b"))).to_have_count(0)
    expect(settings.get_by_role("button", name="Add Runtime", exact=True)).to_have_count(0)


@pytest.mark.slow
def test_add_runtime_modal_probes_system_offers_and_shows_catalog_errors(runtimes_env, page_for):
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

    page = page_for(admin_of(runtimes_env.instance), path=CONNECTIONS)
    settings = admin_connections(page)
    section = _runtimes_section(settings)
    expect(section.get_by_text("No runtimes yet.", exact=True)).to_be_visible()

    # Opening Add Runtime probes the local machine and presents the catalog's available offers.
    section.get_by_role("button", name="Add Runtime", exact=True).click()
    dialog = page.get_by_role("dialog", name="Add Runtime", exact=True)
    expect(dialog).to_be_visible()
    expect(dialog.get_by_text(re.compile(r"^Linux\s+\S+"))).to_be_visible()

    radios = dialog.get_by_role("radiogroup", name="Runtime", exact=True)
    llama_radio = radios.get_by_role("radio").filter(has_text="llama.cpp")
    ollama_radio = radios.get_by_role("radio").filter(has_text="Ollama")
    expect(llama_radio).to_have_attribute("aria-checked", "true")
    expect(llama_radio).to_contain_text("CPU")
    expect(ollama_radio).to_have_attribute("aria-checked", "false")
    expect(ollama_radio).to_contain_text("Linux")
    expect(dialog.get_by_label("Name", exact=True)).to_have_value("llama.cpp")
    expect(dialog.get_by_role("button", name="Install", exact=True)).to_be_enabled()

    dialog.get_by_role("button", name="Advanced", exact=True).click()
    port_value = dialog.get_by_label("Port", exact=True).input_value()
    assert port_value.isdigit() and int(port_value) >= 49152, (
        f"unexpected probed runtime port: {port_value!r}"
    )

    # Selecting Ollama switches the default name and model hint.
    ollama_radio.click()
    expect(ollama_radio).to_have_attribute("aria-checked", "true")
    expect(llama_radio).to_have_attribute("aria-checked", "false")
    expect(dialog.get_by_label("Name", exact=True)).to_have_value("Ollama")
    expect(
        dialog.get_by_text("Pull models from Hugging Face once it is installed.", exact=True)
    ).to_be_visible()

    dialog.get_by_role("button", name="Close", exact=True).click()
    expect(dialog).to_have_count(0)

    # Unreachable catalog still shows system info and disables offers with reasons.
    proxy.listener.route("GET", "/v1/runtimes", (502, {"Content-Type": "text/plain"}, b"down"))
    section.get_by_role("button", name="Add Runtime", exact=True).click()
    dialog = page.get_by_role("dialog", name="Add Runtime", exact=True)
    expect(dialog).to_be_visible()
    expect(dialog.get_by_text(re.compile(r"^Linux\s+\S+"))).to_be_visible()

    radios = dialog.get_by_role("radiogroup", name="Runtime", exact=True)
    for runtime_name in ("llama.cpp", "Ollama"):
        option = radios.get_by_role("radio").filter(has_text=runtime_name)
        expect(option).to_have_attribute("aria-disabled", "true")
        expect(option).to_contain_text(re.compile(r"catalog", re.I))
    expect(dialog.get_by_role("button", name="Install", exact=True)).to_be_disabled()
    dialog.get_by_role("button", name="Close", exact=True).click()
    expect(dialog).to_have_count(0)


@pytest.mark.slow
def test_local_llama_runtime_row_toggle_logs_models_modal_and_remove(
    runtimes_env, page_for, listener
):
    proxy = runtimes_env.proxy
    home = runtimes_env.home
    listener.route(
        "GET",
        "/v1/models",
        json_answer({"object": "list", "data": [{"id": "local-demo-model", "object": "model"}]}),
    )
    listener.route("GET", "/models", json_answer({"reloaded": True}))
    proxy.listener.route(
        "GET",
        "/v1/huggingface/models",
        json_answer({"models": [{"repo": "acme/demo-gguf", "downloads": 9000, "likes": 42}]}),
    )
    proxy.listener.route(
        "GET",
        "/v1/huggingface/models/acme/demo-gguf",
        json_answer(
            {
                "gated": False,
                "siblings": [
                    {"rfilename": "demo-Q4_K_M.gguf", "size": 5000},
                    {"rfilename": "mmproj-q8_0.gguf", "size": 1000},
                ],
            }
        ),
    )

    llama_id = "m_a1b2c3d4"
    error_id = "m_e1e2e3e4"
    llama_url = "http://m-a1b2c3d4.runtime.localhost/v1"
    llama_root = _prepare_local_root(
        home, llama_id, log_lines=["boot-line-1", "ready-line-2", "serve-line-3"]
    )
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
                ("general.size_label", 8, "1B"),
                ("llama.context_length", 4, 4096),
                ("tokenizer.ggml.tokens", 9, (8, ["<s>", "hello", "world"])),
                (
                    "tokenizer.chat_template",
                    8,
                    "{% for m in messages %}{{ m.content }}{% endfor %}",
                ),
            ],
        )
    )
    vision_dir = models_dir / "vision-Q8_0"
    vision_dir.mkdir(parents=True, exist_ok=True)
    (vision_dir / "vision-Q8_0-00001-of-00002.gguf").write_bytes(
        _gguf_bytes(
            version=3,
            tensor_count=8,
            metadata=[("general.name", 8, "Vision Main"), ("general.type", 8, "model")],
        )
    )
    (vision_dir / "mmproj-q8_0.gguf").write_bytes(
        _gguf_bytes(
            version=3,
            tensor_count=4,
            metadata=[("general.name", 8, "Vision Projector"), ("general.type", 8, "mmproj")],
        )
    )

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
                    "id": error_id,
                    "local": {},
                    "type": "llama.cpp",
                    "name": "Failed Llama",
                    "port": 49199,
                    "status": "error",
                    "error": "previous install error",
                },
            ],
        )

    page = page_for(admin_of(runtimes_env.instance), path=CONNECTIONS)
    # Keep browser-side Hugging Face avatar fetches off the internet.
    page.route("https://huggingface.co/**", lambda route: route.abort())

    settings = admin_connections(page)
    section = _runtimes_section(settings)

    # Seeded rows display badges, status and error details.
    llama_row = _runtime_row(section, "Local Llama")
    expect(llama_row).to_contain_text("This server")
    expect(llama_row).to_contain_text("CPU")
    expect(llama_row).to_contain_text("b5000")
    expect(llama_row).to_contain_text(f":{listener.port}")
    llama_switch = llama_row.get_by_role("switch")
    expect(llama_switch).not_to_be_checked()
    expect(llama_switch).to_be_enabled()

    error_row = _runtime_row(section, "Failed Llama")
    expect(error_row).to_contain_text("Failed")
    expect(error_row).to_contain_text("previous install error")
    expect(error_row.get_by_role("switch")).to_be_disabled()

    # Toggling enabled links the OpenAI connection, exposes Restart and toggles back off cleanly.
    with page.expect_response(lambda r: f"/api/v1/runtimes/{llama_id}/enabled" in r.url and r.ok):
        llama_switch.click()
    expect(llama_switch).to_be_checked()
    with runtimes_env.instance.client() as client:
        assert llama_url in client.get("/openai/config").json()["OPENAI_API_BASE_URLS"]

    menu = _open_more_options(llama_row, page)
    with page.expect_response(lambda r: f"/api/v1/runtimes/{llama_id}/restart" in r.url and r.ok):
        menu.get_by_role("menuitem", name="Restart", exact=True).click()
    expect(page.get_by_text("Runtime restarted", exact=True)).to_be_visible()
    assert _read_events(llama_root)[-2:] == ["stop", "start"], _read_events(llama_root)

    with page.expect_response(lambda r: f"/api/v1/runtimes/{llama_id}/enabled" in r.url and r.ok):
        llama_switch.click()
    expect(llama_switch).not_to_be_checked()
    with runtimes_env.instance.client() as client:
        assert llama_url not in client.get("/openai/config").json()["OPENAI_API_BASE_URLS"]
    assert _read_events(llama_root)[-1] == "stop", _read_events(llama_root)

    # Opening Logs streams server.log into the Logs modal.
    menu = _open_more_options(llama_row, page)
    menu.get_by_role("menuitem", name="Logs", exact=True).click()
    logs_dialog = page.get_by_role("dialog", name="Logs", exact=True)
    expect(logs_dialog).to_be_visible()
    expect(logs_dialog).to_contain_text("Local Llama")
    for line in ("boot-line-1", "ready-line-2", "serve-line-3"):
        expect(logs_dialog).to_contain_text(line)
    logs_dialog.get_by_role("button", name="Close", exact=True).click()
    expect(logs_dialog).to_have_count(0)

    # Opening RuntimeModelsModal shows local GGUF models, metadata, HF variants and delete flow.
    llama_row.get_by_role("button", name="Local Llama", exact=True).click()
    models_dialog = page.get_by_role("dialog", name="Models", exact=True)
    expect(models_dialog).to_be_visible()
    expect(models_dialog.get_by_text("On this computer", exact=True)).to_be_visible()
    tiny_btn = models_dialog.get_by_role("button", name=re.compile(r"^tiny-Q4_K_M\.gguf\b"))
    vision_btn = models_dialog.get_by_role("button", name=re.compile(r"^vision-Q8_0\b"))
    expect(tiny_btn).to_be_visible()
    expect(vision_btn).to_be_visible()

    # Clicking a single-file GGUF model renders its parsed metadata and collapsible chat template.
    tiny_btn.click()
    expect(
        models_dialog.get_by_role("heading", name="tiny-Q4_K_M.gguf", exact=True)
    ).to_be_visible()
    expect(models_dialog.get_by_text("llama · 1B", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("Tiny Demo", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("gguf.tensor_count", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("3 items", exact=True)).to_be_visible()
    expect(
        models_dialog.get_by_role("button", name="tokenizer.chat_template", exact=True)
    ).to_be_visible()

    # Clicking a multi-file vision folder renders its vision tag, main metadata and mmproj section.
    vision_btn.click()
    expect(models_dialog.get_by_role("heading", name="vision-Q8_0", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("vision", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("Vision Main", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("mmproj-q8_0.gguf", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("Vision Projector", exact=True)).to_be_visible()

    # Curated Hugging Face repos open their GGUF variants from the local proxy.
    hf_repo = models_dialog.get_by_role("button", name="acme/demo-gguf")
    expect(hf_repo).to_be_visible()
    hf_repo.click()
    expect(models_dialog.get_by_text("Q4_K_M", exact=True)).to_be_visible()
    expect(models_dialog.get_by_text("demo-Q4_K_M.gguf", exact=True)).to_be_visible()

    # Deleting a model requires confirmation; cancel keeps it, confirm deletes and reloads.
    tiny_btn.click()
    expect(
        models_dialog.get_by_role("heading", name="tiny-Q4_K_M.gguf", exact=True)
    ).to_be_visible()
    models_dialog.get_by_role("button", name="Delete", exact=True).click()
    confirm_delete = page.get_by_role("dialog").filter(
        has_text="Delete tiny-Q4_K_M.gguf from this computer?"
    )
    expect(confirm_delete).to_be_visible()
    confirm_delete.get_by_role("button", name="Cancel", exact=True).click()
    expect(confirm_delete).to_have_count(0)
    expect(tiny_btn).to_be_visible()
    assert single_file.exists(), "cancelling delete removed the model file"

    models_dialog.get_by_role("button", name="Delete", exact=True).click()
    confirm_delete = page.get_by_role("dialog").filter(
        has_text="Delete tiny-Q4_K_M.gguf from this computer?"
    )
    expect(confirm_delete).to_be_visible()
    with page.expect_response(
        lambda r: f"/api/v1/runtimes/{llama_id}/models/tiny-Q4_K_M.gguf" in r.url and r.ok
    ):
        confirm_delete.get_by_role("button", name="Delete", exact=True).click()
    expect(confirm_delete).to_have_count(0)
    expect(tiny_btn).to_have_count(0)
    expect(vision_btn).to_be_visible()
    assert not single_file.exists(), "confirming delete left the model file on disk"
    assert any(hit.path == "/models?reload=1" for hit in listener.requests_to("/models")), (
        f"deleting model did not trigger runtime reload: {listener.requests_to('/models')}"
    )

    models_dialog.get_by_role("button", name="Close", exact=True).click()
    expect(models_dialog).to_have_count(0)

    # Removing the runtime asks to confirm, deletes its folder and removes the row.
    menu = _open_more_options(llama_row, page)
    menu.get_by_role("menuitem", name="Remove", exact=True).click()
    confirm_remove = page.get_by_role("dialog").filter(has_text="Remove this runtime?")
    expect(confirm_remove).to_be_visible()
    with page.expect_response(
        lambda r: r.request.method == "DELETE" and f"/api/v1/runtimes/{llama_id}" in r.url and r.ok
    ):
        confirm_remove.get_by_role("button", name="Remove", exact=True).click()
    expect(confirm_remove).to_have_count(0)
    expect(section.get_by_role("button", name="Local Llama", exact=True)).to_have_count(0)
    assert not llama_root.exists(), f"removing runtime left folder behind: {llama_root}"
