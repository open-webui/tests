"""Regression: FILE_MAX_SIZE applies before loading uploads/images and repeated chat images reuse.

Issue open-webui/open-webui#36196 (PR #36197, commit 539eeebc7). Uploads previously buffered the
whole file in memory and wrote it to storage before checking FILE_MAX_SIZE. Stored images inlined
into chat requests and stored or remote images loaded for image editing did not check FILE_MAX_SIZE
at all, so an image larger than the configured limit was still loaded into server memory and sent
onward. Repeating the same image URL across parts of one chat request also fetched and encoded it
once per occurrence instead of reusing the first result.

The fix checks FILE_MAX_SIZE before writing uploads to storage, streams accepted uploads to disk in
chunks, refuses stored images over FILE_MAX_SIZE when inlining chat images, returns 413 when image
editing is given a stored or remote image over FILE_MAX_SIZE and caches each image URL per chat
request so repeated occurrences load it once.

Discriminates: passes on fix/file-size-streaming-and-image-dedup (539eeebc7, 5 passed) and fails
on dev 7c759cf5d (4 failed, 1 passed). On 7c759cf5d the oversized stored image is inlined into
the chat request as a data URL, image edit accepts oversized stored and remote images with HTTP
200 instead of 413 and the repeated remote image in a chat request is fetched 3 times instead of
once. The upload rejection and streaming integrity test passes on both refs.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import struct
import threading
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import pytest

from harness.actors import create_user
from harness.image_engines import (
    IMAGES_CONFIG,
    PNG_BASE64,
    image_connection,
    image_settings,
    save_image_settings,
)
from harness.listener import json_answer
from harness.upstream import MOCK_MODEL_ID
from harness.web_retrieval import LOCAL_WEB_FETCH, RETRIEVAL_CONFIG

pytestmark = [
    pytest.mark.regression,
    pytest.mark.api,
    pytest.mark.requires_source,
    pytest.mark.slow,
]

KB = 1024
MB = 1024 * KB
LIMIT_MB = 1
BASE_PNG = base64.b64decode(PNG_BASE64)
ALT_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
)


def make_png(target_size: int, seed: bytes = b"p") -> bytes:
    """Build a valid PNG of exact length `target_size` with a tEXt chunk before IEND."""
    iend = BASE_PNG[-12:]
    assert iend[4:8] == b"IEND"
    overhead = len(BASE_PNG) + 12
    assert target_size >= overhead, f"target_size {target_size} is smaller than a minimal PNG"
    payload = (seed * ((target_size - overhead) // len(seed) + 1))[: target_size - overhead]
    chunk_type = b"tEXt"
    crc = zlib.crc32(chunk_type + payload) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)
    image = BASE_PNG[:-12] + chunk + iend
    assert len(image) == target_size
    return image


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def local(instance_with):
    return instance_with(LOCAL_WEB_FETCH)


@pytest.fixture
def owner(local):
    return create_user(local)


@pytest.fixture
def file_size_limit(local):
    """`file_size_limit(megabytes)` sets FILE_MAX_SIZE (None clears it), restoring it afterwards."""
    with local.client() as client:
        current = client.get(RETRIEVAL_CONFIG[0])
        assert current.status_code == 200, current.text
        original = current.json()["FILE_MAX_SIZE"]

        def apply(megabytes: int | None) -> None:
            value = "" if megabytes is None else megabytes
            updated = client.post(RETRIEVAL_CONFIG[1], json={"FILE_MAX_SIZE": value})
            assert updated.status_code == 200, updated.text

        yield apply
        apply(original)


@pytest.fixture
def edit_service(local, preserve, listener):
    """Local OpenAI-shaped image edit server wired up on the module's instance."""
    preserve(IMAGES_CONFIG, on=local)
    edited = {"data": [{"b64_json": base64.b64encode(ALT_PNG).decode()}]}
    listener.route("POST", "/images/edits", json_answer(edited))
    with local.client() as client:
        editor = image_connection(
            "editor",
            "openai",
            listener.base_url,
            "edit-key",
            models=("gpt-image-1",),
            generates=False,
        )
        save_image_settings(client, **image_settings(editor))
    return listener


def upload_file(actor, filename: str, data: bytes, content_type: str = "image/png"):
    with actor.client() as client:
        return client.post(
            "/api/v1/files/",
            params={"process": "false"},
            files={"file": (filename, data, content_type)},
        )


def uploaded_id(actor, filename: str, data: bytes, content_type: str = "image/png") -> str:
    response = upload_file(actor, filename, data, content_type)
    assert response.status_code == 200, f"uploading {filename} failed: {response.text}"
    return response.json()["id"]


def user_file_ids(actor) -> set[str]:
    with actor.client() as client:
        listed = client.get("/api/v1/files/")
    assert listed.status_code == 200, listed.text
    body = listed.json()
    items = body["items"] if isinstance(body, dict) else body
    return {item["id"] for item in items}


def is_data_url(url: str) -> bool:
    return url.startswith("data:")


def chat_image_urls(local, actor, messages: list[dict]) -> list[str]:
    """Send `messages` through `/api/chat/completions` and return every image_url sent upstream."""
    local.upstream.reset()
    with actor.client() as client:
        response = client.post(
            "/api/chat/completions",
            json={"model": MOCK_MODEL_ID, "messages": messages, "stream": False},
        )
    assert response.status_code == 200, response.text
    sent_messages = local.upstream.chat_requests()[-1]["messages"]
    urls = []
    for message in sent_messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            image_url = part["image_url"]
            urls.append(image_url["url"] if isinstance(image_url, dict) else image_url)
    return urls


def edit_image(actor, image: str | list[str]):
    with actor.client() as client:
        return client.post(
            "/api/v1/images/edit",
            json={"image": image, "prompt": "shift the hue slightly"},
        )


@contextlib.contextmanager
def chunked_image_server(body: bytes) -> Iterator[str]:
    """Serve `body` as image/png with HTTP/1.1 chunked encoding and no Content-Length header."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for offset in range(0, len(body), 64 * KB):
                    chunk = body[offset : offset + 64 * KB]
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                pass
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/chunked-{uuid.uuid4().hex[:8]}.png"
    finally:
        server.shutdown()
        server.server_close()


def test_an_oversized_upload_is_refused_without_storing_it(local, owner, file_size_limit):
    uploads_dir = local.data_dir / "uploads"
    tag = uuid.uuid4().hex[:8]
    file_size_limit(LIMIT_MB)

    files_before = set(uploads_dir.iterdir())
    for label, size in (("one-byte-over", LIMIT_MB * MB + 1), ("two-megabytes", 2 * MB)):
        rejected = upload_file(owner, f"{label}-{tag}.bin", b"a" * size, "application/octet-stream")
        assert rejected.status_code == 413, (
            f"an upload of {size} bytes under a {LIMIT_MB} MB limit returned HTTP "
            f"{rejected.status_code}: {rejected.text}"
        )
        assert f"{LIMIT_MB} MB" in rejected.json().get("detail", ""), rejected.text

    assert user_file_ids(owner) == set(), "a rejected upload created a file record for the user"
    assert set(uploads_dir.iterdir()) == files_before, (
        "a rejected upload left files in the uploads directory"
    )

    for label, payload in (
        ("multi-chunk", bytes(range(256)) * 800),
        ("exact-limit", b"z" * (LIMIT_MB * MB)),
    ):
        accepted = upload_file(owner, f"{label}-{tag}.bin", payload, "application/octet-stream")
        assert accepted.status_code == 200, (
            f"an upload of {len(payload)} bytes under a {LIMIT_MB} MB limit failed: {accepted.text}"
        )
        record = accepted.json()
        assert record["meta"]["size"] == len(payload)
        assert record["meta"]["file_hash"] == sha256_hex(payload)
        with owner.client() as client:
            fetched = client.get(f"/api/v1/files/{record['id']}/content")
        assert fetched.status_code == 200, fetched.text
        assert fetched.content == payload, (
            f"stored content for {label} did not match the uploaded bytes"
        )

    file_size_limit(None)
    large_payload = b"m" * (2 * MB)
    unlimited = upload_file(
        owner, f"unlimited-{tag}.bin", large_payload, "application/octet-stream"
    )
    assert unlimited.status_code == 200, unlimited.text
    assert unlimited.json()["meta"]["size"] == len(large_payload)
    assert unlimited.json()["meta"]["file_hash"] == sha256_hex(large_payload)


def test_an_oversized_stored_image_is_not_inlined_into_a_chat_request(
    local, owner, file_size_limit
):
    tag = uuid.uuid4().hex[:8]
    file_size_limit(None)
    oversized_png = make_png(2 * MB, seed=b"big")
    one_over_png = make_png(LIMIT_MB * MB + 1, seed=b"oneover")
    exact_png = make_png(LIMIT_MB * MB, seed=b"eq")
    small_png = make_png(8 * KB, seed=b"sm")

    oversized_id = uploaded_id(owner, f"oversized-{tag}.png", oversized_png)
    one_over_id = uploaded_id(owner, f"one-over-{tag}.png", one_over_png)
    exact_id = uploaded_id(owner, f"exact-{tag}.png", exact_png)
    small_id = uploaded_id(owner, f"small-{tag}.png", small_png)
    oversized_url = f"/api/v1/files/{oversized_id}/content"
    one_over_url = f"/api/v1/files/{one_over_id}/content"
    exact_url = f"/api/v1/files/{exact_id}/content"
    small_url = f"/api/v1/files/{small_id}/content"

    file_size_limit(LIMIT_MB)
    sent_oversized, sent_one_over = chat_image_urls(
        local,
        owner,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe these oversized stored images"},
                    {"type": "image_url", "image_url": {"url": oversized_url}},
                    {"type": "image_url", "image_url": {"url": one_over_url}},
                ],
            }
        ],
    )
    assert not is_data_url(sent_oversized), (
        f"a 2 MB stored image under a {LIMIT_MB} MB FILE_MAX_SIZE was inlined into the model "
        "request instead of staying uninlined (open-webui#36196)"
    )
    assert sent_oversized == oversized_url
    assert not is_data_url(sent_one_over), (
        f"a stored image one byte over {LIMIT_MB} MB was inlined into the model request "
        "(open-webui#36196)"
    )
    assert sent_one_over == one_over_url

    sent_small, sent_exact = chat_image_urls(
        local,
        owner,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare these two stored images"},
                    {"type": "image_url", "image_url": {"url": small_url}},
                    {"type": "image_url", "image_url": {"url": exact_url}},
                ],
            }
        ],
    )
    assert sent_small.startswith("data:image/png;base64,"), sent_small[:80]
    assert base64.b64decode(sent_small.split(",", 1)[1]) == small_png
    assert sent_exact.startswith("data:image/png;base64,"), sent_exact[:80]
    assert base64.b64decode(sent_exact.split(",", 1)[1]) == exact_png

    # lifting FILE_MAX_SIZE inlines that same 2 MB stored image
    file_size_limit(None)
    [sent_when_unlimited] = chat_image_urls(
        local,
        owner,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this stored image without a limit"},
                    {"type": "image_url", "image_url": {"url": oversized_url}},
                ],
            }
        ],
    )
    assert sent_when_unlimited.startswith("data:image/png;base64,"), sent_when_unlimited[:80]
    assert base64.b64decode(sent_when_unlimited.split(",", 1)[1]) == oversized_png


def test_an_oversized_stored_image_is_refused_by_image_edit(
    local, owner, file_size_limit, edit_service
):
    tag = uuid.uuid4().hex[:8]
    file_size_limit(None)
    oversized_png = make_png(2 * MB, seed=b"editbig")
    small_png = make_png(4 * KB, seed=b"editsm")

    oversized_id = uploaded_id(owner, f"edit-oversized-{tag}.png", oversized_png)
    small_id = uploaded_id(owner, f"edit-small-{tag}.png", small_png)
    oversized_path = f"/api/v1/files/{oversized_id}/content"
    small_path = f"/api/v1/files/{small_id}/content"

    file_size_limit(LIMIT_MB)
    rejected_forms = [
        oversized_path,
        oversized_id,
        f"{local.base_url}{oversized_path}",
        [small_path, oversized_path],
    ]
    for image_ref in rejected_forms:
        refused = edit_image(owner, image_ref)
        assert refused.status_code == 413, (
            f"image edit accepted a 2 MB stored image ({image_ref!r}) under a {LIMIT_MB} MB limit "
            f"with HTTP {refused.status_code} (open-webui#36196): {refused.text[:200]}"
        )
        assert f"{LIMIT_MB} MB" in refused.json().get("detail", ""), refused.text

    assert edit_service.requests_to("/images/edits") == [], (
        "a refused oversized stored image still reached the image edit service"
    )

    accepted_small = edit_image(owner, small_path)
    assert accepted_small.status_code == 200, accepted_small.text
    assert len(edit_service.requests_to("/images/edits")) == 1

    # lifting FILE_MAX_SIZE lets the same 2 MB stored image through
    file_size_limit(None)
    accepted_big = edit_image(owner, oversized_path)
    assert accepted_big.status_code == 200, accepted_big.text
    assert len(edit_service.requests_to("/images/edits")) == 2


def test_an_oversized_remote_image_is_refused_by_image_edit(owner, file_size_limit, edit_service):
    tag = uuid.uuid4().hex[:8]
    oversized_png = make_png(2 * MB, seed=b"rembig")
    small_png = make_png(4 * KB, seed=b"remsm")
    oversized_path = f"/remote-oversized-{tag}.png"
    small_path = f"/remote-small-{tag}.png"
    edit_service.route("GET", oversized_path, (200, {"Content-Type": "image/png"}, oversized_png))
    edit_service.route("GET", small_path, (200, {"Content-Type": "image/png"}, small_png))

    file_size_limit(LIMIT_MB)
    refused_sized = edit_image(owner, f"{edit_service.base_url}{oversized_path}")
    assert refused_sized.status_code == 413, (
        f"image edit accepted a 2 MB remote image with Content-Length under a {LIMIT_MB} MB limit "
        f"with HTTP {refused_sized.status_code} (open-webui#36196): {refused_sized.text[:200]}"
    )
    assert f"{LIMIT_MB} MB" in refused_sized.json().get("detail", ""), refused_sized.text

    with chunked_image_server(oversized_png) as chunked_url:
        refused_chunked = edit_image(owner, chunked_url)
    assert refused_chunked.status_code == 413, (
        f"image edit accepted a 2 MB chunked remote image under a {LIMIT_MB} MB limit with HTTP "
        f"{refused_chunked.status_code} (open-webui#36196): {refused_chunked.text[:200]}"
    )
    assert f"{LIMIT_MB} MB" in refused_chunked.json().get("detail", ""), refused_chunked.text
    assert edit_service.requests_to("/images/edits") == [], (
        "a refused oversized remote image still reached the image edit service"
    )

    accepted_small = edit_image(owner, f"{edit_service.base_url}{small_path}")
    assert accepted_small.status_code == 200, accepted_small.text
    assert len(edit_service.requests_to("/images/edits")) == 1


def test_a_repeated_image_in_a_chat_request_is_reused_across_parts(
    local, owner, file_size_limit, listener
):
    tag = uuid.uuid4().hex[:8]
    file_size_limit(None)
    first_png = make_png(16 * KB, seed=b"first")
    second_png = make_png(12 * KB, seed=b"second")
    first_id = uploaded_id(owner, f"repeat-a-{tag}.png", first_png)
    second_id = uploaded_id(owner, f"repeat-b-{tag}.png", second_png)
    first_url = f"/api/v1/files/{first_id}/content"
    second_url = f"/api/v1/files/{second_id}/content"

    stored_sent = chat_image_urls(
        local,
        owner,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect these stored images"},
                    {"type": "image_url", "image_url": {"url": first_url}},
                    {"type": "image_url", "image_url": {"url": f"{first_url}?attachment=true"}},
                    {"type": "image_url", "image_url": {"url": second_url}},
                ],
            },
            {"role": "assistant", "content": "noted"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look at the first image again"},
                    {"type": "image_url", "image_url": {"url": first_url}},
                ],
            },
        ],
    )
    expected_first = f"data:image/png;base64,{base64.b64encode(first_png).decode()}"
    expected_second = f"data:image/png;base64,{base64.b64encode(second_png).decode()}"
    assert stored_sent == [expected_first, expected_first, expected_second, expected_first], (
        "repeated stored images were not delivered intact to the model"
    )

    remote_path = f"/repeated-{tag}.png"
    listener.route("GET", remote_path, (200, {"Content-Type": "image/png"}, first_png))
    remote_url = f"{listener.base_url}{remote_path}"

    remote_sent = chat_image_urls(
        local,
        owner,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare both copies"},
                    {"type": "image_url", "image_url": {"url": remote_url}},
                    {"type": "image_url", "image_url": {"url": remote_url}},
                ],
            },
            {"role": "assistant", "content": "comparing"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "one more look"},
                    {"type": "image_url", "image_url": {"url": remote_url}},
                ],
            },
        ],
    )
    assert remote_sent == [expected_first, expected_first, expected_first]
    fetches = listener.requests_to(remote_path)
    assert len(fetches) == 1, (
        f"a remote image repeated 3 times in one chat request was fetched {len(fetches)} times "
        "instead of once (open-webui#36196)"
    )
