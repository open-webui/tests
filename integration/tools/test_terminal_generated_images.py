"""Journey: an image a model generates or edits is also copied into the selected terminal.

open-webui 0.12.5 `b420726ff`: with a terminal selected in the chat, generating or editing an
image through `generate_image` uploads each new picture to that terminal's working folder, named
after its file id so two pictures never overwrite each other. The tool result the model reads and
the image stored on the reply carry the picture's `machine_path`, so the model can work on it with
the terminal's tools. A failed copy leaves the picture in the chat and carries a `machine_error`
instead; without a terminal nothing is sent to one.

A fake terminal answers the working folder and takes the uploads, and the image engine is a
listener answering as OpenAI's image endpoints. The legacy handler that generates before the
model answers runs only in Legacy function calling mode and is out of scope here.

New for 0.13.1 (2a0e0100b, titled `refac`, issue open-webui/open-webui#33824): editing an image
(folded from `edit_image` into `generate_image` via `image_urls` in `325e066a6`) also takes an
absolute file path on the selected terminal as a source picture. Open WebUI reads the file
through the terminal and sends the image engine the picture as it is on disk, for PNG, JPEG,
WebP and GIF up to 25 megapixels. Any other file, a larger picture, a file the terminal cannot
read and a path in a chat without a terminal are refused with the reason, before the engine is
called.

Discriminates: passes on dev a5f6748ce (retargeted for 325e066a6, which merged `edit_image` into
`generate_image`); each mutation below, made in a backend copy, turned exactly the named tests
red. Removing the terminal upload from image generation and editing fails the copy and failure
tests; the uploaded name built from the image's own name in place of its file id, and the
`directory` query left out of the upload path, each fail the copy test; uploading without a
selected terminal fails the no-terminal test. The terminal path tests all fail with 2a0e0100b's
terminal-read change undone (the path is looked up as a stored file: 404); BMP added to the
accepted formats fails the BMP test, the pixel limit raised to 26 million the over-25-megapixels
test. A terminal file is read up to 50 MB: one byte more is refused with "File exceeds the
52428800-byte limit." With the limit raised by a byte the one-byte-over case fails, and lowered
by a byte both cases.
"""

from __future__ import annotations

import base64
import io
import json
import uuid
from email.parser import BytesParser
from email.policy import HTTP
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image

from harness import upstream as reply
from harness.channel_chat import serve_openai_images
from harness.chat import ask
from harness.image_engines import IMAGES_CONFIG, PNG_BASE64, save_image_settings
from harness.listener import json_answer
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    TerminalRequest,
    configure_terminals,
    read_grant,
    serving_terminal,
)

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

GENERATED_PNG = base64.b64decode(PNG_BASE64)
# a space shows the folder survives the trip through the query string
WORKDIR = "/home/user/my work"
# one tool, as a terminal offering none is refused for the chat
SPEC = {
    "openapi": "3.0.0",
    "info": {"title": "terminal", "version": "1"},
    "paths": {
        "/execute": {
            "post": {
                "operationId": "run_command",
                "responses": {"200": {"description": "ok"}},
            }
        }
    },
}
UPLOAD_FAILED = "File saved in Open WebUI, but upload to the selected terminal failed."
TERMINAL_UNAVAILABLE = "File saved in Open WebUI, but the selected terminal is unavailable."
# the arguments generate_image takes for each mode and the engine endpoint it reaches
DRAWINGS = {
    "generate": ({"prompt": "a lighthouse"}, "/images/generations"),
    "edit": (
        {"prompt": "a lighthouse", "image_urls": [f"data:image/png;base64,{PNG_BASE64}"]},
        "/images/edits",
    ),
}


def _form_parts(headers: dict[str, str], body: bytes, name: str) -> list:
    """The parts of a multipart form sent under the field `name`."""
    content_type = {key.lower(): value for key, value in headers.items()}["content-type"]
    head = f"Content-Type: {content_type}\r\n\r\n".encode()
    form = BytesParser(policy=HTTP).parsebytes(head + body)
    return [
        part
        for part in form.iter_parts()
        if part.get_param("name", header="content-disposition") == name
    ]


def _uploaded_file(request: TerminalRequest) -> tuple[str, bytes]:
    """The file name and bytes of a multipart upload the terminal received."""
    [part] = _form_parts(request.headers, request.body, "file")
    return part.get_filename(), part.get_payload(decode=True)


def _upload_directory_of(path: str) -> list[str]:
    return parse_qs(urlsplit(path).query).get("directory", [])


def _save_upload(request: TerminalRequest):
    """Answer as Open Terminal does: the path the file was written to."""
    name, content = _uploaded_file(request)
    [directory] = _upload_directory_of(request.path)
    return json_answer({"path": f"{directory}/{name}", "size": len(content)})


@pytest.fixture
def image_engine(admin, listener, preserve):
    preserve(IMAGES_CONFIG)
    with admin.client() as client:
        save_image_settings(client, **serve_openai_images(listener))
    return listener


@pytest.fixture
def painter(make_user):
    return make_user()


@pytest.fixture
def terminal(admin, preserve, painter):
    """A terminal the painter may use, working in WORKDIR and saving every upload."""
    preserve(TERMINAL_SERVERS_CONFIG)
    with serving_terminal() as server:
        server.route("GET", "/openapi.json", json_answer(SPEC))
        server.route("GET", "/files/cwd", json_answer({"cwd": WORKDIR}))
        server.route("POST", "/files/upload", _save_upload)
        connection = server.connection()
        connection["config"]["access_grants"] = [read_grant(painter.id)]
        with admin.client() as client:
            configure_terminals(client, connection)
        server.clear()
        yield server, connection["id"]


def _parse_tool_result(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"generate_image returned non-JSON: {raw!r}") from exc


def _draw(painter, upstream, image_engine, mode: str, **options) -> tuple[dict, dict, bytes]:
    """Have the model call `generate_image` in `mode`; returns the image the model was told about,
    the image stored on the reply and the stored picture's bytes."""
    arguments, endpoint = DRAWINGS[mode]
    prompt = f"draw it ({uuid.uuid4().hex[:8]})"
    mentioned = reply.mentioning(prompt)
    upstream.queue(
        reply.tool_call("generate_image", arguments, match=mentioned),
        reply.text("Drawn.", match=mentioned),
    )
    drawn_before = len(image_engine.requests_to(endpoint))
    with painter.client() as client:
        _, message = ask(client, prompt, features={"image_generation": True}, **options)
        stored_images = [file for file in message.get("files") or [] if file.get("type") == "image"]
        assert len(stored_images) == 1, f"{mode} left no single image on the reply: {message}"
        picture = client.get(stored_images[0]["url"])
        assert picture.status_code == 200, picture.text
    assert len(image_engine.requests_to(endpoint)) == drawn_before + 1, f"{mode} never drew"

    follow_ups = [request for request in upstream.chat_requests() if mentioned(request)]
    told = [entry["content"] for entry in follow_ups[-1]["messages"] if entry["role"] == "tool"]
    assert told, (
        f"generate_image ({mode}) never ran; the provider was sent {follow_ups[-1]['messages']}"
    )
    result = _parse_tool_result(told[-1])
    assert len(result.get("images") or []) == 1, f"the model was told {result}"
    return result["images"][0], stored_images[0], picture.content


@pytest.mark.parametrize("mode", DRAWINGS)
def test_a_drawn_image_is_copied_into_the_terminal_working_folder(
    painter, upstream, image_engine, terminal, mode
):
    server, terminal_id = terminal

    told, stored, picture = _draw(painter, upstream, image_engine, mode, machine_id=terminal_id)

    assert picture == GENERATED_PNG
    uploads = server.requests_to("/files/upload")
    assert len(uploads) == 1, f"expected one upload to the terminal, got {len(uploads)}"
    assert _upload_directory_of(uploads[0].path) == [WORKDIR], (
        f"the picture was not put in the terminal's working folder: {uploads[0].path}"
    )
    name, content = _uploaded_file(uploads[0])
    assert name == f"{told['id']}.png", f"the copy is not named after its file id: {name}"
    assert content == GENERATED_PNG, "the terminal got different bytes than the chat shows"

    expected_path = f"{WORKDIR}/{told['id']}.png"
    assert told.get("machine_path") == expected_path, f"the model was not told the path: {told}"
    assert stored.get("machine_path") == expected_path, f"the reply's image has no path: {stored}"
    assert "machine_error" not in told


@pytest.mark.parametrize("failing", ["upload", "working-folder"])
@pytest.mark.parametrize("mode", DRAWINGS)
def test_a_failed_copy_is_reported_and_the_image_still_shows(
    painter, upstream, image_engine, terminal, mode, failing
):
    server, terminal_id = terminal
    if failing == "upload":
        server.route("POST", "/files/upload", json_answer({"detail": "disk full"}, 500))
        expected_error = UPLOAD_FAILED
    else:
        server.route("GET", "/files/cwd", json_answer({"detail": "starting"}, 503))
        expected_error = TERMINAL_UNAVAILABLE

    told, stored, picture = _draw(painter, upstream, image_engine, mode, machine_id=terminal_id)

    assert picture == GENERATED_PNG, "the picture was lost with the failed copy"
    assert told.get("machine_error") == expected_error, f"the model was told {told}"
    assert stored.get("machine_error") == expected_error, f"the reply's image: {stored}"
    assert "machine_path" not in told and "machine_path" not in stored


@pytest.mark.parametrize("mode", DRAWINGS)
def test_without_a_terminal_nothing_is_copied(painter, upstream, image_engine, terminal, mode):
    server, _ = terminal

    told, stored, picture = _draw(painter, upstream, image_engine, mode)

    assert picture == GENERATED_PNG
    assert server.received == [], f"a chat without a terminal reached it: {server.received}"
    for image in (told, stored):
        assert "machine_path" not in image and "machine_error" not in image, image


# generate_image reading its source picture from the selected terminal

SOURCE_FOLDER = "/home/user/my pictures"
FORMATS = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}
NOT_AN_IMAGE_FORMAT = "Image must be PNG, JPEG, WebP, or GIF."
TOO_LARGE = "Image must be at most 25 megapixels."
NO_REACHABLE_TERMINAL = "Reading files requires a machine connection reachable by Open WebUI."


def _picture(file_format: str, size: tuple[int, int] = (3, 2), mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    color = 1 if mode == "1" else (200, 40, 90)
    Image.new(mode, size, color).save(buffer, format=file_format.upper())
    return buffer.getvalue()


def _serve_file(server, path: str, content: bytes) -> None:
    def view(request: TerminalRequest):
        if parse_qs(urlsplit(request.path).query).get("path") != [path]:
            return 404, {"Content-Type": "application/json"}, b'{"detail": "not found"}'
        return 200, {"Content-Type": "application/octet-stream"}, content

    server.route("GET", "/files/view", view)


def _edit_from(actor, upstream, image_engine, image_url: str, **options) -> tuple[dict, list]:
    """Have the model edit `image_url`; returns what the tool told it and the engine's new edits."""
    prompt = f"edit it ({uuid.uuid4().hex[:8]})"
    mentioned = reply.mentioning(prompt)
    arguments = {"prompt": "make it blue", "image_urls": [image_url]}
    upstream.queue(
        reply.tool_call("generate_image", arguments, match=mentioned),
        reply.text("Edited.", match=mentioned),
    )
    edits_before = len(image_engine.requests_to("/images/edits"))
    with actor.client() as client:
        ask(client, prompt, features={"image_generation": True}, **options)
    follow_ups = [request for request in upstream.chat_requests() if mentioned(request)]
    told = [entry["content"] for entry in follow_ups[-1]["messages"] if entry["role"] == "tool"]
    assert told, f"generate_image never ran; the provider was sent {follow_ups[-1]['messages']}"
    return _parse_tool_result(told[-1]), image_engine.requests_to("/images/edits")[edits_before:]


def _sent_pictures(edit) -> list[tuple[str, bytes]]:
    return [
        (part.get_content_type(), part.get_payload(decode=True))
        for part in _form_parts(edit.headers, edit.body, "image[]")
    ]


@pytest.mark.parametrize("file_format", FORMATS)
def test_a_picture_on_the_terminal_is_edited_from_its_path(
    painter, upstream, image_engine, terminal, file_format
):
    server, terminal_id = terminal
    path = f"{SOURCE_FOLDER}/photo.{file_format}"
    source = _picture(file_format)
    _serve_file(server, path, source)

    told, edits = _edit_from(painter, upstream, image_engine, path, machine_id=terminal_id)

    assert told.get("status") == "success", f"editing {path} failed; the model was told {told}"
    reads = server.requests_to("/files/view")
    assert [parse_qs(urlsplit(read.path).query).get("path") for read in reads] == [[path]], (
        f"the terminal was not asked once for {path}: {[read.path for read in reads]}"
    )
    assert len(edits) == 1, f"the image engine got {len(edits)} edits"
    assert _sent_pictures(edits[0]) == [(FORMATS[file_format], source)], (
        "the engine was not sent the terminal's picture as it is on disk"
    )


@pytest.mark.parametrize(
    "content, expected_error",
    [
        pytest.param(_picture("bmp"), NOT_AN_IMAGE_FORMAT, id="bmp"),
        pytest.param(_picture("png", (5001, 5000), "1"), TOO_LARGE, id="over-25-megapixels"),
        pytest.param(b"just some notes\n", "cannot identify image file", id="text"),
    ],
)
def test_a_terminal_file_that_is_no_supported_picture_is_refused_before_the_engine(
    painter, upstream, image_engine, terminal, content, expected_error
):
    server, terminal_id = terminal
    path = f"{SOURCE_FOLDER}/source"
    _serve_file(server, path, content)

    told, edits = _edit_from(painter, upstream, image_engine, path, machine_id=terminal_id)

    assert server.requests_to("/files/view"), "the terminal was never asked for the file"
    assert expected_error in (told.get("error") or ""), f"the model was told {told}"
    assert edits == [], "a picture generate_image refuses still reached the image engine"


def test_a_picture_of_exactly_25_megapixels_is_edited(painter, upstream, image_engine, terminal):
    server, terminal_id = terminal
    path = f"{SOURCE_FOLDER}/poster.png"
    source = _picture("png", (5000, 5000), "1")
    _serve_file(server, path, source)

    told, edits = _edit_from(painter, upstream, image_engine, path, machine_id=terminal_id)

    assert told.get("status") == "success", f"a 25 megapixel picture was refused: {told}"
    assert [picture for _, picture in _sent_pictures(edits[0])] == [source]


def test_a_path_the_terminal_cannot_read_is_reported(painter, upstream, image_engine, terminal):
    server, terminal_id = terminal
    _serve_file(server, f"{SOURCE_FOLDER}/other.png", _picture("png"))
    missing = f"{SOURCE_FOLDER}/missing.png"

    told, edits = _edit_from(painter, upstream, image_engine, missing, machine_id=terminal_id)

    assert told.get("error") == f"Could not read {missing} from the machine.", told
    assert edits == []


def test_a_path_without_a_terminal_reads_nothing(painter, upstream, image_engine, terminal):
    server, _ = terminal

    told, edits = _edit_from(painter, upstream, image_engine, f"{SOURCE_FOLDER}/photo.png")

    assert told.get("error") == NO_REACHABLE_TERMINAL, f"the model was told {told}"
    assert server.requests_to("/files/view") == [], "a chat without a terminal read from one"
    assert edits == []


# the largest terminal file generate_image reads, in bytes
FILE_LIMIT = 50 * 1024 * 1024


@pytest.mark.parametrize(
    ("size", "expected_error"),
    [
        (FILE_LIMIT + 1, f"File exceeds the {FILE_LIMIT}-byte limit."),
        (FILE_LIMIT, "cannot identify image file"),
    ],
    ids=["one-byte-over", "at-the-limit"],
)
def test_a_terminal_file_over_50_megabytes_is_not_read_as_a_picture(
    painter, upstream, image_engine, terminal, size, expected_error
):
    server, terminal_id = terminal
    path = f"{SOURCE_FOLDER}/scan.png"
    # no picture at either size, so a file within the limit fails later, on its content
    _serve_file(server, path, b"\0" * size)

    told, edits = _edit_from(painter, upstream, image_engine, path, machine_id=terminal_id)

    assert expected_error in (told.get("error") or ""), (
        f"for a terminal file of {size} bytes the model was told {told}"
    )
    assert edits == [], "the oversized file still reached the image engine"
