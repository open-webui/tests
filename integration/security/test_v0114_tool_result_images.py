"""Regression: base64 images inside tool results reached the model as text.

open-webui 0.11.4, PR #29665 (issue #29208), two commits in `utils/middleware.py`:

* `afda09454`: only a tool result that was exactly one image data URI was moved out of the
  model's context. An image inside a returned object or list was serialised into the tool
  message as base64 text, so one screenshot could cost hundreds of thousands of tokens. Every
  string that is entirely one image data URI is now attached as an image and replaced by an
  `[image]` marker, wherever it sits. The list branch also stopped removing entries from the
  list it iterated, which had skipped every second data URI.
* `d372bec70`: a tool image in a saved chat is written to a file and referred to by URL instead
  of sitting inline in the chat JSON, falling back to the inline data URL whenever storing is not
  applicable or fails.
* `ab288bf02a` (PR #37193, issue #37132): base64 tool images whose MIME subtype contains `+`, `-`
  or `.` or carries parameters (SVG, ICO, DNG) are now stored as files too, and formats with no
  known extension no longer get a `.png` suffix that rewrites their MIME type.

An admin's Python tool, readable by every account, returns the images; the scripted model calls
it (native function calling, the default) and a fresh user checks what the provider is sent
next, what the chat keeps and which files were stored. The tool types whose results arrive in
their own shape get the same check: an OpenAPI tool server and a terminal answer with a JSON
body, an MCP server with a text content item holding the JSON.

`test_an_image_in_an_mcp_tools_json_text_is_attached` is red on dev 1c010b438: the echo tool,
written with the official MCP SDK, also sends its text as structured data, and that `{"result":
...}` copy reaches the model with the image's base64 still in it (open-webui/open-webui#32126, fixed
by ab15284a4).

Discriminates: passes on cecfffe15c. With `afda09454` reverted every test fails except the bare
screenshot row, the non-base64 inline fallback and the deliberate-limits test (base64 in the tool
message, nothing attached); with `d372bec70` reverted the saved chat test, the SVG/ICO/DNG test
and the three broad rows fail (the image stays inline, no file is stored). With `ab288bf02a`
reverted (or only its `.png` fallback restored) the SVG/ICO/DNG test fails (SVG/ICO/DNG stay inline
or DNG is rewritten to `image/png`). Dropping the fallback on a storage error, the fallback on an
empty stored URL or the saved-chat check each turns exactly its own nearby test red.
"""

from __future__ import annotations

import base64
import json
import re
import time
import uuid

import pytest

from harness import upstream as reply
from harness.chat import ChatTurn, ask, send_message
from harness.listener import json_answer
from harness.mcp_server import TOOL_SERVERS, mcp_connection, serving_mcp
from harness.python_tools import python_tool
from harness.socket_client import connected
from harness.terminal_server import (
    TERMINAL_SERVERS_CONFIG,
    configure_terminals,
    read_grant,
    serving_terminal,
)
from harness.tool_calls import without_hidden_calls
from harness.upstream import conversation

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
SVG_BYTES = b"<svg xmlns='http://www.w3.org/2000/svg'/>"
ICO_BYTES = b"\x00\x00\x01\x00ico-bytes"
DNG_BYTES = b"II*\x00dng-bytes"


def data_url(mime_type: str, payload: bytes) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(payload).decode()}"


PNG = data_url("image/png", PNG_BYTES)
JPEG = data_url("image/jpeg", b"jpeg-bytes-of-a-screenshot")
PDF = data_url("application/pdf", b"%PDF-1.4 a report")
SVG = data_url("image/svg+xml", SVG_BYTES)
SVG_CHARSET = data_url("image/svg+xml;charset=utf-8", SVG_BYTES)
ICO = data_url("image/x-icon", ICO_BYTES)
DNG = data_url("image/x-adobe-dng", DNG_BYTES)
INLINE_SVG = "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>"
STORED_FILE_URL = re.compile(r"^/api/v1/files/[^/]+/content$")

TOOL_SOURCE = f'''
import base64


class Tools:
    async def render_chart(self) -> dict:
        """Render the sales chart."""
        return {{"chart": {PNG!r}, "summary": "chart of sales"}}

    async def take_screenshot(self) -> str:
        """Take one screenshot."""
        return {PNG!r}

    async def take_screenshots(self) -> list:
        """Take two screenshots."""
        return [{PNG!r}, {JPEG!r}]

    async def render_frames(self) -> dict:
        """Render the animation frames."""
        return {{"frames": ({{"shot": {PNG!r}}}, {{"shot": {JPEG!r}}})}}

    async def export_report(self) -> list:
        """Export the report with its chart."""
        return [{PNG!r}, {PDF!r}, "plain text"]

    async def describe_documents(self) -> dict:
        """Describe the documents."""
        return {{"doc": {PDF!r}, "caption": "see {PNG} above", "count": 3, "none": None}}

    async def draw_diagram(self) -> dict:
        """Draw the diagram."""
        return {{"svg": {SVG_CHARSET!r}, "ico": {ICO!r}, "dng": {DNG!r}}}

    async def draw_inline_svg(self) -> str:
        """Draw a plain non-base64 SVG data URI."""
        return {INLINE_SVG!r}

    async def capture_screen(self) -> dict:
        """Capture the whole screen."""
        return {{"screen": "data:image/png;base64," + base64.b64encode(bytes(1_200_000)).decode()}}
'''


@pytest.fixture(scope="module")
def image_tool(admin):
    with python_tool(admin, TOOL_SOURCE, name="Image tools") as tool_id:
        yield tool_id


@pytest.fixture
def one_megabyte_file_limit(admin):
    with admin.client() as client:
        current = client.get("/api/v1/retrieval/config")
        assert current.status_code == 200, current.text
        before = current.json()["FILE_MAX_SIZE"]
        limited = client.post("/api/v1/retrieval/config/update", json={"FILE_MAX_SIZE": 1})
        assert limited.status_code == 200, limited.text
        yield
        # `preserve` cannot restore this one: posting back null leaves the limit in place
        restored = client.post(
            "/api/v1/retrieval/config/update",
            json={"FILE_MAX_SIZE": "" if before is None else before},
        )
        assert restored.status_code == 200, restored.text


def run_tool(client, upstream, tool_id: str, method: str) -> tuple[ChatTurn, dict, str]:
    prompt = f"please run {method} {uuid.uuid4().hex[:8]}"
    upstream.queue(
        reply.tool_call(method, {}, match=reply.mentioning(prompt)),
        reply.text("done", match=reply.mentioning(prompt)),
    )
    turn, message = ask(client, prompt, tool_ids=[tool_id])
    assert message["content"] == "done", message
    return turn, message, prompt


def request_after_the_tool(upstream, prompt: str) -> dict:
    matches = reply.mentioning(prompt)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        requests = [request for request in upstream.chat_requests() if matches(request)]
        if len(requests) >= 2:
            break
        time.sleep(0.1)
    requests = [request for request in upstream.chat_requests() if matches(request)]
    assert len(requests) == 2, f"expected the tool round trip, got {len(requests)} requests"
    return requests[-1]


def tool_message(request: dict) -> str:
    return next(entry["content"] for entry in conversation(request) if entry["role"] == "tool")


def attached_images(request: dict) -> list[str]:
    return [
        part["image_url"]["url"]
        for entry in conversation(request)
        if isinstance(entry["content"], list)
        for part in entry["content"]
        if part.get("type") == "image_url"
    ]


def payload_of(url: str) -> str:
    return url.split(",", 1)[1]


def tool_output(message: dict) -> dict:
    output = without_hidden_calls(message["output"])
    return next(item for item in output if item["type"] == "function_call_output")


def kept_image_urls(message: dict) -> list[str]:
    """The tool images as the chat keeps them for the next model call."""
    parts = tool_output(message)["output"]
    return [part["image_url"] for part in parts if part["type"] == "input_image"]


def stored_files(client) -> list[dict]:
    listing = client.get("/api/v1/files/")
    assert listing.status_code == 200, listing.text
    return listing.json()["items"]


def test_an_image_inside_a_returned_object_is_attached_not_serialised(
    make_user, upstream, image_tool
):
    with make_user().client() as client:
        _, _, prompt = run_tool(client, upstream, image_tool, "render_chart")
    sent = request_after_the_tool(upstream, prompt)

    assert payload_of(PNG) not in tool_message(sent), "the image reached the model as text"
    assert json.loads(tool_message(sent)) == {"chart": "[image]", "summary": "chart of sales"}
    assert attached_images(sent) == [PNG]


def test_a_saved_chat_refers_to_the_stored_image_instead_of_carrying_it(
    make_user, upstream, image_tool
):
    with make_user().client() as client:
        turn, message, _ = run_tool(client, upstream, image_tool, "render_chart")
        saved = client.get(f"/api/v1/chats/{turn.chat_id}")
        assert saved.status_code == 200, saved.text
        [image_url] = kept_image_urls(message)
        served = client.get(image_url)

    assert STORED_FILE_URL.match(image_url), f"the chat keeps the image inline: {image_url[:40]}"
    assert payload_of(PNG) not in saved.text
    assert served.status_code == 200
    assert served.content == PNG_BYTES


@pytest.mark.parametrize(
    "method, images",
    [
        ("take_screenshot", [PNG]),
        ("take_screenshots", [PNG, JPEG]),
        ("render_frames", [PNG, JPEG]),
    ],
)
def test_every_image_in_a_tool_result_is_attached_stored_and_kept_out_of_the_text(
    make_user, upstream, image_tool, method, images
):
    with make_user().client() as client:
        _, _, prompt = run_tool(client, upstream, image_tool, method)
        files = stored_files(client)
    sent = request_after_the_tool(upstream, prompt)

    assert not [image for image in images if payload_of(image) in tool_message(sent)]
    assert attached_images(sent) == images
    assert len(files) == len(images)


def test_a_non_image_data_uri_in_a_list_is_filed_as_data_beside_the_image(
    make_user, upstream, image_tool
):
    with make_user().client() as client:
        _, message, prompt = run_tool(client, upstream, image_tool, "export_report")
    sent = request_after_the_tool(upstream, prompt)

    assert json.loads(tool_message(sent)) == {"results": ["[image]", "plain text"]}
    assert attached_images(sent) == [PNG]
    assert tool_output(message)["files"] == [{"type": "data", "content": PDF}]


def test_only_values_that_are_entirely_an_image_data_uri_are_taken_out(
    make_user, upstream, image_tool
):
    """A PDF data URI and an image data URI wrapped in text stay where they are, by design."""
    with make_user().client() as client:
        _, _, prompt = run_tool(client, upstream, image_tool, "describe_documents")
        files = stored_files(client)
    sent = request_after_the_tool(upstream, prompt)

    assert json.loads(tool_message(sent)) == {
        "doc": PDF,
        "caption": f"see {PNG} above",
        "count": 3,
        "none": None,
    }
    assert attached_images(sent) == []
    assert files == []


def test_a_temporary_chat_attaches_the_image_without_storing_a_file(
    make_user, upstream, image_tool
):
    person = make_user()
    prompt = f"please run render_chart {uuid.uuid4().hex[:8]}"
    upstream.queue(
        reply.tool_call("render_chart", {}, match=reply.mentioning(prompt)),
        reply.text("done", match=reply.mentioning(prompt)),
    )
    with connected(person) as tab, person.client() as client:
        send_message(
            client,
            prompt,
            chat_id=tab.temporary_chat_id(),
            session_id=tab.sid,
            tool_ids=[image_tool],
        )
        sent = request_after_the_tool(upstream, prompt)
        files = stored_files(client)

    assert "[image]" in tool_message(sent)
    assert attached_images(sent) == [PNG]
    assert files == [], "a temporary chat wrote the tool image to a file"


def test_svg_ico_and_dng_images_are_stored_as_files_in_their_real_format(
    make_user, upstream, image_tool
):
    with make_user().client() as client:
        turn, message, prompt = run_tool(client, upstream, image_tool, "draw_diagram")
        saved = client.get(f"/api/v1/chats/{turn.chat_id}")
        assert saved.status_code == 200, saved.text
        image_urls = kept_image_urls(message)
        served = [client.get(url) for url in image_urls]
        files = stored_files(client)
    sent = request_after_the_tool(upstream, prompt)

    assert len(image_urls) == 3, f"expected all three stored image URLs, got {image_urls}"
    assert all(STORED_FILE_URL.match(url) for url in image_urls), (
        f"a tool image stayed inline in the chat: {image_urls}"
    )
    for image in (SVG_CHARSET, ICO, DNG):
        assert payload_of(image) not in saved.text
        assert payload_of(image) not in tool_message(sent)
    assert len(files) == 3
    assert [response.status_code for response in served] == [200, 200, 200]
    assert [response.content for response in served] == [SVG_BYTES, ICO_BYTES, DNG_BYTES]
    # DNG has no known extension and must keep its own MIME type instead of becoming PNG.
    assert served[2].headers["content-type"].startswith("image/x-adobe-dng"), (
        f"the stored DNG lost its format on download: {served[2].headers['content-type']}"
    )
    attached = attached_images(sent)
    assert len(attached) == 3, f"expected all three images attached for the model, got {attached}"
    assert attached[0] == SVG
    assert attached[1] in (ICO, data_url("image/vnd.microsoft.icon", ICO_BYTES))
    assert attached[2] == DNG


def test_an_image_the_store_cannot_handle_stays_inline(make_user, upstream, image_tool):
    with make_user().client() as client:
        _, message, prompt = run_tool(client, upstream, image_tool, "draw_inline_svg")
        files = stored_files(client)

    assert kept_image_urls(message) == [INLINE_SVG]
    assert attached_images(request_after_the_tool(upstream, prompt)) == [INLINE_SVG]
    assert files == []


def test_an_image_refused_by_the_file_size_limit_stays_inline(
    make_user, upstream, image_tool, one_megabyte_file_limit
):
    with make_user().client() as client:
        _, message, _ = run_tool(client, upstream, image_tool, "capture_screen")
        files = stored_files(client)

    [image_url] = kept_image_urls(message)
    assert image_url.startswith("data:image/png;base64,")
    assert files == []


# --- Tool types whose results arrive in their own shape ---

GRAPH = {"graph": PNG}
GRAPH_WITHOUT_IMAGE = {"graph": "[image]"}


def openapi_spec(operation_id: str, path: str) -> dict:
    operation = {"operationId": operation_id, "responses": {"200": {"description": "ok"}}}
    return {
        "openapi": "3.0.0",
        "info": {"title": operation_id, "version": "1"},
        "paths": {path: {"post": operation}},
    }


def assert_image_attached_not_serialised(upstream, prompt: str, tool_type: str) -> None:
    sent = request_after_the_tool(upstream, prompt)
    assert payload_of(PNG) not in tool_message(sent), f"the {tool_type} image reached the model"
    assert json.loads(tool_message(sent)) == GRAPH_WITHOUT_IMAGE
    assert attached_images(sent) == [PNG]


def test_an_image_in_a_tool_servers_json_body_is_attached(
    admin, make_user, upstream, preserve, listener
):
    preserve(TOOL_SERVERS)
    listener.route("GET", "/graphs/openapi.json", json_answer(openapi_spec("make_graph", "/graph")))
    listener.route("POST", "/graphs/graph", json_answer(GRAPH))
    grants = [read_grant("*")]
    connection = {
        "url": f"{listener.base_url}/graphs",
        "path": "openapi.json",
        "type": "openapi",
        "auth_type": "none",
        "key": "",
        "config": {"enable": True, "access_grants": grants},
        "info": {"id": "graphs", "name": "Graphs"},
    }
    with admin.client() as client:
        saved = client.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
    assert saved.status_code == 200, saved.text

    prompt = f"draw the graph {uuid.uuid4().hex[:8]}"
    upstream.queue(
        reply.tool_call("make_graph", {}, match=reply.mentioning(prompt)),
        reply.text("done", match=reply.mentioning(prompt)),
    )
    with make_user().client() as client:
        ask(client, prompt, tool_ids=["server:graphs"])

    assert_image_attached_not_serialised(upstream, prompt, "tool server")


def test_an_image_in_a_terminals_json_body_is_attached(admin, make_user, upstream, preserve):
    preserve(TERMINAL_SERVERS_CONFIG)
    prompt = f"plot it in the terminal {uuid.uuid4().hex[:8]}"
    with serving_terminal() as terminal:
        terminal.route("GET", "/openapi.json", json_answer(openapi_spec("run_command", "/execute")))
        terminal.route("POST", "/execute", json_answer(GRAPH))
        connection = terminal.connection(config={"access_grants": [read_grant("*")]})
        with admin.client() as client:
            configure_terminals(client, connection)

        upstream.queue(
            reply.tool_call("run_command", {}, match=reply.mentioning(prompt)),
            reply.text("done", match=reply.mentioning(prompt)),
        )
        with make_user().client() as client:
            ask(client, prompt, machine_id=connection["id"])

    assert_image_attached_not_serialised(upstream, prompt, "terminal")


def test_an_image_in_an_mcp_tools_json_text_is_attached(admin, make_user, upstream, preserve):
    preserve(TOOL_SERVERS)
    prompt = f"echo the graph {uuid.uuid4().hex[:8]}"
    with serving_mcp() as url:
        connection = mcp_connection(url, "graphs_mcp", [read_grant("*")])
        with admin.client() as client:
            saved = client.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [connection]})
        assert saved.status_code == 200, saved.text

        upstream.queue(
            reply.tool_call(
                "graphs_mcp_echo", {"text": json.dumps(GRAPH)}, match=reply.mentioning(prompt)
            ),
            reply.text("done", match=reply.mentioning(prompt)),
        )
        with make_user().client() as client:
            ask(client, prompt, tool_ids=["server:mcp:graphs_mcp"])

    assert_image_attached_not_serialised(upstream, prompt, "MCP")
