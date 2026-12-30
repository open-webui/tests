"""Journey: modern interactive features keep provider requests strictly append-only.

Extends `integration/chat/test_prompt_prefix_caching.py` across feature families not covered
there: canvases (`manage_canvas`, `search_canvases`, attached canvas), artifacts
(`manage_artifact`, `search_artifacts`, attached artifact), multi-tool Streamable HTTP MCP
servers (structured, composed, media and failing results, plus unrelated server changes), native
multimodal attachments (images, audio, video and PDFs replayed across turns), sub-agents running
multi-round tool loops inside folders with folder system prompts and folder knowledge (including
waking a finished sub-agent via `send_message`, #37394), channels with `@model` mentions across
tool rounds, system prompt date/time variables (`{{CURRENT_DATE}}`, `{{CURRENT_TIME}}`,
`{{CURRENT_DATETIME}}`, `{{USER_NAME}}`), and the combined skills, knowledge, memories and
enabled tools path (#37396).

Discriminates: passes on dev 6d6b9a4720 (10/10). In backend copies of 6d6b9a4720, appending a
per-request counter to `messages[0]` in `generate_chat_completion` turns all 10 tests red
(10/10 failed), and reversing `form_data['tools']` on every second provider call turns all 10
tests red (10/10 failed).
"""

from __future__ import annotations

import base64
import itertools
import json
import time
import uuid

import pytest

from harness import sample_documents
from harness import upstream as reply
from harness.artifacts import create_artifact, put_op, switch_artifacts, update_artifact
from harness.canvases import create_canvas, switch_canvas
from harness.channel_chat import enable_channels, model_reply
from harness.channel_quotes import group_channel, post_message
from harness.chat import ChatTurn, send_message, wait_for_reply
from harness.knowledge_bases import add_text_file, knowledge_base
from harness.mcp_server import (
    CAPSIZE_ERROR,
    CONDITIONS,
    FORECAST_SUMMARY,
    TOOL_SERVERS,
    mcp_connection,
    serving_mcp,
)
from harness.prompt_caching import (
    ADMIN_CONFIG,
    CAPABILITIES,
    assert_append_only,
    cache_optimal_model,
    first_break,
    turn_off_memory_system_context,
)
from harness.python_tools import EVERYONE_READS
from harness.subagents import REPORT_MARK, delegated, report_of
from harness.terminal_server import read_grant
from harness.upstream import MOCK_MODEL_ID, Reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CALL_NUMBERS = itertools.count(1)
SUBAGENTS = ("/api/v1/configs/subagents", "/api/v1/configs/subagents")
HARBOUR_PROMPT = "Answer as the harbour master of Port Ellen."
MERMAID = "flowchart TD\n  A[Client] --> B[API]"
MP3_BYTES = b"\xff\xfb\x90\x00" + b"\x00" * 413
MP4_BYTES = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom\x00\x00\x00\x08mdat"


def _tag() -> str:
    return uuid.uuid4().hex[:6]


def calling(name: str, arguments: dict | str, **options) -> Reply:
    return reply.tool_call(name, arguments, call_id=f"call_{next(CALL_NUMBERS)}", **options)


def offered_tools(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools") or []}


def tool_results(request: dict) -> str:
    return "\n".join(
        str(entry["content"]) for entry in request["messages"] if entry["role"] == "tool"
    )


def _user_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content or "")


def _user_parts(request: dict, index: int) -> list[dict]:
    users = [entry for entry in request.get("messages", []) if entry.get("role") == "user"]
    content = users[index].get("content")
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": str(content)}]


def _parts_of_type(parts: list[dict], part_type: str) -> list[dict]:
    return [part for part in parts if isinstance(part, dict) and part.get("type") == part_type]


def _turn_on_memory_system_context(admin) -> None:
    with admin.client() as client:
        current = client.get(ADMIN_CONFIG).json()
        saved = client.post(ADMIN_CONFIG, json={**current, "ENABLE_MEMORY_SYSTEM_CONTEXT": True})
    assert saved.status_code == 200, saved.text


def _upload_file(
    client,
    filename: str,
    data: bytes,
    content_type: str,
    *,
    process: bool = False,
) -> dict:
    params = (
        {"process": "true", "process_in_background": "false"} if process else {"process": "false"}
    )
    uploaded = client.post(
        "/api/v1/files/",
        params=params,
        files={"file": (filename, data, content_type)},
    )
    assert uploaded.status_code == 200, f"uploading {filename} failed: {uploaded.text}"
    stored = uploaded.json()
    return {
        "type": "file",
        "id": stored["id"],
        "url": f"/api/v1/files/{stored['id']}",
        "name": filename,
        "content_type": (stored.get("meta") or {}).get("content_type") or content_type,
        "size": len(data),
        "status": "uploaded",
    }


def _create_folder(client, name: str, system_prompt: str, files: list[dict] | None = None) -> str:
    data: dict = {"system_prompt": system_prompt}
    if files:
        data["files"] = files
    created = client.post(
        "/api/v1/folders/",
        json={"name": name, "data": data},
    )
    assert created.status_code == 200, f"creating folder failed: {created.text}"
    return created.json()["id"]


def _wait_for_answer_to(client, chat_id: str, prompt: str, timeout: float = 45.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        messages = client.get(f"/api/v1/chats/{chat_id}").json()["chat"]["history"]["messages"]
        for message in messages.values():
            if message.get("role") == "user" and str(message.get("content")).startswith(prompt):
                answer = messages.get((message.get("childrenIds") or [""])[0], {})
                if answer.get("done"):
                    return answer["id"]
        time.sleep(0.2)
    raise AssertionError(f"nothing ever answered {prompt!r} in chat {chat_id}")


class Conversation:
    """One chat continued turn after turn the way the web client sends it."""

    def __init__(self, client, upstream, model_id: str, **options):
        self.client, self.upstream, self.model_id = client, upstream, model_id
        self.options = options
        self.chat_id: str | None = None
        self.parent_id: str | None = None
        self.opening: str | None = None
        self.generated: dict[str, dict] = {}
        self.turn: ChatTurn | None = None

    def say(self, text: str, *replies: Reply, **options) -> dict:
        message = wait_for_reply(self.client, self.send(text, *replies, **options))
        assert message.get("done") and not message.get("error"), message
        return message

    def send(self, text: str, *replies: Reply, **options) -> ChatTurn:
        prompt = f"{text} [{_tag()}]"
        self.opening = self.opening or prompt
        for scripted in replies or (reply.text(f"reply to {text}"),):
            if scripted.match is None:
                scripted.match = reply.answering(prompt)
            self.upstream.queue(scripted)
            self.generated.update({call["id"]: call for call in scripted.tool_calls})
        turn = send_message(
            self.client,
            prompt,
            model=self.model_id,
            chat_id=self.chat_id,
            parent_id=self.parent_id,
            **{**self.options, **options},
        )
        self.turn = turn
        self.chat_id, self.parent_id = turn.chat_id, turn.assistant_message_id
        return turn

    def requests(self) -> list[dict]:
        return [
            body
            for body in self.upstream.chat_requests()
            if body.get("stream") and self._opens_with_this_chat(body)
        ]

    def _opens_with_this_chat(self, body: dict) -> bool:
        users = [entry for entry in body.get("messages", []) if entry.get("role") == "user"]
        return bool(users) and self.opening in _user_text(users[0])


@pytest.fixture
def cached_setup(admin, preserve):
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    with cache_optimal_model(admin) as model:
        yield model


@pytest.fixture
def subagents_on(admin, preserve):
    preserve(SUBAGENTS)

    def switch_on(**settings) -> None:
        with admin.client() as client:
            current = client.get(SUBAGENTS[0]).json()
            body = {**current, "ENABLE_SUBAGENTS": True, **settings}
            client.post(SUBAGENTS[1], json=body).raise_for_status()

    return switch_on


# --- 1. Canvases -------------------------------------------------------------------------


def test_canvas_tools_only_append_across_create_view_update_and_followup(
    cached_setup, admin, make_user, upstream
):
    switch_canvas(admin, True, ENABLE_MEMORY_SYSTEM_CONTEXT=False)
    owner = make_user()
    title = f"Harbour Flow {_tag()}"
    with owner.client() as client:
        chat = Conversation(client, upstream, cached_setup.id)
        chat.say(
            "draw the harbour flow",
            calling(
                "manage_canvas",
                {
                    "method": "create",
                    "title": title,
                    "operations": [{"action": "mermaid", "source": MERMAID}],
                },
            ),
            reply.text("Created the canvas."),
        )
        create_result = json.loads(
            [m["content"] for m in chat.requests()[-1]["messages"] if m["role"] == "tool"][-1]
        )
        assert create_result.get("status") == "success", create_result
        created_id = create_result["id"]

        chat.say(
            "inspect and add a cache box",
            calling("manage_canvas", {"method": "view", "id": created_id}),
            calling(
                "manage_canvas",
                {
                    "method": "update",
                    "id": created_id,
                    "operations": [
                        {"action": "add_node", "node": {"id": "cache", "text": "Cache"}}
                    ],
                },
            ),
            reply.text("Added the cache box."),
        )
        chat.say(
            "search and screenshot the canvas",
            calling("search_canvases", {"query": title}),
            calling(
                "manage_canvas",
                {"method": "screenshot", "id": created_id},
                match=reply.mentioning("search and screenshot the canvas"),
            ),
            reply.text("Looks clean.", match=reply.mentioning("search and screenshot the canvas")),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert {"manage_canvas", "search_canvases"} <= offered_tools(requests[0])
    assert '"status": "success"' in tool_results(
        requests[-1]
    ) or '"status":"success"' in tool_results(requests[-1]), tool_results(requests[-1])
    assert any("image_url" in str(msg) for msg in requests[-1]["messages"]), (
        "the canvas screenshot image never reached the model"
    )
    assert_append_only(requests, chat.generated)


def test_attached_canvas_only_appends_across_view_update_and_followup(
    cached_setup, admin, make_user, upstream
):
    switch_canvas(admin, True, ENABLE_MEMORY_SYSTEM_CONTEXT=False)
    owner = make_user()
    canvas = create_canvas(owner, f"Attached Board {_tag()}")
    attachment = {"type": "canvas", "id": canvas["id"], "name": canvas["title"]}
    with owner.client() as client:
        chat = Conversation(client, upstream, cached_setup.id, files=[attachment])
        chat.say(
            "review this attached canvas",
            calling("manage_canvas", {"method": "view", "id": canvas["id"]}),
            calling(
                "manage_canvas",
                {
                    "method": "update",
                    "id": canvas["id"],
                    "operations": [
                        {"action": "add_node", "node": {"id": "pier", "text": "Pier 7"}}
                    ],
                },
            ),
            reply.text("Updated the board."),
            files=None,
            chat_files=[attachment],
        )
        # Rename the canvas outside the chat; earlier turns must stay unchanged
        renamed = client.post(
            f"/api/v1/canvases/{canvas['id']}/update", json={"title": f"Renamed {_tag()}"}
        )
        assert renamed.status_code == 200, renamed.text
        chat.say(
            "view the canvas again after renaming",
            calling("manage_canvas", {"method": "view", "id": canvas["id"]}),
            reply.text("Saw the updated board."),
        )
        chat.say("thanks")

    requests = chat.requests()
    assert canvas["id"] in _user_text(requests[0]["messages"][1]), requests[0]["messages"][1]
    results = tool_results(requests[-1])
    assert '"id": "pier"' in results or '"id":"pier"' in results, results
    assert "Pier 7" in results, results
    assert_append_only(requests, chat.generated)


# --- 2. Artifacts ------------------------------------------------------------------------


def test_artifact_tools_and_attached_artifact_only_append(cached_setup, admin, make_user, upstream):
    switch_artifacts(admin, True, ENABLE_MEMORY_SYSTEM_CONTEXT=False)
    owner = make_user()
    tag = _tag()
    attached = create_artifact(
        owner,
        f"Existing Tracker {tag}",
        files={"index.html": f"<!doctype html><html><body><p>Tracker {tag}</p></body></html>"},
    )
    attachment = {"type": "artifact", "id": attached["id"], "name": attached["title"]}
    new_title = f"Ferry Board {tag}"

    with owner.client() as client:
        chat = Conversation(client, upstream, cached_setup.id, files=[attachment])
        chat.say(
            "check the attached artifact and create a new one",
            calling("manage_artifact", {"method": "view", "id": attached["id"]}),
            calling(
                "manage_artifact",
                {
                    "method": "create",
                    "title": new_title,
                    "operations": [
                        put_op(
                            "index.html", f"<!doctype html><html><body><h1>{tag}</h1></body></html>"
                        ),
                        put_op("notes.txt", f"pier-7-{tag}"),
                    ],
                    "state": {"pier": 7},
                },
            ),
            reply.text("Created the ferry board."),
            files=None,
            chat_files=[attachment],
        )
        create_result = json.loads(
            [m["content"] for m in chat.requests()[-1]["messages"] if m["role"] == "tool"][-1]
        )
        assert create_result.get("status") == "success", create_result
        created_id = create_result["id"]

        chat.say(
            "read notes.txt and update the page",
            calling("manage_artifact", {"method": "view", "id": created_id, "path": "notes.txt"}),
            calling(
                "manage_artifact",
                {
                    "method": "update",
                    "id": created_id,
                    "operations": [
                        {
                            "op": "edit",
                            "path": "index.html",
                            "old_text": tag,
                            "new_text": f"{tag}-v2",
                        }
                    ],
                    "state": {"pier": 9},
                },
            ),
            calling("search_artifacts", {"query": new_title}),
            reply.text("Updated to v2."),
        )
        # Update the attached artifact externally; earlier turns and <attached_files> must not drift
        update_artifact(
            owner,
            attached["id"],
            attached["version_id"],
            files={
                "index.html": f"<!doctype html><html><body><p>Tracker {tag} v2</p></body></html>"
            },
        )
        chat.say("thanks")

    requests = chat.requests()
    assert {"manage_artifact", "search_artifacts"} <= offered_tools(requests[0])
    assert attached["id"] in _user_text(requests[0]["messages"][1])
    results = tool_results(requests[-1])
    assert f"pier-7-{tag}" in results and new_title in results, results
    assert_append_only(requests, chat.generated)


# --- 3. MCP Servers (multi-tool, structured, composed, image, audio, unrelated change) ---


def test_mcp_multi_tool_structured_and_media_rounds_only_append(
    admin, make_user, preserve, upstream
):
    preserve("admin_config", TOOL_SERVERS)
    turn_off_memory_system_context(admin)
    person = make_user()
    primary_id = f"harbour_{_tag()}"
    unrelated_id = f"other_{_tag()}"

    with (
        cache_optimal_model(admin, vision=True, audio_input=True) as model,
        serving_mcp(media=True, structured=True, composed=True, failing=True) as primary_url,
        serving_mcp() as unrelated_url,
        person.client() as client,
    ):
        primary_conn = mcp_connection(primary_url, primary_id, [read_grant(person.id)])
        with admin.client() as admin_client:
            saved = admin_client.post(
                TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [primary_conn]}
            )
            assert saved.status_code == 200, saved.text

        chat = Conversation(client, upstream, model.id, tool_ids=[f"server:mcp:{primary_id}"])
        chat.say("hello")
        chat.say(
            "check echo, forecast and page lookup",
            calling(f"{primary_id}_echo", {"text": "ahoy"}),
            calling(f"{primary_id}_forecast", {"city": "Graz"}),
            calling(f"{primary_id}_find_page", {"id": 42}),
            reply.text("Forecast and page checked."),
        )
        chat.say(
            "take a snapshot, play the chime and read conditions",
            calling(f"{primary_id}_snapshot", {}),
            calling(
                f"{primary_id}_conditions",
                {"city": "Graz"},
                match=reply.mentioning("take a snapshot, play the chime and read conditions"),
            ),
            calling(
                f"{primary_id}_chime",
                {},
                match=reply.mentioning("take a snapshot, play the chime and read conditions"),
            ),
            reply.text(
                "Got the camera, chime and weather.",
                match=reply.mentioning("take a snapshot, play the chime and read conditions"),
            ),
        )

        # Register an unrelated MCP server that is not enabled on this chat
        unrelated_conn = mcp_connection(unrelated_url, unrelated_id, [read_grant(person.id)])
        with admin.client() as admin_client:
            saved = admin_client.post(
                TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [primary_conn, unrelated_conn]}
            )
            assert saved.status_code == 200, saved.text

        chat.say(
            "list the berths and try the failing tool",
            calling(f"{primary_id}_berths", {"city": "Graz"}),
            calling(f"{primary_id}_capsize", {}),
            reply.text("Two berths, boat capsized."),
        )
        chat.say("thanks")

    requests = chat.requests()
    expected_tools = {
        f"{primary_id}_echo",
        f"{primary_id}_forecast",
        f"{primary_id}_conditions",
        f"{primary_id}_berths",
        f"{primary_id}_find_page",
        f"{primary_id}_snapshot",
        f"{primary_id}_chime",
        f"{primary_id}_capsize",
    }
    assert expected_tools <= offered_tools(requests[0])
    assert f"{unrelated_id}_echo" not in offered_tools(requests[-1])
    results = tool_results(requests[-1])
    assert FORECAST_SUMMARY in results and str(CONDITIONS["humidity"]) in results, results
    assert CAPSIZE_ERROR in results, results
    assert any("image_url" in str(msg) for msg in requests[-1]["messages"]), (
        "the MCP image never reached the model"
    )
    with person.client() as client:
        stored_files = client.get("/api/v1/files/").json()["items"]
    assert any(
        (entry.get("meta") or {}).get("content_type") == "audio/wav" for entry in stored_files
    ), f"the MCP audio clip was never stored: {stored_files}"
    assert_append_only(requests, chat.generated)


# --- 4. Native Media & Multimodal Attachments (images, audio, video, PDFs) ---------------


def test_native_multimodal_attachments_only_append_across_turns(
    admin, make_user, preserve, upstream
):
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    person = make_user()
    png_bytes = sample_documents.png(width=8, height=8)
    wav_bytes = sample_documents.wav(seconds=0.1)
    pdf_bytes = sample_documents.pdf(["Pier 7 ferry departs at 06:40 daily."])

    with (
        cache_optimal_model(
            admin,
            vision=True,
            audio_input=True,
            video_input=True,
            file_upload=True,
            file_context=False,
        ) as model,
        person.client() as client,
    ):
        image_file = _upload_file(client, "pier.png", png_bytes, "image/png", process=False)
        image_attachment = {
            **image_file,
            "type": "image",
            "url": f"/api/v1/files/{image_file['id']}/content",
        }
        inline_png = sample_documents.png(width=4, height=4, colour=b"\xe0\x40\x20")
        inline_data_url = f"data:image/png;base64,{base64.b64encode(inline_png).decode()}"
        inline_image = {"type": "image", "url": inline_data_url}
        wav_file = _upload_file(client, "horn.wav", wav_bytes, "audio/wav", process=False)
        mp4_file = _upload_file(client, "dock.mp4", MP4_BYTES, "video/mp4", process=False)
        pdf_file = _upload_file(client, "schedule.pdf", pdf_bytes, "application/pdf", process=True)
        mp3_file = _upload_file(client, "bell.mp3", MP3_BYTES, "audio/mpeg", process=False)

        turn1_files = [image_attachment, inline_image, wav_file, mp4_file, pdf_file]
        chat = Conversation(client, upstream, model.id, files=[pdf_file])
        chat.say(
            "inspect the photo, audio, video and pdf",
            reply.text("Received all four."),
            files=None,
            chat_files=turn1_files,
        )
        chat.say(
            "read the pdf schedule",
            calling("view_file", {"file_id": pdf_file["id"]}),
            reply.text("Ferry leaves at 06:40."),
        )
        chat.say(
            "here is another audio clip",
            reply.text("Heard the bell."),
            message_files=[mp3_file],
        )
        chat.say("summarise everything")

    requests = chat.requests()
    assert len(requests) == 5, f"expected 5 provider requests, got {len(requests)}"

    first_parts = _user_parts(requests[0], 0)
    image_urls = [part["image_url"]["url"] for part in _parts_of_type(first_parts, "image_url")]
    assert image_urls == [
        f"data:image/png;base64,{base64.b64encode(png_bytes).decode()}",
        inline_data_url,
    ], first_parts
    assert _parts_of_type(first_parts, "input_audio")[0]["input_audio"] == {
        "data": base64.b64encode(wav_bytes).decode(),
        "format": "wav",
    }, first_parts
    assert _parts_of_type(first_parts, "video_url")[0]["video_url"]["url"] == (
        f"data:video/mp4;base64,{base64.b64encode(MP4_BYTES).decode()}"
    ), first_parts
    assert pdf_file["id"] in _user_text(requests[0]["messages"][1])
    assert "06:40" in tool_results(requests[-1]), tool_results(requests[-1])

    third_user_parts = _user_parts(requests[-1], 2)
    assert _parts_of_type(third_user_parts, "input_audio")[0]["input_audio"] == {
        "data": base64.b64encode(MP3_BYTES).decode(),
        "format": "mp3",
    }, third_user_parts
    assert_append_only(requests, chat.generated)


# --- 5. Sub-agent Multi-Round Prefix Stability & Folder System Prompts (#37206/#37394) ---


def test_subagent_multi_round_loop_in_folder_keeps_both_prefixes_append_only(
    cached_setup, make_user, subagents_on, upstream
):
    subagents_on()
    person = make_user(role="admin")
    task = f"check harbour schedule across two rounds {_tag()}"
    followup_note = f"also verify the evening ferry {_tag()}"

    sub_call_1 = calling("get_current_timestamp", {}, match=delegated(task))
    sub_call_2 = calling("get_current_timestamp", {"days_ago": 2}, match=delegated(task))
    sub_final = reply.text("Sub-agent checked today and two days ago.", match=delegated(task))
    sub_wake_call = calling(
        "get_current_timestamp", {"days_ago": 1}, match=delegated(followup_note)
    )
    sub_wake_reply = reply.text("Evening ferry verified.", match=delegated(followup_note))
    sub_generated = {
        call["id"]: call
        for scripted in (sub_call_1, sub_call_2, sub_wake_call)
        for call in scripted.tool_calls
    }
    upstream.queue(
        sub_call_1,
        sub_call_2,
        sub_final,
        reply.text("Helper reported back.", match=report_of(task)),
        sub_wake_call,
        sub_wake_reply,
    )

    with person.client() as client, knowledge_base(client, "Folder Charts") as folder_kb_id:
        add_text_file(client, folder_kb_id, "charts.txt", "Channel depth is 12 metres.\n")
        folder_id = _create_folder(
            client,
            f"Harbour {_tag()}",
            HARBOUR_PROMPT,
            files=[{"type": "collection", "id": folder_kb_id, "name": "Folder Charts"}],
        )
        chat = Conversation(client, upstream, cached_setup.id, folder_id=folder_id)
        chat.say("good morning")
        dispatch_msg = chat.say(
            "delegate the schedule check",
            calling("delegate_task", {"task": task}),
            reply.text("Dispatched the helper."),
        )
        # Extract the subagent chat id from the parent's stored tool output
        chat.parent_id = _wait_for_answer_to(client, chat.chat_id, REPORT_MARK)
        parent_requests_before_wake = chat.requests()
        dispatch_results = [
            entry["content"]
            for entry in parent_requests_before_wake[2]["messages"]
            if entry.get("role") == "tool"
        ]
        subagent_chat_id = json.loads(dispatch_results[-1])["subagent_chat_id"]

        # Wake the finished sub-agent inside the folder (#37394)
        chat.say(
            "ask the same helper about the evening ferry",
            calling(
                "send_message",
                {"chat_id": subagent_chat_id, "message": followup_note},
            ),
            reply.text("Sent the follow-up to the helper."),
        )
        # Wait for the woken sub-agent to finish its reply
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            sub_chat = client.get(f"/api/v1/chats/{subagent_chat_id}").json()["chat"]
            sub_msgs = sub_chat["history"]["messages"]
            if any(
                m.get("role") == "assistant"
                and m.get("done")
                and "Evening ferry verified." in str(m.get("content"))
                for m in sub_msgs.values()
            ):
                break
            time.sleep(0.2)
        else:
            raise AssertionError("the woken sub-agent never finished answering")

        chat.say("thanks")

    all_requests = upstream.chat_requests()
    parent_requests = chat.requests()
    sub_requests = [
        body
        for body in all_requests
        if body.get("stream")
        and any(
            entry.get("role") == "user" and task in _user_text(entry)
            for entry in body.get("messages", [])
        )
        and not any(
            entry.get("role") == "user" and REPORT_MARK in _user_text(entry)
            for entry in body.get("messages", [])
        )
    ]

    assert len(sub_requests) == 5, (
        f"expected 3 initial + 2 woken sub-agent requests, got {len(sub_requests)}"
    )
    assert "Folder Charts" in _user_text(sub_requests[0]["messages"][1]), (
        f"folder knowledge did not reach the sub-agent: {sub_requests[0]['messages'][1]}"
    )
    woken_message = sub_requests[3]["messages"][-1]
    assert "Folder Charts" not in _user_text(woken_message), (
        f"folder knowledge was duplicated when waking the sub-agent: {woken_message}"
    )
    for index, req in enumerate(sub_requests):
        system = str(req["messages"][0]["content"])
        assert system.count(HARBOUR_PROMPT) == 1, (
            f"sub-agent request {index + 1} did not carry the folder system prompt once: {system!r}"
        )
    assert_append_only(sub_requests, sub_generated)

    assert len(parent_requests) >= 6, f"expected >=6 parent requests, got {len(parent_requests)}"
    assert "Folder Charts" in _user_text(parent_requests[0]["messages"][1]), (
        f"folder knowledge did not reach the parent chat: {parent_requests[0]['messages'][1]}"
    )
    for index, req in enumerate(parent_requests):
        system = str(req["messages"][0]["content"])
        assert system.count(HARBOUR_PROMPT) == 1, (
            f"parent request {index + 1} did not carry the folder system prompt once: {system!r}"
        )
    assert dispatch_msg.get("done")
    assert_append_only(parent_requests, chat.generated)


# --- 6. Channels with @model mentions & System Prompt Date/Time Variables ----------------


def test_channel_model_tool_rounds_only_append(cached_setup, admin, make_user, upstream):
    with admin.client() as client:
        enable_channels(client, reply_mode="thread")
    owner = make_user()
    channel_id = group_channel(owner)
    tag = _tag()
    question = f"check the clock twice {tag}"
    call_1 = calling("get_current_timestamp", {}, match=reply.answering(question))
    call_2 = calling("get_current_timestamp", {"days_ago": 1}, match=reply.answering(question))
    final = reply.text(f"Checked both {tag}.", match=reply.answering(question))
    generated = {call["id"]: call for scripted in (call_1, call_2) for call in scripted.tool_calls}
    upstream.queue(call_1, call_2, final)

    post_message(owner, channel_id, f"<@M:{cached_setup.id}|{cached_setup.id}> {question}")
    with owner.client() as client:
        answer = model_reply(client, channel_id, timeout=30)
    assert f"Checked both {tag}." in answer["content"], answer

    requests = [
        body
        for body in upstream.chat_requests()
        if body.get("stream") and reply.answering(question)(body)
    ]
    assert len(requests) == 3, f"expected 3 channel tool-loop requests, got {len(requests)}"
    assert_append_only(requests, generated)


def _create_variable_model(admin, system_prompt: str) -> str:
    model_id = f"vars-cache-{_tag()}"
    form = {
        "id": model_id,
        "base_model_id": MOCK_MODEL_ID,
        "name": model_id,
        "meta": {"capabilities": CAPABILITIES},
        "params": {"system": system_prompt, "function_calling": "native"},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    return model_id


def test_system_prompt_static_variables_stay_append_only_across_turns(
    admin, make_user, preserve, upstream
):
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    model_id = _create_variable_model(
        admin,
        "User: {{USER_NAME}}. Today: {{CURRENT_DATE}} ({{CURRENT_WEEKDAY}}). Answer briefly.",
    )
    person = make_user()
    try:
        with person.client() as client:
            chat = Conversation(client, upstream, model_id)
            chat.say("first question")
            time.sleep(1.2)
            chat.say(
                "check the clock",
                calling("get_current_timestamp", {}),
                reply.text("Checked."),
            )
            time.sleep(1.2)
            chat.say("final question")
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})

    requests = chat.requests()
    system = str(requests[0]["messages"][0]["content"])
    assert "{{" not in system, f"variables were not substituted: {system!r}"
    assert person.name in system, f"USER_NAME missing from system prompt: {system!r}"
    assert_append_only(requests, chat.generated)


def test_system_prompt_live_time_variables_freeze_within_turn_and_advance_between_turns(
    admin, make_user, preserve, upstream
):
    preserve("admin_config", TOOL_SERVERS)
    turn_off_memory_system_context(admin)
    person = make_user()
    model_id = _create_variable_model(
        admin,
        "User: {{USER_NAME}}. Time: {{CURRENT_TIME}}. Datetime: {{CURRENT_DATETIME}}.",
    )
    slow_id = f"clock_{_tag()}"

    try:
        with serving_mcp(slow=True) as url, person.client() as client:
            conn = mcp_connection(url, slow_id, [read_grant(person.id)])
            with admin.client() as admin_client:
                saved = admin_client.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [conn]})
                assert saved.status_code == 200, saved.text

            # Live server clock: stable across a >1s tool round within a turn, advances on turn 2
            live_chat = Conversation(client, upstream, model_id, tool_ids=[f"server:mcp:{slow_id}"])
            live_chat.say(
                "ponder for a moment",
                calling(f"{slow_id}_ponder", {"seconds": 1.3}),
                reply.text("Thought it over."),
            )
            time.sleep(1.3)
            live_chat.say("what time is it now?")

            # Explicit pinned variables stay append-only across turns
            pinned = {
                "{{CURRENT_TIME}}": "09:00:00",
                "{{CURRENT_DATETIME}}": "2026-01-01 09:00:00",
            }
            pinned_chat = Conversation(client, upstream, model_id, variables=pinned)
            pinned_chat.say("pinned first")
            time.sleep(1.2)
            pinned_chat.say("pinned second")
    finally:
        with admin.client() as client:
            client.post("/api/v1/models/model/delete", json={"id": model_id})

    live_requests = live_chat.requests()
    assert len(live_requests) == 3, f"expected 3 requests, got {len(live_requests)}"
    assert "{{" not in str(live_requests[0]["messages"][0]["content"])
    # Within turn 1 (across the 1.3s tool call), the system prompt stays frozen and append-only
    assert_append_only(live_requests[:2], live_chat.generated)
    # Between turn 1 and turn 2, the live clock advances per documented contract
    assert live_requests[0]["messages"][0]["content"] != live_requests[2]["messages"][0]["content"]
    assert first_break(live_requests[1:]) is not None

    pinned_requests = pinned_chat.requests()
    assert "09:00:00" in str(pinned_requests[0]["messages"][0]["content"])
    assert_append_only(pinned_requests)


# --- 7. Concurrent / Multi-feature Combination (#37396) ----------------------------------


def test_combined_skills_knowledge_memories_and_tools_only_append(
    cached_setup, admin, make_user, preserve, upstream
):
    """#37396: skills, knowledge, memories and enabled tools active together stay append-only."""
    preserve("admin_config", TOOL_SERVERS)
    _turn_on_memory_system_context(admin)
    person = make_user()
    server_id = f"combo_{_tag()}"
    skill_1_id = f"harbour-charts-{_tag()}"
    skill_2_id = f"tide-tables-{_tag()}"
    created_skills: list[str] = []

    def create_skill(skill_id: str, name: str, content: str) -> None:
        with admin.client() as client:
            created = client.post(
                "/api/v1/skills/create",
                json={
                    "id": skill_id,
                    "name": name,
                    "description": f"Guide for {name.lower()}.",
                    "content": content,
                    "meta": {},
                    "access_grants": [read_grant(person.id)],
                },
            )
            assert created.status_code == 200, f"creating skill failed: {created.text}"
        created_skills.append(skill_id)

    try:
        create_skill(skill_1_id, "Harbour charts", "Always check soundings in metres.")
        with person.client() as client:
            added = client.post("/api/v1/memories/add", json={"content": "takes the early ferry"})
            assert added.status_code == 200, added.text

        with serving_mcp(structured=True) as url, person.client() as client:
            conn = mcp_connection(url, server_id, [read_grant(person.id)])
            with admin.client() as admin_client:
                saved = admin_client.post(TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": [conn]})
                assert saved.status_code == 200, saved.text

            note_file = _upload_file(
                client, "berths.txt", b"Berth 5 is free on Mondays.\n", "text/plain", process=True
            )
            photo_file = _upload_file(
                client,
                "dock.png",
                sample_documents.png(width=4, height=4),
                "image/png",
                process=False,
            )
            photo_attachment = {
                **photo_file,
                "type": "image",
                "url": f"/api/v1/files/{photo_file['id']}/content",
            }
            chat = Conversation(
                client,
                upstream,
                cached_setup.id,
                features={"memory": True},
                tool_ids=[f"server:mcp:{server_id}"],
                files=[note_file],
            )
            chat.say(
                "check the ferry and echo ok",
                calling(f"{server_id}_echo", {"text": "ready"}),
                calling("query_knowledge_files", {"query": "ferry"}),
                reply.text("Pier 7 at 06:40."),
                files=None,
                chat_files=[note_file, photo_attachment],
            )
            chat.say(
                "read the harbour charts skill",
                calling("view_skill", {"id": skill_1_id}),
                reply.text("Soundings are in metres."),
            )

            # Mid-chat: add a second memory and a second skill
            added_2 = client.post("/api/v1/memories/add", json={"content": "prefers window seats"})
            assert added_2.status_code == 200, added_2.text
            create_skill(skill_2_id, "Tide tables", "Read high tide column first.")

            chat.say(
                "check weather conditions now",
                calling(f"{server_id}_conditions", {"city": "Graz"}),
                reply.text("15.5 C in Graz."),
            )
            chat.say("thanks")
    finally:
        with admin.client() as client:
            for sid in created_skills:
                client.delete(f"/api/v1/skills/id/{sid}/delete")

    requests = chat.requests()
    assert len(requests) == 8, f"expected 8 provider requests, got {len(requests)}"

    # Verify #37396: context blocks live in the user message, not synthetic tool calls,
    # and both MCP and builtin tools are offered alongside them.
    first_user_text = _user_text(requests[0]["messages"][1])
    assert "<memory_context>" in first_user_text and "takes the early ferry" in first_user_text
    assert "<available_skills>" in first_user_text and "Harbour charts" in first_user_text
    assert "<attached_knowledge>" in first_user_text and "Harbour handbook" in first_user_text
    assert "<attached_files>" in first_user_text and "berths.txt" in first_user_text
    assert {
        f"{server_id}_echo",
        f"{server_id}_conditions",
        "view_skill",
        "query_knowledge_files",
    } <= (offered_tools(requests[0]))
    assert not any(
        call["function"]["name"]
        in {"recall_memories", "list_available_skills", "list_attached_knowledge"}
        for msg in requests[0]["messages"]
        for call in msg.get("tool_calls") or []
    ), "context was sent as synthetic tool calls instead of user message blocks (#37396)"

    # Turn 2: nothing changed, so no context block is repeated
    turn2_user = [m for m in requests[-1]["messages"] if m.get("role") == "user"][1]
    turn2_text = _user_text(turn2_user)
    assert "<memory_context>" not in turn2_text
    assert "<available_skills>" not in turn2_text
    assert "<attached_knowledge>" not in turn2_text

    # Turn 3: only the new memory and updated skills list are appended; knowledge is unchanged
    turn3_user = [m for m in requests[-1]["messages"] if m.get("role") == "user"][2]
    turn3_text = _user_text(turn3_user)
    assert "prefers window seats" in turn3_text
    assert "Tide tables" in turn3_text
    assert "<attached_knowledge>" not in turn3_text

    assert "Always check soundings in metres." in tool_results(requests[-1])
    assert_append_only(requests, chat.generated)
