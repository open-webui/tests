"""Journey: prompt prefix stability across non-OpenAI-Completions wire protocols and deferred tools.

Open WebUI serves chats and API clients across several wire protocols whose prompt caches all
require an identical, strictly append-only prefix across turns and tool rounds: Anthropic Messages
(`/api/v1/messages` in both native passthrough and translated mode), OpenAI Responses API
(`/v1/responses`), Ollama (`/api/chat`), OpenRouter (`reasoning_details` with signed
`anthropic-claude-v1` blocks), llama.cpp (`reasoning_content`), and deferred tool discovery
(`ENABLE_TOOL_SEARCH` with `search_tools` and `call_tool`).

Each test drives a multi-turn or multi-round conversation through the HTTP API and verifies byte
for byte that the cached prefix (model, system/developer instructions, tools array order and
schemas, options, cache_control breakpoints, signed thinking/encrypted reasoning and earlier
messages including generated tool call arguments) never changes and only appends. Multi-category
tool assembly (workspace Python tools, multiple MCP servers, OpenAPI tool server and builtins) is
also checked for deterministic ordering across turns, tool rounds, model reloads and fresh chats.

Discriminates: passes on dev 6d6b9a4720; in scratch backend copies of 6d6b9a4720, reversing the
tools list before sending fails the Responses, Ollama, deferred-tools and multi-category ordering
tests, dropping `signature` from `anthropic-claude-v1` reasoning_details fails the OpenRouter test,
dropping `encrypted_content` on Responses reasoning items fails the Responses tool-loop test, and
dropping `thinking` on Ollama messages fails the Ollama tests. The protocol prefix checker control
also verifies edits, tool reordering, cache marker drift and option changes are caught. The
regression tests for #37410 (PR #37412) and #37411 (PR #37417) fail on dev da0363513c and pass on
their fix branches (509ac96f46 for #37410 and 160f2b1273 for #37411).
"""

from __future__ import annotations

import contextlib
import itertools
import json
import uuid
from typing import Iterator

import pytest

from harness import responses_provider as responses_api
from harness import upstream as reply
from harness.actors import Actor
from harness.chat import send_message, wait_for_reply
from harness.listener import Answer, ReceivedRequest, json_answer
from harness.mcp_server import TOOL_SERVERS, mcp_connection, serving_mcp
from harness.ollama_provider import (
    OLLAMA_CONFIG,
    chat_stream,
    connect_ollama,
    serve_ollama,
)
from harness.openapi_server import openapi_connection, serve_openapi
from harness.prompt_caching import (
    CAPABILITIES,
    CONTEXT_BYTES,
    SYSTEM_PROMPT,
    assert_append_only,
    cache_optimal_model,
    first_break,
    turn_off_memory_system_context,
)
from harness.python_tools import EVERYONE_READS, python_tool
from harness.second_provider import OPENAI_CONFIG, sse
from harness.second_provider import attach as attach_provider
from harness.terminal_server import read_grant
from harness.upstream import MOCK_MODEL_ID, Reply

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

CHAT_CONFIG = ("/api/v1/chats/config", "/api/v1/chats/config")
EPHEMERAL = {"type": "ephemeral"}
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}
OLLAMA_MODEL = "llama3:latest"
ANTHROPIC_PASSTHROUGH_MODEL = "claude-passthrough"
CALL_NUMBERS = itertools.count(1)
LABELS = {"running": "Checking the clock", "completed": "Checked the clock"}
LIGHTS_LABELS = {"running": "Checking harbour lights", "completed": "Checked harbour lights"}
COUNTERS = {"prompt_eval_count": 40, "eval_count": 8, "eval_duration": 1_000_000_000}

HARBOUR_TOOLS = '''
class Tools:
    async def harbour_lights(self, harbour: str) -> str:
        """Report whether the lights of a harbour are lit.

        :param harbour: Name of the harbour
        """
        return f"lit at {harbour}"

    async def harbour_depth(self, berth: int) -> str:
        """Report the charted depth in metres at a berth.

        :param berth: Berth number
        """
        return f"berth {berth} depth 6.5m"
'''

WEATHER_TOOLS = '''
class Tools:
    async def harbour_wind(self, station: str) -> str:
        """Report current wind speed at a harbour weather station.

        :param station: Station code
        """
        return f"{station} 12kt NW"
'''

EXTRA_TOOLS = '''
class Tools:
    async def ferry_status(self, route: str) -> str:
        """Report the operational status of a harbour ferry route.

        :param route: Route identifier
        """
        return f"route {route} on time"
'''

WEATHER_ANTHROPIC_TOOL = {
    "name": "get_weather",
    "description": "Current weather for a harbour city",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    "cache_control": EPHEMERAL,
}


# --- protocol-specific prefix checkers -------------------------------------------------------


def _serialize(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _part_at(parts: list[tuple[str, bytes]], offset: int) -> tuple[str, int]:
    position = 0
    for name, part in parts:
        if offset < position + len(part):
            return name, position
        position += len(part)
    return "the end of the earlier request", position


def _parts_prefix_break(
    earlier_parts: list[tuple[str, bytes]], later_parts: list[tuple[str, bytes]]
) -> str | None:
    earlier_bytes = b"".join(part for _, part in earlier_parts)
    later_bytes = b"".join(part for _, part in later_parts)
    if later_bytes.startswith(earlier_bytes):
        return None
    offset = next(
        (index for index, (old, new) in enumerate(zip(earlier_bytes, later_bytes)) if old != new),
        min(len(earlier_bytes), len(later_bytes)),
    )
    part_name, part_start = _part_at(earlier_parts, offset)
    start = max(0, offset - CONTEXT_BYTES)
    end = offset + CONTEXT_BYTES
    return (
        f"the cached prefix changed at byte {offset} (in {part_name}, {offset - part_start} "
        f"bytes into it); bytes {start}..{end}:\n"
        f"  before: {earlier_bytes[start:end]!r}\n"
        f"  after:  {later_bytes[start:end]!r}"
    )


def anthropic_cached_parts(request: dict) -> list[tuple[str, bytes]]:
    """Cached prefix of an Anthropic /v1/messages request."""
    parts = [
        (name, name.encode() + b"=" + _serialize(request[name]) + b"\n")
        for name in ("model", "tools", "tool_choice", "system")
        if name in request
    ]
    for index, message in enumerate(request.get("messages", [])):
        parts.append((f"messages[{index}] ({message.get('role')})", _serialize(message) + b"\n"))
    return parts


def anthropic_prefix_break(earlier: dict, later: dict) -> str | None:
    return _parts_prefix_break(anthropic_cached_parts(earlier), anthropic_cached_parts(later))


def responses_cached_parts(request: dict) -> list[tuple[str, bytes]]:
    """Cached prefix of an OpenAI /v1/responses request."""
    parts = [
        (name, name.encode() + b"=" + _serialize(request[name]) + b"\n")
        for name in ("model", "instructions", "tools", "tool_choice")
        if name in request
    ]
    for index, item in enumerate(request.get("input", [])):
        kind = item.get("type") or item.get("role") or "item"
        parts.append((f"input[{index}] ({kind})", _serialize(item) + b"\n"))
    return parts


def responses_prefix_break(
    earlier: dict, later: dict, generated_args: dict[str, str] | None = None
) -> str | None:
    """`None` when `earlier` (plus generated call arguments) is a byte prefix of `later`."""
    if generated_args:
        earlier_items = list(earlier.get("input", []))
        later_items = later.get("input", [])
        idx = len(earlier_items)
        while idx < len(later_items):
            item = later_items[idx]
            if item.get("type") == "function_call" and item.get("call_id") in generated_args:
                earlier_items.append({**item, "arguments": generated_args[item["call_id"]]})
                idx += 1
            elif item.get("type") in ("reasoning", "message") and item.get("role") != "user":
                earlier_items.append(item)
                idx += 1
            else:
                break
        earlier = {**earlier, "input": earlier_items}
    return _parts_prefix_break(responses_cached_parts(earlier), responses_cached_parts(later))


def assert_responses_append_only(
    requests: list[dict], generated_args: dict[str, str] | None = None
) -> None:
    assert len(requests) >= 2, f"expected at least two Responses requests, got {len(requests)}"
    if generated_args:
        replayed = {
            item.get("call_id")
            for req in requests
            for item in req.get("input", [])
            if item.get("type") == "function_call"
        }
        missing = set(generated_args) - replayed
        assert not missing, f"Responses function_calls {sorted(missing)} were never replayed"
    for number, (earlier, later) in enumerate(zip(requests, requests[1:]), start=1):
        broken = responses_prefix_break(earlier, later, generated_args)
        assert broken is None, f"Responses request {number + 1} of {len(requests)}: {broken}"


def ollama_cached_parts(request: dict) -> list[tuple[str, bytes]]:
    """Cached prefix of an Ollama /api/chat request."""
    parts = [
        (name, name.encode() + b"=" + _serialize(request[name]) + b"\n")
        for name in ("model", "tools", "options", "keep_alive", "think", "format")
        if name in request
    ]
    for index, message in enumerate(request.get("messages", [])):
        parts.append((f"messages[{index}] ({message.get('role')})", _serialize(message) + b"\n"))
    return parts


def ollama_prefix_break(earlier: dict, later: dict) -> str | None:
    return _parts_prefix_break(ollama_cached_parts(earlier), ollama_cached_parts(later))


def assert_ollama_append_only(requests: list[dict]) -> None:
    assert len(requests) >= 2, f"expected at least two Ollama requests, got {len(requests)}"
    for number, (earlier, later) in enumerate(zip(requests, requests[1:]), start=1):
        broken = ollama_prefix_break(earlier, later)
        assert broken is None, f"Ollama request {number + 1} of {len(requests)}: {broken}"


# --- fixtures & helpers ----------------------------------------------------------------------


@contextlib.contextmanager
def cache_optimal_preset(
    admin: Actor, base_model_id: str, *, extra_params: dict | None = None
) -> Iterator[str]:
    """A cache-optimal workspace model over any base model (Responses, Ollama, etc.)."""
    model_id = f"cached-{uuid.uuid4().hex[:8]}"
    form = {
        "id": model_id,
        "base_model_id": base_model_id,
        "name": f"Cached {model_id[-8:]}",
        "meta": {"capabilities": dict(CAPABILITIES)},
        "params": {"system": SYSTEM_PROMPT, "function_calling": "native", **(extra_params or {})},
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, f"creating {model_id} failed: {created.text}"
        try:
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


@pytest.fixture
def chat_settings(admin, preserve):
    preserve(CHAT_CONFIG)

    def change(**changes) -> None:
        with admin.client() as client:
            current = client.get(CHAT_CONFIG[0]).json()
            saved = client.post(CHAT_CONFIG[1], json={**current, **changes})
        assert saved.status_code == 200, f"saving {changes} failed: {saved.text}"

    return change


@pytest.fixture
def cached_openai(admin, preserve):
    preserve("admin_config")
    turn_off_memory_system_context(admin)
    with cache_optimal_model(admin, with_knowledge=False) as model:
        yield model


@pytest.fixture
def responses_env(admin, preserve, listener):
    preserve(OPENAI_CONFIG, "admin_config")
    turn_off_memory_system_context(admin)
    with admin.client() as client:
        provider = responses_api.connect_responses(client, listener)
    with cache_optimal_preset(admin, responses_api.RESPONSES_MODEL) as model_id:
        yield provider, model_id


@pytest.fixture
def ollama_env(admin, preserve, listener):
    preserve(OLLAMA_CONFIG, "admin_config")
    turn_off_memory_system_context(admin)
    server = serve_ollama(listener, OLLAMA_MODEL)
    with admin.client() as client:
        connect_ollama(client, listener)
        client.get("/api/models", params={"refresh": "true"}).raise_for_status()
    preset_params = {
        "temperature": 0.2,
        "num_ctx": 8192,
        "top_k": 40,
        "keep_alive": "10m",
        "think": True,
    }
    with cache_optimal_preset(admin, OLLAMA_MODEL, extra_params=preset_params) as model_id:
        yield server, model_id


def responses_reasoning_with_encrypted(
    summary: str, text: str, encrypted_content: str, *, index: int = 0, item_id: str = "rs_0"
) -> list[dict]:
    """A Responses API reasoning item carrying encrypted_content on output_item.done."""
    item = {"type": "reasoning", "id": item_id, "status": "in_progress", "summary": []}
    done_item = {
        "type": "reasoning",
        "id": item_id,
        "status": "completed",
        "summary": [{"type": "summary_text", "text": summary}],
        "content": [{"type": "reasoning_text", "text": text}],
        "encrypted_content": encrypted_content,
    }
    return [
        {"type": "response.output_item.added", "output_index": index, "item": item},
        {
            "type": "response.reasoning_summary_part.added",
            "output_index": index,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "output_index": index,
            "summary_index": 0,
            "delta": summary,
        },
        {"type": "response.reasoning_text.delta", "output_index": index, "delta": text},
        {"type": "response.output_item.done", "output_index": index, "item": done_item},
    ]


def responses_raw_function_call(
    name: str, encoded_args: str, call_id: str, *, index: int = 0
) -> list[dict]:
    """A Responses API function_call item preserving the exact JSON string `encoded_args`."""
    item = {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": "",
        "status": "in_progress",
    }
    half = max(1, len(encoded_args) // 2)
    return [
        {"type": "response.output_item.added", "output_index": index, "item": item},
        {
            "type": "response.function_call_arguments.delta",
            "output_index": index,
            "delta": encoded_args[:half],
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": index,
            "delta": encoded_args[half:],
        },
        {
            "type": "response.function_call_arguments.done",
            "output_index": index,
            "arguments": encoded_args,
        },
        {
            "type": "response.output_item.done",
            "output_index": index,
            "item": {**item, "arguments": encoded_args, "status": "completed"},
        },
    ]


def calling(name: str, arguments: dict | str, labels: dict | None = None) -> Reply:
    if labels:
        assert isinstance(arguments, dict)
        arguments = {"__labels__": labels, **arguments}
    return reply.tool_call(name, arguments, call_id=f"call_{next(CALL_NUMBERS)}")


def dispatch_call(call_id: str, encoded_args: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "call_tool", "arguments": encoded_args},
    }


def _send_turn(
    client,
    model_id: str,
    text: str,
    *,
    chat_id: str | None = None,
    parent_id: str | None = None,
    **options,
) -> tuple[str, str, dict]:
    turn = send_message(
        client, text, model=model_id, chat_id=chat_id, parent_id=parent_id, **options
    )
    message = wait_for_reply(client, turn)
    assert message.get("done") and not message.get("error"), message
    return turn.chat_id, turn.assistant_message_id, message


# =============================================================================================
# 1. Anthropic Messages API (/api/v1/messages) & OpenRouter / llama.cpp reasoning replay
# =============================================================================================


def _anthropic_ok_response(content: list[dict], stop_reason: str = "end_turn") -> Answer:
    return json_answer(
        {
            "id": f"msg_{uuid.uuid4().hex[:8]}",
            "type": "message",
            "role": "assistant",
            "model": ANTHROPIC_PASSTHROUGH_MODEL,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 12},
        }
    )


def test_anthropic_passthrough_multi_turn_and_tool_loop_only_appends(
    admin, make_user, preserve, listener
):
    """Native Anthropic Messages passthrough keeps system, tools, cache_control, signed thinking
    and tool rounds byte-identical as a strict prefix across rounds and turns."""
    preserve(OPENAI_CONFIG)
    answers = [
        _anthropic_ok_response(
            [
                {"type": "thinking", "thinking": "Check weather first.", "signature": "sig_r1"},
                {"type": "redacted_thinking", "data": "redacted_blob_r1"},
                {"type": "text", "text": "Checking Vienna."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Vienna"},
                },
            ],
            stop_reason="tool_use",
        ),
        _anthropic_ok_response(
            [
                {"type": "thinking", "thinking": "Sunny and 21C.", "signature": "sig_r2"},
                {"type": "text", "text": "It is 21C and sunny in Vienna."},
            ]
        ),
        _anthropic_ok_response([{"type": "text", "text": "Light jacket is enough."}]),
    ]

    def handle_messages(_req: ReceivedRequest) -> Answer:
        return answers.pop(0)

    listener.route("POST", "/v1/messages", handle_messages)
    with admin.client() as admin_client:
        attach_provider(admin_client, listener, ANTHROPIC_PASSTHROUGH_MODEL, provider="litellm")

    tag = uuid.uuid4().hex[:8]
    system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": EPHEMERAL}]
    base_messages = [{"role": "user", "content": f"Weather in Vienna? [{tag}]"}]

    with make_user(role="admin").client() as client:
        r1 = client.post(
            "/api/v1/messages",
            json={
                "model": ANTHROPIC_PASSTHROUGH_MODEL,
                "max_tokens": 256,
                "system": system,
                "tools": [WEATHER_ANTHROPIC_TOOL],
                "messages": base_messages,
            },
        )
        assert r1.status_code == 200, r1.text
        assistant_r1 = r1.json()["content"]

        round2_messages = [
            *base_messages,
            {"role": "assistant", "content": assistant_r1},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "21C and sunny",
                        "cache_control": EPHEMERAL,
                    }
                ],
            },
        ]
        r2 = client.post(
            "/api/v1/messages",
            json={
                "model": ANTHROPIC_PASSTHROUGH_MODEL,
                "max_tokens": 256,
                "system": system,
                "tools": [WEATHER_ANTHROPIC_TOOL],
                "messages": round2_messages,
            },
        )
        assert r2.status_code == 200, r2.text
        assistant_r2 = r2.json()["content"]

        turn2_messages = [
            *round2_messages,
            {"role": "assistant", "content": assistant_r2},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What should I wear?", "cache_control": ONE_HOUR}
                ],
            },
        ]
        r3 = client.post(
            "/api/v1/messages",
            json={
                "model": ANTHROPIC_PASSTHROUGH_MODEL,
                "max_tokens": 256,
                "system": system,
                "tools": [WEATHER_ANTHROPIC_TOOL],
                "messages": turn2_messages,
            },
        )
        assert r3.status_code == 200, r3.text

    sent = [req.json() for req in listener.requests_to("/v1/messages") if tag in str(req.body)]
    assert len(sent) == 3, f"expected 3 passthrough /v1/messages calls, got {len(sent)}"
    for idx, (earlier, later) in enumerate(zip(sent, sent[1:]), start=1):
        broken = anthropic_prefix_break(earlier, later)
        assert broken is None, f"Anthropic passthrough request {idx + 1}: {broken}"
    assert sent[2]["messages"][1]["content"][0]["signature"] == "sig_r1"
    assert sent[2]["messages"][1]["content"][1] == {
        "type": "redacted_thinking",
        "data": "redacted_blob_r1",
    }
    assert sent[2]["messages"][3]["content"][0]["signature"] == "sig_r2"


def test_anthropic_translated_multi_turn_tool_loop_preserves_prefix_thinking_and_markers(
    make_user, upstream
):
    """Translated /api/v1/messages -> Chat Completions keeps system markers, tools, signed
    thinking, redacted_thinking, tool_use and tool_result prefix-stable across rounds and turns."""
    tag = uuid.uuid4().hex[:8]
    q1 = f"Check Vienna weather [{tag}]"
    upstream.queue(
        reply.text("Checking.", match=reply.mentioning(tag)),
        reply.text("It is 21C and sunny.", match=reply.mentioning(tag)),
        reply.text("Take sunglasses.", match=reply.mentioning(tag)),
    )
    system = [
        {"type": "text", "text": "You are a harbour assistant."},
        {"type": "text", "text": SYSTEM_PROMPT, "cache_control": EPHEMERAL},
    ]
    m1 = [{"role": "user", "content": [{"type": "text", "text": q1}]}]
    assistant_tool_turn = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Need live forecast.", "signature": "sig_abc_1"},
            {"type": "redacted_thinking", "data": "opaque_redacted_1"},
            {"type": "text", "text": "Let me check."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_weather",
                "input": {"city": "Vienna"},
            },
        ],
    }
    tool_result_turn = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [{"type": "text", "text": "21C and sunny", "cache_control": EPHEMERAL}],
            }
        ],
    }
    m2 = [*m1, assistant_tool_turn, tool_result_turn]
    m3 = [
        *m2,
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Forecast is warm.", "signature": "sig_abc_2"},
                {"type": "text", "text": "It is 21C and sunny."},
            ],
        },
        {"role": "user", "content": "What should I pack?"},
    ]

    with make_user().client() as client:
        for msgs in (m1, m2, m3):
            res = client.post(
                "/api/v1/messages",
                json={
                    "model": MOCK_MODEL_ID,
                    "max_tokens": 128,
                    "system": system,
                    "tools": [WEATHER_ANTHROPIC_TOOL],
                    "messages": msgs,
                },
            )
            assert res.status_code == 200, res.text

    sent = [req for req in upstream.chat_requests() if tag in str(req)]
    assert len(sent) == 3, f"expected 3 upstream requests, got {len(sent)}"
    assert_append_only(sent)
    assistant_sent = sent[2]["messages"][2]
    assert any(
        isinstance(b, dict) and b.get("type") == "thinking" and b.get("signature") == "sig_abc_1"
        for b in assistant_sent["content"]
    ), f"signed thinking block was lost or altered: {assistant_sent!r}"
    assert any(
        isinstance(b, dict)
        and b.get("type") == "redacted_thinking"
        and b.get("data") == "opaque_redacted_1"
        for b in assistant_sent["content"]
    ), f"redacted_thinking block was lost: {assistant_sent!r}"
    for req in sent:
        assert req["messages"][0]["content"][1]["cache_control"] == EPHEMERAL
        assert req["tools"][0]["cache_control"] == EPHEMERAL
    assert sent[1]["messages"][3]["content"][0]["cache_control"] == EPHEMERAL
    assert sent[2]["messages"][3]["content"][0]["cache_control"] == EPHEMERAL


def _parse_anthropic_stream(body: str) -> tuple[list[dict], list[dict]]:
    """Parse Anthropic SSE events and reassemble assistant content blocks as a client does."""
    events = [
        json.loads(line.removeprefix("data:"))
        for line in body.splitlines()
        if line.startswith("data:")
    ]
    blocks: dict[int, dict] = {}
    stopped: list[int] = []
    for event in events:
        event_type = event.get("type")
        if event_type == "content_block_start":
            blocks[event["index"]] = dict(event["content_block"])
        elif event_type == "content_block_delta":
            block = blocks[event["index"]]
            delta = event["delta"]
            delta_type = delta.get("type")
            if delta_type == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif delta_type == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get("signature", "")
            elif delta_type == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
        elif event_type == "content_block_stop":
            stopped.append(event["index"])
    assert stopped == sorted(blocks), (
        f"streamed content blocks did not close cleanly: "
        f"started={sorted(blocks)}, stopped={stopped}"
    )
    return events, [blocks[index] for index in sorted(blocks)]


@pytest.mark.regression
def test_anthropic_translated_preserves_tool_use_and_tool_result_cache_control(make_user, upstream):
    """Regression (#37411, PR #37417): translated /api/v1/messages preserves cache_control on
    tool_use, outer tool_result (string or list) and inner document or search_result blocks."""
    tag = uuid.uuid4().hex[:8]
    upstream.queue(
        reply.text("Harbour conditions noted.", match=reply.mentioning(tag)),
        reply.text("Take a light jacket.", match=reply.mentioning(tag)),
    )
    tool_loop_messages = [
        {"role": "user", "content": f"Check harbour conditions [{tag}]"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_str",
                    "name": "get_weather",
                    "input": {"city": "Vienna"},
                    "cache_control": EPHEMERAL,
                },
                {
                    "type": "tool_use",
                    "id": "toolu_list",
                    "name": "get_weather",
                    "input": {"city": "Pula"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_doc",
                    "name": "get_weather",
                    "input": {"city": "Rovinj"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_search",
                    "name": "get_weather",
                    "input": {"city": "Zadar"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_plain",
                    "name": "get_weather",
                    "input": {"city": "Split"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_str",
                    "content": "21C and sunny",
                    "cache_control": EPHEMERAL,
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_list",
                    "content": [{"type": "text", "text": "Wind 12kt NW."}],
                    "cache_control": EPHEMERAL,
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_doc",
                    "content": [
                        {
                            "type": "document",
                            "title": "Harbour Notice",
                            "context": "Pier 7 schedule",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Ferry at 06:40",
                            },
                            "cache_control": EPHEMERAL,
                        }
                    ],
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_search",
                    "content": [
                        {
                            "type": "search_result",
                            "title": "Tide Table",
                            "source": "https://example.com/tides",
                            "content": [{"type": "text", "text": "High tide 08:15"}],
                            "cache_control": ONE_HOUR,
                        }
                    ],
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_plain",
                    "content": "Plain result",
                },
            ],
        },
    ]
    turn2_messages = [
        *tool_loop_messages,
        {"role": "assistant", "content": [{"type": "text", "text": "Harbour conditions noted."}]},
        {"role": "user", "content": "What should I pack?"},
    ]

    with make_user().client() as client:
        for msgs in (tool_loop_messages, turn2_messages):
            res = client.post(
                "/api/v1/messages",
                json={
                    "model": MOCK_MODEL_ID,
                    "max_tokens": 128,
                    "tools": [WEATHER_ANTHROPIC_TOOL],
                    "messages": msgs,
                },
            )
            assert res.status_code == 200, res.text

    sent = [req for req in upstream.chat_requests() if tag in str(req)]
    assert len(sent) == 2, f"expected 2 upstream requests, got {len(sent)}"
    assert_append_only(sent)

    assistant_msg = sent[0]["messages"][1]
    calls_by_id = {call["id"]: call for call in assistant_msg["tool_calls"]}
    assert calls_by_id["toolu_str"].get("cache_control") == EPHEMERAL, (
        f"cache_control on tool_use was dropped (#37411): {calls_by_id['toolu_str']!r}"
    )
    assert "cache_control" not in calls_by_id["toolu_plain"], (
        f"unmarked tool_use gained cache_control: {calls_by_id['toolu_plain']!r}"
    )

    tools_by_id = {
        msg["tool_call_id"]: msg for msg in sent[0]["messages"] if msg.get("role") == "tool"
    }
    assert tools_by_id["toolu_str"]["content"] == [
        {"type": "text", "text": "21C and sunny", "cache_control": EPHEMERAL}
    ], f"outer string tool_result cache_control was dropped (#37411): {tools_by_id['toolu_str']!r}"
    assert "cache_control" not in tools_by_id["toolu_str"]

    assert tools_by_id["toolu_list"]["content"] == [
        {"type": "text", "text": "Wind 12kt NW.", "cache_control": EPHEMERAL}
    ], f"outer list tool_result cache_control was dropped (#37411): {tools_by_id['toolu_list']!r}"
    assert "cache_control" not in tools_by_id["toolu_list"]

    doc_content = tools_by_id["toolu_doc"]["content"]
    assert isinstance(doc_content, list) and len(doc_content) == 1, (
        f"document tool_result cache_control was dropped (#37411): {doc_content!r}"
    )
    assert doc_content[0].get("cache_control") == EPHEMERAL, (
        f"document tool_result lost its cache_control marker (#37411): {doc_content!r}"
    )
    assert "Harbour Notice" in doc_content[0]["text"] and "Ferry at 06:40" in doc_content[0]["text"]

    search_content = tools_by_id["toolu_search"]["content"]
    assert isinstance(search_content, list) and len(search_content) == 1, (
        f"search_result tool_result cache_control was dropped (#37411): {search_content!r}"
    )
    assert search_content[0].get("cache_control") == ONE_HOUR, (
        f"search_result tool_result lost its cache_control marker (#37411): {search_content!r}"
    )
    assert (
        "Tide Table" in search_content[0]["text"]
        and "https://example.com/tides" in search_content[0]["text"]
        and "High tide 08:15" in search_content[0]["text"]
    )

    assert tools_by_id["toolu_plain"]["content"] == "Plain result"
    assert "cache_control" not in tools_by_id["toolu_plain"]


@pytest.mark.regression
def test_anthropic_translated_streaming_preserves_thinking_signatures_and_redacted_blocks(
    admin, make_user, preserve, listener
):
    """Regression (#37411, PR #37417): streaming /api/v1/messages emits thinking_delta,
    signature_delta and redacted_thinking blocks so turn-2 replay keeps them intact."""
    preserve(OPENAI_CONFIG)
    model_name = f"claude-stream-gateway-{uuid.uuid4().hex[:6]}"
    answers = [
        sse(
            {"thinking_blocks": [{"type": "thinking", "index": 0, "thinking": "Check harbour "}]},
            {"thinking_blocks": [{"type": "thinking", "index": 0, "thinking": "schedule first."}]},
            {"thinking_blocks": [{"type": "thinking", "index": 0, "signature": "sig_stream_r1"}]},
            {
                "thinking_blocks": [
                    {"type": "redacted_thinking", "data": "opaque_redacted_stream_r1"}
                ]
            },
            {"content": "The ferry leaves at 06:40."},
        ),
        sse({"content": "Pier 7."}),
    ]
    listener.route("POST", "/v1/chat/completions", lambda _req: answers.pop(0))
    with admin.client() as admin_client:
        attach_provider(admin_client, listener, model_name)

    tag = uuid.uuid4().hex[:8]
    system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": EPHEMERAL}]
    turn1_messages = [{"role": "user", "content": f"When does the ferry leave? [{tag}]"}]

    with make_user(role="admin").client() as client:
        r1 = client.post(
            "/api/v1/messages",
            json={
                "model": model_name,
                "max_tokens": 256,
                "stream": True,
                "system": system,
                "messages": turn1_messages,
            },
        )
        assert r1.status_code == 200, r1.text
        events_r1, assistant_r1_blocks = _parse_anthropic_stream(r1.text)

        deltas = [e["delta"] for e in events_r1 if e.get("type") == "content_block_delta"]
        assert any(d.get("type") == "thinking_delta" for d in deltas), (
            f"stream emitted no thinking_delta events (#37411): {events_r1!r}"
        )
        assert any(
            d.get("type") == "signature_delta" and d.get("signature") == "sig_stream_r1"
            for d in deltas
        ), f"stream dropped signature_delta from thinking_blocks (#37411): {deltas!r}"
        assert any(
            e.get("type") == "content_block_start"
            and e.get("content_block")
            == {"type": "redacted_thinking", "data": "opaque_redacted_stream_r1"}
            for e in events_r1
        ), f"stream dropped redacted_thinking block (#37411): {events_r1!r}"

        expected_blocks = [
            {
                "type": "thinking",
                "thinking": "Check harbour schedule first.",
                "signature": "sig_stream_r1",
            },
            {"type": "redacted_thinking", "data": "opaque_redacted_stream_r1"},
            {"type": "text", "text": "The ferry leaves at 06:40."},
        ]
        assert assistant_r1_blocks == expected_blocks, (
            f"reassembled streamed blocks did not match expected (#37411): {assistant_r1_blocks!r}"
        )

        turn2_messages = [
            *turn1_messages,
            {"role": "assistant", "content": assistant_r1_blocks},
            {"role": "user", "content": "Which pier?"},
        ]
        r2 = client.post(
            "/api/v1/messages",
            json={
                "model": model_name,
                "max_tokens": 256,
                "stream": True,
                "system": system,
                "messages": turn2_messages,
            },
        )
        assert r2.status_code == 200, r2.text
        _, assistant_r2_blocks = _parse_anthropic_stream(r2.text)
        assert assistant_r2_blocks == [{"type": "text", "text": "Pier 7."}]

    sent = [
        req.json() for req in listener.requests_to("/v1/chat/completions") if tag in str(req.body)
    ]
    assert len(sent) == 2, f"expected 2 upstream gateway requests, got {len(sent)}"
    assert_append_only(sent)

    replayed_assistant = sent[1]["messages"][2]
    assert replayed_assistant["role"] == "assistant"
    assert replayed_assistant["content"] == expected_blocks, (
        "signed thinking or redacted_thinking blocks from the streamed reply were stripped "
        f"on turn 2 replay (#37411): {replayed_assistant!r}"
    )


def test_openrouter_reasoning_details_with_signature_and_tool_loop_only_appends(
    admin, make_user, preserve, listener
):
    """OpenRouter Claude reasoning_details (with signature streamed across deltas) replay verbatim
    across tool rounds and follow-up turns without breaking the cached prefix."""
    preserve(OPENAI_CONFIG, "admin_config")
    turn_off_memory_system_context(admin)
    model_name = "claude-openrouter"
    answers = [
        sse(
            {
                "reasoning": "Need time.",
                "reasoning_details": [
                    {
                        "type": "reasoning.text",
                        "format": "anthropic-claude-v1",
                        "index": 0,
                        "text": "Need ",
                    }
                ],
            },
            {
                "reasoning_details": [
                    {
                        "type": "reasoning.text",
                        "format": "anthropic-claude-v1",
                        "index": 0,
                        "text": "time.",
                        "signature": "sig_or_round1",
                    }
                ],
            },
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_or_1",
                        "type": "function",
                        "function": {"name": "get_current_timestamp", "arguments": "{}"},
                    }
                ]
            },
            finish_reason="tool_calls",
        ),
        sse(
            {
                "reasoning": "Got it.",
                "reasoning_details": [
                    {
                        "type": "reasoning.text",
                        "format": "anthropic-claude-v1",
                        "index": 0,
                        "text": "Got it.",
                        "signature": "sig_or_round2",
                    }
                ],
            },
            {"content": "It is morning."},
        ),
        sse({"content": "Welcome."}),
    ]
    listener.route("POST", "/v1/chat/completions", lambda _req: answers.pop(0))
    with admin.client() as client:
        attach_provider(client, listener, model_name, provider="openrouter")
    with (
        cache_optimal_preset(admin, model_name) as preset,
        make_user(role="admin").client() as client,
    ):
        cid, pid, _ = _send_turn(client, preset, "what time is it?")
        _send_turn(client, preset, "thanks", chat_id=cid, parent_id=pid)

    sent = [req.json() for req in listener.requests_to("/v1/chat/completions")]
    assert len(sent) == 3, f"expected 3 OpenRouter requests, got {len(sent)}"
    assert_append_only(sent)
    assert sent[2]["messages"][2]["reasoning_details"][0]["signature"] == "sig_or_round1"
    assert sent[2]["messages"][4]["reasoning_details"][0]["signature"] == "sig_or_round2"


def test_llamacpp_reasoning_content_and_tool_loop_only_appends(
    admin, make_user, preserve, listener
):
    """llama.cpp reasoning_content replays verbatim across tool rounds and turns."""
    preserve(OPENAI_CONFIG, "admin_config")
    turn_off_memory_system_context(admin)
    model_name = "qwen-llamacpp"
    answers = [
        sse(
            {"reasoning_content": "checking clock"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_lc_1",
                        "type": "function",
                        "function": {"name": "get_current_timestamp", "arguments": "{}"},
                    }
                ]
            },
            finish_reason="tool_calls",
        ),
        sse({"reasoning_content": "done"}, {"content": "Morning."}),
        sse({"content": "Welcome."}),
    ]
    listener.route("POST", "/v1/chat/completions", lambda _req: answers.pop(0))
    with admin.client() as client:
        attach_provider(client, listener, model_name, provider="llama.cpp")
    with (
        cache_optimal_preset(admin, model_name) as preset,
        make_user(role="admin").client() as client,
    ):
        cid, pid, _ = _send_turn(client, preset, "what time is it?")
        _send_turn(client, preset, "thanks", chat_id=cid, parent_id=pid)

    sent = [req.json() for req in listener.requests_to("/v1/chat/completions")]
    assert len(sent) == 3, f"expected 3 llama.cpp requests, got {len(sent)}"
    assert_append_only(sent)
    assert sent[2]["messages"][2]["reasoning_content"] == "checking clock"
    assert sent[2]["messages"][4]["reasoning_content"] == "done"


# =============================================================================================
# 2. OpenAI Responses API (/v1/responses)
# =============================================================================================


def test_responses_api_multi_turn_plain_chat_only_appends(responses_env, make_user):
    provider, model_id = responses_env
    turns = ("good morning", "when does the ferry leave?", "and on sundays?", "thanks")
    provider.answer(
        *(
            responses_api.events_stream(
                *responses_api.message(f"Reply to {t}"), responses_api.completed()
            )
            for t in turns
        )
    )
    with make_user(role="admin").client() as client:
        chat_id, parent_id = None, None
        for text in turns:
            chat_id, parent_id, _ = _send_turn(
                client, model_id, text, chat_id=chat_id, parent_id=parent_id
            )

    sent = provider.sent()
    assert len(sent) == 4, f"expected 4 Responses requests, got {len(sent)}"
    for req in sent:
        assert "instructions" not in req, "system prompt sent uncached as instructions"
        assert req["input"][0]["role"] == "developer"
    assert_responses_append_only(sent)


@pytest.mark.parametrize("with_labels", [False, True], ids=["labels_off", "labels_on"])
def test_responses_api_multi_round_tool_loop_and_encrypted_reasoning_only_appends(
    responses_env, chat_settings, make_user, with_labels
):
    provider, model_id = responses_env
    chat_settings(ENABLE_TOOL_CALL_LABELS=with_labels)

    args1 = json.dumps({"__labels__": LABELS}, separators=(",", ":")) if with_labels else "{}"
    args2 = (
        json.dumps({"__labels__": LABELS, "days_ago": 3}, separators=(",", ":"))
        if with_labels
        else '{"days_ago":3}'
    )
    args3 = (
        json.dumps({"__labels__": LABELS, "weeks_ago": 1}, separators=(",", ":"))
        if with_labels
        else '{"weeks_ago":1}'
    )
    args4 = (
        json.dumps({"__labels__": LABELS, "weeks_ago": 2}, separators=(",", ":"))
        if with_labels
        else '{"weeks_ago":2}'
    )
    generated = {"call_r1": args1, "call_r2": args2, "call_p1": args3, "call_p2": args4}

    provider.answer(
        responses_api.events_stream(
            *responses_reasoning_with_encrypted(
                "Need current time", "checking now", "enc_blob_r1", index=0, item_id="rs_1"
            ),
            *responses_api.message("Checking the clock.", index=1, item_id="msg_r1"),
            *responses_raw_function_call("get_current_timestamp", args1, "call_r1", index=2),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_reasoning_with_encrypted(
                "Now check 3 days ago", "checking past", "enc_blob_r2", index=0, item_id="rs_2"
            ),
            *responses_raw_function_call("get_current_timestamp", args2, "call_r2", index=1),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_reasoning_with_encrypted(
                "Got both dates", "done", "enc_blob_r3", index=0, item_id="rs_3"
            ),
            *responses_api.message("Three days.", index=1, item_id="msg_r3"),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_raw_function_call("get_current_timestamp", args3, "call_p1", index=0),
            *responses_raw_function_call("get_current_timestamp", args4, "call_p2", index=1),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_api.message("One and two weeks ago.", index=0, item_id="msg_t2"),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_api.message("You are welcome.", index=0, item_id="msg_t3"),
            responses_api.completed(),
        ),
    )

    with make_user(role="admin").client() as client:
        chat_id, parent_id, _ = _send_turn(client, model_id, "how many days since friday?")
        chat_id, parent_id, _ = _send_turn(
            client, model_id, "one and two weeks ago?", chat_id=chat_id, parent_id=parent_id
        )
        _send_turn(client, model_id, "thanks", chat_id=chat_id, parent_id=parent_id)

    sent = provider.sent()
    assert len(sent) == 6, f"expected 6 Responses requests, got {len(sent)}"
    last_reasoning = [
        item.get("encrypted_content")
        for item in sent[-1]["input"]
        if item.get("type") == "reasoning"
    ]
    assert last_reasoning == ["enc_blob_r1", "enc_blob_r2", "enc_blob_r3"], (
        f"encrypted reasoning items were not replayed verbatim across turns: {last_reasoning}"
    )
    assert_responses_append_only(sent, generated_args=generated)


# =============================================================================================
# 3. Ollama (/api/chat)
# =============================================================================================


def test_ollama_multi_turn_plain_chat_and_options_only_append(ollama_env, make_user):
    server, model_id = ollama_env
    turns = ("good morning", "when does the ferry leave?", "and on sundays?", "thanks")
    server.queue_chat(
        *(
            chat_stream(
                OLLAMA_MODEL,
                {"thinking": f"thinking about {t}"},
                {"content": f"Answer for {t}"},
                **COUNTERS,
            )
            for t in turns
        )
    )
    with make_user(role="admin").client() as client:
        chat_id, parent_id = None, None
        for text in turns:
            chat_id, parent_id, _ = _send_turn(
                client, model_id, text, chat_id=chat_id, parent_id=parent_id
            )

    sent = server.chat_requests()
    assert len(sent) == 4, f"expected 4 Ollama /api/chat requests, got {len(sent)}"
    assert sent[0]["options"] == {"temperature": 0.2, "num_ctx": 8192, "top_k": 40}
    assert sent[0]["keep_alive"] == "10m" and sent[0]["think"] is True
    assert sent[-1]["messages"][2].get("thinking") == "thinking about good morning"
    assert_ollama_append_only(sent)


def test_ollama_multi_round_tool_loop_and_thinking_only_append(ollama_env, make_user):
    server, model_id = ollama_env
    call1 = {"function": {"name": "get_current_timestamp", "arguments": {}}}
    call2 = {"function": {"name": "get_current_timestamp", "arguments": {"days_ago": 3}}}
    call3 = {"function": {"name": "get_current_timestamp", "arguments": {"weeks_ago": 1}}}
    call4 = {"function": {"name": "get_current_timestamp", "arguments": {"weeks_ago": 2}}}

    server.queue_chat(
        chat_stream(
            OLLAMA_MODEL, {"thinking": "checking today"}, {"tool_calls": [call1]}, **COUNTERS
        ),
        chat_stream(
            OLLAMA_MODEL, {"thinking": "checking 3d ago"}, {"tool_calls": [call2]}, **COUNTERS
        ),
        chat_stream(OLLAMA_MODEL, {"thinking": "computed"}, {"content": "Three days."}, **COUNTERS),
        chat_stream(
            OLLAMA_MODEL,
            {"thinking": "checking both weeks"},
            {"tool_calls": [call3, call4]},
            **COUNTERS,
        ),
        chat_stream(OLLAMA_MODEL, {"content": "Both weeks checked."}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Glad to help."}, **COUNTERS),
    )

    with make_user(role="admin").client() as client:
        chat_id, parent_id, _ = _send_turn(client, model_id, "how many days since friday?")
        chat_id, parent_id, _ = _send_turn(
            client, model_id, "and one and two weeks ago?", chat_id=chat_id, parent_id=parent_id
        )
        _send_turn(client, model_id, "thanks", chat_id=chat_id, parent_id=parent_id)

    sent = server.chat_requests()
    assert len(sent) == 6, f"expected 6 Ollama requests, got {len(sent)}"
    thinking_values = [m.get("thinking") for m in sent[-1]["messages"] if m.get("thinking")]
    assert thinking_values == [
        "checking today",
        "checking 3d ago",
        "computed",
        "checking both weeks",
    ], f"Ollama thinking blocks were lost or altered: {thinking_values}"
    assert_ollama_append_only(sent)


def test_ollama_tool_call_labels_replay_only_appends(ollama_env, chat_settings, make_user):
    """With Tool Call Labels on, Ollama receives its labelled arguments back verbatim across
    tool rounds and follow-up turns."""
    server, model_id = ollama_env
    chat_settings(ENABLE_TOOL_CALL_LABELS=True)
    call_args = {"__labels__": LABELS, "weeks_ago": 1}
    server.queue_chat(
        chat_stream(
            OLLAMA_MODEL,
            {
                "tool_calls": [
                    {"function": {"name": "get_current_timestamp", "arguments": call_args}}
                ]
            },
            **COUNTERS,
        ),
        chat_stream(OLLAMA_MODEL, {"content": "Last week."}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Welcome."}, **COUNTERS),
    )
    with make_user(role="admin").client() as client:
        cid, pid, _ = _send_turn(client, model_id, "a week ago?")
        _send_turn(client, model_id, "thanks", chat_id=cid, parent_id=pid)

    sent = server.chat_requests()
    assert len(sent) == 3, f"expected 3 Ollama requests, got {len(sent)}"
    replayed_args = sent[1]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert replayed_args == call_args, (
        f"Ollama tool call replay altered labelled arguments: {replayed_args!r}"
    )
    assert_ollama_append_only(sent)


@pytest.mark.regression
def test_ollama_tool_call_preserves_assistant_text_across_rounds_and_turns(ollama_env, make_user):
    """Regression (#37410, PR #37412): assistant text emitted alongside a tool call is preserved
    when replaying turns back to Ollama, while textless tool-call turns still send empty content."""
    server, model_id = ollama_env
    preamble = "Checking the current time."
    call_now = {"function": {"name": "get_current_timestamp", "arguments": {}}}
    call_past = {"function": {"name": "get_current_timestamp", "arguments": {"days_ago": 3}}}

    server.queue_chat(
        chat_stream(
            OLLAMA_MODEL,
            {"thinking": "need current time"},
            {"content": preamble},
            {"tool_calls": [call_now]},
            **COUNTERS,
        ),
        chat_stream(OLLAMA_MODEL, {"tool_calls": [call_past]}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Three days since Friday."}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Glad to help."}, **COUNTERS),
    )

    with make_user(role="admin").client() as client:
        cid, pid, _ = _send_turn(client, model_id, "what time is it and how about three days ago?")
        _send_turn(client, model_id, "thanks", chat_id=cid, parent_id=pid)

    sent = server.chat_requests()
    assert len(sent) == 4, f"expected 4 Ollama /api/chat requests, got {len(sent)}"

    round1_replayed = sent[1]["messages"][2]
    assert round1_replayed["role"] == "assistant"
    assert round1_replayed["content"] == preamble, (
        "Ollama tool-calling replay dropped the assistant text emitted alongside the tool call "
        f"(#37410): {round1_replayed!r}"
    )
    assert [call["function"] for call in round1_replayed.get("tool_calls", [])] == [
        call_now["function"]
    ]
    assert round1_replayed.get("thinking") == "need current time"

    round2_replayed = sent[2]["messages"][4]
    assert round2_replayed["role"] == "assistant"
    assert round2_replayed["content"] == "", (
        f"textless Ollama tool-call turn should still send empty content: {round2_replayed!r}"
    )
    assert [call["function"] for call in round2_replayed.get("tool_calls", [])] == [
        call_past["function"]
    ]

    assert sent[3]["messages"][2]["content"] == preamble, (
        "assistant text alongside a tool call was lost when replaying chat history on turn 2 "
        f"(#37410): {sent[3]['messages'][2]!r}"
    )
    assert_ollama_append_only(sent)


# =============================================================================================
# 4. Deferred tools (ENABLE_TOOL_SEARCH / search_tools / call_tool)
# =============================================================================================


@pytest.mark.parametrize("with_labels", [False, True], ids=["labels_off", "labels_on"])
def test_deferred_tools_prefix_stays_stable_before_and_after_discovery(
    cached_openai, chat_settings, admin, make_user, upstream, with_labels
):
    chat_settings(
        ENABLE_TOOL_SEARCH=True,
        TOOL_SEARCH_DEFER_THRESHOLD=0,
        TOOL_SEARCH_ALWAYS_LOADED=[],
        TOOL_SEARCH_DEFER_BUILTIN_TOOLS=True,
        TOOL_SEARCH_LIST_TOOLS=False,
        ENABLE_TOOL_CALL_LABELS=with_labels,
    )
    tag = uuid.uuid4().hex[:8]
    in_chat = reply.mentioning(tag)

    single_params = (
        {"harbour": "Pula", "__labels__": LIGHTS_LABELS} if with_labels else {"harbour": "Pula"}
    )
    batch_lights = (
        {"harbour": "Rovinj", "__labels__": LIGHTS_LABELS} if with_labels else {"harbour": "Rovinj"}
    )
    batch_clock = {"__labels__": LABELS} if with_labels else {}

    single_args = json.dumps(
        {
            "tool_name": "harbour_lights",
            "params": json.dumps(single_params, separators=(",", ":")),
        },
        separators=(",", ":"),
    )
    batch_args = json.dumps(
        {
            "calls": [
                {
                    "tool_name": "harbour_lights",
                    "params": json.dumps(batch_lights, separators=(",", ":")),
                },
                {
                    "tool_name": "get_current_timestamp",
                    "params": json.dumps(batch_clock, separators=(",", ":")),
                },
            ]
        },
        separators=(",", ":"),
    )
    wind_params = (
        {"station": "PUL", "__labels__": LIGHTS_LABELS} if with_labels else {"station": "PUL"}
    )
    wind_args = json.dumps(
        {"tool_name": "harbour_wind", "params": json.dumps(wind_params, separators=(",", ":"))},
        separators=(",", ":"),
    )

    c_search1 = reply.tool_call(
        "search_tools", '{"query":"harbour_lights"}', call_id="c_s1", match=in_chat
    )
    c_single = Reply(tool_calls=[dispatch_call("c_d1", single_args)], match=in_chat)
    c_batch = Reply(tool_calls=[dispatch_call("c_b1", batch_args)], match=in_chat)
    c_search2 = reply.tool_call(
        "search_tools", '{"query":"harbour_wind"}', call_id="c_s2", match=in_chat
    )
    c_wind = Reply(tool_calls=[dispatch_call("c_d2", wind_args)], match=in_chat)

    generated = {}
    for scripted in (c_search1, c_single, c_batch, c_search2, c_wind):
        generated.update({call["id"]: call for call in scripted.tool_calls})

    upstream.queue(
        reply.text("Hello.", match=in_chat),
        c_search1,
        c_single,
        c_batch,
        reply.text("Lights and clock checked.", match=in_chat),
        c_search2,
        c_wind,
        reply.text("Wind is 12kt NW.", match=in_chat),
        reply.text("You are welcome.", match=in_chat),
    )

    with (
        python_tool(admin, HARBOUR_TOOLS) as t1,
        python_tool(admin, WEATHER_TOOLS) as t2,
        make_user().client() as client,
    ):
        tool_ids = [t1, t2]
        chat_id, parent_id, _ = _send_turn(
            client, cached_openai.id, f"hello [{tag}]", tool_ids=tool_ids
        )
        chat_id, parent_id, _ = _send_turn(
            client,
            cached_openai.id,
            "check lights and time",
            chat_id=chat_id,
            parent_id=parent_id,
            tool_ids=tool_ids,
        )
        chat_id, parent_id, _ = _send_turn(
            client,
            cached_openai.id,
            "check wind",
            chat_id=chat_id,
            parent_id=parent_id,
            tool_ids=tool_ids,
        )
        _send_turn(
            client,
            cached_openai.id,
            "thanks",
            chat_id=chat_id,
            parent_id=parent_id,
            tool_ids=tool_ids,
        )

    sent = [req for req in upstream.chat_requests() if req.get("stream") and in_chat(req)]
    assert len(sent) == 9, (
        f"expected 9 provider requests across discovery and turns, got {len(sent)}"
    )
    for req in sent:
        names = [tool["function"]["name"] for tool in req.get("tools") or []]
        assert set(names) == {"search_tools", "call_tool"}, (
            f"deferred tool discovery mutated the offered tools array: {names}"
        )
    assert_append_only(sent, generated)


@pytest.mark.parametrize("list_tools", [False, True], ids=["list_off", "list_on"])
def test_deferred_tools_list_tools_toggle_and_mid_chat_addition(
    cached_openai, chat_settings, admin, make_user, upstream, list_tools
):
    """With TOOL_SEARCH_LIST_TOOLS off, adding a new deferred tool mid-chat leaves the cached
    prefix intact; with it on, the prefix stays stable while unchanged and changes when a new
    deferred tool is added."""
    chat_settings(
        ENABLE_TOOL_SEARCH=True,
        TOOL_SEARCH_DEFER_THRESHOLD=0,
        TOOL_SEARCH_ALWAYS_LOADED=[],
        TOOL_SEARCH_DEFER_BUILTIN_TOOLS=True,
        TOOL_SEARCH_LIST_TOOLS=list_tools,
    )
    tag = uuid.uuid4().hex[:8]
    in_chat = reply.mentioning(tag)
    upstream.queue(
        reply.text("Turn 1.", match=in_chat),
        reply.text("Turn 2.", match=in_chat),
        reply.text("Turn 3.", match=in_chat),
    )

    with (
        python_tool(admin, HARBOUR_TOOLS) as t1,
        python_tool(admin, EXTRA_TOOLS) as t_extra,
        make_user().client() as client,
    ):
        chat_id, parent_id, _ = _send_turn(
            client, cached_openai.id, f"hello [{tag}]", tool_ids=[t1]
        )
        chat_id, parent_id, _ = _send_turn(
            client,
            cached_openai.id,
            "still same tools",
            chat_id=chat_id,
            parent_id=parent_id,
            tool_ids=[t1],
        )
        _send_turn(
            client,
            cached_openai.id,
            "with extra deferred tool",
            chat_id=chat_id,
            parent_id=parent_id,
            tool_ids=[t1, t_extra],
        )

    sent = [req for req in upstream.chat_requests() if req.get("stream") and in_chat(req)]
    assert len(sent) == 3
    assert first_break(sent[:2]) is None, first_break(sent[:2])
    if list_tools:
        assert "harbour_lights" in sent[0]["messages"][0]["content"]
        assert "ferry_status" in sent[2]["messages"][0]["content"]
        assert first_break(sent[1:]) is not None, (
            "control: TOOL_SEARCH_LIST_TOOLS=True should update the manifest when a tool is added"
        )
    else:
        assert "harbour_lights" not in sent[0]["messages"][0]["content"]
        assert_append_only(sent)


def test_deferred_tools_only_append_on_responses_api_and_ollama(
    responses_env, ollama_env, chat_settings, admin, make_user
):
    """Deferred search_tools + single and batch call_tool stays strictly append-only on both
    OpenAI Responses API and Ollama /api/chat."""
    chat_settings(
        ENABLE_TOOL_SEARCH=True,
        TOOL_SEARCH_DEFER_THRESHOLD=0,
        TOOL_SEARCH_ALWAYS_LOADED=[],
        TOOL_SEARCH_DEFER_BUILTIN_TOOLS=True,
        TOOL_SEARCH_LIST_TOOLS=False,
    )
    resp_provider, resp_model = responses_env
    ollama_server, ollama_model = ollama_env

    single_args = json.dumps(
        {"tool_name": "harbour_lights", "params": '{"harbour":"Pula"}'}, separators=(",", ":")
    )
    batch_args = json.dumps(
        {
            "calls": [
                {"tool_name": "harbour_lights", "params": '{"harbour":"Rovinj"}'},
                {"tool_name": "get_current_timestamp", "params": "{}"},
            ]
        },
        separators=(",", ":"),
    )

    resp_provider.answer(
        responses_api.events_stream(
            *responses_raw_function_call("search_tools", '{"query":"harbour_lights"}', "r_s1"),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_raw_function_call("call_tool", single_args, "r_c1"),
            responses_api.completed(),
        ),
        responses_api.events_stream(
            *responses_raw_function_call("call_tool", batch_args, "r_b1"),
            responses_api.completed(),
        ),
        responses_api.events_stream(*responses_api.message("All lit."), responses_api.completed()),
        responses_api.events_stream(
            *responses_api.message("Still lit."), responses_api.completed()
        ),
    )

    ollama_server.queue_chat(
        chat_stream(
            OLLAMA_MODEL,
            {
                "tool_calls": [
                    {"function": {"name": "search_tools", "arguments": {"query": "harbour_lights"}}}
                ]
            },
            **COUNTERS,
        ),
        chat_stream(
            OLLAMA_MODEL,
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "call_tool",
                            "arguments": {
                                "tool_name": "harbour_lights",
                                "params": '{"harbour":"Pula"}',
                            },
                        }
                    }
                ]
            },
            **COUNTERS,
        ),
        chat_stream(
            OLLAMA_MODEL,
            {
                "tool_calls": [
                    {
                        "function": {
                            "name": "call_tool",
                            "arguments": {
                                "calls": [
                                    {
                                        "tool_name": "harbour_lights",
                                        "params": '{"harbour":"Rovinj"}',
                                    },
                                    {"tool_name": "get_current_timestamp", "params": "{}"},
                                ]
                            },
                        }
                    }
                ]
            },
            **COUNTERS,
        ),
        chat_stream(OLLAMA_MODEL, {"content": "All lit."}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Still lit."}, **COUNTERS),
    )

    with python_tool(admin, HARBOUR_TOOLS) as tool_id, make_user(role="admin").client() as client:
        cid, pid, _ = _send_turn(client, resp_model, "check lights", tool_ids=[tool_id])
        _send_turn(client, resp_model, "still lit?", chat_id=cid, parent_id=pid, tool_ids=[tool_id])

        ocid, opid, _ = _send_turn(client, ollama_model, "check lights", tool_ids=[tool_id])
        _send_turn(
            client, ollama_model, "still lit?", chat_id=ocid, parent_id=opid, tool_ids=[tool_id]
        )

    resp_sent = resp_provider.sent()
    assert len(resp_sent) == 5
    assert_responses_append_only(
        resp_sent,
        generated_args={
            "r_s1": '{"query":"harbour_lights"}',
            "r_c1": single_args,
            "r_b1": batch_args,
        },
    )
    ollama_sent = ollama_server.chat_requests()
    assert len(ollama_sent) == 5
    assert_ollama_append_only(ollama_sent)


# =============================================================================================
# 5. Deterministic tools array & JSON key ordering across categories and reloads
# =============================================================================================


def test_tools_array_ordering_is_deterministic_across_categories_turns_and_reloads(
    cached_openai, responses_env, ollama_env, admin, make_user, preserve, listener, upstream
):
    """Tools assembled from workspace Python tools, multiple MCP servers, an OpenAPI tool server
    and builtins stay in identical byte-for-byte order across turns, tool rounds, model reloads,
    fresh chats and all three provider wire formats."""
    preserve(TOOL_SERVERS)
    person = make_user(role="admin")
    resp_provider, resp_model = responses_env
    ollama_server, ollama_model = ollama_env
    mcp_a = f"mcp_alpha_{uuid.uuid4().hex[:6]}"
    mcp_b = f"mcp_beta_{uuid.uuid4().hex[:6]}"
    openapi_name = f"harbour_api_{uuid.uuid4().hex[:6]}"
    serve_openapi(
        listener,
        "Harbour OpenAPI",
        {
            "list_berths": json_answer({"berths": [1, 2, 3]}),
            "check_tide": json_answer({"tide": "high"}),
        },
    )

    tag1 = uuid.uuid4().hex[:8]
    tag2 = uuid.uuid4().hex[:8]
    upstream.queue(
        reply.text("Turn 1.", match=reply.mentioning(tag1)),
        calling("harbour_lights", {"harbour": "Pula"}),
        reply.text("Turn 2.", match=reply.mentioning(tag1)),
        reply.text("Turn 3.", match=reply.mentioning(tag1)),
        reply.text("New chat.", match=reply.mentioning(tag2)),
    )
    resp_provider.answer(
        responses_api.events_stream(*responses_api.message("R1."), responses_api.completed()),
        responses_api.events_stream(*responses_api.message("R2."), responses_api.completed()),
    )
    ollama_server.queue_chat(
        chat_stream(OLLAMA_MODEL, {"content": "O1."}, **COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "O2."}, **COUNTERS),
    )

    with (
        serving_mcp(structured=True) as url_a,
        serving_mcp(media=True) as url_b,
        python_tool(admin, HARBOUR_TOOLS) as py_a,
        python_tool(admin, WEATHER_TOOLS) as py_b,
    ):
        grant = [read_grant(person.id)]
        connections = [
            mcp_connection(url_a, mcp_a, grant),
            mcp_connection(url_b, mcp_b, grant),
            openapi_connection(listener.base_url, openapi_name, grant),
        ]
        with admin.client() as admin_client:
            saved = admin_client.post(
                TOOL_SERVERS[1], json={"TOOL_SERVER_CONNECTIONS": connections}
            )
            assert saved.status_code == 200, saved.text

        tool_ids = [
            py_a,
            py_b,
            f"server:mcp:{mcp_a}",
            f"server:mcp:{mcp_b}",
            f"server:{openapi_name}",
        ]
        with person.client() as client:
            cid, pid, _ = _send_turn(client, cached_openai.id, f"first [{tag1}]", tool_ids=tool_ids)
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            cid, pid, _ = _send_turn(
                client,
                cached_openai.id,
                "check lights",
                chat_id=cid,
                parent_id=pid,
                tool_ids=tool_ids,
            )
            _send_turn(
                client, cached_openai.id, "thanks", chat_id=cid, parent_id=pid, tool_ids=tool_ids
            )
            _send_turn(client, cached_openai.id, f"fresh [{tag2}]", tool_ids=tool_ids)

            rcid, rpid, _ = _send_turn(client, resp_model, "responses turn 1", tool_ids=tool_ids)
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            _send_turn(
                client,
                resp_model,
                "responses turn 2",
                chat_id=rcid,
                parent_id=rpid,
                tool_ids=tool_ids,
            )

            ocid, opid, _ = _send_turn(client, ollama_model, "ollama turn 1", tool_ids=tool_ids)
            client.get("/api/models", params={"refresh": "true"}).raise_for_status()
            _send_turn(
                client,
                ollama_model,
                "ollama turn 2",
                chat_id=ocid,
                parent_id=opid,
                tool_ids=tool_ids,
            )

    chat1_requests = [
        req for req in upstream.chat_requests() if req.get("stream") and tag1 in str(req)
    ]
    chat2_requests = [
        req for req in upstream.chat_requests() if req.get("stream") and tag2 in str(req)
    ]
    assert len(chat1_requests) == 4 and len(chat2_requests) == 1
    assert_append_only(chat1_requests)

    all_chat_requests = [*chat1_requests, *chat2_requests]
    tool_names_first = [t["function"]["name"] for t in all_chat_requests[0]["tools"]]
    assert "harbour_lights" in tool_names_first and "harbour_wind" in tool_names_first
    assert f"{mcp_a}_echo" in tool_names_first and f"{mcp_b}_snapshot" in tool_names_first
    assert "get_current_timestamp" in tool_names_first
    assert any("list_berths" in name for name in tool_names_first), tool_names_first

    assert len({json.dumps(req["tools"], sort_keys=False) for req in all_chat_requests}) == 1, (
        "Chat Completions tools array order or schema drifted across turns or reloads"
    )
    resp_sent = resp_provider.sent()
    assert len(resp_sent) == 2
    assert_responses_append_only(resp_sent)
    assert json.dumps(resp_sent[0]["tools"], sort_keys=False) == json.dumps(
        resp_sent[1]["tools"], sort_keys=False
    ), "Responses API tools array order or schema drifted across reload"
    assert [t["name"] for t in resp_sent[0]["tools"]] == tool_names_first

    ollama_sent = ollama_server.chat_requests()
    assert len(ollama_sent) == 2
    assert_ollama_append_only(ollama_sent)
    assert json.dumps(ollama_sent[0]["tools"], sort_keys=False) == json.dumps(
        ollama_sent[1]["tools"], sort_keys=False
    ), "Ollama tools array order or schema drifted across reload"
    assert [t["function"]["name"] for t in ollama_sent[0]["tools"]] == tool_names_first


# =============================================================================================
# 6. Controls: prefix checkers catch edits, tool reordering, marker drift and option changes
# =============================================================================================


def test_protocol_prefix_checkers_detect_mutations():
    anth_a = {
        "model": "claude",
        "system": [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}],
        "tools": [{"name": "a"}, {"name": "b"}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert (
        anthropic_prefix_break(
            anth_a,
            {**anth_a, "messages": [*anth_a["messages"], {"role": "assistant", "content": "yo"}]},
        )
        is None
    )
    assert "tools" in anthropic_prefix_break(
        anth_a, {**anth_a, "tools": [{"name": "b"}, {"name": "a"}]}
    )
    assert "system" in anthropic_prefix_break(
        anth_a, {**anth_a, "system": [{"type": "text", "text": "sys"}]}
    )
    assert "messages[0]" in anthropic_prefix_break(
        anth_a, {**anth_a, "messages": [{"role": "user", "content": "bye"}]}
    )

    resp_a = {
        "model": "gpt",
        "tools": [{"type": "function", "name": "a"}, {"type": "function", "name": "b"}],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ],
    }
    assert (
        responses_prefix_break(
            resp_a,
            {
                **resp_a,
                "input": [
                    *resp_a["input"],
                    {"type": "message", "role": "assistant", "content": []},
                ],
            },
        )
        is None
    )
    assert "tools" in responses_prefix_break(
        resp_a, {**resp_a, "tools": list(reversed(resp_a["tools"]))}
    )
    assert "input[0]" in responses_prefix_break(
        resp_a,
        {
            **resp_a,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "edited"}],
                }
            ],
        },
    )

    oll_a = {
        "model": "llama3:latest",
        "tools": [{"type": "function", "function": {"name": "a"}}],
        "options": {"temperature": 0.2, "num_ctx": 8192},
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert (
        ollama_prefix_break(
            oll_a,
            {**oll_a, "messages": [*oll_a["messages"], {"role": "assistant", "content": "yo"}]},
        )
        is None
    )
    assert "options" in ollama_prefix_break(
        oll_a, {**oll_a, "options": {"temperature": 0.5, "num_ctx": 8192}}
    )
    assert "messages[0]" in ollama_prefix_break(
        oll_a, {**oll_a, "messages": [{"role": "user", "content": "changed"}]}
    )
