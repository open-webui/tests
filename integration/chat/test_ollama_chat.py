"""Journey: chatting with a model served by an Ollama connection, through the normal chat endpoint.

A chat with an Ollama model goes out as an Ollama `/api/chat` request: the messages, images,
reasoning, tools and model settings are translated into Ollama's shape, and Ollama's NDJSON
reply (thinking, text, tool calls, its own token counters) is translated back into the reply the
user sees. Each test reads both sides: what the Ollama stand-in was sent and what came back.

Discriminates: in a backend copy, dropping the images of a converted message fails the history
test, emitting a streamed chunk without its thinking fails the streamed-reply test, sending a
tool call's arguments back as a string fails the tool test, leaving `max_tokens` unrenamed in
the options fails the preset and chat-settings tests, and a non-streamed reply without Ollama's
counters fails the API client test.

The broken arguments test pins fix b6d861645 (PR open-webui/open-webui#33697, issue #33671): a
history holding a tool call whose arguments were cut off, empty or not JSON could not be turned
into an Ollama request, so every later message failed. Such a call now goes to Ollama with empty
arguments. It passes on dev e8c0ad85e and fails on a backend copy with b6d861645 reverted (the
request is refused with the JSON parse error). A saved chat no longer reaches that state, since
its replay already repairs a broken call, so the history comes from an API client.

Fix d69601cb81 (PR open-webui/open-webui#37041, issue #37026): Ollama's `prompt_eval_cached_count`
now reaches stored chat usage, Analytics, OpenAI-compatible responses and Anthropic
`/api/v1/messages` responses, where cached prompt tokens are excluded from `input_tokens`.
Multi-round tool calls keep cumulative cached tokens in `input_tokens_details` while dropping
stale per-call cached fields when a later round reports none.
Discriminates: passes on dev 329d62a727; with d69601cb81 reverted, cached tokens are missing from
stored chat usage, Analytics, OpenAI responses and Anthropic responses, and Anthropic double-counts
cached tokens inside `input_tokens`.
"""

from __future__ import annotations

import json
import uuid

import pytest

from harness.chat import ask
from harness.chat_history import seed_chat
from harness.listener import json_answer
from harness.ollama_provider import (
    OLLAMA_CONFIG,
    chat_line,
    chat_stream,
    connect_ollama,
    serve_ollama,
)
from harness.tool_calls import without_hidden_calls
from harness.upstream import conversation

pytestmark = [pytest.mark.journey, pytest.mark.api, pytest.mark.requires_source]

OLLAMA_MODEL = "llama3:latest"
COUNTERS = {"prompt_eval_count": 12, "eval_count": 5, "eval_duration": 1_000_000_000}
SYSTEM_PROMPT = "Be brief."


@pytest.fixture
def ollama(make_user, preserve, listener):
    """The Ollama stand-in as the only Ollama connection, and a client of a fresh admin."""
    preserve(OLLAMA_CONFIG)
    server = serve_ollama(listener, OLLAMA_MODEL)
    with make_user(role="admin").client() as client:
        connect_ollama(client, listener)
        client.get("/api/models").raise_for_status()
        yield server, client


def _output_text(message: dict, kind: str) -> list[str]:
    return [
        part["text"]
        for item in message["output"]
        if item["type"] == kind
        for part in item.get("content") or []
    ]


def _payload(sent: dict) -> dict:
    """The request without its tools and the context rounds Open WebUI adds before a reply."""
    return {
        **{key: value for key, value in sent.items() if key != "tools"},
        "messages": conversation(sent),
    }


def test_a_streamed_reply_keeps_its_thinking_text_and_counters(ollama):
    server, client = ollama
    server.queue_chat(
        chat_stream(
            OLLAMA_MODEL,
            {"thinking": "weighing it"},
            {"content": "Hel"},
            {"content": "lo"},
            **COUNTERS,
        )
    )

    _, message = ask(client, "hi", model=OLLAMA_MODEL)

    assert message["content"] == "Hello"
    assert _output_text(message, "reasoning") == ["weighing it"]
    usage = message["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (12, 5, 17)
    assert usage["response_token/s"] == 5.0
    [sent] = server.chat_requests()
    assert _payload(sent) == {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    assert "get_current_timestamp" in {tool["function"]["name"] for tool in sent["tools"]}


def test_the_history_reaches_ollama_with_images_and_thinking(ollama):
    server, client = ollama
    image = {"type": "image", "id": "i1", "url": "data:image/png;base64,AAAA"}
    reasoning = {
        "type": "reasoning",
        "id": "r1",
        "status": "completed",
        "content": [{"type": "output_text", "text": "looked closely"}],
    }
    answer = {
        "type": "message",
        "id": "m1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "a cat"}],
    }
    history = [
        {"role": "user", "content": "what is this?", "files": [image]},
        {"role": "assistant", "content": "a cat", "output": [reasoning, answer]},
    ]
    chat_id, last_id = seed_chat(client, history, model=OLLAMA_MODEL)
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "still a cat"}, **COUNTERS))

    ask(
        client,
        "and now?",
        model=OLLAMA_MODEL,
        chat_id=chat_id,
        parent_id=last_id,
        history=[{"role": "system", "content": SYSTEM_PROMPT}],
    )

    assert conversation(server.chat_requests()[-1]) == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "what is this?", "images": ["AAAA"]},
        {"role": "assistant", "content": "a cat", "thinking": "looked closely"},
        {"role": "user", "content": "and now?"},
    ]


def test_a_tool_call_runs_and_its_result_goes_back_in_ollamas_shape(ollama):
    server, client = ollama
    call = {"function": {"name": "get_current_timestamp", "arguments": {}}}
    server.queue_chat(
        chat_stream(OLLAMA_MODEL, {"tool_calls": [call]}),
        chat_stream(OLLAMA_MODEL, {"content": "It is late."}, **COUNTERS),
    )

    _, message = ask(client, "what time is it?", model=OLLAMA_MODEL)

    assert message["content"] == "It is late."
    [stored_call] = [
        item for item in without_hidden_calls(message["output"]) if item["type"] == "function_call"
    ]
    assert stored_call["name"] == "get_current_timestamp"
    first, follow_up = server.chat_requests()
    assert first["stream"] is True
    assistant, tool = follow_up["messages"][-2:]
    assert assistant["role"] == "assistant"
    assert [entry["function"] for entry in assistant["tool_calls"]] == [
        {"name": "get_current_timestamp", "arguments": {}}
    ]
    assert tool["role"] == "tool"
    assert tool["tool_call_id"] == assistant["tool_calls"][0]["id"] == stored_call["call_id"]
    assert "current_timestamp" in tool["content"]


@pytest.mark.parametrize(
    "arguments",
    ['{"timezone": "Europe/Vie', "", "timezone=Europe/Vienna"],
    ids=["cut-off", "empty", "not-json"],
)
def test_a_chat_goes_on_after_a_tool_call_with_broken_arguments(ollama, arguments):
    # every later message failed until the broken call was edited out (issue #33671)
    server, client = ollama
    call = {
        "id": "call_broken",
        "type": "function",
        "function": {"name": "get_current_timestamp", "arguments": arguments},
    }
    server.queue_chat(
        json_answer(chat_line(OLLAMA_MODEL, {"content": "Back on track."}, **COUNTERS))
    )

    answered = client.post(
        "/api/chat/completions",
        json={
            "model": OLLAMA_MODEL,
            "stream": False,
            "messages": [
                {"role": "user", "content": "what time is it?"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_broken", "content": "Error: bad arguments"},
                {"role": "user", "content": "try again"},
            ],
        },
    )

    assert answered.status_code == 200, (
        f"the chat is stuck after a tool call with {arguments!r} as arguments: {answered.text}"
    )
    assert answered.json()["choices"][0]["message"]["content"] == "Back on track."
    replayed = [
        call["function"]
        for entry in server.chat_requests()[-1]["messages"]
        for call in entry.get("tool_calls") or []
    ]
    assert replayed == [{"name": "get_current_timestamp", "arguments": {}}], replayed


@pytest.fixture
def ollama_preset(ollama):
    """A workspace model over the Ollama model, saved with Ollama settings and a system prompt."""
    server, client = ollama
    preset_id = f"ollama-preset-{uuid.uuid4().hex[:8]}"
    params = {
        "system": SYSTEM_PROMPT,
        "temperature": 0.3,
        "num_ctx": 4096,
        "max_tokens": 64,
        "stop": ["###"],
        "keep_alive": "5m",
        "think": True,
        "format": '{"type": "object"}',
        "custom_params": {"top_k": "40"},
    }
    form = {
        "id": preset_id,
        "name": preset_id,
        "base_model_id": OLLAMA_MODEL,
        "meta": {},
        "params": params,
    }
    created = client.post("/api/v1/models/create", json=form)
    assert created.status_code == 200, created.text
    client.get("/api/models").raise_for_status()
    yield server, client, preset_id
    client.post("/api/v1/models/model/delete", json={"id": preset_id})


def test_a_presets_settings_become_ollama_options(ollama_preset):
    server, client, preset_id = ollama_preset
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "{}"}, **COUNTERS))

    ask(client, "hi", model=preset_id)

    sent = server.chat_requests()[-1]
    assert sent["model"] == OLLAMA_MODEL
    assert sent["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert (sent["keep_alive"], sent["think"], sent["format"]) == ("5m", True, {"type": "object"})
    options = sent["options"]
    assert options["temperature"] == 0.3
    assert options["num_ctx"] == 4096
    assert options["num_predict"] == 64
    assert options["top_k"] == 40
    assert options["stop"] == ["###"]
    assert "max_tokens" not in options


def test_chat_settings_move_ollamas_root_fields_out_of_the_options(ollama):
    server, client = ollama
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}, **COUNTERS))
    params = {"temperature": 0.1, "max_tokens": 20, "keep_alive": "1h", "format": "json"}

    ask(client, "hi", model=OLLAMA_MODEL, params=params)

    sent = server.chat_requests()[-1]
    assert (sent["keep_alive"], sent["format"]) == ("1h", "json")
    assert sent["options"] == {"temperature": 0.1, "num_predict": 20}


def test_an_api_client_gets_a_non_streamed_reply_in_openai_shape(ollama):
    server, client = ollama
    tool_call = {"function": {"name": "lookup", "arguments": {"city": "Graz"}}}
    finished = chat_line(
        OLLAMA_MODEL,
        {"content": "", "thinking": "need the weather", "tool_calls": [tool_call]},
        done_reason="stop",
        **COUNTERS,
    )
    server.queue_chat(json_answer(finished))
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": schema}}]

    answered = client.post(
        "/api/chat/completions",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "weather?"}],
            "stream": False,
            "stop": ["END"],
            "tools": tools,
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
        },
    )

    assert answered.status_code == 200, answered.text
    body = answered.json()
    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == "need the weather"
    [call] = message["tool_calls"]
    arguments = call["function"]["arguments"]
    assert call["function"]["name"] == "lookup"
    # a JSON string, formatted as the server's codec writes it
    assert isinstance(arguments, str) and json.loads(arguments) == {"city": "Graz"}, arguments
    assert (body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]) == (12, 5)
    sent = server.chat_requests()[-1]
    assert sent["stream"] is False
    assert sent["options"]["stop"] == ["END"]
    assert sent["format"] == schema
    assert sent["tools"] == tools


@pytest.mark.parametrize(
    "status,body,shown",
    [
        pytest.param(404, {"error": "model 'x' not found"}, "model 'x' not found", id="json"),
        pytest.param(500, "upstream exploded", None, id="not-json"),
    ],
)
def test_an_ollama_error_is_stored_on_the_reply(ollama, status, body, shown):
    server, client = ollama
    answer = (
        json_answer(body, status=status)
        if isinstance(body, dict)
        else (status, {"Content-Type": "text/plain"}, body.encode())
    )
    server.queue_chat(answer)

    _, message = ask(client, "hi", model=OLLAMA_MODEL)

    error = message.get("error")
    assert error, f"the failed Ollama call left no error on the reply: {message}"
    assert (shown or "") in str(error)
    assert message["content"] == ""


CACHED_COUNTERS = {
    "prompt_eval_count": 100,
    "prompt_eval_cached_count": 60,
    "eval_count": 5,
    "eval_duration": 1_000_000_000,
}


def _sse_events(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload and payload != "[DONE]":
            events.append(json.loads(payload))
    return events


def test_cached_prompt_tokens_reach_chat_analytics_openai_and_anthropic_usage(ollama):
    """open-webui/open-webui#37026 (fix d69601cb81): Ollama cached prompt tokens across APIs."""
    server, client = ollama

    # 1. Streamed chat reply and Analytics record cached prompt tokens.
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "Cached reply"}, **CACHED_COUNTERS))
    turn, message = ask(client, "use the cache", model=OLLAMA_MODEL)
    usage = message["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (100, 5, 105)
    assert usage.get("input_tokens_details") == {"cached_tokens": 60}, (
        f"stored chat usage dropped Ollama cached tokens: {usage}"
    )
    assert usage.get("prompt_tokens_details") == {"cached_tokens": 60}, usage
    assert usage.get("prompt_eval_cached_count") == 60, usage

    analytics = client.get("/api/v1/analytics/messages", params={"chat_id": turn.chat_id})
    assert analytics.status_code == 200, analytics.text
    [recorded] = [entry for entry in analytics.json() if entry["role"] == "assistant"]
    recorded_usage = recorded.get("usage") or {}
    assert recorded_usage.get("input_tokens") == 100, recorded_usage
    assert recorded_usage.get("input_tokens_details") == {"cached_tokens": 60}, (
        f"Analytics dropped Ollama cached tokens: {recorded_usage}"
    )

    # 2. Multi-round tool call: round 1 cached, round 2 uncached drops stale per-call cached alias.
    call = {"function": {"name": "get_current_timestamp", "arguments": {}}}
    server.queue_chat(
        chat_stream(OLLAMA_MODEL, {"tool_calls": [call]}, **CACHED_COUNTERS),
        chat_stream(OLLAMA_MODEL, {"content": "Done."}, **COUNTERS),
    )
    _, tool_message = ask(client, "check time with cache", model=OLLAMA_MODEL)
    tool_usage = tool_message["usage"]
    assert tool_usage["input_tokens"] == 112, tool_usage
    assert tool_usage.get("input_tokens_details") == {"cached_tokens": 60}, tool_usage
    assert "prompt_eval_cached_count" not in tool_usage, (
        f"stale per-call prompt_eval_cached_count leaked past an uncached round: {tool_usage}"
    )
    assert "prompt_tokens_details" not in tool_usage, tool_usage

    # 3. OpenAI-compatible API (batched and streamed).
    server.queue_chat(
        json_answer(
            chat_line(OLLAMA_MODEL, {"content": "ok"}, done_reason="stop", **CACHED_COUNTERS)
        )
    )
    batched_openai = client.post(
        "/api/chat/completions",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
    )
    assert batched_openai.status_code == 200, batched_openai.text
    openai_usage = batched_openai.json()["usage"]
    assert openai_usage["prompt_tokens"] == 100 and openai_usage["completion_tokens"] == 5
    assert openai_usage.get("prompt_tokens_details") == {"cached_tokens": 60}, openai_usage
    assert openai_usage.get("input_tokens_details") == {"cached_tokens": 60}, openai_usage

    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}, **CACHED_COUNTERS))
    streamed_openai = client.post(
        "/api/chat/completions",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert streamed_openai.status_code == 200, streamed_openai.text
    usage_chunks = [
        chunk["usage"] for chunk in _sse_events(streamed_openai.text) if chunk.get("usage")
    ]
    assert usage_chunks, f"streamed OpenAI response carried no usage chunk: {streamed_openai.text}"
    assert usage_chunks[-1].get("prompt_tokens_details") == {"cached_tokens": 60}, usage_chunks[-1]
    assert usage_chunks[-1].get("input_tokens_details") == {"cached_tokens": 60}, usage_chunks[-1]

    # 4. Anthropic Messages API (batched and streamed): input_tokens excludes cached tokens.
    server.queue_chat(
        json_answer(
            chat_line(OLLAMA_MODEL, {"content": "ok"}, done_reason="stop", **CACHED_COUNTERS)
        )
    )
    batched_anthropic = client.post(
        "/api/v1/messages",
        json={
            "model": OLLAMA_MODEL,
            "max_tokens": 32,
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert batched_anthropic.status_code == 200, batched_anthropic.text
    batched_anthropic_usage = batched_anthropic.json()["usage"]
    assert batched_anthropic_usage == {
        "input_tokens": 40,
        "output_tokens": 5,
        "cache_read_input_tokens": 60,
    }, f"batched Anthropic usage mishandled Ollama cached tokens: {batched_anthropic_usage}"

    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}, **CACHED_COUNTERS))
    streamed_anthropic = client.post(
        "/api/v1/messages",
        json={
            "model": OLLAMA_MODEL,
            "max_tokens": 32,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert streamed_anthropic.status_code == 200, streamed_anthropic.text
    deltas = [
        event["usage"]
        for event in _sse_events(streamed_anthropic.text)
        if event.get("type") == "message_delta"
    ]
    assert deltas == [{"input_tokens": 40, "output_tokens": 5, "cache_read_input_tokens": 60}], (
        f"streamed Anthropic usage mishandled Ollama cached tokens: {deltas}"
    )

    # 5. Nearby: an uncached Ollama reply keeps input_tokens whole with no cache_read_input_tokens.
    server.queue_chat(
        json_answer(chat_line(OLLAMA_MODEL, {"content": "ok"}, done_reason="stop", **COUNTERS))
    )
    uncached_anthropic = client.post(
        "/api/v1/messages",
        json={
            "model": OLLAMA_MODEL,
            "max_tokens": 32,
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert uncached_anthropic.status_code == 200, uncached_anthropic.text
    assert uncached_anthropic.json()["usage"] == {"input_tokens": 12, "output_tokens": 5}, (
        uncached_anthropic.json()["usage"]
    )
