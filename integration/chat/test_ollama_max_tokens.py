"""Regression: an API client's generation settings never reached an Ollama model.

Issue open-webui/open-webui#31432, fix PR open-webui/open-webui#31437. A request to
`/api/chat/completions` with a top-level `max_tokens` reached Ollama as a top-level
`num_predict`, which Ollama's chat endpoint does not read; it only reads it from `options`.

Issue open-webui/open-webui#35607. The same request's `temperature`, `top_p`, `top_k`, `seed`,
`frequency_penalty`, `presence_penalty` and `max_completion_tokens` were dropped on the way to
Ollama, and a workspace model's saved settings replaced the values the client sent. The docs
promise the sent values are kept and the saved ones only fill in the rest. The same held for
`temperature`, `top_p` and `top_k` sent to `/api/v1/messages`. Before v0.5.15 they all reached
Ollama's `options`, with `max_completion_tokens` winning over `max_tokens`.

Discriminates: the #31432 tests fail on dev ac00d40e3 (`num_predict` arrives outside `options`)
and pass with #31437 applied. The #35607 tests fail on dev f1bcf9369 (the options lack the sent
values, the saved temperature wins) and pass with the fix applied. The passthrough test passes on
both.
"""

from __future__ import annotations

import uuid

import pytest

from harness.listener import json_answer
from harness.ollama_provider import (
    OLLAMA_CONFIG,
    chat_line,
    chat_stream,
    connect_ollama,
    serve_ollama,
)

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

OLLAMA_MODEL = "llama3:latest"
SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "seed": 42,
    "frequency_penalty": 0.5,
    "presence_penalty": 0.25,
}


@pytest.fixture
def ollama(admin, preserve, listener):
    preserve(OLLAMA_CONFIG)
    server = serve_ollama(listener, OLLAMA_MODEL)
    with admin.client() as client:
        connect_ollama(client, listener)
        client.get("/api/models").raise_for_status()
        yield server, client


def _send(client, model: str = OLLAMA_MODEL, **body) -> None:
    answered = client.post(
        "/api/chat/completions",
        json={
            "model": model,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
            **body,
        },
        timeout=60,
    )
    assert answered.status_code == 200, answered.text


def test_an_api_clients_max_tokens_reaches_ollama_as_an_option(ollama):
    server, client = ollama
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}))

    _send(client, max_tokens=32)

    sent = server.chat_requests()[-1]
    assert sent.get("options", {}).get("num_predict") == 32, sent
    assert "num_predict" not in sent


def test_it_sits_next_to_the_other_options(ollama):
    server, client = ollama
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}))

    _send(client, max_tokens=16, stop=["###"])

    options = server.chat_requests()[-1].get("options", {})
    assert options.get("num_predict") == 16
    assert options.get("stop") == ["###"]


def test_without_max_tokens_no_limit_is_sent(ollama):
    server, client = ollama
    server.queue_chat(chat_stream(OLLAMA_MODEL, {"content": "ok"}))

    _send(client)

    sent = server.chat_requests()[-1]
    assert "num_predict" not in sent
    assert "num_predict" not in sent.get("options", {})


def test_an_api_clients_sampling_settings_reach_ollama_as_options(ollama):
    # dropped on the way to Ollama (issue #35607)
    server, client = ollama
    server.queue_chat(
        chat_stream(OLLAMA_MODEL, {"content": "ok"}),
        chat_stream(OLLAMA_MODEL, {"content": "ok"}),
    )

    _send(client, max_completion_tokens=48, **SAMPLING)
    _send(client, max_tokens=16, max_completion_tokens=48)

    first, both_limits = server.chat_requests()[-2:]
    assert first.get("options") == {**SAMPLING, "num_predict": 48}, first
    assert not set(SAMPLING) & set(first), "a sampling setting was left outside the options"
    assert both_limits.get("options") == {"num_predict": 48}, both_limits


@pytest.fixture
def ollama_preset(ollama):
    """A workspace model over the Ollama model, saved with its own generation settings."""
    server, client = ollama
    preset_id = f"ollama-preset-{uuid.uuid4().hex[:8]}"
    params = {"temperature": 0.3, "top_p": 0.5, "seed": 7, "max_tokens": 64, "num_ctx": 4096}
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
    deleted = client.post("/api/v1/models/model/delete", json={"id": preset_id})
    assert deleted.status_code == 200, deleted.text


def test_a_workspace_models_saved_settings_only_fill_in_what_the_request_left_out(ollama_preset):
    # the saved temperature replaced the one the client sent (issue #35607)
    server, client, preset_id = ollama_preset
    server.queue_chat(
        chat_stream(OLLAMA_MODEL, {"content": "ok"}),
        chat_stream(OLLAMA_MODEL, {"content": "ok"}),
    )

    _send(client, model=preset_id)
    _send(client, model=preset_id, temperature=0.9, max_completion_tokens=10)

    saved_only, overridden = server.chat_requests()[-2:]
    saved = {"temperature": 0.3, "top_p": 0.5, "seed": 7, "num_predict": 64, "num_ctx": 4096}
    assert saved_only.get("options") == saved, saved_only
    assert overridden.get("options") == {**saved, "temperature": 0.9, "num_predict": 10}, overridden


def test_anthropic_messages_keep_their_sampling_settings(ollama):
    # temperature, top_p and top_k were dropped for an Ollama model (issue #35607)
    server, client = ollama
    server.queue_chat(json_answer(chat_line(OLLAMA_MODEL, {"content": "ok"}, done_reason="stop")))

    answered = client.post(
        "/api/v1/messages",
        json={
            "model": OLLAMA_MODEL,
            "max_tokens": 32,
            "temperature": 0.2,
            "top_p": 0.8,
            "top_k": 30,
            "messages": [{"role": "user", "content": "hi"}],
        },
        timeout=60,
    )

    assert answered.status_code == 200, answered.text
    assert answered.json()["content"][0]["text"] == "ok"
    sent = server.chat_requests()[-1]
    expected = {"num_predict": 32, "temperature": 0.2, "top_p": 0.8, "top_k": 30}
    assert sent.get("options") == expected, sent


def test_ollamas_own_openai_endpoint_forwards_the_settings_as_sent(ollama, listener):
    server, client = ollama
    completion = {
        "id": "ollama",
        "object": "chat.completion",
        "model": OLLAMA_MODEL,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
    }
    listener.route("POST", "/v1/chat/completions", json_answer(completion))
    body = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 48,
        **SAMPLING,
    }

    answered = client.post("/ollama/v1/chat/completions", json=body, timeout=60)

    assert answered.status_code == 200, answered.text
    sent = server.sent("/v1/chat/completions")[-1]
    assert {key: sent.get(key) for key in body} == body, sent
