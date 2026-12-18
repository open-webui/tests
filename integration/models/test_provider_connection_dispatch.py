"""Provider connection and dispatch regressions fixed in 0.11.0, seen through the API.

* A non-streaming request still carried `stream_options`, which strict OpenAI-compatible
  providers refuse with a 400; the OpenAI router now drops it unless `stream` is on.
* A pipe resolved its base model by writing into the caller's payload, which the tool-call
  continuation re-submits, so the continuation ran as the bare pipe instead of the preset the
  user picked (`f8c0d2fdd`, #26906). The refusal the issue reported is now made earlier by the
  base-model access walk; what still shows is the pipe's own settings reaching the continuation.
* A function or tool row without an owner failed the read model's `user_id: str`, so every
  listing that validated it (the model list, the function and tool lists, startup) answered 500
  (`48f78ca58`, #26850). The test clears the owner in the database, as a legacy row has it.
* A connection's `prefix_id` was removed anywhere in the model name, not only in front
  (`ed663f16e`), and Ollama refused a model pulled after its model list was cached (#27353).
  The embeddings API did not remove it at all (`c901bc39d`, #32724, fixed in 0.12.4).
* Saving a connection left the previous model list live until a restart; both config updates
  now clear the cached lists.
* Only the model listing honoured a disabled OpenAI API; a direct chat request still went out.
* Ollama's OpenAI-compatible chat endpoint refused an assistant tool-call turn without a
  `content` key, which OpenAI clients send back after a tool call, with a 400 (#34441).
* OpenAI embeddings and responses fell back to connection 0 when asked for a model no connection
  listed, and `/openai/audio/speech` did not refuse when the OpenAI API or its connection was
  disabled (`b9f35170a`, #36405).
* The shared HTTP client kept every cookie a provider set and sent it with later requests to that
  provider, for any user (`d91ad7f6c9`, #36618).

Twin of unit/models/test_provider_connection_dispatch.py. The pipe's unused `models={}` default
and the disabled `get_all_models` early return (its callee refuses the same way) had no
behaviour of their own to pin.

Discriminates: passes on dev bbfa876af; fails with each fix reverted (the `stream_options` pop,
the pipe's payload copy, the nullable `user_id`, `strip_provider_model_prefix` back to
`str.replace`, Ollama's refetch, either config update's cache clear, the 503 guard): the key
reaches the provider, the continuation carries the pipe's seed, the listings answer 500, the
provider gets `llama3.tuned`, the pulled model is a 400, the new model is missing and the
disabled request is not refused. The embeddings prefix test passes on dev f36490bf2 and fails
with c901bc39d reverted (the provider gets `acme.embedder`). The tool-call turn test fails on
dev fcff23152 for the omitted case (a 400) and passes with the fix for #34441. The unknown-model
and disabled-speech tests pass on dev 5168c0b61 and fail with b9f35170a reverted (unknown models
fall back to connection 0 and disabled speech does not answer 503). The cookie test passes on dev
929085ab46 and fails on 5b32954a7d, before d91ad7f6c9 (the next chat, another user's chat and the
model list refresh carry the cookie).
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Iterator

import httpx
import pytest

from harness.backends import write_rows
from harness.chat import ask
from harness.listener import json_answer, listening
from harness.ollama_provider import OLLAMA_CONFIG, connect_ollama, serve_ollama
from harness.plugins import installed_function
from harness.python_tools import python_tool
from harness.second_provider import OPENAI_CONFIG, attach, sse
from harness.upstream import MOCK_MODEL_ID

pytestmark = [pytest.mark.regression, pytest.mark.api, pytest.mark.requires_source]

CONNECTIONS_CONFIG = ("/api/v1/configs/connections", "/api/v1/configs/connections")
EVERYONE_READS = {"principal_type": "user", "principal_id": "*", "permission": "read"}
HELLO = [{"role": "user", "content": "hello"}]
# Starts with the prefix and carries it again inside, where it must survive.
PREFIXED_NAME = "llama3.acme.tuned"

PIPE_WITH_A_TOOL_CALL = """
class Pipe:
    async def pipe(self, body):
        if any(message.get("role") == "tool" for message in body["messages"]):
            return f"answered after the tool with seed {body.get('seed')}"
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_current_timestamp", "arguments": "{}"},
        }
        return iter([{"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}])
"""

EMPTY_PIPE = """
class Pipe:
    async def pipe(self, body):
        return "nothing"
"""

EMPTY_TOOLKIT = '''
class Tools:
    async def ping(self) -> str:
        """Answer pong."""
        return "pong"
'''


def _completion(model: str) -> dict:
    message = {"role": "assistant", "content": "done"}
    return {
        "id": "second",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


def _listed_ids(client: httpx.Client) -> set[str]:
    listed = client.get("/api/models")
    assert listed.status_code == 200, listed.text
    return {model["id"] for model in listed.json()["data"]}


def _save_openai(client: httpx.Client, **changes) -> None:
    current = client.get(OPENAI_CONFIG[0])
    current.raise_for_status()
    saved = client.post(OPENAI_CONFIG[1], json={**current.json(), **changes})
    assert saved.status_code == 200, saved.text


def _add_openai_connection(client: httpx.Client, base_url: str, **config) -> None:
    current_resp = client.get(OPENAI_CONFIG[0])
    assert current_resp.status_code == 200, current_resp.text
    current = current_resp.json()
    index = str(len(current["OPENAI_API_BASE_URLS"]))
    _save_openai(
        client,
        OPENAI_API_BASE_URLS=[*current["OPENAI_API_BASE_URLS"], base_url],
        OPENAI_API_KEYS=[*current["OPENAI_API_KEYS"], "sk-second"],
        OPENAI_API_CONFIGS={**current["OPENAI_API_CONFIGS"], index: {"enable": True, **config}},
    )


@contextmanager
def _ownerless(instance, table: str, row_id: str, owner_id: str) -> Iterator[None]:
    """The row's owner cleared, the way a legacy or orphaned row is stored; restored after."""

    def set_owner(owner: str | None) -> None:
        statement = f"UPDATE {table} SET user_id = :owner WHERE id = :row_id"
        write_rows(instance, statement, [{"owner": owner, "row_id": row_id}])

    set_owner(None)
    try:
        yield
    finally:
        set_owner(owner_id)


# ---------------------------------------------------------------- stream_options


@pytest.mark.parametrize("stream", [False, None], ids=["stream-false", "stream-absent"])
def test_a_non_streaming_request_is_sent_without_stream_options(make_user, upstream, stream):
    body = {"model": MOCK_MODEL_ID, "messages": HELLO, "stream_options": {"include_usage": True}}
    if stream is not None:
        body["stream"] = stream
    with make_user().client() as client:
        answered = client.post("/openai/chat/completions", json=body)

    assert answered.status_code == 200, answered.text
    assert "stream_options" not in upstream.chat_requests()[-1], (
        "a non-streaming request reached the provider with stream_options, which strict "
        "providers refuse with a 400"
    )


def test_a_streaming_request_keeps_its_usage_opt_in(make_user, upstream):
    body = {
        "model": MOCK_MODEL_ID,
        "messages": HELLO,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with make_user().client() as client:
        answered = client.post("/openai/chat/completions", json=body)

    assert answered.status_code == 200, answered.text
    assert upstream.chat_requests()[-1]["stream_options"] == {"include_usage": True}


# ---------------------------------------------------------------- the connection prefix


def test_an_openai_prefix_is_stripped_only_in_front(admin, preserve, listener):
    preserve(OPENAI_CONFIG)
    listener.route("GET", "/v1/models", json_answer({"data": [{"id": PREFIXED_NAME}]}))
    listener.route("POST", "/v1/chat/completions", json_answer(_completion(PREFIXED_NAME)))
    with admin.client() as client:
        _add_openai_connection(client, f"{listener.base_url}/v1", prefix_id="acme")
        assert f"acme.{PREFIXED_NAME}" in _listed_ids(client)
        answered = client.post(
            "/openai/chat/completions",
            json={"model": f"acme.{PREFIXED_NAME}", "messages": HELLO, "stream": False},
        )

    assert answered.status_code == 200, answered.text
    sent = listener.requests_to("/v1/chat/completions")[-1].json()
    assert sent["model"] == PREFIXED_NAME, (
        f"the provider was sent {sent['model']!r}: the prefix was removed inside the name too"
    )


def test_an_openai_prefix_is_stripped_from_an_embeddings_request(admin, preserve, listener):
    # #32724, fix c901bc39d: the embeddings API sent the prefixed name on to the provider
    preserve(OPENAI_CONFIG)
    listener.route("GET", "/v1/models", json_answer({"data": [{"id": "embedder"}]}))
    vectors = {"object": "list", "data": [{"index": 0, "embedding": [0.5, 0.25]}]}
    listener.route("POST", "/v1/embeddings", json_answer(vectors))
    with admin.client() as client:
        _add_openai_connection(client, f"{listener.base_url}/v1", prefix_id="acme")
        assert "acme.embedder" in _listed_ids(client)
        answered = client.post(
            "/api/embeddings", json={"model": "acme.embedder", "input": ["a heron"]}
        )

    assert answered.status_code == 200, answered.text
    assert [row["embedding"] for row in answered.json()["data"]] == [[0.5, 0.25]]
    sent = listener.requests_to("/v1/embeddings")[-1].json()
    assert sent["model"] == "embedder", (
        f"the provider was sent {sent['model']!r}, the name with the connection's Prefix ID"
    )


def test_an_ollama_prefix_is_stripped_only_in_front(admin, preserve, listener):
    preserve(OLLAMA_CONFIG)
    ollama = serve_ollama(listener, PREFIXED_NAME)
    with admin.client() as client:
        connect_ollama(client, listener, prefix_id="acme")
        assert f"acme.{PREFIXED_NAME}" in _listed_ids(client)
        answered = client.post(
            "/ollama/api/chat",
            json={"model": f"acme.{PREFIXED_NAME}", "messages": HELLO, "stream": False},
        )

    assert answered.status_code == 200, answered.text
    assert ollama.chat_requests()[-1]["model"] == PREFIXED_NAME


# ---------------------------------------------------------------- a model pulled into Ollama


def test_a_model_pulled_after_the_list_was_read_is_found(admin, preserve, listener):
    preserve(OLLAMA_CONFIG)
    ollama = serve_ollama(listener, "stale:latest")
    with admin.client() as client:
        connect_ollama(client, listener)
        assert "stale:latest" in _listed_ids(client)
        ollama.models.append("fresh:latest")
        answered = client.post(
            "/ollama/api/chat", json={"model": "fresh:latest", "messages": HELLO, "stream": False}
        )

    assert answered.status_code == 200, (
        f"a model pulled after the model list was cached was refused: {answered.text}"
    )
    assert ollama.chat_requests()[-1]["model"] == "fresh:latest"


def test_a_model_ollama_does_not_have_is_still_refused(admin, preserve, listener):
    preserve(OLLAMA_CONFIG)
    ollama = serve_ollama(listener, "stale:latest")
    with admin.client() as client:
        connect_ollama(client, listener)
        answered = client.post(
            "/ollama/api/chat", json={"model": "ghost:latest", "messages": HELLO, "stream": False}
        )

    assert answered.status_code == 400, answered.text
    assert ollama.chat_requests() == []


# ---------------------------------------------------------------- an OpenAI client's tool-call turn


TOOL_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_time", "arguments": "{}"},
}
TOOL_RESULT = {"role": "tool", "tool_call_id": "call_1", "content": "12:00"}
OMITTED = object()


def _tool_call_history(content) -> list[dict]:
    turn = {"role": "assistant", "tool_calls": [TOOL_CALL]}
    if content is not OMITTED:
        turn["content"] = content
    return [{"role": "user", "content": "what time is it?"}, turn, TOOL_RESULT]


@pytest.mark.parametrize("content", [OMITTED, None, ""], ids=["omitted", "null", "empty"])
def test_the_ollama_proxy_takes_a_tool_call_turn_without_text(admin, preserve, listener, content):
    # #34441: a tool-call turn with no `content` key, as OpenAI's spec allows, was a 400
    preserve(OLLAMA_CONFIG)
    serve_ollama(listener, "tooler:latest")
    listener.route("POST", "/v1/chat/completions", json_answer(_completion("tooler:latest")))
    with admin.client() as client:
        connect_ollama(client, listener)
        assert "tooler:latest" in _listed_ids(client)
        answered = client.post(
            "/ollama/v1/chat/completions",
            json={"model": "tooler:latest", "messages": _tool_call_history(content)},
        )

    assert answered.status_code == 200, f"the tool-call turn was refused: {answered.text}"
    sent_turn = listener.requests_to("/v1/chat/completions")[-1].json()["messages"][1]
    assert sent_turn["tool_calls"] == [TOOL_CALL]
    if content is OMITTED:
        assert "content" not in sent_turn, f"Ollama was sent a made-up text: {sent_turn}"
    else:
        assert sent_turn.get("content") == content, f"Ollama was sent {sent_turn}"


def test_the_openai_proxy_takes_a_tool_call_turn_without_text(admin, preserve, listener):
    preserve(OPENAI_CONFIG)
    listener.route("GET", "/v1/models", json_answer({"data": [{"id": "tooler"}]}))
    listener.route("POST", "/v1/chat/completions", json_answer(_completion("tooler")))
    with admin.client() as client:
        _add_openai_connection(client, f"{listener.base_url}/v1")
        assert "tooler" in _listed_ids(client)
        answered = client.post(
            "/openai/chat/completions",
            json={"model": "tooler", "messages": _tool_call_history(OMITTED), "stream": False},
        )

    assert answered.status_code == 200, f"the tool-call turn was refused: {answered.text}"
    sent_turn = listener.requests_to("/v1/chat/completions")[-1].json()["messages"][1]
    assert "content" not in sent_turn, f"the provider was sent a made-up text: {sent_turn}"


# ---------------------------------------------------------------- saved connections are live


@pytest.fixture
def cached_base_models(admin, preserve):
    """The base model list kept between requests, so only a config update can refresh it."""
    preserve(OPENAI_CONFIG, OLLAMA_CONFIG, CONNECTIONS_CONFIG)
    with admin.client() as client:
        current_resp = client.get(CONNECTIONS_CONFIG[0])
        assert current_resp.status_code == 200, current_resp.text
        saved = client.post(
            CONNECTIONS_CONFIG[1], json={**current_resp.json(), "ENABLE_BASE_MODELS_CACHE": True}
        )
        assert saved.status_code == 200, saved.text
        assert MOCK_MODEL_ID in _listed_ids(client)
        yield client


def test_a_new_openai_connection_is_listed_at_once(cached_base_models, listener):
    client = cached_base_models
    listener.route("GET", "/v1/models", json_answer({"data": [{"id": "fresh-model"}]}))

    _add_openai_connection(client, f"{listener.base_url}/v1")

    assert "fresh-model" in _listed_ids(client), (
        "the saved OpenAI connection's model is missing: the old model list stayed live"
    )


def test_a_new_ollama_connection_is_listed_at_once(cached_base_models, listener):
    client = cached_base_models
    serve_ollama(listener, "fresh:latest")

    connect_ollama(client, listener)

    assert "fresh:latest" in _listed_ids(client), (
        "the saved Ollama connection's model is missing: the old model list stayed live"
    )


# ---------------------------------------------------------------- a disabled API


def test_a_disabled_openai_api_refuses_a_direct_chat_request(admin, make_user, preserve, upstream):
    preserve(OPENAI_CONFIG)
    with admin.client() as client:
        _save_openai(client, ENABLE_OPENAI_API=False)

    request = {"model": MOCK_MODEL_ID, "messages": HELLO, "stream": False}
    with make_user().client() as client:
        answered = client.post("/openai/chat/completions", json=request)
        # resolves its connection through the OpenAI model list
        client.post("/api/v1/messages/count_tokens", json=request)

    assert answered.status_code == 503, answered.text
    assert upstream.requests == [], (
        "the disabled OpenAI connection was still contacted: "
        f"{[(sent.method, sent.path) for sent in upstream.requests]}"
    )


def test_unknown_models_on_embeddings_and_responses_do_not_fall_back_to_connection_zero(
    admin, preserve, listener, upstream
):
    # #36405, fix b9f35170a: unknown models on embeddings and responses fell back to connection 0
    preserve(OPENAI_CONFIG)
    tag = uuid.uuid4().hex[:8]
    response_model = f"responder-{tag}"
    listener.route("GET", "/v1/models", json_answer({"data": [{"id": response_model}]}))
    listener.route(
        "POST",
        "/v1/responses",
        json_answer(
            {"id": f"resp-{tag}", "object": "response", "model": response_model, "output": []}
        ),
    )

    with installed_function(admin, EMPTY_PIPE) as pipe_id, admin.client() as client:
        _add_openai_connection(client, f"{listener.base_url}/v1")
        listed = _listed_ids(client)
        assert response_model in listed and pipe_id in listed

        before_embeddings = len(upstream.requests_to("/embeddings"))
        before_responses = len(upstream.requests_to("/responses"))

        known_response = client.post(
            "/openai/responses", json={"model": response_model, "input": "hello"}
        )
        unknown_response = client.post(
            "/openai/responses", json={"model": f"ghost-{tag}", "input": "hello"}
        )
        # pipe_id is in MODELS so /api/embeddings reaches OpenAI dispatch with no owning connection
        unknown_embedding = client.post(
            "/api/embeddings", json={"model": pipe_id, "input": ["hello"]}
        )

    assert known_response.status_code == 200, known_response.text
    assert len(listener.requests_to("/v1/responses")) == 1
    assert unknown_response.status_code == 404, (
        f"unknown model on /openai/responses was not refused with 404: "
        f"{unknown_response.status_code} {unknown_response.text}"
    )
    assert f"ghost-{tag}" in unknown_response.json().get("detail", ""), unknown_response.text
    assert len(upstream.requests_to("/responses")) == before_responses, (
        "unknown model on /openai/responses fell back to connection 0"
    )
    assert len(listener.requests_to("/v1/responses")) == 1, (
        "unknown model on /openai/responses was forwarded to the second connection"
    )
    assert unknown_embedding.status_code == 404, (
        f"unknown OpenAI model on /api/embeddings was not refused with 404: "
        f"{unknown_embedding.status_code} {unknown_embedding.text}"
    )
    assert pipe_id in unknown_embedding.json().get("detail", ""), unknown_embedding.text
    assert len(upstream.requests_to("/embeddings")) == before_embeddings, (
        "unknown OpenAI model on /api/embeddings fell back to connection 0"
    )


def test_openai_speech_is_refused_when_the_api_or_connection_is_disabled(admin, preserve):
    # #36405, fix b9f35170a: /openai/audio/speech did not check ENABLE_OPENAI_API or enable=False
    preserve(OPENAI_CONFIG)
    tag = uuid.uuid4().hex[:8]
    speech_body = {"model": "tts-1", "input": f"disabled speech check {tag}", "voice": "alloy"}

    with admin.client() as client:
        _save_openai(client, ENABLE_OPENAI_API=False)
        api_off = client.post("/openai/audio/speech", json=speech_body)

        _save_openai(client, ENABLE_OPENAI_API=True)
        _add_openai_connection(client, "https://api.openai.com/v1", enable=False)
        conn_off = client.post("/openai/audio/speech", json=speech_body)

    assert api_off.status_code == 503, (
        f"speech with ENABLE_OPENAI_API=False did not return 503: "
        f"{api_off.status_code} {api_off.text}"
    )
    assert "disabled" in api_off.json().get("detail", "").lower(), api_off.text
    assert conn_off.status_code == 503, (
        f"speech with disabled OpenAI connection did not return 503: "
        f"{conn_off.status_code} {conn_off.text}"
    )
    assert "disabled" in conn_off.json().get("detail", "").lower(), conn_off.text


def test_a_disabled_ollama_api_refuses_a_chat_request(admin, preserve, listener):
    preserve(OLLAMA_CONFIG)
    ollama = serve_ollama(listener, "llama3:latest")
    with admin.client() as client:
        connect_ollama(client, listener)
        current_resp = client.get(OLLAMA_CONFIG[0])
        assert current_resp.status_code == 200, current_resp.text
        disabled = client.post(
            OLLAMA_CONFIG[1], json={**current_resp.json(), "ENABLE_OLLAMA_API": False}
        )
        assert disabled.status_code == 200, disabled.text
        answered = client.post(
            "/ollama/api/chat", json={"model": "llama3:latest", "messages": HELLO, "stream": False}
        )

    assert answered.status_code == 503, answered.text
    assert ollama.chat_requests() == []


# ---------------------------------------------------------------- rows without an owner


def test_a_pipe_without_an_owner_leaves_the_listings_working(instance, admin, make_user):
    with (
        installed_function(admin, EMPTY_PIPE) as pipe_id,
        _ownerless(instance, "function", pipe_id, admin.id),
        admin.client() as admin_client,
        make_user().client() as user_client,
    ):
        functions = admin_client.get("/api/v1/functions/")
        models = user_client.get("/api/models")

    assert functions.status_code == 200, (
        f"one ownerless function took the function list down: {functions.text}"
    )
    assert pipe_id in {function["id"] for function in functions.json()}
    assert models.status_code == 200, f"one ownerless pipe took the model list down: {models.text}"


def test_a_tool_without_an_owner_leaves_the_tool_list_working(instance, admin):
    with (
        python_tool(admin, EMPTY_TOOLKIT) as tool_id,
        _ownerless(instance, "tool", tool_id, admin.id),
        admin.client() as client,
    ):
        tools = client.get("/api/v1/tools/")

    assert tools.status_code == 200, f"one ownerless tool took the tool list down: {tools.text}"
    assert tool_id in {tool["id"] for tool in tools.json()}


def test_a_function_with_an_owner_still_reports_it(admin):
    with installed_function(admin, EMPTY_PIPE) as pipe_id:
        with admin.client() as client:
            resp = client.get("/api/v1/functions/")
            assert resp.status_code == 200, resp.text
            functions = resp.json()

    assert {function["id"]: function["user_id"] for function in functions}[pipe_id] == admin.id


# ---------------------------------------------------------------- a shared preset over a pipe


@contextmanager
def _workspace_model(
    admin, model_id: str, base_model_id: str | None, params: dict
) -> Iterator[str]:
    """A model row every account may read, the way the admin's model editor saves one."""
    form = {
        "id": model_id,
        "name": model_id,
        "base_model_id": base_model_id,
        "meta": {},
        "params": params,
        "access_grants": [EVERYONE_READS],
    }
    with admin.client() as client:
        created = client.post("/api/v1/models/create", json=form)
        assert created.status_code == 200, created.text
        try:
            client.get("/api/models").raise_for_status()
            yield model_id
        finally:
            client.post("/api/v1/models/model/delete", json={"id": model_id})


def test_the_continuation_after_a_tool_call_runs_as_the_shared_preset(admin, make_user):
    preset_id = f"preset-{uuid.uuid4().hex[:8]}"
    with (
        installed_function(admin, PIPE_WITH_A_TOOL_CALL) as pipe_id,
        # the pipe's own settings, which only a continuation run as the bare pipe picks up
        _workspace_model(admin, pipe_id, None, {"seed": 7}),
        _workspace_model(admin, preset_id, pipe_id, {"function_calling": "native"}),
        make_user().client() as client,
    ):
        _, answer = ask(client, "what time is it?", model=preset_id)

    assert answer["content"] == "answered after the tool with seed None", (
        "the continuation after the tool call was resolved as the bare pipe, whose own "
        f"settings then applied, instead of the preset the user chose: {answer['content']!r}"
    )


# ---------------------------------------------------------------- provider cookies


def _answer_setting_a_cookie(cookie: str):
    def answer(_request) -> tuple[int, dict[str, str], bytes]:
        status, headers, body = sse({"content": "Moorings are free tonight."})
        return status, {**headers, "Set-Cookie": f"{cookie}; Path=/"}, body

    return answer


def _cookie_of(request) -> str | None:
    return next(
        (value for name, value in request.headers.items() if name.lower() == "cookie"), None
    )


def test_a_cookie_set_by_a_provider_is_never_sent_back_with_a_later_request(
    admin, make_user, preserve
):
    """d91ad7f6c9 (#36618): the shared client kept the cookie and sent it with every request."""
    preserve(OPENAI_CONFIG)
    tag = uuid.uuid4().hex[:8]
    model_id = f"cookie-model-{tag}"
    cookie = f"provider_session={tag}"
    first_user, second_user = make_user(), make_user()
    # a host name, as aiohttp keeps no cookie set by a bare IP address
    with listening("localhost") as provider:
        provider.route("POST", "/v1/chat/completions", _answer_setting_a_cookie(cookie))
        with admin.client() as client:
            attach(client, provider, model_id)
            created = client.post(
                "/api/v1/models/create",
                json={
                    "id": model_id,
                    "base_model_id": None,
                    "name": f"Cookie model {tag}",
                    "meta": {},
                    "params": {},
                    "access_grants": [EVERYONE_READS],
                },
            )
            assert created.status_code == 200, created.text
        try:
            with first_user.client() as client:
                _, first = ask(client, f"Any moorings tonight? {tag}", model=model_id)
                _, again = ask(client, f"And tomorrow? {tag}", model=model_id)
            with second_user.client() as client:
                _, other = ask(client, f"Any moorings for me? {tag}", model=model_id)
            with admin.client() as client:
                client.get("/api/models", params={"refresh": True}).raise_for_status()
        finally:
            with admin.client() as client:
                client.post("/api/v1/models/model/delete", json={"id": model_id})
        chats = provider.requests_to("/v1/chat/completions")
        with provider.lock:
            after_the_cookie = provider.received[provider.received.index(chats[0]) + 1 :]
        listings = [
            request for request in after_the_cookie if request.path.startswith("/v1/models")
        ]

    for who, stored in (
        ("the first chat", first),
        ("the next chat", again),
        ("another user", other),
    ):
        assert stored.get("content") == "Moorings are free tonight." and not stored.get("error"), (
            f"{who} got {stored.get('content')!r} (error {stored.get('error')}) from the provider"
        )
    assert len(chats) == 3, f"the provider got {len(chats)} chat requests, not 3"
    assert listings, "the model list refresh never reached the provider"
    sent = {
        "the same user's next chat": chats[1],
        "another user's chat": chats[2],
        "the next model list refresh": listings[-1],
    }
    carried = {name: _cookie_of(request) for name, request in sent.items() if _cookie_of(request)}
    assert not carried, (
        f"the cookie the provider set for the first user's chat came back with {carried}"
    )
